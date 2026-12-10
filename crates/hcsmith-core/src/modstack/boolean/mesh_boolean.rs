//! Port of the EXACT boolean (`blender::meshintersect::boolean_mesh`,
//! `source/blender/blenlib/intern/mesh_boolean.cc`, Blender v5.2.0, GPL-2.0-or-later).
//!
//! The port is serial, as a build without `WITH_TBB`, with these rules of the release build:
//!
//! - `populate_vert` uses the `tbb::parallel_sort` order (`IMeshArena::sort_mode`).
//! - `find_ambient_cell` (`parallel_reduce`) takes the first vertex with the maximum x. TBB can take
//!   another vertex with the same x above 2048 faces; the ambient cell is the same cell.
//! - `raycast_tris_boolean` (hole tolerant, not PWN) gives the faces in triangle order. In TBB the
//!   order of the output faces depends on the thread timing (a spin mutex appends them).
//!
//! Blender details that the port keeps:
//!
//! - `merge_cells` copies the final cell into the `merge_to` cell (`merge_to_cell = cinfo.cell()`
//!   assigns through the reference) and adds the patches there.
//! - `find_cells_from_edge` merges only when the follow cell has as many patches or more.
//! - `polymesh_from_trimesh_with_dissolve` calls `merge_tris_for_face` for every input face.
//! - The slot order of `blender::Map` / `blender::Set` for the maps that are iterated
//!   (`pp_edge_`, the patches of a cell).
//! - `BLI_bvhtree_ray_cast_all` = `KdopBvh::ray_cast` (the port of `BLI_kdopbvh.cc`) with a callback
//!   that does not change the hit distance (`FLT_MAX`): the same leaves get the callback.

use super::bli_map::BliMap;
use super::exact::{Frac, Mpq, mpq_from_f64};
use super::mesh_intersect::{
    BoundingBox, FLT_EPSILON, IMesh, IMeshArena, Mpq3, NO_INDEX, bbs_might_intersect, ddot, dsub,
    fcross3, fdot3, fr3, fsub3, triangulate_polymesh, trimesh_nary_intersect,
};
use crate::delaunay::std_sort;
use crate::kdopbvh::{KdopBvh, RayHit, closest_on_tri_to_point_v3};
use num_traits::{Signed, Zero};
use std::collections::{HashMap, HashSet};

/// `BoolOpType`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BoolOpType {
    None,
    Intersect,
    Union,
    Difference,
}

const EXTRA_TRI_INDEX: i32 = i32::MAX;

/* -------------------------------------------------------------------- */
/* Exact and float helpers.                                              */
/* -------------------------------------------------------------------- */

/// `orient3d(const mpq3 &a, b, c, d)`: the sign of `(a - d) . ((b - d) x (c - d))`.
fn orient3d_mpq(a: &Mpq3, b: &Mpq3, c: &Mpq3, d: &Mpq3) -> i32 {
    let fd = fr3(d);
    let ad = fsub3(&fr3(a), &fd);
    let bd = fsub3(&fr3(b), &fd);
    let cd = fsub3(&fr3(c), &fd);
    fdot3(&ad, &fcross3(&bd, &cd)).sign()
}

/// `orient3d(const double3 &...)` = the sign of the robust Shewchuk predicate (exact sign).
fn orient3d_d(a: &[f64; 3], b: &[f64; 3], c: &[f64; 3], d: &[f64; 3]) -> i32 {
    let q = |v: &[f64; 3]| {
        [
            Frac::of(&mpq_from_f64(v[0])),
            Frac::of(&mpq_from_f64(v[1])),
            Frac::of(&mpq_from_f64(v[2])),
        ]
    };
    let fd = q(d);
    let ad = fsub3(&q(a), &fd);
    let bd = fsub3(&q(b), &fd);
    let cd = fsub3(&q(c), &fd);
    fdot3(&ad, &fcross3(&bd, &cd)).sign()
}

fn msub(a: &Mpq3, b: &Mpq3) -> Mpq3 {
    [&a[0] - &b[0], &a[1] - &b[1], &a[2] - &b[2]]
}

fn mdot(a: &Mpq3, b: &Mpq3) -> Mpq {
    &a[0] * &b[0] + &a[1] * &b[1] + &a[2] * &b[2]
}

fn mscale(a: &Mpq3, s: &Mpq) -> Mpq3 {
    [&a[0] * s, &a[1] * s, &a[2] * s]
}

fn madd(a: &Mpq3, b: &Mpq3) -> Mpq3 {
    [&a[0] + &b[0], &a[1] + &b[1], &a[2] + &b[2]]
}

fn mdist2(a: &Mpq3, b: &Mpq3) -> Mpq {
    let d = msub(a, b);
    mdot(&d, &d)
}

/// `math::normalize(double3)`.
fn normalize_d(v: &[f64; 3]) -> [f64; 3] {
    let len2 = ddot(v, v);
    if len2 > 1.0e-70 {
        let len = len2.sqrt();
        return [v[0] / len, v[1] / len, v[2] / len];
    }
    [0.0; 3]
}

fn fsub(a: &[f32; 3], b: &[f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn fdot(a: &[f32; 3], b: &[f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn fcross(a: &[f32; 3], b: &[f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn to_f32(v: &[f64; 3]) -> [f32; 3] {
    [v[0] as f32, v[1] as f32, v[2] as f32]
}

/// `isect_ray_tri_epsilon_v3` (without the lambda and uv outputs).
fn isect_ray_tri_epsilon_v3(
    o: &[f32; 3],
    dir: &[f32; 3],
    v0: &[f32; 3],
    v1: &[f32; 3],
    v2: &[f32; 3],
    epsilon: f32,
) -> bool {
    let e1 = fsub(v1, v0);
    let e2 = fsub(v2, v0);
    let p = fcross(dir, &e2);
    let a = fdot(&e1, &p);
    if a == 0.0 {
        return false;
    }
    let f = 1.0f32 / a;
    let s = fsub(o, v0);
    let u = f * fdot(&s, &p);
    if u < -epsilon || u > 1.0 + epsilon {
        return false;
    }
    let q = fcross(&s, &e1);
    let v = f * fdot(dir, &q);
    if v < -epsilon || (u + v) > 1.0 + epsilon {
        return false;
    }
    let lambda = f * fdot(&e2, &q);
    lambda >= 0.0
}

/* -------------------------------------------------------------------- */
/* Edge and TriMeshTopology.                                             */
/* -------------------------------------------------------------------- */

/// `Edge`: two arena vertices, the lower id first (the vertex id is the arena index).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Edge {
    v: [usize; 2],
}

impl Edge {
    fn new(a: usize, b: usize) -> Edge {
        if a <= b {
            Edge { v: [a, b] }
        } else {
            Edge { v: [b, a] }
        }
    }
}

/// `TriMeshTopology`. `edge_tri_` is only looked up or iterated for a yes/no result, and
/// `vert_edges_` is only looked up, so the hash tables need not copy the Blender slot order.
struct TriMeshTopology {
    edge_tri: HashMap<Edge, Vec<i32>>,
    vert_edges: HashMap<usize, Vec<Edge>>,
}

impl TriMeshTopology {
    fn new(tm: &IMesh, arena: &IMeshArena) -> TriMeshTopology {
        let mut edge_tri: HashMap<Edge, Vec<i32>> = HashMap::with_capacity(2 * tm.face_size());
        let mut vert_edges: HashMap<usize, Vec<Edge>> = HashMap::with_capacity(tm.face_size());
        for t in 0..tm.face_size() {
            let tri = &arena.faces[tm.face(t)].vert;
            for i in 0..3 {
                let v = tri[i];
                let vnext = tri[(i + 1) % 3];
                let e = Edge::new(v, vnext);
                let edges = vert_edges.entry(v).or_default();
                if !edges.contains(&e) {
                    edges.push(e);
                }
                match edge_tri.get_mut(&e) {
                    None => {
                        edge_tri.insert(e, vec![t as i32]);
                    }
                    Some(p) => {
                        if !p.contains(&(t as i32)) {
                            p.push(t as i32);
                        }
                    }
                }
            }
        }
        TriMeshTopology {
            edge_tri,
            vert_edges,
        }
    }

    fn other_tri_if_manifold(&self, e: Edge, t: i32) -> i32 {
        match self.edge_tri.get(&e) {
            Some(p) if p.len() == 2 => {
                if p[0] == t {
                    p[1]
                } else {
                    p[0]
                }
            }
            _ => NO_INDEX,
        }
    }

    fn edge_tris(&self, e: Edge) -> Option<&Vec<i32>> {
        self.edge_tri.get(&e)
    }

    fn vert_edges(&self, v: usize) -> &[Edge] {
        self.vert_edges.get(&v).map(|x| x.as_slice()).unwrap_or(&[])
    }
}

/* -------------------------------------------------------------------- */
/* Patches and cells.                                                    */
/* -------------------------------------------------------------------- */

#[derive(Clone, Debug)]
struct Patch {
    tri: Vec<i32>,
    cell_above: i32,
    cell_below: i32,
    component: i32,
}

impl Patch {
    fn new() -> Patch {
        Patch {
            tri: Vec::new(),
            cell_above: NO_INDEX,
            cell_below: NO_INDEX,
            component: NO_INDEX,
        }
    }
}

struct PatchesInfo {
    patch: Vec<Patch>,
    tri_patch: Vec<i32>,
    /// `Map<std::pair<int, int>, Edge> pp_edge_` (iterated in `find_cells`: slot order).
    pp_edge: BliMap<(i32, i32), Edge>,
}

impl PatchesInfo {
    fn new(ntri: usize) -> PatchesInfo {
        let mut pp_edge = BliMap::default();
        pp_edge.reserve(100);
        PatchesInfo {
            patch: Vec::new(),
            tri_patch: vec![NO_INDEX; ntri],
            pp_edge,
        }
    }

    fn tri_is_assigned(&self, t: i32) -> bool {
        self.tri_patch[t as usize] != NO_INDEX
    }

    fn add_new_patch_patch_edge(&mut self, p1: i32, p2: i32, e: Edge) {
        self.pp_edge.add_new((p1, p2), e);
        self.pp_edge.add_new((p2, p1), e);
    }

    /// The `cell_above` (`above`) or `cell_below` field of patch `p`.
    fn cell(&self, p: i32, above: bool) -> i32 {
        let pa = &self.patch[p as usize];
        if above { pa.cell_above } else { pa.cell_below }
    }

    fn set_cell(&mut self, p: i32, above: bool, c: i32) {
        let pa = &mut self.patch[p as usize];
        if above {
            pa.cell_above = c;
        } else {
            pa.cell_below = c;
        }
    }
}

#[derive(Clone)]
struct Cell {
    /// `Set<int> patches_` (slot order).
    patches: BliMap<i32, ()>,
    winding: Vec<i32>,
    merged_to: i32,
    winding_assigned: bool,
    in_output_volume: bool,
    zero_volume: bool,
}

impl Cell {
    fn new() -> Cell {
        Cell {
            patches: BliMap::default(),
            winding: Vec::new(),
            merged_to: NO_INDEX,
            winding_assigned: false,
            in_output_volume: false,
            zero_volume: false,
        }
    }

    fn add_patch(&mut self, p: i32) {
        self.patches.add(p, ());
        self.zero_volume = false;
    }

    fn patch_list(&self) -> Vec<i32> {
        self.patches.iter().map(|(k, _)| *k).collect()
    }

    fn patch_other(&self, p: i32) -> i32 {
        if self.patches.len() != 2 {
            return NO_INDEX;
        }
        for (&pother, _) in self.patches.iter() {
            if pother != p {
                return pother;
            }
        }
        NO_INDEX
    }

    fn check_for_zero_volume(&mut self, pinfo: &PatchesInfo, tm: &IMesh, arena: &IMeshArena) {
        if self.patches.len() == 2 {
            let ps = self.patch_list();
            let (p1, p2) = (&pinfo.patch[ps[0] as usize], &pinfo.patch[ps[1] as usize]);
            if p1.tri.len() == 1
                && p2.tri.len() == 1
                && tris_have_same_verts(tm, arena, p1.tri[0], p2.tri[0])
            {
                self.zero_volume = true;
            }
        }
    }
}

fn tris_have_same_verts(tm: &IMesh, arena: &IMeshArena, t1: i32, t2: i32) -> bool {
    let a = &arena.faces[tm.face(t1 as usize)].vert;
    let b = &arena.faces[tm.face(t2 as usize)].vert;
    if a[0] == b[0] {
        return (a[1] == b[1] && a[2] == b[2]) || (a[1] == b[2] && a[2] == b[1]);
    }
    if a[0] == b[1] {
        return (a[1] == b[0] && a[2] == b[2]) || (a[1] == b[2] && a[2] == b[0]);
    }
    if a[0] == b[2] {
        return (a[1] == b[0] && a[2] == b[1]) || (a[1] == b[1] && a[2] == b[0]);
    }
    false
}

/// `merge_cells`, with the copy of the C++ reference assignment.
fn merge_cells(merge_to: i32, merge_from: i32, cells: &mut [Cell], pinfo: &mut PatchesInfo) {
    if merge_to == merge_from {
        return;
    }
    let (mt, mf) = (merge_to as usize, merge_from as usize);
    let mut final_merge_to = merge_to;
    while cells[mt].merged_to != NO_INDEX {
        final_merge_to = cells[mt].merged_to;
        cells[mt] = cells[final_merge_to as usize].clone();
    }
    for cell_p in cells[mf].patch_list() {
        cells[mt].add_patch(cell_p);
        let patch = &mut pinfo.patch[cell_p as usize];
        if patch.cell_above == merge_from {
            patch.cell_above = merge_to;
        }
        if patch.cell_below == merge_from {
            patch.cell_below = merge_to;
        }
    }
    cells[mf].merged_to = final_merge_to;
}

/* -------------------------------------------------------------------- */
/* Patches, sort around an edge, cells.                                  */
/* -------------------------------------------------------------------- */

fn find_patches(tm: &IMesh, tmtopo: &TriMeshTopology, arena: &IMeshArena) -> PatchesInfo {
    let ntri = tm.face_size();
    let mut pinfo = PatchesInfo::new(ntri);
    let mut t_others = vec![[NO_INDEX; 3]; ntri];
    for (t, to) in t_others.iter_mut().enumerate() {
        let tri = &arena.faces[tm.face(t)].vert;
        for i in 0..3 {
            let e = Edge::new(tri[i], tri[(i + 1) % 3]);
            to[i] = tmtopo.other_tri_if_manifold(e, t as i32);
        }
    }
    let mut cur_patch_grow: Vec<i32> = Vec::new();
    for t in 0..ntri as i32 {
        if pinfo.tri_patch[t as usize] != -1 {
            continue;
        }
        cur_patch_grow.push(t);
        let cur_patch_index = pinfo.patch.len() as i32;
        pinfo.patch.push(Patch::new());
        while let Some(tcand) = cur_patch_grow.pop() {
            if pinfo.tri_is_assigned(tcand) {
                continue;
            }
            pinfo.tri_patch[tcand as usize] = cur_patch_index;
            pinfo.patch[cur_patch_index as usize].tri.push(tcand);
            let tri = &arena.faces[tm.face(tcand as usize)].vert;
            for i in 0..3 {
                let e = Edge::new(tri[i], tri[(i + 1) % 3]);
                let t_other = t_others[tcand as usize][i];
                if t_other != NO_INDEX {
                    if !pinfo.tri_is_assigned(t_other) {
                        cur_patch_grow.push(t_other);
                    }
                } else if let Some(etris) = tmtopo.edge_tris(e) {
                    for &t_other in etris {
                        if t_other != tcand && pinfo.tri_is_assigned(t_other) {
                            let p_other = pinfo.tri_patch[t_other as usize];
                            if p_other == cur_patch_index {
                                continue;
                            }
                            if pinfo.pp_edge.get(&(cur_patch_index, p_other)).is_none() {
                                pinfo.add_new_patch_patch_edge(cur_patch_index, p_other, e);
                            }
                        }
                    }
                }
            }
        }
    }
    pinfo
}

/// `find_flap_vert`: the vertex of `tri` that is not on `e`, and whether `e` is reversed in `tri`.
fn find_flap_vert(tri: &[usize], e: Edge) -> (Option<usize>, bool) {
    let (e0, e1) = (e.v[0], e.v[1]);
    if tri[0] == e0 {
        if tri[1] == e1 {
            (Some(tri[2]), false)
        } else if tri[2] != e1 {
            (None, false)
        } else {
            (Some(tri[1]), true)
        }
    } else if tri[1] == e0 {
        if tri[2] == e1 {
            (Some(tri[0]), false)
        } else if tri[0] != e1 {
            (None, false)
        } else {
            (Some(tri[2]), true)
        }
    } else {
        if tri[2] != e0 {
            return (None, false);
        }
        if tri[0] == e1 {
            (Some(tri[1]), false)
        } else if tri[1] != e1 {
            (None, false)
        } else {
            (Some(tri[0]), true)
        }
    }
}

fn sort_tris_class(tri: &[usize], tri0: &[usize], e: Edge, arena: &IMeshArena) -> i32 {
    let (flapv0, rev0) = find_flap_vert(tri0, e);
    let (flapv, _rev) = find_flap_vert(tri, e);
    let (a0, a1, a2) = (
        &arena.verts[tri0[0]].co_exact,
        &arena.verts[tri0[1]].co_exact,
        &arena.verts[tri0[2]].co_exact,
    );
    let flap = &arena.verts[flapv.expect("flap vert")].co_exact;
    let orient = orient3d_mpq(a0, a1, a2, flap);
    if orient > 0 {
        if rev0 { 4 } else { 3 }
    } else if orient < 0 {
        if rev0 { 3 } else { 4 }
    } else if flapv == flapv0 {
        1
    } else {
        2
    }
}

/// The arena face of triangle index `t` (`EXTRA_TRI_INDEX` = `extra_tri`).
fn tri_face(tm: &IMesh, t: i32, extra_tri: Option<usize>) -> usize {
    if t == EXTRA_TRI_INDEX {
        extra_tri.expect("extra tri")
    } else {
        tm.face(t as usize)
    }
}

fn sort_by_signed_triangle_index(
    g: &mut [i32],
    e: Edge,
    tm: &IMesh,
    extra_tri: Option<usize>,
    arena: &IMeshArena,
) {
    let mut signed_g: Vec<i32> = g
        .iter()
        .map(|&t| {
            let (_, rev) = find_flap_vert(&arena.faces[tri_face(tm, t, extra_tri)].vert, e);
            if rev { -t } else { t }
        })
        .collect();
    signed_g.sort_unstable();
    for (gi, s) in g.iter_mut().zip(signed_g) {
        *gi = s.abs();
    }
}

fn sort_tris_around_edge(
    tm: &IMesh,
    e: Edge,
    tris: &[i32],
    t0: i32,
    extra_tri: Option<usize>,
    arena: &IMeshArena,
) -> Vec<i32> {
    if tris.is_empty() {
        return Vec::new();
    }
    let mut g1 = vec![tris[0]];
    let mut g2 = Vec::new();
    let mut g3 = Vec::new();
    let mut g4 = Vec::new();
    let triref = &arena.faces[tri_face(tm, tris[0], extra_tri)].vert;
    for &t in &tris[1..] {
        let tri = &arena.faces[tri_face(tm, t, extra_tri)].vert;
        match sort_tris_class(tri, triref, e, arena) {
            1 => g1.push(t),
            2 => g2.push(t),
            3 => g3.push(t),
            _ => g4.push(t),
        }
    }
    if g1.len() > 1 {
        sort_by_signed_triangle_index(&mut g1, e, tm, extra_tri, arena);
    }
    if g2.len() > 1 {
        sort_by_signed_triangle_index(&mut g2, e, tm, extra_tri, arena);
    }
    if g3.len() > 1 {
        g3 = sort_tris_around_edge(tm, e, &g3, t0, extra_tri, arena);
    }
    if g4.len() > 1 {
        g4 = sort_tris_around_edge(tm, e, &g4, t0, extra_tri, arena);
    }
    let mut ans = Vec::with_capacity(tris.len());
    if tris[0] == t0 {
        ans.extend_from_slice(&g1);
        ans.extend_from_slice(&g4);
        ans.extend_from_slice(&g2);
        ans.extend_from_slice(&g3);
    } else {
        ans.extend_from_slice(&g3);
        ans.extend_from_slice(&g1);
        ans.extend_from_slice(&g4);
        ans.extend_from_slice(&g2);
    }
    ans
}

fn find_cells_from_edge(
    tm: &IMesh,
    tmtopo: &TriMeshTopology,
    pinfo: &mut PatchesInfo,
    cells: &mut Vec<Cell>,
    e: Edge,
    arena: &IMeshArena,
) {
    let edge_tris = tmtopo.edge_tris(e).expect("edge tris");
    let sorted_tris = sort_tris_around_edge(tm, e, edge_tris, edge_tris[0], None, arena);
    let n = edge_tris.len();
    let edge_patches: Vec<i32> = (0..n)
        .map(|i| pinfo.tri_patch[sorted_tris[i] as usize])
        .collect();
    for i in 0..n {
        let inext = (i + 1) % n;
        let r_index = edge_patches[i];
        let rnext_index = edge_patches[inext];
        let (_, r_flipped) = find_flap_vert(&arena.faces[tm.face(sorted_tris[i] as usize)].vert, e);
        let (_, rnext_flipped) =
            find_flap_vert(&arena.faces[tm.face(sorted_tris[inext] as usize)].vert, e);
        // r_follow_cell = r_flipped ? &r.cell_below : &r.cell_above;
        // rnext_prev_cell = rnext_flipped ? &rnext.cell_above : &rnext.cell_below;
        let follow_above = !r_flipped;
        let prev_above = rnext_flipped;
        let follow = pinfo.cell(r_index, follow_above);
        let prev = pinfo.cell(rnext_index, prev_above);
        if follow == NO_INDEX && prev == NO_INDEX {
            let c = cells.len() as i32;
            cells.push(Cell::new());
            pinfo.set_cell(r_index, follow_above, c);
            pinfo.set_cell(rnext_index, prev_above, c);
            let cell = &mut cells[c as usize];
            cell.add_patch(r_index);
            cell.add_patch(rnext_index);
            cell.check_for_zero_volume(pinfo, tm, arena);
        } else if follow != NO_INDEX && prev == NO_INDEX {
            let c = follow;
            pinfo.set_cell(rnext_index, prev_above, c);
            let cell = &mut cells[c as usize];
            cell.add_patch(rnext_index);
            cell.check_for_zero_volume(pinfo, tm, arena);
        } else if follow == NO_INDEX && prev != NO_INDEX {
            let c = prev;
            pinfo.set_cell(r_index, follow_above, c);
            let cell = &mut cells[c as usize];
            cell.add_patch(r_index);
            cell.check_for_zero_volume(pinfo, tm, arena);
        } else if follow != prev {
            let follow_n = cells[follow as usize].patches.len();
            let prev_n = cells[prev as usize].patches.len();
            if follow_n >= prev_n {
                merge_cells(follow, prev, cells, pinfo);
            }
        } else {
            merge_cells(prev, follow, cells, pinfo);
        }
    }
}

fn find_cells(
    tm: &IMesh,
    tmtopo: &TriMeshTopology,
    pinfo: &mut PatchesInfo,
    arena: &IMeshArena,
) -> Vec<Cell> {
    let mut cells: Vec<Cell> = Vec::new();
    let mut processed_edges: HashSet<Edge> = HashSet::new();
    let items: Vec<((i32, i32), Edge)> = pinfo.pp_edge.iter().map(|(k, v)| (*k, *v)).collect();
    for ((p, q), e) in items {
        if p < q && processed_edges.insert(e) {
            find_cells_from_edge(tm, tmtopo, pinfo, &mut cells, e, arena);
        }
    }
    for p in 0..pinfo.patch.len() {
        if pinfo.patch[p].cell_above == NO_INDEX {
            let c = cells.len() as i32;
            cells.push(Cell::new());
            pinfo.patch[p].cell_above = c;
            cells[c as usize].add_patch(p as i32);
        }
        if pinfo.patch[p].cell_below == NO_INDEX {
            let c = cells.len() as i32;
            cells.push(Cell::new());
            pinfo.patch[p].cell_below = c;
            cells[c as usize].add_patch(p as i32);
        }
    }
    cells
}

fn find_patch_components(cells: &[Cell], pinfo: &mut PatchesInfo) -> Vec<Vec<i32>> {
    if pinfo.patch.is_empty() {
        return Vec::new();
    }
    let mut current_component = 0;
    let mut cell_processed = vec![false; cells.len()];
    let mut stack: Vec<i32> = Vec::new();
    let mut ans: Vec<Vec<i32>> = Vec::new();
    for pstart in 0..pinfo.patch.len() {
        if pinfo.patch[pstart].component != NO_INDEX {
            continue;
        }
        ans.push(vec![pstart as i32]);
        stack.push(pstart as i32);
        pinfo.patch[pstart].component = current_component;
        while let Some(p) = stack.pop() {
            let pc = [
                pinfo.patch[p as usize].cell_above,
                pinfo.patch[p as usize].cell_below,
            ];
            for c in pc {
                if cell_processed[c as usize] {
                    continue;
                }
                cell_processed[c as usize] = true;
                for pn in cells[c as usize].patch_list() {
                    let pnb = &mut pinfo.patch[pn as usize];
                    if pnb.component == NO_INDEX {
                        pnb.component = current_component;
                        stack.push(pn);
                        ans[current_component as usize].push(pn);
                    }
                }
            }
        }
        current_component += 1;
    }
    ans
}

fn patch_cell_graph_ok(cells: &[Cell], pinfo: &PatchesInfo) -> bool {
    for cell in cells {
        if cell.merged_to != NO_INDEX {
            continue;
        }
        if cell.patches.is_empty() {
            return false;
        }
        if cell
            .patches
            .iter()
            .any(|(&p, _)| p as usize >= pinfo.patch.len())
        {
            return false;
        }
    }
    let nc = cells.len() as i32;
    for patch in &pinfo.patch {
        if patch.cell_above == NO_INDEX || patch.cell_below == NO_INDEX {
            return false;
        }
        if patch.cell_above >= nc || patch.cell_below >= nc {
            return false;
        }
    }
    true
}

fn is_pwn(tm: &IMesh, tmtopo: &TriMeshTopology, arena: &IMeshArena) -> bool {
    for (edge, tris) in &tmtopo.edge_tri {
        let mut tot_orient = 0;
        for &t in tris {
            let face = &arena.faces[tm.face(t as usize)].vert;
            for i in 0..3 {
                if face[i] == edge.v[0] {
                    if face[(i + 1) % 3] == edge.v[1] {
                        tot_orient += 1;
                    } else {
                        tot_orient -= 1;
                    }
                }
            }
        }
        if tot_orient != 0 {
            return false;
        }
    }
    true
}

fn find_cell_for_point_near_edge(
    p: &Mpq3,
    e: Edge,
    tm: &IMesh,
    tmtopo: &TriMeshTopology,
    pinfo: &PatchesInfo,
    arena: &mut IMeshArena,
) -> i32 {
    let etris = tmtopo.edge_tris(e).expect("edge tris").clone();
    let dummy_vert = arena.add_or_find_vert_mpq(p.clone(), NO_INDEX);
    let dummy_tri = arena.add_face(
        vec![e.v[0], e.v[1], dummy_vert],
        NO_INDEX,
        vec![NO_INDEX; 3],
        vec![false; 3],
    );
    let mut edge_tris = etris;
    edge_tris.push(EXTRA_TRI_INDEX);
    let sorted_tris =
        sort_tris_around_edge(tm, e, &edge_tris, edge_tris[0], Some(dummy_tri), arena);
    let dummy_index = sorted_tris
        .iter()
        .position(|&t| t == EXTRA_TRI_INDEX)
        .expect("dummy");
    let prev_tri = if dummy_index == 0 {
        sorted_tris[sorted_tris.len() - 1]
    } else {
        sorted_tris[dummy_index - 1]
    };
    let prev_patch = &pinfo.patch[pinfo.tri_patch[prev_tri as usize] as usize];
    let (_, prev_flipped) = find_flap_vert(&arena.faces[tm.face(prev_tri as usize)].vert, e);
    if prev_flipped {
        prev_patch.cell_below
    } else {
        prev_patch.cell_above
    }
}

fn find_ambient_cell(
    tm: &IMesh,
    component_patches: Option<&[i32]>,
    tmtopo: &TriMeshTopology,
    pinfo: &PatchesInfo,
    arena: &mut IMeshArena,
) -> i32 {
    let v_extreme = {
        let x = |v: usize| &arena.verts[v].co_exact[0];
        match component_patches {
            None => {
                let mut ans = arena.faces[tm.face(0)].vert[0];
                for i in 0..tm.face_size() {
                    for &v in &arena.faces[tm.face(i)].vert {
                        if x(v) > x(ans) {
                            ans = v;
                        }
                    }
                }
                ans
            }
            Some(cp) => {
                let p0 = cp[0];
                let init = arena.faces[tm.face(pinfo.patch[p0 as usize].tri[0] as usize)].vert[0];
                let mut ans = init;
                for &p in cp {
                    let mut tris_ans = init;
                    for &t in &pinfo.patch[p as usize].tri {
                        for &v in &arena.faces[tm.face(t as usize)].vert {
                            if x(v) > x(tris_ans) {
                                tris_ans = v;
                            }
                        }
                    }
                    if x(tris_ans) > x(ans) {
                        ans = tris_ans;
                    }
                }
                ans
            }
        }
    };
    let ext = arena.verts[v_extreme].co_exact.clone();
    let mut ehull: Option<Edge> = None;
    let mut max_abs_slope = Mpq::from_integer((-1).into());
    for &e in tmtopo.vert_edges(v_extreme) {
        let v_other = if e.v[0] == v_extreme { e.v[1] } else { e.v[0] };
        let co_other = &arena.verts[v_other].co_exact;
        let delta_x = &co_other[0] - &ext[0];
        if delta_x.is_zero() {
            ehull = Some(e);
            break;
        }
        let abs_slope = ((&co_other[1] - &ext[1]) / delta_x).abs();
        if abs_slope > max_abs_slope {
            ehull = Some(e);
            max_abs_slope = abs_slope;
        }
    }
    let mut p_in_ambient = ext;
    p_in_ambient[0] = &p_in_ambient[0] + Mpq::from_integer(1.into());
    find_cell_for_point_near_edge(
        &p_in_ambient,
        ehull.expect("hull edge"),
        tm,
        tmtopo,
        pinfo,
        arena,
    )
}

fn find_good_sorting_edge(
    testp: usize,
    closestp: usize,
    tmtopo: &TriMeshTopology,
    arena: &IMeshArena,
) -> Option<Edge> {
    let co_closest = &arena.verts[closestp].co_exact;
    let co_test = &arena.verts[testp].co_exact;
    let abscissa = msub(co_test, co_closest);
    let mut axis = 0;
    while axis < 3 {
        if !abscissa[axis].is_zero() {
            break;
        }
        axis += 1;
    }
    let axis_next = (axis + 1) % 3;
    let axis_next_next = (axis_next + 1) % 3;
    let mut ordinate: Mpq3 = [Mpq::zero(), Mpq::zero(), Mpq::zero()];
    ordinate[axis] = abscissa[axis_next].clone();
    ordinate[axis_next] = -abscissa[axis].clone();
    ordinate[axis_next_next] = Mpq::zero();
    let normal = {
        let c = fcross3(&fr3(&abscissa), &fr3(&ordinate));
        [c[0].to_mpq(), c[1].to_mpq(), c[2].to_mpq()]
    };
    let nlen2 = mdot(&normal, &normal);
    let mut max_abs_slope = Mpq::from_integer((-1).into());
    let mut esort = None;
    for &e in tmtopo.vert_edges(closestp) {
        let v_other = if e.v[0] == closestp { e.v[1] } else { e.v[0] };
        let co_other = &arena.verts[v_other].co_exact;
        let evec = msub(co_other, co_closest);
        let proj_evec = msub(&evec, &mscale(&normal, &(mdot(&evec, &normal) / &nlen2)));
        let evec_a = mdot(&proj_evec, &abscissa);
        let evec_o = mdot(&proj_evec, &ordinate);
        if evec_a.is_zero() {
            esort = Some(e);
            break;
        }
        let abs_slope = (evec_o / evec_a).abs();
        if abs_slope > max_abs_slope {
            esort = Some(e);
            max_abs_slope = abs_slope;
        }
    }
    esort
}

#[allow(clippy::too_many_arguments)]
fn find_containing_cell(
    v: usize,
    t: i32,
    mut close_edge: i32,
    close_vert: i32,
    pinfo: &PatchesInfo,
    tm: &IMesh,
    tmtopo: &TriMeshTopology,
    arena: &mut IMeshArena,
) -> i32 {
    let tri = arena.faces[tm.face(t as usize)].vert.clone();
    let mut etest = None;
    if close_edge == -1 && close_vert == -1 {
        close_edge = 0;
    }
    if close_edge != -1 {
        let v0 = tri[close_edge as usize];
        let v1 = tri[((close_edge + 1) % 3) as usize];
        for &e in tmtopo.vert_edges(v0) {
            if (e.v[0] == v0 && e.v[1] == v1) || (e.v[0] == v1 && e.v[1] == v0) {
                etest = Some(e);
                break;
            }
        }
    } else {
        let cv = close_vert as usize;
        let mut vert_cv = tri[cv];
        if vert_cv == v {
            vert_cv = tri[(cv + 1) % 3];
        }
        etest = find_good_sorting_edge(v, vert_cv, tmtopo, arena);
    }
    let co = arena.verts[v].co_exact.clone();
    find_cell_for_point_near_edge(&co, etest.expect("etest"), tm, tmtopo, pinfo, arena)
}

/// `closest_on_tri_to_point` (exact): the squared distance, the close edge and the close vertex.
fn closest_on_tri_to_point(p: &Mpq3, a: &Mpq3, b: &Mpq3, c: &Mpq3) -> (Mpq, i32, i32) {
    let zero = Mpq::zero();
    let ab = msub(b, a);
    let ac = msub(c, a);
    let ap = msub(p, a);
    let d1 = mdot(&ab, &ap);
    let d2 = mdot(&ac, &ap);
    if d1 <= zero && d2 <= zero {
        return (mdist2(p, a), -1, 0);
    }
    let bp = msub(p, b);
    let d3 = mdot(&ab, &bp);
    let d4 = mdot(&ac, &bp);
    if d3 >= zero && d4 <= d3 {
        return (mdist2(p, b), -1, 1);
    }
    let vc = &d1 * &d4 - &d3 * &d2;
    if vc <= zero && d1 >= zero && d3 <= zero {
        let v = &d1 / (&d1 - &d3);
        let r = madd(&mscale(&ab, &v), a);
        return (mdist2(p, &r), 0, -1);
    }
    let cp = msub(p, c);
    let d5 = mdot(&ab, &cp);
    let d6 = mdot(&ac, &cp);
    if d6 >= zero && d5 <= d6 {
        return (mdist2(p, c), -1, 2);
    }
    let vb = &d5 * &d2 - &d1 * &d6;
    if vb <= zero && d2 >= zero && d6 <= zero {
        let w = &d2 / (&d2 - &d6);
        let r = madd(&mscale(&ac, &w), a);
        return (mdist2(p, &r), 2, -1);
    }
    let va = &d3 * &d6 - &d5 * &d4;
    if va <= zero && (&d4 - &d3) >= zero && (&d5 - &d6) >= zero {
        let w = (&d4 - &d3) / ((&d4 - &d3) + (&d5 - &d6));
        let r = madd(&mscale(&msub(c, b), &w), b);
        return (mdist2(p, &r), 1, -1);
    }
    let denom = Mpq::from_integer(1.into()) / (&va + &vb + &vc);
    let v = &vb * &denom;
    let w = &vc * &denom;
    let r = madd(&madd(&mscale(&ab, &v), a), &mscale(&ac, &w));
    (mdist2(p, &r), -1, -1)
}

fn closest_on_tri_to_point_float_dist_squared(
    p: &[f32; 3],
    a: &[f64; 3],
    b: &[f64; 3],
    c: &[f64; 3],
) -> f32 {
    let closest = closest_on_tri_to_point_v3(p, &to_f32(a), &to_f32(b), &to_f32(c));
    let d = fsub(p, &closest);
    fdot(&d, &d)
}

struct ComponentContainer {
    nearest_cell: i32,
    dist_to_cell: Mpq,
}

#[allow(clippy::too_many_arguments)]
fn find_component_containers(
    comp: usize,
    components: &[Vec<i32>],
    ambient_cell: &[i32],
    tm: &IMesh,
    pinfo: &PatchesInfo,
    tmtopo: &TriMeshTopology,
    comp_bb: &[BoundingBox],
    arena: &mut IMeshArena,
) -> Vec<ComponentContainer> {
    let mut ans = Vec::new();
    let test_p = components[comp][0];
    let test_t = pinfo.patch[test_p as usize].tri[0];
    let test_v = arena.faces[tm.face(test_t as usize)].vert[0];
    let test_v_f = to_f32(&arena.verts[test_v].co);
    for comp_other in 0..components.len() {
        if comp == comp_other {
            continue;
        }
        if !bbs_might_intersect(&comp_bb[comp], &comp_bb[comp_other]) {
            continue;
        }
        let mut nearest_tri = NO_INDEX;
        let mut nearest_tri_close_vert = -1;
        let mut nearest_tri_close_edge = -1;
        let mut nearest_tri_dist_squared = Mpq::zero();
        let mut nearest_tri_dist_squared_float = f32::MAX;
        for &p in &components[comp_other] {
            for &t in &pinfo.patch[p as usize].tri {
                let tri = &arena.faces[tm.face(t as usize)].vert;
                let (c0, c1, c2) = (
                    &arena.verts[tri[0]],
                    &arena.verts[tri[1]],
                    &arena.verts[tri[2]],
                );
                let d2_f =
                    closest_on_tri_to_point_float_dist_squared(&test_v_f, &c0.co, &c1.co, &c2.co);
                if d2_f - FLT_EPSILON > nearest_tri_dist_squared_float {
                    continue;
                }
                let (d2, close_edge, close_vert) = closest_on_tri_to_point(
                    &arena.verts[test_v].co_exact,
                    &c0.co_exact,
                    &c1.co_exact,
                    &c2.co_exact,
                );
                if nearest_tri == NO_INDEX || d2 < nearest_tri_dist_squared {
                    nearest_tri = t;
                    nearest_tri_close_edge = close_edge;
                    nearest_tri_close_vert = close_vert;
                    nearest_tri_dist_squared = d2;
                    nearest_tri_dist_squared_float = d2_f;
                }
            }
        }
        let containing_cell = find_containing_cell(
            test_v,
            nearest_tri,
            nearest_tri_close_edge,
            nearest_tri_close_vert,
            pinfo,
            tm,
            tmtopo,
            arena,
        );
        if containing_cell != ambient_cell[comp_other] {
            ans.push(ComponentContainer {
                nearest_cell: containing_cell,
                dist_to_cell: nearest_tri_dist_squared,
            });
        }
    }
    ans
}

fn populate_comp_bbs(
    components: &[Vec<i32>],
    pinfo: &PatchesInfo,
    tm: &IMesh,
    arena: &IMeshArena,
) -> Vec<BoundingBox> {
    let mut comp_bb = vec![BoundingBox::default(); components.len()];
    let mut max_abs = vec![0.0f64; components.len()];
    for (c, comp) in components.iter().enumerate() {
        for &p in comp {
            for &t in &pinfo.patch[p as usize].tri {
                for &v in &arena.faces[tm.face(t as usize)].vert {
                    let co = &arena.verts[v].co;
                    comp_bb[c].combine_point(co);
                    for coi in co {
                        // max_dd(a, b) = a > b ? a : b
                        let f = coi.abs();
                        max_abs[c] = if max_abs[c] > f { max_abs[c] } else { f };
                    }
                }
            }
        }
    }
    let mut all_max_abs = 0.0f64;
    for &m in &max_abs {
        all_max_abs = if all_max_abs > m { all_max_abs } else { m };
    }
    let pad_factor = 10.0f32;
    let mut pad: f32 = if all_max_abs == 0.0 {
        FLT_EPSILON
    } else {
        ((2.0f32 * FLT_EPSILON) as f64 * all_max_abs) as f32
    };
    pad *= pad_factor;
    for bb in comp_bb.iter_mut() {
        bb.expand(pad);
    }
    comp_bb
}

fn finish_patch_cell_graph(
    tm: &IMesh,
    cells: &mut [Cell],
    pinfo: &mut PatchesInfo,
    tmtopo: &TriMeshTopology,
    arena: &mut IMeshArena,
) {
    let components = find_patch_components(cells, pinfo);
    if components.len() <= 1 {
        return;
    }
    let ambient_cell: Vec<i32> = (0..components.len())
        .map(|comp| find_ambient_cell(tm, Some(&components[comp]), tmtopo, pinfo, arena))
        .collect();
    let tot_components = components.len();
    let mut comp_cont: Vec<Vec<ComponentContainer>> = Vec::with_capacity(tot_components);
    let comp_bb = populate_comp_bbs(&components, pinfo, tm, arena);
    for comp in 0..tot_components {
        comp_cont.push(find_component_containers(
            comp,
            &components,
            &ambient_cell,
            tm,
            pinfo,
            tmtopo,
            &comp_bb,
            arena,
        ));
    }
    let mut outer_components = Vec::new();
    for (comp, cc) in comp_cont.iter().enumerate() {
        if cc.is_empty() {
            outer_components.push(comp);
        } else {
            let mut closest = 0;
            for i in 1..cc.len() {
                if cc[i].dist_to_cell < cc[closest].dist_to_cell {
                    closest = i;
                }
            }
            let comp_ambient = ambient_cell[comp];
            let cont_cell = cc[closest].nearest_cell;
            merge_cells(cont_cell, comp_ambient, cells, pinfo);
        }
    }
    if outer_components.len() > 1 {
        let merged_ambient = ambient_cell[outer_components[0]];
        for &oc in &outer_components[1..] {
            merge_cells(merged_ambient, ambient_cell[oc], cells, pinfo);
        }
    }
}

/// `apply_bool_op`.
fn apply_bool_op(op: BoolOpType, winding: &[i32]) -> bool {
    match op {
        BoolOpType::Intersect => winding.iter().all(|&w| w != 0),
        BoolOpType::Union => winding.iter().any(|&w| w != 0),
        BoolOpType::Difference => {
            if winding[0] == 0 {
                return false;
            }
            winding[1..].iter().all(|&w| w < 1)
        }
        BoolOpType::None => false,
    }
}

fn propagate_windings_and_in_output_volume(
    pinfo: &PatchesInfo,
    cells: &mut [Cell],
    c_ambient: i32,
    op: BoolOpType,
    si_shape_fn: &dyn Fn(i32) -> i32,
) {
    {
        let ca = &mut cells[c_ambient as usize];
        ca.winding.fill(0);
        ca.winding_assigned = true;
    }
    let mut queue: Vec<i32> = Vec::with_capacity(cells.len());
    let mut queue_head = 0;
    queue.push(c_ambient);
    while queue_head < queue.len() {
        let c = queue[queue_head];
        queue_head += 1;
        for p in cells[c as usize].patch_list() {
            let patch = &pinfo.patch[p as usize];
            let p_above_c = patch.cell_below == c;
            let c_neighbor = if p_above_c {
                patch.cell_above
            } else {
                patch.cell_below
            };
            if !cells[c_neighbor as usize].winding_assigned {
                let winding_delta = if p_above_c { -1 } else { 1 };
                let shape = si_shape_fn(patch.tri[0]);
                let mut w = cells[c as usize].winding.clone();
                if shape >= 0 {
                    w[shape as usize] += winding_delta;
                }
                let cn = &mut cells[c_neighbor as usize];
                let n = cn.winding.len().min(w.len());
                cn.winding[..n].copy_from_slice(&w[..n]);
                cn.winding_assigned = true;
                cn.in_output_volume = apply_bool_op(op, &cn.winding);
                queue.push(c_neighbor);
            }
        }
    }
}

/// A flipped copy of face `f` (`{v0, v2, v1}`, edge data `{e2, e1, e0}`).
fn add_flipped_face(arena: &mut IMeshArena, f: usize) -> usize {
    let tri = &arena.faces[f];
    let vs = vec![tri.vert[0], tri.vert[2], tri.vert[1]];
    let eo = vec![tri.edge_orig[2], tri.edge_orig[1], tri.edge_orig[0]];
    let ii = vec![
        tri.is_intersect[2],
        tri.is_intersect[1],
        tri.is_intersect[0],
    ];
    let orig = tri.orig;
    arena.add_face(vs, orig, eo, ii)
}

fn extract_zero_volume_cell_tris(
    r_tris: &mut Vec<usize>,
    tm_subdivided: &IMesh,
    pinfo: &PatchesInfo,
    cells: &[Cell],
    arena: &mut IMeshArena,
) {
    let np = pinfo.patch.len();
    let adj_to_zv: Vec<bool> = pinfo
        .patch
        .iter()
        .map(|p| {
            cells[p.cell_above as usize].zero_volume || cells[p.cell_below as usize].zero_volume
        })
        .collect();
    let mut allocated_to_stack = vec![false; np];
    for p in 0..np {
        if !adj_to_zv[p] || allocated_to_stack[p] {
            continue;
        }
        let mut stack = vec![p as i32];
        let mut flipped = vec![false];
        allocated_to_stack[p] = true;
        let mut pwalk = p as i32;
        let mut c = pinfo.patch[p].cell_above;
        while cells[c as usize].zero_volume {
            let pother = cells[c as usize].patch_other(pwalk);
            let flip = pinfo.patch[pother as usize].cell_above == c;
            flipped.push(flip);
            stack.push(pother);
            allocated_to_stack[pother as usize] = true;
            pwalk = pother;
            let pw = &pinfo.patch[pwalk as usize];
            c = if flip { pw.cell_below } else { pw.cell_above };
        }
        let above_stack_cell = c;
        pwalk = p as i32;
        c = pinfo.patch[p].cell_below;
        while cells[c as usize].zero_volume {
            let pother = cells[c as usize].patch_other(pwalk);
            let flip = pinfo.patch[pother as usize].cell_below == c;
            flipped.push(flip);
            stack.push(pother);
            allocated_to_stack[pother as usize] = true;
            pwalk = pother;
            let pw = &pinfo.patch[pwalk as usize];
            c = if flip { pw.cell_above } else { pw.cell_below };
        }
        let below_stack_cell = c;
        let above_in = cells[above_stack_cell as usize].in_output_volume;
        let below_in = cells[below_stack_cell as usize].in_output_volume;
        if above_in ^ below_in {
            let need_flipped_tri = above_in;
            let mut t_to_add = NO_INDEX;
            for i in 0..stack.len() {
                if flipped[i] == need_flipped_tri {
                    t_to_add = pinfo.patch[stack[i] as usize].tri[0];
                    r_tris.push(tm_subdivided.face(t_to_add as usize));
                    break;
                }
            }
            if t_to_add == NO_INDEX {
                let f = tm_subdivided.face(pinfo.patch[p].tri[0] as usize);
                let ff = add_flipped_face(arena, f);
                r_tris.push(ff);
            }
        }
    }
}

fn extract_from_in_output_volume_diffs(
    tm_subdivided: &IMesh,
    pinfo: &PatchesInfo,
    cells: &[Cell],
    arena: &mut IMeshArena,
) -> IMesh {
    let mut out_tris: Vec<usize> = Vec::with_capacity(tm_subdivided.face_size());
    let mut any_zero_volume_cell = false;
    for t in 0..tm_subdivided.face_size() {
        let p = pinfo.tri_patch[t];
        let patch = &pinfo.patch[p as usize];
        let cell_above = &cells[patch.cell_above as usize];
        let cell_below = &cells[patch.cell_below as usize];
        let adjacent_zero_volume_cell = cell_above.zero_volume || cell_below.zero_volume;
        any_zero_volume_cell |= adjacent_zero_volume_cell;
        if (cell_above.in_output_volume ^ cell_below.in_output_volume) && !adjacent_zero_volume_cell
        {
            let flip = cell_above.in_output_volume;
            let f = tm_subdivided.face(t);
            if flip {
                let ff = add_flipped_face(arena, f);
                out_tris.push(ff);
            } else {
                out_tris.push(f);
            }
        }
    }
    if any_zero_volume_cell {
        extract_zero_volume_cell_tris(&mut out_tris, tm_subdivided, pinfo, cells, arena);
    }
    IMesh::from_faces(out_tris)
}

/* -------------------------------------------------------------------- */
/* Ray cast boolean (input that is not PWN).                             */
/* -------------------------------------------------------------------- */

/// `raycast_tree`: `BLI_bvhtree_new(n, FLT_EPSILON, 4, 6)` with the float triangles of `tm`.
fn raycast_tree(tm: &IMesh, arena: &IMeshArena) -> KdopBvh {
    let mut tree = KdopBvh::new(tm.face_size(), FLT_EPSILON, 4, 6);
    for i in 0..tm.face_size() {
        let f = &arena.faces[tm.face(i)];
        let t_cos = [
            to_f32(&arena.verts[f.vert[0]].co),
            to_f32(&arena.verts[f.vert[1]].co),
            to_f32(&arena.verts[f.vert[2]].co),
        ];
        tree.insert(i as i32, &t_cos);
    }
    tree.balance();
    tree
}

#[allow(clippy::too_many_arguments, clippy::excessive_precision)]
fn test_tri_inside_shapes(
    tm: &IMesh,
    shape_fn: &dyn Fn(i32) -> i32,
    nshapes: usize,
    test_t_index: usize,
    tree: &KdopBvh,
    in_shape: &mut [f32],
    arena: &mut IMeshArena,
) {
    let ft = tm.face(test_t_index);
    let shape = shape_fn(arena.faces[ft].orig);
    if shape == -1 {
        in_shape.fill(0.0);
        return;
    }
    let tv = arena.faces[ft].vert.clone();
    let (c0, c1, c2) = (
        arena.verts[tv[0]].co,
        arena.verts[tv[1]].co,
        arena.verts[tv[2]].co,
    );
    let test_point: [f64; 3] = std::array::from_fn(|i| c0[i] / 3.0 + c1[i] / 3.0 + c2[i] / 3.0);
    arena.populate_plane(ft, false);
    let norm = normalize_d(&arena.faces[ft].plane.as_ref().expect("plane").norm);
    let offset_amount = 1e-5f64;
    let offset_test_point: [f64; 3] =
        std::array::from_fn(|i| test_point[i] + offset_amount * norm[i]);
    let r1: f32 = 0.9987025295199663;
    let ra: f32 = 0.04993512647599832;
    let rb: f32 = 0.009987025295199663;
    let test_rays: [[f32; 3]; 6] = [
        [r1, ra, rb],
        [-r1, -ra, -rb],
        [rb, r1, ra],
        [-rb, -r1, -ra],
        [ra, rb, r1],
        [-ra, -rb, -r1],
    ];
    let mut hit_parity = vec![0i32; nshapes];
    let mut count_insides = vec![0i32; nshapes];
    let co = to_f32(&offset_test_point);
    let arena: &IMeshArena = arena;
    for dir in &test_rays {
        let mut hit = RayHit {
            index: -1,
            co: [0.0; 3],
            no: [0.0; 3],
            dist: f32::MAX,
        };
        // BLI_bvhtree_ray_cast_all(tree, co, dir, 0.0f, FLT_MAX, inside_shape_callback, &data)
        tree.ray_cast(co, *dir, 0.0, &mut hit, |index, ray, _hit| {
            let tri = &arena.faces[tm.face(index as usize)];
            let s = shape_fn(tri.orig);
            if s == -1 {
                return;
            }
            let (p0, p1, p2) = (
                &arena.verts[tri.vert[0]].co,
                &arena.verts[tri.vert[1]].co,
                &arena.verts[tri.vert[2]].co,
            );
            if isect_ray_tri_epsilon_v3(
                &ray.origin,
                &ray.direction,
                &to_f32(p0),
                &to_f32(p1),
                &to_f32(p2),
                FLT_EPSILON,
            ) {
                let o_db = [
                    ray.origin[0] as f64,
                    ray.origin[1] as f64,
                    ray.origin[2] as f64,
                ];
                hit_parity[s as usize] += orient3d_d(p0, p1, p2, &o_db);
            }
        });
        for j in 0..nshapes {
            if j as i32 != shape && hit_parity[j] > 0 {
                count_insides[j] += 1;
            }
        }
        hit_parity.fill(0);
    }
    for j in 0..nshapes {
        in_shape[j] = if j as i32 == shape {
            1.0
        } else {
            count_insides[j] as f32 / 6.0f32
        };
    }
}

/// `raycast_test_remove`: (remove, flip).
fn raycast_test_remove(op: BoolOpType, winding: &mut [i32], shape: i32) -> (bool, bool) {
    winding[shape as usize] = 0;
    let in_output_volume_0 = apply_bool_op(op, winding);
    winding[shape as usize] = 1;
    let in_output_volume_1 = apply_bool_op(op, winding);
    let do_remove = in_output_volume_0 == in_output_volume_1;
    let do_flip = !do_remove && op == BoolOpType::Difference && shape != 0;
    (do_remove, do_flip)
}

fn set_winding_from_in_shape(
    op: BoolOpType,
    shape: i32,
    nshapes: usize,
    in_shape: &[f32],
    winding: &mut [i32],
) {
    for other_shape in 0..nshapes {
        if other_shape as i32 == shape {
            continue;
        }
        let need_high_confidence =
            (op == BoolOpType::Difference && shape != 0) || op == BoolOpType::Intersect;
        let inside = in_shape[other_shape] >= if need_high_confidence { 0.5f32 } else { 0.1f32 };
        winding[other_shape] = inside as i32;
    }
}

fn raycast_tris_boolean(
    tm: &IMesh,
    op: BoolOpType,
    nshapes: usize,
    shape_fn: &dyn Fn(i32) -> i32,
    arena: &mut IMeshArena,
) -> IMesh {
    let tree = raycast_tree(tm, arena);
    let mut out_faces = Vec::with_capacity(tm.face_size());
    let mut in_shape = vec![0.0f32; nshapes];
    let mut winding = vec![0i32; nshapes];
    for t in 0..tm.face_size() {
        let f = tm.face(t);
        let shape = shape_fn(arena.faces[f].orig);
        test_tri_inside_shapes(tm, shape_fn, nshapes, t, &tree, &mut in_shape, arena);
        set_winding_from_in_shape(op, shape, nshapes, &in_shape, &mut winding);
        let (do_remove, do_flip) = raycast_test_remove(op, &mut winding, shape);
        if !do_remove {
            if !do_flip {
                out_faces.push(f);
            } else {
                out_faces.push(add_flipped_face(arena, f));
            }
        }
    }
    IMesh::from_faces(out_faces)
}

fn raycast_patches_boolean(
    tm: &IMesh,
    op: BoolOpType,
    nshapes: usize,
    shape_fn: &dyn Fn(i32) -> i32,
    pinfo: &PatchesInfo,
    arena: &mut IMeshArena,
) -> IMesh {
    let tree = raycast_tree(tm, arena);
    let mut out_faces = Vec::with_capacity(tm.face_size());
    let mut in_shape = vec![0.0f32; nshapes];
    let mut winding = vec![0i32; nshapes];
    for patch in &pinfo.patch {
        let test_t_index = patch.tri[patch.tri.len() / 2] as usize;
        let shape = shape_fn(arena.faces[tm.face(test_t_index)].orig);
        if shape == -1 {
            continue;
        }
        test_tri_inside_shapes(
            tm,
            shape_fn,
            nshapes,
            test_t_index,
            &tree,
            &mut in_shape,
            arena,
        );
        set_winding_from_in_shape(op, shape, nshapes, &in_shape, &mut winding);
        let (do_remove, do_flip) = raycast_test_remove(op, &mut winding, shape);
        if !do_remove {
            for &t in &patch.tri {
                let f = tm.face(t as usize);
                if !do_flip {
                    out_faces.push(f);
                } else {
                    out_faces.push(add_flipped_face(arena, f));
                }
            }
        }
    }
    IMesh::from_faces(out_faces)
}

/* -------------------------------------------------------------------- */
/* Merge the triangles of each input face (dissolve).                    */
/* -------------------------------------------------------------------- */

fn find_tris_common_edge(tri1: &[usize], tri2: &[usize]) -> (i32, i32) {
    for i in 0..3 {
        for j in 0..3 {
            if tri1[(i + 1) % 3] == tri2[j] && tri1[i] == tri2[(j + 1) % 3] {
                return (i as i32, j as i32);
            }
        }
    }
    (-1, -1)
}

#[derive(Clone, Debug)]
struct MergeEdge {
    len_squared: f64,
    v1: usize,
    v2: usize,
    left_face: i32,
    right_face: i32,
    orig: i32,
    dissolvable: bool,
    is_intersect: bool,
}

impl MergeEdge {
    fn new(va: usize, vb: usize) -> MergeEdge {
        let (v1, v2) = if va < vb { (va, vb) } else { (vb, va) };
        MergeEdge {
            len_squared: 0.0,
            v1,
            v2,
            left_face: -1,
            right_face: -1,
            orig: -1,
            dissolvable: false,
            is_intersect: false,
        }
    }
}

#[derive(Clone, Debug)]
struct MergeFace {
    vert: Vec<usize>,
    edge: Vec<i32>,
    merge_to: i32,
    orig: i32,
}

#[derive(Default)]
struct FaceMergeState {
    face: Vec<MergeFace>,
    edge: Vec<MergeEdge>,
    /// Only looked up and added: a hash map without the Blender slot order.
    edge_map: HashMap<(i32, i32), i32>,
}

fn init_face_merge_state(
    fms: &mut FaceMergeState,
    tris: &[i32],
    tm: &IMesh,
    norm: &[f64; 3],
    arena: &IMeshArena,
) {
    for &tt in tris {
        let tri = &arena.faces[tm.face(tt as usize)];
        let pn = tri.plane.as_ref().expect("plane").norm;
        if ddot(norm, &pn) <= 0.0 {
            continue;
        }
        let mf = MergeFace {
            vert: vec![tri.vert[0], tri.vert[1], tri.vert[2]],
            edge: Vec::new(),
            merge_to: -1,
            orig: tri.orig,
        };
        let f = fms.face.len() as i32;
        let mfv = mf.vert.clone();
        fms.face.push(mf);
        for i in 0..3 {
            let inext = (i + 1) % 3;
            let mut new_me = MergeEdge::new(mfv[i], mfv[inext]);
            let canon_vs = (new_me.v1 as i32, new_me.v2 as i32);
            let me_index = match fms.edge_map.get(&canon_vs) {
                Some(&x) => x,
                None => {
                    let vec = dsub(&arena.verts[new_me.v2].co, &arena.verts[new_me.v1].co);
                    new_me.len_squared = ddot(&vec, &vec);
                    new_me.orig = tri.edge_orig[i];
                    new_me.is_intersect = tri.is_intersect[i];
                    new_me.dissolvable = new_me.orig == NO_INDEX && !new_me.is_intersect;
                    fms.edge.push(new_me);
                    let mi = fms.edge.len() as i32 - 1;
                    fms.edge_map.insert(canon_vs, mi);
                    mi
                }
            };
            let me = &mut fms.edge[me_index as usize];
            if me.dissolvable && tri.edge_orig[i] != NO_INDEX {
                me.dissolvable = false;
                me.orig = tri.edge_orig[i];
            }
            if me.dissolvable && tri.is_intersect[i] {
                me.dissolvable = false;
                me.is_intersect = true;
            }
            if me.v1 == mfv[i] {
                if me.left_face != -1 {
                    me.dissolvable = false;
                } else {
                    me.left_face = f;
                }
            } else if me.right_face != -1 {
                me.dissolvable = false;
            } else {
                me.right_face = f;
            }
            fms.face[f as usize].edge.push(me_index);
        }
    }
}

fn dissolve_leaves_valid_bmesh(
    fms: &FaceMergeState,
    me: &MergeEdge,
    me_index: i32,
    mf_left: &MergeFace,
    mf_right: &MergeFace,
) -> bool {
    let a_edge_start = mf_left
        .edge
        .iter()
        .position(|&x| x == me_index)
        .expect("edge in face");
    let alen = mf_left.vert.len();
    let b_left_face = me.right_face;
    let mut ok = true;
    let mut a_e_index = (a_edge_start + 1) % alen;
    while ok && a_e_index != a_edge_start {
        let a_me_cur = &fms.edge[mf_left.edge[a_e_index] as usize];
        if a_me_cur.right_face == b_left_face {
            ok = false;
        }
        a_e_index = (a_e_index + 1) % alen;
    }
    let mut a_v_index = 0;
    while ok && a_v_index < alen {
        let a_v = mf_left.vert[a_v_index];
        if a_v != me.v1 && a_v != me.v2 && mf_right.vert.contains(&a_v) {
            ok = false;
        }
        a_v_index += 1;
    }
    ok
}

fn splice_faces(fms: &mut FaceMergeState, me_index: i32) {
    let me = fms.edge[me_index as usize].clone();
    let (lf, rf) = (me.left_face as usize, me.right_face as usize);
    let mf_left = fms.face[lf].clone();
    let mf_right = fms.face[rf].clone();
    let a_edge_start = mf_left
        .edge
        .iter()
        .position(|&x| x == me_index)
        .expect("a edge");
    let b_edge_start = mf_right
        .edge
        .iter()
        .position(|&x| x == me_index)
        .expect("b edge");
    let alen = mf_left.vert.len();
    let blen = mf_right.vert.len();
    let mut splice_vert = Vec::with_capacity(alen + blen - 2);
    let mut splice_edge = Vec::with_capacity(alen + blen - 2);
    for ai in 0..a_edge_start {
        splice_vert.push(mf_left.vert[ai]);
        splice_edge.push(mf_left.edge[ai]);
    }
    let mut bi = b_edge_start + 1;
    while bi != b_edge_start {
        if bi >= blen {
            bi = 0;
            if bi == b_edge_start {
                break;
            }
        }
        splice_vert.push(mf_right.vert[bi]);
        splice_edge.push(mf_right.edge[bi]);
        let e = mf_right.edge[bi] as usize;
        if mf_right.vert[bi] == fms.edge[e].v1 {
            fms.edge[e].left_face = me.left_face;
        } else {
            fms.edge[e].right_face = me.left_face;
        }
        bi += 1;
    }
    for ai in a_edge_start + 1..alen {
        splice_vert.push(mf_left.vert[ai]);
        splice_edge.push(mf_left.edge[ai]);
    }
    fms.face[rf].merge_to = me.left_face;
    fms.face[lf].vert = splice_vert;
    fms.face[lf].edge = splice_edge;
    let mem = &mut fms.edge[me_index as usize];
    mem.left_face = -1;
    mem.right_face = -1;
}

fn do_dissolve(fms: &mut FaceMergeState) {
    let mut dissolve_edges: Vec<i32> = (0..fms.edge.len() as i32)
        .filter(|&e| fms.edge[e as usize].dissolvable)
        .collect();
    if dissolve_edges.is_empty() {
        return;
    }
    // std::ranges::sort (libstdc++ introsort; the order of equal lengths is that order).
    let lens: Vec<f64> = fms.edge.iter().map(|e| e.len_squared).collect();
    std_sort(&mut dissolve_edges, &|a: &i32, b: &i32| {
        lens[*a as usize] > lens[*b as usize]
    });
    for me_index in dissolve_edges {
        let me = &fms.edge[me_index as usize];
        if me.left_face == -1 || me.right_face == -1 {
            continue;
        }
        let mf_left = &fms.face[me.left_face as usize];
        let mf_right = &fms.face[me.right_face as usize];
        if !dissolve_leaves_valid_bmesh(fms, me, me_index, mf_left, mf_right) {
            continue;
        }
        splice_faces(fms, me_index);
    }
}

/// `Face::cyclic_equal`.
fn cyclic_equal(a: &[usize], b: &[usize]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let n = a.len();
    for start in 0..n {
        for start_other in 0..n {
            if (0..n).all(|i| a[(start + i) % n] == b[(start_other + i) % n]) {
                return true;
            }
        }
    }
    false
}

fn merge_tris_for_face(
    tris: &[i32],
    tm: &IMesh,
    imesh_in: &IMesh,
    arena: &mut IMeshArena,
) -> Vec<usize> {
    let mut ans = Vec::new();
    if tris.len() <= 1 {
        if tris.len() == 1 {
            ans.push(tm.face(tris[0] as usize));
        }
        return ans;
    }
    let f1 = tm.face(tris[0] as usize);
    let f2 = tm.face(tris[1] as usize);
    let first_tri_normal = arena.faces[f1].plane.as_ref().expect("plane").norm;
    let second_tri_normal = arena.faces[f2].plane.as_ref().expect("plane").norm;
    if tris.len() == 2 && ddot(&first_tri_normal, &second_tri_normal) > 0.0 {
        let tri1 = &arena.faces[f1];
        let tri2 = &arena.faces[f2];
        let in_face = imesh_in.face(tri1.orig as usize);
        if arena.faces[in_face].size() == 4 {
            let (e1, e2) = find_tris_common_edge(&tri1.vert, &tri2.vert);
            if e1 != -1 && tri1.edge_orig[e1 as usize] == NO_INDEX {
                let i0 = e1 as usize;
                let i1 = (i0 + 1) % 3;
                let i2 = (i0 + 2) % 3;
                let j2 = ((e2 + 2) % 3) as usize;
                let tryface = [tri1.vert[i1], tri1.vert[i2], tri1.vert[i0], tri2.vert[j2]];
                if cyclic_equal(&tryface, &arena.faces[in_face].vert) {
                    ans.push(in_face);
                    return ans;
                }
            }
        }
    }
    let first_tri_normal_rev = [
        -first_tri_normal[0],
        -first_tri_normal[1],
        -first_tri_normal[2],
    ];
    for norm in [first_tri_normal, first_tri_normal_rev] {
        let mut fms = FaceMergeState::default();
        init_face_merge_state(&mut fms, tris, tm, &norm, arena);
        do_dissolve(&mut fms);
        for mf in &fms.face {
            if mf.merge_to == -1 {
                let e_orig: Vec<i32> = mf.edge.iter().map(|&e| fms.edge[e as usize].orig).collect();
                let is_intersect: Vec<bool> = mf
                    .edge
                    .iter()
                    .map(|&e| fms.edge[e as usize].is_intersect)
                    .collect();
                ans.push(arena.add_face(mf.vert.clone(), mf.orig, e_orig, is_intersect));
            }
        }
    }
    ans
}

fn approx_in_line(a: &[f64; 3], b: &[f64; 3], c: &[f64; 3]) -> bool {
    let vec1 = dsub(b, a);
    let vec2 = dsub(c, b);
    let cos_ang = ddot(&normalize_d(&vec1), &normalize_d(&vec2));
    (cos_ang - 1.0).abs() < 1e-4
}

/// `vert_to_index_` of a populated `IMesh` (arena vertex index -> position).
fn vert_index_map(imesh: &IMesh, arena: &IMeshArena) -> Vec<i32> {
    let mut m = vec![NO_INDEX; arena.verts.len()];
    for (i, &v) in imesh.verts.iter().enumerate() {
        m[v] = i as i32;
    }
    m
}

fn find_dissolve_verts(imesh_out: &mut IMesh, arena: &IMeshArena) -> (Vec<bool>, i32) {
    imesh_out.populate_vert(arena);
    let nv = imesh_out.verts.len();
    let mut dissolve: Vec<bool> = imesh_out
        .verts
        .iter()
        .map(|&v| arena.verts[v].orig == NO_INDEX)
        .collect();
    let lookup = vert_index_map(imesh_out, arena);
    let mut neighbors: Vec<(Option<usize>, Option<usize>)> = vec![(None, None); nv];
    for f in 0..imesh_out.face_size() {
        let face = &arena.faces[imesh_out.face(f)].vert;
        let n = face.len();
        for i in 0..n {
            let v = face[i];
            let v_index = lookup[v] as usize;
            if dissolve[v_index] {
                let n1 = face[(i + 1) % n];
                let n2 = face[(i + n - 1) % n];
                let (f_n1, f_n2) = neighbors[v_index];
                if f_n1.is_some() {
                    if !((Some(n1) == f_n2 && Some(n2) == f_n1)
                        || (Some(n1) == f_n1 && Some(n2) == f_n2))
                    {
                        dissolve[v_index] = false;
                    }
                } else {
                    neighbors[v_index] = (Some(n1), Some(n2));
                }
            }
        }
    }
    let mut count = 0;
    for v_out in 0..nv {
        if dissolve[v_out] {
            dissolve[v_out] = false;
            if let (Some(a), Some(c)) = neighbors[v_out] {
                let b = imesh_out.verts[v_out];
                if approx_in_line(&arena.verts[a].co, &arena.verts[b].co, &arena.verts[c].co) {
                    dissolve[v_out] = true;
                    count += 1;
                }
            }
        }
    }
    (dissolve, count)
}

fn dissolve_verts(imesh: &mut IMesh, dissolve: &[bool], arena: &mut IMeshArena) {
    let lookup = vert_index_map(imesh, arena);
    let mut any_faces_erased = false;
    for f in 0..imesh.face_size() {
        let face = arena.faces[imesh.face(f)].vert.clone();
        let face_pos_erase: Vec<bool> =
            face.iter().map(|&v| dissolve[lookup[v] as usize]).collect();
        if face_pos_erase.iter().any(|&e| e) {
            any_faces_erased |= imesh.erase_face_positions(f, &face_pos_erase, arena);
        }
    }
    imesh.set_dirty_verts();
    if any_faces_erased {
        imesh.remove_null_faces();
    }
}

fn polymesh_from_trimesh_with_dissolve(
    tm_out: &IMesh,
    imesh_in: &IMesh,
    arena: &mut IMeshArena,
) -> IMesh {
    for i in 0..tm_out.face_size() {
        arena.populate_plane(tm_out.face(i), false);
    }
    let tot_in_face = imesh_in.face_size();
    let mut face_output_tris: Vec<Vec<i32>> = vec![Vec::new(); tot_in_face];
    for t in 0..tm_out.face_size() {
        let in_face = arena.faces[tm_out.face(t)].orig;
        face_output_tris[in_face as usize].push(t as i32);
    }
    // `out_tris_for_face_num = face_output_tris.size()`: merge_tris_for_face runs for each face.
    let mut faces = Vec::new();
    for tris in &face_output_tris {
        faces.extend(merge_tris_for_face(tris, tm_out, imesh_in, arena));
    }
    let mut imesh_out = IMesh::from_faces(faces);
    let (v_dissolve, count_dissolve) = find_dissolve_verts(&mut imesh_out, arena);
    if count_dissolve > 0 {
        dissolve_verts(&mut imesh_out, &v_dissolve, arena);
    }
    imesh_out
}

/* -------------------------------------------------------------------- */
/* Entry points.                                                         */
/* -------------------------------------------------------------------- */

/// `boolean_trimesh`: `tm_in` is all triangles; `shape_fn` maps a face `orig` to its shape.
pub fn boolean_trimesh(
    tm_in: &IMesh,
    op: BoolOpType,
    nshapes: usize,
    shape_fn: &dyn Fn(i32) -> i32,
    use_self: bool,
    hole_tolerant: bool,
    arena: &mut IMeshArena,
) -> IMesh {
    if tm_in.face_size() == 0 {
        return tm_in.clone();
    }
    let tm_si = trimesh_nary_intersect(tm_in, nshapes as i32, shape_fn, use_self, arena);
    if tm_si.face_size() == 0 || op == BoolOpType::None {
        return tm_si;
    }
    let si_faces: Vec<i32> = (0..tm_si.face_size())
        .map(|t| arena.faces[tm_si.face(t)].orig)
        .collect();
    let si_shape_fn = |t: i32| shape_fn(si_faces[t as usize]);
    let tm_si_topo = TriMeshTopology::new(&tm_si, arena);
    let pwn = is_pwn(&tm_si, &tm_si_topo, arena);
    if !pwn {
        if hole_tolerant {
            return raycast_tris_boolean(&tm_si, op, nshapes, shape_fn, arena);
        }
        let pinfo = find_patches(&tm_si, &tm_si_topo, arena);
        return raycast_patches_boolean(&tm_si, op, nshapes, shape_fn, &pinfo, arena);
    }
    let mut pinfo = find_patches(&tm_si, &tm_si_topo, arena);
    let mut cells = find_cells(&tm_si, &tm_si_topo, &mut pinfo, arena);
    finish_patch_cell_graph(&tm_si, &mut cells, &mut pinfo, &tm_si_topo, arena);
    if !patch_cell_graph_ok(&cells, &pinfo) {
        // Blender prints "Something funny about input or a bug in boolean".
        return tm_in.clone();
    }
    for cell in cells.iter_mut() {
        cell.winding = vec![0; nshapes];
    }
    let c_ambient = find_ambient_cell(&tm_si, None, &tm_si_topo, &pinfo, arena);
    if c_ambient == NO_INDEX {
        return tm_si;
    }
    propagate_windings_and_in_output_volume(&pinfo, &mut cells, c_ambient, op, &si_shape_fn);
    extract_from_in_output_volume_diffs(&tm_si, &pinfo, &cells, arena)
}

/// `boolean_mesh`: `imesh` is the polygon input (face `orig` = its index); the result has the
/// triangles of each input face merged back to polygons where possible.
#[allow(clippy::too_many_arguments)]
pub fn boolean_mesh(
    imesh: &IMesh,
    op: BoolOpType,
    nshapes: usize,
    shape_fn: &dyn Fn(i32) -> i32,
    use_self: bool,
    hole_tolerant: bool,
    imesh_triangulated: Option<&IMesh>,
    arena: &mut IMeshArena,
) -> IMesh {
    let our_triangulation;
    let tm_in = match imesh_triangulated {
        Some(t) => t,
        None => {
            our_triangulation = triangulate_polymesh(imesh, arena);
            &our_triangulation
        }
    };
    let tm_out = boolean_trimesh(tm_in, op, nshapes, shape_fn, use_self, hole_tolerant, arena);
    polymesh_from_trimesh_with_dissolve(&tm_out, imesh, arena)
}
