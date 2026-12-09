//! `subdivide_edges` of lane M2-B: port of bmo_subdivide.cc (Blender 5.2).
//!
//! Not ported: `fractal` (BLI_noise turbulence) and `custom_patterns` (the op returns an error
//! when they are set). Blender keeps the displaced positions (`smooth`, `use_sphere`) in a
//! temporary shape key layer and copies them to the coordinates after the edge cuts and at the
//! end. hcsmith keeps them in a map of the vertices: the new vertices and the end vertices of each
//! cut edge (`bm_subdivide_multicut` also calls `alter_co` for them with perc 0 and 1).

use super::ops_b_kernel::*;
use super::arg_edges;
use crate::bm::mesh::*;
use crate::bm::ops_a::{exec, NORMALS_CALC};
use crate::bm::{arg_bool, arg_f32};
use serde_json::{json, Value};
use std::collections::HashMap;

const SUBD_SPLIT: u16 = 1;
const EDGE_PERCENT: u16 = 2;
const ELE_INNER: u16 = 8;
const ELE_SPLIT: u16 = 16;
const FLT_FACE_SPLIT_EPSILON: f32 = 0.00005;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Corner {
    InnerVert,
    Path,
    Fan,
    StraightCut,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Fill {
    Quad1Edge,
    Quad2EdgePath,
    Quad2EdgeInnerVert,
    Quad2EdgeFan,
    Quad3Edge,
    Quad4Edge,
    Tri1Edge,
    Tri3Edge,
}

#[derive(Clone, Copy)]
struct Pattern {
    seledges: [bool; 4],
    fill: Fill,
    len: usize,
}

const QUAD_1EDGE: Pattern = Pattern { seledges: [true, false, false, false], fill: Fill::Quad1Edge, len: 4 };
const QUAD_2EDGE_PATH: Pattern = Pattern { seledges: [true, true, false, false], fill: Fill::Quad2EdgePath, len: 4 };
const QUAD_2EDGE_INNERVERT: Pattern = Pattern { seledges: [true, true, false, false], fill: Fill::Quad2EdgeInnerVert, len: 4 };
const QUAD_2EDGE_FAN: Pattern = Pattern { seledges: [true, true, false, false], fill: Fill::Quad2EdgeFan, len: 4 };
const QUAD_3EDGE: Pattern = Pattern { seledges: [true, true, true, false], fill: Fill::Quad3Edge, len: 4 };
const QUAD_4EDGE: Pattern = Pattern { seledges: [true, true, true, true], fill: Fill::Quad4Edge, len: 4 };
const TRI_1EDGE: Pattern = Pattern { seledges: [true, false, false, false], fill: Fill::Tri1Edge, len: 3 };
const TRI_3EDGE: Pattern = Pattern { seledges: [true, true, true, false], fill: Fill::Tri3Edge, len: 3 };

pub struct Smooth {
    pub smooth: f32,
    pub smooth_falloff: i32,
    pub use_smooth_even: bool,
    pub use_sphere: bool,
}

struct Params {
    numcuts: usize,
    edge_percents: HashMap<u32, f32>,
    sm: Smooth,
    /// The temporary shape key layer: the displaced position of each new vertex.
    tmp: std::cell::RefCell<HashMap<u32, [f32; 3]>>,
    /// The vdata layers of the user shape keys (Blender: the shape layers before the temporary one).
    shape_layers: Vec<usize>,
}

const SUBD_FALLOFF_LIN: i32 = 4;

/// `bmesh_subd_falloff_calc`.
fn falloff_calc(falloff: i32, val: f32) -> f32 {
    match falloff {
        0 => 3.0 * val * val - 2.0 * val * val * val,
        1 => (2.0 * val - val * val).sqrt(),
        2 => val.sqrt(),
        3 => val * val,
        7 => val * (2.0 - val),
        _ => val,
    }
}

fn interp3(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    let s = 1.0 - t;
    [s * a[0] + t * b[0], s * a[1] + t * b[1], s * a[2] + t * b[2]]
}

/// `interp_v3_v3v3_slerp` (with `interp_dot_slerp`).
fn interp_slerp(a: [f32; 3], b: [f32; 3], t: f32) -> Option<[f32; 3]> {
    let cosom = dot3(a, b);
    if cosom < -1.0 + f32::EPSILON {
        return None;
    }
    let w = if cosom.abs() < 1.0 - 1e-4 {
        let omega = cosom.acos();
        let sinom = omega.sin();
        [((1.0 - t) * omega).sin() / sinom, (t * omega).sin() / sinom]
    } else {
        [1.0 - t, t]
    };
    Some([w[0] * a[0] + w[1] * b[0], w[0] * a[1] + w[1] * b[1], w[0] * a[2] + w[1] * b[2]])
}

/// `project_v3_plane(out, plane_no, plane_co)`.
fn project_v3_plane(out: [f32; 3], no: [f32; 3], co: [f32; 3]) -> [f32; 3] {
    let v = sub3(out, co);
    let mul = dot3(v, no) / dot3(no, no);
    madd3(out, no, -mul)
}

fn plane_from_point_normal(co: [f32; 3], no: [f32; 3]) -> [f32; 4] {
    [no[0], no[1], no[2], -dot3(no, co)]
}

/// `isect_plane_plane_plane_v3`.
fn isect_plane_plane_plane(a: [f32; 4], b: [f32; 4], c: [f32; 4]) -> Option<[f32; 3]> {
    let d2 = |a: f32, b: f32, c: f32, d: f32| a * d - b * c;
    let det = a[0] * d2(b[1], b[2], c[1], c[2]) - b[0] * d2(a[1], a[2], c[1], c[2]) + c[0] * d2(a[1], a[2], b[1], b[2]);
    if det == 0.0 {
        return None;
    }
    let a3 = [a[0], a[1], a[2]];
    let b3 = [b[0], b[1], b[2]];
    let c3 = [c[0], c[1], c[2]];
    let mut r = mul3(cross3(c3, b3), a[3]);
    r = madd3(r, cross3(a3, c3), b[3]);
    r = madd3(r, cross3(b3, a3), c[3]);
    Some(mul3(r, 1.0 / det))
}

/// `interp_slerp_co_no_v3`.
fn interp_slerp_co_no(co_a: [f32; 3], no_a: [f32; 3], co_b: [f32; 3], no_b: [f32; 3], no_dir: [f32; 3], fac: f32) -> [f32; 3] {
    let no_mid = normalize_v3_len(add3(no_a, no_b)).0;
    let (no_ortho, l) = normalize_v3_len(cross3(no_mid, no_dir));
    let mut center = None;
    if l != 0.0 {
        let mut va = cross3(no_ortho, no_a);
        let mut vb = cross3(no_ortho, no_b);
        va = project_v3_plane(va, no_ortho, va);
        vb = project_v3_plane(vb, no_ortho, vb);
        let pa = plane_from_point_normal(co_a, va);
        let pb = plane_from_point_normal(co_b, vb);
        let pc = plane_from_point_normal(co_b, no_ortho);
        center = isect_plane_plane_plane(pa, pb, pc);
    }
    let center = center.unwrap_or_else(|| mul3(add3(co_a, co_b), 0.5));
    let (oa, da) = normalize_v3_len(sub3(co_a, center));
    let (ob, db) = normalize_v3_len(sub3(co_b, center));
    match interp_slerp(oa, ob, fac) {
        Some(s) => madd3(center, s, (fac * db) + (1.0 - fac) * da),
        None => interp3(co_a, co_b, fac),
    }
}

/// `reflect_v3_v3v3`.
fn reflect(v: [f32; 3], n: [f32; 3]) -> [f32; 3] {
    let dot2 = 2.0 * dot3(v, n);
    madd3(v, n, -dot2)
}

/// `shell_v3v3_mid_normalized_to_dist`.
fn shell_mid_dist(a: [f32; 3], b: [f32; 3]) -> f32 {
    let (ab, l) = normalize_v3_len(add3(a, b));
    let angle_cos = if l != 0.0 { dot3(a, ab).abs() } else { 0.0 };
    if angle_cos < 1.0e-8 {
        1.0
    } else {
        1.0 / angle_cos
    }
}

/// `alter_co` (no fractal): the displaced position goes to the temporary layer (`p.tmp`).
fn alter_co(bm: &mut BMesh, v: u32, p: &Params, perc: f32, v_a: u32, v_b: u32) {
    let sm = &p.sm;
    let use_smooth = sm.smooth != 0.0;
    if !sm.use_sphere && !use_smooth {
        return;
    }
    let vco = bm.v[v].co;
    let mut co = vco;
    if sm.use_sphere {
        // normalize_v3_length(co, smooth)
        let d = dot3(co, co);
        co = if d > 1.0e-35 { mul3(co, sm.smooth / d.sqrt()) } else { [0.0; 3] };
    } else {
        const EPS_UNIT_VEC: f32 = 1e-5;
        let (ca, cb) = (bm.v[v_a].co, bm.v[v_b].co);
        let (na, nb) = (bm.v[v_a].no, bm.v[v_b].no);
        let no_dir = normalize_v3_len(sub3(ca, cb)).0;
        let refl = reflect(na, no_dir);
        let co_a = if dot3(sub3(refl, na), sub3(refl, na)) < EPS_UNIT_VEC { interp3(ca, cb, perc) } else { interp_slerp_co_no(ca, na, cb, refl, no_dir, perc) };
        let refl = reflect(nb, no_dir);
        let co_b = if dot3(sub3(refl, nb), sub3(refl, nb)) < EPS_UNIT_VEC { interp3(ca, cb, perc) } else { interp_slerp_co_no(ca, refl, cb, nb, no_dir, perc) };
        co = interp3(co_a, co_b, perc);
        let mut smooth = if sm.smooth_falloff == SUBD_FALLOFF_LIN {
            1.0
        } else {
            let s = (1.0 - 2.0 * (0.5 - perc).abs()).abs();
            1.0 + falloff_calc(sm.smooth_falloff, s)
        };
        if sm.use_smooth_even {
            smooth *= shell_mid_dist(na, nb);
        }
        smooth *= sm.smooth;
        if smooth != 1.0 {
            let flat = interp3(ca, cb, perc);
            co = interp3(flat, co, smooth);
        }
    }
    if !p.shape_layers.is_empty() {
        // Blender steps over the shape layers 1..=totlayer-1: the user layers after the first one,
        // and the temporary layer itself.
        let tvec = sub3(vco, co);
        for &li in &p.shape_layers[1..] {
            let d = bm.vdata.layers[li].get(v);
            let c = [f32::from_bits(d[0]) - tvec[0], f32::from_bits(d[1]) - tvec[1], f32::from_bits(d[2]) - tvec[2]];
            bm.vdata.layers[li].set(v, &[c[0].to_bits(), c[1].to_bits(), c[2].to_bits()]);
        }
        co = sub3(co, tvec);
    }
    p.tmp.borrow_mut().insert(v, co);
}

/// "copy original-geometry displacements to current coordinates".
fn tmp_apply(bm: &mut BMesh, p: &Params) {
    for (&v, &co) in p.tmp.borrow().iter() {
        if bm.v.is_used(v) {
            bm.v[v].co = co;
        }
    }
}

/// `BM_vert_pair_share_face_by_len(v_a, v_b, allow_adjacent)`.
fn vert_pair_share_face_by_len(bm: &BMesh, v_a: u32, v_b: u32, allow_adjacent: bool) -> (u32, u32, u32) {
    let (mut l_cur_a, mut l_cur_b, mut f_cur) = (NIL, NIL, NIL);
    if bm.v[v_a].e != NIL && bm.v[v_b].e != NIL {
        for l_a in bm.vert_loops(v_a) {
            let fa = bm.l[l_a].f;
            if f_cur == NIL || bm.f[fa].len < bm.f[f_cur].len {
                let l_b = bm.face_vert_share_loop(fa, v_b);
                if l_b != NIL && (allow_adjacent || !bm.loop_is_adjacent(l_a, l_b)) {
                    f_cur = fa;
                    l_cur_a = l_a;
                    l_cur_b = l_b;
                }
            }
        }
    }
    (f_cur, l_cur_a, l_cur_b)
}

/// `connect_smallest_face`: returns (new edge, new face) or NIL.
fn connect_smallest_face(bm: &mut BMesh, v_a: u32, v_b: u32) -> (u32, u32) {
    let (f, l_a, l_b) = vert_pair_share_face_by_len(bm, v_a, v_b, true);
    if f != NIL {
        let (f_new, l_new) = bm.face_split(f, l_a, l_b, None, false);
        return (if l_new != NIL { bm.l[l_new].e } else { NIL }, f_new);
    }
    (NIL, NIL)
}

/// `bm_subdivide_edge_addvert` (no smooth, sphere or fractal: `alter_co` keeps the position).
fn edge_addvert(bm: &mut BMesh, p: &Params, edge: u32, factor_edge_split: f32, factor_subd: f32, v_a: u32, v_b: u32) -> (u32, u32) {
    let v1 = bm.e[edge].v1;
    let (v_new, e_new) = edge_split(bm, edge, v1, factor_edge_split);
    bm.vo_enable(v_new, ELE_INNER);
    alter_co(bm, v_new, p, factor_subd, v_a, v_b);
    let (na, nb) = (bm.v[v_a].no, bm.v[v_b].no);
    // interp_v3_v3v3 + normalize_v3
    let s = 1.0 - factor_subd;
    let n = [s * na[0] + factor_subd * nb[0], s * na[1] + factor_subd * nb[1], s * na[2] + factor_subd * nb[2]];
    bm.v[v_new].no = normalize_v3_len(n).0;
    (v_new, e_new)
}

/// `subdivide_edge_num`.
fn subdivide_edge_num(bm: &mut BMesh, p: &Params, edge: u32, curpoint: usize, totpoint: usize, v_a: u32, v_b: u32) -> (u32, u32) {
    let (fes, fs) = if bm.eo_test(edge, EDGE_PERCENT) && totpoint == 1 {
        (p.edge_percents.get(&edge).copied().unwrap_or(0.0), 0.0)
    } else {
        (1.0 / (totpoint + 1 - curpoint) as f32, (curpoint + 1) as f32 / (totpoint + 1) as f32)
    };
    edge_addvert(bm, p, edge, fes, fs, v_a, v_b)
}

/// `bm_subdivide_multicut`.
fn subdivide_multicut(bm: &mut BMesh, p: &Params, edge: u32, v_a: u32, v_b: u32) {
    // v1_tmp / v2_tmp: copies of the end vertices before the cuts (their co and no do not change
    // before the copy back, so the vertices themselves give the same values).
    let (v1, v2) = (bm.e[edge].v1, bm.e[edge].v2);
    for i in 0..p.numcuts {
        let (v, e_new) = subdivide_edge_num(bm, p, edge, i, p.numcuts, v_a, v_b);
        bm.vo_enable(v, SUBD_SPLIT | ELE_SPLIT);
        bm.eo_enable(edge, SUBD_SPLIT | ELE_SPLIT);
        bm.eo_enable(e_new, SUBD_SPLIT | ELE_SPLIT);
    }
    alter_co(bm, v1, p, 0.0, v1, v2);
    alter_co(bm, v2, p, 1.0, v1, v2);
}

fn quad_1edge_split(bm: &mut BMesh, verts: &[u32], n: usize) {
    let mut add = 2usize;
    if n % 2 == 0 {
        for i in 0..n {
            if i == n / 2 {
                add -= 1;
            }
            connect_smallest_face(bm, verts[i], verts[n + add]);
        }
    } else {
        for i in 0..n {
            connect_smallest_face(bm, verts[i], verts[n + add]);
            if i == n / 2 {
                add -= 1;
                connect_smallest_face(bm, verts[i], verts[n + add]);
            }
        }
    }
}

fn quad_2edge_split_path(bm: &mut BMesh, verts: &[u32], n: usize) {
    for i in 0..n {
        connect_smallest_face(bm, verts[i], verts[n + (n - i)]);
    }
    connect_smallest_face(bm, verts[n * 2 + 3], verts[n * 2 + 1]);
}

fn quad_2edge_split_innervert(bm: &mut BMesh, p: &Params, verts: &[u32], n: usize) {
    let mut v_last = verts[n];
    for i in (0..n).rev() {
        let (e, _) = connect_smallest_face(bm, verts[i], verts[n + (n - i)]);
        let (ev1, ev2) = (bm.e[e].v1, bm.e[e].v2);
        let (v, _) = edge_addvert(bm, p, e, 0.5, 0.5, ev1, ev2);
        if i != n - 1 {
            connect_smallest_face(bm, v_last, v);
        }
        v_last = v;
    }
    connect_smallest_face(bm, v_last, verts[n * 2 + 2]);
}

fn quad_2edge_split_fan(bm: &mut BMesh, verts: &[u32], n: usize) {
    for i in 0..n {
        connect_smallest_face(bm, verts[i], verts[n * 2 + 2]);
        connect_smallest_face(bm, verts[n + (n - i)], verts[n * 2 + 2]);
    }
}

fn quad_3edge_split(bm: &mut BMesh, verts: &[u32], n: usize) {
    let mut add = 0usize;
    for i in 0..n {
        if i == n / 2 {
            if n % 2 != 0 {
                connect_smallest_face(bm, verts[n - i - 1 + add], verts[i + n + 1]);
            }
            add = n * 2 + 2;
        }
        connect_smallest_face(bm, verts[n - i - 1 + add], verts[i + n + 1]);
    }
    for i in 0..n / 2 + 1 {
        connect_smallest_face(bm, verts[i], verts[(n - i) + n * 2 + 1]);
    }
}

fn quad_4edge_subdivide(bm: &mut BMesh, p: &Params, verts: &[u32], n: usize) {
    let s = n + 2;
    let mut lines = vec![NIL; s * s];
    for i in 0..n + 2 {
        lines[i] = verts[n * 3 + 2 + (n + 1 - i)];
    }
    for i in 0..n + 2 {
        lines[(s - 1) * s + i] = verts[n + i];
    }
    for i in 0..n {
        let a = i;
        let b = n + 1 + n + 1 + (n - i - 1);
        let (e, f_new) = connect_smallest_face(bm, verts[a], verts[b]);
        if e == NIL {
            continue;
        }
        bm.eo_enable(e, ELE_INNER);
        bm.fo_enable(f_new, ELE_INNER);
        let v1 = verts[a];
        let v2 = verts[b];
        lines[(i + 1) * s] = v1;
        lines[(i + 1) * s + s - 1] = v2;
        for a2 in 0..n {
            let (v, e_new) = subdivide_edge_num(bm, p, e, a2, n, v1, v2);
            bm.eo_enable(e_new, ELE_INNER);
            lines[(i + 1) * s + a2 + 1] = v;
        }
    }
    for i in 1..n + 2 {
        for j in 1..=n {
            let a = i * s + j;
            let b = (i - 1) * s + j;
            let (e, f_new) = connect_smallest_face(bm, lines[a], lines[b]);
            if e == NIL {
                continue;
            }
            bm.eo_enable(e, ELE_INNER);
            bm.fo_enable(f_new, ELE_INNER);
        }
    }
}

fn tri_1edge_split(bm: &mut BMesh, verts: &[u32], n: usize) {
    for i in 0..n {
        connect_smallest_face(bm, verts[i], verts[n + 1]);
    }
}

fn tri_3edge_subdivide(bm: &mut BMesh, p: &Params, verts: &[u32], n: usize) {
    let mut lines: Vec<Vec<u32>> = vec![Vec::new(); n + 2];
    lines[0] = vec![verts[n * 2 + 1]];
    let mut last = vec![NIL; n + 2];
    for i in 0..n {
        last[i + 1] = verts[i];
    }
    last[0] = verts[n * 3 + 2];
    last[n + 1] = verts[n];
    lines[n + 1] = last;
    for i in 0..n {
        lines[i + 1] = vec![NIL; 2 + i];
        let a = n * 2 + 2 + i;
        let b = n + n - i;
        let (e, f_new) = connect_smallest_face(bm, verts[a], verts[b]);
        if e == NIL {
            return;
        }
        bm.eo_enable(e, ELE_INNER);
        bm.fo_enable(f_new, ELE_INNER);
        lines[i + 1][0] = verts[a];
        lines[i + 1][i + 1] = verts[b];
        for j in 0..i {
            let (v, e_new) = subdivide_edge_num(bm, p, e, j, i, verts[a], verts[b]);
            lines[i + 1][j + 1] = v;
            bm.eo_enable(e_new, ELE_INNER);
        }
    }
    for i in 1..=n {
        for j in 0..i {
            let (e, f_new) = connect_smallest_face(bm, lines[i][j], lines[i + 1][j + 1]);
            if e != NIL {
                bm.eo_enable(e, ELE_INNER);
            }
            if f_new != NIL {
                bm.fo_enable(f_new, ELE_INNER);
            }
            let (e, f_new) = connect_smallest_face(bm, lines[i][j + 1], lines[i + 1][j + 1]);
            if e != NIL {
                bm.eo_enable(e, ELE_INNER);
            }
            if f_new != NIL {
                bm.fo_enable(f_new, ELE_INNER);
            }
        }
    }
}

struct FaceData {
    start: u32,
    pat: Option<Pattern>,
    totedgesel: usize,
    face: u32,
}

pub struct SubdOut {
    pub geom_inner: Vec<(char, u32)>,
    pub geom_split: Vec<(char, u32)>,
    pub geom: Vec<(char, u32)>,
}

fn flagged(bm: &BMesh, fl: u16) -> Vec<(char, u32)> {
    let mut out: Vec<(char, u32)> = Vec::new();
    out.extend(bm.verts().into_iter().filter(|&v| bm.vo_test(v, fl)).map(|v| ('v', v)));
    out.extend(bm.edges().into_iter().filter(|&e| bm.eo_test(e, fl)).map(|e| ('e', e)));
    out.extend(bm.faces().into_iter().filter(|&f| bm.fo_test(f, fl)).map(|f| ('f', f)));
    out
}

/// `bmesh.ops.subdivide_edges` (`bmo_subdivide_edges_exec`) with smooth, fractal and sphere off.
#[allow(clippy::too_many_arguments)]
pub fn subdivide_edges(bm: &mut BMesh, edges_in: &[u32], cuts: usize, corner: Corner, use_single_edge: bool, use_grid_fill: bool, use_only_quads: bool, edge_percents: HashMap<u32, f32>, sm: Smooth) -> SubdOut {
    exec(bm, NORMALS_CALC, |bm| {
        for &e in edges_in {
            bm.eo_enable(e, SUBD_SPLIT);
        }
        let patterns: [Option<Pattern>; 6] = [
            if use_single_edge { Some(QUAD_1EDGE) } else { None },
            match corner {
                Corner::Path => Some(QUAD_2EDGE_PATH),
                Corner::InnerVert => Some(QUAD_2EDGE_INNERVERT),
                Corner::Fan => Some(QUAD_2EDGE_FAN),
                Corner::StraightCut => None,
            },
            if use_single_edge { Some(TRI_1EDGE) } else { None },
            if use_grid_fill { Some(QUAD_4EDGE) } else { None },
            Some(QUAD_3EDGE),
            if use_grid_fill { Some(TRI_3EDGE) } else { None },
        ];
        // The input slot becomes the flagged edges in mesh order.
        let einput: Vec<u32> = bm.edges().into_iter().filter(|&e| bm.eo_test(e, SUBD_SPLIT)).collect();
        for (&e, _) in edge_percents.iter() {
            if bm.e.is_used(e) {
                bm.eo_enable(e, EDGE_PERCENT);
            }
        }
        let shape_layers: Vec<usize> = bm.vdata.layers.iter().enumerate().filter(|(_, l)| matches!(l.role, Role::ShapeKey(_))).map(|(i, _)| i).collect();
        let p = Params { numcuts: cuts, edge_percents, sm, tmp: Default::default(), shape_layers };
        let mut facedata: Vec<FaceData> = Vec::new();
        for face in bm.faces() {
            if use_only_quads && bm.f[face].len != 4 {
                continue;
            }
            let loops = bm.face_loops(face);
            let edges: Vec<u32> = loops.iter().map(|&l| bm.l[l].e).collect();
            let verts: Vec<u32> = loops.iter().map(|&l| bm.l[l].v).collect();
            let (mut e1, mut e2) = (NIL, NIL);
            let mut totesel = 0usize;
            for &e in &edges {
                if bm.eo_test(e, SUBD_SPLIT) {
                    if e1 == NIL {
                        e1 = e;
                    } else {
                        e2 = e;
                    }
                    totesel += 1;
                }
            }
            if totesel == 2 {
                // BM_edge_share_vert_check
                let share = bm.e[e1].v1 == bm.e[e2].v1 || bm.e[e1].v1 == bm.e[e2].v2 || bm.e[e1].v2 == bm.e[e2].v1 || bm.e[e1].v2 == bm.e[e2].v2;
                if share {
                    let vec1 = normalize_v3_len(sub3(bm.v[bm.e[e1].v2].co, bm.v[bm.e[e1].v1].co)).0;
                    let vec2 = normalize_v3_len(sub3(bm.v[bm.e[e2].v2].co, bm.v[bm.e[e2].v1].co)).0;
                    if dot3(vec1, vec2).abs() > 1.0 - FLT_FACE_SPLIT_EPSILON {
                        totesel = 0;
                    }
                }
            }
            let mut matched = false;
            for pat in patterns.iter().flatten() {
                if pat.len == bm.f[face].len as usize {
                    let mut a_m = 0;
                    for a in 0..pat.len {
                        matched = true;
                        for b in 0..pat.len {
                            let j = (b + a) % pat.len;
                            if bm.eo_test(edges[j], SUBD_SPLIT) != pat.seledges[b] {
                                matched = false;
                                break;
                            }
                        }
                        if matched {
                            a_m = a;
                            break;
                        }
                    }
                    if matched {
                        bm.fo_enable(face, SUBD_SPLIT);
                        facedata.push(FaceData { start: verts[a_m], pat: Some(*pat), totedgesel: totesel, face });
                        break;
                    }
                }
            }
            if !matched && totesel != 0 {
                bm.fo_enable(face, SUBD_SPLIT);
                facedata.push(FaceData { start: NIL, pat: None, totedgesel: totesel, face });
            }
        }

        for &e in &einput {
            let (v1, v2) = (bm.e[e].v1, bm.e[e].v2);
            subdivide_multicut(bm, &p, e, v1, v2);
        }
        tmp_apply(bm, &p);

        let numcuts = cuts;
        while let Some(fd) = facedata.pop() {
            let face = fd.face;
            match fd.pat {
                None if fd.totedgesel == 2 => {
                    let loops = bm.face_loops(face);
                    let vlen = loops.len();
                    let inner = |bm: &BMesh, i: usize| bm.vo_test(bm.l[loops[i]].v, ELE_INNER);
                    let mut a = 0usize;
                    while a < vlen {
                        if !inner(bm, if a > 0 { a - 1 } else { vlen - 1 }) && inner(bm, a) {
                            break;
                        }
                        a += 1;
                    }
                    let mut b: usize;
                    if inner(bm, (a + numcuts + 1) % vlen) {
                        b = (a + numcuts + 1) % vlen;
                    } else {
                        b = 0;
                        for j in 0..vlen {
                            b = (j + a + numcuts + 1) % vlen;
                            if !inner(bm, if b == 0 { vlen - 1 } else { b - 1 }) && inner(bm, b) {
                                break;
                            }
                        }
                    }
                    // Blender does not wrap `b` here; a wrapped index reads outside the loop
                    // array (undefined behavior). hcsmith wraps it.
                    b += numcuts - 1;
                    let mut splits: Vec<(u32, u32)> = Vec::new();
                    for _ in 0..numcuts {
                        let la = loops[a % vlen];
                        let lb = loops[b % vlen];
                        let vb = bm.l[lb].v;
                        let mut ok = true;
                        for ol in bm.vert_loops(bm.l[la].v) {
                            let of = bm.l[ol].f;
                            if of != face && bm.face_vert_share_loop(of, vb) != NIL {
                                ok = false;
                                break;
                            }
                        }
                        splits.push(if ok { (la, lb) } else { (NIL, NIL) });
                        b = (b + vlen - 1) % vlen;
                        a = (a + 1) % vlen;
                    }
                    for (la, lb) in splits {
                        if la != NIL {
                            let (f_new, l_new) = bm.face_split(face, la, lb, None, false);
                            if f_new != NIL {
                                let e = bm.l[l_new].e;
                                bm.eo_enable(e, ELE_INNER);
                            }
                        }
                    }
                }
                None => {}
                Some(pat) => {
                    let loops = bm.face_loops(face);
                    let len = loops.len();
                    let mut a = 0usize;
                    for (j, &l) in loops.iter().enumerate() {
                        if bm.l[l].v == fd.start {
                            a = j + 1;
                            break;
                        }
                    }
                    let mut verts = vec![NIL; len];
                    for (j, &l) in loops.iter().enumerate() {
                        let b = (j + len - a % len) % len;
                        verts[b] = bm.l[l].v;
                    }
                    let n = numcuts;
                    match pat.fill {
                        Fill::Quad1Edge => quad_1edge_split(bm, &verts, n),
                        Fill::Quad2EdgePath => quad_2edge_split_path(bm, &verts, n),
                        Fill::Quad2EdgeInnerVert => quad_2edge_split_innervert(bm, &p, &verts, n),
                        Fill::Quad2EdgeFan => quad_2edge_split_fan(bm, &verts, n),
                        Fill::Quad3Edge => quad_3edge_split(bm, &verts, n),
                        Fill::Quad4Edge => quad_4edge_subdivide(bm, &p, &verts, n),
                        Fill::Tri1Edge => tri_1edge_split(bm, &verts, n),
                        Fill::Tri3Edge => tri_3edge_subdivide(bm, &p, &verts, n),
                    }
                }
            }
        }

        // Vertex creases are not interpolated (#154814).
        if let Some(li) = bm.vdata.find(&Role::Attr("crease_vert".into(), crate::topomesh::AttrType::Float)) {
            for v in bm.verts() {
                if bm.vo_test(v, ELE_INNER) {
                    bm.vdata.layers[li].set(v, &[0f32.to_bits()]);
                }
            }
        }
        tmp_apply(bm, &p);
        SubdOut { geom_inner: flagged(bm, ELE_INNER), geom_split: flagged(bm, ELE_SPLIT), geom: flagged(bm, ELE_INNER | ELE_SPLIT | SUBD_SPLIT) }
    })
}

fn out_geom(g: &[(char, u32)]) -> Value {
    Value::Array(g.iter().map(|&(k, s)| json!({ k.to_string(): s })).collect())
}

pub fn op_subdivide_edges(bm: &mut BMesh, args: &Value) -> Result<Value, String> {
    let edges = arg_edges(bm, args, "edges");
    if arg_f32(args, "fractal", 0.0) != 0.0 {
        return Err("subdivide_edges: fractal is not ported to hcsmith yet".into());
    }
    let smooth_falloff = match args.get("smooth_falloff") {
        Some(Value::Number(n)) => n.as_i64().unwrap_or(0) as i32,
        Some(Value::String(s)) => match s.as_str() {
            "SMOOTH" => 0,
            "SPHERE" => 1,
            "ROOT" => 2,
            "SHARP" => 3,
            "LINEAR" => 4,
            "INVERSE_SQUARE" => 7,
            s => return Err(format!("subdivide_edges: smooth_falloff '{s}' not in ('SMOOTH', 'SPHERE', 'ROOT', 'SHARP', 'LINEAR', 'INVERSE_SQUARE')")),
        },
        // bmo_op_slots_init: the first item of the enum list (SMOOTH).
        _ => 0,
    };
    let sm = Smooth { smooth: arg_f32(args, "smooth", 0.0), smooth_falloff, use_smooth_even: arg_bool(args, "use_smooth_even", false), use_sphere: arg_bool(args, "use_sphere", false) };
    if args.get("custom_patterns").map(|v| !v.is_null()).unwrap_or(false) {
        return Err("subdivide_edges: custom_patterns is not supported".into());
    }
    let corner = match args.get("quad_corner_type") {
        Some(Value::Number(n)) => match n.as_i64().unwrap_or(0) {
            0 => Corner::InnerVert,
            1 => Corner::Path,
            2 => Corner::Fan,
            3 => Corner::StraightCut,
            x => return Err(format!("subdivide_edges: quad_corner_type {x} not in (0, 1, 2, 3)")),
        },
        Some(Value::String(s)) => match s.as_str() {
            "INNER_VERT" => Corner::InnerVert,
            "PATH" => Corner::Path,
            "FAN" => Corner::Fan,
            "STRAIGHT_CUT" => Corner::StraightCut,
            s => return Err(format!("subdivide_edges: quad_corner_type '{s}' not in ('STRAIGHT_CUT', 'INNER_VERT', 'PATH', 'FAN')")),
        },
        // bmo_op_slots_init: an enum slot starts at the first item of its list (STRAIGHT_CUT).
        _ => Corner::StraightCut,
    };
    let cuts = args.get("cuts").and_then(Value::as_i64).unwrap_or(0).max(0) as usize;
    let mut percents = HashMap::new();
    if let Some(m) = args.get("edge_percents").and_then(|v| v.get("__map__")).and_then(Value::as_array) {
        for kv in m {
            if let (Some(e), Some(f)) = (kv.get(0).and_then(|k| k.get("e")).and_then(Value::as_u64), kv.get(1).and_then(Value::as_f64)) {
                percents.insert(e as u32, f as f32);
            }
        }
    }
    let r = subdivide_edges(bm, &edges, cuts, corner, arg_bool(args, "use_single_edge", false), arg_bool(args, "use_grid_fill", false), arg_bool(args, "use_only_quads", false), percents, sm);
    Ok(json!({ "geom_inner": out_geom(&r.geom_inner), "geom_split": out_geom(&r.geom_split), "geom": out_geom(&r.geom) }))
}
