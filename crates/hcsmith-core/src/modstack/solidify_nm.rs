//! SOLIDIFY modifier, mode NON_MANIFOLD ("Complex"): port of Blender 5.2
//! `MOD_solidify_nonmanifold.cc` (`MOD_solidify_nonmanifold_modifyMesh`).
//!
//! The pointers of the Blender code are indices here: a face side is `2 * face + reversed` in
//! `fs`, a `NewEdgeRef` is an index in `er`, the shared `OldEdgeFaceRef` items are indices in
//! `refs`, an edge list (`NewEdgeRef **`) is an index in `lists`, and an `EdgeGroup *` is the pair
//! (vertex, group index) in `ovg`. The fixed-size group arrays keep their invalid end item.
//! GPL-2.0-or-later (Blender Foundation); see THIRD_PARTY.md.

use super::msc_common::*;
use crate::topomesh::{AttrDomain, TopoMesh};
use crate::{Error, Result};
use serde_json::Value;
use std::f64::consts::PI;

const EMPTY: u32 = u32::MAX;

/// `project_v3_v3`: remove the `a` part of `r`; returns the dot product.
fn project_v3_v3(r: &mut [f32; 3], a: [f32; 3]) -> f32 {
    let d = dot3(*r, a);
    r[0] -= a[0] * d;
    r[1] -= a[1] * d;
    r[2] -= a[2] * d;
    d
}

fn angle_signed_on_axis_normalized_v3v3_v3(n: [f32; 3], ref_n: [f32; 3], axis: [f32; 3]) -> f32 {
    let mut d = dot3(n, ref_n);
    if d < -1.0 {
        d = -1.0;
    } else if d > 1.0 {
        d = 1.0;
    }
    let mut angle = d.acos();
    let cross = cross3(n, ref_n);
    if dot3(cross, axis) >= 0.0 {
        angle = (2.0 * PI - angle as f64) as f32;
    }
    angle
}

#[inline]
fn min_ff(a: f32, b: f32) -> f32 {
    if a < b {
        a
    } else {
        b
    }
}
#[inline]
fn max_ff(a: f32, b: f32) -> f32 {
    if a > b {
        a
    } else {
        b
    }
}
#[inline]
fn clamp_f(v: f32, lo: f32, hi: f32) -> f32 {
    if v > hi {
        hi
    } else if v < lo {
        lo
    } else {
        v
    }
}
fn clamp_nonzero(value: f32, epsilon: f32) -> f32 {
    if value < 0.0 {
        return min_ff(value, -epsilon);
    }
    max_ff(value, epsilon)
}
#[inline]
fn xyz(p: [f32; 4]) -> [f32; 3] {
    [p[0], p[1], p[2]]
}

/// `angle_v3v3v3`.
fn angle_v3v3v3(a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> f32 {
    let v1 = normalized_v3(sub3(b, a));
    let v2 = normalized_v3(sub3(b, c));
    angle_normalized_v3v3(v1, v2)
}

/// `invert_m3` (adjoint / determinant; the adjoint stays when the determinant is zero).
fn invert_m3(m: &mut [[f32; 3]; 3]) {
    let (m00, m01, m02) = (m[0][0], m[0][1], m[0][2]);
    let (m10, m11, m12) = (m[1][0], m[1][1], m[1][2]);
    let (m20, m21, m22) = (m[2][0], m[2][1], m[2][2]);
    let mut r = [[0f32; 3]; 3];
    r[0][0] = m11 * m22 - m12 * m21;
    r[0][1] = -m01 * m22 + m02 * m21;
    r[0][2] = m01 * m12 - m02 * m11;
    r[1][0] = -m10 * m22 + m12 * m20;
    r[1][1] = m00 * m22 - m02 * m20;
    r[1][2] = -m00 * m12 + m02 * m10;
    r[2][0] = m10 * m21 - m11 * m20;
    r[2][1] = -m00 * m21 + m01 * m20;
    r[2][2] = m00 * m11 - m01 * m10;
    let mut det = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[1][0] * (m[0][1] * m[2][2] - m[0][2] * m[2][1])
        + m[2][0] * (m[0][1] * m[1][2] - m[0][2] * m[1][1]);
    if det != 0.0 {
        det = 1.0 / det;
        for row in r.iter_mut() {
            for x in row.iter_mut() {
                *x *= det;
            }
        }
    }
    *m = r;
}

/// `mul_v3_m3v3` (column-major `M`).
fn mul_v3_m3v3(m: &[[f32; 3]; 3], t: [f32; 3]) -> [f32; 3] {
    [
        m[0][0] * t[0] + m[1][0] * t[1] + m[2][0] * t[2],
        m[0][1] * t[0] + m[1][1] * t[1] + m[2][1] * t[2],
        m[0][2] * t[0] + m[1][2] * t[1] + m[2][2] * t[2],
    ]
}

struct NewFaceRef {
    start: usize,
    len: usize,
    index: u32,
    reversed: bool,
    link_edges: Vec<Option<usize>>,
}

struct OldEdgeFaceRef {
    faces: Vec<u32>,
    faces_len: usize,
    faces_reversed: Vec<bool>,
    used: u32,
}

struct OldVertEdgeRef {
    edges: Vec<u32>,
    edges_len: usize,
}

type GroupRef = (usize, usize);

struct NewEdgeRef {
    old_edge: u32,
    faces: [Option<usize>; 2],
    link: [Option<GroupRef>; 2],
    angle: f32,
    new_edge: u32,
}

#[derive(Clone, Default)]
struct EdgeGroup {
    valid: bool,
    edges: Vec<usize>,
    open_face_edge: u32,
    is_orig_closed: bool,
    is_even_split: bool,
    split: u32,
    is_singularity: bool,
    topo_group: u32,
    co: [f32; 3],
    no: [f32; 3],
    new_vert: u32,
}

impl EdgeGroup {
    fn new(edges: Vec<usize>, is_orig_closed: bool, is_even_split: bool, split: u32, topo_group: u32) -> Self {
        EdgeGroup { valid: true, edges, open_face_edge: EMPTY, is_orig_closed, is_even_split, split, is_singularity: false, topo_group, co: [0.0; 3], no: [0.0; 3], new_vert: EMPTY }
    }
}

#[inline]
fn gvalid(gs: &[EdgeGroup], k: usize) -> bool {
    k < gs.len() && gs[k].valid
}

/// Write `g` at `k`; the array keeps an invalid item after the last write.
fn gset(gs: &mut Vec<EdgeGroup>, k: usize, g: EdgeGroup) {
    if gs.len() < k + 2 {
        gs.resize(k + 2, EdgeGroup::default());
    }
    gs[k] = g;
}

/// `memmove(gs + dst, gs + src, count)` with `dst > src`.
fn gmove(gs: &mut Vec<EdgeGroup>, dst: usize, src: usize, count: usize) {
    if count == 0 {
        return;
    }
    if gs.len() < dst + count + 1 {
        gs.resize(dst + count + 1, EdgeGroup::default());
    }
    for k in (0..count).rev() {
        gs[dst + k] = gs[src + k].clone();
    }
}

fn grp(ovg: &[Option<Vec<EdgeGroup>>], l: Option<GroupRef>) -> Result<&EdgeGroup> {
    let (v, g) = l.ok_or_else(|| Error::msg("SOLIDIFY modifier (NON_MANIFOLD): an edge has no edge group"))?;
    ovg[v].as_ref().and_then(|gs| gs.get(g)).ok_or_else(|| Error::msg("SOLIDIFY modifier (NON_MANIFOLD): bad edge group"))
}

#[inline]
fn put<T: Clone + Default>(v: &mut Vec<T>, i: usize, x: T) {
    if i >= v.len() {
        v.resize(i + 1, T::default());
    }
    v[i] = x;
}

/// `MOD_solidify_nonmanifold_modifyMesh` on `m`. `args`: the RNA properties of SolidifyModifier
/// and `totcol` (the material slot count of the object).
pub fn eval(m: &TopoMesh, args: &Value) -> Result<TopoMesh> {
    let verts_num = m.verts_len();
    let edges_num = m.edges.len();
    let faces_num = m.faces_len();

    if faces_num == 0 && verts_num != 0 {
        return Ok(m.clone());
    }

    // Material offsets only with 2 or more materials (`ob->totcol`, a short).
    let totcol = i32_arg(args, "totcol", m.materials.len() as i32) as i16;
    let mat_nrs: i16 = if totcol > 1 { totcol } else { 1 };
    let mat_nr_max = (mat_nrs - 1) as i32;
    let mat_ofs: i32 = if mat_nrs > 1 { i32_arg(args, "material_offset", 0) as i16 as i32 } else { 0 };
    let mat_ofs_rim: i32 = if mat_nrs > 1 { i32_arg(args, "material_offset_rim", 0) as i16 as i32 } else { 0 };

    // DNA fields (RNA name -> DNA name: thickness -> offset, offset -> offset_fac, ...).
    let s_offset = f32_arg(args, "thickness", 0.01);
    let s_offset_fac = f32_arg(args, "offset", -1.0);
    let s_offset_clamp = f32_arg(args, "thickness_clamp", 0.0);
    let ofs_front = (s_offset_fac + 1.0) * 0.5 * s_offset;
    let ofs_back = ofs_front - s_offset * s_offset_fac;
    let ofs_front_clamped = clamp_nonzero(ofs_front, 1e-5);
    let ofs_back_clamped = clamp_nonzero(ofs_back, 1e-5);
    let offset_fac_vg = f32_arg(args, "thickness_vertex_group", 0.0);
    let offset_fac_vg_inv = 1.0 - offset_fac_vg;
    let offset = s_offset.abs() * s_offset_clamp;
    let do_angle_clamp = bool_arg(args, "use_thickness_angle_clamp", false);
    let do_flip = bool_arg(args, "use_flip_normals", false) == (s_offset > 0.0);
    let flag_rim = bool_arg(args, "use_rim", true);
    let do_rim = flag_rim;
    let do_shell = !(flag_rim && bool_arg(args, "use_rim_only", false));
    let do_clamp = s_offset_clamp != 0.0;
    let bevel_convex = f32_arg(args, "bevel_convex", 0.0);
    let defgrp_invert = bool_arg(args, "invert_vertex_group", false);
    let shell_defgrp_index = defgroup_index(m, str_arg(args, "shell_vertex_group", ""));
    let rim_defgrp_index = defgroup_index(m, str_arg(args, "rim_vertex_group", ""));
    let (dvert, defgrp_index) = get_vgroup(m, str_arg(args, "vertex_group", ""));
    let do_flat_faces = dvert.is_some() && bool_arg(args, "use_flat_faces", false);
    // nonmanifold_offset_mode: FIXED 0, EVEN 1, CONSTRAINTS 2.
    let offset_mode = match str_arg(args, "nonmanifold_thickness_mode", "CONSTRAINTS") {
        "FIXED" => 0,
        "EVEN" => 1,
        "CONSTRAINTS" => 2,
        o => return Err(Error::msg(format!("SOLIDIFY modifier: bad nonmanifold_thickness_mode '{o}'"))),
    };
    // nonmanifold_boundary_mode: NONE 0, ROUND 1, FLAT 2.
    let boundary_mode = match str_arg(args, "nonmanifold_boundary_mode", "NONE") {
        "NONE" => 0,
        "ROUND" => 1,
        "FLAT" => 2,
        o => return Err(Error::msg(format!("SOLIDIFY modifier: bad nonmanifold_boundary_mode '{o}'"))),
    };
    let merge_tolerance = f32_arg(args, "nonmanifold_merge_threshold", 1.0e-4);

    let orig_vert_positions = &m.positions;
    let orig_edges = &m.edges;
    let ocv = &m.corner_verts;
    let oce = &m.corner_edges;

    let find_f32 = |name: &str, d: AttrDomain| -> Option<Vec<f32>> { m.attrs.iter().find(|a| a.name == name && a.domain == d).map(|a| a.get_f64().into_iter().map(|x| x as f32).collect()) };
    let orig_vert_bweight = find_f32("bevel_weight_vert", AttrDomain::Point);
    let orig_edge_bweight = find_f32("bevel_weight_edge", AttrDomain::Edge);
    let orig_edge_crease = find_f32("crease_edge", AttrDomain::Edge);
    let vertex_crease = find_f32("crease_vert", AttrDomain::Point);
    let has_mat = m.material_index.len() == faces_num && faces_num > 0;
    let src_mat = |f: usize| -> i32 {
        if has_mat {
            m.material_index[f]
        } else {
            0
        }
    };

    let mut new_verts_num: i64 = 0;
    let mut new_edges_num: i64 = 0;
    let mut new_loops_num: i64 = 0;
    let mut new_faces_num: i64 = 0;

    // Face normals (changed below for faces without area).
    let mut face_nors: Vec<[f32; 3]> = (0..faces_num).map(|f| m.face_normal_true(f)).collect();
    let mut null_faces = vec![false; faces_num];
    let mut largest_ngon = 3usize;
    let mut fs: Vec<NewFaceRef> = Vec::with_capacity(faces_num * 2);
    for i in 0..faces_num {
        let face = m.face(i);
        if dot3(face_nors[i], face_nors[i]) < 0.5 {
            let edge = orig_edges[oce[face.start] as usize];
            let edgedir = sub3(orig_vert_positions[edge[1] as usize], orig_vert_positions[edge[0] as usize]);
            if edgedir[2].abs() < edgedir[1].abs() {
                face_nors[i][2] = 1.0;
            } else {
                face_nors[i][1] = 1.0;
            }
            if offset_mode == 2 {
                null_faces[i] = true;
            }
        }
        for reversed in [false, true] {
            fs.push(NewFaceRef { start: face.start, len: face.len(), index: i as u32, reversed, link_edges: vec![None; face.len()] });
        }
        if face.len() > largest_ngon {
            largest_ngon = face.len();
        }
        if do_shell {
            new_faces_num += 2;
            new_loops_num += face.len() as i64 * 2;
        }
    }

    let mut edge_adj_faces_len = vec![0u32; edges_num];
    for i in 0..faces_num {
        for c in m.face(i) {
            edge_adj_faces_len[oce[c] as usize] += 1;
        }
    }

    let mut orig_edge_data_arr: Vec<Option<usize>> = vec![None; edges_num];
    let mut lists: Vec<Vec<usize>> = Vec::new();
    let mut er: Vec<NewEdgeRef> = Vec::new();
    let mut orig_edge_lengths = vec![0f32; edges_num];
    let mut vm: Vec<u32> = (0..verts_num as u32).collect();
    let mut has_singularities = false;
    let mut vert_adj_edges: Vec<Option<OldVertEdgeRef>> = (0..verts_num).map(|_| None).collect();
    let mut orig_mvert_co: Vec<[f32; 3]> = orig_vert_positions.clone();

    // Create edge to #NewEdgeRef map.
    {
        let mut refs: Vec<OldEdgeFaceRef> = Vec::new();
        let mut edge_adj_faces: Vec<Option<usize>> = vec![None; edges_num];
        for i in 0..faces_num {
            for corner in m.face(i) {
                let vert = ocv[corner];
                let edge = oce[corner] as usize;
                let reversed = orig_edges[edge][1] != vert;
                match edge_adj_faces[edge] {
                    None => {
                        let len = edge_adj_faces_len[edge] as usize;
                        let mut faces = vec![EMPTY; len];
                        let mut faces_reversed = vec![false; len];
                        faces[0] = i as u32;
                        faces_reversed[0] = reversed;
                        refs.push(OldEdgeFaceRef { faces, faces_len: len, faces_reversed, used: 1 });
                        edge_adj_faces[edge] = Some(refs.len() - 1);
                    }
                    Some(r) => {
                        let r = &mut refs[r];
                        for k in 1..r.faces_len {
                            if r.faces[k] == EMPTY {
                                r.faces[k] = i as u32;
                                r.faces_reversed[k] = reversed;
                                break;
                            }
                        }
                    }
                }
            }
        }

        let mut vert_adj_edges_len = vec![0u32; verts_num];

        // Calculate edge lengths and len vert_adj edges.
        {
            let mut face_singularity = vec![false; faces_num];
            let merge_tolerance_sqr = merge_tolerance * merge_tolerance;
            let mut combined_verts = vec![0u32; verts_num];

            for i in 0..edges_num {
                let edge = orig_edges[i];
                if edge_adj_faces_len[i] > 0 {
                    let mut v1 = vm[edge[0] as usize];
                    let mut v2 = vm[edge[1] as usize];
                    if v1 == v2 {
                        continue;
                    }
                    if v2 < v1 {
                        std::mem::swap(&mut v1, &mut v2);
                    }
                    let mut edgedir = sub3(orig_mvert_co[v2 as usize], orig_mvert_co[v1 as usize]);
                    orig_edge_lengths[i] = dot3(edgedir, edgedir);

                    if orig_edge_lengths[i] <= merge_tolerance_sqr {
                        let elem = |x: u32| x == v1 || x == v2;
                        let mut can_merge = true;
                        let mut k = 0;
                        while k < edges_num && can_merge {
                            if k != i && edge_adj_faces_len[k] > 0 && (elem(vm[orig_edges[k][0] as usize]) != elem(vm[orig_edges[k][1] as usize])) {
                                let rk = edge_adj_faces[k].unwrap();
                                let mut j = 0;
                                while j < refs[rk].faces_len && can_merge {
                                    let face = m.face(refs[rk].faces[j] as usize);
                                    let fsize = face.len() as i32;
                                    let mut changes = 0u32;
                                    let mut has_multiple_unique_others = false;
                                    let mut unique_other_vert = EMPTY;
                                    let mut cur = fsize - 1;
                                    let mut next = 0;
                                    while next < fsize && changes <= 2 {
                                        let cur_v = vm[ocv[face.start + cur as usize] as usize];
                                        let next_v = vm[ocv[face.start + next as usize] as usize];
                                        changes += (elem(cur_v) != elem(next_v)) as u32;
                                        if !elem(cur_v) {
                                            if unique_other_vert == EMPTY {
                                                unique_other_vert = cur_v;
                                            } else if unique_other_vert != cur_v {
                                                has_multiple_unique_others = true;
                                            }
                                        }
                                        cur = next;
                                        next += 1;
                                    }
                                    can_merge = can_merge && changes <= 2 && !(changes == 2 && !has_multiple_unique_others);
                                    j += 1;
                                }
                            }
                            k += 1;
                        }

                        if !can_merge {
                            orig_edge_lengths[i] = 0.0;
                            vert_adj_edges_len[v1 as usize] += 1;
                            vert_adj_edges_len[v2 as usize] += 1;
                            continue;
                        }

                        edgedir = mul3(edgedir, (combined_verts[v2 as usize] + 1) as f32 / (combined_verts[v1 as usize] + combined_verts[v2 as usize] + 2) as f32);
                        orig_mvert_co[v1 as usize] = add3(orig_mvert_co[v1 as usize], edgedir);
                        for j in v2 as usize..verts_num {
                            if vm[j] == v2 {
                                vm[j] = v1;
                            }
                        }
                        vert_adj_edges_len[v1 as usize] += vert_adj_edges_len[v2 as usize];
                        vert_adj_edges_len[v2 as usize] = 0;
                        combined_verts[v1 as usize] += combined_verts[v2 as usize] + 1;

                        if do_shell {
                            new_loops_num -= edge_adj_faces_len[i] as i64 * 2;
                        }
                        edge_adj_faces_len[i] = 0;
                        edge_adj_faces[i] = None;
                    } else {
                        orig_edge_lengths[i] = orig_edge_lengths[i].sqrt();
                        vert_adj_edges_len[v1 as usize] += 1;
                        vert_adj_edges_len[v2 as usize] += 1;
                    }
                }
            }
            // Remove zero faces in a second pass.
            for i in 0..edges_num {
                let edge = orig_edges[i];
                let v1 = vm[edge[0] as usize];
                let v2 = vm[edge[1] as usize];
                if v1 == v2 {
                    if let Some(ri) = edge_adj_faces[i] {
                        for j in 0..refs[ri].faces_len {
                            let face = refs[ri].faces[j] as usize;
                            if !face_singularity[face] {
                                let is_singularity = ocv[m.face(face)].iter().all(|&v| vm[v as usize] == v1);
                                if is_singularity {
                                    face_singularity[face] = true;
                                    if do_shell {
                                        new_faces_num -= 2;
                                    }
                                }
                            }
                        }
                        if do_shell {
                            new_loops_num -= edge_adj_faces_len[i] as i64 * 2;
                        }
                        edge_adj_faces_len[i] = 0;
                        edge_adj_faces[i] = None;
                    }
                }
            }
        }

        // Create vert_adj_edges for verts.
        {
            let mut i = 0;
            while i < edges_num {
                let edge = orig_edges[i];
                if edge_adj_faces_len[i] > 0 {
                    let vs = [vm[edge[0] as usize], vm[edge[1] as usize]];
                    let mut invalid_edge_index: usize = 0;
                    let mut invalid_edge_reversed = false;
                    for j in 0..2 {
                        let vert = vs[j] as usize;
                        let len = vert_adj_edges_len[vert] as usize;
                        if len > 0 {
                            match vert_adj_edges[vert].as_mut() {
                                None => {
                                    let mut adj_edges = vec![EMPTY; len];
                                    adj_edges[0] = i as u32;
                                    vert_adj_edges[vert] = Some(OldVertEdgeRef { edges: adj_edges, edges_len: 1 });
                                }
                                Some(r) => {
                                    let mut k = 0;
                                    while k < len && k <= r.edges_len {
                                        let e = r.edges[k];
                                        if e == EMPTY || k == r.edges_len {
                                            r.edges[k] = i as u32;
                                            r.edges_len += 1;
                                            break;
                                        }
                                        if vm[orig_edges[e as usize][0] as usize] == vs[1 - j] {
                                            invalid_edge_index = e as usize + 1;
                                            invalid_edge_reversed = j == 0;
                                            break;
                                        }
                                        if vm[orig_edges[e as usize][1] as usize] == vs[1 - j] {
                                            invalid_edge_index = e as usize + 1;
                                            invalid_edge_reversed = j == 1;
                                            break;
                                        }
                                        k += 1;
                                    }
                                    if invalid_edge_index != 0 {
                                        if j == 1 {
                                            // Should never actually be executed.
                                            if let Some(r0) = vert_adj_edges[vs[0] as usize].as_mut() {
                                                r0.edges_len -= 1;
                                            }
                                        }
                                        break;
                                    }
                                }
                            }
                        }
                    }
                    // Remove zero faces that are in shape of an edge.
                    if invalid_edge_index != 0 {
                        let a = invalid_edge_index - 1; // `i` in Blender
                        let b = i; // `invalid_edge_index` in Blender
                        let ia = edge_adj_faces[a].ok_or_else(|| Error::msg("SOLIDIFY modifier (NON_MANIFOLD): no faces at a merged edge"))?;
                        let ib = edge_adj_faces[b].ok_or_else(|| Error::msg("SOLIDIFY modifier (NON_MANIFOLD): no faces at a merged edge"))?;
                        let mut j = 0i64;
                        for k in 0..refs[ia].faces_len {
                            for l in 0..refs[ib].faces_len {
                                if refs[ia].faces[k] == refs[ib].faces[l] && refs[ia].faces[k] != EMPTY {
                                    refs[ia].faces[k] = EMPTY;
                                    refs[ib].faces[l] = EMPTY;
                                    j += 1;
                                }
                            }
                        }
                        if do_shell {
                            new_faces_num -= 2 * j;
                            new_loops_num -= 4 * j;
                        }
                        let len = (refs[ia].faces_len as i64 + refs[ib].faces_len as i64 - 2 * j) as usize;
                        let mut adj_faces = Vec::with_capacity(len);
                        let mut adj_faces_loops_reversed = Vec::with_capacity(len);
                        for k in 0..refs[ia].faces_len {
                            if refs[ia].faces[k] != EMPTY {
                                adj_faces.push(refs[ia].faces[k]);
                                adj_faces_loops_reversed.push(refs[ia].faces_reversed[k]);
                            }
                        }
                        for k in 0..refs[ib].faces_len {
                            if refs[ib].faces[k] != EMPTY {
                                adj_faces.push(refs[ib].faces[k]);
                                adj_faces_loops_reversed.push(invalid_edge_reversed != refs[ib].faces_reversed[k]);
                            }
                        }
                        edge_adj_faces_len[b] = 0;
                        edge_adj_faces_len[a] = len as u32;
                        let used_b = refs[ib].used;
                        let ra = &mut refs[ia];
                        ra.faces_len = adj_faces.len();
                        ra.faces = adj_faces;
                        ra.faces_reversed = adj_faces_loops_reversed;
                        ra.used += used_b;
                        edge_adj_faces[b] = Some(ia);
                    }
                }
                i += 1;
            }
        }

        // Filter duplicate faces.
        for i in 0..edges_num {
            if edge_adj_faces_len[i] > 0 {
                let af = edge_adj_faces[i].unwrap();
                let mut adj_len = refs[af].faces_len;
                if adj_len > 1 {
                    let mut j = 0;
                    while j < adj_len {
                        let face = refs[af].faces[j] as usize;
                        let jr = m.face(face);
                        let j_loopstart = jr.start;
                        let totloop = jr.len();
                        let j_first_v = vm[ocv[j_loopstart] as usize];
                        let mut k = j + 1;
                        while k < adj_len {
                            let kr = m.face(refs[af].faces[k] as usize);
                            if kr.len() != totloop {
                                k += 1;
                                continue;
                            }
                            let k_loopstart = kr.start;
                            let mut l = 0;
                            while l < totloop && vm[ocv[k_loopstart + l] as usize] != j_first_v {
                                l += 1;
                            }
                            if l == totloop {
                                k += 1;
                                continue;
                            }
                            let reversed = refs[af].faces_reversed[j] != refs[af].faces_reversed[k];
                            let count_dir: i64 = if reversed { -1 } else { 1 };
                            let mut has_diff = false;
                            let mut mm = 0;
                            let mut n = (l + totloop) as i64;
                            while mm < totloop && !has_diff {
                                let vert = ocv[j_loopstart + mm] as usize;
                                has_diff = has_diff || vm[vert] != vm[ocv[k_loopstart + (n % totloop as i64) as usize] as usize];
                                mm += 1;
                                n += count_dir;
                            }
                            if !has_diff {
                                let mut del_loops = 0i64;
                                for mm in 0..totloop {
                                    let e = oce[j_loopstart + mm] as usize;
                                    if let Some(ea) = edge_adj_faces[e] {
                                        let mut face_index = j;
                                        let faces_len = refs[ea].faces_len;
                                        if ea != af {
                                            face_index = 0;
                                            while face_index < faces_len && refs[ea].faces[face_index] != face as u32 {
                                                face_index += 1;
                                            }
                                            if face_index == faces_len {
                                                continue;
                                            }
                                        } else {
                                            adj_len -= 1;
                                        }
                                        let r = &mut refs[ea];
                                        r.faces.copy_within(face_index + 1..faces_len, face_index);
                                        r.faces_reversed.copy_within(face_index + 1..faces_len, face_index);
                                        r.faces_len -= 1;
                                        if edge_adj_faces_len[e] > 0 {
                                            edge_adj_faces_len[e] -= 1;
                                            if edge_adj_faces_len[e] == 0 {
                                                refs[ea].used = refs[ea].used.wrapping_sub(1);
                                                edge_adj_faces[e] = None;
                                            }
                                        } else if refs[ea].used > 1 {
                                            for n in 0..edges_num {
                                                if edge_adj_faces[n] == Some(ea) && edge_adj_faces_len[n] > 0 {
                                                    edge_adj_faces_len[n] -= 1;
                                                    if edge_adj_faces_len[n] == 0 {
                                                        refs[ea].used = refs[ea].used.wrapping_sub(1);
                                                        edge_adj_faces[n] = None;
                                                    }
                                                    break;
                                                }
                                            }
                                        }
                                        del_loops += 1;
                                    }
                                }
                                if do_shell {
                                    new_faces_num -= 2;
                                    new_loops_num -= 2 * del_loops;
                                }
                                break;
                            }
                            k += 1;
                        }
                        j += 1;
                    }
                }
            }
        }

        // Create #NewEdgeRef array.
        for i in 0..edges_num {
            let edge = orig_edges[i];
            let v1 = vm[edge[0] as usize] as usize;
            let v2 = vm[edge[1] as usize] as usize;
            if edge_adj_faces_len[i] > 0 {
                let mut edgedir;
                if orig_edge_lengths[i] > f32::EPSILON {
                    edgedir = mul3(sub3(orig_mvert_co[v2], orig_mvert_co[v1]), 1.0 / orig_edge_lengths[i]);
                } else {
                    // Smart fallback.
                    let pos = orig_mvert_co[v2];
                    let mut v_dir = [[0f32; 3]; 2];
                    for (side, v) in [v1, v2].into_iter().enumerate() {
                        let link = vert_adj_edges[v].as_ref().ok_or_else(|| Error::msg("SOLIDIFY modifier (NON_MANIFOLD): no edges at a vertex"))?;
                        for j in 0..link.edges_len {
                            let e = link.edges[j] as usize;
                            if edge_adj_faces_len[e] > 0 && e != i {
                                let oe = orig_edges[e];
                                let other_v = vm[(if vm[oe[0] as usize] as usize == v { oe[1] } else { oe[0] }) as usize] as usize;
                                let d = sub3(orig_mvert_co[other_v], pos);
                                v_dir[side] = add3(v_dir[side], d);
                            }
                        }
                    }
                    edgedir = sub3(v_dir[1], v_dir[0]);
                    let len = normalize_v3(&mut edgedir);
                    if len == 0.0 {
                        edgedir = [0.0, 0.0, 1.0];
                    }
                }

                let af = edge_adj_faces[i].unwrap();
                let adj_len = refs[af].faces_len;
                let new_edges_len;
                let mut sorted: Vec<(f32, usize)> = vec![(0.0, 0); adj_len.max(1)];
                if adj_len > 1 {
                    new_edges_len = adj_len;
                    let mut ref_nor = [0f32; 3];
                    for j in 0..adj_len {
                        let reverse = refs[af].faces_reversed[j];
                        let face_i = refs[af].faces[j] as usize;
                        let fnn = face_nors[face_i];
                        let mut nor = if reverse { [-fnn[0], -fnn[1], -fnn[2]] } else { fnn };
                        let mut d = 1.0f32;
                        if m.face(face_i).len() > 3 {
                            d = project_v3_v3(&mut nor, edgedir);
                            if d != 0.0 {
                                d = normalize_v3(&mut nor);
                            } else {
                                d = 1.0;
                            }
                        }
                        if d == 0.0 {
                            sorted[j].0 = 0.0;
                        } else if j == 0 {
                            ref_nor = nor;
                            sorted[j].0 = 0.0;
                        } else {
                            let angle = angle_signed_on_axis_normalized_v3v3_v3(nor, ref_nor, edgedir);
                            sorted[j].0 = -angle;
                        }
                        sorted[j].1 = face_i * 2 + reverse as usize;
                    }
                    // qsort with `comp_float_int_pair` (glibc: a stable merge sort).
                    sorted.sort_by(|x, y| ((x.0 > y.0) as i32 - (x.0 < y.0) as i32).cmp(&0));
                } else {
                    new_edges_len = 2;
                    sorted[0].1 = refs[af].faces[0] as usize * 2 + refs[af].faces_reversed[0] as usize;
                    if do_rim {
                        new_loops_num += 2;
                        new_faces_num += 1;
                    }
                }

                let list_id = lists.len();
                lists.push(Vec::with_capacity(new_edges_len));
                for j in 0..new_edges_len {
                    let (faces, angle) = if adj_len > 1 {
                        let next_j = if j + 1 == adj_len { 0 } else { j + 1 };
                        let mut angle = sorted[next_j].0 - sorted[j].0;
                        if angle < 0.0 {
                            angle = (angle as f64 + 2.0 * PI) as f32;
                        }
                        ([Some(sorted[j].1), Some(sorted[next_j].1 ^ 1)], angle)
                    } else {
                        let s = sorted[0].1;
                        ([Some(if fs[s].reversed { s - j } else { s + j }), None], 0.0)
                    };
                    let new_edge = if do_shell || (adj_len == 1 && do_rim) { 0 } else { EMPTY };
                    let eid = er.len();
                    er.push(NewEdgeRef { old_edge: i as u32, faces, link: [None, None], angle, new_edge });
                    lists[list_id].push(eid);
                    for f in faces.into_iter().flatten() {
                        let (start, len) = (fs[f].start, fs[f].len);
                        for l in 0..len {
                            let edge = oce[start + l] as usize;
                            if edge_adj_faces[edge] == edge_adj_faces[i] {
                                if edge != i && orig_edge_data_arr[edge].is_none() {
                                    orig_edge_data_arr[edge] = Some(list_id);
                                }
                                fs[f].link_edges[l] = Some(eid);
                                break;
                            }
                        }
                    }
                }
                orig_edge_data_arr[i] = Some(list_id);
                if do_shell || (adj_len == 1 && do_rim) {
                    new_edges_num += new_edges_len as i64;
                }
            }
        }
    }

    // Create sorted edge groups for every vert.
    let mut ovg: Vec<Option<Vec<EdgeGroup>>> = (0..verts_num).map(|_| None).collect();
    for i in 0..verts_num {
        let Some(adj) = vert_adj_edges[i].as_ref() else { continue };
        if adj.edges_len < 2 {
            continue;
        }
        let mut eg_index: i64 = -1;
        let mut contains_long_groups = false;
        let mut topo_groups: u32 = 0;
        let mut gs: Vec<EdgeGroup>;

        // Initial sorted creation.
        {
            let mut unassigned: Vec<Option<usize>> = Vec::new();
            for j in 0..adj.edges_len {
                if let Some(l) = orig_edge_data_arr[adj.edges[j] as usize] {
                    unassigned.extend(lists[l].iter().map(|&e| Some(e)));
                }
            }
            let unassigned_len = unassigned.len();
            let edge_groups_len = unassigned_len / 2;
            gs = vec![EdgeGroup::default(); edge_groups_len + 1];

            let mut assigned_edges_len = 0;
            let mut found_edge_index = 0usize;
            let mut eg_track_faces: [Option<usize>; 2] = [None, None];
            let mut last_open_edge_track: Option<usize> = None;

            while assigned_edges_len < unassigned_len {
                let mut found_edge: Option<usize> = None;
                let mut insert_at_start = false;
                if eg_index >= 0 && gs[eg_index as usize].edges.is_empty() {
                    let eg = eg_index as usize;
                    let mut j = 0;
                    let mut edge: Option<usize> = None;
                    while edge.is_none() && j < unassigned_len {
                        edge = unassigned[j];
                        j += 1;
                        if let (Some(e), Some(lt)) = (edge, last_open_edge_track) {
                            if er[e].faces[0] != Some(lt) || er[e].faces[1].is_some() {
                                edge = None;
                            }
                        }
                    }
                    if edge.is_none() && last_open_edge_track.is_some() {
                        topo_groups += 1;
                        last_open_edge_track = None;
                        gs[eg].topo_group += 1;
                        j = 0;
                        while edge.is_none() && j < unassigned_len {
                            edge = unassigned[j];
                            j += 1;
                        }
                    } else if last_open_edge_track.is_none() && eg_index > 0 {
                        topo_groups += 1;
                        gs[eg].topo_group += 1;
                    }
                    let e = edge.ok_or_else(|| Error::msg("SOLIDIFY modifier (NON_MANIFOLD): no edge for a new edge group"))?;
                    found_edge_index = j - 1;
                    found_edge = Some(e);
                    if last_open_edge_track.is_none() && vm[orig_edges[er[e].old_edge as usize][0] as usize] as usize == i {
                        eg_track_faces = er[e].faces;
                        if er[e].faces[1].is_none() {
                            last_open_edge_track = Some(er[e].faces[0].unwrap() ^ 1);
                        }
                    } else {
                        eg_track_faces = [er[e].faces[1], er[e].faces[0]];
                    }
                } else if eg_index >= 0 {
                    let eg = eg_index as usize;
                    found_edge_index = 0;
                    while found_edge_index < unassigned_len {
                        if let Some(e) = unassigned[found_edge_index] {
                            let ef = er[e].faces;
                            if ef[0] == eg_track_faces[1] {
                                insert_at_start = false;
                                eg_track_faces[1] = ef[1];
                                found_edge = Some(e);
                                if ef[1].is_none() {
                                    gs[eg].is_orig_closed = false;
                                    last_open_edge_track = Some(ef[0].unwrap() ^ 1);
                                }
                                break;
                            }
                            if ef[0] == eg_track_faces[0] {
                                insert_at_start = true;
                                eg_track_faces[0] = ef[1];
                                found_edge = Some(e);
                                if ef[1].is_none() {
                                    gs[eg].is_orig_closed = false;
                                }
                                break;
                            }
                            if ef[1].is_some() {
                                if ef[1] == eg_track_faces[1] {
                                    insert_at_start = false;
                                    eg_track_faces[1] = ef[0];
                                    found_edge = Some(e);
                                    break;
                                }
                                if ef[1] == eg_track_faces[0] {
                                    insert_at_start = true;
                                    eg_track_faces[0] = ef[0];
                                    found_edge = Some(e);
                                    break;
                                }
                            }
                        }
                        found_edge_index += 1;
                    }
                }
                if let Some(fe) = found_edge {
                    unassigned[found_edge_index] = None;
                    assigned_edges_len += 1;
                    let g = &mut gs[eg_index as usize];
                    if insert_at_start {
                        g.edges.insert(0, fe);
                    } else {
                        g.edges.push(fe);
                    }
                    if er[*g.edges.last().unwrap()].faces[1].is_some() {
                        last_open_edge_track = None;
                    }
                    if g.edges.len() > 3 {
                        contains_long_groups = true;
                    }
                } else {
                    // Start the first group, or the next group when the current group is complete.
                    eg_index += 1;
                    gset(&mut gs, eg_index as usize, EdgeGroup::new(Vec::new(), true, false, 0, topo_groups));
                    eg_track_faces = [None, None];
                }
            }
            // `eg_index` is the number of groups from here on.
            eg_index += 1;
            topo_groups += 1;
        }
        let _ = topo_groups;

        // Split of long self intersection groups.
        {
            let mut splits: u32 = 0;
            if contains_long_groups {
                let eg_count = eg_index as usize;
                let mut add_index: usize = 0;
                for j in 0..eg_count {
                    let edges_len = gs[j + add_index].edges.len();
                    if edges_len > 3 {
                        let mut has_doubles = false;
                        let mut doubles = vec![false; edges_len];
                        let g = gs[j + add_index].clone();
                        for k in 0..edges_len {
                            for l in k + 1..edges_len {
                                if er[g.edges[k]].old_edge == er[g.edges[l]].old_edge {
                                    doubles[k] = true;
                                    doubles[l] = true;
                                    has_doubles = true;
                                }
                            }
                        }
                        if has_doubles {
                            let prior_splits = splits;
                            let prior_index = add_index;
                            let mut unique_start: i64 = -1;
                            let mut first_unique_end: i64 = -1;
                            let mut last_split: i64 = -1;
                            let mut first_split: i64 = -1;
                            let mut first_even_split = false;
                            let mut real_k: usize = 0;
                            while real_k < edges_len
                                || (g.is_orig_closed
                                    && ((real_k as i64) <= (if first_unique_end == -1 { 0 } else { first_unique_end }) + edges_len as i64 || first_split != last_split))
                            {
                                let k = real_k % edges_len;
                                if !doubles[k] {
                                    if first_unique_end != -1 && unique_start == -1 {
                                        unique_start = real_k as i64;
                                    }
                                } else if first_unique_end == -1 {
                                    first_unique_end = k as i64;
                                } else if unique_start != -1 {
                                    let split = ((unique_start as usize + real_k + 1) / 2) % edges_len;
                                    let is_even_split = ((unique_start as usize + real_k) & 1) != 0;
                                    if last_split != -1 {
                                        // Override g on first split (no insert).
                                        if prior_splits != splits {
                                            gmove(&mut gs, j + add_index + 1, j + add_index, eg_count - j);
                                            add_index += 1;
                                        }
                                        let ls = last_split as usize;
                                        let edges: Vec<usize> = if ls > split {
                                            let mut e = g.edges[ls..edges_len].to_vec();
                                            e.extend_from_slice(&g.edges[..split]);
                                            e
                                        } else {
                                            g.edges[ls..split].to_vec()
                                        };
                                        let sp = (add_index - prior_index + 1) as u32 + (!g.is_orig_closed) as u32;
                                        gset(&mut gs, j + add_index, EdgeGroup::new(edges, g.is_orig_closed, is_even_split, sp, g.topo_group));
                                        splits += 1;
                                    }
                                    last_split = split as i64;
                                    if first_split == -1 {
                                        first_split = split as i64;
                                        first_even_split = is_even_split;
                                    }
                                    unique_start = -1;
                                }
                                real_k += 1;
                            }
                            if first_split != -1 {
                                if !g.is_orig_closed {
                                    if prior_splits != splits {
                                        gmove(&mut gs, j + prior_index + 1, j + prior_index, eg_count + add_index - (j + prior_index));
                                        gmove(&mut gs, j + add_index + 2, j + add_index + 1, eg_count - j);
                                        add_index += 1;
                                    } else {
                                        gmove(&mut gs, j + add_index + 2, j + add_index + 1, eg_count - j - 1);
                                    }
                                    let fsp = first_split as usize;
                                    gset(&mut gs, j + prior_index, EdgeGroup::new(g.edges[..fsp].to_vec(), g.is_orig_closed, first_even_split, 1, g.topo_group));
                                    add_index += 1;
                                    splits += 1;
                                    let ls = last_split as usize;
                                    let sp = (add_index - prior_index + 1) as u32;
                                    gset(&mut gs, j + add_index, EdgeGroup::new(g.edges[ls..edges_len].to_vec(), g.is_orig_closed, false, sp, g.topo_group));
                                }
                            }
                            if first_unique_end != -1 && prior_splits == splits {
                                has_singularities = true;
                                gs[j + add_index].is_singularity = true;
                            }
                        }
                    }
                }
            }
        }

        // Count new edges, loops, faces and add to link_edge_groups.
        {
            let mut new_verts: i64 = 0;
            let mut contains_open_splits = false;
            let mut open_edges: i64 = 0;
            let mut contains_splits: i64 = 0;
            let mut last_added: u32 = 0;
            let mut first_added: u32 = 0;
            let mut first_set = false;
            let mut gi = 0;
            while gvalid(&gs, gi) {
                for k in 0..gs[gi].edges.len() {
                    let e = gs[gi].edges[k];
                    let flip = (vm[orig_edges[er[e].old_edge as usize][1] as usize] as usize == i) as usize;
                    er[e].link[flip] = Some((i, gi));
                }
                let g = &mut gs[gi];
                let mut added: u32 = 0;
                if do_shell || (do_rim && !g.is_orig_closed) {
                    g.new_vert = new_verts_num as u32;
                    new_verts_num += 1;
                    if do_rim || (do_shell && g.split != 0) {
                        new_verts += 1;
                        contains_splits += (g.split != 0) as i64;
                        contains_open_splits |= g.split != 0 && !g.is_orig_closed;
                        added = g.split;
                    }
                }
                open_edges += (added < last_added) as i64;
                if !first_set {
                    first_set = true;
                    first_added = added;
                }
                last_added = added;
                if !gvalid(&gs, gi + 1) || gs[gi].topo_group != gs[gi + 1].topo_group {
                    if new_verts > 2 {
                        new_faces_num += 1;
                        new_edges_num += new_verts;
                        open_edges += (first_added < last_added) as i64;
                        open_edges -= (open_edges != 0 && !contains_open_splits) as i64;
                        if do_shell && do_rim {
                            new_loops_num += new_verts * 2;
                        } else if do_shell {
                            new_loops_num += new_verts * 2 - open_edges;
                        } else {
                            new_loops_num += new_verts * 2 + open_edges - contains_splits;
                        }
                    } else if new_verts == 2 {
                        new_edges_num += 1;
                        new_loops_num += 2 - (!(do_rim && do_shell) && contains_open_splits) as i64;
                    }
                    new_verts = 0;
                    contains_open_splits = false;
                    contains_splits = 0;
                    open_edges = 0;
                    last_added = 0;
                    first_added = 0;
                    first_set = false;
                }
                gi += 1;
            }
        }
        ovg[i] = Some(gs);
    }

    // Calculate EdgeGroup vertex coordinates.
    {
        let face_weight: Vec<f32> = if do_flat_faces {
            let dv = dvert.unwrap();
            (0..faces_num)
                .map(|f| {
                    let mut scalar_vgroup = 1.0f32;
                    for &v in &ocv[m.face(f)] {
                        let w = defvert_find_weight(&dv[v as usize], defgrp_index);
                        scalar_vgroup = if defgrp_invert { min_ff(1.0 - w, scalar_vgroup) } else { min_ff(w, scalar_vgroup) };
                    }
                    offset_fac_vg + (scalar_vgroup * offset_fac_vg_inv)
                })
                .collect()
        } else {
            Vec::new()
        };

        for i in 0..verts_num {
            let Some(gs) = ovg[i].as_mut() else { continue };
            let mut gi = 0;
            while gvalid(gs, gi) {
                let g = &mut gs[gi];
                gi += 1;
                if g.is_singularity {
                    g.co = orig_mvert_co[i];
                    continue;
                }
                let el = g.edges.len();
                let mut nor = g.no;
                let mut move_nor = [0f32; 3];
                let mut disable_boundary_fix = boundary_mode == 0 || (g.is_orig_closed || g.split != 0);
                let mut approximate_free_direction = false;
                if offset_mode == 2 {
                    // Constraints Method.
                    let mut first_edge: Option<usize> = None;
                    let mut pq: Vec<[f32; 4]> = Vec::with_capacity(el + 1);
                    let mut fallback_nor = [0f32; 3];
                    let mut fallback_ofs = 0.0f32;
                    let cycle = (g.is_orig_closed && g.split == 0) || g.is_even_split;
                    for k in 0..el {
                        if (k & 1) == 0 || (!cycle && k == el - 1) {
                            let edge = g.edges[k];
                            for l in 0..2 {
                                if let Some(face) = er[edge].faces[l] {
                                    let ok = match first_edge {
                                        None => true,
                                        Some(fe) => er[fe].faces[0] != Some(face) && er[fe].faces[1] != Some(face),
                                    };
                                    if ok {
                                        let fr = &fs[face];
                                        let mut ofs = if fr.reversed { ofs_back_clamped } else { ofs_front_clamped };
                                        if do_flat_faces {
                                            ofs *= face_weight[fr.index as usize];
                                        }
                                        let s = if fr.reversed { -1.0f32 } else { 1.0 };
                                        let n = mul3(face_nors[fr.index as usize], s);
                                        if !null_faces[fr.index as usize] {
                                            pq.push([n[0], n[1], n[2], ofs]);
                                        } else {
                                            fallback_nor = n;
                                            fallback_ofs = ofs;
                                        }
                                    }
                                }
                            }
                            if (cycle && k == 0) || (!cycle && k + 3 >= el) {
                                first_edge = Some(edge);
                            }
                        }
                    }
                    if pq.len() > 2 {
                        let qi = pq.len();
                        // Find the two most different normals.
                        let mut min_p = 2.0f32;
                        let mut min_n0 = 0;
                        let mut min_n1 = 0;
                        for k in 0..qi {
                            for mm in k + 1..qi {
                                let p = dot3(xyz(pq[k]), xyz(pq[mm]));
                                if p < min_p {
                                    min_p = p;
                                    min_n0 = k;
                                    min_n1 = mm;
                                }
                            }
                        }
                        if min_n1 != 0 {
                            pq.swap(min_n0, 0);
                            pq.swap(min_n1, 1);
                        } else {
                            pq.swap(min_n0, 1);
                        }
                        // Find the third most important/different normal.
                        min_p = 1.0;
                        min_n1 = 2;
                        for k in 2..qi {
                            let max_p = max_ff(dot3(xyz(pq[0]), xyz(pq[k])), dot3(xyz(pq[1]), xyz(pq[k])));
                            if max_p <= min_p {
                                min_p = max_p;
                                min_n1 = k;
                            }
                        }
                        pq.swap(min_n1, 2);
                    }
                    // Remove/average duplicate normals in planes_queue.
                    while pq.len() > 2 {
                        let qi = pq.len();
                        let mut best_n0 = 0;
                        let mut best_n1 = 0;
                        let mut best_p = -1.0f32;
                        let mut best_ofs_diff = 0.0f32;
                        for k in 0..qi {
                            for mm in k + 1..qi {
                                let p = dot3(xyz(pq[mm]), xyz(pq[k]));
                                let ofs_diff = (pq[mm][3] - pq[k][3]).abs();
                                if p > best_p + f32::EPSILON || (p >= best_p && ofs_diff < best_ofs_diff) {
                                    best_p = p;
                                    best_ofs_diff = ofs_diff;
                                    best_n0 = k;
                                    best_n1 = mm;
                                }
                            }
                        }
                        if best_p < 0.98 {
                            break;
                        }
                        let mut s = add3(xyz(pq[best_n0]), xyz(pq[best_n1]));
                        normalize_v3(&mut s);
                        pq[best_n0] = [s[0], s[1], s[2], (pq[best_n0][3] + pq[best_n1][3]) * 0.5];
                        pq.remove(best_n1);
                    }
                    let size = pq.len();
                    let boundary_fix_threshold = 0.7f32;
                    if size > 3 {
                        // The most general least squares method.
                        let mut mat = [[0f32; 3]; 3];
                        for k in 0..3 {
                            for p in pq.iter().take(size) {
                                mat[k] = madd3(mat[k], xyz(*p), p[k]);
                            }
                            mat[k][k] += 5e-5;
                        }
                        invert_m3(&mut mat);
                        nor = [0.0; 3];
                        for p in pq.iter().take(size) {
                            nor = madd3(nor, xyz(*p), p[3]);
                        }
                        nor = mul_v3_m3v3(&mat, nor);

                        if !disable_boundary_fix {
                            let mut greatest_angle_cos = 1.0f32;
                            for k in 0..2 {
                                for p in pq.iter().take(size).skip(2) {
                                    let d = dot3(xyz(*p), xyz(pq[k]));
                                    greatest_angle_cos = if greatest_angle_cos < d { greatest_angle_cos } else { d };
                                }
                            }
                            if greatest_angle_cos > boundary_fix_threshold {
                                approximate_free_direction = true;
                            } else {
                                disable_boundary_fix = true;
                            }
                        }
                    } else if size > 1 {
                        // When up to 3 constraint normals are found, there is a simple solution.
                        let stop_explosion = 0.999f32 - s_offset_fac.abs() * 0.05;
                        let q = dot3(xyz(pq[0]), xyz(pq[1]));
                        let mut d = 1.0f32 - q * q;
                        move_nor = cross3(xyz(pq[0]), xyz(pq[1]));
                        normalize_v3(&mut move_nor);
                        let p0;
                        let p1;
                        if d > f32::EPSILON * 10.0 && q < stop_explosion {
                            d = 1.0 / d;
                            p0 = mul3(xyz(pq[0]), (pq[0][3] - pq[1][3] * q) * d);
                            p1 = mul3(xyz(pq[1]), (pq[1][3] - pq[0][3] * q) * d);
                        } else {
                            d = 1.0 / (q.abs() + 1.0);
                            p0 = mul3(xyz(pq[0]), pq[0][3] * d);
                            p1 = mul3(xyz(pq[1]), pq[1][3] * d);
                        }
                        nor = add3(p0, p1);
                        if size == 3 {
                            let d = dot3(xyz(pq[2]), move_nor);
                            if d.abs() > 0.02 {
                                let tmp = madd3(nor, xyz(pq[2]), -pq[2][3]);
                                let tmp = mul3(move_nor, dot3(xyz(pq[2]), tmp) / d);
                                nor = sub3(nor, tmp);
                                if d.abs() > 1.0 - boundary_fix_threshold {
                                    disable_boundary_fix = true;
                                }
                            }
                        }
                        approximate_free_direction = false;
                    } else if size == 1 {
                        // Face corner case.
                        nor = mul3(xyz(pq[0]), pq[0][3]);
                        if el > 2 {
                            disable_boundary_fix = true;
                            approximate_free_direction = true;
                        }
                    } else {
                        // Fallback case for null faces.
                        nor = mul3(fallback_nor, fallback_ofs);
                        disable_boundary_fix = true;
                    }
                } else {
                    // Fixed/Even Method.
                    let mut total_angle = 0.0f32;
                    let mut total_angle_back = 0.0f32;
                    let mut first_edge: Option<usize> = None;
                    let mut nor_back = [0f32; 3];
                    let mut has_back = false;
                    let mut has_front = false;
                    let cycle = (g.is_orig_closed && g.split == 0) || g.is_even_split;
                    for k in 0..el {
                        if (k & 1) == 0 || (!cycle && k == el - 1) {
                            let edge = g.edges[k];
                            for l in 0..2 {
                                if let Some(face) = er[edge].faces[l] {
                                    let ok = match first_edge {
                                        None => true,
                                        Some(fe) => er[fe].faces[0] != Some(face) && er[fe].faces[1] != Some(face),
                                    };
                                    if ok {
                                        let fr = &fs[face];
                                        let mut angle = 1.0f32;
                                        let mut ofs = if fr.reversed { -ofs_back_clamped } else { ofs_front_clamped };
                                        if do_flat_faces {
                                            ofs *= face_weight[fr.index as usize];
                                        }
                                        if offset_mode == 1 {
                                            let fstart = fr.start as i64;
                                            let fsize = fr.len as i64;
                                            let mut corner_next = fstart;
                                            let mut corner = corner_next + (fsize - 1);
                                            let mut corner_prev = corner - 1;
                                            let mut mm = 0;
                                            while mm < fsize && vm[ocv[corner as usize] as usize] as usize != i {
                                                corner_prev = corner;
                                                corner = corner_next;
                                                mm += 1;
                                                corner_next += 1;
                                            }
                                            angle = angle_v3v3v3(orig_mvert_co[vm[ocv[corner_prev as usize] as usize] as usize], orig_mvert_co[i], orig_mvert_co[vm[ocv[corner_next as usize] as usize] as usize]);
                                            if fr.reversed {
                                                total_angle_back += angle * ofs * ofs;
                                            } else {
                                                total_angle += angle * ofs * ofs;
                                            }
                                        } else if fr.reversed {
                                            total_angle_back += 1.0;
                                        } else {
                                            total_angle += 1.0;
                                        }
                                        let face_nor = mul3(face_nors[fr.index as usize], angle * ofs);
                                        if fr.reversed {
                                            nor_back = add3(nor_back, face_nor);
                                            has_back = true;
                                        } else {
                                            nor = add3(nor, face_nor);
                                            has_front = true;
                                        }
                                    }
                                }
                            }
                            if (cycle && k == 0) || (!cycle && k + 3 >= el) {
                                first_edge = Some(edge);
                            }
                        }
                    }

                    // Set normal length with selected method.
                    if offset_mode == 1 {
                        if has_front {
                            let length_sq = dot3(nor, nor);
                            if length_sq > f32::EPSILON {
                                nor = mul3(nor, total_angle / length_sq);
                            }
                        }
                        if has_back {
                            let length_sq = dot3(nor_back, nor_back);
                            if length_sq > f32::EPSILON {
                                nor_back = mul3(nor_back, total_angle_back / length_sq);
                            }
                            if !has_front {
                                nor = nor_back;
                            }
                        }
                        if has_front && has_back {
                            let nor_length = len3(nor);
                            let nor_back_length = len3(nor_back);
                            let mut q = dot3(nor, nor_back);
                            if q.abs() > f32::EPSILON {
                                q /= nor_length * nor_back_length;
                            }
                            let mut d = 1.0f32 - q * q;
                            if d > f32::EPSILON {
                                d = 1.0 / d;
                                if nor_length > f32::EPSILON {
                                    nor = mul3(nor, (1.0 - nor_back_length * q / nor_length) * d);
                                }
                                if nor_back_length > f32::EPSILON {
                                    nor_back = mul3(nor_back, (1.0 - nor_length * q / nor_back_length) * d);
                                }
                                nor = add3(nor, nor_back);
                            } else {
                                nor = mul3(nor, 0.5);
                                nor_back = mul3(nor_back, 0.5);
                                nor = add3(nor, nor_back);
                            }
                        }
                    } else {
                        if has_front && total_angle > f32::EPSILON {
                            nor = mul3(nor, 1.0 / total_angle);
                        }
                        if has_back && total_angle_back > f32::EPSILON {
                            nor_back = mul3(nor_back, 1.0 / total_angle_back);
                            nor = add3(nor, nor_back);
                            if has_front && total_angle > f32::EPSILON {
                                nor = mul3(nor, 0.5);
                            }
                        }
                    }
                    // Set move_nor for boundary fix.
                    if !disable_boundary_fix && el > 2 {
                        approximate_free_direction = true;
                    } else {
                        disable_boundary_fix = true;
                    }
                }
                if approximate_free_direction {
                    let mut k = 1usize;
                    while k + 1 < el {
                        let edge = orig_edges[er[g.edges[k]].old_edge as usize];
                        let other = if vm[edge[0] as usize] as usize == i { edge[1] } else { edge[0] };
                        let tmp = sub3(orig_mvert_co[other as usize], orig_mvert_co[i]);
                        move_nor = add3(move_nor, tmp);
                        k += 1;
                    }
                    if k == 1 {
                        disable_boundary_fix = true;
                    } else {
                        disable_boundary_fix = normalize_v3(&mut move_nor) == 0.0;
                    }
                }
                // Fix boundary verts.
                if !disable_boundary_fix {
                    let e0_edge = orig_edges[er[g.edges[0]].old_edge as usize];
                    let e1_edge = orig_edges[er[g.edges[el - 1]].old_edge as usize];
                    let e0 = sub3(orig_mvert_co[(if vm[e0_edge[0] as usize] as usize == i { e0_edge[1] } else { e0_edge[0] }) as usize], orig_mvert_co[i]);
                    let e1 = sub3(orig_mvert_co[(if vm[e1_edge[0] as usize] as usize == i { e1_edge[1] } else { e1_edge[0] }) as usize], orig_mvert_co[i]);
                    let mut constr_nor;
                    if boundary_mode == 2 {
                        constr_nor = cross3(e0, e1);
                        normalize_v3(&mut constr_nor);
                    } else {
                        let side = |fi: usize| -> [f32; 3] {
                            let n = face_nors[fs[fi].index as usize];
                            if fs[fi].reversed {
                                [-n[0], -n[1], -n[2]]
                            } else {
                                n
                            }
                        };
                        let f0 = side(er[g.edges[0]].faces[0].unwrap());
                        let f1 = side(er[g.edges[el - 1]].faces[0].unwrap());
                        let mut n0 = cross3(e0, f0);
                        let mut n1 = cross3(f1, e1);
                        normalize_v3(&mut n0);
                        normalize_v3(&mut n1);
                        constr_nor = add3(n0, n1);
                        normalize_v3(&mut constr_nor);
                    }
                    let d = dot3(constr_nor, move_nor);
                    // Only allow the thickness to increase about 10 times.
                    if d.abs() > 0.1 {
                        move_nor = mul3(move_nor, dot3(constr_nor, nor) / d);
                        nor = sub3(nor, move_nor);
                    }
                }
                let mut scalar_vgroup = 1.0f32;
                // Use vertex group.
                if let (Some(dv), false) = (dvert, do_flat_faces) {
                    let w = defvert_find_weight(&dv[i], defgrp_index);
                    scalar_vgroup = if defgrp_invert { 1.0 - w } else { w };
                    scalar_vgroup = offset_fac_vg + (scalar_vgroup * offset_fac_vg_inv);
                }
                // Do clamping.
                if do_clamp {
                    if do_angle_clamp {
                        if el > 2 {
                            let mut min_length = 0.0f32;
                            let mut angle = (0.5 * PI) as f32;
                            for (k, &p) in g.edges.iter().enumerate() {
                                let length = orig_edge_lengths[er[p].old_edge as usize];
                                let e_ang = er[p].angle;
                                angle = if e_ang < angle { angle } else { e_ang };
                                if length < min_length || k == 0 {
                                    min_length = length;
                                }
                            }
                            let cos_ang = (angle * 0.5).cos();
                            if cos_ang > 0.0 {
                                let max_off = min_length * 0.5 / cos_ang;
                                if max_off < offset * 0.5 {
                                    scalar_vgroup *= max_off / offset * 2.0;
                                }
                            }
                        }
                    } else {
                        let mut min_length = 0.0f32;
                        for (k, &p) in g.edges.iter().enumerate() {
                            let length = orig_edge_lengths[er[p].old_edge as usize];
                            if length < min_length || k == 0 {
                                min_length = length;
                            }
                        }
                        if min_length < offset {
                            scalar_vgroup *= min_length / offset;
                        }
                    }
                }
                nor = mul3(nor, scalar_vgroup);
                g.no = nor;
                g.co = add3(nor, orig_mvert_co[i]);
            }
        }
    }

    // Correction for adjacent one sided groups around a vert to prevent edge duplicates and null
    // faces.
    let mut singularity_edges: Vec<[u32; 2]> = Vec::new();
    if has_singularities {
        has_singularities = false;
        for i in 0..edges_num {
            let Some(list) = orig_edge_data_arr[i] else { continue };
            if (do_shell || edge_adj_faces_len[i] == 1) && er[lists[list][0]].old_edge as usize == i {
                for &l in &lists[list] {
                    let ga = grp(&ovg, er[l].link[0])?;
                    let gb = grp(&ovg, er[l].link[1])?;
                    if ga.is_singularity && gb.is_singularity {
                        let (v1, v2) = (ga.new_vert, gb.new_vert);
                        let exists_already = singularity_edges.iter().any(|p| (p[0] == v1 && p[1] == v2) || (p[0] == v2 && p[1] == v1));
                        if !exists_already {
                            has_singularities = true;
                            singularity_edges.push([v1, v2]);
                            if edge_adj_faces_len[i] == 1 && do_rim {
                                new_loops_num -= 2;
                                new_faces_num -= 1;
                            }
                        } else {
                            new_edges_num -= 1;
                        }
                    }
                }
            }
        }
    }
    let totsingularity = singularity_edges.len();

    // The result: element sources (the `LegacyMeshInterpolator` copies) and the new topology.
    let nv_out = new_verts_num.max(0) as usize;
    let ne_out = new_edges_num.max(0) as usize;
    let nf_out = new_faces_num.max(0) as usize;
    let nl_out = new_loops_num.max(0) as usize;
    let mut vsrc = vec![0usize; nv_out];
    let mut positions = vec![[0f32; 3]; nv_out];
    let mut esrc = vec![0usize; ne_out];
    let mut edges: Vec<[u32; 2]> = vec![[0, 0]; ne_out];
    let mut fsrc = vec![0usize; nf_out];
    let mut face_offsets = vec![0u32; nf_out];
    let mut mat_out = vec![0i32; nf_out];
    let mut csrc = vec![0usize; nl_out];
    let mut corner_verts = vec![0u32; nl_out];
    let mut corner_edges = vec![0u32; nl_out];
    let has_bw = m.attrs.iter().any(|a| a.name == "bevel_weight_edge") || (bevel_convex != 0.0 || orig_vert_bweight.is_some());
    let has_cr = vertex_crease.is_some() || orig_edge_crease.is_some();
    let mut bw_out = vec![0f32; ne_out];
    let mut cr_out = vec![0f32; ne_out];
    let mut dv_ops: Vec<(u32, i32)> = Vec::new();

    // Make_new_verts.
    for i in 0..verts_num {
        let Some(gs) = ovg[i].as_ref() else { continue };
        let mut gi = 0;
        while gvalid(gs, gi) {
            let g = &gs[gi];
            if g.new_vert != EMPTY {
                put(&mut vsrc, g.new_vert as usize, i);
                put(&mut positions, g.new_vert as usize, g.co);
            }
            gi += 1;
        }
    }

    // Make edges.
    let mut edge_index = totsingularity;
    for i in 0..edges_num {
        let Some(list) = orig_edge_data_arr[i] else { continue };
        if (do_shell || edge_adj_faces_len[i] == 1) && er[lists[list][0]].old_edge as usize == i {
            for li in 0..lists[list].len() {
                let l = lists[list][li];
                if er[l].new_edge != EMPTY {
                    let ga = grp(&ovg, er[l].link[0])?;
                    let gb = grp(&ovg, er[l].link[1])?;
                    let (v1, v2) = (ga.new_vert, gb.new_vert);
                    let mut insert = edge_index;
                    if has_singularities && (ga.is_singularity && gb.is_singularity) {
                        for (j, p) in singularity_edges.iter().enumerate() {
                            if (p[0] == v1 && p[1] == v2) || (p[0] == v2 && p[1] == v1) {
                                insert = j;
                                break;
                            }
                        }
                    } else {
                        edge_index += 1;
                    }
                    put(&mut esrc, insert, i);
                    put(&mut edges, insert, [v1, v2]);
                    let old_edge = er[l].old_edge as usize;
                    if has_cr {
                        put(&mut cr_out, insert, orig_edge_crease.as_ref().map(|c| c[old_edge]).unwrap_or(0.0));
                    }
                    if has_bw {
                        let mut bw = orig_edge_bweight.as_ref().map(|c| c[old_edge]).unwrap_or(0.0);
                        if bevel_convex != 0.0 && er[l].faces[1].is_some() {
                            let a = er[l].angle as f64;
                            let add = if a > PI + f32::EPSILON as f64 {
                                clamp_f(bevel_convex, 0.0, 1.0)
                            } else if a < PI - f32::EPSILON as f64 {
                                clamp_f(bevel_convex, -1.0, 0.0)
                            } else {
                                0.0
                            };
                            bw = clamp_f(bw + add, 0.0, 1.0);
                        }
                        put(&mut bw_out, insert, bw);
                    }
                    er[l].new_edge = insert as u32;
                }
            }
        }
    }

    let mut face_index = 0usize;
    let mut loop_index = 0usize;
    let edge_at = |edges: &Vec<[u32; 2]>, k: usize| -> [u32; 2] { edges.get(k).copied().unwrap_or([EMPTY, EMPTY]) };

    // Make boundary edges/faces.
    for i in 0..verts_num {
        let Some(gs) = ovg[i].as_mut() else { continue };
        let mut g = 0usize;
        let mut g2 = 0usize;
        let mut last_g: Option<usize> = None;
        let mut first_g: Option<usize> = None;
        let mv_crease = vertex_crease.as_ref().map(|c| c[i]).unwrap_or(0.0);
        let mv_bweight = orig_vert_bweight.as_ref().map(|c| c[i]).unwrap_or(0.0);
        let mut max_crease;
        let mut last_max_crease = 0.0f32;
        let mut first_max_crease = 0.0f32;
        let mut max_bweight;
        let mut last_max_bweight = 0.0f32;
        let mut first_max_bweight = 0.0f32;
        let mut j = 0usize;
        while gvalid(gs, g) {
            if (do_rim && !gs[g].is_orig_closed) || (do_shell && gs[g].split != 0) {
                max_crease = 0.0f32;
                max_bweight = 0.0f32;
                let el = gs[g].edges.len();
                if el == 2 {
                    if has_cr {
                        max_crease = match &orig_edge_crease {
                            Some(c) => min_ff(c[er[gs[g].edges[0]].old_edge as usize], c[er[gs[g].edges[1]].old_edge as usize]),
                            None => 0.0,
                        };
                    }
                } else {
                    for k in 1..el.saturating_sub(1) {
                        let orig_edge_index = er[gs[g].edges[k]].old_edge as usize;
                        if has_cr {
                            if let Some(c) = &orig_edge_crease {
                                if c[orig_edge_index] > max_crease {
                                    max_crease = c[orig_edge_index];
                                }
                            }
                        }
                        let ne = er[gs[g].edges[k]].new_edge;
                        if ne != EMPTY && has_bw {
                            let bweight = bw_out.get(ne as usize).copied().unwrap_or(0.0);
                            max_bweight = if bweight < max_bweight { max_bweight } else { bweight };
                        }
                    }
                }
                let bweight_open_edge = match &orig_edge_bweight {
                    Some(b) => min_ff(b[er[gs[g].edges[0]].old_edge as usize], b[er[gs[g].edges[el - 1]].old_edge as usize]),
                    None => 0.0,
                };
                if bweight_open_edge > 0.0 {
                    max_bweight = min_ff(bweight_open_edge, max_bweight);
                } else if bevel_convex < 0.0 {
                    max_bweight = 0.0;
                }
                if let Some(lg) = last_g.filter(|_| first_g.is_some()) {
                    gs[lg].open_face_edge = edge_index as u32;
                    put(&mut esrc, edge_index, er[gs[lg].edges[0]].old_edge as usize);
                    put(&mut edges, edge_index, [gs[lg].new_vert, gs[g].new_vert]);
                    if has_cr {
                        put(&mut cr_out, edge_index, max_ff(mv_crease, min_ff(last_max_crease, max_crease)));
                    }
                    if has_bw {
                        put(&mut bw_out, edge_index, max_ff(mv_bweight, min_ff(last_max_bweight, max_bweight)));
                    }
                    edge_index += 1;
                } else {
                    first_g = Some(g);
                    first_max_crease = max_crease;
                    first_max_bweight = max_bweight;
                }
                last_g = Some(g);
                last_max_crease = max_crease;
                last_max_bweight = max_bweight;
                j += 1;
            }
            if !gvalid(gs, g + 1) || gs[g].topo_group != gs[g + 1].topo_group {
                if j == 2 {
                    gs[last_g.unwrap()].open_face_edge = (edge_index - 1) as u32;
                }
                if j > 2 {
                    let lg = last_g.unwrap();
                    let fg = first_g.unwrap();
                    put(&mut esrc, edge_index, er[gs[lg].edges[0]].old_edge as usize);
                    gs[lg].open_face_edge = edge_index as u32;
                    put(&mut edges, edge_index, [gs[lg].new_vert, gs[fg].new_vert]);
                    if has_cr {
                        put(&mut cr_out, edge_index, max_ff(mv_crease, min_ff(last_max_crease, first_max_crease)));
                    }
                    if has_bw {
                        put(&mut bw_out, edge_index, max_ff(mv_bweight, min_ff(last_max_bweight, first_max_bweight)));
                    }
                    edge_index += 1;

                    // Loop data.
                    let mut loops_data = vec![0usize; j];
                    // The result material index is from consensus.
                    let mut most_mat_nr: i16 = 0;
                    let mut most_mat_nr_face: usize = 0;
                    let mut most_mat_nr_count: u32 = 0;
                    for l in 0..mat_nrs {
                        let mut count = 0u32;
                        let mut face = 0usize;
                        let mut k = 0;
                        let mut g3 = g2;
                        while gvalid(gs, g3) && k < j {
                            if (do_rim && !gs[g3].is_orig_closed) || (do_shell && gs[g3].split != 0) {
                                let f0 = fs[er[gs[g3].edges[0]].faces[0].unwrap()].index as usize;
                                if src_mat(f0) == l as i32 {
                                    face = f0;
                                    count += 1;
                                }
                                let le = &er[*gs[g3].edges.last().unwrap()];
                                if le.faces[1].is_some() && src_mat(fs[le.faces[1].unwrap()].index as usize) == l as i32 {
                                    face = fs[le.faces[1].unwrap()].index as usize;
                                    count += 1;
                                } else if le.faces[1].is_none() && src_mat(fs[le.faces[0].unwrap()].index as usize) == l as i32 {
                                    face = fs[le.faces[0].unwrap()].index as usize;
                                    count += 1;
                                }
                                k += 1;
                            }
                            g3 += 1;
                        }
                        if count > most_mat_nr_count {
                            most_mat_nr = l;
                            most_mat_nr_face = face;
                            most_mat_nr_count = count;
                        }
                    }
                    put(&mut fsrc, face_index, most_mat_nr_face);
                    put(&mut face_offsets, face_index, loop_index as u32);
                    let mi = most_mat_nr as i32 + if gs[g].is_orig_closed || !do_rim { 0 } else { mat_ofs_rim };
                    put(&mut mat_out, face_index, mi.clamp(0, mat_nr_max.max(0)));
                    face_index += 1;

                    let mut k = 0;
                    while gvalid(gs, g2) && k < j {
                        if (do_rim && !gs[g2].is_orig_closed) || (do_shell && gs[g2].split != 0) {
                            let f = er[gs[g2].edges[0]].faces[0].unwrap();
                            for l in 0..fs[f].len {
                                let vert = ocv[fs[f].start + l] as usize;
                                if vm[vert] as usize == i {
                                    loops_data[k] = fs[f].start + l;
                                    break;
                                }
                            }
                            k += 1;
                        }
                        g2 += 1;
                    }

                    if !do_flip {
                        for (k, &ld) in loops_data.iter().enumerate() {
                            let e = edge_index - j + k;
                            put(&mut csrc, loop_index, ld);
                            put(&mut corner_verts, loop_index, edge_at(&edges, e)[0]);
                            put(&mut corner_edges, loop_index, e as u32);
                            loop_index += 1;
                        }
                    } else {
                        for k in 1..=j {
                            let e = edge_index - k;
                            put(&mut csrc, loop_index, loops_data[j - k]);
                            put(&mut corner_verts, loop_index, edge_at(&edges, e)[1]);
                            put(&mut corner_edges, loop_index, e as u32);
                            loop_index += 1;
                        }
                    }
                }
                // Reset everything for the next face.
                j = 0;
                last_g = None;
                first_g = None;
                last_max_crease = 0.0;
                first_max_crease = 0.0;
                last_max_bweight = 0.0;
                first_max_bweight = 0.0;
            }
            g += 1;
        }
    }

    // Make boundary faces.
    if do_rim {
        for i in 0..edges_num {
            if edge_adj_faces_len[i] != 1 {
                continue;
            }
            let Some(list) = orig_edge_data_arr[i] else { continue };
            if er[lists[list][0]].old_edge as usize != i {
                continue;
            }
            let edge1 = lists[list][0];
            let edge2 = lists[list][1];
            let g10 = grp(&ovg, er[edge1].link[0])?;
            let g11 = grp(&ovg, er[edge1].link[1])?;
            let g20 = grp(&ovg, er[edge2].link[0])?;
            let g21 = grp(&ovg, er[edge2].link[1])?;
            let v1_singularity = g10.is_singularity && g20.is_singularity;
            let v2_singularity = g11.is_singularity && g21.is_singularity;
            if v1_singularity && v2_singularity {
                continue;
            }
            let f0 = er[edge1].faces[0].unwrap();
            let orig_face_index = fs[f0].index as usize;
            let (fstart, flen) = (fs[f0].start, fs[f0].len);
            put(&mut fsrc, face_index, orig_face_index);
            put(&mut face_offsets, face_index, loop_index as u32);
            put(&mut mat_out, face_index, (src_mat(orig_face_index) + mat_ofs_rim).clamp(0, mat_nr_max.max(0)));
            face_index += 1;

            let mut loop1: i64 = -1;
            let mut loop2: i64 = -1;
            let oe = orig_edges[er[edge1].old_edge as usize];
            let old_v1 = vm[oe[0] as usize];
            let old_v2 = vm[oe[1] as usize];
            for j in 0..flen {
                let vert = ocv[fstart + j] as usize;
                if vm[vert] == old_v1 {
                    loop1 = (fstart + j) as i64;
                } else if vm[vert] == old_v2 {
                    loop2 = (fstart + j) as i64;
                }
            }
            if loop1 < 0 || loop2 < 0 {
                return Err(Error::msg("SOLIDIFY modifier (NON_MANIFOLD): rim face corner not found"));
            }
            let (loop1, loop2) = (loop1 as usize, loop2 as usize);
            let ne1 = er[edge1].new_edge as usize;
            let ne2 = er[edge2].new_edge as usize;
            let e1 = edge_at(&edges, ne1);
            let e2 = edge_at(&edges, ne2);
            let mut corner = |csrc_v: usize, v: u32, e: u32| {
                put(&mut csrc, loop_index, csrc_v);
                put(&mut corner_verts, loop_index, v);
                put(&mut corner_edges, loop_index, e);
                loop_index += 1;
            };
            let rim = |dv_ops: &mut Vec<(u32, i32)>, v: u32| {
                if rim_defgrp_index != -1 {
                    dv_ops.push((v, rim_defgrp_index));
                }
            };
            if !do_flip {
                rim(&mut dv_ops, e1[0]);
                corner(loop1, e1[0], ne1 as u32);
                if !v2_singularity {
                    let ofi = g11.open_face_edge;
                    rim(&mut dv_ops, e1[1]);
                    let ofe = edge_at(&edges, ofi as usize);
                    let ce = if e2[1] == ofe[0] || e2[1] == ofe[1] { ofi } else { g21.open_face_edge };
                    corner(loop2, e1[1], ce);
                }
                rim(&mut dv_ops, e2[1]);
                corner(loop2, e2[1], ne2 as u32);
                if !v1_singularity {
                    let ofi = g20.open_face_edge;
                    rim(&mut dv_ops, e2[0]);
                    let ofe = edge_at(&edges, ofi as usize);
                    let ce = if e1[0] == ofe[0] || e1[0] == ofe[1] { ofi } else { g10.open_face_edge };
                    corner(loop1, e2[0], ce);
                }
            } else {
                if !v1_singularity {
                    let ofi = g10.open_face_edge;
                    rim(&mut dv_ops, e1[0]);
                    let ofe = edge_at(&edges, ofi as usize);
                    let ce = if e2[0] == ofe[0] || e2[0] == ofe[1] { ofi } else { g20.open_face_edge };
                    corner(loop1, e1[0], ce);
                }
                rim(&mut dv_ops, e2[0]);
                corner(loop1, e2[0], ne2 as u32);
                if !v2_singularity {
                    let ofi = g21.open_face_edge;
                    rim(&mut dv_ops, e2[1]);
                    let ofe = edge_at(&edges, ofi as usize);
                    let ce = if e1[1] == ofe[0] || e1[1] == ofe[1] { ofi } else { g11.open_face_edge };
                    corner(loop2, e2[1], ce);
                }
                rim(&mut dv_ops, e1[1]);
                corner(loop2, e1[1], ne1 as u32);
            }
        }
    }

    // Make faces.
    if do_shell {
        let n2 = largest_ngon * 2;
        let mut face_loops = vec![0usize; n2];
        let mut face_verts = vec![0u32; n2];
        let mut face_edges = vec![0u32; n2];
        for i in 0..faces_num * 2 {
            let fr = &fs[i];
            let loopstart = fr.start;
            let mut totloop = fr.len;
            let mut valid_edges = 0;
            let mut k = 0usize;
            while totloop > 0 && fr.link_edges[totloop - 1].is_none_or(|e| er[e].new_edge == EMPTY) {
                totloop -= 1;
            }
            if totloop == 0 {
                continue;
            }
            let mut prior_edge = fr.link_edges[totloop - 1].unwrap();
            let mut prior_flip = (vm[orig_edges[er[prior_edge].old_edge as usize][0] as usize] == vm[ocv[loopstart + (totloop - 1)] as usize]) as usize;
            for j in 0..totloop {
                let Some(ne) = fr.link_edges[j] else { continue };
                if er[ne].new_edge == EMPTY {
                    continue;
                }
                valid_edges += 1;
                let flip = (vm[orig_edges[er[ne].old_edge as usize][1] as usize] == vm[ocv[loopstart + j] as usize]) as usize;
                let new_v1 = grp(&ovg, er[ne].link[flip])?.new_vert;
                let new_v2 = grp(&ovg, er[ne].link[1 - flip])?.new_vert;
                if k == 0 || face_verts[k - 1] != new_v1 {
                    face_loops[k] = loopstart + j;
                    face_edges[k] = if fr.reversed { grp(&ovg, er[prior_edge].link[prior_flip])?.open_face_edge } else { grp(&ovg, er[ne].link[flip])?.open_face_edge };
                    face_verts[k] = new_v1;
                    k += 1;
                }
                prior_edge = ne;
                prior_flip = 1 - flip;
                if j < totloop - 1 || face_verts[0] != new_v2 {
                    face_loops[k] = loopstart + (j + 1) % totloop;
                    face_edges[k] = er[ne].new_edge;
                    face_verts[k] = new_v2;
                    k += 1;
                } else {
                    face_edges[0] = er[ne].new_edge;
                }
            }
            if k > 2 && valid_edges > 2 {
                put(&mut fsrc, face_index, i / 2);
                put(&mut face_offsets, face_index, loop_index as u32);
                let mi = src_mat(fr.index as usize) + if fr.reversed != do_flip { mat_ofs } else { 0 };
                put(&mut mat_out, face_index, mi.clamp(0, mat_nr_max.max(0)));
                if fr.reversed != do_flip {
                    for l in (0..k).rev() {
                        if shell_defgrp_index != -1 {
                            dv_ops.push((face_verts[l], shell_defgrp_index));
                        }
                        put(&mut csrc, loop_index, face_loops[l]);
                        put(&mut corner_verts, loop_index, face_verts[l]);
                        put(&mut corner_edges, loop_index, face_edges[l]);
                        loop_index += 1;
                    }
                } else {
                    let mut l = k - 1;
                    for next_l in 0..k {
                        put(&mut csrc, loop_index, face_loops[l]);
                        put(&mut corner_verts, loop_index, face_verts[l]);
                        put(&mut corner_edges, loop_index, face_edges[next_l]);
                        loop_index += 1;
                        l = next_l;
                    }
                }
                face_index += 1;
            }
        }
    }

    if edge_index as i64 != new_edges_num {
        return Err(Error::msg(format!("SOLIDIFY modifier: Internal Error: edges array wrong size: {new_edges_num} instead of {edge_index}")));
    }
    if face_index as i64 != new_faces_num {
        return Err(Error::msg(format!("SOLIDIFY modifier: Internal Error: faces array wrong size: {new_faces_num} instead of {face_index}")));
    }
    if loop_index as i64 != new_loops_num {
        return Err(Error::msg(format!("SOLIDIFY modifier: Internal Error: loops array wrong size: {new_loops_num} instead of {loop_index}")));
    }

    let esrc_opt: Vec<Option<usize>> = esrc.iter().map(|&e| Some(e)).collect();
    let mut r = gather_mesh(m, &vsrc, &esrc_opt, &fsrc, &csrc);
    r.positions = positions;
    r.edges = edges;
    face_offsets.push(loop_index as u32);
    r.face_offsets = face_offsets;
    r.corner_verts = corner_verts;
    r.corner_edges = corner_edges;
    // material_index (lookup_or_add_for_write_span).
    r.material_index = mat_out;
    r.builtin_present.set(crate::topomesh::BuiltinLayers::MATERIAL_INDEX, true);
    if has_bw {
        let a = ensure_float_attr(&mut r, "bevel_weight_edge", AttrDomain::Edge);
        for (k, &v) in bw_out.iter().enumerate() {
            set_attr_f32(&mut r.attrs[a], k, v);
        }
    }
    if has_cr {
        let a = ensure_float_attr(&mut r, "crease_edge", AttrDomain::Edge);
        for (k, &v) in cr_out.iter().enumerate() {
            set_attr_f32(&mut r.attrs[a], k, v);
        }
        if do_rim {
            r.attrs.retain(|a| a.name != "crease_vert");
        }
    }
    if shell_defgrp_index != -1 || rim_defgrp_index != -1 {
        if r.dverts.len() != nv_out {
            r.dverts = vec![Vec::new(); nv_out];
        }
        for (v, g) in dv_ops {
            if let Some(dv) = r.dverts.get_mut(v as usize) {
                match dv.iter().position(|w| w.0 == g as u32) {
                    Some(k) => dv[k].1 = 1.0,
                    None => dv.push((g as u32, 1.0)),
                }
            }
        }
    }
    Ok(r)
}
