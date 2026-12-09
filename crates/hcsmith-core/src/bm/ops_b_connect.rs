//! `connect_verts` of lane M2-B: a port of `bmo_connect.cc` (Blender 5.2) with
//! `BM_face_splits_check_legal`, `BM_face_splits_check_optimal` and `BM_face_find_double`.

use crate::bm::mesh::*;
use crate::bm::ops_a::{exec, NORMALS_CALC};
use super::ops_b_kernel::*;
use super::{arg_faces, arg_verts};
use crate::bm::{arg_bool, out_elems};
use serde_json::{json, Value};

const VERT_INPUT: u16 = 1;
const EDGE_OUT: u16 = 1;
const EDGE_OUT_ADJ: u16 = 2;
const FACE_TAG: u16 = 2;
const FACE_EXCLUDE: u16 = 4;

/// `BM_face_calc_normal_subset` (Newell): (normal, length).
fn face_calc_normal_subset(bm: &BMesh, l_first: u32, l_last: u32) -> ([f32; 3], f32) {
    let mut n = [0f32; 3];
    let l_term = bm.l[l_last].next;
    let mut v_prev = bm.v[bm.l[l_last].v].co;
    let mut l = l_first;
    loop {
        let cur = bm.v[bm.l[l].v].co;
        n[0] += (v_prev[1] - cur[1]) * (v_prev[2] + cur[2]);
        n[1] += (v_prev[2] - cur[2]) * (v_prev[0] + cur[0]);
        n[2] += (v_prev[0] - cur[0]) * (v_prev[1] + cur[1]);
        v_prev = cur;
        l = bm.l[l].next;
        if l == l_term {
            break;
        }
    }
    normalize_v3_len(n)
}

/// `bm_face_calc_split_dot`.
fn face_calc_split_dot(bm: &BMesh, l_a: u32, l_b: u32) -> f32 {
    let (n0, d0) = face_calc_normal_subset(bm, l_a, l_b);
    if d0 != 0.0 {
        let (n1, d1) = face_calc_normal_subset(bm, l_b, l_a);
        if d1 != 0.0 {
            return dot3(n0, n1);
        }
    }
    -1.0
}

/// `BM_vert_pair_share_face_by_angle`: (face, l_a, l_b).
pub fn vert_pair_share_face_by_angle(bm: &BMesh, v_a: u32, v_b: u32, allow_adjacent: bool) -> (u32, u32, u32) {
    let (mut f_cur, mut l_cur_a, mut l_cur_b) = (NIL, NIL, NIL);
    if bm.v[v_a].e != NIL && bm.v[v_b].e != NIL {
        let mut dot_best = -1.0f32;
        for l_a in bm.vert_loops(v_a) {
            let f = bm.l[l_a].f;
            let l_b = bm.face_vert_share_loop(f, v_b);
            if l_b != NIL && (allow_adjacent || !bm.loop_is_adjacent(l_a, l_b)) {
                if f_cur == NIL {
                    f_cur = f;
                    l_cur_a = l_a;
                    l_cur_b = l_b;
                } else {
                    if dot_best == -1.0 {
                        dot_best = face_calc_split_dot(bm, l_cur_a, l_cur_b);
                    }
                    let dot = face_calc_split_dot(bm, l_a, l_b);
                    if dot > dot_best {
                        dot_best = dot;
                        f_cur = f;
                        l_cur_a = l_a;
                        l_cur_b = l_b;
                    }
                }
            }
        }
    }
    (f_cur, l_cur_a, l_cur_b)
}

/// `BM_face_splits_check_optimal`: a pair is cleared (`[0] = NIL`) when another face is better.
pub fn face_splits_check_optimal(bm: &BMesh, f: u32, loops: &mut [[u32; 2]]) {
    for p in loops.iter_mut() {
        let (fb, _, _) = vert_pair_share_face_by_angle(bm, bm.l[p[0]].v, bm.l[p[1]].v, false);
        if f != fb {
            p[0] = NIL;
        }
    }
}

fn cross_v2(a: [f32; 2], b: [f32; 2]) -> f32 {
    a[0] * b[1] - a[1] * b[0]
}

/// `is_poly_convex_v2`.
fn is_poly_convex_v2(verts: &[[f32; 2]]) -> bool {
    let nr = verts.len();
    let mut sign_flag = 0u32;
    let mut co_prev = verts[nr - 1];
    let mut dir_prev = [verts[nr - 2][0] - co_prev[0], verts[nr - 2][1] - co_prev[1]];
    for &co_curr in verts {
        let dir_curr = [co_prev[0] - co_curr[0], co_prev[1] - co_curr[1]];
        let cross = cross_v2(dir_prev, dir_curr);
        if cross < 0.0 {
            sign_flag |= 1;
        } else if cross > 0.0 {
            sign_flag |= 2;
        }
        if sign_flag == 3 {
            return false;
        }
        dir_prev = dir_curr;
        co_prev = co_curr;
    }
    true
}

const ISECT_LINE_LINE_CROSS: i32 = 2;

/// `isect_seg_seg_v2`: -1 colinear, 0 none, 1 exact, 2 cross.
fn isect_seg_seg_v2(v1: [f32; 2], v2: [f32; 2], v3: [f32; 2], v4: [f32; 2]) -> i32 {
    let div = (v2[0] - v1[0]) * (v4[1] - v3[1]) - (v2[1] - v1[1]) * (v4[0] - v3[0]);
    if div == 0.0 {
        return -1;
    }
    let lambda = ((v1[1] - v3[1]) * (v4[0] - v3[0]) - (v1[0] - v3[0]) * (v4[1] - v3[1])) / div;
    let mu = ((v1[1] - v3[1]) * (v2[0] - v1[0]) - (v1[0] - v3[0]) * (v2[1] - v1[1])) / div;
    if (0.0..=1.0).contains(&lambda) && (0.0..=1.0).contains(&mu) {
        if lambda == 0.0 || lambda == 1.0 || mu == 0.0 || mu == 1.0 {
            return 1;
        }
        return ISECT_LINE_LINE_CROSS;
    }
    0
}

/// `math::normalize(float2)`.
fn normalize2(v: [f32; 2]) -> [f32; 2] {
    let l = v[0] * v[0] + v[1] * v[1];
    if l > 1.0e-35 {
        let l = l.sqrt();
        [v[0] / l, v[1] / l]
    } else {
        [0.0, 0.0]
    }
}

/// `angle_signed_v2v2_pos` (bmesh_polygon.cc): the sum is in double precision.
fn angle_signed_v2v2_pos(v1: [f32; 2], v2: [f32; 2]) -> f32 {
    let perp_dot = v1[1] * v2[0] - v1[0] * v2[1];
    let angle = perp_dot.atan2(v1[0] * v2[0] + v1[1] * v2[1]);
    if angle < 0.0 {
        return (angle as f64 + std::f64::consts::PI * 2.0) as f32;
    }
    angle
}

/// `BM_face_splits_check_legal`.
pub fn face_splits_check_legal(bm: &BMesh, f: u32, loops: &mut [[u32; 2]]) {
    let flen = bm.f[f].len as usize;
    let rows = axis_dominant_rows(bm.f[f].no);
    let floops = bm.face_loops(f);
    let mut projverts: Vec<[f32; 2]> = Vec::with_capacity(flen);
    let mut center = [0f32; 2];
    for &l in &floops {
        let p = proj2(&rows, bm.v[bm.l[l].v].co);
        center = [center[0] + p[0], center[1] + p[1]];
        projverts.push(p);
    }
    if is_poly_convex_v2(&projverts) {
        return;
    }
    let inv = 1.0f32 / flen as f32;
    center = [center[0] * inv, center[1] * inv];
    for p in projverts.iter_mut() {
        *p = [p[0] - center[0], p[1] - center[1]];
    }
    let idx = |l: u32| floops.iter().position(|&x| x == l).unwrap();
    let edgeverts: Vec<[usize; 2]> = loops.iter().map(|p| [idx(p[0]), idx(p[1])]).collect();

    for i in 0..loops.len() {
        let l_pair = loops[i];
        let co_pair = [projverts[idx(l_pair[0])], projverts[idx(l_pair[1])]];
        if co_pair[0] == co_pair[1] {
            continue;
        }
        let pair_dir = normalize2([co_pair[1][0] - co_pair[0][0], co_pair[1][1] - co_pair[0][1]]);
        for side in 0..2 {
            let co = co_pair[side];
            let mut l_prev = bm.l[l_pair[side]].prev;
            let mut l_next = bm.l[l_pair[side]].next;
            let limit_init = flen as i32 - 3;
            let mut limit = limit_init;
            while co == projverts[idx(l_prev)] && {
                let ok = limit > 0;
                limit -= 1;
                ok
            } {
                l_prev = bm.l[l_prev].prev;
            }
            limit = limit_init;
            while co == projverts[idx(l_next)] && {
                let ok = limit > 0;
                limit -= 1;
                ok
            } {
                l_next = bm.l[l_next].next;
            }
            let co_prev = projverts[idx(l_prev)];
            let co_next = projverts[idx(l_next)];
            let dir_other = if side == 0 { pair_dir } else { [-pair_dir[0], -pair_dir[1]] };
            let dir_prev = normalize2([co_prev[0] - co[0], co_prev[1] - co[1]]);
            let dir_next = normalize2([co_next[0] - co[0], co_next[1] - co[1]]);
            if angle_signed_v2v2_pos(dir_prev, dir_other) > angle_signed_v2v2_pos(dir_prev, dir_next) {
                loops[i][0] = NIL;
                break;
            }
        }
    }

    let share = |a: [usize; 2], b: [usize; 2]| a[0] == b[0] || a[0] == b[1] || a[1] == b[0] || a[1] == b[1];
    let mut i_prev = flen - 1;
    for i in 0..flen {
        let fe = [i_prev, i];
        for j in 0..loops.len() {
            if loops[j][0] != NIL
                && !share(fe, edgeverts[j])
                && isect_seg_seg_v2(projverts[fe[0]], projverts[fe[1]], projverts[edgeverts[j][0]], projverts[edgeverts[j][1]]) == ISECT_LINE_LINE_CROSS
            {
                loops[j][0] = NIL;
            }
        }
        i_prev = i;
    }
    for i in 0..loops.len() {
        if loops[i][0] != NIL {
            for j in i + 1..loops.len() {
                if loops[j][0] != NIL
                    && !share(edgeverts[i], edgeverts[j])
                    && isect_seg_seg_v2(projverts[edgeverts[i][0]], projverts[edgeverts[i][1]], projverts[edgeverts[j][0]], projverts[edgeverts[j][1]])
                        == ISECT_LINE_LINE_CROSS
                {
                    loops[i][0] = NIL;
                    break;
                }
            }
        }
    }
}

/// `BM_face_find_double`.
pub fn face_find_double(bm: &BMesh, f: u32) -> u32 {
    let l_first = bm.f[f].l_first;
    let len = bm.f[f].len;
    let mut l_iter = bm.l[l_first].radial_next;
    while l_iter != l_first {
        let fi = bm.l[l_iter].f;
        if bm.f[fi].len == len {
            let fwd = bm.l[l_iter].v == bm.l[l_first].v;
            let (mut l_a, mut l_b, l_b_init) = (l_first, l_iter, l_iter);
            loop {
                if bm.l[l_a].e != bm.l[l_b].e {
                    break;
                }
                l_a = if fwd { bm.l[l_a].next } else { bm.l[l_a].prev };
                l_b = bm.l[l_b].next;
                if l_b == l_b_init {
                    break;
                }
            }
            if l_b == l_b_init {
                return fi;
            }
        }
        l_iter = bm.l[l_iter].radial_next;
    }
    NIL
}

/// `bm_face_connect_verts`: 1 split, 0 nothing to do, -1 error.
fn face_connect_verts(bm: &mut BMesh, f_in: u32, check_degenerate: bool) -> i32 {
    let mut f = f_in;
    let mut loops_split: Vec<[u32; 2]> = Vec::new();
    let (mut l_tag_prev, mut l_tag_first) = (NIL, NIL);
    for l_iter in bm.face_loops(f) {
        let (lp, ln) = (bm.l[l_iter].prev, bm.l[l_iter].next);
        if bm.vo_test(bm.l[l_iter].v, VERT_INPUT) && (!bm.vo_test(bm.l[lp].v, VERT_INPUT) || !bm.vo_test(bm.l[ln].v, VERT_INPUT)) {
            if l_tag_prev == NIL {
                l_tag_prev = l_iter;
                l_tag_first = l_iter;
                continue;
            }
            if !bm.loop_is_adjacent(l_tag_prev, l_iter) {
                let e = bm.edge_exists(bm.l[l_tag_prev].v, bm.l[l_iter].v);
                if e == NIL || !bm.eo_test(e, EDGE_OUT) {
                    loops_split.push([l_tag_prev, l_iter]);
                }
            }
            l_tag_prev = l_iter;
        }
    }
    if loops_split.is_empty() {
        return 0;
    }
    if !bm.loop_is_adjacent(l_tag_first, l_tag_prev) && !(loops_split[0][0] == l_tag_first && loops_split[0][1] == l_tag_prev) {
        loops_split.push([l_tag_first, l_tag_prev]);
    }
    if check_degenerate {
        face_splits_check_legal(bm, f, &mut loops_split);
    } else {
        face_splits_check_optimal(bm, f, &mut loops_split);
    }
    let verts_pair: Vec<[u32; 2]> = loops_split.iter().filter(|p| p[0] != NIL).map(|p| [bm.l[p[0]].v, bm.l[p[1]].v]).collect();
    let mut deferred: Vec<[u32; 2]> = Vec::new();
    let mut result = 1;
    for vp in &verts_pair {
        let edge_exists = bm.edge_exists(vp[0], vp[1]) != NIL;
        let la = bm.face_vert_share_loop(f, vp[0]);
        let lb = if la != NIL { bm.face_vert_share_loop(f, vp[1]) } else { NIL };
        let (f_new, l_new) = if la != NIL && lb != NIL {
            let (f_new, l_new) = bm.face_split(f, la, lb, None, edge_exists);
            if edge_exists {
                let mut slot: Option<usize> = None;
                for (j, &lj) in [la, lb].iter().enumerate() {
                    if face_find_double(bm, bm.l[lj].f) != NIL {
                        let k = *slot.get_or_insert_with(|| {
                            deferred.push([NIL, NIL]);
                            deferred.len() - 1
                        });
                        deferred[k][j] = lj;
                    }
                }
            }
            (f_new, l_new)
        } else {
            (NIL, NIL)
        };
        if l_new == NIL || f_new == NIL {
            result = -1;
            break;
        }
        f = f_new;
        let e = bm.l[l_new].e;
        bm.eo_enable(e, EDGE_OUT);
    }
    for p in &deferred {
        for &l in p {
            if l != NIL {
                let lf = bm.l[l].f;
                bm.face_kill(lf);
            }
        }
    }
    result
}

/// `bmesh.ops.connect_verts(bm, verts, faces_exclude, check_degenerate)`: returns `edges.out`.
pub fn connect_verts(bm: &mut BMesh, verts: &[u32], faces_exclude: &[u32], check_degenerate: bool) -> Result<Vec<u32>, String> {
    exec(bm, NORMALS_CALC, |bm| {
        for &f in faces_exclude {
            bm.fo_enable(f, FACE_EXCLUDE);
        }
        // BLI_LINKSTACK: push to the head, pop from the head.
        let mut faces: Vec<u32> = Vec::new();
        for &v in verts {
            bm.vo_enable(v, VERT_INPUT);
            for l in bm.vert_loops(v) {
                let f = bm.l[l].f;
                if !bm.fo_test(f, FACE_EXCLUDE) && !bm.fo_test(f, FACE_TAG) {
                    bm.fo_enable(f, FACE_TAG);
                    if bm.f[f].len > 3 {
                        faces.push(f);
                    }
                }
                let (lp, ln) = (bm.l[l].prev, bm.l[l].next);
                if bm.vo_test(bm.l[lp].v, VERT_INPUT) {
                    let e = bm.l[lp].e;
                    bm.eo_enable(e, EDGE_OUT_ADJ);
                }
                if bm.vo_test(bm.l[ln].v, VERT_INPUT) {
                    let e = bm.l[l].e;
                    bm.eo_enable(e, EDGE_OUT_ADJ);
                }
            }
        }
        let mut err = None;
        while let Some(f) = faces.pop() {
            if face_connect_verts(bm, f, check_degenerate) == -1 {
                err = Some("connect_verts: Could not connect vertices".to_string());
            }
        }
        if let Some(e) = err {
            return Err(e);
        }
        Ok(bm.edges().into_iter().filter(|&e| bm.eo_test(e, EDGE_OUT | EDGE_OUT_ADJ)).collect())
    })
}

pub fn op_connect_verts(bm: &mut BMesh, args: &Value) -> Result<Value, String> {
    let verts = arg_verts(bm, args, "verts");
    let fex = arg_faces(bm, args, "faces_exclude");
    let edges = connect_verts(bm, &verts, &fex, arg_bool(args, "check_degenerate", false))?;
    Ok(json!({ "edges": out_elems("e", &edges) }))
}
