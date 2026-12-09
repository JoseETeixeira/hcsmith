//! `bisect_plane` of lane M2-B: bmo_bisect_plane.cc with `BM_mesh_bisect_plane`
//! (tools/bmesh_bisect_plane.cc).
//!
//! Blender keeps the per-vertex temporary values in `v->head.index` (direction, skip) and `v->no`
//! (distance, sort value, loop index). hcsmith keeps them in side tables by slot. The vertex
//! normals are made again at the end (`NORMALS_CALC`), so the result is the same.

use super::ops_b_kernel::*;
use super::geom_slots;
use crate::bm::mesh::*;
use crate::bm::ops_a::{exec, NORMALS_CALC};
use crate::bm::{arg_bool, arg_f32, arg_vec3};
use serde_json::{json, Value};

const ELE_NEW: u16 = 1;
const ELE_CUT: u16 = 2;
const ELE_INPUT: u16 = 4;

struct Side {
    dir: Vec<i16>,
    skip: Vec<bool>,
    dist: Vec<f32>,
    sortval: Vec<f32>,
    loopindex: Vec<u32>,
}

impl Side {
    fn ensure(&mut self, cap: usize) {
        if self.dir.len() < cap {
            self.dir.resize(cap, 0);
            // A new vertex has index -1: both shorts are -1 (skip is true).
            self.skip.resize(cap, true);
            self.dist.resize(cap, 0.0);
            self.sortval.resize(cap, 0.0);
            self.loopindex.resize(cap, 0);
        }
    }
}

#[inline]
fn plane_point_side_v3(plane: &[f32; 4], co: [f32; 3]) -> f32 {
    co[0] * plane[0] + co[1] * plane[1] + co[2] * plane[2] + plane[3]
}

/// `plane_point_test_v3`.
fn plane_point_test_v3(plane: &[f32; 4], co: [f32; 3], eps: f32) -> (i16, f32) {
    let f = plane_point_side_v3(plane, co);
    if f <= -eps {
        (-1, f)
    } else if f >= eps {
        (1, f)
    } else {
        (0, f)
    }
}

#[inline]
fn is_center(bm: &BMesh, v: u32) -> bool {
    bm.v[v].hflag & TAG != 0
}

/// `bm_face_bisect_verts`.
fn face_bisect_verts(bm: &mut BMesh, sd: &mut Side, f: u32, plane: &[f32; 4], oflag_center: u16, oflag_new: u16) {
    let f_len_orig = bm.f[f].len;
    let mut vert_split_arr: Vec<u32> = Vec::new();
    let mut use_dirs = [false; 3];
    let mut is_inside = false;
    let mut face_has_center_edge = false;
    let l_first = bm.f[f].l_first;
    let mut l_iter = l_first;
    loop {
        let v = bm.l[l_iter].v;
        if is_center(bm, v) {
            let pv = bm.l[bm.l[l_iter].prev].v;
            let nv = bm.l[bm.l[l_iter].next].v;
            sd.skip[v as usize] = (sd.dir[pv as usize] ^ sd.dir[nv as usize]) == 0;
            vert_split_arr.push(v);
            if !face_has_center_edge && is_center(bm, pv) {
                face_has_center_edge = true;
            }
        }
        use_dirs[(sd.dir[v as usize] + 1) as usize] = true;
        l_iter = bm.l[l_iter].next;
        if l_iter == l_first {
            break;
        }
    }

    if !(vert_split_arr.len() > 1 && use_dirs[0] && use_dirs[2]) {
        return;
    }
    if vert_split_arr.len() == 2 {
        let l_a = bm.face_vert_share_loop(f, vert_split_arr[0]);
        let l_b = bm.face_vert_share_loop(f, vert_split_arr[1]);
        let (_f_new, l_new) = bm.face_split(f, l_a, l_b, None, true);
        if l_new != NIL {
            if oflag_center | oflag_new != 0 {
                let e = bm.l[l_new].e;
                bm.eo_enable(e, oflag_center | oflag_new);
            }
            if oflag_new != 0 {
                let nf = bm.l[l_new].f;
                bm.fo_enable(nf, oflag_new);
            }
        }
        return;
    }

    // Less common case: more than one cut.
    if face_has_center_edge {
        let mut i = 0u32;
        let mut l = l_first;
        loop {
            sd.loopindex[bm.l[l].v as usize] = i;
            i += 1;
            l = bm.l[l].next;
            if l == l_first {
                break;
            }
        }
        let mut l_first_non_center = l_first;
        while is_center(bm, bm.l[l_first_non_center].v) {
            l_first_non_center = bm.l[l_first_non_center].next;
        }
        let mut l_iter = l_first_non_center;
        loop {
            let v = bm.l[l_iter].v;
            let lnext = bm.l[l_iter].next;
            if !sd.skip[v as usize] && is_center(bm, v) && is_center(bm, bm.l[lnext].v) {
                let l_prev = bm.l[l_iter].prev;
                let mut l_next = bm.l[lnext].next;
                while is_center(bm, bm.l[l_next].v) {
                    l_next = bm.l[l_next].next;
                }
                if (sd.dir[bm.l[l_prev].v as usize] ^ sd.dir[bm.l[l_next].v as usize]) == 0 {
                    let mut li = bm.l[l_prev].next;
                    while li != l_next {
                        sd.skip[bm.l[li].v as usize] = true;
                        li = bm.l[li].next;
                    }
                }
                l_iter = bm.l[l_next].prev;
            }
            // `continue` in a do-while goes to the condition.
            l_iter = bm.l[l_iter].next;
            if l_iter == l_first_non_center {
                break;
            }
        }
    }

    // The direction to sort the vertices across the face.
    let (sort_dir, len) = normalize_v3_len(cross3(bm.f[f].no, [plane[0], plane[1], plane[2]]));
    if len == 0.0 {
        // Blender looks for 2 different vertices, but its loop has no `break`, so it always
        // reaches `i == STACK_SIZE` and stops here.
        return;
    }
    for &v in &vert_split_arr {
        sd.sortval[v as usize] = dot3(sort_dir, bm.v[v].co);
    }
    {
        let sv = &sd.sortval;
        std_sort(&mut vert_split_arr, &|a: &u32, b: &u32| sv[*a as usize] < sv[*b as usize]);
    }

    let mut face_split_arr: Vec<u32> = vec![f];
    for i in 0..vert_split_arr.len() - 1 {
        let v_a = vert_split_arr[i];
        let v_b = vert_split_arr[i + 1];
        if face_has_center_edge {
            let d = (sd.loopindex[v_a as usize] as i32 - sd.loopindex[v_b as usize] as i32).unsigned_abs();
            if d == 1 || d == f_len_orig - 1 {
                continue;
            }
        }
        if !sd.skip[v_a as usize] {
            is_inside = !is_inside;
        }
        if is_inside {
            let mut found = None;
            for (j, &fs) in face_split_arr.iter().enumerate() {
                let l_a = bm.face_vert_share_loop(fs, v_a);
                if l_a != NIL {
                    let l_b = bm.face_vert_share_loop(fs, v_b);
                    if l_b != NIL {
                        found = Some((j, l_a, l_b));
                        break;
                    }
                }
            }
            if let Some((j, l_a, l_b)) = found {
                if !bm.loop_is_adjacent(l_a, l_b) {
                    let fj = face_split_arr[j];
                    let (f_tmp, l_new) = bm.face_split(fj, l_a, l_b, None, true);
                    if l_new != NIL {
                        if oflag_center | oflag_new != 0 {
                            let e = bm.l[l_new].e;
                            bm.eo_enable(e, oflag_center | oflag_new);
                        }
                        if oflag_new != 0 {
                            let nf = bm.l[l_new].f;
                            bm.fo_enable(nf, oflag_new);
                        }
                    }
                    if f_tmp != NIL && f_tmp != fj {
                        face_split_arr.push(f_tmp);
                    }
                }
            }
        }
    }
}

/// `BM_mesh_bisect_plane(bm, plane, use_snap_center, use_tag, oflag_center, oflag_new, eps)`.
pub fn mesh_bisect_plane(bm: &mut BMesh, plane: &[f32; 4], use_snap_center: bool, use_tag: bool, oflag_center: u16, oflag_new: u16, eps: f32) {
    let mut sd = Side { dir: Vec::new(), skip: Vec::new(), dist: Vec::new(), sortval: Vec::new(), loopindex: Vec::new() };
    sd.ensure(bm.v.capacity());
    // The old index gives the skip short of each vertex (it is only read for center vertices,
    // after it is set; the value here is only for completeness).
    for v in bm.verts() {
        sd.skip[v as usize] = ((bm.v[v].index as u32) >> 16) as u16 != 0;
    }
    let mut edges_arr: Vec<u32> = Vec::new();
    if use_tag {
        hflag_disable_all(bm, true, false, false, TAG);
        for e in bm.edges() {
            if bm.e[e].hflag & TAG != 0 {
                edges_arr.push(e);
                let (v1, v2) = (bm.e[e].v1, bm.e[e].v2);
                bm.v[v1].hflag |= TAG;
                bm.v[v2].hflag |= TAG;
            }
        }
    } else {
        for e in bm.edges() {
            bm.e[e].hflag |= TAG;
            edges_arr.push(e);
        }
        for f in bm.faces() {
            bm.f[f].hflag |= TAG;
        }
    }

    let mut deferred: Vec<u32> = Vec::new();
    for v in bm.verts() {
        if use_tag && bm.v[v].hflag & TAG == 0 {
            bm.v[v].hflag &= !TAG;
            sd.dir[v as usize] = 0;
            sd.dist[v as usize] = 0.0;
            continue;
        }
        bm.v[v].hflag &= !TAG;
        let (d, dist) = plane_point_test_v3(plane, bm.v[v].co, eps);
        sd.dir[v as usize] = d;
        sd.dist[v as usize] = dist;
        if d == 0 {
            if oflag_center != 0 {
                bm.vo_enable(v, oflag_center);
            }
            if use_snap_center {
                // closest_to_plane_v3
                let co = bm.v[v].co;
                let len_sq = plane[0] * plane[0] + plane[1] * plane[1] + plane[2] * plane[2];
                let side = plane_point_side_v3(plane, co);
                let c = madd3(co, [plane[0], plane[1], plane[2]], -side / len_sq);
                if c != co {
                    bm.v[v].co = c;
                    for f in bm.vert_faces(v) {
                        if !deferred.contains(&f) {
                            deferred.push(f);
                        }
                    }
                }
            }
        }
    }
    for f in deferred {
        bm.face_normal_update(f);
    }

    let mut face_stack: Vec<u32> = Vec::new();
    for &e in &edges_arr {
        let (ev1, ev2) = (bm.e[e].v1, bm.e[e].v2);
        let side = [sd.dir[ev1 as usize], sd.dir[ev2 as usize]];
        let dist = [sd.dist[ev1 as usize], sd.dist[ev2 as usize]];
        if side[0] != 0 && side[1] != 0 && side[0] != side[1] {
            let e_fac = dist[0] / (dist[0] - dist[1]);
            if bm.e[e].l != NIL {
                for l in bm.edge_loops(e) {
                    let lf = bm.l[l].f;
                    if bm.f[lf].hflag & TAG != 0 {
                        bm.f[lf].hflag &= !TAG;
                        face_stack.push(lf);
                    }
                }
            }
            let (v_new, e_new) = edge_split(bm, e, ev1, e_fac);
            sd.ensure(bm.v.capacity());
            if oflag_new != 0 {
                bm.eo_enable(e_new, oflag_new);
            }
            bm.v[v_new].hflag |= TAG;
            if oflag_new | oflag_center != 0 {
                bm.vo_enable(v_new, oflag_new | oflag_center);
            }
            sd.dir[v_new as usize] = 0;
            sd.dist[v_new as usize] = 0.0;
        } else if side[0] == 0 || side[1] == 0 {
            for (j, v) in [ev1, ev2].into_iter().enumerate() {
                if side[j] == 0 && !is_center(bm, v) {
                    bm.v[v].hflag |= TAG;
                    for l in bm.vert_loops(v) {
                        let lf = bm.l[l].f;
                        if bm.f[lf].hflag & TAG != 0 {
                            bm.f[lf].hflag &= !TAG;
                            face_stack.push(lf);
                        }
                    }
                }
            }
            if oflag_center != 0 && side[0] == 0 && side[1] == 0 {
                bm.eo_enable(e, oflag_center);
            }
        }
    }

    while let Some(f) = face_stack.pop() {
        sd.ensure(bm.v.capacity());
        face_bisect_verts(bm, &mut sd, f, plane, oflag_center, oflag_new);
    }
    bm.index_dirty |= DIRTY_VERT;
    // Blender writes the temporary values into `v->head.index` and `v->no`.
    for v in bm.verts() {
        let i = sd.dir.get(v as usize).copied().unwrap_or(0) as u16 as u32 | ((sd.skip.get(v as usize).copied().unwrap_or(false) as u32) << 16);
        bm.v[v].index = i as i32;
    }
}

/// `bmesh.ops.bisect_plane(bm, geom, dist, plane_co, plane_no, use_snap_center, clear_outer,
/// clear_inner)`: returns (`geom_cut.out`, `geom.out`) as (kind, slot) lists.
#[allow(clippy::too_many_arguments)]
pub fn bisect_plane(bm: &mut BMesh, geom: &[(char, u32)], dist: f32, plane_co: [f32; 3], plane_no: [f32; 3], use_snap_center: bool, clear_outer: bool, clear_inner: bool) -> Result<(Vec<(char, u32)>, Vec<(char, u32)>), String> {
    if plane_no == [0.0; 3] {
        return Err("bisect_plane: Zero normal given".into());
    }
    Ok(exec(bm, NORMALS_CALC, |bm| {
        let plane = [plane_no[0], plane_no[1], plane_no[2], -(plane_no[0] * plane_co[0] + plane_no[1] * plane_co[1] + plane_no[2] * plane_co[2])];
        hflag_disable_all(bm, false, true, true, TAG);
        for &(k, s) in geom {
            match k {
                'e' => bm.e[s].hflag |= TAG,
                'f' => bm.f[s].hflag |= TAG,
                _ => {}
            }
        }
        for &(k, s) in geom {
            match k {
                'v' => bm.vo_enable(s, ELE_INPUT),
                'e' => bm.eo_enable(s, ELE_INPUT),
                'f' => bm.fo_enable(s, ELE_INPUT),
                _ => {}
            }
        }
        mesh_bisect_plane(bm, &plane, use_snap_center, true, ELE_CUT, ELE_NEW, dist);
        if clear_outer || clear_inner {
            let mut po = plane;
            let mut pi = plane;
            po[3] = plane[3] - dist;
            pi[3] = plane[3] + dist;
            let mut stack: Vec<u32> = Vec::new();
            for &(k, v) in geom {
                if k != 'v' {
                    continue;
                }
                let co = bm.v[v].co;
                if (clear_outer && plane_point_side_v3(&po, co) > 0.0) || (clear_inner && plane_point_side_v3(&pi, co) < 0.0) {
                    stack.push(v);
                }
            }
            while let Some(v) = stack.pop() {
                if bm.v.is_used(v) {
                    bm.vert_kill(v);
                }
            }
        }
        let fl = ELE_NEW | ELE_INPUT;
        let mut gout: Vec<(char, u32)> = Vec::new();
        gout.extend(bm.verts().into_iter().filter(|&v| bm.vo_test(v, fl)).map(|v| ('v', v)));
        gout.extend(bm.edges().into_iter().filter(|&e| bm.eo_test(e, fl)).map(|e| ('e', e)));
        gout.extend(bm.faces().into_iter().filter(|&f| bm.fo_test(f, fl)).map(|f| ('f', f)));
        let mut gcut: Vec<(char, u32)> = Vec::new();
        gcut.extend(bm.verts().into_iter().filter(|&v| bm.vo_test(v, ELE_CUT)).map(|v| ('v', v)));
        gcut.extend(bm.edges().into_iter().filter(|&e| bm.eo_test(e, ELE_CUT)).map(|e| ('e', e)));
        (gcut, gout)
    }))
}

fn out_geom(g: &[(char, u32)]) -> Value {
    Value::Array(g.iter().map(|&(k, s)| json!({ k.to_string(): s })).collect())
}

pub fn op_bisect_plane(bm: &mut BMesh, args: &Value) -> Result<Value, String> {
    let geom = geom_slots(bm, args, "geom");
    let co = arg_vec3(args, "plane_co").unwrap_or([0.0; 3]);
    let no = arg_vec3(args, "plane_no").unwrap_or([0.0; 3]);
    let (gcut, gout) = bisect_plane(bm, &geom, arg_f32(args, "dist", 0.0), co, no, arg_bool(args, "use_snap_center", false), arg_bool(args, "clear_outer", false), arg_bool(args, "clear_inner", false))?;
    Ok(json!({ "geom_cut": out_geom(&gcut), "geom": out_geom(&gout) }))
}
