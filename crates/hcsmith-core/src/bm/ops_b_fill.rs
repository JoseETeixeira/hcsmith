//! Fill ops of lane M2-B: `holes_fill` (bmo_fill_holes.cc) with `BM_mesh_edgenet`
//! (tools/bmesh_edgenet.cc) and `face_attribute_fill` (bmo_fill_attribute.cc).

use crate::bm::mesh::*;
use crate::bm::ops_a::{exec, NORMALS_CALC};
use super::ops_b_kernel::*;
use serde_json::{json, Value};

// ---------------------------------------------------------------------- BM_mesh_edgenet

#[derive(Clone, Copy)]
struct VertNetInfo {
    prev: u32,
    pass: i32,
    face: i32,
    flag: i32,
}
const VNINFO_FLAG_IS_MIXFACE: i32 = 1;

fn edge_step_ok(bm: &BMesh, e: u32) -> bool {
    let l = bm.e[e].l;
    bm.e[e].hflag & TAG != 0 && (l == NIL || l == bm.l[l].radial_next)
}
fn edge_face(bm: &BMesh, e: u32) -> i32 {
    let l = bm.e[e].l;
    if l == NIL {
        -1
    } else {
        bm.f[bm.l[l].f].index
    }
}

struct Net {
    vn: Vec<VertNetInfo>,
}

impl Net {
    /// `bm_edgenet_path_from_pass`: the vertices in walk order (the C list prepends them).
    fn path_from_pass(&self, mut v: u32) -> Vec<u32> {
        let pass = self.vn[v as usize].pass;
        let mut out = Vec::new();
        loop {
            out.push(v);
            v = self.vn[v as usize].prev;
            if self.vn[v as usize].pass != pass {
                break;
            }
        }
        out
    }

    /// `bm_edgenet_path_check_overlap`: the C list prepends the walk from `v1`, then the walk
    /// from `v2`, so the array is reverse(walk v2) then reverse(walk v1).
    fn path_check_overlap(&self, bm: &BMesh, v1: u32, v2: u32) -> bool {
        let a = self.path_from_pass(v1);
        let b = self.path_from_pass(v2);
        let mut vs: Vec<u32> = b.into_iter().rev().collect();
        vs.extend(a.into_iter().rev());
        if vs.is_empty() {
            return false;
        }
        face_exists_overlap_subset(bm, &vs)
    }

    /// `bm_edgenet_path_step`: `v_ls` is a stack (the top is the list head).
    fn path_step(&mut self, bm: &BMesh, mut v_curr: u32, v_ls: &mut Vec<u32>) -> u32 {
        loop {
            let mut tot = 0u32;
            let mut v_ls_tot = 0u32;
            let vc = self.vn[v_curr as usize];
            for e in bm.vert_edges(v_curr) {
                let v_next = bm.edge_other_vert(e, v_curr);
                if v_next != vc.prev {
                    if edge_step_ok(bm, e) {
                        let vnx = self.vn[v_next as usize];
                        if vc.pass != vnx.pass {
                            if vc.pass == -vnx.pass {
                                if (vc.flag & VNINFO_FLAG_IS_MIXFACE != 0 || vnx.flag & VNINFO_FLAG_IS_MIXFACE != 0) && !self.path_check_overlap(bm, v_curr, v_next) {
                                    return e;
                                }
                            } else {
                                let face = edge_face(bm, e);
                                let mut flag = vnx.flag & !VNINFO_FLAG_IS_MIXFACE;
                                if vc.flag & VNINFO_FLAG_IS_MIXFACE != 0 || face == -1 || face != vc.face {
                                    flag |= VNINFO_FLAG_IS_MIXFACE;
                                }
                                self.vn[v_next as usize] = VertNetInfo { prev: v_curr, pass: vc.pass, face, flag };
                                v_ls.push(v_next);
                                v_ls_tot += 1;
                            }
                        }
                    }
                    tot += 1;
                }
            }
            if v_ls_tot == 1 && tot == 1 {
                v_curr = v_ls.pop().unwrap();
                continue;
            }
            return NIL;
        }
    }

    /// `bm_edgenet_path_calc`: the path vertices and the cost, or None.
    fn path_calc(&mut self, bm: &mut BMesh, e: u32, pass_nr: i32, path_cost_max: u32) -> Option<(Vec<u32>, u32)> {
        let f_index = edge_face(bm, e);
        let (v1, v2) = (bm.e[e].v1, bm.e[e].v2);
        let flag = if f_index == -1 { VNINFO_FLAG_IS_MIXFACE } else { 0 };
        self.vn[v1 as usize] = VertNetInfo { prev: v2, pass: pass_nr, face: f_index, flag };
        self.vn[v2 as usize] = VertNetInfo { prev: v1, pass: -pass_nr, face: f_index, flag };
        let mut v_ls_prev: Vec<u32> = vec![v1, v2];
        let mut v_ls_next: Vec<u32> = Vec::new();
        let mut path_cost_accum = 0u32;
        loop {
            let mut found = false;
            if path_cost_accum >= path_cost_max {
                return None;
            }
            while let Some(v) = v_ls_prev.pop() {
                let old_len = v_ls_next.len();
                let e_found = self.path_step(bm, v, &mut v_ls_next);
                if e_found != NIL {
                    let a = self.path_from_pass(bm.e[e_found].v1);
                    let b = self.path_from_pass(bm.e[e_found].v2);
                    // List: reverse(b) then a.
                    let mut path: Vec<u32> = b.into_iter().rev().collect();
                    path.extend(a);
                    return Some((path, path_cost_accum));
                }
                if v_ls_next.len() != old_len {
                    found = true;
                }
            }
            path_cost_accum += 1;
            // The C code swaps the list heads: the next list becomes the previous list.
            std::mem::swap(&mut v_ls_prev, &mut v_ls_next);
            v_ls_next.clear();
            if !found {
                break;
            }
        }
        bm.e[e].hflag &= !TAG;
        None
    }

    /// `bm_edgenet_path_calc_best`.
    fn path_calc_best(&mut self, bm: &mut BMesh, e: u32, pass_nr: &mut i32, path_cost_max: u32) -> Option<Vec<u32>> {
        let r = self.path_calc(bm, e, *pass_nr, path_cost_max);
        *pass_nr += 1;
        let (mut path, mut path_cost) = r?;
        if path_cost < 1 {
            return Some(path);
        }
        let vert_arr = path.clone();
        let path_len = vert_arr.len();
        let mut i_prev = path_len - 1;
        for i in 0..path_len {
            let e_other = bm.edge_exists(vert_arr[i], vert_arr[i_prev]);
            if e_other != e {
                let t = self.path_calc(bm, e_other, *pass_nr, path_cost);
                *pass_nr += 1;
                if let Some((p, c)) = t {
                    path = p;
                    path_cost = c;
                }
            }
            i_prev = i;
        }
        Some(path)
    }
}

/// `BM_mesh_edgenet(bm, use_edge_tag, use_new_face_tag)`.
pub fn mesh_edgenet(bm: &mut BMesh, use_edge_tag: bool, use_new_face_tag: bool) {
    let mut net = Net { vn: vec![VertNetInfo { prev: NIL, pass: 0, face: 0, flag: 0 }; bm.v.capacity()] };
    let mut edge_queue: Vec<u32> = Vec::new();
    let mut pass_nr = 1i32;
    if !use_edge_tag {
        for e in bm.edges() {
            let ok = edge_step_ok(bm, e);
            if ok {
                bm.e[e].hflag |= TAG;
            } else {
                bm.e[e].hflag &= !TAG;
            }
        }
    }
    bm.index_ensure(DIRTY_VERT | DIRTY_FACE);
    loop {
        // bm_edgenet_edge_get_next
        let mut e = NIL;
        while let Some(x) = edge_queue.pop() {
            if edge_step_ok(bm, x) {
                e = x;
                break;
            }
        }
        if e == NIL {
            if let Some(x) = bm.edges().into_iter().find(|&x| edge_step_ok(bm, x)) {
                e = x;
            }
        }
        if e == NIL {
            break;
        }
        if net.vn.len() < bm.v.capacity() {
            net.vn.resize(bm.v.capacity(), VertNetInfo { prev: NIL, pass: 0, face: 0, flag: 0 });
        }
        let path = net.path_calc_best(bm, e, &mut pass_nr, u32::MAX);
        if let Some(path) = path {
            let edges = bm.edges_from_verts(&path).expect("edgenet: path edges");
            let f = bm.face_create(&path, &edges, None, false);
            for l in bm.face_loops(f) {
                let le = bm.l[l].e;
                if edge_step_ok(bm, le) {
                    edge_queue.push(le);
                }
            }
            if use_new_face_tag {
                bm.f[f].hflag |= TAG;
            }
            bm.f[f].index = bm.totface() as i32 - 1;
        }
    }
    bm.index_dirty |= DIRTY_FACE | DIRTY_LOOP;
}

// ---------------------------------------------------------------------- face_attribute_fill

fn loop_is_all_radial_tag(bm: &BMesh, l: u32) -> bool {
    let mut it = bm.l[l].radial_next;
    loop {
        if bm.f[bm.l[it].f].hflag & TAG == 0 {
            return false;
        }
        it = bm.l[it].radial_next;
        if it == bm.l[l].radial_next {
            return true;
        }
    }
}

fn face_copy_shared_all(bm: &mut BMesh, l: u32, use_normals: bool, use_data: bool) {
    let mut l_other = bm.l[l].radial_next;
    while bm.f[bm.l[l_other].f].hflag & TAG != 0 {
        l_other = bm.l[l_other].radial_next;
    }
    let f = bm.l[l].f;
    let f_other = bm.l[l_other].f;
    if use_data {
        bm.face_attrs_copy(f_other, f);
        face_copy_shared(bm, f, &|bm: &BMesh, ls: u32| bm.f[bm.l[ls].f].hflag & TAG == 0);
    }
    if use_normals && bm.l[l].v == bm.l[l_other].v {
        bm.face_normal_flip(f);
    }
}

/// `bmesh_face_attribute_fill`: returns the number of faces done.
fn face_attribute_fill_impl(bm: &mut BMesh, use_normals: bool, use_data: bool) -> usize {
    let mut q_prev: Vec<u32> = Vec::new();
    let mut q_next: Vec<u32> = Vec::new();
    let mut face_tot = 0;
    for f in bm.faces() {
        if bm.f[f].hflag & TAG != 0 {
            for l in bm.face_loops(f) {
                if !loop_is_all_radial_tag(bm, l) {
                    q_prev.push(l);
                }
            }
        }
    }
    while !q_prev.is_empty() {
        while let Some(l) = q_prev.pop() {
            let f = bm.l[l].f;
            if bm.f[f].hflag & TAG != 0 {
                bm.f[f].hflag &= !TAG;
                let mut l_iter = bm.l[l].next;
                loop {
                    let mut lr = bm.l[l_iter].radial_next;
                    if lr != l_iter {
                        loop {
                            if bm.f[bm.l[lr].f].hflag & TAG != 0 {
                                q_next.push(lr);
                            }
                            lr = bm.l[lr].radial_next;
                            if lr == l_iter {
                                break;
                            }
                        }
                    }
                    l_iter = bm.l[l_iter].next;
                    if l_iter == l {
                        break;
                    }
                }
                face_copy_shared_all(bm, l, use_normals, use_data);
                face_tot += 1;
            }
        }
        std::mem::swap(&mut q_prev, &mut q_next);
    }
    face_tot
}

/// `bmo_face_attribute_fill_exec`: returns `faces_fail.out`.
pub fn face_attribute_fill(bm: &mut BMesh, faces: &[u32], use_normals: bool, use_data: bool) -> Vec<u32> {
    exec(bm, NORMALS_CALC, |bm| {
        hflag_disable_all(bm, false, false, true, TAG);
        for &f in faces {
            bm.f[f].hflag |= TAG;
        }
        let n = face_attribute_fill_impl(bm, use_normals, use_data);
        if n != faces.len() {
            bm.faces().into_iter().filter(|&f| bm.f[f].hflag & TAG != 0).collect()
        } else {
            Vec::new()
        }
    })
}

/// `recalc_face_normals` when the op table has it (lane M2-A); else only the face normals.
fn recalc_face_normals(bm: &mut BMesh, faces: &[u32]) {
    let has = crate::bm::names().contains(&"recalc_face_normals");
    if has {
        let _ = crate::bm::run(bm, "recalc_face_normals", &json!({ "faces": crate::bm::out_elems("f", faces) }));
    }
}

// ---------------------------------------------------------------------- holes_fill

/// `bmesh.ops.holes_fill(bm, edges, sides)` (`bmo_holes_fill_exec`): returns `faces.out`.
pub fn holes_fill(bm: &mut BMesh, edges: &[u32], sides: u32) -> Vec<u32> {
    exec(bm, NORMALS_CALC, |bm| {
        hflag_disable_all(bm, false, true, true, TAG);
        for &e in edges {
            bm.e[e].hflag |= TAG;
        }
        mesh_edgenet(bm, true, true);
        if sides != 0 {
            let out: Vec<u32> = bm.faces().into_iter().filter(|&f| bm.f[f].hflag & TAG != 0).collect();
            for f in out {
                if bm.f[f].len > sides {
                    bm.face_kill(f);
                }
            }
        }
        let faces_out: Vec<u32> = bm.faces().into_iter().filter(|&f| bm.f[f].hflag & TAG != 0).collect();
        let fail = face_attribute_fill(bm, &faces_out, true, true);
        if !fail.is_empty() {
            for &f in &fail {
                bm.face_normal_update(f);
            }
            recalc_face_normals(bm, &fail);
        }
        faces_out
    })
}

pub fn op_holes_fill(bm: &mut BMesh, args: &Value) -> Result<Value, String> {
    let edges = super::arg_edges(bm, args, "edges");
    let sides = args.get("sides").and_then(Value::as_u64).unwrap_or(0) as u32;
    let f = holes_fill(bm, &edges, sides);
    Ok(json!({ "faces": crate::bm::out_elems("f", &f) }))
}

/// `bmesh.ops.edgenet_fill(bm, edges, mat_nr, use_smooth, sides)` (`bmo_edgenet_fill_exec`):
/// returns `faces.out`. Blender does not use `sides`.
pub fn edgenet_fill(bm: &mut BMesh, edges: &[u32], mat_nr: i32, use_smooth: bool) -> Vec<u32> {
    exec(bm, NORMALS_CALC, |bm| {
        if bm.totvert() == 0 || bm.totedge() == 0 {
            return Vec::new();
        }
        hflag_disable_all(bm, false, true, false, TAG);
        for &e in edges {
            bm.e[e].hflag |= TAG;
        }
        hflag_disable_all(bm, false, false, true, TAG);
        mesh_edgenet(bm, true, true);
        let faces_out: Vec<u32> = bm.faces().into_iter().filter(|&f| bm.f[f].hflag & TAG != 0).collect();
        for &f in &faces_out {
            bm.f[f].mat_nr = mat_nr as _;
            if use_smooth {
                bm.f[f].hflag |= SMOOTH;
            }
            bm.face_normal_update(f);
        }
        let fail = face_attribute_fill(bm, &faces_out, true, true);
        if !fail.is_empty() {
            recalc_face_normals(bm, &fail);
        }
        faces_out
    })
}

pub fn op_edgenet_fill(bm: &mut BMesh, args: &Value) -> Result<Value, String> {
    let edges = super::arg_edges(bm, args, "edges");
    let mat_nr = args.get("mat_nr").and_then(Value::as_i64).unwrap_or(0) as i32;
    let f = edgenet_fill(bm, &edges, mat_nr, crate::bm::arg_bool(args, "use_smooth", false));
    Ok(json!({ "faces": crate::bm::out_elems("f", &f) }))
}
