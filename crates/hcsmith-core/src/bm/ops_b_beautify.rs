//! `beautify_fill` and `triangle_fill` of lane M2-B: ports of `bmo_beautify.cc`,
//! `tools/bmesh_beautify.cc` (`BM_mesh_beautify_fill`), `bmo_triangulate.cc`
//! (`bmo_triangle_fill_exec`) and the BMesh functions that they call: `BM_edge_rotate`,
//! `BM_faces_join` (`BM_faces_join_pair`), `BM_face_create_ngon` (Blender 5.2).
//!
//! Order rule: `BM_mesh_beautify_fill` keeps the edge states with vertex indices
//! (`BM_elem_index_get`). hcsmith uses the vertex slots; they are unique. The result is the same
//! as in Blender when the vertex indices of the mesh are valid.

use crate::bm::mesh::*;
use crate::bm::ops_a::{exec, NORMALS_CALC};
use super::ops_b_connect::face_find_double;
use super::ops_b_kernel::*;
use super::ops_b_scanfill::{ScanFill, CALC_HOLES, CALC_LOOSE, CALC_POLYS};
use super::{arg_edges, arg_faces};
use crate::bm::{arg_bool, arg_vec3};
use crate::topomesh::rotate_beauty_area_v3;
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};

// ---------------------------------------------------------------------- BLI_heap

/// `BLI_heap` (a copy of the M1 port in topomesh.rs, which is private there).
struct BHeap {
    tree: Vec<usize>,
    nodes: Vec<(f32, usize, u32)>, // value, index in tree, ptr
}

impl BHeap {
    fn new() -> BHeap {
        BHeap { tree: Vec::new(), nodes: Vec::new() }
    }
    fn less(&self, a: usize, b: usize) -> bool {
        self.nodes[self.tree[a]].0 < self.nodes[self.tree[b]].0
    }
    fn swap(&mut self, i: usize, j: usize) {
        let (pi, pj) = (self.tree[i], self.tree[j]);
        self.nodes[pi].1 = j;
        self.tree[j] = pi;
        self.nodes[pj].1 = i;
        self.tree[i] = pj;
    }
    fn down(&mut self, mut i: usize) {
        let size = self.tree.len();
        loop {
            let l = 2 * i + 1;
            let r = 2 * i + 2;
            let mut s = i;
            if l < size && self.less(l, s) {
                s = l;
            }
            if r < size && self.less(r, s) {
                s = r;
            }
            if s == i {
                break;
            }
            self.swap(i, s);
            i = s;
        }
    }
    fn up(&mut self, mut i: usize) {
        while i > 0 {
            let p = (i - 1) >> 1;
            if self.less(p, i) {
                break;
            }
            self.swap(p, i);
            i = p;
        }
    }
    fn insert(&mut self, value: f32, ptr: u32) -> usize {
        let id = self.nodes.len();
        let idx = self.tree.len();
        self.nodes.push((value, idx, ptr));
        self.tree.push(id);
        self.up(idx);
        id
    }
    fn is_empty(&self) -> bool {
        self.tree.is_empty()
    }
    fn pop_min(&mut self) -> u32 {
        let ptr = self.nodes[self.tree[0]].2;
        let last = self.tree.len() - 1;
        if last > 0 {
            self.swap(0, last);
            self.tree.pop();
            self.down(0);
        } else {
            self.tree.pop();
        }
        ptr
    }
    fn remove(&mut self, node: usize) {
        let mut i = self.nodes[node].1;
        while i > 0 {
            let p = (i - 1) >> 1;
            self.swap(p, i);
            i = p;
        }
        self.pop_min();
    }
}

// ---------------------------------------------------------------------- BMesh functions

/// `BM_edge_face_pair` / `BM_edge_loop_pair`: the two loops of a manifold edge.
pub fn edge_loop_pair(bm: &BMesh, e: u32) -> Option<(u32, u32)> {
    let la = bm.e[e].l;
    if la == NIL {
        return None;
    }
    let lb = bm.l[la].radial_next;
    if lb != la && bm.l[lb].radial_next == la {
        Some((la, lb))
    } else {
        None
    }
}

/// `BM_face_other_vert_loop`.
fn face_other_vert_loop(bm: &BMesh, f: u32, v_prev: u32, v: u32) -> u32 {
    let l = bm.face_vert_share_loop(f, v);
    if l == NIL {
        return NIL;
    }
    if bm.l[bm.l[l].prev].v == v_prev {
        bm.l[l].next
    } else if bm.l[bm.l[l].next].v == v_prev {
        bm.l[l].prev
    } else {
        NIL
    }
}

/// `BM_edge_rotate_check`.
pub fn edge_rotate_check(bm: &BMesh, e: u32) -> bool {
    if let Some((la0, lb0)) = edge_loop_pair(bm, e) {
        let (fa, fb) = (bm.l[la0].f, bm.l[lb0].f);
        let (v1, v2) = (bm.e[e].v1, bm.e[e].v2);
        let la = face_other_vert_loop(bm, fa, v2, v1);
        let lb = face_other_vert_loop(bm, fb, v2, v1);
        if bm.l[la].v == bm.l[lb].v {
            return false;
        }
        let la = face_other_vert_loop(bm, fa, v1, v2);
        let lb = face_other_vert_loop(bm, fb, v1, v2);
        if bm.l[la].v == bm.l[lb].v {
            return false;
        }
        return true;
    }
    false
}

/// `BM_edge_calc_rotate`: (l1, l2).
fn edge_calc_rotate(bm: &BMesh, e: u32, ccw: bool) -> Option<(u32, u32)> {
    let (la, lb) = edge_loop_pair(bm, e)?;
    let (mut fa, mut fb) = (bm.l[la].f, bm.l[lb].f);
    let el = bm.e[e].l;
    let (v1, v2) = (bm.l[el].v, bm.l[bm.l[el].next].v);
    if !ccw {
        std::mem::swap(&mut fa, &mut fb);
    }
    let l1 = face_other_vert_loop(bm, fb, v2, v1);
    let l2 = face_other_vert_loop(bm, fa, v1, v2);
    if bm.l[l1].v == bm.l[l2].v {
        return None;
    }
    Some((l1, l2))
}

/// `BM_face_edge_share_loop`.
fn face_edge_share_loop(bm: &BMesh, f: u32, e: u32) -> u32 {
    bm.edge_loops(e).into_iter().find(|&l| bm.l[l].f == f).unwrap_or(NIL)
}

/// `bm_loop_systag_count_radial`.
fn loop_systag_count_radial(bm: &BMesh, l: u32, fl: u8) -> usize {
    let mut i = 0;
    let mut it = l;
    loop {
        if bm.f[bm.l[it].f].api_flag & fl != 0 {
            i += 1;
        }
        it = bm.l[it].radial_next;
        if it == l {
            break;
        }
    }
    i
}

/// `bm_vert_is_manifold_flagged`.
fn vert_is_manifold_flagged(bm: &BMesh, v: u32, fl: u8) -> bool {
    let first = bm.v[v].e;
    if first == NIL {
        return false;
    }
    let mut e = first;
    loop {
        let l0 = bm.e[e].l;
        if l0 == NIL {
            return false;
        }
        if bm.edge_is_boundary(bm.l[l0].e) {
            return false;
        }
        let mut l = l0;
        loop {
            if bm.f[bm.l[l].f].api_flag & fl == 0 {
                return false;
            }
            l = bm.l[l].radial_next;
            if l == l0 {
                break;
            }
        }
        e = bm.disk_edge_next(e, v);
        if e == first {
            break;
        }
    }
    true
}

/// `bm_edges_sort_winding` + `BM_face_create_ngon` (`BM_CREATE_NOP`).
fn face_create_ngon(bm: &mut BMesh, v1: u32, v2: u32, edges: &[u32], example: Option<u32>) -> u32 {
    face_create_ngon_ex(bm, v1, v2, edges, example, false)
}

/// `BM_face_create_ngon(bm, v1, v2, edges, len, example, create_flag)`: `no_double` is
/// `BM_CREATE_NO_DOUBLE`.
pub fn face_create_ngon_ex(bm: &mut BMesh, v1: u32, v2: u32, edges: &[u32], example: Option<u32>, no_double: bool) -> u32 {
    const MF: u8 = API_FLAG_MF;
    let len = edges.len();
    for &e in edges {
        bm.e[e].api_flag |= MF;
        let (a, b) = (bm.e[e].v1, bm.e[e].v2);
        bm.v[a].api_flag |= MF;
        bm.v[b].api_flag |= MF;
    }
    let clear = |bm: &mut BMesh| {
        for &e in edges {
            bm.e[e].api_flag &= !MF;
            let (a, b) = (bm.e[e].v1, bm.e[e].v2);
            bm.v[a].api_flag &= !MF;
            bm.v[b].api_flag &= !MF;
        }
    };
    let mut v_iter = v1;
    let mut e_first = bm.v[v1].e;
    let mut e_iter = e_first;
    let mut found = false;
    loop {
        if bm.e[e_iter].api_flag & MF != 0 && bm.edge_other_vert(e_iter, v_iter) == v2 {
            found = true;
            break;
        }
        e_iter = bm.disk_edge_next(e_iter, v_iter);
        if e_iter == e_first {
            break;
        }
    }
    if !found {
        clear(bm);
        return NIL;
    }
    let mut edges_sort = Vec::with_capacity(len);
    let mut verts_sort = Vec::with_capacity(len);
    loop {
        if bm.e[e_iter].api_flag & MF != 0 {
            if bm.v[v_iter].api_flag & MF == 0 {
                clear(bm);
                return NIL;
            }
            bm.e[e_iter].api_flag &= !MF;
            edges_sort.push(e_iter);
            bm.v[v_iter].api_flag &= !MF;
            verts_sort.push(v_iter);
            v_iter = bm.edge_other_vert(e_iter, v_iter);
            if edges_sort.len() == len {
                if v_iter != verts_sort[0] {
                    clear(bm);
                    return NIL;
                }
                break;
            }
            e_first = e_iter;
        }
        e_iter = bm.disk_edge_next(e_iter, v_iter);
        if e_iter == e_first {
            break;
        }
    }
    if edges_sort.len() != len {
        clear(bm);
        return NIL;
    }
    bm.face_create(&verts_sort, &edges_sort, example, no_double)
}

/// `BM_faces_join(bm, faces, totface, do_del, r_double)`: (new face, double face).
pub fn faces_join(bm: &mut BMesh, faces: &[u32], do_del: bool) -> (u32, u32) {
    const JF: u8 = API_FLAG_JF;
    if faces.is_empty() {
        return (NIL, NIL);
    }
    if faces.len() == 1 {
        return (faces[0], NIL);
    }
    for &f in faces {
        bm.f[f].api_flag |= JF;
    }
    let disable_faces = |bm: &mut BMesh| {
        for &f in faces {
            bm.f[f].api_flag &= !JF;
        }
    };
    let mut edges: Vec<u32> = Vec::new();
    let mut deledges: Vec<u32> = Vec::new();
    let mut delverts: Vec<u32> = Vec::new();
    let (mut v1, mut v2) = (NIL, NIL);
    for &f in faces {
        for l in bm.face_loops(f) {
            let rlen = loop_systag_count_radial(bm, l, JF);
            let e = bm.l[l].e;
            if rlen > 2 {
                disable_faces(bm);
                return (NIL, NIL);
            }
            if rlen == 1 {
                edges.push(e);
                if v1 == NIL {
                    v1 = bm.l[l].v;
                    v2 = bm.edge_other_vert(e, v1);
                }
            } else if rlen == 2 {
                let (ev1, ev2) = (bm.e[e].v1, bm.e[e].v2);
                let d1 = vert_is_manifold_flagged(bm, ev1, JF);
                let d2 = vert_is_manifold_flagged(bm, ev2, JF);
                if !d1 && !d2 && bm.e[e].api_flag & JF == 0 {
                    if bm.edge_face_count(e) <= 2 {
                        if do_del {
                            deledges.push(e);
                        }
                        bm.e[e].api_flag |= JF;
                    }
                } else {
                    if d1 && bm.v[ev1].api_flag & JF == 0 {
                        if do_del {
                            delverts.push(ev1);
                        }
                        bm.v[ev1].api_flag |= JF;
                    }
                    if d2 && bm.v[ev2].api_flag & JF == 0 {
                        if do_del {
                            delverts.push(ev2);
                        }
                        bm.v[ev2].api_flag |= JF;
                    }
                }
            }
        }
    }
    let mut f_new = if !edges.is_empty() { face_create_ngon(bm, v1, v2, &edges, Some(faces[0])) } else { NIL };
    if f_new == NIL {
        disable_faces(bm);
        return (NIL, NIL);
    }
    // r_double is always requested by the callers in this file.
    let f_existing = face_find_double(bm, f_new);
    let r_double = f_existing;
    let _ = &mut f_new;
    // Not reusing a face: copy the loop data of the joined faces.
    for l in bm.face_loops(f_new) {
        let mut l2 = bm.l[l].radial_next;
        while l2 != l {
            if bm.f[bm.l[l2].f].api_flag & JF != 0 {
                break;
            }
            l2 = bm.l[l2].radial_next;
        }
        if l2 != l {
            if bm.l[l2].v != bm.l[l].v {
                l2 = bm.l[l2].next;
            }
            bm.loop_attrs_copy(l2, l);
        }
    }
    disable_faces(bm);
    bm.f[f_new].api_flag &= !JF;
    if do_del {
        for e in deledges {
            bm.edge_kill(e);
        }
        for v in delverts {
            bm.vert_kill(v);
        }
    } else {
        for &f in faces {
            bm.face_kill(f);
        }
    }
    (f_new, r_double)
}

/// `BM_faces_join_pair(bm, l_a, l_b, do_del, &r_double)`.
pub fn faces_join_pair(bm: &mut BMesh, l_a: u32, l_b: u32, do_del: bool) -> (u32, u32) {
    if bm.l[l_a].v == bm.l[l_b].v {
        let f = bm.l[l_b].f;
        bm.loop_reverse(f);
    }
    let faces = [bm.l[l_a].f, bm.l[l_b].f];
    faces_join(bm, &faces, do_del)
}

pub const EDGEROT_CHECK_EXISTS: u32 = 1 << 0;
pub const EDGEROT_CHECK_SPLICE: u32 = 1 << 1;

/// `BM_edge_rotate(bm, e, ccw, check_flag)` (only the checks EXISTS and SPLICE).
pub fn edge_rotate(bm: &mut BMesh, e: u32, ccw: bool, check_flag: u32) -> u32 {
    if !edge_rotate_check(bm, e) {
        return NIL;
    }
    let Some((l1, l2)) = edge_calc_rotate(bm, e, ccw) else {
        return NIL;
    };
    let (v1, v2) = (bm.l[l1].v, bm.l[l2].v);
    if check_flag & EDGEROT_CHECK_EXISTS != 0 && bm.edge_exists(v1, v2) != NIL {
        return NIL;
    }
    let e_new = bm.edge_create(v1, v2, Some(e), check_flag & EDGEROT_CHECK_SPLICE != 0);
    let (f1, f2) = (bm.l[l1].f, bm.l[l2].f);
    let f_hflag_prev_1 = bm.f[f1].hflag;
    let f_hflag_prev_2 = bm.f[f2].hflag;
    // BM_edge_is_contiguous
    let is_flipped = !match edge_loop_pair(bm, e) {
        Some((la, lb)) => bm.l[la].v != bm.l[lb].v,
        None => false,
    };
    let la = face_edge_share_loop(bm, f1, e);
    let lb = face_edge_share_loop(bm, f2, e);
    let (f, f_double) = faces_join_pair(bm, la, lb, true);
    if f == NIL {
        return NIL;
    }
    let l1 = bm.face_vert_share_loop(f, v1);
    let l2 = if l1 != NIL { bm.face_vert_share_loop(f, v2) } else { NIL };
    let split_ok = l1 != NIL && l2 != NIL && bm.face_split(f, l1, l2, None, true).0 != NIL;
    if split_ok {
        if let Some((la, lb)) = edge_loop_pair(bm, e_new) {
            let (fa, fb) = (bm.l[la].f, bm.l[lb].f);
            bm.f[fa].hflag = f_hflag_prev_1;
            bm.f[fb].hflag = f_hflag_prev_2;
            if is_flipped {
                bm.face_normal_flip(fb);
                if ccw {
                    bm.e[e_new].l = bm.l[bm.e[e_new].l].radial_next;
                }
            }
        }
    } else {
        let _ = f_double;
        return NIL;
    }
    e_new
}

// ---------------------------------------------------------------------- BM_mesh_beautify_fill

const VERT_RESTRICT_TAG: u16 = 1 << 0;
const EDGE_RESTRICT_DEGENERATE: u16 = 1 << 1;

/// `normal_tri_v3`: (normal, length).
fn normal_tri_v3(v1: [f32; 3], v2: [f32; 3], v3: [f32; 3]) -> ([f32; 3], f32) {
    let n1 = sub3(v1, v2);
    let n2 = sub3(v2, v3);
    normalize_v3_len(cross3(n1, n2))
}

/// `angle_normalized_v3v3`.
fn angle_normalized_v3v3(v1: [f32; 3], v2: [f32; 3]) -> f32 {
    let safe_asinf = |x: f32| {
        if x <= -1.0 {
            -std::f32::consts::FRAC_PI_2
        } else if x >= 1.0 {
            std::f32::consts::FRAC_PI_2
        } else {
            x.asin()
        }
    };
    if dot3(v1, v2) >= 0.0 {
        return 2.0 * safe_asinf(len_v3v3(v1, v2) / 2.0);
    }
    let v2n = [-v2[0], -v2[1], -v2[2]];
    std::f32::consts::PI - 2.0 * safe_asinf(len_v3v3(v1, v2n) / 2.0)
}

/// `bm_edge_calc_rotate_beauty__angle`.
fn rotate_beauty_angle(v1: [f32; 3], v2: [f32; 3], v3: [f32; 3], v4: [f32; 3]) -> f32 {
    let (na, _) = normal_tri_v3(v2, v3, v4);
    let (nb, _) = normal_tri_v3(v2, v4, v1);
    let angle_24 = angle_normalized_v3v3(na, nb);
    let (na, la) = normal_tri_v3(v1, v2, v3);
    let (nb, lb) = normal_tri_v3(v1, v3, v4);
    if la == 0.0 || lb == 0.0 {
        return f32::MAX;
    }
    angle_normalized_v3v3(na, nb) - angle_24
}

/// `BM_verts_calc_rotate_beauty`.
fn verts_calc_rotate_beauty(bm: &BMesh, v1: u32, v2: u32, v3: u32, v4: u32, flag: u16, method: i32) -> f32 {
    if flag & VERT_RESTRICT_TAG != 0 && (bm.v[v1].hflag & TAG != 0) == (bm.v[v3].hflag & TAG != 0) {
        return f32::MAX;
    }
    if v1 == v3 {
        return f32::MAX;
    }
    let (c1, c2, c3, c4) = (bm.v[v1].co, bm.v[v2].co, bm.v[v3].co, bm.v[v4].co);
    match method {
        0 => rotate_beauty_area_v3(c1, c2, c3, c4, flag & EDGE_RESTRICT_DEGENERATE != 0),
        _ => rotate_beauty_angle(c1, c2, c3, c4),
    }
}

/// `bm_edge_calc_rotate_beauty`.
fn edge_calc_rotate_beauty(bm: &BMesh, e: u32, flag: u16, method: i32) -> f32 {
    let l = bm.e[e].l;
    let v1 = bm.l[bm.l[l].prev].v;
    let v2 = bm.l[l].v;
    let v3 = bm.l[bm.l[bm.l[l].radial_next].prev].v;
    let v4 = bm.l[bm.l[l].next].v;
    verts_calc_rotate_beauty(bm, v1, v2, v3, v4, flag, method)
}

type EdRotState = [u32; 4];

fn ord(a: u32, b: u32) -> (u32, u32) {
    if a > b {
        (b, a)
    } else {
        (a, b)
    }
}

/// `erot_state_ex`: (v_pair, f_pair) with vertex ids.
fn erot_state(bm: &BMesh, e: u32) -> ((u32, u32), (u32, u32)) {
    let l = bm.e[e].l;
    let v = ord(bm.e[e].v1, bm.e[e].v2);
    let f = ord(bm.l[bm.l[l].prev].v, bm.l[bm.l[bm.l[l].radial_next].prev].v);
    (v, f)
}

struct Beauty {
    heap: BHeap,
    table: Vec<Option<usize>>,
    states: Vec<HashSet<EdRotState>>,
    edge_array: Vec<u32>,
    /// `BM_elem_index_get` of the edges that this function set.
    index: HashMap<u32, usize>,
    flag: u16,
    method: i32,
}

impl Beauty {
    fn edge_in_array(&self, e: u32) -> Option<usize> {
        match self.index.get(&e) {
            Some(&i) if self.edge_array[i] == e => Some(i),
            _ => None,
        }
    }
    fn update_single(&mut self, bm: &BMesh, e: u32) {
        if let Some(i) = self.edge_in_array(e) {
            if let Some(n) = self.table[i].take() {
                self.heap.remove(n);
            }
            let (v, f) = erot_state(bm, e);
            // erot_state_alternate: the pairs are swapped.
            let alt = [f.0, f.1, v.0, v.1];
            if self.states[i].contains(&alt) {
                return;
            }
            let cost = edge_calc_rotate_beauty(bm, e, self.flag, self.method);
            self.table[i] = if cost < 0.0 { Some(self.heap.insert(cost, e)) } else { None };
        }
    }
}

/// `BM_mesh_beautify_fill`.
pub fn mesh_beautify_fill(bm: &mut BMesh, edge_array: Vec<u32>, flag: u16, method: i32, oflag_edge: u16, oflag_face: u16) {
    let n = edge_array.len();
    let mut b = Beauty {
        heap: BHeap::new(),
        table: vec![None; n],
        states: vec![HashSet::new(); n],
        edge_array,
        index: HashMap::new(),
        flag,
        method,
    };
    for i in 0..n {
        let e = b.edge_array[i];
        let cost = edge_calc_rotate_beauty(bm, e, flag, method);
        b.table[i] = if cost < 0.0 { Some(b.heap.insert(cost, e)) } else { None };
        b.index.insert(e, i);
    }
    while !b.heap.is_empty() {
        let e = b.heap.pop_min();
        let i = b.index[&e];
        b.table[i] = None;
        let e_new = edge_rotate(bm, e, false, EDGEROT_CHECK_EXISTS);
        if e_new != NIL {
            let (v, f) = erot_state(bm, e_new);
            b.states[i].insert([v.0, v.1, f.0, f.1]);
            b.edge_array[i] = e_new;
            b.index.insert(e_new, i);
            let l = bm.e[e_new].l;
            let lr = bm.l[l].radial_next;
            let e_arr = [bm.l[bm.l[l].next].e, bm.l[bm.l[l].prev].e, bm.l[bm.l[lr].next].e, bm.l[bm.l[lr].prev].e];
            for ea in e_arr {
                b.update_single(bm, ea);
            }
            if oflag_edge != 0 {
                bm.eo_enable(e_new, oflag_edge);
            }
            if oflag_face != 0 {
                let (fa, fb) = (bm.l[l].f, bm.l[lr].f);
                bm.fo_enable(fa, oflag_face);
                bm.fo_enable(fb, oflag_face);
            }
        }
    }
}

const BF_ELE_NEW: u16 = 1;
const BF_FACE_MARK: u16 = 2;

/// `bmo_beautify_fill_exec` (inside an op frame): returns `geom.out` (edges, then faces).
fn beautify_fill_impl(bm: &mut BMesh, faces: &[u32], edges: &[u32], use_restrict_tag: bool, method: i32) -> Vec<(char, u32)> {
    let flag = (if use_restrict_tag { VERT_RESTRICT_TAG } else { 0 }) | EDGE_RESTRICT_DEGENERATE;
    for &f in faces {
        if bm.f[f].len == 3 {
            bm.fo_enable(f, BF_FACE_MARK);
        }
    }
    for e in bm.edges() {
        bm.e[e].hflag &= !TAG;
    }
    let mut arr = Vec::new();
    for &e in edges {
        if edge_rotate_check(bm, e) {
            let l = bm.e[e].l;
            let lr = bm.l[l].radial_next;
            if bm.fo_test(bm.l[l].f, BF_FACE_MARK) && bm.fo_test(bm.l[lr].f, BF_FACE_MARK) {
                arr.push(e);
            }
        }
    }
    mesh_beautify_fill(bm, arr, flag, method, BF_ELE_NEW, BF_FACE_MARK | BF_ELE_NEW);
    let mut out: Vec<(char, u32)> = bm.edges().into_iter().filter(|&e| bm.eo_test(e, BF_ELE_NEW)).map(|e| ('e', e)).collect();
    out.extend(bm.faces().into_iter().filter(|&f| bm.fo_test(f, BF_ELE_NEW)).map(|f| ('f', f)));
    out
}

/// `bmesh.ops.beautify_fill(bm, faces, edges, use_restrict_tag, method)`.
pub fn beautify_fill(bm: &mut BMesh, faces: &[u32], edges: &[u32], use_restrict_tag: bool, method: i32) -> Vec<(char, u32)> {
    exec(bm, NORMALS_CALC, |bm| beautify_fill_impl(bm, faces, edges, use_restrict_tag, method))
}

// ---------------------------------------------------------------------- triangle_fill

const TF_ELE_NEW: u16 = 1;
const TF_EDGE_MARK: u16 = 4;

/// `bmesh.ops.triangle_fill(bm, use_beauty, use_dissolve, edges, normal)` (`bmo_triangle_fill_exec`):
/// returns `geom.out` (edges, then faces).
pub fn triangle_fill(bm: &mut BMesh, edges: &[u32], use_beauty: bool, use_dissolve: bool, normal_in: [f32; 3]) -> Vec<(char, u32)> {
    exec(bm, NORMALS_CALC, |bm| {
        let mut normal = normal_in;
        let mut calc_winding = false;
        let mut sf = ScanFill::new();
        let mut sf_of: HashMap<u32, usize> = HashMap::new();
        let mut bm_of: Vec<u32> = Vec::new();
        for &e in edges {
            bm.eo_enable(e, TF_EDGE_MARK);
            calc_winding = calc_winding || bm.edge_is_boundary(e);
            let mut sv = [0usize; 2];
            for (k, v) in [bm.e[e].v1, bm.e[e].v2].into_iter().enumerate() {
                sv[k] = match sf_of.get(&v) {
                    Some(&s) => s,
                    None => {
                        let s = sf.vert_add(bm.v[v].co);
                        sf_of.insert(v, s);
                        if bm_of.len() <= s {
                            bm_of.resize(s + 1, NIL);
                        }
                        bm_of[s] = v;
                        s
                    }
                };
            }
            sf.edge_add(sv[0], sv[1]);
        }
        if normal == [0.0; 3] {
            // The vertices in fill order (= first appearance order).
            let mut nors: Vec<([f32; 3], f32)> = Vec::with_capacity(sf.vert_order().len());
            let mut is_degenerate = true;
            for s in sf.vert_order() {
                let v = bm_of[s];
                let mut value = -1.0f32;
                let mut no = [0f32; 3];
                normal = add3(normal, bm.v[v].no);
                let mut e_pair = [NIL; 2];
                let mut e_index = 0usize;
                for e in bm.vert_edges(v) {
                    if bm.eo_test(e, TF_EDGE_MARK) {
                        if e_index == 2 {
                            e_index = 0;
                            break;
                        }
                        e_pair[e_index] = e;
                        e_index += 1;
                    }
                }
                if e_index == 2 {
                    is_degenerate = false;
                    let co = bm.v[v].co;
                    let dir_a = sub3(co, bm.v[bm.edge_other_vert(e_pair[0], v)].co);
                    let dir_b = sub3(co, bm.v[bm.edge_other_vert(e_pair[1], v)].co);
                    no = cross3(dir_a, dir_b);
                    value = dot3(no, no);
                    if dot3(dir_a, dir_a) > dot3(dir_b, dir_b) {
                        no = [-no[0], -no[1], -no[2]];
                    }
                }
                nors.push((no, value));
            }
            if !is_degenerate {
                // qsort (glibc: stable merge sort) with BLI_sortutil_cmp_float_reverse.
                nors.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
                normal = nors[0].0;
                for (no, value) in &nors {
                    if *value == -1.0 {
                        break;
                    }
                    let no = if dot3(normal, *no) < 0.0 { [-no[0], -no[1], -no[2]] } else { *no };
                    normal = add3(normal, no);
                }
                normal = normalize_v3_len(normal).0;
            }
        } else {
            calc_winding = false;
        }
        let (n, l) = normalize_v3_len(normal);
        normal = n;
        if l == 0.0 {
            normal[2] = 1.0;
        }
        sf.calc_ex(CALC_HOLES | CALC_POLYS | CALC_LOOSE, Some(normal));
        let mut tris: Vec<[u32; 3]> = sf.faces().iter().map(|t| [bm_of[t[0]], bm_of[t[1]], bm_of[t[2]]]).collect();
        if calc_winding {
            let mut votes = 0i32;
            for t in &tris {
                let mut i_prev = 2;
                for i in 0..3 {
                    let e = bm.edge_exists(t[i], t[i_prev]);
                    if e != NIL && bm.edge_is_boundary(e) && bm.eo_test(e, TF_EDGE_MARK) {
                        votes += if bm.l[bm.e[e].l].v == t[i] { 1 } else { -1 };
                    }
                    i_prev = i;
                }
            }
            if votes < 0 {
                for t in tris.iter_mut() {
                    t.swap(1, 2);
                }
            }
        }
        for t in &tris {
            let f = bm.face_create_verts(t, None, true, true);
            bm.fo_enable(f, TF_ELE_NEW);
            for l in bm.face_loops(f) {
                let e = bm.l[l].e;
                if !bm.eo_test(e, TF_EDGE_MARK) {
                    bm.eo_enable(e, TF_ELE_NEW);
                }
            }
        }
        if use_beauty {
            let bf_faces: Vec<u32> = bm.faces().into_iter().filter(|&f| bm.fo_test(f, TF_ELE_NEW)).collect();
            let bf_edges: Vec<u32> = bm.edges().into_iter().filter(|&e| !bm.eo_test(e, TF_EDGE_MARK)).collect();
            let out = exec(bm, NORMALS_CALC, |bm| beautify_fill_impl(bm, &bf_faces, &bf_edges, false, 0));
            for (k, s) in out {
                match k {
                    'e' => bm.eo_enable(s, TF_ELE_NEW),
                    _ => bm.fo_enable(s, TF_ELE_NEW),
                }
            }
        }
        if use_dissolve {
            // BM_ITER_MESH_MUTABLE over the edges.
            let mut it = bm.iter_e();
            while let Some(e) = bm.step_e(&mut it) {
                if !bm.eo_test(e, TF_ELE_NEW) {
                    continue;
                }
                if let Some((la, lb)) = edge_loop_pair(bm, e).filter(|&(la, lb)| bm.fo_test(bm.l[la].f, TF_ELE_NEW) && bm.fo_test(bm.l[lb].f, TF_ELE_NEW)) {
                    let _ = lb;
                    let l0 = bm.e[e].l;
                    let l1 = bm.l[l0].radial_next;
                    let _ = la;
                    let (f_new, f_double) = faces_join_pair(bm, l0, l1, false);
                    if f_double != NIL {
                        if f_new != NIL {
                            bm.face_kill(f_new);
                        }
                        bm.edge_kill(e);
                    } else if f_new != NIL {
                        bm.fo_enable(f_new, TF_ELE_NEW);
                        bm.edge_kill(e);
                    }
                } else if bm.e[e].l == NIL {
                    bm.edge_kill(e);
                }
            }
        }
        let mut out: Vec<(char, u32)> = bm.edges().into_iter().filter(|&e| bm.eo_test(e, TF_ELE_NEW)).map(|e| ('e', e)).collect();
        out.extend(bm.faces().into_iter().filter(|&f| bm.fo_test(f, TF_ELE_NEW)).map(|f| ('f', f)));
        out
    })
}

fn out_geom(g: &[(char, u32)]) -> Value {
    Value::Array(g.iter().map(|&(k, s)| json!({ k.to_string(): s })).collect())
}

pub fn op_beautify_fill(bm: &mut BMesh, args: &Value) -> Result<Value, String> {
    let faces = arg_faces(bm, args, "faces");
    let edges = arg_edges(bm, args, "edges");
    let method = match args.get("method") {
        Some(Value::Number(n)) => n.as_i64().unwrap_or(0) as i32,
        Some(Value::String(s)) if s == "AREA" => 0,
        Some(Value::String(s)) if s == "ANGLE" => 1,
        Some(Value::String(s)) => return Err(format!("beautify_fill: method '{s}' not in ('AREA', 'ANGLE')")),
        _ => 0,
    };
    let g = beautify_fill(bm, &faces, &edges, arg_bool(args, "use_restrict_tag", false), method);
    Ok(json!({ "geom": out_geom(&g) }))
}

pub fn op_triangle_fill(bm: &mut BMesh, args: &Value) -> Result<Value, String> {
    let edges = arg_edges(bm, args, "edges");
    let normal = arg_vec3(args, "normal").unwrap_or([0.0; 3]);
    let g = triangle_fill(bm, &edges, arg_bool(args, "use_beauty", false), arg_bool(args, "use_dissolve", false), normal);
    Ok(json!({ "geom": out_geom(&g) }))
}
