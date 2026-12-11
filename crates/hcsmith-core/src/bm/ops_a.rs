//! bmesh ops of lane M2-A: the ops that free elements (remove_doubles, delete, dissolve_*,
//! weld_verts, pointmerge, collapse, recalc_face_normals, reverse_faces, split_edges, ...), and
//! `triangulate` as the example of an op that makes elements in freed slots.
//!
//! Each op is a port of the Blender 5.2 operator (bmesh/operators/bmo_*.cc) on `BMesh`.

use super::mesh::*;
use super::{arg_bool, arg_f32, arg_str, elems, geom, map_pairs, out_elems, out_map, BmOp};
use crate::kdtree::KdTree;
use crate::topomesh::{is_quad_flip_v3, normalize3, polyfill_beautify, rotate_beauty_area_v3, safe_acos_approx};
use serde_json::{json, Value};
use std::collections::HashMap;

pub fn register(t: &mut Vec<BmOp>) {
    t.push(BmOp { name: "remove_doubles", run: op_remove_doubles });
    t.push(BmOp { name: "find_doubles", run: op_find_doubles });
    t.push(BmOp { name: "weld_verts", run: op_weld_verts });
    t.push(BmOp { name: "delete", run: op_delete });
    t.push(BmOp { name: "triangulate", run: op_triangulate });
    t.push(BmOp { name: "reverse_faces", run: op_reverse_faces });
    t.push(BmOp { name: "recalc_face_normals", run: op_recalc_face_normals });
    t.push(BmOp { name: "collapse", run: op_collapse });
    t.push(BmOp { name: "collapse_uvs", run: op_collapse_uvs });
    t.push(BmOp { name: "pointmerge", run: op_pointmerge });
    t.push(BmOp { name: "dissolve_faces", run: op_dissolve_faces });
    t.push(BmOp { name: "dissolve_edges", run: op_dissolve_edges });
    t.push(BmOp { name: "dissolve_verts", run: op_dissolve_verts });
    t.push(BmOp { name: "dissolve_degenerate", run: op_dissolve_degenerate });
    t.push(BmOp { name: "dissolve_limit", run: op_dissolve_limit });
    t.push(BmOp { name: "split_edges", run: op_split_edges });
}

// ---------------------------------------------------------------------- op frame

/// `BMO_OPTYPE_FLAG_NORMALS_CALC`.
pub const NORMALS_CALC: u32 = 1;

/// `BMO_op_exec`: push a tool flag layer, run, and for a top-level op with `NORMALS_CALC` update
/// the normals (`bmesh_edit_end`), then pop.
pub fn exec<R>(bm: &mut BMesh, flags: u32, f: impl FnOnce(&mut BMesh) -> R) -> R {
    bm.op_push();
    let r = f(bm);
    if bm.oflag_layer == 1 && flags & NORMALS_CALC != 0 {
        normals_update(bm);
    }
    bm.op_pop();
    r
}

/// `BM_mesh_normals_update`: all face normals, then all vertex normals
/// (`bm_vert_calc_normals_impl`); the face indices are made valid
/// (`BM_mesh_elem_index_ensure(bm, BM_FACE)`).
pub fn normals_update(bm: &mut BMesh) {
    // Each face normal depends only on the face, and each vertex normal only on the face normals,
    // so the threads give the same values as one loop (Blender also runs these loops in parallel).
    let faces = bm.faces();
    let fno = par_map(&faces, |&f| bm.face_calc_normal(f));
    for (&f, no) in faces.iter().zip(fno) {
        bm.f[f].no = no;
    }
    bm.index_ensure(DIRTY_FACE);
    let verts = bm.verts();
    let vno = par_map(&verts, |&v| vert_calc_normal(bm, v));
    for (&v, no) in verts.iter().zip(vno) {
        bm.v[v].no = no;
    }
}

/// `f` of each item, in item order. Large inputs run on up to 8 threads, in one chunk for each
/// thread.
fn par_map<T: Sync, R: Send>(items: &[T], f: impl Fn(&T) -> R + Sync) -> Vec<R> {
    const SERIAL_BELOW: usize = 50_000;
    if items.len() < SERIAL_BELOW {
        return items.iter().map(f).collect();
    }
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get().min(8));
    let f = &f;
    std::thread::scope(|sc| {
        let parts: Vec<_> = items.chunks(items.len().div_ceil(threads)).map(|c| sc.spawn(move || c.iter().map(f).collect::<Vec<R>>())).collect();
        let mut out = Vec::with_capacity(items.len());
        for h in parts {
            out.extend(h.join().expect("normals thread"));
        }
        out
    })
}

fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// `bm_vert_calc_normals_impl`.
pub fn vert_calc_normal(bm: &BMesh, v: u32) -> [f32; 3] {
    let mut no = [0f32; 3];
    let e_first = bm.v[v].e;
    if e_first != NIL {
        let mut e_iter = e_first;
        loop {
            let l_first = bm.e[e_iter].l;
            if l_first != NIL {
                let e2diff = normalize3(sub3(bm.v[bm.e[e_iter].v1].co, bm.v[bm.e[e_iter].v2].co));
                let mut l_iter = l_first;
                loop {
                    if bm.l[l_iter].v == v {
                        let lp = bm.l[l_iter].prev;
                        let e_prev = bm.l[lp].e;
                        let e1diff = normalize3(sub3(bm.v[bm.e[e_prev].v1].co, bm.v[bm.e[e_prev].v2].co));
                        let mut dotprod = dot3(e1diff, e2diff);
                        if (bm.e[bm.l[lp].e].v1 == bm.l[lp].v) ^ (bm.e[bm.l[l_iter].e].v1 == bm.l[l_iter].v) {
                            dotprod = -dotprod;
                        }
                        let fac = safe_acos_approx(-dotprod);
                        let fno = bm.f[bm.l[l_iter].f].no;
                        no[0] += fno[0] * fac;
                        no[1] += fno[1] * fac;
                        no[2] += fno[2] * fac;
                    }
                    l_iter = bm.l[l_iter].radial_next;
                    if l_iter == l_first {
                        break;
                    }
                }
            }
            e_iter = bm.disk_edge_next(e_iter, v);
            if e_iter == e_first {
                break;
            }
        }
        let n = normalize3(no);
        if n != [0.0, 0.0, 0.0] {
            return n;
        }
    }
    normalize3(bm.v[v].co)
}

/// `BM_elem_flag_merge_ex(a, b, HIDDEN)` on header flags.
fn flag_merge_ex(a: &mut u8, b: &mut u8, hflag_and: u8) {
    if (*a & *b) & hflag_and == 0 {
        *a &= !hflag_and;
        *b &= !hflag_and;
    }
    let m = *a | *b;
    *a = m;
    *b = m;
}
fn vflag_merge_ex(bm: &mut BMesh, a: u32, b: u32, and: u8) {
    let (mut x, mut y) = (bm.v[a].hflag, bm.v[b].hflag);
    flag_merge_ex(&mut x, &mut y, and);
    bm.v[a].hflag = x;
    bm.v[b].hflag = y;
}
fn eflag_merge_ex(bm: &mut BMesh, a: u32, b: u32, and: u8) {
    let (mut x, mut y) = (bm.e[a].hflag, bm.e[b].hflag);
    flag_merge_ex(&mut x, &mut y, and);
    bm.e[a].hflag = x;
    bm.e[b].hflag = y;
}
fn fflag_merge_ex(bm: &mut BMesh, a: u32, b: u32, and: u8) {
    let (mut x, mut y) = (bm.f[a].hflag, bm.f[b].hflag);
    flag_merge_ex(&mut x, &mut y, and);
    bm.f[a].hflag = x;
    bm.f[b].hflag = y;
}

/// Live elements of an argument (dead slots are skipped).
fn arg_verts(bm: &BMesh, args: &Value, key: &str) -> Vec<u32> {
    args.get(key).map(|a| elems(a, "v")).unwrap_or_default().into_iter().filter(|&v| bm.v.is_used(v)).collect()
}
fn arg_edges(bm: &BMesh, args: &Value, key: &str) -> Vec<u32> {
    args.get(key).map(|a| elems(a, "e")).unwrap_or_default().into_iter().filter(|&e| bm.e.is_used(e)).collect()
}
fn arg_faces(bm: &BMesh, args: &Value, key: &str) -> Vec<u32> {
    args.get(key).map(|a| elems(a, "f")).unwrap_or_default().into_iter().filter(|&f| bm.f.is_used(f)).collect()
}

// ---------------------------------------------------------------------- delete

pub const DEL_VERTS: i32 = 1;
pub const DEL_EDGES: i32 = 2;
pub const DEL_ONLYFACES: i32 = 3;
pub const DEL_EDGESFACES: i32 = 4;
pub const DEL_FACES: i32 = 5;
pub const DEL_FACES_KEEP_BOUNDARY: i32 = 6;
pub const DEL_ONLYTAGGED: i32 = 7;

pub fn delete_context_from_name(s: &str) -> Option<i32> {
    Some(match s {
        "VERTS" => DEL_VERTS,
        "EDGES" => DEL_EDGES,
        "FACES_ONLY" => DEL_ONLYFACES,
        "EDGES_FACES" => DEL_EDGESFACES,
        "FACES" => DEL_FACES,
        "FACES_KEEP_BOUNDARY" => DEL_FACES_KEEP_BOUNDARY,
        "TAGGED_ONLY" => DEL_ONLYTAGGED,
        _ => return None,
    })
}

/// `bmo_remove_tagged_faces` (`BM_ITER_MESH_MUTABLE`).
fn remove_tagged_faces(bm: &mut BMesh, fl: u16) {
    let mut it = bm.iter_f();
    let mut cur = bm.step_f(&mut it);
    while let Some(f) = cur {
        let next = bm.step_f(&mut it);
        if bm.fo_test(f, fl) {
            bm.face_kill(f);
        }
        cur = next;
    }
}
fn remove_tagged_edges(bm: &mut BMesh, fl: u16) {
    let mut it = bm.iter_e();
    let mut cur = bm.step_e(&mut it);
    while let Some(e) = cur {
        let next = bm.step_e(&mut it);
        if bm.eo_test(e, fl) {
            bm.edge_kill(e);
        }
        cur = next;
    }
}
fn remove_tagged_verts(bm: &mut BMesh, fl: u16, loose_only: bool) {
    let mut it = bm.iter_v();
    let mut cur = bm.step_v(&mut it);
    while let Some(v) = cur {
        let next = bm.step_v(&mut it);
        if bm.vo_test(v, fl) && (!loose_only || bm.v[v].e == NIL) {
            bm.vert_kill(v);
        }
        cur = next;
    }
}

/// `BMO_mesh_delete_oflag_context`.
pub fn delete_oflag_context(bm: &mut BMesh, fl: u16, ctx: i32) {
    match ctx {
        DEL_VERTS => remove_tagged_verts(bm, fl, false),
        DEL_EDGES => {
            for e in bm.edges() {
                if bm.eo_test(e, fl) {
                    let (a, b) = (bm.e[e].v1, bm.e[e].v2);
                    bm.vo_enable(a, fl);
                    bm.vo_enable(b, fl);
                }
            }
            remove_tagged_edges(bm, fl);
            remove_tagged_verts(bm, fl, true);
        }
        DEL_EDGESFACES => remove_tagged_edges(bm, fl),
        DEL_ONLYFACES => remove_tagged_faces(bm, fl),
        DEL_ONLYTAGGED => {
            remove_tagged_faces(bm, fl);
            remove_tagged_edges(bm, fl);
            remove_tagged_verts(bm, fl, false);
        }
        DEL_FACES | DEL_FACES_KEEP_BOUNDARY => {
            for f in bm.faces() {
                if bm.fo_test(f, fl) {
                    for l in bm.face_loops(f) {
                        let (v, e) = (bm.l[l].v, bm.l[l].e);
                        bm.vo_enable(v, fl);
                        bm.eo_enable(e, fl);
                    }
                }
            }
            for f in bm.faces() {
                if !bm.fo_test(f, fl) {
                    for l in bm.face_loops(f) {
                        let (v, e) = (bm.l[l].v, bm.l[l].e);
                        bm.vo_disable(v, fl);
                        bm.eo_disable(e, fl);
                    }
                }
            }
            for e in bm.edges() {
                if ctx == DEL_FACES_KEEP_BOUNDARY && bm.edge_is_boundary(e) {
                    bm.eo_disable(e, fl);
                }
                if !bm.eo_test(e, fl) {
                    let (a, b) = (bm.e[e].v1, bm.e[e].v2);
                    bm.vo_disable(a, fl);
                    bm.vo_disable(b, fl);
                }
            }
            remove_tagged_faces(bm, fl);
            remove_tagged_edges(bm, fl);
            remove_tagged_verts(bm, fl, false);
        }
        _ => {}
    }
}

/// `bmesh.ops.delete(bm, geom, context)` (`bmo_delete_exec`).
pub fn delete(bm: &mut BMesh, geom: &[(char, u32)], ctx: i32) {
    exec(bm, NORMALS_CALC, |bm| {
        const DEL_INPUT: u16 = 1;
        for &(k, s) in geom {
            match k {
                'v' if bm.v.is_used(s) => bm.vo_enable(s, DEL_INPUT),
                'e' if bm.e.is_used(s) => bm.eo_enable(s, DEL_INPUT),
                'f' if bm.f.is_used(s) => bm.fo_enable(s, DEL_INPUT),
                _ => {}
            }
        }
        delete_oflag_context(bm, DEL_INPUT, ctx);
    })
}

fn op_delete(bm: &mut BMesh, args: &Value) -> Result<Value, String> {
    let c = arg_str(args, "context", "VERTS");
    let ctx = delete_context_from_name(c).ok_or_else(|| format!("delete: context '{c}' not in ('VERTS', 'EDGES', 'FACES_ONLY', 'EDGES_FACES', 'FACES', 'FACES_KEEP_BOUNDARY', 'TAGGED_ONLY')"))?;
    delete(bm, &geom(args, "geom"), ctx);
    Ok(json!({}))
}

// ---------------------------------------------------------------------- find / remove doubles, weld

const ELE_DEL: u16 = 1;
const EDGE_COL: u16 = 2;
const VERT_IN_FACE: u16 = 4;
const VERT_KEEP: u16 = 8;

/// `bmesh_find_doubles_common`: the target map as (vertex, target) pairs in `verts` order.
pub fn find_doubles_common(bm: &mut BMesh, verts: &[u32], keep_verts: &[u32], dist: f32, use_connected: bool) -> Vec<(u32, u32)> {
    let has_keep_vert = !keep_verts.is_empty();
    if has_keep_vert {
        for &v in keep_verts {
            bm.vo_enable(v, VERT_KEEP);
        }
    }
    let dup = if use_connected { find_doubles_connected(bm, verts, dist, has_keep_vert) } else { find_doubles_kdtree(bm, verts, dist, has_keep_vert) };
    let mut out = Vec::new();
    if let Some(d) = dup {
        for (i, &t) in d.iter().enumerate() {
            if t != -1 && t != i as i32 {
                out.push((verts[i], verts[t as usize]));
            }
        }
    }
    out
}

/// `bmesh_find_doubles_by_distance_impl`.
fn find_doubles_kdtree(bm: &BMesh, verts: &[u32], dist: f32, has_keep_vert: bool) -> Option<Vec<i32>> {
    let n = verts.len();
    let mut tree = KdTree::new(n);
    let mut dup = vec![-1i32; n];
    let mut has_self_index = false;
    for (i, &v) in verts.iter().enumerate() {
        tree.insert(i as i32, bm.v[v].co);
        if has_keep_vert && bm.vo_test(v, VERT_KEEP) {
            dup[i] = i as i32;
            has_self_index = true;
        }
    }
    tree.balance();
    let found = tree.calc_duplicates_bmesh(dist, &mut dup, has_self_index);
    if found == 0 {
        None
    } else {
        Some(dup)
    }
}

/// `bmesh_find_doubles_by_distance_connected_impl`.
fn find_doubles_connected(bm: &BMesh, verts: &[u32], dist: f32, has_keep_vert: bool) -> Option<Vec<i32>> {
    let n = verts.len();
    let mut dup = vec![-1i32; n];
    let mut index: HashMap<u32, i32> = HashMap::new();
    for (i, &v) in verts.iter().enumerate() {
        if has_keep_vert && bm.vo_test(v, VERT_KEEP) {
            dup[i] = i as i32;
        }
        index.entry(v).or_insert(i as i32);
    }
    let dist_sq = dist * dist;
    let mut found = false;
    let mut stack: Vec<i32> = Vec::new();
    for i in 0..n {
        if !(dup[i] == -1 || dup[i] == i as i32) {
            continue;
        }
        let co_check = bm.v[verts[i]].co;
        let mut i_check = i as i32;
        loop {
            let v_check = verts[i_check as usize];
            let e_first = bm.v[v_check].e;
            if e_first != NIL {
                let mut e_iter = e_first;
                loop {
                    let v_other = bm.edge_other_vert(e_iter, v_check);
                    if len_squared_v3v3(bm.v[v_other].co, co_check) < dist_sq {
                        let i_other = *index.get(&v_other).unwrap_or(&-1);
                        if i_other != -1 && dup[i_other as usize] == -1 {
                            dup[i_other as usize] = i as i32;
                            stack.push(i_other);
                            found = true;
                        }
                    }
                    let el = bm.e[e_iter].l;
                    if el != NIL {
                        let mut lr = el;
                        loop {
                            if bm.l[lr].v == v_check && bm.f[bm.l[lr].f].len > 3 {
                                let mut l_it = bm.l[bm.l[lr].next].next;
                                let l_end = bm.l[lr].prev;
                                loop {
                                    let v_other = bm.l[l_it].v;
                                    if len_squared_v3v3(bm.v[v_other].co, co_check) < dist_sq {
                                        let i_other = *index.get(&v_other).unwrap_or(&-1);
                                        if i_other != -1 && dup[i_other as usize] == -1 {
                                            dup[i_other as usize] = i as i32;
                                            stack.push(i_other);
                                            found = true;
                                        }
                                    }
                                    l_it = bm.l[l_it].next;
                                    if l_it == l_end {
                                        break;
                                    }
                                }
                            }
                            lr = bm.l[lr].radial_next;
                            if lr == el {
                                break;
                            }
                        }
                    }
                    e_iter = bm.disk_edge_next(e_iter, v_check);
                    if e_iter == e_first {
                        break;
                    }
                }
            }
            match stack.pop() {
                Some(x) => i_check = x,
                None => break,
            }
        }
    }
    if found {
        Some(dup)
    } else {
        None
    }
}

/// The weld target of each vertex slot (`NIL`: the vertex stays): the target map as a table, so
/// that a lookup is an index and not a hash.
struct WeldTargets(Vec<u32>);

impl WeldTargets {
    fn new(bm: &BMesh, map: &HashMap<u32, u32>) -> WeldTargets {
        let mut t = vec![NIL; bm.v.capacity()];
        for (&v, &v_dst) in map {
            if let Some(x) = t.get_mut(v as usize) {
                *x = v_dst;
            }
        }
        WeldTargets(t)
    }
    fn get(&self, v: u32) -> Option<u32> {
        self.0.get(v as usize).copied().filter(|&t| t != NIL)
    }
    /// The target of a vertex with `ELE_DEL` (each vertex with `ELE_DEL` has a target).
    fn of_del(&self, v: u32) -> u32 {
        self.0[v as usize]
    }
}

/// `remdoubles_splitface`.
fn remdoubles_splitface(bm: &mut BMesh, f: u32, targets: &WeldTargets) {
    let mut split = None;
    let l_first = bm.f[f].l_first;
    let mut l = l_first;
    loop {
        if let Some(v_tar) = targets.get(bm.l[l].v) {
            let l_tar = bm.face_vert_share_loop(f, v_tar);
            if l_tar != NIL && l_tar != l && !bm.loop_is_adjacent(l_tar, l) {
                split = Some((l, l_tar));
                break;
            }
        }
        l = bm.l[l].next;
        if l == l_first {
            break;
        }
    }
    if let Some((l_double, l_tar)) = split {
        let (f_new, _) = bm.face_split(f, l_double, l_tar, None, false);
        remdoubles_splitface(bm, f, targets);
        if f_new != NIL {
            remdoubles_splitface(bm, f_new, targets);
        }
    }
}

/// `remdoubles_createface`: (face, created).
fn remdoubles_createface(bm: &mut BMesh, f: u32, targets: &WeldTargets) -> (u32, bool) {
    let n = bm.f[f].len as usize;
    let mut edges: Vec<u32> = Vec::with_capacity(n);
    let mut loops: Vec<u32> = Vec::with_capacity(n);
    let mut verts: Vec<u32> = Vec::with_capacity(n);
    let map_init = |bm: &BMesh, l: u32| -> (u32, bool) {
        let v = bm.l[l].v;
        let is_del = bm.vo_test(v, ELE_DEL);
        (if is_del { targets.of_del(v) } else { v }, is_del)
    };
    let l_first = bm.f[f].l_first;
    let mut l_curr = l_first;
    let (mut v_curr, mut is_del_v_curr) = map_init(bm, l_curr);
    loop {
        let l_next = bm.l[l_curr].next;
        let (v_next, is_del_v_next) = map_init(bm, l_next);
        let e_new = if !(is_del_v_curr || is_del_v_next) {
            bm.l[l_curr].e
        } else if v_curr == v_next {
            NIL
        } else {
            bm.edge_exists(v_curr, v_next)
        };
        if e_new != NIL {
            if bm.vo_test(v_curr, VERT_IN_FACE) {
                edges.clear();
                break;
            }
            bm.vo_enable(v_curr, VERT_IN_FACE);
            edges.push(e_new);
            loops.push(l_curr);
            verts.push(v_curr);
        }
        v_curr = v_next;
        is_del_v_curr = is_del_v_next;
        l_curr = l_next;
        if l_curr == l_first {
            break;
        }
    }
    for &v in &verts {
        bm.vo_disable(v, VERT_IN_FACE);
    }
    if edges.len() >= 3 {
        let f_found = bm.face_exists(&verts);
        if f_found != NIL {
            return (f_found, false);
        }
        let f_new = bm.face_create(&verts, &edges, Some(f), false);
        if f_new != NIL {
            for (i, l) in bm.face_loops(f_new).into_iter().enumerate() {
                bm.loop_attrs_copy(loops[i], l);
            }
            return (f_new, true);
        }
    }
    (NIL, false)
}

/// `bmo_weld_verts_exec` (no selection history in hcsmith). `map`: vertex -> target.
pub fn weld_verts_exec(bm: &mut BMesh, map: &HashMap<u32, u32>, use_centroid: bool, average_vert_data: bool) {
    let average_vert_data = average_vert_data || use_centroid;
    let targets = WeldTargets::new(bm, map);
    // Clusters by survivor, keys in first-insert order.
    let mut keys: Vec<u32> = Vec::new();
    let mut clusters: HashMap<u32, Vec<u32>> = HashMap::new();
    for v in bm.verts() {
        let Some(v_dst) = targets.get(v) else { continue };
        bm.vo_enable(v, ELE_DEL);
        vflag_merge_ex(bm, v, v_dst, HIDDEN);
        if average_vert_data && v_dst != v {
            clusters.entry(v_dst).or_insert_with(|| {
                keys.push(v_dst);
                Vec::new()
            });
            clusters.get_mut(&v_dst).unwrap().push(v);
        }
    }
    if use_centroid {
        for &v_dst in &keys {
            let mut c = bm.v[v_dst].co;
            let mut count = 1;
            for &d in &clusters[&v_dst] {
                let q = bm.v[d].co;
                c[0] += q[0];
                c[1] += q[1];
                c[2] += q[2];
                count += 1;
            }
            let w = 1.0f32 / count as f32;
            bm.v[v_dst].co = [c[0] * w, c[1] * w, c[2] * w];
        }
    }
    if average_vert_data {
        for &v_dst in &keys {
            let mut srcs = vec![v_dst];
            srcs.extend_from_slice(&clusters[&v_dst]);
            bm.vdata.interp(&srcs, None, v_dst);
        }
    }
    // Faces that get their own corners merged: split them.
    let mut it = bm.iter_f();
    while let Some(f) = bm.step_f(&mut it) {
        remdoubles_splitface(bm, f, &targets);
    }
    // Edges.
    let mut it = bm.iter_e();
    while let Some(e) = bm.step_e(&mut it) {
        let (mut v1, mut v2) = (bm.e[e].v1, bm.e[e].v2);
        let d1 = bm.vo_test(v1, ELE_DEL);
        let d2 = bm.vo_test(v2, ELE_DEL);
        if d1 || d2 {
            if d1 {
                v1 = targets.of_del(v1);
            }
            if d2 {
                v2 = targets.of_del(v2);
            }
            if v1 == v2 {
                bm.eo_enable(e, EDGE_COL);
            } else {
                let mut e_new = bm.edge_exists(v1, v2);
                if e_new == NIL {
                    e_new = bm.edge_create(v1, v2, Some(e), false);
                }
                eflag_merge_ex(bm, e_new, e, HIDDEN);
            }
            bm.eo_enable(e, ELE_DEL);
        }
    }
    // Faces: make new faces, then delete the old ones.
    let mut it = bm.iter_f();
    while let Some(f) = bm.step_f(&mut it) {
        let mut vert_delete = false;
        let mut edge_collapse = 0u32;
        let l_first = bm.f[f].l_first;
        let mut l = l_first;
        loop {
            if bm.vo_test(bm.l[l].v, ELE_DEL) {
                vert_delete = true;
            }
            if bm.eo_test(bm.l[l].e, EDGE_COL) {
                edge_collapse += 1;
            }
            l = bm.l[l].next;
            if l == l_first {
                break;
            }
        }
        if vert_delete {
            bm.fo_enable(f, ELE_DEL);
            if bm.f[f].len - edge_collapse >= 3 {
                let (f_new, created) = remdoubles_createface(bm, f, &targets);
                if f_new != NIL {
                    if created {
                        bm.face_swap_data(f_new, f);
                        if bm.use_toolflags {
                            let a = bm.f[f].oflags;
                            bm.f[f].oflags = bm.f[f_new].oflags;
                            bm.f[f_new].oflags = a;
                        }
                        bm.fo_disable(f, ELE_DEL);
                        bm.face_kill(f_new);
                    } else {
                        fflag_merge_ex(bm, f_new, f, HIDDEN);
                    }
                }
            }
        }
    }
    delete_oflag_context(bm, ELE_DEL, DEL_ONLYTAGGED);
}

/// `bmesh.ops.weld_verts(bm, targetmap, use_centroid, average_vert_data)`.
pub fn weld_verts(bm: &mut BMesh, map: &HashMap<u32, u32>, use_centroid: bool, average_vert_data: bool) {
    exec(bm, NORMALS_CALC, |bm| weld_verts_exec(bm, map, use_centroid, average_vert_data))
}

/// `bmesh.ops.remove_doubles(bm, verts, dist, use_connected)`. Returns the number of removed
/// vertices.
pub fn remove_doubles(bm: &mut BMesh, verts: &[u32], dist: f32, use_connected: bool) -> usize {
    exec(bm, NORMALS_CALC, |bm| {
        let pairs = find_doubles_common(bm, verts, &[], dist, use_connected);
        let map: HashMap<u32, u32> = pairs.iter().copied().collect();
        let n = map.len();
        exec(bm, NORMALS_CALC, |bm| weld_verts_exec(bm, &map, false, false));
        n
    })
}

/// `bmesh.ops.find_doubles(bm, verts, keep_verts, use_connected, dist)`: (vertex, target) pairs.
pub fn find_doubles(bm: &mut BMesh, verts: &[u32], keep_verts: &[u32], dist: f32, use_connected: bool) -> Vec<(u32, u32)> {
    exec(bm, 0, |bm| find_doubles_common(bm, verts, keep_verts, dist, use_connected))
}

fn op_remove_doubles(bm: &mut BMesh, args: &Value) -> Result<Value, String> {
    let verts = arg_verts(bm, args, "verts");
    remove_doubles(bm, &verts, arg_f32(args, "dist", 0.0), arg_bool(args, "use_connected", false));
    Ok(json!({}))
}

fn op_find_doubles(bm: &mut BMesh, args: &Value) -> Result<Value, String> {
    let verts = arg_verts(bm, args, "verts");
    let keep = arg_verts(bm, args, "keep_verts");
    let pairs = find_doubles(bm, &verts, &keep, arg_f32(args, "dist", 0.0), arg_bool(args, "use_connected", false));
    Ok(json!({ "targetmap": out_map("v", "v", &pairs) }))
}

/// `targetmap`: the packed `find_doubles` result, `{"__map__": [[{"v": a}, {"v": b}], ...]}` or a
/// list of such pairs (`map_pairs`). Pairs with a free vertex slot are skipped.
fn arg_targetmap(bm: &BMesh, args: &Value) -> Result<HashMap<u32, u32>, String> {
    let Some(tm) = args.get("targetmap") else { return Ok(HashMap::new()) };
    let pairs = map_pairs(tm, "v", "v").map_err(|e| format!("targetmap: {e}"))?;
    Ok(pairs.into_iter().filter(|&(x, y)| bm.v.is_used(x) && bm.v.is_used(y)).collect())
}

fn op_weld_verts(bm: &mut BMesh, args: &Value) -> Result<Value, String> {
    let map = arg_targetmap(bm, args)?;
    weld_verts(bm, &map, arg_bool(args, "use_centroid", false), arg_bool(args, "average_vert_data", false));
    Ok(json!({}))
}

// ---------------------------------------------------------------------- triangulate

/// `MOD_TRIANGULATE_QUAD_*`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QuadMethod {
    Beauty,
    Fixed,
    Alternate,
    ShortEdge,
    LongEdge,
}
impl QuadMethod {
    pub fn from_name(s: &str) -> Option<QuadMethod> {
        Some(match s {
            "BEAUTY" => QuadMethod::Beauty,
            "FIXED" => QuadMethod::Fixed,
            "ALTERNATE" => QuadMethod::Alternate,
            "SHORT_EDGE" => QuadMethod::ShortEdge,
            "LONG_EDGE" => QuadMethod::LongEdge,
            _ => return None,
        })
    }
}

/// `BM_face_triangulate` with `use_tag` and without multires. Returns (`r_faces_new`: the new
/// faces, all but the last triangle; `r_faces_double`: the faces that are equal to a face that
/// exists).
pub fn face_triangulate(bm: &mut BMesh, f: u32, quad: QuadMethod, ngon_beauty: bool, use_tag: bool) -> (Vec<u32>, Vec<u32>) {
    let mut doubles = Vec::new();
    let mut faces_new = Vec::new();
    let len = bm.f[f].len as usize;
    let loops: Vec<u32>;
    let tris: Vec<[u32; 3]>;
    let last_tri = len - 3;
    if len == 4 {
        let l_first = bm.f[f].l_first;
        let nx = |bm: &BMesh, l: u32| bm.l[l].next;
        let (l_v1, l_v2) = match quad {
            QuadMethod::Fixed => (l_first, nx(bm, nx(bm, l_first))),
            QuadMethod::Alternate => (nx(bm, l_first), bm.l[l_first].prev),
            _ => {
                let l_v1 = nx(bm, l_first);
                let l_v2 = nx(bm, l_v1);
                let l_v3 = bm.l[l_first].prev;
                let l_v4 = l_first;
                let co = |l: u32| bm.v[bm.l[l].v].co;
                let split_24 = match quad {
                    QuadMethod::ShortEdge | QuadMethod::LongEdge => {
                        let d1 = len_squared_v3v3(co(l_v4), co(l_v2));
                        let d2 = len_squared_v3v3(co(l_v1), co(l_v3));
                        if quad == QuadMethod::ShortEdge {
                            (d2 - d1) > 0.0
                        } else {
                            (d2 - d1) < 0.0
                        }
                    }
                    _ => {
                        let flip = is_quad_flip_v3(co(l_v1), co(l_v2), co(l_v3), co(l_v4));
                        if flip & 1 != 0 {
                            true
                        } else if flip & 2 != 0 {
                            false
                        } else {
                            rotate_beauty_area_v3(co(l_v1), co(l_v2), co(l_v3), co(l_v4), false) > 0.0
                        }
                    }
                };
                if split_24 {
                    (l_v4, l_v2)
                } else {
                    (l_v1, l_v3)
                }
            }
        };
        loops = vec![l_v1, nx(bm, l_v1), l_v2, nx(bm, l_v2)];
        tris = vec![[0, 1, 2], [0, 2, 3]];
    } else {
        loops = bm.face_loops(f);
        let m = crate::polyfill::axis_dominant_v3_to_m3_negate(bm.f[f].no);
        let proj: Vec<[f32; 2]> = loops.iter().map(|&l| crate::polyfill::mul_v2_m3v3(&m, bm.v[bm.l[l].v].co)).collect();
        let mut t = crate::polyfill::polyfill_calc(&proj, 1);
        if ngon_beauty {
            polyfill_beautify(&proj, &mut t);
        }
        tris = t;
    }
    let mut f_new = NIL;
    for (i, t) in tris.iter().enumerate() {
        let ltri = [loops[t[0] as usize], loops[t[1] as usize], loops[t[2] as usize]];
        let v_tri = [bm.l[ltri[0]].v, bm.l[ltri[1]].v, bm.l[ltri[2]].v];
        f_new = bm.face_create_verts(&v_tri, Some(f), false, true);
        let l_new = bm.f[f_new].l_first;
        // Check for a duplicate.
        if bm.l[l_new].radial_next != l_new {
            let mut l_iter = bm.l[l_new].radial_next;
            loop {
                if bm.f[bm.l[l_iter].f].len == 3 && bm.l[bm.l[l_new].prev].v == bm.l[bm.l[l_iter].prev].v {
                    doubles.insert(0, if i != last_tri { f_new } else { f });
                    break;
                }
                l_iter = bm.l[l_iter].radial_next;
                if l_iter == l_new {
                    break;
                }
            }
        }
        let (ln1, lnp) = (bm.l[l_new].next, bm.l[l_new].prev);
        bm.loop_attrs_copy(ltri[0], l_new);
        bm.loop_attrs_copy(ltri[1], ln1);
        bm.loop_attrs_copy(ltri[2], lnp);
        if i != last_tri {
            if use_tag {
                bm.f[f_new].hflag |= TAG;
            }
            faces_new.push(f_new);
        }
        if use_tag {
            let mut l_iter = l_new;
            loop {
                if l_iter == bm.l[l_iter].radial_next {
                    let e = bm.l[l_iter].e;
                    bm.e[e].hflag |= TAG;
                }
                l_iter = bm.l[l_iter].next;
                if l_iter == l_new {
                    break;
                }
            }
        }
    }
    bm.face_swap_data(f, f_new);
    bm.face_kill(f_new);
    bm.index_dirty |= DIRTY_FACE;
    (faces_new, doubles)
}

/// `bmesh.ops.triangulate(bm, faces, quad_method, ngon_method)` (`bmo_triangulate_exec`).
/// Returns (`edges.out`, `faces.out`, `face_map.out` pairs, `face_map_double.out` pairs).
pub fn triangulate(bm: &mut BMesh, faces: &[u32], quad: QuadMethod, ngon_beauty: bool) -> (Vec<u32>, Vec<u32>, Vec<(u32, u32)>, Vec<(u32, u32)>) {
    exec(bm, NORMALS_CALC, |bm| {
        for f in bm.faces() {
            bm.f[f].hflag &= !TAG;
        }
        for e in bm.edges() {
            bm.e[e].hflag &= !TAG;
        }
        for &f in faces {
            bm.f[f].hflag |= TAG;
        }
        let mut face_map = Vec::new();
        let mut face_map_double = Vec::new();
        let mut it = bm.iter_f();
        while let Some(f) = bm.step_f(&mut it) {
            if bm.f[f].len >= 4 && bm.f[f].hflag & TAG != 0 {
                // bm_face_triangulate_mapping.
                let (faces_new, doubles) = face_triangulate(bm, f, quad, ngon_beauty, true);
                if !faces_new.is_empty() {
                    face_map.push((f, f));
                    face_map.extend(faces_new.iter().map(|&x| (x, f)));
                }
                face_map_double.extend(doubles.iter().map(|&d| (d, f)));
            }
        }
        let edges_out: Vec<u32> = bm.edges().into_iter().filter(|&e| bm.e[e].hflag & TAG != 0).collect();
        let faces_out: Vec<u32> = bm.faces().into_iter().filter(|&f| bm.f[f].hflag & TAG != 0).collect();
        (edges_out, faces_out, face_map, face_map_double)
    })
}

fn op_triangulate(bm: &mut BMesh, args: &Value) -> Result<Value, String> {
    let faces = arg_faces(bm, args, "faces");
    let q = arg_str(args, "quad_method", "BEAUTY");
    let n = arg_str(args, "ngon_method", "BEAUTY");
    let quad = QuadMethod::from_name(q).ok_or_else(|| format!("triangulate: quad_method '{q}' not in ('BEAUTY', 'FIXED', 'ALTERNATE', 'SHORT_EDGE', 'LONG_EDGE')"))?;
    let ngon_beauty = match n {
        "BEAUTY" => true,
        "EAR_CLIP" => false,
        _ => return Err(format!("triangulate: ngon_method '{n}' not in ('BEAUTY', 'EAR_CLIP')")),
    };
    let (e, f, fm, fmd) = triangulate(bm, &faces, quad, ngon_beauty);
    Ok(json!({ "edges": out_elems("e", &e), "faces": out_elems("f", &f), "face_map": out_map("f", "f", &fm), "face_map_double": out_map("f", "f", &fmd) }))
}

// ---------------------------------------------------------------------- reverse_faces

/// `bmesh.ops.reverse_faces(bm, faces)` (`bmo_reverse_faces_exec`).
pub fn reverse_faces(bm: &mut BMesh, faces: &[u32]) {
    exec(bm, NORMALS_CALC, |bm| {
        for &f in faces {
            bm.face_normal_flip(f);
        }
    })
}

fn op_reverse_faces(bm: &mut BMesh, args: &Value) -> Result<Value, String> {
    let faces = arg_faces(bm, args, "faces");
    reverse_faces(bm, &faces);
    Ok(json!({}))
}

#[allow(dead_code)]
fn unused_edges(bm: &BMesh, args: &Value) -> Vec<u32> {
    arg_edges(bm, args, "edges")
}

// ---------------------------------------------------------------------- math helpers (BLI)

fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
/// `normalize_v3`: normalizes in place, returns the length (0 for a tiny vector).
fn normalize_v3(v: &mut [f32; 3]) -> f32 {
    let d = dot3(*v, *v);
    if d > 1.0e-35 {
        let d = d.sqrt();
        let f = 1.0 / d;
        *v = [v[0] * f, v[1] * f, v[2] * f];
        d
    } else {
        *v = [0.0; 3];
        0.0
    }
}
fn len_v3v3(a: [f32; 3], b: [f32; 3]) -> f32 {
    let d = sub3(a, b);
    dot3(d, d).sqrt()
}
fn safe_asinf(a: f32) -> f32 {
    if a <= -1.0 {
        -std::f32::consts::FRAC_PI_2
    } else if a >= 1.0 {
        std::f32::consts::FRAC_PI_2
    } else {
        a.asin()
    }
}
/// `angle_normalized_v3v3`.
fn angle_normalized_v3v3(v1: [f32; 3], v2: [f32; 3]) -> f32 {
    if dot3(v1, v2) >= 0.0 {
        return 2.0 * safe_asinf(len_v3v3(v1, v2) / 2.0);
    }
    let v2n = [-v2[0], -v2[1], -v2[2]];
    std::f32::consts::PI - 2.0 * safe_asinf(len_v3v3(v1, v2n) / 2.0)
}
/// `angle_v3v3`.
fn angle_v3v3(a: [f32; 3], b: [f32; 3]) -> f32 {
    let (mut x, mut y) = (a, b);
    normalize_v3(&mut x);
    normalize_v3(&mut y);
    angle_normalized_v3v3(x, y)
}
/// `angle_v3v3v3`: the angle at `b`.
fn angle_v3v3v3(a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> f32 {
    let mut v1 = sub3(b, a);
    let mut v2 = sub3(b, c);
    normalize_v3(&mut v1);
    normalize_v3(&mut v2);
    angle_normalized_v3v3(v1, v2)
}
/// `project_plane_normalized_v3_v3v3`.
fn project_plane_normalized(p: [f32; 3], n: [f32; 3]) -> [f32; 3] {
    let m = -dot3(p, n);
    [p[0] + n[0] * m, p[1] + n[1] * m, p[2] + n[2] * m]
}
/// `angle_on_axis_v3v3v3_v3`.
fn angle_on_axis_v3v3v3_v3(v1: [f32; 3], v2: [f32; 3], v3: [f32; 3], axis: [f32; 3]) -> f32 {
    let a = project_plane_normalized(sub3(v1, v2), axis);
    let b = project_plane_normalized(sub3(v3, v2), axis);
    angle_v3v3(a, b)
}
fn interpf(target: f32, origin: f32, fac: f32) -> f32 {
    (fac * target) + (1.0 - fac) * origin
}

/// Slots of the elements with tool flag `fl` in iteration order (`BMO_slot_buffer_from_enabled_flag`).
fn faces_with_flag(bm: &BMesh, fl: u16) -> Vec<u32> {
    bm.faces().into_iter().filter(|&f| bm.fo_test(f, fl)).collect()
}
fn edges_with_flag(bm: &BMesh, fl: u16) -> Vec<u32> {
    bm.edges().into_iter().filter(|&e| bm.eo_test(e, fl)).collect()
}

// ---------------------------------------------------------------------- recalc_face_normals

/// `BM_mesh_calc_face_groups` with `htype_step = BM_EDGE`, `hflag_test = 0` and a loop filter.
/// It sets the face indices and leaves `TAG` set on all faces (like Blender).
fn calc_face_groups(bm: &mut BMesh, filter: impl Fn(&BMesh, u32) -> bool) -> Vec<Vec<u32>> {
    let faces = bm.faces();
    for (i, &f) in faces.iter().enumerate() {
        bm.f[f].hflag &= !TAG;
        bm.f[f].index = i as i32;
    }
    bm.index_dirty &= !DIRTY_FACE;
    let tot = faces.len();
    let mut groups = Vec::new();
    let mut touched = 0usize;
    let mut next_i = 0usize;
    while touched != tot {
        let mut stack: Vec<u32> = Vec::new();
        while next_i < tot {
            let f = faces[next_i];
            next_i += 1;
            if bm.f[f].hflag & TAG == 0 {
                bm.f[f].hflag |= TAG;
                stack.push(f);
                break;
            }
        }
        let mut group = Vec::new();
        while let Some(f) = stack.pop() {
            group.push(f);
            touched += 1;
            let l_first = bm.f[f].l_first;
            let mut l_iter = l_first;
            loop {
                let mut lr = bm.l[l_iter].radial_next;
                if lr != l_iter && filter(bm, l_iter) {
                    loop {
                        let fo = bm.l[lr].f;
                        if bm.f[fo].hflag & TAG == 0 {
                            bm.f[fo].hflag |= TAG;
                            stack.push(fo);
                        }
                        lr = bm.l[lr].radial_next;
                        if lr == l_iter {
                            break;
                        }
                    }
                }
                l_iter = bm.l[l_iter].next;
                if l_iter == l_first {
                    break;
                }
            }
        }
        groups.push(group);
    }
    groups
}

/// `BM_face_calc_center_median_weighted`.
fn face_center_median_weighted(bm: &BMesh, f: u32) -> [f32; 3] {
    let mut c = [0f32; 3];
    let mut totw = 0f32;
    let l_first = bm.f[f].l_first;
    let mut w_prev = bm.edge_calc_length(bm.l[bm.l[l_first].prev].e);
    let mut l = l_first;
    loop {
        let w_curr = bm.edge_calc_length(bm.l[l].e);
        let w = w_curr + w_prev;
        let co = bm.v[bm.l[l].v].co;
        c[0] += co[0] * w;
        c[1] += co[1] * w;
        c[2] += co[2] * w;
        totw += w;
        w_prev = w_curr;
        l = bm.l[l].next;
        if l == l_first {
            break;
        }
    }
    if totw != 0.0 {
        let f = 1.0 / totw;
        c = [c[0] * f, c[1] * f, c[2] * f];
    }
    c
}

const FACE_FLAG: u16 = 1;
const FACE_FLIP: u16 = 2;
const FACE_TEMP: u16 = 4;

/// `recalc_face_normals_find_index`.
fn recalc_face_normals_find_index(bm: &BMesh, faces: &[u32]) -> (usize, bool) {
    let eps = f32::EPSILON;
    let mut cent_area_accum = 0f32;
    let mut cent = [0f32; 3];
    let cent_fac = 1.0 / faces.len() as f32;
    let mut is_flip = false;
    for &f in faces {
        let area = bm.face_calc_area(f);
        let fc = face_center_median_weighted(bm, f);
        let m = cent_fac * area;
        cent = [cent[0] + fc[0] * m, cent[1] + fc[1] * m, cent[2] + fc[2] * m];
        cent_area_accum += area;
    }
    if cent_area_accum != 0.0 {
        let m = 1.0 / cent_area_accum;
        cent = [cent[0] * m, cent[1] * m, cent[2] * m];
    }
    let (mut b_dist, mut b_edge, mut b_loop) = (eps, -f32::MAX, -f32::MAX);
    let mut f_start = 0usize;
    for (i, &f) in faces.iter().enumerate() {
        let l_first = bm.f[f].l_first;
        let mut l = l_first;
        loop {
            let co = bm.v[bm.l[l].v].co;
            let mut dir = sub3(co, cent);
            let t_dist = dot3(dir, dir);
            let is_best_dist = t_dist > b_dist;
            if is_best_dist || t_dist == b_dist {
                let m = 1.0 / t_dist.sqrt();
                dir = [dir[0] * m, dir[1] * m, dir[2] * m];
                let mut e0 = sub3(bm.v[bm.l[bm.l[l].next].v].co, co);
                let mut e1 = sub3(bm.v[bm.l[bm.l[l].prev].v].co, co);
                if normalize_v3(&mut e0) > eps && normalize_v3(&mut e1) > eps {
                    let t_edge = dot3(dir, e0).max(dot3(dir, e1));
                    let is_best_edge = t_edge > b_edge;
                    if is_best_dist || is_best_edge || t_edge == b_edge {
                        let mut loop_dir = cross3(e0, e1);
                        if normalize_v3(&mut loop_dir) > eps {
                            let fno = bm.f[bm.l[l].f].no;
                            if dot3(loop_dir, fno) < 0.0 {
                                loop_dir = [-loop_dir[0], -loop_dir[1], -loop_dir[2]];
                            }
                            let loop_dir_dot = dot3(dir, loop_dir);
                            let t_loop = loop_dir_dot.abs();
                            if is_best_dist || is_best_edge || t_loop > b_loop {
                                b_dist = t_dist;
                                b_edge = t_edge;
                                b_loop = t_loop;
                                f_start = i;
                                is_flip = loop_dir_dot < 0.0;
                            }
                        }
                    }
                }
            }
            l = bm.l[l].next;
            if l == l_first {
                break;
            }
        }
    }
    (f_start, is_flip)
}

/// `bmo_recalc_face_normals_array`.
fn recalc_face_normals_array(bm: &mut BMesh, faces: &[u32], oflag: u16) {
    let oflag_flip = oflag | FACE_FLIP;
    let (start, is_flip) = recalc_face_normals_find_index(bm, faces);
    if is_flip {
        bm.fo_enable(faces[start], FACE_FLIP);
    }
    let mut stack = vec![faces[start]];
    bm.fo_enable(faces[start], FACE_TEMP);
    while let Some(f) = stack.pop() {
        let flip_state = bm.fo_test(f, FACE_FLIP);
        let l_first = bm.f[f].l_first;
        let mut l = l_first;
        loop {
            let lo = bm.l[l].radial_next;
            if lo != l && bm.edge_is_manifold(bm.l[l].e) {
                let fo = bm.l[lo].f;
                if !bm.fo_test(fo, FACE_TEMP) {
                    bm.fo_enable(fo, FACE_TEMP);
                    if (bm.l[lo].v == bm.l[l].v) != flip_state {
                        bm.fo_enable(fo, FACE_FLIP);
                    } else {
                        bm.fo_disable(fo, FACE_FLIP);
                    }
                    stack.push(fo);
                }
            }
            l = bm.l[l].next;
            if l == l_first {
                break;
            }
        }
    }
    for &f in faces {
        let fl = bm.f[f].oflags[bm.oflag_layer];
        if fl & oflag_flip == oflag_flip {
            bm.face_normal_flip(f);
        }
        bm.fo_disable(f, FACE_TEMP);
    }
}

/// `bmesh.ops.recalc_face_normals(bm, faces)`.
pub fn recalc_face_normals(bm: &mut BMesh, faces: &[u32]) {
    exec(bm, NORMALS_CALC, |bm| {
        let groups = calc_face_groups(bm, |bm, l| bm.edge_is_manifold(bm.l[l].e));
        for &f in faces {
            bm.fo_enable(f, FACE_FLAG);
        }
        for g in groups {
            if g.iter().any(|&f| bm.fo_test(f, FACE_FLAG)) {
                recalc_face_normals_array(bm, &g, FACE_FLAG);
            }
        }
    })
}

fn op_recalc_face_normals(bm: &mut BMesh, args: &Value) -> Result<Value, String> {
    let faces = arg_faces(bm, args, "faces");
    recalc_face_normals(bm, &faces);
    Ok(json!({}))
}

// ---------------------------------------------------------------------- collapse, pointmerge

const EDGE_MARK: u16 = 1;

/// `bmo_collapsecon_do_layer`.
fn collapsecon_do_layer(bm: &mut BMesh, layer: usize, oflag: u16) {
    let t = bm.ldata.layers[layer].role.cd_type();
    let mut walker = super::walkers::LoopDataWalker::new(oflag, layer);
    for f in bm.faces() {
        for l in bm.face_loops(f) {
            if !bm.eo_test(bm.l[l].e, oflag) {
                continue;
            }
            let mut blocks: Vec<u32> = Vec::new();
            let mut cur = walker.begin(bm, l);
            while let Some(l2) = cur {
                blocks.push(l2);
                cur = walker.step(bm);
            }
            if !blocks.is_empty() {
                let vals: Vec<Vec<u32>> = blocks.iter().map(|&b| bm.ldata.layers[layer].get(b).to_vec()).collect();
                let mid = super::walkers::cd_minmax_mid(t, &vals);
                while let Some(b) = blocks.pop() {
                    bm.ldata.layers[layer].set(b, &mid);
                }
            }
        }
    }
}

/// `bmesh.ops.collapse_uvs(bm, edges)`.
pub fn collapse_uvs(bm: &mut BMesh, edges: &[u32]) {
    exec(bm, 0, |bm| {
        let layers = bm.ldata.math_layers();
        if layers.is_empty() {
            return;
        }
        for &e in edges {
            bm.eo_enable(e, EDGE_MARK);
        }
        for i in layers {
            collapsecon_do_layer(bm, i, EDGE_MARK);
        }
    })
}

fn op_collapse_uvs(bm: &mut BMesh, args: &Value) -> Result<Value, String> {
    let edges = arg_edges(bm, args, "edges");
    collapse_uvs(bm, &edges);
    Ok(json!({}))
}

/// `bmo_collapse_exec`.
fn collapse_exec(bm: &mut BMesh, edges: &[u32], uvs: bool) {
    if uvs {
        collapse_uvs(bm, edges);
    }
    let mut map: HashMap<u32, u32> = HashMap::new();
    for &e in edges {
        bm.eo_enable(e, EDGE_MARK);
    }
    let mut walker = super::walkers::VertShellWalker::new(EDGE_MARK);
    for e in bm.edges() {
        if !bm.eo_test(e, EDGE_MARK) {
            continue;
        }
        let mut stack: Vec<u32> = Vec::new();
        let mut center = [0f32; 3];
        let mut count = 0;
        let mut cur = walker.begin_vert(bm, bm.e[e].v1);
        while let Some(e2) = cur {
            stack.push(e2);
            let (a, b) = (bm.v[bm.e[e2].v1].co, bm.v[bm.e[e2].v2].co);
            center = [center[0] + a[0], center[1] + a[1], center[2] + a[2]];
            center = [center[0] + b[0], center[1] + b[1], center[2] + b[2]];
            count += 2;
            let (v1, v2) = (bm.e[e2].v1, bm.e[e2].v2);
            bm.v[v1].hflag &= !TAG;
            bm.v[v2].hflag &= !TAG;
            cur = walker.step(bm);
        }
        if let Some(&top) = stack.last() {
            let m = 1.0 / count as f32;
            center = [center[0] * m, center[1] * m, center[2] * m];
            let v_tar = bm.e[top].v1;
            while let Some(e2) = stack.pop() {
                for v_src in [bm.e[e2].v1, bm.e[e2].v2] {
                    bm.v[v_src].co = center;
                    if v_src != v_tar && bm.v[v_src].hflag & TAG == 0 {
                        bm.v[v_src].hflag |= TAG;
                        map.insert(v_src, v_tar);
                    }
                }
            }
        }
    }
    exec(bm, NORMALS_CALC, |bm| weld_verts_exec(bm, &map, false, false));
}

/// `bmesh.ops.collapse(bm, edges, uvs)`.
pub fn collapse(bm: &mut BMesh, edges: &[u32], uvs: bool) {
    exec(bm, NORMALS_CALC, |bm| collapse_exec(bm, edges, uvs))
}

fn op_collapse(bm: &mut BMesh, args: &Value) -> Result<Value, String> {
    let edges = arg_edges(bm, args, "edges");
    collapse(bm, &edges, arg_bool(args, "uvs", false));
    Ok(json!({}))
}

/// `bmesh.ops.pointmerge(bm, verts, merge_co, vert_target)`.
pub fn pointmerge(bm: &mut BMesh, verts: &[u32], merge_co: [f32; 3], vert_target: Option<u32>) {
    exec(bm, NORMALS_CALC, |bm| {
        let mut map: HashMap<u32, u32> = HashMap::new();
        let is_explicit_snap = vert_target.is_some();
        let mut target = vert_target;
        for &v in verts {
            match target {
                None => {
                    target = Some(v);
                    bm.v[v].co = merge_co;
                }
                Some(t) if v != t => {
                    map.insert(v, t);
                }
                _ => {}
            }
        }
        exec(bm, NORMALS_CALC, |bm| weld_verts_exec(bm, &map, false, !is_explicit_snap));
    })
}

fn op_pointmerge(bm: &mut BMesh, args: &Value) -> Result<Value, String> {
    let verts = arg_verts(bm, args, "verts");
    let co = super::arg_vec3(args, "merge_co").unwrap_or([0.0; 3]);
    let vt = args.get("vert_target").and_then(|x| elems(x, "v").first().copied().or_else(|| x.get("v").and_then(Value::as_u64).map(|i| i as u32))).filter(|&v| bm.v.is_used(v));
    pointmerge(bm, &verts, co, vt);
    Ok(json!({}))
}

// ---------------------------------------------------------------------- dissolve

const D_FACE_MARK: u16 = 1;
const D_FACE_ORIG: u16 = 2;
const D_FACE_NEW: u16 = 4;
const D_FACE_TAG: u16 = 8;
const D_EDGE_TAG: u16 = 2;
const D_EDGE_ISGC: u16 = 8;
const D_EDGE_CHAIN: u16 = 16;
const D_VERT_MARK: u16 = 1;
const D_VERT_TAG: u16 = 2;
const D_VERT_MARK_PAIR: u16 = 4;
const D_VERT_ISGC: u16 = 8;
const D_VERT_MARK_TEAR: u16 = 16;

/// `bmo_vert_calc_edge_angle_blended`.
fn vert_calc_edge_angle_blended(bm: &BMesh, v: u32) -> f32 {
    let (ea, eb) = bm.vert_edge_pair(v).unwrap();
    let va = bm.edge_other_vert(ea, v);
    let vb = bm.edge_other_vert(eb, v);
    let mut angle = std::f32::consts::PI - angle_v3v3v3(bm.v[va].co, bm.v[v].co, bm.v[vb].co);
    if let Some((fa, fb)) = bm.edge_face_pair(bm.v[v].e) {
        let na = bm.face_calc_normal(fa);
        let nb = bm.face_calc_normal(fb);
        let raw_factor = (-dot3(na, nb)).clamp(0.0, 1.0);
        let normal_angle = std::f32::consts::PI - angle_on_axis_v3v3v3_v3(bm.v[va].co, bm.v[v].co, bm.v[vb].co, bm.v[v].no);
        angle = interpf(angle, normal_angle, raw_factor);
    }
    angle
}

/// `bm_vert_collapse_edge_and_merge`.
fn vert_collapse_edge_and_merge(bm: &mut BMesh, v: u32, do_del: bool) -> u32 {
    let (ea, eb) = bm.vert_edge_pair(v).unwrap();
    eflag_merge_ex(bm, ea, eb, HIDDEN);
    let e_kill = bm.v[v].e;
    let e_new = bm.vert_collapse_edge(e_kill, v, do_del, true, true);
    if e_new != NIL && bm.e[e_new].hflag & HIDDEN == 0 {
        let (a, b) = (bm.e[e_new].v1, bm.e[e_new].v2);
        if bm.v[a].hflag & HIDDEN != 0 || bm.v[b].hflag & HIDDEN != 0 {
            // BM_edge_select_set_noflush(false): clear the select flag of the edge.
            bm.e[e_new].hflag &= !SELECT;
            bm.e[e_new].hflag |= HIDDEN;
        }
    }
    e_new
}

/// `bm_face_split` of bmo_dissolve.cc.
fn dissolve_face_split(bm: &mut BMesh, oflag: u16, use_edge_delete: bool) {
    let mut edge_delete_verts: Vec<u32> = Vec::new();
    let mut it = bm.iter_v();
    while let Some(v) = bm.step_v(&mut it) {
        if bm.vo_test(v, oflag) && !bm.vert_is_edge_pair(v) {
            for l in bm.vert_loops(v) {
                let f = bm.l[l].f;
                if bm.f[f].len > 3 {
                    let (ln, lp) = (bm.l[l].next, bm.l[l].prev);
                    if !bm.vo_test(bm.l[ln].v, oflag) && !bm.vo_test(bm.l[lp].v, oflag) {
                        bm.face_split(f, ln, lp, None, true);
                    }
                }
            }
            if use_edge_delete {
                edge_delete_verts.push(v);
            }
        }
    }
    if use_edge_delete {
        while let Some(v) = edge_delete_verts.pop() {
            while bm.v[v].e != NIL {
                let e = bm.v[v].e;
                bm.edge_kill(e);
            }
        }
    }
}

/// `bmo_dissolve_faces_exec`: returns `region.out`.
fn dissolve_faces_exec(bm: &mut BMesh, faces: &[u32], use_verts: bool) -> Vec<u32> {
    if use_verts {
        let mut it = bm.iter_v();
        while let Some(v) = bm.step_v(&mut it) {
            if !bm.vert_is_edge_pair(v) {
                bm.vo_enable(v, D_VERT_MARK);
            } else {
                bm.vo_disable(v, D_VERT_MARK);
            }
        }
    }
    for &f in faces {
        bm.fo_enable(f, D_FACE_MARK | D_FACE_TAG);
    }
    let mut regions: Vec<Vec<u32>> = Vec::new();
    for &f in faces {
        if !bm.fo_test(f, D_FACE_TAG) {
            continue;
        }
        let mut w = super::walkers::IslandWalker::new(0, D_FACE_MARK, true);
        let Some(f0) = w.begin(bm, f) else { continue };
        let Some(f1) = w.step(bm) else { continue };
        let mut region = vec![f0, f1];
        while let Some(fi) = w.step(bm) {
            region.push(fi);
        }
        for &fr in &region {
            bm.fo_disable(fr, D_FACE_TAG);
            bm.fo_enable(fr, D_FACE_ORIG);
        }
        regions.push(region);
    }
    let mut totface_target = bm.totface() as i64;
    for region in &regions {
        let (mut f_new, f_double) = bm.faces_join(region, true);
        if f_new != NIL {
            totface_target -= region.len() as i64 - 1;
            if f_double != NIL {
                bm.face_kill(f_new);
                totface_target -= 1;
                f_new = f_double;
            }
            bm.fo_disable(f_new, D_FACE_ORIG);
            bm.fo_enable(f_new, D_FACE_NEW);
        } else {
            for &fr in region {
                bm.fo_disable(fr, D_FACE_ORIG);
            }
        }
    }
    if totface_target != bm.totface() as i64 {
        let geom: Vec<(char, u32)> = faces_with_flag(bm, D_FACE_ORIG).into_iter().map(|f| ('f', f)).collect();
        delete(bm, &geom, DEL_FACES);
    }
    if use_verts {
        let mut it = bm.iter_v();
        let mut cur = bm.step_v(&mut it);
        while let Some(v) = cur {
            let next = bm.step_v(&mut it);
            if bm.vo_test(v, D_VERT_MARK) && bm.vert_is_edge_pair(v) {
                vert_collapse_edge_and_merge(bm, v, true);
            }
            cur = next;
        }
    }
    faces_with_flag(bm, D_FACE_NEW)
}

/// `bmesh.ops.dissolve_faces(bm, faces, use_verts)`: `region.out`.
pub fn dissolve_faces(bm: &mut BMesh, faces: &[u32], use_verts: bool) -> Vec<u32> {
    exec(bm, NORMALS_CALC, |bm| dissolve_faces_exec(bm, faces, use_verts))
}

fn op_dissolve_faces(bm: &mut BMesh, args: &Value) -> Result<Value, String> {
    let faces = arg_faces(bm, args, "faces");
    let r = dissolve_faces(bm, &faces, arg_bool(args, "use_verts", false));
    Ok(json!({ "region": out_elems("f", &r) }))
}

/// `bmo_find_end_of_chain`.
fn find_end_of_chain(bm: &mut BMesh, e: u32, v: u32, edge_oflag: u16) -> u32 {
    let (mut e, mut v) = (e, v);
    let v_init = v;
    while bm.vert_is_edge_pair(v) {
        e = bm.disk_edge_next(e, v);
        v = bm.edge_other_vert(e, v);
        if edge_oflag != 0 && bm.eo_test(e, edge_oflag) {
            return NIL;
        }
        if edge_oflag != 0 {
            bm.eo_enable(e, edge_oflag);
        }
        if v == v_init {
            return NIL;
        }
    }
    v
}
/// `bmo_vert_touches_unselected_face`.
fn vert_touches_unselected_face(bm: &BMesh, v: u32) -> bool {
    if bm.vo_test(v, D_VERT_MARK) {
        return false;
    }
    for la in bm.vert_loops(v) {
        let lb = bm.loop_other_edge_loop(la, v);
        if !bm.eo_test(bm.l[la].e, D_EDGE_TAG) && !bm.eo_test(bm.l[lb].e, D_EDGE_TAG) {
            return true;
        }
    }
    false
}
/// `bmo_vert_tagged_edges_count_at_most`.
fn vert_tagged_edges_count_at_most(bm: &BMesh, v: u32, fl: u16, max: usize) -> usize {
    let mut n = 0;
    for e in bm.vert_edges(v) {
        if bm.eo_test(e, fl) {
            n += 1;
        }
        if n == max {
            return n;
        }
    }
    n
}

/// `bmo_dissolve_edges_exec`.
fn dissolve_edges_exec(bm: &mut BMesh, edges: &[u32], use_verts_in: bool, use_face_split: bool, angle_threshold: f32, use_preserve_quads: bool) {
    let angle_epsilon = 0.0001f32 * (180.0 / std::f32::consts::PI);
    let use_verts = use_verts_in && angle_threshold > angle_epsilon;
    let dissolve_all = angle_threshold > std::f32::consts::PI - angle_epsilon;
    if use_face_split || use_verts {
        for &e in edges {
            bm.eo_enable(e, D_EDGE_TAG);
        }
    }
    for &e in edges {
        if bm.vert_is_edge_pair(bm.e[e].v1) || bm.vert_is_edge_pair(bm.e[e].v2) {
            bm.eo_enable(e, D_EDGE_CHAIN);
        }
        if let Some((fa, fb)) = bm.edge_face_pair(e) {
            for f in [fa, fb] {
                for l in bm.face_loops(f) {
                    let (v, le) = (bm.l[l].v, bm.l[l].e);
                    bm.vo_enable(v, D_VERT_ISGC);
                    bm.eo_enable(le, D_EDGE_ISGC);
                }
            }
            if use_verts && bm.eo_test(e, D_EDGE_CHAIN) {
                let (v1, v2) = (bm.e[e].v1, bm.e[e].v2);
                find_end_of_chain(bm, e, v1, D_EDGE_TAG);
                find_end_of_chain(bm, e, v2, D_EDGE_TAG);
            }
        }
    }
    if use_verts {
        for &e in edges {
            let Some((fa, fb)) = bm.edge_face_pair(e) else { continue };
            for i in 0..2 {
                let mut v_edge = if i == 0 { bm.e[e].v1 } else { bm.e[e].v2 };
                if use_preserve_quads && bm.f[fa].len == 3 && bm.f[fb].len == 3 && vert_tagged_edges_count_at_most(bm, v_edge, D_EDGE_TAG, 2) == 1 {
                    continue;
                }
                if bm.vert_is_edge_pair(v_edge) {
                    v_edge = find_end_of_chain(bm, e, v_edge, D_EDGE_CHAIN);
                }
                if v_edge == NIL {
                    continue;
                }
                if vert_touches_unselected_face(bm, v_edge) && vert_tagged_edges_count_at_most(bm, v_edge, D_EDGE_TAG, 2) != 1 {
                    continue;
                }
                bm.vo_enable(v_edge, D_VERT_MARK);
            }
        }
    }
    if use_face_split {
        let mut it = bm.iter_v();
        while let Some(v) = bm.step_v(&mut it) {
            let untag = bm.vert_edges(v).iter().filter(|&&e| !bm.eo_test(e, D_EDGE_TAG)).count();
            if untag <= 2 {
                bm.vo_enable(v, D_VERT_TAG);
            }
        }
        dissolve_face_split(bm, D_VERT_TAG, false);
    }
    for &e in edges {
        if !bm.e.is_used(e) {
            continue;
        }
        if let Some((la, lb)) = bm.edge_loop_pair(e) {
            bm.faces_join_pair(la, lb, false);
        }
    }
    let mut it = bm.iter_e();
    let mut cur = bm.step_e(&mut it);
    while let Some(e) = cur {
        let next = bm.step_e(&mut it);
        if bm.e[e].l == NIL && bm.eo_test(e, D_EDGE_ISGC) {
            bm.edge_kill(e);
        }
        cur = next;
    }
    let mut it = bm.iter_v();
    let mut cur = bm.step_v(&mut it);
    while let Some(v) = cur {
        let next = bm.step_v(&mut it);
        if bm.v[v].e == NIL && bm.vo_test(v, D_VERT_ISGC) {
            bm.vert_kill(v);
        }
        cur = next;
    }
    if use_verts {
        let mut it = bm.iter_v();
        while let Some(v) = bm.step_v(&mut it) {
            if !bm.vo_test(v, D_VERT_MARK) {
                continue;
            }
            let Some((ea, eb)) = bm.vert_edge_pair(v) else {
                bm.vo_disable(v, D_VERT_MARK);
                continue;
            };
            if dissolve_all {
                continue;
            }
            if bm.eo_test(ea, D_EDGE_CHAIN) || bm.eo_test(eb, D_EDGE_CHAIN) {
                continue;
            }
            if vert_calc_edge_angle_blended(bm, v) > angle_threshold - angle_epsilon {
                bm.vo_disable(v, D_VERT_MARK);
            }
        }
        let mut it = bm.iter_v();
        let mut cur = bm.step_v(&mut it);
        while let Some(v) = cur {
            let next = bm.step_v(&mut it);
            if bm.vo_test(v, D_VERT_MARK) && bm.vert_is_edge_pair(v) {
                vert_collapse_edge_and_merge(bm, v, true);
            }
            cur = next;
        }
    }
}

/// `bmesh.ops.dissolve_edges(bm, edges, use_verts, use_face_split, angle_threshold,
/// use_preserve_quads)`: `region.out` is empty in Blender 5.2 (the op does not fill it).
pub fn dissolve_edges(bm: &mut BMesh, edges: &[u32], use_verts: bool, use_face_split: bool, angle_threshold: f32, use_preserve_quads: bool) {
    exec(bm, NORMALS_CALC, |bm| dissolve_edges_exec(bm, edges, use_verts, use_face_split, angle_threshold, use_preserve_quads))
}

fn op_dissolve_edges(bm: &mut BMesh, args: &Value) -> Result<Value, String> {
    let edges = arg_edges(bm, args, "edges");
    dissolve_edges(bm, &edges, arg_bool(args, "use_verts", false), arg_bool(args, "use_face_split", false), arg_f32(args, "angle_threshold", std::f32::consts::PI), arg_bool(args, "use_preserve_quads", false));
    Ok(json!({ "region": [] }))
}

/// `bmo_dissolve_verts_exec`.
fn dissolve_verts_exec(bm: &mut BMesh, verts: &[u32], use_face_split: bool, use_boundary_tear: bool) {
    for &v in verts {
        bm.vo_enable(v, D_VERT_MARK | D_VERT_ISGC);
    }
    if use_face_split {
        dissolve_face_split(bm, D_VERT_MARK, false);
    }
    if use_boundary_tear {
        for &v in verts {
            if !bm.vert_is_edge_pair(v) && bm.vert_edges(v).iter().any(|&e| bm.edge_is_boundary(e)) {
                bm.vo_enable(v, D_VERT_MARK_TEAR);
            }
        }
        dissolve_face_split(bm, D_VERT_MARK_TEAR, true);
    }
    for &v in verts {
        if !bm.v.is_used(v) {
            continue;
        }
        let mut e_first = NIL;
        for l_first in bm.vert_loops(v) {
            for l in bm.face_loops_from(l_first) {
                let (lv, le) = (bm.l[l].v, bm.l[l].e);
                bm.vo_enable(lv, D_VERT_ISGC);
                bm.eo_enable(le, D_EDGE_ISGC);
            }
            e_first = bm.l[l_first].e;
        }
        if e_first != NIL {
            let mut e = e_first;
            loop {
                let e_next = bm.disk_edge_next(e, v);
                if bm.edge_is_wire(e) {
                    bm.edge_kill(e);
                }
                e = e_next;
                if e == e_first {
                    break;
                }
            }
        }
    }
    for &v in verts {
        if bm.v.is_used(v) && bm.vert_is_edge_pair(v) {
            bm.vo_enable(v, D_VERT_MARK_PAIR);
        }
    }
    for &v in verts {
        if !bm.v.is_used(v) || bm.vo_test(v, D_VERT_MARK_PAIR) {
            continue;
        }
        // BM_faces_join_pair with do_del = false kills only the faces: the disk cycle of `v`
        // does not change, so a list of the edges gives the iterator order.
        for e in bm.vert_edges(v) {
            if let Some((la, lb)) = bm.edge_loop_pair(e) {
                bm.faces_join_pair(la, lb, false);
            }
        }
    }
    let mut it = bm.iter_e();
    let mut cur = bm.step_e(&mut it);
    while let Some(e) = cur {
        let next = bm.step_e(&mut it);
        if bm.e[e].l == NIL && bm.eo_test(e, D_EDGE_ISGC) {
            bm.edge_kill(e);
        }
        cur = next;
    }
    for &v in verts {
        if bm.v.is_used(v) && bm.vert_is_edge_pair(v) {
            vert_collapse_edge_and_merge(bm, v, false);
        }
    }
    let mut it = bm.iter_v();
    let mut cur = bm.step_v(&mut it);
    while let Some(v) = cur {
        let next = bm.step_v(&mut it);
        if bm.v[v].e == NIL && bm.vo_test(v, D_VERT_ISGC) {
            bm.vert_kill(v);
        }
        cur = next;
    }
}

/// `bmesh.ops.dissolve_verts(bm, verts, use_face_split, use_boundary_tear)`.
pub fn dissolve_verts(bm: &mut BMesh, verts: &[u32], use_face_split: bool, use_boundary_tear: bool) {
    exec(bm, NORMALS_CALC, |bm| dissolve_verts_exec(bm, verts, use_face_split, use_boundary_tear))
}

fn op_dissolve_verts(bm: &mut BMesh, args: &Value) -> Result<Value, String> {
    let verts = arg_verts(bm, args, "verts");
    dissolve_verts(bm, &verts, arg_bool(args, "use_face_split", false), arg_bool(args, "use_boundary_tear", false));
    Ok(json!({}))
}

/// `bmo_dissolve_degenerate_exec`.
fn dissolve_degenerate_exec(bm: &mut BMesh, dist: f32, edges: &[u32]) {
    const EDGE_COLLAPSE: u16 = 2;
    let dist_sq = dist * dist;
    for &e in edges {
        bm.eo_enable(e, EDGE_MARK);
    }
    let mut found = false;
    let mut it = bm.iter_e();
    while let Some(e) = bm.step_e(&mut it) {
        if bm.eo_test(e, EDGE_MARK) {
            let (a, b) = (bm.v[bm.e[e].v1].co, bm.v[bm.e[e].v2].co);
            if len_squared_v3v3(a, b) < dist_sq {
                bm.eo_enable(e, EDGE_COLLAPSE);
                found = true;
            }
        }
        for l in bm.edge_loops(e) {
            bm.l[l].hflag &= !TAG;
        }
    }
    if found {
        let col = edges_with_flag(bm, EDGE_COLLAPSE);
        exec(bm, NORMALS_CALC, |bm| collapse_exec(bm, &col, true));
    }
    found = false;
    let mut it = bm.iter_e();
    while let Some(e) = bm.step_e(&mut it) {
        if bm.e[e].l == NIL || !bm.eo_test(e, EDGE_MARK) {
            continue;
        }
        let mut l_first = bm.e[e].l;
        let mut l_iter = l_first;
        loop {
            let mut test = false;
            if bm.l[l_iter].hflag & TAG == 0 {
                bm.l[l_iter].hflag |= TAG;
                let lp = bm.l[l_iter].prev;
                test = bm.eo_test(bm.l[lp].e, EDGE_MARK) && !bm.eo_test(bm.l[l_iter].e, EDGE_COLLAPSE) && !bm.eo_test(bm.l[lp].e, EDGE_COLLAPSE);
            }
            if test {
                let co = bm.v[bm.l[l_iter].v].co;
                let mut dir_prev = sub3(bm.v[bm.l[bm.l[l_iter].prev].v].co, co);
                let mut dir_next = sub3(bm.v[bm.l[bm.l[l_iter].next].v].co, co);
                let len_prev = normalize_v3(&mut dir_prev);
                let len_next = normalize_v3(&mut dir_next);
                if len_v3v3(dir_prev, dir_next) * len_prev.min(len_next) <= dist {
                    let mut reset = false;
                    let f = bm.l[l_iter].f;
                    if (len_prev - len_next).abs() <= dist {
                        if bm.f[f].len == 3 {
                            let ln = bm.l[l_iter].next;
                            bm.eo_enable(bm.l[ln].e, EDGE_COLLAPSE);
                            found = true;
                        } else {
                            let (lp, ln) = (bm.l[l_iter].prev, bm.l[l_iter].next);
                            let (f_new, l_split) = bm.face_split(f, lp, ln, None, true);
                            if f_new != NIL {
                                bm.eo_enable(bm.l[l_split].e, EDGE_COLLAPSE);
                                found = true;
                                reset = true;
                            }
                        }
                    } else if len_prev < len_next {
                        let (le, lv) = (bm.l[l_iter].e, bm.l[l_iter].v);
                        bm.edge_split(le, lv, len_prev / len_next);
                        let (lp, ln) = (bm.l[l_iter].prev, bm.l[l_iter].next);
                        let (f_new, l_split) = bm.face_split(f, lp, ln, None, true);
                        if f_new != NIL {
                            bm.eo_enable(bm.l[l_split].e, EDGE_COLLAPSE);
                            found = true;
                        }
                        reset = true;
                    } else if len_next < len_prev {
                        let lp = bm.l[l_iter].prev;
                        let (le, lv) = (bm.l[lp].e, bm.l[l_iter].v);
                        bm.edge_split(le, lv, len_next / len_prev);
                        let (lp, ln) = (bm.l[l_iter].prev, bm.l[l_iter].next);
                        let (f_new, l_split) = bm.face_split(f, lp, ln, None, true);
                        if f_new != NIL {
                            bm.eo_enable(bm.l[l_split].e, EDGE_COLLAPSE);
                            found = true;
                        }
                        reset = true;
                    }
                    if reset {
                        l_first = l_iter;
                    }
                }
            }
            l_iter = bm.l[l_iter].radial_next;
            if l_iter == l_first {
                break;
            }
        }
    }
    if found {
        let col = edges_with_flag(bm, EDGE_COLLAPSE);
        exec(bm, NORMALS_CALC, |bm| collapse_exec(bm, &col, true));
    }
}

/// `bmesh.ops.dissolve_degenerate(bm, dist, edges)`.
pub fn dissolve_degenerate(bm: &mut BMesh, dist: f32, edges: &[u32]) {
    exec(bm, NORMALS_CALC, |bm| dissolve_degenerate_exec(bm, dist, edges))
}

fn op_dissolve_degenerate(bm: &mut BMesh, args: &Value) -> Result<Value, String> {
    let edges = arg_edges(bm, args, "edges");
    dissolve_degenerate(bm, arg_f32(args, "dist", 0.0), &edges);
    Ok(json!({}))
}

// ---------------------------------------------------------------------- dissolve_limit

const DELIM_NORMAL: i32 = 1 << 0;
const DELIM_MATERIAL: i32 = 1 << 1;
const DELIM_SEAM: i32 = 1 << 2;
const DELIM_SHARP: i32 = 1 << 3;
const DELIM_UV: i32 = 1 << 4;
const COST_INVALID: f32 = f32::MAX;

/// The `delimit` argument: a list of names (`{'NORMAL', 'UV', ...}` in Python) or an int. When the
/// caller does not give it, the value is `NORMAL`: `bmo_op_slots_init` sets each enum and flag slot
/// to the first value of its enum table (`bmo_enum_dissolve_limit_flags[0]`).
fn arg_delimit(args: &Value) -> i32 {
    match args.get("delimit") {
        Some(Value::Number(n)) => n.as_i64().unwrap_or(0) as i32,
        Some(Value::Array(a)) => a
            .iter()
            .filter_map(Value::as_str)
            .map(|s| match s {
                "NORMAL" => DELIM_NORMAL,
                "MATERIAL" => DELIM_MATERIAL,
                "SEAM" => DELIM_SEAM,
                "SHARP" => DELIM_SHARP,
                "UV" => DELIM_UV,
                _ => 0,
            })
            .fold(0, |a, b| a | b),
        _ => DELIM_NORMAL,
    }
}

/// `DEG2RADF(90.0f)`.
fn deg90() -> f32 {
    90.0f32 * (std::f64::consts::PI / 180.0) as f32
}

/// `BM_edge_is_contiguous`.
fn edge_is_contiguous(bm: &BMesh, e: u32) -> bool {
    let l = bm.e[e].l;
    if l == NIL {
        return false;
    }
    let lo = bm.l[l].radial_next;
    lo != l && bm.l[lo].radial_next == l && bm.l[lo].v != bm.l[l].v
}

/// `BM_edge_is_contiguous_loop_cd` for loop layer `layer`.
fn edge_is_contiguous_loop_cd(bm: &BMesh, e: u32, layer: usize) -> bool {
    let l0 = bm.e[e].l;
    if l0 != NIL && bm.l[l0].radial_next != l0 {
        let ly = &bm.ldata.layers[layer];
        let t = ly.role.cd_type();
        let (b1, b2) = (l0, bm.l[l0].next);
        let mut l_iter = bm.l[l0].radial_next;
        loop {
            let (i1, i2) = if bm.l[l_iter].v == bm.l[b1].v { (l_iter, bm.l[l_iter].next) } else { (bm.l[l_iter].next, l_iter) };
            if !super::walkers::cd_equals(t, ly.get(b1), ly.get(i1)) || !super::walkers::cd_equals(t, ly.get(b2), ly.get(i2)) {
                return false;
            }
            l_iter = bm.l[l_iter].radial_next;
            if l_iter == l0 {
                break;
            }
        }
    }
    true
}

struct DelimitData {
    delimit: i32,
    uv_layers: Vec<usize>,
}

/// `bm_edge_is_delimiter` (the caller makes sure that `e` is manifold).
fn dl_edge_is_delimiter(bm: &BMesh, e: u32, d: &DelimitData) -> bool {
    let dl = d.delimit;
    if dl != 0 {
        if dl & DELIM_SEAM != 0 && bm.e[e].hflag & SEAM != 0 {
            return true;
        }
        if dl & DELIM_SHARP != 0 && bm.e[e].hflag & SMOOTH == 0 {
            return true;
        }
        if dl & DELIM_MATERIAL != 0 {
            let l = bm.e[e].l;
            if bm.f[bm.l[l].f].mat_nr != bm.f[bm.l[bm.l[l].radial_next].f].mat_nr {
                return true;
            }
        }
        if dl & DELIM_NORMAL != 0 && !edge_is_contiguous(bm, e) {
            return true;
        }
        if dl & DELIM_UV != 0 && !d.uv_layers.iter().all(|&ly| edge_is_contiguous_loop_cd(bm, e, ly)) {
            return true;
        }
    }
    false
}

/// `bm_vert_is_delimiter`.
fn dl_vert_is_delimiter(bm: &BMesh, v: u32, d: &DelimitData) -> bool {
    if d.delimit != 0 {
        let e_first = bm.v[v].e;
        let mut e = e_first;
        loop {
            if bm.edge_is_manifold(e) && dl_edge_is_delimiter(bm, e, d) {
                return true;
            }
            e = bm.disk_edge_next(e, v);
            if e == e_first {
                break;
            }
        }
    }
    false
}

/// `BM_vert_calc_edge_angle`.
fn vert_calc_edge_angle(bm: &BMesh, v: u32) -> f32 {
    let e1 = bm.v[v].e;
    if e1 != NIL {
        let e2 = bm.disk_edge_next(e1, v);
        if e1 != e2 && e1 == bm.disk_edge_next(e2, v) {
            let v1 = bm.edge_other_vert(e1, v);
            let v2 = bm.edge_other_vert(e2, v);
            return std::f32::consts::PI - angle_v3v3v3(bm.v[v1].co, bm.v[v].co, bm.v[v2].co);
        }
    }
    deg90()
}

/// `BM_edge_calc_face_angle`.
fn edge_calc_face_angle(bm: &BMesh, e: u32) -> f32 {
    if bm.edge_is_manifold(e) {
        let l1 = bm.e[e].l;
        let l2 = bm.l[l1].radial_next;
        return angle_normalized_v3v3(bm.f[bm.l[l1].f].no, bm.f[bm.l[l2].f].no);
    }
    deg90()
}

/// `bm_vert_edge_face_angle`.
fn dl_vert_edge_face_angle(bm: &BMesh, v: u32, d: &DelimitData) -> f32 {
    let unit_to_angle = deg90();
    let angle_to_unit = 1.0f32 / unit_to_angle;
    let angle = vert_calc_edge_angle(bm, v);
    let e = bm.v[v].e;
    if e != NIL && bm.edge_is_manifold(e) && !dl_vert_is_delimiter(bm, v, d) {
        return ((angle * angle_to_unit) * (edge_calc_face_angle(bm, e) * angle_to_unit)) * unit_to_angle;
    }
    angle
}

/// `bm_edge_calc_dissolve_error`.
fn dl_edge_calc_dissolve_error(bm: &BMesh, e: u32, d: &DelimitData) -> f32 {
    if bm.edge_is_manifold(e) && !dl_edge_is_delimiter(bm, e, d) {
        let l = bm.e[e].l;
        let mut c = dot3(bm.f[bm.l[l].f].no, bm.f[bm.l[bm.l[l].radial_next].f].no);
        if edge_is_contiguous(bm, e) {
            c *= -1.0;
        }
        return c;
    }
    COST_INVALID
}

/// `axis_dominant_v3_to_m3` (`ortho_basis_v3v3_v3`, then `transpose_m3`): the rows of the
/// result before the transpose (`n1`, `n2`, `n`).
fn axis_dominant_rows(n: [f32; 3]) -> [[f32; 3]; 3] {
    let f = n[0] * n[0] + n[1] * n[1];
    let (n1, n2);
    if f > f32::EPSILON {
        let d = 1.0f32 / f.sqrt();
        let a = [n[1] * d, -n[0] * d, 0.0];
        n2 = [-n[2] * a[1], n[2] * a[0], n[0] * a[1] - n[1] * a[0]];
        n1 = a;
    } else {
        n1 = [if n[2] < 0.0 { -1.0 } else { 1.0 }, 0.0, 0.0];
        n2 = [0.0, 1.0, 0.0];
    }
    [n1, n2, n]
}

/// `mul_v2_m3v3_center` with the matrix of `axis_dominant_v3_to_m3` (given by its rows before
/// the transpose).
fn mul_v2_m3v3_center(rows: &[[f32; 3]; 3], a: [f32; 3], center: [f32; 3]) -> [f32; 2] {
    let co = sub3(a, center);
    [
        rows[0][0] * co[0] + rows[0][1] * co[1] + rows[0][2] * co[2],
        rows[1][0] * co[0] + rows[1][1] * co[1] + rows[1][2] * co[2],
    ]
}

fn cross_tri_v2(v1: [f32; 2], v2: [f32; 2], v3: [f32; 2]) -> f32 {
    (v1[0] - v2[0]) * (v2[1] - v3[1]) + (v1[1] - v2[1]) * (v3[0] - v2[0])
}
fn signum_i(a: f32) -> i32 {
    if a > 0.0 {
        1
    } else if a < 0.0 {
        -1
    } else {
        0
    }
}
fn line_point_side_v2(l1: [f32; 2], l2: [f32; 2], pt: [f32; 2]) -> f32 {
    ((l1[0] - pt[0]) * (l2[1] - pt[1])) - ((l2[0] - pt[0]) * (l1[1] - pt[1]))
}
fn isect_point_tri_v2_cw(pt: [f32; 2], v1: [f32; 2], v2: [f32; 2], v3: [f32; 2]) -> bool {
    line_point_side_v2(v1, v2, pt) >= 0.0 && line_point_side_v2(v2, v3, pt) >= 0.0 && line_point_side_v2(v3, v1, pt) >= 0.0
}

/// `bm_loop_collapse_is_degenerate`.
fn loop_collapse_is_degenerate(bm: &BMesh, l_ear: u32) -> bool {
    let co = |l: u32| bm.v[bm.l[l].v].co;
    let center = co(l_ear);
    let rows = axis_dominant_rows(bm.f[bm.l[l_ear].f].no);
    let (lp, ln) = (bm.l[l_ear].prev, bm.l[l_ear].next);
    let mut tri = [mul_v2_m3v3_center(&rows, co(lp), center), [0.0, 0.0], mul_v2_m3v3_center(&rows, co(ln), center)];
    if !bm.vert_is_edge_pair(bm.l[lp].v) {
        let adj = mul_v2_m3v3_center(&rows, co(bm.l[lp].prev), center);
        if signum_i(cross_tri_v2(adj, tri[0], tri[1])) != signum_i(cross_tri_v2(adj, tri[0], tri[2])) {
            return true;
        }
    }
    if !bm.vert_is_edge_pair(bm.l[ln].v) {
        let adj = mul_v2_m3v3_center(&rows, co(bm.l[ln].next), center);
        if signum_i(cross_tri_v2(adj, tri[2], tri[1])) != signum_i(cross_tri_v2(adj, tri[2], tri[0])) {
            return true;
        }
    }
    if cross_tri_v2(tri[0], tri[1], tri[2]) < 0.0 {
        tri.swap(1, 2);
    }
    let l_first = lp;
    let mut l_iter = bm.l[ln].next;
    loop {
        let p = mul_v2_m3v3_center(&rows, co(l_iter), center);
        if isect_point_tri_v2_cw(p, tri[0], tri[1], tri[2]) {
            return true;
        }
        l_iter = bm.l[l_iter].next;
        if l_iter == l_first {
            break;
        }
    }
    false
}

/// `cos_v3v3v3`.
fn cos_v3v3v3(p1: [f32; 3], p2: [f32; 3], p3: [f32; 3]) -> f32 {
    let mut a = sub3(p2, p1);
    let mut b = sub3(p2, p3);
    normalize_v3(&mut a);
    normalize_v3(&mut b);
    dot3(a, b)
}

/// `bm_vert_collapse_is_degenerate`.
fn vert_collapse_is_degenerate(bm: &BMesh, v: u32) -> bool {
    if let Some((e0, e1)) = bm.vert_edge_pair(v) {
        if bm.edge_is_wire(e0) || bm.edge_is_wire(e1) {
            return false;
        }
        let v0 = bm.edge_other_vert(e0, v);
        let v1 = bm.edge_other_vert(e1, v);
        if cos_v3v3v3(bm.v[v0].co, bm.v[v].co, bm.v[v1].co).abs() < (1.0 - f32::EPSILON) {
            let l_first = bm.e[e1].l;
            let mut l_iter = l_first;
            loop {
                if bm.f[bm.l[l_iter].f].len > 3 {
                    let l_pivot = if bm.l[l_iter].v == v { l_iter } else { bm.l[l_iter].next };
                    if loop_collapse_is_degenerate(bm, l_pivot) {
                        return true;
                    }
                }
                l_iter = bm.l[l_iter].radial_next;
                if l_iter == l_first {
                    break;
                }
            }
        }
        return false;
    }
    true
}

/// `BM_mesh_decimate_dissolve_ex` with `oflag_out = FACE_NEW`, and `bmo_dissolve_limit_exec`.
/// The result is `region.out`.
fn dissolve_limit_exec(bm: &mut BMesh, angle_limit: f32, do_dissolve_boundaries: bool, delimit: i32, verts: &[u32], edges: &[u32]) -> Vec<u32> {
    use super::heap::{Heap, HeapNode};
    const FACE_NEW: u16 = 4;
    let angle_limit_cos_neg = -angle_limit.cos();
    let mut vinput: Vec<u32> = verts.to_vec();
    let mut d = DelimitData { delimit, uv_layers: Vec::new() };
    if d.delimit & DELIM_UV != 0 {
        d.uv_layers = (0..bm.ldata.layers.len()).filter(|&i| bm.ldata.layers[i].role.cd_type() == CdType::Float2).collect();
        if d.uv_layers.is_empty() {
            d.delimit &= !DELIM_UV;
        }
    }

    // --- first edges ---
    {
        let mut eheap: Heap<u32> = Heap::new();
        let mut etable: Vec<Option<HeapNode>> = vec![None; edges.len()];
        for e in bm.edges() {
            if bm.edge_is_wire(e) {
                bm.e[e].hflag |= TAG;
            } else {
                bm.e[e].hflag &= !TAG;
            }
            bm.e[e].index = -1;
        }
        bm.index_dirty |= DIRTY_EDGE;
        for (i, &e) in edges.iter().enumerate() {
            let cost = dl_edge_calc_dissolve_error(bm, e, &d);
            etable[i] = Some(eheap.insert(cost, e));
            bm.e[e].index = i as i32;
        }
        while !eheap.is_empty() {
            let top = eheap.top();
            if !(eheap.node_value(top) < angle_limit_cos_neg) {
                break;
            }
            let e = eheap.node_ptr(top);
            let i = bm.e[e].index as usize;
            let mut f_new = NIL;
            if bm.edge_is_manifold(e) {
                let l = bm.e[e].l;
                let lr = bm.l[l].radial_next;
                f_new = bm.faces_join_pair(l, lr, false);
                if f_new != NIL {
                    eheap.remove(top);
                    etable[i] = None;
                    bm.face_normal_update(f_new);
                    bm.fo_enable(f_new, FACE_NEW);
                    let l_first = bm.f[f_new].l_first;
                    let mut l_iter = l_first;
                    loop {
                        let le = bm.l[l_iter].e;
                        let j = bm.e[le].index;
                        if j != -1 {
                            if let Some(n) = etable[j as usize] {
                                let cost = dl_edge_calc_dissolve_error(bm, le, &d);
                                eheap.value_update(n, cost);
                            }
                        }
                        l_iter = bm.l[l_iter].next;
                        if l_iter == l_first {
                            break;
                        }
                    }
                }
            }
            if f_new == NIL {
                eheap.value_update(top, COST_INVALID);
            }
        }
        // prepare for cleanup
        bm.index_ensure(DIRTY_VERT);
        let mut rev: HashMap<i32, usize> = HashMap::new();
        for (i, &v) in vinput.iter().enumerate() {
            rev.insert(bm.v[v].index, i);
        }
        let earray = bm.edges();
        for &e in earray.iter().rev() {
            if bm.edge_is_wire(e) && bm.e[e].hflag & TAG == 0 {
                let (v1, v2) = (bm.e[e].v1, bm.e[e].v2);
                bm.edge_kill(e);
                for v in [v1, v2] {
                    if bm.v[v].e == NIL {
                        if let Some(&k) = rev.get(&bm.v[v].index) {
                            vinput[k] = NIL;
                        }
                        bm.vert_kill(v);
                    }
                }
            }
        }
    }

    // --- second verts ---
    if do_dissolve_boundaries {
        for &v in &vinput {
            if v != NIL && bm.vert_is_edge_pair(v) {
                let e = bm.v[v].e;
                bm.vert_collapse_edge(e, v, true, true, true);
            }
        }
    } else {
        for v in bm.verts() {
            bm.v[v].index = -1;
        }
        bm.index_dirty |= DIRTY_VERT;
        let mut vheap: Heap<u32> = Heap::new();
        let mut vtable: Vec<Option<HeapNode>> = vec![None; vinput.len()];
        for (i, &v) in vinput.iter().enumerate() {
            if v != NIL {
                let cost = dl_vert_edge_face_angle(bm, v, &d);
                vtable[i] = Some(vheap.insert(cost, v));
                bm.v[v].index = i as i32;
            }
        }
        let upd = |bm: &BMesh, vheap: &mut Heap<u32>, vtable: &[Option<HeapNode>], v: u32, only_invalid: bool| {
            let j = bm.v[v].index;
            if j != -1 {
                if let Some(n) = vtable[j as usize] {
                    if !only_invalid || vheap.node_value(n) == COST_INVALID {
                        let cost = dl_vert_edge_face_angle(bm, v, &d);
                        vheap.value_update(n, cost);
                    }
                }
            }
        };
        while !vheap.is_empty() {
            let top = vheap.top();
            if !(vheap.node_value(top) < angle_limit) {
                break;
            }
            let v = vheap.node_ptr(top);
            let i = bm.v[v].index as usize;
            let mut e_new = NIL;
            if !vert_collapse_is_degenerate(bm, v) {
                let e = bm.v[v].e;
                e_new = bm.vert_collapse_edge(e, v, true, true, true);
                if e_new != NIL {
                    vheap.remove(top);
                    vtable[i] = None;
                    let l_first = bm.e[e_new].l;
                    if l_first != NIL {
                        let mut l_iter = l_first;
                        loop {
                            let f = bm.l[l_iter].f;
                            bm.face_normal_update(f);
                            l_iter = bm.l[l_iter].radial_next;
                            if l_iter == l_first {
                                break;
                            }
                        }
                    }
                    for vi in [bm.e[e_new].v1, bm.e[e_new].v2] {
                        upd(bm, &mut vheap, &vtable, vi, false);
                    }
                    if l_first != NIL {
                        let mut l_iter = l_first;
                        loop {
                            let l_cycle_first = bm.l[l_iter].prev;
                            let mut lc = bm.l[bm.l[l_iter].next].next;
                            loop {
                                upd(bm, &mut vheap, &vtable, bm.l[lc].v, true);
                                lc = bm.l[lc].next;
                                if lc == l_cycle_first {
                                    break;
                                }
                            }
                            l_iter = bm.l[l_iter].radial_next;
                            if l_iter == l_first {
                                break;
                            }
                        }
                    }
                }
            }
            if e_new == NIL {
                vheap.value_update(top, COST_INVALID);
            }
        }
    }
    faces_with_flag(bm, FACE_NEW)
}

/// `bmesh.ops.dissolve_limit(bm, angle_limit, use_dissolve_boundaries, verts, edges, delimit)`.
pub fn dissolve_limit(bm: &mut BMesh, angle_limit: f32, use_dissolve_boundaries: bool, delimit: i32, verts: &[u32], edges: &[u32]) -> Vec<u32> {
    // bmo_dissolve_limit_exec: min_ff(M_PI_2, angle_limit).
    let angle_max = std::f32::consts::FRAC_PI_2;
    let angle_limit = if angle_max < angle_limit { angle_max } else { angle_limit };
    exec(bm, NORMALS_CALC, |bm| dissolve_limit_exec(bm, angle_limit, use_dissolve_boundaries, delimit, verts, edges))
}

/// `BM_mesh_decimate_dissolve` (the Decimate modifier, mode DISSOLVE): all vertices and edges in
/// iteration order, no angle clamp, no normal update (lane MS-A).
pub fn decimate_dissolve(bm: &mut BMesh, angle_limit: f32, use_dissolve_boundaries: bool, delimit: i32) {
    let (verts, edges) = (bm.verts(), bm.edges());
    exec(bm, 0, |bm| dissolve_limit_exec(bm, angle_limit, use_dissolve_boundaries, delimit, &verts, &edges));
}

fn op_dissolve_limit(bm: &mut BMesh, args: &Value) -> Result<Value, String> {
    let verts = arg_verts(bm, args, "verts");
    let edges = arg_edges(bm, args, "edges");
    let r = dissolve_limit(bm, arg_f32(args, "angle_limit", 0.0), arg_bool(args, "use_dissolve_boundaries", false), arg_delimit(args), &verts, &edges);
    Ok(json!({ "region": out_elems("f", &r) }))
}

// ---------------------------------------------------------------------- split_edges

/// `BM_mesh_edgesplit(bm, use_verts, tag_only = true, copy_select = false)`.
pub fn mesh_edgesplit(bm: &mut BMesh, use_verts: bool) {
    if use_verts {
        for e in bm.edges() {
            if bm.e[e].hflag & TAG != 0 {
                let (v1, v2) = (bm.e[e].v1, bm.e[e].v2);
                if bm.v[v1].hflag & TAG == 0 && bm.v[v2].hflag & TAG == 0 {
                    bm.v[v1].hflag |= TAG;
                    bm.v[v2].hflag |= TAG;
                }
            }
        }
    } else {
        for e in bm.edges() {
            if bm.e[e].hflag & TAG != 0 {
                let (v1, v2) = (bm.e[e].v1, bm.e[e].v2);
                bm.v[v1].hflag |= TAG;
                bm.v[v2].hflag |= TAG;
            }
        }
    }
    let mut it = bm.iter_e();
    while let Some(e) = bm.step_e(&mut it) {
        if bm.e[e].hflag & TAG != 0 {
            for i in 0..2 {
                let v = if i == 0 { bm.e[e].v1 } else { bm.e[e].v2 };
                if bm.v[v].hflag & TAG != 0 {
                    bm.v[v].hflag &= !TAG;
                    bm.vert_separate_hflag(v, TAG);
                }
            }
        }
    }
}

/// `bmo_split_edges_exec`: the result is `edges.out` (the edges with `TAG`).
fn split_edges_exec(bm: &mut BMesh, edges: &[u32], verts: &[u32], use_verts: bool) -> Vec<u32> {
    for e in bm.edges() {
        bm.e[e].hflag &= !TAG;
    }
    for &e in edges {
        bm.e[e].hflag |= TAG;
    }
    if use_verts {
        for &v in verts {
            bm.v[v].hflag |= TAG;
        }
    }
    mesh_edgesplit(bm, use_verts);
    bm.edges().into_iter().filter(|&e| bm.e[e].hflag & TAG != 0).collect()
}

/// `bmesh.ops.split_edges(bm, edges, verts, use_verts)`.
pub fn split_edges(bm: &mut BMesh, edges: &[u32], verts: &[u32], use_verts: bool) -> Vec<u32> {
    exec(bm, NORMALS_CALC, |bm| split_edges_exec(bm, edges, verts, use_verts))
}

fn op_split_edges(bm: &mut BMesh, args: &Value) -> Result<Value, String> {
    let edges = arg_edges(bm, args, "edges");
    let verts = arg_verts(bm, args, "verts");
    let r = split_edges(bm, &edges, &verts, arg_bool(args, "use_verts", false));
    Ok(json!({ "edges": out_elems("e", &r) }))
}

/// `bmesh.utils.edge_split(edge, vert, fac)`: `BM_edge_split` with `fac` clamped to [0, 1].
/// The result is `(e_new, v_new)`.
pub fn utils_edge_split(bm: &mut BMesh, e: u32, v: u32, fac: f32) -> Result<(u32, u32), String> {
    if bm.e[e].v1 != v && bm.e[e].v2 != v {
        return Err("edge_split(edge, vert): the vertex is not found in the edge".into());
    }
    let (v_new, e_new) = bm.edge_split(e, v, fac.clamp(0.0, 1.0));
    Ok((e_new, v_new))
}
