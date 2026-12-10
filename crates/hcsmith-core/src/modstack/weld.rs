//! WELD modifier: port of Blender 5.2 `MOD_weld.cc` and `geometry/intern/mesh_merge_verts.cc`
//! (`mesh_merge_by_distance_all`, `mesh_merge_by_distance_connected`, `create_merged_mesh` and
//! the weld context). Pointers of the C++ code are indices here.
//! GPL-2.0-or-later (Blender Foundation); see THIRD_PARTY.md.

use super::msc_common::*;
use crate::kdtree::KdTree;
use crate::topomesh::TopoMesh;
use crate::{Error, Result};
use serde_json::Value;

const OUT_OF_CONTEXT: i32 = -1;
const ELEM_COLLAPSED: i32 = -2;

#[derive(Clone, Copy, Debug)]
struct WeldEdge {
    edge_orig: i32,
    vert_a: i32,
    vert_b: i32,
}

/// `WeldLoop`: `flag` is the same int as `edge` (C++ union).
#[derive(Clone, Copy, Debug)]
struct WeldLoop {
    edge: i32,
    vert: i32,
    loop_orig: i32,
    loop_next: i32,
}

/// `WeldPoly`: `flag` is the same int as `poly_dst` (C++ union).
#[derive(Clone, Copy, Debug)]
struct WeldPoly {
    poly_dst: i32,
    poly_orig: i32,
    loop_start: i32,
    loop_end: i32,
    loop_ctx_start: i32,
    loop_ctx_len: i32,
}

#[derive(Default)]
struct WeldMesh {
    double_verts: Vec<i32>,
    double_edges: Vec<i32>,
    edge_dest_map: Vec<i32>,
    wloop: Vec<WeldLoop>,
    wpoly: Vec<WeldPoly>,
    wpoly_new_len: i32,
    loop_map: Vec<i32>,
    face_map: Vec<i32>,
    vert_kill_len: i32,
    edge_kill_len: i32,
    loop_kill_len: i32,
    face_kill_len: i32,
    max_face_len: i32,
}

struct LoopIter {
    loop_iter: i32,
    loop_end: i32,
    loop_ctx_start: i32,
    loop_ctx_len: i32,
    use_group: bool,
    group: Vec<i32>,
    v: i32,
    e: i32,
}

fn iter_next(it: &mut LoopIter, wloop: &[WeldLoop], cv: &[u32], ce: &[u32], loop_map: &[i32]) -> bool {
    if it.loop_iter > it.loop_end {
        return false;
    }
    let l = it.loop_iter;
    let mut l_next = l + 1;
    let loop_ctx = loop_map[l as usize];
    if loop_ctx != OUT_OF_CONTEXT {
        let wl = wloop[loop_ctx as usize];
        it.v = wl.vert;
        it.e = wl.edge;
        if wl.loop_next > l {
            l_next = wl.loop_next;
        }
        if it.use_group {
            it.group.clear();
            for k in 0..it.loop_ctx_len {
                let w = &wloop[(it.loop_ctx_start + k) as usize];
                if w.vert == it.v {
                    it.group.push(w.loop_orig);
                }
            }
        }
    } else {
        it.v = cv[l as usize] as i32;
        it.e = ce[l as usize] as i32;
        if it.use_group {
            it.group.clear();
            it.group.push(l);
        }
    }
    it.loop_iter = l_next;
    true
}

fn iter_begin(wp: &WeldPoly, wloop: &[WeldLoop], cv: &[u32], ce: &[u32], loop_map: &[i32], use_group: bool) -> Option<LoopIter> {
    if wp.poly_dst == ELEM_COLLAPSED {
        return None;
    }
    let mut it = LoopIter { loop_iter: wp.loop_start, loop_end: wp.loop_end, loop_ctx_start: wp.loop_ctx_start, loop_ctx_len: wp.loop_ctx_len, use_group, group: Vec::new(), v: 0, e: 0 };
    if iter_next(&mut it, wloop, cv, ce, loop_map) {
        Some(it)
    } else {
        None
    }
}

/// `weld_vert_ctx_alloc_and_setup`.
fn weld_vert_ctx_alloc_and_setup(vert_dest_map: &mut [i32]) -> Vec<i32> {
    let mut wvert = Vec::new();
    for i in 0..vert_dest_map.len() {
        if vert_dest_map[i] != OUT_OF_CONTEXT {
            let vert_dest = vert_dest_map[i];
            wvert.push(i as i32);
            if vert_dest_map[vert_dest as usize] != vert_dest {
                vert_dest_map[vert_dest as usize] = vert_dest;
                wvert.push(vert_dest);
            }
        }
    }
    wvert
}

/// `weld_edge_ctx_alloc_and_find_collapsed`.
fn weld_edge_ctx_alloc_and_find_collapsed(edges: &[[u32; 2]], vert_dest_map: &[i32], edge_dest_map: &mut [i32]) -> (Vec<WeldEdge>, i32) {
    let mut collapsed = 0;
    let mut wedge = Vec::with_capacity(edges.len());
    for (i, e) in edges.iter().enumerate() {
        let (v1, v2) = (e[0] as i32, e[1] as i32);
        let (d1, d2) = (vert_dest_map[v1 as usize], vert_dest_map[v2 as usize]);
        if d1 == OUT_OF_CONTEXT && d2 == OUT_OF_CONTEXT {
            edge_dest_map[i] = OUT_OF_CONTEXT;
            continue;
        }
        let vert_a = if d1 == OUT_OF_CONTEXT { v1 } else { d1 };
        let vert_b = if d2 == OUT_OF_CONTEXT { v2 } else { d2 };
        if vert_a == vert_b {
            edge_dest_map[i] = ELEM_COLLAPSED;
            collapsed += 1;
        } else {
            wedge.push(WeldEdge { edge_orig: i as i32, vert_a, vert_b });
            edge_dest_map[i] = i as i32;
        }
    }
    (wedge, collapsed)
}

/// `weld_edge_find_doubles`: the number of duplicate edges to kill.
fn weld_edge_find_doubles(weld_edges: &[WeldEdge], mvert_num: usize, edge_dest_map: &mut [i32]) -> i32 {
    let mut kill = 0;
    if weld_edges.is_empty() {
        return 0;
    }
    let mut v_links = vec![0i32; mvert_num + 1];
    for we in weld_edges {
        v_links[we.vert_a as usize] += 1;
        v_links[we.vert_b as usize] += 1;
    }
    let mut link_len = 0;
    for i in 0..mvert_num {
        link_len += v_links[i];
        v_links[i] = link_len;
    }
    v_links[mvert_num] = link_len;
    let mut link_edge_buffer = vec![0i32; link_len as usize];
    for i in (0..weld_edges.len()).rev() {
        let we = weld_edges[i];
        v_links[we.vert_a as usize] -= 1;
        link_edge_buffer[v_links[we.vert_a as usize] as usize] = i as i32;
        v_links[we.vert_b as usize] -= 1;
        link_edge_buffer[v_links[we.vert_b as usize] as usize] = i as i32;
    }
    for i in 0..weld_edges.len() {
        let we = weld_edges[i];
        if edge_dest_map[we.edge_orig as usize] != we.edge_orig {
            continue;
        }
        let (a, b) = (we.vert_a as usize, we.vert_b as usize);
        let link_a = v_links[a] as usize;
        let link_b = v_links[b] as usize;
        let mut len_a = v_links[a + 1] as usize - link_a;
        let mut len_b = v_links[b + 1] as usize - link_b;
        let edge_orig = we.edge_orig;
        if len_a <= 1 || len_b <= 1 {
            edge_dest_map[edge_orig as usize] = OUT_OF_CONTEXT;
            continue;
        }
        let mut pa = link_a;
        let mut pb = link_b;
        let prev = kill;
        while len_a > 0 {
            len_a -= 1;
            let e_ctx_a = link_edge_buffer[pa];
            pa += 1;
            if e_ctx_a == i as i32 {
                continue;
            }
            while len_b > 0 && link_edge_buffer[pb] < e_ctx_a {
                pb += 1;
                len_b -= 1;
            }
            if len_b == 0 {
                break;
            }
            let e_ctx_b = link_edge_buffer[pb];
            if e_ctx_a == e_ctx_b {
                let we_b = weld_edges[e_ctx_b as usize];
                edge_dest_map[we_b.edge_orig as usize] = edge_orig;
                kill += 1;
            }
        }
        if prev == kill {
            edge_dest_map[edge_orig as usize] = OUT_OF_CONTEXT;
        }
    }
    kill
}

/// `weld_poly_loop_ctx_alloc`.
fn weld_poly_loop_ctx_alloc(m: &TopoMesh, vert_dest_map: &[i32], wm: &mut WeldMesh) {
    let cv = &m.corner_verts;
    let ce = &m.corner_edges;
    let mut loop_map = vec![0i32; cv.len()];
    let mut face_map = vec![0i32; m.faces_len()];
    let mut wloop_len = 0i32;
    let mut wpoly_len = 0i32;
    let mut max_ctx_poly_len = 4;
    let mut wloop: Vec<WeldLoop> = Vec::with_capacity(cv.len());
    let mut wpoly: Vec<WeldPoly> = Vec::with_capacity(m.faces_len());
    for i in 0..m.faces_len() {
        let face = m.face(i);
        let loopstart = face.start as i32;
        let totloop = face.len() as i32;
        let loop_end = loopstart + totloop - 1;
        let v_first = cv[loopstart as usize] as i32;
        let v_dest_first = vert_dest_map[v_first as usize];
        let is_vert_first_ctx = v_dest_first != OUT_OF_CONTEXT;
        let mut v_next = v_first;
        let mut v_dest_next = v_dest_first;
        let mut is_vert_next_ctx = is_vert_first_ctx;
        let prev_wloop_len = wloop_len;
        for loop_orig in face.clone() {
            let loop_orig = loop_orig as i32;
            let v = v_next;
            let v_dest = v_dest_next;
            let is_vert_ctx = is_vert_next_ctx;
            let loop_next;
            if loop_orig != loop_end {
                loop_next = loop_orig + 1;
                v_next = cv[loop_next as usize] as i32;
                v_dest_next = vert_dest_map[v_next as usize];
                is_vert_next_ctx = v_dest_next != OUT_OF_CONTEXT;
            } else {
                loop_next = loopstart;
                v_next = v_first;
                v_dest_next = v_dest_first;
                is_vert_next_ctx = is_vert_first_ctx;
            }
            if is_vert_ctx || is_vert_next_ctx {
                let e = ce[loop_orig as usize] as i32;
                let e_dest = wm.edge_dest_map[e as usize];
                let is_edge_ctx = e_dest != OUT_OF_CONTEXT;
                wloop.push(WeldLoop { vert: if is_vert_ctx { v_dest } else { v }, edge: if is_edge_ctx { e_dest } else { e }, loop_orig, loop_next });
                loop_map[loop_orig as usize] = wloop_len;
                wloop_len += 1;
            } else {
                loop_map[loop_orig as usize] = OUT_OF_CONTEXT;
            }
        }
        if wloop_len != prev_wloop_len {
            let loop_ctx_len = wloop_len - prev_wloop_len;
            wpoly.push(WeldPoly { poly_dst: OUT_OF_CONTEXT, poly_orig: i as i32, loop_start: loopstart, loop_end, loop_ctx_start: prev_wloop_len, loop_ctx_len });
            face_map[i] = wpoly_len;
            wpoly_len += 1;
            if totloop > 5 && loop_ctx_len > 1 {
                max_ctx_poly_len = max_ctx_poly_len.max(totloop);
            }
        } else {
            face_map[i] = OUT_OF_CONTEXT;
        }
    }
    wm.wloop = wloop;
    wm.wpoly = wpoly;
    wm.wpoly_new_len = 0;
    wm.loop_map = loop_map;
    wm.face_map = face_map;
    wm.max_face_len = max_ctx_poly_len;
}

/// `weld_poly_split_recursive` on `wm.wpoly[wp_i]`.
fn weld_poly_split_recursive(mut poly_loop_len: i32, vert_dest_map: &[i32], wp_i: usize, wm: &mut WeldMesh, poly_kill: &mut i32, loop_kill_out: &mut i32) {
    if poly_loop_len < 3 {
        return;
    }
    let mut loop_kill = 0;
    let mut loop_end = wm.wpoly[wp_i].loop_end;
    let ctx_end = wm.loop_map[loop_end as usize];
    let mut wla_prev: Option<usize> = if ctx_end != OUT_OF_CONTEXT { Some(ctx_end as usize) } else { None };
    let mut la = wm.wpoly[wp_i].loop_start;
    loop {
        // do { ... } while (la != loop_end);
        let loop_ctx_a = wm.loop_map[la as usize];
        if loop_ctx_a == OUT_OF_CONTEXT {
            la += 1;
            wla_prev = None;
            if la != loop_end {
                continue;
            }
            break;
        }
        let mut wla = loop_ctx_a as usize;
        let vert_a = wm.wloop[wla].vert;
        if vert_dest_map[vert_a as usize] == OUT_OF_CONTEXT {
            la = wm.wloop[wla].loop_next;
            wla_prev = Some(wla);
            if la != loop_end {
                continue;
            }
            break;
        }
        let mut dist_a = 1;
        let mut lb_prev = la;
        let mut wlb_prev: Option<usize> = Some(wla);
        let mut lb = wm.wloop[wla].loop_next;
        loop {
            // do { ... } while (lb_prev != loop_end);
            let loop_ctx_b = wm.loop_map[lb as usize];
            if loop_ctx_b == OUT_OF_CONTEXT {
                dist_a += 1;
                lb_prev = lb;
                wlb_prev = None;
                lb += 1;
                if lb_prev != loop_end {
                    continue;
                }
                break;
            }
            let wlb = loop_ctx_b as usize;
            let vert_b = wm.wloop[wlb].vert;
            if vert_a != vert_b {
                dist_a += 1;
                lb_prev = lb;
                wlb_prev = Some(wlb);
                lb = wm.wloop[wlb].loop_next;
                if lb_prev != loop_end {
                    continue;
                }
                break;
            }
            let dist_b = poly_loop_len - dist_a;
            if dist_a == 1 || dist_b == 1 {
                // Nothing: a collapsed loop.
            } else if dist_a == 2 && dist_b == 2 {
                loop_kill += 4;
                wm.wpoly[wp_i].poly_dst = ELEM_COLLAPSED;
                *poly_kill += 1;
                *loop_kill_out += loop_kill;
                return;
            } else {
                let wa = wla_prev.expect("weld: no previous loop (wla_prev)");
                let wb = wlb_prev.expect("weld: no previous loop (wlb_prev)");
                wm.wloop[wa].loop_next = lb;
                wm.wloop[wb].loop_next = la;
                if wm.wpoly[wp_i].loop_start == la {
                    wm.wpoly[wp_i].loop_start = lb;
                }
                if dist_a == 2 {
                    wm.wloop[wla].edge = ELEM_COLLAPSED;
                    wm.wloop[wb].edge = ELEM_COLLAPSED;
                    loop_kill += 2;
                } else if dist_b == 2 {
                    wm.wloop[wlb].edge = ELEM_COLLAPSED;
                    wm.wloop[wa].edge = ELEM_COLLAPSED;
                    loop_kill += 2;
                    wm.wpoly[wp_i].loop_start = la;
                    loop_end = lb_prev;
                    wm.wpoly[wp_i].loop_end = lb_prev;
                    poly_loop_len = dist_a;
                    break;
                } else {
                    let p = wm.wpoly[wp_i];
                    wm.wpoly.push(WeldPoly { poly_dst: OUT_OF_CONTEXT, poly_orig: p.poly_orig, loop_start: la, loop_end: lb_prev, loop_ctx_start: p.loop_ctx_start, loop_ctx_len: p.loop_ctx_len });
                    wm.wpoly_new_len += 1;
                    let new_i = wm.wpoly.len() - 1;
                    weld_poly_split_recursive(dist_a, vert_dest_map, new_i, wm, poly_kill, loop_kill_out);
                }
                la = lb;
                wla = wlb;
                poly_loop_len = dist_b;
                dist_a = 1;
            }
            wlb_prev = Some(wlb);
            lb_prev = lb;
            lb = wm.wloop[wlb].loop_next;
            if lb_prev == loop_end {
                break;
            }
        }
        wla_prev = Some(wla);
        if la == loop_end {
            break;
        }
        la = wm.wloop[wla].loop_next;
        if la == loop_end {
            break;
        }
    }
    *loop_kill_out += loop_kill;
}

/// `weld_poly_loop_ctx_setup_collapsed_and_split`.
fn weld_poly_loop_ctx_setup_collapsed_and_split(remain_edge_ctx_len: i32, vert_dest_map: &[i32], wm: &mut WeldMesh) {
    if remain_edge_ctx_len == 0 {
        wm.face_kill_len = wm.wpoly.len() as i32;
        wm.loop_kill_len = wm.wloop.len() as i32;
        for wp in wm.wpoly.iter_mut() {
            wp.poly_dst = ELEM_COLLAPSED;
        }
        return;
    }
    let mut face_kill_len = 0;
    let mut loop_kill_len = 0;
    let n_orig = wm.wpoly.len();
    for i in 0..n_orig {
        let mut poly_loop_len = (wm.wpoly[i].loop_end - wm.wpoly[i].loop_start) + 1;
        let mut wl_prev: Option<usize> = None;
        let mut chang_loop_start = false;
        let mut l = wm.wpoly[i].loop_start;
        loop {
            // do { ... } while (l++ != wp.loop_end);
            let loop_ctx = wm.loop_map[l as usize];
            if loop_ctx == OUT_OF_CONTEXT {
                wl_prev = None;
            } else {
                let wl = loop_ctx as usize;
                let edge_dest = wm.wloop[wl].edge;
                if edge_dest == ELEM_COLLAPSED {
                    wm.wloop[wl].edge = ELEM_COLLAPSED;
                    if poly_loop_len == 3 {
                        wm.wpoly[i].poly_dst = ELEM_COLLAPSED;
                        face_kill_len += 1;
                        loop_kill_len += 3;
                        poly_loop_len = 0;
                        break;
                    }
                    if l == wm.wpoly[i].loop_start {
                        chang_loop_start = true;
                    }
                    loop_kill_len += 1;
                    poly_loop_len -= 1;
                } else {
                    if chang_loop_start {
                        wm.wpoly[i].loop_start = l;
                        chang_loop_start = false;
                    }
                    if let Some(p) = wl_prev {
                        wm.wloop[p].loop_next = l;
                    }
                    wl_prev = Some(wl);
                }
            }
            let old = l;
            l += 1;
            if old == wm.wpoly[i].loop_end {
                break;
            }
        }
        if poly_loop_len != 0 {
            if let Some(p) = wl_prev {
                wm.wloop[p].loop_next = wm.wpoly[i].loop_start;
                wm.wpoly[i].loop_end = wm.wloop[p].loop_orig;
            }
            weld_poly_split_recursive(poly_loop_len, vert_dest_map, i, wm, &mut face_kill_len, &mut loop_kill_len);
        }
    }
    wm.face_kill_len = face_kill_len;
    wm.loop_kill_len = loop_kill_len;
}

/// `poly_find_doubles`: the double faces (groups in `doubles_offsets` / `doubles_buffer`).
fn poly_find_doubles(offs: &[i32], poly_num: usize, corners: &[i32], corner_index_max: usize, doubles_offsets: &mut Vec<i32>, doubles_buffer: &mut Vec<i32>) -> i32 {
    let intersect = |a: &[i32], b: &[i32], is_double: &[bool], out: &mut Vec<i32>| {
        out.clear();
        let (mut ia, mut ib) = (0, 0);
        while ia < a.len() && ib < b.len() {
            let (va, vb) = (a[ia], b[ib]);
            if va < vb {
                ia += 1;
            } else if vb < va {
                ib += 1;
            } else {
                if !is_double[va as usize] {
                    out.push(va);
                }
                ia += 1;
                ib += 1;
            }
        }
    };
    let face = |f: usize| offs[f] as usize..offs[f + 1] as usize;
    let mut linked_off = vec![0i32; corner_index_max + 1];
    for &e in corners {
        linked_off[e as usize] += 1;
    }
    let mut total = 0;
    for i in 0..corner_index_max {
        total += linked_off[i];
        linked_off[i] = total;
    }
    linked_off[corner_index_max] = total;
    if total == 0 {
        return 0;
    }
    let mut linked = vec![0i32; total as usize];
    for f in (0..poly_num).rev() {
        let r = face(f);
        if r.is_empty() {
            continue;
        }
        for c in r.rev() {
            let e = corners[c] as usize;
            linked_off[e] -= 1;
            linked[linked_off[e] as usize] = f as i32;
        }
    }
    let mut buf = vec![0i32; poly_num];
    let mut doff: Vec<i32> = vec![0];
    let mut is_double = vec![false; poly_num];
    let mut buf_num = 0usize;
    let mut doubles_num = 0usize;
    let mut isect: Vec<i32> = Vec::new();
    let mut tmp: Vec<i32> = Vec::new();
    for f in 0..poly_num {
        if is_double[f] {
            continue;
        }
        let r = face(f);
        if r.is_empty() {
            continue;
        }
        buf[buf_num] = f as i32;
        let corner_first = r.start;
        let elem = corners[corner_first] as usize;
        let lo = linked_off[elem] as usize;
        let faces_a_num = linked_off[elem + 1] as usize - lo;
        if faces_a_num == 1 {
            continue;
        }
        // Skip the faces with a lower index (already examined).
        let fa_all = &linked[lo..lo + faces_a_num];
        let k = fa_all.iter().position(|&x| x == f as i32).unwrap();
        let mut faces_a: Vec<i32> = fa_all[k + 1..].to_vec();
        for c in corner_first + 1..r.end {
            let e = corners[c] as usize;
            let lo = linked_off[e] as usize;
            let nb = linked_off[e + 1] as usize - lo;
            let fb_all = &linked[lo..lo + nb];
            let k = fb_all.iter().position(|&x| x == f as i32).unwrap();
            let faces_b = &fb_all[k + 1..];
            intersect(&faces_a, faces_b, &is_double, &mut tmp);
            doubles_num = tmp.len();
            if doubles_num == 0 {
                break;
            }
            isect.clear();
            isect.extend_from_slice(&tmp);
            faces_a = isect.clone();
        }
        if doubles_num != 0 {
            for (k, &d) in isect.iter().enumerate() {
                is_double[d as usize] = true;
                buf[buf_num + 1 + k] = d;
            }
            buf_num += doubles_num;
            buf_num += 1;
            doff.push(buf_num as i32);
            if buf_num + 1 == poly_num {
                break;
            }
        }
    }
    let groups = doff.len() as i32 - 1;
    *doubles_buffer = buf;
    *doubles_offsets = doff;
    buf_num as i32 - groups
}

/// `weld_poly_find_doubles`.
fn weld_poly_find_doubles(m: &TopoMesh, wm: &mut WeldMesh) {
    if wm.face_kill_len == wm.wpoly.len() as i32 {
        return;
    }
    let face_len = wm.wpoly.len();
    let mut offs = vec![0i32; face_len + 1];
    let mut new_ce: Vec<i32> = Vec::new();
    for (fi, wp) in wm.wpoly.iter().enumerate() {
        offs[fi] = new_ce.len() as i32;
        let Some(mut it) = iter_begin(wp, &wm.wloop, &m.corner_verts, &m.corner_edges, &wm.loop_map, false) else {
            continue;
        };
        if wp.poly_dst != OUT_OF_CONTEXT {
            continue;
        }
        loop {
            new_ce.push(it.e);
            if !iter_next(&mut it, &wm.wloop, &m.corner_verts, &m.corner_edges, &wm.loop_map) {
                break;
            }
        }
    }
    offs[face_len] = new_ce.len() as i32;
    let mut doff = Vec::new();
    let mut dbuf = Vec::new();
    let doubles_num = poly_find_doubles(&offs, face_len, &new_ce, m.edges.len(), &mut doff, &mut dbuf);
    if doubles_num != 0 {
        let mut loop_kill_num = 0;
        for i in 0..doff.len() - 1 {
            let poly_dst = wm.wpoly[dbuf[doff[i] as usize] as usize].poly_orig;
            for o in doff[i] + 1..doff[i + 1] {
                let wpi = dbuf[o as usize] as usize;
                wm.wpoly[wpi].poly_dst = poly_dst;
                loop_kill_num += offs[wpi + 1] - offs[wpi];
            }
        }
        wm.face_kill_len += doubles_num;
        wm.loop_kill_len += loop_kill_num;
    }
}

/// `weld_mesh_context_create`.
fn weld_mesh_context_create(m: &TopoMesh, vert_dest_map: &mut [i32], vert_kill_len: i32) -> WeldMesh {
    let mut wm = WeldMesh::default();
    let wvert = weld_vert_ctx_alloc_and_setup(vert_dest_map);
    wm.vert_kill_len = vert_kill_len;
    wm.edge_dest_map = vec![0; m.edges.len()];
    let (wedge, edge_collapsed_len) = weld_edge_ctx_alloc_and_find_collapsed(&m.edges, vert_dest_map, &mut wm.edge_dest_map);
    let edge_double_kill_len = weld_edge_find_doubles(&wedge, m.verts_len(), &mut wm.edge_dest_map);
    wm.edge_kill_len = edge_collapsed_len + edge_double_kill_len;
    weld_poly_loop_ctx_alloc(m, vert_dest_map, &mut wm);
    weld_poly_loop_ctx_setup_collapsed_and_split(wedge.len() as i32 - edge_double_kill_len, vert_dest_map, &mut wm);
    weld_poly_find_doubles(m, &mut wm);
    wm.double_verts = wvert;
    for we in &wedge {
        if wm.edge_dest_map[we.edge_orig as usize] >= 0 {
            wm.double_edges.push(we.edge_orig);
        }
    }
    wm
}

/// `merge_customdata_all` with `do_mix_data`: the source groups of each new element and the
/// final map (old index -> new index).
fn merge_customdata_all(dest_map: &[i32], double_elems: &[i32], dest_size: usize) -> (Vec<Vec<usize>>, Vec<i32>) {
    let n = dest_map.len();
    // merge_groups_create.
    let mut goffs = vec![0i32; n + 1];
    for &e in double_elems {
        goffs[dest_map[e as usize] as usize] += 1;
    }
    let mut o = 0;
    for i in 0..n {
        o += goffs[i];
        goffs[i] = o;
    }
    goffs[n] = o;
    let mut gbuf = vec![0i32; o as usize];
    for &e in double_elems.iter().rev() {
        let d = dest_map[e as usize] as usize;
        goffs[d] -= 1;
        gbuf[goffs[d] as usize] = e;
    }
    let mut groups: Vec<Vec<usize>> = Vec::with_capacity(dest_size);
    let mut final_map = vec![0i32; n];
    let mut finalize = false;
    let mut dest_index = 0i32;
    let mut i = 0usize;
    while i < n {
        while i < n && dest_map[i] == OUT_OF_CONTEXT {
            final_map[i] = dest_index;
            groups.push(vec![i]);
            dest_index += 1;
            i += 1;
        }
        if i == n {
            break;
        }
        if dest_map[i] == i as i32 {
            groups.push(gbuf[goffs[i] as usize..goffs[i + 1] as usize].iter().map(|&x| x as usize).collect());
            final_map[i] = dest_index;
            dest_index += 1;
        } else if dest_map[i] == ELEM_COLLAPSED {
            final_map[i] = 0;
        } else {
            let d = dest_map[i];
            if (d as usize) < i {
                final_map[i] = final_map[d as usize];
            } else {
                final_map[i] = -d;
                finalize = true;
            }
        }
        i += 1;
    }
    if finalize {
        for i in 0..n {
            if final_map[i] < 0 {
                final_map[i] = final_map[(-final_map[i]) as usize];
            }
        }
    }
    debug_assert_eq!(dest_index as usize, dest_size);
    (groups, final_map)
}

/// `create_merged_mesh` (`do_mix_data` = true).
fn create_merged_mesh(m: &TopoMesh, vert_dest_map: &mut [i32], removed: i32) -> TopoMesh {
    let wm = weld_mesh_context_create(m, vert_dest_map, removed);
    let nv = m.verts_len() as i32 - wm.vert_kill_len;
    let ne = m.edges.len() as i32 - wm.edge_kill_len;
    let nl = m.corners_len() as i32 - wm.loop_kill_len;
    let nf = m.faces_len() as i32 - wm.face_kill_len + wm.wpoly_new_len;
    let mut r = m.clone();

    // Vertices.
    let (vgroups, vert_final_map) = merge_customdata_all(vert_dest_map, &wm.double_verts, nv as usize);
    mix_points(m, &mut r, &vgroups);

    // Edges.
    let (egroups, edge_final_map) = merge_customdata_all(&wm.edge_dest_map, &wm.double_edges, ne as usize);
    mix_edges(m, &mut r, &egroups);
    r.edges = egroups
        .iter()
        .map(|g| {
            let e = m.edges[g[0]];
            [vert_final_map[e[0] as usize] as u32, vert_final_map[e[1] as usize] as u32]
        })
        .collect();

    // Faces and corners.
    let cv = &m.corner_verts;
    let ce = &m.corner_edges;
    let mut cgroups: Vec<Vec<usize>> = Vec::with_capacity(nl as usize);
    let mut dst_cv: Vec<u32> = Vec::with_capacity(nl as usize);
    let mut dst_ce: Vec<u32> = Vec::with_capacity(nl as usize);
    let mut offs: Vec<u32> = Vec::with_capacity(nf as usize + 1);
    let mut fsrc: Vec<Option<usize>> = Vec::with_capacity(nf as usize);
    let emit = |it: &mut LoopIter, cgroups: &mut Vec<Vec<usize>>, dst_cv: &mut Vec<u32>, dst_ce: &mut Vec<u32>| loop {
        cgroups.push(it.group.iter().map(|&x| x as usize).collect());
        dst_cv.push(vert_final_map[it.v as usize] as u32);
        dst_ce.push(edge_final_map[it.e as usize] as u32);
        if !iter_next(it, &wm.wloop, cv, ce, &wm.loop_map) {
            break;
        }
    };
    for i in 0..m.faces_len() {
        let loop_start = dst_cv.len() as u32;
        let poly_ctx = wm.face_map[i];
        if poly_ctx == OUT_OF_CONTEXT {
            for c in m.face(i) {
                cgroups.push(vec![c]);
                dst_cv.push(vert_final_map[cv[c] as usize] as u32);
                dst_ce.push(edge_final_map[ce[c] as usize] as u32);
            }
        } else {
            let wp = &wm.wpoly[poly_ctx as usize];
            let Some(mut it) = iter_begin(wp, &wm.wloop, cv, ce, &wm.loop_map, true) else {
                continue;
            };
            if wp.poly_dst != OUT_OF_CONTEXT {
                continue;
            }
            emit(&mut it, &mut cgroups, &mut dst_cv, &mut dst_ce);
        }
        fsrc.push(Some(i));
        offs.push(loop_start);
    }
    let first_new = wm.wpoly.len() - wm.wpoly_new_len as usize;
    for wp in &wm.wpoly[first_new..] {
        let loop_start = dst_cv.len() as u32;
        let Some(mut it) = iter_begin(wp, &wm.wloop, cv, ce, &wm.loop_map, true) else {
            continue;
        };
        if wp.poly_dst != OUT_OF_CONTEXT {
            continue;
        }
        emit(&mut it, &mut cgroups, &mut dst_cv, &mut dst_ce);
        fsrc.push(None);
        offs.push(loop_start);
    }
    debug_assert_eq!(offs.len() as i32, nf);
    debug_assert_eq!(dst_cv.len() as i32, nl);
    offs.push(dst_cv.len() as u32);
    gather_faces_opt(m, &mut r, &fsrc);
    mix_corners(m, &mut r, &cgroups);
    r.corner_verts = dst_cv;
    r.corner_edges = dst_ce;
    r.face_offsets = offs;
    r
}

/// `mesh_merge_by_distance_all`: None when no vertex merges.
pub fn merge_by_distance_all(m: &TopoMesh, selection: &[usize], merge_distance: f32) -> Option<TopoMesh> {
    let mut vert_dest_map = vec![OUT_OF_CONTEXT; m.verts_len()];
    let mut tree = KdTree::new(selection.len());
    for &i in selection {
        tree.insert(i as i32, m.positions[i]);
    }
    tree.balance();
    let vert_kill_len = tree.calc_duplicates_fast(merge_distance, true, &mut vert_dest_map) as i32;
    if vert_kill_len == 0 {
        return None;
    }
    Some(create_merged_mesh(m, &mut vert_dest_map, vert_kill_len))
}

/// `mesh_merge_by_distance_connected`: None when no vertex merges.
pub fn merge_by_distance_connected(m: &TopoMesh, selection: &[bool], merge_distance: f32, only_loose_edges: bool) -> Option<TopoMesh> {
    let nv = m.verts_len();
    let mut vert_kill_len = 0;
    let mut vert_dest_map: Vec<i32> = (0..nv as i32).collect();
    let mut clusters: Vec<([f32; 3], i32)> = m.positions.iter().map(|&p| (p, 0)).collect();
    let merge_dist_sq = merge_distance * merge_distance;
    let loose: Vec<bool> = if only_loose_edges {
        let mut used = vec![false; m.edges.len()];
        for &e in &m.corner_edges {
            used[e as usize] = true;
        }
        used.iter().map(|&u| !u).collect()
    } else {
        Vec::new()
    };
    for (i, e) in m.edges.iter().enumerate() {
        if only_loose_edges && !loose[i] {
            continue;
        }
        let mut v1 = e[0] as i32;
        let mut v2 = e[1] as i32;
        while v1 != vert_dest_map[v1 as usize] {
            v1 = vert_dest_map[v1 as usize];
        }
        while v2 != vert_dest_map[v2 as usize] {
            v2 = vert_dest_map[v2 as usize];
        }
        if v1 == v2 {
            continue;
        }
        if !selection.is_empty() && (!selection[v1 as usize] || !selection[v2 as usize]) {
            continue;
        }
        if v1 > v2 {
            std::mem::swap(&mut v1, &mut v2);
        }
        let c1 = clusters[v1 as usize];
        let c2 = clusters[v2 as usize];
        let edgedir = sub3(c2.0, c1.0);
        let dist_sq = dot3(edgedir, edgedir);
        if dist_sq <= merge_dist_sq {
            let influence = (c2.1 + 1) as f32 / (c1.1 + c2.1 + 2) as f32;
            clusters[v1 as usize].0 = madd3(c1.0, edgedir, influence);
            clusters[v1 as usize].1 += c2.1 + 1;
            vert_dest_map[v2 as usize] = v1;
            vert_kill_len += 1;
        }
    }
    if vert_kill_len == 0 {
        return None;
    }
    for i in 0..nv {
        if i as i32 == vert_dest_map[i] {
            vert_dest_map[i] = OUT_OF_CONTEXT;
        } else {
            let mut v = i as i32;
            while v != vert_dest_map[v as usize] && vert_dest_map[v as usize] != OUT_OF_CONTEXT {
                v = vert_dest_map[v as usize];
            }
            vert_dest_map[v as usize] = v;
            vert_dest_map[i] = v;
        }
    }
    Some(create_merged_mesh(m, &mut vert_dest_map, vert_kill_len))
}

/// `modify_mesh` of the Weld modifier (`calculate_weld`).
pub fn eval(m: &TopoMesh, args: &Value) -> Result<TopoMesh> {
    let name = str_arg(args, "vertex_group", "");
    let defgrp_index = defgroup_index(m, name);
    let vgroup: Option<&[Vec<(u32, f32)>]> = if defgrp_index != -1 && m.dverts.len() == m.verts_len() && !m.dverts.is_empty() { Some(&m.dverts) } else { None };
    let invert = bool_arg(args, "invert_vertex_group", false);
    let dist = f32_arg(args, "merge_threshold", 0.001);
    let out = match str_arg(args, "mode", "ALL") {
        "ALL" => {
            let sel: Vec<usize> = match vgroup {
                Some(vg) => (0..m.verts_len()).filter(|&i| (defvert_find_weight(&vg[i], defgrp_index) > 0.0) != invert).collect(),
                None => (0..m.verts_len()).collect(),
            };
            merge_by_distance_all(m, &sel, dist)
        }
        "CONNECTED" => {
            let only_loose = bool_arg(args, "loose_edges", false);
            let sel: Vec<bool> = match vgroup {
                Some(vg) => (0..m.verts_len()).map(|i| (defvert_find_weight(&vg[i], defgrp_index) > 0.0) != invert).collect(),
                None => vec![true; m.verts_len()],
            };
            merge_by_distance_connected(m, &sel, dist, only_loose)
        }
        x => return Err(Error::msg(format!("WELD modifier: mode '{x}' not in ('ALL', 'CONNECTED')"))),
    };
    Ok(out.unwrap_or_else(|| m.clone()))
}
