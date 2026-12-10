//! DECIMATE modifier, mode UNSUBDIV: a line by line port of Blender 5.2
//! `bmesh/tools/bmesh_decimate_unsubdivide.cc` (`BM_mesh_decimate_unsubdivide`), with the BMesh
//! functions that it needs and that the bm port does not have yet: `BM_vert_dissolve`,
//! `BM_disk_dissolve` (bmesh_mods.cc), `BM_face_exists_multi`, `BM_face_exists_multi_edge`,
//! `BM_face_exists_subset_from_face`, `BM_edge_share_face_check` (bmesh_query.cc),
//! `BM_face_split_check_double_face` and the face overlap helpers (bmesh_core.cc).
//!
//! SPDX-License-Identifier: GPL-2.0-or-later (ported from Blender, Copyright Blender Authors).

use crate::bm::mesh::*;

/// `VERT_DISSOLVE_MAX`.
const VERT_DISSOLVE_MAX: usize = 4;

const VERT_INDEX_DO_COLLAPSE: i32 = -1;
const VERT_INDEX_INIT: i32 = 0;
const VERT_INDEX_IGNORE: i32 = 1;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum VertDissolveMethod {
    InteriorFan,
    InteriorChain,
    BoundaryFan,
    WireChain,
}

// ------------------------------------------------------------------------------------------------
// BMesh queries
// ------------------------------------------------------------------------------------------------

/// `BM_edge_is_boundary`.
fn edge_is_boundary(bm: &BMesh, e: u32) -> bool {
    let l = bm.e[e].l;
    l != NIL && bm.l[l].radial_next == l
}
/// `BM_edge_is_manifold`.
fn edge_is_manifold(bm: &BMesh, e: u32) -> bool {
    let l = bm.e[e].l;
    l != NIL && bm.l[l].radial_next != l && bm.l[bm.l[l].radial_next].radial_next == l
}
/// `BM_edge_is_wire`.
fn edge_is_wire(bm: &BMesh, e: u32) -> bool {
    bm.e[e].l == NIL
}
/// `BM_edge_in_face`.
fn edge_in_face(bm: &BMesh, e: u32, f: u32) -> bool {
    let first = bm.e[e].l;
    if first != NIL {
        let mut l = first;
        loop {
            if bm.l[l].f == f {
                return true;
            }
            l = bm.l[l].radial_next;
            if l == first {
                break;
            }
        }
    }
    false
}
/// `BM_edge_share_face_check`.
fn edge_share_face_check(bm: &BMesh, e1: u32, e2: u32) -> bool {
    let first = bm.e[e1].l;
    if first != NIL && bm.e[e2].l != NIL {
        let mut l = first;
        loop {
            if edge_in_face(bm, e2, bm.l[l].f) {
                return true;
            }
            l = bm.l[l].radial_next;
            if l == first {
                break;
            }
        }
    }
    false
}
/// `BM_vert_face_count_at_most` (`bmesh_disk_facevert_count_at_most`).
fn vert_face_count_at_most(bm: &BMesh, v: u32, count_max: usize) -> usize {
    let mut count = 0;
    let first = bm.v[v].e;
    if first != NIL {
        let mut e = first;
        loop {
            let l0 = bm.e[e].l;
            if l0 != NIL {
                // bmesh_radial_facevert_count_at_most(e->l, v, count_max - count).
                let max = count_max - count;
                let mut c = 0;
                let mut l = l0;
                loop {
                    if bm.l[l].v == v {
                        c += 1;
                        if c == max {
                            break;
                        }
                    }
                    l = bm.l[l].radial_next;
                    if l == l0 {
                        break;
                    }
                }
                count += c;
                if count == count_max {
                    break;
                }
            }
            e = bm.disk_edge_next(e, v);
            if e == first {
                break;
            }
        }
    }
    count
}
/// `BM_face_pair_overlap_check_subset_same_winding`.
fn overlap_subset_same_winding(bm: &BMesh, l_a: u32, l_a_end: u32, l_b: u32) -> bool {
    let (mut a, mut b) = (l_a, l_b);
    loop {
        if bm.l[b].v != bm.l[a].v {
            return false;
        }
        if a == l_a_end {
            break;
        }
        a = bm.l[a].next;
        b = bm.l[b].next;
    }
    true
}
/// `BM_face_pair_overlap_check_subset_swap_winding`.
fn overlap_subset_swap_winding(bm: &BMesh, l_a: u32, l_a_end: u32, l_b: u32) -> bool {
    let (mut a, mut b) = (l_a, l_b);
    loop {
        if bm.l[b].v != bm.l[a].v {
            return false;
        }
        if a == l_a_end {
            break;
        }
        a = bm.l[a].next;
        b = bm.l[b].prev;
    }
    true
}
/// `BM_face_exists_subset_from_face`.
fn face_exists_subset_from_face(bm: &BMesh, l_a: u32, l_b: u32, f_len: u32) -> u32 {
    let e_exists = bm.edge_exists(bm.l[l_a].v, bm.l[l_b].v);
    if e_exists == NIL || bm.e[e_exists].l == NIL {
        return NIL;
    }
    let first = bm.e[e_exists].l;
    let mut lr = first;
    loop {
        if bm.f[bm.l[lr].f].len == f_len {
            let swap_winding = bm.l[lr].v == bm.l[l_a].v;
            let beg = if swap_winding { lr } else { bm.l[lr].next };
            let found = if swap_winding {
                overlap_subset_swap_winding(bm, bm.l[l_a].next, bm.l[l_b].prev, bm.l[beg].prev)
            } else {
                overlap_subset_same_winding(bm, bm.l[l_a].next, bm.l[l_b].prev, bm.l[beg].next)
            };
            if found {
                return bm.l[lr].f;
            }
        }
        lr = bm.l[lr].radial_next;
        if lr == first {
            break;
        }
    }
    NIL
}
/// `BM_face_split_check_double_face`.
fn face_split_check_double_face(bm: &BMesh, l_a: u32, l_b: u32, f_len: u32) -> bool {
    let side_b_len = (bm.f[bm.l[l_a].f].len - f_len) + 2;
    face_exists_subset_from_face(bm, l_a, l_b, f_len) != NIL || face_exists_subset_from_face(bm, l_b, l_a, side_b_len) != NIL
}
/// `BM_face_exists_multi`. Step 2 reuses the face iterator `fiter` of the edge loop in C, so the
/// edge loop of a vertex ends after the first edge that runs the inner face loop; the port keeps that.
fn face_exists_multi(bm: &mut BMesh, varr: &[u32], earr: &[u32]) -> bool {
    let len = varr.len();
    for i in 0..len {
        for l in bm.edge_loops(earr[i]) {
            let f = bm.l[l].f;
            bm.f[f].hflag &= !INTERNAL_TAG;
            for v in bm.face_verts(f) {
                bm.v[v].hflag &= !INTERNAL_TAG;
            }
        }
        for e in bm.vert_edges(varr[i]) {
            bm.e[e].hflag &= !INTERNAL_TAG;
        }
    }
    for i in 0..len {
        bm.v[varr[i]].hflag |= INTERNAL_TAG;
        bm.e[earr[i]].hflag |= INTERNAL_TAG;
    }
    let mut tot_tag = 0;
    for &e in earr.iter().take(len) {
        for l in bm.edge_loops(e) {
            let f = bm.l[l].f;
            if bm.f[f].hflag & INTERNAL_TAG == 0 {
                let ok = bm.face_verts(f).iter().all(|&v| bm.v[v].hflag & INTERNAL_TAG != 0);
                if ok {
                    bm.f[f].hflag |= INTERNAL_TAG;
                    tot_tag += 1;
                }
            }
        }
    }
    let mut ok;
    if tot_tag == 0 {
        ok = false;
    } else {
        ok = true;
        for &v in varr.iter().take(len) {
            for e in bm.vert_edges(v) {
                let (v1, v2) = (bm.e[e].v1, bm.e[e].v2);
                if bm.e[e].hflag & INTERNAL_TAG == 0 && bm.v[v1].hflag & INTERNAL_TAG != 0 && bm.v[v2].hflag & INTERNAL_TAG != 0 {
                    let tot_face_tag = bm.edge_loops(e).iter().filter(|&&l| bm.f[bm.l[l].f].hflag & INTERNAL_TAG != 0).count();
                    if tot_face_tag != 2 {
                        ok = false;
                    }
                    // The shared iterator is now at its end: the edge loop stops.
                    break;
                }
            }
            if !ok {
                break;
            }
        }
    }
    for i in 0..len {
        bm.v[varr[i]].hflag &= !INTERNAL_TAG;
        bm.e[earr[i]].hflag &= !INTERNAL_TAG;
    }
    ok
}
/// `BM_face_exists_multi_edge`.
fn face_exists_multi_edge(bm: &mut BMesh, earr: &[u32]) -> bool {
    let len = earr.len();
    for &e in earr {
        let (v1, v2) = (bm.e[e].v1, bm.e[e].v2);
        bm.v[v1].hflag |= INTERNAL_TAG;
        bm.v[v2].hflag |= INTERNAL_TAG;
    }
    let mut varr: Vec<u32> = Vec::with_capacity(len);
    let mut varr_len = 0;
    for &e in earr {
        for v in [bm.e[e].v1, bm.e[e].v2] {
            if bm.v[v].hflag & INTERNAL_TAG != 0 {
                bm.v[v].hflag &= !INTERNAL_TAG;
                if varr_len < len {
                    varr.push(v);
                }
                varr_len += 1;
            }
        }
    }
    if varr_len != len {
        return false;
    }
    face_exists_multi(bm, &varr, earr)
}

// ------------------------------------------------------------------------------------------------
// BMesh edits
// ------------------------------------------------------------------------------------------------

/// `BM_faces_join_pair` with `r_double` (a double face is kept, as with a non-null `r_double`).
fn faces_join_pair(bm: &mut BMesh, l_a: u32, l_b: u32, do_del: bool) -> u32 {
    if bm.l[l_a].v == bm.l[l_b].v {
        let fb = bm.l[l_b].f;
        bm.loop_reverse(fb);
    }
    let faces = [bm.l[l_a].f, bm.l[l_b].f];
    bm.faces_join_ex(&faces, do_del, true).0
}

/// `BM_disk_dissolve`.
fn disk_dissolve(bm: &mut BMesh, v: u32) -> bool {
    if !bm.vert_is_manifold(v) {
        return false;
    }
    let mut keepedge = NIL;
    let mut baseedge = NIL;
    let mut len = 0;
    let mut e;
    let ve = bm.v[v].e;
    if ve != NIL {
        e = ve;
        loop {
            e = bm.disk_edge_next(e, v);
            if !edge_share_face_check(bm, e, ve) {
                keepedge = e;
                baseedge = ve;
                break;
            }
            len += 1;
            if e == ve {
                break;
            }
        }
    }
    if keepedge == NIL && len == 3 {
        let e = bm.v[v].e;
        let l = bm.e[e].l;
        let lr = bm.l[l].radial_next;
        if faces_join_pair(bm, l, lr, true) == NIL {
            return false;
        }
        let ve = bm.v[v].e;
        if bm.vert_collapse_faces(ve, v, 1.0, true, false, true, true) == NIL {
            return false;
        }
        return true;
    }
    if keepedge == NIL && len == 2 {
        let ve = bm.v[v].e;
        let e = bm.vert_collapse_faces(ve, v, 1.0, true, true, true, true);
        if e == NIL {
            return false;
        }
        let l = bm.e[e].l;
        if l != bm.l[l].radial_next {
            let lr = bm.l[l].radial_next;
            if faces_join_pair(bm, l, lr, true) == NIL {
                return false;
            }
        }
        return true;
    }
    if keepedge != NIL {
        let mut done = false;
        while !done {
            done = true;
            let mut e = bm.v[v].e;
            loop {
                let mut f = NIL;
                if edge_is_manifold(bm, e) && e != baseedge && e != keepedge {
                    let l = bm.e[e].l;
                    let lr = bm.l[l].radial_next;
                    f = faces_join_pair(bm, l, lr, true);
                    if f == NIL {
                        return false;
                    }
                }
                if f != NIL {
                    done = false;
                    break;
                }
                e = bm.disk_edge_next(e, v);
                if e == bm.v[v].e {
                    break;
                }
            }
        }
        let join = !edge_is_boundary(bm, baseedge);
        let e = bm.vert_collapse_faces(baseedge, v, 1.0, true, join, true, true);
        if e == NIL {
            return false;
        }
        let l = bm.e[e].l;
        if l != NIL && l != bm.l[l].radial_next {
            let lr = bm.l[l].radial_next;
            if faces_join_pair(bm, l, lr, true) == NIL {
                return false;
            }
        }
    }
    true
}

/// `BM_vert_dissolve`.
fn vert_dissolve(bm: &mut BMesh, v: u32) -> bool {
    let len = bm.disk_count_at_most(v, 3);
    if len == 1 {
        bm.vert_kill(v);
        return true;
    }
    if !bm.vert_is_manifold(v) {
        let ve = bm.v[v].e;
        if ve == NIL {
            bm.vert_kill(v);
            return true;
        }
        if bm.e[ve].l == NIL {
            if len == 2 {
                return bm.vert_collapse_edge(ve, v, true, true, true) != NIL;
            }
            return false;
        }
        return false;
    }
    if len == 2 && vert_face_count_at_most(bm, v, 2) == 1 {
        let ve = bm.v[v].e;
        return bm.vert_collapse_edge(ve, v, true, true, true) != NIL;
    }
    disk_dissolve(bm, v)
}

// ------------------------------------------------------------------------------------------------
// Un-subdivide
// ------------------------------------------------------------------------------------------------

/// `bm_vert_loops_from_vert_edges`.
fn vert_loops_from_vert_edges(bm: &BMesh, v: u32, v_edges: &[u32]) -> Vec<u32> {
    let mut out = Vec::new();
    for &e in v_edges {
        let first = bm.e[e].l;
        if first != NIL {
            let mut l = first;
            loop {
                if bm.l[l].v == v {
                    if out.len() == VERT_DISSOLVE_MAX {
                        return out;
                    }
                    out.push(l);
                }
                l = bm.l[l].radial_next;
                if l == first {
                    break;
                }
            }
        }
    }
    out
}

/// `bm_vert_dissolve_fan_makes_double_whole_face`.
fn fan_makes_double_whole_face(bm: &mut BMesh, v_loops_all: &[u32]) -> bool {
    let mut ears: Vec<u32> = Vec::with_capacity(VERT_DISSOLVE_MAX);
    for &l in v_loops_all {
        let e_opposite;
        if bm.f[bm.l[l].f].len > 3 {
            e_opposite = bm.edge_exists(bm.l[bm.l[l].prev].v, bm.l[bm.l[l].next].v);
            if e_opposite == NIL {
                return false;
            }
            if ears.len() == VERT_DISSOLVE_MAX {
                return false;
            }
        } else {
            e_opposite = bm.l[bm.l[l].next].e;
        }
        ears.push(e_opposite);
    }
    ears.len() >= 3 && face_exists_multi_edge(bm, &ears)
}

/// `bm_vert_dissolve_fan_makes_double_with_existing`.
fn fan_makes_double_with_existing(bm: &BMesh, v_loops_all: &[u32]) -> bool {
    v_loops_all.iter().any(|&l| bm.f[bm.l[l].f].len > 3 && face_split_check_double_face(bm, bm.l[l].prev, bm.l[l].next, 3))
}

/// `bm_vert_dissolve_fan_makes_double_with_self`. The C code orders vertices by their pointer to
/// make a canonical cycle; any total order gives the same equality result, the port uses the slot.
fn fan_makes_double_with_self(bm: &BMesh, v_loops_all: &[u32]) -> bool {
    if v_loops_all.len() < 2 {
        return false;
    }
    let mut v_loops: Vec<u32> = v_loops_all.iter().copied().filter(|&l| bm.f[bm.l[l].f].len > 3).collect();
    if v_loops.len() < 2 {
        return false;
    }
    v_loops.sort_by_key(|&l| bm.f[bm.l[l].f].len);
    let canonical = |l_vert: u32| -> Vec<u32> {
        let mut verts = Vec::new();
        let mut l = bm.l[l_vert].next;
        while l != l_vert {
            verts.push(bm.l[l].v);
            l = bm.l[l].next;
        }
        let n = verts.len();
        let mut i_min = 0;
        for i in 1..n {
            if verts[i] < verts[i_min] {
                i_min = i;
            }
        }
        let i_next = if i_min + 1 == n { 0 } else { i_min + 1 };
        let i_prev = if i_min == 0 { n - 1 } else { i_min - 1 };
        let step = if verts[i_next] < verts[i_prev] { 1 } else { n - 1 };
        let mut out = Vec::with_capacity(n);
        let mut j = i_min;
        for _ in 0..n {
            out.push(verts[j]);
            j += step;
            if j >= n {
                j -= n;
            }
        }
        out
    };
    let mut beg = 0;
    while beg < v_loops.len() {
        let flen = bm.f[bm.l[v_loops[beg]].f].len;
        let mut end = beg + 1;
        while end < v_loops.len() && bm.f[bm.l[v_loops[end]].f].len == flen {
            end += 1;
        }
        if end - beg >= 2 {
            let collapsed: Vec<Vec<u32>> = (beg..end).map(|i| canonical(v_loops[i])).collect();
            for i in 0..collapsed.len() {
                for j in i + 1..collapsed.len() {
                    if collapsed[i] == collapsed[j] {
                        return true;
                    }
                }
            }
        }
        beg = end;
    }
    false
}

/// `bm_vert_dissolve_fan_or_chain_test`. With `check_for_duplicates` the loops around `v` come back.
fn fan_or_chain_test(bm: &mut BMesh, v: u32, check_for_duplicates: bool) -> Option<(VertDissolveMethod, Vec<u32>)> {
    let mut v_edges: Vec<u32> = Vec::with_capacity(VERT_DISSOLVE_MAX);
    let mut e_boundary: Vec<u32> = Vec::with_capacity(2);
    let (mut tot_boundary, mut tot_manifold, mut tot_wire) = (0, 0, 0);
    for e in bm.vert_edges(v) {
        if edge_is_boundary(bm, e) {
            if e_boundary.len() < 2 {
                e_boundary.push(e);
            }
            tot_boundary += 1;
        } else if edge_is_manifold(bm, e) {
            tot_manifold += 1;
        } else if edge_is_wire(bm, e) {
            tot_wire += 1;
        } else {
            return None;
        }
        if v_edges.len() == VERT_DISSOLVE_MAX {
            return None;
        }
        v_edges.push(e);
    }
    let tot_edge = v_edges.len();
    if (tot_edge == 4 && tot_boundary == 0 && tot_manifold == 4) || (tot_edge == 3 && tot_boundary == 0 && tot_manifold == 3) {
        let mut loops = Vec::new();
        if check_for_duplicates {
            loops = vert_loops_from_vert_edges(bm, v, &v_edges);
            if fan_makes_double_whole_face(bm, &loops) {
                return None;
            }
            if fan_makes_double_with_existing(bm, &loops) || fan_makes_double_with_self(bm, &loops) {
                return None;
            }
        }
        return Some((VertDissolveMethod::InteriorFan, loops));
    }
    if tot_edge == 3 && tot_boundary == 2 && tot_manifold == 1 {
        let mut loops = Vec::new();
        if check_for_duplicates {
            let a = bm.edge_other_vert(e_boundary[0], v);
            let b = bm.edge_other_vert(e_boundary[1], v);
            let e_span = bm.edge_exists(a, b);
            if e_span != NIL && bm.e[e_span].l != NIL {
                return None;
            }
            loops = vert_loops_from_vert_edges(bm, v, &v_edges);
            if fan_makes_double_with_existing(bm, &loops) || fan_makes_double_with_self(bm, &loops) {
                return None;
            }
        }
        return Some((VertDissolveMethod::BoundaryFan, loops));
    }
    if tot_edge == 2 && tot_wire == 2 {
        return Some((VertDissolveMethod::WireChain, Vec::new()));
    }
    if tot_edge == 2 && tot_manifold == 2 {
        return Some((VertDissolveMethod::InteriorChain, Vec::new()));
    }
    None
}

/// `bm_vert_dissolve_fan_or_chain`: dissolve `v` (and only `v`).
fn dissolve_fan_or_chain(bm: &mut BMesh, v: u32) -> bool {
    let Some((method, v_loops)) = fan_or_chain_test(bm, v, true) else { return false };
    match method {
        VertDissolveMethod::WireChain | VertDissolveMethod::InteriorChain => {
            let ve = bm.v[v].e;
            bm.vert_collapse_edge(ve, v, true, true, true) != NIL
        }
        VertDissolveMethod::BoundaryFan | VertDissolveMethod::InteriorFan => {
            for &l in &v_loops {
                let f = bm.l[l].f;
                if bm.f[f].len > 3 {
                    let (lp, ln) = (bm.l[l].prev, bm.l[l].next);
                    let (_f_new, l_new) = bm.face_split(f, lp, ln, None, true);
                    // BM_elem_flag_merge_into(l_new->e, l->e, l->prev->e).
                    if l_new != NIL {
                        let e_new = bm.l[l_new].e;
                        let h = bm.e[bm.l[l].e].hflag | bm.e[bm.l[bm.l[l].prev].e].hflag;
                        bm.e[e_new].hflag = h;
                    }
                }
            }
            vert_dissolve(bm, v)
        }
    }
}

/// `bm_tag_untagged_neighbors`.
fn tag_untagged_neighbors(bm: &mut BMesh, verts_start: &[u32], desired_tag: i32, r_tagged: &mut Vec<u32>) {
    r_tagged.clear();
    for &v in verts_start {
        for e in bm.vert_edges(v) {
            let v_other = bm.edge_other_vert(e, v);
            if bm.v[v_other].index == VERT_INDEX_INIT {
                bm.v[v_other].index = desired_tag;
                r_tagged.push(v_other);
            }
        }
    }
}

/// `BM_mesh_decimate_unsubdivide` (`BM_mesh_decimate_unsubdivide_ex` with `tag_only` false).
pub fn mesh_decimate_unsubdivide(bm: &mut BMesh, iterations: i32) -> Result<(), String> {
    let mut verts_collapse: Vec<u32> = Vec::new();
    let mut verts_ignore: Vec<u32> = Vec::new();
    for v in bm.verts() {
        bm.v[v].hflag |= TAG;
    }
    for _ in 0..iterations.max(0) {
        let mut marked = false;
        for v in bm.verts() {
            if bm.v[v].hflag & TAG != 0 && fan_or_chain_test(bm, v, false).is_some() {
                bm.v[v].index = VERT_INDEX_INIT;
            } else {
                bm.v[v].index = VERT_INDEX_IGNORE;
            }
        }
        for v in bm.verts() {
            if bm.v[v].index != VERT_INDEX_INIT {
                continue;
            }
            bm.v[v].index = VERT_INDEX_IGNORE;
            verts_ignore.clear();
            verts_ignore.push(v);
            loop {
                tag_untagged_neighbors(bm, &verts_ignore, VERT_INDEX_DO_COLLAPSE, &mut verts_collapse);
                if verts_collapse.is_empty() {
                    break;
                }
                marked = true;
                tag_untagged_neighbors(bm, &verts_collapse, VERT_INDEX_IGNORE, &mut verts_ignore);
                if verts_ignore.is_empty() {
                    break;
                }
            }
        }
        if !marked {
            break;
        }
        // BM_ITER_MESH_MUTABLE: the dissolve kills only `v` and makes no vertex.
        for v in bm.verts() {
            if bm.v[v].index == VERT_INDEX_DO_COLLAPSE {
                dissolve_fan_or_chain(bm, v);
            }
        }
    }
    bm.index_dirty |= DIRTY_VERT;
    Ok(())
}
