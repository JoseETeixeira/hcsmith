//! Lane M2-B kernel helpers: ports of the Blender 5.2 BMesh functions that the M2-B ops need and
//! that `mesh.rs` (lane M2-A) does not have yet. They use only the public `BMesh` API and keep the
//! Blender make order (`BLI_mempool` slots, rule R-BMESH-POOL).
//!
//! - `edge_split`: `BM_edge_split` (bmesh_mods.cc) with `bmesh_kernel_split_edge_make_vert`
//!   (bmesh_core.cc), without multires.
//! - `loop_interp_from_face`: `BM_loop_interp_from_face` (bmesh_interp.cc).
//! - `interp_weights_poly_v2`: blenlib math_geom.cc.
//! - Face centers, `BM_face_exists_overlap_subset`, `BM_face_copy_shared`.

use crate::bm::mesh::*;

#[inline]
pub fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
#[inline]
pub fn add3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
#[inline]
pub fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
#[inline]
pub fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
#[inline]
pub fn mul3(a: [f32; 3], f: f32) -> [f32; 3] {
    [a[0] * f, a[1] * f, a[2] * f]
}
/// `madd_v3_v3v3fl(r, a, b, f)`: `a + b * f`.
#[inline]
pub fn madd3(a: [f32; 3], b: [f32; 3], f: f32) -> [f32; 3] {
    [a[0] + b[0] * f, a[1] + b[1] * f, a[2] + b[2] * f]
}
#[inline]
pub fn len3(a: [f32; 3]) -> f32 {
    dot3(a, a).sqrt()
}
#[inline]
pub fn len_v3v3(a: [f32; 3], b: [f32; 3]) -> f32 {
    len3(sub3(a, b))
}

/// `CustomData` storage for slot `cap - 1` (the private `CustomData::ensure` of `mesh.rs`).
pub fn cd_ensure(cd: &mut CustomData, cap: usize) {
    for l in cd.layers.iter_mut() {
        let n = cap * l.comps;
        if l.data.len() < n {
            l.data.resize(n, 0);
        }
    }
    if let Some(d) = &mut cd.dvert {
        if d.len() < cap {
            d.resize(cap, Vec::new());
        }
    }
}

/// `bm_loop_create(bm, v, e, f, l_example, 0)`: the loop data is a copy of `example` or the
/// default. The loop is not in a radial cycle.
pub fn loop_new(bm: &mut BMesh, v: u32, e: u32, f: u32, example: Option<u32>) -> u32 {
    let l = bm.l.alloc();
    cd_ensure(&mut bm.ldata, bm.l.capacity());
    {
        let ld = &mut bm.l[l];
        ld.v = v;
        ld.e = e;
        ld.f = f;
    }
    bm.index_dirty |= DIRTY_LOOP;
    match example {
        Some(x) => bm.ldata.copy(x, l),
        None => bm.ldata.set_default(l),
    }
    l
}

/// `bmesh_disk_vert_replace(e, v_dst, v_src)`.
pub fn disk_vert_replace(bm: &mut BMesh, e: u32, v_dst: u32, v_src: u32) {
    bm.disk_edge_remove(e, v_src);
    // bmesh_disk_vert_swap
    if bm.e[e].v1 == v_src {
        bm.e[e].v1 = v_dst;
        bm.e[e].v1_disk = DiskLink::default();
    } else if bm.e[e].v2 == v_src {
        bm.e[e].v2 = v_dst;
        bm.e[e].v2_disk = DiskLink::default();
    }
    bm.disk_edge_append(e, v_dst);
}

#[inline]
fn verts_in_edge(bm: &BMesh, a: u32, b: u32, e: u32) -> bool {
    let (v1, v2) = (bm.e[e].v1, bm.e[e].v2);
    (v1 == a && v2 == b) || (v1 == b && v2 == a)
}

/// `bmesh_kernel_split_edge_make_vert(bm, tv, e)`: returns (v_new, e_new).
pub fn kernel_split_edge_make_vert(bm: &mut BMesh, tv: u32, e: u32) -> (u32, u32) {
    let co = bm.v[tv].co;
    let v_new = bm.vert_create(co, Some(tv), false);
    let e_new = bm.edge_create(tv, v_new, Some(e), false);
    bm.disk_edge_remove(e_new, tv);
    bm.disk_edge_remove(e_new, v_new);
    disk_vert_replace(bm, e, v_new, tv);
    bm.disk_edge_append(e_new, v_new);
    bm.disk_edge_append(e_new, tv);

    let mut l_next = bm.e[e].l;
    bm.e[e].l = NIL;
    if l_next != NIL {
        let mut is_first = true;
        while l_next != NIL {
            let l = l_next;
            let f = bm.l[l].f;
            bm.f[f].len += 1;
            let rn = bm.l[l_next].radial_next;
            l_next = if l_next != rn { rn } else { NIL };
            bm.radial_loop_unlink(l);
            let l_new = loop_new(bm, NIL, NIL, f, Some(l));
            let lnext = bm.l[l].next;
            bm.l[l_new].prev = l;
            bm.l[l_new].next = lnext;
            bm.l[l].next = l_new;
            bm.l[lnext].prev = l_new;
            bm.l[l_new].v = v_new;
            let nv = bm.l[bm.l[l_new].next].v;
            if verts_in_edge(bm, v_new, nv, e) {
                if is_first {
                    is_first = false;
                    bm.l[l].radial_next = NIL;
                    bm.l[l].radial_prev = NIL;
                }
                bm.radial_loop_append(e, l_new);
                bm.radial_loop_append(e_new, l);
            } else if verts_in_edge(bm, v_new, nv, e_new) {
                if is_first {
                    is_first = false;
                    bm.l[l].radial_next = NIL;
                    bm.l[l].radial_prev = NIL;
                }
                bm.radial_loop_append(e_new, l_new);
                bm.radial_loop_append(e, l);
            }
        }
    }
    (v_new, e_new)
}

/// `bm_data_interp_from_elem` on a `CustomData`.
fn data_interp_from_elem(cd: &mut CustomData, s1: u32, s2: u32, dst: u32, fac: f32) {
    if fac <= 0.0 {
        if s1 != dst {
            cd.copy(s1, dst);
        }
    } else if fac >= 1.0 {
        if s2 != dst {
            cd.copy(s2, dst);
        }
    } else {
        cd.interp(&[s1, s2], Some(&[1.0 - fac, fac]), dst);
    }
}

/// `BM_data_interp_from_verts`.
pub fn data_interp_from_verts(bm: &mut BMesh, v1: u32, v2: u32, v_dst: u32, fac: f32) {
    data_interp_from_elem(&mut bm.vdata, v1, v2, v_dst, fac);
}
/// `BM_data_interp_from_edges`.
pub fn data_interp_from_edges(bm: &mut BMesh, e1: u32, e2: u32, e_dst: u32, fac: f32) {
    data_interp_from_elem(&mut bm.edata, e1, e2, e_dst, fac);
}

/// `BM_data_interp_face_vert_edge(bm, v_src_1, -, v, e, fac)`.
pub fn data_interp_face_vert_edge(bm: &mut BMesh, v_src_1: u32, v: u32, e: u32, fac: f32) {
    let first = bm.e[e].l;
    if first == NIL {
        return;
    }
    let w = [fac, 1.0 - fac];
    let (mut l_v1, mut l_v, mut l_v2) = (NIL, NIL, NIL);
    let mut it = first;
    loop {
        if bm.l[it].v == v_src_1 {
            l_v1 = it;
            l_v = bm.l[l_v1].next;
            l_v2 = bm.l[l_v].next;
        } else if bm.l[it].v == v {
            l_v1 = bm.l[it].next;
            l_v = it;
            l_v2 = bm.l[it].prev;
        }
        if l_v1 == NIL || l_v2 == NIL {
            return;
        }
        bm.ldata.interp(&[l_v1, l_v2], Some(&w), l_v);
        it = bm.l[it].radial_next;
        if it == bm.e[e].l {
            break;
        }
    }
}

/// `BM_edge_split(bm, e, v, &e_new, fac)` without multires: returns (v_new, e_new). `v_new` is
/// between `v` and the other vertex; `e_new` joins `v` and `v_new`.
pub fn edge_split(bm: &mut BMesh, e: u32, v: u32, fac: f32) -> (u32, u32) {
    let v_other = bm.edge_other_vert(e, v);
    let (v_new, e_new) = kernel_split_edge_make_vert(bm, v, e);
    let d = sub3(bm.v[v_other].co, bm.v[v].co);
    bm.v[v_new].co = madd3(bm.v[v].co, d, fac);
    bm.e[e_new].hflag = bm.e[e].hflag;
    bm.edge_attrs_copy(e, e_new);
    data_interp_face_vert_edge(bm, v_other, v_new, e, fac);
    data_interp_from_verts(bm, v, v_other, v_new, fac);
    (v_new, e_new)
}

/// `axis_dominant_v3_to_m3` as rows: `mul_v2_m3v3(r, m, a)` is `(dot(r0, a), dot(r1, a))`.
pub fn axis_dominant_rows(normal: [f32; 3]) -> ([f32; 3], [f32; 3]) {
    crate::polyfill::ortho_basis_v3v3_v3(normal)
}
#[inline]
pub fn proj2(r: &([f32; 3], [f32; 3]), a: [f32; 3]) -> [f32; 2] {
    let (r0, r1) = r;
    [r0[0] * a[0] + r0[1] * a[1] + r0[2] * a[2], r1[0] * a[0] + r1[1] * a[1] + r1[2] * a[2]]
}

/// `closest_to_line_v2` + `closest_to_line_segment_v2` + `len_squared_v2v2`.
fn dist_squared_to_line_segment_v2(p: [f32; 2], l1: [f32; 2], l2: [f32; 2]) -> f32 {
    let u = [l2[0] - l1[0], l2[1] - l1[1]];
    let h = [p[0] - l1[0], p[1] - l1[1]];
    let denom = u[0] * u[0] + u[1] * u[1];
    let (lambda, cp) = if denom == 0.0 {
        (0.0f32, l1)
    } else {
        let lambda = (u[0] * h[0] + u[1] * h[1]) / denom;
        (lambda, [l1[0] + u[0] * lambda, l1[1] + u[1] * lambda])
    };
    let c = if lambda <= 0.0 {
        l1
    } else if lambda >= 1.0 {
        l2
    } else {
        cp
    };
    let d = [c[0] - p[0], c[1] - p[1]];
    d[0] * d[0] + d[1] * d[1]
}

/// `interp_weights_poly_v2` (mean value weights; the half tangents are double).
pub fn interp_weights_poly_v2(v: &[[f32; 2]], co: [f32; 2]) -> Vec<f32> {
    let n = v.len();
    let mut w = vec![0f32; n];
    let mut max_value = 0f32;
    for p in v {
        for k in 0..2 {
            let d = (p[k] - co[k]).abs();
            max_value = if max_value > d { max_value } else { d };
        }
    }
    let eps = 16.0f32 * f32::EPSILON * max_value;
    let eps_sq = eps * eps;
    let dir = |a: [f32; 2]| -> ([f64; 2], f64) {
        let d = [a[0] as f64 - co[0] as f64, a[1] as f64 - co[1] as f64];
        (d, (d[0] * d[0] + d[1] * d[1]).sqrt())
    };
    let half_tan = |c: &([f64; 2], f64), nx: &([f64; 2], f64)| -> f64 {
        let area = c.0[0] * nx.0[1] - c.0[1] * nx.0[0];
        if area != 0.0 {
            let dot = c.0[0] * nx.0[0] + c.0[1] * nx.0[1];
            let len = c.1 * nx.1;
            let r = (len - dot) / area;
            if r.is_finite() {
                return r;
            }
        }
        0.0
    };
    let mut i_curr = n - 1;
    let mut i_next = 0usize;
    let mut d_curr = dir(v[(n + n - 2) % n]);
    let mut d_next = dir(v[i_curr]);
    let mut ht_prev = half_tan(&d_curr, &d_next);
    let mut totweight = 0f32;
    let mut ix_flag = 0;
    while i_next < n {
        if d_next.1 < eps as f64 {
            ix_flag = 1;
            break;
        }
        if dist_squared_to_line_segment_v2(co, v[i_curr], v[i_next]) < eps_sq {
            ix_flag = 2;
            break;
        }
        d_curr = d_next;
        d_next = dir(v[i_next]);
        let ht = half_tan(&d_curr, &d_next);
        w[i_curr] = if d_curr.1 == 0.0 { 0.0 } else { ((ht_prev + ht) / d_curr.1) as f32 };
        totweight += w[i_curr];
        i_curr = i_next;
        i_next += 1;
        ht_prev = ht;
    }
    if ix_flag != 0 {
        w.iter_mut().for_each(|x| *x = 0.0);
        if ix_flag == 1 {
            w[i_curr] = 1.0;
        } else {
            // line_point_factor_v2
            let (l1, l2) = (v[i_curr], v[i_next]);
            let u = [l2[0] - l1[0], l2[1] - l1[1]];
            let h = [co[0] - l1[0], co[1] - l1[1]];
            let dot = u[0] * u[0] + u[1] * u[1];
            let fac = if dot > 0.0 { (u[0] * h[0] + u[1] * h[1]) / dot } else { 0.0 };
            let fac = fac.clamp(0.0, 1.0);
            w[i_curr] = 1.0 - fac;
            w[i_next] = fac;
        }
    } else if totweight != 0.0 {
        for x in w.iter_mut() {
            *x /= totweight;
        }
    }
    w
}

/// `BM_loop_interp_from_face(bm, l_dst, f_src, do_vertex, false)`.
pub fn loop_interp_from_face(bm: &mut BMesh, l_dst: u32, f_src: u32, do_vertex: bool) {
    let no = bm.f[f_src].no;
    let axis = if no != [0.0; 3] {
        no
    } else {
        // Rare: all vertices of the face are on a line.
        let t = face_calc_tangent_auto(bm, f_src);
        crate::topomesh::normalize3(ortho_v3_v3(t))
    };
    let rows = axis_dominant_rows(axis);
    let loops = bm.face_loops(f_src);
    let cos: Vec<[f32; 2]> = loops.iter().map(|&l| proj2(&rows, bm.v[bm.l[l].v].co)).collect();
    let co = proj2(&rows, bm.v[bm.l[l_dst].v].co);
    let w = interp_weights_poly_v2(&cos, co);
    bm.ldata.interp(&loops, Some(&w), l_dst);
    if do_vertex {
        let vs: Vec<u32> = loops.iter().map(|&l| bm.l[l].v).collect();
        let vd = bm.l[l_dst].v;
        bm.vdata.interp(&vs, Some(&w), vd);
    }
}

/// `ortho_v3_v3`.
pub fn ortho_v3_v3(v: [f32; 3]) -> [f32; 3] {
    let axis = crate::kdopbvh::axis_dominant_v3_single(&v);
    match axis {
        0 => [-v[1] - v[2], v[0], v[0]],
        1 => [v[1], -v[0] - v[2], v[1]],
        _ => [v[2], v[2], -v[0] - v[1]],
    }
}

/// `BM_face_calc_tangent_auto` (only for faces with a zero normal; edge-based fallback).
pub fn face_calc_tangent_auto(bm: &BMesh, f: u32) -> [f32; 3] {
    // BM_face_calc_tangent_from_edge: the longest edge direction (simplified for the rare
    // degenerate face; the direction is used only to make a projection axis).
    let mut best = [0f32; 3];
    let mut best_len = -1f32;
    for l in bm.face_loops(f) {
        let a = bm.v[bm.l[l].v].co;
        let b = bm.v[bm.l[bm.l[l].next].v].co;
        let d = sub3(b, a);
        let ls = dot3(d, d);
        if ls > best_len {
            best_len = ls;
            best = d;
        }
    }
    crate::topomesh::normalize3(best)
}

/// `BM_face_calc_center_bounds`.
pub fn face_calc_center_bounds(bm: &BMesh, f: u32) -> [f32; 3] {
    let mut mn = [f32::MAX; 3];
    let mut mx = [-f32::MAX; 3];
    for v in bm.face_verts(f) {
        let c = bm.v[v].co;
        for k in 0..3 {
            if c[k] < mn[k] {
                mn[k] = c[k];
            }
            if c[k] > mx[k] {
                mx[k] = c[k];
            }
        }
    }
    [0.5 * (mn[0] + mx[0]), 0.5 * (mn[1] + mx[1]), 0.5 * (mn[2] + mx[2])]
}

/// `BM_face_calc_center_median_weighted`.
pub fn face_calc_center_median_weighted(bm: &BMesh, f: u32) -> [f32; 3] {
    let loops = bm.face_loops(f);
    let mut c = [0f32; 3];
    let mut totw = 0f32;
    let mut w_prev = bm.edge_calc_length(bm.l[bm.l[loops[0]].prev].e);
    for &l in &loops {
        let w_curr = bm.edge_calc_length(bm.l[l].e);
        let w = w_curr + w_prev;
        c = madd3(c, bm.v[bm.l[l].v].co, w);
        totw += w;
        w_prev = w_curr;
    }
    if totw != 0.0 {
        c = mul3(c, 1.0 / totw);
    }
    c
}

/// `BM_face_exists_overlap_subset` as Blender 5.2 runs it: the `break` leaves only the loop over
/// the faces of one vertex, so the result is the value of the last face that is examined.
pub fn face_exists_overlap_subset(bm: &BMesh, varr: &[u32]) -> bool {
    let len = varr.len();
    let set: std::collections::HashSet<u32> = varr.iter().copied().collect();
    let mut flagged: std::collections::HashSet<u32> = std::collections::HashSet::new();
    let mut is_overlap = false;
    for &v in varr {
        for f in bm.vert_faces(v) {
            if bm.f[f].len as usize <= len && !flagged.contains(&f) {
                is_overlap = bm.face_verts(f).iter().all(|x| set.contains(x));
                if is_overlap {
                    break;
                }
                flagged.insert(f);
            }
        }
    }
    is_overlap
}

/// `BM_face_copy_shared(bm, f, filter)`: loop data from the radial neighbour loops.
pub fn face_copy_shared(bm: &mut BMesh, f: u32, filter: &dyn Fn(&BMesh, u32) -> bool) {
    let loops = bm.face_loops(f);
    let mut done: std::collections::HashSet<u32> = std::collections::HashSet::new();
    for &l_iter in &loops {
        let l_other = bm.l[l_iter].radial_next;
        if l_other != NIL && l_other != l_iter {
            let l_dst = [l_iter, bm.l[l_iter].next];
            let l_src = if bm.l[l_other].v == bm.l[l_iter].v { [l_other, bm.l[l_other].next] } else { [bm.l[l_other].next, l_other] };
            for j in 0..2 {
                if !done.contains(&l_dst[j]) && filter(bm, l_src[j]) {
                    bm.ldata.copy(l_src[j], l_dst[j]);
                    done.insert(l_dst[j]);
                }
            }
        }
    }
}

/// `BM_mesh_elem_hflag_disable_all(bm, BM_EDGE | BM_FACE, BM_ELEM_TAG)` and the others.
pub fn hflag_disable_all(bm: &mut BMesh, verts: bool, edges: bool, faces: bool, fl: u8) {
    if verts {
        for v in bm.verts() {
            bm.v[v].hflag &= !fl;
        }
    }
    if edges {
        for e in bm.edges() {
            bm.e[e].hflag &= !fl;
        }
    }
    if faces {
        for f in bm.faces() {
            bm.f[f].hflag &= !fl;
        }
    }
}

/// `normalize_v3`: (unit vector, length); a vector with `len^2 <= 1e-35` gives zero.
pub fn normalize_v3_len(a: [f32; 3]) -> ([f32; 3], f32) {
    let d = dot3(a, a);
    if d > 1.0e-35 {
        let l = d.sqrt();
        (mul3(a, 1.0 / l), l)
    } else {
        ([0.0; 3], 0.0)
    }
}

// ---------------------------------------------------------------------- std::sort (libstdc++)

/// `std::sort(first, last, comp)` as libstdc++ (GCC) does it: introsort with the median of three
/// pivot, threshold 16, heap sort at the depth limit, then the final insertion sort. Blender
/// release builds on Linux use libstdc++, so equal keys get the same order as in Blender.
pub fn std_sort<T: Copy>(v: &mut [T], comp: &dyn Fn(&T, &T) -> bool) {
    let n = v.len();
    if n == 0 {
        return;
    }
    let lg = (usize::BITS - 1 - n.leading_zeros()) as usize;
    introsort_loop(v, 0, n, lg * 2, comp);
    final_insertion_sort(v, 0, n, comp);
}

const S_THRESHOLD: usize = 16;

fn introsort_loop<T: Copy>(v: &mut [T], first: usize, mut last: usize, mut depth_limit: usize, comp: &dyn Fn(&T, &T) -> bool) {
    while last - first > S_THRESHOLD {
        if depth_limit == 0 {
            // __partial_sort(first, last, last): heap select (make_heap) + sort_heap.
            make_heap(v, first, last, comp);
            let mut l = last;
            while l - first > 1 {
                l -= 1;
                pop_heap(v, first, l, l, comp);
            }
            return;
        }
        depth_limit -= 1;
        let cut = unguarded_partition_pivot(v, first, last, comp);
        introsort_loop(v, cut, last, depth_limit, comp);
        last = cut;
    }
}

fn move_median_to_first<T: Copy>(v: &mut [T], result: usize, a: usize, b: usize, c: usize, comp: &dyn Fn(&T, &T) -> bool) {
    if comp(&v[a], &v[b]) {
        if comp(&v[b], &v[c]) {
            v.swap(result, b);
        } else if comp(&v[a], &v[c]) {
            v.swap(result, c);
        } else {
            v.swap(result, a);
        }
    } else if comp(&v[a], &v[c]) {
        v.swap(result, a);
    } else if comp(&v[b], &v[c]) {
        v.swap(result, c);
    } else {
        v.swap(result, b);
    }
}

fn unguarded_partition_pivot<T: Copy>(v: &mut [T], first: usize, last: usize, comp: &dyn Fn(&T, &T) -> bool) -> usize {
    let mid = first + (last - first) / 2;
    move_median_to_first(v, first, first + 1, mid, last - 1, comp);
    // __unguarded_partition(first + 1, last, first)
    let pivot = first;
    let mut f = first + 1;
    let mut l = last;
    loop {
        while comp(&v[f], &v[pivot]) {
            f += 1;
        }
        l -= 1;
        while comp(&v[pivot], &v[l]) {
            l -= 1;
        }
        if f >= l {
            return f;
        }
        v.swap(f, l);
        f += 1;
    }
}

fn unguarded_linear_insert<T: Copy>(v: &mut [T], mut last: usize, comp: &dyn Fn(&T, &T) -> bool) {
    let val = v[last];
    let mut next = last - 1;
    while comp(&val, &v[next]) {
        v[last] = v[next];
        last = next;
        if next == 0 {
            break;
        }
        next -= 1;
    }
    v[last] = val;
}

fn insertion_sort<T: Copy>(v: &mut [T], first: usize, last: usize, comp: &dyn Fn(&T, &T) -> bool) {
    if first == last {
        return;
    }
    for i in first + 1..last {
        if comp(&v[i], &v[first]) {
            let val = v[i];
            v.copy_within(first..i, first + 1);
            v[first] = val;
        } else {
            unguarded_linear_insert(v, i, comp);
        }
    }
}

fn final_insertion_sort<T: Copy>(v: &mut [T], first: usize, last: usize, comp: &dyn Fn(&T, &T) -> bool) {
    if last - first > S_THRESHOLD {
        insertion_sort(v, first, first + S_THRESHOLD, comp);
        for i in first + S_THRESHOLD..last {
            unguarded_linear_insert(v, i, comp);
        }
    } else {
        insertion_sort(v, first, last, comp);
    }
}

fn adjust_heap<T: Copy>(v: &mut [T], first: usize, mut hole: usize, len: usize, value: T, comp: &dyn Fn(&T, &T) -> bool) {
    let top = hole;
    let mut second = hole;
    while len > 2 && second < (len - 1) / 2 {
        second = 2 * (second + 1);
        if comp(&v[first + second], &v[first + second - 1]) {
            second -= 1;
        }
        v[first + hole] = v[first + second];
        hole = second;
    }
    if len & 1 == 0 && len >= 2 && second == (len - 2) / 2 {
        second = 2 * (second + 1);
        v[first + hole] = v[first + second - 1];
        hole = second - 1;
    }
    // __push_heap
    let mut parent = if hole > 0 { (hole - 1) / 2 } else { 0 };
    while hole > top && comp(&v[first + parent], &value) {
        v[first + hole] = v[first + parent];
        hole = parent;
        parent = if hole > 0 { (hole - 1) / 2 } else { 0 };
    }
    v[first + hole] = value;
}

fn make_heap<T: Copy>(v: &mut [T], first: usize, last: usize, comp: &dyn Fn(&T, &T) -> bool) {
    let len = last - first;
    if len < 2 {
        return;
    }
    let mut parent = (len - 2) / 2;
    loop {
        let value = v[first + parent];
        adjust_heap(v, first, parent, len, value, comp);
        if parent == 0 {
            return;
        }
        parent -= 1;
    }
}

fn pop_heap<T: Copy>(v: &mut [T], first: usize, last: usize, result: usize, comp: &dyn Fn(&T, &T) -> bool) {
    let value = v[result];
    v[result] = v[first];
    adjust_heap(v, first, 0, last - first, value, comp);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn std_sort_sorts() {
        let mut s: u64 = 12345;
        for n in [0usize, 1, 2, 5, 16, 17, 40, 300, 1000] {
            let mut v: Vec<(u32, u32)> = (0..n as u32)
                .map(|i| {
                    s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    (((s >> 33) % 7) as u32, i)
                })
                .collect();
            std_sort(&mut v, &|a, b| a.0 < b.0);
            assert!(v.windows(2).all(|w| w[0].0 <= w[1].0));
            let mut ids: Vec<u32> = v.iter().map(|x| x.1).collect();
            ids.sort();
            assert_eq!(ids, (0..n as u32).collect::<Vec<_>>());
        }
    }
}

// ---------------------------------------------------------------------- ops of other lanes

/// `true` when the op table has the op (an op of lane M2-A, for example `dissolve_faces`).
pub fn has_op(name: &str) -> bool {
    crate::bm::names().contains(&name)
}

/// `BMO_op_callf(bm, "dissolve_faces faces=%ff", ...)` through the op table: returns `region.out`.
/// The caller makes sure that `has_op("dissolve_faces")` is true.
pub fn call_dissolve_faces(bm: &mut BMesh, faces: &[u32]) -> Vec<u32> {
    let args = serde_json::json!({ "faces": crate::bm::out_elems("f", faces) });
    match crate::bm::run(bm, "dissolve_faces", &args) {
        Ok(v) => v
            .get("region")
            .and_then(serde_json::Value::as_array)
            .map(|a| a.iter().filter_map(|x| x.get("f").and_then(serde_json::Value::as_u64)).map(|x| x as u32).collect())
            .unwrap_or_default(),
        Err(_) => Vec::new(),
    }
}
