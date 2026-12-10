//! DECIMATE modifier (lane MS-A): a line by line port of Blender 5.2
//! `bmesh/tools/bmesh_decimate_collapse.cc` (`BM_mesh_decimate_collapse`) with
//! `blenlib/intern/quadric.cc` (`BLI_quadric`), and the glue of `modifiers/intern/MOD_decimate.cc`
//! (`modify_mesh`) as the helper bmesh op `_mod_decimate`. UNSUBDIV is in `decimate_unsubdivide.rs`;
//! DISSOLVE calls the M2-A port of `BM_mesh_decimate_dissolve` (`bm::ops_a::decimate_dissolve`).
//!
//! SPDX-License-Identifier: GPL-2.0-or-later (ported from Blender, Copyright Blender Authors).
//!
//! Rules of the port (they keep the results bit-equal to Blender):
//! - Float and double math is in the C order (no fused multiply-add, left to right sums).
//! - The edge heap is the `BLI_heap` port (`bm::heap`); equal costs pop in the Blender order.
//! - Elements are killed and made with the `BLI_mempool` slot order (`bm::mempool`).

use crate::bm::heap::{Heap, HeapNode};
use crate::bm::mesh::*;
use crate::bm::ops_a::{face_triangulate, QuadMethod};
use crate::bm::ops_b::ops_b_kernel::data_interp_from_edges;
use crate::kdtree::KdTree;
use serde_json::{json, Value};

/// `TOPOLOGY_FALLBACK_EPS`.
const TOPOLOGY_FALLBACK_EPS: f32 = 1e-12;
/// `BOUNDARY_PRESERVE_WEIGHT`.
const BOUNDARY_PRESERVE_WEIGHT: f64 = 100.0;
/// `OPTIMIZE_EPS`.
const OPTIMIZE_EPS: f64 = 1e-8;
/// `COST_INVALID`.
const COST_INVALID: f32 = f32::MAX;

const CD_DO_VERT: u8 = 1 << 0;
const CD_DO_EDGE: u8 = 1 << 1;
const CD_DO_LOOP: u8 = 1 << 2;

// ------------------------------------------------------------------------------------------------
// BLI_quadric
// ------------------------------------------------------------------------------------------------

/// `Quadric`: a2, ab, ac, ad, b2, bc, bd, c2, cd, d2.
#[derive(Clone, Copy, Default, Debug)]
pub struct Quadric {
    pub a2: f64,
    pub ab: f64,
    pub ac: f64,
    pub ad: f64,
    pub b2: f64,
    pub bc: f64,
    pub bd: f64,
    pub c2: f64,
    pub cd: f64,
    pub d2: f64,
}

impl Quadric {
    /// `BLI_quadric_from_plane`.
    pub fn from_plane(v: [f64; 4]) -> Quadric {
        Quadric {
            a2: v[0] * v[0],
            b2: v[1] * v[1],
            c2: v[2] * v[2],
            ab: v[0] * v[1],
            ac: v[0] * v[2],
            bc: v[1] * v[2],
            ad: v[0] * v[3],
            bd: v[1] * v[3],
            cd: v[2] * v[3],
            d2: v[3] * v[3],
        }
    }
    fn arr(&self) -> [f64; 10] {
        [self.a2, self.ab, self.ac, self.ad, self.b2, self.bc, self.bd, self.c2, self.cd, self.d2]
    }
    fn from_arr(a: [f64; 10]) -> Quadric {
        Quadric { a2: a[0], ab: a[1], ac: a[2], ad: a[3], b2: a[4], bc: a[5], bd: a[6], c2: a[7], cd: a[8], d2: a[9] }
    }
    /// `BLI_quadric_add_qu_qu` (`a += b`).
    pub fn add(&mut self, b: &Quadric) {
        let (x, y) = (self.arr(), b.arr());
        let mut r = [0f64; 10];
        for i in (0..10).rev() {
            r[i] = x[i] + y[i];
        }
        *self = Quadric::from_arr(r);
    }
    /// `BLI_quadric_add_qu_ququ` (`r = a + b`).
    pub fn sum(a: &Quadric, b: &Quadric) -> Quadric {
        let mut r = *a;
        r.add(b);
        r
    }
    /// `BLI_quadric_mul`.
    pub fn mul(&mut self, scalar: f64) {
        let mut x = self.arr();
        for v in x.iter_mut().rev() {
            *v *= scalar;
        }
        *self = Quadric::from_arr(x);
    }
    /// `BLI_quadric_evaluate`.
    pub fn evaluate(&self, v: [f64; 3]) -> f64 {
        let q = self;
        let v00 = v[0] * v[0];
        let v01 = v[0] * v[1];
        let v02 = v[0] * v[2];
        let v11 = v[1] * v[1];
        let v12 = v[1] * v[2];
        let v22 = v[2] * v[2];
        (q.a2 * v00) + (q.ab * 2.0 * v01) + (q.ac * 2.0 * v02) + (q.ad * 2.0 * v[0])
            + (q.b2 * v11) + (q.bc * 2.0 * v12) + (q.bd * 2.0 * v[1])
            + (q.c2 * v22) + (q.cd * 2.0 * v[2])
            + (q.d2)
    }
    /// `quadric_to_tensor_m3_inverse`: `m[col][row]` as in C.
    fn tensor_m3_inverse(&self, epsilon: f64) -> Option<[[f64; 3]; 3]> {
        let q = self;
        let det = q.a2 * (q.b2 * q.c2 - q.bc * q.bc) - q.ab * (q.ab * q.c2 - q.ac * q.bc) + q.ac * (q.ab * q.bc - q.ac * q.b2);
        if det.abs() > epsilon {
            let invdet = 1.0 / det;
            let mut m = [[0f64; 3]; 3];
            m[0][0] = (q.b2 * q.c2 - q.bc * q.bc) * invdet;
            m[1][0] = (q.bc * q.ac - q.ab * q.c2) * invdet;
            m[2][0] = (q.ab * q.bc - q.b2 * q.ac) * invdet;

            m[0][1] = (q.ac * q.bc - q.ab * q.c2) * invdet;
            m[1][1] = (q.a2 * q.c2 - q.ac * q.ac) * invdet;
            m[2][1] = (q.ab * q.ac - q.a2 * q.bc) * invdet;

            m[0][2] = (q.ab * q.bc - q.ac * q.b2) * invdet;
            m[1][2] = (q.ac * q.ab - q.a2 * q.bc) * invdet;
            m[2][2] = (q.a2 * q.b2 - q.ab * q.ab) * invdet;
            Some(m)
        } else {
            None
        }
    }
    /// `BLI_quadric_optimize`.
    pub fn optimize(&self, epsilon: f64) -> Option<[f64; 3]> {
        let m = self.tensor_m3_inverse(epsilon)?;
        let t = [self.ad, self.bd, self.cd];
        // mul_v3_m3v3_db, then negate_v3_db.
        let r = [
            m[0][0] * t[0] + m[1][0] * t[1] + m[2][0] * t[2],
            m[0][1] * t[0] + m[1][1] * t[1] + m[2][1] * t[2],
            m[0][2] * t[0] + m[1][2] * t[1] + m[2][2] * t[2],
        ];
        Some([-r[0], -r[1], -r[2]])
    }
}

// ------------------------------------------------------------------------------------------------
// BLI math (float, in the C order)
// ------------------------------------------------------------------------------------------------

#[inline]
fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
#[inline]
fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
#[inline]
fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
#[inline]
fn len_sq3(a: [f32; 3]) -> f32 {
    dot3(a, a)
}
#[inline]
fn len_squared_v3v3(a: [f32; 3], b: [f32; 3]) -> f32 {
    len_sq3(sub3(a, b))
}
#[inline]
fn len_v3v3(a: [f32; 3], b: [f32; 3]) -> f32 {
    len_squared_v3v3(a, b).sqrt()
}
#[inline]
fn mid3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1]), 0.5 * (a[2] + b[2])]
}
/// `dot_v3db_v3fl`.
#[inline]
fn dot_db_fl(a: &[f64], b: [f32; 3]) -> f64 {
    a[0] * b[0] as f64 + a[1] * b[1] as f64 + a[2] * b[2] as f64
}
/// `normalize_v3_v3` (float): multiply by `1 / d`.
fn normalize3(a: [f32; 3]) -> [f32; 3] {
    let d = dot3(a, a);
    if d > 1.0e-35 {
        let d = d.sqrt();
        let m = 1.0 / d;
        [a[0] * m, a[1] * m, a[2] * m]
    } else {
        [0.0; 3]
    }
}
/// `normalize_v3_db`: the length before the normalize.
fn normalize3_db(n: &mut [f64]) -> f64 {
    let mut d = n[0] * n[0] + n[1] * n[1] + n[2] * n[2];
    if d > 1.0e-35 {
        d = d.sqrt();
        let mul = 1.0 / d;
        n[0] *= mul;
        n[1] *= mul;
        n[2] *= mul;
    } else {
        n[0] = 0.0;
        n[1] = 0.0;
        n[2] = 0.0;
        d = 0.0;
    }
    d
}
/// `compare_v3v3`.
fn compare_v3v3(a: [f32; 3], b: [f32; 3], limit: f32) -> bool {
    (a[0] - b[0]).abs() <= limit && (a[1] - b[1]).abs() <= limit && (a[2] - b[2]).abs() <= limit
}
/// `line_point_factor_v3`.
fn line_point_factor_v3(p: [f32; 3], l1: [f32; 3], l2: [f32; 3]) -> f32 {
    let u = sub3(l2, l1);
    let h = sub3(p, l1);
    let dot = len_sq3(u);
    if dot > 0.0 {
        dot3(u, h) / dot
    } else {
        0.0
    }
}
/// `interpf`.
fn interpf(target: f32, origin: f32, fac: f32) -> f32 {
    (fac * target) + (1.0 - fac) * origin
}
/// `is_quad_convex_v3`.
pub fn is_quad_convex_v3(v1: [f32; 3], v2: [f32; 3], v3: [f32; 3], v4: [f32; 3]) -> bool {
    let v13 = sub3(v1, v3);
    let v24 = sub3(v2, v4);
    let plane = cross3(v13, v24);
    let eps_sq = 1e-8f32 * 1e-8f32;
    if len_sq3(plane) < eps_sq {
        return false;
    }
    let quad = [v1, v2, v3, v4];
    let mut proj = [[0f32; 3]; 4];
    for i in 0..4 {
        // project_plane_v3_v3v3: madd_v3_v3v3fl(out, p, plane, -mul).
        let mul = dot3(quad[i], plane) / dot3(plane, plane);
        let f = -mul;
        proj[i] = [quad[i][0] + plane[0] * f, quad[i][1] + plane[1] * f, quad[i][2] + plane[2] * f];
    }
    let mut dirs = [[0f32; 3]; 4];
    let mut j = 3;
    for i in 0..4 {
        dirs[i] = sub3(proj[i], proj[j]);
        j = i;
    }
    let sign = |a: [f32; 3], b: [f32; 3]| dot3(plane, cross3(a, b)) > 0.0;
    sign(dirs[0], dirs[1]) && sign(dirs[1], dirs[2]) && sign(dirs[2], dirs[3]) && sign(dirs[3], dirs[0])
}

// ------------------------------------------------------------------------------------------------
// BMesh helpers
// ------------------------------------------------------------------------------------------------

#[inline]
fn vidx(bm: &BMesh, v: u32) -> usize {
    bm.v[v].index as usize
}
#[inline]
fn eidx(bm: &BMesh, e: u32) -> usize {
    bm.e[e].index as usize
}
/// `BM_edge_is_boundary`.
#[inline]
fn edge_is_boundary(bm: &BMesh, e: u32) -> bool {
    let l = bm.e[e].l;
    l != NIL && bm.l[l].radial_next == l
}
/// `BM_edge_is_manifold`.
#[inline]
fn edge_is_manifold(bm: &BMesh, e: u32) -> bool {
    let l = bm.e[e].l;
    l != NIL && bm.l[l].radial_next != l && bm.l[bm.l[l].radial_next].radial_next == l
}
/// `BM_loop_is_manifold`.
#[inline]
fn loop_is_manifold(bm: &BMesh, l: u32) -> bool {
    let r = bm.l[l].radial_next;
    l != r && l == bm.l[r].radial_next
}
/// `BM_edge_loop_pair`.
fn edge_loop_pair(bm: &BMesh, e: u32) -> Option<(u32, u32)> {
    let la = bm.e[e].l;
    if la == NIL {
        return None;
    }
    let lb = bm.l[la].radial_next;
    if la != lb && bm.l[lb].radial_next == la {
        Some((la, lb))
    } else {
        None
    }
}
#[inline]
fn vert_in_edge(bm: &BMesh, e: u32, v: u32) -> bool {
    bm.e[e].v1 == v || bm.e[e].v2 == v
}
/// `BM_edge_share_vert_check`.
fn edge_share_vert_check(bm: &BMesh, a: u32, b: u32) -> bool {
    let (a1, a2, b1, b2) = (bm.e[a].v1, bm.e[a].v2, bm.e[b].v1, bm.e[b].v2);
    a1 == b1 || a1 == b2 || a2 == b1 || a2 == b2
}
/// `BM_vert_splice`: the edges of `v_src` go to `v_dst`, then `v_src` is killed.
fn vert_splice(bm: &mut BMesh, v_dst: u32, v_src: u32) -> bool {
    if v_src == v_dst {
        return false;
    }
    loop {
        let e = bm.v[v_src].e;
        if e == NIL {
            break;
        }
        bm.edge_vert_swap(e, v_dst, v_src);
    }
    bm.vert_kill(v_src);
    true
}
/// `BLI_heap_insert_or_update`.
fn heap_insert_or_update(heap: &mut Heap<u32>, node: &mut Option<HeapNode>, value: f32, e: u32) {
    match *node {
        None => *node = Some(heap.insert(value, e)),
        Some(n) => heap.value_update(n, value),
    }
}

// ------------------------------------------------------------------------------------------------
// CustomData: CustomData_data_equals and CustomData_bmesh_interp_n of the layers with math
// ------------------------------------------------------------------------------------------------

/// `typeInfo->equal` of a layer with math (`layerEqual_propfloat2`, `layerEqual_propcol`,
/// `layerEqual_mloopcol`).
fn cd_equal(t: CdType, a: &[u32], b: &[u32]) -> bool {
    match t {
        CdType::Float2 => {
            let dx = f32::from_bits(a[0]) - f32::from_bits(b[0]);
            let dy = f32::from_bits(a[1]) - f32::from_bits(b[1]);
            dx * dx + dy * dy < 0.00001
        }
        CdType::Color => {
            let mut tot = 0f32;
            for i in 0..4 {
                let c = f32::from_bits(a[i]) - f32::from_bits(b[i]);
                tot += c * c;
            }
            tot < 0.001
        }
        CdType::ByteColor => {
            let c = |i: usize| (a[i] as i32 - b[i] as i32) as f32;
            let (r, g, bb, al) = (c(0), c(1), c(2), c(3));
            r * r + g * g + bb * bb + al * al < 0.001
        }
        _ => a == b,
    }
}

/// `typeInfo->interp` of a layer with math, two sources.
fn cd_interp2(t: CdType, s0: &[u32], s1: &[u32], w: [f32; 2]) -> Vec<u32> {
    match t {
        CdType::ByteColor => (0..s0.len())
            .map(|k| {
                let mut acc = 0f32;
                acc += s0[k] as f32 * w[0];
                acc += s1[k] as f32 * w[1];
                round_fl_to_uchar_clamp(acc) as u32
            })
            .collect(),
        _ => (0..s0.len())
            .map(|k| {
                let mut acc = 0f32;
                acc += f32::from_bits(s0[k]) * w[0];
                acc += f32::from_bits(s1[k]) * w[1];
                acc.to_bits()
            })
            .collect(),
    }
}

/// `CustomData_has_interp` for the vertex or edge data of the BMesh.
fn cd_has_interp(cd: &CustomData) -> bool {
    cd.dvert.is_some() || cd.layers.iter().any(|l| l.role.cd_type() != CdType::NoInterp)
}

// ------------------------------------------------------------------------------------------------
// Quadrics and costs
// ------------------------------------------------------------------------------------------------

/// `bm_decim_build_quadrics`.
fn build_quadrics(bm: &BMesh, vquadrics: &mut [Quadric]) {
    let mut it = bm.iter_f();
    while let Some(f) = bm.step_f(&mut it) {
        let center = bm.face_calc_center_median(f);
        let no = bm.f[f].no;
        let mut plane = [no[0] as f64, no[1] as f64, no[2] as f64, 0.0];
        plane[3] = -dot_db_fl(&plane, center);
        let q = Quadric::from_plane(plane);
        let l_first = bm.f[f].l_first;
        let mut l = l_first;
        loop {
            let i = vidx(bm, bm.l[l].v);
            vquadrics[i].add(&q);
            l = bm.l[l].next;
            if l == l_first {
                break;
            }
        }
    }
    let mut it = bm.iter_e();
    while let Some(e) = bm.step_e(&mut it) {
        if edge_is_boundary(bm, e) {
            let (v1, v2) = (bm.e[e].v1, bm.e[e].v2);
            let edge_vector = sub3(bm.v[v2].co, bm.v[v1].co);
            let f = bm.l[bm.e[e].l].f;
            let edge_plane = cross3(edge_vector, bm.f[f].no);
            let mut p = [edge_plane[0] as f64, edge_plane[1] as f64, edge_plane[2] as f64, 0.0];
            if normalize3_db(&mut p[..3]) > f32::EPSILON as f64 {
                let center = mid3(bm.v[v1].co, bm.v[v2].co);
                p[3] = -dot_db_fl(&p, center);
                let mut q = Quadric::from_plane(p);
                q.mul(BOUNDARY_PRESERVE_WEIGHT);
                vquadrics[vidx(bm, v1)].add(&q);
                vquadrics[vidx(bm, v2)].add(&q);
            }
        }
    }
}

/// `bm_decim_calc_target_co_db`.
fn calc_target_co_db(bm: &BMesh, e: u32, vquadrics: &[Quadric]) -> [f64; 3] {
    let (v1, v2) = (bm.e[e].v1, bm.e[e].v2);
    let q = Quadric::sum(&vquadrics[vidx(bm, v1)], &vquadrics[vidx(bm, v2)]);
    if let Some(co) = q.optimize(OPTIMIZE_EPS) {
        return co;
    }
    let (a, b) = (bm.v[v1].co, bm.v[v2].co);
    [0.5 * (a[0] as f64 + b[0] as f64), 0.5 * (a[1] as f64 + b[1] as f64), 0.5 * (a[2] as f64 + b[2] as f64)]
}

/// `bm_decim_calc_target_co_fl`.
fn calc_target_co_fl(bm: &BMesh, e: u32, vquadrics: &[Quadric]) -> [f32; 3] {
    let c = calc_target_co_db(bm, e, vquadrics);
    [c[0] as f32, c[1] as f32, c[2] as f32]
}

/// `bm_edge_collapse_is_degenerate_flip`.
fn is_degenerate_flip(bm: &BMesh, e: u32, optimize_co: [f32; 3]) -> bool {
    for v in [bm.e[e].v1, bm.e[e].v2] {
        for l in bm.vert_loops(v) {
            let lp = bm.l[l].prev;
            if bm.l[l].e != e && bm.l[lp].e != e {
                let co_prev = bm.v[bm.l[lp].v].co;
                let co_next = bm.v[bm.l[bm.l[l].next].v].co;
                let vec_other = sub3(co_prev, co_next);
                let vec_exist = sub3(co_prev, bm.v[v].co);
                let vec_optim = sub3(co_prev, optimize_co);
                let cross_exist = cross3(vec_other, vec_exist);
                let cross_optim = cross3(vec_other, vec_optim);
                if dot3(cross_exist, cross_optim) <= (len_sq3(cross_exist) + len_sq3(cross_optim)) * 0.01 {
                    return true;
                }
            }
        }
    }
    false
}

/// `bm_decim_build_edge_cost_single_squared__topology`.
fn cost_topology_squared(bm: &BMesh, e: u32) -> f32 {
    let (v1, v2) = (bm.e[e].v1, bm.e[e].v2);
    dot3(bm.v[v1].no, bm.v[v2].no).abs() / (-len_squared_v3v3(bm.v[v1].co, bm.v[v2].co)).min_ff(-f32::EPSILON)
}

/// `bm_decim_build_edge_cost_single__topology`.
fn cost_topology(bm: &BMesh, e: u32) -> f32 {
    let (v1, v2) = (bm.e[e].v1, bm.e[e].v2);
    dot3(bm.v[v1].no, bm.v[v2].no).abs() / (-len_v3v3(bm.v[v1].co, bm.v[v2].co)).min_ff(-f32::EPSILON)
}

/// `min_ff` (`a < b ? a : b`): Rust `f32::min` differs only for NaN.
trait MinFf {
    fn min_ff(self, b: f32) -> f32;
}
impl MinFf for f32 {
    fn min_ff(self, b: f32) -> f32 {
        if self < b {
            self
        } else {
            b
        }
    }
}

struct Ctx<'a> {
    vquadrics: Vec<Quadric>,
    vweights: Option<&'a mut [f32]>,
    vweight_factor: f32,
    eheap: Heap<u32>,
    eheap_table: Vec<Option<HeapNode>>,
    edge_symmetry_map: Option<Vec<i32>>,
    customdata_flag: u8,
}

/// `bm_decim_build_edge_cost_single`.
fn build_edge_cost_single(bm: &BMesh, e: u32, c: &mut Ctx) {
    let ei = eidx(bm, e);
    let (v1, v2) = (bm.e[e].v1, bm.e[e].v2);
    let (i1, i2) = (vidx(bm, v1), vidx(bm, v2));
    let clear = |c: &mut Ctx| {
        if let Some(n) = c.eheap_table[ei] {
            c.eheap.remove(n);
        }
        c.eheap_table[ei] = None;
    };
    if c.vweights.as_ref().is_some_and(|w| w[i1] == 0.0 || w[i2] == 0.0) {
        return clear(c);
    }
    let l = bm.e[e].l;
    if edge_is_boundary(bm, e) {
        if bm.f[bm.l[l].f].len != 3 {
            return clear(c);
        }
    } else if edge_is_manifold(bm, e) {
        if !(bm.f[bm.l[l].f].len == 3 && bm.f[bm.l[bm.l[l].radial_next].f].len == 3) {
            return clear(c);
        }
    } else {
        return clear(c);
    }
    let mut cost: f32 = {
        let optimize_co = calc_target_co_db(bm, e, &c.vquadrics);
        let q1 = &c.vquadrics[i1];
        let q2 = &c.vquadrics[i2];
        (q1.evaluate(optimize_co) + q2.evaluate(optimize_co)) as f32
    };
    cost = cost.abs();
    if cost < TOPOLOGY_FALLBACK_EPS {
        match &c.vweights {
            None => {
                cost = cost_topology_squared(bm, e) - cost;
            }
            Some(w) => {
                let e_weight = w[i1] + w[i2];
                cost = cost_topology(bm, e) - cost;
                if e_weight != 0.0 {
                    cost *= 1.0 + (e_weight * c.vweight_factor);
                }
            }
        }
    } else if let Some(w) = &c.vweights {
        let e_weight = 2.0 - (w[i1] + w[i2]);
        if e_weight != 0.0 {
            cost += len_v3v3(bm.v[v1].co, bm.v[v2].co) * (e_weight * c.vweight_factor);
        }
    }
    let mut node = c.eheap_table[ei];
    heap_insert_or_update(&mut c.eheap, &mut node, cost, e);
    c.eheap_table[ei] = node;
}

/// `bm_decim_invalid_edge_cost_single`.
fn invalid_edge_cost_single(bm: &BMesh, e: u32, c: &mut Ctx) {
    let ei = eidx(bm, e);
    debug_assert!(c.eheap_table[ei].is_none());
    c.eheap_table[ei] = Some(c.eheap.insert(COST_INVALID, e));
}

/// `bm_decim_build_edge_cost`.
fn build_edge_cost(bm: &mut BMesh, c: &mut Ctx) {
    let mut i = 0;
    let mut it = bm.iter_e();
    while let Some(e) = bm.step_e(&mut it) {
        bm.e[e].index = i as i32;
        c.eheap_table[i] = None;
        build_edge_cost_single(bm, e, c);
        i += 1;
    }
    bm.index_dirty &= !DIRTY_EDGE;
}

// ------------------------------------------------------------------------------------------------
// Symmetry
// ------------------------------------------------------------------------------------------------

/// `bm_edge_symmetry_map`.
fn edge_symmetry_map(bm: &BMesh, axis: usize, limit: f32) -> Vec<i32> {
    let limit_sq = limit * limit;
    let edges = bm.edges();
    let mut tree = KdTree::new(edges.len());
    let mut map = vec![-1i32; edges.len()];
    for (i, &e) in edges.iter().enumerate() {
        tree.insert(i as i32, mid3(bm.v[bm.e[e].v1].co, bm.v[bm.e[e].v2].co));
    }
    tree.balance();
    for (i, &e) in edges.iter().enumerate() {
        if map[i] != -1 {
            continue;
        }
        let (c1, c2) = (bm.v[bm.e[e].v1].co, bm.v[bm.e[e].v2].co);
        let mut co = mid3(c1, c2);
        co[axis] *= -1.0;
        let mut e_v1_co = c1;
        let mut e_v2_co = c2;
        e_v1_co[axis] *= -1.0;
        e_v2_co[axis] *= -1.0;
        let e_dir = sub3(e_v2_co, e_v1_co);
        let mut found = -1i32;
        tree.range_cb(co, limit, |index, _co, _d| {
            let eo = edges[index as usize];
            let (o1, o2) = (bm.v[bm.e[eo].v1].co, bm.v[bm.e[eo].v2].co);
            let e_other_dir = sub3(o2, o1);
            if dot3(e_other_dir, e_dir) > 0.0 {
                if len_squared_v3v3(e_v1_co, o1) > limit_sq || len_squared_v3v3(e_v2_co, o2) > limit_sq {
                    return true;
                }
            } else if len_squared_v3v3(e_v1_co, o2) > limit_sq || len_squared_v3v3(e_v2_co, o1) > limit_sq {
                return true;
            }
            found = index;
            false
        });
        if found != -1 {
            map[i] = found;
            map[found as usize] = i as i32;
        }
    }
    map
}

// ------------------------------------------------------------------------------------------------
// Temporary triangulation
// ------------------------------------------------------------------------------------------------

/// `bm_face_triangulate`. `faces_double` is the `LinkNode` list (head first).
fn face_triangulate_tmp(bm: &mut BMesh, f_base: u32, faces_double: &mut Vec<u32>, edges_tri_tot: &mut usize) -> bool {
    let f_index = bm.f[f_base].index;
    let edges_old: Vec<u32> = bm.face_edges(f_base);
    let (faces_new, doubles) = face_triangulate(bm, f_base, QuadMethod::Beauty, true, false);
    // BLI_linklist_prepend for each double: the newest is the head.
    faces_double.splice(0..0, doubles);
    // `r_edges_new` of BM_face_triangulate: the edges that had no loop when a new triangle used
    // them first. After the call these are the edges of the new triangles (not edges of the old
    // face) whose loops are all in the new triangles.
    let mut tris = faces_new.clone();
    tris.push(f_base);
    let mut edges_new: Vec<u32> = Vec::new();
    for &t in &tris {
        for e in bm.face_edges(t) {
            if edges_old.contains(&e) || edges_new.contains(&e) {
                continue;
            }
            if bm.edge_loops(e).iter().all(|&l| tris.contains(&bm.l[l].f)) {
                edges_new.push(e);
            }
        }
    }
    let mut has_cut = false;
    for &e in &edges_new {
        let l_first = bm.e[e].l;
        let mut l = l_first;
        loop {
            bm.l[l].index = f_index;
            has_cut = true;
            l = bm.l[l].radial_next;
            if l == l_first {
                break;
            }
        }
    }
    for &f in &faces_new {
        bm.face_normal_update(f);
    }
    *edges_tri_tot += edges_new.len();
    has_cut
}

/// `bm_decim_triangulate_begin`.
fn triangulate_begin(bm: &mut BMesh, edges_tri_tot: &mut usize) -> bool {
    let mut has_cut = false;
    for f in bm.faces() {
        for l in bm.face_loops(f) {
            bm.l[l].index = -1;
        }
    }
    bm.index_dirty |= DIRTY_LOOP;
    let mut faces_double: Vec<u32> = Vec::new();
    let mut it = bm.iter_f();
    while let Some(f) = bm.step_f(&mut it) {
        if bm.f[f].len > 3 {
            has_cut |= face_triangulate_tmp(bm, f, &mut faces_double, edges_tri_tot);
        }
    }
    for f in faces_double {
        bm.face_kill(f);
    }
    if has_cut {
        bm.index_ensure(DIRTY_EDGE | DIRTY_FACE);
    }
    has_cut
}

/// `bm_decim_triangulate_end`.
fn triangulate_end(bm: &mut BMesh, edges_tri_tot: usize) {
    let cap = edges_tri_tot.min(bm.totedge());
    let mut edges_tri: Vec<u32> = Vec::with_capacity(cap);
    let mut it = bm.iter_e();
    while let Some(e) = bm.step_e(&mut it) {
        let Some((l_a, l_b)) = edge_loop_pair(bm, e) else { continue };
        let l_a_index = bm.l[l_a].index;
        if l_a_index == -1 {
            continue;
        }
        let l_b_index = bm.l[l_b].index;
        if l_a_index != l_b_index || bm.l[l_a].v == bm.l[l_b].v {
            continue;
        }
        let can_loop_merge = |l: u32| {
            let r = bm.l[l].radial_next;
            loop_is_manifold(bm, l) && bm.l[l].v != bm.l[r].v && l_a_index == bm.l[l].index && l_a_index == bm.l[r].index
        };
        let (fa, fb) = (bm.l[l_a].f, bm.l[l_b].f);
        if bm.f[fa].len == 3
            && bm.f[fb].len == 3
            && !can_loop_merge(bm.l[l_a].next)
            && !can_loop_merge(bm.l[l_a].prev)
            && !can_loop_merge(bm.l[l_b].next)
            && !can_loop_merge(bm.l[l_b].prev)
        {
            let (v1, v2) = (bm.e[e].v1, bm.e[e].v2);
            let other = |l: u32| {
                let nv = bm.l[bm.l[l].next].v;
                if vert_in_edge(bm, e, nv) {
                    bm.l[bm.l[l].prev].v
                } else {
                    nv
                }
            };
            let vquad = [v1, other(l_a), v2, other(l_b)];
            let co = |v: u32| bm.v[v].co;
            if !is_quad_convex_v3(co(vquad[0]), co(vquad[1]), co(vquad[2]), co(vquad[3])) {
                continue;
            }
        }
        if edges_tri.len() < cap {
            edges_tri.push(e);
        }
    }
    for e in edges_tri {
        if let Some((l_a, l_b)) = edge_loop_pair(bm, e) {
            let f_array = [bm.l[l_a].f, bm.l[l_b].f];
            let (f_join, f_double) = bm.faces_join_ex(&f_array, false, true);
            if f_double != NIL && f_join != NIL {
                bm.face_kill(f_join);
            }
            if bm.e[e].l == NIL {
                bm.edge_kill(e);
            }
        }
    }
}

// ------------------------------------------------------------------------------------------------
// Edge collapse
// ------------------------------------------------------------------------------------------------

/// `bm_edge_collapse_loop_customdata`.
fn edge_collapse_loop_customdata(bm: &mut BMesh, l: u32, v_clear: u32, customdata_fac: f32) {
    let math: Vec<usize> = bm.ldata.math_layers();
    let is_manifold = edge_is_manifold(bm, bm.l[l].e);
    let (l_clear, l_other) = if bm.l[l].v == v_clear { (l, bm.l[l].next) } else { (bm.l[l].next, l) };
    for side in 0..2 {
        let f_exit = if is_manifold { bm.l[bm.l[l].radial_next].f } else { NIL };
        let mut e_prev = bm.l[l].e;
        let (l_first, src, w) = if side == 0 {
            (l_clear, [l_clear, l_other], [customdata_fac, 1.0 - customdata_fac])
        } else {
            (l_other, [l_other, l_clear], [1.0 - customdata_fac, customdata_fac])
        };
        let mut l_iter = l_first;
        loop {
            match bm.vert_step_fan_loop(l_iter, &mut e_prev) {
                Some(x) if x != l_first => l_iter = x,
                _ => break,
            }
            if f_exit != NIL && f_exit == bm.l[l_iter].f {
                break;
            }
            for &i in &math {
                let layer = &bm.ldata.layers[i];
                let t = layer.role.cd_type();
                if cd_equal(t, layer.get(src[0]), layer.get(l_iter)) {
                    let out = cd_interp2(t, layer.get(src[0]), layer.get(src[1]), w);
                    bm.ldata.layers[i].set(l_iter, &out);
                }
            }
        }
    }
}

/// `bm_edge_tag_enable` / `bm_edge_tag_disable`.
fn edge_tag_set(bm: &mut BMesh, e: u32, on: bool) {
    let set = |h: &mut u8| {
        if on {
            *h |= TAG
        } else {
            *h &= !TAG
        }
    };
    let (v1, v2) = (bm.e[e].v1, bm.e[e].v2);
    set(&mut bm.v[v1].hflag);
    set(&mut bm.v[v2].hflag);
    let l = bm.e[e].l;
    if l != NIL {
        let f = bm.l[l].f;
        set(&mut bm.f[f].hflag);
        let r = bm.l[l].radial_next;
        if l != r {
            let fr = bm.l[r].f;
            set(&mut bm.f[fr].hflag);
        }
    }
}

/// `bm_edge_tag_test`.
fn edge_tag_test(bm: &BMesh, e: u32) -> bool {
    let (v1, v2) = (bm.e[e].v1, bm.e[e].v2);
    let l = bm.e[e].l;
    bm.v[v1].hflag & TAG != 0
        || bm.v[v2].hflag & TAG != 0
        || (l != NIL && (bm.f[bm.l[l].f].hflag & TAG != 0 || (l != bm.l[l].radial_next && bm.f[bm.l[bm.l[l].radial_next].f].hflag & TAG != 0)))
}

/// `bm_edge_is_manifold_or_boundary` (takes the edge's loop).
fn is_manifold_or_boundary(bm: &BMesh, l: u32) -> bool {
    l != NIL && bm.l[bm.l[l].radial_next].radial_next == l
}

/// `bm_edge_collapse_is_degenerate_topology`.
fn is_degenerate_topology(bm: &mut BMesh, e_first: u32) -> bool {
    let (v1, v2) = (bm.e[e_first].v1, bm.e[e_first].v2);
    for v in [v1, v2] {
        let mut e_iter = e_first;
        loop {
            if !is_manifold_or_boundary(bm, bm.e[e_iter].l) {
                return true;
            }
            edge_tag_set(bm, e_iter, false);
            e_iter = bm.disk_edge_next(e_iter, v);
            if e_iter == e_first {
                break;
            }
        }
    }
    let mut e_iter = e_first;
    loop {
        edge_tag_set(bm, e_iter, true);
        e_iter = bm.disk_edge_next(e_iter, v1);
        if e_iter == e_first {
            break;
        }
    }
    {
        let l_radial = bm.e[e_first].l;
        let clear_tri = |bm: &mut BMesh, l_face: u32| {
            let f = bm.l[l_face].f;
            bm.f[f].hflag &= !TAG;
            let a = bm.l[l_face].v;
            let n = bm.l[l_face].next;
            let b = bm.l[n].v;
            let c = bm.l[bm.l[n].next].v;
            bm.v[a].hflag &= !TAG;
            bm.v[b].hflag &= !TAG;
            bm.v[c].hflag &= !TAG;
        };
        clear_tri(bm, l_radial);
        let l_face = bm.l[l_radial].radial_next;
        if l_radial != l_face {
            clear_tri(bm, l_face);
        }
    }
    let mut e_iter = e_first;
    loop {
        if edge_tag_test(bm, e_iter) {
            return true;
        }
        e_iter = bm.disk_edge_next(e_iter, v2);
        if e_iter == e_first {
            break;
        }
    }
    false
}

/// `bm_edge_collapse`: returns the indices of the edges that it removes besides `e_clear`.
fn edge_collapse(bm: &mut BMesh, e_clear: u32, v_clear: u32, sym: &mut Option<Vec<i32>>, customdata_flag: u8, customdata_fac: f32) -> Option<[i32; 2]> {
    let v_other = bm.edge_other_vert(e_clear, v_clear);
    // Keep 'v_clear' 0th.
    let other_pair = |bm: &BMesh, l: u32| {
        let pe = bm.l[bm.l[l].prev].e;
        let ne = bm.l[bm.l[l].next].e;
        if vert_in_edge(bm, pe, v_clear) {
            [pe, ne]
        } else {
            [ne, pe]
        }
    };
    if edge_is_manifold(bm, e_clear) {
        let (l_a, l_b) = edge_loop_pair(bm, e_clear)?;
        let e_a_other = other_pair(bm, l_a);
        let e_b_other = other_pair(bm, l_b);
        if e_a_other[0] == e_b_other[0] || e_a_other[0] == e_b_other[1] || e_a_other[1] == e_b_other[0] || e_a_other[1] == e_b_other[1] {
            return None;
        }
        let r = [bm.e[e_a_other[0]].index, bm.e[e_b_other[0]].index];
        if customdata_flag & CD_DO_VERT != 0 {
            bm.data_interp_from_verts(v_other, v_clear, v_other, customdata_fac);
        }
        if customdata_flag & CD_DO_EDGE != 0 {
            data_interp_from_edges(bm, e_a_other[1], e_a_other[0], e_a_other[1], customdata_fac);
            data_interp_from_edges(bm, e_b_other[1], e_b_other[0], e_b_other[1], customdata_fac);
        }
        if customdata_flag & CD_DO_LOOP != 0 {
            let l = bm.e[e_clear].l;
            edge_collapse_loop_customdata(bm, l, v_clear, customdata_fac);
            let l = bm.l[bm.e[e_clear].l].radial_next;
            edge_collapse_loop_customdata(bm, l, v_clear, customdata_fac);
        }
        bm.edge_kill(e_clear);
        let h = bm.v[v_clear].hflag;
        bm.v[v_other].hflag |= h;
        vert_splice(bm, v_other, v_clear);
        let h = bm.e[e_a_other[0]].hflag;
        bm.e[e_a_other[1]].hflag |= h;
        let h = bm.e[e_b_other[0]].hflag;
        bm.e[e_b_other[1]].hflag |= h;
        bm.edge_splice(e_a_other[1], e_a_other[0]);
        bm.edge_splice(e_b_other[1], e_b_other[0]);
        if let Some(map) = sym {
            if map[r[0] as usize] != -1 {
                let m = map[r[0] as usize] as usize;
                map[m] = bm.e[e_a_other[1]].index;
            }
            if map[r[1] as usize] != -1 {
                let m = map[r[1] as usize] as usize;
                map[m] = bm.e[e_b_other[1]].index;
            }
        }
        return Some(r);
    }
    if edge_is_boundary(bm, e_clear) {
        let l_a = bm.e[e_clear].l;
        let e_a_other = other_pair(bm, l_a);
        let r = [bm.e[e_a_other[0]].index, -1];
        if customdata_flag & CD_DO_VERT != 0 {
            bm.data_interp_from_verts(v_other, v_clear, v_other, customdata_fac);
        }
        if customdata_flag & CD_DO_EDGE != 0 {
            data_interp_from_edges(bm, e_a_other[1], e_a_other[0], e_a_other[1], customdata_fac);
        }
        if customdata_flag & CD_DO_LOOP != 0 {
            let l = bm.e[e_clear].l;
            edge_collapse_loop_customdata(bm, l, v_clear, customdata_fac);
        }
        bm.edge_kill(e_clear);
        let h = bm.v[v_clear].hflag;
        bm.v[v_other].hflag |= h;
        vert_splice(bm, v_other, v_clear);
        let h = bm.e[e_a_other[0]].hflag;
        bm.e[e_a_other[1]].hflag |= h;
        bm.edge_splice(e_a_other[1], e_a_other[0]);
        if let Some(map) = sym
            && map[r[0] as usize] != -1
        {
            let m = map[r[0] as usize] as usize;
            map[m] = bm.e[e_a_other[1]].index;
        }
        return Some(r);
    }
    None
}

/// `bm_decim_edge_collapse`: collapse `e` and remove `e->v2`. With `optimize_co_calc` false the
/// caller gives `optimize_co` and did the degenerate checks.
fn decim_edge_collapse(bm: &mut BMesh, e: u32, c: &mut Ctx, optimize_co: &mut [f32; 3], optimize_co_calc: bool) -> bool {
    let v_other = bm.e[e].v1;
    let v_clear = bm.e[e].v2;
    let v_other_index = vidx(bm, v_other);
    let v_clear_index = vidx(bm, v_clear);
    let v_clear_no = bm.v[v_clear].no;

    if optimize_co_calc {
        if is_degenerate_topology(bm, e) {
            invalid_edge_cost_single(bm, e, c);
            return false;
        }
        *optimize_co = calc_target_co_fl(bm, e, &c.vquadrics);
        if is_degenerate_flip(bm, e, *optimize_co) {
            invalid_edge_cost_single(bm, e, c);
            return false;
        }
    }

    let (co1, co2) = (bm.v[v_other].co, bm.v[v_clear].co);
    let customdata_fac = if !compare_v3v3(co1, co2, f32::EPSILON) { line_point_factor_v3(*optimize_co, co1, co2) } else { 0.5 };

    let Some(e_clear_other) = edge_collapse(bm, e, v_clear, &mut c.edge_symmetry_map, c.customdata_flag, customdata_fac) else {
        invalid_edge_cost_single(bm, e, c);
        return false;
    };

    if let Some(w) = c.vweights.as_deref_mut() {
        let v = interpf(w[v_other_index], w[v_clear_index], customdata_fac).clamp(0.0, 1.0);
        w[v_other_index] = v;
    }
    bm.v[v_other].co = *optimize_co;
    for i in e_clear_other {
        if i != -1
            && let Some(n) = c.eheap_table[i as usize]
        {
            c.eheap.remove(n);
            c.eheap_table[i as usize] = None;
        }
    }
    let qc = c.vquadrics[v_clear_index];
    c.vquadrics[v_other_index].add(&qc);

    // USE_VERT_NORMAL_INTERP: interp_v3_v3v3, then normalize_v3.
    let a = bm.v[v_other].no;
    let t = customdata_fac;
    let s = 1.0 - t;
    let n = [s * a[0] + t * v_clear_no[0], s * a[1] + t * v_clear_no[1], s * a[2] + t * v_clear_no[2]];
    bm.v[v_other].no = normalize3(n);

    let e_first = bm.v[v_other].e;
    if e_first != NIL {
        let mut e_iter = e_first;
        loop {
            build_edge_cost_single(bm, e_iter, c);
            e_iter = bm.disk_edge_next(e_iter, v_other);
            if e_iter == e_first {
                break;
            }
        }
    }
    for l in bm.vert_loops(v_other) {
        let f = bm.l[l].f;
        if bm.f[f].len == 3 {
            let lv = bm.l[l].v;
            let pe = bm.l[bm.l[l].prev].e;
            let e_outer = if vert_in_edge(bm, pe, lv) { bm.l[bm.l[l].next].e } else { pe };
            build_edge_cost_single(bm, e_outer, c);
        }
    }
    true
}

/// `BM_mesh_decimate_collapse`. `vweights` is indexed by the vertex index (the mesh vertex
/// order); it is changed in place.
pub fn mesh_decimate_collapse(bm: &mut BMesh, factor: f32, vweights: Option<&mut [f32]>, vweight_factor: f32, do_triangulate: bool, symmetry_axis: i32, symmetry_eps: f32) {
    let use_symmetry = symmetry_axis != -1;
    let mut edges_tri_tot = 0usize;
    let use_triangulate = triangulate_begin(bm, &mut edges_tri_tot);

    bm.index_ensure(DIRTY_EDGE);

    let totedge = bm.totedge();
    let mut c = Ctx {
        vquadrics: vec![Quadric::default(); bm.totvert()],
        vweights,
        vweight_factor,
        eheap: Heap::new(),
        eheap_table: vec![None; totedge],
        edge_symmetry_map: None,
        customdata_flag: 0,
    };
    // The vertex index of the conversion (BM_mesh_bm_from_me) indexes the quadrics.
    let maxv = bm.verts().iter().map(|&v| bm.v[v].index).max().unwrap_or(-1);
    if maxv as usize + 1 > c.vquadrics.len() {
        c.vquadrics.resize(maxv as usize + 1, Quadric::default());
    }
    build_quadrics(bm, &mut c.vquadrics);
    build_edge_cost(bm, &mut c);

    let face_tot_target = (bm.totface() as i32 as f32 * factor) as i32;
    bm.index_dirty |= DIRTY_VERT | DIRTY_EDGE | DIRTY_LOOP | DIRTY_FACE;

    if use_symmetry {
        c.edge_symmetry_map = Some(edge_symmetry_map(bm, symmetry_axis as usize, symmetry_eps));
    }
    if cd_has_interp(&bm.vdata) {
        c.customdata_flag |= CD_DO_VERT;
    }
    if cd_has_interp(&bm.edata) {
        c.customdata_flag |= CD_DO_EDGE;
    }
    if !bm.ldata.math_layers().is_empty() {
        c.customdata_flag |= CD_DO_LOOP;
    }

    let more = |bm: &BMesh, c: &Ctx| (bm.totface() as i32) > face_tot_target && !c.eheap.is_empty() && c.eheap.top_value() != COST_INVALID;
    if !use_symmetry {
        while more(bm, &c) {
            let e = c.eheap.pop_min();
            let ei = eidx(bm, e);
            c.eheap_table[ei] = None;
            let mut optimize_co = [0f32; 3];
            decim_edge_collapse(bm, e, &mut c, &mut optimize_co, true);
        }
    } else {
        let axis = symmetry_axis as usize;
        'main: while more(bm, &c) {
            let e = c.eheap.pop_min();
            let e_index = eidx(bm, e);
            let e_index_mirr = c.edge_symmetry_map.as_ref().unwrap()[e_index];
            let mut e_mirr = NIL;
            let mut optimize_co: [f32; 3];
            let mut e_invalidate = 0u8;
            c.eheap_table[e_index] = None;

            'body: {
                if e_index_mirr != -1 {
                    if e_index_mirr as usize == e_index {
                        // pass
                    } else if let Some(n) = c.eheap_table[e_index_mirr as usize] {
                        e_mirr = c.eheap.node_ptr(n);
                        if edge_share_vert_check(bm, e, e_mirr) {
                            break 'body;
                        }
                    } else {
                        e_invalidate |= 1;
                        break 'body;
                    }
                }
                {
                    let ok_a = !is_degenerate_topology(bm, e);
                    let ok_b = if e_mirr != NIL { !is_degenerate_topology(bm, e_mirr) } else { true };
                    if !ok_a || !ok_b {
                        e_invalidate |= 1 | if e_mirr != NIL { 2 } else { 0 };
                        break 'body;
                    }
                    optimize_co = calc_target_co_fl(bm, e, &c.vquadrics);
                    if e_index_mirr as usize == e_index && e_index_mirr != -1 {
                        optimize_co[axis] = 0.0;
                    }
                    if is_degenerate_flip(bm, e, optimize_co) {
                        e_invalidate |= 1 | if e_mirr != NIL { 2 } else { 0 };
                        break 'body;
                    }
                }
                if decim_edge_collapse(bm, e, &mut c, &mut optimize_co, false) {
                    if e_mirr != NIL
                        && let Some(n) = c.eheap_table[e_index_mirr as usize]
                    {
                        c.eheap.remove(n);
                        c.eheap_table[e_index_mirr as usize] = None;
                        optimize_co[axis] *= -1.0;
                        decim_edge_collapse(bm, e_mirr, &mut c, &mut optimize_co, false);
                    }
                } else if e_mirr != NIL && c.eheap_table[e_index_mirr as usize].is_some() {
                    e_invalidate |= 2;
                    break 'body;
                }
                continue 'main;
            }
            // invalidate:
            if e_invalidate & 1 != 0 {
                invalid_edge_cost_single(bm, e, &mut c);
            }
            if e_invalidate & 2 != 0 {
                let mi = e_index_mirr as usize;
                if let Some(n) = c.eheap_table[mi] {
                    c.eheap.remove(n);
                }
                c.eheap_table[mi] = None;
                invalid_edge_cost_single(bm, e_mirr, &mut c);
            }
        }
    }

    if !do_triangulate && use_triangulate {
        triangulate_end(bm, edges_tri_tot);
    }
}

// ------------------------------------------------------------------------------------------------
// MOD_decimate.cc glue: the helper op `_mod_decimate`
// ------------------------------------------------------------------------------------------------

/// `_mod_decimate`: the Decimate modifier (`MOD_decimate.cc` `modify_mesh`) on a BMesh that the
/// caller made from the input mesh (`BKE_mesh_to_bmesh_ex`, face and vertex normals on). The
/// caller does the early returns (ratio 1, iterations 0, angle_limit 0, 3 faces or less) and
/// finds the vertex group, as `modify_mesh` does.
///
/// Arguments: `decimate_type` COLLAPSE | UNSUBDIV | DISSOLVE; COLLAPSE: `ratio`,
/// `use_collapse_triangulate`, `use_symmetry`, `symmetry_axis` (X, Y, Z), `vweights` (the group
/// weight of each vertex, or null), `invert_vertex_group`, `vertex_group_factor`; UNSUBDIV: `iterations`; DISSOLVE: `angle_limit`,
/// `use_dissolve_boundaries`, `delimit` (int bit mask). Result: `{"face_count": n}`.
pub fn op_mod_decimate(bm: &mut BMesh, args: &Value) -> Result<Value, String> {
    let ty = args.get("decimate_type").and_then(Value::as_str).unwrap_or("COLLAPSE");
    let f = |k: &str, d: f64| args.get(k).and_then(Value::as_f64).unwrap_or(d);
    let b = |k: &str| args.get(k).and_then(Value::as_bool).unwrap_or(false);
    match ty {
        "COLLAPSE" => {
            // BKE_defvert_find_weight of each vertex; `1.0f - w` with invert_vertex_group.
            let invert = b("invert_vertex_group");
            let mut vweights: Option<Vec<f32>> = args.get("vweights").and_then(Value::as_array).map(|a| {
                a.iter()
                    .map(|x| {
                        let w = x.as_f64().unwrap_or(0.0) as f32;
                        if invert {
                            1.0 - w
                        } else {
                            w
                        }
                    })
                    .collect()
            });
            if let Some(w) = &vweights
                && w.len() != bm.totvert()
            {
                return Err(format!("_mod_decimate: vweights has {} items, the mesh has {} vertices", w.len(), bm.totvert()));
            }
            let symmetry_axis = if b("use_symmetry") {
                match args.get("symmetry_axis").and_then(Value::as_str).unwrap_or("X") {
                    "X" => 0,
                    "Y" => 1,
                    "Z" => 2,
                    s => return Err(format!("_mod_decimate: symmetry_axis {s:?}: use X, Y or Z")),
                }
            } else {
                -1
            };
            mesh_decimate_collapse(bm, f("ratio", 1.0) as f32, vweights.as_deref_mut(), f("vertex_group_factor", 1.0) as f32, b("use_collapse_triangulate"), symmetry_axis, 0.00002);
        }
        "UNSUBDIV" => {
            let iterations = f("iterations", 0.0) as i32;
            super::decimate_unsubdivide::mesh_decimate_unsubdivide(bm, iterations)?;
        }
        "DISSOLVE" => {
            let delimit = args.get("delimit").and_then(Value::as_i64).unwrap_or(0) as i32;
            crate::bm::ops_a::decimate_dissolve(bm, f("angle_limit", 0.0) as f32, b("use_dissolve_boundaries"), delimit);
        }
        s => return Err(format!("_mod_decimate: decimate_type {s:?}: use COLLAPSE, UNSUBDIV or DISSOLVE")),
    }
    Ok(json!({ "face_count": bm.totface() }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quadric_optimize_plane_pair() {
        // Two planes z = 0 and x = 1 and y = 2: the optimum is (1, 2, 0).
        let mut q = Quadric::from_plane([0.0, 0.0, 1.0, 0.0]);
        q.add(&Quadric::from_plane([1.0, 0.0, 0.0, -1.0]));
        q.add(&Quadric::from_plane([0.0, 1.0, 0.0, -2.0]));
        let co = q.optimize(OPTIMIZE_EPS).unwrap();
        assert_eq!(co, [1.0, 2.0, 0.0]);
        assert_eq!(q.evaluate(co), 0.0);
    }

    #[test]
    fn quad_convex() {
        assert!(is_quad_convex_v3([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]));
        assert!(!is_quad_convex_v3([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.2, 0.2, 0.0], [0.0, 1.0, 0.0]));
    }
}
