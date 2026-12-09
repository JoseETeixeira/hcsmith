//! Port of Blender `BLI_polyfill_2d` (`blenlib/intern/polyfill_2d.cc`, Blender v5.2.0).
//!
//! Ear clipping of one 2D polygon into `n - 2` triangles. The port keeps all the compile-time
//! options of the Blender file (`USE_CLIP_EVEN`, `USE_CONVEX_SKIP`, `USE_CLIP_SWEEP`, `USE_KDTREE`,
//! `USE_KDTREE_INDEX_CACHE`, `USE_PRECOMPUTED_ISECT`), the float32 math and the visit order, so the
//! triangles and their order are the same as in Blender.
//!
//! [`polyfill_calc`] is `BLI_polyfill_calc`. [`polyfill_calc_poly_v3`] is the n-gon path that
//! Blender uses for mesh tessellation and `BVHTree.FromPolygons`: the 3D points are projected
//! with `axis_dominant_v3_to_m3_negate(normal)` and `mul_v2_m3v3`, then filled with sign 1.

const CONCAVE: i8 = -1;
const TANGENTIAL: i8 = 0;
const CONVEX: i8 = 1;

const KDNODE_UNSET: u32 = u32::MAX;
const KDNODE_FLAG_REMOVED: u16 = 1;
const KDTREE_INDEX_CACHE_UNSET: u32 = u32::MAX;
const INDEX_CACHE_DIRTY: u8 = 1;

#[derive(Clone, Copy)]
struct PolyIndex {
    next: usize,
    prev: usize,
    index: u32,
    sign: i8,
    flag: u8,
    index_last_hit: u32,
}

#[derive(Clone, Copy)]
struct KdNode {
    neg: u32,
    pos: u32,
    index: u32,
    axis: u8,
    flag: u16,
    parent: u32,
}

struct KdTree2D {
    nodes: Vec<KdNode>,
    root: u32,
    node_num: u32,
    nodes_map: Vec<u32>,
}

struct PolyFill<'a> {
    indices: Vec<PolyIndex>,
    /// `pf->indices`: the first item of the circular list.
    head: usize,
    coords: &'a [[f32; 2]],
    coords_num: u32,
    coords_num_concave: u32,
    tris: Vec<[u32; 3]>,
    kdtree: KdTree2D,
}

#[inline]
fn signum_enum(a: f32) -> i8 {
    if a > 0.0 {
        CONVEX
    } else if a == 0.0 {
        TANGENTIAL
    } else {
        CONCAVE
    }
}

#[inline]
fn area_tri_signed_v2_alt_2x(v1: &[f32; 2], v2: &[f32; 2], v3: &[f32; 2]) -> f32 {
    let d2 = [v2[0] - v1[0], v2[1] - v1[1]];
    let d3 = [v3[0] - v1[0], v3[1] - v1[1]];
    (d2[0] * d3[1]) - (d3[0] * d2[1])
}

#[inline]
fn span_tri_v2_sign(v1: &[f32; 2], v2: &[f32; 2], v3: &[f32; 2]) -> i8 {
    signum_enum(area_tri_signed_v2_alt_2x(v3, v2, v1))
}

/// `TriIsectPrecomputed`.
struct TriIsect {
    edge: [[f32; 2]; 3],
    c: [f32; 3],
}

impl TriIsect {
    fn new(vs: [&[f32; 2]; 3]) -> TriIsect {
        let e0 = [vs[1][0] - vs[0][0], vs[1][1] - vs[0][1]];
        let e1 = [vs[2][0] - vs[1][0], vs[2][1] - vs[1][1]];
        let e2 = [vs[0][0] - vs[2][0], vs[0][1] - vs[2][1]];
        let c0 = (e0[0] * vs[0][1]) - (vs[0][0] * e0[1]);
        let c1 = (e1[0] * vs[1][1]) - (vs[1][0] * e1[1]);
        let c2 = (e2[0] * vs[2][1]) - (vs[2][0] * e2[1]);
        TriIsect { edge: [e0, e1, e2], c: [c0, c1, c2] }
    }
    #[inline]
    fn test(&self, co: &[f32; 2]) -> bool {
        let e = &self.edge;
        ((e[1][1] * co[0]) - (e[1][0] * co[1]) + self.c[1] >= 0.0)
            && ((e[2][1] * co[0]) - (e[2][0] * co[1]) + self.c[2] >= 0.0)
            && ((e[0][1] * co[0]) - (e[0][0] * co[1]) + self.c[0] >= 0.0)
    }
}

/// `cross_poly_v2` (trapezium rule, float).
pub fn cross_poly_v2(verts: &[[f32; 2]]) -> f32 {
    let nr = verts.len();
    let mut co_prev = verts[nr - 1];
    let mut cross = 0.0f32;
    for &co_curr in verts {
        cross += (co_prev[0] - co_curr[0]) * (co_curr[1] + co_prev[1]);
        co_prev = co_curr;
    }
    cross
}

fn kdtree2d_balance_recursive(nodes: &mut [KdNode], node_num: u32, axis: u8, coords: &[[f32; 2]], ofs: u32) -> u32 {
    if node_num == 0 {
        return KDNODE_UNSET;
    }
    if node_num == 1 {
        return ofs;
    }
    let ax = axis as usize;
    let mut neg: u32 = 0;
    let mut pos: u32 = node_num - 1;
    let median = node_num / 2;
    while pos > neg {
        let co = coords[nodes[pos as usize].index as usize][ax];
        let mut i = neg.wrapping_sub(1);
        let mut j = pos;
        loop {
            loop {
                i = i.wrapping_add(1);
                if !(coords[nodes[i as usize].index as usize][ax] < co) {
                    break;
                }
            }
            loop {
                j = j.wrapping_sub(1);
                if !(coords[nodes[j as usize].index as usize][ax] > co && j > neg) {
                    break;
                }
            }
            if i >= j {
                break;
            }
            swap_head(nodes, i as usize, j as usize);
        }
        swap_head(nodes, i as usize, pos as usize);
        if i >= median {
            pos = i.wrapping_sub(1);
        }
        if i <= median {
            neg = i + 1;
        }
    }
    let m = median as usize;
    nodes[m].axis = axis;
    let next_axis = if axis == 0 { 1 } else { 0 };
    let neg_r = kdtree2d_balance_recursive(&mut nodes[..m], median, next_axis, coords, ofs);
    let pos_r = kdtree2d_balance_recursive(&mut nodes[m + 1..], node_num - (median + 1), next_axis, coords, (median + 1) + ofs);
    nodes[m].neg = neg_r;
    nodes[m].pos = pos_r;
    median + ofs
}

/// `SWAP(KDTreeNode2D_head, ...)`: only `neg`, `pos` and `index` change places.
fn swap_head(nodes: &mut [KdNode], a: usize, b: usize) {
    let (na, nb) = (nodes[a], nodes[b]);
    nodes[a].neg = nb.neg;
    nodes[a].pos = nb.pos;
    nodes[a].index = nb.index;
    nodes[b].neg = na.neg;
    nodes[b].pos = na.pos;
    nodes[b].index = na.index;
}

impl KdTree2D {
    fn empty() -> KdTree2D {
        KdTree2D { nodes: Vec::new(), root: KDNODE_UNSET, node_num: 0, nodes_map: Vec::new() }
    }

    fn node_remove(&mut self, index: u32) {
        let mut node_index = self.nodes_map[index as usize];
        if node_index == KDNODE_UNSET {
            return;
        }
        self.nodes_map[index as usize] = KDNODE_UNSET;
        self.node_num -= 1;
        self.nodes[node_index as usize].flag |= KDNODE_FLAG_REMOVED;
        loop {
            let node = self.nodes[node_index as usize];
            if node.parent == KDNODE_UNSET {
                break;
            }
            let node_child = if node.neg == KDNODE_UNSET {
                node.pos
            } else if node.pos == KDNODE_UNSET {
                node.neg
            } else {
                break;
            };
            let parent = node.parent as usize;
            if self.nodes[parent].neg == node_index {
                self.nodes[parent].neg = node_child;
            } else {
                self.nodes[parent].pos = node_child;
            }
            if node_child != KDNODE_UNSET {
                self.nodes[node_child as usize].parent = node.parent;
            }
            if (self.nodes[parent].flag & KDNODE_FLAG_REMOVED) == 0 {
                break;
            }
            node_index = node.parent;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn isect_tri_recursive(&self, coords: &[[f32; 2]], tri_index: &[u32; 3], tri_isect: &TriIsect, tri_center: &[f32; 2], bounds: &[[f32; 2]; 2], node_i: u32) -> u32 {
        let node = &self.nodes[node_i as usize];
        let co = &coords[node.index as usize];
        if (node.flag & KDNODE_FLAG_REMOVED) == 0 && tri_isect.test(co) && !tri_index.contains(&node.index) {
            return node.index;
        }
        let ax = node.axis as usize;
        let recurse_neg = || {
            if node.neg != KDNODE_UNSET && co[ax] >= bounds[ax][0] {
                self.isect_tri_recursive(coords, tri_index, tri_isect, tri_center, bounds, node.neg)
            } else {
                KDNODE_UNSET
            }
        };
        let recurse_pos = || {
            if node.pos != KDNODE_UNSET && co[ax] <= bounds[ax][1] {
                self.isect_tri_recursive(coords, tri_index, tri_isect, tri_center, bounds, node.pos)
            } else {
                KDNODE_UNSET
            }
        };
        if tri_center[ax] > co[ax] {
            let r = recurse_pos();
            if r == KDNODE_UNSET { recurse_neg() } else { r }
        } else {
            let r = recurse_neg();
            if r == KDNODE_UNSET { recurse_pos() } else { r }
        }
    }

    fn isect_tri_single(&self, coords: &[[f32; 2]], tri_index: &[u32; 3], test_index: u32) -> bool {
        if self.nodes_map[test_index as usize] != KDNODE_UNSET && !tri_index.contains(&test_index) {
            let vs = [&coords[tri_index[0] as usize], &coords[tri_index[1] as usize], &coords[tri_index[2] as usize]];
            let t = TriIsect::new(vs);
            if t.test(&coords[test_index as usize]) {
                return true;
            }
        }
        false
    }

    fn isect_tri(&self, coords: &[[f32; 2]], ind: &[u32; 3]) -> u32 {
        let vs = [&coords[ind[0] as usize], &coords[ind[1] as usize], &coords[ind[2] as usize]];
        let min3 = |a: f32, b: f32, c: f32| a.min(b).min(c);
        let max3 = |a: f32, b: f32, c: f32| a.max(b).max(c);
        let bounds = [
            [min3(vs[0][0], vs[1][0], vs[2][0]), max3(vs[0][0], vs[1][0], vs[2][0])],
            [min3(vs[0][1], vs[1][1], vs[2][1]), max3(vs[0][1], vs[1][1], vs[2][1])],
        ];
        let tri_center = [(vs[0][0] + vs[1][0] + vs[2][0]) * (1.0f32 / 3.0), (vs[0][1] + vs[1][1] + vs[2][1]) * (1.0f32 / 3.0)];
        let t = TriIsect::new(vs);
        self.isect_tri_recursive(coords, ind, &t, &tri_center, &bounds, self.root)
    }
}

impl<'a> PolyFill<'a> {
    fn prepare(coords: &'a [[f32; 2]], coords_sign: i32) -> PolyFill<'a> {
        let n = coords.len();
        let coords_sign = if coords_sign == 0 { if cross_poly_v2(coords) <= 0.0 { 1 } else { -1 } } else { coords_sign };
        let mut indices = Vec::with_capacity(n);
        for i in 0..n {
            let index = if coords_sign == 1 { i as u32 } else { (n - 1 - i) as u32 };
            indices.push(PolyIndex {
                next: (i + 1) % n,
                prev: (i + n - 1) % n,
                index,
                sign: 0,
                flag: 0,
                index_last_hit: KDTREE_INDEX_CACHE_UNSET,
            });
        }
        let mut pf = PolyFill {
            indices,
            head: 0,
            coords,
            coords_num: n as u32,
            coords_num_concave: 0,
            tris: Vec::with_capacity(n.saturating_sub(2)),
            kdtree: KdTree2D::empty(),
        };
        for i in 0..n {
            pf.coord_sign_calc(i);
            if pf.indices[i].sign != CONVEX {
                pf.coords_num_concave += 1;
            }
        }
        pf
    }

    fn coord_sign_calc(&mut self, pi: usize) {
        let p = self.indices[pi];
        let c = self.coords;
        self.indices[pi].sign = span_tri_v2_sign(&c[self.indices[p.prev].index as usize], &c[p.index as usize], &c[self.indices[p.next].index as usize]);
    }

    fn calc(&mut self) {
        if self.coords_num_concave != 0 {
            // kdtree2d_new + kdtree2d_init + kdtree2d_balance + kdtree2d_init_mapping
            let mut nodes = Vec::with_capacity(self.coords_num_concave as usize);
            for pi in &self.indices {
                if pi.sign != CONVEX {
                    nodes.push(KdNode { neg: KDNODE_UNSET, pos: KDNODE_UNSET, index: pi.index, axis: 0, flag: 0, parent: 0 });
                }
            }
            let num = nodes.len() as u32;
            let root = kdtree2d_balance_recursive(&mut nodes, num, 0, self.coords, 0);
            let mut nodes_map = vec![KDNODE_UNSET; self.coords.len()];
            for i in 0..nodes.len() {
                let (neg, pos) = (nodes[i].neg, nodes[i].pos);
                if neg != KDNODE_UNSET {
                    nodes[neg as usize].parent = i as u32;
                }
                if pos != KDNODE_UNSET {
                    nodes[pos as usize].parent = i as u32;
                }
                nodes_map[nodes[i].index as usize] = i as u32;
            }
            nodes[root as usize].parent = KDNODE_UNSET;
            self.kdtree = KdTree2D { nodes, root, node_num: num, nodes_map };
        }
        self.triangulate();
    }

    fn coord_remove(&mut self, pi: usize) {
        if self.kdtree.node_num != 0 {
            let index = self.indices[pi].index;
            self.kdtree.node_remove(index);
        }
        let p = self.indices[pi];
        self.indices[p.next].prev = p.prev;
        self.indices[p.prev].next = p.next;
        if self.head == pi {
            self.head = p.next;
        }
        self.coords_num -= 1;
    }

    fn triangulate(&mut self) {
        let mut pi_ear_init = self.head;
        let mut reverse = false;
        while self.coords_num > 3 {
            let pi_ear = self.ear_tip_find(pi_ear_init, reverse);
            if self.indices[pi_ear].sign != CONVEX {
                self.coords_num_concave -= 1;
            }
            let pi_prev = self.indices[pi_ear].prev;
            let pi_next = self.indices[pi_ear].next;
            self.ear_tip_cut(pi_ear);
            self.indices[pi_prev].flag |= INDEX_CACHE_DIRTY;
            self.indices[pi_next].flag |= INDEX_CACHE_DIRTY;
            let sign_orig_prev = self.indices[pi_prev].sign;
            let sign_orig_next = self.indices[pi_next].sign;
            if sign_orig_prev != CONVEX {
                self.coord_sign_calc(pi_prev);
                if self.indices[pi_prev].sign == CONVEX {
                    self.coords_num_concave -= 1;
                    let idx = self.indices[pi_prev].index;
                    self.kdtree.node_remove(idx);
                }
            }
            if sign_orig_next != CONVEX {
                self.coord_sign_calc(pi_next);
                if self.indices[pi_next].sign == CONVEX {
                    self.coords_num_concave -= 1;
                    let idx = self.indices[pi_next].index;
                    self.kdtree.node_remove(idx);
                }
            }
            pi_ear_init = if reverse { self.indices[pi_prev].prev } else { self.indices[pi_next].next };
            if self.indices[pi_ear_init].sign != CONVEX {
                pi_ear_init = if reverse { self.indices[pi_ear_init].prev } else { self.indices[pi_ear_init].next };
                reverse = !reverse;
            }
        }
        if self.coords_num == 3 {
            let a = self.head;
            let b = self.indices[a].next;
            let c = self.indices[b].next;
            self.tris.push([self.indices[a].index, self.indices[b].index, self.indices[c].index]);
        }
    }

    fn ear_tip_find(&mut self, pi_ear_init: usize, reverse: bool) -> usize {
        let coords_num = self.coords_num;
        let mut pi_ear;
        let mut sign_accept = CONVEX;
        while sign_accept >= TANGENTIAL {
            pi_ear = pi_ear_init;
            for _ in 0..coords_num {
                if self.ear_tip_check(pi_ear, sign_accept) {
                    return pi_ear;
                }
                pi_ear = if reverse { self.indices[pi_ear].prev } else { self.indices[pi_ear].next };
            }
            sign_accept -= 1;
        }
        pi_ear = pi_ear_init;
        for _ in 0..coords_num {
            if self.indices[pi_ear].sign != CONCAVE {
                return pi_ear;
            }
            pi_ear = self.indices[pi_ear].next;
        }
        pi_ear
    }

    fn ear_tip_check(&mut self, pi_ear_tip: usize, sign_accept: i8) -> bool {
        if self.coords_num_concave == 0 {
            return true;
        }
        let p = self.indices[pi_ear_tip];
        if p.sign != sign_accept {
            return false;
        }
        let ind = [p.index, self.indices[p.next].index, self.indices[p.prev].index];
        let cached_hit = p.index_last_hit;
        if cached_hit != KDTREE_INDEX_CACHE_UNSET {
            if (p.flag & INDEX_CACHE_DIRTY) == 0 {
                if self.kdtree.nodes_map[cached_hit as usize] != KDNODE_UNSET {
                    return false;
                }
            } else if self.kdtree.isect_tri_single(self.coords, &ind, cached_hit) {
                self.indices[pi_ear_tip].flag &= !INDEX_CACHE_DIRTY;
                return false;
            }
        }
        let hit = self.kdtree.isect_tri(self.coords, &ind);
        if hit != KDNODE_UNSET {
            self.indices[pi_ear_tip].index_last_hit = hit;
            self.indices[pi_ear_tip].flag &= !INDEX_CACHE_DIRTY;
            return false;
        }
        true
    }

    fn ear_tip_cut(&mut self, pi_ear_tip: usize) {
        let p = self.indices[pi_ear_tip];
        self.tris.push([self.indices[p.prev].index, p.index, self.indices[p.next].index]);
        self.coord_remove(pi_ear_tip);
    }
}

/// `BLI_polyfill_calc(coords, coords_num, coords_sign, r_tris)`: `coords.len() - 2` triangles
/// (indices into `coords`), in the Blender order. `coords_sign`: 0 = compute the winding, 1 =
/// clockwise input (the mesh code passes 1 after the `axis_dominant_v3_to_m3_negate` projection),
/// -1 = counter-clockwise. Fewer than 3 points give no triangles.
pub fn polyfill_calc(coords: &[[f32; 2]], coords_sign: i32) -> Vec<[u32; 3]> {
    if coords.len() < 3 {
        return Vec::new();
    }
    let mut pf = PolyFill::prepare(coords, coords_sign);
    pf.calc();
    pf.tris
}

/// `ortho_basis_v3v3_v3`.
pub fn ortho_basis_v3v3_v3(n: [f32; 3]) -> ([f32; 3], [f32; 3]) {
    let eps = f32::EPSILON;
    let f = n[0] * n[0] + n[1] * n[1];
    if f > eps {
        let d = 1.0f32 / f.sqrt();
        let n1 = [n[1] * d, -n[0] * d, 0.0];
        let n2 = [-n[2] * n1[1], n[2] * n1[0], n[0] * n1[1] - n[1] * n1[0]];
        (n1, n2)
    } else {
        let n1 = [if n[2] < 0.0 { -1.0 } else { 1.0 }, 0.0, 0.0];
        (n1, [0.0, 1.0, 0.0])
    }
}

/// `axis_dominant_v3_to_m3_negate(r_mat, normal)`: `m[col][row]` like Blender `float[3][3]`.
pub fn axis_dominant_v3_to_m3_negate(normal: [f32; 3]) -> [[f32; 3]; 3] {
    let r2 = [-normal[0], -normal[1], -normal[2]];
    let (r0, r1) = ortho_basis_v3v3_v3(r2);
    // transpose_m3
    [[r0[0], r1[0], r2[0]], [r0[1], r1[1], r2[1]], [r0[2], r1[2], r2[2]]]
}

/// `mul_v2_m3v3(r, M, a)`.
#[inline]
pub fn mul_v2_m3v3(m: &[[f32; 3]; 3], a: [f32; 3]) -> [f32; 2] {
    [m[0][0] * a[0] + m[1][0] * a[1] + m[2][0] * a[2], m[0][1] * a[0] + m[1][1] * a[1] + m[2][1] * a[2]]
}

/// The n-gon path of Blender mesh tessellation and `BVHTree.FromPolygons`: project `points` with
/// `axis_dominant_v3_to_m3_negate(normal)` (`normal` must be the unit polygon normal), then
/// `BLI_polyfill_calc(..., 1, ...)`. Triangle indices are local to `points`.
pub fn polyfill_calc_poly_v3(points: &[[f32; 3]], normal: [f32; 3]) -> Vec<[u32; 3]> {
    let m = axis_dominant_v3_to_m3_negate(normal);
    let proj: Vec<[f32; 2]> = points.iter().map(|&p| mul_v2_m3v3(&m, p)).collect();
    polyfill_calc(&proj, 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn area2(c: &[[f32; 2]], t: &[u32; 3]) -> f64 {
        let (a, b, d) = (c[t[0] as usize], c[t[1] as usize], c[t[2] as usize]);
        ((b[0] - a[0]) as f64) * ((d[1] - a[1]) as f64) - ((d[0] - a[0]) as f64) * ((b[1] - a[1]) as f64)
    }

    fn check_cover(c: &[[f32; 2]], tris: &[[u32; 3]]) {
        assert_eq!(tris.len(), c.len() - 2);
        let poly: f64 = (0..c.len()).map(|i| {
            let (a, b) = (c[i], c[(i + 1) % c.len()]);
            (a[0] as f64) * (b[1] as f64) - (b[0] as f64) * (a[1] as f64)
        }).sum::<f64>();
        let sum: f64 = tris.iter().map(|t| area2(c, t).abs()).sum();
        assert!((sum - poly.abs()).abs() < 1e-3 * poly.abs().max(1.0), "area {sum} vs {}", poly.abs());
    }

    #[test]
    fn convex_quad_and_square() {
        // Counter-clockwise square: the list is reversed (sign -1), the first ear is index 3.
        let sq = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
        let t = polyfill_calc(&sq, 0);
        // Values from Blender 5.2 (mathutils is not exposed; worked by hand from the C source):
        // reversed list 3,2,1,0; all convex, so the first ear is the head (3): (0,3,2), then (2,1,0).
        assert_eq!(t, vec![[0, 3, 2], [2, 1, 0]]);
        check_cover(&sq, &t);
    }

    #[test]
    fn concave_shapes() {
        // An L shape and a star (concave, KD-tree path).
        let l = [[0.0, 0.0], [2.0, 0.0], [2.0, 1.0], [1.0, 1.0], [1.0, 2.0], [0.0, 2.0]];
        check_cover(&l, &polyfill_calc(&l, 0));
        let mut star = Vec::new();
        for i in 0..20 {
            let a = i as f32 * std::f32::consts::PI * 2.0 / 20.0;
            let r = if i % 2 == 0 { 1.0 } else { 0.4 };
            star.push([a.cos() * r, a.sin() * r]);
        }
        check_cover(&star, &polyfill_calc(&star, 0));
        let rev: Vec<[f32; 2]> = star.iter().rev().cloned().collect();
        check_cover(&rev, &polyfill_calc(&rev, 0));
    }

    #[test]
    fn spiral_many_points() {
        // A thick spiral (very concave) with 400 points.
        let mut pts = Vec::new();
        let n = 200;
        for i in 0..n {
            let a = i as f32 * 0.1;
            let r = 1.0 + a * 0.3;
            pts.push([a.cos() * r, a.sin() * r]);
        }
        for i in (0..n).rev() {
            let a = i as f32 * 0.1;
            let r = 1.0 + a * 0.3 + 0.15;
            pts.push([a.cos() * r, a.sin() * r]);
        }
        check_cover(&pts, &polyfill_calc(&pts, 0));
    }

    /// Differential test against Blender: set `HCSMITH_POLYFILL_FIXTURE` to the JSON file of
    /// `polyfill_dump.py` (n-gon `Mesh.loop_triangles` from `blender -b`). Without it, the test
    /// does nothing.
    #[test]
    fn blender_fixture() {
        let Ok(path) = std::env::var("HCSMITH_POLYFILL_FIXTURE") else { return };
        let data: Vec<(Vec<f32>, Vec<[u32; 3]>)> = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        let mut bad = 0;
        for (ci, (co, tris)) in data.iter().enumerate() {
            let pts: Vec<[f32; 3]> = co.chunks(3).map(|c| [c[0], c[1], c[2]]).collect();
            // mesh_tessellate: Newell from the last corner, normalize_v3, zero gives +Z.
            let mut n = [0f32; 3];
            let mut prev = pts[pts.len() - 1];
            for &c in &pts {
                crate::topomesh::add_newell(&mut n, prev, c);
                prev = c;
            }
            let mut n = crate::topomesh::normalize3(n);
            if n == [0.0; 3] {
                n[2] = 1.0;
            }
            let got = polyfill_calc_poly_v3(&pts, n);
            if &got != tris {
                bad += 1;
                if bad < 5 {
                    eprintln!("case {ci}: n={} got {:?} want {:?}", pts.len(), &got[..got.len().min(6)], &tris[..tris.len().min(6)]);
                }
            }
        }
        eprintln!("POLYFILL_GATE cases={} mismatch={}", data.len(), bad);
        assert_eq!(bad, 0);
    }

    #[test]
    fn projected_ngon() {
        // A planar hexagon on z = 2 with normal +Z.
        let pts: Vec<[f32; 3]> = (0..6).map(|i| {
            let a = i as f32 * std::f32::consts::PI / 3.0;
            [a.cos(), a.sin(), 2.0]
        }).collect();
        let t = polyfill_calc_poly_v3(&pts, [0.0, 0.0, 1.0]);
        assert_eq!(t.len(), 4);
        let m = axis_dominant_v3_to_m3_negate([0.0, 0.0, 1.0]);
        assert_eq!(m, [[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]]);
    }
}
