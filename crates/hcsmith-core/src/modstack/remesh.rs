//! REMESH modifier, mode VOXEL (Blender 5.2 `MOD_remesh.cc` and `mesh_remesh_voxel.cc`), with an
//! exact port of the OpenVDB 13 code that Blender calls (Apache-2.0, Contributors to the OpenVDB
//! Project): `tools::meshToLevelSet` (`tools/MeshToVolume.h`, `math/Proximity.cc`,
//! `tools/SignedFloodFill.h`, `tools/Prune.h`, `math/FiniteDifference.h`) and
//! `tools::volumeToMesh` (`tools/VolumeToMesh.h`) with adaptivity 0 and over 0 (`MergeVoxelRegions`,
//! `AdaptiveLeafNodePointCount`, the region points of `ComputePoints`, `AdaptivePrimBuilder`; Blender
//! gives `relaxDisorientedTriangles` false).
//!
//! The sparse tree is the OpenVDB `Tree4<float, 5, 4, 3>`: leaves of 8^3 voxels, internal nodes of
//! 16^3 leaves (128 voxels) and 32^3 of those (4096 voxels), and a root map. The leaf order is the
//! `Tree::getNodes` order (root key, then the child index of each internal node). The steps that
//! OpenVDB runs in parallel give the same values in each order (the port explains why at each step),
//! so the port runs them in sequence.

// `!(a > b)` keeps the NaN rule of the C++ comparisons that the port copies.
#![allow(clippy::neg_cmp_op_on_partial_ord)]

use super::remesh_tables::{ADAPTABLE, AMBIGUOUS_FACE, EDGE_GROUP};
use crate::topomesh::TopoMesh;
use std::collections::{BTreeMap, HashMap};

const SIZE: usize = 512;
const N4: usize = 4096;
const N5: usize = 32768;
const INVALID: i32 = -1; // Int32(util::INVALID_IDX)

/// `util::COORD_OFFSETS` (openvdb/util/Util.cc): 6 face, 12 edge and 8 corner neighbours.
const COORD_OFFSETS: [[i32; 3]; 26] = [
    [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1],
    [1, 0, -1], [-1, 0, -1], [1, 0, 1], [-1, 0, 1], [1, 1, 0], [-1, 1, 0],
    [1, -1, 0], [-1, -1, 0], [0, -1, 1], [0, -1, -1], [0, 1, 1], [0, 1, -1],
    [-1, -1, -1], [-1, -1, 1], [1, -1, 1], [1, -1, -1], [-1, 1, -1], [-1, 1, 1], [1, 1, 1], [1, 1, -1],
];

type V3 = [f64; 3];

#[inline]
fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
#[inline]
fn add(a: V3, b: V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
#[inline]
fn mul(a: V3, s: f64) -> V3 {
    [a[0] * s, a[1] * s, a[2] * s]
}
#[inline]
fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// `math::isRelOrApproxEqual(a, b, 1e-7, 1e-7)`.
fn rel_or_approx_eq(a: f64, b: f64) -> bool {
    let eps = 1.0e-7;
    if !((a - b).abs() > eps) {
        return true;
    }
    let rel = if b.abs() > a.abs() { ((a - b) / b).abs() } else { ((a - b) / a).abs() };
    rel <= eps
}

/// `math::isApproxEqual(Vec3d, Vec3d)` = `Vec3::eq` with eps 1e-7.
fn v_approx_eq(a: V3, b: V3) -> bool {
    rel_or_approx_eq(a[0], b[0]) && rel_or_approx_eq(a[1], b[1]) && rel_or_approx_eq(a[2], b[2])
}

/// `Vec3d::normalize()` (eps 1e-7): no change when the length is 1e-7 or less.
fn normalize(v: V3) -> V3 {
    let d = dot(v, v).sqrt();
    if !(d.abs() > 1.0e-7) {
        return v;
    }
    mul(v, 1.0 / d)
}

/// `math::closestPointOnSegmentToPoint` (math/Proximity.cc).
fn closest_on_segment(a: V3, b: V3, p: V3) -> V3 {
    let ab = sub(b, a);
    let t = dot(sub(p, a), ab);
    if t <= 0.0 {
        return a;
    }
    let denom = dot(ab, ab);
    if t >= denom {
        return b;
    }
    add(a, mul(ab, t / denom))
}

/// `math::closestPointOnTriangleToPoint` (math/Proximity.cc).
fn closest_on_triangle(a: V3, b: V3, c: V3, p: V3) -> V3 {
    if v_approx_eq(a, b) && v_approx_eq(a, c) {
        return a;
    }
    let ab = sub(b, a);
    let ac = sub(c, a);
    let ap = sub(p, a);
    let d1 = dot(ab, ap);
    let d2 = dot(ac, ap);
    if v_approx_eq(a, b) {
        return closest_on_segment(a, c, p);
    } else if v_approx_eq(a, c) || v_approx_eq(b, c) {
        return closest_on_segment(a, b, p);
    }
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }
    let bp = sub(p, b);
    let d3 = dot(ab, bp);
    let d4 = dot(ac, bp);
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return add(a, mul(ab, v));
    }
    let cp = sub(p, c);
    let d5 = dot(ab, cp);
    let d6 = dot(ac, cp);
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return add(a, mul(ac, w));
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return add(b, mul(sub(c, b), w));
    }
    let denom = 1.0 / (va + vb + vc);
    let w = vc * denom;
    let v = vb * denom;
    add(add(a, mul(ab, v)), mul(ac, w))
}

// ---------------------------------------------------------------------------------------------
// Sparse tree (Tree4<float, 5, 4, 3>)

#[inline]
fn leaf_origin(p: [i32; 3]) -> [i32; 3] {
    [p[0] & !7, p[1] & !7, p[2] & !7]
}
#[inline]
fn n4_origin(p: [i32; 3]) -> [i32; 3] {
    [p[0] & !127, p[1] & !127, p[2] & !127]
}
#[inline]
fn n5_origin(p: [i32; 3]) -> [i32; 3] {
    [p[0] & !4095, p[1] & !4095, p[2] & !4095]
}
/// `LeafNode::coordToOffset`.
#[inline]
fn voff(p: [i32; 3]) -> usize {
    (((p[0] & 7) << 6) | ((p[1] & 7) << 3) | (p[2] & 7)) as usize
}
/// `InternalNode<Leaf, 4>::coordToOffset`.
#[inline]
fn idx4(p: [i32; 3]) -> usize {
    ((((p[0] & 127) >> 3) << 8) | (((p[1] & 127) >> 3) << 4) | ((p[2] & 127) >> 3)) as usize
}
/// `InternalNode<Int4, 5>::coordToOffset`.
#[inline]
fn idx5(p: [i32; 3]) -> usize {
    ((((p[0] & 4095) >> 7) << 10) | (((p[1] & 4095) >> 7) << 5) | ((p[2] & 4095) >> 7)) as usize
}
#[inline]
fn local(pos: usize) -> [i32; 3] {
    [(pos >> 6) as i32, ((pos >> 3) & 7) as i32, (pos & 7) as i32]
}
#[inline]
fn offset_by(p: [i32; 3], d: [i32; 3]) -> [i32; 3] {
    [p[0] + d[0], p[1] + d[1], p[2] + d[2]]
}
/// Sort key of the `Tree::getNodes` leaf order.
fn order_key(o: [i32; 3]) -> ([i32; 3], usize, usize) {
    (n5_origin(o), idx5(o), idx4(o))
}

struct Leaf {
    o: [i32; 3],
    v: Box<[f32; SIZE]>,
    idx: Box<[i32; SIZE]>,
    on: Box<[bool; SIZE]>,
}

impl Leaf {
    fn new(o: [i32; 3], v: f32) -> Leaf {
        Leaf { o, v: Box::new([v; SIZE]), idx: Box::new([INVALID; SIZE]), on: Box::new([false; SIZE]) }
    }
    fn global(&self, pos: usize) -> [i32; 3] {
        offset_by(self.o, local(pos))
    }
    fn any_on(&self) -> bool {
        self.on.iter().any(|&b| b)
    }
}

/// The distance tree (`FloatTree`) with the polygon index of each voxel (`Int32Tree`, same leaves).
struct FTree {
    leaves: Vec<Leaf>,
    map: HashMap<[i32; 3], usize>,
    n4: HashMap<[i32; 3], Vec<f32>>,
    n5: HashMap<[i32; 3], Vec<f32>>,
    root: BTreeMap<[i32; 3], f32>,
    bg: f32,
}

impl FTree {
    fn new(bg: f32) -> FTree {
        FTree { leaves: Vec::new(), map: HashMap::new(), n4: HashMap::new(), n5: HashMap::new(), root: BTreeMap::new(), bg }
    }
    /// `ValueAccessor::getValue`: the leaf voxel, else the tile of the deepest node, else the background.
    fn get(&self, p: [i32; 3]) -> f32 {
        if let Some(&l) = self.map.get(&leaf_origin(p)) {
            return self.leaves[l].v[voff(p)];
        }
        if let Some(t) = self.n4.get(&n4_origin(p)) {
            return t[idx4(p)];
        }
        if let Some(t) = self.n5.get(&n5_origin(p)) {
            return t[idx5(p)];
        }
        *self.root.get(&n5_origin(p)).unwrap_or(&self.bg)
    }
    fn get_idx(&self, p: [i32; 3]) -> i32 {
        match self.map.get(&leaf_origin(p)) {
            Some(&l) => self.leaves[l].idx[voff(p)],
            None => INVALID,
        }
    }
    /// `probeValue`: the value and the active state (all tiles are inactive in this tree).
    fn probe(&self, p: [i32; 3]) -> (bool, f32) {
        match self.map.get(&leaf_origin(p)) {
            Some(&l) => (self.leaves[l].on[voff(p)], self.leaves[l].v[voff(p)]),
            None => (false, self.get(p)),
        }
    }
    /// `touchLeaf` during voxelization (all tiles are the background then).
    fn touch(&mut self, p: [i32; 3]) -> usize {
        let o = leaf_origin(p);
        if let Some(&l) = self.map.get(&o) {
            return l;
        }
        let bg = self.bg;
        self.n5.entry(n5_origin(o)).or_insert_with(|| vec![bg; N5]);
        self.n4.entry(n4_origin(o)).or_insert_with(|| vec![bg; N4]);
        self.leaves.push(Leaf::new(o, bg));
        self.map.insert(o, self.leaves.len() - 1);
        self.leaves.len() - 1
    }
    /// Put the leaves in the `getNodes` order.
    fn sort(&mut self) {
        self.leaves.sort_by_key(|l| order_key(l.o));
        self.map = self.leaves.iter().enumerate().map(|(i, l)| (l.o, i)).collect();
    }
    fn first_value_n4(&self, o4: [i32; 3]) -> f32 {
        match self.map.get(&o4) {
            Some(&l) => self.leaves[l].v[0],
            None => self.n4[&o4][0],
        }
    }
    fn last_value_n4(&self, o4: [i32; 3]) -> f32 {
        let c = offset_by(o4, [120, 120, 120]);
        match self.map.get(&c) {
            Some(&l) => self.leaves[l].v[SIZE - 1],
            None => self.n4[&o4][N4 - 1],
        }
    }
    fn first_value_n5(&self, o5: [i32; 3]) -> f32 {
        if self.n4.contains_key(&o5) { self.first_value_n4(o5) } else { self.n5[&o5][0] }
    }
    fn last_value_n5(&self, o5: [i32; 3]) -> f32 {
        let c = offset_by(o5, [3968, 3968, 3968]);
        if self.n4.contains_key(&c) { self.last_value_n4(c) } else { self.n5[&o5][N5 - 1] }
    }
    /// Remove the leaves without active voxels, then the internal nodes without children
    /// (`tools::pruneInactive`, `InactivePruneOp`; level set: `pruneLevelSet`, `LevelSetPruneOp`).
    /// `level_set`: Some((outside, inside)) gives the tile value from the sign of the first value.
    fn prune(&mut self, level_set: Option<(f32, f32)>) {
        let tile = |first: f32| match level_set {
            Some((outside, inside)) => {
                if first < 0.0 { inside } else { outside }
            }
            None => f32::MAX,
        };
        let mut gone = Vec::new();
        for l in &self.leaves {
            if !l.any_on() {
                gone.push((l.o, tile(l.v[0])));
            }
        }
        self.leaves.retain(|l| l.any_on());
        self.map = self.leaves.iter().enumerate().map(|(i, l)| (l.o, i)).collect();
        for (o, t) in gone {
            if let Some(n) = self.n4.get_mut(&n4_origin(o)) {
                n[idx4(o)] = t;
            }
        }
        let used4: std::collections::HashSet<[i32; 3]> = self.leaves.iter().map(|l| n4_origin(l.o)).collect();
        let mut gone4: Vec<[i32; 3]> = self.n4.keys().filter(|o| !used4.contains(*o)).copied().collect();
        gone4.sort();
        for o in gone4 {
            let t = tile(self.n4[&o][0]);
            self.n4.remove(&o);
            if let Some(n) = self.n5.get_mut(&n5_origin(o)) {
                n[idx5(o)] = t;
            }
        }
        let used5: std::collections::HashSet<[i32; 3]> = self.n4.keys().map(|&o| n5_origin(o)).collect();
        let mut gone5: Vec<[i32; 3]> = self.n5.keys().filter(|o| !used5.contains(*o)).copied().collect();
        gone5.sort();
        for o in gone5 {
            let t = tile(self.n5[&o][0]);
            self.n5.remove(&o);
            self.root.insert(o, t);
        }
        // RootNode::eraseBackgroundTiles: inactive tiles with the background value (tolerance 1e-8).
        let bg = self.bg;
        self.root.retain(|_, v| (*v - bg).abs() > 1e-8);
    }
}

// ---------------------------------------------------------------------------------------------
// meshToLevelSet

struct Mesh<'a> {
    /// Index-space points (`Vec3s`).
    pts: &'a [[f32; 3]],
    tris: &'a [[u32; 3]],
}

impl Mesh<'_> {
    fn p(&self, t: usize, k: usize) -> V3 {
        let q = self.pts[self.tris[t][k] as usize];
        [q[0] as f64, q[1] as f64, q[2] as f64]
    }
    /// `ComputeIntersectingVoxelSign::closestPoint` (triangles only).
    fn closest_point(&self, center: V3, poly: i32) -> V3 {
        let t = poly as usize;
        closest_on_triangle(self.p(t, 0), self.p(t, 2), self.p(t, 1), center)
    }
}

struct Voxelizer {
    stamp: HashMap<[i32; 3], Box<[u32; SIZE]>>,
    prim: u32,
}

impl Voxelizer {
    /// Mark a voxel for this primitive. Returns false if it has the mark.
    fn mark(&mut self, p: [i32; 3]) -> bool {
        let s = self.stamp.entry(leaf_origin(p)).or_insert_with(|| Box::new([0; SIZE]));
        let o = voff(p);
        if s[o] == self.prim {
            return false;
        }
        s[o] = self.prim;
        true
    }
}

/// `VoxelizePolygons::updateDistance` (one tree: the per-thread trees of OpenVDB combine to the
/// smallest distance, and to the smallest polygon index for equal distances, so the order is free).
fn update_distance(tree: &mut FTree, p: [i32; 3], a: V3, b: V3, c: V3, index: i32) -> bool {
    let center = [p[0] as f64, p[1] as f64, p[2] as f64];
    let cp = closest_on_triangle(a, c, b, center);
    let d = sub(center, cp);
    let dist = dot(d, d) as f32;
    if dist.is_nan() {
        return false;
    }
    let old = tree.get(p);
    if dist < old {
        let l = tree.touch(p);
        let leaf = &mut tree.leaves[l];
        leaf.v[voff(p)] = dist;
        leaf.on[voff(p)] = true;
        leaf.idx[voff(p)] = index;
    } else if dist == old {
        let l = tree.touch(p);
        let leaf = &mut tree.leaves[l];
        leaf.idx[voff(p)] = leaf.idx[voff(p)].min(index);
    }
    !(dist > 0.75)
}

/// `VoxelizePolygons::voxelizeTriangle`: a 26-neighbour flood from floor(a).
fn voxelize_triangle(tree: &mut FTree, vx: &mut Voxelizer, a: V3, b: V3, c: V3, index: i32) {
    vx.prim += 1;
    let seed = [a[0].floor() as i32, a[1].floor() as i32, a[2].floor() as i32];
    let mut list = vec![seed];
    update_distance(tree, seed, a, b, c, index);
    vx.mark(seed);
    while let Some(p) = list.pop() {
        for d in COORD_OFFSETS {
            let n = offset_by(p, d);
            if vx.mark(n) && update_distance(tree, n, a, b, c, index) {
                list.push(n);
            }
        }
    }
}

/// `VoxelizePolygons::evalTriangle` and `spawnTasks`: meshes with less than 1000 polygons split
/// large triangles in 4 (`evalSubdivisionCount` = max extent / 16), recursively.
#[allow(clippy::too_many_arguments)]
fn eval_triangle(tree: &mut FTree, vx: &mut Voxelizer, a: V3, b: V3, c: V3, index: i32, sub_count: i32, poly_count: usize) {
    if sub_count <= 0 || poly_count >= 1000 {
        voxelize_triangle(tree, vx, a, b, c, index);
        return;
    }
    let sc = sub_count - 1;
    let pc = poly_count * 4;
    let ac = mul(add(a, c), 0.5);
    let bc = mul(add(b, c), 0.5);
    let ab = mul(add(a, b), 0.5);
    eval_triangle(tree, vx, a, ab, ac, index, sc, pc);
    eval_triangle(tree, vx, ab, bc, ac, index, sc, pc);
    eval_triangle(tree, vx, ab, b, bc, index, sc, pc);
    eval_triangle(tree, vx, ac, bc, c, index, sc, pc);
}

fn subdivision_count(a: V3, b: V3, c: V3) -> i32 {
    let ext = |i: usize| a[i].max(b[i].max(c[i])) - a[i].min(b[i].min(c[i]));
    (ext(0).max(ext(1).max(ext(2))) / 16.0) as i32
}

/// `traceExteriorBoundaries`: the sweeps along Z, Y and X (`SweepExteriorSign`), then the
/// closure of `SeedFillExteriorSign`, `SeedPoints` and `SyncVoxelMask`. The closure flips each
/// voxel over 0.75 that touches a negative voxel (6 neighbours in the leaf, or the opposite face
/// voxel of the next leaf along the axis); its result does not depend on the order.
fn trace_exterior(tree: &mut FTree) {
    let n = tree.leaves.len();
    if n == 0 {
        return;
    }
    let mut lo = [i32::MAX; 3];
    let mut hi = [i32::MIN; 3];
    for l in &tree.leaves {
        for k in 0..3 {
            lo[k] = lo[k].min(l.o[k]);
            hi[k] = hi[k].max(l.o[k] + 7);
        }
    }
    let inside = |p: [i32; 3]| (0..3).all(|k| p[k] >= lo[k] && p[k] <= hi[k]);
    // next[axis][leaf], prev[axis][leaf] (LeafNodeConnectivityTable, findNeighbourNode).
    let mut next = vec![vec![usize::MAX; n]; 3];
    let mut prev = vec![vec![usize::MAX; n]; 3];
    for (i, l) in tree.leaves.iter().enumerate() {
        for ax in 0..3 {
            for (dir, out) in [(8, &mut next), (-8, &mut prev)] {
                let mut d = [0; 3];
                d[ax] = dir;
                let mut p = offset_by(l.o, d);
                while inside(p) {
                    if let Some(&j) = tree.map.get(&p) {
                        out[ax][i] = j;
                        break;
                    }
                    p = offset_by(p, d);
                }
            }
        }
    }
    fn trace_line(v: &mut [f32; SIZE], mut pos: i32, step: i32) -> bool {
        let mut outside = true;
        for _ in 0..8 {
            let d = &mut v[pos as usize];
            if *d < 0.0 {
                outside = true;
            } else {
                if !(*d > 0.75) {
                    outside = false;
                }
                if outside {
                    *d = -*d;
                }
            }
            pos += step;
        }
        outside
    }
    // Z (step 1), then Y (step 8), then X (step 64).
    for (ax, step) in [(2usize, 1i32), (1, 8), (0, 64)] {
        let (ia, ib) = match ax {
            2 => (0, 1),
            1 => (0, 2),
            _ => (1, 2),
        };
        for start in 0..n {
            if prev[ax][start] != usize::MAX {
                continue;
            }
            let mut last = start;
            for a in 0..8 {
                for b in 0..8 {
                    let mut ijk = [0; 3];
                    ijk[ia] = a;
                    ijk[ib] = b;
                    let mut pos = voff(ijk) as i32;
                    let mut off = start;
                    while off != usize::MAX && trace_line(&mut tree.leaves[off].v, pos, step) {
                        last = off;
                        off = next[ax][off];
                    }
                    off = last;
                    while off != usize::MAX {
                        last = off;
                        off = next[ax][off];
                    }
                    off = last;
                    pos += step * 7;
                    while off != usize::MAX && trace_line(&mut tree.leaves[off].v, pos, -step) {
                        off = prev[ax][off];
                    }
                }
            }
        }
    }
    // Closure.
    let mut queue: Vec<(usize, usize)> = Vec::new();
    for (i, l) in tree.leaves.iter().enumerate() {
        for pos in 0..SIZE {
            if l.v[pos] < 0.0 {
                queue.push((i, pos));
            }
        }
    }
    while let Some((i, pos)) = queue.pop() {
        let c = local(pos);
        for ax in 0..3 {
            let stride = [64usize, 8, 1][ax];
            for dir in [-1i32, 1] {
                let (j, q) = if (dir < 0 && c[ax] == 0) || (dir > 0 && c[ax] == 7) {
                    let j = if dir < 0 { prev[ax][i] } else { next[ax][i] };
                    if j == usize::MAX {
                        continue;
                    }
                    (j, if dir < 0 { pos + 7 * stride } else { pos - 7 * stride })
                } else {
                    (i, if dir < 0 { pos - stride } else { pos + stride })
                };
                let v = &mut tree.leaves[j].v[q];
                if *v > 0.75 {
                    *v = -*v;
                    queue.push((j, q));
                }
            }
        }
    }
}

/// `maskNodeInternalNeighbours`.
fn internal_mask(pos: usize) -> [bool; 26] {
    let c = local(pos);
    let mut m = [false; 26];
    m[0] = c[0] != 7;
    m[1] = c[0] != 0;
    m[2] = c[1] != 7;
    m[3] = c[1] != 0;
    m[4] = c[2] != 7;
    m[5] = c[2] != 0;
    m[6] = m[0] && m[5];
    m[7] = m[1] && m[5];
    m[8] = m[0] && m[4];
    m[9] = m[1] && m[4];
    m[10] = m[0] && m[2];
    m[11] = m[1] && m[2];
    m[12] = m[0] && m[3];
    m[13] = m[1] && m[3];
    m[14] = m[3] && m[4];
    m[15] = m[3] && m[5];
    m[16] = m[2] && m[4];
    m[17] = m[2] && m[5];
    m[18] = m[1] && m[3] && m[5];
    m[19] = m[1] && m[3] && m[4];
    m[20] = m[0] && m[3] && m[4];
    m[21] = m[0] && m[3] && m[5];
    m[22] = m[1] && m[2] && m[5];
    m[23] = m[1] && m[2] && m[4];
    m[24] = m[0] && m[2] && m[4];
    m[25] = m[0] && m[2] && m[5];
    m
}

/// `checkNeighbours` on the leaf buffer. Item 6 reads `pos + DIM*DIM` (the +x voxel, not +x-z):
/// OpenVDB 13 has this line, and the port keeps it.
fn check_leaf(pos: usize, v: &[f32; SIZE], m: &[bool; 26], f: impl Fn(f32) -> bool) -> bool {
    let p = pos as i32;
    const D: i32 = 8;
    const DD: i32 = 64;
    let offs: [i32; 26] = [
        DD, -DD, D, -D, 1, -1,
        DD, -DD - 1, DD + 1, -DD + 1, DD + D, -DD + D,
        DD - D, -DD - D, -D + 1, -D - 1, D + 1, D - 1,
        -DD - D - 1, -DD - D + 1, DD - D + 1, DD - D - 1, -DD + D - 1, -DD + D + 1, DD + D + 1, DD + D - 1,
    ];
    // The C++ order: 5, 4, 3, 2, 1, 0, then 6 to 25.
    for k in [5usize, 4, 3, 2, 1, 0, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25] {
        if m[k] && f(v[(p + offs[k]) as usize]) {
            return true;
        }
    }
    false
}

fn check_acc(tree: &FTree, g: [i32; 3], m: &[bool; 26], f: impl Fn(f32) -> bool) -> bool {
    (0..26).any(|k| !m[k] && f(tree.get(offset_by(g, COORD_OFFSETS[k]))))
}

/// `ComputeIntersectingVoxelSign`. A flipped voxel gets a value in [-0.75, 0], and the tests read
/// only values under -0.75, so the leaf order does not change the result.
fn intersecting_voxel_sign(tree: &mut FTree, mesh: &Mesh) {
    let mut flips: Vec<(usize, usize)> = Vec::new();
    let mut pts = vec![[0.0f64; 3]; SIZE * 2];
    let mut mask = [false; SIZE];
    for li in 0..tree.leaves.len() {
        mask.fill(false);
        let l = &tree.leaves[li];
        let nmin = l.o;
        let nmax = offset_by(l.o, [7, 7, 7]);
        for pos in 0..SIZE {
            if !l.on[pos] {
                continue;
            }
            let dist = l.v[pos];
            if dist < 0.0 || dist > 0.75 {
                continue;
            }
            let ijk = l.global(pos);
            let xyz = [ijk[0] as f64, ijk[1] as f64, ijk[2] as f64];
            let bmin = [(ijk[0] - 1).max(nmin[0]), (ijk[1] - 1).max(nmin[1]), (ijk[2] - 1).max(nmin[2])];
            let bmax = [(ijk[0] + 1).min(nmax[0]), (ijk[1] + 1).min(nmax[1]), (ijk[2] + 1).min(nmax[2])];
            let mut flip = false;
            'outer: for x in bmin[0]..=bmax[0] {
                for y in bmin[1]..=bmax[1] {
                    for z in bmin[2]..=bmax[2] {
                        let q = voff([x, y, z]);
                        let poly = l.idx[q];
                        if poly == INVALID || !(l.v[q] < -0.75) {
                            continue;
                        }
                        if !mask[q] {
                            mask[q] = true;
                            let nxyz = [x as f64, y as f64, z as f64];
                            let cp = mesh.closest_point(nxyz, poly);
                            pts[q * 2] = cp;
                            pts[q * 2 + 1] = normalize(sub(nxyz, cp));
                        }
                        let dir1 = normalize(sub(xyz, pts[q * 2]));
                        if dot(pts[q * 2 + 1], dir1) > 0.0 {
                            flip = true;
                            break 'outer;
                        }
                    }
                }
            }
            if !flip {
                for d in COORD_OFFSETS {
                    let n = offset_by(ijk, d);
                    let in_box = (0..3).all(|k| n[k] >= bmin[k] && n[k] <= bmax[k]);
                    if in_box {
                        continue;
                    }
                    let (on, nval) = tree.probe(n);
                    if on && nval < -0.75 {
                        let nxyz = [n[0] as f64, n[1] as f64, n[2] as f64];
                        let cp = mesh.closest_point(nxyz, tree.get_idx(n));
                        let dir1 = normalize(sub(xyz, cp));
                        let dir2 = normalize(sub(nxyz, cp));
                        if dot(dir2, dir1) > 0.0 {
                            flip = true;
                            break;
                        }
                    }
                }
            }
            if flip {
                flips.push((li, pos));
            }
        }
    }
    for (li, pos) in flips {
        let v = &mut tree.leaves[li].v[pos];
        *v = -*v;
    }
}

/// `ValidateIntersectingVoxels` and `RemoveSelfIntersectingSurface`, then `pruneInactive`.
fn remove_intersecting(tree: &mut FTree) {
    let mut sets: Vec<(usize, usize)> = Vec::new();
    for (li, l) in tree.leaves.iter().enumerate() {
        for pos in 0..SIZE {
            if !l.on[pos] || l.v[pos] < 0.0 || l.v[pos] > 0.75 {
                continue;
            }
            let m = internal_mask(pos);
            let neg = |v: f32| v < 0.0;
            if !(check_leaf(pos, &l.v, &m, neg) || check_acc(tree, l.global(pos), &m, neg)) {
                sets.push((li, pos));
            }
        }
    }
    for (li, pos) in sets {
        tree.leaves[li].v[pos] = 0.75f32 + 1.0e-7f32;
    }
    let mut offs: Vec<(usize, usize)> = Vec::new();
    for (li, l) in tree.leaves.iter().enumerate() {
        for pos in 0..SIZE {
            if !l.on[pos] || !(l.v[pos] > 0.75) {
                continue;
            }
            let m = internal_mask(pos);
            let comp = |v: f32| !(v > 0.75);
            if !(check_leaf(pos, &l.v, &m, comp) || check_acc(tree, l.global(pos), &m, comp)) {
                offs.push((li, pos));
            }
        }
    }
    for (li, pos) in offs {
        tree.leaves[li].on[pos] = false;
    }
    tree.prune(None);
}

/// `tools::signedFloodFillWithValues(tree, outside, inside)` (SignedFloodFillOp, bottom up).
fn signed_flood_fill(tree: &mut FTree, outside: f32, inside: f32) {
    for l in tree.leaves.iter_mut() {
        let first = match l.on.iter().position(|&b| b) {
            Some(f) => f,
            None => {
                let v = if l.v[0] < 0.0 { inside } else { outside };
                l.v.fill(v);
                continue;
            }
        };
        let mut xin = l.v[first] < 0.0;
        for x in 0..8usize {
            let x00 = x << 6;
            if l.on[x00] {
                xin = l.v[x00] < 0.0;
            }
            let mut yin = xin;
            for y in 0..8usize {
                let xy0 = x00 + (y << 3);
                if l.on[xy0] {
                    yin = l.v[xy0] < 0.0;
                }
                let mut zin = yin;
                for z in 0..8usize {
                    let p = xy0 + z;
                    if l.on[p] {
                        zin = l.v[p] < 0.0;
                    } else {
                        l.v[p] = if zin { inside } else { outside };
                    }
                }
            }
        }
    }
    // Internal nodes of 16^3 leaves.
    let mut o4s: Vec<[i32; 3]> = tree.n4.keys().copied().collect();
    o4s.sort();
    for o4 in o4s {
        let child = |i: usize| -> Option<usize> {
            let c = offset_by(o4, [((i >> 8) as i32) << 3, (((i >> 4) & 15) as i32) << 3, ((i & 15) as i32) << 3]);
            tree.map.get(&c).copied()
        };
        let first = (0..N4).find(|&i| child(i).is_some());
        let mut table = tree.n4[&o4].clone();
        match first {
            Some(f) => {
                let mut xin = tree.leaves[child(f).unwrap()].v[0] < 0.0;
                for x in 0..16usize {
                    let x00 = x << 8;
                    if let Some(c) = child(x00) {
                        xin = tree.leaves[c].v[SIZE - 1] < 0.0;
                    }
                    let mut yin = xin;
                    for y in 0..16usize {
                        let xy0 = x00 + (y << 4);
                        if let Some(c) = child(xy0) {
                            yin = tree.leaves[c].v[SIZE - 1] < 0.0;
                        }
                        let mut zin = yin;
                        for z in 0..16usize {
                            let p = xy0 + z;
                            if let Some(c) = child(p) {
                                zin = tree.leaves[c].v[SIZE - 1] < 0.0;
                            } else {
                                table[p] = if zin { inside } else { outside };
                            }
                        }
                    }
                }
            }
            None => {
                let v = if table[0] < 0.0 { inside } else { outside };
                table.fill(v);
            }
        }
        tree.n4.insert(o4, table);
    }
    // Internal nodes of 32^3 nodes.
    let mut o5s: Vec<[i32; 3]> = tree.n5.keys().copied().collect();
    o5s.sort();
    for o5 in o5s {
        let child = |i: usize| -> Option<[i32; 3]> {
            let c = offset_by(o5, [((i >> 10) as i32) << 7, (((i >> 5) & 31) as i32) << 7, ((i & 31) as i32) << 7]);
            if tree.n4.contains_key(&c) { Some(c) } else { None }
        };
        let first = (0..N5).find(|&i| child(i).is_some());
        let mut table = tree.n5[&o5].clone();
        match first {
            Some(f) => {
                let mut xin = tree.first_value_n4(child(f).unwrap()) < 0.0;
                for x in 0..32usize {
                    let x00 = x << 10;
                    if let Some(c) = child(x00) {
                        xin = tree.last_value_n4(c) < 0.0;
                    }
                    let mut yin = xin;
                    for y in 0..32usize {
                        let xy0 = x00 + (y << 5);
                        if let Some(c) = child(xy0) {
                            yin = tree.last_value_n4(c) < 0.0;
                        }
                        let mut zin = yin;
                        for z in 0..32usize {
                            let p = xy0 + z;
                            if let Some(c) = child(p) {
                                zin = tree.last_value_n4(c) < 0.0;
                            } else {
                                table[p] = if zin { inside } else { outside };
                            }
                        }
                    }
                }
            }
            None => {
                let v = if table[0] < 0.0 { inside } else { outside };
                table.fill(v);
            }
        }
        tree.n5.insert(o5, table);
    }
    // Root: inside tiles between two inside children on the same z line.
    let mut keys: Vec<[i32; 3]> = tree.n5.keys().copied().collect();
    keys.sort();
    for w in keys.windows(2) {
        let (a, b) = (w[0], w[1]);
        let d = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        if d[0] != 0 || d[1] != 0 || d[2] == 4096 {
            continue;
        }
        if !(tree.last_value_n5(a) < 0.0) || !(tree.first_value_n5(b) < 0.0) {
            continue;
        }
        let mut c = offset_by(a, [0, 0, 4096]);
        while c[2] != b[2] {
            tree.root.insert(c, inside);
            c[2] += 4096;
        }
    }
    tree.bg = outside;
}

#[inline]
fn std_max(a: f32, b: f32) -> f32 {
    if a < b { b } else { a }
}
#[inline]
fn std_min(a: f32, b: f32) -> f32 {
    if b < a { b } else { a }
}

/// `math::GodunovsNormSqrd`.
fn godunov(outside: bool, dm: [f32; 3], dp: [f32; 3]) -> f32 {
    let mut s = 0.0f32;
    for k in 0..3 {
        let t = if outside {
            std_max(sq(std_max(dm[k], 0.0)), sq(std_min(dp[k], 0.0)))
        } else {
            std_max(sq(std_min(dm[k], 0.0)), sq(std_max(dp[k], 0.0)))
        };
        s = if k == 0 { t } else { s + t };
    }
    s
}
#[inline]
fn sq(x: f32) -> f32 {
    x * x
}

/// The OpenVDB level set of the mesh (`meshToLevelSet(xform, points, triangles, 1.0)`).
fn mesh_to_level_set(mesh: &Mesh, vs: f32) -> FTree {
    let mut tree = FTree::new(f32::MAX);
    let poly_count = mesh.tris.len();
    let mut vx = Voxelizer { stamp: HashMap::new(), prim: 0 };
    for t in 0..poly_count {
        let (a, b, c) = (mesh.p(t, 0), mesh.p(t, 1), mesh.p(t, 2));
        let sc = if poly_count < 1000 { subdivision_count(a, b, c) } else { 0 };
        eval_triangle(&mut tree, &mut vx, a, b, c, t as i32, sc, poly_count);
    }
    drop(vx);
    tree.sort();
    trace_exterior(&mut tree);
    intersecting_voxel_sign(&mut tree, mesh);
    remove_intersecting(&mut tree);
    let ex_w = vs; // 1.0 voxel (float).
    let in_w = vs;
    if !tree.leaves.iter().any(|l| l.any_on()) {
        tree.leaves.clear();
        tree.map.clear();
        tree.n4.clear();
        tree.n5.clear();
        tree.root.clear();
        tree.bg = ex_w;
        return tree;
    }
    // TransformValues (squared distance in voxels to the signed distance; negative = outside here).
    for l in tree.leaves.iter_mut() {
        for p in 0..SIZE {
            if l.on[p] {
                let v = l.v[p];
                let w = if v < 0.0 { vs } else { -vs };
                l.v[p] = w * v.abs().sqrt();
            }
        }
    }
    tree.bg = ex_w;
    signed_flood_fill(&mut tree, ex_w, -in_w);
    // Renormalize.
    let offset = (0.8f64 * vs as f64) as f32;
    for l in tree.leaves.iter_mut() {
        for p in 0..SIZE {
            if l.on[p] {
                l.v[p] += -offset;
            }
        }
    }
    let dx = vs;
    let inv_dx = 1.0f32 / vs;
    let mut buf = vec![0.0f32; tree.leaves.len() * SIZE];
    for (li, l) in tree.leaves.iter().enumerate() {
        for p in 0..SIZE {
            if !l.on[p] {
                continue;
            }
            let phi0 = l.v[p];
            let g = l.global(p);
            let up = [
                tree.get(offset_by(g, [1, 0, 0])) - phi0,
                tree.get(offset_by(g, [0, 1, 0])) - phi0,
                tree.get(offset_by(g, [0, 0, 1])) - phi0,
            ];
            let down = [
                phi0 - tree.get(offset_by(g, [-1, 0, 0])),
                phi0 - tree.get(offset_by(g, [0, -1, 0])),
                phi0 - tree.get(offset_by(g, [0, 0, -1])),
            ];
            let n = godunov(phi0 > 0.0, down, up);
            let diff = n.sqrt() * inv_dx - 1.0f32;
            let s = phi0 / (sq(phi0) + n).sqrt();
            buf[li * SIZE + p] = phi0 - dx * s * diff;
        }
    }
    let back = offset - 1.0e-7f32;
    for (li, l) in tree.leaves.iter_mut().enumerate() {
        for p in 0..SIZE {
            if l.on[p] {
                l.v[p] = std_min(l.v[p], buf[li * SIZE + p]);
            }
        }
    }
    for l in tree.leaves.iter_mut() {
        for p in 0..SIZE {
            if l.on[p] {
                l.v[p] += back;
            }
        }
    }
    // Trim the narrow band (InactivateValues, pruneLevelSet).
    for l in tree.leaves.iter_mut() {
        for p in 0..SIZE {
            if !l.on[p] {
                continue;
            }
            let v = l.v[p];
            let inside = v < 0.0;
            if inside && !(v > -in_w) {
                l.v[p] = -in_w;
                l.on[p] = false;
            } else if !inside && !(v < ex_w) {
                l.v[p] = ex_w;
                l.on[p] = false;
            }
        }
    }
    tree.prune(Some((ex_w, -in_w)));
    tree
}

// ---------------------------------------------------------------------------------------------
// volumeToMesh

const INSIDE: i32 = 0x100;
const XEDGE: i32 = 0x200;
const YEDGE: i32 = 0x400;
const ZEDGE: i32 = 0x800;

fn cell_values(tree: &FTree, ijk: [i32; 3]) -> [f32; 8] {
    let g = |d: [i32; 3]| tree.get(offset_by(ijk, d));
    [g([0, 0, 0]), g([1, 0, 0]), g([1, 0, 1]), g([0, 0, 1]), g([0, 1, 0]), g([1, 1, 0]), g([1, 1, 1]), g([0, 1, 1])]
}

fn sign_flags(v: &[f32; 8]) -> u8 {
    let mut s = 0u8;
    for (k, &x) in v.iter().enumerate() {
        if x < 0.0 {
            s |= 1 << k;
        }
    }
    s
}

/// `correctCellSigns`.
fn correct_cell_signs(signs: u8, face: u8, tree: &FTree, ijk: [i32; 3]) -> u8 {
    let (d, want) = match face {
        1 => ([0, 0, -1], 3),
        2 => ([1, 0, 0], 4),
        3 => ([0, 0, 1], 1),
        4 => ([-1, 0, 0], 2),
        5 => ([0, -1, 0], 6),
        6 => ([0, 1, 0], 5),
        _ => return signs,
    };
    let n = sign_flags(&cell_values(tree, offset_by(ijk, d)));
    if AMBIGUOUS_FACE[n as usize] == want { !signs } else { signs }
}

/// `computePoint`: the mean of the edge crossings of one edge group of the cell.
fn compute_point(v: &[f64; 8], signs: u8, group: u8) -> V3 {
    let t = &EDGE_GROUP[signs as usize];
    let z = |a: f64, b: f64| (0.0 - a) / (b - a);
    let mut avg = [0.0f64; 3];
    let mut n = 0;
    if t[1] == group {
        avg[0] += z(v[0], v[1]);
        n += 1;
    }
    if t[2] == group {
        avg[0] += 1.0;
        avg[2] += z(v[1], v[2]);
        n += 1;
    }
    if t[3] == group {
        avg[0] += z(v[3], v[2]);
        avg[2] += 1.0;
        n += 1;
    }
    if t[4] == group {
        avg[2] += z(v[0], v[3]);
        n += 1;
    }
    if t[5] == group {
        avg[0] += z(v[4], v[5]);
        avg[1] += 1.0;
        n += 1;
    }
    if t[6] == group {
        avg[0] += 1.0;
        avg[1] += 1.0;
        avg[2] += z(v[5], v[6]);
        n += 1;
    }
    if t[7] == group {
        avg[0] += z(v[7], v[6]);
        avg[1] += 1.0;
        avg[2] += 1.0;
        n += 1;
    }
    if t[8] == group {
        avg[1] += 1.0;
        avg[2] += z(v[4], v[7]);
        n += 1;
    }
    if t[9] == group {
        avg[1] += z(v[0], v[4]);
        n += 1;
    }
    if t[10] == group {
        avg[0] += 1.0;
        avg[1] += z(v[1], v[5]);
        n += 1;
    }
    if t[11] == group {
        avg[0] += 1.0;
        avg[1] += z(v[2], v[6]);
        avg[2] += 1.0;
        n += 1;
    }
    if t[12] == group {
        avg[1] += z(v[3], v[7]);
        avg[2] += 1.0;
        n += 1;
    }
    if n > 1 {
        let w = 1.0 / n as f64;
        avg = mul(avg, w);
    }
    avg
}

struct VoxelEdges {
    leaves: HashMap<[i32; 3], Box<[bool; SIZE]>>,
}

impl VoxelEdges {
    fn on(&mut self, p: [i32; 3]) {
        self.leaves.entry(leaf_origin(p)).or_insert_with(|| Box::new([false; SIZE]))[voff(p)] = true;
    }
    /// `VoxelEdgeAccessor::set`.
    fn set(&mut self, axis: usize, p: [i32; 3]) {
        let ds: [[i32; 3]; 4] = match axis {
            0 => [[0, 0, 0], [0, -1, 0], [0, -1, -1], [0, 0, -1]],
            1 => [[0, 0, 0], [0, 0, -1], [-1, 0, -1], [-1, 0, 0]],
            _ => [[0, 0, 0], [0, -1, 0], [-1, -1, 0], [-1, 0, 0]],
        };
        for d in ds {
            self.on(offset_by(p, d));
        }
    }
}

/// `LeafNodeVoxelOffsets`: internal neighbours along an axis, and the max and min face lists
/// (the Y face lists of OpenVDB 13 stop at z = 6; the port keeps this).
type Lists = [Vec<usize>; 3];

fn offset_lists() -> (Lists, Lists, Lists) {
    let mut internal: Lists = Default::default();
    for x in 0..8usize {
        for y in 0..8usize {
            for z in 0..8usize {
                let p = (x << 6) + (y << 3) + z;
                if x < 7 {
                    internal[0].push(p);
                }
                if y < 7 {
                    internal[1].push(p);
                }
                if z < 7 {
                    internal[2].push(p);
                }
            }
        }
    }
    let mut maxf: Lists = Default::default();
    let mut minf: Lists = Default::default();
    for y in 0..8usize {
        for z in 0..8usize {
            minf[0].push((y << 3) + z);
            maxf[0].push((7 << 6) + (y << 3) + z);
        }
    }
    for x in 0..8usize {
        for z in 0..7usize {
            minf[1].push((x << 6) + z);
            maxf[1].push((x << 6) + (7 << 3) + z);
        }
    }
    for x in 0..8usize {
        for y in 0..8usize {
            minf[2].push((x << 6) + (y << 3));
            maxf[2].push((x << 6) + (y << 3) + 7);
        }
    }
    (internal, maxf, minf)
}

/// `identifySurfaceIntersectingVoxels` (no active tiles in a level set: `maskActiveTileBorders`
/// adds nothing).
fn intersecting_voxels(tree: &FTree) -> VoxelEdges {
    let (internal, maxf, minf) = offset_lists();
    let mut e = VoxelEdges { leaves: HashMap::new() };
    for l in &tree.leaves {
        for ax in 0..3 {
            let nvo = [64usize, 8, 1][ax];
            for &p in &internal[ax] {
                let active = l.on[p] || l.on[p + nvo];
                if active && ((l.v[p] < 0.0) != (l.v[p + nvo] < 0.0)) {
                    e.set(ax, l.global(p));
                }
            }
        }
        for ax in 0..3 {
            let mut d = [0; 3];
            d[ax] = 8;
            let ijk = offset_by(l.o, d);
            if let Some(&r) = tree.map.get(&ijk) {
                let rl = &tree.leaves[r];
                for (n, &p) in maxf[ax].iter().enumerate() {
                    let q = minf[ax][n];
                    let active = l.on[p] || rl.on[q];
                    if active && ((l.v[p] < 0.0) != (rl.v[q] < 0.0)) {
                        e.set(ax, l.global(p));
                    }
                }
            } else {
                let inside = tree.get(ijk) < 0.0;
                for &p in &maxf[ax] {
                    if l.on[p] && inside != (l.v[p] < 0.0) {
                        e.set(ax, l.global(p));
                    }
                }
            }
        }
        for ax in 0..3 {
            let mut d = [0; 3];
            d[ax] = -1;
            let ijk = offset_by(l.o, d);
            if tree.map.contains_key(&leaf_origin(ijk)) {
                continue;
            }
            let inside = tree.get(ijk) < 0.0;
            for &p in &internal[ax] {
                if l.on[p] && inside != (l.v[p] < 0.0) {
                    let mut g = l.global(p);
                    g[ax] -= 1;
                    e.set(ax, g);
                }
            }
        }
    }
    e
}

struct AuxLeaf {
    o: [i32; 3],
    flags: Box<[i32; SIZE]>,
    on: Box<[bool; SIZE]>,
    idx: Box<[u32; SIZE]>,
}

/// `isNonManifold`: the block of `dim` voxels at `ijk` is not adaptable, or a mid point of an edge,
/// of a face or of the block has a sign that differs from its corners.
fn is_non_manifold(tree: &FTree, ijk: [i32; 3], dim: i32) -> bool {
    let h = dim >> 1;
    let inside = |x: i32, y: i32, z: i32| tree.get([x, y, z]) < 0.0;
    let (i, j, k) = (ijk[0], ijk[1], ijk[2]);
    let (ip, jp, kp) = (i + h, j + h, k + h);
    let (ipp, jpp, kpp) = (i + dim, j + dim, k + dim);
    let p = [
        inside(i, j, k),
        inside(ipp, j, k),
        inside(ipp, j, kpp),
        inside(i, j, kpp),
        inside(i, jpp, k),
        inside(ipp, jpp, k),
        inside(ipp, jpp, kpp),
        inside(i, jpp, kpp),
    ];
    let mut signs = 0usize;
    for (b, &x) in p.iter().enumerate() {
        if x {
            signs |= 1 << b;
        }
    }
    if !ADAPTABLE[signs] {
        return true;
    }
    // The 12 edges, the 6 faces and the center: (mid point, corners).
    let tests: [([i32; 3], &[usize]); 19] = [
        ([ip, j, k], &[0, 1]),
        ([ipp, j, kp], &[1, 2]),
        ([ip, j, kpp], &[2, 3]),
        ([i, j, kp], &[0, 3]),
        ([ip, jpp, k], &[4, 5]),
        ([ipp, jpp, kp], &[5, 6]),
        ([ip, jpp, kpp], &[6, 7]),
        ([i, jpp, kp], &[7, 4]),
        ([i, jp, k], &[0, 4]),
        ([ipp, jp, k], &[1, 5]),
        ([ipp, jp, kpp], &[2, 6]),
        ([i, jp, kpp], &[3, 7]),
        ([ip, jp, k], &[0, 1, 4, 5]),
        ([ipp, jp, kp], &[1, 2, 5, 6]),
        ([ip, jp, kpp], &[2, 3, 6, 7]),
        ([i, jp, kp], &[0, 3, 4, 7]),
        ([ip, j, kp], &[0, 1, 2, 3]),
        ([ip, jpp, kp], &[4, 5, 6, 7]),
        ([ip, jp, kp], &[0, 1, 2, 3, 4, 5, 6, 7]),
    ];
    tests.iter().any(|(c, corners)| {
        let m = inside(c[0], c[1], c[2]);
        corners.iter().all(|&q| p[q] != m)
    })
}

/// `isMergeable` on the gradient leaf: all pairs of active gradients in the block have
/// `1 - n_i.n_j <= adaptivity` (float dot, double compare).
fn is_mergeable(grad: &[Option<[f32; 3]>], start: [i32; 3], dim: i32, adaptivity: f32) -> bool {
    if (adaptivity as f64) < 1e-6 {
        return false;
    }
    let mut norms: Vec<[f32; 3]> = Vec::new();
    for x in start[0]..start[0] + dim {
        for y in start[1]..start[1] + dim {
            for z in start[2]..start[2] + dim {
                if let Some(n) = grad[voff([x, y, z])] {
                    norms.push(n);
                }
            }
        }
    }
    for a in &norms {
        for b in &norms {
            let d = a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
            if (1.0 - d as f64) > adaptivity as f64 {
                return false;
            }
        }
    }
    true
}

/// `MergeVoxelRegions::operator()` for one leaf (no seams, no adaptivity mask or grid, a level
/// set: no inverted gradient). Returns the point index leaf: 0 for a voxel without a region, else
/// its region id (`mergeVoxels`, also on inactive voxels).
fn merge_voxel_regions(tree: &FTree, aux: &[AuxLeaf], amap: &HashMap<[i32; 3], usize>, li: usize, adaptivity: f32) -> Box<[u32; SIZE]> {
    let a = &aux[li];
    let origin = a.o;
    let on_at = |p: [i32; 3]| amap.get(&leaf_origin(p)).is_some_and(|&i| aux[i].on[voff(p)]);
    let and = |p: [i32; 3], m: i32| [p[0] & m, p[1] & m, p[2] & m];
    let mut pid = Box::new([0u32; SIZE]);
    let mut mask = [false; SIZE];
    // Mask off ambiguous voxels.
    for pos in 0..SIZE {
        if !a.on[pos] {
            continue;
        }
        let flags = a.flags[pos];
        let signs = (flags & 0xFF) as usize;
        let g = offset_by(origin, local(pos));
        if !ADAPTABLE[signs] || EDGE_GROUP[signs][0] > 1 {
            mask[voff(and(g, !1))] = true;
        } else if flags & (XEDGE | YEDGE | ZEDGE) != 0 {
            let mut mr = !on_at(g);
            let mut ijk = g;
            let step = |ijk: [i32; 3], mr: &mut bool| {
                if !*mr && !on_at(ijk) {
                    *mr = true;
                }
            };
            if !mr && flags & XEDGE != 0 {
                ijk[1] -= 1;
                step(ijk, &mut mr);
                ijk[2] -= 1;
                step(ijk, &mut mr);
                ijk[1] += 1;
                step(ijk, &mut mr);
                ijk[2] += 1;
            }
            if !mr && flags & YEDGE != 0 {
                ijk[2] -= 1;
                step(ijk, &mut mr);
                ijk[0] -= 1;
                step(ijk, &mut mr);
                ijk[2] += 1;
                step(ijk, &mut mr);
                ijk[0] += 1;
            }
            if !mr && flags & ZEDGE != 0 {
                ijk[1] -= 1;
                step(ijk, &mut mr);
                ijk[0] -= 1;
                step(ijk, &mut mr);
                ijk[1] += 1;
                step(ijk, &mut mr);
            }
            if mr {
                mask[voff(and(g, !1))] = true;
            }
        }
    }
    let blocks = |dim: i32| {
        let mut out = Vec::new();
        for x in (origin[0]..origin[0] + 8).step_by(dim as usize) {
            for y in (origin[1]..origin[1] + 8).step_by(dim as usize) {
                for z in (origin[2]..origin[2] + 8).step_by(dim as usize) {
                    out.push([x, y, z]);
                }
            }
        }
        out
    };
    // Mask off topologically ambiguous 2x2x2 voxel sub-blocks.
    for ijk in blocks(2) {
        if !mask[voff(ijk)] && is_non_manifold(tree, ijk, 2) {
            mask[voff(ijk)] = true;
        }
    }
    // The gradients of the remaining voxels (math::ISGradient<CD_2ND>, Vec3s::normalize).
    let use_gradients = adaptivity < 1.0;
    let mut grad: Vec<Option<[f32; 3]>> = vec![None; SIZE];
    if use_gradients {
        for pos in 0..SIZE {
            if !a.on[pos] {
                continue;
            }
            let g = offset_by(origin, local(pos));
            if mask[voff(and(g, !1))] {
                continue;
            }
            let d = |dx: [i32; 3]| (tree.get(offset_by(g, dx)) - tree.get(offset_by(g, [-dx[0], -dx[1], -dx[2]]))) * 0.5f32;
            let mut dir = [d([1, 0, 0]), d([0, 1, 0]), d([0, 0, 1])];
            let len = ((dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]) as f64).sqrt() as f32;
            if (len - 0.0).abs() > 1.0e-7 {
                let inv = 1.0f32 / len;
                dir = [dir[0] * inv, dir[1] * inv, dir[2] * inv];
            }
            grad[pos] = Some(dir);
        }
    }
    // Merge regions.
    let mut region_id = 1u32;
    let mut dim = 2;
    while dim <= 8 {
        let coord_mask = !((dim << 1) - 1);
        for ijk in blocks(dim) {
            if mask[voff(ijk)] || is_non_manifold(tree, ijk, dim) || (use_gradients && !is_mergeable(&grad, ijk, dim, adaptivity)) {
                mask[voff(and(ijk, coord_mask))] = true;
            } else {
                for x in ijk[0]..ijk[0] + dim {
                    for y in ijk[1]..ijk[1] + dim {
                        for z in ijk[2]..ijk[2] + dim {
                            pid[voff([x, y, z])] = region_id;
                        }
                    }
                }
                region_id += 1;
            }
        }
        dim <<= 1;
    }
    pid
}

/// The level set to polygons (`volumeToMesh` with `UniformPrimBuilder` for adaptivity 0, else
/// `MergeVoxelRegions` and `AdaptivePrimBuilder`): points in world space, quads and triangles with
/// the OpenVDB winding (each in leaf order).
#[allow(clippy::type_complexity)]
fn volume_to_mesh(tree: &FTree, scale: f64, adaptivity: f64) -> (Vec<[f32; 3]>, Vec<[u32; 4]>, Vec<[u32; 3]>) {
    let edges = intersecting_voxels(tree);
    let mut aux: Vec<AuxLeaf> = Vec::new();
    for (&o, act) in &edges.leaves {
        let mut flags = Box::new([0i32; SIZE]);
        let mut on = Box::new([false; SIZE]);
        let mut any = false;
        for pos in 0..SIZE {
            if !act[pos] {
                continue;
            }
            let ijk = offset_by(o, local(pos));
            let mut signs = sign_flags(&cell_values(tree, ijk));
            if signs != 0 && signs != 0xFF {
                let inside = signs & 1 != 0;
                let mut f = if inside { INSIDE } else { 0 };
                if inside != (signs & 0x02 != 0) {
                    f |= XEDGE;
                }
                if inside != (signs & 0x10 != 0) {
                    f |= YEDGE;
                }
                if inside != (signs & 0x08 != 0) {
                    f |= ZEDGE;
                }
                let amb = AMBIGUOUS_FACE[signs as usize];
                if amb != 0 {
                    signs = correct_cell_signs(signs, amb, tree, ijk);
                }
                f |= signs as i32;
                flags[pos] = f;
                on[pos] = true;
                any = true;
            }
        }
        if any {
            aux.push(AuxLeaf { o, flags, on, idx: Box::new([u32::MAX; SIZE]) });
        }
    }
    aux.sort_by_key(|a| order_key(a.o));
    let amap: HashMap<[i32; 3], usize> = aux.iter().enumerate().map(|(i, a)| (a.o, i)).collect();
    // VolumeToMesh::operator(): adaptive = mPrimAdaptivity > 1e-7, threshold float(mPrimAdaptivity).
    let adaptive = adaptivity > 1e-7;
    if adaptive {
        let regions: Vec<Box<[u32; SIZE]>> = (0..aux.len()).map(|li| merge_voxel_regions(tree, &aux, &amap, li, adaptivity as f32)).collect();
        for (a, r) in aux.iter_mut().zip(regions) {
            a.idx = r;
        }
    }
    // Points (LeafNodePointCount or AdaptiveLeafNodePointCount, ComputePoints).
    let mut points: Vec<[f32; 3]> = Vec::new();
    for a in aux.iter_mut() {
        let mut regions: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
        for pos in 0..SIZE {
            if !a.on[pos] {
                continue;
            }
            if adaptive && a.idx[pos] != 0 {
                regions.entry(a.idx[pos]).or_default().push(pos);
                continue;
            }
            a.idx[pos] = points.len() as u32;
            let signs = (a.flags[pos] & 0xFF) as u8;
            let ijk = offset_by(a.o, local(pos));
            let cv = cell_values(tree, ijk);
            let v: [f64; 8] = cv.map(|x| x as f64);
            let xyz = [ijk[0] as f64, ijk[1] as f64, ijk[2] as f64];
            for g in 1..=EDGE_GROUP[signs as usize][0] {
                let p = add(compute_point(&v, signs, g), xyz);
                points.push([(p[0] * scale) as f32, (p[1] * scale) as f32, (p[2] * scale) as f32]);
            }
        }
        // The collapsed region points: the mean of the cell points (one edge group each).
        for voxels in regions.values() {
            let mut avg = [0.0f64; 3];
            for &pos in voxels {
                a.idx[pos] = points.len() as u32;
                let signs = (a.flags[pos] & 0xFF) as u8;
                let ijk = offset_by(a.o, local(pos));
                let v: [f64; 8] = cell_values(tree, ijk).map(|x| x as f64);
                let p = compute_point(&v, signs, 1);
                for k in 0..3 {
                    avg[k] += ijk[k] as f64 + p[k];
                }
            }
            if voxels.len() > 1 {
                avg = mul(avg, 1.0 / voxels.len() as f64);
            }
            points.push([(avg[0] * scale) as f32, (avg[1] * scale) as f32, (avg[2] * scale) as f32]);
        }
    }
    // Polygons (ComputePolygons, constructPolygons).
    let sign_at = |p: [i32; 3]| -> u8 {
        match amap.get(&leaf_origin(p)) {
            Some(&i) => (aux[i].flags[voff(p)] & 0xFF) as u8,
            None => 0,
        }
    };
    let idx_at = |p: [i32; 3]| -> Option<u32> {
        match amap.get(&leaf_origin(p)) {
            Some(&i) if aux[i].on[voff(p)] => Some(aux[i].idx[voff(p)]),
            _ => None,
        }
    };
    let grp = |p: [i32; 3], k: usize| -> u32 {
        let c = sign_at(p) as usize;
        if EDGE_GROUP[c][0] > 1 { EDGE_GROUP[c][k] as u32 - 1 } else { 0 }
    };
    let mut quads: Vec<[u32; 4]> = Vec::new();
    let mut tris: Vec<[u32; 3]> = Vec::new();
    // UniformPrimBuilder, or AdaptivePrimBuilder::addPrim (a quad with a repeated point is a
    // triangle or nothing). The per-leaf pools join as all quads, then all triangles.
    let mut add_prim = |v: [u32; 4], reverse: bool| {
        let quad = |q: [u32; 4]| if reverse { [q[3], q[2], q[1], q[0]] } else { q };
        let tri = |a: u32, b: u32, c: u32| if reverse { [c, b, a] } else { [a, b, c] };
        if !adaptive || (v[0] != v[1] && v[0] != v[2] && v[0] != v[3] && v[1] != v[2] && v[1] != v[3] && v[2] != v[3]) {
            quads.push(quad(v));
        } else if v[0] == v[3] && v[1] != v[2] && v[1] != v[0] && v[2] != v[0] {
            tris.push(tri(v[0], v[1], v[2]));
        } else if v[1] == v[2] && v[0] != v[3] && v[0] != v[1] && v[3] != v[1] {
            tris.push(tri(v[0], v[1], v[3]));
        } else if v[0] == v[1] && v[2] != v[3] && v[2] != v[0] && v[3] != v[0] {
            tris.push(tri(v[0], v[2], v[3]));
        } else if v[2] == v[3] && v[0] != v[1] && v[0] != v[2] && v[1] != v[2] {
            tris.push(tri(v[0], v[1], v[2]));
        }
    };
    for a in &aux {
        for pos in 0..SIZE {
            if !a.on[pos] {
                continue;
            }
            let flags = a.flags[pos];
            if flags & 0xE00 == 0 {
                continue;
            }
            let ijk = offset_by(a.o, local(pos));
            let v0 = match idx_at(ijk) {
                Some(v) if v != u32::MAX => v,
                _ => continue,
            };
            let cell = (flags & 0xFF) as usize;
            let offs = if EDGE_GROUP[cell][0] > 1 {
                [EDGE_GROUP[cell][1] as u32 - 1, EDGE_GROUP[cell][9] as u32 - 1, EDGE_GROUP[cell][4] as u32 - 1]
            } else {
                [0, 0, 0]
            };
            let inside = flags & INSIDE != 0;
            let quad = |off: u32, n: [([i32; 3], usize); 3]| -> Option<[u32; 4]> {
                let mut q = [v0 + off, 0, 0, 0];
                for (k, (d, g)) in n.iter().enumerate() {
                    let c = offset_by(ijk, *d);
                    q[k + 1] = idx_at(c)? + grp(c, *g);
                }
                Some(q)
            };
            if let Some(q) = if flags & XEDGE != 0 { quad(offs[0], [([0, -1, 0], 5), ([0, -1, -1], 7), ([0, 0, -1], 3)]) } else { None } {
                add_prim(q, inside);
            }
            if let Some(q) = if flags & YEDGE != 0 { quad(offs[1], [([0, 0, -1], 12), ([-1, 0, -1], 11), ([-1, 0, 0], 10)]) } else { None } {
                add_prim(q, inside);
            }
            if let Some(q) = if flags & ZEDGE != 0 { quad(offs[2], [([0, -1, 0], 8), ([-1, -1, 0], 6), ([-1, 0, 0], 2)]) } else { None } {
                add_prim(q, !inside);
            }
        }
    }
    (points, quads, tris)
}

/// Settings of the REMESH modifier (mode VOXEL).
pub struct Settings {
    pub voxel_size: f32,
    /// `adaptivity` (0 gives only quads).
    pub adaptivity: f32,
    pub smooth_shade: bool,
}

/// `BKE_mesh_remesh_voxel` (isovalue 0, `relax_disoriented_triangles` false) and the end of `MOD_remesh.cc` `modify_mesh`.
/// Ok(None) when Blender gives no mesh (the modifier then keeps its input).
pub fn remesh(m: &TopoMesh, s: &Settings) -> Result<Option<TopoMesh>, String> {
    if s.voxel_size == 0.0 {
        return Ok(None); // "Zero voxel size cannot be solved"
    }
    let scale = s.voxel_size as f64;
    // math::ScaleMap: ArithmeticError when the determinant is (about) zero.
    let det = scale * scale * scale;
    if !(det.abs() > 3.0e-15) {
        return Err(format!("REMESH modifier: Voxel size of {:.6} too small to be solved", s.voxel_size));
    }
    let inv = 1.0 / scale;
    let pts: Vec<[f32; 3]> = m.positions.iter().map(|p| [(p[0] as f64 * inv) as f32, (p[1] as f64 * inv) as f32, (p[2] as f64 * inv) as f32]).collect();
    let (ct, _) = m.loop_triangles();
    let tris: Vec<[u32; 3]> = ct.iter().map(|t| [m.corner_verts[t[0] as usize], m.corner_verts[t[1] as usize], m.corner_verts[t[2] as usize]]).collect();
    let mesh = Mesh { pts: &pts, tris: &tris };
    let vs = scale.abs() as f32;
    let tree = mesh_to_level_set(&mesh, vs);
    let (points, quads, tris) = volume_to_mesh(&tree, scale, s.adaptivity as f64);
    if points.is_empty() || quads.len() + tris.len() == 0 {
        return Ok(None);
    }
    let mut out = TopoMesh::new(&m.name);
    out.positions = points;
    for q in &quads {
        out.corner_verts.extend_from_slice(&[q[0], q[3], q[2], q[1]]);
        out.face_offsets.push(out.corner_verts.len() as u32);
    }
    for t in &tris {
        out.corner_verts.extend_from_slice(&[t[2], t[1], t[0]]);
        out.face_offsets.push(out.corner_verts.len() as u32);
    }
    let nf = quads.len() + tris.len();
    out.calc_edges(false);
    out.material_index = vec![0; nf];
    out.sharp_face = vec![!s.smooth_shade; nf];
    out.materials = m.materials.clone();
    out.vertex_groups = m.vertex_groups.clone();
    out.calc_edges(true);
    Ok(Some(out))
}

/// `MOD_remesh.cc` `modify_mesh` with the modes BLOCKS, SMOOTH and SHARP (`dualcon`): a quad mesh
/// (maybe empty), then `mesh_smooth_set` and `mesh_calc_edges(keep_existing_edges = true)`.
pub fn remesh_dualcon(m: &TopoMesh, p: &super::dualcon::Params, smooth_shade: bool) -> Result<TopoMesh, String> {
    // Mesh::bounds_min_max (all vertices). Blender has no bounds for a mesh without vertices.
    if m.positions.is_empty() {
        return Err("REMESH modifier: a mesh without vertices is not solved (Blender has no bounds)".into());
    }
    let mut bmin = m.positions[0];
    let mut bmax = m.positions[0];
    for v in &m.positions {
        for k in 0..3 {
            bmin[k] = bmin[k].min(v[k]);
            bmax[k] = bmax[k].max(v[k]);
        }
    }
    let (ct, _) = m.loop_triangles();
    let tris: Vec<[u32; 3]> = ct.iter().map(|t| [m.corner_verts[t[0] as usize], m.corner_verts[t[1] as usize], m.corner_verts[t[2] as usize]]).collect();
    let (verts, quads) = super::dualcon::dualcon(&m.positions, &tris, bmin, bmax, p)?;
    let mut out = TopoMesh::new(&m.name);
    out.positions = verts;
    for q in &quads {
        out.corner_verts.extend_from_slice(&[q[0] as u32, q[1] as u32, q[2] as u32, q[3] as u32]);
        out.face_offsets.push(out.corner_verts.len() as u32);
    }
    let nf = quads.len();
    out.material_index = vec![0; nf];
    out.sharp_face = vec![!smooth_shade; nf];
    out.materials = m.materials.clone();
    out.vertex_groups = m.vertex_groups.clone();
    out.calc_edges(true);
    Ok(out)
}

/// Op `_mod_remesh` (MOD_remesh.cc). Args: `mode` (VOXEL, BLOCKS, SMOOTH or SHARP), `use_smooth_shade`;
/// VOXEL: `voxel_size`, `adaptivity`; the other modes: `octree_depth`, `scale`, `sharpness`,
/// `threshold`, `use_remove_disconnected`.
/// Returns `{"empty": true}` and keeps the mesh when Blender gives no result.
pub fn op_mod_remesh(bm: &mut crate::bm::BMesh, args: &serde_json::Value) -> Result<serde_json::Value, String> {
    use super::dualcon::{Mode, Params};
    use serde_json::Value;
    let f = |k: &str, d: f64| args.get(k).and_then(Value::as_f64).unwrap_or(d) as f32;
    let smooth_shade = args.get("use_smooth_shade").and_then(Value::as_bool).unwrap_or(false);
    let mode = args.get("mode").and_then(Value::as_str).unwrap_or("VOXEL");
    let dc = match mode {
        "VOXEL" => None,
        "BLOCKS" => Some(Mode::Centroid),
        "SMOOTH" => Some(Mode::MassPoint),
        "SHARP" => Some(Mode::Sharp),
        _ => return Err(format!("_mod_remesh: unknown mode {mode}")),
    };
    if let Some(mode) = dc {
        let scale = f("scale", 0.9);
        if scale == 0.0 {
            return Ok(serde_json::json!({"empty": true})); // "Zero scale cannot be solved"
        }
        let p = Params {
            mode,
            flood_fill: args.get("use_remove_disconnected").and_then(Value::as_bool).unwrap_or(true),
            threshold: f("threshold", 1.0),
            hermite_num: f("sharpness", 1.0),
            scale,
            depth: args.get("octree_depth").and_then(Value::as_i64).unwrap_or(4) as i32,
        };
        let out = remesh_dualcon(&bm.to_topo(), &p, smooth_shade)?;
        let mut nb = crate::bm::BMesh::new(bm.use_toolflags);
        nb.from_topo(&out);
        *bm = nb;
        return Ok(serde_json::json!({"verts": out.verts_len(), "faces": out.faces_len()}));
    }
    let voxel_size = f("voxel_size", 0.1);
    let adaptivity = f("adaptivity", 0.0);
    let m = bm.to_topo();
    match remesh(&m, &Settings { voxel_size, adaptivity, smooth_shade })? {
        None => Ok(serde_json::json!({"empty": true})),
        Some(out) => {
            let mut nb = crate::bm::BMesh::new(bm.use_toolflags);
            nb.from_topo(&out);
            *bm = nb;
            Ok(serde_json::json!({"verts": out.verts_len(), "faces": out.faces_len()}))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cube(h: f32) -> TopoMesh {
        let v = [[-h, -h, -h], [h, -h, -h], [h, h, -h], [-h, h, -h], [-h, -h, h], [h, -h, h], [h, h, h], [-h, h, h]];
        let f = vec![vec![0, 3, 2, 1], vec![4, 5, 6, 7], vec![0, 1, 5, 4], vec![1, 2, 6, 5], vec![2, 3, 7, 6], vec![3, 0, 4, 7]];
        TopoMesh::from_pydata("cube", &v, &[], &f).unwrap()
    }

    #[test]
    fn cube_gives_a_closed_quad_mesh() {
        let o = remesh(&cube(1.0), &Settings { voxel_size: 0.25, adaptivity: 0.0, smooth_shade: false }).unwrap().unwrap();
        assert!(o.faces_len() > 100);
        assert!(o.face_offsets.windows(2).all(|w| w[1] - w[0] == 4));
        // Closed: each edge has 2 faces.
        let mut count = vec![0u32; o.edges.len()];
        for &e in &o.corner_edges {
            count[e as usize] += 1;
        }
        assert!(count.iter().all(|&c| c == 2));
        for p in &o.positions {
            assert!(p.iter().all(|c| c.abs() < 1.2), "{p:?}");
        }
        assert!(o.sharp_face.iter().all(|&s| s));
    }

    #[test]
    fn zero_and_tiny_voxel_size() {
        assert!(remesh(&cube(1.0), &Settings { voxel_size: 0.0, adaptivity: 0.0, smooth_shade: false }).unwrap().is_none());
        assert!(remesh(&cube(1.0), &Settings { voxel_size: 1.0e-6, adaptivity: 0.0, smooth_shade: false }).is_err());
    }

    #[test]
    fn closest_point_regions() {
        let (a, b, c) = ([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]);
        assert_eq!(closest_on_triangle(a, b, c, [-1.0, -1.0, 0.0]), a);
        assert_eq!(closest_on_triangle(a, b, c, [0.25, 0.25, 1.0]), [0.25, 0.25, 0.0]);
        assert_eq!(closest_on_triangle(a, b, c, [2.0, -1.0, 0.0]), b);
    }
}
