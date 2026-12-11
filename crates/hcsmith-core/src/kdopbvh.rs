//! Port of Blender `BLI_kdopbvh.cc` (build and depth-first nearest search), float32.
//!
//! The tree build (implicit tree, `partition_nth_element`, largest-axis split) and the
//! depth-first nearest search follow Blender step by step, so a query that has ties gives the
//! same element as Blender. Only the axis sets 6 (OBB: x, y, z) and 8 (AABB) are supported here,
//! because mathutils and the mesh code use them.

const FLT_EPSILON: f32 = 1.192_092_9e-7;
/// The largest `tree_type` (as Blender).
const MAX_TREETYPE: usize = 32;
/// The hcsmith callers use 2, 4 and 8: a node keeps up to 8 children in place, so the tree
/// searches stay in the CPU cache. A wider tree keeps its children in `KdopBvh::wide`.
const COMPACT_TREETYPE: usize = 8;

/// The 13 k-DOP axes of Blender.
const KDOP_AXES: [[f32; 3]; 13] = [
    [1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
    [0.0, 0.0, 1.0],
    [1.0, 1.0, 1.0],
    [1.0, -1.0, 1.0],
    [1.0, 1.0, -1.0],
    [1.0, -1.0, -1.0],
    [1.0, 1.0, 0.0],
    [1.0, 0.0, 1.0],
    [0.0, 1.0, 1.0],
    [1.0, -1.0, 0.0],
    [1.0, 0.0, -1.0],
    [0.0, 1.0, -1.0],
];
const KDOP_AXES_LENGTH: [f32; 13] = [
    1.0,
    1.0,
    1.0,
    1.732_050_8,
    1.732_050_8,
    1.732_050_8,
    1.732_050_8,
    1.414_213_5,
    1.414_213_5,
    1.414_213_5,
    1.414_213_5,
    1.414_213_5,
    1.414_213_5,
];

#[inline]
fn dot(a: &[f32; 3], b: &[f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[derive(Clone)]
// repr(C): index, node_num, main_axis and children stay together before bv (the fields that the
// traversal reads first); measured with the find_nearest bench.
#[repr(C)]
struct Node {
    index: i32,
    node_num: u8,
    main_axis: u8,
    /// The children (unused in a tree wider than `COMPACT_TREETYPE`: see `KdopBvh::wide`).
    children: [u32; COMPACT_TREETYPE],
    bv: [f32; 26],
}

fn node_u32(i: usize) -> u32 {
    u32::try_from(i).expect("KdopBvh: node index above u32::MAX")
}

impl Node {
    #[inline]
    fn axis(&self) -> usize {
        self.main_axis as usize
    }
}

impl Default for Node {
    fn default() -> Self {
        Node { index: 0, node_num: 0, main_axis: 0, children: [0; COMPACT_TREETYPE], bv: [0.0; 26] }
    }
}

/// Blender `BVHTree`.
#[derive(Clone)]
pub struct KdopBvh {
    /// `nodearray`: leafs first, then the branches.
    arr: Vec<Node>,
    /// `nodes`: the leaf order after the build (a permutation of the leafs), then the branches.
    nodes: Vec<usize>,
    epsilon: f32,
    leaf_num: usize,
    branch_num: usize,
    start_axis: usize,
    stop_axis: usize,
    tree_type: usize,
    /// When `tree_type` is more than `COMPACT_TREETYPE`: the children of the branches, `tree_type` slots
    /// for each branch in the order of `arr` (set by `balance`). Else empty.
    wide: Vec<u32>,
}

/// Result of a nearest search (Blender `BVHTreeNearest`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Nearest {
    pub index: i32,
    pub co: [f32; 3],
    pub no: [f32; 3],
    pub dist_sq: f32,
}

fn implicit_needed_branches(tree_type: usize, leafs: usize) -> usize {
    std::cmp::max(1, (leafs as isize + tree_type as isize - 3) / (tree_type as isize - 1)) as usize
}

struct BuildHelper {
    leafs_num: i64,
    leafs_per_child: [i64; 32],
    branches_on_level: [i64; 32],
    remain_leafs: i64,
}

impl BuildHelper {
    fn new(tree_type: usize, leafs_num: usize) -> BuildHelper {
        let tt = tree_type as i64;
        let ln = leafs_num as i64;
        let mut d = BuildHelper { leafs_num: ln, leafs_per_child: [0; 32], branches_on_level: [0; 32], remain_leafs: 0 };
        d.leafs_per_child[0] = 1;
        while d.leafs_per_child[0] < ln {
            d.leafs_per_child[0] *= tt;
        }
        d.branches_on_level[0] = 1;
        let mut depth = 1;
        while depth < 32 && d.leafs_per_child[depth - 1] != 0 {
            d.branches_on_level[depth] = d.branches_on_level[depth - 1] * tt;
            d.leafs_per_child[depth] = d.leafs_per_child[depth - 1] / tt;
            depth += 1;
        }
        let remain = ln - d.leafs_per_child[1];
        let nnodes = (remain + tt - 2) / (tt - 1);
        d.remain_leafs = remain + nnodes;
        d
    }
    fn leafs_index(&self, depth: usize, child_index: i64) -> i64 {
        let min_leaf_index = child_index * self.leafs_per_child[depth - 1];
        if min_leaf_index <= self.remain_leafs {
            return min_leaf_index;
        }
        if self.leafs_per_child[depth] != 0 {
            return self.leafs_num - (self.branches_on_level[depth - 1] - child_index) * self.leafs_per_child[depth];
        }
        self.remain_leafs
    }
}

impl KdopBvh {
    /// `BLI_bvhtree_new(maxsize, epsilon, tree_type, axis)`. `axis` is 6 or 8.
    /// `tree_type` is 2 to 32 (as Blender; another value panics).
    pub fn new(maxsize: usize, epsilon: f32, tree_type: usize, axis: usize) -> KdopBvh {
        assert!((2..=MAX_TREETYPE).contains(&tree_type), "KdopBvh::new: tree_type {tree_type} is not 2 to {MAX_TREETYPE}");
        let (start_axis, stop_axis) = match axis {
            26 => (0, 13),
            18 => (7, 13),
            14 => (0, 7),
            8 => (0, 4),
            _ => (0, 3),
        };
        let numnodes = maxsize + implicit_needed_branches(tree_type, maxsize) + tree_type;
        KdopBvh {
            arr: vec![Node::default(); numnodes],
            nodes: vec![0; numnodes],
            epsilon: epsilon.max(FLT_EPSILON),
            leaf_num: 0,
            branch_num: 0,
            start_axis,
            stop_axis,
            tree_type,
            wide: Vec::new(),
        }
    }

    #[inline]
    fn is_wide(&self) -> bool {
        self.tree_type > COMPACT_TREETYPE
    }

    /// The children of the branch `node` in order. `WIDE` is `self.is_wide()`: the nearest searches (the
    /// most frequent calls) select it once, so their node loop has no branch for the storage.
    #[inline]
    fn kid_slice<const WIDE: bool>(&self, node: usize) -> &[u32] {
        debug_assert_eq!(WIDE, self.is_wide());
        let num = self.arr[node].node_num as usize;
        if WIDE {
            debug_assert!(node >= self.leaf_num, "KdopBvh: the children of a leaf");
            let o = (node - self.leaf_num) * self.tree_type;
            &self.wide[o..o + num]
        } else {
            &self.arr[node].children[..num]
        }
    }

    /// The children of the branch `node` in order (`.rev()`: the reverse order), for the searches that do
    /// not select `WIDE` once.
    #[inline]
    fn kids(&self, node: usize) -> impl DoubleEndedIterator<Item = usize> + '_ {
        let slice = if self.is_wide() { self.kid_slice::<true>(node) } else { self.kid_slice::<false>(node) };
        slice.iter().map(|&c| c as usize)
    }

    fn set_child(&mut self, parent: usize, i: usize, child: usize) {
        let c = node_u32(child);
        if self.is_wide() {
            self.wide[(parent - self.leaf_num) * self.tree_type + i] = c;
        } else {
            self.arr[parent].children[i] = c;
        }
    }

    pub fn leaf_num(&self) -> usize {
        self.leaf_num
    }

    fn minmax_init(&mut self, n: usize) {
        for a in self.start_axis..self.stop_axis {
            self.arr[n].bv[2 * a] = f32::MAX;
            self.arr[n].bv[2 * a + 1] = -f32::MAX;
        }
    }

    /// `BLI_bvhtree_insert`.
    pub fn insert(&mut self, index: i32, co: &[[f32; 3]]) {
        let n = self.leaf_num;
        self.nodes[n] = n;
        self.leaf_num += 1;
        self.minmax_init(n);
        for p in co {
            for a in self.start_axis..self.stop_axis {
                let v = dot(p, &KDOP_AXES[a]);
                let bv = &mut self.arr[n].bv;
                bv[2 * a] = v.min(bv[2 * a]);
                bv[2 * a + 1] = v.max(bv[2 * a + 1]);
            }
        }
        self.arr[n].index = index;
        for a in self.start_axis..self.stop_axis {
            let d = self.epsilon * KDOP_AXES_LENGTH[a];
            self.arr[n].bv[2 * a] -= d;
            self.arr[n].bv[2 * a + 1] += d;
        }
    }

    fn key(&self, leaf_pos: usize, axis: usize) -> f32 {
        self.arr[self.nodes[leaf_pos]].bv[axis]
    }

    fn insertion_sort(&mut self, lo: usize, hi: usize, axis: usize) {
        for i in lo..hi {
            let mut j = i;
            let t = self.nodes[i];
            let tk = self.arr[t].bv[axis];
            while j != lo && tk < self.key(j - 1, axis) {
                self.nodes[j] = self.nodes[j - 1];
                j -= 1;
            }
            self.nodes[j] = t;
        }
    }

    fn partition(&mut self, lo: usize, hi: usize, x: f32, axis: usize) -> usize {
        let (mut i, mut j) = (lo as isize, hi as isize);
        loop {
            while self.key(i as usize, axis) < x {
                i += 1;
            }
            j -= 1;
            while x < self.key(j as usize, axis) {
                j -= 1;
            }
            if !(i < j) {
                return i as usize;
            }
            self.nodes.swap(i as usize, j as usize);
            i += 1;
        }
    }

    fn median_of_3(&self, lo: usize, mid: usize, hi: usize, axis: usize) -> f32 {
        let (l, m, h) = (self.key(lo, axis), self.key(mid, axis), self.key(hi, axis));
        if m < l {
            if h < m {
                return m;
            }
            if h < l {
                return h;
            }
            return l;
        }
        if h < m {
            if h < l {
                return l;
            }
            return h;
        }
        m
    }

    fn partition_nth_element(&mut self, mut begin: usize, mut end: usize, n: usize, axis: usize) {
        while end - begin > 3 {
            let x = self.median_of_3(begin, (begin + end) / 2, end - 1, axis);
            let cut = self.partition(begin, end, x, axis);
            if cut <= n {
                begin = cut;
            } else {
                end = cut;
            }
        }
        self.insertion_sort(begin, end, axis);
    }

    fn refit(&mut self, node: usize, start: usize, end: usize) {
        self.minmax_init(node);
        for j in start..end {
            let src = self.arr[self.nodes[j]].bv;
            for a in self.start_axis..self.stop_axis {
                let bv = &mut self.arr[node].bv;
                bv[2 * a] = src[2 * a].min(bv[2 * a]);
                bv[2 * a + 1] = src[2 * a + 1].max(bv[2 * a + 1]);
            }
        }
    }

    fn largest_axis(bv: &[f32; 26]) -> usize {
        let m = [bv[1] - bv[0], bv[3] - bv[2], bv[5] - bv[4]];
        if m[0] > m[1] {
            if m[0] > m[2] {
                return 1;
            }
            return 5;
        }
        if m[1] > m[2] {
            return 3;
        }
        5
    }

    /// `BLI_bvhtree_balance`.
    pub fn balance(&mut self) {
        let leafs_num = self.leaf_num;
        if leafs_num == 0 {
            // Blender builds an empty root with no children.
            let root = self.leaf_num;
            self.arr[root].node_num = 0;
            self.minmax_init(root);
            self.branch_num = 1;
            self.nodes[root] = root;
            return;
        }
        // branches_array[k] = arr[leaf_num - 1 + k]; the root is branches_array[1].
        let base = leafs_num - 1;
        let tree_type = self.tree_type;
        let tree_offset = 2 - tree_type as i64;
        let branches_num = implicit_needed_branches(tree_type, leafs_num);
        if self.is_wide() {
            self.wide = vec![0; branches_num * tree_type];
        }
        if leafs_num == 1 {
            let root = base + 1;
            self.refit(root, 0, 1);
            self.arr[root].main_axis = (Self::largest_axis(&self.arr[root].bv) / 2) as u8;
            self.arr[root].node_num = 1;
            self.set_child(root, 0, self.nodes[0]);
        } else {
            let data = BuildHelper::new(tree_type, leafs_num);
            let mut i: i64 = 1;
            let mut depth = 1usize;
            while i <= branches_num as i64 {
                let first_of_next_level = i * tree_type as i64 + tree_offset;
                let i_stop = std::cmp::min(first_of_next_level, branches_num as i64 + 1);
                for j in i..i_stop {
                    let parent = base + j as usize;
                    let parent_level_index = j - i;
                    let begin = data.leafs_index(depth, parent_level_index) as usize;
                    let end = data.leafs_index(depth, parent_level_index + 1) as usize;
                    self.refit(parent, begin, end);
                    let split_axis = Self::largest_axis(&self.arr[parent].bv);
                    self.arr[parent].main_axis = (split_axis / 2) as u8;
                    let mut nth = [0usize; MAX_TREETYPE + 1];
                    nth[0] = begin;
                    nth[tree_type] = end;
                    for k in 1..tree_type {
                        let child_index = j * tree_type as i64 + tree_offset + k as i64;
                        nth[k] = data.leafs_index(depth + 1, child_index - first_of_next_level) as usize;
                    }
                    for k in 0..tree_type - 1 {
                        if nth[k] >= nth[tree_type] {
                            break;
                        }
                        self.partition_nth_element(nth[k], nth[tree_type], nth[k + 1], split_axis);
                    }
                    let mut k = 0;
                    while k < tree_type {
                        let child_index = j * tree_type as i64 + tree_offset + k as i64;
                        let cli = child_index - first_of_next_level;
                        let cb = data.leafs_index(depth + 1, cli);
                        let ce = data.leafs_index(depth + 1, cli + 1);
                        if ce - cb > 1 {
                            self.set_child(parent, k, base + child_index as usize);
                        } else if ce - cb == 1 {
                            self.set_child(parent, k, self.nodes[cb as usize]);
                        } else {
                            break;
                        }
                        k += 1;
                    }
                    self.arr[parent].node_num = k as u8;
                }
                i = first_of_next_level;
                depth += 1;
            }
        }
        self.branch_num = branches_num;
        for b in 0..self.branch_num {
            self.nodes[self.leaf_num + b] = self.leaf_num + b;
        }
    }

    /// The squared distance from `proj` to the box of `node`, as Blender `dfs_find_nearest_dfs` clamps
    /// it (with `<` and `>`). `calc_nearest_point_squared` below uses `max` and `min`; the two give
    /// different results only for NaN, so both are kept.
    #[inline]
    fn nearest_point_sq(&self, proj: &[f32; 13], node: usize) -> f32 {
        let bv = &self.arr[node].bv;
        let mut d = [0.0f32; 3];
        for i in 0..3 {
            let mut v = proj[i];
            if bv[2 * i] > v {
                v = bv[2 * i];
            }
            if bv[2 * i + 1] < v {
                v = bv[2 * i + 1];
            }
            d[i] = proj[i] - v;
        }
        d[0] * d[0] + d[1] * d[1] + d[2] * d[2]
    }

    /// `BLI_bvhtree_find_nearest` with a leaf callback `cb(index, co, &mut nearest)`.
    /// `nearest` is the start value (Blender passes `dist_sq = max_dist^2`, index -1).
    pub fn find_nearest<F: FnMut(i32, &[f32; 3], &mut Nearest)>(&self, co: [f32; 3], nearest: &mut Nearest, mut cb: F) -> i32 {
        if self.leaf_num == 0 || self.branch_num == 0 {
            return nearest.index;
        }
        let root = self.nodes[self.leaf_num];
        let mut proj = [0.0f32; 13];
        for a in self.start_axis..self.stop_axis {
            proj[a] = dot(&co, &KDOP_AXES[a]);
        }
        if self.nearest_point_sq(&proj, root) >= nearest.dist_sq {
            return nearest.index;
        }
        if !self.is_wide() {
            self.dfs_nearest::<F, false>(&proj, &co, root, nearest, &mut cb);
        } else {
            self.dfs_nearest::<F, true>(&proj, &co, root, nearest, &mut cb);
        }
        nearest.index
    }

    /// `BLI_bvhtree_find_nearest` without a leaf callback (`BVHTreeFromMesh::nearest_callback` is null,
    /// as for `Mesh::bvh_verts`): a leaf sets the nearest to the point of its bounding box (inflated by
    /// the tree epsilon) that is nearest to `co`, and its squared distance.
    pub fn find_nearest_bv(&self, co: [f32; 3], nearest: &mut Nearest) -> i32 {
        if self.leaf_num == 0 || self.branch_num == 0 {
            return nearest.index;
        }
        let root = self.nodes[self.leaf_num];
        let mut proj = [0.0f32; 13];
        for a in self.start_axis..self.stop_axis {
            proj[a] = dot(&co, &KDOP_AXES[a]);
        }
        if self.nearest_point_sq(&proj, root) >= nearest.dist_sq {
            return nearest.index;
        }
        if !self.is_wide() {
            self.dfs_nearest_bv::<false>(&proj, root, nearest);
        } else {
            self.dfs_nearest_bv::<true>(&proj, root, nearest);
        }
        nearest.index
    }

    fn dfs_nearest_bv<const WIDE: bool>(&self, proj: &[f32; 13], node: usize, nearest: &mut Nearest) {
        let n = &self.arr[node];
        if n.node_num == 0 {
            // calc_nearest_point_squared(proj, node, nearest.co)
            let bv = &n.bv;
            let mut c = [0.0f32; 3];
            for i in 0..3 {
                let mut val = proj[i];
                if bv[2 * i] > val {
                    val = bv[2 * i];
                }
                if bv[2 * i + 1] < val {
                    val = bv[2 * i + 1];
                }
                c[i] = val;
            }
            nearest.index = n.index;
            nearest.dist_sq = len_squared_v3v3(&[proj[0], proj[1], proj[2]], &c);
            nearest.co = c;
            return;
        }
        let kids = self.kid_slice::<WIDE>(node);
        let first = &self.arr[kids[0] as usize];
        if proj[n.axis()] <= first.bv[n.axis() * 2 + 1] {
            for c in kids.iter().map(|&c| c as usize) {
                if self.nearest_point_sq(proj, c) >= nearest.dist_sq {
                    continue;
                }
                self.dfs_nearest_bv::<WIDE>(proj, c, nearest);
            }
        } else {
            for c in kids.iter().rev().map(|&c| c as usize) {
                if self.nearest_point_sq(proj, c) >= nearest.dist_sq {
                    continue;
                }
                self.dfs_nearest_bv::<WIDE>(proj, c, nearest);
            }
        }
    }

    fn dfs_nearest<F: FnMut(i32, &[f32; 3], &mut Nearest), const WIDE: bool>(&self, proj: &[f32; 13], co: &[f32; 3], node: usize, nearest: &mut Nearest, cb: &mut F) {
        let n = &self.arr[node];
        if n.node_num == 0 {
            cb(n.index, co, nearest);
            return;
        }
        let kids = self.kid_slice::<WIDE>(node);
        let first = &self.arr[kids[0] as usize];
        if proj[n.axis()] <= first.bv[n.axis() * 2 + 1] {
            for c in kids.iter().map(|&c| c as usize) {
                if self.nearest_point_sq(proj, c) >= nearest.dist_sq {
                    continue;
                }
                self.dfs_nearest::<F, WIDE>(proj, co, c, nearest, cb);
            }
        } else {
            for c in kids.iter().rev().map(|&c| c as usize) {
                if self.nearest_point_sq(proj, c) >= nearest.dist_sq {
                    continue;
                }
                self.dfs_nearest::<F, WIDE>(proj, co, c, nearest, cb);
            }
        }
    }
}

/// Blender `IsectRayPrecalc` (watertight ray-triangle test).
#[derive(Clone, Copy, Debug)]
pub struct IsectRayPrecalc {
    pub kx: usize,
    pub ky: usize,
    pub kz: usize,
    pub sx: f32,
    pub sy: f32,
    pub sz: f32,
}

/// Blender `BVHTreeRay`.
#[derive(Clone, Copy, Debug)]
pub struct Ray {
    pub origin: [f32; 3],
    pub direction: [f32; 3],
    pub radius: f32,
    pub isect_precalc: IsectRayPrecalc,
}

/// Blender `BVHTreeRayHit`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RayHit {
    pub index: i32,
    pub co: [f32; 3],
    pub no: [f32; 3],
    pub dist: f32,
}

struct RayCastData<'a, F> {
    ray: Ray,
    ray_dot_axis: [f32; 3],
    idot_axis: [f32; 3],
    index: [usize; 6],
    hit: &'a mut RayHit,
    cb: F,
}

/// `std::max(a, b)` of C++: `(a < b) ? b : a`.
#[inline]
fn max_std(a: f32, b: f32) -> f32 {
    if a < b { b } else { a }
}

/// `std::min(a, b)` of C++: `(b < a) ? b : a`.
#[inline]
fn min_std(a: f32, b: f32) -> f32 {
    if b < a { b } else { a }
}

/// Blender `axis_dominant_v3_single`.
pub fn axis_dominant_v3_single(v: &[f32; 3]) -> usize {
    let (x, y, z) = (v[0].abs(), v[1].abs(), v[2].abs());
    if x > y {
        if x > z { 0 } else { 2 }
    } else if y > z {
        1
    } else {
        2
    }
}

/// Blender `isect_ray_tri_watertight_v3_precalc`.
pub fn isect_ray_tri_watertight_v3_precalc(dir: &[f32; 3]) -> IsectRayPrecalc {
    let kz = axis_dominant_v3_single(dir);
    let mut kx = if kz != 2 { kz + 1 } else { 0 };
    let mut ky = if kx != 2 { kx + 1 } else { 0 };
    if dir[kz] < 0.0 {
        std::mem::swap(&mut kx, &mut ky);
    }
    let inv_dir_z = 1.0f32 / dir[kz];
    IsectRayPrecalc { kx, ky, kz, sx: dir[kx] * inv_dir_z, sy: dir[ky] * inv_dir_z, sz: inv_dir_z }
}

/// Blender `isect_ray_tri_watertight_v3`: the ray distance (lambda), or None.
pub fn isect_ray_tri_watertight_v3(o: &[f32; 3], p: &IsectRayPrecalc, v0: &[f32; 3], v1: &[f32; 3], v2: &[f32; 3]) -> Option<f32> {
    let (kx, ky, kz) = (p.kx, p.ky, p.kz);
    let a = [v0[0] - o[0], v0[1] - o[1], v0[2] - o[2]];
    let b = [v1[0] - o[0], v1[1] - o[1], v1[2] - o[2]];
    let c = [v2[0] - o[0], v2[1] - o[1], v2[2] - o[2]];
    let (a_kx, a_ky, a_kz) = (a[kx], a[ky], a[kz]);
    let (b_kx, b_ky, b_kz) = (b[kx], b[ky], b[kz]);
    let (c_kx, c_ky, c_kz) = (c[kx], c[ky], c[kz]);
    let ax = a_kx - p.sx * a_kz;
    let ay = a_ky - p.sy * a_kz;
    let bx = b_kx - p.sx * b_kz;
    let by = b_ky - p.sy * b_kz;
    let cx = c_kx - p.sx * c_kz;
    let cy = c_ky - p.sy * c_kz;
    let u = cx * by - cy * bx;
    let v = ax * cy - ay * cx;
    let w = bx * ay - by * ax;
    if (u < 0.0 || v < 0.0 || w < 0.0) && (u > 0.0 || v > 0.0 || w > 0.0) {
        return None;
    }
    let det = u + v + w;
    if det == 0.0 || !det.is_finite() {
        return None;
    }
    let sign_det = det.to_bits() & 0x8000_0000;
    let t = (u * a_kz + v * b_kz + w * c_kz) * p.sz;
    let sign_t = f32::from_bits(t.to_bits() ^ sign_det);
    if sign_t < 0.0 {
        return None;
    }
    let inv_det = 1.0f32 / det;
    Some(t * inv_det)
}

#[inline]
fn sub3(a: &[f32; 3], b: &[f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn cross3(a: &[f32; 3], b: &[f32; 3]) -> [f32; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

/// Blender `normalize_v3` (returns the vector and the old length).
pub fn normalize_v3(a: [f32; 3]) -> ([f32; 3], f32) {
    let d = dot(&a, &a);
    if d > 1.0e-35 {
        let d = d.sqrt();
        let f = 1.0f32 / d;
        ([a[0] * f, a[1] * f, a[2] * f], d)
    } else {
        ([0.0; 3], 0.0)
    }
}

/// Blender `normal_tri_v3`.
pub fn normal_tri_v3(v1: &[f32; 3], v2: &[f32; 3], v3: &[f32; 3]) -> [f32; 3] {
    let n1 = [v1[0] - v2[0], v1[1] - v2[1], v1[2] - v2[2]];
    let n2 = [v2[0] - v3[0], v2[1] - v3[1], v2[2] - v3[2]];
    let n = [n1[1] * n2[2] - n1[2] * n2[1], n1[2] * n2[0] - n1[0] * n2[2], n1[0] * n2[1] - n1[1] * n2[0]];
    normalize_v3(n).0
}

fn get_lowest_root(a: f32, b: f32, c: f32, max_r: f32) -> Option<f32> {
    let determinant = b * b - 4.0f32 * a * c;
    if determinant >= 0.0 {
        let sqrt_d = determinant.sqrt();
        let mut r1 = (-b - sqrt_d) / (2.0f32 * a);
        let mut r2 = (-b + sqrt_d) / (2.0f32 * a);
        if r1 > r2 {
            std::mem::swap(&mut r1, &mut r2);
        }
        if r1 > 0.0 && r1 < max_r {
            return Some(r1);
        }
        if r2 > 0.0 && r2 < max_r {
            return Some(r2);
        }
    }
    None
}

/// Blender `isect_sweeping_sphere_tri_v3`: (lambda, hit point) or None.
pub fn isect_sweeping_sphere_tri_v3(p1: &[f32; 3], p2: &[f32; 3], radius: f32, v0: &[f32; 3], v1: &[f32; 3], v2: &[f32; 3]) -> Option<(f32, [f32; 3])> {
    let radius2 = radius * radius;
    let e1 = sub3(v1, v0);
    let e2 = sub3(v2, v0);
    let vel = sub3(p2, p1);
    let mut nor = normalize_v3(cross3(&e1, &e2)).0;
    if dot(&nor, &vel) > 0.0 {
        nor = [-nor[0], -nor[1], -nor[2]];
    }
    let a = dot(p1, &nor) - dot(v0, &nor);
    let nordotv = dot(&nor, &vel);
    if nordotv.abs() < 0.000001 {
        if a.abs() >= radius {
            return None;
        }
    } else {
        let mut t0 = (-a + radius) / nordotv;
        let mut t1 = (-a - radius) / nordotv;
        if t0 > t1 {
            std::mem::swap(&mut t0, &mut t1);
        }
        if t0 > 1.0 || t1 < 0.0 {
            return None;
        }
        /* CLAMP(t0, 0, 1) */
        if t0 < 0.0 {
            t0 = 0.0;
        } else if t0 > 1.0 {
            t0 = 1.0;
        }
        let point = [
            p1[0] + vel[0] * t0 - nor[0] * radius,
            p1[1] + vel[1] * t0 - nor[1] * radius,
            p1[2] + vel[2] * t0 - nor[2] * radius,
        ];
        let a = dot(&e1, &e1);
        let b = dot(&e1, &e2);
        let c = dot(&e2, &e2);
        let temp = sub3(&point, v0);
        let d = dot(&temp, &e1);
        let e = dot(&temp, &e2);
        let x = d * c - e * b;
        let y = e * a - d * b;
        let z = x + y - (a * c - b * b);
        if z <= 0.0 && (x >= 0.0 && y >= 0.0) {
            return Some((t0, point));
        }
    }

    let mut r_lambda = 1.0f32;
    let mut ipoint = [0.0f32; 3];
    let mut found = false;

    /* test points */
    let a = dot(&vel, &vel);
    for v in [v0, v1, v2] {
        let temp = sub3(p1, v);
        let b = 2.0f32 * dot(&vel, &temp);
        let c = dot(&temp, &temp) - radius2;
        if let Some(r) = get_lowest_root(a, b, c, r_lambda) {
            r_lambda = r;
            ipoint = *v;
            found = true;
        }
    }

    /* test edges */
    let e3 = sub3(v2, v1);
    let edge_test = |e: &[f32; 3], bv: &[f32; 3], base: &[f32; 3], r_lambda: &mut f32, ipoint: &mut [f32; 3], found: &mut bool| {
        let elen2 = dot(e, e);
        let edotv = dot(e, &vel);
        let edotbv = dot(e, bv);
        let a = elen2 * -dot(&vel, &vel) + edotv * edotv;
        let b = 2.0f32 * (elen2 * dot(&vel, bv) - edotv * edotbv);
        let c = elen2 * (radius2 - dot(bv, bv)) + edotbv * edotbv;
        if let Some(new_lambda) = get_lowest_root(a, b, c, *r_lambda) {
            let ee = (edotv * new_lambda - edotbv) / elen2;
            if (0.0..=1.0).contains(&ee) {
                *r_lambda = new_lambda;
                let m = [e[0] * ee, e[1] * ee, e[2] * ee];
                *ipoint = [m[0] + base[0], m[1] + base[1], m[2] + base[2]];
                *found = true;
            }
        }
    };
    let bv = sub3(v0, p1);
    edge_test(&e1, &bv, v0, &mut r_lambda, &mut ipoint, &mut found);
    edge_test(&e2, &bv, v0, &mut r_lambda, &mut ipoint, &mut found);
    let bv = sub3(v1, p1);
    edge_test(&e3, &bv, v1, &mut r_lambda, &mut ipoint, &mut found);

    if found { Some((r_lambda, ipoint)) } else { None }
}

/// Blender `bvhtree_ray_tri_intersection` (watertight): the distance, or `FLT_MAX`.
pub fn bvhtree_ray_tri_intersection(ray: &Ray, v0: &[f32; 3], v1: &[f32; 3], v2: &[f32; 3]) -> f32 {
    isect_ray_tri_watertight_v3(&ray.origin, &ray.isect_precalc, v0, v1, v2).unwrap_or(f32::MAX)
}

/// Blender `bvhtree_sphereray_tri_intersection`: the distance, or `FLT_MAX`.
pub fn bvhtree_sphereray_tri_intersection(ray: &Ray, radius: f32, m_dist: f32, v0: &[f32; 3], v1: &[f32; 3], v2: &[f32; 3]) -> f32 {
    let o = &ray.origin;
    let d = &ray.direction;
    let p1 = [o[0] + d[0] * m_dist, o[1] + d[1] * m_dist, o[2] + d[2] * m_dist];
    match isect_sweeping_sphere_tri_v3(o, &p1, radius, v0, v1, v2) {
        Some((idist, _)) => idist * m_dist,
        None => f32::MAX,
    }
}

/// Blender `isect_tri_tri_v3` (`isect_tri_tri_v3_ex`): the two points of the intersection.
pub fn isect_tri_tri_v3(tri_a: &[[f32; 3]; 3], tri_b: &[[f32; 3]; 3]) -> Option<([f32; 3], [f32; 3])> {
    let subd = |a: &[f32; 3], b: &[f32; 3]| [a[0] as f64 - b[0] as f64, a[1] as f64 - b[1] as f64, a[2] as f64 - b[2] as f64];
    let crossd = |a: &[f64], b: &[f64]| [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
    let dotdf = |a: &[f64], b: &[f32; 3]| a[0] * b[0] as f64 + a[1] * b[1] as f64 + a[2] * b[2] as f64;
    let mut side = [[0.0f32; 3]; 2];

    let ba = subd(&tri_a[0], &tri_a[1]);
    let bc = subd(&tri_a[2], &tri_a[1]);
    let c = crossd(&ba, &bc);
    let plane_a = [c[0], c[1], c[2], -dotdf(&c, &tri_a[1])];
    for k in 0..3 {
        side[1][k] = (dotdf(&plane_a, &tri_b[k]) + plane_a[3]) as f32;
    }
    if side[1][0] == 0.0 && side[1][1] == 0.0 && side[1][2] == 0.0 {
        return None;
    }
    let s = &side[1];
    if (s[0] != 0.0 && s[1] != 0.0 && s[2] != 0.0) && (s[0] < 0.0) == (s[1] < 0.0) && (s[0] < 0.0) == (s[2] < 0.0) {
        return None;
    }
    let ba = subd(&tri_b[0], &tri_b[1]);
    let bc = subd(&tri_b[2], &tri_b[1]);
    let c = crossd(&ba, &bc);
    let plane_b = [c[0], c[1], c[2], -dotdf(&c, &tri_b[1])];
    for k in 0..3 {
        side[0][k] = (dotdf(&plane_b, &tri_a[k]) + plane_b[3]) as f32;
    }
    let s = &side[0];
    if (s[0] != 0.0 && s[1] != 0.0 && s[2] != 0.0) && (s[0] < 0.0) == (s[1] < 0.0) && (s[0] < 0.0) == (s[2] < 0.0) {
        return None;
    }
    let isect_dir = crossd(&plane_a, &plane_b);
    let interp = |a: &[f32; 3], b: &[f32; 3], t: f32| {
        let s = 1.0f32 - t;
        [s * a[0] + t * b[0], s * a[1] + t * b[1], s * a[2] + t * b[2]]
    };
    let mut rmin = [0.0f32; 2];
    let mut rmax = [0.0f32; 2];
    let mut loc = [[[0.0f32; 3]; 2]; 2];
    for i in 0..2 {
        let tri = if i == 0 { tri_a } else { tri_b };
        let sd = side[i];
        let mut tri_i = if (sd[0] != 0.0 && sd[1] != 0.0) && (sd[0] < 0.0) == (sd[1] < 0.0) {
            [1usize, 2, 0]
        } else if (sd[1] != 0.0 && sd[2] != 0.0) && (sd[1] < 0.0) == (sd[2] < 0.0) {
            [2, 0, 1]
        } else {
            [0, 1, 2]
        };
        let dot_b = dotdf(&isect_dir, &tri[tri_i[1]]);
        let sidec = sd[tri_i[1]];
        if sidec != 0.0 {
            let dot_a = dotdf(&isect_dir, &tri[tri_i[0]]);
            let dot_c = dotdf(&isect_dir, &tri[tri_i[2]]);
            let mut fac0 = sidec / (sidec - sd[tri_i[0]]);
            let mut fac1 = sidec / (sidec - sd[tri_i[2]]);
            let mut offset0 = fac0 as f64 * (dot_a - dot_b);
            let mut offset1 = fac1 as f64 * (dot_c - dot_b);
            if offset0 > offset1 {
                std::mem::swap(&mut offset0, &mut offset1);
                std::mem::swap(&mut fac0, &mut fac1);
                tri_i.swap(0, 2);
            }
            rmin[i] = (dot_b + offset0) as f32;
            rmax[i] = (dot_b + offset1) as f32;
            loc[i][0] = interp(&tri[tri_i[1]], &tri[tri_i[0]], fac0);
            loc[i][1] = interp(&tri[tri_i[1]], &tri[tri_i[2]], fac1);
        } else {
            rmin[i] = dot_b as f32;
            rmax[i] = dot_b as f32;
            loc[i][0] = tri[tri_i[1]];
            loc[i][1] = tri[tri_i[1]];
        }
    }
    if rmax[0] > rmin[1] && rmin[0] < rmax[1] {
        if rmin[0] >= rmin[1] {
            if rmax[0] <= rmax[1] {
                return Some((loc[0][0], loc[0][1]));
            }
            return Some((loc[0][0], loc[1][1]));
        }
        if rmax[0] <= rmax[1] {
            return Some((loc[0][1], loc[1][0]));
        }
        return Some((loc[1][0], loc[1][1]));
    }
    None
}

/// `KDOPBVH_THREAD_LEAF_THRESHOLD` of a release build.
const KDOPBVH_THREAD_LEAF_THRESHOLD: usize = 1024;

impl KdopBvh {
    fn root(&self) -> usize {
        self.nodes[self.leaf_num]
    }

    /// `calc_nearest_point_squared` (AABB hull of the first 3 axes).
    fn calc_nearest_point_squared(&self, p: &[f32; 3], node: usize) -> f32 {
        let bv = &self.arr[node].bv;
        let mut n = [0.0f32; 3];
        for i in 0..3 {
            let mut val = p[i];
            val = max_std(bv[2 * i], val);
            val = min_std(bv[2 * i + 1], val);
            n[i] = val;
        }
        len_squared_v3v3(p, &n)
    }

    fn fast_ray_nearest_hit<F>(&self, d: &RayCastData<'_, F>, node: usize) -> f32 {
        let bv = &self.arr[node].bv;
        let o = &d.ray.origin;
        let t1x = (bv[d.index[0]] - o[0]) * d.idot_axis[0];
        let t2x = (bv[d.index[1]] - o[0]) * d.idot_axis[0];
        let t1y = (bv[d.index[2]] - o[1]) * d.idot_axis[1];
        let t2y = (bv[d.index[3]] - o[1]) * d.idot_axis[1];
        let t1z = (bv[d.index[4]] - o[2]) * d.idot_axis[2];
        let t2z = (bv[d.index[5]] - o[2]) * d.idot_axis[2];
        let hd = d.hit.dist;
        if (t1x > t2y || t2x < t1y || t1x > t2z || t2x < t1z || t1y > t2z || t2y < t1z)
            || (t2x < 0.0 || t2y < 0.0 || t2z < 0.0)
            || (t1x > hd || t1y > hd || t1z > hd)
        {
            return f32::MAX;
        }
        /* std::max({t1x, t1y, t1z}) */
        let mut m = t1x;
        if m < t1y {
            m = t1y;
        }
        if m < t1z {
            m = t1z;
        }
        m
    }

    fn ray_nearest_hit<F>(&self, d: &RayCastData<'_, F>, node: usize) -> f32 {
        let bv = &self.arr[node].bv;
        let mut low = 0.0f32;
        let mut upper = d.hit.dist;
        for i in 0..3 {
            let (b0, b1) = (bv[2 * i], bv[2 * i + 1]);
            if d.ray_dot_axis[i] == 0.0 {
                if d.ray.origin[i] < b0 - d.ray.radius || d.ray.origin[i] > b1 + d.ray.radius {
                    return f32::MAX;
                }
            } else {
                let ll = (b0 - d.ray.radius - d.ray.origin[i]) / d.ray_dot_axis[i];
                let lu = (b1 + d.ray.radius - d.ray.origin[i]) / d.ray_dot_axis[i];
                if d.ray_dot_axis[i] > 0.0 {
                    low = max_std(ll, low);
                    upper = min_std(lu, upper);
                } else {
                    low = max_std(lu, low);
                    upper = min_std(ll, upper);
                }
                if low > upper {
                    return f32::MAX;
                }
            }
        }
        low
    }

    fn dfs_raycast<F: FnMut(i32, &Ray, &mut RayHit)>(&self, d: &mut RayCastData<'_, F>, node: usize) {
        let dist = if d.ray.radius == 0.0 { self.fast_ray_nearest_hit(d, node) } else { self.ray_nearest_hit(d, node) };
        if dist >= d.hit.dist {
            return;
        }
        let n = &self.arr[node];
        if n.node_num == 0 {
            let ray = d.ray;
            (d.cb)(n.index, &ray, d.hit);
        } else if d.ray_dot_axis[n.axis()] > 0.0 {
            for c in self.kids(node) {
                self.dfs_raycast(d, c);
            }
        } else {
            for c in self.kids(node).rev() {
                self.dfs_raycast(d, c);
            }
        }
    }

    /// `BLI_bvhtree_ray_cast` (watertight precalc) with a leaf callback `cb(index, ray, hit)`.
    /// `hit` is the start value (mathutils passes `dist = max_dist`, index -1).
    pub fn ray_cast<F: FnMut(i32, &Ray, &mut RayHit)>(&self, co: [f32; 3], dir: [f32; 3], radius: f32, hit: &mut RayHit, cb: F) -> i32 {
        let mut ray_dot_axis = [0.0f32; 3];
        let mut idot_axis = [0.0f32; 3];
        let mut index = [0usize; 6];
        for i in 0..3 {
            ray_dot_axis[i] = dot(&dir, &KDOP_AXES[i]);
            if ray_dot_axis[i].abs() < FLT_EPSILON {
                ray_dot_axis[i] = 0.0;
                idot_axis[i] = f32::MAX;
            } else {
                idot_axis[i] = 1.0f32 / ray_dot_axis[i];
            }
            index[2 * i] = if idot_axis[i] < 0.0 { 1 } else { 0 };
            index[2 * i + 1] = 1 - index[2 * i];
            index[2 * i] += 2 * i;
            index[2 * i + 1] += 2 * i;
        }
        let ray = Ray { origin: co, direction: dir, radius, isect_precalc: isect_ray_tri_watertight_v3_precalc(&dir) };
        if self.leaf_num == 0 {
            return hit.index;
        }
        let root = self.root();
        let mut d = RayCastData { ray, ray_dot_axis, idot_axis, index, hit, cb };
        self.dfs_raycast(&mut d, root);
        d.hit.index
    }

    fn dfs_range_query<F: FnMut(i32, &[f32; 3], f32)>(&self, center: &[f32; 3], radius_sq: f32, node: usize, hits: &mut i32, cb: &mut F) {
        let n = &self.arr[node];
        if n.node_num == 0 {
            return;
        }
        for c in self.kids(node) {
            let dist_sq = self.calc_nearest_point_squared(center, c);
            if dist_sq < radius_sq {
                if self.arr[c].node_num == 0 {
                    *hits += 1;
                    cb(self.arr[c].index, center, dist_sq);
                } else {
                    self.dfs_range_query(center, radius_sq, c, hits, cb);
                }
            }
        }
    }

    /// `BLI_bvhtree_range_query` with a leaf callback `cb(index, center, dist_sq_bvh)`.
    pub fn range_query<F: FnMut(i32, &[f32; 3], f32)>(&self, co: [f32; 3], radius: f32, mut cb: F) -> i32 {
        let radius_sq = radius * radius;
        let mut hits = 0;
        if self.leaf_num == 0 {
            return 0;
        }
        let root = self.root();
        let dist_sq = self.calc_nearest_point_squared(&co, root);
        if dist_sq < radius_sq {
            if self.arr[root].node_num == 0 {
                hits += 1;
                cb(self.arr[root].index, &co, dist_sq);
            } else {
                self.dfs_range_query(&co, radius_sq, root, &mut hits, &mut cb);
            }
        }
        hits
    }

    fn tree_overlap_test(a: &KdopBvh, n1: usize, b: &KdopBvh, n2: usize, start_axis: usize, stop_axis: usize) -> bool {
        let bv1 = &a.arr[n1].bv;
        let bv2 = &b.arr[n2].bv;
        for ax in start_axis..stop_axis {
            if bv1[2 * ax] > bv2[2 * ax + 1] || bv2[2 * ax] > bv1[2 * ax + 1] {
                return false;
            }
        }
        true
    }

    #[allow(clippy::too_many_arguments)]
    fn tree_overlap_traverse_cb<F: FnMut(i32, i32) -> bool>(
        t1: &KdopBvh,
        n1: usize,
        t2: &KdopBvh,
        n2: usize,
        same_tree: bool,
        axes: (usize, usize),
        out: &mut Vec<(i32, i32)>,
        cb: &mut F,
    ) {
        if !Self::tree_overlap_test(t1, n1, t2, n2, axes.0, axes.1) {
            return;
        }
        let a = &t1.arr[n1];
        if a.node_num == 0 {
            let b = &t2.arr[n2];
            if b.node_num == 0 {
                if same_tree && n1 == n2 {
                    return;
                }
                if cb(a.index, b.index) {
                    out.push((a.index, b.index));
                }
            } else {
                for c in t2.kids(n2) {
                    Self::tree_overlap_traverse_cb(t1, n1, t2, c, same_tree, axes, out, cb);
                }
            }
        } else {
            for c in t1.kids(n1) {
                Self::tree_overlap_traverse_cb(t1, c, t2, n2, same_tree, axes, out, cb);
            }
        }
    }

    /// `BLI_bvhtree_overlap(tree1, tree2, callback)` (flags `USE_THREADING | RETURN_PAIRS`).
    /// The pair order is the order of Blender: one stack for each root child of `tree1` when
    /// `tree1` has more than 1024 leafs (else one stack), and each stack is read from the top.
    pub fn overlap<F: FnMut(i32, i32) -> bool>(t1: &KdopBvh, t2: &KdopBvh, same_tree: bool, mut cb: F) -> Option<Vec<(i32, i32)>> {
        let start_axis = t1.start_axis.min(t2.start_axis);
        let stop_axis = t1.stop_axis.min(t2.stop_axis);
        let (root1, root2) = (t1.root(), t2.root());
        if !Self::tree_overlap_test(t1, root1, t2, root2, start_axis, stop_axis) {
            return None;
        }
        let use_threading = t1.leaf_num > KDOPBVH_THREAD_LEAF_THRESHOLD;
        let mut out = Vec::new();
        if use_threading {
            for c in t1.kids(root1) {
                let mut stack = Vec::new();
                Self::tree_overlap_traverse_cb(t1, c, t2, root2, same_tree, (start_axis, stop_axis), &mut stack, &mut cb);
                out.extend(stack.into_iter().rev());
            }
        } else {
            let mut stack = Vec::new();
            Self::tree_overlap_traverse_cb(t1, root1, t2, root2, same_tree, (start_axis, stop_axis), &mut stack, &mut cb);
            out.extend(stack.into_iter().rev());
        }
        Some(out)
    }
}

/// Blender `closest_on_tri_to_point_v3` in float32.
pub fn closest_on_tri_to_point_v3(p: &[f32; 3], v1: &[f32; 3], v2: &[f32; 3], v3: &[f32; 3]) -> [f32; 3] {
    let sub = |a: &[f32; 3], b: &[f32; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    let madd = |a: &[f32; 3], b: &[f32; 3], f: f32| [a[0] + b[0] * f, a[1] + b[1] * f, a[2] + b[2] * f];
    let ab = sub(v2, v1);
    let ac = sub(v3, v1);
    let ap = sub(p, v1);
    let d1 = dot(&ab, &ap);
    let d2 = dot(&ac, &ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return *v1;
    }
    let bp = sub(p, v2);
    let d3 = dot(&ab, &bp);
    let d4 = dot(&ac, &bp);
    if d3 >= 0.0 && d4 <= d3 {
        return *v2;
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let ab_sq = d1 - d3;
        if ab_sq == 0.0 {
            return *v1;
        }
        return madd(v1, &ab, d1 / ab_sq);
    }
    let cp = sub(p, v3);
    let d5 = dot(&ab, &cp);
    let d6 = dot(&ac, &cp);
    if d6 >= 0.0 && d5 <= d6 {
        return *v3;
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let ac_sq = d2 - d6;
        if ac_sq == 0.0 {
            return *v1;
        }
        return madd(v1, &ac, d2 / ac_sq);
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let bc_sq = (d4 - d3) + (d5 - d6);
        if bc_sq == 0.0 {
            return *v2;
        }
        let f = (d4 - d3) / bc_sq;
        let r = sub(v3, v2);
        return [r[0] * f + v2[0], r[1] * f + v2[1], r[2] * f + v2[2]];
    }
    let denom = 1.0 / (va + vb + vc);
    let v = vb * denom;
    let w = vc * denom;
    let acw = [ac[0] * w, ac[1] * w, ac[2] * w];
    let r = madd(v1, &ab, v);
    [r[0] + acw[0], r[1] + acw[1], r[2] + acw[2]]
}

/// Blender `len_squared_v3v3`.
pub fn len_squared_v3v3(a: &[f32; 3], b: &[f32; 3]) -> f32 {
    let d = [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    d[0] * d[0] + d[1] * d[1] + d[2] * d[2]
}

#[cfg(test)]
mod tests {
    use super::*;

    type Tri = [[f32; 3]; 3];

    fn brute(tris: &[Tri], p: [f32; 3]) -> f32 {
        tris.iter().map(|t| len_squared_v3v3(&p, &closest_on_tri_to_point_v3(&p, &t[0], &t[1], &t[2]))).fold(f32::MAX, f32::min)
    }

    fn build(tris: &[Tri], tree_type: usize) -> KdopBvh {
        let mut t = KdopBvh::new(tris.len(), 0.0, tree_type, 6);
        for (i, tri) in tris.iter().enumerate() {
            t.insert(i as i32, tri);
        }
        t.balance();
        t
    }

    /// For each query: the nearest distance (triangle, checked with brute force) and box, the nearest ray
    /// hit (checked with brute force) and the sorted range hits; then the sorted overlap pairs. These do not
    /// depend on the tree shape.
    type Results = (Vec<(f32, f32, f32, Vec<i32>)>, Vec<(i32, i32)>);

    fn results(t: &KdopBvh, tris: &[Tri], queries: &[[f32; 3]]) -> Results {
        let mut out = Vec::new();
        for &p in queries {
            let mut n = Nearest { index: -1, co: [0.0; 3], no: [0.0; 3], dist_sq: f32::MAX };
            t.find_nearest(p, &mut n, |i, co, n| {
                let tri = &tris[i as usize];
                let q = closest_on_tri_to_point_v3(co, &tri[0], &tri[1], &tri[2]);
                let d = len_squared_v3v3(co, &q);
                if d < n.dist_sq {
                    n.index = i;
                    n.dist_sq = d;
                    n.co = q;
                }
            });
            assert_eq!(n.dist_sq, brute(tris, p));
            let mut b = Nearest { index: -1, co: [0.0; 3], no: [0.0; 3], dist_sq: f32::MAX };
            t.find_nearest_bv(p, &mut b);
            let (origin, dir) = ([-p[0], -p[1], -p[2]], [p[1] - p[0], p[2] + 0.3, 0.1 - p[0]]);
            let ray_hit = |ray: &Ray, tri: &Tri| bvhtree_ray_tri_intersection(ray, &tri[0], &tri[1], &tri[2]);
            let mut hit = RayHit { index: -1, co: [0.0; 3], no: [0.0; 3], dist: f32::MAX };
            t.ray_cast(origin, dir, 0.0, &mut hit, |i, ray, hit| {
                let d = ray_hit(ray, &tris[i as usize]);
                if d >= 0.0 && d < hit.dist {
                    hit.dist = d;
                }
            });
            let ray = Ray { origin, direction: dir, radius: 0.0, isect_precalc: isect_ray_tri_watertight_v3_precalc(&dir) };
            let want = tris.iter().map(|tri| ray_hit(&ray, tri)).filter(|&d| d >= 0.0).fold(f32::MAX, f32::min);
            assert_eq!(hit.dist, want);
            let r = 1.5f32;
            let mut range = Vec::new();
            let count = t.range_query(p, r, |i, _, _| range.push(i));
            assert_eq!(count as usize, range.len());
            range.sort_unstable();
            range.dedup();
            assert_eq!(count as usize, range.len(), "a range hit twice");
            for (i, tri) in tris.iter().enumerate() {
                // The leaf box contains the triangle.
                assert!(brute(std::slice::from_ref(tri), p) >= r * r || range.contains(&(i as i32)), "range lost {i}");
            }
            out.push((n.dist_sq, b.dist_sq, hit.dist, range));
        }
        let mut pairs = KdopBvh::overlap(t, t, true, |_, _| true).unwrap_or_default();
        pairs.sort_unstable();
        (out, pairs)
    }

    #[test]
    fn all_tree_types_match_brute_force_and_each_other() {
        let mut s = 12345u64;
        let mut rnd = || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 33) as f32 / (1u64 << 31) as f32) * 10.0 - 5.0
        };
        // 1100 leafs: more than KDOPBVH_THREAD_LEAF_THRESHOLD (the overlap root loop).
        for count in [1usize, 2, 3, 4, 5, 7, 16, 17, 100, 333, 1100] {
            let tris: Vec<Tri> = (0..count)
                .map(|_| {
                    let c = [rnd(), rnd(), rnd()];
                    [c, [c[0] + rnd() * 0.1, c[1] + rnd() * 0.1, c[2]], [c[0], c[1] + rnd() * 0.1, c[2] + rnd() * 0.1]]
                })
                .collect();
            let queries: Vec<[f32; 3]> = (0..50).map(|_| [rnd(), rnd(), rnd()]).collect();
            let want = results(&build(&tris, 2), &tris, &queries);
            for tree_type in [3usize, 4, 5, 6, 7, 8, 9, 16, 32] {
                assert_eq!(results(&build(&tris, tree_type), &tris, &queries), want, "count {count} tree_type {tree_type}");
            }
        }
    }

    #[test]
    fn tree_type_outside_2_to_32_panics() {
        for tree_type in [0usize, 1, 33] {
            let r = std::panic::catch_unwind(|| KdopBvh::new(4, 0.0, tree_type, 6));
            assert!(r.is_err(), "tree_type {tree_type}");
        }
    }
}
