// The k-DOP axis lengths and the `max - min` stiffness terms keep the Blender source form (parity).
#![allow(clippy::approx_constant, clippy::eq_op)]
//! Port of `blenkernel/intern/collision.cc` (Blender fbe6228, GPL-2.0-or-later): cloth-object and
//! cloth self collision with the static impulse response, repeated `collision_quality` rounds.
//! The broad phase is a port of the `BLI_kdopbvh.cc` k-DOP 26 quad tree: same tree shape, same
//! overlap pair order as Blender. Colliders are static (no keyframed motion).

use crate::cloth::{Cloth, VERT_NOOBJCOLL, VERT_NOSELFCOLL, VERT_PINNED};
use crate::geom::*;

const AXES: [[f32; 3]; 13] = [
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
const AXES_LEN: [f32; 13] = [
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

type Kdop = [f32; 26];

/// `std::min(a, b)` (returns `b` only when `b < a`).
#[inline]
fn cmin(a: f32, b: f32) -> f32 {
    if b < a { b } else { a }
}
/// `std::max(a, b)` (returns `b` only when `a < b`).
#[inline]
fn cmax(a: f32, b: f32) -> f32 {
    if a < b { b } else { a }
}

fn minmax_init() -> Kdop {
    let mut bv = [0f32; 26];
    for a in 0..13 {
        bv[2 * a] = f32::MAX;
        bv[2 * a + 1] = -f32::MAX;
    }
    bv
}

/// `create_kdop_hull` (not moving) + `bvhtree_node_inflate`.
fn kdop_of(pts: &[V3], eps: f32) -> Kdop {
    let mut bv = minmax_init();
    for p in pts {
        for a in 0..13 {
            let d = dot(*p, AXES[a]);
            bv[2 * a] = cmin(d, bv[2 * a]);
            bv[2 * a + 1] = cmax(d, bv[2 * a + 1]);
        }
    }
    for a in 0..13 {
        let dc = eps * AXES_LEN[a];
        bv[2 * a] -= dc;
        bv[2 * a + 1] += dc;
    }
    bv
}

/// `tree_overlap_test` (all 13 axes).
#[inline]
fn kdop_overlap(a: &Kdop, b: &Kdop) -> bool {
    for k in 0..13 {
        if a[2 * k] > b[2 * k + 1] || b[2 * k] > a[2 * k + 1] {
            return false;
        }
    }
    true
}

const TREE_TYPE: i32 = 4;
const NONE: u32 = u32::MAX;
/// `KDOPBVH_THREAD_LEAF_THRESHOLD` of a release build: above it, the overlap runs one task per
/// root child and each task's stack is popped separately (this sets the pair order).
const THREAD_LEAF_THRESHOLD: usize = 1024;

#[derive(Clone, Debug)]
struct Node {
    bv: Kdop,
    /// Primitive index (leaves).
    index: i32,
    children: [u32; 4],
    node_num: u8,
    /// `main_axis` (0, 1 or 2: the split axis of a branch).
    main_axis: u8,
}

/// `BVHBuildHelper`
struct BuildHelper {
    leafs_num: i32,
    leafs_per_child: [i32; 32],
    branches_on_level: [i32; 32],
    remain_leafs: i32,
}

impl BuildHelper {
    /// `build_implicit_tree_helper`
    fn new(leaf_num: i32) -> BuildHelper {
        let mut d = BuildHelper { leafs_num: leaf_num, leafs_per_child: [0; 32], branches_on_level: [0; 32], remain_leafs: 0 };
        d.leafs_per_child[0] = 1;
        while d.leafs_per_child[0] < d.leafs_num {
            d.leafs_per_child[0] *= TREE_TYPE;
        }
        d.branches_on_level[0] = 1;
        let mut depth = 1;
        while depth < 32 && d.leafs_per_child[depth - 1] != 0 {
            d.branches_on_level[depth] = d.branches_on_level[depth - 1] * TREE_TYPE;
            d.leafs_per_child[depth] = d.leafs_per_child[depth - 1] / TREE_TYPE;
            depth += 1;
        }
        let remain = d.leafs_num - d.leafs_per_child[1];
        let nnodes = (remain + TREE_TYPE - 2) / (TREE_TYPE - 1);
        d.remain_leafs = remain + nnodes;
        d
    }
    /// `implicit_leafs_index`
    fn leafs_index(&self, depth: usize, child_index: i32) -> i32 {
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

/// `implicit_needed_branches`
fn needed_branches(leafs: i32) -> i32 {
    ((leafs + TREE_TYPE - 3) / (TREE_TYPE - 1)).max(1)
}

/// k-DOP 26 quad tree over triangles: a port of `BLI_kdopbvh.cc` (`BLI_bvhtree_new(n, eps, 4, 26)`,
/// insert, `BLI_bvhtree_balance`, `BLI_bvhtree_update_node`, `BLI_bvhtree_update_tree`,
/// `BLI_bvhtree_overlap(_self)`). The tree shape and the order of the overlap pairs are the same as
/// in Blender: the impulse step keeps the larger impulse on equal values in pair order.
#[derive(Clone, Debug, Default)]
pub struct KdopBvh {
    /// `nodearray`: leaves in insertion order, then the branches.
    arr: Vec<Node>,
    /// `nodes`: the leaf array (permuted by the balance step), then the branches.
    nodes: Vec<u32>,
    leaf_num: usize,
    branch_num: usize,
    pub epsilon: f32,
}

impl KdopBvh {
    pub fn build(tris: &[[V3; 3]], epsilon: f32) -> KdopBvh {
        let epsilon = epsilon.max(f32::EPSILON);
        let maxsize = tris.len() as i32;
        let numnodes = (maxsize + needed_branches(maxsize) + TREE_TYPE) as usize;
        let blank = Node { bv: [0.0; 26], index: 0, children: [NONE; 4], node_num: 0, main_axis: 0 };
        let mut t = KdopBvh { arr: vec![blank; numnodes], nodes: vec![NONE; numnodes], leaf_num: 0, branch_num: 0, epsilon };
        if tris.is_empty() {
            return t;
        }
        for (i, tri) in tris.iter().enumerate() {
            t.nodes[i] = i as u32;
            t.arr[i].bv = kdop_of(tri, epsilon);
            t.arr[i].index = i as i32;
        }
        t.leaf_num = tris.len();
        t.balance();
        t
    }

    /// `BLI_bvhtree_balance` + `non_recursive_bvh_div_nodes`.
    fn balance(&mut self) {
        let leafs_num = self.leaf_num as i32;
        let base = self.leaf_num - 1; // branches_array = nodearray + (leaf_num - 1)
        let branch = |j: i32| base + j as usize;
        let branches_num = needed_branches(leafs_num);
        let tree_offset = 2 - TREE_TYPE;
        if leafs_num == 1 {
            let root = branch(1);
            self.refit(root, 0, 1);
            self.arr[root].node_num = 1;
            self.arr[root].children[0] = self.nodes[0];
        } else {
            let data = BuildHelper::new(leafs_num);
            let mut i = 1;
            let mut depth = 1usize;
            while i <= branches_num {
                let first_of_next_level = i * TREE_TYPE + tree_offset;
                let i_stop = first_of_next_level.min(branches_num + 1);
                for j in i..i_stop {
                    // non_recursive_bvh_div_nodes_task_cb
                    let parent_level_index = j - i;
                    let parent = branch(j);
                    let begin = data.leafs_index(depth, parent_level_index);
                    let end = data.leafs_index(depth, parent_level_index + 1);
                    self.refit(parent, begin as usize, end as usize);
                    let split_axis = get_largest_axis(&self.arr[parent].bv);
                    self.arr[parent].main_axis = (split_axis / 2) as u8;
                    let mut nth = [0i32; 5];
                    nth[0] = begin;
                    nth[TREE_TYPE as usize] = end;
                    for k in 1..TREE_TYPE {
                        let child_index = j * TREE_TYPE + tree_offset + k;
                        nth[k as usize] = data.leafs_index(depth + 1, child_index - first_of_next_level);
                    }
                    self.split_leafs(&nth, split_axis);
                    let mut k = 0;
                    while k < TREE_TYPE {
                        let child_index = j * TREE_TYPE + tree_offset + k;
                        let cl = child_index - first_of_next_level;
                        let cb = data.leafs_index(depth + 1, cl);
                        let ce = data.leafs_index(depth + 1, cl + 1);
                        if ce - cb > 1 {
                            self.arr[parent].children[k as usize] = branch(child_index) as u32;
                        } else if ce - cb == 1 {
                            self.arr[parent].children[k as usize] = self.nodes[cb as usize];
                        } else {
                            break;
                        }
                        k += 1;
                    }
                    self.arr[parent].node_num = k as u8;
                }
                i = i * TREE_TYPE + tree_offset;
                depth += 1;
            }
        }
        self.branch_num = branches_num as usize;
        for b in 0..self.branch_num {
            self.nodes[self.leaf_num + b] = (self.leaf_num + b) as u32;
        }
    }

    /// `refit_kdop_hull` over `nodes[start..end]`.
    fn refit(&mut self, node: usize, start: usize, end: usize) {
        let mut bv = minmax_init();
        for j in start..end {
            let nb = &self.arr[self.nodes[j] as usize].bv;
            for a in 0..13 {
                bv[2 * a] = cmin(nb[2 * a], bv[2 * a]);
                bv[2 * a + 1] = cmax(nb[2 * a + 1], bv[2 * a + 1]);
            }
        }
        self.arr[node].bv = bv;
    }

    #[inline]
    fn key(&self, n: u32, axis: usize) -> f32 {
        self.arr[n as usize].bv[axis]
    }

    /// `split_leafs`
    fn split_leafs(&mut self, nth: &[i32; 5], axis: usize) {
        let partitions = TREE_TYPE as usize;
        for i in 0..partitions - 1 {
            if nth[i] >= nth[partitions] {
                break;
            }
            self.partition_nth_element(nth[i], nth[partitions], nth[i + 1], axis);
        }
    }

    /// `partition_nth_element`
    fn partition_nth_element(&mut self, mut begin: i32, mut end: i32, n: i32, axis: usize) {
        while end - begin > 3 {
            let piv = self.medianof3(begin, (begin + end) / 2, end - 1, axis);
            let cut = self.partition(begin, end, piv, axis);
            if cut <= n {
                begin = cut;
            } else {
                end = cut;
            }
        }
        self.insertionsort(begin, end, axis);
    }

    /// `bvh_medianof3` (returns the key of the median node).
    fn medianof3(&self, lo: i32, mid: i32, hi: i32, axis: usize) -> f32 {
        let a = |i: i32| self.key(self.nodes[i as usize], axis);
        if a(mid) < a(lo) {
            if a(hi) < a(mid) {
                return a(mid);
            }
            if a(hi) < a(lo) {
                return a(hi);
            }
            return a(lo);
        }
        if a(hi) < a(mid) {
            if a(hi) < a(lo) {
                return a(lo);
            }
            return a(hi);
        }
        a(mid)
    }

    /// `bvh_partition` (the pivot key is read once; Blender reads `x->bv[axis]` from a node that does
    /// not move its bv, so the value is the same).
    fn partition(&mut self, lo: i32, hi: i32, x: f32, axis: usize) -> i32 {
        let (mut i, mut j) = (lo, hi);
        loop {
            while self.key(self.nodes[i as usize], axis) < x {
                i += 1;
            }
            j -= 1;
            while x < self.key(self.nodes[j as usize], axis) {
                j -= 1;
            }
            if i >= j {
                return i;
            }
            self.nodes.swap(i as usize, j as usize);
            i += 1;
        }
    }

    /// `bvh_insertionsort`
    fn insertionsort(&mut self, lo: i32, hi: i32, axis: usize) {
        for i in lo..hi {
            let mut j = i;
            let t = self.nodes[i as usize];
            let tk = self.key(t, axis);
            while j != lo && tk < self.key(self.nodes[(j - 1) as usize], axis) {
                self.nodes[j as usize] = self.nodes[(j - 1) as usize];
                j -= 1;
            }
            self.nodes[j as usize] = t;
        }
    }

    /// `BLI_bvhtree_update_node` for every leaf (not moving), then `BLI_bvhtree_update_tree`.
    pub fn update(&mut self, tris: &[[V3; 3]]) {
        for (i, t) in tris.iter().enumerate() {
            self.arr[i].bv = kdop_of(t, self.epsilon);
        }
        for idx in (self.leaf_num..self.leaf_num + self.branch_num).rev() {
            let n = self.nodes[idx] as usize;
            let mut bv = minmax_init();
            let nn = self.arr[n].node_num as usize;
            for c in 0..nn {
                let cb = &self.arr[self.arr[n].children[c] as usize].bv;
                for a in 0..13 {
                    bv[2 * a] = cmin(cb[2 * a], bv[2 * a]);
                    bv[2 * a + 1] = cmax(cb[2 * a + 1], bv[2 * a + 1]);
                }
            }
            self.arr[n].bv = bv;
        }
    }

    fn root(&self) -> usize {
        self.nodes[self.leaf_num] as usize
    }

    /// `tree_overlap_traverse_cb`
    fn traverse(&self, other: &KdopBvh, n1: usize, n2: usize, same: bool, filter: &(dyn Fn(usize, usize) -> bool + Sync), out: &mut Vec<(u32, u32)>) {
        let a = &self.arr[n1];
        let b = &other.arr[n2];
        if !kdop_overlap(&a.bv, &b.bv) {
            return;
        }
        if a.node_num == 0 {
            if b.node_num == 0 {
                if same && n1 == n2 {
                    return;
                }
                if filter(a.index as usize, b.index as usize) {
                    out.push((a.index as u32, b.index as u32));
                }
            } else {
                for j in 0..b.node_num as usize {
                    self.traverse(other, n1, b.children[j] as usize, same, filter, out);
                }
            }
        } else {
            for j in 0..a.node_num as usize {
                self.traverse(other, a.children[j] as usize, n2, same, filter, out);
            }
        }
    }

    /// `tree_overlap_traverse_self_cb`
    fn traverse_self(&self, node: usize, filter: &(dyn Fn(usize, usize) -> bool + Sync), out: &mut Vec<(u32, u32)>) {
        let nd = &self.arr[node];
        for i in 0..nd.node_num as usize {
            self.traverse_self(nd.children[i] as usize, filter, out);
            for j in i + 1..nd.node_num as usize {
                self.traverse(self, nd.children[i] as usize, nd.children[j] as usize, true, filter, out);
            }
        }
    }

    /// The tasks of `BLI_bvhtree_overlap_ex`: one task per root child when the tree has more than
    /// 1024 leaves; each task's stack is popped (last pair first) after the previous task's pairs.
    fn tasks(&self) -> Vec<Option<usize>> {
        let root = self.root();
        if self.leaf_num > THREAD_LEAF_THRESHOLD {
            let n = (TREE_TYPE as usize).min(self.arr[root].node_num as usize);
            (0..n).map(Some).collect()
        } else {
            vec![None]
        }
    }

    /// `BLI_bvhtree_overlap`: leaf pairs (a in self, b in other), in Blender order.
    pub fn overlap(&self, other: &KdopBvh, filter: impl Fn(usize, usize) -> bool + Sync) -> Vec<(u32, u32)> {
        self.overlap_ex(other, &filter, false)
    }

    /// `BLI_bvhtree_overlap_self`: each unordered pair of different leaves once, in Blender order.
    pub fn overlap_self(&self, filter: impl Fn(usize, usize) -> bool + Sync) -> Vec<(u32, u32)> {
        self.overlap_self_ex(&filter, false)
    }

    /// Overlap with the tasks on threads. The result is the Blender pair order for both values of
    /// `deep`: Blender runs one task per root child (more than 1024 leaves, else one task) and joins
    /// each task's stack in reverse. `deep = true` splits each task into smaller sub-tasks (one level
    /// down); a task's pairs are the sub-task pairs joined in order, so the reverse of the task list is
    /// the sub-task lists, each reversed, in reverse order.
    pub fn overlap_ex(&self, other: &KdopBvh, filter: &(dyn Fn(usize, usize) -> bool + Sync), deep: bool) -> Vec<(u32, u32)> {
        if self.leaf_num == 0 || other.leaf_num == 0 {
            return vec![];
        }
        let (r1, r2) = (self.root(), other.root());
        if !kdop_overlap(&self.arr[r1].bv, &other.arr[r2].bv) {
            return vec![];
        }
        // (group, start node): traverse(start, r2)
        let mut tasks: Vec<(usize, usize)> = vec![];
        let split = |n: usize, g: usize, out: &mut Vec<(usize, usize)>| {
            let nd = &self.arr[n];
            if deep && nd.node_num > 0 {
                out.extend(nd.children[..nd.node_num as usize].iter().map(|&c| (g, c as usize)));
            } else {
                out.push((g, n));
            }
        };
        for (g, t) in self.tasks().into_iter().enumerate() {
            match t {
                None => {
                    // one Blender task from the root: split two levels down
                    if deep && self.arr[r1].node_num > 0 {
                        for &c in &self.arr[r1].children[..self.arr[r1].node_num as usize] {
                            split(c as usize, g, &mut tasks);
                        }
                    } else {
                        tasks.push((g, r1));
                    }
                }
                Some(j) => split(self.arr[r1].children[j] as usize, g, &mut tasks),
            }
        }
        let lists = run_tasks(tasks.len(), deep, |k| {
            let mut stack = Vec::new();
            self.traverse(other, tasks[k].1, r2, false, filter, &mut stack);
            stack
        });
        join_reversed(&tasks.iter().map(|t| t.0).collect::<Vec<_>>(), lists)
    }

    pub fn overlap_self_ex(&self, filter: &(dyn Fn(usize, usize) -> bool + Sync), deep: bool) -> Vec<(u32, u32)> {
        if self.leaf_num == 0 {
            return vec![];
        }
        let r = self.root();
        // sub-tasks in Blender traversal order: (group, node, None) = traverse_self(node);
        // (group, a, Some(b)) = traverse(a, b)
        let mut tasks: Vec<(usize, usize, Option<usize>)> = vec![];
        fn expand(t: &KdopBvh, g: usize, node: usize, depth: u32, out: &mut Vec<(usize, usize, Option<usize>)>) {
            let nd = &t.arr[node];
            if depth == 0 || nd.node_num == 0 {
                out.push((g, node, None));
                return;
            }
            let ch: Vec<usize> = nd.children[..nd.node_num as usize].iter().map(|&c| c as usize).collect();
            for i in 0..ch.len() {
                expand(t, g, ch[i], depth - 1, out);
                for &cj in &ch[i + 1..] {
                    out.push((g, ch[i], Some(cj)));
                }
            }
        }
        let d = if deep { 1 } else { 0 };
        for (g, t) in self.tasks().into_iter().enumerate() {
            match t {
                None => expand(self, g, r, d + 1, &mut tasks),
                Some(j) => {
                    let c = self.arr[r].children[j] as usize;
                    expand(self, g, c, d, &mut tasks);
                    for kk in j + 1..self.arr[r].node_num as usize {
                        tasks.push((g, c, Some(self.arr[r].children[kk] as usize)));
                    }
                }
            }
        }
        let lists = run_tasks(tasks.len(), deep, |k| {
            let mut stack = Vec::new();
            match tasks[k] {
                (_, n, None) => self.traverse_self(n, filter, &mut stack),
                (_, a, Some(b)) => self.traverse(self, a, b, true, filter, &mut stack),
            }
            stack
        });
        join_reversed(&tasks.iter().map(|t| t.0).collect::<Vec<_>>(), lists)
    }
}

/// Blender's task join: each group (task) in order; inside a group the pair list in reverse.
fn join_reversed(groups: &[usize], lists: Vec<Vec<(u32, u32)>>) -> Vec<(u32, u32)> {
    let total = lists.iter().map(|l| l.len()).sum();
    let mut out = Vec::with_capacity(total);
    let mut k = 0;
    while k < lists.len() {
        let mut e = k;
        while e < lists.len() && groups[e] == groups[k] {
            e += 1;
        }
        for l in lists[k..e].iter().rev() {
            out.extend(l.iter().rev());
        }
        k = e;
    }
    out
}

/// Run `n` independent tasks on up to THREADS threads; the results keep the task order.
fn run_tasks<T: Send + Default + Clone>(n: usize, _deep: bool, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let nt = THREADS.load(std::sync::atomic::Ordering::Relaxed).max(1);
    let mut out = vec![T::default(); n];
    crate::pool::par_chunks_mut(&mut out, nt, 2, |s, part| {
        for (k, x) in part.iter_mut().enumerate() {
            *x = f(s + k);
        }
    });
    out
}

/// Result of [`KdopBvh::find_nearest`] (`BVHTreeNearest`).
#[derive(Clone, Copy, Debug)]
pub struct Nearest {
    pub index: i32,
    pub dist_sq: f32,
    pub co: V3,
    pub no: V3,
}

/// `calc_nearest_point_squared` (the AABB part of the k-DOP: axes 0..2).
#[inline]
fn calc_nearest_point_squared(proj: V3, bv: &Kdop) -> f32 {
    let mut nearest = ZERO3;
    for i in 0..3 {
        let mut val = proj[i];
        val = cmax(bv[2 * i], val);
        val = cmin(bv[2 * i + 1], val);
        nearest[i] = val;
    }
    len_sq_v3v3(proj, nearest)
}

impl KdopBvh {
    /// `BLI_bvhtree_find_nearest` (depth-first search, no heap): `cb(index, co, nearest)` is called for
    /// the candidate leaves; the start value of `nearest.dist_sq` is the search limit.
    pub fn find_nearest(&self, co: V3, nearest: &mut Nearest, cb: &mut dyn FnMut(usize, V3, &mut Nearest)) {
        if self.leaf_num == 0 {
            return;
        }
        let proj = [dot(co, AXES[0]), dot(co, AXES[1]), dot(co, AXES[2])];
        let root = self.root();
        if calc_nearest_point_squared(proj, &self.arr[root].bv) >= nearest.dist_sq {
            return;
        }
        self.nearest_dfs(root, co, proj, nearest, cb);
    }

    fn nearest_dfs(&self, node: usize, co: V3, proj: V3, nearest: &mut Nearest, cb: &mut dyn FnMut(usize, V3, &mut Nearest)) {
        let nd = &self.arr[node];
        if nd.node_num == 0 {
            cb(nd.index as usize, co, nearest);
            return;
        }
        let ax = nd.main_axis as usize;
        let n = nd.node_num as usize;
        if proj[ax] <= self.arr[nd.children[0] as usize].bv[ax * 2 + 1] {
            for i in 0..n {
                let c = nd.children[i] as usize;
                if calc_nearest_point_squared(proj, &self.arr[c].bv) >= nearest.dist_sq {
                    continue;
                }
                self.nearest_dfs(c, co, proj, nearest, cb);
            }
        } else {
            for i in (0..n).rev() {
                let c = nd.children[i] as usize;
                if calc_nearest_point_squared(proj, &self.arr[c].bv) >= nearest.dist_sq {
                    continue;
                }
                self.nearest_dfs(c, co, proj, nearest, cb);
            }
        }
    }
}

/// `get_largest_axis` (returns the bv index 1, 3 or 5: the max of x, y or z).
fn get_largest_axis(bv: &Kdop) -> usize {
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

/// A static collision object (`CollisionModifierData` + collision settings of the object).
#[derive(Clone, Debug)]
pub struct Collider {
    pub name: String,
    /// World positions (Z-up metres), `current_xnew`.
    pub x: Vec<V3>,
    pub tris: Vec<[u32; 3]>,
    /// `thickness_outer` (`pdef_sboft`), metres.
    pub thickness: f32,
    /// `cloth_friction` (`pdef_cfrict`).
    pub friction: f32,
    /// `use_culling` (single sided).
    pub culling: bool,
    /// `use_normal`.
    pub use_normal: bool,
    pub bvh: KdopBvh,
    /// Unit normal of each triangle (`normal_tri_v3`), for the fast-path plane test.
    pub nrm: Vec<V3>,
}

impl Collider {
    pub fn new(name: &str, x: Vec<V3>, tris: Vec<[u32; 3]>, thickness: f32, friction: f32, culling: bool, use_normal: bool) -> Collider {
        let tt: Vec<[V3; 3]> = tris.iter().map(|t| [x[t[0] as usize], x[t[1] as usize], x[t[2] as usize]]).collect();
        let bvh = KdopBvh::build(&tt, thickness);
        let nrm = tt.iter().map(|t| normal_tri(t[0], t[1], t[2]).0).collect();
        Collider { name: name.into(), x, tris, thickness, friction, culling, use_normal, bvh, nrm }
    }
}

/// Per-cloth collision data (the cloth BVH trees).
#[derive(Clone, Debug, Default)]
pub struct CollisionState {
    pub tree: Option<KdopBvh>,
    pub self_tree: Option<KdopBvh>,
    /// Collision statistics of the last frame.
    pub contacts: u64,
    pub self_contacts: u64,
    /// Seconds: broad, narrow, response, narrow (self part), response merge (serial part).
    pub time_s: [f64; 5],
    /// Sewing partners of each vertex (the self-collision filter).
    pub sew_adj: Vec<Vec<u32>>,
    /// Narrow-phase pair tests: [computed, taken from the cache of the last round, plane early-out].
    pub tests: [u64; 4],
}

/// `CollPair`
#[derive(Clone, Copy, Debug, Default)]
struct CollPair {
    ap: [u32; 3],
    bp: [u32; 3],
    normal: V3,
    distance: f32,
    inactive: bool,
    /// Statistics only: 0 computed, 1 plane early-out, 2 cached.
    kind: u8,
    aw: [f32; 3],
    bw: [f32; 3],
}

/// `compute_collision_point_tri_tri`: returns (distance, r_a, r_b, r_vec).
#[allow(clippy::too_many_arguments)]
fn compute_collision_point_tri_tri(a: [V3; 3], b: [V3; 3], culling: bool, use_normal: bool, prune: bool) -> (f32, V3, V3, V3) {
    let mut dist = f32::MAX;
    let mut r_a = ZERO3;
    let mut r_b = ZERO3;
    let mut r_vec;
    let mut normal = ZERO3;
    let mut backside = false;
    let (is_intersecting, isect_a, isect_b, edge_cnt) = isect_tri_tri_ex(&a, &b);
    if culling {
        normal = normal_tri(b[0], b[1], b[2]).0;
        let cent = mid3(b[0], b[1], b[2]);
        if !is_intersecting {
            for p in a.iter() {
                if dot(sub(*p, cent), normal) < 0.0 {
                    backside = true;
                    break;
                }
            }
        } else if edge_cnt != 1 {
            backside = true;
        }
    } else if use_normal {
        normal = normal_tri(b[0], b[1], b[2]).0;
    }
    if edge_cnt == 1 {
        r_a = isect_a;
        r_b = isect_b;
        r_vec = if use_normal { normal } else { sub(r_b, r_a) };
        return (0.0, r_a, r_b, r_vec);
    }
    if backside {
        let mut maxdist = 0.0f32;
        let mut found = false;
        for p in a.iter() {
            if let Some(tmp) = isect_ray_tri(*p, normal, b[0], b[1], b[2]) {
                if tmp > maxdist {
                    maxdist = tmp;
                    r_a = *p;
                    r_b = madd3(*p, normal, tmp);
                    found = true;
                }
            }
        }
        normal = neg(normal);
        for p in b.iter() {
            if let Some(tmp) = isect_ray_tri(*p, normal, a[0], a[1], a[2]) {
                if tmp > maxdist {
                    maxdist = tmp;
                    r_a = madd3(*p, normal, tmp);
                    r_b = *p;
                    found = true;
                }
            }
        }
        normal = neg(normal);
        for i in 0..3 {
            let ni = (i + 1) % 3;
            let tmp_vec = sub(b[ni], b[i]);
            let dir = cross(tmp_vec, normal);
            for j in 0..3 {
                let nj = (j + 1) % 3;
                if let Some(co1) = isect_line_plane(a[j], a[nj], b[i], dir) {
                    if point_in_slice_seg(co1, a[j], a[nj]) && point_in_slice_seg(co1, b[i], b[ni]) {
                        let co2 = closest_to_line(co1, b[i], b[ni]);
                        let tv = sub(co1, co2);
                        let tmp = len(tv);
                        if tmp > maxdist && dot(tv, normal) < 0.0 {
                            maxdist = tmp;
                            r_a = co1;
                            r_b = co2;
                            found = true;
                        }
                    }
                }
            }
        }
        if found {
            r_vec = sub(r_b, r_a);
            if use_normal {
                r_vec = if dot(normal, r_vec) >= 0.0 { normal } else { neg(normal) };
            }
            return (0.0, r_a, r_b, r_vec);
        }
    }
    for p in a.iter() {
        if prune && pt_box_gap_sq(*p, &b) > dist as f64 {
            continue;
        }
        let co1 = closest_on_tri_to_point(*p, b[0], b[1], b[2]);
        let tmp = len_sq_v3v3(co1, *p);
        if tmp < dist {
            dist = tmp;
            r_a = *p;
            r_b = co1;
        }
    }
    for p in b.iter() {
        if prune && pt_box_gap_sq(*p, &a) > dist as f64 {
            continue;
        }
        let co1 = closest_on_tri_to_point(*p, a[0], a[1], a[2]);
        let tmp = len_sq_v3v3(co1, *p);
        if tmp < dist {
            dist = tmp;
            r_a = co1;
            r_b = *p;
        }
    }
    if !is_intersecting {
        // Heights of the points of each triangle above the plane of the other one (prune only).
        let (ha, hb) = if prune {
            let nb = normal_tri(b[0], b[1], b[2]).0;
            let na = normal_tri(a[0], a[1], a[2]).0;
            ([dot(sub(a[0], b[0]), nb), dot(sub(a[1], b[0]), nb), dot(sub(a[2], b[0]), nb)], [dot(sub(b[0], a[0]), na), dot(sub(b[1], a[0]), na), dot(sub(b[2], a[0]), na)])
        } else {
            ([0.0; 3], [0.0; 3])
        };
        for i in 0..3 {
            for j in 0..3 {
                if prune
                    && (seg_plane_gap_sq(ha[i], ha[(i + 1) % 3]).max(seg_plane_gap_sq(hb[j], hb[(j + 1) % 3])) > dist as f64
                        || seg_box_gap_sq([a[i], a[(i + 1) % 3]], [b[j], b[(j + 1) % 3]]) > dist as f64)
                {
                    continue;
                }
                let (co1, co2) = isect_seg_seg(a[i], a[(i + 1) % 3], b[j], b[(j + 1) % 3]);
                let tmp = len_sq_v3v3(co1, co2);
                if tmp < dist {
                    dist = tmp;
                    r_a = co1;
                    r_b = co2;
                }
            }
        }
    }
    if !is_intersecting {
        r_vec = sub(r_a, r_b);
        dist = dist.sqrt();
    } else {
        r_vec = sub(r_b, r_a);
        dist = 0.0;
    }
    if culling && use_normal {
        r_vec = normal;
    } else if use_normal {
        r_vec = if dot(normal, r_vec) >= 0.0 { normal } else { neg(normal) };
    } else if culling && dot(r_vec, normal) < 0.0 {
        return (f32::MAX, r_a, r_b, r_vec);
    }
    (dist, r_a, r_b, r_vec)
}

/// Squared gap between the boxes of two point sets, made smaller by a margin (1 um per axis,
/// then 1e-5 relative) that is larger than the f32 rounding of the closest points. A candidate
/// whose box gap is larger than the current minimum cannot pass the strict `tmp < dist` test, so
/// a skip does not change the result.
#[inline(always)]
fn box_gap_sq(a: &[V3], b: &[V3]) -> f64 {
    let mut s = 0.0f64;
    for k in 0..3 {
        let (mut amin, mut amax, mut bmin, mut bmax) = (f32::MAX, f32::MIN, f32::MAX, f32::MIN);
        for p in a {
            amin = amin.min(p[k]);
            amax = amax.max(p[k]);
        }
        for p in b {
            bmin = bmin.min(p[k]);
            bmax = bmax.max(p[k]);
        }
        let g = (bmin as f64 - amax as f64).max(amin as f64 - bmax as f64) - 1e-6;
        if g > 0.0 {
            s += g * g;
        }
    }
    s * (1.0 - 1e-5)
}

/// A segment with end heights `h0`, `h1` (same side) above the plane of a triangle has a distance of
/// at least min(|h0|, |h1|) to each edge of that triangle. Squared, with the rounding margin.
#[inline(always)]
fn seg_plane_gap_sq(h0: f32, h1: f32) -> f64 {
    if (h0 > 0.0 && h1 > 0.0) || (h0 < 0.0 && h1 < 0.0) {
        let g = (h0.abs().min(h1.abs()) as f64) - 2e-6;
        if g > 0.0 {
            return g * g * (1.0 - 1e-5);
        }
    }
    0.0
}

#[inline(always)]
fn pt_box_gap_sq(p: V3, t: &[V3; 3]) -> f64 {
    box_gap_sq(&[p], t)
}

#[inline(always)]
fn seg_box_gap_sq(a: [V3; 2], b: [V3; 2]) -> f64 {
    box_gap_sq(&a, &b)
}

/// C `min_ff` / `max_ff` / `std::min` / `std::max` (same result for signed zeros and NaN).
#[inline(always)]
fn min_ff(a: f32, b: f32) -> f32 {
    if a < b { a } else { b }
}
#[inline(always)]
fn max_ff(a: f32, b: f32) -> f32 {
    if a > b { a } else { b }
}
#[inline(always)]
fn std_min(a: f32, b: f32) -> f32 {
    if b < a { b } else { a }
}
#[inline(always)]
fn std_max(a: f32, b: f32) -> f32 {
    if a < b { b } else { a }
}

/// `collision_compute_barycentric` (double precision, clamps w1 and w2 at 0).
fn barycentric(pv: V3, p1: V3, p2: V3, p3: V3) -> [f32; 3] {
    let s = |a: V3, b: V3| [a[0] as f64 - b[0] as f64, a[1] as f64 - b[1] as f64, a[2] as f64 - b[2] as f64];
    let d3 = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let t1 = s(p1, p3);
    let t2 = s(p2, p3);
    let t4 = s(pv, p3);
    let a = d3(t1, t1);
    let b = d3(t1, t2);
    let c = d3(t2, t2);
    let e = d3(t1, t4);
    let f = d3(t2, t4);
    let d = a * c - b * b;
    if d.abs() < ALMOST_ZERO as f64 {
        let t = (1.0f64 / 3.0) as f32;
        return [t, t, t];
    }
    let mut w1 = ((e * c - b * f) / d) as f32;
    w1 = std_max(w1, 0.0);
    let mut w2 = ((f - b * w1 as f64) / c) as f32;
    w2 = std_max(w2, 0.0);
    let w3 = 1.0 - w1 - w2;
    [w1, w2, w3]
}

/// `collision_interpolateOnTriangle` (weights as double, like Blender).
fn interp_tri(v1: V3, v2: V3, v3: V3, w: [f32; 3]) -> V3 {
    let mut to = ZERO3;
    for k in 0..3 {
        to[k] = (to[k] as f64 + v1[k] as f64 * w[0] as f64) as f32;
    }
    for k in 0..3 {
        to[k] = (to[k] as f64 + v2[k] as f64 * w[1] as f64) as f32;
    }
    for k in 0..3 {
        to[k] = (to[k] as f64 + v3[k] as f64 * w[2] as f64) as f32;
    }
    to
}

/// `VECADDMUL(v, a, (double)f)`: float += float * double, stored as float.
#[inline]
/// `VECADDMUL(v, a, w * s)`: the macro has no parentheses, so C computes `v += (a * w) * s`.
fn addmul2_d(v: &mut V3, a: V3, w: f64, s: f64) {
    for k in 0..3 {
        v[k] = (v[k] as f64 + a[k] as f64 * w * s) as f32;
    }
}
/// `VECADDMUL(v, a, w * s)` with float factors: `v += (a * w) * s` in float.
fn madd2(v: &mut V3, a: V3, w: f32, s: f32) {
    for k in 0..3 {
        v[k] += a[k] * w * s;
    }
}
fn addmul_d(v: &mut V3, a: V3, f: f64) {
    for k in 0..3 {
        v[k] = (v[k] as f64 + a[k] as f64 * f) as f32;
    }
}

/// `cloth_collision_impulse_vert`
fn impulse_vert(clamp_sq: f32, impulse: V3, cloth: &mut Cloth, vi: u32) {
    if cloth.s.mean_impulse {
        let v = &mut cloth.verts[vi as usize];
        if clamp_sq > 0.0 && len_sq(impulse) > clamp_sq {
            return;
        }
        add_to(&mut v.impulse, impulse);
        v.impulse_count += 1;
        return;
    }
    impulse_one(clamp_sq, impulse, &mut cloth.verts[vi as usize]);
}

#[inline(always)]
fn impulse_one(clamp_sq: f32, impulse: V3, v: &mut crate::cloth::Vertex) {
    let l = len_sq(impulse);
    if clamp_sq > 0.0 && l > clamp_sq {
        return;
    }
    for k in 0..3 {
        if v.impulse[k].abs() < impulse[k].abs() {
            v.impulse[k] = impulse[k];
        }
    }
    v.impulse_count += 1;
}

fn tri_pts(x: &[V3], t: [u32; 3]) -> [V3; 3] {
    [x[t[0] as usize], x[t[1] as usize], x[t[2] as usize]]
}

/// Worker threads for the narrow phase (results keep their order, so the result does not depend
/// on the thread count).
pub static THREADS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(4);

fn par_items<T: Send + Default + Clone>(items: &[CollPair], f: impl Fn(&CollPair) -> T + Sync) -> Vec<T> {
    let nt = THREADS.load(std::sync::atomic::Ordering::Relaxed).max(1);
    let mut out = vec![T::default(); items.len()];
    crate::pool::par_chunks_mut(&mut out, nt, 1024, |s, part| {
        for (k, x) in part.iter_mut().enumerate() {
            *x = f(&items[s + k]);
        }
    });
    out
}

fn par_map(items: &[(u32, u32)], f: impl Fn(usize, u32, u32) -> CollPair + Sync) -> Vec<CollPair> {
    let nt = THREADS.load(std::sync::atomic::Ordering::Relaxed).max(1);
    let mut out = vec![CollPair::default(); items.len()];
    crate::pool::par_chunks_mut(&mut out, nt, 1024, |s, part| {
        for (k, x) in part.iter_mut().enumerate() {
            let (a, b) = items[s + k];
            *x = f(s + k, a, b);
        }
    });
    out
}

/// `cloth_collision` (narrow phase for one overlap pair).
fn nearcheck_obj(cloth: &Cloth, col: &Collider, ia: u32, ib: u32, eps1: f32) -> CollPair {
    let ta = cloth.tris[ia as usize];
    let tb = col.tris[ib as usize];
    let tx: [V3; 3] = [cloth.verts[ta[0] as usize].tx, cloth.verts[ta[1] as usize].tx, cloth.verts[ta[2] as usize].tx];
    let pb3 = tri_pts(&col.x, tb);
    let eps2 = col.bvh.epsilon;
    let (distance, pa, pb, vect) = compute_collision_point_tri_tri(tx, pb3, col.culling, col.use_normal, cloth.s.fast);
    let mut cp = CollPair { inactive: true, ..Default::default() };
    if distance <= eps1 + eps2 + ALMOST_ZERO && len_sq(vect) > ALMOST_ZERO {
        cp.inactive = false;
        cp.ap = ta;
        cp.bp = tb;
        cp.normal = normalize(vect).0;
        cp.distance = distance;
        cp.aw = barycentric(pa, tx[0], tx[1], tx[2]);
        cp.bw = barycentric(pb, pb3[0], pb3[1], pb3[2]);
    }
    cp
}

/// `cloth_collision_response_static` (static collider: `current_v` = 0).
fn response_static(cloth: &mut Cloth, col: &Collider, pairs: &[CollPair], dt: f32) -> i32 {
    let clamp_sq = {
        let c = cloth.s.clamp * dt;
        c * c
    };
    let time_multiplier = 1.0 / (1.0 / cloth.s.steps_per_frame.max(1) as f32 * cloth.timescale);
    let epsilon2 = col.bvh.epsilon;
    let min_distance = (cloth.s.epsilon + epsilon2) * (8.0 / 9.0);
    let cl: &Cloth = cloth;
    // The impulse of each pair depends only on `tv`, which this loop does not change: compute them
    // on threads, then add them in pair order (the Blender result).
    let imp: Vec<(bool, [V3; 3])> = par_items(pairs, |cp| {
        let mut i1 = ZERO3;
        let mut i2 = ZERO3;
        let mut i3 = ZERO3;
        let mut result = false;
        let cloth = cl;
        let [w1, w2, w3] = cp.aw;
        let v1 = interp_tri(cloth.verts[cp.ap[0] as usize].tv, cloth.verts[cp.ap[1] as usize].tv, cloth.verts[cp.ap[2] as usize].tv, cp.aw);
        let v2 = interp_tri(ZERO3, ZERO3, ZERO3, cp.bw);
        let relvel = sub(v2, v1);
        let magrel = dot(relvel, cp.normal);
        let d = min_distance - cp.distance;
        if magrel > 0.0 {
            let vrel_t_pre = sub(relvel, mul(cp.normal, magrel));
            let magtangent = min_ff(col.friction * 0.01 * magrel, len(vrel_t_pre));
            if magtangent > ALMOST_ZERO {
                let vt = normalize(vrel_t_pre).0;
                let impulse = magtangent as f64 / 1.5;
                addmul2_d(&mut i1, vt, w1 as f64, impulse);
                addmul2_d(&mut i2, vt, w2 as f64, impulse);
                addmul2_d(&mut i3, vt, w3 as f64, impulse);
            }
            let mut impulse = if cloth.s.full_contact_cancel { magrel as f64 } else { (magrel / 1.5) as f64 };
            addmul2_d(&mut i1, cp.normal, w1 as f64, impulse);
            addmul2_d(&mut i2, cp.normal, w2 as f64, impulse);
            addmul2_d(&mut i3, cp.normal, w3 as f64, impulse);
            if magrel < 0.1 * d * time_multiplier && d > ALMOST_ZERO {
                let mut repulse = std_min(d / time_multiplier, 0.1 * d * time_multiplier - magrel);
                if impulse > ALMOST_ZERO as f64 {
                    repulse = min_ff(repulse, (5.0f64 * impulse) as f32);
                }
                repulse = max_ff(impulse as f32, repulse);
                impulse = (repulse / 1.5) as f64;
                if cloth.s.repulse_scale != 1.0 {
                    impulse *= cloth.s.repulse_scale as f64;
                }
                addmul_d(&mut i1, cp.normal, impulse);
                addmul_d(&mut i2, cp.normal, impulse);
                addmul_d(&mut i3, cp.normal, impulse);
            }
            if cloth.s.contact_mu > 0.0 {
                // settle contact: Coulomb friction, tangent impulse up to mu x the normal impulse
                let vt_pre = sub(relvel, mul(cp.normal, magrel));
                let vtl = len(vt_pre);
                let mt = min_ff(cloth.s.contact_mu * magrel, vtl);
                if mt > ALMOST_ZERO {
                    let vt = mul(vt_pre, 1.0 / vtl);
                    madd2(&mut i1, vt, w1, mt);
                    madd2(&mut i2, vt, w2, mt);
                    madd2(&mut i3, vt, w3, mt);
                }
            }
            result = true;
        } else if d > ALMOST_ZERO {
            let repulse = d / time_multiplier;
            let mut impulse = repulse / 4.5;
            if cloth.s.repulse_scale != 1.0 {
                impulse *= cloth.s.repulse_scale;
            }
            madd2(&mut i1, cp.normal, w1, impulse);
            madd2(&mut i2, cp.normal, w2, impulse);
            madd2(&mut i3, cp.normal, w3, impulse);
            if cloth.s.contact_mu > 0.0 {
                // settle contact: friction in the resting (push-out) branch too
                let vt_pre = sub(relvel, mul(cp.normal, magrel));
                let vtl = len(vt_pre);
                let mt = min_ff(cloth.s.contact_mu * (impulse - min_ff(magrel, 0.0)), vtl);
                if mt > ALMOST_ZERO {
                    let vt = mul(vt_pre, 1.0 / vtl);
                    madd2(&mut i1, vt, w1, mt);
                    madd2(&mut i2, vt, w2, mt);
                    madd2(&mut i3, vt, w3, mt);
                }
            }
            result = true;
        }
        (result, [i1, i2, i3])
    });
    let tm = std::time::Instant::now();
    // Serial rule: no impulse before the first pair with a result; then all active pairs.
    let Some(first) = pairs.iter().zip(&imp).position(|(cp, (r, _))| !cp.inactive && *r) else {
        cloth.coll.time_s[4] += tm.elapsed().as_secs_f64();
        return 0;
    };
    let list = (first..pairs.len()).filter(|&k| !pairs[k].inactive);
    for k in list {
        for s in 0..3 {
            impulse_vert(clamp_sq, imp[k].1[s], cloth, pairs[k].ap[s]);
        }
    }
    cloth.coll.time_s[4] += tm.elapsed().as_secs_f64();
    1
}

/// `cloth_selfcollision` (narrow phase).
fn nearcheck_self(cloth: &Cloth, mut ia: u32, mut ib: u32) -> CollPair {
    if ia > ib {
        std::mem::swap(&mut ia, &mut ib);
    }
    let ta = cloth.tris[ia as usize];
    let tb = cloth.tris[ib as usize];
    let pa3: [V3; 3] = [cloth.verts[ta[0] as usize].tx, cloth.verts[ta[1] as usize].tx, cloth.verts[ta[2] as usize].tx];
    let pb3: [V3; 3] = [cloth.verts[tb[0] as usize].tx, cloth.verts[tb[1] as usize].tx, cloth.verts[tb[2] as usize].tx];
    let eps = cloth.s.selfepsilon;
    let (distance, pa, pb, vect) = compute_collision_point_tri_tri(pa3, pb3, false, false, cloth.s.fast);
    let mut cp = CollPair { inactive: true, ..Default::default() };
    if distance <= eps * 2.0 + ALMOST_ZERO && len_sq(vect) > ALMOST_ZERO {
        cp.inactive = false;
        cp.ap = ta;
        cp.bp = tb;
        cp.normal = normalize(vect).0;
        cp.distance = distance;
        cp.aw = barycentric(pa, pa3[0], pa3[1], pa3[2]);
        cp.bw = barycentric(pb, pb3[0], pb3[1], pb3[2]);
    }
    cp
}

/// `cloth_selfcollision_response_static`
fn self_response_static(cloth: &mut Cloth, pairs: &[CollPair], dt: f32) -> i32 {
    let clamp_sq = {
        let c = cloth.s.self_clamp * dt;
        c * c
    };
    let time_multiplier = 1.0 / (1.0 / cloth.s.steps_per_frame.max(1) as f32 * cloth.timescale);
    let min_distance = (2.0 * cloth.s.selfepsilon) * (8.0 / 9.0);
    let cl: &Cloth = cloth;
    let imp: Vec<(bool, [V3; 3], [V3; 3])> = par_items(pairs, |cp| {
        let mut ia = [ZERO3; 3];
        let mut ib = [ZERO3; 3];
        let mut result = false;
        let cloth = cl;
        let [w1, w2, w3] = cp.aw;
        let [u1, u2, u3] = cp.bw;
        let tv = |k: u32| cloth.verts[k as usize].tv;
        let v1 = interp_tri(tv(cp.ap[0]), tv(cp.ap[1]), tv(cp.ap[2]), cp.aw);
        let v2 = interp_tri(tv(cp.bp[0]), tv(cp.bp[1]), tv(cp.bp[2]), cp.bw);
        let relvel = sub(v2, v1);
        let magrel = dot(relvel, cp.normal);
        let d = min_distance - cp.distance;
        if magrel > 0.0 {
            let vrel_t_pre = sub(relvel, mul(cp.normal, magrel));
            let magtangent = min_ff(cloth.s.self_friction * 0.01 * magrel, len(vrel_t_pre));
            if magtangent > ALMOST_ZERO {
                let vt = normalize(vrel_t_pre).0;
                let impulse = magtangent as f64 / 1.5;
                addmul2_d(&mut ia[0], vt, w1 as f64, impulse);
                addmul2_d(&mut ia[1], vt, w2 as f64, impulse);
                addmul2_d(&mut ia[2], vt, w3 as f64, impulse);
                addmul2_d(&mut ib[0], vt, u1 as f64, -impulse);
                addmul2_d(&mut ib[1], vt, u2 as f64, -impulse);
                addmul2_d(&mut ib[2], vt, u3 as f64, -impulse);
            }
            let mut impulse = (magrel / 3.0) as f64;
            addmul2_d(&mut ia[0], cp.normal, w1 as f64, impulse);
            addmul2_d(&mut ia[1], cp.normal, w2 as f64, impulse);
            addmul2_d(&mut ia[2], cp.normal, w3 as f64, impulse);
            addmul2_d(&mut ib[0], cp.normal, u1 as f64, -impulse);
            addmul2_d(&mut ib[1], cp.normal, u2 as f64, -impulse);
            addmul2_d(&mut ib[2], cp.normal, u3 as f64, -impulse);
            if magrel < 0.1 * d * time_multiplier && d > ALMOST_ZERO {
                let mut repulse = std_min(d / time_multiplier, 0.1 * d * time_multiplier - magrel);
                if impulse > ALMOST_ZERO as f64 {
                    repulse = min_ff(repulse, (5.0f64 * impulse) as f32);
                }
                repulse = max_ff(impulse as f32, repulse);
                impulse = (repulse / 1.5) as f64;
                addmul2_d(&mut ia[0], cp.normal, w1 as f64, impulse);
                addmul2_d(&mut ia[1], cp.normal, w2 as f64, impulse);
                addmul2_d(&mut ia[2], cp.normal, w3 as f64, impulse);
                addmul2_d(&mut ib[0], cp.normal, u1 as f64, -impulse);
                addmul2_d(&mut ib[1], cp.normal, u2 as f64, -impulse);
                addmul2_d(&mut ib[2], cp.normal, u3 as f64, -impulse);
            }
            result = true;
        } else if d > ALMOST_ZERO {
            let repulse = d * 1.0 / time_multiplier;
            let impulse = repulse / 9.0;
            madd2(&mut ia[0], cp.normal, w1, impulse);
            madd2(&mut ia[1], cp.normal, w2, impulse);
            madd2(&mut ia[2], cp.normal, w3, impulse);
            madd2(&mut ib[0], cp.normal, u1, -impulse);
            madd2(&mut ib[1], cp.normal, u2, -impulse);
            madd2(&mut ib[2], cp.normal, u3, -impulse);
            result = true;
        }
        (result, ia, ib)
    });
    let tm = std::time::Instant::now();
    let Some(first) = pairs.iter().zip(&imp).position(|(cp, (r, _, _))| !cp.inactive && *r) else {
        cloth.coll.time_s[4] += tm.elapsed().as_secs_f64();
        return 0;
    };
    let list = (first..pairs.len()).filter(|&k| !pairs[k].inactive);
    for k in list {
        for s in 0..3 {
            impulse_vert(clamp_sq, imp[k].1[s], cloth, pairs[k].ap[s]);
        }
        for s in 0..3 {
            impulse_vert(clamp_sq, imp[k].2[s], cloth, pairs[k].bp[s]);
        }
    }
    cloth.coll.time_s[4] += tm.elapsed().as_secs_f64();
    1
}

/// Apply the collected impulses (shared part of the two `*_resolve` functions).
fn apply_impulses(cloth: &mut Cloth, touched: &mut [bool]) -> i32 {
    let mut ret = 0;
    let mean = cloth.s.mean_impulse;
    for (i, v) in cloth.verts.iter_mut().enumerate() {
        if v.impulse_count != 0 {
            touched[i] = true;
            if mean {
                v.impulse = mul(v.impulse, 1.0 / v.impulse_count as f32);
            }
            add_to(&mut v.tv, v.impulse);
            add_to(&mut v.dcvel, v.impulse);
            v.impulse = ZERO3;
            v.impulse_count = 0;
            ret += 1;
        }
    }
    ret
}

/// Add the pair kinds to the statistics: [computed, cached, plane early-out, (active)].
fn count_kinds(pairs: &[CollPair], tests: &mut [u64; 4]) {
    for p in pairs {
        tests[[0, 2, 1][p.kind as usize]] += 1;
    }
}

fn cloth_tris_tx(cloth: &Cloth) -> Vec<[V3; 3]> {
    cloth.tris.iter().map(|t| [cloth.verts[t[0] as usize].tx, cloth.verts[t[1] as usize].tx, cloth.verts[t[2] as usize].tx]).collect()
}

/// All 3 points of `a` are more than `thr` above the plane through `b0` with unit normal `n`
/// (then the triangle distance is more than `thr`).
#[inline]
fn above(a: &[V3; 3], b0: V3, n: V3, thr: f32) -> bool {
    a.iter().all(|p| dot(sub(*p, b0), n) > thr)
}

/// Separation test against the 3 edge planes of triangle `b` (planes through an edge, at right
/// angles to `b`, normal pointing away from `b`): true if all points of `a` are more than `thr`
/// outside one of them. A true result proves that the triangle distance is more than `thr`.
#[inline]
fn outside_edges(a: &[V3; 3], b: &[V3; 3], nb: V3, thr: f32) -> bool {
    for i in 0..3 {
        let (p, q, r) = (b[i], b[(i + 1) % 3], b[(i + 2) % 3]);
        let e = cross(sub(q, p), nb);
        let l = len(e);
        if l <= 1e-20 {
            continue;
        }
        let mut m = mul(e, 1.0 / l);
        if dot(sub(r, p), m) > 0.0 {
            m = neg(m);
        }
        if a.iter().all(|x| dot(sub(*x, p), m) > thr) {
            return true;
        }
    }
    false
}

/// Separating-axis test on the 9 edge-edge axes: true if the projections of the two triangles on
/// one axis (unit length) have a gap of more than `thr`. Then the triangle distance is more than `thr`.
#[inline]
fn edge_axes_separate(a: &[V3; 3], b: &[V3; 3], thr: f32) -> bool {
    for i in 0..3 {
        let ea = sub(a[(i + 1) % 3], a[i]);
        for j in 0..3 {
            let eb = sub(b[(j + 1) % 3], b[j]);
            let c = cross(ea, eb);
            let l2 = dot(c, c);
            if l2 <= 1e-24 {
                continue;
            }
            let u = mul(c, 1.0 / l2.sqrt());
            let (pa0, pa1, pa2) = (dot(a[0], u), dot(a[1], u), dot(a[2], u));
            let (pb0, pb1, pb2) = (dot(b[0], u), dot(b[1], u), dot(b[2], u));
            let (amin, amax) = (pa0.min(pa1).min(pa2), pa0.max(pa1).max(pa2));
            let (bmin, bmax) = (pb0.min(pb1).min(pb2), pb0.max(pb1).max(pb2));
            if bmin - amax > thr || amin - bmax > thr {
                return true;
            }
        }
    }
    false
}

/// `cloth_bvh_collision`. Exact path: Blender float order. Cached narrow-phase results (pairs whose
/// cloth vertices did not move since the last round) and the active-pair list do not change the
/// result. Fast path (`s.fast`): plane early-out, more broad-phase tasks, and `tx` is updated only
/// for vertices that got an impulse.
pub fn cloth_bvh_collision(cloth: &mut Cloth, colliders: &[Collider], _step: f32, dt: f32) -> i32 {
    let mut ret = 0i32;
    let use_obj = cloth.s.collision && !colliders.is_empty();
    let use_self = cloth.s.self_collision;
    if !use_obj && !use_self {
        return 0;
    }
    let fast = cloth.s.fast;
    let (f_deep, f_early, f_touch) = (true, fast, fast);
    let tb = std::time::Instant::now();
    let tris_tx = cloth_tris_tx(cloth);
    let mut overlap_obj: Vec<Vec<(u32, u32)>> = vec![vec![]; colliders.len()];
    let mut bvh_updated = false;
    if cloth.s.collision {
        if cloth.coll.tree.is_none() {
            let txold: Vec<[V3; 3]> = cloth.tris.iter().map(|t| [cloth.verts[t[0] as usize].xold, cloth.verts[t[1] as usize].xold, cloth.verts[t[2] as usize].xold]).collect();
            cloth.coll.tree = Some(KdopBvh::build(&txold, cloth.s.epsilon));
        }
        let tree = cloth.coll.tree.as_mut().unwrap();
        tree.update(&tris_tx);
        bvh_updated = true;
        let tree = cloth.coll.tree.as_ref().unwrap();
        for (ci, col) in colliders.iter().enumerate() {
            let verts = &cloth.verts;
            let tris = &cloth.tris;
            let filter = |a: usize, _b: usize| {
                let t = tris[a];
                let f = verts[t[0] as usize].flags & verts[t[1] as usize].flags & verts[t[2] as usize].flags;
                f & (VERT_PINNED | VERT_NOOBJCOLL) == 0
            };
            overlap_obj[ci] = tree.overlap_ex(&col.bvh, &filter, f_deep);
        }
    }
    let mut overlap_self: Vec<(u32, u32)> = vec![];
    if use_self {
        let shared = (cloth.s.selfepsilon - cloth.s.epsilon).abs() <= 1e-6 && cloth.s.collision;
        if shared {
            if !bvh_updated {
                cloth.coll.tree.as_mut().unwrap().update(&tris_tx);
            }
        } else {
            if cloth.coll.self_tree.is_none() {
                let txold: Vec<[V3; 3]> = cloth.tris.iter().map(|t| [cloth.verts[t[0] as usize].xold, cloth.verts[t[1] as usize].xold, cloth.verts[t[2] as usize].xold]).collect();
                cloth.coll.self_tree = Some(KdopBvh::build(&txold, cloth.s.selfepsilon));
            }
            cloth.coll.self_tree.as_mut().unwrap().update(&tris_tx);
        }
        if cloth.coll.sew_adj.len() != cloth.verts.len() {
            let mut adj = vec![vec![]; cloth.verts.len()];
            for &(a, b) in &cloth.sew_edges {
                adj[a as usize].push(b);
                adj[b as usize].push(a);
            }
            cloth.coll.sew_adj = adj;
        }
        let tree = if shared { cloth.coll.tree.as_ref().unwrap() } else { cloth.coll.self_tree.as_ref().unwrap() };
        let verts = &cloth.verts;
        let tris = &cloth.tris;
        let adj = &cloth.coll.sew_adj;
        let use_sew = cloth.s.use_sewing;
        let filter = |a: usize, b: usize| {
            if a == b {
                return false;
            }
            let ta = tris[a];
            let tb = tris[b];
            let fa = verts[ta[0] as usize].flags & verts[ta[1] as usize].flags & verts[ta[2] as usize].flags;
            let fb = verts[tb[0] as usize].flags & verts[tb[1] as usize].flags & verts[tb[2] as usize].flags;
            if (fa | fb) & VERT_NOSELFCOLL != 0 {
                return false;
            }
            if (fa & fb) & VERT_PINNED != 0 {
                return false;
            }
            for i in 0..3 {
                for j in 0..3 {
                    if ta[i] == tb[j] {
                        return false;
                    }
                    if use_sew && adj[ta[i] as usize].contains(&tb[j]) {
                        return false;
                    }
                }
            }
            true
        };
        overlap_self = tree.overlap_self_ex(&filter, f_deep);
    }
    cloth.coll.time_s[0] += tb.elapsed().as_secs_f64();
    let eps1 = cloth.s.epsilon;
    let n = cloth.verts.len();
    let mut rounds = 0u32;
    let mut prev_tx: Vec<V3> = vec![ZERO3; n];
    let mut moved = vec![true; n];
    let mut cache_obj: Vec<Vec<CollPair>> = vec![vec![]; colliders.len()];
    let mut cache_self: Vec<CollPair> = vec![];
    let mut touched = vec![false; n];
    loop {
        if rounds > 0 {
            for (i, v) in cloth.verts.iter().enumerate() {
                let p = prev_tx[i];
                moved[i] = v.tx[0].to_bits() != p[0].to_bits() || v.tx[1].to_bits() != p[1].to_bits() || v.tx[2].to_bits() != p[2].to_bits();
            }
        }
        for (i, v) in cloth.verts.iter().enumerate() {
            prev_tx[i] = v.tx;
        }
        let first = rounds == 0;
        let mut ret2 = 0i32;
        let mut tests = [0u64; 4];
        if use_obj {
            let mut collided = false;
            let mut active: Vec<Vec<CollPair>> = vec![vec![]; colliders.len()];
            for (ci, col) in colliders.iter().enumerate() {
                if overlap_obj[ci].is_empty() {
                    continue;
                }
                let cl: &Cloth = cloth;
                let tn = std::time::Instant::now();
                let cache = &cache_obj[ci];
                let mv = &moved;
                let thr = (eps1 + col.bvh.epsilon) * 1.001 + 1e-6;
                let pairs = par_map(&overlap_obj[ci], |k, a, b| {
                    let t = cl.tris[a as usize];
                    if !first && !mv[t[0] as usize] && !mv[t[1] as usize] && !mv[t[2] as usize] {
                        return CollPair { kind: 2, ..cache[k] };
                    }
                    if f_early && col.culling && !col.use_normal {
                        let tx = [cl.verts[t[0] as usize].tx, cl.verts[t[1] as usize].tx, cl.verts[t[2] as usize].tx];
                        let tb = col.tris[b as usize];
                        let pb = [col.x[tb[0] as usize], col.x[tb[1] as usize], col.x[tb[2] as usize]];
                        let nb = col.nrm[b as usize];
                        // A cloth point behind the centroid plane starts the Blender "backside" ray
                        // test, which can give a contact at any distance: no early-out then.
                        if above(&tx, pb[0], nb, thr) {
                            return CollPair { inactive: true, kind: 1, ..Default::default() };
                        }
                        let cent = mid3(pb[0], pb[1], pb[2]);
                        let back = tx.iter().any(|p| dot(sub(*p, cent), nb) < 0.0);
                        if !back && (outside_edges(&tx, &pb, nb, thr) || edge_axes_separate(&tx, &pb, thr)) {
                            return CollPair { inactive: true, kind: 1, ..Default::default() };
                        }
                    }
                    nearcheck_obj(cl, col, a, b, eps1)
                });
                count_kinds(&pairs, &mut tests);
                active[ci] = pairs.iter().filter(|p| !p.inactive).copied().collect();
                tests[3] += active[ci].len() as u64;
                cache_obj[ci] = pairs;
                cloth.coll.time_s[1] += tn.elapsed().as_secs_f64();
                if !active[ci].is_empty() {
                    collided = true;
                }
            }
            if collided {
                let tr = std::time::Instant::now();
                // cloth_bvh_objcollisions_resolve
                let mut r = 0;
                for _j in 0..2 {
                    let mut result = 0;
                    for (ci, col) in colliders.iter().enumerate() {
                        result += response_static(cloth, col, &active[ci], dt);
                    }
                    if result != 0 {
                        r += apply_impulses(cloth, &mut touched);
                    } else {
                        break;
                    }
                }
                cloth.coll.contacts += active.iter().map(|p| p.len() as u64).sum::<u64>();
                ret += r;
                ret2 += ret;
                cloth.coll.time_s[2] += tr.elapsed().as_secs_f64();
            }
        }
        if use_self && !overlap_self.is_empty() {
            let cl: &Cloth = cloth;
            let tn = std::time::Instant::now();
            let cache = &cache_self;
            let mv = &moved;
            let thr = cl.s.selfepsilon * 2.0 * 1.001 + 1e-6;
            let pairs: Vec<CollPair> = par_map(&overlap_self, |k, a, b| {
                let ta = cl.tris[a as usize];
                let tb = cl.tris[b as usize];
                if !first && !mv[ta[0] as usize] && !mv[ta[1] as usize] && !mv[ta[2] as usize] && !mv[tb[0] as usize] && !mv[tb[1] as usize] && !mv[tb[2] as usize] {
                    return CollPair { kind: 2, ..cache[k] };
                }
                if f_early {
                    let pa = [cl.verts[ta[0] as usize].tx, cl.verts[ta[1] as usize].tx, cl.verts[ta[2] as usize].tx];
                    let pb = [cl.verts[tb[0] as usize].tx, cl.verts[tb[1] as usize].tx, cl.verts[tb[2] as usize].tx];
                    let na = normal_tri(pa[0], pa[1], pa[2]).0;
                    let nb = normal_tri(pb[0], pb[1], pb[2]).0;
                    if above(&pa, pb[0], nb, thr)
                        || above(&pa, pb[0], neg(nb), thr)
                        || above(&pb, pa[0], na, thr)
                        || above(&pb, pa[0], neg(na), thr)
                        || outside_edges(&pa, &pb, nb, thr)
                        || outside_edges(&pb, &pa, na, thr)
                        || edge_axes_separate(&pa, &pb, thr)
                    {
                        return CollPair { inactive: true, kind: 1, ..Default::default() };
                    }
                }
                nearcheck_self(cl, a, b)
            });
            count_kinds(&pairs, &mut tests);
            let active: Vec<CollPair> = pairs.iter().filter(|p| !p.inactive).copied().collect();
            tests[3] += active.len() as u64;
            cache_self = pairs;
            cloth.coll.time_s[1] += tn.elapsed().as_secs_f64();
            cloth.coll.time_s[3] += tn.elapsed().as_secs_f64();
            let tr = std::time::Instant::now();
            if !active.is_empty() {
                let mut r = 0;
                for _j in 0..2 {
                    let result = self_response_static(cloth, &active, dt);
                    if result != 0 {
                        r += apply_impulses(cloth, &mut touched);
                    }
                    if result == 0 {
                        break;
                    }
                }
                cloth.coll.self_contacts += active.len() as u64;
                ret += r;
                ret2 += ret;
            }
            cloth.coll.time_s[2] += tr.elapsed().as_secs_f64();
        }
        for k in 0..4 {
            cloth.coll.tests[k] += tests[k];
        }
        if ret2 != 0 {
            let use_pins = cloth.s.use_pins;
            for (i, v) in cloth.verts.iter_mut().enumerate() {
                if use_pins && v.flags & VERT_PINNED != 0 {
                    continue;
                }
                if f_touch && !touched[i] {
                    continue;
                }
                v.tx = add(v.txold, v.tv);
            }
        }
        touched.iter_mut().for_each(|t| *t = false);
        rounds += 1;
        if !(ret2 != 0 && cloth.s.loop_count > rounds) {
            break;
        }
    }
    ret.min(1)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn quad_tree_overlap_equals_brute_force() {
        // 1500 triangles (> 1024: the per-root-child task order is used) on a wavy sheet.
        let mut tris: Vec<[V3; 3]> = vec![];
        for i in 0..1500 {
            let x = (i % 50) as f32 * 0.02;
            let y = (i / 50) as f32 * 0.02;
            let z = (x * 7.0).sin() * 0.01 + (y * 5.0).cos() * 0.01;
            tris.push([[x, y, z], [x + 0.02, y, z], [x, y + 0.02, z + 0.003]]);
        }
        let mut t = KdopBvh::build(&tris, 0.004);
        for round in 0..2 {
            let mut got = t.overlap_self(|_, _| true);
            let mut want = vec![];
            for a in 0..tris.len() {
                for b in a + 1..tris.len() {
                    if kdop_overlap(&kdop_of(&tris[a], 0.004), &kdop_of(&tris[b], 0.004)) {
                        want.push((a as u32, b as u32));
                    }
                }
            }
            for p in got.iter_mut() {
                if p.0 > p.1 {
                    *p = (p.1, p.0);
                }
            }
            let n = got.len();
            got.sort();
            got.dedup();
            assert_eq!(got.len(), n, "a pair is reported twice");
            assert_eq!(got, want, "round {round}");
            // move the sheet, refit, test again
            for tri in tris.iter_mut() {
                for p in tri.iter_mut() {
                    p[2] += p[0] * 0.05;
                }
            }
            t.update(&tris);
        }
    }

    #[test]
    fn fast_skips_do_not_change_the_tri_tri_result() {
        // Random small triangles near each other: the box and plane-height skips must give the same
        // bits, and the separating-axis test must not remove a pair closer than the threshold.
        let mut seed = 12345u64;
        let mut rnd = move || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed >> 33) as f32 / (1u64 << 31) as f32) - 0.5
        };
        let thr = 0.011f32 * 1.001 + 1e-6;
        let (mut separated, mut close) = (0, 0);
        for _ in 0..200_000 {
            let o = [1.3 + rnd() * 0.02, 0.4 + rnd() * 0.02, -0.7 + rnd() * 0.02];
            let mut tri = || -> [V3; 3] { std::array::from_fn(|_| [o[0] + rnd() * 0.03, o[1] + rnd() * 0.03, o[2] + rnd() * 0.03]) };
            let (a, b) = (tri(), tri());
            for (cull, nrm) in [(false, false), (true, false)] {
                let r0 = compute_collision_point_tri_tri(a, b, cull, nrm, false);
                let r1 = compute_collision_point_tri_tri(a, b, cull, nrm, true);
                let bits = |r: (f32, V3, V3, V3)| [r.0.to_bits(), r.1[0].to_bits(), r.1[1].to_bits(), r.1[2].to_bits(), r.2[0].to_bits(), r.2[1].to_bits(), r.2[2].to_bits(), r.3[0].to_bits(), r.3[1].to_bits(), r.3[2].to_bits()];
                assert_eq!(bits(r0), bits(r1));
            }
            let d = compute_collision_point_tri_tri(a, b, false, false, false).0;
            if edge_axes_separate(&a, &b, thr) {
                separated += 1;
                assert!(d > thr, "separated pair at distance {d}");
            } else if d <= thr {
                close += 1;
            }
        }
        assert!(separated > 0 && close > 0);
    }

    #[test]
    fn impulse_merge_max_abs_and_mean() {
        // Blender keeps the largest absolute value of each component; the settle phase takes the mean.
        let input = crate::cloth::ClothInput {
            positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            tris: vec![[0, 1, 2]],
            ..Default::default()
        };
        for mean in [false, true] {
            let s = crate::cloth::Settings { mean_impulse: mean, ..crate::cloth::Settings::default() };
            let mut c = Cloth::new(&input, s).unwrap();
            let tv0 = c.verts[0].tv;
            impulse_vert(0.0, [1.0, 0.0, 0.5], &mut c, 0);
            impulse_vert(0.0, [-3.0, 2.0, 0.0], &mut c, 0);
            // a clamped impulse is not counted
            impulse_vert(1.0, [5.0, 5.0, 5.0], &mut c, 0);
            let mut touched = vec![false; 3];
            assert_eq!(apply_impulses(&mut c, &mut touched), 1);
            assert_eq!(touched, vec![true, false, false]);
            let d = sub(c.verts[0].tv, tv0);
            let want = if mean { [-1.0, 1.0, 0.25] } else { [-3.0, 2.0, 0.5] };
            assert_eq!(d, want, "mean {mean}");
            assert_eq!(c.verts[0].impulse_count, 0);
        }
    }

    #[test]
    fn kdop_self_overlap_finds_pairs() {
        let tris: Vec<[V3; 3]> = (0..8).map(|i| {
            let x = i as f32 * 0.1;
            [[x, 0.0, 0.0], [x + 0.1, 0.0, 0.0], [x, 0.1, 0.0]]
        }).collect();
        let t = KdopBvh::build(&tris, 0.01);
        let pairs = t.overlap_self(|_, _| true);
        // neighbours touch: at least the 7 consecutive pairs
        assert!(pairs.len() >= 7, "{}", pairs.len());
        for (a, b) in pairs {
            assert_ne!(a, b);
        }
    }
}
