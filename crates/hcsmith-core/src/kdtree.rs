//! KD-tree on float32 3D points: a port of Blender's `BLI_kdtree.hh` (v5.2.0) for `float3`.
//!
//! The node layout after `balance` is the same as in Blender (the same quick-select partition), so
//! traversal order, `find`, `range` and the duplicate search give the same results and the same
//! order as `mathutils.kdtree.KDTree` and `bmesh.ops.remove_doubles`.

const UNSET: u32 = u32::MAX;

#[derive(Clone, Copy, Debug)]
struct Node {
    left: u32,
    right: u32,
    co: [f32; 3],
    index: i32,
    d: u32,
}

#[derive(Clone, Debug, Default)]
pub struct KdTree {
    nodes: Vec<Node>,
    root: u32,
    max_node_index: i32,
    balanced: bool,
}

/// One result of `find` / `find_n` / `range`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Nearest {
    pub index: i32,
    pub dist: f32,
    pub co: [f32; 3],
}

#[inline]
fn dist_sq(a: &[f32; 3], b: &[f32; 3]) -> f32 {
    // float3 length_squared(a - b): products and sums in float, left to right.
    let d = [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    d[0] * d[0] + d[1] * d[1] + d[2] * d[2]
}

impl KdTree {
    pub fn new(capacity: usize) -> KdTree {
        KdTree { nodes: Vec::with_capacity(capacity), root: UNSET - 1, max_node_index: -1, balanced: false }
    }

    pub fn len(&self) -> usize {
        self.nodes.len()
    }
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    pub fn insert(&mut self, index: i32, co: [f32; 3]) {
        self.nodes.push(Node { left: UNSET, right: UNSET, co, index, d: 0 });
        self.max_node_index = self.max_node_index.max(index);
        self.balanced = false;
    }

    pub fn is_balanced(&self) -> bool {
        self.balanced
    }

    pub fn balance(&mut self) {
        if self.root != UNSET - 1 {
            for n in self.nodes.iter_mut() {
                n.left = UNSET;
                n.right = UNSET;
            }
        }
        let len = self.nodes.len() as u32;
        self.root = balance_rec(&mut self.nodes, 0, len, 0, 0);
        self.balanced = true;
    }

    /// Nearest point (Blender `kdtree_find_nearest`). None when the tree is empty.
    pub fn find(&self, co: [f32; 3]) -> Option<Nearest> {
        self.find_filtered(co, |_| true)
    }

    /// Nearest point whose index passes `filter` (Blender `kdtree_find_nearest_cb` with a 0/1 filter).
    pub fn find_filtered(&self, co: [f32; 3], filter: impl Fn(i32) -> bool) -> Option<Nearest> {
        if self.root == UNSET || self.nodes.is_empty() {
            return None;
        }
        let nodes = &self.nodes;
        let mut min_node: Option<usize> = None;
        let mut min_dist = f32::MAX;
        let mut stack: Vec<u32> = Vec::with_capacity(100);
        stack.push(self.root);
        while let Some(i) = stack.pop() {
            let node = &nodes[i as usize];
            let ax = node.d as usize;
            let mut cur = node.co[ax] - co[ax];
            let test = |min_dist: &mut f32, min_node: &mut Option<usize>| {
                let d2 = dist_sq(&node.co, &co);
                if d2 < *min_dist && filter(node.index) {
                    *min_dist = d2;
                    *min_node = Some(i as usize);
                }
            };
            if cur < 0.0 {
                cur = -cur * cur;
                if -cur < min_dist {
                    test(&mut min_dist, &mut min_node);
                    if node.left != UNSET {
                        stack.push(node.left);
                    }
                }
                if node.right != UNSET {
                    stack.push(node.right);
                }
            } else {
                cur = cur * cur;
                if cur < min_dist {
                    test(&mut min_dist, &mut min_node);
                    if node.right != UNSET {
                        stack.push(node.right);
                    }
                }
                if node.left != UNSET {
                    stack.push(node.left);
                }
            }
        }
        min_node.map(|m| Nearest { index: nodes[m].index, dist: min_dist.sqrt(), co: nodes[m].co })
    }

    /// The `n` nearest points, nearest first (Blender `kdtree_find_nearest_n`, same traversal and
    /// the same ordered insert, so ties keep the Blender order).
    pub fn find_n(&self, co: [f32; 3], n: usize) -> Vec<Nearest> {
        let mut out: Vec<Nearest> = Vec::with_capacity(n);
        if self.root == UNSET || self.nodes.is_empty() || n == 0 {
            return out;
        }
        let nodes = &self.nodes;
        // `nearest_ordered_insert`: dist holds the squared distance until the end.
        let insert = |out: &mut Vec<Nearest>, index: i32, dist: f32, nco: [f32; 3]| {
            if out.len() < n {
                out.push(Nearest { index, dist, co: nco });
            }
            let mut i = out.len() - 1;
            while i > 0 {
                if dist >= out[i - 1].dist {
                    break;
                }
                out[i] = out[i - 1];
                i -= 1;
            }
            out[i] = Nearest { index, dist, co: nco };
        };
        let root = &nodes[self.root as usize];
        insert(&mut out, root.index, dist_sq(&co, &root.co), root.co);
        let mut stack: Vec<u32> = Vec::with_capacity(100);
        let rd = root.d as usize;
        if co[rd] < root.co[rd] {
            if root.right != UNSET {
                stack.push(root.right);
            }
            if root.left != UNSET {
                stack.push(root.left);
            }
        } else {
            if root.left != UNSET {
                stack.push(root.left);
            }
            if root.right != UNSET {
                stack.push(root.right);
            }
        }
        while let Some(ni) = stack.pop() {
            let node = &nodes[ni as usize];
            let ax = node.d as usize;
            let mut cur = node.co[ax] - co[ax];
            if cur < 0.0 {
                cur = -cur * cur;
                if out.len() < n || -cur < out[out.len() - 1].dist {
                    let d = dist_sq(&co, &node.co);
                    if out.len() < n || d < out[out.len() - 1].dist {
                        insert(&mut out, node.index, d, node.co);
                    }
                    if node.left != UNSET {
                        stack.push(node.left);
                    }
                }
                if node.right != UNSET {
                    stack.push(node.right);
                }
            } else {
                cur = cur * cur;
                if out.len() < n || cur < out[out.len() - 1].dist {
                    let d = dist_sq(&co, &node.co);
                    if out.len() < n || d < out[out.len() - 1].dist {
                        insert(&mut out, node.index, d, node.co);
                    }
                    if node.right != UNSET {
                        stack.push(node.right);
                    }
                }
                if node.left != UNSET {
                    stack.push(node.left);
                }
            }
        }
        for r in out.iter_mut() {
            r.dist = r.dist.sqrt();
        }
        out
    }

    /// All points within `range`, sorted by distance (Blender `kdtree_range_search`, which sorts).
    pub fn range(&self, co: [f32; 3], range: f32) -> Vec<Nearest> {
        let mut out = Vec::new();
        self.range_cb(co, range, |index, nco, d2| {
            out.push(Nearest { index, dist: d2.sqrt(), co: nco });
            true
        });
        // qsort with nearest_cmp_dist: glibc qsort is a stable merge sort, like `sort_by`.
        out.sort_by(|a, b| a.dist.partial_cmp(&b.dist).unwrap_or(std::cmp::Ordering::Equal));
        out
    }

    /// Range search with a callback in traversal order (Blender `kdtree_range_search_cb`).
    /// The callback gets (index, co, dist_sq); a false return stops the search.
    pub fn range_cb(&self, co: [f32; 3], range: f32, mut f: impl FnMut(i32, [f32; 3], f32) -> bool) {
        if self.root == UNSET || self.nodes.is_empty() {
            return;
        }
        let range_sq = range * range;
        let nodes = &self.nodes;
        let mut stack: Vec<u32> = Vec::with_capacity(100);
        stack.push(self.root);
        while let Some(i) = stack.pop() {
            let node = &nodes[i as usize];
            let ax = node.d as usize;
            if co[ax] + range < node.co[ax] {
                if node.left != UNSET {
                    stack.push(node.left);
                }
            } else if co[ax] - range > node.co[ax] {
                if node.right != UNSET {
                    stack.push(node.right);
                }
            } else {
                let d2 = dist_sq(&node.co, &co);
                if d2 <= range_sq && !f(node.index, node.co, d2) {
                    break;
                }
                if node.left != UNSET {
                    stack.push(node.left);
                }
                if node.right != UNSET {
                    stack.push(node.right);
                }
            }
        }
    }

    /// Blender `kdtree_calc_duplicates_cb` with the target rule of `bmesh_find_doubles_by_distance_impl`
    /// (two points: the lower index; more: the point nearest to the centroid, lower index on a tie).
    /// `duplicates[i]` must hold -1 (candidate) or i (keep). Returns the number of merges.
    pub fn calc_duplicates_bmesh(&self, range: f32, duplicates: &mut [i32], has_self_index: bool) -> usize {
        if self.root == UNSET || self.nodes.is_empty() {
            return 0;
        }
        let nodes = &self.nodes;
        let mut index_to_node = vec![0usize; (self.max_node_index + 1) as usize];
        for (i, n) in nodes.iter().enumerate() {
            index_to_node[n.index as usize] = i;
        }
        let mut found = 0usize;
        if has_self_index {
            let mut best = vec![0f32; (self.max_node_index + 1) as usize];
            for i in 0..nodes.len() {
                let node_index = nodes[i].index;
                if node_index != duplicates[node_index as usize] {
                    continue;
                }
                let search_co = nodes[index_to_node[node_index as usize]].co;
                self.range_cb(search_co, range, |nb, _co, d2| {
                    let t = duplicates[nb as usize];
                    if t == -1 {
                        duplicates[nb as usize] = node_index;
                        best[nb as usize] = d2;
                        found += 1;
                    } else if t != nb {
                        let b = &mut best[nb as usize];
                        if d2 < *b || (d2 == *b && node_index < t) {
                            *b = d2;
                            duplicates[nb as usize] = node_index;
                        }
                    }
                    true
                });
            }
        }
        let mut cluster: Vec<i32> = Vec::new();
        for i in 0..nodes.len() {
            let node_index = nodes[i].index;
            if duplicates[node_index as usize] != -1 {
                continue;
            }
            let search_co = nodes[index_to_node[node_index as usize]].co;
            self.range_cb(search_co, range, |nb, _co, _d2| {
                if duplicates[nb as usize] == -1 {
                    cluster.push(nb);
                }
                true
            });
            // The search point itself is in range (distance 0) and is still -1: Blender's cluster
            // includes it too, then appends `node_index` again at the end.
            if cluster.is_empty() {
                continue;
            }
            found += cluster.len();
            cluster.push(node_index);
            let ci = target_in_cluster(&cluster, |k| nodes[index_to_node[k as usize]].co);
            let target = cluster[ci];
            for &c in &cluster {
                duplicates[c as usize] = target;
            }
            cluster.clear();
        }
        found
    }

    /// Blender `kdtree_calc_duplicates_fast` (`deduplicate_recursive`): `duplicates[i]` holds -1
    /// (candidate) or i (keep, still a target). Each search marks the candidates in `range` with
    /// the search index. `use_index_order`: search in index order (else node order). Returns the
    /// number of merges found. (MODSTACK lane MS-C: the WELD modifier.)
    pub fn calc_duplicates_fast(&self, range: f32, use_index_order: bool, duplicates: &mut [i32]) -> usize {
        if self.root == UNSET || self.root == UNSET - 1 || self.nodes.is_empty() {
            return 0;
        }
        #[allow(clippy::too_many_arguments)] // deduplicate_recursive arguments
        fn rec(nodes: &[Node], i: u32, search: i32, co: &[f32; 3], range: f32, range_sq: f32, dup: &mut [i32], found: &mut usize) {
            let node = &nodes[i as usize];
            let d = node.d as usize;
            if co[d] + range <= node.co[d] {
                if node.left != UNSET {
                    rec(nodes, node.left, search, co, range, range_sq, dup, found);
                }
            } else if co[d] - range >= node.co[d] {
                if node.right != UNSET {
                    rec(nodes, node.right, search, co, range, range_sq, dup, found);
                }
            } else {
                if search != node.index && dup[node.index as usize] == -1 && dist_sq(&node.co, co) <= range_sq {
                    dup[node.index as usize] = search;
                    *found += 1;
                }
                if node.left != UNSET {
                    rec(nodes, node.left, search, co, range, range_sq, dup, found);
                }
                if node.right != UNSET {
                    rec(nodes, node.right, search, co, range, range_sq, dup, found);
                }
            }
        }
        let range_sq = range * range;
        let mut found = 0usize;
        let order: Vec<i32> = if use_index_order {
            let mut o = vec![-1i32; (self.max_node_index + 1) as usize];
            for (i, n) in self.nodes.iter().enumerate() {
                o[n.index as usize] = i as i32;
            }
            o
        } else {
            (0..self.nodes.len() as i32).collect()
        };
        for (i, &node_index) in order.iter().enumerate() {
            if node_index == -1 {
                continue;
            }
            let index = if use_index_order { i as i32 } else { self.nodes[node_index as usize].index };
            if duplicates[index as usize] == -1 || duplicates[index as usize] == index {
                let co = self.nodes[node_index as usize].co;
                let prev = found;
                rec(&self.nodes, self.root, index, &co, range, range_sq, duplicates, &mut found);
                if found != prev {
                    duplicates[index as usize] = index;
                }
            }
        }
        found
    }
}

/// bmesh `deduplicate_target_calc_fn`.
fn target_in_cluster(cluster: &[i32], co: impl Fn(i32) -> [f32; 3]) -> usize {
    let n = cluster.len();
    if n == 2 {
        return if cluster[0] < cluster[1] { 0 } else { 1 };
    }
    let mut c = [0f32; 3];
    for &k in cluster {
        let p = co(k);
        c[0] += p[0];
        c[1] += p[1];
        c[2] += p[2];
    }
    let nf = n as f32;
    c = [c[0] / nf, c[1] / nf, c[2] / nf];
    let end = n - 1;
    let mut i_best = end;
    let mut best = dist_sq(&c, &co(cluster[i_best]));
    for i in 0..end {
        let t = dist_sq(&c, &co(cluster[i]));
        if t > best {
            continue;
        }
        if t == best && cluster[i] > cluster[i_best] {
            continue;
        }
        i_best = i;
        best = t;
    }
    i_best
}

/// Blender `detail::kdtree_balance` on `nodes[ofs..ofs+len]` (indices into the whole array).
fn balance_rec(all: &mut [Node], ofs: u32, len: u32, axis: u32, _depth: u32) -> u32 {
    if len == 0 {
        return UNSET;
    }
    if len == 1 {
        return ofs;
    }
    let nodes = &mut all[ofs as usize..(ofs + len) as usize];
    let mut left: u32 = 0;
    let mut right: u32 = len - 1;
    let median = len / 2;
    let ax = axis as usize;
    while right > left {
        let co = nodes[right as usize].co[ax];
        let mut i: i64 = left as i64 - 1;
        let mut j: i64 = right as i64;
        loop {
            loop {
                i += 1;
                if !(nodes[i as usize].co[ax] < co) {
                    break;
                }
            }
            loop {
                j -= 1;
                if !(nodes[j as usize].co[ax] > co && j > left as i64) {
                    break;
                }
            }
            if i >= j {
                break;
            }
            swap_head(nodes, i as usize, j as usize);
        }
        swap_head(nodes, i as usize, right as usize);
        let iu = i as u32;
        if iu >= median {
            right = iu.wrapping_sub(1);
        }
        if iu <= median {
            left = iu + 1;
        }
        // `right` can wrap below zero in C (uint). `right > left` then stops the loop only when it
        // does not wrap; guard it like the unsigned compare does.
        if right == u32::MAX {
            break;
        }
    }
    nodes[median as usize].d = axis;
    let next = (axis + 1) % 3;
    let l = balance_rec(all, ofs, median, next, 0);
    let r = balance_rec(all, ofs + median + 1, len - (median + 1), next, 0);
    let m = &mut all[(ofs + median) as usize];
    m.left = l;
    m.right = r;
    ofs + median
}

/// `KDTreeNode_head` swap: left, right, co, index, d (the whole node in Rust).
fn swap_head(nodes: &mut [Node], a: usize, b: usize) {
    nodes.swap(a, b);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn find_and_range() {
        let mut t = KdTree::new(10);
        for i in 0..10 {
            t.insert(i, [i as f32, 0.0, 0.0]);
        }
        t.balance();
        let n = t.find([3.2, 0.0, 0.0]).unwrap();
        assert_eq!(n.index, 3);
        let r = t.range([5.0, 0.0, 0.0], 1.0);
        let mut idx: Vec<i32> = r.iter().map(|x| x.index).collect();
        idx.sort();
        assert_eq!(idx, vec![4, 5, 6]);
    }

    #[test]
    fn duplicates() {
        let mut t = KdTree::new(4);
        let pts = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 1e-5]];
        for (i, p) in pts.iter().enumerate() {
            t.insert(i as i32, *p);
        }
        t.balance();
        let mut d = vec![-1; 4];
        let n = t.calc_duplicates_bmesh(1e-4, &mut d, false);
        // Blender counts the search point of each cluster too.
        assert_eq!(n, 4);
        assert_eq!(d[1], 0);
        assert_eq!(d[0], 0);
        // Which of 2 and 3 is kept follows the centroid rule; the oracle test checks it.
        assert_eq!(d[2], d[3]);
    }
}
