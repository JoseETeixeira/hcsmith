//! Port of `BLI_heap` (Blender 5.2 `blenlib/intern/BLI_heap.cc`): a binary min-heap with node
//! handles. The pop order of equal values depends on the exact sift code, so this is a line by
//! line port (`heap_up` stops only on a strict `<`, so an equal value moves up).

/// A node handle (`HeapNode *`).
pub type HeapNode = usize;

struct Node<T> {
    value: f32,
    index: usize,
    ptr: T,
}

pub struct Heap<T: Copy> {
    tree: Vec<HeapNode>,
    nodes: Vec<Node<T>>,
    free: Vec<HeapNode>,
}

impl<T: Copy> Default for Heap<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: Copy> Heap<T> {
    pub fn new() -> Self {
        Heap { tree: Vec::new(), nodes: Vec::new(), free: Vec::new() }
    }
    fn swap(&mut self, i: usize, j: usize) {
        let (pi, pj) = (self.tree[i], self.tree[j]);
        self.nodes[pi].index = j;
        self.tree[j] = pi;
        self.nodes[pj].index = i;
        self.tree[i] = pj;
    }
    fn less(&self, a: usize, b: usize) -> bool {
        self.nodes[self.tree[a]].value < self.nodes[self.tree[b]].value
    }
    fn down(&mut self, mut i: usize) {
        let size = self.tree.len();
        loop {
            let l = (i << 1) + 1;
            let r = (i << 1) + 2;
            let mut smallest = i;
            if l < size && self.less(l, smallest) {
                smallest = l;
            }
            if r < size && self.less(r, smallest) {
                smallest = r;
            }
            if smallest == i {
                break;
            }
            self.swap(i, smallest);
            i = smallest;
        }
    }
    fn up(&mut self, mut i: usize) {
        while i > 0 {
            let p = (i - 1) >> 1;
            if self.less(p, i) {
                break;
            }
            self.swap(p, i);
            i = p;
        }
    }
    /// `BLI_heap_insert`.
    pub fn insert(&mut self, value: f32, ptr: T) -> HeapNode {
        let index = self.tree.len();
        let node = Node { value, index, ptr };
        let n = if let Some(n) = self.free.pop() {
            self.nodes[n] = node;
            n
        } else {
            self.nodes.push(node);
            self.nodes.len() - 1
        };
        self.tree.push(n);
        self.up(index);
        n
    }
    pub fn is_empty(&self) -> bool {
        self.tree.is_empty()
    }
    pub fn len(&self) -> usize {
        self.tree.len()
    }
    /// `BLI_heap_top`.
    pub fn top(&self) -> HeapNode {
        self.tree[0]
    }
    pub fn top_value(&self) -> f32 {
        self.nodes[self.tree[0]].value
    }
    /// `BLI_heap_pop_min`.
    pub fn pop_min(&mut self) -> T {
        let n = self.tree[0];
        let ptr = self.nodes[n].ptr;
        self.free.push(n);
        let last = self.tree.len() - 1;
        if last > 0 {
            self.swap(0, last);
            self.tree.pop();
            self.down(0);
        } else {
            self.tree.pop();
        }
        ptr
    }
    /// `BLI_heap_remove`.
    pub fn remove(&mut self, node: HeapNode) {
        let mut i = self.nodes[node].index;
        while i > 0 {
            let p = (i - 1) >> 1;
            self.swap(p, i);
            i = p;
        }
        self.pop_min();
    }
    /// `BLI_heap_node_value_update`.
    pub fn value_update(&mut self, node: HeapNode, value: f32) {
        if value < self.nodes[node].value {
            self.nodes[node].value = value;
            self.up(self.nodes[node].index);
        } else if value > self.nodes[node].value {
            self.nodes[node].value = value;
            self.down(self.nodes[node].index);
        }
    }
    pub fn node_value(&self, node: HeapNode) -> f32 {
        self.nodes[node].value
    }
    pub fn node_ptr(&self, node: HeapNode) -> T {
        self.nodes[node].ptr
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn heap_orders_values() {
        let mut h = Heap::new();
        for (i, v) in [3.0f32, 1.0, 2.0, 1.0, 5.0, 0.5].iter().enumerate() {
            h.insert(*v, i);
        }
        let mut out = Vec::new();
        while !h.is_empty() {
            out.push(h.pop_min());
        }
        assert_eq!(out.len(), 6);
        assert_eq!(out[0], 5);
    }
}
