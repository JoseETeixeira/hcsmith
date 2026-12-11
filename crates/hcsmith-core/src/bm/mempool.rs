//! Port of the slot order of Blender `BLI_mempool` (blenlib/intern/BLI_mempool.cc, v5.2.0), as BMesh
//! uses it for its 4 element pools (rule R-BMESH-POOL).
//!
//! - The pool is a list of chunks of `pchunk` slots. Slot `i` is in chunk `i / pchunk`. Iteration
//!   goes chunk by chunk, slot by slot, and skips free slots (`BLI_mempool_iterstep`).
//! - A freed slot goes on the top of a LIFO free list (`BLI_mempool_free`). An allocation takes the
//!   top of the free list (`BLI_mempool_alloc`). When the free list is empty, a new chunk is added at
//!   the end; its slots go on the free list in ascending order (`mempool_chunk_add`).
//! - When the last used slot is freed and the pool has more than one chunk, all chunks except the
//!   first are freed and the free list becomes the first chunk in ascending order.
//!
//! The data of a slot stays in `items` after a free (Blender keeps the memory too). The owner must
//! not read a free slot.
//!
//! Each slot has a stamp: an even value when the slot is free, an odd value when it is used. Each
//! alloc and each free adds 1. A handle that keeps the stamp of its element (`stamp`) can find out if
//! the slot holds another element now (the stamp of the slot is different). A slot does not get an
//! old stamp again: when the pool frees chunks, `floor` becomes at least the stamps of their slots
//! (each slot past the stamp list has the stamp `floor`), and a pool that replaces a pool continues
//! its stamps (`follow`; `BMesh::clear` and `BMesh::replace` use it).

/// Slots for each chunk of the 4 BMesh pools: (`verts`, `edges`, `loops`, `faces`).
///
/// `BLI_mempool_create` with `USE_CHUNK_POW2`: `pchunk = (power_of_2_max(pchunk * esize) -
/// CHUNK_OVERHEAD) / esize`, with the BMesh default chunk sizes 512, 1024, 2048, 512. The element
/// sizes on 64-bit Linux were measured with `blender -b` (tests/pool_probe.py of lane M2-A): with
/// tool flags (`bmesh.new()`, `use_operators=True`) 56, 80, 72, 56 bytes; without 48, 72, 72, 48.
pub const PCHUNK_TOOLFLAGS: [u32; 4] = [584, 1638, 3640, 584];
pub const PCHUNK_NO_TOOLFLAGS: [u32; 4] = [682, 1820, 3640, 682];

/// `true` for the stamp of a used slot (odd).
pub fn stamp_used(st: u32) -> bool {
    st & 1 == 1
}

/// The smallest even value `>= x`.
fn even_ceil(x: u32) -> u32 {
    x.wrapping_add(x & 1)
}

/// One BLI_mempool with items of type `T`.
#[derive(Clone, Debug)]
pub struct Pool<T> {
    /// Slot data, `nchunks * pchunk` items.
    pub items: Vec<T>,
    /// Slot stamps (see the module doc), `capacity()` items.
    stamp: Vec<u32>,
    /// The stamp of each slot past `stamp` (even).
    floor: u32,
    /// Free list; the top is the last item.
    free: Vec<u32>,
    pchunk: u32,
    nchunks: u32,
    totused: u32,
}

impl<T: Default + Clone> Pool<T> {
    /// `BLI_mempool_create(esize, elem_num, pchunk, BLI_MEMPOOL_ALLOW_ITER)` with
    /// `elem_num <= pchunk`: one chunk, all slots free in ascending order.
    pub fn new(pchunk: u32) -> Pool<T> {
        let mut p = Pool { items: Vec::new(), stamp: Vec::new(), floor: 0, free: Vec::new(), pchunk: pchunk.max(1), nchunks: 0, totused: 0 };
        p.add_chunk();
        p
    }

    fn add_chunk(&mut self) {
        let start = self.nchunks * self.pchunk;
        let end = start + self.pchunk;
        self.items.resize(end as usize, T::default());
        self.stamp.resize(end as usize, self.floor);
        // The new chunk's slots in ascending order; they go under the current free list (the free
        // list is empty when Blender adds a chunk).
        let mut add: Vec<u32> = (start..end).rev().collect();
        add.append(&mut self.free);
        self.free = add;
        self.nchunks += 1;
    }

    /// `BLI_mempool_alloc`: the top free slot (a new chunk when no slot is free).
    pub fn alloc(&mut self) -> u32 {
        if self.free.is_empty() {
            self.add_chunk();
        }
        let s = self.free.pop().unwrap();
        self.stamp[s as usize] = self.stamp[s as usize].wrapping_add(1);
        self.items[s as usize] = T::default();
        self.totused += 1;
        s
    }

    /// `BLI_mempool_free`: the slot goes on the top of the free list. A free slot is not changed
    /// (a second free must not make the slot used again or put it on the free list two times).
    pub fn free(&mut self, s: u32) {
        if !self.is_used(s) {
            debug_assert!(false, "mempool: double free of slot {s}");
            return;
        }
        self.stamp[s as usize] = self.stamp[s as usize].wrapping_add(1);
        self.free.push(s);
        self.totused -= 1;
        if self.totused == 0 && self.nchunks > 1 {
            self.nchunks = 1;
            self.items.truncate(self.pchunk as usize);
            self.cut_stamps(self.pchunk as usize);
            self.free = (0..self.pchunk).rev().collect();
        }
    }

    /// A floor for the slots from `n`: at least `floor` and the stamps of these slots (even).
    fn floor_after(&self, n: usize) -> u32 {
        self.stamp.get(n..).unwrap_or(&[]).iter().fold(self.floor, |f, &m| f.max(even_ceil(m)))
    }

    /// Keeps the first `n` stamps; `floor` becomes at least the stamps after them.
    fn cut_stamps(&mut self, n: usize) {
        self.floor = self.floor_after(n);
        self.stamp.truncate(n);
    }

    /// The stamps of a new pool that replaces `old`: each slot gets a stamp above the stamp that it
    /// had in `old` (odd for a used slot, even for a free slot).
    pub fn follow(&mut self, old: &Pool<T>) {
        for (s, x) in self.stamp.iter_mut().enumerate() {
            *x = even_ceil(old.stamp(s as u32)) + (*x & 1);
        }
        self.floor = old.floor_after(self.stamp.len());
    }

    /// Number of used slots (`bm->totvert`, ...).
    pub fn len(&self) -> usize {
        self.totused as usize
    }
    pub fn is_empty(&self) -> bool {
        self.totused == 0
    }
    /// Number of slots in all chunks.
    pub fn capacity(&self) -> usize {
        (self.nchunks * self.pchunk) as usize
    }
    pub fn pchunk(&self) -> u32 {
        self.pchunk
    }
    pub fn is_used(&self, s: u32) -> bool {
        stamp_used(self.stamp(s))
    }
    /// The stamp of slot `s` (`floor` for a slot past the chunks): odd while the slot is used.
    pub fn stamp(&self, s: u32) -> u32 {
        self.stamp.get(s as usize).copied().unwrap_or(self.floor)
    }
    /// The used slots in iteration order (a snapshot).
    pub fn slots(&self) -> Vec<u32> {
        (0..self.capacity() as u32).filter(|&s| self.is_used(s)).collect()
    }
    /// The free list, top first (for tests and the API doc).
    pub fn free_list(&self) -> Vec<u32> {
        self.free.iter().rev().copied().collect()
    }
    /// A Blender mempool iterator at the first slot.
    pub fn iter_start(&self) -> MpIter {
        MpIter { cur: 0, done: false }
    }
}

impl<T> std::ops::Index<u32> for Pool<T> {
    type Output = T;
    fn index(&self, s: u32) -> &T {
        &self.items[s as usize]
    }
}
impl<T> std::ops::IndexMut<u32> for Pool<T> {
    fn index_mut(&mut self, s: u32) -> &mut T {
        &mut self.items[s as usize]
    }
}

/// `BLI_mempool_iter`: reads the pool at each step, so elements that an op adds after the
/// iterator position are visited (like `BM_ITER_MESH` in Blender).
#[derive(Clone, Copy, Debug)]
pub struct MpIter {
    cur: usize,
    done: bool,
}

impl MpIter {
    /// `BLI_mempool_iterstep`.
    pub fn step<T: Default + Clone>(&mut self, p: &Pool<T>) -> Option<u32> {
        if self.done {
            return None;
        }
        let pchunk = p.pchunk as usize;
        loop {
            if self.cur >= p.capacity() {
                self.done = true;
                return None;
            }
            let ret = self.cur;
            self.cur += 1;
            if self.cur % pchunk == 0 && self.cur >= p.capacity() {
                // End of the last chunk: `curchunk` becomes null.
                self.done = true;
                return if p.is_used(ret as u32) { Some(ret as u32) } else { None };
            }
            if p.is_used(ret as u32) {
                return Some(ret as u32);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lifo_and_chunks() {
        let mut p: Pool<u8> = Pool::new(4);
        let a: Vec<u32> = (0..6).map(|_| p.alloc()).collect();
        assert_eq!(a, vec![0, 1, 2, 3, 4, 5]);
        p.free(1);
        p.free(3);
        assert_eq!(p.alloc(), 3);
        assert_eq!(p.alloc(), 1);
        assert_eq!(p.alloc(), 6);
        assert_eq!(p.slots(), vec![0, 1, 2, 3, 4, 5, 6]);
        for s in p.slots() {
            p.free(s);
        }
        // All free with 2 chunks: reset to chunk 0 in ascending order.
        assert_eq!(p.capacity(), 4);
        assert_eq!(p.alloc(), 0);
        p.free(0);
        // One chunk: plain LIFO.
        let b: Vec<u32> = (0..2).map(|_| p.alloc()).collect();
        assert_eq!(b, vec![0, 1]);
    }

    #[test]
    fn stamps_change_on_reuse() {
        let mut p: Pool<u8> = Pool::new(4);
        assert_eq!(p.stamp(0), 0);
        let a: Vec<u32> = (0..6).map(|_| p.alloc()).collect();
        let s5 = p.stamp(5);
        assert_eq!(s5 & 1, 1);
        p.free(5);
        assert!(!p.is_used(5));
        assert_eq!(p.alloc(), 5);
        assert_ne!(p.stamp(5), s5);
        // All free: the pool frees chunk 1 and its stamps, but slot 5 does not get an old stamp again.
        let s5 = p.stamp(5);
        for s in a {
            p.free(s);
        }
        assert_eq!(p.capacity(), 4);
        assert!(p.stamp(5) > s5 && p.stamp(9) == p.stamp(5) && !p.is_used(5));
        let b: Vec<u32> = (0..6).map(|_| p.alloc()).collect();
        assert_eq!(b, vec![0, 1, 2, 3, 4, 5]);
        assert!(p.stamp(5) > s5 && p.is_used(5));
        // A new empty pool in place of `p` (as `BMesh::clear`): the next alloc of a slot gives a new stamp.
        let (s0, s5) = (p.stamp(0), p.stamp(5));
        let old = std::mem::replace(&mut p, Pool::new(4));
        p.follow(&old);
        assert!(p.capacity() == 4 && !p.is_used(0) && p.stamp(0) == s0 + 1 && p.stamp(5) > s5);
        assert_eq!(p.alloc(), 0);
        assert_eq!(p.stamp(0), s0 + 2);
        // A new pool that replaces `p`: used slots get a new odd stamp, free slots an even stamp.
        let mut n: Pool<u8> = Pool::new(4);
        let ns: Vec<u32> = (0..2).map(|_| n.alloc()).collect();
        assert_eq!(ns, vec![0, 1]);
        n.follow(&p);
        assert_eq!(n.stamp(0), s0 + 4);
        assert!(n.is_used(1) && n.stamp(1) > p.stamp(1));
        assert!(!n.is_used(2) && n.stamp(2) == p.stamp(2));
        assert!(!n.is_used(5) && n.stamp(5) >= p.stamp(5));
    }

    /// A second free of a slot changes nothing (release builds; a debug build panics).
    #[cfg(not(debug_assertions))]
    #[test]
    fn double_free_changes_nothing() {
        let mut p: Pool<u8> = Pool::new(4);
        let a = p.alloc();
        p.alloc();
        p.free(a);
        let st = p.stamp(a);
        p.free(a);
        assert!(!p.is_used(a) && p.stamp(a) == st && p.len() == 1);
        assert_eq!(p.alloc(), a);
        assert_eq!(p.alloc(), 2);
    }

    /// A second free of a slot panics in a debug build.
    #[cfg(debug_assertions)]
    #[test]
    #[should_panic(expected = "double free")]
    fn double_free_panics_in_debug() {
        let mut p: Pool<u8> = Pool::new(4);
        let a = p.alloc();
        p.free(a);
        p.free(a);
    }
}
