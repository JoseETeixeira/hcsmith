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

/// Slots for each chunk of the 4 BMesh pools: (`verts`, `edges`, `loops`, `faces`).
///
/// `BLI_mempool_create` with `USE_CHUNK_POW2`: `pchunk = (power_of_2_max(pchunk * esize) -
/// CHUNK_OVERHEAD) / esize`, with the BMesh default chunk sizes 512, 1024, 2048, 512. The element
/// sizes on 64-bit Linux were measured with `blender -b` (tests/pool_probe.py of lane M2-A): with
/// tool flags (`bmesh.new()`, `use_operators=True`) 56, 80, 72, 56 bytes; without 48, 72, 72, 48.
pub const PCHUNK_TOOLFLAGS: [u32; 4] = [584, 1638, 3640, 584];
pub const PCHUNK_NO_TOOLFLAGS: [u32; 4] = [682, 1820, 3640, 682];

/// One BLI_mempool with items of type `T`.
#[derive(Clone, Debug)]
pub struct Pool<T> {
    /// Slot data, `nchunks * pchunk` items.
    pub items: Vec<T>,
    used: Vec<bool>,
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
        let mut p = Pool { items: Vec::new(), used: Vec::new(), free: Vec::new(), pchunk: pchunk.max(1), nchunks: 0, totused: 0 };
        p.add_chunk();
        p
    }

    fn add_chunk(&mut self) {
        let start = self.nchunks * self.pchunk;
        let end = start + self.pchunk;
        self.items.resize(end as usize, T::default());
        self.used.resize(end as usize, false);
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
        self.used[s as usize] = true;
        self.items[s as usize] = T::default();
        self.totused += 1;
        s
    }

    /// `BLI_mempool_free`: the slot goes on the top of the free list.
    pub fn free(&mut self, s: u32) {
        debug_assert!(self.used[s as usize], "mempool: double free of slot {s}");
        self.used[s as usize] = false;
        self.free.push(s);
        self.totused -= 1;
        if self.totused == 0 && self.nchunks > 1 {
            self.nchunks = 1;
            self.items.truncate(self.pchunk as usize);
            self.used.truncate(self.pchunk as usize);
            self.free = (0..self.pchunk).rev().collect();
        }
    }

    /// `BLI_mempool_clear`: one chunk, all slots free in ascending order.
    pub fn clear(&mut self) {
        let pchunk = self.pchunk;
        *self = Pool::new(pchunk);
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
        self.used.get(s as usize).copied().unwrap_or(false)
    }
    /// The used slots in iteration order (a snapshot).
    pub fn slots(&self) -> Vec<u32> {
        (0..self.capacity() as u32).filter(|&s| self.used[s as usize]).collect()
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
                return if p.used[ret] { Some(ret as u32) } else { None };
            }
            if p.used[ret] {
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
}
