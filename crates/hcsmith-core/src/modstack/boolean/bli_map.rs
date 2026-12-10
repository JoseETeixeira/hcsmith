//! `blender::Map<Key, Value>` with the default template arguments (`BLI_map.hh`, Blender v5.2.0):
//! open addressing, `PythonProbingStrategy<1, false>`, max load factor 1/2, an inline buffer of
//! 8 slots. The EXACT boolean iterates some maps (`itt_map`, `plane_cls`), so the slot order of
//! [`BliMap::iter`] must be the order of `Map::items()`. The table code is the same as
//! [`crate::delaunay::BliTable`], with lookup and overwrite added and any key and value type.

/// `DefaultHash<Key>` for the key types of the EXACT boolean.
pub trait BliKey: PartialEq {
    fn bli_hash(&self) -> u64;
}

impl BliKey for (i32, i32) {
    /// `DefaultHash<std::pair<int, int>>` = `get_default_hash(first, second)`
    /// = `uint64(first) ^ (uint64(second) * 19349669)`.
    fn bli_hash(&self) -> u64 {
        (self.0 as i64 as u64) ^ 19349669u64.wrapping_mul(self.1 as i64 as u64)
    }
}

impl BliKey for i32 {
    /// `TRIVIAL_DEFAULT_INT_HASH(int)`.
    fn bli_hash(&self) -> u64 {
        *self as i64 as u64
    }
}

/// `log2_floor` / `log2_ceil` / `power_of_2_max` of `BLI_utildefines.h` (`power_of_2_max(0)` = 1).
fn power_of_2_max(x: i64) -> i64 {
    fn log2_floor(x: i64) -> i64 {
        if x <= 1 { 0 } else { 1 + log2_floor(x >> 1) }
    }
    let is_pow2 = {
        let xi = x as i32;
        (xi & xi.wrapping_sub(1)) == 0
    };
    let log2_ceil = if is_pow2 {
        log2_floor(x)
    } else {
        log2_floor(x) + 1
    };
    1i64 << log2_ceil
}

/// `SlotArray::inline_buffer_capacity()`: `compute_total_slots(InlineBufferCapacity, 1/2)` with
/// `InlineBufferCapacity` = `default_inline_buffer_capacity(sizeof(Key) + sizeof(Value))` = 4 when
/// the size is below 100 bytes (8 slots), else 0 (1 slot).
const INLINE_TOTAL_SLOTS: i64 = 8;
const INLINE_TOTAL_SLOTS_LARGE: i64 = 1;

/// `blender::Map<K, V>` (no removal). `blender::Set<K>` is `BliMap<K, ()>` (same table code).
#[derive(Clone)]
pub struct BliMap<K: BliKey, V> {
    slots: Vec<Option<(K, V)>>,
    occupied_and_removed_slots: i64,
    usable_slots: i64,
    slot_mask: u64,
    min_total_slots: i64,
}

impl<K: BliKey, V> Default for BliMap<K, V> {
    fn default() -> Self {
        BliMap {
            slots: vec![None],
            occupied_and_removed_slots: 0,
            usable_slots: 0,
            slot_mask: 0,
            min_total_slots: INLINE_TOTAL_SLOTS,
        }
    }
}

impl<K: BliKey, V> BliMap<K, V> {
    /// A map whose C++ `Key` and `Value` have 100 bytes or more (no inline buffer), for example
    /// `Map<std::pair<int, int>, ITT_value>` and `Map<Plane, Vector<CoplanarCluster>>`.
    pub fn new_large() -> Self {
        BliMap {
            min_total_slots: INLINE_TOTAL_SLOTS_LARGE,
            ..Default::default()
        }
    }

    pub fn len(&self) -> usize {
        self.occupied_and_removed_slots as usize
    }

    pub fn is_empty(&self) -> bool {
        self.occupied_and_removed_slots == 0
    }

    /// `reserve(n)`.
    pub fn reserve(&mut self, n: i64) {
        if self.usable_slots < n {
            self.realloc_and_reinsert(n);
        }
    }

    fn realloc_and_reinsert(&mut self, min_usable_slots: i64) {
        let size = self.occupied_and_removed_slots;
        let min_usable_slots = min_usable_slots.max(size * 2);
        let total_slots = power_of_2_max(min_usable_slots * 2).max(self.min_total_slots);
        let usable_slots = total_slots / 2;
        let new_slot_mask = (total_slots - 1) as u64;
        let mut new_slots: Vec<Option<(K, V)>> = Vec::with_capacity(total_slots as usize);
        new_slots.resize_with(total_slots as usize, || None);
        for slot in std::mem::take(&mut self.slots).into_iter().flatten() {
            // add_after_grow
            let hash = slot.0.bli_hash();
            let mut h = hash;
            let mut perturb = hash;
            loop {
                let idx = (h & new_slot_mask) as usize;
                if new_slots[idx].is_none() {
                    new_slots[idx] = Some(slot);
                    break;
                }
                perturb >>= 5;
                h = h.wrapping_mul(5).wrapping_add(1).wrapping_add(perturb);
            }
        }
        self.slots = new_slots;
        self.usable_slots = usable_slots;
        self.slot_mask = new_slot_mask;
    }

    /// The slot of `key`, or the first free slot of its probe sequence.
    fn probe(&self, key: &K) -> (usize, bool) {
        let hash = key.bli_hash();
        let mut h = hash;
        let mut perturb = hash;
        loop {
            let idx = (h & self.slot_mask) as usize;
            match &self.slots[idx] {
                None => return (idx, false),
                Some((k, _)) if k == key => return (idx, true),
                _ => {}
            }
            perturb >>= 5;
            h = h.wrapping_mul(5).wrapping_add(1).wrapping_add(perturb);
        }
    }

    fn ensure_can_add(&mut self) {
        if self.occupied_and_removed_slots >= self.usable_slots {
            self.realloc_and_reinsert(self.occupied_and_removed_slots + 1);
        }
    }

    /// `add(key, value)`: true if the key is new. An existing key keeps its value.
    pub fn add(&mut self, key: K, value: V) -> bool {
        self.ensure_can_add();
        let (idx, found) = self.probe(&key);
        if found {
            return false;
        }
        self.slots[idx] = Some((key, value));
        self.occupied_and_removed_slots += 1;
        true
    }

    /// `add_new(key, value)` (the key must be new).
    pub fn add_new(&mut self, key: K, value: V) {
        self.add(key, value);
    }

    /// `add_overwrite(key, value)`.
    pub fn add_overwrite(&mut self, key: K, value: V) {
        self.ensure_can_add();
        let (idx, found) = self.probe(&key);
        if found {
            if let Some((_, v)) = &mut self.slots[idx] {
                *v = value;
            }
            return;
        }
        self.slots[idx] = Some((key, value));
        self.occupied_and_removed_slots += 1;
    }

    /// `contains(key)`.
    pub fn contains(&self, key: &K) -> bool {
        if self.slots.len() == 1 && self.slots[0].is_none() && self.usable_slots == 0 {
            return false;
        }
        self.probe(key).1
    }

    /// `lookup_ptr(key)`.
    pub fn get(&self, key: &K) -> Option<&V> {
        if !self.contains(key) {
            return None;
        }
        let (idx, _) = self.probe(key);
        self.slots[idx].as_ref().map(|(_, v)| v)
    }

    /// `lookup_ptr(key)`, mutable.
    pub fn get_mut(&mut self, key: &K) -> Option<&mut V> {
        if !self.contains(key) {
            return None;
        }
        let (idx, _) = self.probe(key);
        self.slots[idx].as_mut().map(|(_, v)| v)
    }

    /// Iterate in slot order (the order of `Map::items()`).
    pub fn iter(&self) -> impl Iterator<Item = (&K, &V)> + '_ {
        self.slots.iter().flatten().map(|(k, v)| (k, v))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slot_order_and_lookup() {
        let mut m: BliMap<(i32, i32), i32> = BliMap::default();
        m.reserve(3);
        for (i, k) in [(5, 9), (0, 1), (3, 2)].into_iter().enumerate() {
            m.add_new(k, i as i32);
        }
        assert_eq!(m.get(&(0, 1)), Some(&1));
        m.add_overwrite((0, 1), 7);
        assert_eq!(m.get(&(0, 1)), Some(&7));
        assert!(!m.contains(&(1, 0)));
        // 8 slots: hashes 5 ^ 9 * 19349669, 0 ^ 19349669, 3 ^ 2 * 19349669 (mod 8).
        let order: Vec<(i32, i32)> = m.iter().map(|(k, _)| *k).collect();
        let mut expect = vec![(5, 9), (0, 1), (3, 2)];
        expect.sort_by_key(|k| k.bli_hash() & 7);
        assert_eq!(order, expect);
        let e: BliMap<(i32, i32), i32> = BliMap::default();
        assert!(e.get(&(0, 0)).is_none());
    }
}
