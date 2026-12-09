//! Port of Blender `BLI_delaunay_2d` (`blenlib/intern/delaunay_2d.cc`, Blender v5.2.0) for the
//! `double` arithmetic type, and of the Python entry `mathutils.geometry.delaunay_2d_cdt`
//! (`python/mathutils/mathutils_geometry.cc`).
//!
//! # Entry points
//!
//! - [`delaunay_2d_cdt`]: the same inputs and outputs as the Python call
//!   `mathutils.geometry.delaunay_2d_cdt(vert_coords, edges, faces, output_type, epsilon, need_ids=True)`.
//!   The Python binding parses the coordinates and `epsilon` as `float` (f32), so this function
//!   takes f32 values. It widens them to f64, runs the CDT in f64 and rounds the output
//!   coordinates back to f32 (`float2(res.vert[i])`), as Blender does.
//!   The binding must give the coordinates as `[x, y]` pairs (mathutils rejects other sizes), the
//!   edges as `(i32, i32)` pairs and each face as a `Vec<i32>`. The orig lists are `u32` values
//!   (Python ints). If `need_ids` is false, all three orig lists are empty (Python `[]`).
//! - [`delaunay_2d_calc`]: `meshintersect::delaunay_2d_calc(const CDT_input<double> &, CDT_output_type)`.
//!
//! # Output types
//!
//! `output_type` is an `i32` and is not range-checked, as in Blender (the Python wrapper casts the
//! int to `CDT_output_type`). The Blender 5.2 enum values are:
//! 0 `CDT_FULL`, 1 `CDT_INSIDE`, 2 `CDT_INSIDE_WITH_HOLES`, 3 `CDT_INSIDE_WITH_HOLES_NONZERO`,
//! 4 `CDT_CONSTRAINTS`, 5 `CDT_CONSTRAINTS_VALID_BMESH`, 6 `CDT_CONSTRAINTS_VALID_BMESH_WITH_HOLES`,
//! 7 `CDT_CONSTRAINTS_VALID_BMESH_WITH_HOLES_NONZERO`.
//! Note: the Python doc string of Blender 5.2 still gives the old numbers (2 = constraints);
//! the code uses the enum above.
//!
//! # Parity details that this port keeps
//!
//! - `orient2d` and `incircle` are the Shewchuk adaptive predicates (see [`crate::predicates`]).
//! - The `input_ids` sets are `blender::Set<uint32_t>` (open addressing, Python probing, load
//!   factor 1/2, inline buffer of 8 slots). The orig lists come out in slot order, so the port has
//!   the same hash table ([`BliTable`]).
//! - The region-pair maps of the hole detectors are `blender::Map<int2, ...>`; their slot order sets
//!   the traversal order of the flood fill, so they use the same table.
//! - `std::ranges::sort` of the dissolvable edges (in `remove_non_constraint_edges_leave_valid_bmesh`)
//!   is not stable: edges of equal length keep the order of the libstdc++ introsort. [`std_sort`] is
//!   a port of the libstdc++ `std::sort` (introsort, threshold 16, median of three, heap sort
//!   fallback, final insertion sort).
//! - The recursion of `re_delaunay_triangulate` is an explicit stack with the same visit order.
//!
//! Blender asserts (`BLI_assert`) are not checked. Where Blender would dereference a null pointer
//! (input that Blender does not support), this port panics.

use crate::predicates::{incircle, orient2d};
use std::collections::HashMap;

const NIL: usize = usize::MAX;

/// `CDT_output_type` values (Blender 5.2).
pub const CDT_FULL: i32 = 0;
pub const CDT_INSIDE: i32 = 1;
pub const CDT_INSIDE_WITH_HOLES: i32 = 2;
pub const CDT_INSIDE_WITH_HOLES_NONZERO: i32 = 3;
pub const CDT_CONSTRAINTS: i32 = 4;
pub const CDT_CONSTRAINTS_VALID_BMESH: i32 = 5;
pub const CDT_CONSTRAINTS_VALID_BMESH_WITH_HOLES: i32 = 6;
pub const CDT_CONSTRAINTS_VALID_BMESH_WITH_HOLES_NONZERO: i32 = 7;

/// `USE_FACE_ORDERED_EDGE_DEDUPE` of `delaunay_2d.cc`.
const USE_FACE_ORDERED_EDGE_DEDUPE: bool = true;

/* -------------------------------------------------------------------- */
/* Blender hash table (BLI_set.hh / BLI_map.hh with default arguments).  */
/* -------------------------------------------------------------------- */

/// `DefaultHash` of the key types that `delaunay_2d.cc` iterates.
pub trait BliHash: Copy + PartialEq {
    fn bli_hash(&self) -> u64;
}

impl BliHash for u32 {
    /// `TRIVIAL_DEFAULT_INT_HASH(uint32_t)`.
    fn bli_hash(&self) -> u64 {
        *self as u64
    }
}

impl BliHash for [i32; 2] {
    /// `VecBase<int, 2>::hash()` = `get_default_hash(x, y)` = `uint64(x) ^ 19349669 * uint64(y)`.
    fn bli_hash(&self) -> u64 {
        (self[0] as i64 as u64) ^ 19349669u64.wrapping_mul(self[1] as i64 as u64)
    }
}

/// `log2_floor` / `log2_ceil` / `power_of_2_max` of `BLI_utildefines.h`.
fn power_of_2_max(x: i64) -> i64 {
    let is_pow2 = {
        let xi = x as i32;
        (xi & xi.wrapping_sub(1)) == 0
    };
    let log2_floor = 63 - (x as u64).leading_zeros() as i64;
    let log2_ceil = if is_pow2 { log2_floor } else { log2_floor + 1 };
    1i64 << log2_ceil
}

/// The slot table of `blender::Set<Key>` and `blender::Map<Key, Value>` with the default template
/// arguments: `PythonProbingStrategy<1, false>`, max load factor 1/2, inline buffer of
/// `default_inline_buffer_capacity` = 4 elements (8 slots). Only the operations that
/// `delaunay_2d.cc` uses are here (no removal).
#[derive(Clone)]
pub struct BliTable<K: BliHash, V: Copy> {
    slots: Vec<Option<(K, V)>>,
    occupied_and_removed_slots: i64,
    usable_slots: i64,
    slot_mask: u64,
}

/// `SlotArray::inline_buffer_capacity()` = `LoadFactor::compute_total_slots(4, 1, 2)` = 8.
const INLINE_TOTAL_SLOTS: i64 = 8;

impl<K: BliHash, V: Copy> Default for BliTable<K, V> {
    fn default() -> Self {
        BliTable {
            slots: vec![None],
            occupied_and_removed_slots: 0,
            usable_slots: 0,
            slot_mask: 0,
        }
    }
}

impl<K: BliHash, V: Copy> BliTable<K, V> {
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
        // compute_total_and_usable_slots(inline capacity, min_usable, ...) with LoadFactor(1, 2).
        let total_slots = power_of_2_max(min_usable_slots * 2).max(INLINE_TOTAL_SLOTS);
        let usable_slots = total_slots / 2;
        let new_slot_mask = (total_slots - 1) as u64;
        if size == 0 {
            self.slots = vec![None; total_slots as usize];
            self.occupied_and_removed_slots = 0;
            self.usable_slots = usable_slots;
            self.slot_mask = new_slot_mask;
            return;
        }
        let mut new_slots: Vec<Option<(K, V)>> = vec![None; total_slots as usize];
        for slot in self.slots.iter().flatten() {
            // add_after_grow
            let hash = slot.0.bli_hash();
            let mut h = hash;
            let mut perturb = hash;
            loop {
                let idx = (h & new_slot_mask) as usize;
                if new_slots[idx].is_none() {
                    new_slots[idx] = Some(*slot);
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

    /// `add(key, value)`: true if the key is new. An existing key keeps its value.
    pub fn add(&mut self, key: K, value: V) -> bool {
        if self.occupied_and_removed_slots >= self.usable_slots {
            self.realloc_and_reinsert(self.occupied_and_removed_slots + 1);
        }
        let hash = key.bli_hash();
        let mut h = hash;
        let mut perturb = hash;
        loop {
            let idx = (h & self.slot_mask) as usize;
            match &self.slots[idx] {
                None => {
                    self.slots[idx] = Some((key, value));
                    self.occupied_and_removed_slots += 1;
                    return true;
                }
                Some((k, _)) if *k == key => return false,
                _ => {}
            }
            perturb >>= 5;
            h = h.wrapping_mul(5).wrapping_add(1).wrapping_add(perturb);
        }
    }

    /// Iterate in slot order (the order of `Set::Iterator` and `Map::items()`).
    pub fn iter(&self) -> impl Iterator<Item = (K, V)> + '_ {
        self.slots.iter().flatten().copied()
    }

    /// Remove all elements and release the table (`Set::clear`).
    pub fn clear(&mut self) {
        *self = Self::default();
    }
}

/// `blender::Set<uint32_t>`.
pub type BliSet = BliTable<u32, ()>;

impl BliSet {
    fn insert(&mut self, v: u32) -> bool {
        self.add(v, ())
    }
    fn keys(&self) -> impl Iterator<Item = u32> + '_ {
        self.iter().map(|(k, _)| k)
    }
}

/* -------------------------------------------------------------------- */
/* libstdc++ std::sort (introsort), for the same order of equal keys.     */
/* -------------------------------------------------------------------- */

/// Port of libstdc++ `std::sort(first, last, comp)` (`bits/stl_algo.h`, `bits/stl_heap.h`).
/// `less(a, b)` is the comparison. For equal keys the result order is the same as libstdc++.
pub fn std_sort<T: Clone>(v: &mut [T], less: &impl Fn(&T, &T) -> bool) {
    let n = v.len();
    if n == 0 {
        return;
    }
    let lg = 63 - (n as u64).leading_zeros() as usize;
    introsort_loop(v, 0, n, lg * 2, less);
    final_insertion_sort(v, 0, n, less);
}

const S_THRESHOLD: usize = 16;

fn introsort_loop<T: Clone>(
    v: &mut [T],
    first: usize,
    mut last: usize,
    mut depth_limit: usize,
    less: &impl Fn(&T, &T) -> bool,
) {
    while last - first > S_THRESHOLD {
        if depth_limit == 0 {
            // __partial_sort(first, last, last) = __heap_select (make_heap) + __sort_heap.
            make_heap(v, first, last, less);
            sort_heap(v, first, last, less);
            return;
        }
        depth_limit -= 1;
        let cut = unguarded_partition_pivot(v, first, last, less);
        introsort_loop(v, cut, last, depth_limit, less);
        last = cut;
    }
}

fn move_median_to_first<T: Clone>(
    v: &mut [T],
    result: usize,
    a: usize,
    b: usize,
    c: usize,
    less: &impl Fn(&T, &T) -> bool,
) {
    if less(&v[a], &v[b]) {
        if less(&v[b], &v[c]) {
            v.swap(result, b);
        } else if less(&v[a], &v[c]) {
            v.swap(result, c);
        } else {
            v.swap(result, a);
        }
    } else if less(&v[a], &v[c]) {
        v.swap(result, a);
    } else if less(&v[b], &v[c]) {
        v.swap(result, c);
    } else {
        v.swap(result, b);
    }
}

fn unguarded_partition<T: Clone>(
    v: &mut [T],
    mut first: usize,
    mut last: usize,
    pivot: usize,
    less: &impl Fn(&T, &T) -> bool,
) -> usize {
    loop {
        while less(&v[first], &v[pivot]) {
            first += 1;
        }
        last -= 1;
        while less(&v[pivot], &v[last]) {
            last -= 1;
        }
        if first >= last {
            return first;
        }
        v.swap(first, last);
        first += 1;
    }
}

fn unguarded_partition_pivot<T: Clone>(
    v: &mut [T],
    first: usize,
    last: usize,
    less: &impl Fn(&T, &T) -> bool,
) -> usize {
    let mid = first + (last - first) / 2;
    move_median_to_first(v, first, first + 1, mid, last - 1, less);
    unguarded_partition(v, first + 1, last, first, less)
}

fn unguarded_linear_insert<T: Clone>(v: &mut [T], mut last: usize, less: &impl Fn(&T, &T) -> bool) {
    let val = v[last].clone();
    let mut next = last - 1;
    while less(&val, &v[next]) {
        v[last] = v[next].clone();
        last = next;
        next -= 1;
    }
    v[last] = val;
}

fn insertion_sort<T: Clone>(
    v: &mut [T],
    first: usize,
    last: usize,
    less: &impl Fn(&T, &T) -> bool,
) {
    if first == last {
        return;
    }
    for i in first + 1..last {
        if less(&v[i], &v[first]) {
            let val = v[i].clone();
            // move_backward(first, i, i + 1)
            let mut k = i;
            while k > first {
                v[k] = v[k - 1].clone();
                k -= 1;
            }
            v[first] = val;
        } else {
            unguarded_linear_insert(v, i, less);
        }
    }
}

fn final_insertion_sort<T: Clone>(
    v: &mut [T],
    first: usize,
    last: usize,
    less: &impl Fn(&T, &T) -> bool,
) {
    if last - first > S_THRESHOLD {
        insertion_sort(v, first, first + S_THRESHOLD, less);
        for i in first + S_THRESHOLD..last {
            unguarded_linear_insert(v, i, less);
        }
    } else {
        insertion_sort(v, first, last, less);
    }
}

fn push_heap<T: Clone>(
    v: &mut [T],
    first: usize,
    mut hole: usize,
    top: usize,
    value: T,
    less: &impl Fn(&T, &T) -> bool,
) {
    // `(hole - 1) / 2` with signed ptrdiff_t: hole is > top >= 0 inside the loop.
    let mut parent = if hole == 0 { 0 } else { (hole - 1) / 2 };
    while hole > top && less(&v[first + parent], &value) {
        v[first + hole] = v[first + parent].clone();
        hole = parent;
        parent = if hole == 0 { 0 } else { (hole - 1) / 2 };
    }
    v[first + hole] = value;
}

fn adjust_heap<T: Clone>(
    v: &mut [T],
    first: usize,
    mut hole: usize,
    len: usize,
    value: T,
    less: &impl Fn(&T, &T) -> bool,
) {
    let top = hole;
    let mut second = hole;
    // len >= 1 here; `(len - 1) / 2` as in libstdc++.
    while second < (len - 1) / 2 {
        second = 2 * (second + 1);
        if less(&v[first + second], &v[first + second - 1]) {
            second -= 1;
        }
        v[first + hole] = v[first + second].clone();
        hole = second;
    }
    if (len & 1) == 0 && len >= 2 && second == (len - 2) / 2 {
        second = 2 * (second + 1);
        v[first + hole] = v[first + second - 1].clone();
        hole = second - 1;
    }
    push_heap(v, first, hole, top, value, less);
}

fn make_heap<T: Clone>(v: &mut [T], first: usize, last: usize, less: &impl Fn(&T, &T) -> bool) {
    let len = last - first;
    if len < 2 {
        return;
    }
    let mut parent = (len - 2) / 2;
    loop {
        let value = v[first + parent].clone();
        adjust_heap(v, first, parent, len, value, less);
        if parent == 0 {
            return;
        }
        parent -= 1;
    }
}

fn sort_heap<T: Clone>(v: &mut [T], first: usize, mut last: usize, less: &impl Fn(&T, &T) -> bool) {
    while last - first > 1 {
        last -= 1;
        // __pop_heap(first, last, last)
        let value = v[last].clone();
        v[last] = v[first].clone();
        adjust_heap(v, first, 0, last - first, value, less);
    }
}

/* -------------------------------------------------------------------- */
/* Arrangement.                                                          */
/* -------------------------------------------------------------------- */

struct CdtVert {
    /// `co.exact` (= `co.approx` for double).
    co: [f64; 2],
    symedge: usize,
    input_ids: BliSet,
    index: i32,
    merge_to_index: i32,
    visit_index: i32,
}

struct CdtEdge {
    input_ids: BliSet,
}

#[derive(Clone, Copy)]
struct SymEdge {
    next: usize,
    rot: usize,
    vert: usize,
    edge: usize,
    face: usize,
}

struct CdtFace {
    symedge: usize,
    input_ids: BliSet,
    visit_index: i32,
    deleted: bool,
    hole: bool,
}

/// `CDTArrangement<double>`. Edge `e` owns the symedges `2 * e` and `2 * e + 1`.
struct CdtArrangement {
    verts: Vec<CdtVert>,
    edges: Vec<CdtEdge>,
    se: Vec<SymEdge>,
    faces: Vec<CdtFace>,
    outer_face: usize,
}

struct CdtState {
    cdt: CdtArrangement,
    input_vert_num: i32,
    visit_count: i32,
    face_edge_offset: u32,
    epsilon: f64,
    need_ids: bool,
    edge_winding_map: Option<HashMap<usize, i32>>,
    polygon_boundary_count_map: Option<HashMap<usize, i32>>,
}

#[derive(Clone, Copy)]
struct CrossData {
    lambda: f64,
    vert: usize,
    in_: usize,
    out: usize,
}

impl Default for CrossData {
    fn default() -> Self {
        CrossData {
            lambda: 0.0,
            vert: NIL,
            in_: NIL,
            out: NIL,
        }
    }
}

fn dist_sq(a: [f64; 2], b: [f64; 2]) -> f64 {
    let d = [a[0] - b[0], a[1] - b[1]];
    // math::dot: result = a[0] * b[0]; result += a[1] * b[1].
    let mut r = d[0] * d[0];
    r += d[1] * d[1];
    r
}

/// `math::interpolate(a, b, t)` = `a * (1 - t) + b * t`.
fn interpolate(a: [f64; 2], b: [f64; 2], t: f64) -> [f64; 2] {
    [a[0] * (1.0 - t) + b[0] * t, a[1] * (1.0 - t) + b[1] * t]
}

#[derive(PartialEq, Eq, Clone, Copy)]
enum IsectKind {
    Colinear,
    None,
    Exact,
    Cross,
}

/// `isect_seg_seg(const double2 &v1, ...)` of `math_vec.cc`.
fn isect_seg_seg(v1: [f64; 2], v2: [f64; 2], v3: [f64; 2], v4: [f64; 2]) -> (IsectKind, f64) {
    let div = (v2[0] - v1[0]) * (v4[1] - v3[1]) - (v2[1] - v1[1]) * (v4[0] - v3[0]);
    if div == 0.0 {
        return (IsectKind::Colinear, 0.0);
    }
    let lambda = ((v1[1] - v3[1]) * (v4[0] - v3[0]) - (v1[0] - v3[0]) * (v4[1] - v3[1])) / div;
    let mu = ((v1[1] - v3[1]) * (v2[0] - v1[0]) - (v1[0] - v3[0]) * (v2[1] - v1[1])) / div;
    let kind = if (0.0..=1.0).contains(&lambda) && (0.0..=1.0).contains(&mu) {
        if lambda == 0.0 || lambda == 1.0 || mu == 0.0 || mu == 1.0 {
            IsectKind::Exact
        } else {
            IsectKind::Cross
        }
    } else {
        IsectKind::None
    };
    (kind, lambda)
}

/// `in_line<double>`.
fn in_line(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> bool {
    let ab = [b[0] - a[0], b[1] - a[1]];
    let ac = [c[0] - a[0], c[1] - a[1]];
    let mut d = ab[0] * ac[0];
    d += ab[1] * ac[1];
    if d < 0.0 {
        return false;
    }
    let bc = [c[0] - b[0], c[1] - b[1]];
    let mut d2 = bc[0] * ac[0];
    d2 += bc[1] * ac[1];
    d2 >= 0.0
}

impl CdtArrangement {
    #[inline]
    fn next(&self, s: usize) -> usize {
        self.se[s].next
    }
    #[inline]
    fn rot(&self, s: usize) -> usize {
        self.se[s].rot
    }
    #[inline]
    fn vert(&self, s: usize) -> usize {
        self.se[s].vert
    }
    #[inline]
    fn face(&self, s: usize) -> usize {
        self.se[s].face
    }
    #[inline]
    fn edge(&self, s: usize) -> usize {
        self.se[s].edge
    }
    /// `sym(se)` = `se->next->rot`.
    #[inline]
    fn sym(&self, s: usize) -> usize {
        self.se[self.se[s].next].rot
    }
    /// `prev(se)` = `se->rot->next->rot`.
    #[inline]
    fn prev(&self, s: usize) -> usize {
        self.se[self.se[self.se[s].rot].next].rot
    }
    #[inline]
    fn co(&self, v: usize) -> [f64; 2] {
        self.verts[v].co
    }
    #[inline]
    fn is_constrained_edge(&self, e: usize) -> bool {
        !self.edges[e].input_ids.is_empty()
    }
    #[inline]
    fn is_deleted_edge(&self, e: usize) -> bool {
        self.se[2 * e].next == NIL
    }

    fn add_vert(&mut self, pt: [f64; 2]) -> usize {
        let index = self.verts.len();
        self.verts.push(CdtVert {
            co: pt,
            symedge: NIL,
            input_ids: BliSet::default(),
            index: index as i32,
            merge_to_index: -1,
            visit_index: 0,
        });
        index
    }

    fn add_edge(&mut self, v1: usize, v2: usize, fleft: usize, fright: usize) -> usize {
        let e = self.edges.len();
        self.edges.push(CdtEdge {
            input_ids: BliSet::default(),
        });
        let se = 2 * e;
        let sesym = 2 * e + 1;
        self.se.push(SymEdge {
            next: NIL,
            rot: NIL,
            vert: v1,
            edge: e,
            face: fleft,
        });
        self.se.push(SymEdge {
            next: NIL,
            rot: NIL,
            vert: v2,
            edge: e,
            face: fright,
        });
        if self.verts[v1].symedge == NIL {
            self.verts[v1].symedge = se;
        }
        if self.verts[v2].symedge == NIL {
            self.verts[v2].symedge = sesym;
        }
        e
    }

    fn add_face(&mut self) -> usize {
        self.faces.push(CdtFace {
            symedge: NIL,
            input_ids: BliSet::default(),
            visit_index: 0,
            deleted: false,
            hole: false,
        });
        self.faces.len() - 1
    }

    fn add_diagonal(&mut self, s1: usize, s2: usize) -> usize {
        let fold = self.face(s1);
        let fnew = self.add_face();
        let s1prev = self.prev(s1);
        let s1prevsym = self.sym(s1prev);
        let s2prev = self.prev(s2);
        let s2prevsym = self.sym(s2prev);
        let ediag = self.add_edge(self.vert(s1), self.vert(s2), fnew, fold);
        let sdiag = 2 * ediag;
        let sdiagsym = 2 * ediag + 1;
        self.se[sdiag].next = s2;
        self.se[sdiagsym].next = s1;
        self.se[s2prev].next = sdiagsym;
        self.se[s1prev].next = sdiag;
        self.se[s1].rot = sdiag;
        self.se[sdiag].rot = s1prevsym;
        self.se[s2].rot = sdiagsym;
        self.se[sdiagsym].rot = s2prevsym;
        let mut se = s2;
        while se != sdiag {
            self.se[se].face = fnew;
            se = self.next(se);
        }
        let ids: Vec<u32> = self.faces[fold].input_ids.keys().collect();
        for id in ids {
            self.faces[fnew].input_ids.insert(id);
        }
        ediag
    }

    fn add_vert_to_symedge_edge(&mut self, v: usize, se: usize) -> usize {
        let se_rot = self.rot(se);
        let se_rotsym = self.sym(se_rot);
        let f = self.face(se);
        let e = self.add_edge(v, self.vert(se), f, f);
        let new_se = 2 * e;
        let new_se_sym = 2 * e + 1;
        self.se[new_se].next = se;
        self.se[new_se_sym].next = new_se;
        self.se[new_se].rot = new_se;
        self.se[new_se_sym].rot = se_rot;
        self.se[se].rot = new_se_sym;
        self.se[se_rotsym].next = new_se_sym;
        e
    }

    fn connect_separate_parts(&mut self, se1: usize, se2: usize) -> usize {
        let se1_rot = self.rot(se1);
        let se1_rotsym = self.sym(se1_rot);
        let se2_rot = self.rot(se2);
        let se2_rotsym = self.sym(se2_rot);
        let of = self.outer_face;
        let e = self.add_edge(self.vert(se1), self.vert(se2), of, of);
        let new_se = 2 * e;
        let new_se_sym = 2 * e + 1;
        self.se[new_se].next = se2;
        self.se[new_se_sym].next = se1;
        self.se[new_se].rot = se1_rot;
        self.se[new_se_sym].rot = se2_rot;
        self.se[se1].rot = new_se;
        self.se[se2].rot = new_se_sym;
        self.se[se1_rotsym].next = new_se;
        self.se[se2_rotsym].next = new_se_sym;
        e
    }

    fn split_edge(
        &mut self,
        se: usize,
        lambda: f64,
        edge_winding_map: &mut Option<HashMap<usize, i32>>,
        polygon_boundary_count_map: &mut Option<HashMap<usize, i32>>,
    ) -> usize {
        let a = self.co(self.vert(se));
        let b = self.co(self.vert(self.next(se)));
        let sesym = self.sym(se);
        let sesymprev = self.prev(sesym);
        let sesymprevsym = self.sym(sesymprev);
        let senext = self.next(se);
        let v = self.add_vert(interpolate(a, b, lambda));
        let e = self.add_edge(v, self.vert(self.next(se)), self.face(se), self.face(sesym));
        self.se[sesym].vert = v;
        let newse = 2 * e;
        let newsesym = 2 * e + 1;
        self.se[se].next = newse;
        self.se[newsesym].next = sesym;
        self.se[newse].next = senext;
        self.se[newse].rot = sesym;
        self.se[sesym].rot = newse;
        self.se[senext].rot = newsesym;
        self.se[newsesym].rot = sesymprevsym;
        self.se[sesymprev].next = newsesym;
        let nv = self.vert(newsesym);
        if self.verts[nv].symedge == sesym {
            self.verts[nv].symedge = newsesym;
        }
        let old_edge = self.edge(se);
        let ids: Vec<u32> = self.edges[old_edge].input_ids.keys().collect();
        for id in ids {
            self.edges[e].input_ids.insert(id);
        }

        if let Some(map) = polygon_boundary_count_map.as_mut() {
            let count = *map.get(&old_edge).unwrap_or(&0);
            if count != 0 {
                map.entry(e).or_insert(count);
            }
        }
        if let Some(map) = edge_winding_map.as_mut() {
            let mut winding = *map.get(&old_edge).unwrap_or(&0);
            if winding != 0 {
                if se == 2 * old_edge + 1 {
                    winding = -winding;
                }
                map.entry(e).or_insert(winding);
            }
        }
        e
    }

    fn delete_edge(&mut self, se: usize) {
        let sesym = self.sym(se);
        let v1 = self.vert(se);
        let v2 = self.vert(sesym);
        let aface = self.face(se);
        let bface = self.face(sesym);
        let f = self.next(se);
        let h = self.prev(se);
        let i = self.next(sesym);
        let j = self.prev(sesym);
        let jsym = self.sym(j);
        let hsym = self.sym(h);
        let v1_isolated = i == se;
        let v2_isolated = f == sesym;

        if !v1_isolated {
            self.se[h].next = i;
            self.se[i].rot = hsym;
        }
        if !v2_isolated {
            self.se[j].next = f;
            self.se[f].rot = jsym;
        }
        if !v1_isolated && !v2_isolated && aface != bface {
            let mut k = i;
            while k != f {
                self.se[k].face = aface;
                k = self.next(k);
            }
        }

        if v1_isolated {
            self.verts[v1].symedge = NIL;
        } else if self.verts[v1].symedge == se {
            self.verts[v1].symedge = i;
        }
        if v2_isolated {
            self.verts[v2].symedge = NIL;
        } else if self.verts[v2].symedge == sesym {
            self.verts[v2].symedge = f;
        }

        self.se[se].next = NIL;
        self.se[se].rot = NIL;
        self.se[sesym].next = NIL;
        self.se[sesym].rot = NIL;
        if !v1_isolated && !v2_isolated && aface != bface {
            self.faces[bface].deleted = true;
            if self.outer_face == bface {
                self.outer_face = aface;
            }
        } else if v1_isolated && v2_isolated {
            if aface == self.outer_face {
                let os = self.faces[self.outer_face].symedge;
                if os == se || os == sesym {
                    let of = self.outer_face;
                    self.faces[of].symedge = NIL;
                }
            } else {
                self.faces[aface].deleted = true;
            }
        }
    }

    fn find_symedge_between_verts(&self, v1: usize, v2: usize) -> usize {
        let tstart = self.verts[v1].symedge;
        let mut t = tstart;
        loop {
            if self.vert(self.next(t)) == v2 {
                return t;
            }
            t = self.rot(t);
            if t == tstart {
                return NIL;
            }
        }
    }

    fn find_symedge_with_face(&self, v: usize, f: usize) -> usize {
        let tstart = self.verts[v].symedge;
        let mut t = tstart;
        loop {
            if self.face(t) == f {
                return t;
            }
            t = self.rot(t);
            if t == tstart {
                return NIL;
            }
        }
    }

    fn exists_edge(&self, v1: usize, v2: usize) -> bool {
        self.find_symedge_between_verts(v1, v2) != NIL
    }

    fn vert_touches_face(&self, v: usize, f: usize) -> bool {
        let start = self.verts[v].symedge;
        let mut se = start;
        loop {
            if self.face(se) == f {
                return true;
            }
            se = self.rot(se);
            if se == start {
                return false;
            }
        }
    }

    fn get_vert_resolve_merge(&self, i: usize) -> usize {
        let m = self.verts[i].merge_to_index;
        if m != -1 { m as usize } else { i }
    }

    #[inline]
    fn orient(&self, a: usize, b: usize, c: usize) -> i32 {
        orient2d(self.co(a), self.co(b), self.co(c))
    }

    #[inline]
    fn incircle_v(&self, a: usize, b: usize, c: usize, d: usize) -> i32 {
        incircle(self.co(a), self.co(b), self.co(c), self.co(d))
    }

    fn vert_left_of_symedge(&self, v: usize, se: usize) -> bool {
        self.orient(v, self.vert(se), self.vert(self.next(se))) > 0
    }

    fn vert_right_of_symedge(&self, v: usize, se: usize) -> bool {
        self.orient(v, self.vert(self.next(se)), self.vert(se)) > 0
    }

    fn dc_tri_valid(&self, se: usize, basel: usize, basel_sym: usize) -> bool {
        self.orient(
            self.vert(self.next(se)),
            self.vert(basel_sym),
            self.vert(basel),
        ) > 0
    }
}

/* -------------------------------------------------------------------- */
/* Initial Delaunay triangulation (Guibas-Stolfi divide and conquer).     */
/* -------------------------------------------------------------------- */

#[derive(Clone, Copy)]
struct SiteInfo {
    v: usize,
    orig_index: i32,
}

fn dc_tri(
    cdt: &mut CdtArrangement,
    sites: &[SiteInfo],
    start: usize,
    end: usize,
) -> (usize, usize) {
    let n = end - start;
    if n <= 1 {
        return (NIL, NIL);
    }
    if n <= 3 {
        let v1 = sites[start].v;
        let v2 = sites[start + 1].v;
        let of = cdt.outer_face;
        let ea = cdt.add_edge(v1, v2, of, of);
        let (ea0, ea1) = (2 * ea, 2 * ea + 1);
        cdt.se[ea0].next = ea1;
        cdt.se[ea1].next = ea0;
        cdt.se[ea0].rot = ea0;
        cdt.se[ea1].rot = ea1;
        if n == 2 {
            return (ea0, ea1);
        }
        let v3 = sites[start + 2].v;
        let eb = cdt.add_vert_to_symedge_edge(v3, ea1);
        let eb0 = 2 * eb;
        let orient = cdt.orient(v1, v2, v3);
        if orient > 0 {
            cdt.add_diagonal(eb0, ea0);
            return (ea0, eb0);
        } else if orient < 0 {
            cdt.add_diagonal(ea0, eb0);
            return (cdt.rot(ea0), cdt.rot(eb0));
        }
        return (ea0, eb0);
    }
    let n2 = n / 2;
    let (mut ldo, mut ldi) = dc_tri(cdt, sites, start, start + n2);
    let (mut rdi, mut rdo) = dc_tri(cdt, sites, start + n2, end);
    loop {
        if cdt.vert_left_of_symedge(cdt.vert(rdi), ldi) {
            ldi = cdt.next(ldi);
        } else if cdt.vert_right_of_symedge(cdt.vert(ldi), rdi) {
            rdi = cdt.rot(cdt.sym(rdi));
        } else {
            break;
        }
    }
    let s = cdt.next(cdt.sym(rdi));
    let mut ebasel = cdt.connect_separate_parts(s, ldi);
    let mut basel = 2 * ebasel;
    let mut basel_sym = 2 * ebasel + 1;
    if cdt.vert(ldi) == cdt.vert(ldo) {
        ldo = basel_sym;
    }
    if cdt.vert(rdi) == cdt.vert(rdo) {
        rdo = basel;
    }

    loop {
        let mut lcand = cdt.rot(basel_sym);
        let mut rcand = cdt.next(basel_sym);
        if cdt.dc_tri_valid(lcand, basel, basel_sym) {
            while cdt.incircle_v(
                cdt.vert(basel_sym),
                cdt.vert(basel),
                cdt.vert(cdt.next(lcand)),
                cdt.vert(cdt.next(cdt.rot(lcand))),
            ) > 0
            {
                let t = cdt.rot(lcand);
                let s = cdt.sym(lcand);
                cdt.delete_edge(s);
                lcand = t;
            }
        }
        if cdt.dc_tri_valid(rcand, basel, basel_sym) {
            while cdt.incircle_v(
                cdt.vert(basel_sym),
                cdt.vert(basel),
                cdt.vert(cdt.next(rcand)),
                cdt.vert(cdt.next(cdt.next(cdt.sym(rcand)))),
            ) > 0
            {
                let t = cdt.next(cdt.sym(rcand));
                cdt.delete_edge(rcand);
                rcand = t;
            }
        }
        let valid_lcand = cdt.dc_tri_valid(lcand, basel, basel_sym);
        let valid_rcand = cdt.dc_tri_valid(rcand, basel, basel_sym);
        if !valid_lcand && !valid_rcand {
            break;
        }
        if !valid_lcand
            || (valid_rcand
                && cdt.incircle_v(
                    cdt.vert(cdt.next(lcand)),
                    cdt.vert(lcand),
                    cdt.vert(rcand),
                    cdt.vert(cdt.next(rcand)),
                ) > 0)
        {
            let a = cdt.next(rcand);
            ebasel = cdt.add_diagonal(a, basel_sym);
        } else {
            let a = cdt.next(basel_sym);
            let b = cdt.sym(lcand);
            ebasel = cdt.add_diagonal(a, b);
        }
        basel = 2 * ebasel;
        basel_sym = 2 * ebasel + 1;
    }
    (ldo, rdo)
}

fn initial_triangulation(cdt: &mut CdtArrangement) {
    let n = cdt.verts.len();
    if n <= 1 {
        return;
    }
    let mut sites: Vec<SiteInfo> = (0..n)
        .map(|i| SiteInfo {
            v: i,
            orig_index: i as i32,
        })
        .collect();
    {
        let verts = &cdt.verts;
        // site_lexicographic_sort: x, then y, then index.
        let less = |a: &SiteInfo, b: &SiteInfo| -> bool {
            let ca = verts[a.v].co;
            let cb = verts[b.v].co;
            if ca[0] < cb[0] {
                return true;
            }
            if ca[0] > cb[0] {
                return false;
            }
            if ca[1] < cb[1] {
                return true;
            }
            if ca[1] > cb[1] {
                return false;
            }
            a.orig_index < b.orig_index
        };
        std_sort(&mut sites, &less);
    }
    // find_site_merges
    let ns = sites.len() as i64;
    let mut i: i64 = 0;
    while i < ns - 1 {
        let mut j = i + 1;
        while j < ns && cdt.verts[sites[j as usize].v].co == cdt.verts[sites[i as usize].v].co {
            let vj = sites[j as usize].v;
            cdt.verts[vj].merge_to_index = sites[i as usize].orig_index;
            j += 1;
        }
        if j - i > 1 {
            i = j - 1;
        }
        i += 1;
    }
    // dc_triangulate
    let mut ii = 0usize;
    let mut jj = 0usize;
    let nsites = sites.len();
    while jj < nsites {
        sites[ii] = sites[jj];
        jj += 1;
        if cdt.verts[sites[ii].v].merge_to_index < 0 {
            ii += 1;
        }
    }
    let n = ii;
    if n == 0 {
        return;
    }
    dc_tri(cdt, &sites, 0, n);
}

/// `re_delaunay_triangulate`, with an explicit stack in place of the recursion (same order).
fn re_delaunay_triangulate(cdt: &mut CdtArrangement, se0: usize) {
    let mut stack = vec![se0];
    while let Some(se) = stack.pop() {
        if cdt.face(se) == cdt.outer_face || cdt.face(cdt.sym(se)) == cdt.outer_face {
            continue;
        }
        let mut count = 1;
        let mut ss = cdt.next(se);
        while ss != se {
            count += 1;
            ss = cdt.next(ss);
        }
        if count <= 3 {
            continue;
        }
        let first = cdt.next(cdt.next(se));
        let a = cdt.vert(se);
        let b = cdt.vert(cdt.next(se));
        let mut c = cdt.vert(first);
        let mut cse = first;
        let mut ss = cdt.next(first);
        while ss != se {
            let v = cdt.vert(ss);
            if cdt.incircle_v(a, b, c, v) > 0 {
                c = v;
                cse = ss;
            }
            ss = cdt.next(ss);
        }
        let mut ebc = NIL;
        let mut eca = NIL;
        if !cdt.exists_edge(b, c) {
            let s = cdt.next(se);
            ebc = cdt.add_diagonal(s, cse);
        }
        if !cdt.exists_edge(c, a) {
            eca = cdt.add_diagonal(cse, se);
        }
        if eca != NIL {
            stack.push(2 * eca + 1);
        }
        if ebc != NIL {
            stack.push(2 * ebc + 1);
        }
    }
}

/* -------------------------------------------------------------------- */
/* Edge constraints.                                                     */
/* -------------------------------------------------------------------- */

fn fill_crossdata_for_through_vert(
    cdt: &CdtArrangement,
    v: usize,
    cd_out: usize,
    cd: &mut CrossData,
    cd_next: &mut CrossData,
) {
    cd_next.lambda = 0.0;
    cd_next.vert = v;
    cd_next.in_ = NIL;
    cd_next.out = NIL;
    if cd.lambda == 0.0 {
        cd.out = cd_out;
    } else {
        let mut se = cdt.sym(cd.in_);
        if cdt.vert(se) != v {
            se = cdt.next(se);
            if cdt.vert(se) != v {
                se = cdt.next(se);
            }
        }
        cd_next.in_ = se;
    }
}

fn fill_crossdata_for_intersect(
    cdt: &CdtArrangement,
    curco: [f64; 2],
    v2: usize,
    t: usize,
    cd: &mut CrossData,
    cd_next: &mut CrossData,
    epsilon: f64,
) {
    let va = cdt.vert(t);
    let vb = cdt.vert(cdt.next(t));
    let se_vcvb = cdt.sym(cdt.next(t));
    let se_vcva = cdt.next(cdt.next(t));
    let (kind, lambda) = isect_seg_seg(cdt.co(va), cdt.co(vb), curco, cdt.co(v2));
    match kind {
        IsectKind::Cross => {
            let len_ab = dist_sq(cdt.co(va), cdt.co(vb)).sqrt();
            if lambda * len_ab <= epsilon {
                fill_crossdata_for_through_vert(cdt, va, se_vcva, cd, cd_next);
            } else if (1.0 - lambda) * len_ab <= epsilon {
                fill_crossdata_for_through_vert(cdt, vb, se_vcvb, cd, cd_next);
            } else {
                *cd_next = CrossData {
                    lambda,
                    vert: NIL,
                    in_: t,
                    out: NIL,
                };
                if cd.lambda == 0.0 {
                    cd.out = se_vcva;
                }
            }
        }
        IsectKind::Exact => {
            if lambda == 0.0 {
                fill_crossdata_for_through_vert(cdt, va, se_vcva, cd, cd_next);
            } else if lambda == 1.0 {
                fill_crossdata_for_through_vert(cdt, vb, se_vcvb, cd, cd_next);
            } else {
                *cd_next = CrossData {
                    lambda,
                    vert: NIL,
                    in_: t,
                    out: NIL,
                };
                if cd.lambda == 0.0 {
                    cd.out = se_vcva;
                }
            }
        }
        IsectKind::None => {
            if lambda <= 0.5 {
                fill_crossdata_for_through_vert(cdt, va, se_vcva, cd, cd_next);
            } else {
                fill_crossdata_for_through_vert(cdt, vb, se_vcvb, cd, cd_next);
            }
        }
        IsectKind::Colinear => {
            if dist_sq(cdt.co(va), cdt.co(v2)) <= dist_sq(cdt.co(vb), cdt.co(v2)) {
                fill_crossdata_for_through_vert(cdt, va, se_vcva, cd, cd_next);
            } else {
                fill_crossdata_for_through_vert(cdt, vb, se_vcvb, cd, cd_next);
            }
        }
    }
}

fn get_next_crossing_from_vert(
    st: &CdtState,
    cd: &mut CrossData,
    cd_next: &mut CrossData,
    v2: usize,
) -> bool {
    let cdt = &st.cdt;
    let tstart = cdt.verts[cd.vert].symedge;
    let mut t = tstart;
    let vcur = cd.vert;
    loop {
        let va = cdt.vert(cdt.next(t));
        let vb = cdt.vert(cdt.next(cdt.next(t)));
        let orient1 = cdt.orient(cdt.vert(t), va, v2);
        if orient1 == 0 && in_line(cdt.co(vcur), cdt.co(va), cdt.co(v2)) {
            fill_crossdata_for_through_vert(cdt, va, t, cd, cd_next);
            return true;
        }
        if cdt.face(t) != cdt.outer_face {
            let orient2 = cdt.orient(vcur, vb, v2);
            if orient1 > 0 && orient2 < 0 {
                let tn = cdt.next(t);
                fill_crossdata_for_intersect(cdt, cdt.co(vcur), v2, tn, cd, cd_next, st.epsilon);
                return true;
            }
        }
        t = cdt.rot(t);
        if t == tstart {
            return false;
        }
    }
}

fn get_next_crossing_from_edge(
    cdt: &CdtArrangement,
    cd: &mut CrossData,
    cd_next: &mut CrossData,
    v2: usize,
    epsilon: f64,
) {
    let va = cdt.vert(cd.in_);
    let vb = cdt.vert(cdt.next(cd.in_));
    let curco = interpolate(cdt.co(va), cdt.co(vb), cd.lambda);
    let se_ac = cdt.next(cdt.sym(cd.in_));
    let vc = cdt.vert(cdt.next(se_ac));
    let orient = orient2d(curco, cdt.co(v2), cdt.co(vc));
    if orient < 0 {
        let t = cdt.next(se_ac);
        fill_crossdata_for_intersect(cdt, curco, v2, t, cd, cd_next, epsilon);
    } else if orient > 0 {
        fill_crossdata_for_intersect(cdt, curco, v2, se_ac, cd, cd_next, epsilon);
    } else {
        *cd_next = CrossData {
            lambda: 0.0,
            vert: vc,
            in_: cdt.next(se_ac),
            out: NIL,
        };
    }
}

/// `add_edge_constraint`. If `r_edges` is given, it receives the `CDTEdge`s from v1 to v2 in order.
fn add_edge_constraint(
    st: &mut CdtState,
    v1: usize,
    v2: usize,
    input_id: u32,
    mut r_edges: Option<&mut Vec<usize>>,
) {
    if let Some(r) = r_edges.as_deref_mut() {
        r.clear();
    }
    if v1 == v2 {
        return;
    }
    let t = st.cdt.find_symedge_between_verts(v1, v2);
    if t != NIL {
        let e = st.cdt.edge(t);
        st.cdt.edges[e].input_ids.insert(input_id);
        if let Some(r) = r_edges.as_deref_mut() {
            r.push(e);
        }
        return;
    }

    st.visit_count += 1;
    let visit = st.visit_count;
    let mut crossings: Vec<CrossData> = Vec::with_capacity(128);
    crossings.push(CrossData {
        lambda: 0.0,
        vert: v1,
        in_: NIL,
        out: NIL,
    });
    loop {
        let n = crossings.len();
        if n > 0 && crossings[n - 1].vert == v2 {
            break;
        }
        crossings.push(CrossData::default());
        let mut cd = crossings[n - 1];
        let mut cd_next = crossings[n];
        let ok = if cd.lambda == 0.0 {
            get_next_crossing_from_vert(st, &mut cd, &mut cd_next, v2)
        } else {
            get_next_crossing_from_edge(&st.cdt, &mut cd, &mut cd_next, v2, st.epsilon);
            true
        };
        crossings[n - 1] = cd;
        crossings[n] = cd_next;
        const UNREASONABLY_LARGE_CROSSINGS: usize = 100000;
        if !ok || crossings.len() == UNREASONABLY_LARGE_CROSSINGS {
            return;
        }
        if crossings[n].lambda == 0.0 {
            let v = crossings[n].vert;
            if st.cdt.verts[v].visit_index == visit {
                return;
            }
            st.cdt.verts[v].visit_index = visit;
        }
    }

    let ncrossings = crossings.len();
    for i in 2..ncrossings {
        if crossings[i].lambda == 0.0 {
            let v = crossings[i].vert;
            let mut j = i - 1;
            while j > 0 {
                let cp = crossings[j];
                if (cp.lambda == 0.0 && cp.vert != v)
                    || (cp.lambda != 0.0
                        && st.cdt.vert(cp.in_) != v
                        && st.cdt.vert(st.cdt.next(cp.in_)) != v)
                {
                    break;
                }
                crossings[j].lambda = -1.0;
                j -= 1;
            }
            if j < i - 1 {
                let cp = crossings[j];
                if cp.lambda == 0.0 {
                    let se = st.cdt.find_symedge_between_verts(cp.vert, v);
                    if se == NIL {
                        return;
                    }
                    crossings[j].out = se;
                    crossings[i].in_ = NIL;
                } else {
                    let f = st.cdt.face(st.cdt.sym(cp.in_));
                    let se = st.cdt.find_symedge_with_face(v, f);
                    if se == NIL {
                        return;
                    }
                    crossings[i].in_ = se;
                }
            }
        }
    }

    // Insert all intersection points on constrained edges.
    for i in 0..ncrossings {
        let cd = crossings[i];
        if cd.lambda != 0.0 && cd.lambda != -1.0 && st.cdt.is_constrained_edge(st.cdt.edge(cd.in_))
        {
            let mut ewm = st.edge_winding_map.take();
            let mut pbc = st.polygon_boundary_count_map.take();
            let edge = st.cdt.split_edge(cd.in_, cd.lambda, &mut ewm, &mut pbc);
            st.edge_winding_map = ewm;
            st.polygon_boundary_count_map = pbc;
            crossings[i].vert = st.cdt.vert(2 * edge);
        }
    }

    // Remove any crossed, non-intersected edges.
    for cd in crossings.iter().take(ncrossings) {
        if cd.lambda != 0.0 && cd.lambda != -1.0 && !st.cdt.is_constrained_edge(st.cdt.edge(cd.in_))
        {
            st.cdt.delete_edge(cd.in_);
        }
    }

    // Insert segments for v1->v2.
    let mut tstart = crossings[0].out;
    for i in 1..ncrossings {
        let cd = crossings[i];
        if cd.lambda == -1.0 {
            continue;
        }
        let mut t = NIL;
        let mut tnext = NIL;
        if cd.lambda != 0.0 {
            if st.cdt.is_constrained_edge(st.cdt.edge(cd.in_)) {
                t = st.cdt.verts[cd.vert].symedge;
                tnext = st.cdt.next(st.cdt.sym(t));
            }
        } else {
            t = cd.in_;
            tnext = cd.out;
            if t == NIL {
                let mut j = i as i64 - 1;
                let mut cd_prev = crossings[0];
                while j >= 0 {
                    cd_prev = crossings[j as usize];
                    if cd_prev.lambda != -1.0 {
                        break;
                    }
                    j -= 1;
                }
                let edge = st.cdt.edge(cd_prev.out);
                st.cdt.edges[edge].input_ids.insert(input_id);
                if let Some(r) = r_edges.as_deref_mut() {
                    r.push(edge);
                }
            }
        }
        if t != NIL {
            let edge = if st.cdt.vert(st.cdt.next(tstart)) == st.cdt.vert(t) {
                st.cdt.edge(tstart)
            } else {
                st.cdt.add_diagonal(tstart, t)
            };
            st.cdt.edges[edge].input_ids.insert(input_id);
            if let Some(r) = r_edges.as_deref_mut() {
                r.push(edge);
            }
            re_delaunay_triangulate(&mut st.cdt, 2 * edge);
            re_delaunay_triangulate(&mut st.cdt, 2 * edge + 1);
        }
        if i < ncrossings - 1 && tnext != NIL {
            tstart = tnext;
        }
    }
}

fn add_edge_constraints(st: &mut CdtState, input: &CdtInput) {
    let ne = input.edge.len() as u32;
    let nv = input.vert.len() as i32;
    for i in 0..ne {
        let (iv1, iv2) = input.edge[i as usize];
        if iv1 < 0 || iv1 >= nv || iv2 < 0 || iv2 >= nv {
            continue;
        }
        let v1 = st.cdt.get_vert_resolve_merge(iv1 as usize);
        let v2 = st.cdt.get_vert_resolve_merge(iv2 as usize);
        let id = if st.need_ids { i } else { 0 };
        add_edge_constraint(st, v1, v2, id, None);
    }
    st.face_edge_offset = ne;
}

fn id_range_in_list(id_list: &BliSet, range_start: u32, range_end: u32) -> bool {
    id_list
        .keys()
        .any(|id| id >= range_start && id <= range_end)
}

fn add_face_ids(
    st: &mut CdtState,
    face_symedge: usize,
    face_id: u32,
    fedge_start: u32,
    fedge_end: u32,
) {
    st.visit_count += 1;
    let visit = st.visit_count;
    let cdt = &mut st.cdt;
    let mut stack = vec![face_symedge];
    while let Some(se0) = stack.pop() {
        let face = cdt.face(se0);
        if cdt.faces[face].visit_index == visit {
            continue;
        }
        cdt.faces[face].visit_index = visit;
        cdt.faces[face].input_ids.insert(face_id);
        let se_start = se0;
        let mut se = cdt.next(se0);
        while se != se_start {
            if !id_range_in_list(&cdt.edges[cdt.edge(se)].input_ids, fedge_start, fedge_end) {
                let se_sym = cdt.sym(se);
                let face_other = cdt.face(se_sym);
                if cdt.faces[face_other].visit_index != visit {
                    stack.push(se_sym);
                }
            }
            se = cdt.next(se);
        }
    }
}

fn output_uses_evenodd_holes(t: i32) -> bool {
    t == CDT_INSIDE_WITH_HOLES || t == CDT_CONSTRAINTS_VALID_BMESH_WITH_HOLES
}

fn output_uses_nonzero_holes(t: i32) -> bool {
    t == CDT_INSIDE_WITH_HOLES_NONZERO || t == CDT_CONSTRAINTS_VALID_BMESH_WITH_HOLES_NONZERO
}

fn add_face_constraints(
    st: &mut CdtState,
    input: &CdtInput,
    output_type: i32,
    need_winding: bool,
) -> i32 {
    let nv = input.vert.len() as i32;
    let mut face_symedge0 = NIL;
    let mut maxflen: u32 = 0;
    for f in &input.face {
        maxflen = maxflen.max(f.len() as u32);
    }
    st.face_edge_offset = maxflen.max(st.face_edge_offset);
    let mut faces_added = 0;
    let use_face_ordered_edge_dedupe = if output_uses_evenodd_holes(output_type) {
        USE_FACE_ORDERED_EDGE_DEDUPE
    } else {
        false
    };
    let mut face_edges_seen: std::collections::HashSet<(i32, i32)> =
        std::collections::HashSet::new();
    let mut edge_list: Vec<usize> = Vec::new();

    for (f, face) in input.face.iter().enumerate() {
        if face.len() <= 2 {
            continue;
        }
        if use_face_ordered_edge_dedupe {
            face_edges_seen.clear();
        }
        let fedge_start = ((f + 1) as u32).wrapping_mul(st.face_edge_offset);
        for i in 0..face.len() {
            let face_edge_id = fedge_start.wrapping_add(i as u32);
            let iv1 = face[i];
            let iv2 = face[(i + 1) % face.len()];
            if iv1 < 0 || iv1 >= nv || iv2 < 0 || iv2 >= nv {
                continue;
            }
            faces_added += 1;
            let v1 = st.cdt.get_vert_resolve_merge(iv1 as usize);
            let v2 = st.cdt.get_vert_resolve_merge(iv2 as usize);
            add_edge_constraint(st, v1, v2, face_edge_id, Some(&mut edge_list));
            if !edge_list.is_empty() {
                let face_edge = edge_list[0];
                face_symedge0 = 2 * face_edge;
                if st.cdt.vert(face_symedge0) != v1 {
                    face_symedge0 = 2 * face_edge + 1;
                }
                if st.polygon_boundary_count_map.is_some() || need_winding {
                    let mut curr_vert = v1;
                    for &e in &edge_list {
                        let next_vert;
                        let winding_delta;
                        if st.cdt.vert(2 * e) == curr_vert {
                            next_vert = st.cdt.vert(2 * e + 1);
                            winding_delta = 1;
                        } else {
                            next_vert = st.cdt.vert(2 * e);
                            winding_delta = -1;
                        }
                        if let Some(map) = st.polygon_boundary_count_map.as_mut() {
                            let use_edge = if use_face_ordered_edge_dedupe {
                                face_edges_seen.insert((
                                    st.cdt.verts[curr_vert].index,
                                    st.cdt.verts[next_vert].index,
                                ))
                            } else {
                                true
                            };
                            if use_edge {
                                *map.entry(e).or_insert(0) += 1;
                            }
                        }
                        if need_winding {
                            if let Some(map) = st.edge_winding_map.as_mut() {
                                *map.entry(e).or_insert(0) += winding_delta;
                            }
                        }
                        curr_vert = next_vert;
                    }
                }
            }
        }
        let fedge_end = fedge_start.wrapping_add(face.len() as u32).wrapping_sub(1);
        if face_symedge0 != NIL {
            let id = if st.need_ids { f as u32 } else { 0 };
            add_face_ids(st, face_symedge0, id, fedge_start, fedge_end);
            if st.need_ids
                || output_type == CDT_CONSTRAINTS_VALID_BMESH
                || output_type == CDT_CONSTRAINTS_VALID_BMESH_WITH_HOLES
            {
                add_face_ids(st, face_symedge0, f as u32, fedge_start, fedge_end);
            }
        }
    }
    faces_added
}

/* -------------------------------------------------------------------- */
/* Output preparation.                                                   */
/* -------------------------------------------------------------------- */

fn dissolve_symedge(cdt: &mut CdtArrangement, se_in: usize) {
    let mut se = se_in;
    let mut symse = cdt.sym(se);
    if cdt.face(symse) == cdt.outer_face {
        se = cdt.sym(se);
        symse = cdt.sym(se);
    }
    let os = cdt.faces[cdt.outer_face].symedge;
    if os == se || os == symse {
        let of = cdt.outer_face;
        if cdt.next(cdt.next(se)) == se {
            cdt.faces[of].symedge = NIL;
        } else {
            cdt.faces[of].symedge = cdt.next(cdt.next(se));
        }
    } else {
        let v1_isolated = cdt.next(symse) == se;
        let v2_isolated = cdt.next(se) == symse;
        let fse = cdt.face(se);
        if cdt.faces[fse].symedge == se {
            cdt.faces[fse].symedge = if v2_isolated {
                cdt.prev(se)
            } else {
                cdt.next(se)
            };
        }
        let fsym = cdt.face(symse);
        if cdt.faces[fsym].symedge == symse {
            cdt.faces[fsym].symedge = if v1_isolated {
                cdt.prev(symse)
            } else {
                cdt.next(symse)
            };
        }
    }
    cdt.delete_edge(se);
}

fn remove_non_constraint_edges(cdt: &mut CdtArrangement) {
    for e in 0..cdt.edges.len() {
        if !cdt.is_deleted_edge(e) && !cdt.is_constrained_edge(e) {
            dissolve_symedge(cdt, 2 * e);
        }
    }
}

#[derive(Clone)]
struct EdgeToSort {
    len_squared: f64,
    e: usize,
}

fn remove_non_constraint_edges_leave_valid_bmesh(cdt: &mut CdtArrangement) {
    if cdt.edges.is_empty() {
        return;
    }
    let mut dissolvable: Vec<EdgeToSort> = Vec::new();
    for e in 0..cdt.edges.len() {
        if !cdt.is_deleted_edge(e) && !cdt.is_constrained_edge(e) {
            let co1 = cdt.co(cdt.vert(2 * e));
            let co2 = cdt.co(cdt.vert(2 * e + 1));
            dissolvable.push(EdgeToSort {
                len_squared: dist_sq(co1, co2),
                e,
            });
        }
    }
    std_sort(&mut dissolvable, &|a: &EdgeToSort, b: &EdgeToSort| {
        a.len_squared < b.len_squared
    });
    for ets in &dissolvable {
        let se = 2 * ets.e;
        let mut dissolve = true;
        let fleft = cdt.face(se);
        let fright = cdt.face(cdt.sym(se));
        if fleft != cdt.outer_face
            && fright != cdt.outer_face
            && (!cdt.faces[fleft].input_ids.is_empty() || !cdt.faces[fright].input_ids.is_empty())
        {
            let mut se2 = cdt.next(se);
            while dissolve && se2 != se {
                if cdt.face(cdt.sym(se2)) == fright
                    || (cdt.vert(se2) != cdt.vert(cdt.next(se))
                        && cdt.vert_touches_face(cdt.vert(se2), fright))
                {
                    dissolve = false;
                }
                se2 = cdt.next(se2);
            }
        }
        if dissolve {
            dissolve_symedge(cdt, se);
        }
    }
}

fn remove_outer_edges_until_constraints(st: &mut CdtState) {
    st.visit_count += 1;
    let visit = st.visit_count;
    let cdt = &mut st.cdt;
    let of = cdt.outer_face;
    cdt.faces[of].visit_index = visit;
    let mut fstack: Vec<usize> = Vec::new();
    let se_start = cdt.faces[of].symedge;
    let mut se = se_start;
    loop {
        if !cdt.is_constrained_edge(cdt.edge(se)) {
            let fsym = cdt.face(cdt.sym(se));
            if cdt.faces[fsym].visit_index != visit {
                fstack.push(fsym);
            }
        }
        se = cdt.next(se);
        if se == se_start {
            break;
        }
    }

    while let Some(f) = fstack.pop() {
        if cdt.faces[f].visit_index == visit {
            continue;
        }
        cdt.faces[f].visit_index = visit;
        let mut to_dissolve: Vec<usize> = Vec::new();
        let se_start = cdt.faces[f].symedge;
        let mut se = se_start;
        loop {
            let dissolvable = !cdt.is_constrained_edge(cdt.edge(se));
            if dissolvable {
                let fsym = cdt.face(cdt.sym(se));
                if cdt.faces[fsym].visit_index != visit {
                    fstack.push(fsym);
                } else {
                    to_dissolve.push(se);
                }
            }
            se = cdt.next(se);
            if se == se_start {
                break;
            }
        }
        // BLI_linklist_prepend + BLI_linklist_pop: last found is dissolved first.
        while let Some(se) = to_dissolve.pop() {
            if cdt.next(se) != NIL {
                dissolve_symedge(cdt, se);
            }
        }
    }
}

fn remove_faces_in_holes(cdt: &mut CdtArrangement) {
    for i in 0..cdt.faces.len() {
        if !cdt.faces[i].deleted && cdt.faces[i].hole {
            cdt.faces[i].deleted = true;
            let se_start = cdt.faces[i].symedge;
            let mut se = se_start;
            loop {
                let se_next = cdt.next(se);
                if !cdt.is_constrained_edge(cdt.edge(se)) {
                    cdt.se[se].next = NIL;
                }
                se = se_next;
                if se == se_start {
                    break;
                }
            }
        }
    }
}

const VISIT_INDEX_UNVISITED: i32 = -1;
const VISIT_INDEX_OUTER_FACE: i32 = -2;

/// `flood_fill_region_values`.
fn flood_fill_region_values<V: Copy + PartialEq>(
    region_pair_value: &BliTable<[i32; 2], V>,
    region_value: &mut [V],
    unset_value: V,
    combine: impl Fn(V, V) -> V,
) {
    let num_regions = region_value.len();
    let mut offsets = vec![0i32; num_regions + 1];
    for (key, _) in region_pair_value.iter() {
        offsets[key[0] as usize] += 1;
    }
    // offset_indices::accumulate_counts_to_offsets (start 0).
    let mut acc = 0i32;
    for o in offsets.iter_mut() {
        let c = *o;
        *o = acc;
        acc += c;
    }
    let total = offsets[num_regions] as usize;
    let mut adjacency: Vec<(usize, Option<V>)> = vec![(0, None); total];
    let mut write_position = vec![0i32; num_regions];
    for (key, value) in region_pair_value.iter() {
        let src = key[0] as usize;
        let dst = key[1] as usize;
        let index = (offsets[src] + write_position[src]) as usize;
        write_position[src] += 1;
        adjacency[index] = (dst, Some(value));
    }
    let mut region_stack: Vec<usize> = Vec::with_capacity(num_regions);
    for (r, v) in region_value.iter().enumerate() {
        if *v != unset_value {
            region_stack.push(r);
        }
    }
    while let Some(region) = region_stack.pop() {
        let cur = region_value[region];
        for i in offsets[region] as usize..offsets[region + 1] as usize {
            let (neighbor, value) = adjacency[i];
            if region_value[neighbor] == unset_value {
                region_value[neighbor] = combine(cur, value.expect("adjacency filled"));
                region_stack.push(neighbor);
            }
        }
    }
}

fn detect_holes_with_fillrule_even_odd(st: &mut CdtState) {
    let boundary_count = st
        .polygon_boundary_count_map
        .as_ref()
        .expect("even-odd map");
    let cdt = &mut st.cdt;
    let mut boundary_regions: Vec<(i32, i8)> = Vec::new();
    let mut fstack: Vec<usize> = Vec::new();
    for f in cdt.faces.iter_mut() {
        f.visit_index = VISIT_INDEX_UNVISITED;
    }
    let of = cdt.outer_face;
    cdt.faces[of].visit_index = VISIT_INDEX_OUTER_FACE;

    let mut cur_region: i32 = -1;
    for f_init in 0..cdt.faces.len() {
        let fi = &cdt.faces[f_init];
        if fi.deleted || fi.symedge == NIL || fi.visit_index != VISIT_INDEX_UNVISITED {
            continue;
        }
        cur_region += 1;
        cdt.faces[f_init].visit_index = cur_region;
        fstack.push(f_init);
        let mut outer_parity: i8 = -1;
        while let Some(f) = fstack.pop() {
            let se_start = cdt.faces[f].symedge;
            let mut se = se_start;
            loop {
                let e = cdt.edge(se);
                let neighbor = cdt.face(cdt.sym(se));
                let constrained = cdt.is_constrained_edge(e);
                if neighbor == cdt.outer_face {
                    let flip = (boundary_count.get(&e).copied().unwrap_or(0) & 1) as i8;
                    if outer_parity == -1 {
                        outer_parity = flip;
                    } else if outer_parity != flip {
                        outer_parity = 1;
                    }
                } else if !constrained
                    && !cdt.faces[neighbor].deleted
                    && cdt.faces[neighbor].visit_index == VISIT_INDEX_UNVISITED
                {
                    cdt.faces[neighbor].visit_index = cur_region;
                    fstack.push(neighbor);
                }
                se = cdt.next(se);
                if se == se_start {
                    break;
                }
            }
        }
        if outer_parity != -1 {
            boundary_regions.push((cur_region, outer_parity));
        }
    }
    cur_region += 1;
    let num_regions = cur_region;
    st.visit_count = num_regions;
    if num_regions == 0 {
        return;
    }
    let cdt = &mut st.cdt;
    let mut region_pair_flip: BliTable<[i32; 2], i8> = BliTable::default();
    region_pair_flip.reserve(6 * num_regions as i64);
    for e in 0..cdt.edges.len() {
        if cdt.is_deleted_edge(e) || !cdt.is_constrained_edge(e) {
            continue;
        }
        let region0 = cdt.faces[cdt.face(2 * e)].visit_index;
        let region1 = cdt.faces[cdt.face(2 * e + 1)].visit_index;
        if region0 == region1 || region0 < 0 || region1 < 0 {
            continue;
        }
        let flip = (boundary_count.get(&e).copied().unwrap_or(0) & 1) as i8;
        region_pair_flip.add([region0, region1], flip);
        region_pair_flip.add([region1, region0], flip);
    }
    let mut region_parity = vec![-1i8; num_regions as usize];
    for &(region, parity) in &boundary_regions {
        if region_parity[region as usize] == -1 {
            region_parity[region as usize] = parity;
        }
    }
    flood_fill_region_values(&region_pair_flip, &mut region_parity, -1i8, |cur, flip| {
        cur ^ flip
    });
    for f in cdt.faces.iter_mut() {
        let region = f.visit_index;
        if region >= 0 {
            f.hole = region_parity[region as usize] != 1;
        }
    }
}

fn detect_holes_with_fillrule_nonzero(st: &mut CdtState) {
    let winding_map = st.edge_winding_map.as_ref().expect("winding map");
    let cdt = &mut st.cdt;
    let mut boundary_regions: Vec<(i32, i32)> = Vec::new();
    let mut fstack: Vec<usize> = Vec::new();
    for f in cdt.faces.iter_mut() {
        f.visit_index = VISIT_INDEX_UNVISITED;
    }
    let of = cdt.outer_face;
    cdt.faces[of].visit_index = VISIT_INDEX_OUTER_FACE;

    let mut cur_region: i32 = -1;
    for f_init in 0..cdt.faces.len() {
        let fi = &cdt.faces[f_init];
        if fi.deleted || fi.symedge == NIL || fi.visit_index != VISIT_INDEX_UNVISITED {
            continue;
        }
        cur_region += 1;
        cdt.faces[f_init].visit_index = cur_region;
        fstack.push(f_init);
        let mut found_constrained_outer = false;
        let mut found_any_outer = false;
        let mut outer_winding = 0i32;
        while let Some(f) = fstack.pop() {
            let se_start = cdt.faces[f].symedge;
            let mut se = se_start;
            loop {
                let e = cdt.edge(se);
                let neighbor = cdt.face(cdt.sym(se));
                if cdt.is_constrained_edge(e) {
                    if neighbor == cdt.outer_face && !found_constrained_outer {
                        found_constrained_outer = true;
                        found_any_outer = true;
                        let winding = winding_map.get(&e).copied().unwrap_or(0);
                        outer_winding = if 2 * e == se { winding } else { -winding };
                    }
                } else if neighbor == cdt.outer_face {
                    found_any_outer = true;
                } else if !cdt.faces[neighbor].deleted
                    && cdt.faces[neighbor].visit_index == VISIT_INDEX_UNVISITED
                {
                    cdt.faces[neighbor].visit_index = cur_region;
                    fstack.push(neighbor);
                }
                se = cdt.next(se);
                if se == se_start {
                    break;
                }
            }
        }
        if found_any_outer {
            boundary_regions.push((cur_region, outer_winding));
        }
    }
    cur_region += 1;
    let num_regions = cur_region;
    st.visit_count = num_regions;
    if num_regions == 0 {
        return;
    }
    let cdt = &mut st.cdt;
    let mut region_pair_winding: BliTable<[i32; 2], i32> = BliTable::default();
    region_pair_winding.reserve(6 * num_regions as i64);
    for e in 0..cdt.edges.len() {
        if cdt.is_deleted_edge(e) || !cdt.is_constrained_edge(e) {
            continue;
        }
        let region0 = cdt.faces[cdt.face(2 * e)].visit_index;
        let region1 = cdt.faces[cdt.face(2 * e + 1)].visit_index;
        if region0 == region1 || region0 < 0 || region1 < 0 {
            continue;
        }
        let winding = winding_map.get(&e).copied().unwrap_or(0);
        region_pair_winding.add([region0, region1], -winding);
        region_pair_winding.add([region1, region0], winding);
    }
    let mut region_winding = vec![i32::MIN; num_regions as usize];
    for &(region, winding) in &boundary_regions {
        if region_winding[region as usize] == i32::MIN {
            region_winding[region as usize] = winding;
        }
    }
    flood_fill_region_values(
        &region_pair_winding,
        &mut region_winding,
        i32::MIN,
        |cur, d| cur.wrapping_add(d),
    );
    for f in cdt.faces.iter_mut() {
        let region = f.visit_index;
        if region >= 0 {
            let w = region_winding[region as usize];
            f.hole = w == 0 || w == i32::MIN;
        }
    }
}

fn prepare_cdt_for_output(st: &mut CdtState, output_type: i32) {
    if st.cdt.edges.is_empty() {
        return;
    }
    {
        let cdt = &mut st.cdt;
        for e in 0..cdt.edges.len() {
            if !cdt.is_deleted_edge(e) {
                let f0 = cdt.face(2 * e);
                if cdt.faces[f0].symedge == NIL {
                    cdt.faces[f0].symedge = 2 * e;
                }
                let f1 = cdt.face(2 * e + 1);
                if cdt.faces[f1].symedge == NIL {
                    cdt.faces[f1].symedge = 2 * e + 1;
                }
            }
        }
    }
    if output_uses_evenodd_holes(output_type) {
        detect_holes_with_fillrule_even_odd(st);
    } else if output_uses_nonzero_holes(output_type) {
        detect_holes_with_fillrule_nonzero(st);
    }

    if output_type == CDT_CONSTRAINTS {
        remove_non_constraint_edges(&mut st.cdt);
    } else if output_type == CDT_CONSTRAINTS_VALID_BMESH {
        remove_non_constraint_edges_leave_valid_bmesh(&mut st.cdt);
    } else if output_type == CDT_INSIDE {
        remove_outer_edges_until_constraints(st);
    } else if output_type == CDT_INSIDE_WITH_HOLES || output_type == CDT_INSIDE_WITH_HOLES_NONZERO {
        remove_outer_edges_until_constraints(st);
        remove_faces_in_holes(&mut st.cdt);
    } else if output_type == CDT_CONSTRAINTS_VALID_BMESH_WITH_HOLES
        || output_type == CDT_CONSTRAINTS_VALID_BMESH_WITH_HOLES_NONZERO
    {
        remove_outer_edges_until_constraints(st);
        remove_non_constraint_edges_leave_valid_bmesh(&mut st.cdt);
        remove_faces_in_holes(&mut st.cdt);
    }
}

/// `CDT_input<double>`.
#[derive(Clone, Debug, Default)]
pub struct CdtInput {
    pub vert: Vec<[f64; 2]>,
    pub edge: Vec<(i32, i32)>,
    pub face: Vec<Vec<i32>>,
    pub epsilon: f64,
    pub need_ids: bool,
}

/// `CDT_result<double>`. The orig vectors are empty if `need_ids` is false.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CdtResult {
    pub vert: Vec<[f64; 2]>,
    pub edge: Vec<(i32, i32)>,
    pub face: Vec<Vec<i32>>,
    pub vert_orig: Vec<Vec<u32>>,
    pub edge_orig: Vec<Vec<u32>>,
    pub face_orig: Vec<Vec<u32>>,
    pub face_edge_offset: u32,
}

fn get_cdt_output(st: &mut CdtState, output_type: i32) -> CdtResult {
    prepare_cdt_for_output(st, output_type);
    let mut result = CdtResult {
        face_edge_offset: st.face_edge_offset,
        ..Default::default()
    };
    let need_ids = st.need_ids;
    let input_vert_num = st.input_vert_num as usize;
    let cdt = &mut st.cdt;

    let verts_size = cdt.verts.len();
    let mut vert_to_output_map = vec![0i32; verts_size];
    let mut nv = 0i32;
    for i in 0..verts_size {
        if cdt.verts[i].merge_to_index == -1 {
            vert_to_output_map[i] = nv;
            nv += 1;
        }
    }
    if nv <= 0 {
        return result;
    }
    if (nv as usize) < verts_size {
        for i in 0..verts_size {
            let m = cdt.verts[i].merge_to_index;
            if m != -1 {
                if need_ids && i < input_vert_num {
                    cdt.verts[m as usize].input_ids.insert(i as u32);
                }
                vert_to_output_map[i] = vert_to_output_map[m as usize];
            }
        }
    }
    result.vert = Vec::with_capacity(nv as usize);
    if need_ids {
        result.vert_orig = vec![Vec::new(); nv as usize];
    }
    let mut i_out = 0usize;
    for i in 0..verts_size {
        let v = &cdt.verts[i];
        if v.merge_to_index == -1 {
            result.vert.push(v.co);
            if need_ids {
                if i < input_vert_num {
                    result.vert_orig[i_out].push(i as u32);
                }
                result.vert_orig[i_out].extend(v.input_ids.keys());
            }
            i_out += 1;
        }
    }

    let ne = (0..cdt.edges.len())
        .filter(|&e| !cdt.is_deleted_edge(e))
        .count();
    result.edge = Vec::with_capacity(ne);
    if need_ids {
        result.edge_orig = vec![Vec::new(); ne];
    }
    let mut e_out = 0usize;
    for e in 0..cdt.edges.len() {
        if !cdt.is_deleted_edge(e) {
            let vo1 = vert_to_output_map[cdt.verts[cdt.vert(2 * e)].index as usize];
            let vo2 = vert_to_output_map[cdt.verts[cdt.vert(2 * e + 1)].index as usize];
            result.edge.push((vo1, vo2));
            if need_ids {
                result.edge_orig[e_out].extend(cdt.edges[e].input_ids.keys());
            }
            e_out += 1;
        }
    }

    let of = cdt.outer_face;
    let nf = (0..cdt.faces.len())
        .filter(|&f| !cdt.faces[f].deleted && f != of)
        .count();
    result.face = Vec::with_capacity(nf);
    if need_ids {
        result.face_orig = vec![Vec::new(); nf];
    }
    let mut f_out = 0usize;
    for f in 0..cdt.faces.len() {
        if !cdt.faces[f].deleted && f != of {
            let se_start = cdt.faces[f].symedge;
            let mut se = se_start;
            let mut fv = Vec::new();
            loop {
                fv.push(vert_to_output_map[cdt.verts[cdt.vert(se)].index as usize]);
                se = cdt.next(se);
                if se == se_start {
                    break;
                }
            }
            result.face.push(fv);
            if need_ids {
                result.face_orig[f_out].extend(cdt.faces[f].input_ids.keys());
            }
            f_out += 1;
        }
    }
    result
}

/// `meshintersect::delaunay_2d_calc(const CDT_input<double> &input, CDT_output_type output_type)`.
pub fn delaunay_2d_calc(input: &CdtInput, output_type: i32) -> CdtResult {
    let nv = input.vert.len();
    let mut st = CdtState {
        cdt: CdtArrangement {
            verts: Vec::new(),
            edges: Vec::new(),
            se: Vec::new(),
            faces: Vec::new(),
            outer_face: 0,
        },
        input_vert_num: nv as i32,
        visit_count: 0,
        face_edge_offset: 0,
        epsilon: input.epsilon,
        need_ids: input.need_ids,
        edge_winding_map: None,
        polygon_boundary_count_map: None,
    };
    st.cdt.verts.reserve(2 * nv);
    st.cdt.outer_face = st.cdt.add_face();
    let need_winding = output_uses_nonzero_holes(output_type);
    if need_winding {
        st.edge_winding_map = Some(HashMap::new());
    }
    if output_uses_evenodd_holes(output_type) {
        st.polygon_boundary_count_map = Some(HashMap::new());
    }
    for v in &input.vert {
        st.cdt.add_vert(*v);
    }
    initial_triangulation(&mut st.cdt);
    add_edge_constraints(&mut st, input);
    let actual_nf = add_face_constraints(&mut st, input, output_type, need_winding);
    let mut output_type = output_type;
    if actual_nf == 0
        && !(output_type == CDT_FULL || output_type == CDT_INSIDE || output_type == CDT_CONSTRAINTS)
    {
        output_type = CDT_INSIDE;
    }
    get_cdt_output(&mut st, output_type)
}

/// The return tuple of `mathutils.geometry.delaunay_2d_cdt`:
/// `(vert_coords, edges, faces, orig_verts, orig_edges, orig_faces)`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Delaunay2dCdtOutput {
    /// `list[Vector]` (2D, float32 as in mathutils).
    pub vert_coords: Vec<[f32; 2]>,
    /// `list[tuple[int, int]]`.
    pub edges: Vec<(i32, i32)>,
    /// `list[list[int]]`.
    pub faces: Vec<Vec<i32>>,
    /// `list[list[int]]`; empty if `need_ids` is false.
    pub orig_verts: Vec<Vec<u32>>,
    /// `list[list[int]]`; empty if `need_ids` is false. Values `>= face_edge_offset` encode face
    /// edges: `(value / face_edge_offset) - 1` is the face, `value % face_edge_offset` the position.
    pub orig_edges: Vec<Vec<u32>>,
    /// `list[list[int]]`; empty if `need_ids` is false.
    pub orig_faces: Vec<Vec<u32>>,
}

/// `mathutils.geometry.delaunay_2d_cdt(vert_coords, edges, faces, output_type, epsilon, need_ids=True)`.
///
/// Inputs are the values after the mathutils parse: `vert_coords` as float32 pairs, `edges` as int
/// pairs, `faces` as int lists, `output_type` as int (no range check), `epsilon` as float32.
/// The output vertex coordinates are rounded to float32 (`float2(double2)`), as mathutils does.
pub fn delaunay_2d_cdt(
    vert_coords: &[[f32; 2]],
    edges: &[(i32, i32)],
    faces: &[Vec<i32>],
    output_type: i32,
    epsilon: f32,
    need_ids: bool,
) -> Delaunay2dCdtOutput {
    let input = CdtInput {
        vert: vert_coords
            .iter()
            .map(|c| [c[0] as f64, c[1] as f64])
            .collect(),
        edge: edges.to_vec(),
        face: faces.to_vec(),
        epsilon: epsilon as f64,
        need_ids,
    };
    let res = delaunay_2d_calc(&input, output_type);
    Delaunay2dCdtOutput {
        vert_coords: res
            .vert
            .iter()
            .map(|v| [v[0] as f32, v[1] as f32])
            .collect(),
        edges: res.edge,
        faces: res.face,
        orig_verts: res.vert_orig,
        orig_edges: res.edge_orig,
        orig_faces: res.face_orig,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn std_sort_matches_order_for_ties() {
        // Total order check: the result is sorted.
        let mut r = 12345u64;
        for n in [0usize, 1, 2, 5, 16, 17, 40, 300, 2000] {
            let mut v: Vec<(u32, usize)> = (0..n)
                .map(|i| {
                    r ^= r << 13;
                    r ^= r >> 7;
                    r ^= r << 17;
                    ((r % 7) as u32, i)
                })
                .collect();
            std_sort(&mut v, &|a: &(u32, usize), b: &(u32, usize)| a.0 < b.0);
            assert!(v.windows(2).all(|w| w[0].0 <= w[1].0));
            let mut idx: Vec<usize> = v.iter().map(|x| x.1).collect();
            idx.sort();
            assert_eq!(idx, (0..n).collect::<Vec<_>>());
        }
    }

    #[test]
    fn bli_set_slot_order() {
        // Small sets: 8 slots, the slot of a small key is key & 7.
        let mut s = BliSet::default();
        for k in [9u32, 2, 1, 17] {
            s.insert(k);
        }
        // 9 -> slot 1; 2 -> 2; 1 -> collides at 1, probes 5*1+1+0=6 -> 6; then 17 -> 1 taken,
        // perturb 17>>5 = 0, next 5*17+1 = 86 & 7 = 6 taken, next 5*86+1 = 431 & 7 = 7.
        // Growth: 4 usable slots, the 5th add grows to 16 slots.
        assert_eq!(s.keys().collect::<Vec<_>>(), vec![9, 2, 1, 17]);
        s.insert(3);
        assert_eq!(s.len(), 5);
    }

    #[test]
    fn square_full() {
        let out = delaunay_2d_cdt(
            &[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
            &[],
            &[],
            0,
            1e-6,
            true,
        );
        assert_eq!(out.vert_coords.len(), 4);
        assert_eq!(out.faces.len(), 2);
        assert_eq!(out.edges.len(), 5);
    }
}
