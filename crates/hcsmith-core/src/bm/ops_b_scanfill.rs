//! Port of Blender 5.2 `BLI_scanfill_calc_ex` (blenlib/intern/scanfill.cc) for `triangle_fill`
//! (`BLI_SCANFILL_CALC_HOLES | POLYS | LOOSE`). This file is a copy of the lane M1 port
//! crates/hcsmith-py/src/scanfill.rs (`tessellate_polygon`) with the `CALC_LOOSE` step and
//! `testvertexnearedge`. hcsmith-py can use this module later (patch: m2b/patches).
//!
//! The Blender code keeps intrusive double linked lists. This port keeps the same lists with
//! indices into arena vectors, so that the list order (and the output order) is the same.

#![allow(dead_code)]

use crate::polyfill::{axis_dominant_v3_to_m3_negate, mul_v2_m3v3};

const NIL: usize = usize::MAX;

const SF_EPSILON: f32 = 0.00003;
const SF_POLY_UNSET: u16 = u16::MAX;

const SF_VERT_NEW: u8 = 0;
const SF_VERT_AVAILABLE: u8 = 1;
const SF_VERT_ZERO_LEN: u8 = 2;

const SF_EDGE_NEW: u8 = 0;
const SF_EDGE_INTERNAL: u8 = 2;

const SF_POLY_NEW: u8 = 0;
const SF_POLY_VALID: u8 = 1;

pub const CALC_REMOVE_DOUBLES: i32 = 1 << 1;
pub const CALC_POLYS: i32 = 1 << 2;
pub const CALC_HOLES: i32 = 1 << 3;
pub const CALC_LOOSE: i32 = 1 << 4;

trait Link {
    fn next(&self) -> usize;
    fn prev(&self) -> usize;
    fn set_next(&mut self, n: usize);
    fn set_prev(&mut self, p: usize);
}

#[derive(Clone, Copy)]
struct List {
    first: usize,
    last: usize,
}

impl List {
    const EMPTY: List = List { first: NIL, last: NIL };
}

fn addtail<T: Link>(lb: &mut List, it: &mut [T], l: usize) {
    it[l].set_next(NIL);
    it[l].set_prev(lb.last);
    if lb.last != NIL {
        it[lb.last].set_next(l);
    }
    if lb.first == NIL {
        lb.first = l;
    }
    lb.last = l;
}

fn remlink<T: Link>(lb: &mut List, it: &mut [T], l: usize) {
    let (n, p) = (it[l].next(), it[l].prev());
    if n != NIL {
        it[n].set_prev(p);
    }
    if p != NIL {
        it[p].set_next(n);
    }
    if lb.last == l {
        lb.last = p;
    }
    if lb.first == l {
        lb.first = n;
    }
}

fn insertlinkbefore<T: Link>(lb: &mut List, it: &mut [T], nextlink: usize, newlink: usize) {
    if lb.first == NIL {
        lb.first = newlink;
        lb.last = newlink;
        return;
    }
    if nextlink == NIL {
        it[newlink].set_prev(lb.last);
        it[newlink].set_next(NIL);
        it[lb.last].set_next(newlink);
        lb.last = newlink;
        return;
    }
    if lb.first == nextlink {
        lb.first = newlink;
    }
    it[newlink].set_next(nextlink);
    let p = it[nextlink].prev();
    it[newlink].set_prev(p);
    it[nextlink].set_prev(newlink);
    if p != NIL {
        it[p].set_next(newlink);
    }
}

/// `BLI_movelisttolist(dst, src)`: append `src` to `dst`, then clear `src`.
fn movelisttolist<T: Link>(dst: &mut List, src: &mut List, it: &mut [T]) {
    if src.first == NIL {
        return;
    }
    if dst.first == NIL {
        dst.first = src.first;
        dst.last = src.last;
    } else {
        it[dst.last].set_next(src.first);
        it[src.first].set_prev(dst.last);
        dst.last = src.last;
    }
    *src = List::EMPTY;
}

#[derive(Clone)]
struct Vert {
    next: usize,
    prev: usize,
    tmp_v: usize,
    co: [f32; 3],
    xy: [f32; 2],
    poly_nr: u16,
    edge_count: u8,
    f: u8,
}

#[derive(Clone)]
struct Edge {
    next: usize,
    prev: usize,
    v1: usize,
    v2: usize,
    poly_nr: u16,
    f: u8,
}

macro_rules! impl_link {
    ($t:ty) => {
        impl Link for $t {
            fn next(&self) -> usize {
                self.next
            }
            fn prev(&self) -> usize {
                self.prev
            }
            fn set_next(&mut self, n: usize) {
                self.next = n;
            }
            fn set_prev(&mut self, p: usize) {
                self.prev = p;
            }
        }
    };
}
impl_link!(Vert);
impl_link!(Edge);

struct PolyFill {
    edges: u32,
    verts: u32,
    min_xy: [f32; 2],
    max_xy: [f32; 2],
    nr: u16,
    f: u8,
}

#[derive(Clone, Copy)]
struct ScLink {
    vert: usize,
    edges: List,
}

/// The `ScanFillContext` of Blender.
pub struct ScanFill {
    verts: Vec<Vert>,
    edges: Vec<Edge>,
    faces: Vec<[usize; 3]>,
    vbase: List,
    ebase: List,
    pub poly_nr: u16,
}

impl Default for ScanFill {
    fn default() -> Self {
        Self::new()
    }
}

fn vergscdata(a: &Vert, b: &Vert) -> std::cmp::Ordering {
    use std::cmp::Ordering::*;
    if a.xy[1] < b.xy[1] {
        return Greater;
    }
    if a.xy[1] > b.xy[1] {
        return Less;
    }
    if a.xy[0] > b.xy[0] {
        return Greater;
    }
    if a.xy[0] < b.xy[0] {
        return Less;
    }
    Equal
}

/// `testedgeside`: is `v3` to the right of `v1-v2`? (with exception: v3 == v1 || v3 == v2)
fn testedgeside(v1: [f32; 2], v2: [f32; 2], v3: [f32; 2]) -> bool {
    let inp = (v2[0] - v1[0]) * (v1[1] - v3[1]) + (v1[1] - v2[1]) * (v1[0] - v3[0]);
    if inp < 0.0 {
        return false;
    }
    if inp == 0.0 {
        if v1[0] == v3[0] && v1[1] == v3[1] {
            return false;
        }
        if v2[0] == v3[0] && v2[1] == v3[1] {
            return false;
        }
    }
    true
}

fn normalize_v2(a: [f32; 2]) -> [f32; 2] {
    let d = a[0] * a[0] + a[1] * a[1];
    if d > 1.0e-35 {
        let f = 1.0f32 / d.sqrt();
        [a[0] * f, a[1] * f]
    } else {
        [0.0, 0.0]
    }
}

fn cos_v2v2v2(p1: [f32; 2], p2: [f32; 2], p3: [f32; 2]) -> f32 {
    let v1 = normalize_v2([p2[0] - p1[0], p2[1] - p1[1]]);
    let v2 = normalize_v2([p2[0] - p3[0], p2[1] - p3[1]]);
    v1[0] * v2[0] + v1[1] * v2[1]
}

/// `compare_v2v2`.
fn compare_v2v2(a: [f32; 2], b: [f32; 2], limit: f32) -> bool {
    (a[0] - b[0]).abs() <= limit && (a[1] - b[1]).abs() <= limit
}

/// `dist_squared_to_line_v2` (`closest_to_line_v2`, then `len_squared_v2v2`).
fn dist_squared_to_line_v2(p: [f32; 2], l1: [f32; 2], l2: [f32; 2]) -> f32 {
    let u = [l2[0] - l1[0], l2[1] - l1[1]];
    let h = [p[0] - l1[0], p[1] - l1[1]];
    let denom = u[0] * u[0] + u[1] * u[1];
    let c = if denom == 0.0 {
        l1
    } else {
        let lambda = (u[0] * h[0] + u[1] * h[1]) / denom;
        [l1[0] + u[0] * lambda, l1[1] + u[1] * lambda]
    };
    let d = [c[0] - p[0], c[1] - p[1]];
    d[0] * d[0] + d[1] * d[1]
}

fn compare_v3v3(a: [f32; 3], b: [f32; 3], limit: f32) -> bool {
    (a[0] - b[0]).abs() <= limit && (a[1] - b[1]).abs() <= limit && (a[2] - b[2]).abs() <= limit
}

fn boundisect(pf2: &PolyFill, pf1: &PolyFill) -> bool {
    if pf1.edges == 0 || pf2.edges == 0 {
        return false;
    }
    if pf2.max_xy[0] < pf1.min_xy[0] {
        return false;
    }
    if pf2.max_xy[1] < pf1.min_xy[1] {
        return false;
    }
    if pf2.min_xy[0] > pf1.max_xy[0] {
        return false;
    }
    if pf2.min_xy[1] > pf1.max_xy[1] {
        return false;
    }
    true
}

fn fill_target_map_recursive(pf_list: &[PolyFill], pf_target: usize, pf_test: usize, target_map: &mut [usize]) {
    let pf_len = pf_list.len();
    for pf_b_index in pf_target + 1..pf_len {
        if target_map[pf_b_index] != pf_b_index {
            continue;
        }
        if boundisect(&pf_list[pf_test], &pf_list[pf_b_index]) {
            target_map[pf_b_index] = pf_target;
            fill_target_map_recursive(pf_list, pf_target, pf_b_index, target_map);
        }
    }
}

impl ScanFill {
    /// `BLI_scanfill_begin`.
    pub fn new() -> Self {
        ScanFill {
            verts: Vec::new(),
            edges: Vec::new(),
            faces: Vec::new(),
            vbase: List::EMPTY,
            ebase: List::EMPTY,
            poly_nr: SF_POLY_UNSET,
        }
    }

    pub fn vert_add(&mut self, co: [f32; 3]) -> usize {
        let i = self.verts.len();
        self.verts.push(Vert { next: NIL, prev: NIL, tmp_v: NIL, co, xy: [0.0, 0.0], poly_nr: self.poly_nr, edge_count: 0, f: SF_VERT_NEW });
        addtail(&mut self.vbase, &mut self.verts, i);
        i
    }

    pub fn edge_add(&mut self, v1: usize, v2: usize) -> usize {
        let i = self.edges.len();
        self.edges.push(Edge { next: NIL, prev: NIL, v1, v2, poly_nr: self.poly_nr, f: SF_EDGE_NEW });
        addtail(&mut self.ebase, &mut self.edges, i);
        i
    }

    fn addfillface(&mut self, v1: usize, v2: usize, v3: usize) {
        self.faces.push([v1, v2, v3]);
    }

    /// The vertices in list order (`fillvertbase`).
    pub fn vert_order(&self) -> Vec<usize> {
        let mut out = Vec::new();
        let mut v = self.vbase.first;
        while v != NIL {
            out.push(v);
            v = self.verts[v].next;
        }
        out
    }

    /// The triangles in list order (`fillfacebase`), as vertex ids of `vert_add`.
    pub fn faces(&self) -> &[[usize; 3]] {
        &self.faces
    }

    fn merge_polys_simp(&mut self, pf_list: &mut [PolyFill], dst: usize, src: usize) {
        let (nr1, nr2) = (pf_list[dst].nr, pf_list[src].nr);
        let mut v = self.vbase.first;
        while v != NIL {
            if self.verts[v].poly_nr == nr2 {
                self.verts[v].poly_nr = nr1;
            }
            v = self.verts[v].next;
        }
        let mut e = self.ebase.first;
        while e != NIL {
            if self.edges[e].poly_nr == nr2 {
                self.edges[e].poly_nr = nr1;
            }
            e = self.edges[e].next;
        }
        let (sv, se, smin, smax, sf) = (pf_list[src].verts, pf_list[src].edges, pf_list[src].min_xy, pf_list[src].max_xy, pf_list[src].f);
        let p1 = &mut pf_list[dst];
        p1.verts += sv;
        p1.edges += se;
        p1.max_xy[0] = p1.max_xy[0].max_std(smax[0]);
        p1.max_xy[1] = p1.max_xy[1].max_std(smax[1]);
        p1.min_xy[0] = p1.min_xy[0].min_std(smin[0]);
        p1.min_xy[1] = p1.min_xy[1].min_std(smin[1]);
        p1.f |= sf;
        let p2 = &mut pf_list[src];
        p2.verts = 0;
        p2.edges = 0;
    }

    fn splitlist(&mut self, tempve: &mut List, temped: &mut List, nr: u16) {
        movelisttolist(tempve, &mut self.vbase, &mut self.verts);
        movelisttolist(temped, &mut self.ebase, &mut self.edges);
        let mut v = tempve.first;
        while v != NIL {
            let next = self.verts[v].next;
            if self.verts[v].poly_nr == nr {
                remlink(tempve, &mut self.verts, v);
                addtail(&mut self.vbase, &mut self.verts, v);
            }
            v = next;
        }
        let mut e = temped.first;
        while e != NIL {
            let next = self.edges[e].next;
            if self.edges[e].poly_nr == nr {
                remlink(temped, &mut self.edges, e);
                addtail(&mut self.ebase, &mut self.edges, e);
            }
            e = next;
        }
    }

    /// `addedgetoscanvert`: insert the edge before the first edge to its right.
    fn addedgetoscanvert(&mut self, sc: &mut ScLink, eed: usize) -> bool {
        if sc.edges.first == NIL {
            sc.edges.first = eed;
            sc.edges.last = eed;
            self.edges[eed].prev = NIL;
            self.edges[eed].next = NIL;
            return true;
        }
        let ev1 = self.verts[self.edges[eed].v1].xy;
        let ev2v = self.edges[eed].v2;
        let ev2 = self.verts[ev2v].xy;
        let (x, y) = (ev1[0], ev1[1]);
        let mut fac1 = ev2[1] - y;
        if fac1 == 0.0 {
            fac1 = 1.0e10f32 * (ev2[0] - x);
        } else {
            fac1 = (x - ev2[0]) / fac1;
        }
        let mut ed = sc.edges.first;
        while ed != NIL {
            if self.edges[ed].v2 == ev2v {
                return false;
            }
            let p = self.verts[self.edges[ed].v2].xy;
            let mut fac = p[1] - y;
            if fac == 0.0 {
                fac = 1.0e10f32 * (p[0] - x);
            } else {
                fac = (x - p[0]) / fac;
            }
            if fac > fac1 {
                break;
            }
            ed = self.edges[ed].next;
        }
        if ed != NIL {
            insertlinkbefore(&mut sc.edges, &mut self.edges, ed, eed);
        } else {
            addtail(&mut sc.edges, &mut self.edges, eed);
        }
        true
    }

    /// `addedgetoscanlist`: returns the scan link when the edge exists already.
    fn addedgetoscanlist(&mut self, scdata: &mut [ScLink], eed: usize) -> Option<usize> {
        let (v1, v2) = (self.edges[eed].v1, self.edges[eed].v2);
        let (p1, p2) = (self.verts[v1].xy, self.verts[v2].xy);
        if p1[1] == p2[1] {
            if p1[0] > p2[0] {
                self.edges[eed].v1 = v2;
                self.edges[eed].v2 = v1;
            }
        } else if p1[1] < p2[1] {
            self.edges[eed].v1 = v2;
            self.edges[eed].v2 = v1;
        }
        /* glibc `bsearch`. */
        let key = self.edges[eed].v1;
        let (mut l, mut u) = (0usize, scdata.len());
        let mut found = None;
        while l < u {
            let idx = (l + u) / 2;
            match vergscdata(&self.verts[key], &self.verts[scdata[idx].vert]) {
                std::cmp::Ordering::Less => u = idx,
                std::cmp::Ordering::Greater => l = idx + 1,
                std::cmp::Ordering::Equal => {
                    found = Some(idx);
                    break;
                }
            }
        }
        let si = found?;
        let mut sc = scdata[si];
        let ok = self.addedgetoscanvert(&mut sc, eed);
        scdata[si] = sc;
        if !ok {
            return Some(si);
        }
        None
    }

    fn sc_remlink(&mut self, scdata: &mut [ScLink], si: usize, e: usize) {
        let mut l = scdata[si].edges;
        remlink(&mut l, &mut self.edges, e);
        scdata[si].edges = l;
    }

    fn to_filledgebase(&mut self, e: usize) {
        addtail(&mut self.ebase, &mut self.edges, e);
    }

    fn scanfill(&mut self, pf: &PolyFill, flag: i32) -> u32 {
        let nr = pf.nr;

        /* STEP 0: remove zero sized edges */
        if flag & CALC_REMOVE_DOUBLES != 0 {
            let mut e = self.ebase.first;
            while e != NIL {
                let (v1, v2) = (self.edges[e].v1, self.edges[e].v2);
                if self.verts[v1].xy[0] == self.verts[v2].xy[0] && self.verts[v1].xy[1] == self.verts[v2].xy[1] {
                    let (f1, f2) = (self.verts[v1].f, self.verts[v2].f);
                    if f1 == SF_VERT_ZERO_LEN && f2 != SF_VERT_ZERO_LEN {
                        self.verts[v2].f = SF_VERT_ZERO_LEN;
                        self.verts[v2].tmp_v = self.verts[v1].tmp_v;
                    } else if f2 == SF_VERT_ZERO_LEN && f1 != SF_VERT_ZERO_LEN {
                        self.verts[v1].f = SF_VERT_ZERO_LEN;
                        self.verts[v1].tmp_v = self.verts[v2].tmp_v;
                    } else if f2 == SF_VERT_ZERO_LEN && f1 == SF_VERT_ZERO_LEN {
                        self.verts[v1].tmp_v = self.verts[v2].tmp_v;
                    } else {
                        self.verts[v2].f = SF_VERT_ZERO_LEN;
                        self.verts[v2].tmp_v = v1;
                    }
                }
                e = self.edges[e].next;
            }
        }

        /* STEP 1: make a sorted ScanFillVertLink list */
        let mut scdata: Vec<ScLink> = Vec::with_capacity(pf.verts as usize);
        let mut v = self.vbase.first;
        while v != NIL {
            if self.verts[v].poly_nr == nr && self.verts[v].f != SF_VERT_ZERO_LEN {
                self.verts[v].f = SF_VERT_NEW;
                scdata.push(ScLink { vert: v, edges: List::EMPTY });
            }
            v = self.verts[v].next;
        }
        /* glibc `qsort` is a stable merge sort. */
        {
            let verts = &self.verts;
            scdata.sort_by(|a, b| vergscdata(&verts[a.vert], &verts[b.vert]));
        }
        let verts = scdata.len();

        let mut e = self.ebase.first;
        while e != NIL {
            let next = self.edges[e].next;
            remlink(&mut self.ebase, &mut self.edges, e);
            if flag & CALC_REMOVE_DOUBLES != 0 {
                if self.verts[self.edges[e].v1].f == SF_VERT_ZERO_LEN {
                    let v1 = self.edges[e].v1;
                    loop {
                        let cur = self.edges[e].v1;
                        let t = self.verts[cur].tmp_v;
                        if self.verts[cur].f == SF_VERT_ZERO_LEN && t != v1 && cur != t {
                            self.edges[e].v1 = t;
                        } else {
                            break;
                        }
                    }
                }
                if self.verts[self.edges[e].v2].f == SF_VERT_ZERO_LEN {
                    let v2 = self.edges[e].v2;
                    loop {
                        let cur = self.edges[e].v2;
                        let t = self.verts[cur].tmp_v;
                        if self.verts[cur].f == SF_VERT_ZERO_LEN && t != v2 && cur != t {
                            self.edges[e].v2 = t;
                        } else {
                            break;
                        }
                    }
                }
            }
            if self.edges[e].v1 != self.edges[e].v2 {
                self.addedgetoscanlist(&mut scdata, e);
            }
            e = next;
        }

        /* STEP 2: FILL LOOP */
        let twoconnected = pf.f == SF_POLY_NEW;
        let mut totface: u32 = 0;
        let maxface: u32 = if flag & CALC_HOLES != 0 { 2 * verts as u32 } else { (verts as u32).wrapping_sub(2) };

        let mut a = 0usize;
        while a < verts {
            let sc = a;
            /* Set connect-flags. */
            let mut ed1 = scdata[sc].edges.first;
            while ed1 != NIL {
                let eed_next = self.edges[ed1].next;
                let (ev1, ev2) = (self.edges[ed1].v1, self.edges[ed1].v2);
                if self.verts[ev1].edge_count == 1 || self.verts[ev2].edge_count == 1 {
                    self.sc_remlink(&mut scdata, sc, ed1);
                    self.to_filledgebase(ed1);
                    if self.verts[ev1].edge_count > 1 {
                        self.verts[ev1].edge_count -= 1;
                    }
                    if self.verts[ev2].edge_count > 1 {
                        self.verts[ev2].edge_count -= 1;
                    }
                } else {
                    self.verts[ev2].f = SF_VERT_AVAILABLE;
                }
                ed1 = eed_next;
            }
            let mut stop_all = false;
            while scdata[sc].edges.first != NIL {
                let ed1 = scdata[sc].edges.first;
                let ed2 = self.edges[ed1].next;
                if totface >= maxface {
                    stop_all = true;
                    break;
                }
                if ed2 == NIL {
                    scdata[sc].edges = List::EMPTY;
                    self.to_filledgebase(ed1);
                    let (ev1, ev2) = (self.edges[ed1].v1, self.edges[ed1].v2);
                    self.verts[ev2].f = SF_VERT_NEW;
                    self.verts[ev1].edge_count = self.verts[ev1].edge_count.wrapping_sub(1);
                    self.verts[ev2].edge_count = self.verts[ev2].edge_count.wrapping_sub(1);
                } else {
                    let mut best_sc = NIL;
                    let mut angle_best_cos = -1.0f32;
                    let mut firsttime = false;
                    let v1 = self.edges[ed1].v2;
                    let v2 = self.edges[ed1].v1;
                    let v3 = self.edges[ed2].v2;
                    if v1 == v2 || v2 == v3 {
                        break;
                    }
                    let (p1, p2, p3) = (self.verts[v1].xy, self.verts[v2].xy, self.verts[v3].xy);
                    let miny = if p1[1] < p3[1] { p1[1] } else { p3[1] };
                    for sc1 in a + 1..verts {
                        let vt = scdata[sc1].vert;
                        if self.verts[vt].f == SF_VERT_NEW {
                            let q = self.verts[vt].xy;
                            if q[1] <= miny {
                                break;
                            }
                            if testedgeside(p1, p2, q) && testedgeside(p2, p3, q) && testedgeside(p3, p1, q) {
                                /* point is in triangle */
                                if best_sc == NIL {
                                    best_sc = sc1;
                                } else {
                                    if !firsttime {
                                        angle_best_cos = cos_v2v2v2(p2, p1, self.verts[scdata[best_sc].vert].xy);
                                        firsttime = true;
                                    }
                                    let angle_test_cos = cos_v2v2v2(p2, p1, q);
                                    if angle_test_cos > angle_best_cos {
                                        best_sc = sc1;
                                        angle_best_cos = angle_test_cos;
                                    }
                                }
                            }
                        }
                    }

                    if best_sc != NIL {
                        /* make new edge, and start over */
                        let bv = scdata[best_sc].vert;
                        let ed3 = self.edge_add(v2, bv);
                        remlink(&mut self.ebase, &mut self.edges, ed3);
                        let mut l = scdata[sc].edges;
                        insertlinkbefore(&mut l, &mut self.edges, ed2, ed3);
                        scdata[sc].edges = l;
                        let (e3v1, e3v2) = (self.edges[ed3].v1, self.edges[ed3].v2);
                        self.verts[e3v2].f = SF_VERT_AVAILABLE;
                        self.edges[ed3].f = SF_EDGE_INTERNAL;
                        self.verts[e3v1].edge_count = self.verts[e3v1].edge_count.wrapping_add(1);
                        self.verts[e3v2].edge_count = self.verts[e3v2].edge_count.wrapping_add(1);
                    } else {
                        /* new triangle */
                        self.addfillface(v1, v2, v3);
                        totface += 1;
                        self.sc_remlink(&mut scdata, sc, ed1);
                        self.to_filledgebase(ed1);
                        let (e1v1, e1v2) = (self.edges[ed1].v1, self.edges[ed1].v2);
                        self.verts[e1v2].f = SF_VERT_NEW;
                        self.verts[e1v1].edge_count = self.verts[e1v1].edge_count.wrapping_sub(1);
                        self.verts[e1v2].edge_count = self.verts[e1v2].edge_count.wrapping_sub(1);
                        /* ed2 can be removed when it's a boundary edge */
                        if self.edges[ed2].f == SF_EDGE_NEW && twoconnected {
                            self.sc_remlink(&mut scdata, sc, ed2);
                            self.to_filledgebase(ed2);
                            let (e2v1, e2v2) = (self.edges[ed2].v1, self.edges[ed2].v2);
                            self.verts[e2v2].f = SF_VERT_NEW;
                            self.verts[e2v1].edge_count = self.verts[e2v1].edge_count.wrapping_sub(1);
                            self.verts[e2v2].edge_count = self.verts[e2v2].edge_count.wrapping_sub(1);
                        }

                        /* new edge */
                        let ed3 = self.edge_add(v1, v3);
                        remlink(&mut self.ebase, &mut self.edges, ed3);
                        self.edges[ed3].f = SF_EDGE_INTERNAL;
                        self.verts[v1].edge_count = self.verts[v1].edge_count.wrapping_add(1);
                        self.verts[v3].edge_count = self.verts[v3].edge_count.wrapping_add(1);

                        if let Some(sc1) = self.addedgetoscanlist(&mut scdata, ed3) {
                            /* ed3 already exists: remove if a boundary */
                            let (e3v1, e3v2) = (self.edges[ed3].v1, self.edges[ed3].v2);
                            self.verts[e3v1].edge_count = self.verts[e3v1].edge_count.wrapping_sub(1);
                            self.verts[e3v2].edge_count = self.verts[e3v2].edge_count.wrapping_sub(1);
                            let mut e3 = scdata[sc1].edges.first;
                            while e3 != NIL {
                                let (a1, a2) = (self.edges[e3].v1, self.edges[e3].v2);
                                if (a1 == v1 && a2 == v3) || (a1 == v3 && a2 == v1) {
                                    if twoconnected {
                                        self.sc_remlink(&mut scdata, sc1, e3);
                                        self.to_filledgebase(e3);
                                        self.verts[a1].edge_count = self.verts[a1].edge_count.wrapping_sub(1);
                                        self.verts[a2].edge_count = self.verts[a2].edge_count.wrapping_sub(1);
                                    }
                                    break;
                                }
                                e3 = self.edges[e3].next;
                            }
                        }
                    }
                }

                /* test for loose edges */
                let mut ed1 = scdata[sc].edges.first;
                while ed1 != NIL {
                    let eed_next = self.edges[ed1].next;
                    let (ev1, ev2) = (self.edges[ed1].v1, self.edges[ed1].v2);
                    if self.verts[ev1].edge_count < 2 || self.verts[ev2].edge_count < 2 {
                        self.sc_remlink(&mut scdata, sc, ed1);
                        self.to_filledgebase(ed1);
                        if self.verts[ev1].edge_count > 1 {
                            self.verts[ev1].edge_count -= 1;
                        }
                        if self.verts[ev2].edge_count > 1 {
                            self.verts[ev2].edge_count -= 1;
                        }
                    }
                    ed1 = eed_next;
                }
            }
            if stop_all {
                break;
            }
            a += 1;
        }
        totface
    }

    /// `BLI_scanfill_calc_ex`. Returns the number of triangles.
    /// `testvertexnearedge`: only vertices with `edge_count == 1` are tested.
    fn testvertexnearedge(&mut self) {
        let mut eve = self.vbase.first;
        while eve != NIL {
            if self.verts[eve].edge_count == 1 {
                let mut ed1 = self.ebase.first;
                while !(self.edges[ed1].v1 == eve || self.edges[ed1].v2 == eve) {
                    ed1 = self.edges[ed1].next;
                }
                if self.edges[ed1].v1 == eve {
                    self.edges[ed1].v1 = self.edges[ed1].v2;
                    self.edges[ed1].v2 = eve;
                }
                let mut eed = self.ebase.first;
                while eed != NIL {
                    let (ev1, ev2) = (self.edges[eed].v1, self.edges[eed].v2);
                    if eve != ev1 && eve != ev2 && self.verts[eve].poly_nr == self.edges[eed].poly_nr {
                        let p = self.verts[eve].xy;
                        if compare_v2v2(p, self.verts[ev1].xy, SF_EPSILON) {
                            self.edges[ed1].v2 = ev1;
                            self.verts[ev1].edge_count = self.verts[ev1].edge_count.wrapping_add(1);
                            self.verts[eve].edge_count = 0;
                            break;
                        }
                        if compare_v2v2(p, self.verts[ev2].xy, SF_EPSILON) {
                            self.edges[ed1].v2 = ev2;
                            self.verts[ev2].edge_count = self.verts[ev2].edge_count.wrapping_add(1);
                            self.verts[eve].edge_count = 0;
                            break;
                        }
                        if self.boundinside_ev(eed, eve) {
                            let dist = dist_squared_to_line_v2(self.verts[ev1].xy, self.verts[ev2].xy, p);
                            if dist < SF_EPSILON * SF_EPSILON {
                                let pn = self.edges[eed].poly_nr;
                                let ne = self.edge_add(ev1, eve);
                                self.edges[ne].poly_nr = pn;
                                self.edges[eed].v1 = eve;
                                self.verts[eve].edge_count = 3;
                                break;
                            }
                        }
                    }
                    eed = self.edges[eed].next;
                }
            }
            eve = self.verts[eve].next;
        }
    }

    /// `boundinsideEV`.
    fn boundinside_ev(&self, eed: usize, eve: usize) -> bool {
        let (a, b) = (self.verts[self.edges[eed].v1].xy, self.verts[self.edges[eed].v2].xy);
        let p = self.verts[eve].xy;
        let (minx, maxx) = if a[0] < b[0] { (a[0], b[0]) } else { (b[0], a[0]) };
        if p[0] >= minx && p[0] <= maxx {
            let (miny, maxy) = if a[1] < b[1] { (a[1], b[1]) } else { (b[1], a[1]) };
            if p[1] >= miny && p[1] <= maxy {
                return true;
            }
        }
        false
    }

    pub fn calc_ex(&mut self, flag: i32, nor_proj: Option<[f32; 3]>) -> u32 {
        let mut e = self.ebase.first;
        while e != NIL {
            let (v1, v2) = (self.edges[e].v1, self.edges[e].v2);
            self.verts[v1].f = SF_VERT_AVAILABLE;
            self.verts[v2].f = SF_VERT_AVAILABLE;
            e = self.edges[e].next;
        }
        let mut vert_available = false;
        let mut v = self.vbase.first;
        while v != NIL {
            if self.verts[v].f == SF_VERT_AVAILABLE {
                vert_available = true;
                break;
            }
            v = self.verts[v].next;
        }
        if !vert_available {
            return 0;
        }

        let mut n = [0.0f32; 3];
        if let Some(np) = nor_proj {
            n = np;
        } else {
            /* Newell's Method */
            let mut v_prev = self.verts[self.vbase.last].co;
            let mut v = self.vbase.first;
            while v != NIL {
                let co = self.verts[v].co;
                if !compare_v3v3(v_prev, co, SF_EPSILON) {
                    n[0] += (v_prev[1] - co[1]) * (v_prev[2] + co[2]);
                    n[1] += (v_prev[2] - co[2]) * (v_prev[0] + co[0]);
                    n[2] += (v_prev[0] - co[0]) * (v_prev[1] + co[1]);
                    v_prev = co;
                }
                v = self.verts[v].next;
            }
        }
        /* normalize_v3 */
        let d = n[0] * n[0] + n[1] * n[1] + n[2] * n[2];
        if d > 1.0e-35 {
            let f = 1.0f32 / d.sqrt();
            n = [n[0] * f, n[1] * f, n[2] * f];
        } else {
            return 0;
        }
        let mat_2d = axis_dominant_v3_to_m3_negate(n);

        /* STEP 1: COUNT POLYS */
        let mut poly: u16 = 0;
        if self.poly_nr != SF_POLY_UNSET {
            poly = self.poly_nr.wrapping_add(1);
            self.poly_nr = SF_POLY_UNSET;
        }

        if flag & CALC_POLYS != 0 && poly == 0 {
            let mut v = self.vbase.first;
            while v != NIL {
                self.verts[v].xy = mul_v2_m3v3(&mat_2d, self.verts[v].co);
                if self.verts[v].poly_nr == SF_POLY_UNSET {
                    let mut toggle: u32 = 0;
                    let mut ok = true;
                    self.verts[v].poly_nr = poly;
                    while ok {
                        ok = false;
                        toggle += 1;
                        let fwd = toggle & 1 != 0;
                        let mut eed = if fwd { self.ebase.first } else { self.ebase.last };
                        while eed != NIL {
                            let (v1, v2) = (self.edges[eed].v1, self.edges[eed].v2);
                            if self.verts[v1].poly_nr == SF_POLY_UNSET && self.verts[v2].poly_nr == poly {
                                self.verts[v1].poly_nr = poly;
                                self.edges[eed].poly_nr = poly;
                                ok = true;
                            } else if self.verts[v2].poly_nr == SF_POLY_UNSET && self.verts[v1].poly_nr == poly {
                                self.verts[v2].poly_nr = poly;
                                self.edges[eed].poly_nr = poly;
                                ok = true;
                            } else if self.edges[eed].poly_nr == SF_POLY_UNSET && self.verts[v1].poly_nr == poly && self.verts[v2].poly_nr == poly {
                                self.edges[eed].poly_nr = poly;
                                ok = true;
                            }
                            eed = if fwd { self.edges[eed].next } else { self.edges[eed].prev };
                        }
                    }
                    poly = poly.wrapping_add(1);
                }
                v = self.verts[v].next;
            }
        } else if poly != 0 {
            let mut v = self.vbase.first;
            while v != NIL {
                self.verts[v].xy = mul_v2_m3v3(&mat_2d, self.verts[v].co);
                v = self.verts[v].next;
            }
        } else {
            poly = 1;
            let mut v = self.vbase.first;
            while v != NIL {
                self.verts[v].xy = mul_v2_m3v3(&mat_2d, self.verts[v].co);
                self.verts[v].poly_nr = 0;
                v = self.verts[v].next;
            }
            let mut e = self.ebase.first;
            while e != NIL {
                self.edges[e].poly_nr = 0;
                e = self.edges[e].next;
            }
        }

        /* STEP 2: remove loose edges and strings of edges */
        if flag & CALC_LOOSE != 0 {
            let mut e = self.ebase.first;
            while e != NIL {
                let (v1, v2) = (self.edges[e].v1, self.edges[e].v2);
                let c1 = self.verts[v1].edge_count;
                self.verts[v1].edge_count = c1.wrapping_add(1);
                if c1 > 250 {
                    return 0;
                }
                let c2 = self.verts[v2].edge_count;
                self.verts[v2].edge_count = c2.wrapping_add(1);
                if c2 > 250 {
                    return 0;
                }
                e = self.edges[e].next;
            }
            self.testvertexnearedge();
            let mut ok = true;
            let mut toggle = 0u32;
            while ok {
                ok = false;
                toggle += 1;
                let mut e = if toggle & 1 != 0 { self.ebase.first } else { self.ebase.last };
                while e != NIL {
                    let e_next = if toggle & 1 != 0 { self.edges[e].next } else { self.edges[e].prev };
                    let (v1, v2) = (self.edges[e].v1, self.edges[e].v2);
                    if self.verts[v1].edge_count == 1 {
                        self.verts[v2].edge_count = self.verts[v2].edge_count.wrapping_sub(1);
                        remlink(&mut self.vbase, &mut self.verts, v1);
                        remlink(&mut self.ebase, &mut self.edges, e);
                        ok = true;
                    } else if self.verts[v2].edge_count == 1 {
                        self.verts[v1].edge_count = self.verts[v1].edge_count.wrapping_sub(1);
                        remlink(&mut self.vbase, &mut self.verts, v2);
                        remlink(&mut self.ebase, &mut self.edges, e);
                        ok = true;
                    }
                    e = e_next;
                }
            }
            if self.ebase.first == NIL {
                return 0;
            }
        } else {
            let mut e = self.ebase.first;
            while e != NIL {
                let (v1, v2) = (self.edges[e].v1, self.edges[e].v2);
                self.verts[v1].edge_count = self.verts[v1].edge_count.wrapping_add(1);
                self.verts[v2].edge_count = self.verts[v2].edge_count.wrapping_add(1);
                e = self.edges[e].next;
            }
        }

        /* STEP 3: MAKE POLYFILL STRUCT */
        let mut pflist: Vec<PolyFill> =
            (0..poly).map(|a| PolyFill { edges: 0, verts: 0, min_xy: [1.0e20, 1.0e20], max_xy: [-1.0e20, -1.0e20], nr: a, f: SF_POLY_NEW }).collect();
        let mut e = self.ebase.first;
        while e != NIL {
            pflist[self.edges[e].poly_nr as usize].edges += 1;
            e = self.edges[e].next;
        }
        let mut v = self.vbase.first;
        while v != NIL {
            let vt = &self.verts[v];
            let p = &mut pflist[vt.poly_nr as usize];
            p.verts += 1;
            p.min_xy[0] = if p.min_xy[0] < vt.xy[0] { p.min_xy[0] } else { vt.xy[0] };
            p.min_xy[1] = if p.min_xy[1] < vt.xy[1] { p.min_xy[1] } else { vt.xy[1] };
            p.max_xy[0] = if p.max_xy[0] > vt.xy[0] { p.max_xy[0] } else { vt.xy[0] };
            p.max_xy[1] = if p.max_xy[1] > vt.xy[1] { p.max_xy[1] } else { vt.xy[1] };
            if vt.edge_count > 2 {
                p.f = SF_POLY_VALID;
            }
            v = self.verts[v].next;
        }

        /* STEP 4: FIND HOLES OR BOUNDS, JOIN THEM */
        if flag & CALC_HOLES != 0 && poly > 1 {
            let mut target_map: Vec<usize> = (0..poly as usize).collect();
            for a in 0..poly as usize {
                if target_map[a] != a {
                    continue;
                }
                fill_target_map_recursive(&pflist, a, a, &mut target_map);
            }
            for a in 0..poly as usize {
                if target_map[a] != a {
                    self.merge_polys_simp(&mut pflist, target_map[a], a);
                }
            }
        }

        /* STEP 5: MAKE TRIANGLES */
        let mut tempve = self.vbase;
        let mut temped = self.ebase;
        self.vbase = List::EMPTY;
        self.ebase = List::EMPTY;
        let mut totfaces = 0u32;
        for a in 0..poly as usize {
            if pflist[a].edges > 1 {
                let nr = pflist[a].nr;
                self.splitlist(&mut tempve, &mut temped, nr);
                totfaces += self.scanfill(&pflist[a], flag);
            }
        }
        movelisttolist(&mut self.vbase, &mut tempve, &mut self.verts);
        movelisttolist(&mut self.ebase, &mut temped, &mut self.edges);
        totfaces
    }
}

trait MinMaxStd {
    fn max_std(self, o: f32) -> f32;
    fn min_std(self, o: f32) -> f32;
}

impl MinMaxStd for f32 {
    /// `std::max(a, b)`: `(a < b) ? b : a`.
    fn max_std(self, o: f32) -> f32 {
        if self < o { o } else { self }
    }
    /// `std::min(a, b)`: `(b < a) ? b : a`.
    fn min_std(self, o: f32) -> f32 {
        if o < self { o } else { self }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn square_with_loose_edge() {
        let mut sf = ScanFill::new();
        let p = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0], [2.0, 2.0, 0.0]];
        let v: Vec<usize> = p.iter().map(|&c| sf.vert_add(c)).collect();
        for i in 0..4 {
            sf.edge_add(v[i], v[(i + 1) % 4]);
        }
        sf.edge_add(v[2], v[4]);
        let n = sf.calc_ex(CALC_HOLES | CALC_POLYS | CALC_LOOSE, Some([0.0, 0.0, 1.0]));
        assert_eq!(n, 2);
    }
}
