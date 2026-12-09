//! Port of `BLI_scanfill_calc_ex` (Blender 5.2, `blenlib/intern/scanfill.cc`) and of its curve caller
//! `displist_fill_scanfill` (`blenkernel/intern/displist.cc`): the sweep-line fill that Blender uses for
//! curves with `fill_solver = 'SWEEP_LINE'` (the DNA default, also for SVG imports).
//!
//! The C code keeps vertices and edges in linked lists and moves edges between lists. This port keeps
//! the same lists with index links (`Links`), so the iteration order and the results are the same.
//! Only the flags of the curve caller are ported: REMOVE_DOUBLES | POLYS | HOLES (no LOOSE, no
//! SELF_ISECT), with the precomputed `poly_nr` of each curve polygon.

const SF_VERT_NEW: u8 = 0;
const SF_VERT_AVAILABLE: u8 = 1;
const SF_VERT_ZERO_LEN: u8 = 2;
const SF_EDGE_NEW: u8 = 0;
const SF_EDGE_INTERNAL: u8 = 2;
const SF_POLY_NEW: u8 = 0;
const SF_POLY_VALID: u8 = 1;
const SF_POLY_UNSET: u16 = u16::MAX;

pub const CALC_REMOVE_DOUBLES: i32 = 1 << 1;
pub const CALC_POLYS: i32 = 1 << 2;
pub const CALC_HOLES: i32 = 1 << 3;

const NONE: usize = usize::MAX;

#[derive(Clone, Copy, Default, Debug)]
struct L {
    first: Option<usize>,
    last: Option<usize>,
}

/// `next`/`prev` links of a set of list items (BLI_listbase semantics: `remlink` keeps the links of the
/// removed item).
#[derive(Default)]
struct Links {
    next: Vec<Option<usize>>,
    prev: Vec<Option<usize>>,
}

impl Links {
    fn push(&mut self) {
        self.next.push(None);
        self.prev.push(None);
    }
    fn addtail(&mut self, l: &mut L, x: usize) {
        self.next[x] = None;
        self.prev[x] = l.last;
        if let Some(t) = l.last {
            self.next[t] = Some(x);
        }
        if l.first.is_none() {
            l.first = Some(x);
        }
        l.last = Some(x);
    }
    fn remlink(&mut self, l: &mut L, x: usize) {
        if let Some(n) = self.next[x] {
            self.prev[n] = self.prev[x];
        }
        if let Some(p) = self.prev[x] {
            self.next[p] = self.next[x];
        }
        if l.last == Some(x) {
            l.last = self.prev[x];
        }
        if l.first == Some(x) {
            l.first = self.next[x];
        }
    }
    fn insertbefore(&mut self, l: &mut L, nextlink: Option<usize>, new: usize) {
        if l.first.is_none() {
            l.first = Some(new);
            l.last = Some(new);
            return;
        }
        match nextlink {
            None => {
                self.prev[new] = l.last;
                self.next[new] = None;
                self.next[l.last.unwrap()] = Some(new);
                l.last = Some(new);
            }
            Some(nx) => {
                if l.first == Some(nx) {
                    l.first = Some(new);
                }
                self.next[new] = Some(nx);
                self.prev[new] = self.prev[nx];
                self.prev[nx] = Some(new);
                if let Some(p) = self.prev[new] {
                    self.next[p] = Some(new);
                }
            }
        }
    }
    /// `BLI_movelisttolist`: append `src` to `dst`, then clear `src`.
    fn movelist(&mut self, dst: &mut L, src: &mut L) {
        if src.first.is_none() {
            return;
        }
        if dst.first.is_none() {
            *dst = *src;
        } else {
            self.next[dst.last.unwrap()] = src.first;
            self.prev[src.first.unwrap()] = dst.last;
            dst.last = src.last;
        }
        *src = L::default();
    }
    /// The items in order. The loops below change only the current item, so a copy of the order is the
    /// same as the `items_mutable()` / range-for iteration of the C code.
    fn items(&self, l: &L) -> Vec<usize> {
        let mut out = Vec::new();
        let mut c = l.first;
        while let Some(x) = c {
            out.push(x);
            c = self.next[x];
        }
        out
    }
}

#[derive(Clone, Copy, Debug)]
struct Vert {
    co: [f32; 3],
    xy: [f32; 2],
    poly_nr: u16,
    edge_count: u8,
    f: u8,
    tmp_v: usize,
}

#[derive(Clone, Copy, Debug)]
struct Edge {
    v1: usize,
    v2: usize,
    poly_nr: u16,
    f: u8,
}

#[derive(Clone, Copy, Debug)]
struct PolyFill {
    edges: u32,
    verts: u32,
    min_xy: [f32; 2],
    max_xy: [f32; 2],
    nr: u16,
    f: u8,
}

#[derive(Clone, Copy, Debug)]
struct ScLink {
    vert: usize,
    list: L,
}

struct Ctx {
    v: Vec<Vert>,
    vl: Links,
    e: Vec<Edge>,
    el: Links,
    verts: L,
    edges: L,
    faces: Vec<[usize; 3]>,
    poly_nr: u16,
}

fn vergscdata(v: &[Vert], a: usize, b: usize) -> i32 {
    let (x1, x2) = (v[a].xy, v[b].xy);
    if x1[1] < x2[1] {
        return 1;
    }
    if x1[1] > x2[1] {
        return -1;
    }
    if x1[0] > x2[0] {
        return 1;
    }
    if x1[0] < x2[0] {
        return -1;
    }
    0
}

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
    if d > 1.0e-35f32 {
        let d = d.sqrt();
        let f = 1.0f32 / d;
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

impl Ctx {
    fn new() -> Ctx {
        Ctx { v: vec![], vl: Links::default(), e: vec![], el: Links::default(), verts: L::default(), edges: L::default(), faces: vec![], poly_nr: SF_POLY_UNSET }
    }

    fn vert_add(&mut self, co: [f32; 3]) -> usize {
        self.v.push(Vert { co, xy: [0.0; 2], poly_nr: self.poly_nr, edge_count: 0, f: SF_VERT_NEW, tmp_v: NONE });
        self.vl.push();
        let i = self.v.len() - 1;
        let mut l = self.verts;
        self.vl.addtail(&mut l, i);
        self.verts = l;
        i
    }

    /// `BLI_scanfill_edge_add`: the new edge is at the tail of `filledgebase`.
    fn edge_add(&mut self, v1: usize, v2: usize) -> usize {
        self.e.push(Edge { v1, v2, poly_nr: self.poly_nr, f: SF_EDGE_NEW });
        self.el.push();
        let i = self.e.len() - 1;
        let mut l = self.edges;
        self.el.addtail(&mut l, i);
        self.edges = l;
        i
    }

    fn addedgetoscanvert(&mut self, sc: &mut ScLink, eed: usize) -> bool {
        if sc.list.first.is_none() {
            sc.list.first = Some(eed);
            sc.list.last = Some(eed);
            self.el.prev[eed] = None;
            self.el.next[eed] = None;
            return true;
        }
        let e = self.e[eed];
        let x = self.v[e.v1].xy[0];
        let y = self.v[e.v1].xy[1];
        let mut fac1 = self.v[e.v2].xy[1] - y;
        if fac1 == 0.0 {
            fac1 = 1.0e10f32 * (self.v[e.v2].xy[0] - x);
        } else {
            fac1 = (x - self.v[e.v2].xy[0]) / fac1;
        }
        let mut ed = sc.list.first;
        while let Some(d) = ed {
            if self.e[d].v2 == e.v2 {
                return false;
            }
            let dv2 = self.v[self.e[d].v2].xy;
            let mut fac = dv2[1] - y;
            if fac == 0.0 {
                fac = 1.0e10f32 * (dv2[0] - x);
            } else {
                fac = (x - dv2[0]) / fac;
            }
            if fac > fac1 {
                break;
            }
            ed = self.el.next[d];
        }
        match ed {
            Some(d) => self.el.insertbefore(&mut sc.list, Some(d), eed),
            None => self.el.addtail(&mut sc.list, eed),
        }
        true
    }

    /// `addedgetoscanlist`: `Some(index)` of the scan vertex when the edge exists already.
    fn addedgetoscanlist(&mut self, scdata: &mut [ScLink], eed: usize, len: usize) -> Option<usize> {
        let (a, b) = (self.e[eed].v1, self.e[eed].v2);
        let (va, vb) = (self.v[a].xy, self.v[b].xy);
        if va[1] == vb[1] {
            if va[0] > vb[0] {
                self.e[eed].v1 = b;
                self.e[eed].v2 = a;
            }
        } else if va[1] < vb[1] {
            self.e[eed].v1 = b;
            self.e[eed].v2 = a;
        }
        // glibc bsearch
        let key = self.e[eed].v1;
        let (mut l, mut u) = (0usize, len);
        let mut found = None;
        while l < u {
            let idx = (l + u) / 2;
            let c = vergscdata(&self.v, key, scdata[idx].vert);
            if c < 0 {
                u = idx;
            } else if c > 0 {
                l = idx + 1;
            } else {
                found = Some(idx);
                break;
            }
        }
        let sc = found?;
        let mut s = scdata[sc];
        let added = self.addedgetoscanvert(&mut s, eed);
        scdata[sc] = s;
        if !added {
            return Some(sc);
        }
        None
    }

    fn splitlist(&mut self, tempve: &mut L, temped: &mut L, nr: u16) {
        let mut fv = self.verts;
        self.vl.movelist(tempve, &mut fv);
        self.verts = fv;
        let mut fe = self.edges;
        self.el.movelist(temped, &mut fe);
        self.edges = fe;
        for eve in self.vl.items(tempve) {
            if self.v[eve].poly_nr == nr {
                self.vl.remlink(tempve, eve);
                let mut l = self.verts;
                self.vl.addtail(&mut l, eve);
                self.verts = l;
            }
        }
        for eed in self.el.items(temped) {
            if self.e[eed].poly_nr == nr {
                self.el.remlink(temped, eed);
                let mut l = self.edges;
                self.el.addtail(&mut l, eed);
                self.edges = l;
            }
        }
    }

    fn rem_edge_global(&mut self, x: usize) {
        let mut l = self.edges;
        self.el.remlink(&mut l, x);
        self.edges = l;
    }
    fn add_edge_global(&mut self, x: usize) {
        let mut l = self.edges;
        self.el.addtail(&mut l, x);
        self.edges = l;
    }

    fn scanfill(&mut self, pf: &PolyFill, flag: i32) -> u32 {
        let nr = pf.nr;
        let mut twoconnected = false;

        // STEP 0: remove zero sized edges
        if flag & CALC_REMOVE_DOUBLES != 0 {
            for eed in self.el.items(&self.edges) {
                let Edge { v1, v2, .. } = self.e[eed];
                if self.v[v1].xy == self.v[v2].xy {
                    if self.v[v1].f == SF_VERT_ZERO_LEN && self.v[v2].f != SF_VERT_ZERO_LEN {
                        self.v[v2].f = SF_VERT_ZERO_LEN;
                        self.v[v2].tmp_v = self.v[v1].tmp_v;
                    } else if self.v[v2].f == SF_VERT_ZERO_LEN && self.v[v1].f != SF_VERT_ZERO_LEN {
                        self.v[v1].f = SF_VERT_ZERO_LEN;
                        self.v[v1].tmp_v = self.v[v2].tmp_v;
                    } else if self.v[v2].f == SF_VERT_ZERO_LEN && self.v[v1].f == SF_VERT_ZERO_LEN {
                        self.v[v1].tmp_v = self.v[v2].tmp_v;
                    } else {
                        self.v[v2].f = SF_VERT_ZERO_LEN;
                        self.v[v2].tmp_v = v1;
                    }
                }
            }
        }

        // STEP 1: sorted scan vertex list
        let mut scdata: Vec<ScLink> = Vec::with_capacity(pf.verts as usize);
        for eve in self.vl.items(&self.verts) {
            if self.v[eve].poly_nr == nr && self.v[eve].f != SF_VERT_ZERO_LEN {
                self.v[eve].f = SF_VERT_NEW;
                scdata.push(ScLink { vert: eve, list: L::default() });
            }
        }
        let verts = scdata.len();
        {
            let v = &self.v;
            // qsort: ties (two vertices at the same xy) are rare; a stable sort keeps the input order.
            scdata.sort_by(|a, b| vergscdata(v, a.vert, b.vert).cmp(&0));
        }

        for eed in self.el.items(&self.edges) {
            self.rem_edge_global(eed);
            if flag & CALC_REMOVE_DOUBLES != 0 {
                let e1 = self.e[eed].v1;
                if self.v[e1].f == SF_VERT_ZERO_LEN {
                    let v1 = e1;
                    while self.v[self.e[eed].v1].f == SF_VERT_ZERO_LEN && self.v[self.e[eed].v1].tmp_v != v1 && self.e[eed].v1 != self.v[self.e[eed].v1].tmp_v {
                        self.e[eed].v1 = self.v[self.e[eed].v1].tmp_v;
                    }
                }
                let e2 = self.e[eed].v2;
                if self.v[e2].f == SF_VERT_ZERO_LEN {
                    let v2 = e2;
                    while self.v[self.e[eed].v2].f == SF_VERT_ZERO_LEN && self.v[self.e[eed].v2].tmp_v != v2 && self.e[eed].v2 != self.v[self.e[eed].v2].tmp_v {
                        self.e[eed].v2 = self.v[self.e[eed].v2].tmp_v;
                    }
                }
            }
            if self.e[eed].v1 != self.e[eed].v2 {
                self.addedgetoscanlist(&mut scdata, eed, verts);
            }
        }

        // STEP 2: FILL LOOP
        if pf.f == SF_POLY_NEW {
            twoconnected = true;
        }
        let mut totface: u32 = 0;
        let maxface: u32 = if flag & CALC_HOLES != 0 { 2 * verts as u32 } else { (verts as u32).wrapping_sub(2) };

        let mut a = 0usize;
        while a < verts {
            // Set connect-flags.
            let mut ed1o = scdata[a].list.first;
            while let Some(ed1) = ed1o {
                let next = self.el.next[ed1];
                let (v1, v2) = (self.e[ed1].v1, self.e[ed1].v2);
                if self.v[v1].edge_count == 1 || self.v[v2].edge_count == 1 {
                    let mut l = scdata[a].list;
                    self.el.remlink(&mut l, ed1);
                    scdata[a].list = l;
                    self.add_edge_global(ed1);
                    if self.v[v1].edge_count > 1 {
                        self.v[v1].edge_count -= 1;
                    }
                    if self.v[v2].edge_count > 1 {
                        self.v[v2].edge_count -= 1;
                    }
                } else {
                    self.v[v2].f = SF_VERT_AVAILABLE;
                }
                ed1o = next;
            }
            while let Some(ed1) = scdata[a].list.first {
                let ed2 = self.el.next[ed1];
                if totface >= maxface {
                    a = verts;
                    break;
                }
                match ed2 {
                    None => {
                        scdata[a].list = L::default();
                        self.add_edge_global(ed1);
                        let (v1, v2) = (self.e[ed1].v1, self.e[ed1].v2);
                        self.v[v2].f = SF_VERT_NEW;
                        self.v[v1].edge_count = self.v[v1].edge_count.wrapping_sub(1);
                        self.v[v2].edge_count = self.v[v2].edge_count.wrapping_sub(1);
                    }
                    Some(ed2) => {
                        let mut best_sc: Option<usize> = None;
                        let mut angle_best_cos = -1.0f32;
                        let mut firsttime = false;
                        let v1 = self.e[ed1].v2;
                        let v2 = self.e[ed1].v1;
                        let v3 = self.e[ed2].v2;
                        if v1 == v2 || v2 == v3 {
                            break;
                        }
                        let (x1, x2, x3) = (self.v[v1].xy, self.v[v2].xy, self.v[v3].xy);
                        let miny = x1[1].min(x3[1]);
                        for b in a + 1..verts {
                            let sv = scdata[b].vert;
                            if self.v[sv].f == SF_VERT_NEW {
                                let p = self.v[sv].xy;
                                if p[1] <= miny {
                                    break;
                                }
                                if testedgeside(x1, x2, p) && testedgeside(x2, x3, p) && testedgeside(x3, x1, p) {
                                    match best_sc {
                                        None => best_sc = Some(b),
                                        Some(bs) => {
                                            if !firsttime {
                                                angle_best_cos = cos_v2v2v2(x2, x1, self.v[scdata[bs].vert].xy);
                                                firsttime = true;
                                            }
                                            let angle_test_cos = cos_v2v2v2(x2, x1, p);
                                            if angle_test_cos > angle_best_cos {
                                                best_sc = Some(b);
                                                angle_best_cos = angle_test_cos;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        if let Some(bs) = best_sc {
                            let bv = scdata[bs].vert;
                            let ed3 = self.edge_add(v2, bv);
                            self.rem_edge_global(ed3);
                            let mut l = scdata[a].list;
                            self.el.insertbefore(&mut l, Some(ed2), ed3);
                            scdata[a].list = l;
                            self.v[bv].f = SF_VERT_AVAILABLE;
                            self.e[ed3].f = SF_EDGE_INTERNAL;
                            self.v[v2].edge_count = self.v[v2].edge_count.wrapping_add(1);
                            self.v[bv].edge_count = self.v[bv].edge_count.wrapping_add(1);
                        } else {
                            // new triangle
                            self.faces.push([v1, v2, v3]);
                            totface += 1;
                            let mut l = scdata[a].list;
                            self.el.remlink(&mut l, ed1);
                            scdata[a].list = l;
                            self.add_edge_global(ed1);
                            let (e1a, e1b) = (self.e[ed1].v1, self.e[ed1].v2);
                            self.v[e1b].f = SF_VERT_NEW;
                            self.v[e1a].edge_count = self.v[e1a].edge_count.wrapping_sub(1);
                            self.v[e1b].edge_count = self.v[e1b].edge_count.wrapping_sub(1);
                            if self.e[ed2].f == SF_EDGE_NEW && twoconnected {
                                let mut l = scdata[a].list;
                                self.el.remlink(&mut l, ed2);
                                scdata[a].list = l;
                                self.add_edge_global(ed2);
                                let (e2a, e2b) = (self.e[ed2].v1, self.e[ed2].v2);
                                self.v[e2b].f = SF_VERT_NEW;
                                self.v[e2a].edge_count = self.v[e2a].edge_count.wrapping_sub(1);
                                self.v[e2b].edge_count = self.v[e2b].edge_count.wrapping_sub(1);
                            }
                            // new edge
                            let ed3 = self.edge_add(v1, v3);
                            self.rem_edge_global(ed3);
                            self.e[ed3].f = SF_EDGE_INTERNAL;
                            self.v[v1].edge_count = self.v[v1].edge_count.wrapping_add(1);
                            self.v[v3].edge_count = self.v[v3].edge_count.wrapping_add(1);
                            if let Some(sc1) = self.addedgetoscanlist(&mut scdata, ed3, verts) {
                                // ed3 exists already: remove it if it is a boundary
                                let (a3, b3) = (self.e[ed3].v1, self.e[ed3].v2);
                                self.v[a3].edge_count = self.v[a3].edge_count.wrapping_sub(1);
                                self.v[b3].edge_count = self.v[b3].edge_count.wrapping_sub(1);
                                let mut c = scdata[sc1].list.first;
                                while let Some(x) = c {
                                    let (xa, xb) = (self.e[x].v1, self.e[x].v2);
                                    if (xa == v1 && xb == v3) || (xa == v3 && xb == v1) {
                                        if twoconnected {
                                            let mut l = scdata[sc1].list;
                                            self.el.remlink(&mut l, x);
                                            scdata[sc1].list = l;
                                            self.add_edge_global(x);
                                            self.v[xa].edge_count = self.v[xa].edge_count.wrapping_sub(1);
                                            self.v[xb].edge_count = self.v[xb].edge_count.wrapping_sub(1);
                                        }
                                        break;
                                    }
                                    c = self.el.next[x];
                                }
                            }
                        }
                    }
                }
                // test for loose edges
                let mut c = scdata[a].list.first;
                while let Some(x) = c {
                    let next = self.el.next[x];
                    let (xa, xb) = (self.e[x].v1, self.e[x].v2);
                    if self.v[xa].edge_count < 2 || self.v[xb].edge_count < 2 {
                        let mut l = scdata[a].list;
                        self.el.remlink(&mut l, x);
                        scdata[a].list = l;
                        self.add_edge_global(x);
                        if self.v[xa].edge_count > 1 {
                            self.v[xa].edge_count -= 1;
                        }
                        if self.v[xb].edge_count > 1 {
                            self.v[xb].edge_count -= 1;
                        }
                    }
                    c = next;
                }
            }
            a += 1;
        }
        totface
    }

    fn mergepolys_simp(&mut self, pfl: &mut [PolyFill], dst: usize, src: usize) {
        let (n1, n2) = (pfl[dst].nr, pfl[src].nr);
        for eve in self.vl.items(&self.verts) {
            if self.v[eve].poly_nr == n2 {
                self.v[eve].poly_nr = n1;
            }
        }
        for eed in self.el.items(&self.edges) {
            if self.e[eed].poly_nr == n2 {
                self.e[eed].poly_nr = n1;
            }
        }
        let p2 = pfl[src];
        let p1 = &mut pfl[dst];
        p1.verts += p2.verts;
        p1.edges += p2.edges;
        p1.max_xy[0] = p1.max_xy[0].max(p2.max_xy[0]);
        p1.max_xy[1] = p1.max_xy[1].max(p2.max_xy[1]);
        p1.min_xy[0] = p1.min_xy[0].min(p2.min_xy[0]);
        p1.min_xy[1] = p1.min_xy[1].min(p2.min_xy[1]);
        p1.f |= p2.f;
        pfl[src].verts = 0;
        pfl[src].edges = 0;
    }

    /// `BLI_scanfill_calc_ex` with `nor_proj`.
    fn calc_ex(&mut self, flag: i32, nor_proj: [f32; 3]) -> u32 {
        for eed in self.el.items(&self.edges) {
            let Edge { v1, v2, .. } = self.e[eed];
            self.v[v1].f = SF_VERT_AVAILABLE;
            self.v[v2].f = SF_VERT_AVAILABLE;
        }
        if !self.vl.items(&self.verts).iter().any(|&v| self.v[v].f == SF_VERT_AVAILABLE) {
            return 0;
        }
        let mut n = nor_proj;
        let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
        if len == 0.0 {
            return 0;
        }
        // normalize_v3
        let d = n[0] * n[0] + n[1] * n[1] + n[2] * n[2];
        if d > 1.0e-35f32 {
            let l = d.sqrt();
            let f = 1.0f32 / l;
            n = [n[0] * f, n[1] * f, n[2] * f];
        }
        let mat = axis_dominant_v3_to_m3_negate(n);

        let mut poly: u16 = 0;
        if self.poly_nr != SF_POLY_UNSET {
            poly = self.poly_nr.wrapping_add(1);
            self.poly_nr = SF_POLY_UNSET;
        }
        let project = |m: &[[f32; 3]; 3], co: [f32; 3]| -> [f32; 2] {
            [m[0][0] * co[0] + m[1][0] * co[1] + m[2][0] * co[2], m[0][1] * co[0] + m[1][1] * co[1] + m[2][1] * co[2]]
        };
        if flag & CALC_POLYS != 0 && poly == 0 {
            // Not used by the curve caller (it sets poly_nr for each polygon).
            unreachable!("scanfill: CALC_POLYS without poly_nr is not ported");
        } else if poly != 0 {
            for eve in self.vl.items(&self.verts) {
                self.v[eve].xy = project(&mat, self.v[eve].co);
            }
        } else {
            poly = 1;
            for eve in self.vl.items(&self.verts) {
                self.v[eve].xy = project(&mat, self.v[eve].co);
                self.v[eve].poly_nr = 0;
            }
            for eed in self.el.items(&self.edges) {
                self.e[eed].poly_nr = 0;
            }
        }
        // STEP 2: no LOOSE flag: count the edges of each vertex.
        for eed in self.el.items(&self.edges) {
            let Edge { v1, v2, .. } = self.e[eed];
            self.v[v1].edge_count = self.v[v1].edge_count.wrapping_add(1);
            self.v[v2].edge_count = self.v[v2].edge_count.wrapping_add(1);
        }
        // STEP 3: PolyFill
        let mut pfl: Vec<PolyFill> = (0..poly).map(|a| PolyFill { edges: 0, verts: 0, min_xy: [1.0e20; 2], max_xy: [-1.0e20; 2], nr: a, f: SF_POLY_NEW }).collect();
        for eed in self.el.items(&self.edges) {
            pfl[self.e[eed].poly_nr as usize].edges += 1;
        }
        for eve in self.vl.items(&self.verts) {
            let v = self.v[eve];
            let p = &mut pfl[v.poly_nr as usize];
            p.verts += 1;
            p.min_xy[0] = if p.min_xy[0] < v.xy[0] { p.min_xy[0] } else { v.xy[0] };
            p.min_xy[1] = if p.min_xy[1] < v.xy[1] { p.min_xy[1] } else { v.xy[1] };
            p.max_xy[0] = if p.max_xy[0] > v.xy[0] { p.max_xy[0] } else { v.xy[0] };
            p.max_xy[1] = if p.max_xy[1] > v.xy[1] { p.max_xy[1] } else { v.xy[1] };
            if v.edge_count > 2 {
                p.f = SF_POLY_VALID;
            }
        }
        // STEP 4: holes
        if flag & CALC_HOLES != 0 && poly > 1 {
            let mut target_map: Vec<u32> = (0..poly as u32).collect();
            for a in 0..poly as u32 {
                if target_map[a as usize] != a {
                    continue;
                }
                fill_target_map_recursive(&pfl, a, a, &mut target_map);
            }
            for a in 0..poly as usize {
                if target_map[a] != a as u32 {
                    self.mergepolys_simp(&mut pfl, target_map[a] as usize, a);
                }
            }
        }
        // STEP 5: triangles
        let mut tempve = self.verts;
        let mut temped = self.edges;
        self.verts = L::default();
        self.edges = L::default();
        let mut totfaces = 0;
        for a in 0..poly as usize {
            if pfl[a].edges > 1 {
                let pf = pfl[a];
                self.splitlist(&mut tempve, &mut temped, pf.nr);
                totfaces += self.scanfill(&pf, flag);
            }
        }
        let mut l = self.verts;
        self.vl.movelist(&mut l, &mut tempve);
        self.verts = l;
        let mut l = self.edges;
        self.el.movelist(&mut l, &mut temped);
        self.edges = l;
        totfaces
    }
}

fn boundisect(pf2: &PolyFill, pf1: &PolyFill) -> bool {
    if pf1.edges == 0 || pf2.edges == 0 {
        return false;
    }
    if pf2.max_xy[0] < pf1.min_xy[0] || pf2.max_xy[1] < pf1.min_xy[1] {
        return false;
    }
    if pf2.min_xy[0] > pf1.max_xy[0] || pf2.min_xy[1] > pf1.max_xy[1] {
        return false;
    }
    true
}

fn fill_target_map_recursive(pfl: &[PolyFill], target: u32, test: u32, map: &mut [u32]) {
    let pf_a = pfl[test as usize];
    for b in target + 1..pfl.len() as u32 {
        if map[b as usize] != b {
            continue;
        }
        if boundisect(&pf_a, &pfl[b as usize]) {
            map[b as usize] = target;
            fill_target_map_recursive(pfl, target, b, map);
        }
    }
}

/// `axis_dominant_v3_to_m3_negate` (with `ortho_basis_v3v3_v3`).
fn axis_dominant_v3_to_m3_negate(n: [f32; 3]) -> [[f32; 3]; 3] {
    let r2 = [-n[0], -n[1], -n[2]];
    let f = r2[0] * r2[0] + r2[1] * r2[1];
    let (r0, r1);
    if f > f32::EPSILON {
        let d = 1.0f32 / f.sqrt();
        let a = [r2[1] * d, -r2[0] * d, 0.0];
        r1 = [-r2[2] * a[1], r2[2] * a[0], r2[0] * a[1] - r2[1] * a[0]];
        r0 = a;
    } else {
        r0 = [if r2[2] < 0.0 { -1.0 } else { 1.0 }, 0.0, 0.0];
        r1 = [0.0, 1.0, 0.0];
    }
    let m = [r0, r1, r2];
    // transpose
    let mut t = [[0.0f32; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            t[i][j] = m[j][i];
        }
    }
    t
}

/// `displist_fill_scanfill` for the DL_POLY lists of one material (curve objects of the SVG importer have
/// one material and no characters). `flip_normal` = false, `normal_proj` = (0, 0, -1).
/// Returns the vertices (all `fillvertbase` vertices, in list order) and the triangles (`v1, v2, v3` of the
/// `ScanFillFace`, the DL_INDEX3 order); empty if there is no triangle.
pub fn displist_fill_scanfill(polys: &[Vec<[f32; 3]>]) -> (Vec<[f32; 3]>, Vec<[u32; 3]>) {
    let mut sf = Ctx::new();
    let mut totvert = 0;
    for p in polys {
        sf.poly_nr = sf.poly_nr.wrapping_add(1);
        let mut first = NONE;
        let mut last = NONE;
        for co in p {
            let v = sf.vert_add(*co);
            totvert += 1;
            if last == NONE {
                first = v;
            } else {
                sf.edge_add(last, v);
            }
            last = v;
        }
        if last != NONE && first != NONE {
            sf.edge_add(last, first);
        }
    }
    let n = sf.calc_ex(CALC_REMOVE_DOUBLES | CALC_POLYS | CALC_HOLES, [0.0, 0.0, -1.0]);
    if totvert == 0 || n == 0 {
        return (vec![], vec![]);
    }
    let order = sf.vl.items(&sf.verts);
    let mut index = vec![0u32; sf.v.len()];
    let mut verts = Vec::with_capacity(order.len());
    for (i, &v) in order.iter().enumerate() {
        index[v] = i as u32;
        verts.push(sf.v[v].co);
    }
    let tris = sf.faces.iter().map(|f| [index[f[0]], index[f[1]], index[f[2]]]).collect();
    (verts, tris)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn area(v: &[[f32; 3]], t: &[[u32; 3]]) -> f64 {
        t.iter()
            .map(|t| {
                let (a, b, c) = (v[t[0] as usize], v[t[1] as usize], v[t[2] as usize]);
                0.5 * (((b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])) as f64).abs()
            })
            .sum()
    }

    #[test]
    fn square_and_square_with_hole() {
        let sq = |x0: f32, y0: f32, s: f32, ccw: bool| -> Vec<[f32; 3]> {
            let mut p = vec![[x0, y0, 0.0], [x0 + s, y0, 0.0], [x0 + s, y0 + s, 0.0], [x0, y0 + s, 0.0]];
            if !ccw {
                p.reverse();
            }
            p
        };
        let (v, t) = displist_fill_scanfill(&[sq(0.0, 0.0, 1.0, true)]);
        assert_eq!(t.len(), 2);
        assert!((area(&v, &t) - 1.0).abs() < 1e-6);
        let (v, t) = displist_fill_scanfill(&[sq(0.0, 0.0, 3.0, true), sq(1.0, 1.0, 1.0, true)]);
        assert_eq!(v.len(), 8);
        assert!((area(&v, &t) - 8.0).abs() < 1e-5, "{}", area(&v, &t));
        // Two separate squares: both are filled.
        let (v, t) = displist_fill_scanfill(&[sq(0.0, 0.0, 1.0, true), sq(5.0, 0.0, 1.0, false)]);
        assert!((area(&v, &t) - 2.0).abs() < 1e-5);
    }
}
