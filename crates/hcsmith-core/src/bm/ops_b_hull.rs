//! `convex_hull` of lane M2-B: a port of `bmo_hull.cc` (Blender 5.2) and of the Bullet
//! `btConvexHullComputer` (extern/bullet2, Ole Kniemeyer, zlib license) that Blender calls through
//! `intern/rigidbody/rb_convex_hull_api.cpp` (`compute(coords, stride, count, 0, 0)`).
//!
//! The hull algorithm uses exact integer math, so the port gives the same faces in the same order.
//! Blender builds Bullet with `BT_USE_DOUBLE_PRECISION`: `btScalar` is `f64` here.
//! The shrink step is not ported (Blender calls it with `shrink = 0`).

use crate::bm::mesh::*;
use crate::bm::ops_a::{exec, NORMALS_CALC};
use super::ops_b_kernel::face_copy_shared;
use super::geom_slots;
use crate::bm::arg_bool;
use serde_json::{json, Value};
use std::collections::HashSet;

// ====================================================================== btConvexHullInternal

const NONE: u32 = u32::MAX;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct P32 {
    x: i32,
    y: i32,
    z: i32,
    index: i32,
}

type P64 = [i64; 3];

impl P32 {
    fn new(x: i32, y: i32, z: i32) -> P32 {
        P32 { x, y, z, index: -1 }
    }
    fn same(&self, b: &P32) -> bool {
        self.x == b.x && self.y == b.y && self.z == b.z
    }
    fn sub(&self, b: &P32) -> P32 {
        P32::new(self.x - b.x, self.y - b.y, self.z - b.z)
    }
    /// `Point32::cross(Point32)`: the products are `int32` in C++; the values are small (< 2^15).
    fn cross(&self, b: &P32) -> P64 {
        let (x, y, z) = (self.x as i64, self.y as i64, self.z as i64);
        [y * b.z as i64 - z * b.y as i64, z * b.x as i64 - x * b.z as i64, x * b.y as i64 - y * b.x as i64]
    }
    fn cross64(&self, b: &P64) -> P64 {
        let (x, y, z) = (self.x as i64, self.y as i64, self.z as i64);
        [y * b[2] - z * b[1], z * b[0] - x * b[2], x * b[1] - y * b[0]]
    }
    fn dot(&self, b: &P32) -> i64 {
        self.x as i64 * b.x as i64 + self.y as i64 * b.y as i64 + self.z as i64 * b.z as i64
    }
    fn dot64(&self, b: &P64) -> i64 {
        self.x as i64 * b[0] + self.y as i64 * b[1] + self.z as i64 * b[2]
    }
}

fn dot64(a: &P64, b: &P64) -> i64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[derive(Clone, Copy, Debug)]
struct Rational64 {
    num: u64,
    den: u64,
    sign: i32,
}

impl Rational64 {
    fn new(numerator: i64, denominator: i64) -> Rational64 {
        let (mut sign, num) = if numerator > 0 {
            (1, numerator as u64)
        } else if numerator < 0 {
            (-1, numerator.wrapping_neg() as u64)
        } else {
            (0, 0)
        };
        let den = if denominator > 0 {
            denominator as u64
        } else if denominator < 0 {
            sign = -sign;
            denominator.wrapping_neg() as u64
        } else {
            0
        };
        Rational64 { num, den, sign }
    }
    fn is_negative_infinity(&self) -> bool {
        self.sign < 0 && self.den == 0
    }
    fn is_nan(&self) -> bool {
        self.sign == 0 && self.den == 0
    }
    fn compare(&self, b: &Rational64) -> i32 {
        if self.sign != b.sign {
            return self.sign - b.sign;
        } else if self.sign == 0 {
            return 0;
        }
        let l = self.num as u128 * b.den as u128;
        let r = self.den as u128 * b.num as u128;
        let c = if l < r { -1 } else if l > r { 1 } else { 0 };
        self.sign * c
    }
}

#[derive(Clone, Copy)]
struct Vtx {
    next: u32,
    prev: u32,
    edges: u32,
    point: P32,
    copy: i32,
}

#[derive(Clone, Copy)]
struct Edg {
    next: u32,
    prev: u32,
    reverse: u32,
    target: u32,
    copy: i32,
}

#[derive(Clone, Copy)]
struct IHull {
    min_xy: u32,
    max_xy: u32,
    min_yx: u32,
    max_yx: u32,
}

impl IHull {
    fn empty() -> IHull {
        IHull { min_xy: NONE, max_xy: NONE, min_yx: NONE, max_yx: NONE }
    }
}

#[derive(PartialEq, Eq)]
enum Orientation {
    None,
    Clockwise,
    CounterClockwise,
}

struct Internal {
    v: Vec<Vtx>,
    e: Vec<Edg>,
    merge_stamp: i32,
    vertex_list: u32,
}

/// `pointCmp`.
fn point_cmp(p: &P32, q: &P32) -> bool {
    p.y < q.y || (p.y == q.y && (p.x < q.x || (p.x == q.x && p.z < q.z)))
}

/// `btAlignedObjectArray::quickSortInternal`.
fn quick_sort(a: &mut [P32], lo: i32, hi: i32) {
    let (mut i, mut j) = (lo, hi);
    let x = a[((lo + hi) / 2) as usize];
    loop {
        while point_cmp(&a[i as usize], &x) {
            i += 1;
        }
        while point_cmp(&x, &a[j as usize]) {
            j -= 1;
        }
        if i <= j {
            a.swap(i as usize, j as usize);
            i += 1;
            j -= 1;
        }
        if i > j {
            break;
        }
    }
    if lo < j {
        quick_sort(a, lo, j);
    }
    if i < hi {
        quick_sort(a, i, hi);
    }
}

impl Internal {
    fn pt(&self, v: u32) -> P32 {
        self.v[v as usize].point
    }
    fn ed(&self, e: u32) -> &Edg {
        &self.e[e as usize]
    }
    fn edm(&mut self, e: u32) -> &mut Edg {
        &mut self.e[e as usize]
    }
    fn vx(&mut self, v: u32) -> &mut Vtx {
        &mut self.v[v as usize]
    }
    fn link(&mut self, a: u32, n: u32) {
        self.edm(a).next = n;
        self.edm(n).prev = a;
    }
    /// `*e->target - *v`.
    fn tdiff(&self, e: u32, v: u32) -> P32 {
        self.pt(self.ed(e).target).sub(&self.pt(v))
    }

    fn new_edge_pair(&mut self, from: u32, to: u32) -> u32 {
        let e = self.e.len() as u32;
        let r = e + 1;
        let ms = self.merge_stamp;
        self.e.push(Edg { next: NONE, prev: NONE, reverse: r, target: to, copy: ms });
        self.e.push(Edg { next: NONE, prev: NONE, reverse: e, target: from, copy: ms });
        e
    }

    fn remove_edge_pair(&mut self, edge: u32) {
        let n = self.ed(edge).next;
        let r = self.ed(edge).reverse;
        if n != edge {
            let p = self.ed(edge).prev;
            self.edm(n).prev = p;
            self.edm(p).next = n;
            let t = self.ed(r).target;
            self.vx(t).edges = n;
        } else {
            let t = self.ed(r).target;
            self.vx(t).edges = NONE;
        }
        let n = self.ed(r).next;
        if n != r {
            let p = self.ed(r).prev;
            self.edm(n).prev = p;
            self.edm(p).next = n;
            let t = self.ed(edge).target;
            self.vx(t).edges = n;
        } else {
            let t = self.ed(edge).target;
            self.vx(t).edges = NONE;
        }
        // The pool frees the two edges; the port does not use them again.
        for x in [edge, r] {
            let d = self.edm(x);
            d.next = NONE;
            d.prev = NONE;
            d.reverse = NONE;
            d.target = NONE;
        }
    }

    fn merge_projection(&mut self, h0: &mut IHull, h1: &mut IHull) -> (bool, u32, u32) {
        let mut v0 = h0.max_yx;
        let mut v1 = h1.min_yx;
        if self.pt(v0).x == self.pt(v1).x && self.pt(v0).y == self.pt(v1).y {
            let v1p = self.v[v1 as usize].prev;
            if v1p == v1 {
                let c0 = v0;
                if self.v[v1 as usize].edges != NONE {
                    v1 = self.ed(self.v[v1 as usize].edges).target;
                }
                return (false, c0, v1);
            }
            let v1n = self.v[v1 as usize].next;
            self.vx(v1p).next = v1n;
            self.vx(v1n).prev = v1p;
            let (pn, pp) = (self.pt(v1n), self.pt(v1p));
            if v1 == h1.min_xy {
                if pn.x < pp.x || (pn.x == pp.x && pn.y < pp.y) {
                    h1.min_xy = v1n;
                } else {
                    h1.min_xy = v1p;
                }
            }
            if v1 == h1.max_xy {
                if pn.x > pp.x || (pn.x == pp.x && pn.y > pp.y) {
                    h1.max_xy = v1n;
                } else {
                    h1.max_xy = v1p;
                }
            }
        }

        v0 = h0.max_xy;
        v1 = h1.max_xy;
        let mut v00 = NONE;
        let mut v10 = NONE;
        let mut sign: i32 = 1;

        for side in 0..=1 {
            let mut dx = (self.pt(v1).x - self.pt(v0).x) * sign;
            if dx > 0 {
                loop {
                    let dy = self.pt(v1).y - self.pt(v0).y;
                    let w0 = if side == 1 { self.v[v0 as usize].next } else { self.v[v0 as usize].prev };
                    if w0 != v0 {
                        let dx0 = (self.pt(w0).x - self.pt(v0).x) * sign;
                        let dy0 = self.pt(w0).y - self.pt(v0).y;
                        if dy0 <= 0 && (dx0 == 0 || (dx0 < 0 && dy0 * dx <= dy * dx0)) {
                            v0 = w0;
                            dx = (self.pt(v1).x - self.pt(v0).x) * sign;
                            continue;
                        }
                    }
                    let w1 = if side == 1 { self.v[v1 as usize].next } else { self.v[v1 as usize].prev };
                    if w1 != v1 {
                        let dx1 = (self.pt(w1).x - self.pt(v1).x) * sign;
                        let dy1 = self.pt(w1).y - self.pt(v1).y;
                        let dxn = (self.pt(w1).x - self.pt(v0).x) * sign;
                        if dxn > 0 && dy1 < 0 && (dx1 == 0 || (dx1 < 0 && dy1 * dx < dy * dx1)) {
                            v1 = w1;
                            dx = dxn;
                            continue;
                        }
                    }
                    break;
                }
            } else if dx < 0 {
                loop {
                    let dy = self.pt(v1).y - self.pt(v0).y;
                    let w1 = if side == 1 { self.v[v1 as usize].prev } else { self.v[v1 as usize].next };
                    if w1 != v1 {
                        let dx1 = (self.pt(w1).x - self.pt(v1).x) * sign;
                        let dy1 = self.pt(w1).y - self.pt(v1).y;
                        if dy1 >= 0 && (dx1 == 0 || (dx1 < 0 && dy1 * dx <= dy * dx1)) {
                            v1 = w1;
                            dx = (self.pt(v1).x - self.pt(v0).x) * sign;
                            continue;
                        }
                    }
                    let w0 = if side == 1 { self.v[v0 as usize].prev } else { self.v[v0 as usize].next };
                    if w0 != v0 {
                        let dx0 = (self.pt(w0).x - self.pt(v0).x) * sign;
                        let dy0 = self.pt(w0).y - self.pt(v0).y;
                        let dxn = (self.pt(v1).x - self.pt(w0).x) * sign;
                        if dxn < 0 && dy0 > 0 && (dx0 == 0 || (dx0 < 0 && dy0 * dx < dy * dx0)) {
                            v0 = w0;
                            dx = dxn;
                            continue;
                        }
                    }
                    break;
                }
            } else {
                let x = self.pt(v0).x;
                let mut y0 = self.pt(v0).y;
                let mut w0 = v0;
                loop {
                    let t = if side == 1 { self.v[w0 as usize].next } else { self.v[w0 as usize].prev };
                    if t != v0 && self.pt(t).x == x && self.pt(t).y <= y0 {
                        w0 = t;
                        y0 = self.pt(t).y;
                    } else {
                        break;
                    }
                }
                v0 = w0;
                let mut y1 = self.pt(v1).y;
                let mut w1 = v1;
                loop {
                    let t = if side == 1 { self.v[w1 as usize].prev } else { self.v[w1 as usize].next };
                    if t != v1 && self.pt(t).x == x && self.pt(t).y >= y1 {
                        w1 = t;
                        y1 = self.pt(t).y;
                    } else {
                        break;
                    }
                }
                v1 = w1;
            }

            if side == 0 {
                v00 = v0;
                v10 = v1;
                v0 = h0.min_xy;
                v1 = h1.min_xy;
                sign = -1;
            }
        }

        self.vx(v0).prev = v1;
        self.vx(v1).next = v0;
        self.vx(v00).next = v10;
        self.vx(v10).prev = v00;

        if self.pt(h1.min_xy).x < self.pt(h0.min_xy).x {
            h0.min_xy = h1.min_xy;
        }
        if self.pt(h1.max_xy).x >= self.pt(h0.max_xy).x {
            h0.max_xy = h1.max_xy;
        }
        h0.max_yx = h1.max_yx;
        (true, v00, v10)
    }

    fn compute_internal(&mut self, start: i32, end: i32) -> IHull {
        let n = end - start;
        match n {
            0 => return IHull::empty(),
            1 => {
                let v = start as u32;
                self.vx(v).edges = NONE;
                self.vx(v).next = v;
                self.vx(v).prev = v;
                return IHull { min_xy: v, max_xy: v, min_yx: v, max_yx: v };
            }
            2 => {
                let mut v = start as u32;
                let mut w = v + 1;
                if !self.pt(v).same(&self.pt(w)) {
                    let dx = self.pt(v).x - self.pt(w).x;
                    let dy = self.pt(v).y - self.pt(w).y;
                    let result;
                    if dx == 0 && dy == 0 {
                        if self.pt(v).z > self.pt(w).z {
                            std::mem::swap(&mut v, &mut w);
                        }
                        self.vx(v).next = v;
                        self.vx(v).prev = v;
                        result = IHull { min_xy: v, max_xy: v, min_yx: v, max_yx: v };
                    } else {
                        self.vx(v).next = w;
                        self.vx(v).prev = w;
                        self.vx(w).next = v;
                        self.vx(w).prev = v;
                        let (min_xy, max_xy) = if dx < 0 || (dx == 0 && dy < 0) { (v, w) } else { (w, v) };
                        let (min_yx, max_yx) = if dy < 0 || (dy == 0 && dx < 0) { (v, w) } else { (w, v) };
                        result = IHull { min_xy, max_xy, min_yx, max_yx };
                    }
                    let e = self.new_edge_pair(v, w);
                    self.link(e, e);
                    self.vx(v).edges = e;
                    let r = self.ed(e).reverse;
                    self.link(r, r);
                    self.vx(w).edges = r;
                    return result;
                }
                let v = start as u32;
                self.vx(v).edges = NONE;
                self.vx(v).next = v;
                self.vx(v).prev = v;
                return IHull { min_xy: v, max_xy: v, min_yx: v, max_yx: v };
            }
            _ => {}
        }
        let split0 = start + n / 2;
        let p = self.pt((split0 - 1) as u32);
        let mut split1 = split0;
        while split1 < end && self.pt(split1 as u32).same(&p) {
            split1 += 1;
        }
        let mut result = self.compute_internal(start, split0);
        let mut hull1 = self.compute_internal(split1, end);
        self.merge(&mut result, &mut hull1);
        result
    }

    fn get_orientation(&self, prev: u32, next: u32, s: &P32, t: &P32) -> Orientation {
        let (pd, nd) = (self.ed(prev), self.ed(next));
        if pd.next == next {
            if pd.prev == next {
                let n = t.cross(s);
                let nrt = self.ed(nd.reverse).target;
                let m = self.pt(pd.target).sub(&self.pt(nrt)).cross(&self.pt(nd.target).sub(&self.pt(nrt)));
                let dot = dot64(&n, &m);
                return if dot > 0 { Orientation::CounterClockwise } else { Orientation::Clockwise };
            }
            Orientation::CounterClockwise
        } else if pd.prev == next {
            Orientation::Clockwise
        } else {
            Orientation::None
        }
    }

    fn find_max_angle(&self, ccw: bool, start: u32, s: &P32, rxs: &P64, sxrxs: &P64, min_cot: &mut Rational64) -> u32 {
        let mut min_edge = NONE;
        let first = self.v[start as usize].edges;
        if first != NONE {
            let mut e = first;
            loop {
                if self.ed(e).copy > self.merge_stamp {
                    let t = self.tdiff(e, start);
                    let cot = Rational64::new(t.dot64(sxrxs), t.dot64(rxs));
                    if !cot.is_nan() {
                        if min_edge == NONE {
                            *min_cot = cot;
                            min_edge = e;
                        } else {
                            let cmp = cot.compare(min_cot);
                            if cmp < 0 {
                                *min_cot = cot;
                                min_edge = e;
                            } else if cmp == 0 && ccw == (self.get_orientation(min_edge, e, s, &t) == Orientation::CounterClockwise) {
                                min_edge = e;
                            }
                        }
                    }
                }
                e = self.ed(e).next;
                if e == first {
                    break;
                }
            }
        }
        min_edge
    }

    fn find_edge_for_coplanar_faces(&self, c0: u32, c1: u32, e0: &mut u32, e1: &mut u32, stop0: u32, stop1: u32) {
        let start0 = *e0;
        let start1 = *e1;
        let mut et0 = if start0 != NONE { self.pt(self.ed(start0).target) } else { self.pt(c0) };
        let mut et1 = if start1 != NONE { self.pt(self.ed(start1).target) } else { self.pt(c1) };
        let s = self.pt(c1).sub(&self.pt(c0));
        let se = if start0 != NONE { start0 } else { start1 };
        let normal = self.pt(self.ed(se).target).sub(&self.pt(c0)).cross(&s);
        let dist = self.pt(c0).dot64(&normal);
        let perp = s.cross64(&normal);

        let mut max_dot0 = et0.dot64(&perp);
        if *e0 != NONE {
            while self.ed(*e0).target != stop0 {
                let e = self.ed(self.ed(*e0).reverse).prev;
                let tp = self.pt(self.ed(e).target);
                if tp.dot64(&normal) < dist {
                    break;
                }
                if self.ed(e).copy == self.merge_stamp {
                    break;
                }
                let dot = tp.dot64(&perp);
                if dot <= max_dot0 {
                    break;
                }
                max_dot0 = dot;
                *e0 = e;
                et0 = tp;
            }
        }

        let mut max_dot1 = et1.dot64(&perp);
        if *e1 != NONE {
            while self.ed(*e1).target != stop1 {
                let e = self.ed(self.ed(*e1).reverse).next;
                let tp = self.pt(self.ed(e).target);
                if tp.dot64(&normal) < dist {
                    break;
                }
                if self.ed(e).copy == self.merge_stamp {
                    break;
                }
                let dot = tp.dot64(&perp);
                if dot <= max_dot1 {
                    break;
                }
                max_dot1 = dot;
                *e1 = e;
                et1 = tp;
            }
        }

        let mut dx = max_dot1 - max_dot0;
        if dx > 0 {
            loop {
                let dy = et1.sub(&et0).dot(&s);
                if *e0 != NONE && self.ed(*e0).target != stop0 {
                    let f0 = self.ed(self.ed(*e0).next).reverse;
                    if self.ed(f0).copy > self.merge_stamp {
                        let d = self.pt(self.ed(f0).target).sub(&et0);
                        let dx0 = d.dot64(&perp);
                        let dy0 = d.dot(&s);
                        let ok = if dx0 == 0 { dy0 < 0 } else { dx0 < 0 && Rational64::new(dy0, dx0).compare(&Rational64::new(dy, dx)) >= 0 };
                        if ok {
                            et0 = self.pt(self.ed(f0).target);
                            dx = et1.sub(&et0).dot64(&perp);
                            *e0 = if *e0 == start0 { NONE } else { f0 };
                            continue;
                        }
                    }
                }
                if *e1 != NONE && self.ed(*e1).target != stop1 {
                    let f1 = self.ed(self.ed(*e1).reverse).next;
                    if self.ed(f1).copy > self.merge_stamp {
                        let d1 = self.pt(self.ed(f1).target).sub(&et1);
                        if d1.dot64(&normal) == 0 {
                            let dx1 = d1.dot64(&perp);
                            let dy1 = d1.dot(&s);
                            let dxn = self.pt(self.ed(f1).target).sub(&et0).dot64(&perp);
                            let ok = dxn > 0 && if dx1 == 0 { dy1 < 0 } else { dx1 < 0 && Rational64::new(dy1, dx1).compare(&Rational64::new(dy, dx)) > 0 };
                            if ok {
                                *e1 = f1;
                                et1 = self.pt(self.ed(f1).target);
                                dx = dxn;
                                continue;
                            }
                        }
                    }
                }
                break;
            }
        } else if dx < 0 {
            loop {
                let dy = et1.sub(&et0).dot(&s);
                if *e1 != NONE && self.ed(*e1).target != stop1 {
                    let f1 = self.ed(self.ed(*e1).prev).reverse;
                    if self.ed(f1).copy > self.merge_stamp {
                        let d = self.pt(self.ed(f1).target).sub(&et1);
                        let dx1 = d.dot64(&perp);
                        let dy1 = d.dot(&s);
                        let ok = if dx1 == 0 { dy1 > 0 } else { dx1 < 0 && Rational64::new(dy1, dx1).compare(&Rational64::new(dy, dx)) <= 0 };
                        if ok {
                            et1 = self.pt(self.ed(f1).target);
                            dx = et1.sub(&et0).dot64(&perp);
                            *e1 = if *e1 == start1 { NONE } else { f1 };
                            continue;
                        }
                    }
                }
                if *e0 != NONE && self.ed(*e0).target != stop0 {
                    let f0 = self.ed(self.ed(*e0).reverse).prev;
                    if self.ed(f0).copy > self.merge_stamp {
                        let d0 = self.pt(self.ed(f0).target).sub(&et0);
                        if d0.dot64(&normal) == 0 {
                            let dx0 = d0.dot64(&perp);
                            let dy0 = d0.dot(&s);
                            let dxn = et1.sub(&self.pt(self.ed(f0).target)).dot64(&perp);
                            let ok = dxn < 0 && if dx0 == 0 { dy0 > 0 } else { dx0 < 0 && Rational64::new(dy0, dx0).compare(&Rational64::new(dy, dx)) < 0 };
                            if ok {
                                *e0 = f0;
                                et0 = self.pt(self.ed(f0).target);
                                dx = dxn;
                                continue;
                            }
                        }
                    }
                }
                break;
            }
        }
    }

    fn merge(&mut self, h0: &mut IHull, h1: &mut IHull) {
        if h1.max_xy == NONE {
            return;
        }
        if h0.max_xy == NONE {
            *h0 = *h1;
            return;
        }
        self.merge_stamp -= 1;

        let mut to_prev0 = NONE;
        let mut first_new0 = NONE;
        let mut pending_head0 = NONE;
        let mut pending_tail0 = NONE;
        let mut to_prev1 = NONE;
        let mut first_new1 = NONE;
        let mut pending_head1 = NONE;
        let mut pending_tail1 = NONE;
        let mut prev_point;

        let (projected, mut c0, mut c1) = self.merge_projection(h0, h1);
        if projected {
            let s = self.pt(c1).sub(&self.pt(c0));
            let down = P32::new(0, 0, -1);
            let normal = down.cross(&s);
            let t = s.cross64(&normal);

            let mut start0 = NONE;
            let first = self.v[c0 as usize].edges;
            if first != NONE {
                let mut e = first;
                loop {
                    let d = self.tdiff(e, c0);
                    let dot = d.dot64(&normal);
                    if dot == 0 && d.dot64(&t) > 0 && (start0 == NONE || self.get_orientation(start0, e, &s, &down) == Orientation::Clockwise) {
                        start0 = e;
                    }
                    e = self.ed(e).next;
                    if e == first {
                        break;
                    }
                }
            }
            let mut start1 = NONE;
            let first = self.v[c1 as usize].edges;
            if first != NONE {
                let mut e = first;
                loop {
                    let d = self.tdiff(e, c1);
                    let dot = d.dot64(&normal);
                    if dot == 0 && d.dot64(&t) > 0 && (start1 == NONE || self.get_orientation(start1, e, &s, &down) == Orientation::CounterClockwise) {
                        start1 = e;
                    }
                    e = self.ed(e).next;
                    if e == first {
                        break;
                    }
                }
            }
            if start0 != NONE || start1 != NONE {
                self.find_edge_for_coplanar_faces(c0, c1, &mut start0, &mut start1, NONE, NONE);
                if start0 != NONE {
                    c0 = self.ed(start0).target;
                }
                if start1 != NONE {
                    c1 = self.ed(start1).target;
                }
            }
            prev_point = self.pt(c1);
            prev_point.z += 1;
        } else {
            prev_point = self.pt(c1);
            prev_point.x += 1;
        }

        let first0 = c0;
        let first1 = c1;
        let mut first_run = true;

        loop {
            let s = self.pt(c1).sub(&self.pt(c0));
            let r = prev_point.sub(&self.pt(c0));
            let rxs = r.cross(&s);
            let sxrxs = s.cross64(&rxs);

            let mut min_cot0 = Rational64::new(0, 0);
            let min0 = self.find_max_angle(false, c0, &s, &rxs, &sxrxs, &mut min_cot0);
            let mut min_cot1 = Rational64::new(0, 0);
            let min1 = self.find_max_angle(true, c1, &s, &rxs, &sxrxs, &mut min_cot1);
            if min0 == NONE && min1 == NONE {
                let e = self.new_edge_pair(c0, c1);
                self.link(e, e);
                self.vx(c0).edges = e;
                let r = self.ed(e).reverse;
                self.link(r, r);
                self.vx(c1).edges = r;
                return;
            }
            let cmp = if min0 == NONE {
                1
            } else if min1 == NONE {
                -1
            } else {
                min_cot0.compare(&min_cot1)
            };
            if first_run || (if cmp >= 0 { !min_cot1.is_negative_infinity() } else { !min_cot0.is_negative_infinity() }) {
                let e = self.new_edge_pair(c0, c1);
                if pending_tail0 != NONE {
                    self.edm(pending_tail0).prev = e;
                } else {
                    pending_head0 = e;
                }
                self.edm(e).next = pending_tail0;
                pending_tail0 = e;

                let r = self.ed(e).reverse;
                if pending_tail1 != NONE {
                    self.edm(pending_tail1).next = r;
                } else {
                    pending_head1 = r;
                }
                self.edm(r).prev = pending_tail1;
                pending_tail1 = r;
            }

            let mut e0 = min0;
            let mut e1 = min1;
            if cmp == 0 {
                self.find_edge_for_coplanar_faces(c0, c1, &mut e0, &mut e1, NONE, NONE);
            }

            if cmp >= 0 && e1 != NONE {
                if to_prev1 != NONE {
                    let mut e = self.ed(to_prev1).next;
                    while e != min1 {
                        let n = self.ed(e).next;
                        self.remove_edge_pair(e);
                        e = n;
                    }
                }
                if pending_tail1 != NONE {
                    if to_prev1 != NONE {
                        self.link(to_prev1, pending_head1);
                    } else {
                        let p = self.ed(min1).prev;
                        self.link(p, pending_head1);
                        first_new1 = pending_head1;
                    }
                    self.link(pending_tail1, min1);
                    pending_head1 = NONE;
                    pending_tail1 = NONE;
                } else if to_prev1 == NONE {
                    first_new1 = min1;
                }
                prev_point = self.pt(c1);
                c1 = self.ed(e1).target;
                to_prev1 = self.ed(e1).reverse;
            }

            if cmp <= 0 && e0 != NONE {
                if to_prev0 != NONE {
                    let mut e = self.ed(to_prev0).prev;
                    while e != min0 {
                        let n = self.ed(e).prev;
                        self.remove_edge_pair(e);
                        e = n;
                    }
                }
                if pending_tail0 != NONE {
                    if to_prev0 != NONE {
                        self.link(pending_head0, to_prev0);
                    } else {
                        let nx = self.ed(min0).next;
                        self.link(pending_head0, nx);
                        first_new0 = pending_head0;
                    }
                    self.link(min0, pending_tail0);
                    pending_head0 = NONE;
                    pending_tail0 = NONE;
                } else if to_prev0 == NONE {
                    first_new0 = min0;
                }
                prev_point = self.pt(c0);
                c0 = self.ed(e0).target;
                to_prev0 = self.ed(e0).reverse;
            }

            if c0 == first0 && c1 == first1 {
                if to_prev0 == NONE {
                    self.link(pending_head0, pending_tail0);
                    self.vx(c0).edges = pending_tail0;
                } else {
                    let mut e = self.ed(to_prev0).prev;
                    while e != first_new0 {
                        let n = self.ed(e).prev;
                        self.remove_edge_pair(e);
                        e = n;
                    }
                    if pending_tail0 != NONE {
                        self.link(pending_head0, to_prev0);
                        self.link(first_new0, pending_tail0);
                    }
                }
                if to_prev1 == NONE {
                    self.link(pending_tail1, pending_head1);
                    self.vx(c1).edges = pending_tail1;
                } else {
                    let mut e = self.ed(to_prev1).next;
                    while e != first_new1 {
                        let n = self.ed(e).next;
                        self.remove_edge_pair(e);
                        e = n;
                    }
                    if pending_tail1 != NONE {
                        self.link(to_prev1, pending_head1);
                        self.link(pending_tail1, first_new1);
                    }
                }
                return;
            }
            first_run = false;
        }
    }

    /// `btConvexHullInternal::compute` (float coordinates, `btScalar` = double).
    fn compute(coords: &[[f32; 3]]) -> Internal {
        let count = coords.len();
        let mut min = [1e30f64; 3];
        let mut max = [-1e30f64; 3];
        for c in coords {
            for k in 0..3 {
                let p = c[k] as f64;
                if p < min[k] {
                    min[k] = p;
                }
                if p > max[k] {
                    max[k] = p;
                }
            }
        }
        let mut s = [max[0] - min[0], max[1] - min[1], max[2] - min[2]];
        let max_axis = if s[0] < s[1] { if s[1] < s[2] { 2 } else { 1 } } else if s[0] < s[2] { 2 } else { 0 };
        let mut min_axis = if s[0] < s[1] { if s[0] < s[2] { 0 } else { 2 } } else if s[1] < s[2] { 1 } else { 2 };
        if min_axis == max_axis {
            min_axis = (max_axis + 1) % 3;
        }
        let med_axis = 3 - max_axis - min_axis;
        // btVector3::operator/= multiplies by the reciprocal.
        let inv = 1.0f64 / 10216.0f64;
        for k in 0..3 {
            s[k] *= inv;
        }
        if (med_axis + 1) % 3 != max_axis {
            for k in 0..3 {
                s[k] *= -1.0;
            }
        }
        for k in 0..3 {
            if s[k] != 0.0 {
                s[k] = 1.0 / s[k];
            }
        }
        let center = [(min[0] + max[0]) * 0.5, (min[1] + max[1]) * 0.5, (min[2] + max[2]) * 0.5];
        let mut points: Vec<P32> = coords
            .iter()
            .enumerate()
            .map(|(i, c)| {
                let p = [(c[0] as f64 - center[0]) * s[0], (c[1] as f64 - center[1]) * s[1], (c[2] as f64 - center[2]) * s[2]];
                P32 { x: p[med_axis] as i32, y: p[max_axis] as i32, z: p[min_axis] as i32, index: i as i32 }
            })
            .collect();
        if points.len() > 1 {
            let hi = points.len() as i32 - 1;
            quick_sort(&mut points, 0, hi);
        }
        let mut h = Internal {
            v: points.iter().map(|&p| Vtx { next: NONE, prev: NONE, edges: NONE, point: p, copy: -1 }).collect(),
            e: Vec::with_capacity(6 * count),
            merge_stamp: -3,
            vertex_list: NONE,
        };
        let hull = h.compute_internal(0, count as i32);
        h.vertex_list = hull.min_xy;
        h
    }
}

/// `btConvexHullComputer` result: per output vertex the input index, the edges
/// (`next`, `reverse` as offsets, `targetVertex`) and the first edge of each face.
struct ComputerOut {
    original_vertex_index: Vec<i32>,
    edges: Vec<(i32, i32, i32)>,
    faces: Vec<i32>,
}

fn vertex_copy(h: &mut Internal, v: u32, list: &mut Vec<u32>) -> i32 {
    let mut index = h.v[v as usize].copy;
    if index < 0 {
        index = list.len() as i32;
        h.v[v as usize].copy = index;
        list.push(v);
    }
    index
}

/// `btConvexHullComputer::compute(coords, false, stride, count, 0, 0)`.
fn computer_compute(coords: &[[f32; 3]]) -> ComputerOut {
    let mut out = ComputerOut { original_vertex_index: vec![], edges: vec![], faces: vec![] };
    if coords.is_empty() {
        return out;
    }
    let mut h = Internal::compute(coords);
    let mut old: Vec<u32> = Vec::new();
    let vl = h.vertex_list;
    vertex_copy(&mut h, vl, &mut old);
    let mut copied = 0usize;
    while copied < old.len() {
        let v = old[copied];
        out.original_vertex_index.push(h.v[v as usize].point.index);
        let first = h.v[v as usize].edges;
        if first != NONE {
            let mut first_copy = -1i32;
            let mut prev_copy = -1i32;
            let mut e = first;
            loop {
                if h.e[e as usize].copy < 0 {
                    let s = out.edges.len() as i32;
                    out.edges.push((0, 1, 0));
                    out.edges.push((0, -1, copied as i32));
                    h.e[e as usize].copy = s;
                    let r = h.e[e as usize].reverse;
                    h.e[r as usize].copy = s + 1;
                    let tgt = h.e[e as usize].target;
                    let tv = vertex_copy(&mut h, tgt, &mut old);
                    out.edges[s as usize].2 = tv;
                }
                let ec = h.e[e as usize].copy;
                if prev_copy >= 0 {
                    out.edges[ec as usize].0 = prev_copy - ec;
                } else {
                    first_copy = ec;
                }
                prev_copy = ec;
                e = h.e[e as usize].next;
                if e == first {
                    break;
                }
            }
            out.edges[first_copy as usize].0 = prev_copy - first_copy;
        }
        copied += 1;
    }
    for i in 0..copied {
        let v = old[i];
        let first = h.v[v as usize].edges;
        if first != NONE {
            let mut e = first;
            loop {
                if h.e[e as usize].copy >= 0 {
                    out.faces.push(h.e[e as usize].copy);
                    let mut f = e;
                    loop {
                        h.e[f as usize].copy = -1;
                        let r = h.e[f as usize].reverse;
                        f = h.e[r as usize].prev;
                        if f == e {
                            break;
                        }
                    }
                }
                e = h.e[e as usize].next;
                if e == first {
                    break;
                }
            }
        }
    }
    out
}

/// `plConvexHullGetFaceVertices`: the target vertices of the face edges
/// (`getNextEdgeOfFace` = `(this + reverse)->getNextEdgeOfVertex()`).
fn face_vertices(c: &ComputerOut, n: usize) -> Vec<i32> {
    let e_orig = c.faces[n];
    let mut e = e_orig;
    let mut out = Vec::new();
    loop {
        out.push(c.edges[e as usize].2);
        let r = e + c.edges[e as usize].1;
        e = r + c.edges[r as usize].0;
        if e == e_orig {
            break;
        }
    }
    out
}

/// The hull triangles of `coords` as triangle fans of the Bullet faces (`hull_from_bullet`),
/// as indices into `coords`.
pub fn hull_triangles(coords: &[[f32; 3]]) -> Vec<[u32; 3]> {
    let c = computer_compute(coords);
    let mut tris = Vec::new();
    for i in 0..c.faces.len() {
        let fvi = face_vertices(&c, i);
        if fvi.len() > 2 {
            let hv = |k: usize| c.original_vertex_index[fvi[k] as usize] as u32;
            for j in 2..fvi.len() {
                tris.push([hv(0), hv(j - 1), hv(j)]);
            }
        }
    }
    tris
}

// ====================================================================== bmo_hull.cc

const HULL_FLAG_INPUT: u16 = 1 << 0;
const HULL_FLAG_INTERIOR_ELE: u16 = 1 << 1;
const HULL_FLAG_OUTPUT_GEOM: u16 = 1 << 2;
const HULL_FLAG_DEL: u16 = 1 << 3;
const HULL_FLAG_HOLE: u16 = 1 << 4;

pub struct HullResult {
    pub geom: Vec<(char, u32)>,
    pub geom_interior: Vec<(char, u32)>,
    pub geom_unused: Vec<(char, u32)>,
    pub geom_holes: Vec<(char, u32)>,
}

fn ekey(a: u32, b: u32) -> (u32, u32) {
    if a > b {
        (b, a)
    } else {
        (a, b)
    }
}

/// `BM_face_select_set(bm, f, true)`.
fn face_select(bm: &mut BMesh, f: u32) {
    bm.f[f].hflag |= SELECT;
    for l in bm.face_loops(f) {
        let (v, e) = (bm.l[l].v, bm.l[l].e);
        bm.v[v].hflag |= SELECT;
        bm.e[e].hflag |= SELECT;
    }
}

/// Elements with the tool flag `fl`, in mesh order (`BMO_slot_buffer_from_enabled_flag`, BM_ALL_NOLOOP).
fn flagged(bm: &BMesh, fl: u16) -> Vec<(char, u32)> {
    let mut out: Vec<(char, u32)> = bm.verts().into_iter().filter(|&v| bm.vo_test(v, fl)).map(|v| ('v', v)).collect();
    out.extend(bm.edges().into_iter().filter(|&e| bm.eo_test(e, fl)).map(|e| ('e', e)));
    out.extend(bm.faces().into_iter().filter(|&f| bm.fo_test(f, fl)).map(|f| ('f', f)));
    out
}

/// `bmesh.ops.convex_hull(bm, input, use_existing_faces)` (`bmo_convex_hull_exec`).
pub fn convex_hull(bm: &mut BMesh, input: &[(char, u32)], use_existing_faces: bool) -> Result<HullResult, String> {
    let in_v: Vec<u32> = input.iter().filter(|g| g.0 == 'v').map(|g| g.1).collect();
    let in_e: Vec<u32> = input.iter().filter(|g| g.0 == 'e').map(|g| g.1).collect();
    let in_f: Vec<u32> = input.iter().filter(|g| g.0 == 'f').map(|g| g.1).collect();
    if in_v.len() < 3 {
        return Err("convex_hull: Requires at least three vertices".into());
    }
    Ok(exec(bm, NORMALS_CALC, |bm| {
        for &(k, s) in input {
            match k {
                'v' => bm.vo_enable(s, HULL_FLAG_INPUT | HULL_FLAG_INTERIOR_ELE),
                'e' => bm.eo_enable(s, HULL_FLAG_INPUT),
                'f' => bm.fo_enable(s, HULL_FLAG_INPUT),
                _ => {}
            }
        }

        // hull_from_bullet
        let coords: Vec<[f32; 3]> = in_v.iter().map(|&v| bm.v[v].co).collect();
        let mut tris: Vec<[u32; 3]> = hull_triangles(&coords).into_iter().map(|t| [in_v[t[0] as usize], in_v[t[1] as usize], in_v[t[2] as usize]]).collect();
        for t in &tris {
            for &v in t {
                bm.vo_disable(v, HULL_FLAG_INTERIOR_ELE);
            }
        }
        tris.shrink_to_fit();
        let mut skip = vec![false; tris.len()];

        // hull_final_edges
        let mut final_edges: HashSet<(u32, u32)> = HashSet::new();
        for t in &tris {
            for i in 0..3 {
                final_edges.insert(ekey(t[i], t[(i + 1) % 3]));
            }
        }
        let lookup = |bm: &BMesh, e: u32| final_edges.contains(&ekey(bm.e[e].v1, bm.e[e].v2));

        // hull_mark_interior_elements
        for &e in &in_e {
            if !lookup(bm, e) {
                bm.eo_enable(e, HULL_FLAG_INTERIOR_ELE);
            }
        }
        for &f in &in_f {
            bm.fo_enable(f, HULL_FLAG_INTERIOR_ELE);
        }

        if use_existing_faces {
            // hull_remove_overlapping
            for (ti, t) in tris.iter().enumerate() {
                for f in bm.vert_faces(t[0]) {
                    let f_on_hull = bm.face_edges(f).into_iter().all(|e| lookup(bm, e));
                    let fv = bm.face_verts(f);
                    if fv.contains(&t[1]) && fv.contains(&t[2]) && f_on_hull {
                        skip[ti] = true;
                        bm.fo_disable(f, HULL_FLAG_INTERIOR_ELE);
                        bm.fo_enable(f, HULL_FLAG_HOLE);
                    }
                }
            }
            // hull_tag_holes
            for &f in &in_f {
                if bm.fo_test(f, HULL_FLAG_HOLE) && bm.face_edges(f).into_iter().any(|e| bm.edge_is_boundary(e)) {
                    bm.fo_disable(f, HULL_FLAG_HOLE);
                }
            }
            for &e in &in_e {
                let faces = bm.edge_faces(e);
                let hole = faces.iter().all(|&f| bm.fo_test(f, HULL_FLAG_HOLE));
                if hole && !faces.is_empty() {
                    bm.eo_enable(e, HULL_FLAG_HOLE);
                }
            }
        }

        // hull_output_triangles
        for (ti, t) in tris.iter().enumerate() {
            if !skip[ti] {
                let edges = [bm.edge_create(t[0], t[1], None, true), bm.edge_create(t[1], t[2], None, true), bm.edge_create(t[2], t[0], None, true)];
                let mut f = bm.face_exists(t);
                if f != NIL {
                    bm.fo_enable(f, HULL_FLAG_OUTPUT_GEOM);
                    bm.fo_disable(f, HULL_FLAG_HOLE);
                    bm.fo_disable(f, HULL_FLAG_INTERIOR_ELE);
                } else {
                    let mut example = NIL;
                    for &e in &edges {
                        if example == NIL {
                            // hull_find_example_face
                            for ef in bm.edge_faces(e) {
                                if bm.fo_test(ef, HULL_FLAG_INPUT) || !bm.fo_test(ef, HULL_FLAG_OUTPUT_GEOM) {
                                    example = ef;
                                    break;
                                }
                            }
                        }
                    }
                    f = bm.face_create_verts(t, if example == NIL { None } else { Some(example) }, true, true);
                    face_copy_shared(bm, f, &|_, _| true);
                }
                bm.fo_enable(f, HULL_FLAG_OUTPUT_GEOM);
                face_select(bm, f);
                for &e in &edges {
                    bm.eo_enable(e, HULL_FLAG_OUTPUT_GEOM);
                }
            } else {
                for i in 0..3 {
                    let e = bm.edge_exists(t[i], t[(i + 1) % 3]);
                    if e != NIL && bm.eo_test(e, HULL_FLAG_INPUT) && !bm.eo_test(e, HULL_FLAG_HOLE) {
                        bm.eo_enable(e, HULL_FLAG_OUTPUT_GEOM);
                    }
                }
            }
            for &v in t {
                bm.vo_enable(v, HULL_FLAG_OUTPUT_GEOM);
            }
        }

        // hull_tag_unused
        for &v in &in_v {
            if bm.vo_test(v, HULL_FLAG_INTERIOR_ELE) {
                let mut del = !bm.vert_edges(v).into_iter().any(|e| !bm.eo_test(e, HULL_FLAG_INPUT));
                if bm.vert_faces(v).into_iter().any(|f| !bm.fo_test(f, HULL_FLAG_INPUT)) {
                    del = false;
                }
                if del {
                    bm.vo_enable(v, HULL_FLAG_DEL);
                }
            }
        }
        for &e in &in_e {
            if bm.eo_test(e, HULL_FLAG_INTERIOR_ELE) && !bm.edge_faces(e).into_iter().any(|f| !bm.fo_test(f, HULL_FLAG_INPUT)) {
                bm.eo_enable(e, HULL_FLAG_DEL);
            }
        }
        for &f in &in_f {
            if bm.fo_test(f, HULL_FLAG_INTERIOR_ELE) {
                bm.fo_enable(f, HULL_FLAG_DEL);
            }
        }

        HullResult {
            geom_interior: flagged(bm, HULL_FLAG_INTERIOR_ELE),
            geom_unused: flagged(bm, HULL_FLAG_DEL),
            geom_holes: flagged(bm, HULL_FLAG_HOLE),
            geom: flagged(bm, HULL_FLAG_OUTPUT_GEOM),
        }
    }))
}

fn out_geom(g: &[(char, u32)]) -> Value {
    Value::Array(g.iter().map(|&(k, s)| json!({ k.to_string(): s })).collect())
}

pub fn op_convex_hull(bm: &mut BMesh, args: &Value) -> Result<Value, String> {
    let input = geom_slots(bm, args, "input");
    let r = convex_hull(bm, &input, arg_bool(args, "use_existing_faces", false))?;
    Ok(json!({
        "geom": out_geom(&r.geom),
        "geom_interior": out_geom(&r.geom_interior),
        "geom_unused": out_geom(&r.geom_unused),
        "geom_holes": out_geom(&r.geom_holes),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hull_of_cube_corners_and_center() {
        let mut c = vec![];
        for x in [-1.0f32, 1.0] {
            for y in [-1.0f32, 1.0] {
                for z in [-1.0f32, 1.0] {
                    c.push([x, y, z]);
                }
            }
        }
        c.push([0.0, 0.0, 0.0]);
        let tris = hull_triangles(&c);
        assert_eq!(tris.len(), 12);
        assert!(tris.iter().all(|t| t.iter().all(|&i| i < 8)));
    }
}
