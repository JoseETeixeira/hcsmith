//! Small-step XPBD cloth (Macklin et al. 2016, 2019), a port of `build`, `tethers`, `tether`,
//! `substep`, `integrate`, `stretch`, `bending`, `pins`, `contact`, `velocities` and `clearance` of our
//! clothing studio `live-worker.js` (our code). Changes from the worker:
//! - Z-up world metres (the worker is Y-up); gravity is a vector.
//! - Rest lengths and rest dihedral angles come from a rest shape (the worker uses the flat 2D pattern,
//!   so its rest angle is always flat).
//! - Vertex mass = areal density x one third of the rest area of the adjacent triangles.
//! - Sewing: zero-length stretch constraints.
//! - Self-collision (new): vertex-vertex, spatial hash, skips 1-ring and sewn neighbours; the minimum
//!   distance never exceeds the rest distance of the pair (so a fine mesh does not inflate).

use crate::sdf::Sdf;
use glam::DVec3;
use std::collections::{HashMap, HashSet};

#[derive(Clone, Debug)]
pub struct XpbdSettings {
    pub substeps: u32,
    pub iterations: u32,
    /// Frames per second: one frame = 1/fps seconds.
    pub fps: f64,
    pub gravity: DVec3,
    /// Gravity grows from 0 to full in this time, seconds.
    pub gravity_ramp_s: f64,
    /// Velocity damping rate, 1/s (velocity x exp(-rate dt)).
    pub damping_per_s: f64,
    pub max_speed_m_s: f64,
    /// Contact distance from the collider surface, metres.
    pub contact_m: f64,
    /// A vertex deeper than this inside the collider at start is left free until it is outside.
    pub deep_m: f64,
    pub stretch_n_per_m: f64,
    pub bending_n_m: f64,
    /// Contact friction factor (worker: 0.5).
    pub friction: f64,
    pub areal_density_kg_m2: f64,
    pub self_collision: bool,
    pub self_distance_m: f64,
    /// Compliance of sewing constraints, m/N (0 = hard).
    pub sew_compliance: f64,
    pub tethers: bool,
    /// Stretch + frictionless contact passes after the contact pass (not in the worker).
    pub post_iterations: u32,
}

impl Default for XpbdSettings {
    fn default() -> Self {
        XpbdSettings {
            substeps: 10,
            iterations: 2,
            fps: 60.0,
            gravity: DVec3::new(0.0, 0.0, -9.81),
            gravity_ramp_s: 8.0 / 30.0,
            damping_per_s: 1.5,
            max_speed_m_s: 3.0,
            contact_m: 0.008,
            deep_m: 0.015,
            stretch_n_per_m: 5000.0,
            bending_n_m: 1e-5,
            friction: 0.5,
            areal_density_kg_m2: 0.2,
            self_collision: false,
            self_distance_m: 0.004,
            sew_compliance: 0.0,
            tethers: true,
            post_iterations: 1,
        }
    }
}

pub struct Xpbd {
    pub s: XpbdSettings,
    pub n: usize,
    pub x: Vec<DVec3>,
    prev: Vec<DVec3>,
    v: Vec<DVec3>,
    goal: Vec<DVec3>,
    rest: Vec<DVec3>,
    pin: Vec<f64>,
    pub w: Vec<f64>,
    pub mass: Vec<f64>,
    /// Stretch (and sewing) constraints: vertices, rest length, compliance.
    st: Vec<([u32; 2], f64, f64)>,
    /// Hinges: edge a-b, opposite c and d; rest angle; compliance.
    hinge: Vec<([u32; 4], f64, f64)>,
    teth: Vec<(u32, u32, f64)>,
    inside: Vec<bool>,
    touch: Vec<bool>,
    normal: Vec<DVec3>,
    excl: HashSet<(u32, u32)>,
    pub time: f64,
    pub self_contacts: usize,
}

fn key(a: u32, b: u32) -> (u32, u32) {
    if a < b { (a, b) } else { (b, a) }
}

/// Dihedral term of Mueller et al. 2007: returns (d = n1.n2, n1, n2, l1, l2) for edge p1-p2 and opposite p3, p4.
fn hinge_d(x: &[DVec3], h: [u32; 4]) -> Option<(f64, DVec3, DVec3, f64, f64, DVec3, DVec3, DVec3)> {
    let o = x[h[0] as usize];
    let p2 = x[h[1] as usize] - o;
    let p3 = x[h[2] as usize] - o;
    let p4 = x[h[3] as usize] - o;
    let n1 = p2.cross(p3);
    let n2 = p2.cross(p4);
    let (l1, l2) = (n1.length(), n2.length());
    if l1 < 1e-12 || l2 < 1e-12 {
        return None;
    }
    let (n1, n2) = (n1 / l1, n2 / l2);
    let d = n1.dot(n2).clamp(-1.0, 1.0);
    Some((d, n1, n2, l1, l2, p2, p3, p4))
}

impl Xpbd {
    /// `x`: start positions; `rest`: rest shape (same topology); `pin`: weights 0..1 (empty = none);
    /// `sew`: vertex pairs pulled together.
    pub fn new(x: Vec<DVec3>, rest: Vec<DVec3>, tris: &[[u32; 3]], pin: Vec<f64>, sew: &[[u32; 2]], s: XpbdSettings) -> Xpbd {
        let n = x.len();
        let pin = if pin.len() == n { pin } else { vec![0.0; n] };
        let mut mass = vec![0.0; n];
        let mut hinges: HashMap<(u32, u32), Vec<u32>> = HashMap::new();
        let mut order: Vec<(u32, u32)> = Vec::new();
        for t in tris {
            let a = (rest[t[1] as usize] - rest[t[0] as usize]).cross(rest[t[2] as usize] - rest[t[0] as usize]).length() / 2.0;
            for &v in t {
                mass[v as usize] += a / 3.0 * s.areal_density_kg_m2;
            }
            for j in 0..3 {
                let (a, b, c) = (t[j], t[(j + 1) % 3], t[(j + 2) % 3]);
                if a == b {
                    continue;
                }
                let k = key(a, b);
                let e = hinges.entry(k).or_insert_with(|| {
                    order.push(k);
                    vec![]
                });
                e.push(c);
            }
        }
        let w: Vec<f64> = (0..n).map(|i| if pin[i] >= 0.999 || !(mass[i] > 0.0) { 0.0 } else { 1.0 / mass[i] }).collect();
        let mut st = Vec::new();
        let mut excl = HashSet::new();
        let mut hinge = Vec::new();
        let kb = s.bending_n_m;
        for k in &order {
            let (a, b) = *k;
            let r = (rest[a as usize] - rest[b as usize]).length();
            st.push(([a, b], r, 1.0 / s.stretch_n_per_m));
            excl.insert(*k);
            let opp = &hinges[k];
            if opp.len() == 2 {
                let (c, d) = (opp[0], opp[1]);
                excl.insert(key(c, d));
                if w[a as usize] + w[b as usize] + w[c as usize] + w[d as usize] == 0.0 || kb <= 0.0 {
                    continue;
                }
                let h = [a, b, c, d];
                let area = (rest[b as usize] - rest[a as usize]).cross(rest[c as usize] - rest[a as usize]).length() / 2.0
                    + (rest[b as usize] - rest[a as usize]).cross(rest[d as usize] - rest[a as usize]).length() / 2.0;
                // Discrete shells stiffness (Grinspun et al. 2003): 3 B |e|^2 / (A1 + A2).
                let kk = 3.0 * kb * r * r / area.max(1e-9);
                let phi0 = hinge_d(&rest, h).map(|q| q.0.acos()).unwrap_or(std::f64::consts::PI);
                hinge.push((h, phi0, 1.0 / kk));
            }
        }
        let teth = if s.tethers { tethers(n, &st, &pin, &w) } else { vec![] };
        for p in sew {
            if p[0] != p[1] {
                st.push(([p[0], p[1]], 0.0, s.sew_compliance));
                excl.insert(key(p[0], p[1]));
            }
        }
        // 1-ring of sewn pairs: also skip the neighbours across a seam.
        let mut ring: HashMap<u32, Vec<u32>> = HashMap::new();
        for c in &st {
            ring.entry(c.0[0]).or_default().push(c.0[1]);
            ring.entry(c.0[1]).or_default().push(c.0[0]);
        }
        for p in sew {
            for &a in ring.get(&p[0]).map(|v| v.as_slice()).unwrap_or(&[]) {
                excl.insert(key(a, p[1]));
            }
            for &b in ring.get(&p[1]).map(|v| v.as_slice()).unwrap_or(&[]) {
                excl.insert(key(b, p[0]));
            }
        }
        let goal = x.clone();
        let mut me = Xpbd {
            prev: x.clone(),
            v: vec![DVec3::ZERO; n],
            goal,
            rest,
            pin,
            w,
            mass,
            st,
            hinge,
            teth,
            inside: vec![false; n],
            touch: vec![false; n],
            normal: vec![DVec3::ZERO; n],
            excl,
            time: 0.0,
            self_contacts: 0,
            n,
            x,
            s,
        };
        // A tether never pulls harder than the start shape already does.
        for t in me.teth.iter_mut() {
            t.2 = t.2.max((me.x[t.0 as usize] - me.x[t.1 as usize]).length());
        }
        me
    }

    pub fn counts(&self) -> (usize, usize, usize) {
        (self.st.len(), self.hinge.len(), self.teth.len())
    }

    /// Push vertices within the contact distance out of the collider; mark deep vertices as inside.
    pub fn clearance(&mut self, sdf: &Sdf) {
        for i in 0..self.n {
            let Some((d, g)) = sdf.sample(self.x[i]) else { continue };
            let r = self.s.contact_m;
            if d >= r {
                continue;
            }
            if d < -self.s.deep_m && self.w[i] != 0.0 {
                self.inside[i] = true;
                continue;
            }
            let gl = g.length();
            let gl = if gl > 0.0 { gl } else { 1.0 };
            self.x[i] += g / gl * (r - d);
        }
        self.prev.clone_from(&self.x);
    }

    /// One frame (1/fps seconds) of substeps.
    pub fn step_frame(&mut self, sdf: Option<&Sdf>) {
        let dt = 1.0 / self.s.fps / self.s.substeps as f64;
        self.self_contacts = 0;
        for _ in 0..self.s.substeps {
            self.time += dt;
            let g = if self.s.gravity_ramp_s > 0.0 { (self.time / self.s.gravity_ramp_s).min(1.0) } else { 1.0 };
            self.substep(dt, self.s.gravity * g, sdf);
        }
    }

    fn substep(&mut self, dt: f64, gravity: DVec3, sdf: Option<&Sdf>) {
        let dt2 = dt * dt;
        self.integrate(dt, gravity);
        for _ in 0..self.s.iterations {
            self.stretch(dt2);
        }
        self.bending(dt2);
        self.pins(dt2);
        self.tether();
        if self.s.self_collision {
            self.self_collide();
        }
        if let Some(sdf) = sdf {
            self.contact(sdf, true);
            // Contact moves vertices after the stretch pass: repeat stretch and frictionless contact so
            // that the cloth does not stay stretched over sharp collider edges.
            for _ in 0..self.s.post_iterations {
                self.stretch(dt2);
                self.contact(sdf, false);
            }
        }
        self.velocities(dt);
    }

    fn integrate(&mut self, dt: f64, gravity: DVec3) {
        let damp = (-self.s.damping_per_s * dt).exp();
        for i in 0..self.n {
            self.prev[i] = self.x[i];
            if self.w[i] == 0.0 {
                continue;
            }
            self.v[i] = (self.v[i] + gravity * dt) * damp;
            self.x[i] += self.v[i] * dt;
        }
    }

    fn stretch(&mut self, dt2: f64) {
        let x = &mut self.x;
        let w = &self.w;
        for &([a, b], rest, comp) in &self.st {
            let (a, b) = (a as usize, b as usize);
            let (wa, wb) = (w[a], w[b]);
            let ws = wa + wb;
            if ws == 0.0 {
                continue;
            }
            let dx = x[a] - x[b];
            let l = dx.length();
            if l < 1e-9 {
                continue;
            }
            let dl = -(l - rest) / (ws + comp / dt2) / l;
            x[a] += dx * (dl * wa);
            x[b] -= dx * (dl * wb);
        }
    }

    fn bending(&mut self, dt2: f64) {
        for hi in 0..self.hinge.len() {
            let (h, phi0, comp) = self.hinge[hi];
            let Some((d, n1, n2, l1, l2, p2, p3, p4)) = hinge_d(&self.x, h) else { continue };
            let c = d.acos() - phi0;
            let sq = (1.0 - d * d).sqrt();
            if sq < 1e-6 || c.abs() < 1e-7 {
                continue;
            }
            let q3 = (p2.cross(n2) + n1.cross(p2) * d) / l1;
            let q4 = (p2.cross(n1) + n2.cross(p2) * d) / l2;
            let q2 = -(p3.cross(n2) + n1.cross(p3) * d) / l1 - (p4.cross(n1) + n2.cross(p4) * d) / l2;
            let q1 = -q2 - q3 - q4;
            let ws = [self.w[h[0] as usize], self.w[h[1] as usize], self.w[h[2] as usize], self.w[h[3] as usize]];
            let q = [q1, q2, q3, q4];
            let sum = (0..4).map(|k| ws[k] * q[k].length_squared()).sum::<f64>() / (sq * sq);
            if sum < 1e-12 {
                continue;
            }
            let lambda = -c / (sum + comp / dt2);
            let f = lambda / sq;
            for k in 0..4 {
                self.x[h[k] as usize] += q[k] * (ws[k] * f);
            }
        }
    }

    fn pins(&mut self, dt2: f64) {
        for i in 0..self.n {
            let p = self.pin[i];
            if p <= 0.0 || self.w[i] == 0.0 {
                continue;
            }
            // A partial weight p is a goal spring with compliance (1-p)/p m/N.
            let alpha = (1.0 - p) / p / dt2;
            let f = self.w[i] / (self.w[i] + alpha);
            let d = self.goal[i] - self.x[i];
            self.x[i] += d * f;
        }
    }

    fn tether(&mut self) {
        for &(i, j, r) in &self.teth {
            let d = self.x[i as usize] - self.x[j as usize];
            let l = d.length();
            if l <= r {
                continue;
            }
            self.x[i as usize] += d * ((r - l) / l);
        }
    }

    fn contact(&mut self, sdf: &Sdf, friction: bool) {
        let r = self.s.contact_m;
        for i in 0..self.n {
            if self.w[i] == 0.0 {
                continue;
            }
            let Some((d, g)) = sdf.sample(self.x[i]) else { continue };
            if self.inside[i] {
                if d < -self.s.deep_m {
                    continue;
                }
                self.inside[i] = false;
            }
            if d >= r {
                continue;
            }
            let gl = g.length();
            let nrm = g / if gl > 0.0 { gl } else { 1.0 };
            let pen = r - d;
            self.x[i] += nrm * pen;
            self.touch[i] = true;
            self.normal[i] = nrm;
            let t = self.x[i] - self.prev[i];
            let s = t - nrm * t.dot(nrm);
            let sl = s.length();
            if friction && sl > 1e-12 {
                let k = (self.s.friction * pen / sl).min(1.0);
                self.x[i] -= s * k;
            }
        }
    }

    /// Vertex-vertex self-collision with a spatial hash (cell = distance).
    fn self_collide(&mut self) {
        let r = self.s.self_distance_m;
        if r <= 0.0 {
            return;
        }
        let inv = 1.0 / r;
        let cell = |p: DVec3| -> (i64, i64, i64) { ((p.x * inv).floor() as i64, (p.y * inv).floor() as i64, (p.z * inv).floor() as i64) };
        // Dense spatial hash (counting sort into a table of 2n buckets).
        let size = (2 * self.n).max(1);
        let hash = |c: (i64, i64, i64)| -> usize {
            let h = (c.0.wrapping_mul(92837111)) ^ (c.1.wrapping_mul(689287499)) ^ (c.2.wrapping_mul(283923481));
            (h.unsigned_abs() % size as u64) as usize
        };
        let mut start = vec![0u32; size + 1];
        let cells: Vec<(i64, i64, i64)> = self.x.iter().map(|p| cell(*p)).collect();
        for c in &cells {
            start[hash(*c)] += 1;
        }
        let mut acc = 0u32;
        for s in start.iter_mut() {
            acc += *s;
            *s = acc;
        }
        let mut entries = vec![0u32; self.n];
        for i in (0..self.n).rev() {
            let h = hash(cells[i]);
            start[h] -= 1;
            entries[start[h] as usize] = i as u32;
        }
        let r2 = r * r;
        let mut pairs = Vec::new();
        let mut seen: Vec<usize> = Vec::with_capacity(27);
        for i in 0..self.n {
            let c = cells[i];
            seen.clear();
            for dx in -1..=1 {
                for dy in -1..=1 {
                    for dz in -1..=1 {
                        let h = hash((c.0 + dx, c.1 + dy, c.2 + dz));
                        if seen.contains(&h) {
                            continue;
                        }
                        seen.push(h);
                        for &j in &entries[start[h] as usize..start[h + 1] as usize] {
                            if j as usize <= i || (self.x[i] - self.x[j as usize]).length_squared() >= r2 {
                                continue;
                            }
                            if !self.excl.contains(&(i as u32, j)) {
                                pairs.push((i as u32, j));
                            }
                        }
                    }
                }
            }
        }
        self.self_contacts += pairs.len();
        for (i, j) in pairs {
            let (i, j) = (i as usize, j as usize);
            let (wi, wj) = (self.w[i], self.w[j]);
            if wi + wj == 0.0 {
                continue;
            }
            let target = r.min((self.rest[i] - self.rest[j]).length());
            let d = self.x[i] - self.x[j];
            let l = d.length();
            if l >= target || l < 1e-12 {
                continue;
            }
            let corr = d * ((target - l) / l / (wi + wj));
            self.x[i] += corr * wi;
            self.x[j] -= corr * wj;
        }
    }

    fn velocities(&mut self, dt: f64) {
        for i in 0..self.n {
            let mut v = (self.x[i] - self.prev[i]) / dt;
            if self.touch[i] {
                let nrm = self.normal[i];
                let vn = v.dot(nrm);
                if vn > 0.0 {
                    v -= nrm * vn;
                }
                self.touch[i] = false;
            }
            let speed = v.length();
            if speed > self.s.max_speed_m_s {
                v *= self.s.max_speed_m_s / speed;
            }
            self.v[i] = v;
        }
    }
}

/// Long-range attachments (Kim, Chentanez and Mueller 2012): no vertex moves further from its nearest
/// pin than its rest path along the cloth.
fn tethers(n: usize, st: &[([u32; 2], f64, f64)], pin: &[f64], w: &[f64]) -> Vec<(u32, u32, f64)> {
    use std::cmp::Reverse;
    use std::collections::BinaryHeap;
    let mut adj: Vec<Vec<(u32, f64)>> = vec![vec![]; n];
    for &([a, b], r, _) in st {
        adj[a as usize].push((b, r));
        adj[b as usize].push((a, r));
    }
    let mut dist = vec![f64::INFINITY; n];
    let mut anchor = vec![-1i64; n];
    let mut heap = BinaryHeap::new();
    for i in 0..n {
        if pin[i] >= 0.5 {
            dist[i] = 0.0;
            anchor[i] = i as i64;
            heap.push(Reverse((0u64, i)));
        }
    }
    while let Some(Reverse((dbits, i))) = heap.pop() {
        let d = f64::from_bits(dbits);
        if d > dist[i] {
            continue;
        }
        for &(j, r) in &adj[i] {
            let nd = d + r;
            if nd < dist[j as usize] {
                dist[j as usize] = nd;
                anchor[j as usize] = anchor[i];
                heap.push(Reverse((nd.to_bits(), j as usize)));
            }
        }
    }
    (0..n).filter(|&i| w[i] > 0.0 && anchor[i] >= 0 && anchor[i] != i as i64).map(|i| (i as u32, anchor[i] as u32, dist[i])).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grid(nx: usize, size: f64, z: f64) -> (Vec<DVec3>, Vec<[u32; 3]>) {
        let mut p = vec![];
        for j in 0..=nx {
            for i in 0..=nx {
                p.push(DVec3::new(size * i as f64 / nx as f64 - size / 2.0, size * j as f64 / nx as f64 - size / 2.0, z));
            }
        }
        let w = nx as u32 + 1;
        let mut t = vec![];
        for j in 0..nx as u32 {
            for i in 0..nx as u32 {
                let (a, b, c, d) = (j * w + i, j * w + i + 1, (j + 1) * w + i + 1, (j + 1) * w + i);
                t.push([a, b, c]);
                t.push([a, c, d]);
            }
        }
        (p, t)
    }

    #[test]
    fn hanging_cloth_keeps_length() {
        let (p, t) = grid(10, 1.0, 1.0);
        let mut pin = vec![0.0; p.len()];
        for i in 0..=10 {
            pin[10 * 11 + i] = 1.0;
        }
        let mut s = Xpbd::new(p.clone(), p.clone(), &t, pin, &[], XpbdSettings::default());
        for _ in 0..120 {
            s.step_frame(None);
        }
        let max_stretch = s.st.iter().map(|c| (s.x[c.0[0] as usize] - s.x[c.0[1] as usize]).length() / c.1).fold(0.0, f64::max);
        assert!(max_stretch < 1.05, "{max_stretch}");
        assert!(s.x.iter().all(|v| v.is_finite()));
        // pinned row did not move
        assert!((s.x[115] - p[115]).length() < 1e-12);
        // the free edge hangs below the pins
        assert!(s.x[5].z < 0.2, "{}", s.x[5].z);
    }

    #[test]
    fn falls_onto_box_and_stays_outside() {
        let (p, t) = grid(20, 1.0, 0.3);
        // box 0.4 m, top at z 0.2
        let h = 0.2;
        let mut bp = vec![];
        for i in 0..8 {
            bp.push(DVec3::new(if i & 1 != 0 { h } else { -h }, if i & 2 != 0 { h } else { -h }, if i & 4 != 0 { h } else { -h }));
        }
        let q = [[0, 2, 3, 1], [4, 5, 7, 6], [0, 1, 5, 4], [2, 6, 7, 3], [0, 4, 6, 2], [1, 3, 7, 5]];
        let mut bt = vec![];
        for f in q {
            bt.push([f[0], f[1], f[2]]);
            bt.push([f[0], f[2], f[3]]);
        }
        let sdf = Sdf::new(bp, bt, 0.01);
        let mut s = Xpbd::new(p.clone(), p, &t, vec![], &[], XpbdSettings { self_collision: true, ..Default::default() });
        s.clearance(&sdf);
        for _ in 0..90 {
            s.step_frame(Some(&sdf));
        }
        let mut worst = f64::INFINITY;
        for v in &s.x {
            worst = worst.min(sdf.distance(*v));
        }
        assert!(worst > -0.002, "{worst}");
        // centre rests on the top face
        let c = s.x[10 * 21 + 10];
        assert!((c.z - 0.2).abs() < 0.02, "{}", c.z);
    }

    #[test]
    fn sewing_closes_the_seam() {
        // two vertical 0.4 m panels 0.1 m apart (planes y = -0.05 and y = 0.05), side edges sewn, top corners pinned
        let n = 8usize;
        let w = n as u32 + 1;
        let mut p = vec![];
        let mut t = vec![];
        for (k, y) in [-0.05f64, 0.05].iter().enumerate() {
            let base = (k * (n + 1) * (n + 1)) as u32;
            for j in 0..=n {
                for i in 0..=n {
                    p.push(DVec3::new(0.4 * i as f64 / n as f64 - 0.2, *y, 0.4 * j as f64 / n as f64));
                }
            }
            for j in 0..n as u32 {
                for i in 0..n as u32 {
                    let (a, b, c, d) = (base + j * w + i, base + j * w + i + 1, base + (j + 1) * w + i + 1, base + (j + 1) * w + i);
                    t.push([a, b, c]);
                    t.push([a, c, d]);
                }
            }
        }
        let off = w * w;
        let mut sew = vec![];
        for j in 0..w {
            sew.push([j * w, off + j * w]);
            sew.push([j * w + n as u32, off + j * w + n as u32]);
        }
        let mut pin = vec![0.0; p.len()];
        for k in [n * w as usize, n * w as usize + n, off as usize + n * w as usize, off as usize + n * w as usize + n] {
            pin[k] = 1.0;
        }
        let mut s = Xpbd::new(p.clone(), p, &t, pin, &sew, XpbdSettings { self_collision: true, ..Default::default() });
        for _ in 0..60 {
            s.step_frame(None);
        }
        // The pinned top corners stay 0.1 m apart, so the row next to them cannot close fully (Blender
        // case t4: 1.6 mm in that row, 0.0 mm below it).
        let row = |j: u32| sew.iter().filter(|q| q[0] / w == j).map(|q| (s.x[q[0] as usize] - s.x[q[1] as usize]).length()).fold(0.0, f64::max);
        let low = (0..n as u32 - 1).map(row).fold(0.0, f64::max);
        assert!(low < 0.002, "seam residual rows 0..{}: {low}", n - 2);
        assert!(row(n as u32 - 1) < 0.01, "seam residual next to the pins: {}", row(n as u32 - 1));
        assert!(s.x.iter().all(|v| v.is_finite()));
    }
}
