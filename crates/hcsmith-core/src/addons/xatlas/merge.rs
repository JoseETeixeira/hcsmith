//! Chart merge step of `uv_unwrap method=xatlas` (lane M4b-B round 3).
//!
//! After the seam step, two adjacent charts become one chart when the merged chart is valid:
//! - it is a disk: connected, each edge in at most 2 faces with the same winding, one face fan at each
//!   vertex, Euler characteristic 1 and one boundary loop;
//! - its LSCM parametrization (Levy et al. 2002, two pinned boundary vertices, conjugate gradients in
//!   f64) has no flipped or near-zero triangle and a boundary that does not touch itself. A disk map
//!   with all triangles positive and a simple boundary is injective, so the chart has no overlap;
//! - the L2 stretch stays in the budget: the global L2 (the gate metric, `chart_metrics`) stays at or
//!   below `limit`, and the L2 of the merged chart stays at or below max(`limit`, L2 of its two parts).
//!
//! The merges go in the order of the stretch cost per seam length saved (smallest first). Each
//! evaluation is a pure function of its two charts, and the order has fixed tie rules, so the result
//! does not change with the thread count. A merge removes the seam on the shared edges.

use super::Charts;
use std::collections::{BTreeMap, BinaryHeap, HashMap};

type V3 = [f64; 3];

/// Counters of the merge step.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MergeStats {
    /// Chart pairs that were evaluated.
    pub pairs_tried: usize,
    /// Accepted merges.
    pub merges: usize,
    /// 3D length of the shared edges of the accepted merges (the seam length that went away).
    pub seam_saved: f64,
}

fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn cross(a: V3, b: V3) -> V3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
fn len(a: V3) -> f64 {
    dot(a, a).sqrt()
}

/// Sums of one chart, as `chart_metrics` adds them: 3D area, |UV area| and l2 * 3D area / 2 of the
/// counted faces.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Sums {
    a3: f64,
    auv: f64,
    l2a: f64,
}

impl Sums {
    fn add(&mut self, q: &[V3; 3], uv: &[[f64; 2]; 3]) {
        let s = [uv[0][0], uv[1][0], uv[2][0]];
        let tt = [uv[0][1], uv[1][1], uv[2][1]];
        let area_uv = ((s[1] - s[0]) * (tt[2] - tt[0]) - (s[2] - s[0]) * (tt[1] - tt[0])) / 2.0;
        let area3 = len(cross(sub(q[1], q[0]), sub(q[2], q[0]))) / 2.0;
        if area_uv.abs() < 1e-12 || area3 == 0.0 {
            return;
        }
        let mut l2 = 0.0;
        for j in 0..3 {
            let ss = (q[0][j] * (tt[1] - tt[2]) + q[1][j] * (tt[2] - tt[0]) + q[2][j] * (tt[0] - tt[1])) / (2.0 * area_uv);
            let st = (q[0][j] * (s[2] - s[1]) + q[1][j] * (s[0] - s[2]) + q[2][j] * (s[1] - s[0])) / (2.0 * area_uv);
            l2 += ss * ss + st * st;
        }
        self.a3 += area3;
        self.auv += area_uv.abs();
        self.l2a += l2 / 2.0 * area3;
    }
    /// Term of the global L2^2 numerator (the chart scaled to its 3D area).
    fn q(&self) -> f64 {
        if self.a3 > 0.0 {
            self.l2a * self.auv / self.a3
        } else {
            0.0
        }
    }
    /// L2 of this chart alone.
    fn l2(&self) -> f64 {
        if self.a3 > 0.0 {
            (self.q() / self.a3).sqrt()
        } else {
            1.0
        }
    }
}

struct Ctx<'a> {
    pos: &'a [f32],
    c: &'a Charts,
}

impl Ctx<'_> {
    fn src(&self, f: u32, k: usize) -> u32 {
        self.c.xref[self.c.index[3 * f as usize + k] as usize]
    }
    fn p(&self, v: u32) -> V3 {
        let i = 3 * v as usize;
        [self.pos[i] as f64, self.pos[i + 1] as f64, self.pos[i + 2] as f64]
    }
}

#[derive(Clone, Debug)]
struct ChartState {
    faces: Vec<u32>,
    sums: Sums,
    /// Min-area rectangle (long side, short side) of the chart scaled to its 3D area.
    rect: [f64; 2],
    version: u32,
    alive: bool,
    /// LSCM UVs by source vertex (sorted), for a merged chart.
    uv: Option<Vec<(u32, [f64; 2])>>,
}

struct Eval {
    faces: Vec<u32>,
    uv: Vec<(u32, [f64; 2])>,
    sums: Sums,
    rect: [f64; 2],
}

/// Limits of a merge.
#[derive(Clone, Copy, Debug)]
pub struct MergeRules {
    /// L2 budget (global, and per chart: max(limit, L2 of the parts)).
    pub limit: f64,
    /// Rectangle waste: (w h - area) of the merged chart <= the sum of its parts + `waste_slack` x area.
    pub waste_slack: f64,
    /// Long side of the merged chart <= max(long side of the parts, `max_extent` x sqrt(total 3D area)).
    pub max_extent: f64,
}

/// Min-area rectangle of a point set (rotating edges of the convex hull): (long side, short side).
fn min_rect(points: &[[f64; 2]]) -> [f64; 2] {
    let pf: Vec<[f32; 2]> = points.iter().map(|p| [p[0] as f32, p[1] as f32]).collect();
    let mut idx = vec![0i32; pf.len()];
    let n = crate::addons::uv_pack::hull::convexhull_2d(&pf, &mut idx);
    let h: Vec<[f64; 2]> = idx[..n].iter().map(|&i| points[i as usize]).collect();
    if h.len() < 2 {
        return [0.0, 0.0];
    }
    let mut best = [f64::MAX, f64::MAX];
    for i in 0..h.len() {
        let d = [h[(i + 1) % h.len()][0] - h[i][0], h[(i + 1) % h.len()][1] - h[i][1]];
        let l = (d[0] * d[0] + d[1] * d[1]).sqrt();
        if l == 0.0 {
            continue;
        }
        let (ux, uy) = (d[0] / l, d[1] / l);
        let (mut a0, mut a1, mut b0, mut b1) = (f64::MAX, f64::MIN, f64::MAX, f64::MIN);
        for p in &h {
            let (a, b) = (p[0] * ux + p[1] * uy, -p[0] * uy + p[1] * ux);
            a0 = a0.min(a);
            a1 = a1.max(a);
            b0 = b0.min(b);
            b1 = b1.max(b);
        }
        let (w, hh) = (a1 - a0, b1 - b0);
        if w * hh < best[0] * best[1] {
            best = [w.max(hh), w.min(hh)];
        }
    }
    if best[0] == f64::MAX {
        [0.0, 0.0]
    } else {
        best
    }
}

struct UnionFind(Vec<usize>);

impl UnionFind {
    fn new(n: usize) -> UnionFind {
        UnionFind((0..n).collect())
    }
    fn find(&mut self, mut x: usize) -> usize {
        while self.0[x] != x {
            self.0[x] = self.0[self.0[x]];
            x = self.0[x];
        }
        x
    }
    fn union(&mut self, a: usize, b: usize) {
        let (ra, rb) = (self.find(a), self.find(b));
        if ra != rb {
            self.0[ra.max(rb)] = ra.min(rb);
        }
    }
}

/// Topology of a face set (local vertex indices): the boundary edges in face direction, or None if the
/// set is not a disk.
fn disk_boundary(lt: &[[usize; 3]], nv: usize) -> Option<Vec<(usize, usize)>> {
    let nf = lt.len();
    let mut e: Vec<(usize, usize, usize, bool)> = Vec::with_capacity(3 * nf);
    for (fi, t) in lt.iter().enumerate() {
        for k in 0..3 {
            let (x, y) = (t[k], t[(k + 1) % 3]);
            e.push((x.min(y), x.max(y), fi, x < y));
        }
    }
    e.sort_unstable();
    let corner = |f: usize, v: usize| -> usize { 3 * f + lt[f].iter().position(|&x| x == v).unwrap() };
    let mut faces_uf = UnionFind::new(nf);
    let mut corners_uf = UnionFind::new(3 * nf);
    let mut boundary = Vec::new();
    let mut ne = 0usize;
    let mut i = 0;
    while i < e.len() {
        let mut j = i + 1;
        while j < e.len() && e[j].0 == e[i].0 && e[j].1 == e[i].1 {
            j += 1;
        }
        ne += 1;
        match j - i {
            1 => {
                let (a, b, _, fwd) = e[i];
                boundary.push(if fwd { (a, b) } else { (b, a) });
            }
            2 => {
                let (a, b, f, fwd) = e[i];
                let (g, gfwd) = (e[i + 1].2, e[i + 1].3);
                if fwd == gfwd || f == g {
                    return None; // other winding (or a face twice)
                }
                faces_uf.union(f, g);
                corners_uf.union(corner(f, a), corner(g, a));
                corners_uf.union(corner(f, b), corner(g, b));
            }
            _ => return None,
        }
        i = j;
    }
    if boundary.is_empty() || nv + nf != ne + 1 {
        return None;
    }
    let r0 = faces_uf.find(0);
    if (1..nf).any(|f| faces_uf.find(f) != r0) {
        return None;
    }
    let mut fan = vec![usize::MAX; nv];
    for c in 0..3 * nf {
        let v = lt[c / 3][c % 3];
        let r = corners_uf.find(c);
        if fan[v] == usize::MAX {
            fan[v] = r;
        } else if fan[v] != r {
            return None;
        }
    }
    let mut deg = vec![0u8; nv];
    let mut loops = UnionFind::new(nv);
    for &(a, b) in &boundary {
        deg[a] += 1;
        deg[b] += 1;
        loops.union(a, b);
    }
    if deg.iter().any(|&d| d != 0 && d != 2) {
        return None;
    }
    let root = loops.find(boundary[0].0);
    if boundary.iter().any(|&(a, _)| loops.find(a) != root) {
        return None;
    }
    Some(boundary)
}

/// Sparse symmetric matrix in CSR form.
struct Csr {
    start: Vec<usize>,
    col: Vec<usize>,
    val: Vec<f64>,
}

impl Csr {
    fn from_triplets(n: usize, mut t: Vec<(usize, usize, f64)>) -> Csr {
        t.sort_unstable_by(|a, b| (a.0, a.1).cmp(&(b.0, b.1)));
        let mut start = vec![0usize; n + 1];
        let (mut col, mut val) = (Vec::with_capacity(t.len()), Vec::with_capacity(t.len()));
        let mut i = 0;
        while i < t.len() {
            let (r, c) = (t[i].0, t[i].1);
            let mut s = 0.0;
            while i < t.len() && t[i].0 == r && t[i].1 == c {
                s += t[i].2;
                i += 1;
            }
            col.push(c);
            val.push(s);
            start[r + 1] = col.len();
        }
        for r in 0..n {
            start[r + 1] = start[r + 1].max(start[r]);
        }
        Csr { start, col, val }
    }
    fn mul(&self, x: &[f64], y: &mut [f64]) {
        for r in 0..y.len() {
            let mut s = 0.0;
            for k in self.start[r]..self.start[r + 1] {
                s += self.val[k] * x[self.col[k]];
            }
            y[r] = s;
        }
    }
}

/// Conjugate gradients with a Jacobi preconditioner. None if it does not converge.
fn solve_cg(m: &Csr, b: &[f64]) -> Option<Vec<f64>> {
    let n = b.len();
    let mut diag = vec![1.0; n];
    for (r, d) in diag.iter_mut().enumerate() {
        for k in m.start[r]..m.start[r + 1] {
            if m.col[k] == r && m.val[k] > 0.0 {
                *d = 1.0 / m.val[k];
            }
        }
    }
    let bn = b.iter().map(|v| v * v).sum::<f64>().sqrt();
    let mut x = vec![0.0; n];
    if bn == 0.0 {
        return Some(x);
    }
    let mut r = b.to_vec();
    let mut z: Vec<f64> = r.iter().zip(&diag).map(|(a, d)| a * d).collect();
    let mut p = z.clone();
    let mut rz: f64 = r.iter().zip(&z).map(|(a, b)| a * b).sum();
    let mut ap = vec![0.0; n];
    let max_iter = 10 * n + 100;
    for _ in 0..max_iter {
        m.mul(&p, &mut ap);
        let pap: f64 = p.iter().zip(&ap).map(|(a, b)| a * b).sum();
        if !(pap > 0.0) {
            return None;
        }
        let alpha = rz / pap;
        for i in 0..n {
            x[i] += alpha * p[i];
            r[i] -= alpha * ap[i];
        }
        let rn = r.iter().map(|v| v * v).sum::<f64>().sqrt();
        if rn <= 1e-10 * bn {
            return Some(x);
        }
        for i in 0..n {
            z[i] = r[i] * diag[i];
        }
        let rz2: f64 = r.iter().zip(&z).map(|(a, b)| a * b).sum();
        let beta = rz2 / rz;
        rz = rz2;
        for i in 0..n {
            p[i] = z[i] + beta * p[i];
        }
    }
    None
}

/// LSCM of a disk (local vertices `p`, faces `lt`) with two pinned boundary vertices.
fn lscm(p: &[V3], lt: &[[usize; 3]], boundary: &[(usize, usize)]) -> Option<Vec<[f64; 2]>> {
    let nv = p.len();
    let (mut lo, mut hi) = ([f64::MAX; 3], [f64::MIN; 3]);
    for q in p {
        for k in 0..3 {
            lo[k] = lo[k].min(q[k]);
            hi[k] = hi[k].max(q[k]);
        }
    }
    let axis = (0..3).fold(0, |a, k| if hi[k] - lo[k] > hi[a] - lo[a] { k } else { a });
    let (mut pa, mut pb) = (boundary[0].0, boundary[0].0);
    for &(v, _) in boundary {
        if p[v][axis] < p[pa][axis] || (p[v][axis] == p[pa][axis] && v < pa) {
            pa = v;
        }
        if p[v][axis] > p[pb][axis] || (p[v][axis] == p[pb][axis] && v < pb) {
            pb = v;
        }
    }
    if pa == pb {
        return None;
    }
    let mut pin: Vec<Option<[f64; 2]>> = vec![None; nv];
    pin[pa] = Some([0.0, 0.0]);
    pin[pb] = Some([len(sub(p[pb], p[pa])), 0.0]);
    let mut var = vec![usize::MAX; nv];
    let mut m = 0;
    for v in 0..nv {
        if pin[v].is_none() {
            var[v] = m;
            m += 1;
        }
    }
    let n = 2 * m;
    let mut trip: Vec<(usize, usize, f64)> = Vec::with_capacity(lt.len() * 2 * 36);
    let mut b = vec![0.0; n];
    for t in lt {
        let (q0, q1, q2) = (p[t[0]], p[t[1]], p[t[2]]);
        let (e1, e2) = (sub(q1, q0), sub(q2, q0));
        let nrm = cross(e1, e2);
        let (l1, ln) = (len(e1), len(nrm));
        if l1 == 0.0 || ln < 1e-30 {
            continue;
        }
        let xa = [e1[0] / l1, e1[1] / l1, e1[2] / l1];
        let ya0 = cross(nrm, e1);
        let ya = [ya0[0] / (ln * l1), ya0[1] / (ln * l1), ya0[2] / (ln * l1)];
        let p2 = [[0.0, 0.0], [l1, 0.0], [dot(e2, xa), dot(e2, ya)]];
        let w = 1.0 / (2.0 * (ln / 2.0).sqrt());
        // Two rows: x and y of (grad v - rot90 grad u) * 2A, scaled by 1/(2 sqrt(A)).
        for row in 0..2 {
            let mut ent: [(usize, f64); 6] = [(0, 0.0); 6];
            let mut c0 = 0.0;
            let mut ne = 0;
            for j in 0..3 {
                let e = [p2[(j + 2) % 3][0] - p2[(j + 1) % 3][0], p2[(j + 2) % 3][1] - p2[(j + 1) % 3][1]];
                let (cu, cv) = if row == 0 { (w * e[0], -w * e[1]) } else { (w * e[1], w * e[0]) };
                let v = t[j];
                match pin[v] {
                    Some(uv) => c0 += cu * uv[0] + cv * uv[1],
                    None => {
                        ent[ne] = (2 * var[v], cu);
                        ent[ne + 1] = (2 * var[v] + 1, cv);
                        ne += 2;
                    }
                }
            }
            for i in 0..ne {
                b[ent[i].0] -= ent[i].1 * c0;
                for k in 0..ne {
                    trip.push((ent[i].0, ent[k].0, ent[i].1 * ent[k].1));
                }
            }
        }
    }
    let mat = Csr::from_triplets(n, trip);
    let x = solve_cg(&mat, &b)?;
    Some((0..nv).map(|v| pin[v].unwrap_or_else(|| [x[2 * var[v]], x[2 * var[v] + 1]])).collect())
}

fn orient(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> f64 {
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}

fn point_seg_dist(p: [f64; 2], a: [f64; 2], b: [f64; 2]) -> f64 {
    let d = [b[0] - a[0], b[1] - a[1]];
    let l2 = d[0] * d[0] + d[1] * d[1];
    let t = if l2 > 0.0 { (((p[0] - a[0]) * d[0] + (p[1] - a[1]) * d[1]) / l2).clamp(0.0, 1.0) } else { 0.0 };
    let q = [a[0] + t * d[0] - p[0], a[1] + t * d[1] - p[1]];
    (q[0] * q[0] + q[1] * q[1]).sqrt()
}

/// True if two boundary segments without a shared vertex cross or come nearer than `eps`.
fn segs_touch(a: [f64; 2], b: [f64; 2], c: [f64; 2], d: [f64; 2], eps: f64) -> bool {
    let (o1, o2, o3, o4) = (orient(a, b, c), orient(a, b, d), orient(c, d, a), orient(c, d, b));
    if ((o1 > 0.0 && o2 < 0.0) || (o1 < 0.0 && o2 > 0.0)) && ((o3 > 0.0 && o4 < 0.0) || (o3 < 0.0 && o4 > 0.0)) {
        return true;
    }
    point_seg_dist(a, c, d) < eps || point_seg_dist(b, c, d) < eps || point_seg_dist(c, a, b) < eps || point_seg_dist(d, a, b) < eps
}

/// True if the boundary of the UV chart touches itself (a uniform grid finds the near segments).
fn boundary_touches(uv: &[[f64; 2]], boundary: &[(usize, usize)]) -> bool {
    let (mut lo, mut hi) = ([f64::MAX; 2], [f64::MIN; 2]);
    let mut total = 0.0;
    for &(a, b) in boundary {
        for v in [a, b] {
            lo = [lo[0].min(uv[v][0]), lo[1].min(uv[v][1])];
            hi = [hi[0].max(uv[v][0]), hi[1].max(uv[v][1])];
        }
        total += point_seg_dist(uv[a], uv[b], uv[b]);
    }
    let diag = ((hi[0] - lo[0]).powi(2) + (hi[1] - lo[1]).powi(2)).sqrt();
    if !(diag > 0.0) {
        return true;
    }
    let eps = 1e-7 * diag;
    let h = (2.0 * total / boundary.len() as f64).max(diag / 128.0);
    let cell = |x: f64, k: usize| -> i64 { ((x - lo[k]) / h).floor() as i64 };
    let mut grid: HashMap<(i64, i64), Vec<usize>> = HashMap::new();
    for (si, &(a, b)) in boundary.iter().enumerate() {
        let (x0, x1) = (cell(uv[a][0].min(uv[b][0]) - eps, 0), cell(uv[a][0].max(uv[b][0]) + eps, 0));
        let (y0, y1) = (cell(uv[a][1].min(uv[b][1]) - eps, 1), cell(uv[a][1].max(uv[b][1]) + eps, 1));
        for x in x0..=x1 {
            for y in y0..=y1 {
                grid.entry((x, y)).or_default().push(si);
            }
        }
    }
    for list in grid.values() {
        for i in 0..list.len() {
            let (a, b) = boundary[list[i]];
            for &sj in &list[i + 1..] {
                let (c, d) = boundary[sj];
                if a == c || a == d || b == c || b == d {
                    continue;
                }
                if segs_touch(uv[a], uv[b], uv[c], uv[d], eps) {
                    return true;
                }
            }
        }
    }
    false
}

/// Merge of two charts, or None if the merged chart is not valid (see the module doc).
fn eval_pair(ctx: &Ctx, a: &ChartState, b: &ChartState, rules: &MergeRules) -> Option<Eval> {
    let limit = rules.limit;
    let mut faces = a.faces.clone();
    faces.extend_from_slice(&b.faces);
    faces.sort_unstable();
    let tri: Vec<[u32; 3]> = faces.iter().map(|&f| [ctx.src(f, 0), ctx.src(f, 1), ctx.src(f, 2)]).collect();
    if tri.iter().any(|t| t[0] == t[1] || t[1] == t[2] || t[0] == t[2]) {
        return None;
    }
    let mut verts: Vec<u32> = tri.iter().flatten().copied().collect();
    verts.sort_unstable();
    verts.dedup();
    let lt: Vec<[usize; 3]> = tri.iter().map(|t| t.map(|v| verts.binary_search(&v).unwrap())).collect();
    let boundary = disk_boundary(&lt, verts.len())?;
    let p: Vec<V3> = verts.iter().map(|&v| ctx.p(v)).collect();
    let mut uv = lscm(&p, &lt, &boundary)?;
    // Orientation and size of each triangle.
    let mut area3 = Vec::with_capacity(lt.len());
    let mut areauv = Vec::with_capacity(lt.len());
    for t in &lt {
        area3.push(len(cross(sub(p[t[1]], p[t[0]]), sub(p[t[2]], p[t[0]]))) / 2.0);
        areauv.push(orient(uv[t[0]], uv[t[1]], uv[t[2]]) / 2.0);
    }
    let (s3, suv): (f64, f64) = (area3.iter().sum(), areauv.iter().sum());
    let r = suv / s3;
    if !(r > 0.0 && r.is_finite()) {
        return None;
    }
    for (a3, auv) in area3.iter().zip(&areauv) {
        if *a3 < 1e-9 * s3 || *auv < 1e-3 * r * a3 {
            return None;
        }
    }
    if boundary_touches(&uv, &boundary) {
        return None;
    }
    // The same UV size per 3D area as the two parts (the 1e-12 area limit of the metric uses UV units).
    let rt = (a.sums.auv + b.sums.auv) / (a.sums.a3 + b.sums.a3);
    let k = if rt > 0.0 && rt.is_finite() { (rt / r).sqrt() } else { 1.0 };
    for t in uv.iter_mut() {
        *t = [t[0] * k, t[1] * k];
    }
    let mut sums = Sums::default();
    for t in &lt {
        sums.add(&[p[t[0]], p[t[1]], p[t[2]]], &[uv[t[0]], uv[t[1]], uv[t[2]]]);
    }
    if sums.l2() > limit.max(a.sums.l2()).max(b.sums.l2()) + 1e-12 {
        return None;
    }
    // Shape: the packer places min-area rectangles (AXIS_ALIGNED), so a merge must not make more empty
    // rectangle area than its parts, and must not make a chart much longer than the atlas needs.
    let kn = if sums.auv > 0.0 { (sums.a3 / sums.auv).sqrt() } else { 1.0 };
    let rect = min_rect(&uv.iter().map(|t| [t[0] * kn, t[1] * kn]).collect::<Vec<_>>());
    let waste = |r: [f64; 2], area: f64| r[0] * r[1] - area;
    if waste(rect, sums.a3) > waste(a.rect, a.sums.a3) + waste(b.rect, b.sums.a3) + rules.waste_slack * (a.sums.a3 + b.sums.a3) {
        return None;
    }
    if rect[0] > a.rect[0].max(b.rect[0]).max(rules.max_extent) {
        return None;
    }
    Some(Eval { faces, uv: verts.iter().copied().zip(uv).collect(), sums, rect })
}

/// Evaluates the pairs in parallel threads; the result order is the pair order.
fn eval_many(ctx: &Ctx, st: &[ChartState], pairs: &[(usize, usize)], rules: &MergeRules, threads: usize) -> Vec<Option<Eval>> {
    let n = pairs.len();
    let mut out: Vec<Option<Eval>> = (0..n).map(|_| None).collect();
    if threads <= 1 || n <= 1 {
        for (i, &(a, b)) in pairs.iter().enumerate() {
            out[i] = eval_pair(ctx, &st[a], &st[b], rules);
        }
        return out;
    }
    let next = std::sync::atomic::AtomicUsize::new(0);
    let slots = std::sync::Mutex::new(&mut out);
    std::thread::scope(|sc| {
        for _ in 0..threads.min(n) {
            sc.spawn(|| loop {
                let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if i >= n {
                    break;
                }
                let (a, b) = pairs[i];
                let r = eval_pair(ctx, &st[a], &st[b], rules);
                slots.lock().unwrap()[i] = r;
            });
        }
    });
    out
}

struct Cand {
    key: f64,
    cost: f64,
    saved: f64,
    a: usize,
    b: usize,
    va: u32,
    vb: u32,
    ev: Eval,
}

impl PartialEq for Cand {
    fn eq(&self, o: &Self) -> bool {
        self.cmp(o) == std::cmp::Ordering::Equal
    }
}
impl Eq for Cand {}
impl PartialOrd for Cand {
    fn partial_cmp(&self, o: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for Cand {
    /// BinaryHeap is a max-heap: the smallest key (then the smallest chart ids) comes out first.
    fn cmp(&self, o: &Self) -> std::cmp::Ordering {
        o.key.total_cmp(&self.key).then(o.a.cmp(&self.a)).then(o.b.cmp(&self.b))
    }
}

/// The chart merge step. `pos` = source positions (xyz), `c` = the seam step charts, `rules` = the limits
/// (`max_extent` is relative here: x sqrt(total 3D area)). Returns the new charts (the input charts if no
/// merge was accepted) and the counters.
pub fn merge_charts(pos: &[f32], c: &Charts, rules: &MergeRules, threads: usize) -> (Charts, MergeStats) {
    let ctx = Ctx { pos, c };
    let nf = c.index.len() / 3;
    let nch = c.chart_count as usize;
    let face_chart = |f: usize| -> i32 {
        let ch = c.chart[c.index[3 * f] as usize];
        if ch >= 0 && (ch as usize) < nch {
            ch
        } else {
            -1
        }
    };
    let mut st: Vec<ChartState> = (0..nch).map(|_| ChartState { faces: Vec::new(), sums: Sums::default(), rect: [0.0, 0.0], version: 0, alive: true, uv: None }).collect();
    let mut pts: Vec<Vec<[f64; 2]>> = vec![Vec::new(); nch];
    for f in 0..nf {
        let ch = face_chart(f);
        if ch < 0 {
            continue;
        }
        let q = [ctx.p(ctx.src(f as u32, 0)), ctx.p(ctx.src(f as u32, 1)), ctx.p(ctx.src(f as u32, 2))];
        let uv = |k: usize| {
            let t = c.uv[c.index[3 * f + k] as usize];
            [t[0] as f64, t[1] as f64]
        };
        let s = &mut st[ch as usize];
        s.faces.push(f as u32);
        s.sums.add(&q, &[uv(0), uv(1), uv(2)]);
        pts[ch as usize].extend_from_slice(&[uv(0), uv(1), uv(2)]);
    }
    let mut a_tot = 0.0;
    for (s, p) in st.iter_mut().zip(&pts) {
        let kn = if s.sums.auv > 0.0 { (s.sums.a3 / s.sums.auv).sqrt() } else { 1.0 };
        s.rect = min_rect(&p.iter().map(|t| [t[0] * kn, t[1] * kn]).collect::<Vec<_>>());
        a_tot += s.sums.a3;
    }
    drop(pts);
    let rules = MergeRules { max_extent: rules.max_extent * a_tot.sqrt(), ..*rules };
    let limit = rules.limit;
    let limit2 = limit * limit;
    let (sq, stt): (f64, f64) = st.iter().fold((0.0, 0.0), |acc, s| (acc.0 + s.sums.q(), acc.1 + s.sums.a3));
    let mut slack = (limit2 * stt - sq).max(0.0);
    // Shared edge length of each pair of adjacent charts (edges with exactly 2 faces).
    let mut edges: Vec<(u32, u32, u32)> = Vec::with_capacity(3 * nf);
    for f in 0..nf as u32 {
        for k in 0..3 {
            let (x, y) = (ctx.src(f, k), ctx.src(f, (k + 1) % 3));
            edges.push((x.min(y), x.max(y), f));
        }
    }
    edges.sort_unstable();
    let mut nb: Vec<BTreeMap<usize, f64>> = vec![BTreeMap::new(); nch];
    let mut i = 0;
    while i < edges.len() {
        let mut j = i + 1;
        while j < edges.len() && edges[j].0 == edges[i].0 && edges[j].1 == edges[i].1 {
            j += 1;
        }
        if j - i == 2 {
            let (ca, cb) = (face_chart(edges[i].2 as usize), face_chart(edges[i + 1].2 as usize));
            if ca >= 0 && cb >= 0 && ca != cb {
                let l = len(sub(ctx.p(edges[i].0), ctx.p(edges[i].1)));
                *nb[ca as usize].entry(cb as usize).or_insert(0.0) += l;
                *nb[cb as usize].entry(ca as usize).or_insert(0.0) += l;
            }
        }
        i = j;
    }
    let mut stats = MergeStats::default();
    let mut heap = BinaryHeap::new();
    let push = |heap: &mut BinaryHeap<Cand>, stats: &mut MergeStats, st: &[ChartState], nb: &[BTreeMap<usize, f64>], pairs: Vec<(usize, usize)>| {
        stats.pairs_tried += pairs.len();
        let res = eval_many(&ctx, st, &pairs, &rules, threads);
        for (&(a, b), ev) in pairs.iter().zip(res) {
            if let Some(ev) = ev {
                let saved = nb[a].get(&b).copied().unwrap_or(0.0);
                if saved <= 0.0 {
                    continue;
                }
                let cost = (ev.sums.q() - st[a].sums.q() - st[b].sums.q()) - limit2 * (ev.sums.a3 - st[a].sums.a3 - st[b].sums.a3);
                heap.push(Cand { key: cost / saved, cost, saved, a, b, va: st[a].version, vb: st[b].version, ev });
            }
        }
    };
    let first: Vec<(usize, usize)> = (0..nch).flat_map(|a| nb[a].keys().filter(move |&&b| b > a).map(move |&b| (a, b))).collect();
    push(&mut heap, &mut stats, &st, &nb, first);
    while let Some(cd) = heap.pop() {
        let (a, b) = (cd.a, cd.b);
        if !st[a].alive || !st[b].alive || st[a].version != cd.va || st[b].version != cd.vb {
            continue;
        }
        if cd.cost > slack {
            continue;
        }
        slack -= cd.cost;
        stats.merges += 1;
        stats.seam_saved += cd.saved;
        st[a].faces = cd.ev.faces;
        st[a].sums = cd.ev.sums;
        st[a].rect = cd.ev.rect;
        st[a].uv = Some(cd.ev.uv);
        st[a].version += 1;
        st[b].alive = false;
        st[b].version += 1;
        st[b].faces = Vec::new();
        let nbb = std::mem::take(&mut nb[b]);
        nb[a].remove(&b);
        for (n, l) in nbb {
            if n == a {
                continue;
            }
            nb[n].remove(&b);
            *nb[n].entry(a).or_insert(0.0) += l;
            *nb[a].entry(n).or_insert(0.0) += l;
        }
        let pairs: Vec<(usize, usize)> = nb[a].keys().map(|&n| (a.min(n), a.max(n))).collect();
        push(&mut heap, &mut stats, &st, &nb, pairs);
    }
    if stats.merges == 0 {
        return (c.clone(), stats);
    }
    (rebuild(&ctx, &st), stats)
}

/// New xatlas-like output: unchanged charts keep their vertices and UVs; a merged chart gets one vertex
/// per source vertex with its LSCM UVs, placed right of the atlas (the pack moves all charts later).
fn rebuild(ctx: &Ctx, st: &[ChartState]) -> Charts {
    let c = ctx.c;
    let nf = c.index.len() / 3;
    let mut owner = vec![-1i64; nf];
    let mut new_id = vec![-1i32; st.len()];
    let mut nid = 0;
    for (ci, s) in st.iter().enumerate() {
        if s.alive && !s.faces.is_empty() {
            new_id[ci] = nid;
            nid += 1;
            for &f in &s.faces {
                owner[f as usize] = ci as i64;
            }
        }
    }
    // Places of the merged charts.
    let mut offset: HashMap<usize, [f64; 2]> = HashMap::new();
    let mut cursor = c.width as f64 + 2.0;
    let mut height = c.height as f64;
    for (ci, s) in st.iter().enumerate() {
        if let (true, Some(uv)) = (s.alive, &s.uv) {
            let (mut lo, mut hi) = ([f64::MAX; 2], [f64::MIN; 2]);
            for (_, t) in uv {
                lo = [lo[0].min(t[0]), lo[1].min(t[1])];
                hi = [hi[0].max(t[0]), hi[1].max(t[1])];
            }
            offset.insert(ci, [cursor - lo[0], 1.0 - lo[1]]);
            cursor += hi[0] - lo[0] + 2.0;
            height = height.max(hi[1] - lo[1] + 2.0);
        }
    }
    let mut out = Charts { chart_count: nid as u32, width: cursor.ceil() as u32, height: height.ceil() as u32, ..Default::default() };
    let mut map: HashMap<(u64, u32), u32> = HashMap::new();
    for f in 0..nf {
        for k in 0..3 {
            let ov = c.index[3 * f + k];
            let o = owner[f];
            let merged = o >= 0 && st[o as usize].uv.is_some();
            let key = if merged { (o as u64, c.xref[ov as usize]) } else { (u64::MAX, ov) };
            let id = *map.entry(key).or_insert_with(|| {
                let id = out.xref.len() as u32;
                let src = c.xref[ov as usize];
                out.xref.push(src);
                if merged {
                    let uvl = st[o as usize].uv.as_ref().unwrap();
                    let t = uvl[uvl.binary_search_by_key(&src, |e| e.0).unwrap()].1;
                    let d = offset[&(o as usize)];
                    out.uv.push([(t[0] + d[0]) as f32, (t[1] + d[1]) as f32]);
                } else {
                    out.uv.push(c.uv[ov as usize]);
                }
                out.chart.push(if o >= 0 { new_id[o as usize] } else { c.chart[ov as usize] });
                id
            });
            out.index.push(id);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A unit cube cut into its 6 faces (6 charts): the merge step joins faces into larger charts
    /// (a box unfolds with no stretch), the seam gets shorter and no triangle is flipped.
    #[test]
    fn cube_faces_merge_without_stretch() {
        let pos: Vec<f32> = vec![0., 0., 0., 1., 0., 0., 1., 1., 0., 0., 1., 0., 0., 0., 1., 1., 0., 1., 1., 1., 1., 0., 1., 1.];
        let quads = [[0u32, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]];
        let mut c = Charts { chart_count: 6, width: 20, height: 4, ..Default::default() };
        let p = |v: u32| -> V3 { [pos[3 * v as usize] as f64, pos[3 * v as usize + 1] as f64, pos[3 * v as usize + 2] as f64] };
        for (qi, q) in quads.iter().enumerate() {
            let base = c.xref.len() as u32;
            // UV = the face in its own right-handed frame (positive orientation), then a shift.
            let (e1, e2) = (sub(p(q[1]), p(q[0])), sub(p(q[2]), p(q[0])));
            let n = cross(e1, e2);
            let y = cross(n, e1);
            let (lx, ly) = (len(e1), len(y));
            for &v in q {
                c.xref.push(v);
                let d = sub(p(v), p(q[0]));
                c.uv.push([(dot(d, e1) / lx) as f32 + 3.0 * qi as f32, (dot(d, y) / ly) as f32]);
                c.chart.push(qi as i32);
            }
            c.index.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
        }
        let (seam0, l20) = super::super::chart_metrics(&pos, &c);
        let rules = MergeRules { limit: l20 + 0.002, waste_slack: 0.0, max_extent: 10.0 };
        let (m, s) = merge_charts(&pos, &c, &rules, 2);
        let (seam1, l21) = super::super::chart_metrics(&pos, &m);
        assert!(s.merges >= 1 && m.chart_count < 6, "{s:?}");
        assert!(seam1 < seam0 - 0.5, "{seam0} {seam1}");
        assert!((seam0 - seam1 - s.seam_saved).abs() < 1e-9);
        assert!(l21 <= rules.limit + 1e-12);
        assert_eq!(m.index.len(), c.index.len());
        for t in m.index.chunks_exact(3) {
            let (a, b, d) = (m.uv[t[0] as usize], m.uv[t[1] as usize], m.uv[t[2] as usize]);
            assert!((b[0] - a[0]) * (d[1] - a[1]) - (d[0] - a[0]) * (b[1] - a[1]) > 0.0);
        }
        let (m2, s2) = merge_charts(&pos, &c, &rules, 1);
        assert_eq!((m.index.clone(), m.uv.clone(), s.clone()), (m2.index, m2.uv, s2));
        // A long side limit below 2 (two faces in a row) stops all merges.
        let (m3, s3) = merge_charts(&pos, &c, &MergeRules { max_extent: 1.5 / 6f64.sqrt(), ..rules }, 2);
        assert_eq!((s3.merges, m3.chart_count), (0, 6));
    }
}
