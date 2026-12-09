//! Agent-level stroke controls (hcsmith, not a Blender port). The brush kernels do not change: these controls
//! only decide how many times a stroke runs, scale the strength of the last pass, and keep the vertices outside a
//! region at their start positions.
//!
//! - `Region`: spheres and tubes around a path. During each pass the vertices outside get mask 1 (the kernels
//!   skip them); after each pass their positions and mask go back to the start values (a hard guarantee).
//! - Target displacement: full passes until the next pass goes past the target, then the last pass runs again from
//!   its start with strength x sqrt(f) (the brush strength is squared) until the measured depth is in the tolerance.
//!   A one point path measures the peak. A longer path measures the displaced surface at a path sample every
//!   radius/8: Blender 5.2 space stroke gives about half depth at the path ends (fewer dabs overlap there, and it
//!   has no end dab). So the controller spaces the dabs equally with a dab on each end, adds a pressure gain along
//!   the path and a dab with half the radius on each end (not for brushes that use the stroke direction). The gains
//!   come from a model (sum of the falloff of the dabs, non-negative least squares), then from the measured depths
//!   (up to 10 rounds from the start; the best round stays). The target is reached only when min and max along the
//!   path are in the tolerance.
//! - Target noise reduction (smooth): passes until the noise RMS is small enough. Noise = RMS distance of the
//!   measured vertices from a least-squares polynomial height field fitted to their START positions, so a
//!   smooth that sinks or flattens the surface also shows as noise.

use crate::brush::{Brush, apply_hardness};
use crate::mesh::SculptMesh;
use crate::stroke::{StrokeInput, run_stroke};
use glam::DVec3;
use hcsmith_core::bvh::{Bvh, Hit};

/// One region part, object local units.
#[derive(Clone, Debug)]
pub enum Region {
    Sphere { center: DVec3, radius: f64 },
    Tube { path: Vec<DVec3>, radius: f64 },
}

fn seg_dist(p: DVec3, a: DVec3, b: DVec3) -> f64 {
    let ab = b - a;
    let l2 = ab.length_squared();
    let t = if l2 > 0.0 { ((p - a).dot(ab) / l2).clamp(0.0, 1.0) } else { 0.0 };
    (a + ab * t - p).length()
}

/// Distance from a point to a polyline (one point = distance to that point).
pub fn polyline_dist(p: DVec3, path: &[DVec3]) -> f64 {
    if path.len() == 1 {
        return (p - path[0]).length();
    }
    path.windows(2).map(|w| seg_dist(p, w[0], w[1])).fold(f64::INFINITY, f64::min)
}

impl Region {
    /// Region radius (sphere or tube).
    pub fn radius(&self) -> f64 {
        match self {
            Region::Sphere { radius, .. } | Region::Tube { radius, .. } => *radius,
        }
    }
    /// Distance from `p` to the sphere centre or to the tube path.
    pub fn dist(&self, p: DVec3) -> f64 {
        match self {
            Region::Sphere { center, .. } => (p - *center).length(),
            Region::Tube { path, .. } => polyline_dist(p, path),
        }
    }
    pub fn contains(&self, p: DVec3) -> bool {
        match self {
            Region::Sphere { center, radius } => (p - *center).length() <= *radius,
            Region::Tube { path, radius } => polyline_dist(p, path) <= *radius,
        }
    }
    /// Patch centres for the noise fit: the sphere centre, or points along the tube path (spacing = radius).
    pub fn patches(&self) -> Vec<(DVec3, f64)> {
        match self {
            Region::Sphere { center, radius } => vec![(*center, *radius)],
            Region::Tube { path, radius } => path_samples(path, *radius).into_iter().map(|c| (c, *radius)).collect(),
        }
    }
}

/// Points along a polyline every `step` (both ends included).
pub fn path_samples(path: &[DVec3], step: f64) -> Vec<DVec3> {
    let mut out = vec![path[0]];
    for w in path.windows(2) {
        let len = (w[1] - w[0]).length();
        let n = (len / step.max(1e-12)).ceil().max(1.0) as usize;
        for k in 1..=n {
            out.push(w[0] + (w[1] - w[0]) * (k as f64 / n as f64));
        }
    }
    out
}

pub fn inside_any(regions: &[Region], p: DVec3) -> bool {
    regions.iter().any(|r| r.contains(p))
}

/// Mean signed offset as a judge measures it: the mean move along the start normal (+ out) of ALL vertices (also
/// the vertices that did not move) within 2/3 of the region radius from a region part, or without a region within
/// 2/3 of `radius` from `path`. None when no vertex is there. Local units.
pub fn inner_mean_offset(start: &[DVec3], start_n: &[DVec3], now: &[DVec3], regions: Option<&[Region]>, path: &[DVec3], radius: f64) -> Option<f64> {
    let inner = |p: DVec3| match regions {
        Some(rs) => rs.iter().any(|r| r.dist(p) <= r.radius() * 2.0 / 3.0),
        None => polyline_dist(p, path) <= radius * 2.0 / 3.0,
    };
    let (mut sum, mut k) = (0.0, 0usize);
    for v in 0..start.len() {
        if inner(start[v]) {
            sum += (now[v] - start[v]).dot(start_n[v]);
            k += 1;
        }
    }
    (k > 0).then(|| sum / k as f64)
}

/// Least-squares surface over one patch frame: an implicit quadric s(x) = u0 + z + t1 x + t2 y + Q(x, y, z) in the
/// patch frame (x = (p - c) / scale on u, v, n; the gradient at the centre is n + t1 u + t2 v), fitted by algebraic
/// distance (Taubin 1991; the sphere case is APSS, Guennebaud and Gross 2007), then a polynomial height field on the
/// distance h = s / |grad s| to it. The quadric takes the curvature (also two different curvatures or a saddle), so
/// the polynomial extrapolates into the region with a much smaller error than a polynomial alone. If the gradient
/// gets small on the patch, the fit uses a sphere, then a plane.
struct Fit {
    c: DVec3,
    u: DVec3,
    v: DVec3,
    n: DVec3,
    scale: f64,
    /// u0, t1, t2, axx, ayy, azz, axy, axz, ayz (patch frame)
    q: [f64; 9],
    deg: usize,
    coef: Vec<f64>,
    /// robust fit: the distance (scaled) above which a point does not follow the base (0 = not robust)
    rob: f64,
}

fn monomials(x: f64, y: f64, deg: usize, out: &mut Vec<f64>) {
    out.clear();
    for d in 0..=deg {
        for i in 0..=d {
            out.push(x.powi((d - i) as i32) * y.powi(i as i32));
        }
    }
}

fn solve(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Option<Vec<f64>> {
    let n = b.len();
    for col in 0..n {
        let piv = (col..n).max_by(|&i, &j| a[i][col].abs().total_cmp(&a[j][col].abs()))?;
        if a[piv][col].abs() < 1e-14 {
            return None;
        }
        a.swap(col, piv);
        b.swap(col, piv);
        for r in col + 1..n {
            let f = a[r][col] / a[col][col];
            for k in col..n {
                a[r][k] -= f * a[col][k];
            }
            b[r] -= f * b[col];
        }
    }
    let mut x = vec![0.0; n];
    for r in (0..n).rev() {
        let s: f64 = (r + 1..n).map(|k| a[r][k] * x[k]).sum();
        x[r] = (b[r] - s) / a[r][r];
    }
    Some(x)
}

/// Least squares: rows of `k` values, right side `rhs`.
fn lsq(rows: &[(Vec<f64>, f64)], k: usize) -> Option<Vec<f64>> {
    let mut ata = vec![vec![0.0; k]; k];
    let mut atb = vec![0.0; k];
    for (row, h) in rows {
        for i in 0..k {
            atb[i] += row[i] * h;
            for j in 0..k {
                ata[i][j] += row[i] * row[j];
            }
        }
    }
    for (i, r) in ata.iter_mut().enumerate() {
        r[i] += 1e-12;
    }
    solve(ata, atb)
}

impl Fit {
    /// Fit over the plane through `c` with normal `n`; `check`: more points where the gradient must not be small.
    /// The ring points get the weight ((1.75 - d) / 0.75)^2 (d = distance from `c` / scale, at least 0.01): the
    /// points near the region count more, because the fit extrapolates from there. The degree of the polynomial
    /// (0, 2, 4 or 6) is the one that predicts the inner third of the ring best from the outer part (a hold-out test of
    /// the extrapolation): on a clean curved ring that is 6, on a noisy ring a lower degree (less noise carried in).
    /// The quadric is robust (round 5): 4 IRLS steps with the Tukey biweight, c = 4.685 x 1.4826 x median |distance|.
    /// Ring points of another surface part (a capsule cap past a seam) then do not bend the base; `rob` keeps c.
    fn new(pts: &[DVec3], check: &[DVec3], n: DVec3, c: DVec3, scale: f64) -> Option<Fit> {
        let u = n.any_orthonormal_vector();
        let v = n.cross(u);
        if pts.len() < 3 {
            return None;
        }
        let mut fit = Fit { c, u, v, n, scale, q: [0.0; 9], deg: 1, coef: Vec::new(), rob: 0.0 };
        let local: Vec<[f64; 3]> = pts.iter().map(|p| fit.local(*p)).collect();
        let wr: Vec<f64> = local.iter().map(|&[x, y, z]| ((1.75 - (x * x + y * y + z * z).sqrt()) / 0.75).clamp(0.1, 1.0).powi(2)).collect();
        let mut tries: Vec<[f64; 9]> = Vec::new();
        if pts.len() >= 30 {
            let rows: Vec<(Vec<f64>, f64)> =
                local.iter().zip(&wr).map(|(&[x, y, z], &w)| (vec![w, w * x, w * y, w * x * x, w * y * y, w * z * z, w * x * y, w * x * z, w * y * z], -z * w)).collect();
            if let Some(q) = lsq(&rows, 9) {
                let mut q9 = [q[0], q[1], q[2], q[3], q[4], q[5], q[6], q[7], q[8]];
                // IRLS with the Tukey biweight (round 5): a cap or a feature in the ring does not bend the base; scale = 1.4826 x median |distance| (at least 1e-4 x scale)
                for _ in 0..4 {
                    fit.q = q9;
                    let e: Vec<f64> = pts.iter().map(|p| fit.base_dist(*p).0 / scale).collect();
                    let mut a: Vec<f64> = e.iter().map(|x| x.abs()).collect();
                    a.sort_by(f64::total_cmp);
                    let sig = (1.4826 * a[a.len() / 2]).max(1e-4);
                    let tw: Vec<f64> = e.iter().map(|x| (1.0 - (x / (4.685 * sig)).powi(2)).max(0.0).powi(2)).collect();
                    let rows: Vec<(Vec<f64>, f64)> = local
                        .iter()
                        .zip(wr.iter().zip(&tw))
                        .map(|(&[x, y, z], (&w0, &t))| {
                            let w = w0 * t;
                            (vec![w, w * x, w * y, w * x * x, w * y * y, w * z * z, w * x * y, w * x * z, w * y * z], -z * w)
                        })
                        .collect();
                    match lsq(&rows, 9) {
                        Some(q) => q9 = [q[0], q[1], q[2], q[3], q[4], q[5], q[6], q[7], q[8]],
                        None => break,
                    }
                    fit.rob = 4.685 * sig;
                }
                fit.q = [0.0; 9];
                tries.push(q9);
            }
        }
        if pts.len() >= 12 {
            let rows: Vec<(Vec<f64>, f64)> = local.iter().zip(&wr).map(|(&[x, y, z], &w)| (vec![w, w * x, w * y, w * (x * x + y * y + z * z)], -z * w)).collect();
            if let Some(q) = lsq(&rows, 4) {
                tries.push([q[0], q[1], q[2], q[3], q[3], q[3], 0.0, 0.0, 0.0]);
            }
        }
        // the first base with |grad s| >= 0.5 at all points (the gradient is >= 1 at the centre), else a plane
        let rob_q = fit.rob;
        fit.rob = 0.0;
        for (i, q) in tries.into_iter().enumerate() {
            fit.q = q;
            if pts.iter().chain(check).all(|p| fit.grad(fit.local(*p)).length() >= 0.5) {
                if i == 0 && pts.len() >= 30 {
                    fit.rob = rob_q;
                }
                break;
            }
            fit.q = [0.0; 9];
        }
        // the polynomial uses the Tukey weights of the robust quadric too: an outlier of the base (a cap past a seam)
        // does not pull the polynomial
        let tw: Vec<f64> =
            pts.iter().map(|p| if fit.rob > 0.0 { (1.0 - (fit.base_dist(*p).0 / scale / fit.rob).powi(2)).max(0.0).powi(2) } else { 1.0 }).collect();
        let wr: Vec<f64> = wr.iter().zip(&tw).map(|(a, b)| a * b).collect();
        let hs: Vec<(f64, f64, f64)> = pts
            .iter()
            .map(|p| {
                let [x, y, _] = fit.local(*p);
                (x, y, fit.base_dist(*p).0)
            })
            .collect();
        let poly = |idx: &[usize], deg: usize| -> Option<Vec<f64>> {
            let k = (deg + 1) * (deg + 2) / 2;
            let mut row = Vec::with_capacity(k);
            let rows: Vec<(Vec<f64>, f64)> = idx
                .iter()
                .map(|&i| {
                    let (x, y, h) = hs[i];
                    monomials(x, y, deg, &mut row);
                    (row.iter().map(|r| r * wr[i]).collect(), h * wr[i])
                })
                .collect();
            lsq(&rows, k)
        };
        let k_of = |d: usize| (d + 1) * (d + 2) / 2;
        let all: Vec<usize> = (0..pts.len()).collect();
        let fits_count = |d: usize, m: usize| 2 * m >= 5 * k_of(d);
        fit.deg = if fits_count(2, pts.len()) { 2 } else if pts.len() >= 3 * k_of(1) { 1 } else { 0 };
        if fits_count(4, pts.len()) {
            // hold-out: the inner third of the ring (by distance in the patch plane) from the rest
            let mut by_r: Vec<usize> = all.clone();
            by_r.sort_by(|&a, &b| (hs[a].0.hypot(hs[a].1)).total_cmp(&hs[b].0.hypot(hs[b].1)));
            let (inner, outer) = by_r.split_at(by_r.len() / 3);
            let mut best = (f64::INFINITY, fit.deg);
            for d in [0, 2, 4, 6] {
                if !fits_count(d, outer.len()) {
                    break;
                }
                let Some(cf) = poly(outer, d) else { break };
                let mut row = Vec::new();
                let err = inner
                    .iter()
                    .map(|&i| {
                        let (x, y, h) = hs[i];
                        monomials(x, y, d, &mut row);
                        tw[i] * (h - row.iter().zip(&cf).map(|(a, b)| a * b).sum::<f64>()).powi(2)
                    })
                    .sum::<f64>();
                // a higher degree only when it is clearly better (half the squared error): on a noisy ring the
                // differences are noise, and a higher degree carries more of the ring noise into the region
                if err < 0.5 * best.0 || best.0.is_infinite() {
                    best = (err, d);
                }
            }
            fit.deg = best.1;
        }
        fit.coef = poly(&all, fit.deg)?;
        Some(fit)
    }
    fn local(&self, p: DVec3) -> [f64; 3] {
        let d = (p - self.c) / self.scale;
        [d.dot(self.u), d.dot(self.v), d.dot(self.n)]
    }
    /// Gradient of s in the patch frame.
    fn grad(&self, [x, y, z]: [f64; 3]) -> DVec3 {
        let [_, t1, t2, axx, ayy, azz, axy, axz, ayz] = self.q;
        DVec3::new(t1 + 2.0 * axx * x + axy * y + axz * z, t2 + axy * x + 2.0 * ayy * y + ayz * z, 1.0 + axz * x + ayz * y + 2.0 * azz * z)
    }
    /// Distance from the base surface (+ = the n side) and the direction of its gradient at `p` (world).
    fn base_dist(&self, p: DVec3) -> (f64, DVec3) {
        let l = self.local(p);
        let [x, y, z] = l;
        let [u0, t1, t2, axx, ayy, azz, axy, axz, ayz] = self.q;
        let s = u0 + z + t1 * x + t2 * y + axx * x * x + ayy * y * y + azz * z * z + axy * x * y + axz * x * z + ayz * y * z;
        let g = self.grad(l);
        let gl = g.length().max(1e-12);
        (s / gl * self.scale, (self.u * g.x + self.v * g.y + self.n * g.z) / gl)
    }
    /// Distance from the base minus the polynomial: the distance from the fitted surface.
    fn resid(&self, p: DVec3) -> f64 {
        self.base_dist(p).0 - self.poly_at(p)
    }
    /// The polynomial at the patch-plane place of `p`: the extrapolated distance of the surface from the base.
    fn poly_at(&self, p: DVec3) -> f64 {
        let [x, y, _] = self.local(p);
        let mut row = Vec::new();
        monomials(x, y, self.deg, &mut row);
        row.iter().zip(&self.coef).map(|(a, b)| a * b).sum::<f64>()
    }
}

/// Mesh neighbours (the `nb_off` / `nb` lists of `SculptMesh`).
pub struct Nbrs<'a> {
    pub off: &'a [u32],
    pub nb: &'a [u32],
}

impl Nbrs<'_> {
    fn of(&self, v: usize) -> &[u32] {
        &self.nb[self.off[v] as usize..self.off[v + 1] as usize]
    }
}

/// Biharmonic fill (fairing as Kobbelt 1998 "Discrete fairing" and Liepa 2003 "Filling holes in meshes", on a
/// scalar) of the correction to the fitted surface (base + polynomial): the correction y of each measured vertex
/// minimises the sum over the measured vertices and their neighbours w of (y_w - mean of y over the neighbours of
/// w)^2 (umbrella operator), with y fixed outside (= base distance - polynomial at the start position: those
/// vertices do not move). The polynomial gives the shape from the full ring (a fill from the border alone does not
/// see a bump of the base inside the region); the fill makes the target meet the surface next to the region. A
/// smooth correction of up to degree 3 is filled exactly on a regular mesh. A row uses the fit of its vertex w; a
/// neighbour with another fit gets the difference of the two fitted surfaces at its start position. A fixed vertex
/// with |base distance| > `rob` of its fit (an outlier of the robust quadric) counts as on the fitted surface
/// (value 0), so a feature next to the region does not pull the target. Conjugate gradients on the normal
/// equations, start value 0. The returned y is added to the polynomial.
fn biharmonic_fill(pos: &[DVec3], nbrs: &Nbrs, verts: &[(u32, usize)], fits: &[Fit], fit_of: &dyn Fn(usize) -> Option<usize>) -> Option<Vec<f64>> {
    let n = verts.len();
    let mut unk = std::collections::HashMap::with_capacity(n);
    for (i, &(v, f)) in verts.iter().enumerate() {
        unk.insert(v as usize, (i, f));
    }
    // rows: the measured vertices and their neighbours (the fill is then smooth across the region border)
    let mut row_v: Vec<usize> = verts.iter().map(|&(v, _)| v as usize).collect();
    let mut seen: std::collections::HashSet<usize> = row_v.iter().copied().collect();
    for i in 0..row_v.len() {
        for &w in nbrs.of(row_v[i]) {
            if seen.insert(w as usize) {
                row_v.push(w as usize);
            }
        }
    }
    // the fixed values: the mean of base distance - polynomial over the not measured vertices within 3 rings, in
    // the frame of the fit of the vertex; the noise of noisy surroundings then does not go into the region, a
    // smooth misfit stays. An outlier of the robust quadric counts as on the fitted surface (value 0).
    let val = |f: &Fit, p: DVec3| {
        let h = f.base_dist(p).0;
        if f.rob > 0.0 && (h / f.scale).abs() > f.rob { 0.0 } else { h - f.poly_at(p) }
    };
    let mut fixed: std::collections::HashMap<usize, (usize, f64)> = std::collections::HashMap::new();
    for &w in &row_v {
        for &x in nbrs.of(w) {
            let x = x as usize;
            if unk.contains_key(&x) || fixed.contains_key(&x) {
                continue;
            }
            let Some(fx) = fit_of(x) else { continue };
            let mut near = vec![x];
            let mut front = vec![x];
            for _ in 0..3 {
                let mut next = Vec::new();
                for &a in &front {
                    for &b in nbrs.of(a) {
                        let b = b as usize;
                        if !unk.contains_key(&b) && !near.contains(&b) {
                            near.push(b);
                            next.push(b);
                        }
                    }
                }
                front = next;
            }
            let m = near.iter().map(|&y| val(&fits[fx], pos[y])).sum::<f64>() / near.len() as f64;
            fixed.insert(x, (fx, m));
        }
    }
    // F_w = y_w - mean of y over the neighbours of w (umbrella), in the frame of the base of w; a linear form
    let lap = |w: usize| -> Option<(Vec<(usize, f64)>, f64)> {
        let fw = unk.get(&w).map(|x| x.1).or_else(|| fit_of(w))?;
        let nb = nbrs.of(w);
        if nb.is_empty() {
            return None;
        }
        let k = 1.0 / nb.len() as f64;
        let mut terms: Vec<(usize, f64)> = Vec::new();
        let mut cst = 0.0;
        for (x, c) in std::iter::once((w, 1.0)).chain(nb.iter().map(|&x| (x as usize, -k))) {
            match unk.get(&x) {
                Some(&(i, fx)) => {
                    terms.push((i, c));
                    if fx != fw {
                        cst += c * (fits[fw].resid(pos[x]) - fits[fx].resid(pos[x]));
                    }
                }
                None => {
                    let &(fx, m) = fixed.get(&x)?;
                    cst += c * (m + if fx != fw { fits[fw].resid(pos[x]) - fits[fx].resid(pos[x]) } else { 0.0 });
                }
            }
        }
        Some((terms, cst))
    };
    let rows: Vec<(Vec<(usize, f64)>, f64)> = row_v.iter().filter_map(|&w| lap(w)).collect();
    // minimise |A y + b|^2: CG on A^T A y = -A^T b
    let apply = |y: &[f64]| -> Vec<f64> {
        let mut out = vec![0.0; n];
        for (t, _) in &rows {
            let r: f64 = t.iter().map(|&(i, c)| c * y[i]).sum();
            for &(i, c) in t {
                out[i] += c * r;
            }
        }
        out
    };
    let mut rhs = vec![0.0; n];
    for (t, b) in &rows {
        for &(i, c) in t {
            rhs[i] -= c * b;
        }
    }
    let mut y = vec![0.0; n];
    let ay = apply(&y);
    let mut r: Vec<f64> = (0..n).map(|i| rhs[i] - ay[i]).collect();
    let mut p = r.clone();
    let mut rr: f64 = r.iter().map(|x| x * x).sum();
    let r0 = rhs.iter().map(|x| x * x).sum::<f64>().max(1e-300);
    for _ in 0..(20 * n).max(200) {
        if rr <= 1e-24 * r0 {
            break;
        }
        let ap = apply(&p);
        let pap: f64 = p.iter().zip(&ap).map(|(a, b)| a * b).sum();
        if pap <= 0.0 {
            break;
        }
        let a = rr / pap;
        for i in 0..n {
            y[i] += a * p[i];
            r[i] -= a * ap[i];
        }
        let rr1: f64 = r.iter().map(|x| x * x).sum();
        for i in 0..n {
            p[i] = r[i] + rr1 / rr * p[i];
        }
        rr = rr1;
    }
    y.iter().all(|x| x.is_finite()).then_some(y)
}

/// Noise measure: fits made once from the start positions, then evaluated for any later positions.
///
/// Round 4: the polynomial alone, fitted on the ring and extrapolated into the region, sank or rose on a curved
/// surface (neutral tests: up to 0.27 mm on a torus at radius 0.08 m, 0.1 mm on a 0.3 m sphere at radius 0.1 m).
/// The fit now has an implicit quadric under the polynomial, weights near the region, a degree from a hold-out
/// test, and an offset safety net (`fit_offsets`). The aim is the one of Taubin lambda/mu smoothing (Taubin 1995):
/// remove the noise, keep the mean place.
///
/// Round 5: on a capsule with the region 1 cm from the cap seam (bench P10s) the extrapolated polynomial missed by
/// +0.42 mm, and a ring of 1.3 x the region took the cap into the base (-0.59 mm). The quadric and the polynomial are
/// now robust (Tukey weights), `biharmonic_fill` adds a correction so that the target meets the surface next to the
/// region, and `sculpt_displace` uses the patches of the region when it has one. Known limit: a region that crosses
/// a C1 seam (a cylinder into its cap) still misses by up to 0.7 mm; the cap is then no outlier of the quadric.
pub struct NoiseMeter {
    /// (vertex, fit index)
    verts: Vec<(u32, usize)>,
    fits: Vec<Fit>,
    /// target distance from the base of each `verts` entry (biharmonic fill, else the polynomial)
    tgt: Vec<f64>,
    /// residual of each `verts` entry at the start positions (base distance - target)
    res0: Vec<f64>,
    /// offset of each fit (unweighted mean of `res0`, shrunk toward the mean of all)
    off: Vec<f64>,
}

/// Offset of each fit (safety net when the fit sank): the mean m of `res0` of its vertices with weights `w` (their
/// mean is the true surface when the noise has a zero mean), only the part above 3 standard errors SE:
/// off = sign(m) x max(0, |m| - 3 SE) (a soft threshold). A good fit keeps its place: m is then noise only, and a
/// full move to m would carry the mean of this noise sample (in the neutral tests worse than the ring fit).
fn fit_offsets(verts: &[(u32, usize)], res0: &[f64], nfits: usize, w: impl Fn(u32) -> f64) -> Vec<f64> {
    let (mut sw, mut sw2, mut swr) = (vec![0.0; nfits], vec![0.0; nfits], vec![0.0; nfits]);
    for (&(v, f), &r) in verts.iter().zip(res0) {
        let k = w(v);
        sw[f] += k;
        sw2[f] += k * k;
        swr[f] += k * r;
    }
    let mean: Vec<f64> = (0..nfits).map(|f| if sw[f] > 0.0 { swr[f] / sw[f] } else { 0.0 }).collect();
    let mut var = vec![0.0; nfits];
    for (&(v, f), &r) in verts.iter().zip(res0) {
        var[f] += w(v) * (r - mean[f]).powi(2);
    }
    (0..nfits)
        .map(|f| {
            if sw[f] <= 0.0 || mean[f] == 0.0 {
                return 0.0;
            }
            // SE^2 of a weighted mean: variance x sum(w^2) / sum(w)^2
            let se2 = var[f] / sw[f] * sw2[f] / (sw[f] * sw[f]);
            mean[f].signum() * (mean[f].abs() - 3.0 * se2.sqrt()).max(0.0)
        })
        .collect()
}

impl NoiseMeter {
    /// `measured`: the vertices to measure. `patches`: (centre, radius); each vertex uses the fit of its nearest
    /// centre. A fit uses the NOT measured vertices within 1.75 x radius of its centre that face the patch side
    /// (normal . patch normal >= 0.5), or all of them when that ring has fewer than 30 vertices. A fit on the noisy
    /// vertices themselves follows their noise (most at the region border) and shows the noise too small.
    /// The degree of the polynomial: see `Fit::new`.
    pub fn new(pos: &[DVec3], normals: &[DVec3], nbrs: &Nbrs, measured: &[u32], patches: &[(DVec3, f64)]) -> Option<NoiseMeter> {
        if measured.is_empty() || patches.is_empty() {
            return None;
        }
        let mut is_measured = vec![false; pos.len()];
        for &v in measured {
            is_measured[v as usize] = true;
        }
        let mut fits = Vec::new();
        let mut fit_of_patch = Vec::new();
        for &(c, r) in patches {
            let own: Vec<u32> = measured.iter().copied().filter(|&v| (pos[v as usize] - c).length() <= 1.25 * r).collect();
            let n = own.iter().map(|&v| normals[v as usize]).sum::<DVec3>().normalize_or_zero();
            if n == DVec3::ZERO || own.iter().any(|&v| normals[v as usize].dot(n) < 0.2) {
                fit_of_patch.push(None); // not a height field over one plane
                continue;
            }
            let near: Vec<usize> = (0..pos.len()).filter(|&v| (pos[v] - c).length() <= 1.75 * r && normals[v].dot(n) >= 0.5).collect();
            // the ring around the measured vertices first: the reference is then the surface that the
            // surroundings give, not a surface that follows the noise of the region
            let ring: Vec<DVec3> = near.iter().filter(|&&v| !is_measured[v]).map(|&v| pos[v]).collect();
            let pts: Vec<DVec3> = if ring.len() >= 30 { ring } else { near.iter().map(|&v| pos[v]).collect() };
            let check: Vec<DVec3> = own.iter().map(|&v| pos[v as usize]).collect();
            match Fit::new(&pts, &check, n, c, r) {
                Some(f) => {
                    fit_of_patch.push(Some(fits.len()));
                    fits.push(f);
                }
                None => fit_of_patch.push(None),
            }
        }
        let mut verts = Vec::with_capacity(measured.len());
        for &v in measured {
            let p = pos[v as usize];
            let best = patches.iter().enumerate().min_by(|a, b| (p - a.1.0).length_squared().total_cmp(&(p - b.1.0).length_squared())).map(|x| x.0)?;
            verts.push((v, fit_of_patch[best]?));
        }
        let poly: Vec<f64> = verts.iter().map(|&(v, f)| fits[f].poly_at(pos[v as usize])).collect();
        // the base of a vertex outside: the one of the nearest patch with a fit
        let with_fit: Vec<(DVec3, usize)> = patches.iter().zip(&fit_of_patch).filter_map(|(p, f)| f.map(|f| (p.0, f))).collect();
        let fit_of = |w: usize| with_fit.iter().min_by(|a, b| (pos[w] - a.0).length_squared().total_cmp(&(pos[w] - b.0).length_squared())).map(|x| x.1);
        let tgt = match biharmonic_fill(pos, nbrs, &verts, &fits, &fit_of) {
            Some(y) => poly.iter().zip(&y).map(|(a, b)| a + b).collect(),
            None => poly.clone(),
        };
        let res0: Vec<f64> = verts.iter().zip(&tgt).map(|(&(v, f), t)| fits[f].base_dist(pos[v as usize]).0 - t).collect();
        let off = fit_offsets(&verts, &res0, fits.len(), |_| 1.0);
        Some(NoiseMeter { verts, fits, tgt, res0, off })
    }
    /// Noise RMS: distance from the reference surface + offset (the start noise has a zero mean on it).
    pub fn rms(&self, pos: &[DVec3]) -> f64 {
        let s: f64 = self.verts.iter().zip(&self.tgt).map(|(&(v, f), t)| (self.fits[f].base_dist(pos[v as usize]).0 - t - self.off[f]).powi(2)).sum();
        (s / self.verts.len().max(1) as f64).sqrt()
    }
    /// Mean offset that the correction adds to the plain fit (local units, + = out along the fit normal).
    pub fn mean_correction(&self) -> f64 {
        self.verts.iter().map(|&(_, f)| self.off[f]).sum::<f64>() / self.verts.len().max(1) as f64
    }
    pub fn count(&self) -> usize {
        self.verts.len()
    }
    /// Smooth mode "fit": move each measured vertex toward its fitted surface + offset (along the fit normal) by
    /// `factor(v)` (0..1) of its residual. The offsets use the factors as weights, so from the start positions
    /// the sum of the moves is 0 (no inward or outward bias of the region).
    pub fn relax(&self, pos: &mut [DVec3], factor: impl Fn(u32) -> f64) {
        let k = |v: u32| factor(v).clamp(0.0, 1.0);
        let off = fit_offsets(&self.verts, &self.res0, self.fits.len(), k);
        for (&(v, f), t) in self.verts.iter().zip(&self.tgt) {
            let kv = k(v);
            if kv > 0.0 {
                // the point at the target distance + offset from the base (along its gradient; 3 steps for a
                // curved base), then kv of the way
                let p0 = pos[v as usize];
                let mut q = p0;
                for _ in 0..3 {
                    let (h, dir) = self.fits[f].base_dist(q);
                    q -= dir * (h - t - off[f]);
                }
                pos[v as usize] = p0 + (q - p0) * kv;
            }
        }
    }
}

/// What the caller asks.
#[derive(Clone, Debug)]
pub struct Control {
    /// Passes when there is no target.
    pub repeat: usize,
    /// Peak displacement along the start vertex normal (local units), in the brush direction.
    pub target_displacement: Option<f64>,
    /// 0..1: asked noise reduction (smooth).
    pub target_noise_reduction: Option<f64>,
    pub max_repeat: usize,
    /// Relative tolerance of the target displacement.
    pub tolerance: f64,
    /// Smallest absolute tolerance (local units).
    pub tolerance_abs: f64,
    pub regions: Option<Vec<Region>>,
    /// No vertex moves against the brush direction (along its start normal).
    pub one_sided: bool,
    /// Measure noise (smooth brush).
    pub measure_noise: bool,
    /// Measure the displacement along the path (result: `path`).
    pub path_stats: bool,
}

/// Displacement along the path in the brush direction (local units): the displaced surface at each path sample
/// (barycentric mix of the displacement of the 3 corners of the start triangle under the sample).
#[derive(Clone, Debug, Default)]
pub struct PathStats {
    pub min: f64,
    pub mean: f64,
    pub max: f64,
    pub samples: usize,
    /// Start position of the sample with the smallest displacement.
    pub min_at: DVec3,
    /// The same at the vertex nearest to each sample (a sharp groove is less deep there than on its line).
    pub vert_min: f64,
    pub vert_mean: f64,
    pub vert_max: f64,
    /// Correction rounds of the gain along the path (0 = no target or a one point path).
    pub rounds: usize,
}

/// One path sample: the start position on the surface, the corners and barycentric weights
/// of the start triangle there, and the nearest vertex. `on` = false: not measured (outside the region or masked).
#[derive(Clone, Debug)]
struct Sample {
    p: DVec3,
    tri: [u32; 3],
    bary: [f64; 3],
    v: u32,
    on: bool,
}

#[derive(Clone, Debug, Default)]
pub struct ControlResult {
    pub passes: usize,
    pub dabs: usize,
    pub overlap: f64,
    pub max_projection: f64,
    /// Strength of the last pass (target displacement scales it).
    pub last_strength: f64,
    /// Peak displacement in the brush direction, local units.
    pub peak: f64,
    pub target_ok: Option<bool>,
    pub noise_before: Option<f64>,
    pub noise_after: Option<f64>,
    pub noise_verts: usize,
    pub noise_ok: Option<bool>,
    /// Why a target was not reached.
    pub note: Option<String>,
    pub verts_inside: usize,
    /// Dabs of the first pass that were checked against the region, and how many of them lie outside it.
    pub dabs_checked: usize,
    pub dabs_outside_region: usize,
    pub path: Option<PathStats>,
    /// Noise RMS that the target asks (local units).
    pub noise_asked: Option<f64>,
    /// smooth "fit": mean offset of the fitted surface to the mean of the start positions (local units)
    pub fit_correction: Option<f64>,
}

struct Runner<'a> {
    m: &'a mut SculptMesh,
    input: StrokeInput,
    regions: Option<&'a [Region]>,
    start: Vec<DVec3>,
    start_n: Vec<DVec3>,
    inside: Option<Vec<bool>>,
    sign: f64,
    one_sided: bool,
    meter: Option<std::rc::Rc<NoiseMeter>>,
    last_dabs: usize,
    res: ControlResult,
}

impl Runner<'_> {
    fn pass(&mut self, brush: &Brush) {
        if brush.smooth_fit {
            return self.fit_pass(brush);
        }
        let saved_mask = self.inside.as_ref().map(|ins| {
            let s = self.m.mask.clone();
            for (v, &i) in ins.iter().enumerate() {
                if !i {
                    self.m.mask[v] = 1.0;
                }
            }
            s
        });
        let r = run_stroke(self.m, brush, &self.input);
        if self.res.passes == 0
            && let Some(rs) = self.regions
        {
            // the dab centres of the first pass are on the start surface: count those that the region cuts off.
            // A dab counts as inside only when its centre is in the inner part of a region part (margin = half of
            // the smaller of the dab radius and the region radius): near the border the region stops most of it.
            self.res.dabs_checked = r.dabs.len();
            self.res.dabs_outside_region = r
                .dabs
                .iter()
                .filter(|d| !rs.iter().any(|g| g.dist(d.location) <= g.radius() - 0.5 * d.radius.min(g.radius())))
                .count();
        }
        self.res.dabs += r.dabs.len();
        self.last_dabs = r.dabs.len();
        self.res.overlap = r.overlap;
        self.res.max_projection = self.res.max_projection.max(r.max_projection);
        if let (Some(ins), Some(saved)) = (&self.inside, saved_mask) {
            for (v, &i) in ins.iter().enumerate() {
                if !i {
                    self.m.mask[v] = saved[v];
                    self.m.pos[v] = self.start[v];
                }
            }
        }
        if self.one_sided {
            for v in 0..self.m.len() {
                let d = self.m.pos[v] - self.start[v];
                let along = d.dot(self.start_n[v]) * self.sign;
                if along < 0.0 {
                    self.m.pos[v] -= self.start_n[v] * along * self.sign;
                }
            }
        }
        self.m.tag_positions_changed();
        self.res.passes += 1;
        self.res.last_strength = brush.strength;
    }
    /// Smooth mode "fit" (hcsmith, not Blender): factor = strength^2 x pressure x falloff(distance to the
    /// stroke path, radius) x (1 - mask); the vertices outside the region are not measured, so they do not move.
    fn fit_pass(&mut self, brush: &Brush) {
        let Some(meter) = self.meter.clone() else { return };
        let r = self.input.radius.iter().cloned().fold(0.0, f64::max);
        let k = brush.strength * brush.strength * self.input.pressure[0];
        let (start, path, mask) = (&self.start, &self.input.path, &self.m.mask);
        let fac = |v: u32| k * brush.curve.strength(polyline_dist(start[v as usize], path), r) * (1.0 - mask[v as usize]);
        meter.relax(&mut self.m.pos, fac);
        self.m.tag_positions_changed();
        self.last_dabs = 0;
        self.res.passes += 1;
        self.res.last_strength = brush.strength;
    }
    fn peak(&self) -> f64 {
        let mut best: f64 = 0.0;
        for v in 0..self.m.len() {
            if self.inside.as_ref().is_some_and(|ins| !ins[v]) {
                continue;
            }
            best = best.max((self.m.pos[v] - self.start[v]).dot(self.start_n[v]) * self.sign);
        }
        best
    }
    fn restore(&mut self, snap: &[DVec3]) {
        self.m.pos.copy_from_slice(snap);
        self.m.tag_positions_changed();
    }
    fn disp(&self, v: u32) -> f64 {
        (self.m.pos[v as usize] - self.start[v as usize]).dot(self.start_n[v as usize]) * self.sign
    }
    /// Displacement in the brush direction of the surface at each measured sample (None = not measured).
    fn depths(&self, samples: &[Sample]) -> Vec<Option<f64>> {
        samples.iter().map(|s| s.on.then(|| (0..3).map(|i| s.bary[i] * self.disp(s.tri[i])).sum())).collect()
    }
    fn path_stats(&self, samples: &[Sample]) -> Option<PathStats> {
        let d = self.depths(samples);
        let inf = f64::INFINITY;
        let mut st = PathStats { min: inf, max: -inf, vert_min: inf, vert_max: -inf, ..Default::default() };
        let (mut sum, mut vsum) = (0.0, 0.0);
        for (k, x) in d.iter().enumerate() {
            if let Some(x) = *x {
                if x < st.min {
                    st.min = x;
                    st.min_at = samples[k].p;
                }
                st.max = st.max.max(x);
                sum += x;
                let y = self.disp(samples[k].v);
                st.vert_min = st.vert_min.min(y);
                st.vert_max = st.vert_max.max(y);
                vsum += y;
                st.samples += 1;
            }
        }
        if st.samples == 0 {
            return None;
        }
        st.mean = sum / st.samples as f64;
        st.vert_mean = vsum / st.samples as f64;
        Some(st)
    }
    /// The target loop: full passes until `measure` reaches the target, then the last pass again with a lower
    /// strength (secant on f, strength x sqrt(f)).
    fn target_loop(&mut self, brush: &Brush, target: f64, tol: f64, max_repeat: usize, measure: &dyn Fn(&Runner) -> f64) {
        let mut p0 = 0.0;
        loop {
            let snap = self.m.pos.clone();
            self.pass(brush);
            let p = measure(self);
            if p >= target - tol {
                if p > target + tol {
                    // the last pass went past the target: run it again with a lower strength (secant on f)
                    let mut f = ((target - p0) / (p - p0)).clamp(1e-6, 1.0);
                    let mut best = (f64::INFINITY, self.m.pos.clone(), brush.strength, p);
                    for _ in 0..12 {
                        self.restore(&snap);
                        self.res.passes -= 1;
                        self.res.dabs -= self.last_dabs;
                        let mut b = brush.clone();
                        b.strength = brush.strength * f.sqrt();
                        self.pass(&b);
                        let q = measure(self);
                        if (q - target).abs() < best.0 {
                            best = ((q - target).abs(), self.m.pos.clone(), b.strength, q);
                        }
                        if (q - target).abs() <= tol || q <= p0 {
                            break;
                        }
                        f = (f * (target - p0) / (q - p0)).clamp(1e-6, 1.0);
                    }
                    self.restore(&best.1);
                    self.res.last_strength = best.2;
                }
                break;
            }
            if p - p0 <= tol * 1e-3 {
                self.res.note = Some("the last pass did not move the displacement (mask, region or radius_m too small?)".into());
                break;
            }
            if self.res.passes >= max_repeat {
                self.res.note = Some(format!("max_repeat ({max_repeat}) passes ran before the target"));
                break;
            }
            p0 = p;
        }
    }
}

/// Path samples on the start surface: the path points go to the nearest surface point, then one sample every
/// `step` along that polyline (both ends included). A path with one point (or no length) gives one sample.
fn surface_samples(pos: &[DVec3], tris: &[[u32; 3]], path: &[DVec3], step: f64) -> Vec<(f64, Hit)> {
    let bvh = Bvh::new(tris.iter().map(|t| [pos[t[0] as usize], pos[t[1] as usize], pos[t[2] as usize]]).collect());
    let hit = |p: DVec3| bvh.closest(p, f64::INFINITY);
    let Some(h0) = hit(path[0]) else { return Vec::new() };
    let proj: Vec<DVec3> = path.iter().map(|&p| hit(p).map(|h| h.point).unwrap_or(p)).collect();
    let total: f64 = proj.windows(2).map(|w| (w[1] - w[0]).length()).sum();
    if total <= 0.0 {
        return vec![(0.0, h0)];
    }
    let mut out = vec![(0.0, h0)];
    let mut acc = 0.0;
    for w in proj.windows(2) {
        let len = (w[1] - w[0]).length();
        if len <= 0.0 {
            continue;
        }
        let n = (len / step.max(1e-12)).ceil().max(1.0) as usize;
        for k in 1..=n {
            let t = k as f64 / n as f64;
            let q = w[0] + (w[1] - w[0]) * t;
            if let Some(h) = hit(q) {
                out.push(((acc + len * t) / total, h));
            }
        }
        acc += len;
    }
    out
}

/// Gain model along the path. The depth of sample k is about sum_j falloff(|p_k - p_j|) x gain_j (the samples stand
/// for the dabs; one knot per sample). With `small`, two more columns: a dab with half the radius on each path end.
/// It fills the end without the depth a little inside (r/4..r/2), which a full dab also raises.
struct GainModel {
    a: Vec<Vec<f64>>,
    knot_u: Vec<f64>,
    small: bool,
}

fn gain_model(pts: &[DVec3], radius: f64, brush: &Brush, small: bool) -> GainModel {
    let n = pts.len();
    let mut arc = vec![0.0; n];
    for k in 1..n {
        arc[k] = arc[k - 1] + (pts[k] - pts[k - 1]).length();
    }
    let len = arc[n - 1].max(1e-12);
    let f = |d: f64, r: f64| brush.curve.strength(apply_hardness(r, brush.hardness, d), r);
    let rs = radius * crate::stroke::END_SMALL_RADIUS;
    let a = pts
        .iter()
        .map(|p| {
            let mut row: Vec<f64> = pts.iter().map(|q| f((*p - *q).length(), radius)).collect();
            if small {
                row.push(f((*p - pts[0]).length(), rs));
                row.push(f((*p - pts[n - 1]).length(), rs));
            }
            row
        })
        .collect();
    GainModel { a, knot_u: arc.iter().map(|x| x / len).collect(), small }
}

/// Model depth of each sample: (a h)_k.
fn model_depth(a: &[Vec<f64>], h: &[f64]) -> Vec<f64> {
    a.iter().map(|row| row.iter().zip(h).map(|(x, y)| x * y).sum()).collect()
}

fn model_t(a: &[Vec<f64>], r: &[f64], m: usize) -> Vec<f64> {
    let mut out = vec![0.0; m];
    for (row, rk) in a.iter().zip(r) {
        for (o, x) in out.iter_mut().zip(row) {
            *o += x * rk;
        }
    }
    out
}

/// Gains h >= 0 with a h = `want` in the least-squares sense (accelerated projected gradient, FISTA, 300 steps
/// from `h`: the early stop keeps the gain smooth), then max gain = 1.
fn fit_gain(a: &[Vec<f64>], want: &[f64], h: &mut [f64]) {
    let m = h.len();
    // step 1 / |a|^2 (power iteration on a^T a)
    let mut v = vec![1.0; m];
    let mut lip2 = 1.0;
    for _ in 0..40 {
        let w = model_t(a, &model_depth(a, &v), m);
        lip2 = w.iter().map(|x| x * x).sum::<f64>().sqrt() / v.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-300);
        v = w;
    }
    let step = 1.0 / lip2.max(1e-300);
    let mut y = h.to_vec();
    let mut prev = h.to_vec();
    let mut t = 1.0f64;
    for _ in 0..300 {
        let r: Vec<f64> = model_depth(a, &y).iter().zip(want).map(|(x, w)| x - w).collect();
        let grad = model_t(a, &r, m);
        let next: Vec<f64> = y.iter().zip(&grad).map(|(x, d)| (x - step * d).max(0.0)).collect();
        let tn = 0.5 * (1.0 + (1.0 + 4.0 * t * t).sqrt());
        for i in 0..m {
            y[i] = next[i] + (t - 1.0) / tn * (next[i] - prev[i]);
        }
        prev = next;
        t = tn;
    }
    h.copy_from_slice(&prev);
    normalize_gain(h);
}

/// Max gain = 1: the pressure stays in 0..1. (Median gain = 1 needs fewer passes, but the stronger dabs of crease
/// pinch more, and the rounds then do not converge.)
fn normalize_gain(g: &mut [f64]) {
    let mx = g.iter().cloned().fold(0.0, f64::max).max(1e-12);
    g.iter_mut().for_each(|x| *x = (*x / mx).clamp(0.0, 1.0));
}

/// Model gain along the path: with gain 1 the depth of a sample is about the sum of the falloff of the dabs near
/// it, so the ends get about half. The fit makes the model depth equal along the path.
fn model_gain(gm: &GainModel) -> Vec<f64> {
    let mut h = vec![1.0; gm.a[0].len()];
    if gm.small {
        let m = h.len();
        h[m - 2] = 0.0;
        h[m - 1] = 0.0;
    }
    let top = model_depth(&gm.a, &h).into_iter().fold(0.0, f64::max);
    fit_gain(&gm.a, &vec![top; gm.a.len()], &mut h);
    h
}

/// Run a stroke with the controls. `m` holds the start state.
pub fn run_controlled(m: &mut SculptMesh, brush: &Brush, input: &StrokeInput, ctl: &Control) -> ControlResult {
    let start = m.pos.clone();
    let start_n = m.normals().to_vec();
    let inside: Option<Vec<bool>> = ctl.regions.as_ref().map(|rs| start.iter().map(|p| inside_any(rs, *p)).collect());
    let verts_inside = inside.as_ref().map(|i| i.iter().filter(|&&x| x).count()).unwrap_or(m.len());
    // noise meter: region vertices, or the vertices within the brush radius of the stroke path
    let meter = if ctl.measure_noise {
        let rmax = input.radius.iter().cloned().fold(0.0, f64::max);
        let (measured, patches): (Vec<u32>, Vec<(DVec3, f64)>) = match &ctl.regions {
            Some(rs) => {
                let ins = inside.as_ref().unwrap();
                ((0..m.len() as u32).filter(|&v| ins[v as usize]).collect(), rs.iter().flat_map(|r| r.patches()).collect())
            }
            None => (
                (0..m.len() as u32).filter(|&v| polyline_dist(start[v as usize], &input.path) <= rmax).collect(),
                path_samples(&input.path, rmax).into_iter().map(|c| (c, rmax)).collect(),
            ),
        };
        NoiseMeter::new(&start, &start_n, &Nbrs { off: &m.nb_off, nb: &m.nb }, &measured, &patches).map(std::rc::Rc::new)
    } else {
        None
    };
    let sign = brush.flip();
    let mut r = Runner { m, input: input.clone(), regions: ctl.regions.as_deref(), start: start.clone(), start_n, inside, sign, one_sided: ctl.one_sided, meter: meter.clone(), last_dabs: 0, res: ControlResult::default() };
    r.res.verts_inside = verts_inside;
    r.res.last_strength = brush.strength;
    if let Some(nm) = &meter {
        r.res.noise_before = Some(nm.rms(&start));
        r.res.noise_verts = nm.count();
        if brush.smooth_fit {
            r.res.fit_correction = Some(nm.mean_correction());
        }
    }
    // path samples (start surface) and the vertex nearest to each
    let samples: Vec<Sample> = if ctl.path_stats {
        let rmax = input.radius.iter().cloned().fold(0.0, f64::max);
        let tris = r.m.tris.clone();
        surface_samples(&start, &tris, &input.path, rmax / 8.0)
            .into_iter()
            .map(|(_, h)| {
                let p = h.point;
                let tri = tris[h.tri];
                let v = (0..start.len()).min_by(|&a, &b| (start[a] - p).length_squared().total_cmp(&(start[b] - p).length_squared())).unwrap_or(0) as u32;
                let ok = |v: u32| r.inside.as_ref().is_none_or(|ins| ins[v as usize]) && r.m.mask[v as usize] < 1.0;
                Sample { p, tri, bary: h.bary, v, on: ok(v) && tri.iter().all(|&c| ok(c)) }
            })
            .collect()
    } else {
        Vec::new()
    };
    let path_mode = samples.len() >= 2 && samples.iter().filter(|s| s.on).count() >= 2;
    if let Some(target) = ctl.target_displacement {
        let tol = (target * ctl.tolerance).max(ctl.tolerance_abs);
        if !path_mode {
            r.target_loop(brush, target, tol, ctl.max_repeat, &|r| r.peak());
            r.res.peak = r.peak();
            r.res.target_ok = Some((r.res.peak - target).abs() <= tol);
        } else {
            // the depth along the whole path: an end dab, a gain along the path, rounds from the start
            r.input.end_dab = true;
            let rmax = input.radius.iter().cloned().fold(0.0, f64::max);
            let pts: Vec<DVec3> = samples.iter().map(|s| s.p).collect();
            // the small end dabs only for brushes that do not use the stroke direction
            let gm = gain_model(&pts, rmax, brush, !brush.uses_grab_delta());
            let mut g = model_gain(&gm);
            let base = r.m.pos.clone();
            let mut best: Option<(f64, Vec<DVec3>, ControlResult)> = None;
            let mut rounds = 0;
            let (mut stall, mut prev_best) = (0, f64::INFINITY);
            for _ in 0..10 {
                rounds += 1;
                r.restore(&base);
                r.res = ControlResult { verts_inside, last_strength: brush.strength, ..Default::default() };
                r.input.gain = gm.knot_u.iter().zip(&g).map(|(&u, &x)| (u, x)).collect();
                if gm.small {
                    r.input.end_small = [g[g.len() - 2], g[g.len() - 1]];
                }
                let smp = &samples;
                // the level (midrange) gets a smaller tolerance: the band min..max must fit in the tolerance
                r.target_loop(brush, target, 0.25 * tol, ctl.max_repeat, &|r: &Runner| r.path_stats(smp).map(|p| 0.5 * (p.min + p.max)).unwrap_or(0.0));
                let st = r.path_stats(&samples).unwrap_or_default();
                let err = (target - st.min).max(st.max - target);
                if best.as_ref().is_none_or(|b| err < b.0) {
                    best = Some((err, r.m.pos.clone(), r.res.clone()));
                }
                if err <= tol || r.res.note.is_some() {
                    break;
                }
                // stop when 2 rounds did not make the best error 5 % smaller
                stall = if err < 0.95 * prev_best { 0 } else { stall + 1 };
                prev_best = prev_best.min(err);
                if stall >= 2 {
                    break;
                }
                // correct the gain from the measured depths: the model target of each sample changes by the
                // measured ratio asked / got, then the gain is fitted again from the current gain
                let d = r.depths(&samples);
                let now = model_depth(&gm.a, &g);
                let want: Vec<f64> = d.iter().zip(&now).map(|(x, y)| y * x.map(|x| (target / x.max(target * 0.05)).clamp(0.5, 2.0)).unwrap_or(1.0)).collect();
                fit_gain(&gm.a, &want, &mut g);
            }
            let (err, pos, res) = best.unwrap();
            r.restore(&pos);
            r.res = res;
            r.res.peak = r.peak();
            r.res.target_ok = Some(err <= tol);
            if err > tol && r.res.note.is_none() {
                // mean edge length of the triangles under the path: a coarse mesh limits the even depth
                let edge = samples.iter().map(|s| (0..3).map(|i| (start[s.tri[i] as usize] - start[s.tri[(i + 1) % 3] as usize]).length()).sum::<f64>() / 3.0).sum::<f64>() / samples.len() as f64;
                let coarse = if edge > 0.25 * rmax { format!("the mesh is coarse for this radius_m: edges {:.0} % of the radius, so subdivide or use a larger radius_m; ", 100.0 * edge / rmax) } else { String::new() };
                r.res.note = Some(format!("the depth along the path is not even after {rounds} rounds of gain correction ({coarse}use a smaller strength or a larger tolerance_pct; for an exact depth use sculpt_displace)"));
            }
            if let Some(mut st) = r.path_stats(&samples) {
                st.rounds = rounds;
                r.res.path = Some(st);
            }
        }
    } else if let (Some(goal), Some(nm)) = (ctl.target_noise_reduction, &meter) {
        let n0 = r.res.noise_before.unwrap();
        let want = n0 * (1.0 - goal);
        r.res.noise_asked = Some(want);
        let mut prev = n0;
        if brush.smooth_fit {
            // exact: one move toward the fitted surface; the factor per vertex is min(1, a x falloff x ...),
            // bisect a until the noise RMS is the asked value (a large a = every vertex on its fitted surface)
            let rr = input.radius.iter().cloned().fold(0.0, f64::max);
            let k = brush.strength * brush.strength * input.pressure[0];
            let kv: Vec<f64> = (0..r.m.len()).map(|v| k * brush.curve.strength(polyline_dist(start[v], &input.path), rr) * (1.0 - r.m.mask[v])).collect();
            let try_a = |a: f64, pos: &mut Vec<DVec3>| {
                pos.copy_from_slice(&start);
                nm.relax(pos, |v| (a * kv[v as usize]).min(1.0));
            };
            let kmin = kv.iter().cloned().filter(|&x| x > 0.0).fold(f64::INFINITY, f64::min);
            let mut pos = start.clone();
            let amax = if kmin.is_finite() { 1.0 / kmin } else { 0.0 };
            try_a(amax, &mut pos);
            if nm.rms(&pos) > want {
                r.res.note = Some("the noise of the vertices on their fitted surface is still more than asked: vertices outside radius_m or masked do not move (use radius_m = 1.3 x the region radius_m)".into());
            } else {
                let (mut lo, mut hi) = (0.0f64, amax);
                for _ in 0..60 {
                    let mid = 0.5 * (lo + hi);
                    try_a(mid, &mut pos);
                    if nm.rms(&pos) > want { lo = mid } else { hi = mid }
                }
                try_a(hi, &mut pos);
            }
            r.m.pos.copy_from_slice(&pos);
            r.m.tag_positions_changed();
            r.res.passes = 1;
        }
        // the other smooth modes: passes until the noise is low enough
        if !brush.smooth_fit {
            loop {
                let snap = r.m.pos.clone();
                r.pass(brush);
                let n = nm.rms(&r.m.pos);
                if n <= want {
                    break;
                }
                if n >= prev * 0.995 {
                    if n > prev {
                        r.restore(&snap);
                        r.res.passes -= 1;
                        r.res.dabs -= r.last_dabs;
                    }
                    r.res.note = Some(noise_stall_hint(brush).into());
                    break;
                }
                if r.res.passes >= ctl.max_repeat {
                    r.res.note = Some(format!("max_repeat ({}) passes ran before the target", ctl.max_repeat));
                    break;
                }
                prev = n;
            }
        }
        r.res.noise_ok = Some(nm.rms(&r.m.pos) <= want * (1.0 + 1e-6));
    } else {
        for _ in 0..ctl.repeat.max(1) {
            r.pass(brush);
        }
    }
    if r.res.peak == 0.0 {
        r.res.peak = r.peak();
    }
    if r.res.path.is_none() && !samples.is_empty() {
        r.res.path = r.path_stats(&samples);
    }
    if let Some(nm) = &meter {
        r.res.noise_after = Some(nm.rms(&r.m.pos));
    }
    if region_cuts_off_path(&r.res) {
        // the peak near the few dabs inside the region is not the stroke that was asked for
        if r.res.target_ok.is_some() {
            r.res.target_ok = Some(false);
        }
        if r.res.noise_ok.is_some() {
            r.res.noise_ok = Some(false);
        }
        r.res.note = Some(region_cut_note(&r.res));
    }
    r.res
}

/// True when the region holds less than half of the dab centres of the stroke path.
pub fn region_cuts_off_path(res: &ControlResult) -> bool {
    res.dabs_checked > 0 && 2 * res.dabs_outside_region > res.dabs_checked
}

/// Why a target does not count when the region cuts off most of the stroke path.
pub fn region_cut_note(res: &ControlResult) -> String {
    format!(
        "the region cuts off the stroke: {} of {} dab centres on the path are outside the region or near its border, so the stroke changed only a part of the path. A tube region around a straight line between two surface points goes under a curved surface. Give region.path_m points on the surface (about one per radius_m along the path), or a larger region radius_m",
        res.dabs_outside_region, res.dabs_checked
    )
}

/// The note when more smooth passes do not lower the noise. It names only the other smooth modes, never the mode
/// that the stroke already uses.
fn noise_stall_hint(brush: &Brush) -> &'static str {
    if brush.smooth_surface {
        "more passes do not lower the noise (Surface Smooth pulls the vertices back to the start shape): use smooth_mode \"fit\" or \"laplacian\""
    } else if brush.smooth_fit {
        "more passes do not lower the noise (the smooth now also moves the surface): use a larger radius_m with a region, falloff \"constant\", or smooth_mode \"surface\" or \"laplacian\""
    } else {
        "more passes do not lower the noise (the smooth now also moves the surface): use smooth_mode \"fit\" or \"surface\", a larger radius_m with a region, or falloff \"constant\""
    }
}
