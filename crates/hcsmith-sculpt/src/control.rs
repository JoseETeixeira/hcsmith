//! Agent-level stroke controls (hcsmith, not a Blender port). The brush kernels do not change: these controls
//! only decide how many times a stroke runs, scale the strength of the last pass, and keep the vertices outside a
//! region at their start positions.
//!
//! - `Region`: spheres and tubes around a path. During each pass the vertices outside get mask 1 (the kernels
//!   skip them); after each pass their positions and mask go back to the start values (a hard guarantee).
//! - Target displacement: full passes until the next pass goes past the target, then the last pass runs again from
//!   its start with strength x sqrt(f) (the brush strength is squared) until the peak is in the tolerance.
//! - Target noise reduction (smooth): passes until the noise RMS is small enough. Noise = RMS distance of the
//!   measured vertices from a least-squares polynomial height field fitted to their START positions, so a
//!   smooth that sinks or flattens the surface also shows as noise.

use crate::brush::Brush;
use crate::mesh::SculptMesh;
use crate::stroke::{StrokeInput, run_stroke};
use glam::DVec3;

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
    fn patches(&self) -> Vec<(DVec3, f64)> {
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

/// Least-squares height field over one patch frame.
struct Fit {
    c: DVec3,
    u: DVec3,
    v: DVec3,
    n: DVec3,
    scale: f64,
    deg: usize,
    coef: Vec<f64>,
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

impl Fit {
    /// Fit over the plane through `c` with normal `n`.
    fn new(pts: &[DVec3], n: DVec3, c: DVec3, scale: f64) -> Option<Fit> {
        let u = n.any_orthonormal_vector();
        let v = n.cross(u);
        let deg = if pts.len() >= 60 { 4 } else if pts.len() >= 12 { 2 } else if pts.len() >= 3 { 1 } else { return None };
        let k = (deg + 1) * (deg + 2) / 2;
        let mut ata = vec![vec![0.0; k]; k];
        let mut atb = vec![0.0; k];
        let mut row = Vec::with_capacity(k);
        for p in pts {
            let d = *p - c;
            monomials(d.dot(u) / scale, d.dot(v) / scale, deg, &mut row);
            let h = d.dot(n);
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
        let coef = solve(ata, atb)?;
        Some(Fit { c, u, v, n, scale, deg, coef })
    }
    fn residual(&self, p: DVec3) -> f64 {
        let d = p - self.c;
        let mut row = Vec::new();
        monomials(d.dot(self.u) / self.scale, d.dot(self.v) / self.scale, self.deg, &mut row);
        d.dot(self.n) - row.iter().zip(&self.coef).map(|(a, b)| a * b).sum::<f64>()
    }
}

/// Noise measure: fits made once from the start positions, then evaluated for any later positions.
pub struct NoiseMeter {
    /// (vertex, fit index)
    verts: Vec<(u32, usize)>,
    fits: Vec<Fit>,
}

impl NoiseMeter {
    /// `measured`: the vertices to measure. `patches`: (centre, radius); each vertex uses the fit of its nearest
    /// centre. A fit uses the NOT measured vertices within 1.75 x radius of its centre that face the patch side
    /// (normal . patch normal >= 0.5), or all of them when that ring has fewer than 30 vertices. A fit on the noisy
    /// vertices themselves follows their noise (most at the region border) and shows the noise too small.
    /// Degree 4 with 60 or more vertices, else 2.
    pub fn new(pos: &[DVec3], normals: &[DVec3], measured: &[u32], patches: &[(DVec3, f64)]) -> Option<NoiseMeter> {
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
            match Fit::new(&pts, n, c, r) {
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
        Some(NoiseMeter { verts, fits })
    }
    pub fn rms(&self, pos: &[DVec3]) -> f64 {
        let s: f64 = self.verts.iter().map(|&(v, f)| self.fits[f].residual(pos[v as usize]).powi(2)).sum();
        (s / self.verts.len().max(1) as f64).sqrt()
    }
    pub fn count(&self) -> usize {
        self.verts.len()
    }
    /// Smooth mode "fit": move each measured vertex toward its fitted surface (along the fit normal) by
    /// `factor(v)` (0..1) of its residual.
    pub fn relax(&self, pos: &mut [DVec3], factor: impl Fn(u32) -> f64) {
        for &(v, f) in &self.verts {
            let k = factor(v).clamp(0.0, 1.0);
            if k > 0.0 {
                let fit = &self.fits[f];
                pos[v as usize] -= fit.n * (fit.residual(pos[v as usize]) * k);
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
}

struct Runner<'a> {
    m: &'a mut SculptMesh,
    input: &'a StrokeInput,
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
        let r = run_stroke(self.m, brush, self.input);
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
        NoiseMeter::new(&start, &start_n, &measured, &patches).map(std::rc::Rc::new)
    } else {
        None
    };
    let sign = brush.flip();
    let mut r = Runner { m, input, regions: ctl.regions.as_deref(), start: start.clone(), start_n, inside, sign, one_sided: ctl.one_sided, meter: meter.clone(), last_dabs: 0, res: ControlResult::default() };
    r.res.verts_inside = verts_inside;
    r.res.last_strength = brush.strength;
    if let Some(nm) = &meter {
        r.res.noise_before = Some(nm.rms(&start));
        r.res.noise_verts = nm.count();
    }
    if let Some(target) = ctl.target_displacement {
        let tol = (target * ctl.tolerance).max(ctl.tolerance_abs);
        let mut p0 = 0.0;
        loop {
            let snap = r.m.pos.clone();
            r.pass(brush);
            let p = r.peak();
            if p >= target - tol {
                if p > target + tol {
                    // the last pass went past the target: run it again with a lower strength (secant on f)
                    let mut f = ((target - p0) / (p - p0)).clamp(1e-6, 1.0);
                    let mut best = (f64::INFINITY, r.m.pos.clone(), brush.strength, p);
                    for _ in 0..12 {
                        r.restore(&snap);
                        r.res.passes -= 1;
                        r.res.dabs -= r.last_dabs;
                        let mut b = brush.clone();
                        b.strength = brush.strength * f.sqrt();
                        r.pass(&b);
                        let q = r.peak();
                        if (q - target).abs() < best.0 {
                            best = ((q - target).abs(), r.m.pos.clone(), b.strength, q);
                        }
                        if (q - target).abs() <= tol || q <= p0 {
                            break;
                        }
                        f = (f * (target - p0) / (q - p0)).clamp(1e-6, 1.0);
                    }
                    r.restore(&best.1);
                    r.res.last_strength = best.2;
                }
                break;
            }
            if p - p0 <= tol * 1e-3 {
                r.res.note = Some("the last pass did not move the peak (mask, region or radius_m too small?)".into());
                break;
            }
            if r.res.passes >= ctl.max_repeat {
                r.res.note = Some(format!("max_repeat ({}) passes ran before the target", ctl.max_repeat));
                break;
            }
            p0 = p;
        }
        r.res.peak = r.peak();
        r.res.target_ok = Some((r.res.peak - target).abs() <= tol);
    } else if let (Some(goal), Some(nm)) = (ctl.target_noise_reduction, &meter) {
        let n0 = r.res.noise_before.unwrap();
        let want = n0 * (1.0 - goal);
        let mut prev = n0;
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
        r.res.noise_ok = Some(nm.rms(&r.m.pos) <= want * (1.0 + 1e-9));
    } else {
        for _ in 0..ctl.repeat.max(1) {
            r.pass(brush);
        }
    }
    if r.res.peak == 0.0 {
        r.res.peak = r.peak();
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
