//! Headless strokes: project a 3D path onto the surface and space the dabs like
//! `PaintStroke::space_stroke` (editors/sculpt_paint/paint_stroke.cc:755, spacing rule 606: one dab every
//! `2 × radius × spacing_pct / 100` along the path).

use crate::brush::{Brush, BrushType};
use crate::mesh::SculptMesh;
use crate::sculpt::{Dab, Sculptor};
use glam::{DMat4, DVec3};
use hcsmith_core::bvh::Bvh;

#[derive(Clone, Debug, Default)]
pub struct StrokeInput {
    /// Path points, object local Z-up.
    pub path: Vec<DVec3>,
    /// Pressure per path point (len 1 = constant).
    pub pressure: Vec<f64>,
    /// Radius per path point in local units (len 1 = constant).
    pub radius: Vec<f64>,
    /// View direction (eye toward the surface), local space. None = per dab, the surface normal.
    pub view_dir: Option<DVec3>,
    pub symm: u8,
    pub lock: [bool; 3],
    /// hcsmith, not Blender: pressure gain along the path, (arc length fraction 0..1, gain), sorted by the
    /// fraction; linear between the knots. Empty = gain 1.
    pub gain: Vec<(f64, f64)>,
    /// hcsmith, not Blender: equal dab spacing (not more than the asked spacing) so that the last dab is on the
    /// path end (Blender 5.2 space stroke stops at the last full spacing and has no end dab).
    pub end_dab: bool,
    /// hcsmith, not Blender (with `end_dab`): pressure gain of one more dab with half the radius on the path
    /// start (after the first dab) and on the path end (after the last dab); 0 = no dab.
    pub end_small: [f64; 2],
}

/// Radius factor of the `end_small` dabs.
pub const END_SMALL_RADIUS: f64 = 0.5;

/// Gain at the arc length fraction `u` (linear between the knots, constant past the ends).
pub fn gain_at(g: &[(f64, f64)], u: f64) -> f64 {
    match g.iter().position(|k| k.0 >= u) {
        None => g.last().map(|k| k.1).unwrap_or(1.0),
        Some(0) => g[0].1,
        Some(i) => {
            let (a, b) = (g[i - 1], g[i]);
            if b.0 > a.0 { a.1 + (b.1 - a.1) * (u - a.0) / (b.0 - a.0) } else { b.1 }
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct StrokeResult {
    pub dabs: Vec<Dab>,
    /// Arc length fraction (0..1) of each dab along the projected path (0 for a one point path).
    pub dab_u: Vec<f64>,
    /// Grab target per dab (grab brush only; else the dab location).
    pub grab_targets: Vec<DVec3>,
    pub overlap: f64,
    pub max_projection: f64,
}

fn interp(v: &[f64], seg: usize, t: f64) -> f64 {
    if v.len() == 1 {
        return v[0];
    }
    let a = v[seg.min(v.len() - 1)];
    let b = v[(seg + 1).min(v.len() - 1)];
    a + (b - a) * t
}

fn bvh_of(m: &SculptMesh) -> Bvh {
    Bvh::new(m.tris.iter().map(|t| [m.pos[t[0] as usize], m.pos[t[1] as usize], m.pos[t[2] as usize]]).collect())
}

/// Closest surface point and the interpolated vertex normal there. The BVH holds the surface of the stroke
/// start; the search then looks again at the triangles in two vertex rings around that hit, with the current
/// positions (the surface moves under the brush; this replaces a BVH rebuild per dab).
fn project(m: &mut SculptMesh, bvh: &Bvh, p: DVec3) -> (DVec3, DVec3) {
    let Some(h) = bvh.closest(p, f64::INFINITY) else { return (p, DVec3::Z) };
    let mut ring: Vec<u32> = m.tris[h.tri].to_vec();
    for _ in 0..2 {
        let mut next = ring.clone();
        for &v in &ring {
            for &f in m.vfaces(v as usize) {
                for &x in &m.tris[f as usize] {
                    if !next.contains(&x) {
                        next.push(x);
                    }
                }
            }
        }
        ring = next;
    }
    let mut best = (f64::INFINITY, h.tri, [1.0, 0.0, 0.0], p);
    let mut seen = std::collections::HashSet::new();
    for &v in &ring {
        for &f in m.vfaces(v as usize) {
            if !seen.insert(f) {
                continue;
            }
            let t = m.tris[f as usize];
            let (q, bary) = hcsmith_core::bvh::closest_point_triangle(p, m.pos[t[0] as usize], m.pos[t[1] as usize], m.pos[t[2] as usize]);
            let d = (q - p).length_squared();
            if d < best.0 {
                best = (d, f as usize, bary, q);
            }
        }
    }
    let t = m.tris[best.1];
    let n = m.normals();
    let b = best.2;
    let nn = n[t[0] as usize] * b[0] + n[t[1] as usize] * b[1] + n[t[2] as usize] * b[2];
    (best.3, nn.normalize_or_zero())
}

/// Run a stroke. Returns the dabs that ran (for the reference replay) and stroke facts.
pub fn run_stroke(m: &mut SculptMesh, brush: &Brush, input: &StrokeInput) -> StrokeResult {
    let overlap = if brush.ty == BrushType::Grab || brush.ty == BrushType::Smooth { 1.0 } else { brush.overlap_factor() };
    let overlap = if brush.space_atten { overlap } else { 1.0 };
    let mut res = StrokeResult { overlap, ..Default::default() };
    let bvh = bvh_of(m);
    let view = |n: DVec3, vd: Option<DVec3>| -> DVec3 { vd.map(|d| -d.normalize_or_zero()).unwrap_or(n) };
    // projected path
    let mut proj = Vec::with_capacity(input.path.len());
    for &p in &input.path {
        let (q, _) = project(m, &bvh, p);
        res.max_projection = res.max_projection.max((q - p).length());
        proj.push(q);
    }
    let mut sc = Sculptor::new(m, brush.clone(), input.symm, input.lock);
    if brush.ty == BrushType::Grab {
        // DOTS stroke: one step per path point; the first point is the grab start on the surface,
        // the next points are free 3D targets (not projected).
        let (start, n0) = project(sc.m, &bvh, input.path[0]);
        res.dab_u = vec![0.0; input.path.len()];
        for (i, &target) in input.path.iter().enumerate() {
            let dab = Dab { location: start, pressure: interp(&input.pressure, i, 0.0), radius: interp(&input.radius, i, 0.0), view_normal: view(n0, input.view_dir) };
            let g = if i == 0 { start } else { target };
            sc.step(&dab, g, 1.0);
            res.dabs.push(dab);
            res.grab_targets.push(g);
        }
        return res;
    }
    // space the dabs along the projected polyline
    let mut points: Vec<(usize, f64)> = vec![(0, 0.0)];
    if proj.len() > 1 {
        let mut carried = 0.0; // path length since the last dab
        for s in 0..proj.len() - 1 {
            let a = proj[s];
            let b = proj[s + 1];
            let len = (b - a).length();
            if len <= 0.0 {
                continue;
            }
            let mut t0 = 0.0; // distance along this segment already used
            loop {
                let r = interp(&input.radius, s, t0 / len);
                let spacing = (2.0 * r * brush.spacing_pct / 100.0).max(1e-9);
                let need = spacing - carried;
                if t0 + need > len {
                    carried += len - t0;
                    break;
                }
                t0 += need;
                carried = 0.0;
                points.push((s, t0 / len));
            }
        }
    }
    // arc length of the projected path at each point
    let mut cum = vec![0.0; proj.len().max(1)];
    for s in 1..proj.len() {
        cum[s] = cum[s - 1] + (proj[s] - proj[s - 1]).length();
    }
    let total = *cum.last().unwrap();
    let u_of = |s: usize, t: f64| -> f64 {
        if total <= 0.0 || proj.len() < 2 {
            return 0.0;
        }
        let len = (proj[(s + 1).min(proj.len() - 1)] - proj[s]).length();
        ((cum[s] + t * len) / total).clamp(0.0, 1.0)
    };
    if input.end_dab && total > 0.0 {
        // equal spacing from the smallest radius: n intervals, a dab on each end
        let rmin = input.radius.iter().cloned().fold(f64::INFINITY, f64::min);
        let n = (total / (2.0 * rmin * brush.spacing_pct / 100.0).max(1e-9)).ceil().max(1.0) as usize;
        points.clear();
        for k in 0..=n {
            let a = total * k as f64 / n as f64;
            let s = (0..proj.len() - 1).find(|&i| cum[i + 1] >= a && cum[i + 1] > cum[i]).unwrap_or(proj.len() - 2);
            let len = cum[s + 1] - cum[s];
            points.push((s, if len > 0.0 { ((a - cum[s]) / len).clamp(0.0, 1.0) } else { 0.0 }));
        }
    }
    // (segment, t, radius factor, gain of a small end dab)
    let mut steps: Vec<(usize, f64, f64, Option<f64>)> = points.iter().map(|&(s, t)| (s, t, 1.0, None)).collect();
    if input.end_dab && total > 0.0 {
        let last = *points.last().unwrap();
        if input.end_small[1] > 0.0 {
            steps.push((last.0, last.1, END_SMALL_RADIUS, Some(input.end_small[1])));
        }
        if input.end_small[0] > 0.0 {
            steps.insert(1.min(steps.len()), (0, 0.0, END_SMALL_RADIUS, Some(input.end_small[0])));
        }
    }
    for &(s, t, rf, small) in &steps {
        let p = if proj.len() > 1 { proj[s] + (proj[(s + 1).min(proj.len() - 1)] - proj[s]) * t } else { proj[0] };
        let (q, n) = project(sc.m, &bvh, p);
        let u = u_of(s, t);
        let g = small.unwrap_or_else(|| if input.gain.is_empty() { 1.0 } else { gain_at(&input.gain, u) });
        let dab = Dab { location: q, pressure: interp(&input.pressure, s, t) * g, radius: interp(&input.radius, s, t) * rf, view_normal: view(n, input.view_dir) };
        res.dab_u.push(u);
        sc.step(&dab, q, overlap);
        res.dabs.push(dab);
        res.grab_targets.push(q);
    }
    res
}

/// Replay a fixed list of dabs (reference parity tests).
pub fn replay(m: &mut SculptMesh, brush: &Brush, dabs: &[Dab], grab_targets: &[DVec3], overlap: f64, symm: u8, lock: [bool; 3]) {
    let mut sc = Sculptor::new(m, brush.clone(), symm, lock);
    for (i, d) in dabs.iter().enumerate() {
        sc.step(d, grab_targets[i], overlap);
    }
}

/// Uniform scale of a matrix (cube root of |det|).
pub fn uniform_scale(m: &DMat4) -> f64 {
    let d = glam::DMat3::from_mat4(*m).determinant().abs();
    if d > 0.0 { d.cbrt() } else { 1.0 }
}
