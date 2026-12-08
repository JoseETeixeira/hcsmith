//! Chart UV unwrap: charts by normal angle, LSCM per chart (Lévy et al. 2002, least squares
//! conformal maps, solved matrix-free with conjugate gradients), packing with a margin in pixels.
//! Pure Rust, no port.
//!
//! 1. Charts: flood fill over manifold edges; a face joins when its normal is within `angle_deg`
//!    of the area-weighted chart normal. Degenerate faces join any neighbour chart.
//! 2. Each chart starts from the projection on its mean plane; LSCM with two pinned vertices (the
//!    two ends of the longest projected axis) gives the conformal map. When LSCM flips a face or
//!    fails, the chart keeps the projection (no flip there, because every face is within
//!    `angle_deg` < 90 of the projection normal).
//! 3. Packing: each chart turns to its smallest bounding box, then shelf packing; the gap between
//!    charts and to the border is `margin_px` at a texture of `size_px`.
//! 4. Vertices split only along chart borders; every other attribute stays.

use crate::mesh::{Attribute, MeshData};
use crate::repair::topo_ids;
use crate::topo::edge_map;
use glam::{DVec2, DVec3};
use serde_json::{Value, json};
use std::collections::HashMap;

#[derive(Clone, Debug)]
pub struct UnwrapOptions {
    /// Largest angle between a face normal and its chart normal (degrees).
    pub angle_deg: f64,
    /// Gap between charts and to the border, in pixels of a `size_px` texture.
    pub margin_px: f64,
    pub size_px: f64,
    /// Solve LSCM per chart (false = plane projection only).
    pub lscm: bool,
}

impl Default for UnwrapOptions {
    fn default() -> Self {
        UnwrapOptions { angle_deg: 66.0, margin_px: 4.0, size_px: 1024.0, lscm: true }
    }
}

struct Chart {
    /// Welded vertex ids (chart-local index = position in this list).
    verts: Vec<u32>,
    uv: Vec<DVec2>,
}

/// Unwrap one primitive. Replaces TEXCOORD_0. Returns stats.
pub fn unwrap(md: &mut MeshData, opt: &UnwrapOptions) -> Value {
    let nf = md.tri_count();
    if nf == 0 {
        return json!({"charts": 0});
    }
    let (ids, nw) = topo_ids(md, 0.0);
    let mut wpos = vec![DVec3::ZERO; nw];
    for (i, &c) in ids.iter().enumerate() {
        wpos[c as usize] = md.pos(i).as_dvec3();
    }
    let wt: Vec<[u32; 3]> = md.indices.chunks_exact(3).map(|t| [ids[t[0] as usize], ids[t[1] as usize], ids[t[2] as usize]]).collect();
    let fn_raw: Vec<DVec3> = wt.iter().map(|t| (wpos[t[1] as usize] - wpos[t[0] as usize]).cross(wpos[t[2] as usize] - wpos[t[0] as usize])).collect();
    let farea: Vec<f64> = fn_raw.iter().map(|n| n.length() * 0.5).collect();
    // Sliver faces (area far below the mean) get no reliable normal or LSCM sign: each one gets a
    // chart of its own with a small regular UV triangle, so no face has a zero or flipped UV area.
    let mean_area = farea.iter().sum::<f64>() / nf as f64;
    let sliver: Vec<bool> = farea.iter().map(|&a| a < 1e-4 * mean_area).collect();
    let fnorm: Vec<DVec3> = fn_raw.iter().zip(&sliver).map(|(n, &s)| if s { DVec3::ZERO } else { n.normalize_or_zero() }).collect();
    let em = edge_map(&wt);
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); nf];
    for ef in em.values() {
        if ef.faces.len() == 2 {
            let (a, b) = (ef.faces[0].0 as usize, ef.faces[1].0 as usize);
            if a != b {
                adj[a].push(b);
                adj[b].push(a);
            }
        }
    }
    for a in adj.iter_mut() {
        a.sort_unstable();
    }
    // 1. Charts.
    let cos_lim = opt.angle_deg.clamp(1.0, 89.0).to_radians().cos();
    let mut chart_of = vec![usize::MAX; nf];
    let mut order: Vec<usize> = (0..nf).collect();
    order.sort_by(|&a, &b| farea[b].total_cmp(&farea[a]));
    let mut charts_faces: Vec<Vec<usize>> = Vec::new();
    for &seed in &order {
        if chart_of[seed] != usize::MAX || fnorm[seed] == DVec3::ZERO {
            continue;
        }
        let c = charts_faces.len();
        let mut faces = vec![seed];
        chart_of[seed] = c;
        let mut nsum = fn_raw[seed];
        let mut k = 0;
        while k < faces.len() {
            let f = faces[k];
            k += 1;
            let cn = nsum.normalize_or_zero();
            for &g in &adj[f] {
                if chart_of[g] != usize::MAX {
                    continue;
                }
                if !sliver[g] && fnorm[g].dot(cn) >= cos_lim {
                    chart_of[g] = c;
                    nsum += fn_raw[g];
                    faces.push(g);
                }
            }
        }
        charts_faces.push(faces);
    }
    // A face that turns away from the final chart normal would flip in the projection: it gets a
    // chart of its own.
    let mut single = Vec::new();
    for faces in charts_faces.iter_mut() {
        let n = faces.iter().fold(DVec3::ZERO, |a, &f| a + fn_raw[f]).normalize_or_zero();
        faces.retain(|&f| {
            let ok = fn_raw[f].dot(n) > 1e-3 * fn_raw[f].length();
            if !ok {
                single.push(f);
            }
            ok
        });
    }
    for f in single {
        chart_of[f] = charts_faces.len();
        charts_faces.push(vec![f]);
    }
    // Sliver faces left: a chart of their own.
    let first_sliver_chart = charts_faces.len();
    for f in 0..nf {
        if chart_of[f] == usize::MAX {
            chart_of[f] = charts_faces.len();
            charts_faces.push(vec![f]);
        }
    }
    let sliver_side = (2.0 * mean_area).sqrt();
    // 2. Parametrize each chart.
    let mut charts: Vec<Chart> = Vec::with_capacity(charts_faces.len());
    let (mut lscm_ok, mut lscm_fallback) = (0usize, 0usize);
    for (ci, faces) in charts_faces.into_iter().enumerate() {
        if ci >= first_sliver_chart {
            let verts: Vec<u32> = wt[faces[0]].to_vec();
            let d = sliver_side;
            let uv = if verts[0] == verts[1] || verts[1] == verts[2] || verts[0] == verts[2] {
                // Two corners on one welded vertex: they must share the UV.
                vec![DVec2::ZERO; 3]
            } else {
                vec![DVec2::ZERO, DVec2::new(d, 0.0), DVec2::new(0.0, d)]
            };
            charts.push(Chart { verts, uv });
            continue;
        }
        let mut local: HashMap<u32, usize> = HashMap::new();
        let mut verts = Vec::new();
        for &f in &faces {
            for &v in &wt[f] {
                local.entry(v).or_insert_with(|| {
                    verts.push(v);
                    verts.len() - 1
                });
            }
        }
        let mut nsum = DVec3::ZERO;
        for &f in &faces {
            nsum += fn_raw[f];
        }
        let n = if nsum.length() > 0.0 { nsum.normalize() } else { DVec3::Z };
        let u = n.any_orthonormal_vector();
        let v = n.cross(u);
        let proj: Vec<DVec2> = verts.iter().map(|&w| DVec2::new(wpos[w as usize].dot(u), wpos[w as usize].dot(v))).collect();
        let tris: Vec<[usize; 3]> = faces.iter().map(|&f| wt[f].map(|w| local[&w])).collect();
        let mut uv = proj.clone();
        if opt.lscm && faces.len() > 1 && verts.len() > 3 {
            let pts: Vec<DVec3> = verts.iter().map(|&w| wpos[w as usize]).collect();
            match lscm(&pts, &tris, &proj) {
                Some(r) if signed_ok(&r, &tris, &pts) => {
                    uv = r;
                    lscm_ok += 1;
                }
                _ => lscm_fallback += 1,
            }
        }
        charts.push(Chart { verts, uv });
    }
    // 3. Pack.
    let pack = pack_charts(&mut charts, opt.margin_px / opt.size_px.max(1.0));
    // 4. Write: one vertex per (render vertex, chart).
    let mut key: HashMap<(u32, usize), u32> = HashMap::new();
    let mut new_to_old = Vec::new();
    let mut uvs: Vec<f32> = Vec::new();
    let mut new_idx = vec![0u32; nf * 3];
    let mut chart_local: Vec<HashMap<u32, usize>> = Vec::with_capacity(charts.len());
    for ch in &charts {
        chart_local.push(ch.verts.iter().enumerate().map(|(i, &w)| (w, i)).collect());
    }
    for f in 0..nf {
        let c = chart_of[f];
        for k in 0..3 {
            let rv = md.indices[f * 3 + k];
            let id = *key.entry((rv, c)).or_insert_with(|| {
                let li = chart_local[c][&ids[rv as usize]];
                let p = charts[c].uv[li];
                new_to_old.push(rv);
                // glTF V goes down.
                uvs.extend_from_slice(&[p.x as f32, (1.0 - p.y) as f32]);
                (new_to_old.len() - 1) as u32
            });
            new_idx[f * 3 + k] = id;
        }
    }
    let verts_before = md.vertex_count();
    let (a, t) = md.gather_vertices(&new_to_old);
    md.attrs = a;
    md.targets = t;
    md.indices = new_idx;
    md.set_attr(Attribute::new("TEXCOORD_0", 2, uvs));
    // Stats: area stretch, flips, zero-area UV faces.
    let uvat = md.attr("TEXCOORD_0").unwrap().clone();
    let (mut a3, mut a2) = (0.0, 0.0);
    let mut per: Vec<(f64, f64)> = Vec::with_capacity(nf);
    let (mut flipped, mut zero) = (0usize, 0usize);
    for f in 0..nf {
        let t = md.tri(f);
        let q: Vec<DVec2> = t.iter().map(|&v| DVec2::new(uvat.row(v)[0] as f64, 1.0 - uvat.row(v)[1] as f64)).collect();
        let sa = 0.5 * (q[1] - q[0]).perp_dot(q[2] - q[0]);
        if sa < 0.0 {
            flipped += 1;
        }
        if sa.abs() < 1e-12 {
            zero += 1;
        }
        a3 += farea[f];
        a2 += sa.abs();
        per.push((farea[f], sa.abs()));
    }
    let mut stretch = 0.0;
    for (x, y) in &per {
        if *x > 0.0 && *y > 0.0 {
            let r = (y / a2) / (x / a3);
            stretch += x * r.max(1.0 / r);
        }
    }
    let degenerate_3d = farea.iter().filter(|&&x| x < 1e-10).count();
    let slivers = sliver.iter().filter(|&&x| x).count();
    json!({"charts": charts.len(), "lscm_charts": lscm_ok, "projection_charts": charts.len() - lscm_ok, "lscm_fallbacks": lscm_fallback,
           "verts_before": verts_before, "verts_after": md.vertex_count(), "uv_coverage": a2, "area_stretch": if a3 > 0.0 { stretch / a3 } else { 0.0 },
           "flipped_uv_faces": flipped, "zero_area_uv_faces": zero, "zero_area_3d_faces": degenerate_3d, "sliver_charts": slivers,
           "margin_uv": pack.0, "scale_uv_per_m": pack.1})
}

/// All faces keep a positive signed UV area (no flips) and all values are finite.
fn signed_ok(uv: &[DVec2], tris: &[[usize; 3]], pts: &[DVec3]) -> bool {
    uv.iter().all(|p| p.is_finite())
        && tris.iter().all(|t| {
            let a3 = (pts[t[1]] - pts[t[0]]).cross(pts[t[2]] - pts[t[0]]).length();
            a3 < 1e-14 || (uv[t[1]] - uv[t[0]]).perp_dot(uv[t[2]] - uv[t[0]]) > 0.0
        })
}

/// LSCM. Unknowns z_j = u_j + i v_j; per triangle the residual sum_j W_j z_j / sqrt(2A) with
/// W_j = (x_{j+2} - x_{j+1}) + i (y_{j+2} - y_{j+1}) in the triangle's own 2D frame. Two pins
/// keep the projection values; conjugate gradients on the normal equations, started from `init`.
fn lscm(pts: &[DVec3], tris: &[[usize; 3]], init: &[DVec2]) -> Option<Vec<DVec2>> {
    let n = pts.len();
    // Coefficients (a + ib) per triangle corner.
    let mut coef: Vec<[(f64, f64); 3]> = Vec::with_capacity(tris.len());
    for t in tris {
        let (p0, p1, p2) = (pts[t[0]], pts[t[1]], pts[t[2]]);
        let e1 = p1 - p0;
        let l1 = e1.length();
        let nn = e1.cross(p2 - p0);
        let d = nn.length(); // = 2A
        if l1 < 1e-14 || d < 1e-16 {
            coef.push([(0.0, 0.0); 3]);
            continue;
        }
        let x1 = e1 / l1;
        let y1 = nn.cross(e1).normalize();
        let q = [DVec2::ZERO, DVec2::new(l1, 0.0), DVec2::new((p2 - p0).dot(x1), (p2 - p0).dot(y1))];
        let s = 1.0 / d.sqrt();
        let mut c = [(0.0, 0.0); 3];
        for j in 0..3 {
            let (a, b) = (q[(j + 2) % 3], q[(j + 1) % 3]);
            c[j] = ((a.x - b.x) * s, (a.y - b.y) * s);
        }
        coef.push(c);
    }
    // Pins: extreme points along the longest projected axis.
    let (mut lo, mut hi) = (DVec2::splat(f64::INFINITY), DVec2::splat(f64::NEG_INFINITY));
    for p in init {
        lo = lo.min(*p);
        hi = hi.max(*p);
    }
    let ax = if hi.x - lo.x >= hi.y - lo.y { 0 } else { 1 };
    let p0 = (0..n).min_by(|&a, &b| init[a][ax].total_cmp(&init[b][ax]))?;
    let p1 = (0..n).max_by(|&a, &b| init[a][ax].total_cmp(&init[b][ax]))?;
    if p0 == p1 {
        return None;
    }
    let free = |i: usize| i != p0 && i != p1;
    // A z (residuals, 2 per triangle).
    let apply = |z: &[f64], r: &mut [f64]| {
        for (k, t) in tris.iter().enumerate() {
            let (mut re, mut im) = (0.0, 0.0);
            for j in 0..3 {
                let (a, b) = coef[k][j];
                let (u, v) = (z[2 * t[j]], z[2 * t[j] + 1]);
                re += a * u - b * v;
                im += b * u + a * v;
            }
            r[2 * k] = re;
            r[2 * k + 1] = im;
        }
    };
    // A^T r.
    let apply_t = |r: &[f64], g: &mut [f64]| {
        g.iter_mut().for_each(|x| *x = 0.0);
        for (k, t) in tris.iter().enumerate() {
            let (re, im) = (r[2 * k], r[2 * k + 1]);
            for j in 0..3 {
                let (a, b) = coef[k][j];
                g[2 * t[j]] += a * re + b * im;
                g[2 * t[j] + 1] += -b * re + a * im;
            }
        }
    };
    let mut z = vec![0.0; 2 * n];
    for i in 0..n {
        z[2 * i] = init[i].x;
        z[2 * i + 1] = init[i].y;
    }
    let mask = |g: &mut [f64]| {
        for i in [p0, p1] {
            g[2 * i] = 0.0;
            g[2 * i + 1] = 0.0;
        }
    };
    let mut r = vec![0.0; 2 * tris.len()];
    let mut g = vec![0.0; 2 * n];
    // Residual of the normal equations: res = -A^T A z (pins fixed).
    apply(&z, &mut r);
    apply_t(&r, &mut g);
    mask(&mut g);
    let mut res: Vec<f64> = g.iter().map(|x| -x).collect();
    let mut p = res.clone();
    let mut rr: f64 = res.iter().map(|x| x * x).sum();
    let r0 = rr.max(1e-300);
    let max_it = (40.0 * (n as f64).sqrt()).clamp(200.0, 4000.0) as usize;
    let mut ap = vec![0.0; 2 * n];
    for _ in 0..max_it {
        if rr <= r0 * 1e-16 || rr < 1e-30 {
            break;
        }
        apply(&p, &mut r);
        apply_t(&r, &mut ap);
        mask(&mut ap);
        let pap: f64 = p.iter().zip(&ap).map(|(a, b)| a * b).sum();
        if pap <= 0.0 || !pap.is_finite() {
            break;
        }
        let alpha = rr / pap;
        for i in 0..2 * n {
            z[i] += alpha * p[i];
            res[i] -= alpha * ap[i];
        }
        let rr2: f64 = res.iter().map(|x| x * x).sum();
        let beta = rr2 / rr;
        rr = rr2;
        for i in 0..2 * n {
            p[i] = res[i] + beta * p[i];
        }
    }
    let _ = free;
    Some((0..n).map(|i| DVec2::new(z[2 * i], z[2 * i + 1])).collect())
}

/// Turn each chart to its smallest bounding box, shelf-pack all charts into the unit square with
/// a gap of `margin` (UV units) between charts and to the border. Returns (margin, scale per metre).
fn pack_charts(charts: &mut [Chart], margin: f64) -> (f64, f64) {
    // Rotate and move each chart to start at the origin.
    let mut sizes: Vec<DVec2> = Vec::with_capacity(charts.len());
    for ch in charts.iter_mut() {
        if ch.uv.is_empty() {
            sizes.push(DVec2::ZERO);
            continue;
        }
        let mut best = (f64::INFINITY, 0.0);
        for k in 0..30 {
            let a = (k as f64) * std::f64::consts::FRAC_PI_2 / 30.0;
            let (s, c) = a.sin_cos();
            let (mut lo, mut hi) = (DVec2::splat(f64::INFINITY), DVec2::splat(f64::NEG_INFINITY));
            for p in &ch.uv {
                let q = DVec2::new(c * p.x - s * p.y, s * p.x + c * p.y);
                lo = lo.min(q);
                hi = hi.max(q);
            }
            let area = (hi - lo).x * (hi - lo).y;
            if area < best.0 {
                best = (area, a);
            }
        }
        let (s, c) = best.1.sin_cos();
        for p in ch.uv.iter_mut() {
            *p = DVec2::new(c * p.x - s * p.y, s * p.x + c * p.y);
        }
        let (mut lo, mut hi) = (DVec2::splat(f64::INFINITY), DVec2::splat(f64::NEG_INFINITY));
        for p in &ch.uv {
            lo = lo.min(*p);
            hi = hi.max(*p);
        }
        // Taller than wide -> turn 90 degrees (shelves like wide items).
        let mut size = hi - lo;
        for p in ch.uv.iter_mut() {
            *p -= lo;
        }
        if size.y > size.x {
            for p in ch.uv.iter_mut() {
                *p = DVec2::new(size.y - p.y, p.x);
            }
            size = DVec2::new(size.y, size.x);
        }
        sizes.push(size);
    }
    let mut order: Vec<usize> = (0..charts.len()).collect();
    order.sort_by(|&a, &b| sizes[b].y.total_cmp(&sizes[a].y).then(sizes[b].x.total_cmp(&sizes[a].x)));
    let total: f64 = sizes.iter().map(|s| s.x * s.y).sum::<f64>().max(1e-30);
    // Pack in model units with gap g (model units). The final scale s maps the packed square to
    // [margin, 1 - margin]; then g * s must be >= margin. Iterate on g.
    let mut g = total.sqrt() * margin * 2.0;
    let mut result = (Vec::new(), 1.0);
    for _ in 0..6 {
        let mut best: Option<(f64, Vec<DVec2>)> = None;
        for wf in [0.9, 1.0, 1.1, 1.25, 1.4] {
            let width = (total.sqrt() * wf).max(sizes.iter().map(|s| s.x).fold(0.0, f64::max)) + g;
            let mut off = vec![DVec2::ZERO; charts.len()];
            let (mut x, mut y, mut row_h, mut max_w) = (g, g, 0.0f64, 0.0f64);
            for &i in &order {
                let s = sizes[i];
                if x + s.x + g > width && x > g {
                    y += row_h + g;
                    x = g;
                    row_h = 0.0;
                }
                off[i] = DVec2::new(x, y);
                x += s.x + g;
                row_h = row_h.max(s.y);
                max_w = max_w.max(x);
            }
            let side = max_w.max(y + row_h + g);
            if best.as_ref().map(|b| side < b.0).unwrap_or(true) {
                best = Some((side, off));
            }
        }
        let (side, off) = best.unwrap();
        let s = 1.0 / side;
        result = (off, s);
        if g * s >= margin * 0.999 {
            break;
        }
        g = margin / s * 1.02;
    }
    let (off, s) = result;
    for (i, ch) in charts.iter_mut().enumerate() {
        for p in ch.uv.iter_mut() {
            *p = (*p + off[i]) * s;
        }
    }
    (g * s, s)
}
