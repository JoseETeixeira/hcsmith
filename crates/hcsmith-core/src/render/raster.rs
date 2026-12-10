//! Triangle raster in pixel space (moved from render.rs, M6 step 0; no change of behaviour).

use glam::DVec2;

/// Rasterize one triangle in pixel space (pixel centres at +0.5). Calls `f(x, y, bary)` for each
/// covered pixel (top-left fill rule, both windings).
pub fn raster_tri(w: usize, h: usize, p: [DVec2; 3], f: impl FnMut(usize, usize, [f64; 3])) {
    raster_tri_rows(w, 0, h, p, f)
}

/// Like [`raster_tri`], but only rows `y0..y1` (for banded, parallel rasterization).
pub fn raster_tri_rows(w: usize, y0: usize, y1: usize, p: [DVec2; 3], mut f: impl FnMut(usize, usize, [f64; 3])) {
    let area = (p[1] - p[0]).perp_dot(p[2] - p[0]);
    if area.abs() < 1e-12 || y1 <= y0 {
        return;
    }
    let lo = p[0].min(p[1]).min(p[2]);
    let hi = p[0].max(p[1]).max(p[2]);
    let x0 = (lo.x.floor().max(0.0)) as i64;
    let ya = (lo.y.floor().max(y0 as f64)) as i64;
    let x1 = (hi.x.ceil().min(w as f64 - 1.0)) as i64;
    let yb = (hi.y.ceil().min(y1 as f64 - 1.0)) as i64;
    let inv = 1.0 / area;
    for y in ya..=yb {
        for x in x0..=x1 {
            let q = DVec2::new(x as f64 + 0.5, y as f64 + 0.5);
            let w0 = (p[2] - p[1]).perp_dot(q - p[1]) * inv;
            let w1 = (p[0] - p[2]).perp_dot(q - p[2]) * inv;
            let w2 = 1.0 - w0 - w1;
            if w0 >= 0.0 && w1 >= 0.0 && w2 >= 0.0 {
                f(x as usize, y as usize, [w0, w1, w2]);
            }
        }
    }
}
