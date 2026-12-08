//! UV raster of the low mesh: which triangle owns which texel, and where.
//!
//! Port of `zbuf_add_to_span`, `zspan_scanconvert` (Blender `source/blender/render/intern/zbuf.cc`) and
//! `RE_bake_pixels_populate`, `bake_differentials`, `store_bake_pixel` (`render/intern/bake.cc`),
//! commit fbe6228, GPL-2.0-or-later. The f32/f64 mix of the C code is kept, so that the same texels
//! are covered and the last triangle wins, as in Blender.
//!
//! Image rows here are in Blender order: row 0 is the bottom row (V = 0). `output` flips on write.

use crate::tess::BakeMesh;

#[derive(Clone, Copy, Debug)]
pub struct BakePixel {
    /// Triangle index, -1 = no triangle.
    pub prim: i32,
    /// Barycentric weights of corners 0 and 1 (corner 2 = 1 - u - v).
    pub u: f32,
    pub v: f32,
    pub du_dx: f32,
    pub du_dy: f32,
    pub dv_dx: f32,
    pub dv_dy: f32,
}

impl Default for BakePixel {
    fn default() -> Self {
        BakePixel { prim: -1, u: 0.0, v: 0.0, du_dx: 0.0, du_dy: 0.0, dv_dx: 0.0, dv_dy: 0.0 }
    }
}

struct ZSpan {
    rectx: i32,
    recty: i32,
    miny1: i32,
    maxy1: i32,
    miny2: i32,
    maxy2: i32,
    // Vertex identity (0, 1, 2) instead of C pointers.
    minp1: Option<usize>,
    maxp1: Option<usize>,
    minp2: Option<usize>,
    maxp2: Option<usize>,
    span1: Vec<f32>,
    span2: Vec<f32>,
}

impl ZSpan {
    fn new(w: i32, h: i32) -> ZSpan {
        ZSpan { rectx: w, recty: h, miny1: 0, maxy1: 0, miny2: 0, maxy2: 0, minp1: None, maxp1: None, minp2: None, maxp2: None, span1: vec![0.0; h as usize], span2: vec![0.0; h as usize] }
    }
    fn init(&mut self) {
        self.miny1 = self.recty + 1;
        self.miny2 = self.recty + 1;
        self.maxy1 = -1;
        self.maxy2 = -1;
        self.minp1 = None;
        self.maxp1 = None;
        self.minp2 = None;
        self.maxp2 = None;
    }

    fn add_to_span(&mut self, v: &[[f32; 2]; 3], i1: usize, i2: usize) {
        let (v1, v2) = (v[i1], v[i2]);
        let (mini, maxi) = if v1[1] < v2[1] { (i1, i2) } else { (i2, i1) };
        let (minv, maxv) = (v[mini], v[maxi]);
        let mut my0 = (minv[1] as f64).ceil() as i32;
        let mut my2 = (maxv[1] as f64).floor() as i32;
        if my2 < 0 || my0 >= self.recty {
            return;
        }
        if my2 >= self.recty {
            my2 = self.recty - 1;
        }
        my0 = my0.max(0);
        if my0 > my2 {
            return;
        }
        let xx1: f32 = maxv[1] - minv[1];
        let (dx0, mut xs0): (f32, f32) = if xx1 > f32::EPSILON {
            let dx0 = (minv[0] - maxv[0]) / xx1;
            (dx0, dx0 * (minv[1] - my2 as f32) + minv[0])
        } else {
            (0.0, minv[0].min(maxv[0]))
        };
        let use1 = if self.maxp1.is_none() { true } else { Some(maxi) == self.minp1 || Some(mini) == self.maxp1 };
        if use1 {
            if self.minp1.is_none() || v[self.minp1.unwrap()][1] > minv[1] {
                self.minp1 = Some(mini);
            }
            if self.maxp1.is_none() || v[self.maxp1.unwrap()][1] < maxv[1] {
                self.maxp1 = Some(maxi);
            }
            self.miny1 = self.miny1.min(my0);
            self.maxy1 = self.maxy1.max(my2);
        } else {
            if self.minp2.is_none() || v[self.minp2.unwrap()][1] > minv[1] {
                self.minp2 = Some(mini);
            }
            if self.maxp2.is_none() || v[self.maxp2.unwrap()][1] < maxv[1] {
                self.maxp2 = Some(maxi);
            }
            self.miny2 = self.miny2.min(my0);
            self.maxy2 = self.maxy2.max(my2);
        }
        let span = if use1 { &mut self.span1 } else { &mut self.span2 };
        let mut y = my2;
        while y >= my0 {
            span[y as usize] = xs0;
            y -= 1;
            xs0 += dx0;
        }
    }

    /// Scan-convert a triangle; calls `f(x, y, u, v)` (u, v = weights of v1 and v2).
    fn scanconvert(&mut self, v: &[[f32; 2]; 3], mut f: impl FnMut(i32, i32, f32, f32)) {
        self.init();
        self.add_to_span(v, 0, 1);
        self.add_to_span(v, 1, 2);
        self.add_to_span(v, 2, 0);
        if self.minp2.is_none() || self.maxp2.is_none() {
            return;
        }
        let my0 = self.miny1.max(self.miny2);
        let my2 = self.maxy1.min(self.maxy2);
        if my2 < my0 {
            return;
        }
        let (v1, v2, v3) = (v[0], v[1], v[2]);
        let x1: f32 = v1[0] - v2[0];
        let x2: f32 = v2[0] - v3[0];
        let y1: f32 = v1[1] - v2[1];
        let y2: f32 = v2[1] - v3[1];
        let mut z1: f32 = 1.0;
        let mut z2: f32 = 0.0;
        let mut x0: f32 = y1 * z2 - z1 * y2;
        let mut y0: f32 = z1 * x2 - x1 * z2;
        let z0: f32 = x1 * y2 - y1 * x2;
        if z0 == 0.0 {
            return;
        }
        let mut xx1: f32 = (x0 * v1[0] + y0 * v1[1]) / z0 + 1.0;
        let uxd: f32 = (-(x0 as f64) / z0 as f64) as f32;
        let uyd: f32 = (-(y0 as f64) / z0 as f64) as f32;
        let uy0: f32 = (my2 as f64 * uyd as f64 + xx1 as f64) as f32;
        z1 = -1.0;
        z2 = 1.0;
        x0 = y1 * z2 - z1 * y2;
        y0 = z1 * x2 - x1 * z2;
        xx1 = (x0 * v1[0] + y0 * v1[1]) / z0;
        let vxd: f32 = (-(x0 as f64) / z0 as f64) as f32;
        let vyd: f32 = (-(y0 as f64) / z0 as f64) as f32;
        let vy0: f32 = (my2 as f64 * vyd as f64 + xx1 as f64) as f32;
        let mut i: i32 = 0;
        let mut y = my2;
        while y >= my0 {
            let s1 = self.span1[y as usize];
            let s2 = self.span2[y as usize];
            let mut sn1 = (s1.min(s2) as f64).floor() as i32;
            let mut sn2 = (s1.max(s2) as f64).floor() as i32;
            sn1 += 1;
            if sn2 >= self.rectx {
                sn2 = self.rectx - 1;
            }
            sn1 = sn1.max(0);
            // C: u = ((double(sn1) * uxd) + uy0) - (i * uyd); i * uyd is int * float = float.
            let u: f32 = ((sn1 as f64 * uxd as f64 + uy0 as f64) - (i as f32 * uyd) as f64) as f32;
            let vv: f32 = ((sn1 as f64 * vxd as f64 + vy0 as f64) - (i as f32 * vyd) as f64) as f32;
            let mut j: i32 = 0;
            let mut x = sn1;
            while x <= sn2 {
                f(x, y, u + j as f32 * uxd, vv + j as f32 * vxd);
                j += 1;
                x += 1;
            }
            i += 1;
            y -= 1;
        }
    }
}

/// Rasterize the triangles of `m` (UV set `set`) into a `w` x `h` image.
/// Pixel `y * w + x`, row 0 at the bottom (Blender order).
pub fn populate(m: &BakeMesh, set: usize, w: usize, h: usize) -> Vec<BakePixel> {
    let mut px = vec![BakePixel::default(); w * h];
    let mut zs = ZSpan::new(w as i32, h as i32);
    for t in 0..m.tri_count() {
        let mut vec = [[0f32; 2]; 3];
        for (a, vv) in vec.iter_mut().enumerate() {
            let uv = m.uv_blender(set, t * 3 + a);
            vv[0] = uv.x * w as f32 - (0.5 + 0.001);
            vv[1] = uv.y * h as f32 - (0.5 + 0.002);
        }
        let (du_dx, du_dy, dv_dx, dv_dy) = differentials(&vec[0], &vec[1], &vec[2]);
        zs.scanconvert(&vec, |x, y, u, v| {
            let i = y as usize * w + x as usize;
            px[i] = BakePixel { prim: t as i32, u, v, du_dx, du_dy, dv_dx, dv_dy };
        });
    }
    px
}

/// `bake_differentials`: (du_dx, du_dy, dv_dx, dv_dy).
fn differentials(uv1: &[f32; 2], uv2: &[f32; 2], uv3: &[f32; 2]) -> (f32, f32, f32, f32) {
    let mut a: f32 = (uv2[0] - uv1[0]) * (uv3[1] - uv1[1]) - (uv3[0] - uv1[0]) * (uv2[1] - uv1[1]);
    if a.abs() > f32::EPSILON {
        a = 0.5 / a;
        ((uv2[1] - uv3[1]) * a, (uv3[0] - uv2[0]) * a, (uv3[1] - uv1[1]) * a, (uv1[0] - uv3[0]) * a)
    } else {
        (0.0, 0.0, 0.0, 0.0)
    }
}
