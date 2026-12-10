//! Image textures for the PBR raster: a float mip chain (as the GPU builds it for EEVEE: an sRGB 8-bit image is
//! an SRGB8_A8 texture, so the mips are averaged in linear light) and a trilinear lookup with a level of detail
//! from the screen derivatives of the UV, with the anisotropic taps of the Blender default (`anisotropic_filter`
//! 2x). Wrap: repeat (the glTF default sampler and the Blender image extension REPEAT).

use glam::{Vec2, Vec4};
use hcsmith_core::render::Texture;

pub struct MipTexture {
    /// Level 0 is the full image. Rows from the top (glTF UV v = 0 at the top row).
    pub levels: Vec<Level>,
}

pub struct Level {
    pub w: usize,
    pub h: usize,
    pub px: Vec<Vec4>,
}

fn srgb_to_lin(c: f32) -> f32 {
    if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
}

impl MipTexture {
    /// `srgb`: the colour channels are sRGB encoded (base colour, emission); else data (normal, metal-rough).
    pub fn new(t: &Texture, srgb: bool) -> MipTexture {
        let lut: Vec<f32> = (0..256).map(|i| if srgb { srgb_to_lin(i as f32 / 255.0) } else { i as f32 / 255.0 }).collect();
        let px = t.px.iter().map(|p| Vec4::new(lut[p[0] as usize], lut[p[1] as usize], lut[p[2] as usize], p[3] as f32 / 255.0)).collect();
        MipTexture::from_linear(t.w, t.h, px)
    }

    /// A mip chain of linear float pixels (rows from the top).
    pub fn from_linear(w: usize, h: usize, px: Vec<Vec4>) -> MipTexture {
        let mut levels = vec![Level { w, h, px }];
        while {
            let l = levels.last().unwrap();
            l.w > 1 || l.h > 1
        } {
            let l = levels.last().unwrap();
            let (w, h) = ((l.w / 2).max(1), (l.h / 2).max(1));
            let mut px = Vec::with_capacity(w * h);
            for y in 0..h {
                for x in 0..w {
                    let (x0, y0) = ((2 * x).min(l.w - 1), (2 * y).min(l.h - 1));
                    let (x1, y1) = ((2 * x + 1).min(l.w - 1), (2 * y + 1).min(l.h - 1));
                    px.push((l.px[y0 * l.w + x0] + l.px[y0 * l.w + x1] + l.px[y1 * l.w + x0] + l.px[y1 * l.w + x1]) * 0.25);
                }
            }
            levels.push(Level { w, h, px });
        }
        MipTexture { levels }
    }

    fn bilinear(&self, lv: usize, uv: Vec2) -> Vec4 {
        let l = &self.levels[lv];
        let x = uv.x * l.w as f32 - 0.5;
        let y = uv.y * l.h as f32 - 0.5;
        let (xf, yf) = (x.floor(), y.floor());
        let (fx, fy) = (x - xf, y - yf);
        let (xi, yi) = (xf as i64, yf as i64);
        let get = |xx: i64, yy: i64| l.px[yy.rem_euclid(l.h as i64) as usize * l.w + xx.rem_euclid(l.w as i64) as usize];
        let a = get(xi, yi).lerp(get(xi + 1, yi), fx);
        let b = get(xi, yi + 1).lerp(get(xi + 1, yi + 1), fx);
        a.lerp(b, fy)
    }

    /// Trilinear sample at the level of detail `lod` (0 = full size), repeat wrap.
    pub fn trilinear(&self, uv: Vec2, lod: f32) -> Vec4 {
        let max = (self.levels.len() - 1) as f32;
        let lod = lod.clamp(0.0, max);
        let l0 = lod.floor() as usize;
        let f = lod - l0 as f32;
        let a = self.bilinear(l0, uv);
        if f <= 0.0 || l0 + 1 >= self.levels.len() { a } else { a.lerp(self.bilinear(l0 + 1, uv), f) }
    }

    /// Sample at `uv` with the UV derivatives per pixel `dx`, `dy` (anisotropic, at most `aniso` taps).
    pub fn sample(&self, uv: Vec2, dx: Vec2, dy: Vec2, aniso: u32) -> Vec4 {
        let sz = Vec2::new(self.levels[0].w as f32, self.levels[0].h as f32);
        let (px, py) = (dx * sz, dy * sz);
        let (lx, ly) = (px.length(), py.length());
        let (major, rmax, rmin) = if lx >= ly { (dx, lx, ly) } else { (dy, ly, lx) };
        if !(rmax > 0.0) || !rmax.is_finite() {
            return self.trilinear(uv, 0.0);
        }
        let n = (rmax / rmin.max(1e-12)).ceil().min(aniso.max(1) as f32).max(1.0);
        let lod = (rmax / n).max(rmin).max(1e-12).log2();
        if n <= 1.0 {
            return self.trilinear(uv, lod);
        }
        let k = n as u32;
        let mut acc = Vec4::ZERO;
        for i in 0..k {
            let t = (i as f32 + 0.5) / n - 0.5;
            acc += self.trilinear(uv + major * t, lod);
        }
        acc / n
    }
}
