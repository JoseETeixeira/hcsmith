//! Image Texture node sampling, port of Cycles (Blender v5.2.0, Apache-2.0):
//! `kernel/device/cpu/image.h` (`ImageInterpolator`: closest, linear, cubic B-spline; repeat, extend,
//! clip, mirror), `kernel/svm/image.h` (`svm_image_texture`, `svm_node_tex_image_box`).
//!
//! Storage follows Blender: row 0 = bottom row, `x = u * width`, `y = v * height`. 8-bit sRGB images keep
//! the bytes and convert to linear after the interpolation (`NODE_IMAGE_COMPRESS_AS_SRGB`). 16-bit and
//! float sRGB images convert to linear at load time (ImBuf float buffer).

use crate::material::srgb_to_linear;
use hcsmith_core::{Error, Result};

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Interp {
    Closest,
    Linear,
    Cubic,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Extension {
    Repeat,
    Extend,
    Clip,
    Mirror,
}

impl Interp {
    pub fn parse(s: &str) -> Option<Interp> {
        match s.to_ascii_lowercase().as_str() {
            "closest" => Some(Interp::Closest),
            "linear" => Some(Interp::Linear),
            "cubic" | "smart" => Some(Interp::Cubic),
            _ => None,
        }
    }
}

impl Extension {
    pub fn parse(s: &str) -> Option<Extension> {
        match s.to_ascii_lowercase().as_str() {
            "repeat" => Some(Extension::Repeat),
            "extend" => Some(Extension::Extend),
            "clip" => Some(Extension::Clip),
            "mirror" => Some(Extension::Mirror),
            _ => None,
        }
    }
}

/// One loaded image (Cycles image data).
#[derive(Clone)]
pub struct Image {
    pub w: usize,
    pub h: usize,
    /// RGBA 0..1, row 0 = bottom.
    pub px: Vec<[f32; 4]>,
    /// 8-bit sRGB: convert to linear after the interpolation.
    pub compress_as_srgb: bool,
}

impl Image {
    /// Decode a PNG/JPEG/... file. `srgb` = colour space sRGB (else Non-Color).
    pub fn load(bytes: &[u8], srgb: bool) -> Result<Image> {
        let d = image::load_from_memory(bytes)
            .map_err(|e| Error::msg(format!("cannot decode image: {e}")))?;
        let eight = matches!(
            d.color(),
            image::ColorType::L8
                | image::ColorType::La8
                | image::ColorType::Rgb8
                | image::ColorType::Rgba8
        );
        let (w, h) = (d.width() as usize, d.height() as usize);
        let mut px = vec![[0f32; 4]; w * h];
        if eight {
            let r = d.to_rgba8();
            for (i, p) in r.pixels().enumerate() {
                let (x, y) = (i % w, i / w);
                let f = 1.0f32 / 255.0;
                px[(h - 1 - y) * w + x] = [
                    p.0[0] as f32 * f,
                    p.0[1] as f32 * f,
                    p.0[2] as f32 * f,
                    p.0[3] as f32 * f,
                ];
            }
        } else {
            let r = d.to_rgba32f();
            for (i, p) in r.pixels().enumerate() {
                let (x, y) = (i % w, i / w);
                let mut c = p.0;
                if srgb {
                    for k in 0..3 {
                        c[k] = srgb_to_linear(c[k]);
                    }
                }
                px[(h - 1 - y) * w + x] = c;
            }
        }
        Ok(Image {
            w,
            h,
            px,
            compress_as_srgb: eight && srgb,
        })
    }

    #[inline]
    fn read(&self, x: i32, y: i32) -> [f32; 4] {
        self.px[y as usize * self.w + x as usize]
    }

    #[inline]
    fn read_clip(&self, x: i32, y: i32) -> [f32; 4] {
        if x < 0 || x >= self.w as i32 || y < 0 || y >= self.h as i32 {
            return [0.0; 4];
        }
        self.read(x, y)
    }

    /// Raw interpolated value at pixel coordinates (`ImageInterpolator::interp`).
    pub fn interp(&self, x: f32, y: f32, interp: Interp, ext: Extension) -> [f32; 4] {
        let (w, h) = (self.w as i32, self.h as i32);
        match interp {
            Interp::Closest => {
                let (_, mut ix) = frac(x);
                let (_, mut iy) = frac(y);
                match ext {
                    Extension::Repeat => {
                        ix = wrap_periodic(ix, w);
                        iy = wrap_periodic(iy, h);
                    }
                    Extension::Clip => {
                        if ix < 0 || ix >= w || iy < 0 || iy >= h {
                            return [0.0; 4];
                        }
                    }
                    Extension::Extend => {
                        ix = ix.clamp(0, w - 1);
                        iy = iy.clamp(0, h - 1);
                    }
                    Extension::Mirror => {
                        ix = wrap_mirror(ix, w);
                        iy = wrap_mirror(iy, h);
                    }
                }
                self.read(ix, iy)
            }
            Interp::Linear => {
                let (tx, mut ix) = frac(x - 0.5);
                let (ty, mut iy) = frac(y - 0.5);
                let (nix, niy);
                let clip = ext == Extension::Clip;
                match ext {
                    Extension::Repeat => {
                        ix = wrap_periodic(ix, w);
                        nix = wrap_periodic(ix + 1, w);
                        iy = wrap_periodic(iy, h);
                        niy = wrap_periodic(iy + 1, h);
                    }
                    Extension::Clip => {
                        nix = ix + 1;
                        niy = iy + 1;
                    }
                    Extension::Extend => {
                        nix = (ix + 1).clamp(0, w - 1);
                        ix = ix.clamp(0, w - 1);
                        niy = (iy + 1).clamp(0, h - 1);
                        iy = iy.clamp(0, h - 1);
                    }
                    Extension::Mirror => {
                        nix = wrap_mirror(ix + 1, w);
                        ix = wrap_mirror(ix, w);
                        niy = wrap_mirror(iy + 1, h);
                        iy = wrap_mirror(iy, h);
                    }
                }
                let rd = |a: i32, b: i32| {
                    if clip {
                        self.read_clip(a, b)
                    } else {
                        self.read(a, b)
                    }
                };
                let (a, b, c, d) = (rd(ix, iy), rd(nix, iy), rd(ix, niy), rd(nix, niy));
                let mut o = [0f32; 4];
                for k in 0..4 {
                    o[k] = (1.0 - ty) * (1.0 - tx) * a[k]
                        + (1.0 - ty) * tx * b[k]
                        + ty * (1.0 - tx) * c[k]
                        + ty * tx * d[k];
                }
                o
            }
            Interp::Cubic => {
                let (tx, mut ix) = frac(x - 0.5);
                let (ty, mut iy) = frac(y - 0.5);
                let (pix, nix, nnix, piy, niy, nniy);
                match ext {
                    Extension::Repeat => {
                        ix = wrap_periodic(ix, w);
                        pix = wrap_periodic(ix - 1, w);
                        nix = wrap_periodic(ix + 1, w);
                        nnix = wrap_periodic(ix + 2, w);
                        iy = wrap_periodic(iy, h);
                        piy = wrap_periodic(iy - 1, h);
                        niy = wrap_periodic(iy + 1, h);
                        nniy = wrap_periodic(iy + 2, h);
                    }
                    Extension::Clip => {
                        if ix < -2 || ix > w || iy < -2 || iy > h {
                            return [0.0; 4];
                        }
                        pix = ix - 1;
                        nix = ix + 1;
                        nnix = ix + 2;
                        piy = iy - 1;
                        niy = iy + 1;
                        nniy = iy + 2;
                    }
                    Extension::Extend => {
                        pix = (ix - 1).clamp(0, w - 1);
                        nix = (ix + 1).clamp(0, w - 1);
                        nnix = (ix + 2).clamp(0, w - 1);
                        ix = ix.clamp(0, w - 1);
                        piy = (iy - 1).clamp(0, h - 1);
                        niy = (iy + 1).clamp(0, h - 1);
                        nniy = (iy + 2).clamp(0, h - 1);
                        iy = iy.clamp(0, h - 1);
                    }
                    Extension::Mirror => {
                        pix = wrap_mirror(ix - 1, w);
                        nix = wrap_mirror(ix + 1, w);
                        nnix = wrap_mirror(ix + 2, w);
                        ix = wrap_mirror(ix, w);
                        piy = wrap_mirror(iy - 1, h);
                        niy = wrap_mirror(iy + 1, h);
                        nniy = wrap_mirror(iy + 2, h);
                        iy = wrap_mirror(iy, h);
                    }
                }
                let xc = [pix, ix, nix, nnix];
                let yc = [piy, iy, niy, nniy];
                let u = spline_weights(tx);
                let v = spline_weights(ty);
                let mut o = [0f32; 4];
                for k in 0..4 {
                    let mut acc = 0f32;
                    for col in 0..4 {
                        let d = |r: usize| self.read_clip(xc[r], yc[col])[k];
                        acc += v[col] * (u[0] * d(0) + u[1] * d(1) + u[2] * d(2) + u[3] * d(3));
                    }
                    o[k] = acc;
                }
                o
            }
        }
    }

    /// `svm_image_texture` for a texture coordinate (u, v): interpolation, then sRGB to linear.
    pub fn sample(&self, u: f32, v: f32, interp: Interp, ext: Extension) -> [f32; 4] {
        let mut r = self.interp(u * self.w as f32, v * self.h as f32, interp, ext);
        if self.compress_as_srgb {
            for k in 0..3 {
                r[k] = srgb_to_linear(r[k]);
            }
        }
        r
    }

    /// `svm_node_tex_image_box`: box projection with the object space normal `n` and blend.
    pub fn sample_box(
        &self,
        co: [f32; 3],
        n: [f32; 3],
        blend: f32,
        interp: Interp,
        ext: Extension,
    ) -> [f32; 4] {
        let signed_n = n;
        let mut n = n.map(f32::abs);
        let s = n[0] + n[1] + n[2];
        n = n.map(|c| c / s);
        let mut wt = [0f32; 3];
        let limit = 0.5 * (1.0 + blend);
        if n[0] > limit * (n[0] + n[1]) && n[0] > limit * (n[0] + n[2]) {
            wt[0] = 1.0;
        } else if n[1] > limit * (n[0] + n[1]) && n[1] > limit * (n[1] + n[2]) {
            wt[1] = 1.0;
        } else if n[2] > limit * (n[0] + n[2]) && n[2] > limit * (n[1] + n[2]) {
            wt[2] = 1.0;
        } else if blend > 0.0 {
            if n[2] < (1.0 - limit) * (n[1] + n[0]) {
                wt[0] = n[0] / (n[0] + n[1]);
                wt[0] = ((wt[0] - 0.5 * (1.0 - blend)) / blend).clamp(0.0, 1.0);
                wt[1] = 1.0 - wt[0];
            } else if n[0] < (1.0 - limit) * (n[1] + n[2]) {
                wt[1] = n[1] / (n[1] + n[2]);
                wt[1] = ((wt[1] - 0.5 * (1.0 - blend)) / blend).clamp(0.0, 1.0);
                wt[2] = 1.0 - wt[1];
            } else if n[1] < (1.0 - limit) * (n[0] + n[2]) {
                wt[0] = n[0] / (n[0] + n[2]);
                wt[0] = ((wt[0] - 0.5 * (1.0 - blend)) / blend).clamp(0.0, 1.0);
                wt[2] = 1.0 - wt[0];
            } else {
                for k in 0..3 {
                    wt[k] = ((2.0 - limit) * n[k] + (limit - 1.0)) / (2.0 * limit - 1.0);
                }
            }
        } else {
            wt[0] = 1.0;
        }
        let mut f = [0f32; 4];
        let mut add = |w: f32, c: [f32; 4]| {
            for k in 0..4 {
                f[k] += w * c[k];
            }
        };
        if wt[0] > 0.0 {
            let u = if signed_n[0] < 0.0 {
                1.0 - co[1]
            } else {
                co[1]
            };
            add(wt[0], self.sample(u, co[2], interp, ext));
        }
        if wt[1] > 0.0 {
            let u = if signed_n[1] > 0.0 {
                1.0 - co[0]
            } else {
                co[0]
            };
            add(wt[1], self.sample(u, co[2], interp, ext));
        }
        if wt[2] > 0.0 {
            let u = if signed_n[2] > 0.0 {
                1.0 - co[1]
            } else {
                co[1]
            };
            add(wt[2], self.sample(u, co[0], interp, ext));
        }
        f
    }
}

fn spline_weights(t: f32) -> [f32; 4] {
    [
        (((-1.0f32 / 6.0) * t + 0.5) * t - 0.5) * t + (1.0 / 6.0),
        ((0.5 * t - 1.0) * t) * t + (2.0 / 3.0),
        ((-0.5 * t + 0.5) * t + 0.5) * t + (1.0 / 6.0),
        (1.0 / 6.0) * t * t * t,
    ]
}

#[inline]
fn frac(x: f32) -> (f32, i32) {
    let i = (x as i32) - if x < 0.0 { 1 } else { 0 };
    (x - i as f32, i)
}

#[inline]
fn wrap_periodic(x: i32, w: i32) -> i32 {
    let x = x % w;
    if x < 0 { x + w } else { x }
}

#[inline]
fn wrap_mirror(x: i32, w: i32) -> i32 {
    let m = (x + (x < 0) as i32).abs() % (2 * w);
    if m >= w { 2 * w - m - 1 } else { m }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn linear_and_cubic_on_constant_image() {
        let img = Image {
            w: 4,
            h: 4,
            px: vec![[0.25, 0.5, 0.75, 1.0]; 16],
            compress_as_srgb: false,
        };
        for i in [Interp::Closest, Interp::Linear, Interp::Cubic] {
            let c = img.sample(0.37, 0.81, i, Extension::Repeat);
            assert!((c[1] - 0.5).abs() < 1e-6, "{i:?} {c:?}");
        }
        assert_eq!(
            img.sample(1.5, 0.5, Interp::Linear, Extension::Clip),
            [0.0; 4]
        );
    }
}
