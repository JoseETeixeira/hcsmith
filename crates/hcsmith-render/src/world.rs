//! The world of the PBR raster: a uniform colour (Background node colour x strength) or an equirectangular
//! environment image (Environment Texture node x strength, with the rotation of a Mapping node).
//!
//! Lighting as EEVEE (Blender 5.2) does with the world light probe and no ray tracing: diffuse from the L1
//! spherical harmonics of the world (`eevee_spherical_harmonics.bsl.hh`, `spherical_harmonics_evaluate_lambert`),
//! specular from the prefiltered world at the roughness of the closure (here: a mip chain of the equirectangular
//! image), no occlusion. The background pixels show the world (`node_tex_environment_equirectangular`).
//! Image files: Radiance HDR (`.hdr`), OpenEXR (`.exr`, crate `exr`), and 8-bit PNG / JPEG / WebP (sRGB).

use crate::texture::MipTexture;
use glam::{Mat3, Vec2, Vec3, Vec4};
use hcsmith_core::{Error, Result};
use std::f32::consts::PI;

pub enum World {
    Color(Vec3),
    Env(Box<EnvWorld>),
}

pub struct EnvWorld {
    pub tex: MipTexture,
    pub strength: f32,
    /// World direction -> texture coordinate direction (the Mapping node rotation).
    pub to_tex: Mat3,
    /// L1 SH of the radiance (already x strength): c00, c1-1 (y), c10 (z), c11 (x).
    pub sh: [Vec3; 4],
}

/// `node_tex_environment_equirectangular`: direction -> (u, v), v = 0 at the bottom (Blender image rows).
pub fn equirect_uv(d: Vec3) -> Vec2 {
    let n = d.normalize_or_zero();
    Vec2::new(-n.y.atan2(n.x) / (2.0 * PI) + 0.5, n.z.atan2(n.x.hypot(n.y)) / PI + 0.5)
}

/// Euler XYZ rotation matrix (Blender `eul_to_mat3`).
pub fn euler_xyz(r: [f32; 3]) -> Mat3 {
    Mat3::from_rotation_z(r[2]) * Mat3::from_rotation_y(r[1]) * Mat3::from_rotation_x(r[0])
}

impl World {
    /// From the `world` object of the render extra: `{"color": [r, g, b]}` and optional
    /// `{"env": {"path": .., "strength": 1, "rotation": [x, y, z], "mapping_type": "POINT"}}`.
    pub fn from_json(w: Option<&serde_json::Value>) -> Result<World> {
        let Some(w) = w else { return Ok(World::Color(Vec3::ZERO)) };
        let f3 = |v: Option<&serde_json::Value>, d: f32| -> Vec3 {
            let a = v.and_then(|x| x.as_array());
            let g = |i: usize| a.and_then(|a| a.get(i)).and_then(|x| x.as_f64()).map(|x| x as f32).unwrap_or(d);
            Vec3::new(g(0), g(1), g(2))
        };
        if let Some(env) = w.get("env").filter(|e| !e.is_null()) {
            let path = env.get("path").and_then(|x| x.as_str()).ok_or_else(|| Error::msg("render: world.env.path is missing"))?;
            let strength = env.get("strength").and_then(|x| x.as_f64()).unwrap_or(1.0) as f32;
            let rot = f3(env.get("rotation"), 0.0);
            let m = euler_xyz(rot.to_array());
            let to_tex = match env.get("mapping_type").and_then(|x| x.as_str()).unwrap_or("POINT") {
                "POINT" | "VECTOR" => m,
                "TEXTURE" => m.transpose(),
                t => return Err(Error::msg(format!("not implemented: world mapping type '{t}' (POINT, VECTOR, TEXTURE)"))),
            };
            let (w, h, px) = read_image(path)?;
            return Ok(World::Env(Box::new(EnvWorld::new(w, h, px, strength, to_tex))));
        }
        Ok(World::Color(f3(w.get("color"), 0.0)))
    }

    /// The radiance seen along the direction `d` (background pixels).
    pub fn background(&self, d: Vec3) -> Vec3 {
        match self {
            World::Color(c) => *c,
            World::Env(e) => e.radiance(d, 0.0),
        }
    }

    /// Diffuse lighting (radiance per unit albedo) for the normal `n`.
    pub fn diffuse(&self, n: Vec3) -> Vec3 {
        match self {
            World::Color(c) => *c,
            World::Env(e) => {
                let t = e.to_tex * n;
                // spherical_harmonics_evaluate_lambert (L1): A0 = pi, A1 = 2 pi / 3, divided by pi.
                let y1 = 0.488_602_5;
                let r = e.sh[0] * 0.282_094_8 + (e.sh[1] * (y1 * t.y) + e.sh[2] * (y1 * t.z) + e.sh[3] * (y1 * t.x)) * (2.0 / 3.0);
                r.max(Vec3::ZERO)
            }
        }
    }

    /// Specular lighting along the reflected direction `r` for the GGX roughness.
    pub fn specular(&self, r: Vec3, roughness: f32) -> Vec3 {
        match self {
            World::Color(c) => *c,
            World::Env(e) => {
                let a = (roughness * roughness).max(1e-3);
                // The lobe width in texels of level 0: about 2 alpha radians.
                let w = e.tex.levels[0].w as f32;
                let lod = (2.0 * a * w / (2.0 * PI)).max(1.0).log2();
                e.radiance(r, lod)
            }
        }
    }
}

impl EnvWorld {
    pub fn new(w: usize, h: usize, px: Vec<Vec4>, strength: f32, to_tex: Mat3) -> EnvWorld {
        // L1 SH projection over the pixels (solid angle weight).
        let mut sh = [Vec3::ZERO; 4];
        let step = (w / 256).max(1);
        let y1 = 0.488_602_5f32;
        for y in (0..h).step_by(step) {
            // Rows from the top: v = 1 - (y + 0.5) / h.
            let v = 1.0 - (y as f32 + 0.5) / h as f32;
            let lat = (v - 0.5) * PI;
            let dw = (2.0 * PI / w as f32) * (PI / h as f32) * lat.cos() * (step * step) as f32;
            for x in (0..w).step_by(step) {
                let u = (x as f32 + 0.5) / w as f32;
                // Inverse of equirect_uv: u = -atan2(y, x) / 2pi + 0.5.
                let phi = -(u - 0.5) * 2.0 * PI;
                let d = Vec3::new(lat.cos() * phi.cos(), lat.cos() * phi.sin(), lat.sin());
                let c = px[y * w + x].truncate() * strength * dw;
                sh[0] += c * 0.282_094_8;
                sh[1] += c * (y1 * d.y);
                sh[2] += c * (y1 * d.z);
                sh[3] += c * (y1 * d.x);
            }
        }
        EnvWorld { tex: MipTexture::from_linear(w, h, px), strength, to_tex, sh }
    }

    pub fn radiance(&self, d: Vec3, lod: f32) -> Vec3 {
        let uv = equirect_uv(self.to_tex * d);
        self.tex.trilinear(Vec2::new(uv.x, 1.0 - uv.y), lod).truncate() * self.strength
    }
}

/// Read an environment image: linear RGBA, rows from the top.
pub fn read_image(path: &str) -> Result<(usize, usize, Vec<Vec4>)> {
    let lower = path.to_ascii_lowercase();
    if lower.ends_with(".hdr") {
        let bytes = std::fs::read(path).map_err(|e| Error::msg(format!("render: cannot read world image {path}: {e}")))?;
        return read_hdr(&bytes).map_err(|e| Error::msg(format!("render: world image {path}: {e}")));
    }
    if lower.ends_with(".exr") {
        use exr::prelude::read_first_rgba_layer_from_file;
        let img = read_first_rgba_layer_from_file(
            path,
            |res, _| (res.width(), res.height(), vec![Vec4::ZERO; res.width() * res.height()]),
            |(w, _, px): &mut (usize, usize, Vec<Vec4>), pos, (r, g, b, a): (f32, f32, f32, f32)| {
                px[pos.y() * *w + pos.x()] = Vec4::new(r, g, b, a);
            },
        )
        .map_err(|e| Error::msg(format!("render: cannot read world image {path}: {e}")))?;
        let (w, h, px) = img.layer_data.channel_data.pixels;
        return Ok((w, h, px));
    }
    let bytes = std::fs::read(path).map_err(|e| Error::msg(format!("render: cannot read world image {path}: {e}")))?;
    let t = hcsmith_core::render::Texture::decode(&bytes)?;
    let lin = |c: u8| {
        let c = c as f32 / 255.0;
        if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
    };
    Ok((t.w, t.h, t.px.iter().map(|p| Vec4::new(lin(p[0]), lin(p[1]), lin(p[2]), p[3] as f32 / 255.0)).collect()))
}

/// Radiance RGBE (`.hdr`), flat or new-style RLE scanlines, orientation "-Y h +X w".
pub fn read_hdr(b: &[u8]) -> std::result::Result<(usize, usize, Vec<Vec4>), String> {
    let mut i = 0;
    let mut line = || -> std::result::Result<String, String> {
        let s = i;
        while i < b.len() && b[i] != b'\n' {
            i += 1;
        }
        if i >= b.len() {
            return Err("truncated header".into());
        }
        let l = String::from_utf8_lossy(&b[s..i]).to_string();
        i += 1;
        Ok(l)
    };
    let first = line()?;
    if !first.starts_with("#?") {
        return Err("not a Radiance HDR file".into());
    }
    loop {
        let l = line()?;
        if l.is_empty() {
            break;
        }
        if let Some(f) = l.strip_prefix("FORMAT=") {
            if f.trim() != "32-bit_rle_rgbe" {
                return Err(format!("format {f} is not supported"));
            }
        }
    }
    let res = line()?;
    let t: Vec<&str> = res.split_whitespace().collect();
    if t.len() != 4 || t[0] != "-Y" || t[2] != "+X" {
        return Err(format!("orientation '{res}' is not supported (only -Y h +X w)"));
    }
    let h: usize = t[1].parse().map_err(|_| "bad height")?;
    let w: usize = t[3].parse().map_err(|_| "bad width")?;
    let mut px = Vec::with_capacity(w * h);
    let mut scan = vec![[0u8; 4]; w];
    for _ in 0..h {
        if i + 4 > b.len() {
            return Err("truncated data".into());
        }
        if w >= 8 && w < 32768 && b[i] == 2 && b[i + 1] == 2 && b[i + 2] & 0x80 == 0 {
            if ((b[i + 2] as usize) << 8 | b[i + 3] as usize) != w {
                return Err("bad scanline width".into());
            }
            i += 4;
            for c in 0..4 {
                let mut x = 0;
                while x < w {
                    let n = *b.get(i).ok_or("truncated data")? as usize;
                    i += 1;
                    if n > 128 {
                        let n = n - 128;
                        let v = *b.get(i).ok_or("truncated data")?;
                        i += 1;
                        for k in 0..n.min(w - x) {
                            scan[x + k][c] = v;
                        }
                        x += n;
                    } else {
                        if n == 0 || i + n > b.len() {
                            return Err("bad run".into());
                        }
                        for k in 0..n.min(w - x) {
                            scan[x + k][c] = b[i + k];
                        }
                        i += n;
                        x += n;
                    }
                }
            }
        } else {
            for s in scan.iter_mut() {
                if i + 4 > b.len() {
                    return Err("truncated data".into());
                }
                *s = [b[i], b[i + 1], b[i + 2], b[i + 3]];
                i += 4;
            }
        }
        for s in &scan {
            let f = if s[3] == 0 { 0.0 } else { (2f32).powi(s[3] as i32 - 136) };
            px.push(Vec4::new(s[0] as f32 * f, s[1] as f32 * f, s[2] as f32 * f, 1.0));
        }
    }
    Ok((w, h, px))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uniform_env_gives_its_value_for_diffuse_and_specular() {
        let (w, h) = (64, 32);
        let e = EnvWorld::new(w, h, vec![Vec4::new(0.5, 0.25, 1.0, 1.0); w * h], 2.0, Mat3::IDENTITY);
        let wd = World::Env(Box::new(e));
        for n in [Vec3::Z, Vec3::X, -Vec3::Y] {
            let d = wd.diffuse(n);
            assert!((d - Vec3::new(1.0, 0.5, 2.0)).abs().max_element() < 0.01, "{d:?}");
            let s = wd.specular(n, 0.5);
            assert!((s - Vec3::new(1.0, 0.5, 2.0)).abs().max_element() < 1e-4, "{s:?}");
        }
    }

    #[test]
    fn equirect_axes_as_blender() {
        // +X looks at the image centre; +Y at u = 0.25; up at v = 1.
        assert!((equirect_uv(Vec3::new(1.0, 0.0, 0.001)) - Vec2::new(0.5, 0.5)).length() < 1e-3);
        assert!((equirect_uv(Vec3::new(0.0, 1.0, 0.001)).x - 0.25).abs() < 1e-3);
        assert!((equirect_uv(Vec3::new(0.001, 0.0, 1.0)).y - 1.0).abs() < 1e-3);
    }

    #[test]
    fn hdr_flat_and_rle_read() {
        // Flat 1x1 (width < 8 is always flat): RGBE (128, 64, 32, 129) = (1, 0.5, 0.25).
        let mut f = b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 1 +X 1\n".to_vec();
        f.extend([128, 64, 32, 129]);
        let (w, h, px) = read_hdr(&f).unwrap();
        assert_eq!((w, h), (1, 1));
        assert!((px[0] - Vec4::new(1.0, 0.5, 0.25, 1.0)).abs().max_element() < 1e-6);
        // RLE 8x1: each channel one run of 8.
        let mut f = b"#?RADIANCE\n\n-Y 1 +X 8\n".to_vec();
        f.extend([2, 2, 0, 8]);
        for v in [128u8, 64, 32, 129] {
            f.extend([128 + 8, v]);
        }
        let (_, _, px) = read_hdr(&f).unwrap();
        assert_eq!(px.len(), 8);
        assert!((px[7] - Vec4::new(1.0, 0.5, 0.25, 1.0)).abs().max_element() < 1e-6);
    }
}
