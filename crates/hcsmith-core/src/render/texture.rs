//! Texture decode, cache and lookup (moved from render.rs, M6 step 0; no change of behaviour).

use crate::{Error, Result};
use glam::Vec4;
use std::collections::HashMap;

/// Decoded RGBA8 image with bilinear, repeating lookup (returns linear RGBA when `srgb`).
#[derive(Clone)]
pub struct Texture {
    pub w: usize,
    pub h: usize,
    pub px: Vec<[u8; 4]>,
}

pub(crate) fn srgb_to_lin(c: f32) -> f32 {
    if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
}
/// sRGB byte -> linear lookup table.
fn srgb_lut() -> &'static [f32; 256] {
    static LUT: std::sync::OnceLock<[f32; 256]> = std::sync::OnceLock::new();
    LUT.get_or_init(|| std::array::from_fn(|i| srgb_to_lin(i as f32 / 255.0)))
}

/// Decoded textures by a hash of the encoded bytes (shared by all renders of the process, so a
/// script with several render ops decodes each image once). Holds at most 16 images.
pub(crate) fn decode_cached(bytes: &[u8]) -> Option<std::sync::Arc<Texture>> {
    use std::hash::{Hash, Hasher};
    static CACHE: std::sync::OnceLock<std::sync::Mutex<HashMap<(u64, usize), std::sync::Arc<Texture>>>> = std::sync::OnceLock::new();
    let mut hs = std::collections::hash_map::DefaultHasher::new();
    bytes.hash(&mut hs);
    let key = (hs.finish(), bytes.len());
    let c = CACHE.get_or_init(Default::default);
    if let Some(t) = c.lock().ok()?.get(&key) {
        return Some(t.clone());
    }
    let t = std::sync::Arc::new(Texture::decode(bytes).ok()?);
    if let Ok(mut m) = c.lock() {
        if m.len() >= 16 {
            m.clear();
        }
        m.insert(key, t.clone());
    }
    Some(t)
}

pub(crate) fn lin_to_srgb(c: f32) -> f32 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.0031308 { c * 12.92 } else { 1.055 * c.powf(1.0 / 2.4) - 0.055 }
}

impl Texture {
    pub fn decode(bytes: &[u8]) -> Result<Texture> {
        let img = image::load_from_memory(bytes)
            .map_err(|e| Error::msg(format!("cannot decode image: {e}")))?
            .to_rgba8();
        let (w, h) = (img.width() as usize, img.height() as usize);
        let px = img.pixels().map(|p| p.0).collect();
        Ok(Texture { w, h, px })
    }
    pub fn sample(&self, uv: [f32; 2], srgb: bool) -> Vec4 {
        let u = uv[0] - uv[0].floor();
        let v = uv[1] - uv[1].floor();
        let x = u * self.w as f32 - 0.5;
        let y = v * self.h as f32 - 0.5;
        let (xi, yi) = (x.floor(), y.floor());
        let (fx, fy) = (x - xi, y - yi);
        let lut = srgb_lut();
        let get = |xx: i64, yy: i64| -> Vec4 {
            let xx = xx.rem_euclid(self.w as i64) as usize;
            let yy = yy.rem_euclid(self.h as i64) as usize;
            let p = self.px[yy * self.w + xx];
            if srgb {
                Vec4::new(lut[p[0] as usize], lut[p[1] as usize], lut[p[2] as usize], p[3] as f32 / 255.0)
            } else {
                Vec4::new(p[0] as f32 / 255.0, p[1] as f32 / 255.0, p[2] as f32 / 255.0, p[3] as f32 / 255.0)
            }
        };
        let (xi, yi) = (xi as i64, yi as i64);
        let a = get(xi, yi).lerp(get(xi + 1, yi), fx);
        let b = get(xi, yi + 1).lerp(get(xi + 1, yi + 1), fx);
        a.lerp(b, fy)
    }
}

/// Decoded textures by image index (reuse it across renders of the same scene).
#[derive(Default)]
pub struct TexCache {
    pub map: HashMap<usize, usize>,
    pub list: Vec<std::sync::Arc<Texture>>,
}
