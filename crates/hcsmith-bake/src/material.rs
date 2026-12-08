//! glTF PBR material lookup at a surface point (base colour, emission, roughness, metallic, raw slot).
//!
//! Texture lookup follows Cycles "Linear" image interpolation: bilinear on the stored bytes, texel
//! centres at +0.5, then sRGB to linear after the interpolation for colour textures. Wrap modes come
//! from the glTF sampler (REPEAT, CLAMP_TO_EDGE, MIRRORED_REPEAT); magFilter NEAREST gives "Closest".
//! KHR_texture_transform is applied.

use glam::{Vec2, Vec4};
use hcsmith_core::{Error, Result, Scene};
use serde_json::Value;
use std::collections::HashMap;

pub fn srgb_to_linear(c: f32) -> f32 {
    if c < 0.04045 { if c < 0.0 { 0.0 } else { c * (1.0 / 12.92) } } else { ((c + 0.055) * (1.0 / 1.055)).powf(2.4) }
}

pub fn linear_to_srgb(c: f32) -> f32 {
    if c < 0.0031308 { if c < 0.0 { 0.0 } else { c * 12.92 } } else { 1.055 * c.powf(1.0 / 2.4) - 0.055 }
}

#[derive(Clone)]
pub struct Tex {
    pub w: usize,
    pub h: usize,
    pub px: Vec<[u8; 4]>,
}

#[derive(Clone, Copy, Debug)]
enum Wrap {
    Repeat,
    Clamp,
    Mirror,
}

#[derive(Clone, Debug)]
pub struct TexRef {
    pub image: usize,
    pub uv_set: usize,
    wrap_s: Wrap,
    wrap_t: Wrap,
    nearest: bool,
    /// KHR_texture_transform as a 2x3 matrix (column major: m[0], m[1] columns, m[2] offset).
    xf: Option<[Vec2; 3]>,
}

#[derive(Clone, Debug, Default)]
pub struct Mat {
    pub base_factor: Vec4,
    pub base_tex: Option<TexRef>,
    pub emissive_factor: [f32; 3],
    pub emissive_strength: f32,
    pub emissive_tex: Option<TexRef>,
    pub metallic: f32,
    pub roughness: f32,
    pub mr_tex: Option<TexRef>,
    pub slots: HashMap<String, TexRef>,
    /// normalTexture.scale (Blender Normal Map strength).
    pub normal_scale: f32,
}

pub struct Materials {
    pub mats: Vec<Mat>,
    pub images: HashMap<usize, Tex>,
}

fn wrap_of(v: Option<u64>) -> Wrap {
    match v {
        Some(33071) => Wrap::Clamp,
        Some(33648) => Wrap::Mirror,
        _ => Wrap::Repeat,
    }
}

fn tex_ref(scene: &Scene, t: &Value) -> Option<TexRef> {
    let ti = t.get("index")?.as_u64()? as usize;
    let mut uv_set = t.get("texCoord").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
    let tex = scene.textures().get(ti)?;
    let src = tex
        .get("source")
        .and_then(|v| v.as_u64())
        .or_else(|| tex.get("extensions").and_then(|e| e.as_object()).and_then(|e| e.values().find_map(|x| x.get("source").and_then(|v| v.as_u64()))))? as usize;
    let samp = tex.get("sampler").and_then(|v| v.as_u64()).and_then(|s| scene.doc().get("samplers")?.as_array()?.get(s as usize).cloned());
    let (ws, wt, nearest) = match &samp {
        Some(s) => (wrap_of(s.get("wrapS").and_then(|v| v.as_u64())), wrap_of(s.get("wrapT").and_then(|v| v.as_u64())), s.get("magFilter").and_then(|v| v.as_u64()) == Some(9728)),
        None => (Wrap::Repeat, Wrap::Repeat, false),
    };
    let mut xf = None;
    if let Some(x) = t.get("extensions").and_then(|e| e.get("KHR_texture_transform")) {
        let f = |k: &str, d: [f32; 2]| -> [f32; 2] {
            x.get(k).and_then(|v| v.as_array()).map(|a| [a[0].as_f64().unwrap_or(d[0] as f64) as f32, a.get(1).and_then(|v| v.as_f64()).unwrap_or(d[1] as f64) as f32]).unwrap_or(d)
        };
        let off = f("offset", [0.0, 0.0]);
        let sc = f("scale", [1.0, 1.0]);
        let r = x.get("rotation").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32;
        let (s, c) = r.sin_cos();
        // M = T * R * S, R = [[c, s], [-s, c]] (glTF spec, row major).
        xf = Some([Vec2::new(c * sc[0], -s * sc[0]), Vec2::new(s * sc[1], c * sc[1]), Vec2::new(off[0], off[1])]);
        if let Some(tc) = x.get("texCoord").and_then(|v| v.as_u64()) {
            uv_set = tc as usize;
        }
    }
    Some(TexRef { image: src, uv_set, wrap_s: ws, wrap_t: wt, nearest, xf })
}

fn vec_of(v: Option<&Value>, n: usize, d: f32) -> Vec<f32> {
    let mut out = vec![d; n];
    if let Some(a) = v.and_then(|v| v.as_array()) {
        for (i, x) in a.iter().take(n).enumerate() {
            out[i] = x.as_f64().unwrap_or(d as f64) as f32;
        }
    }
    out
}

pub const SLOTS: &[&str] = &["baseColorTexture", "metallicRoughnessTexture", "normalTexture", "occlusionTexture", "emissiveTexture", "debug_tangent", "debug_mapped", "debug_ng", "debug_t", "debug_n", "debug_c"];

impl Materials {
    /// Read all materials; decode only the images that `need` lists (None = all used images).
    pub fn load(scene: &Scene) -> Result<Materials> {
        let mut mats = Vec::new();
        for m in scene.materials() {
            let pbr = m.get("pbrMetallicRoughness");
            let bf = vec_of(pbr.and_then(|p| p.get("baseColorFactor")), 4, 1.0);
            let ef = vec_of(m.get("emissiveFactor"), 3, 0.0);
            let strength = m.get("extensions").and_then(|e| e.get("KHR_materials_emissive_strength")).and_then(|e| e.get("emissiveStrength")).and_then(|v| v.as_f64()).unwrap_or(1.0) as f32;
            let mut slots = HashMap::new();
            for s in SLOTS {
                let t = if *s == "baseColorTexture" || *s == "metallicRoughnessTexture" { pbr.and_then(|p| p.get(*s)) } else { m.get(*s) };
                if let Some(r) = t.and_then(|t| tex_ref(scene, t)) {
                    slots.insert(s.to_string(), r);
                }
            }
            mats.push(Mat {
                base_factor: Vec4::new(bf[0], bf[1], bf[2], bf[3]),
                base_tex: slots.get("baseColorTexture").cloned(),
                emissive_factor: [ef[0], ef[1], ef[2]],
                emissive_strength: strength,
                emissive_tex: slots.get("emissiveTexture").cloned(),
                metallic: pbr.and_then(|p| p.get("metallicFactor")).and_then(|v| v.as_f64()).unwrap_or(1.0) as f32,
                roughness: pbr.and_then(|p| p.get("roughnessFactor")).and_then(|v| v.as_f64()).unwrap_or(1.0) as f32,
                mr_tex: slots.get("metallicRoughnessTexture").cloned(),
                slots,
                normal_scale: m.get("normalTexture").and_then(|t| t.get("scale")).and_then(|v| v.as_f64()).unwrap_or(1.0) as f32,
            });
        }
        Ok(Materials { mats, images: HashMap::new() })
    }

    /// Decode the images that the given materials use in the given slots.
    pub fn decode_for(&mut self, scene: &Scene, mats: &[usize], slots: &[&str]) -> Result<()> {
        for &mi in mats {
            let Some(m) = self.mats.get(mi) else { continue };
            for s in slots {
                if let Some(r) = m.slots.get(*s) {
                    if self.images.contains_key(&r.image) {
                        continue;
                    }
                    let img = scene.data.images.get(r.image).ok_or_else(|| Error::msg(format!("image {} does not exist", r.image)))?;
                    let d = image::load_from_memory(&img.bytes).map_err(|e| Error::msg(format!("cannot decode image {} of material '{}': {e}", r.image, scene.material_name(mi))))?.to_rgba8();
                    let (w, h) = (d.width() as usize, d.height() as usize);
                    self.images.insert(r.image, Tex { w, h, px: d.pixels().map(|p| p.0).collect() });
                }
            }
        }
        Ok(())
    }

    /// Bilinear (or nearest) lookup in the stored byte values, 0..1, no colour conversion.
    pub fn sample(&self, r: &TexRef, uv: Vec2) -> Vec4 {
        let Some(t) = self.images.get(&r.image) else { return Vec4::ONE };
        let uv = match r.xf {
            Some(m) => m[0] * uv.x + m[1] * uv.y + m[2],
            None => uv,
        };
        // glTF image row 0 is the top row and glTF V = 0 is the top: y = v * h - 0.5.
        let x = uv.x * t.w as f32 - 0.5;
        let y = uv.y * t.h as f32 - 0.5;
        let get = |xi: i64, yi: i64| -> Vec4 {
            let xx = wrap(xi, t.w as i64, r.wrap_s);
            let yy = wrap(yi, t.h as i64, r.wrap_t);
            let p = t.px[yy * t.w + xx];
            Vec4::new(p[0] as f32, p[1] as f32, p[2] as f32, p[3] as f32) * (1.0 / 255.0)
        };
        if r.nearest {
            return get((uv.x * t.w as f32).floor() as i64, (uv.y * t.h as f32).floor() as i64);
        }
        let (xf, yf) = (x.floor(), y.floor());
        let (fx, fy) = (x - xf, y - yf);
        let (xi, yi) = (xf as i64, yf as i64);
        let a = get(xi, yi) * (1.0 - fx) + get(xi + 1, yi) * fx;
        let b = get(xi, yi + 1) * (1.0 - fx) + get(xi + 1, yi + 1) * fx;
        a * (1.0 - fy) + b * fy
    }
}

fn wrap(i: i64, n: i64, w: Wrap) -> usize {
    match w {
        Wrap::Repeat => i.rem_euclid(n) as usize,
        Wrap::Clamp => i.clamp(0, n - 1) as usize,
        Wrap::Mirror => {
            let p = i.rem_euclid(2 * n);
            (if p < n { p } else { 2 * n - 1 - p }) as usize
        }
    }
}

pub fn srgb4(c: Vec4) -> Vec4 {
    Vec4::new(srgb_to_linear(c.x), srgb_to_linear(c.y), srgb_to_linear(c.z), c.w)
}
