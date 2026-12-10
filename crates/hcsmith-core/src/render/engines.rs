//! Render engine table (M6 step 0). A render lane registers its engine under the Blender engine name
//! (`BLENDER_WORKBENCH`, `BLENDER_EEVEE`, `BLENDER_EEVEE_NEXT`, `CYCLES`) with [`register_engine`], in its own files.
//! `bpy.ops.render.render` (hcsmith-py) reads `scene.render.engine` and calls [`render_with`].
//!
//! An engine gets the scene, the camera and the render settings, and returns a linear-light RGBA float image
//! (before the view transform). The colour management step (view transform, look, exposure, gamma) and the file
//! write are common code, so that each engine does not repeat them.

use super::camera::Camera;
use crate::scene::Scene;
use crate::{Error, Result};
use std::collections::BTreeMap;
use std::sync::{OnceLock, RwLock};

/// `scene.render` values that an engine reads (the Blender names; values only).
#[derive(Clone, Debug)]
pub struct RenderSettings {
    pub engine: String,
    pub resolution_x: usize,
    pub resolution_y: usize,
    pub resolution_percentage: u32,
    pub pixel_aspect_x: f64,
    pub pixel_aspect_y: f64,
    pub film_transparent: bool,
    /// Engine settings that are not common (`scene.display.shading`, `scene.cycles`, `scene.eevee`, world and
    /// light data), as JSON. Each engine reads its own keys.
    pub extra: serde_json::Value,
}

impl Default for RenderSettings {
    /// The Blender 5.2 defaults of a new scene (`--factory-startup`).
    fn default() -> Self {
        RenderSettings {
            engine: "BLENDER_EEVEE".into(),
            resolution_x: 1920,
            resolution_y: 1080,
            resolution_percentage: 100,
            pixel_aspect_x: 1.0,
            pixel_aspect_y: 1.0,
            film_transparent: false,
            extra: serde_json::Value::Null,
        }
    }
}

impl RenderSettings {
    /// The frame size in pixels (`resolution * percentage / 100`, as `BKE_render_resolution`).
    pub fn size(&self) -> (usize, usize) {
        let p = self.resolution_percentage as usize;
        ((self.resolution_x * p / 100).max(1), (self.resolution_y * p / 100).max(1))
    }
}

/// Linear RGBA float image, rows from the top.
#[derive(Clone, Debug)]
pub struct ImageF32 {
    pub w: usize,
    pub h: usize,
    pub px: Vec<[f32; 4]>,
}

/// A render engine: scene, camera, settings -> linear RGBA image of `settings.size()`.
pub type EngineFn = fn(&Scene, &Camera, &RenderSettings) -> Result<ImageF32>;

fn table() -> &'static RwLock<BTreeMap<String, EngineFn>> {
    static T: OnceLock<RwLock<BTreeMap<String, EngineFn>>> = OnceLock::new();
    T.get_or_init(Default::default)
}

/// Register (or replace) the engine `name`.
pub fn register_engine(name: &str, f: EngineFn) {
    table().write().unwrap().insert(name.to_string(), f);
}

/// The registered engine names, sorted.
pub fn engine_names() -> Vec<String> {
    table().read().unwrap().keys().cloned().collect()
}

/// The engine `name`, if registered.
pub fn engine(name: &str) -> Option<EngineFn> {
    table().read().unwrap().get(name).copied()
}

/// Render with the engine of `settings.engine`. The error names the registered engines.
pub fn render_with(scene: &Scene, camera: &Camera, settings: &RenderSettings) -> Result<ImageF32> {
    let f = engine(&settings.engine).ok_or_else(|| {
        let names = engine_names();
        Error::msg(format!(
            "render engine '{}' is not available in hcsmith. Available: {}",
            settings.engine,
            if names.is_empty() { "none".to_string() } else { names.join(", ") }
        ))
    })?;
    let img = f(scene, camera, settings)?;
    let (w, h) = settings.size();
    if img.w != w || img.h != h || img.px.len() != w * h {
        return Err(Error::msg(format!("render engine '{}' returned {}x{} for a {w}x{h} frame", settings.engine, img.w, img.h)));
    }
    Ok(img)
}

// ------------------------------------------------------------------------------------------------
// Colour management and the 8-bit write (common to all engines)
// ------------------------------------------------------------------------------------------------

/// A display processor of `scene.view_settings`: scene linear RGB (straight alpha) -> display RGB (not clamped).
pub type DisplayProcessor = Box<dyn Fn([f32; 3]) -> [f32; 3] + Send + Sync>;

/// Makes the display processor of the view settings (JSON with the Blender names: view_transform, look, exposure,
/// gamma; a missing key has the Blender default) and an optional LUT folder (`ocio_dir`). hcsmith-render registers
/// the Blender 5.2 OCIO port (AgX, Filmic, Standard, looks).
pub type DisplayFactory = fn(&serde_json::Value, Option<&str>) -> std::result::Result<DisplayProcessor, String>;

fn display_slot() -> &'static RwLock<Option<DisplayFactory>> {
    static D: OnceLock<RwLock<Option<DisplayFactory>>> = OnceLock::new();
    D.get_or_init(Default::default)
}

/// Register (or replace) the display processor factory.
pub fn register_display(f: DisplayFactory) {
    *display_slot().write().unwrap() = Some(f);
}

/// True when the view settings are view transform "Standard", look "None", exposure 0 and gamma 1.
pub fn is_plain_standard(view: &serde_json::Value) -> bool {
    let s = |k: &str, d: &str| view.get(k).and_then(|x| x.as_str()).unwrap_or(d).to_string();
    let f = |k: &str, d: f64| view.get(k).and_then(|x| x.as_f64()).unwrap_or(d);
    s("view_transform", "AgX") == "Standard" && s("look", "None") == "None" && f("exposure", 0.0) == 0.0 && f("gamma", 1.0) == 1.0
}

/// The display processor of `view`. Without a registered factory, only the plain Standard view works (sRGB encode).
pub fn display_processor(view: &serde_json::Value, ocio_dir: Option<&str>) -> Result<DisplayProcessor> {
    if let Some(f) = *display_slot().read().unwrap() {
        return f(view, ocio_dir).map_err(Error::msg);
    }
    if is_plain_standard(view) {
        return Ok(Box::new(|c: [f32; 3]| c.map(super::texture::lin_to_srgb)));
    }
    Err(Error::msg("this view transform needs the colour management of hcsmith-render, which is not registered in this build (only view_transform 'Standard' with look 'None', exposure 0, gamma 1 works)"))
}

/// `unit_float_to_uchar_clamp` (`BLI_math_base.h`, float arithmetic).
#[inline]
pub fn unit_float_to_uchar_clamp(v: f32) -> u8 {
    if v <= 0.0 || v.is_nan() {
        0
    } else if v > 1.0f32 - 0.5f32 / 255.0f32 {
        255
    } else {
        (255.0f32 * v + 0.5f32) as u8
    }
}

/// `hash_iqint3_f` (`math_color_inline.cc`): the 2D hash of "Hash Functions for GPU Rendering" (JCGT 2020).
#[inline]
fn hash_iqint3_f(x: u32, y: u32) -> f32 {
    let qx = 1103515245u32.wrapping_mul((x >> 1) ^ y);
    let qy = 1103515245u32.wrapping_mul((y >> 1) ^ x);
    let n = 1103515245u32.wrapping_mul(qx ^ (qy >> 3));
    n as f32 * (1.0f32 / 0xffff_ffffu32 as f32)
}

/// `dither_random_value` (`math_color_inline.cc`): triangle-shaped noise in -1..1 for the pixel (x, y), y from
/// the bottom row (the Blender image row).
#[inline]
pub fn dither_random_value(x: i32, y: i32) -> f32 {
    let v = hash_iqint3_f(x as u32, y as u32) * 2.0 - 1.0;
    let s = if v < 0.0 { -1.0 } else { 1.0 };
    s * (1.0 - (1.0 - v.abs()).sqrt())
}

/// A linear premultiplied RGBA render -> 8-bit straight RGBA, as Blender writes a render result
/// (`colormanage_display_buffer_process`: the processor with predivide, then `IMB_buffer_byte_from_float` with
/// predivide and `dither` = `scene.render.dither_intensity`: `float_to_byte_dither_v4`; the alpha gets no dither).
/// `img` rows are from the top; the dither noise uses the Blender row (from the bottom).
pub fn display_rgba8(img: &ImageF32, p: &DisplayProcessor, dither: f32) -> Vec<[u8; 4]> {
    let w = img.w.max(1);
    let mut out = vec![[0u8; 4]; img.px.len()];
    // Row bands on at most 4 threads (a shared machine). Each pixel is independent, so the bytes do not change.
    let rows = img.px.len() / w;
    let n = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1).clamp(1, 4).min(rows.max(1));
    let band = rows.div_ceil(n).max(1) * w;
    std::thread::scope(|s| {
        for (k, (src, dst)) in img.px.chunks(band).zip(out.chunks_mut(band)).enumerate() {
            s.spawn(move || display_band(src, dst, k * band, w, img.h, p, dither));
        }
    });
    out
}

/// `display_rgba8` for the pixels `src` that start at the pixel index `first`.
fn display_band(src: &[[f32; 4]], dst: &mut [[u8; 4]], first: usize, w: usize, h: usize, p: &DisplayProcessor, dither: f32) {
    // A one-entry cache: a render has large areas of one value (the transparent background).
    let mut last: Option<([f32; 3], [f32; 3])> = None;
    let mut proc = |c: [f32; 3]| -> [f32; 3] {
        match last {
            Some((k, v)) if k.map(f32::to_bits) == c.map(f32::to_bits) => v,
            _ => {
                let v = p(c);
                last = Some((c, v));
                v
            }
        }
    };
    for (j, (px, o)) in src.iter().zip(dst.iter_mut()).enumerate() {
        let i = first + j;
        let (x, row) = (i % w, i / w);
        let a = px[3];
        // The processor with predivide (OCIO apply_predivide): divide by alpha, convert, multiply.
        let c = if a == 0.0 || a == 1.0 {
            proc([px[0], px[1], px[2]])
        } else {
            let inv = 1.0f32 / a;
            proc([px[0] * inv, px[1] * inv, px[2] * inv]).map(|v| v * a)
        };
        // premul_to_straight_v4_v4 / premul_float_to_straight_uchar.
        let s = if a == 0.0 || a == 1.0 { c } else { let inv = 1.0f32 / a; c.map(|v| v * inv) };
        let d = if dither != 0.0 { dither_random_value(x as i32, (h - 1 - row) as i32) * 0.0033f32 * dither } else { 0.0 };
        *o = [unit_float_to_uchar_clamp(d + s[0]), unit_float_to_uchar_clamp(d + s[1]), unit_float_to_uchar_clamp(d + s[2]), unit_float_to_uchar_clamp(a)];
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn flat(_: &Scene, _: &Camera, s: &RenderSettings) -> Result<ImageF32> {
        let (w, h) = s.size();
        Ok(ImageF32 { w, h, px: vec![[0.5, 0.5, 0.5, 1.0]; w * h] })
    }

    #[test]
    fn table_registers_and_reports_missing_engines() {
        register_engine("TEST_FLAT", flat);
        assert!(engine_names().contains(&"TEST_FLAT".to_string()));
        let s = RenderSettings { engine: "TEST_FLAT".into(), resolution_x: 40, resolution_y: 30, resolution_percentage: 50, ..Default::default() };
        let img = render_with(&Scene::default(), &Camera::default(), &s).unwrap();
        assert_eq!((img.w, img.h), (20, 15));
        let e = render_with(&Scene::default(), &Camera::default(), &RenderSettings { engine: "NOPE".into(), ..s }).unwrap_err();
        assert!(e.to_string().contains("TEST_FLAT"), "{e}");
    }

    #[test]
    fn dither_noise_is_the_blender_hash_and_bytes_are_straight() {
        // hash_iqint3_f(0, 0) = 0 -> v = -1 -> -(1 - sqrt(0)) = -1.
        assert_eq!(dither_random_value(0, 0), -1.0);
        for (x, y) in [(3, 7), (100, 2), (719, 719)] {
            let v = dither_random_value(x, y);
            assert!((-1.0..=1.0).contains(&v));
        }
        let p: DisplayProcessor = Box::new(|c| c);
        let img = ImageF32 { w: 2, h: 1, px: vec![[0.25, 0.5, 0.0, 0.5], [0.2, 0.2, 0.2, 1.0]] };
        assert_eq!(display_rgba8(&img, &p, 0.0), vec![[128, 255, 0, 128], [51, 51, 51, 255]]);
        assert!(is_plain_standard(&serde_json::json!({"view_transform": "Standard"})));
        assert!(!is_plain_standard(&serde_json::json!({})));
    }
}
