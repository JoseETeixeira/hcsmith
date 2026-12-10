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
}
