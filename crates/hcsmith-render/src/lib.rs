//! hcsmith-render (M6-B): the PBR raster engine of hcsmith (EEVEE-like, CPU only, never a window or a GPU
//! context), the scene lights with the Blender light units, and the Blender 5.2 colour management.
//!
//! - `agx`: view transforms (Standard, AgX, Filmic), looks, exposure, gamma (OCIO port).
//! - `lights`: scene lights (POINT, SUN, SPOT, AREA) as EEVEE evaluates them.
//! - `geom`, `texture`: triangles, materials and mip-mapped textures of the scene.
//! - `pbr`: the raster engine `BLENDER_EEVEE` (also registered as `BLENDER_EEVEE_NEXT`).
//! - `op`, `light_preset`: the op `render_pbr` (doc group `render_pbr`) and its light presets.

pub mod agx;
pub mod bsdf;
pub mod geom;
pub mod light_preset;
pub mod lights;
pub mod op;
pub mod pbr;
pub mod shadow;
pub mod texture;
pub mod world;

use hcsmith_core::render::engines::register_engine;

/// Register the render engines of this crate in the engine table of hcsmith-core, and the ops of the crate.
pub fn register(reg: &mut hcsmith_core::ops::Registry) {
    register_engines();
    op::register(reg);
}

/// Register the render engines (`bpy.ops.render.render` with `scene.render.engine`) and the display processor
/// of the view settings (AgX, Filmic, Standard, looks, exposure, gamma) for the common 8-bit write of hcsmith-core
/// (`engines::display_processor`: frames of `render_frames`, `Image.save_render`).
pub fn register_engines() {
    register_engine("BLENDER_EEVEE", pbr::render);
    register_engine("BLENDER_EEVEE_NEXT", pbr::render);
    hcsmith_core::render::engines::register_display(display_factory);
}

fn display_factory(view: &serde_json::Value, ocio_dir: Option<&str>) -> Result<hcsmith_core::render::engines::DisplayProcessor, String> {
    let vs = agx::ViewSettings::from_json(view)?;
    let d = agx::Display::with_ocio_dir(&vs, ocio_dir)?;
    Ok(Box::new(move |c| d.apply(c)))
}
