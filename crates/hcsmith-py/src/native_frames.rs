//! Native side of lane M6-C (`_render_anim.py`): one frame with the evaluated meshes of the objects
//! (`Object.to_mesh` after `scene.frame_set`), the Blender movie file name and the movie step (the `ffmpeg`
//! program on PATH). The frame rules are in `hcsmith_core::render::frames`.

use crate::native_mesh::MeshData;
use crate::native_render::camera_from_json;
use crate::native_scene::SceneData;
use glam::{DMat4, DVec3};
use hcsmith_core::render::engines::{self, RenderSettings};
use hcsmith_core::render::frames;
use hcsmith_core::topomesh::{self, ExportOptions};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use serde_json::Value;
use std::path::Path;

fn bad(e: impl std::fmt::Display) -> PyErr {
    PyValueError::new_err(e.to_string())
}

fn rt(e: impl std::fmt::Display) -> PyErr {
    PyRuntimeError::new_err(e.to_string())
}

fn num(v: &Value, k: &str, d: f64) -> f64 {
    v.get(k).and_then(|x| x.as_f64()).unwrap_or(d)
}

fn settings_from_json(s: &Value) -> RenderSettings {
    let d = RenderSettings::default();
    RenderSettings {
        engine: s.get("engine").and_then(|v| v.as_str()).unwrap_or(d.engine.as_str()).to_string(),
        resolution_x: num(s, "resolution_x", d.resolution_x as f64) as usize,
        resolution_y: num(s, "resolution_y", d.resolution_y as f64) as usize,
        resolution_percentage: num(s, "resolution_percentage", 100.0) as u32,
        pixel_aspect_x: num(s, "pixel_aspect_x", 1.0),
        pixel_aspect_y: num(s, "pixel_aspect_y", 1.0),
        film_transparent: s.get("film_transparent").and_then(|v| v.as_bool()).unwrap_or(false),
        extra: s.get("extra").cloned().unwrap_or(Value::Null),
    }
}

/// Render one frame like `render_frame` (native_render.rs), but the mesh of each object in `evaluated` is
/// replaced by its evaluated mesh: (object uid, evaluated mesh (object space, Z-up), object `matrix_world`
/// (16 floats, column major, Z-up)). The scene does not change. Returns (width, height, linear RGBA floats,
/// rows from the top).
#[pyfunction]
fn render_frame_eval(
    mut scene: PyRefMut<'_, SceneData>,
    camera: &str,
    world: Vec<f64>,
    settings: &str,
    evaluated: Vec<(u64, PyRef<'_, MeshData>, Vec<f64>)>,
) -> PyResult<(usize, usize, Vec<f32>)> {
    frames::ensure_engines();
    let c: Value = serde_json::from_str(camera).map_err(bad)?;
    let s: Value = serde_json::from_str(settings).map_err(bad)?;
    let cam = camera_from_json(&c, &world)?;
    let st = settings_from_json(&s);
    scene.flush_meshes()?;
    let mut sc = scene.core_scene().clone();
    let opt = ExportOptions { normals: true, texcoords: true, colors: true, morph: false, morph_normal: false, all_colors: false };
    for (uid, me, mw) in &evaluated {
        if mw.len() != 16 {
            return Err(bad("matrix_world needs 16 floats"));
        }
        let node = scene.node_of(*uid)?;
        // Object space -> world (Z-up) -> node local space (Z-up) of the glTF node.
        let to_local = frames::world_zup(&sc, node).inverse() * DMat4::from_cols_slice(mw);
        let mut m = me.slot.borrow().mesh.clone();
        for p in m.positions.iter_mut() {
            *p = to_local.transform_point3(DVec3::new(p[0] as f64, p[1] as f64, p[2] as f64)).as_vec3().to_array();
        }
        m.shape_keys.clear();
        m.custom_normals = None;
        m.vertex_normals = None;
        m.skin.clear();
        let mi = sc.make_mesh_unique(node).map_err(rt)?;
        if let Some(o) = sc.doc_mut()["nodes"][node].as_object_mut() {
            o.remove("skin");
        }
        sc.write_mesh(mi, &topomesh::to_gltf(&m, &opt)).map_err(rt)?;
    }
    let img = engines::render_with(&sc, &cam, &st).map_err(rt)?;
    Ok((img.w, img.h, img.px.iter().flat_map(|p| p.iter().copied()).collect()))
}

/// Write one frame (linear RGBA floats, rows from the top, as `render_frame_eval` gives) as an 8-bit PNG as Blender
/// writes a render result (`frames::save_png8`): the view transform of `view_settings` (JSON, the Blender names),
/// straight alpha, the dither noise `dither` (`render.dither_intensity`). `rgba` False: RGB, the frame over black
/// (`color_mode` RGB). `ocio_dir`: the LUT folder override. The parent folders are made.
#[pyfunction]
#[pyo3(signature = (path, w, h, px, rgba, view_settings="{}", dither=0.0, ocio_dir=None))]
#[allow(clippy::too_many_arguments)]
fn save_png8(path: &str, w: usize, h: usize, px: Vec<f32>, rgba: bool, view_settings: &str, dither: f32, ocio_dir: Option<String>) -> PyResult<()> {
    if px.len() != w * h * 4 {
        return Err(bad("save_png8: the pixel count does not match the size"));
    }
    let view: serde_json::Value = serde_json::from_str(view_settings).map_err(bad)?;
    let img = engines::ImageF32 { w, h, px: px.chunks_exact(4).map(|c| [c[0], c[1], c[2], c[3]]).collect() };
    let colour = frames::FrameColour { view, ocio_dir, dither };
    frames::save_png8(Path::new(path), &img, rgba, &colour).map_err(rt)
}

/// The movie file of an animation render (`ffmpeg_filepath_get`): see `frames::movie_path`.
#[pyfunction]
fn movie_path(filepath: &str, start: i64, end: i64, ext: &str, use_ext: bool) -> String {
    frames::movie_path(filepath, start, end, ext, use_ext)
}

/// The file extension of a movie container (`ffmpeg.format`), or an error that names the supported ones.
#[pyfunction]
fn movie_extension(format: &str) -> PyResult<String> {
    let m = frames::MovieSettings { format: format.to_string(), ..Default::default() };
    m.extension().map(|s| s.to_string()).map_err(bad)
}

/// True when the `ffmpeg` program is on PATH.
#[pyfunction]
fn ffmpeg_available() -> bool {
    frames::ffmpeg_program().is_some()
}

/// Encode PNG frames (in order) into a movie with the `ffmpeg` program. `settings`: format, codec, crf, preset
/// (the `scene.render.ffmpeg` names) and fps. Returns the movie path.
#[pyfunction]
fn encode_movie(pngs: Vec<String>, path: &str, format: &str, codec: &str, crf: &str, preset: &str, fps: f64) -> PyResult<String> {
    let m = frames::MovieSettings { format: format.into(), codec: codec.into(), crf: crf.into(), preset: preset.into(), fps };
    m.extension().map_err(bad)?;
    frames::encode_pngs(&pngs, Path::new(path), &m).map(|p| p.to_string_lossy().to_string()).map_err(rt)
}

pub fn register(_py: Python<'_>, m: &Bound<'_, PyModule>) -> PyResult<()> {
    frames::ensure_engines();
    m.add_function(wrap_pyfunction!(render_frame_eval, m)?)?;
    m.add_function(wrap_pyfunction!(save_png8, m)?)?;
    m.add_function(wrap_pyfunction!(movie_path, m)?)?;
    m.add_function(wrap_pyfunction!(movie_extension, m)?)?;
    m.add_function(wrap_pyfunction!(ffmpeg_available, m)?)?;
    m.add_function(wrap_pyfunction!(encode_movie, m)?)?;
    Ok(())
}
