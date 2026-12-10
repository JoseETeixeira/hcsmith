//! Native side of the render API (M6 step 0, lead file). The Python side is `_render.py`.
//!
//! - glTF cameras (`cameras[]`, `node.camera`) and `KHR_lights_punctual` lights on nodes, as JSON.
//! - Values of the glTF scene `extras` (render settings, view settings, the scene camera, the world).
//! - The render engine table of hcsmith-core (`render::engines`) and one call that renders a frame.

use crate::native_scene::SceneData;
use hcsmith_core::render::camera::{Camera, CameraType, SensorFit};
use hcsmith_core::render::engines::{self, RenderSettings};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use serde_json::{Value, json};

const KHR_LIGHTS: &str = "KHR_lights_punctual";

fn bad(e: impl std::fmt::Display) -> PyErr {
    PyValueError::new_err(e.to_string())
}

fn scene_index(doc: &Value) -> usize {
    doc.get("scene").and_then(|v| v.as_u64()).unwrap_or(0) as usize
}

/// The camera (`kind` "camera") or light (`kind` "light") JSON of an object, or None.
#[pyfunction]
fn node_component(scene: PyRef<'_, SceneData>, uid: u64, kind: &str) -> PyResult<Option<String>> {
    let i = scene.node_of(uid)?;
    let doc = scene.core_scene().doc();
    let n = &doc["nodes"][i];
    let v = match kind {
        "camera" => n.get("camera").and_then(|c| c.as_u64()).and_then(|c| doc.get("cameras")?.get(c as usize)),
        "light" => n
            .pointer(&format!("/extensions/{KHR_LIGHTS}/light"))
            .and_then(|c| c.as_u64())
            .and_then(|c| doc.pointer(&format!("/extensions/{KHR_LIGHTS}/lights/{c}"))),
        _ => return Err(bad(format!("bad component kind '{kind}' (camera, light)"))),
    };
    Ok(v.map(|v| v.to_string()))
}

/// Set the camera or light JSON of an object (a new glTF camera or light when the object has none).
#[pyfunction]
fn set_node_component(mut scene: PyRefMut<'_, SceneData>, uid: u64, kind: &str, js: &str) -> PyResult<()> {
    let i = scene.node_of(uid)?;
    let v: Value = serde_json::from_str(js).map_err(bad)?;
    // A node that becomes a camera or light keeps its Blender transform (the axis correction starts).
    let (l, q, sc) = scene.node_trs_blender(i);
    let was = { let n = &scene.core_scene().doc()["nodes"][i]; n.get("camera").is_some() || n.pointer(&format!("/extensions/{KHR_LIGHTS}")).is_some() };
    let doc = scene.core_scene_mut().doc_mut();
    let root = doc.as_object_mut().ok_or_else(|| bad("glTF root is not an object"))?;
    match kind {
        "camera" => {
            let cur = root["nodes"][i].get("camera").and_then(|c| c.as_u64()).map(|c| c as usize);
            let cams = root.entry("cameras").or_insert_with(|| json!([])).as_array_mut().ok_or_else(|| bad("cameras is not an array"))?;
            let ci = match cur {
                Some(c) if c < cams.len() => {
                    cams[c] = v;
                    c
                }
                _ => {
                    cams.push(v);
                    cams.len() - 1
                }
            };
            root["nodes"][i]["camera"] = json!(ci);
        }
        "light" => {
            let cur = root["nodes"][i].pointer(&format!("/extensions/{KHR_LIGHTS}/light")).and_then(|c| c.as_u64()).map(|c| c as usize);
            let ext = root.entry("extensions").or_insert_with(|| json!({})).as_object_mut().ok_or_else(|| bad("extensions is not an object"))?;
            let lights = ext.entry(KHR_LIGHTS).or_insert_with(|| json!({"lights": []})).as_object_mut().ok_or_else(|| bad("bad KHR_lights_punctual"))?;
            let list = lights.entry("lights").or_insert_with(|| json!([])).as_array_mut().ok_or_else(|| bad("bad KHR_lights_punctual lights"))?;
            let li = match cur {
                Some(c) if c < list.len() => {
                    list[c] = v;
                    c
                }
                _ => {
                    list.push(v);
                    list.len() - 1
                }
            };
            let used = root.entry("extensionsUsed").or_insert_with(|| json!([])).as_array_mut().ok_or_else(|| bad("extensionsUsed is not an array"))?;
            if !used.iter().any(|e| e == KHR_LIGHTS) {
                used.push(json!(KHR_LIGHTS));
            }
            let node = root["nodes"][i].as_object_mut().ok_or_else(|| bad("node is not an object"))?;
            node.entry("extensions").or_insert_with(|| json!({}))[KHR_LIGHTS] = json!({"light": li});
        }
        _ => return Err(bad(format!("bad component kind '{kind}' (camera, light)"))),
    }
    if !was {
        scene.set_node_trs_blender(i, l, q, sc);
    }
    Ok(())
}

/// A value of the extras of the current glTF scene, as JSON (None when missing).
#[pyfunction]
fn scene_extras_get(scene: PyRef<'_, SceneData>, key: &str) -> PyResult<Option<String>> {
    let doc = scene.core_scene().doc();
    let si = scene_index(doc);
    Ok(doc.get("scenes").and_then(|s| s.get(si)).and_then(|s| s.get("extras")).and_then(|e| e.get(key)).map(|v| v.to_string()))
}

/// Set (JSON `null`: remove) a value of the extras of the current glTF scene.
#[pyfunction]
fn scene_extras_set(mut scene: PyRefMut<'_, SceneData>, key: &str, js: &str) -> PyResult<()> {
    let v: Value = serde_json::from_str(js).map_err(bad)?;
    let si = scene_index(scene.core_scene().doc());
    let scenes = scene.core_scene_mut().array_mut("scenes");
    while scenes.len() <= si {
        scenes.push(json!({"nodes": []}));
    }
    let sc = scenes[si].as_object_mut().ok_or_else(|| bad("scene is not an object"))?;
    let ex = sc.entry("extras").or_insert_with(|| json!({}));
    if !ex.is_object() {
        *ex = json!({});
    }
    let m = ex.as_object_mut().unwrap();
    if v.is_null() {
        m.remove(key);
    } else {
        m.insert(key.into(), v);
    }
    if m.is_empty() {
        sc.remove("extras");
    }
    Ok(())
}

/// The registered render engine names.
#[pyfunction]
fn render_engines() -> Vec<String> {
    engines::engine_names()
}

fn num(v: &Value, k: &str, d: f64) -> f64 {
    v.get(k).and_then(|x| x.as_f64()).unwrap_or(d)
}

/// A `render::Camera` from the Blender camera values (`_render.py` CameraData fields) and the object world
/// matrix (16 floats, column major, Z-up).
pub(crate) fn camera_from_json(c: &Value, world: &[f64]) -> PyResult<Camera> {
    if world.len() != 16 {
        return Err(bad("camera matrix_world needs 16 floats"));
    }
    let d = Camera::default();
    Ok(Camera {
        kind: match c.get("type").and_then(|t| t.as_str()).unwrap_or("PERSP") {
            "PERSP" => CameraType::Persp,
            "ORTHO" => CameraType::Ortho,
            t => return Err(bad(format!("camera type '{t}' is not supported (PERSP, ORTHO)"))),
        },
        world: glam::DMat4::from_cols_slice(world),
        lens_mm: num(c, "lens", d.lens_mm),
        sensor_width_mm: num(c, "sensor_width", d.sensor_width_mm),
        sensor_height_mm: num(c, "sensor_height", d.sensor_height_mm),
        sensor_fit: match c.get("sensor_fit").and_then(|t| t.as_str()).unwrap_or("AUTO") {
            "AUTO" => SensorFit::Auto,
            "HORIZONTAL" => SensorFit::Horizontal,
            "VERTICAL" => SensorFit::Vertical,
            t => return Err(bad(format!("bad sensor_fit '{t}'"))),
        },
        ortho_scale_m: num(c, "ortho_scale", d.ortho_scale_m),
        shift_x: num(c, "shift_x", 0.0),
        shift_y: num(c, "shift_y", 0.0),
        clip_start: num(c, "clip_start", d.clip_start),
        clip_end: num(c, "clip_end", d.clip_end),
    })
}

/// Render one frame with the engine of `settings["engine"]`. `camera`: the Blender camera values; `world`: the
/// camera object world matrix; `settings`: `scene.render` values plus `extra` (engine settings). Returns
/// (width, height, linear RGBA floats, rows from the top).
#[pyfunction]
fn render_frame(mut scene: PyRefMut<'_, SceneData>, camera: &str, world: Vec<f64>, settings: &str) -> PyResult<(usize, usize, Vec<f32>)> {
    let c: Value = serde_json::from_str(camera).map_err(bad)?;
    let s: Value = serde_json::from_str(settings).map_err(bad)?;
    let cam = camera_from_json(&c, &world)?;
    let d = RenderSettings::default();
    let st = RenderSettings {
        engine: s.get("engine").and_then(|v| v.as_str()).unwrap_or(d.engine.as_str()).to_string(),
        resolution_x: num(&s, "resolution_x", d.resolution_x as f64) as usize,
        resolution_y: num(&s, "resolution_y", d.resolution_y as f64) as usize,
        resolution_percentage: num(&s, "resolution_percentage", 100.0) as u32,
        pixel_aspect_x: num(&s, "pixel_aspect_x", 1.0),
        pixel_aspect_y: num(&s, "pixel_aspect_y", 1.0),
        film_transparent: s.get("film_transparent").and_then(|v| v.as_bool()).unwrap_or(false),
        extra: s.get("extra").cloned().unwrap_or(Value::Null),
    };
    scene.flush_meshes()?;
    let img = engines::render_with(scene.core_scene(), &cam, &st).map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    Ok((img.w, img.h, img.px.iter().flat_map(|p| p.iter().copied()).collect()))
}

pub fn register(_py: Python<'_>, m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(node_component, m)?)?;
    m.add_function(wrap_pyfunction!(set_node_component, m)?)?;
    m.add_function(wrap_pyfunction!(scene_extras_get, m)?)?;
    m.add_function(wrap_pyfunction!(scene_extras_set, m)?)?;
    m.add_function(wrap_pyfunction!(render_engines, m)?)?;
    m.add_function(wrap_pyfunction!(render_frame, m)?)?;
    Ok(())
}
