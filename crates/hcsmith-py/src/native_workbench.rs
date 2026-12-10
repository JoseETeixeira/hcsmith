//! Native side of lane M6-A (`_render_workbench.py`): the camera functions of the bpy API
//! (`Camera.view_frame`, `Object.calc_matrix_camera`, `bpy_extras.object_utils.world_to_camera_view`) with the
//! Blender 5.2 rules of `hcsmith_core::render::camera`.

use crate::native_render::camera_from_json;
use glam::DVec3;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

fn bad(e: impl std::fmt::Display) -> PyErr {
    PyValueError::new_err(e.to_string())
}

fn aspect(a: Option<(f64, f64)>) -> PyResult<Option<(f64, f64)>> {
    match a {
        Some((x, y)) if !(x > 0.0 && y > 0.0) => Err(bad("the frame size must be positive")),
        a => Ok(a),
    }
}

/// `Camera.view_frame(scene)`: 4 corners (x, y, z) in camera space; `aspect` = (resolution_x * pixel_aspect_x,
/// resolution_y * pixel_aspect_y), or None without a scene.
#[pyfunction]
fn camera_view_frame(camera: &str, aspect_xy: Option<(f64, f64)>) -> PyResult<Vec<f64>> {
    let c: serde_json::Value = serde_json::from_str(camera).map_err(bad)?;
    let cam = camera_from_json(&c, &glam::DMat4::IDENTITY.to_cols_array())?;
    Ok(cam.view_frame(aspect(aspect_xy)?).iter().flat_map(|v| v.to_array()).collect())
}

/// `world_to_camera_view` for each point of `points` (x, y, z flat): (x, y, depth) flat.
#[pyfunction]
fn camera_world_to_view(camera: &str, world: Vec<f64>, aspect_xy: (f64, f64), points: Vec<f64>) -> PyResult<Vec<f64>> {
    let c: serde_json::Value = serde_json::from_str(camera).map_err(bad)?;
    let cam = camera_from_json(&c, &world)?;
    let a = aspect(Some(aspect_xy))?;
    if points.len() % 3 != 0 {
        return Err(bad("points needs 3 values for each point"));
    }
    Ok(points.chunks(3).flat_map(|p| cam.world_to_camera_view(DVec3::new(p[0], p[1], p[2]), a).to_array()).collect())
}

/// `Object.calc_matrix_camera(x, y, scale_x, scale_y)`: the projection matrix, 16 floats column major.
#[pyfunction]
fn camera_winmat(camera: &str, x: usize, y: usize, scale_x: f64, scale_y: f64) -> PyResult<Vec<f64>> {
    let c: serde_json::Value = serde_json::from_str(camera).map_err(bad)?;
    let cam = camera_from_json(&c, &glam::DMat4::IDENTITY.to_cols_array())?;
    if x == 0 || y == 0 || !(scale_x > 0.0 && scale_y > 0.0) {
        return Err(bad("calc_matrix_camera: x, y, scale_x and scale_y must be positive"));
    }
    Ok(cam.winmat(x, y, scale_x, scale_y).to_cols_array().to_vec())
}

pub fn register(_py: Python<'_>, m: &Bound<'_, PyModule>) -> PyResult<()> {
    hcsmith_core::render::workbench::register();
    m.add_function(wrap_pyfunction!(camera_view_frame, m)?)?;
    m.add_function(wrap_pyfunction!(camera_world_to_view, m)?)?;
    m.add_function(wrap_pyfunction!(camera_winmat, m)?)?;
    Ok(())
}
