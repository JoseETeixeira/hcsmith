//! Native side of FBX import and export. Lane M4-B owns this file (it uses the `hcsmith-fbx` crate).
//!
//! `fbx_import` writes the import as a .glb that `python/hcsmith/_fbx.py` loads into the scene;
//! `fbx_export` reads a .glb of the scene and writes the FBX file.

use pyo3::exceptions::{PyIOError, PyValueError};
use pyo3::prelude::*;
use serde_json::Value;
use std::path::PathBuf;

fn opts(js: &str) -> PyResult<Value> {
    if js.is_empty() {
        return Ok(Value::Object(Default::default()));
    }
    serde_json::from_str(js).map_err(|e| PyValueError::new_err(e.to_string()))
}

/// `fbx_import(path, options_json, out_glb) -> [warnings]`: `bpy.ops.import_scene.fbx` options.
#[pyfunction]
fn fbx_import(py: Python<'_>, path: PathBuf, options_json: &str, out_glb: PathBuf) -> PyResult<Vec<String>> {
    let o = opts(options_json)?;
    hcsmith_fbx::import_options(&o).map_err(PyValueError::new_err)?;
    py.detach(|| -> Result<Vec<String>, String> {
        let (scene, warnings) = hcsmith_fbx::import_fbx(&path, &o)?;
        hcsmith_core::gltf::write_path(&scene.data, &out_glb).map_err(|e| e.to_string())?;
        Ok(warnings)
    })
    .map_err(PyIOError::new_err)
}

/// `fbx_export(glb_path, out_path, options_json) -> [warnings]`: `bpy.ops.export_scene.fbx`
/// options.
#[pyfunction]
fn fbx_export(py: Python<'_>, glb_path: PathBuf, out_path: PathBuf, options_json: &str) -> PyResult<Vec<String>> {
    let o = opts(options_json)?;
    hcsmith_fbx::export::export_options(&o).map_err(PyValueError::new_err)?;
    py.detach(|| -> Result<Vec<String>, String> {
        let scene = hcsmith_core::Scene::load(&glb_path).map_err(|e| e.to_string())?;
        hcsmith_fbx::save_fbx(&scene, &out_path, &o)
    })
    .map_err(PyIOError::new_err)
}

pub fn register(_py: Python<'_>, m: &Bound<'_, PyModule>) -> PyResult<()> {
    let _ = hcsmith_fbx::VERSION;
    m.add_function(wrap_pyfunction!(fbx_import, m)?)?;
    m.add_function(wrap_pyfunction!(fbx_export, m)?)?;
    Ok(())
}
