//! Native side of shape keys (hcsmith-core shapekeys.rs). Lane M5-A owns this file. The Python side is `_shapekeys.py`.
//!
//! All functions take the native mesh (`MeshData`) of a `Mesh`. Key block index 0 is the reference key
//! (the mesh positions). Settings go in and out as JSON text. A change of key data marks the mesh
//! changed (a save writes it again); the import of settings (glTF weights, M3 sidecar) does not.

use crate::native_mesh::MeshData;
use crate::native_scene::SceneData;
use hcsmith_core::shapekeys as sk;
use hcsmith_core::sidecar::Sidecar;
use hcsmith_core::topomesh::TopoMesh;
use pyo3::exceptions::{PyIndexError, PyKeyError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use serde_json::{Value, json};
use std::cell::RefCell;
use std::collections::HashMap;
use std::path::PathBuf;
use std::rc::Rc;

fn rt<E: std::fmt::Display>(e: E) -> PyErr {
    PyRuntimeError::new_err(e.to_string())
}

fn view<R>(md: &MeshData, f: impl FnOnce(&TopoMesh) -> R) -> R {
    f(&md.slot.borrow().mesh)
}

fn edit<R>(md: &MeshData, f: impl FnOnce(&mut TopoMesh) -> R) -> R {
    let mut s = md.slot.borrow_mut();
    s.dirty = true;
    f(&mut s.mesh)
}

fn info_of(m: &TopoMesh) -> PyResult<sk::KeyInfo> {
    sk::key_info(m).ok_or_else(|| PyValueError::new_err("the mesh has no shape keys"))
}

fn check_index(k: &sk::KeyInfo, i: usize) -> PyResult<()> {
    if i >= k.blocks.len() {
        return Err(PyIndexError::new_err(format!("shape key index {i} out of range ({} keys)", k.blocks.len())));
    }
    Ok(())
}

fn flat(v: &[[f32; 3]]) -> Vec<f32> {
    v.iter().flat_map(|x| x.iter().copied()).collect()
}

/// The `Key` settings as JSON, or None when the mesh has no shape keys:
/// `{"name", "use_relative", "eval_time", "blocks": [{"name", "value", "slider_min", "slider_max",
/// "mute", "relative", "vertex_group", "interpolation", "lock_shape"}]}`.
#[pyfunction]
fn sk_info(md: PyRef<'_, MeshData>) -> Option<String> {
    view(&md, |m| sk::key_info(m).map(|k| {
        let mut v = json!({"name": k.name, "use_relative": k.use_relative, "eval_time": k.eval_time});
        v["blocks"] = Value::Array(k.blocks.iter().map(|b| json!({"name": b.name, "value": b.value, "slider_min": b.slider_min,
            "slider_max": b.slider_max, "mute": b.mute, "relative": b.relative, "vertex_group": b.vertex_group,
            "interpolation": b.interpolation, "lock_shape": b.lock_shape})).collect());
        v.to_string()
    }))
}

/// True when the settings are stored in the mesh (after the first import or edit).
#[pyfunction]
fn sk_stored(md: PyRef<'_, MeshData>) -> bool {
    view(&md, |m| m.extras.as_ref().and_then(|e| e.get(sk::META)).is_some())
}

/// Store the default settings (no settings import is possible). The mesh does not become changed.
#[pyfunction]
fn sk_store_default(md: PyRef<'_, MeshData>) {
    let mut s = md.slot.borrow_mut();
    if let Some(k) = sk::key_info(&s.mesh) {
        sk::set_key_info(&mut s.mesh, &k);
    }
}

/// Set one setting of key block `index` with the RNA rules; returns the value that the block has then.
/// `field`: name, value, slider_min, slider_max, mute, relative, vertex_group, interpolation,
/// lock_shape (key) or key_name, use_relative, eval_time (the `Key`).
#[pyfunction]
fn sk_set(md: PyRef<'_, MeshData>, index: usize, field: &str, value_json: &str) -> PyResult<String> {
    let v: Value = serde_json::from_str(value_json).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let num = || v.as_f64().map(|x| x as f32).ok_or_else(|| PyValueError::new_err(format!("{field}: a number is necessary")));
    let boolean = || v.as_bool().ok_or_else(|| PyValueError::new_err(format!("{field}: a bool is necessary")));
    let text = || v.as_str().map(str::to_string).ok_or_else(|| PyValueError::new_err(format!("{field}: a string is necessary")));
    if field == "name" {
        let name = text()?;
        return edit(&md, |m| sk::rename_key(m, index, &name)).map(|n| json!(n).to_string()).map_err(|e| PyIndexError::new_err(e.to_string()));
    }
    let mut s = md.slot.borrow_mut();
    let mut k = info_of(&s.mesh)?;
    let out: Value = match field {
        "key_name" => {
            k.name = text()?;
            json!(k.name)
        }
        "use_relative" => {
            k.use_relative = boolean()?;
            json!(k.use_relative)
        }
        "eval_time" => {
            k.eval_time = num()?;
            json!(k.eval_time)
        }
        _ => {
            check_index(&k, index)?;
            let n = k.blocks.len();
            let b = &mut k.blocks[index];
            match field {
                "value" => {
                    b.set_value(num()?);
                    json!(b.value)
                }
                "slider_min" => {
                    b.set_slider_min(num()?);
                    json!(b.slider_min)
                }
                "slider_max" => {
                    b.set_slider_max(num()?);
                    json!(b.slider_max)
                }
                "mute" => {
                    b.mute = boolean()?;
                    json!(b.mute)
                }
                "lock_shape" => {
                    b.lock_shape = boolean()?;
                    json!(b.lock_shape)
                }
                "relative" => {
                    let r = v.as_u64().ok_or_else(|| PyValueError::new_err("relative: an index is necessary"))? as usize;
                    // rna_object_shapekey_index_set: an index out of range keeps the old value.
                    if r < n {
                        b.relative = r;
                    }
                    json!(b.relative)
                }
                "vertex_group" => {
                    let mut t = text()?;
                    t.truncate(63);
                    b.vertex_group = t;
                    json!(b.vertex_group)
                }
                "interpolation" => {
                    let t = text()?;
                    if !["KEY_LINEAR", "KEY_CARDINAL", "KEY_BSPLINE", "KEY_CATMULL_ROM"].contains(&t.as_str()) {
                        return Err(PyValueError::new_err(format!("interpolation {t:?} not in ('KEY_LINEAR', 'KEY_CARDINAL', 'KEY_BSPLINE', 'KEY_CATMULL_ROM')")));
                    }
                    b.interpolation = t;
                    json!(b.interpolation)
                }
                _ => return Err(PyKeyError::new_err(format!("shape key has no setting {field:?}"))),
            }
        }
    };
    s.dirty = true;
    sk::set_key_info(&mut s.mesh, &k);
    Ok(out.to_string())
}

/// `Object.shape_key_add(name, from_mix)`. Returns the index of the new key block.
#[pyfunction]
fn sk_add(md: PyRef<'_, MeshData>, name: &str, from_mix: bool) -> usize {
    edit(&md, |m| sk::add_key(m, name, from_mix))
}

/// Join as Shapes: add a key (a Basis first when necessary) with these positions (flat xyz).
#[pyfunction]
fn sk_add_from(md: PyRef<'_, MeshData>, name: &str, co: Vec<f32>, value: f32) -> PyResult<usize> {
    let n = view(&md, |m| m.positions.len());
    if co.len() != n * 3 {
        return Err(PyValueError::new_err(format!("{} floats for {n} vertices", co.len())));
    }
    let co: Vec<[f32; 3]> = co.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect();
    Ok(edit(&md, |m| sk::add_key_from(m, name, &co, value)))
}

/// `Object.shape_key_remove(key)`.
#[pyfunction]
fn sk_remove(md: PyRef<'_, MeshData>, index: usize) -> PyResult<()> {
    edit(&md, |m| sk::remove_key(m, index)).map_err(|e| PyIndexError::new_err(e.to_string()))
}

/// `Object.shape_key_clear()`.
#[pyfunction]
fn sk_clear(md: PyRef<'_, MeshData>) {
    edit(&md, sk::clear)
}

/// Positions of key block `index` (flat xyz).
#[pyfunction]
fn sk_co(md: PyRef<'_, MeshData>, index: usize) -> PyResult<Vec<f32>> {
    view(&md, |m| {
        let k = info_of(m)?;
        check_index(&k, index)?;
        Ok(flat(sk::block_co(m, index)))
    })
}

/// One position of key block `index`.
#[pyfunction]
fn sk_point(md: PyRef<'_, MeshData>, index: usize, v: usize) -> PyResult<[f32; 3]> {
    view(&md, |m| {
        let k = info_of(m)?;
        check_index(&k, index)?;
        sk::block_co(m, index).get(v).copied().ok_or_else(|| PyIndexError::new_err(format!("point index {v} out of range")))
    })
}

/// Set one position of key block `index`.
#[pyfunction]
fn sk_set_point(md: PyRef<'_, MeshData>, index: usize, v: usize, co: [f32; 3]) -> PyResult<()> {
    edit(&md, |m| {
        let k = info_of(m)?;
        check_index(&k, index)?;
        let arr = if index == 0 { &mut m.positions } else { &mut m.shape_keys[index - 1].co };
        let p = arr.get_mut(v).ok_or_else(|| PyIndexError::new_err(format!("point index {v} out of range")))?;
        *p = co;
        Ok(())
    })
}

/// Set all positions of key block `index` (flat xyz).
#[pyfunction]
fn sk_set_co(md: PyRef<'_, MeshData>, index: usize, co: Vec<f32>) -> PyResult<()> {
    edit(&md, |m| {
        let k = info_of(m)?;
        check_index(&k, index)?;
        let arr = if index == 0 { &mut m.positions } else { &mut m.shape_keys[index - 1].co };
        if co.len() != arr.len() * 3 {
            return Err(PyValueError::new_err(format!("{} floats for {} points", co.len(), arr.len())));
        }
        for (p, c) in arr.iter_mut().zip(co.chunks_exact(3)) {
            *p = [c[0], c[1], c[2]];
        }
        Ok(())
    })
}

/// The mixed positions (`BKE_key_evaluate_object`), or None when the mesh has no shape keys.
#[pyfunction]
fn sk_mix(md: PyRef<'_, MeshData>) -> Option<Vec<f32>> {
    view(&md, |m| sk::evaluate(m).map(|v| flat(&v)))
}

/// Normals of key block `index`: kind "split" (corners), "vertex" or "polygon" (flat xyz).
#[pyfunction]
fn sk_normals(md: PyRef<'_, MeshData>, index: usize, kind: &str) -> PyResult<Vec<f32>> {
    view(&md, |m| {
        let k = info_of(m)?;
        check_index(&k, index)?;
        let co = sk::block_co(m, index);
        Ok(flat(&match kind {
            "split" => sk::key_corner_normals(m, co),
            "vertex" => sk::key_vertex_normals(m, co),
            "polygon" => sk::key_face_normals(m, co),
            _ => return Err(PyValueError::new_err(format!("kind {kind:?} not in ('split', 'vertex', 'polygon')"))),
        }))
    })
}

/// The glTF mesh index of a native mesh: the only glTF mesh with the mesh name, else None.
fn mesh_index_by_name(sd: &SceneData, m: &TopoMesh) -> Option<usize> {
    let ms = sd.core_scene().meshes();
    let hits: Vec<usize> = (0..ms.len()).filter(|&i| ms[i].get("name").and_then(Value::as_str) == Some(m.name.as_str())).collect();
    (hits.len() == 1).then(|| hits[0])
}

/// The glTF importer settings (weights, slider ranges) for a mesh of the scene. `mesh_index`: the
/// glTF mesh (None: find it by name). The mesh does not become changed. Returns True when the
/// settings were set.
#[pyfunction]
#[pyo3(signature = (scene, md, mesh_index=None))]
fn sk_import_gltf(scene: PyRef<'_, SceneData>, md: PyRef<'_, MeshData>, mesh_index: Option<usize>) -> bool {
    let mut s = md.slot.borrow_mut();
    let Some(mi) = mesh_index.or_else(|| mesh_index_by_name(&scene, &s.mesh)) else { return false };
    match sk::import_key_info(scene.core_scene(), mi, &s.mesh) {
        Some(k) => {
            sk::set_key_info(&mut s.mesh, &k);
            true
        }
        None => false,
    }
}

thread_local! {
    static SIDECARS: RefCell<HashMap<PathBuf, Option<Rc<Sidecar>>>> = RefCell::new(HashMap::new());
}

fn sidecar_for(path: &str) -> PyResult<Option<Rc<Sidecar>>> {
    let p = hcsmith_core::sidecar::path_for(std::path::Path::new(path));
    if let Some(s) = SIDECARS.with(|c| c.borrow().get(&p).cloned()) {
        return Ok(s);
    }
    let s = if p.is_file() { Some(Rc::new(Sidecar::open(&p).map_err(rt)?)) } else { None };
    SIDECARS.with(|c| c.borrow_mut().insert(p, s.clone()));
    Ok(s)
}

/// The key blocks of the M3 sidecar next to `path` (the loaded .glb) for a mesh of the scene: names,
/// settings, key positions and reference positions of the .blend (see `shapekeys::apply_sidecar`).
/// The mesh does not become changed. Returns the report as JSON, or None (no sidecar, or no `Key`
/// for the mesh).
#[pyfunction]
#[pyo3(signature = (scene, md, path, mesh_index=None))]
fn sk_from_sidecar(scene: PyRef<'_, SceneData>, md: PyRef<'_, MeshData>, path: &str, mesh_index: Option<usize>) -> PyResult<Option<String>> {
    let Some(sc) = sidecar_for(path)? else { return Ok(None) };
    let mut s = md.slot.borrow_mut();
    // Only a mesh that did not change after the load is the GLB export of the .blend mesh.
    if s.dirty {
        return Ok(None);
    }
    let Some(mi) = mesh_index.or_else(|| mesh_index_by_name(&scene, &s.mesh)) else { return Ok(None) };
    let rep = sk::apply_sidecar(&sc, scene.core_scene(), mi, &mut s.mesh).map_err(rt)?;
    Ok(rep.map(|r| r.to_json().to_string()))
}

/// Forget the cached sidecar files.
#[pyfunction]
fn sk_sidecar_cache_clear() {
    SIDECARS.with(|c| c.borrow_mut().clear());
}

pub fn register(_py: Python<'_>, m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(sk_info, m)?)?;
    m.add_function(wrap_pyfunction!(sk_stored, m)?)?;
    m.add_function(wrap_pyfunction!(sk_store_default, m)?)?;
    m.add_function(wrap_pyfunction!(sk_set, m)?)?;
    m.add_function(wrap_pyfunction!(sk_add, m)?)?;
    m.add_function(wrap_pyfunction!(sk_add_from, m)?)?;
    m.add_function(wrap_pyfunction!(sk_remove, m)?)?;
    m.add_function(wrap_pyfunction!(sk_clear, m)?)?;
    m.add_function(wrap_pyfunction!(sk_co, m)?)?;
    m.add_function(wrap_pyfunction!(sk_point, m)?)?;
    m.add_function(wrap_pyfunction!(sk_set_point, m)?)?;
    m.add_function(wrap_pyfunction!(sk_set_co, m)?)?;
    m.add_function(wrap_pyfunction!(sk_mix, m)?)?;
    m.add_function(wrap_pyfunction!(sk_normals, m)?)?;
    m.add_function(wrap_pyfunction!(sk_import_gltf, m)?)?;
    m.add_function(wrap_pyfunction!(sk_from_sidecar, m)?)?;
    m.add_function(wrap_pyfunction!(sk_sidecar_cache_clear, m)?)?;
    Ok(())
}
