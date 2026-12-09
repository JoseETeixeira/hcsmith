//! Native side of OBJ, PLY and BVH motion. Lane M4-C owns this file (it uses `hcsmith-formats`).
//!
//! The functions return plain Python data and `MeshData` handles; `python/hcsmith/_formats.py`
//! makes the objects and materials of the scene.

use crate::native_mesh::MeshData;
use hcsmith_formats::{axis, bmath, bvh, mtl, obj_export as objx, obj_import as obj, ply_export as plyx, ply_import as ply};
use pyo3::exceptions::{PyIOError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use serde_json::Value;
use std::path::PathBuf;

fn opts(js: &str) -> PyResult<Value> {
    if js.is_empty() {
        return Ok(Value::Object(Default::default()));
    }
    serde_json::from_str(js).map_err(|e| PyValueError::new_err(e.to_string()))
}

fn get_axis(o: &Value, k: &str, d: i32) -> PyResult<i32> {
    match o.get(k).and_then(|v| v.as_str()) {
        None => Ok(d),
        Some(s) => axis::axis_from_name(s).ok_or_else(|| PyValueError::new_err(format!("{k}: enum {s:?} not found in ('X', 'Y', 'Z', 'NEGATIVE_X', 'NEGATIVE_Y', 'NEGATIVE_Z')"))),
    }
}

fn get_f(o: &Value, k: &str, d: f32) -> f32 {
    o.get(k).and_then(|v| v.as_f64()).map(|x| x as f32).unwrap_or(d)
}

fn get_b(o: &Value, k: &str, d: bool) -> bool {
    o.get(k).and_then(|v| v.as_bool()).unwrap_or(d)
}

/// mathutils row order of a Blender `float[4][4]` (`m[col][row]`).
fn rows16(m: &[[f32; 4]; 4]) -> Vec<f32> {
    let mut v = Vec::with_capacity(16);
    for r in 0..4 {
        for c in 0..4 {
            v.push(m[c][r]);
        }
    }
    v
}

/// `BKE_object_apply_mat4(ob, mat, true, false)` on a new object (rotation mode XYZ): the
/// location, Euler rotation and scale that Blender stores.
fn import_trs(m: &[[f32; 4]; 4]) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let (loc, rot, scale) = bmath::object_apply_mat4(m, 1, [0.0; 3]);
    let e = match rot {
        bmath::ObRot::Euler(e, _) => e,
        _ => [0.0; 3],
    };
    (loc.to_vec(), e.to_vec(), scale.to_vec())
}

/// `object_to_world` of an exported object: ("MATRIX", 16 row-order values) or (rotation mode,
/// location + rotation values + scale) for an object without a parent (`BKE_object_to_mat4`).
fn export_matrix(mode: &str, v: &[f32]) -> PyResult<[[f32; 4]; 4]> {
    if mode == "MATRIX" {
        return from_rows16(v);
    }
    let rm = bmath::rotmode_from_name(mode).ok_or_else(|| PyValueError::new_err(format!("rotation mode {mode:?}")))?;
    let n = match rm {
        0 | -1 => 4,
        _ => 3,
    };
    if v.len() != 6 + n {
        return Err(PyValueError::new_err("transform: wrong number of values"));
    }
    let loc = [v[0], v[1], v[2]];
    let r = &v[3..3 + n];
    let sc = [v[3 + n], v[4 + n], v[5 + n]];
    let rot = match rm {
        0 => bmath::ObRot::Quat([r[0], r[1], r[2], r[3]]),
        -1 => bmath::ObRot::AxisAngle([r[1], r[2], r[3]], r[0]),
        o => bmath::ObRot::Euler([r[0], r[1], r[2]], o),
    };
    Ok(bmath::object_to_mat4(loc, rot, sc))
}

/// `obj_import(path, options_json)`: the `bpy.ops.wm.obj_import` data.
#[pyfunction]
fn obj_import<'py>(py: Python<'py>, path: PathBuf, options_json: &str) -> PyResult<Bound<'py, PyDict>> {
    let o = opts(options_json)?;
    let mut opt = obj::ObjImportOptions::default();
    opt.forward_axis = get_axis(&o, "forward_axis", 5)?;
    opt.up_axis = get_axis(&o, "up_axis", 1)?;
    opt.global_scale = get_f(&o, "global_scale", 1.0);
    opt.clamp_size = get_f(&o, "clamp_size", 0.0);
    opt.use_split_objects = get_b(&o, "use_split_objects", true);
    opt.use_split_groups = get_b(&o, "use_split_groups", false);
    opt.import_vertex_groups = get_b(&o, "import_vertex_groups", false);
    opt.validate_meshes = get_b(&o, "validate_meshes", true);
    opt.collection_separator = o.get("collection_separator").and_then(|v| v.as_str()).and_then(|s| s.as_bytes().first().copied());
    let r = py.detach(|| obj::import_obj(&path, &opt)).map_err(PyIOError::new_err)?;
    let d = PyDict::new(py);
    let objs = PyList::empty(py);
    for ob in r.objects {
        let mut mesh = ob.mesh;
        mesh.name = ob.name.clone();
        let md = Py::new(py, MeshData::new(mesh))?;
        objs.append((ob.name, md, ob.materials, ob.clamp_scale))?;
    }
    d.set_item("objects", objs)?;
    let mats = PyList::empty(py);
    for (name, m) in &r.materials {
        mats.append((name.clone(), mtl::gltf_material(name, m).to_string()))?;
    }
    d.set_item("materials", mats)?;
    d.set_item("matrix", rows16(&r.matrix))?;
    d.set_item("trs", import_trs(&r.matrix))?;
    d.set_item("warnings", r.warnings)?;
    Ok(d)
}

/// `ply_import(path, options_json)`: the `bpy.ops.wm.ply_import` data of one file.
#[pyfunction]
fn ply_import<'py>(py: Python<'py>, path: PathBuf, options_json: &str) -> PyResult<Bound<'py, PyDict>> {
    let o = opts(options_json)?;
    let mut opt = ply::PlyImportOptions::default();
    opt.forward_axis = get_axis(&o, "forward_axis", 1)?;
    opt.up_axis = get_axis(&o, "up_axis", 2)?;
    opt.global_scale = get_f(&o, "global_scale", 1.0);
    opt.merge_verts = get_b(&o, "merge_verts", false);
    opt.import_attributes = get_b(&o, "import_attributes", true);
    opt.import_colors = match o.get("import_colors").and_then(|v| v.as_str()).unwrap_or("SRGB") {
        "NONE" => ply::ColorMode::None,
        "SRGB" => ply::ColorMode::Srgb,
        "LINEAR" => ply::ColorMode::Linear,
        s => return Err(PyValueError::new_err(format!("import_colors: enum {s:?} not found in ('NONE', 'SRGB', 'LINEAR')"))),
    };
    let r = py.detach(|| ply::import_ply(&path, &opt)).map_err(PyIOError::new_err)?;
    let d = PyDict::new(py);
    d.set_item("name", r.name)?;
    d.set_item("mesh", Py::new(py, MeshData::new(r.mesh))?)?;
    d.set_item("matrix", rows16(&r.matrix))?;
    d.set_item("trs", import_trs(&r.matrix))?;
    d.set_item("warnings", r.warnings)?;
    Ok(d)
}

/// Blender `float[4][4]` (`m[col][row]`) from 16 mathutils row-order values.
fn from_rows16(v: &[f32]) -> PyResult<[[f32; 4]; 4]> {
    if v.len() != 16 {
        return Err(PyValueError::new_err("matrix: 16 values expected"));
    }
    let mut m = [[0f32; 4]; 4];
    for r in 0..4 {
        for c in 0..4 {
            m[c][r] = v[r * 4 + c];
        }
    }
    Ok(m)
}

/// `obj_export(path, objects, materials, options_json)`: `objects` is a list of
/// (object name, mesh name, MeshData, (transform kind, values), material slots), in the
/// export order; `materials` is the scene material list of (name, glTF JSON).
#[pyfunction]
fn obj_export(py: Python<'_>, path: PathBuf, objects: Vec<(String, String, PyRef<'_, MeshData>, (String, Vec<f32>), Vec<Option<usize>>)>, materials: Vec<(String, String)>, options_json: &str) -> PyResult<Vec<String>> {
    let o = opts(options_json)?;
    let mut opt = objx::ObjExportOptions::default();
    opt.forward_axis = get_axis(&o, "forward_axis", 5)?;
    opt.up_axis = get_axis(&o, "up_axis", 1)?;
    opt.global_scale = get_f(&o, "global_scale", 1.0);
    opt.apply_transform = get_b(&o, "apply_transform", true);
    opt.export_uv = get_b(&o, "export_uv", true);
    opt.export_normals = get_b(&o, "export_normals", true);
    opt.export_colors = get_b(&o, "export_colors", false);
    opt.export_materials = get_b(&o, "export_materials", true);
    opt.export_pbr_extensions = get_b(&o, "export_pbr_extensions", false);
    opt.export_triangulated_mesh = get_b(&o, "export_triangulated_mesh", false);
    opt.export_object_groups = get_b(&o, "export_object_groups", false);
    opt.export_material_groups = get_b(&o, "export_material_groups", false);
    opt.export_vertex_groups = get_b(&o, "export_vertex_groups", false);
    opt.export_smooth_groups = get_b(&o, "export_smooth_groups", false);
    opt.smooth_group_bitflags = get_b(&o, "smooth_group_bitflags", false);
    opt.path_mode = match o.get("path_mode").and_then(|v| v.as_str()).unwrap_or("AUTO") {
        "AUTO" => objx::PathMode::Auto,
        "ABSOLUTE" => objx::PathMode::Absolute,
        "RELATIVE" => objx::PathMode::Relative,
        "MATCH" => objx::PathMode::Match,
        "STRIP" => objx::PathMode::Strip,
        "COPY" => objx::PathMode::Copy,
        s => return Err(PyValueError::new_err(format!("path_mode: enum {s:?} not found in ('AUTO', 'ABSOLUTE', 'RELATIVE', 'MATCH', 'STRIP', 'COPY')"))),
    };
    let mut objs = Vec::with_capacity(objects.len());
    for (name, mesh_name, md, mat, slots) in &objects {
        let mesh = md.slot.borrow().mesh.clone();
        objs.push(objx::ExportObject { name: name.clone(), mesh_name: mesh_name.clone(), mesh, matrix: export_matrix(&mat.0, &mat.1)?, materials: slots.clone() });
    }
    let mut mats = Vec::with_capacity(materials.len());
    for (name, js) in &materials {
        let json: Value = serde_json::from_str(js).map_err(|e| PyValueError::new_err(e.to_string()))?;
        mats.push(objx::ExportMaterial { name: name.clone(), json });
    }
    py.detach(|| objx::export_obj(&path, &objs, &mats, &opt)).map_err(PyIOError::new_err)
}

/// `ply_export(path, objects, options_json)`: `objects` is a list of (MeshData, (transform
/// kind, values)) in the export order.
#[pyfunction]
fn ply_export(py: Python<'_>, path: PathBuf, objects: Vec<(PyRef<'_, MeshData>, (String, Vec<f32>))>, options_json: &str) -> PyResult<Vec<String>> {
    let o = opts(options_json)?;
    let mut opt = plyx::PlyExportOptions::default();
    opt.forward_axis = get_axis(&o, "forward_axis", 1)?;
    opt.up_axis = get_axis(&o, "up_axis", 2)?;
    opt.global_scale = get_f(&o, "global_scale", 1.0);
    opt.export_uv = get_b(&o, "export_uv", true);
    opt.export_normals = get_b(&o, "export_normals", false);
    opt.export_attributes = get_b(&o, "export_attributes", true);
    opt.export_triangulated_mesh = get_b(&o, "export_triangulated_mesh", false);
    opt.ascii_format = get_b(&o, "ascii_format", false);
    opt.export_colors = match o.get("export_colors").and_then(|v| v.as_str()).unwrap_or("SRGB") {
        "NONE" => plyx::ColorMode::None,
        "SRGB" => plyx::ColorMode::Srgb,
        "LINEAR" => plyx::ColorMode::Linear,
        s => return Err(PyValueError::new_err(format!("export_colors: enum {s:?} not found in ('NONE', 'SRGB', 'LINEAR')"))),
    };
    let mut objs = Vec::with_capacity(objects.len());
    for (md, mat) in &objects {
        let mesh = md.slot.borrow().mesh.clone();
        objs.push(plyx::PlyExportObject { mesh, matrix: export_matrix(&mat.0, &mat.1)? });
    }
    py.detach(|| plyx::export_ply(&path, &objs, &opt)).map_err(PyIOError::new_err)
}

/// `orientation_helper` axis names of the Python add-ons ('X', 'Y', 'Z', '-X', '-Y', '-Z').
fn get_axis_py(o: &Value, k: &str, d: i32) -> PyResult<i32> {
    match o.get(k).and_then(|v| v.as_str()) {
        None => Ok(d),
        Some(s) => ["X", "Y", "Z", "-X", "-Y", "-Z"].iter().position(|&n| n == s).map(|i| i as i32).ok_or_else(|| PyValueError::new_err(format!("{k}: enum {s:?} not found in ('X', 'Y', 'Z', '-X', '-Y', '-Z')"))),
    }
}

/// `bvh_import(path, options_json, out_glb)`: write the `import_anim.bvh` result as a .glb
/// (joint nodes and the animation). Returns name, warnings, armature node index (or None) and
/// the scene frame rate and end frame after the import.
#[pyfunction]
fn bvh_import<'py>(py: Python<'py>, path: PathBuf, options_json: &str, out_glb: PathBuf) -> PyResult<Bound<'py, PyDict>> {
    let o = opts(options_json)?;
    let mut opt = bvh::BvhImportOptions::default();
    opt.target = match o.get("target").and_then(|v| v.as_str()).unwrap_or("ARMATURE") {
        "ARMATURE" => bvh::Target::Armature,
        "OBJECT" => bvh::Target::Object,
        s => return Err(PyValueError::new_err(format!("target: enum {s:?} not found in ('ARMATURE', 'OBJECT')"))),
    };
    opt.global_scale = get_f(&o, "global_scale", 1.0);
    opt.frame_start = o.get("frame_start").and_then(|v| v.as_i64()).unwrap_or(1) as i32;
    opt.use_fps_scale = get_b(&o, "use_fps_scale", false);
    opt.update_scene_fps = get_b(&o, "update_scene_fps", false);
    opt.update_scene_duration = get_b(&o, "update_scene_duration", false);
    opt.use_cyclic = get_b(&o, "use_cyclic", false);
    opt.rotate_mode = o.get("rotate_mode").and_then(|v| v.as_str()).unwrap_or("NATIVE").to_string();
    if !["QUATERNION", "NATIVE", "XYZ", "XZY", "YXZ", "YZX", "ZXY", "ZYX"].contains(&opt.rotate_mode.as_str()) {
        return Err(PyValueError::new_err(format!("rotate_mode: enum {:?} not found in ('QUATERNION', 'NATIVE', 'XYZ', 'XZY', 'YXZ', 'YZX', 'ZXY', 'ZYX')", opt.rotate_mode)));
    }
    opt.axis_forward = get_axis_py(&o, "axis_forward", 5)?;
    opt.axis_up = get_axis_py(&o, "axis_up", 1)?;
    if opt.axis_forward % 3 == opt.axis_up % 3 {
        return Err(PyValueError::new_err("axis_forward and axis_up must use different axes"));
    }
    let r = py.detach(|| -> Result<bvh::BvhImport, String> {
        let r = bvh::import_bvh(&path, &opt)?;
        hcsmith_core::gltf::write_path(&r.scene.data, &out_glb).map_err(|e| e.to_string())?;
        Ok(r)
    });
    let r = r.map_err(PyIOError::new_err)?;
    let d = PyDict::new(py);
    d.set_item("name", r.name)?;
    d.set_item("warnings", r.warnings)?;
    d.set_item("armature", r.armature)?;
    d.set_item("fps", r.scene_fps)?;
    d.set_item("fps_base", r.scene_fps_base)?;
    d.set_item("frame_end", r.scene_frame_end)?;
    Ok(d)
}

/// `bvh_export(glb_path, root_node, out_path, options_json)`: `export_anim.bvh` of the armature
/// node `root_node` (index) of a .glb.
#[pyfunction]
fn bvh_export(py: Python<'_>, glb_path: PathBuf, root_node: usize, out_path: PathBuf, options_json: &str) -> PyResult<Vec<String>> {
    let o = opts(options_json)?;
    let mut opt = bvh::BvhExportOptions::default();
    opt.global_scale = get_f(&o, "global_scale", 1.0);
    opt.frame_start = o.get("frame_start").and_then(|v| v.as_i64()).unwrap_or(0) as i32;
    opt.frame_end = o.get("frame_end").and_then(|v| v.as_i64()).unwrap_or(0) as i32;
    opt.rotate_mode = o.get("rotate_mode").and_then(|v| v.as_str()).unwrap_or("NATIVE").to_string();
    if !["NATIVE", "XYZ", "XZY", "YXZ", "YZX", "ZXY", "ZYX"].contains(&opt.rotate_mode.as_str()) {
        return Err(PyValueError::new_err(format!("rotate_mode: enum {:?} not found in ('NATIVE', 'XYZ', 'XZY', 'YXZ', 'YZX', 'ZXY', 'ZYX')", opt.rotate_mode)));
    }
    opt.root_transform_only = get_b(&o, "root_transform_only", false);
    opt.sort_children_by_names = get_b(&o, "sort_children_by_names", false);
    py.detach(|| -> Result<Vec<String>, String> {
        let scene = hcsmith_core::Scene::load(&glb_path).map_err(|e| e.to_string())?;
        if root_node >= scene.nodes().len() {
            return Err(format!("bvh export: node {root_node} does not exist"));
        }
        bvh::export_bvh(&scene, root_node, &out_path, &opt)
    })
    .map_err(PyIOError::new_err)
}

/// `anim_world_matrices(glb_path, frame_start, frame_end, fps)`: the Blender Z-up world matrix
/// (16 row-order values) of each node for each frame, with the first animation that moves a
/// node (`frame = time * fps`). Returns {node name: [[16 values] for each frame]}. `fps` <= 0
/// gives the rest matrices (no animation) once.
#[pyfunction]
fn anim_world_matrices(py: Python<'_>, glb_path: PathBuf, frame_start: i32, frame_end: i32, fps: f64) -> PyResult<Vec<(String, Vec<Vec<f64>>)>> {
    let r = py.detach(|| -> Result<Vec<(String, Vec<Vec<f64>>)>, String> {
        let scene = hcsmith_core::Scene::load(&glb_path).map_err(|e| e.to_string())?;
        let all: Vec<usize> = (0..scene.nodes().len()).collect();
        let anim = if fps > 0.0 { bvh::animation_of(&scene, &all) } else { None };
        let (fs, fe) = if fps > 0.0 { (frame_start, frame_end) } else { (0, 0) };
        let mut out: Vec<(String, Vec<Vec<f64>>)> = all.iter().map(|&i| (scene.node_name(i), Vec::new())).collect();
        for f in fs..=fe {
            let t = if fps > 0.0 { bvh::frame_time_f32(f as f64, fps) } else { 0.0 };
            let w = bvh::world_matrices_zup(&scene, anim, t);
            for (i, m) in w.iter().enumerate() {
                let c = m.to_cols_array();
                out[i].1.push((0..16).map(|k| c[(k % 4) * 4 + k / 4]).collect());
            }
        }
        Ok(out)
    });
    r.map_err(PyIOError::new_err)
}

/// Raw `custom_normal` items (short2 as a flat list) of a mesh, or None (test helper).
#[pyfunction]
fn mesh_custom_normals(md: PyRef<'_, MeshData>) -> Option<Vec<i32>> {
    let s = md.slot.borrow();
    s.mesh.custom_normals.as_ref().map(|v| v.iter().flat_map(|c| [c[0] as i32, c[1] as i32]).collect())
}

pub fn register(_py: Python<'_>, m: &Bound<'_, PyModule>) -> PyResult<()> {
    let _ = hcsmith_formats::VERSION;
    m.add_function(wrap_pyfunction!(obj_import, m)?)?;
    m.add_function(wrap_pyfunction!(ply_import, m)?)?;
    m.add_function(wrap_pyfunction!(obj_export, m)?)?;
    m.add_function(wrap_pyfunction!(ply_export, m)?)?;
    m.add_function(wrap_pyfunction!(bvh_import, m)?)?;
    m.add_function(wrap_pyfunction!(bvh_export, m)?)?;
    m.add_function(wrap_pyfunction!(anim_world_matrices, m)?)?;
    m.add_function(wrap_pyfunction!(mesh_custom_normals, m)?)?;
    Ok(())
}
