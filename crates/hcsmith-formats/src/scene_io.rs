//! The `load`, `append` and `save` ops for .obj .ply .bvh (`hcsmith_core::formats` table): the importer and
//! exporter ports on a glTF scene, with no Python. Lead file (M1 lead, after the merge of lane M4-C).
//!
//! The options have the names and defaults of the Blender operators, like `python/hcsmith/_formats.py`.
//! A glTF scene splits vertices at UV and normal seams, so an import keeps the source mesh and the Blender
//! object values (location, XYZ Euler, scale of `BKE_object_apply_mat4`) in `Scene::import_cache`. An
//! export uses them while the glTF mesh and the node transform are unchanged. Else it reads the glTF mesh
//! (`from_gltf`) and uses the node TRS as a QUATERNION object (`BKE_object_to_mat4`), or the world matrix
//! for a node with a parent.

use crate::{axis, bmath, bvh, mtl, obj_export as objx, obj_import as obj, ply_export as plyx, ply_import as ply};
use hcsmith_core::formats::{self, Format};
use hcsmith_core::topomesh::{ExportOptions, TopoMesh, from_gltf, to_gltf};
use hcsmith_core::{Scene, axes};
use serde_json::{Map, Value, json};
use std::collections::HashMap;
use std::path::Path;

type R<T> = std::result::Result<T, String>;

/// The options object, with a check of the names.
struct Opts<'a> {
    what: &'static str,
    map: Map<String, Value>,
    known: &'a [&'a str],
}

impl<'a> Opts<'a> {
    fn new(what: &'static str, v: &Value, known: &'a [&'a str]) -> R<Opts<'a>> {
        let map = match v {
            Value::Null => Map::new(),
            Value::Object(m) => m.clone(),
            _ => return Err(format!("{what}: options must be an object")),
        };
        let bad: Vec<&String> = map.keys().filter(|k| !known.contains(&k.as_str())).collect();
        if !bad.is_empty() {
            return Err(format!("{what}: unknown options {bad:?}. Options: {}", known.join(", ")));
        }
        Ok(Opts { what, map, known })
    }
    fn f(&self, k: &str, d: f32) -> R<f32> {
        debug_assert!(self.known.contains(&k));
        match self.map.get(k) {
            None => Ok(d),
            Some(v) => v.as_f64().map(|x| x as f32).ok_or_else(|| format!("{}: {k} must be a number", self.what)),
        }
    }
    fn i(&self, k: &str, d: i32) -> R<i32> {
        match self.map.get(k) {
            None => Ok(d),
            Some(v) => v.as_i64().map(|x| x as i32).ok_or_else(|| format!("{}: {k} must be an integer", self.what)),
        }
    }
    fn b(&self, k: &str, d: bool) -> R<bool> {
        match self.map.get(k) {
            None => Ok(d),
            Some(v) => v.as_bool().ok_or_else(|| format!("{}: {k} must be true or false", self.what)),
        }
    }
    fn s(&self, k: &str, d: &str) -> R<String> {
        match self.map.get(k) {
            None => Ok(d.to_string()),
            Some(v) => v.as_str().map(str::to_string).ok_or_else(|| format!("{}: {k} must be a string", self.what)),
        }
    }
    fn choice(&self, k: &str, d: &str, all: &[&str]) -> R<String> {
        let s = self.s(k, d)?;
        if all.contains(&s.as_str()) { Ok(s) } else { Err(format!("{}: {k}: enum {s:?} not found in {all:?}", self.what)) }
    }
    /// C++ operator axis enum: X, Y, Z, NEGATIVE_X, NEGATIVE_Y, NEGATIVE_Z.
    fn axis(&self, k: &str, d: i32) -> R<i32> {
        match self.map.get(k).and_then(Value::as_str) {
            None if !self.map.contains_key(k) => Ok(d),
            None => Err(format!("{}: {k} must be a string", self.what)),
            Some(s) => axis::axis_from_name(s).ok_or_else(|| format!("{}: {k}: enum {s:?} not found in ('X', 'Y', 'Z', 'NEGATIVE_X', 'NEGATIVE_Y', 'NEGATIVE_Z')", self.what)),
        }
    }
    /// Python add-on axis enum: X, Y, Z, -X, -Y, -Z.
    fn axis_py(&self, k: &str, d: i32) -> R<i32> {
        match self.map.get(k).and_then(Value::as_str) {
            None if !self.map.contains_key(k) => Ok(d),
            None => Err(format!("{}: {k} must be a string", self.what)),
            Some(s) => ["X", "Y", "Z", "-X", "-Y", "-Z"].iter().position(|&n| n == s).map(|i| i as i32).ok_or_else(|| format!("{}: {k}: enum {s:?} not found in ('X', 'Y', 'Z', '-X', '-Y', '-Z')", self.what)),
        }
    }
}

const COLORS: &[&str] = &["NONE", "SRGB", "LINEAR"];

/// Blender object values -> glTF node TRS (Z-up to Y-up, like `SceneData.set_trs_zup`).
fn set_node_from_object(scene: &mut Scene, node: usize, loc: [f32; 3], rot: bmath::ObRot, scale: [f32; 3]) {
    let q = match rot {
        bmath::ObRot::Euler(e, order) => bmath::eulo_to_quat(e, order),
        bmath::ObRot::Quat(q) => q,
        bmath::ObRot::AxisAngle(..) => [1.0, 0.0, 0.0, 0.0],
    };
    let n = &mut scene.array_mut("nodes")[node];
    n["translation"] = json!([loc[0] as f64, loc[2] as f64, -loc[1] as f64]);
    n["rotation"] = json!([q[1] as f64, q[3] as f64, -q[2] as f64, q[0] as f64]);
    n["scale"] = json!([scale[0] as f64, scale[2] as f64, scale[1] as f64]);
    if let bmath::ObRot::Euler(e, 1) = rot {
        let k = scene.node_key(node);
        scene.import_cache.objects.push((k, [loc, e, scale]));
    }
}

fn add_mesh_object(scene: &mut Scene, name: &str, mesh: &TopoMesh) -> R<usize> {
    // Colors too: a later .ply save reads them back from the glTF scene.
    let prims = to_gltf(mesh, &ExportOptions { normals: true, texcoords: true, colors: true, ..Default::default() });
    let ni = scene.add_object(name, &prims).map_err(|e| e.to_string())?;
    let mi = scene.nodes()[ni]["mesh"].as_u64().unwrap_or(0) as usize;
    let k = scene.mesh_key(mi);
    scene.import_cache.meshes.push((k, mesh.clone()));
    Ok(ni)
}

fn import_obj(path: &Path, o: &Value) -> R<(Scene, Vec<String>)> {
    let o = Opts::new("obj import", o, &["forward_axis", "up_axis", "global_scale", "clamp_size", "use_split_objects", "use_split_groups", "import_vertex_groups", "validate_meshes", "collection_separator"])?;
    let mut opt = obj::ObjImportOptions::default();
    opt.forward_axis = o.axis("forward_axis", 5)?;
    opt.up_axis = o.axis("up_axis", 1)?;
    opt.global_scale = o.f("global_scale", 1.0)?;
    opt.clamp_size = o.f("clamp_size", 0.0)?;
    opt.use_split_objects = o.b("use_split_objects", true)?;
    opt.use_split_groups = o.b("use_split_groups", false)?;
    opt.import_vertex_groups = o.b("import_vertex_groups", false)?;
    opt.validate_meshes = o.b("validate_meshes", true)?;
    opt.collection_separator = o.s("collection_separator", "")?.as_bytes().first().copied();
    let r = obj::import_obj(path, &opt)?;
    let mut scene = Scene::new();
    let mut mats = HashMap::new();
    for (name, m) in &r.materials {
        mats.insert(name.clone(), scene.add_material(mtl::gltf_material(name, m)));
    }
    let (loc, rot, scale) = bmath::object_apply_mat4(&r.matrix, 1, [0.0; 3]);
    for ob in r.objects {
        let mut mesh = ob.mesh;
        mesh.name = ob.name.clone();
        mesh.materials = ob.materials.iter().map(|n| mats.get(n).copied()).collect();
        let ni = add_mesh_object(&mut scene, &ob.name, &mesh)?;
        set_node_from_object(&mut scene, ni, loc, rot, ob.clamp_scale.map_or(scale, |c| [c; 3]));
    }
    Ok((scene, r.warnings))
}

fn import_ply(path: &Path, o: &Value) -> R<(Scene, Vec<String>)> {
    let o = Opts::new("ply import", o, &["forward_axis", "up_axis", "global_scale", "use_scene_unit", "merge_verts", "import_colors", "import_attributes"])?;
    let mut opt = ply::PlyImportOptions::default();
    opt.forward_axis = o.axis("forward_axis", 1)?;
    opt.up_axis = o.axis("up_axis", 2)?;
    opt.global_scale = o.f("global_scale", 1.0)?;
    opt.merge_verts = o.b("merge_verts", false)?;
    opt.import_attributes = o.b("import_attributes", true)?;
    opt.import_colors = match o.choice("import_colors", "SRGB", COLORS)?.as_str() {
        "NONE" => ply::ColorMode::None,
        "LINEAR" => ply::ColorMode::Linear,
        _ => ply::ColorMode::Srgb,
    };
    let r = ply::import_ply(path, &opt)?;
    let mut scene = Scene::new();
    let mut mesh = r.mesh;
    mesh.name = r.name.clone();
    let ni = add_mesh_object(&mut scene, &r.name, &mesh)?;
    let (loc, rot, scale) = bmath::object_apply_mat4(&r.matrix, 1, [0.0; 3]);
    set_node_from_object(&mut scene, ni, loc, rot, scale);
    Ok((scene, r.warnings))
}

fn import_bvh(path: &Path, o: &Value) -> R<(Scene, Vec<String>)> {
    let o = Opts::new("bvh import", o, &["target", "global_scale", "frame_start", "use_fps_scale", "update_scene_fps", "update_scene_duration", "use_cyclic", "rotate_mode", "axis_forward", "axis_up"])?;
    let mut opt = bvh::BvhImportOptions::default();
    opt.target = if o.choice("target", "ARMATURE", &["ARMATURE", "OBJECT"])? == "OBJECT" { bvh::Target::Object } else { bvh::Target::Armature };
    opt.global_scale = o.f("global_scale", 1.0)?;
    opt.frame_start = o.i("frame_start", 1)?;
    opt.use_fps_scale = o.b("use_fps_scale", false)?;
    opt.update_scene_fps = o.b("update_scene_fps", false)?;
    opt.update_scene_duration = o.b("update_scene_duration", false)?;
    opt.use_cyclic = o.b("use_cyclic", false)?;
    opt.rotate_mode = o.choice("rotate_mode", "NATIVE", &["QUATERNION", "NATIVE", "XYZ", "XZY", "YXZ", "YZX", "ZXY", "ZYX"])?;
    opt.axis_forward = o.axis_py("axis_forward", 5)?;
    opt.axis_up = o.axis_py("axis_up", 1)?;
    if opt.axis_forward % 3 == opt.axis_up % 3 {
        return Err("bvh import: axis_forward and axis_up must use different axes".into());
    }
    let r = bvh::import_bvh(path, &opt)?;
    Ok((r.scene, r.warnings))
}

/// Mesh nodes of the export, in the `hcsmith py` object order (depth first from the scene roots).
fn export_nodes(scene: &Scene) -> Vec<usize> {
    let n = scene.nodes().len();
    let si = scene.doc().get("scene").and_then(Value::as_u64).unwrap_or(0) as usize;
    let roots: Vec<usize> = scene.doc().get("scenes").and_then(|v| v.get(si)).and_then(|s| s.get("nodes")).and_then(Value::as_array).map(|a| a.iter().filter_map(|x| x.as_u64().map(|x| x as usize)).collect()).unwrap_or_default();
    let mut seen = vec![false; n];
    let mut out = Vec::new();
    fn visit(s: &Scene, i: usize, seen: &mut Vec<bool>, out: &mut Vec<usize>) {
        if i >= seen.len() || seen[i] {
            return;
        }
        seen[i] = true;
        out.push(i);
        let kids: Vec<usize> = s.nodes()[i].get("children").and_then(Value::as_array).map(|a| a.iter().filter_map(|x| x.as_u64().map(|x| x as usize)).collect()).unwrap_or_default();
        for k in kids {
            visit(s, k, seen, out);
        }
    }
    for r in roots {
        visit(scene, r, &mut seen, &mut out);
    }
    out.retain(|&i| scene.nodes()[i].get("mesh").and_then(Value::as_u64).is_some());
    out
}

/// `object_to_world` of a node as a Blender object, `m[col][row]`.
fn object_matrix(scene: &Scene, node: usize, parents: &[Option<usize>]) -> [[f32; 4]; 4] {
    if parents[node].is_some() {
        let c = axes::zup_to_gltf_matrix();
        let m = c.inverse() * scene.world_matrices()[node] * c;
        let a = m.to_cols_array();
        let mut out = [[0f32; 4]; 4];
        for col in 0..4 {
            for row in 0..4 {
                out[col][row] = a[col * 4 + row] as f32;
            }
        }
        return out;
    }
    if let Some([loc, e, scale]) = scene.source_object(node) {
        return bmath::object_to_mat4(loc, bmath::ObRot::Euler(e, 1), scale);
    }
    let n = &scene.nodes()[node];
    let (t, r, s) = if n.get("matrix").is_some() {
        let (s, r, t) = scene.node_local(node).to_scale_rotation_translation();
        ([t.x as f32, t.y as f32, t.z as f32], [r.x as f32, r.y as f32, r.z as f32, r.w as f32], [s.x as f32, s.y as f32, s.z as f32])
    } else {
        let g = |k: &str, d: &[f32]| -> Vec<f32> {
            n.get(k).and_then(Value::as_array).filter(|a| a.len() == d.len()).map(|a| a.iter().zip(d).map(|(x, dd)| x.as_f64().map_or(*dd, |x| x as f32)).collect()).unwrap_or_else(|| d.to_vec())
        };
        let (t, r, s) = (g("translation", &[0.0; 3]), g("rotation", &[0.0, 0.0, 0.0, 1.0]), g("scale", &[1.0; 3]));
        ([t[0], t[1], t[2]], [r[0], r[1], r[2], r[3]], [s[0], s[1], s[2]])
    };
    let loc = [t[0], -t[2], t[1]];
    let q = [r[3], r[0], -r[2], r[1]];
    let scale = [s[0], s[2], s[1]];
    bmath::object_to_mat4(loc, bmath::ObRot::Quat(q), scale)
}

fn node_mesh(scene: &Scene, node: usize) -> R<TopoMesh> {
    let mi = scene.nodes()[node]["mesh"].as_u64().unwrap_or(0) as usize;
    let mut m = match scene.source_mesh(mi) {
        Some(m) => m.clone(),
        None => from_gltf(scene, mi).map_err(|e| e.to_string())?.0,
    };
    if let Some(name) = scene.meshes()[mi].get("name").and_then(Value::as_str) {
        m.name = name.to_string();
    }
    Ok(m)
}

fn save_obj(scene: &Scene, path: &Path, o: &Value) -> R<Vec<String>> {
    let o = Opts::new("obj export", o, &["forward_axis", "up_axis", "global_scale", "apply_modifiers", "apply_transform", "export_eval_mode", "export_selected_objects", "export_uv", "export_normals", "export_colors", "export_materials", "export_pbr_extensions", "path_mode", "export_triangulated_mesh", "export_curves_as_nurbs", "export_object_groups", "export_material_groups", "export_vertex_groups", "export_smooth_groups", "smooth_group_bitflags", "export_animation"])?;
    if o.b("export_animation", false)? || o.b("export_curves_as_nurbs", false)? {
        return Err("obj export: export_animation and export_curves_as_nurbs are not supported".into());
    }
    let mut opt = objx::ObjExportOptions::default();
    opt.forward_axis = o.axis("forward_axis", 5)?;
    opt.up_axis = o.axis("up_axis", 1)?;
    opt.global_scale = o.f("global_scale", 1.0)?;
    opt.apply_transform = o.b("apply_transform", true)?;
    opt.export_uv = o.b("export_uv", true)?;
    opt.export_normals = o.b("export_normals", true)?;
    opt.export_colors = o.b("export_colors", false)?;
    opt.export_materials = o.b("export_materials", true)?;
    opt.export_pbr_extensions = o.b("export_pbr_extensions", false)?;
    opt.export_triangulated_mesh = o.b("export_triangulated_mesh", false)?;
    opt.export_object_groups = o.b("export_object_groups", false)?;
    opt.export_material_groups = o.b("export_material_groups", false)?;
    opt.export_vertex_groups = o.b("export_vertex_groups", false)?;
    opt.export_smooth_groups = o.b("export_smooth_groups", false)?;
    opt.smooth_group_bitflags = o.b("smooth_group_bitflags", false)?;
    opt.path_mode = match o.choice("path_mode", "AUTO", &["AUTO", "ABSOLUTE", "RELATIVE", "MATCH", "STRIP", "COPY"])?.as_str() {
        "ABSOLUTE" => objx::PathMode::Absolute,
        "RELATIVE" => objx::PathMode::Relative,
        "MATCH" => objx::PathMode::Match,
        "STRIP" => objx::PathMode::Strip,
        "COPY" => objx::PathMode::Copy,
        _ => objx::PathMode::Auto,
    };
    let parents = scene.parents();
    let mut objs = Vec::new();
    for node in export_nodes(scene) {
        let mesh = node_mesh(scene, node)?;
        let materials = mesh.materials.clone();
        objs.push(objx::ExportObject { name: scene.node_name(node), mesh_name: mesh.name.clone(), matrix: object_matrix(scene, node, &parents), mesh, materials });
    }
    if objs.is_empty() {
        return Err("obj export: the scene has no mesh object".into());
    }
    let mats: Vec<objx::ExportMaterial> = scene.materials().iter().enumerate().map(|(i, m)| objx::ExportMaterial { name: scene.material_name(i), json: m.clone() }).collect();
    objx::export_obj(path, &objs, &mats, &opt)
}

fn save_ply(scene: &Scene, path: &Path, o: &Value) -> R<Vec<String>> {
    let o = Opts::new("ply export", o, &["forward_axis", "up_axis", "global_scale", "apply_modifiers", "export_selected_objects", "export_uv", "export_normals", "export_colors", "export_attributes", "export_triangulated_mesh", "ascii_format"])?;
    let mut opt = plyx::PlyExportOptions::default();
    opt.forward_axis = o.axis("forward_axis", 1)?;
    opt.up_axis = o.axis("up_axis", 2)?;
    opt.global_scale = o.f("global_scale", 1.0)?;
    opt.export_uv = o.b("export_uv", true)?;
    opt.export_normals = o.b("export_normals", false)?;
    opt.export_attributes = o.b("export_attributes", true)?;
    opt.export_triangulated_mesh = o.b("export_triangulated_mesh", false)?;
    opt.ascii_format = o.b("ascii_format", false)?;
    opt.export_colors = match o.choice("export_colors", "SRGB", COLORS)?.as_str() {
        "NONE" => plyx::ColorMode::None,
        "LINEAR" => plyx::ColorMode::Linear,
        _ => plyx::ColorMode::Srgb,
    };
    let parents = scene.parents();
    let mut objs = Vec::new();
    for node in export_nodes(scene) {
        objs.push(plyx::PlyExportObject { mesh: node_mesh(scene, node)?, matrix: object_matrix(scene, node, &parents) });
    }
    if objs.is_empty() {
        return Err("ply export: the scene has no mesh object".into());
    }
    plyx::export_ply(path, &objs, &opt)
}

fn save_bvh(scene: &Scene, path: &Path, o: &Value) -> R<Vec<String>> {
    let o = Opts::new("bvh export", o, &["armature", "global_scale", "frame_start", "frame_end", "rotate_mode", "root_transform_only", "sort_children_by_names"])?;
    let mut opt = bvh::BvhExportOptions::default();
    opt.global_scale = o.f("global_scale", 1.0)?;
    opt.frame_start = o.i("frame_start", 0)?;
    opt.frame_end = o.i("frame_end", 0)?;
    opt.rotate_mode = o.choice("rotate_mode", "NATIVE", &["NATIVE", "XYZ", "XZY", "YXZ", "YZX", "ZXY", "ZYX"])?;
    opt.root_transform_only = o.b("root_transform_only", false)?;
    opt.sort_children_by_names = o.b("sort_children_by_names", false)?;
    let name = o.s("armature", "")?;
    let root = if name.is_empty() {
        (0..scene.nodes().len()).find(|&i| scene.nodes()[i].get("extras").and_then(|e| e.get("hcsmith_armature")).is_some()).ok_or("bvh export: no armature of a BVH load; set options.armature to the root node name")?
    } else {
        (0..scene.nodes().len()).find(|&i| scene.node_name(i) == name).ok_or_else(|| format!("bvh export: no node {name:?}"))?
    };
    bvh::export_bvh(scene, root, path, &opt)
}

pub fn register() {
    formats::register(Format { ext: ".obj", doc: "Wavefront OBJ (Blender 5.2 port)", import: Some(import_obj), save: Some(save_obj) });
    formats::register(Format { ext: ".ply", doc: "Stanford PLY (Blender 5.2 port)", import: Some(import_ply), save: Some(save_ply) });
    formats::register(Format { ext: ".bvh", doc: "BVH motion (Blender 5.2 io_anim_bvh port)", import: Some(import_bvh), save: Some(save_bvh) });
}

#[cfg(test)]
mod tests {
    use hcsmith_core::ops::{Ctx, RunOptions, run_one};
    use serde_json::{Value, json};

    fn v_lines(p: &std::path::Path) -> Vec<String> {
        std::fs::read_to_string(p).unwrap().lines().filter(|l| l.starts_with("v ")).map(str::to_string).collect()
    }

    #[test]
    fn load_save_ops_keep_obj_topology_and_see_changes() {
        let dir = std::env::temp_dir().join(format!("hcsmith_scene_io_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        // Two quads that share an edge, with a UV seam on it: glTF splits the 2 shared vertices.
        let src = "o Seam\nv 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nv 2 0 0\nv 2 1 0\nvt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\nvt 0.5 0\nvt 0.5 1\nvt 1 0\nvt 1 1\nf 1/1 2/2 3/3 4/4\nf 2/5 5/7 6/8 3/6\n";
        std::fs::write(dir.join("in.obj"), src).unwrap();
        let mut reg = hcsmith_core::registry();
        crate::register(&mut reg);
        let mut ctx = Ctx::new(&dir);
        let mut run = |op: Value| {
            let r = run_one(&reg, &mut ctx, 0, &op, &RunOptions::default());
            assert_eq!(r["ok"], true, "{r}");
            r
        };
        run(json!({"op": "load", "path": "in.obj"}));
        run(json!({"op": "save", "path": "a.obj", "options": {"export_materials": false}}));
        let a = v_lines(&dir.join("a.obj"));
        assert_eq!(a.len(), 6, "{a:?}");
        // A transform of the vertices changes the glTF mesh: the save reads glTF again.
        run(json!({"op": "transform", "objects": "Seam", "move_m": [0, 0, 1]}));
        run(json!({"op": "save", "path": "b.obj", "options": {"export_materials": false}}));
        let b = v_lines(&dir.join("b.obj"));
        // OBJ axes are Y up: Z-up +1 is OBJ y + 1. The glTF mesh has the 2 seam vertices split (8 vertices).
        let y = |l: &String| l.split(' ').nth(2).unwrap().parse::<f32>().unwrap();
        assert_eq!(b.len(), 8, "{b:?}");
        assert!(b.iter().all(|l| y(l) >= 1.0) && a.iter().any(|l| y(l) == 0.0), "{a:?} {b:?}");
        // A node transform changes the object matrix: the save does not use the import values.
        run(json!({"op": "load", "path": "in.obj"}));
        run(json!({"op": "transform", "objects": "Seam", "move_m": [5, 0, 0], "apply": "node"}));
        run(json!({"op": "save", "path": "c.obj", "options": {"export_materials": false}}));
        let c = v_lines(&dir.join("c.obj"));
        assert_eq!(c.len(), 6, "{c:?}");
        assert!(c[0].starts_with("v 5.000000"), "{c:?}");
        let e = run_one(&reg, &mut ctx, 0, &json!({"op": "load", "path": "in.obj", "options": {"no_such": 1}}), &RunOptions::default());
        assert_eq!(e["ok"], false);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
