//! Native scene (`hcsmith._native.SceneData`): the core glTF `Scene` (Y-up) plus a cache of
//! topology meshes and stable ids for nodes and meshes. The Python layer (`hcsmith.types`) gives
//! it the bpy shape in Z-up, like the Blender glTF importer:
//!
//! - location (x, y, z)_glTF -> (x, -z, y); rotation (x, y, z, w)_glTF -> Quaternion((w, x, -z, y));
//!   scale (x, y, z)_glTF -> (x, z, y);
//! - mesh data: see `hcsmith_core::topomesh::from_gltf`.
//!
//! Unchanged meshes keep their glTF primitives, so a load and a save give the same data.

use crate::math::{mul_qt_qtqt, normalize_qt, quat_to_mat3};
use crate::native_mesh::{MeshData, Slot, SlotRef};
use hcsmith_core::ops::{Ctx, Registry, RunOptions};
use hcsmith_core::scene::Scene;
use hcsmith_core::topomesh::{from_gltf, ExportOptions};
use pyo3::exceptions::{PyKeyError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use serde_json::{json, Value};
use std::cell::RefCell;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::rc::Rc;

pub fn registry() -> Registry {
    #[allow(unused_mut)]
    let mut reg = hcsmith_core::registry();
    // Format and image crates (lanes M4-A, M4-B, M4-C).
    hcsmith_image::register(&mut reg);
    hcsmith_fbx::register(&mut reg);
    hcsmith_formats::register(&mut reg);
    #[cfg(feature = "cloth")]
    hcsmith_cloth::register(&mut reg);
    #[cfg(feature = "bake")]
    hcsmith_bake::register(&mut reg);
    #[cfg(feature = "sculpt")]
    hcsmith_sculpt::register(&mut reg);
    reg
}

thread_local! {
    static REGISTRY: Registry = registry();
}

fn rt<E: std::fmt::Display>(e: E) -> PyErr {
    PyRuntimeError::new_err(e.to_string())
}

const NODE_UID: &str = "__hcsmith_uid";

#[pyclass(name = "SceneData", module = "hcsmith._native", unsendable)]
pub struct SceneData {
    ctx: Ctx,
    /// The source file: bytes, the document after the load and the accessor count. A save with no
    /// change writes these bytes (byte-identical round trip).
    original: Option<(Vec<u8>, Value, usize)>,
    node_uids: Vec<u64>,
    mesh_uids: Vec<u64>,
    slots: HashMap<u64, SlotRef>,
    next_uid: u64,
    /// Node uid -> the node TRS keys at the load (`load_trs_of`). The mesh data of a glTF mesh is made at its
    /// first use (`mesh_slot`); Blender makes it at the import. A skinned mesh goes to the bind pose with the
    /// joint node TRS (`skin_joint_matrices`), so the import uses these values and not a later pose
    /// (`frame_set`, a pose write). See `with_load_trs`.
    load_trs: HashMap<u64, Value>,
    /// Mesh uids with colour layers whose glTF primitives a flush wrote: true = with all colour
    /// layers (`MEM_EXPORT`), false = with the options of a `save` (no colour layers). The other
    /// form writes them again (`flush`).
    doc_colors: HashMap<u64, bool>,
}

/// The glTF node keys of the node transform.
const TRS_KEYS: [&str; 4] = ["translation", "rotation", "scale", "matrix"];

/// The transform keys of a glTF node (a JSON object with only the keys that the node has).
fn load_trs_of(node: &Value) -> Value {
    let mut o = serde_json::Map::new();
    for k in TRS_KEYS {
        if let Some(v) = node.get(k) {
            o.insert(k.to_string(), v.clone());
        }
    }
    Value::Object(o)
}

/// The export options of the in-memory glTF document (`run_op`, `flush_meshes`):
/// all colour layers stay, so an op and a later mesh import see them.
const MEM_EXPORT: ExportOptions = ExportOptions { normals: true, texcoords: true, colors: true, morph: true, morph_normal: true, all_colors: true };

fn f32s(v: Option<&Value>, d: &[f32]) -> Vec<f32> {
    match v.and_then(|v| v.as_array()) {
        Some(a) if a.len() == d.len() => a.iter().zip(d).map(|(x, dd)| x.as_f64().map(|x| x as f32).unwrap_or(*dd)).collect(),
        _ => d.to_vec(),
    }
}

/// glTF TRS of a node in float32 (a `matrix` node is decomposed).
fn node_trs_gltf(scene: &Scene, i: usize) -> ([f32; 3], [f32; 4], [f32; 3]) {
    let n = &scene.nodes()[i];
    if n.get("matrix").is_some() {
        let (s, r, t) = scene.node_local(i).to_scale_rotation_translation();
        return ([t.x as f32, t.y as f32, t.z as f32], [r.x as f32, r.y as f32, r.z as f32, r.w as f32], [s.x as f32, s.y as f32, s.z as f32]);
    }
    let t = f32s(n.get("translation"), &[0.0, 0.0, 0.0]);
    let r = f32s(n.get("rotation"), &[0.0, 0.0, 0.0, 1.0]);
    let s = f32s(n.get("scale"), &[1.0, 1.0, 1.0]);
    ([t[0], t[1], t[2]], [r[0], r[1], r[2], r[3]], [s[0], s[1], s[2]])
}

/// Marker (node extras) of the armature node that hcsmith adds for a dummy importer root.
const IMPORT_ROOT: &str = "hcsmith_import_root";

/// Blender glTF importer (vnode.py): when the joints of a skin are scene roots, the importer makes an
/// armature object (the dummy root, named after the skin) that is the parent of the scene roots. hcsmith
/// adds it as the LAST node with a marker; `save_doc` takes it out again when it is unchanged, so an
/// unchanged load + save gives the same file.
fn insert_import_root(scene: &mut Scene) {
    let has_scene = scene.doc().get("scenes").and_then(|v| v.as_array()).map(|a| !a.is_empty()).unwrap_or(false);
    if !has_scene || scene.doc().get("skins").is_none() {
        return;
    }
    let vt = hcsmith_core::armature::gltf_io::compute_vtree(scene, &Default::default());
    if !vt.is_arma[vt.n] || vt.children[vt.n].is_empty() {
        return;
    }
    let n = scene.nodes().len();
    let kids: Vec<usize> = vt.children[vt.n].clone();
    let si = scene.doc().get("scene").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
    let roots: Vec<usize> = scene.doc()["scenes"][si].get("nodes").and_then(|v| v.as_array()).map(|a| a.iter().filter_map(|x| x.as_u64().map(|x| x as usize)).collect()).unwrap_or_default();
    let name = vt.arma_name[vt.n].clone();
    scene.array_mut("nodes").push(json!({"name": name, "children": kids, "extras": {IMPORT_ROOT: {"roots": roots, "children": kids}}}));
    let mut new_roots = Vec::new();
    let mut placed = false;
    for r in roots {
        if kids.contains(&r) {
            if !placed {
                new_roots.push(n);
                placed = true;
            }
        } else {
            new_roots.push(r);
        }
    }
    if !placed {
        new_roots.push(n);
    }
    scene.array_mut("scenes")[si]["nodes"] = json!(new_roots);
}

/// Save a scene; the unchanged import root node of `insert_import_root` is taken out (its children become
/// scene roots again). A changed one stays (the Blender exporter writes the armature node) without its marker.
fn save_doc(scene: &Scene, path: &Path) -> hcsmith_core::Result<()> {
    let n = scene.nodes().len();
    let rec = match n.checked_sub(1).and_then(|l| scene.nodes()[l].pointer(&format!("/extras/{IMPORT_ROOT}")).cloned()) {
        Some(r) => r,
        None => return scene.save(path),
    };
    let last = n - 1;
    let mut copy = scene.clone();
    let node = &scene.nodes()[last];
    let ids = |v: &Value| -> Vec<usize> { v.as_array().map(|a| a.iter().filter_map(|x| x.as_u64().map(|x| x as usize)).collect()).unwrap_or_default() };
    let children = node.get("children").map(ids).unwrap_or_default();
    let plain = node.as_object().map(|o| o.keys().all(|k| k == "name" || k == "children" || k == "extras")).unwrap_or(false)
        && node["extras"].as_object().map(|e| e.len() == 1).unwrap_or(false);
    let animated = scene.doc().get("animations").and_then(|v| v.as_array()).into_iter().flatten().any(|a| {
        a.get("channels").and_then(|c| c.as_array()).into_iter().flatten().any(|c| c.pointer("/target/node").and_then(|x| x.as_u64()) == Some(last as u64))
    });
    let si = scene.doc().get("scene").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
    if plain && !animated && children == ids(&rec["children"]) {
        let current = scene.doc()["scenes"][si].get("nodes").map(ids).unwrap_or_default();
        let recorded = ids(&rec["roots"]);
        let mut roots: Vec<usize> = recorded.iter().copied().filter(|r| children.contains(r) || current.contains(r)).collect();
        roots.extend(current.iter().copied().filter(|r| *r != last && !recorded.contains(r)));
        copy.array_mut("nodes").pop();
        copy.array_mut("scenes")[si]["nodes"] = json!(roots);
    } else {
        let nd = copy.array_mut("nodes")[last].as_object_mut().unwrap();
        let empty = nd.get_mut("extras").and_then(|e| e.as_object_mut()).map(|e| {
            e.remove(IMPORT_ROOT);
            e.is_empty()
        });
        if empty == Some(true) {
            nd.remove("extras");
        }
    }
    copy.save(path)
}

/// A camera or light node: the Blender glTF importer and exporter turn these nodes 90 degrees about X
/// (glTF cameras and lights look along -Z with +Y up in the node frame).
fn is_cam_light(n: &Value) -> bool {
    n.get("camera").is_some() || n.pointer("/extensions/KHR_lights_punctual").is_some()
}

const RX90: [f32; 4] = [std::f32::consts::FRAC_1_SQRT_2, std::f32::consts::FRAC_1_SQRT_2, 0.0, 0.0];
const RXM90: [f32; 4] = [std::f32::consts::FRAC_1_SQRT_2, -std::f32::consts::FRAC_1_SQRT_2, 0.0, 0.0];

/// (node is a camera or light, parent is a camera or light).
fn cam_light_flags(scene: &Scene, i: usize) -> (bool, bool) {
    let nodes = scene.nodes();
    let own = is_cam_light(&nodes[i]);
    let parent = scene.parents()[i].map(|p| is_cam_light(&nodes[p])).unwrap_or(false);
    (own, parent)
}

/// Z-up (Blender) TRS of a node: (location, quaternion w x y z, scale). Blender 5.2 glTF importer rule
/// (measured: testdata/render/camera_axis_oracle.py): a camera or light node gets `local @ Rx(90)` (the
/// scale Y and Z swap again); a child of such a node gets `Rx(-90) @ local`.
fn node_trs_zup(scene: &Scene, i: usize) -> ([f32; 3], [f32; 4], [f32; 3]) {
    let (t, r, s) = node_trs_gltf(scene, i);
    let (mut l, mut q, mut sc) = ([t[0], -t[2], t[1]], [r[3], r[0], -r[2], r[1]], [s[0], s[2], s[1]]);
    let (own, parent) = cam_light_flags(scene, i);
    if own {
        q = mul_qt_qtqt(&q, &RX90);
        sc = [sc[0], sc[2], sc[1]];
    }
    if parent {
        l = [l[0], l[2], -l[1]];
        q = mul_qt_qtqt(&RXM90, &q);
    }
    (l, q, sc)
}

/// `loc_quat_size_to_mat4` (float): column-major 4x4.
pub fn loc_quat_size_to_mat4(loc: [f32; 3], q: [f32; 4], size: [f32; 3]) -> [[f32; 4]; 4] {
    let mut qn = q;
    normalize_qt(&mut qn);
    let r = quat_to_mat3(&qn);
    [
        [r[0][0] * size[0], r[0][1] * size[0], r[0][2] * size[0], 0.0],
        [r[1][0] * size[1], r[1][1] * size[1], r[1][2] * size[1], 0.0],
        [r[2][0] * size[2], r[2][1] * size[2], r[2][2] * size[2], 0.0],
        [loc[0], loc[1], loc[2], 1.0],
    ]
}

/// `mul_m4_m4m4` (float): a @ b.
pub fn mul_m4(a: &[[f32; 4]; 4], b: &[[f32; 4]; 4]) -> [[f32; 4]; 4] {
    let mut r = [[0f32; 4]; 4];
    for j in 0..4 {
        for i in 0..4 {
            r[j][i] = b[j][0] * a[0][i] + b[j][1] * a[1][i] + b[j][2] * a[2][i] + b[j][3] * a[3][i];
        }
    }
    r
}

fn flat16(m: &[[f32; 4]; 4]) -> Vec<f32> {
    m.iter().flat_map(|c| c.iter().copied()).collect()
}

impl SceneData {
    fn from_scene(scene: Scene, base: &Path) -> SceneData {
        let mut ctx = Ctx::new(base);
        ctx.scene = scene;
        let mut s = SceneData { ctx, original: None, node_uids: vec![], mesh_uids: vec![], slots: HashMap::new(), next_uid: 1, load_trs: HashMap::new(), doc_colors: HashMap::new() };
        s.node_uids = (0..s.ctx.scene.nodes().len()).map(|_| s.fresh()).collect();
        s.mesh_uids = (0..s.ctx.scene.meshes().len()).map(|_| s.fresh()).collect();
        s
    }
    fn fresh(&mut self) -> u64 {
        let u = self.next_uid;
        self.next_uid += 1;
        u
    }
    fn node_index(&self, uid: u64) -> PyResult<usize> {
        self.node_uids.iter().position(|&u| u == uid).ok_or_else(|| PyKeyError::new_err(format!("object {uid} does not exist (removed)")))
    }
    fn scene(&self) -> &Scene {
        &self.ctx.scene
    }
    fn local_zup(&self, i: usize) -> [[f32; 4]; 4] {
        let (l, q, s) = node_trs_zup(self.scene(), i);
        loc_quat_size_to_mat4(l, q, s)
    }
    fn world_zup(&self, i: usize) -> [[f32; 4]; 4] {
        let parents = self.scene().parents();
        let mut chain = vec![i];
        let mut c = i;
        while let Some(p) = parents[c] {
            if chain.contains(&p) {
                break;
            }
            chain.push(p);
            c = p;
        }
        let mut m = self.local_zup(*chain.last().unwrap());
        for &n in chain.iter().rev().skip(1) {
            m = mul_m4(&m, &self.local_zup(n));
        }
        m
    }
    fn set_trs_zup(&mut self, i: usize, loc: Option<[f32; 3]>, quat: Option<[f32; 4]>, scale: Option<[f32; 3]>) {
        let (t, r, s) = node_trs_gltf(self.scene(), i);
        // The inverse of the camera and light correction of `node_trs_zup` (Blender exporter rule).
        let (own, parent) = cam_light_flags(self.scene(), i);
        let loc = loc.map(|l| if parent { [l[0], -l[2], l[1]] } else { l });
        let quat = quat.map(|q| {
            let q = if parent { mul_qt_qtqt(&RX90, &q) } else { q };
            if own { mul_qt_qtqt(&q, &RXM90) } else { q }
        });
        let scale = scale.map(|x| if own { [x[0], x[2], x[1]] } else { x });
        let t = loc.map(|l| [l[0], l[2], -l[1]]).unwrap_or(t);
        let r = quat.map(|q| [q[1], q[3], -q[2], q[0]]).unwrap_or(r);
        let s = scale.map(|x| [x[0], x[2], x[1]]).unwrap_or(s);
        let node = &mut self.ctx.scene.array_mut("nodes")[i];
        let o = node.as_object_mut().unwrap();
        o.remove("matrix");
        o.insert("translation".into(), json!(t.map(|x| x as f64)));
        o.insert("rotation".into(), json!(r.map(|x| x as f64)));
        o.insert("scale".into(), json!(s.map(|x| x as f64)));
    }
    /// The cached topology mesh of glTF mesh `mi` (import at first use, with the node TRS of the load).
    fn mesh_slot(&mut self, mi: usize) -> PyResult<SlotRef> {
        let uid = self.mesh_uids[mi];
        if let Some(s) = self.slots.get(&uid) {
            return Ok(s.clone());
        }
        let m = self.import_mesh(mi)?;
        let s = Rc::new(RefCell::new(Slot { mesh: m, dirty: false, uid }));
        self.slots.insert(uid, s.clone());
        Ok(s)
    }
    /// Write changed meshes into the glTF document. A skinned mesh also gets its skin attributes,
    /// and its skin is written again (lane M5-B2, `native_armature::export_meshes`). A mesh with
    /// colour layers that the last flush wrote in the other colour form is written again.
    fn flush(&mut self, opt: &ExportOptions) -> PyResult<()> {
        let full = opt.colors && opt.all_colors;
        let again = |uid: &u64| self.doc_colors.get(uid) == Some(&!full);
        let dirty: Vec<(usize, SlotRef)> = self.mesh_uids.iter().enumerate().filter_map(|(mi, uid)| self.slots.get(uid).filter(|s| s.borrow().dirty || again(uid)).map(|s| (mi, s.clone()))).collect();
        if dirty.is_empty() {
            return Ok(());
        }
        let (prims, skins) = {
            let refs: Vec<_> = dirty.iter().map(|(mi, s)| (*mi, s.borrow())).collect();
            let meshes: Vec<(usize, &hcsmith_core::topomesh::TopoMesh)> = refs.iter().map(|(mi, r)| (*mi, &r.mesh)).collect();
            crate::native_armature::export_meshes(self, &meshes, opt, false)?
        };
        for ((mi, s), (_, p)) in dirty.iter().zip(prims) {
            let mut s = s.borrow_mut();
            self.ctx.scene.write_mesh(*mi, &p).map_err(rt)?;
            hcsmith_core::shapekeys::write_mesh_json(&mut self.ctx.scene.array_mut("meshes")[*mi], &s.mesh, opt.morph);
            let name = s.mesh.name.clone();
            self.ctx.scene.array_mut("meshes")[*mi]["name"] = json!(name);
            s.dirty = false;
            if s.mesh.color_layers.is_empty() {
                self.doc_colors.remove(&s.uid);
            } else {
                self.doc_colors.insert(s.uid, full);
            }
        }
        let mis: Vec<usize> = dirty.iter().map(|d| d.0).collect();
        crate::native_armature::apply_skins(self, &skins, &mis)
    }
    /// A copy of the scene for the file when a mesh with vertex groups, a child of an armature
    /// object, has no skin: the copy gets the new skin (Blender export of an Armature modifier).
    /// None when no mesh gets a new skin. The in-memory scene does not change.
    fn new_skin_copy(&self, opt: &ExportOptions) -> PyResult<Option<Scene>> {
        let cand: Vec<(usize, SlotRef)> = self
            .mesh_uids
            .iter()
            .enumerate()
            .filter_map(|(mi, uid)| self.slots.get(uid).filter(|s| !s.borrow().mesh.vertex_groups.is_empty()).map(|s| (mi, s.clone())))
            .filter(|(mi, _)| (0..self.scene().nodes().len()).any(|n| self.scene().node_mesh(n) == Some(*mi) && self.scene().nodes()[n].get("skin").is_none()))
            .collect();
        if cand.is_empty() {
            return Ok(None);
        }
        let refs: Vec<_> = cand.iter().map(|(mi, s)| (*mi, s.borrow())).collect();
        let meshes: Vec<(usize, &hcsmith_core::topomesh::TopoMesh)> = refs.iter().map(|(mi, r)| (*mi, &r.mesh)).collect();
        let (prims, mut skins) = crate::native_armature::export_meshes(self, &meshes, opt, true)?;
        skins.skins.retain(|e| e.skin.is_none());
        if skins.skins.is_empty() {
            return Ok(None);
        }
        let mut copy = self.ctx.scene.clone();
        let new_mis: std::collections::HashSet<usize> = skins.skins.iter().flat_map(|e| e.nodes.iter().filter_map(|&n| copy.node_mesh(n))).collect();
        for ((mi, s), (_, p)) in refs.iter().zip(prims) {
            if new_mis.contains(mi) {
                copy.write_mesh(*mi, &p).map_err(rt)?;
                hcsmith_core::shapekeys::write_mesh_json(&mut copy.array_mut("meshes")[*mi], &s.mesh, opt.morph);
            }
        }
        let mis: Vec<usize> = new_mis.into_iter().collect();
        crate::native_armature::apply_skins_copy(&mut copy, &skins, &mis)?;
        Ok(Some(copy))
    }
    fn stamp(&mut self) {
        let nu = self.node_uids.clone();
        for (i, n) in self.ctx.scene.array_mut("nodes").iter_mut().enumerate() {
            set_extra(n, NODE_UID, json!(nu[i]));
        }
        let mu = self.mesh_uids.clone();
        for (i, m) in self.ctx.scene.array_mut("meshes").iter_mut().enumerate() {
            set_extra(m, NODE_UID, json!(mu[i]));
        }
    }
    /// Read the stamps back after a structural change and remove them.
    fn unstamp(&mut self) {
        let mut nu = Vec::new();
        let mut fresh = self.next_uid;
        for n in self.ctx.scene.array_mut("nodes").iter_mut() {
            let u = take_extra(n, NODE_UID).and_then(|v| v.as_u64());
            nu.push(u);
        }
        let mut seen = std::collections::HashSet::new();
        self.node_uids = nu
            .into_iter()
            .map(|u| match u {
                Some(u) if seen.insert(u) => u,
                _ => {
                    fresh += 1;
                    fresh - 1
                }
            })
            .collect();
        let mut mu = Vec::new();
        for m in self.ctx.scene.array_mut("meshes").iter_mut() {
            mu.push(take_extra(m, NODE_UID).and_then(|v| v.as_u64()));
        }
        let mut seen = std::collections::HashSet::new();
        self.mesh_uids = mu
            .into_iter()
            .map(|u| match u {
                Some(u) if seen.insert(u) => u,
                _ => {
                    fresh += 1;
                    fresh - 1
                }
            })
            .collect();
        self.next_uid = fresh;
        let live: std::collections::HashSet<u64> = self.mesh_uids.iter().copied().collect();
        self.slots.retain(|u, _| live.contains(u));
    }
}

fn set_extra(v: &mut Value, k: &str, x: Value) {
    let o = v.as_object_mut().unwrap();
    let e = o.entry("extras").or_insert_with(|| json!({}));
    if !e.is_object() {
        *e = json!({});
    }
    e.as_object_mut().unwrap().insert(k.into(), x);
}
fn take_extra(v: &mut Value, k: &str) -> Option<Value> {
    let o = v.as_object_mut()?;
    let e = o.get_mut("extras")?.as_object_mut()?;
    let r = e.remove(k);
    if e.is_empty() {
        o.remove("extras");
    }
    r
}

#[pymethods]
impl SceneData {
    #[new]
    fn py_new() -> SceneData {
        SceneData::from_scene(Scene::new(), &std::env::current_dir().unwrap_or_default())
    }
    /// Load a .glb or .gltf file.
    #[staticmethod]
    fn load(path: PathBuf) -> PyResult<SceneData> {
        let mut s = Scene::load(&path).map_err(rt)?;
        insert_import_root(&mut s);
        let base = path.parent().map(|p| p.to_path_buf()).unwrap_or_default();
        let mut sd = SceneData::from_scene(s, &base);
        sd.record_load_trs(0);
        if let Ok(bytes) = std::fs::read(&path) {
            sd.original = Some((bytes, sd.scene().doc().clone(), sd.scene().data.accessors.len()));
        }
        Ok(sd)
    }
    /// True when the document is equal to the loaded file (nothing changed).
    #[getter]
    fn unchanged(&self) -> bool {
        self.is_unchanged()
    }
    /// Append the objects of another file (glTF import into this scene). Returns new node uids.
    fn import_file(&mut self, path: PathBuf) -> PyResult<Vec<u64>> {
        // Relative paths are relative to the current folder (ops resolve them from the scene base).
        let path = if path.is_absolute() { path } else { std::env::current_dir().map_err(rt)?.join(path) };
        let n0 = self.node_uids.len();
        if self.scene().nodes().is_empty() && self.scene().meshes().is_empty() {
            let mut s = Scene::load(&path).map_err(rt)?;
            insert_import_root(&mut s);
            self.ctx.scene = s;
            self.ctx.base = path.parent().map(|p| p.to_path_buf()).unwrap_or_default();
            self.slots.clear();
            self.node_uids = (0..self.scene().nodes().len()).map(|_| 0).collect();
            for i in 0..self.node_uids.len() {
                self.node_uids[i] = self.fresh();
            }
            self.mesh_uids = (0..self.scene().meshes().len()).map(|_| 0).collect();
            for i in 0..self.mesh_uids.len() {
                self.mesh_uids[i] = self.fresh();
            }
            self.load_trs.clear();
            self.record_load_trs(0);
            return Ok(self.node_uids[n0..].to_vec());
        }
        let p = path.to_string_lossy().to_string();
        self.run_op(&json!({"op": "append", "path": p}).to_string())?;
        // The appended nodes come after the old nodes (op `append`).
        self.record_load_trs(n0);
        Ok(self.node_uids[n0..].to_vec())
    }
    /// Save the scene. Changed meshes go through the Blender exporter rules (`to_gltf`).
    /// `objects`: only these node uids (and their meshes). `materials=False`: no materials.
    #[pyo3(signature = (path, normals=true, texcoords=true, colors=false, materials=true, objects=None, morph=true, morph_normal=true))]
    #[allow(clippy::too_many_arguments)]
    fn save(&mut self, path: PathBuf, normals: bool, texcoords: bool, colors: bool, materials: bool, objects: Option<Vec<u64>>, morph: bool, morph_normal: bool) -> PyResult<()> {
        let opt = ExportOptions { normals, texcoords, colors, morph, morph_normal, all_colors: false };
        let simple = normals && texcoords && !colors && materials && objects.is_none() && morph && morph_normal;
        if simple {
            self.flush(&opt)?;
            let same_kind = |a: &Path, b: &Path| a.extension().map(|e| e.to_ascii_lowercase()) == b.extension().map(|e| e.to_ascii_lowercase());
            if self.is_unchanged() && self.scene().source.as_deref().map(|src| same_kind(src, &path)).unwrap_or(false) {
                let bytes = &self.original.as_ref().unwrap().0;
                return std::fs::write(&path, bytes).map_err(rt);
            }
            // The file gets the rest TRS of the joints of written skins; the scene keeps the pose.
            let undo = crate::native_armature::rest_trs_begin(self)?;
            let copy = self.new_skin_copy(&opt);
            let r = match copy {
                Ok(Some(c)) => save_doc(&c, &path).map_err(rt),
                Ok(None) => save_doc(&self.ctx.scene, &path).map_err(rt),
                Err(e) => Err(e),
            };
            crate::native_armature::rest_trs_end(self, undo);
            return r;
        }
        // Export with options: write every exported mesh with the options, on a copy.
        let mut copy = self.ctx.scene.clone();
        let keep: Option<std::collections::HashSet<usize>> = match &objects {
            Some(uids) => Some(uids.iter().map(|&u| self.node_index(u)).collect::<PyResult<_>>()?),
            None => None,
        };
        let mut used_slots: Vec<(usize, SlotRef)> = Vec::new();
        for mi in 0..self.mesh_uids.len() {
            let used = (0..copy.nodes().len()).any(|n| copy.node_mesh(n) == Some(mi) && keep.as_ref().map(|k| k.contains(&n)).unwrap_or(true));
            if used {
                used_slots.push((mi, self.mesh_slot(mi)?));
            }
        }
        let refs: Vec<_> = used_slots.iter().map(|(mi, s)| (*mi, s.borrow())).collect();
        let meshes: Vec<(usize, &hcsmith_core::topomesh::TopoMesh)> = refs.iter().map(|(mi, r)| (*mi, &r.mesh)).collect();
        let (all_prims, skins) = crate::native_armature::export_meshes(self, &meshes, &opt, true)?;
        for ((mi, s), (_, mut prims)) in refs.iter().zip(all_prims) {
            if !materials {
                prims.iter_mut().for_each(|p| p.material = None);
            }
            copy.write_mesh(*mi, &prims).map_err(rt)?;
            hcsmith_core::shapekeys::write_mesh_json(&mut copy.array_mut("meshes")[*mi], &s.mesh, opt.morph);
        }
        let mis: Vec<usize> = refs.iter().map(|r| r.0).collect();
        crate::native_armature::apply_skins_copy(&mut copy, &skins, &mis)?;
        if let Some(k) = &keep {
            let rm: Vec<usize> = (0..copy.nodes().len()).filter(|n| !k.contains(n)).collect();
            copy.remove_nodes(&rm).map_err(rt)?;
        }
        if !materials {
            for m in copy.array_mut("meshes").iter_mut() {
                for p in m.get_mut("primitives").and_then(|v| v.as_array_mut()).into_iter().flatten() {
                    p.as_object_mut().map(|o| o.remove("material"));
                }
            }
            copy.drop_unused_materials();
        }
        copy.drop_unused_meshes();
        save_doc(&copy, &path).map_err(rt)
    }
    #[getter]
    fn source(&self) -> Option<String> {
        self.scene().source.as_ref().map(|p| p.to_string_lossy().to_string())
    }
    // ---- objects (nodes)
    fn node_uids(&self) -> Vec<u64> {
        self.node_uids.clone()
    }
    /// Root nodes of the active glTF scene, in order (uids).
    fn scene_roots(&self) -> Vec<u64> {
        let si = self.scene().doc().get("scene").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
        let roots: Vec<usize> = self.scene().doc().get("scenes").and_then(|v| v.get(si)).and_then(|s| s.get("nodes")).and_then(|v| v.as_array()).map(|a| a.iter().filter_map(|x| x.as_u64().map(|x| x as usize)).collect()).unwrap_or_default();
        roots.into_iter().filter_map(|i| self.node_uids.get(i).copied()).collect()
    }
    /// Object order of `scene.objects`: depth-first from the scene roots (the creation order of
    /// the Blender importer), then nodes that no scene root reaches, in node order.
    fn object_order(&self) -> Vec<u64> {
        let n = self.scene().nodes().len();
        let si = self.scene().doc().get("scene").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
        let roots: Vec<usize> = self.scene().doc().get("scenes").and_then(|v| v.get(si)).and_then(|s| s.get("nodes")).and_then(|v| v.as_array()).map(|a| a.iter().filter_map(|x| x.as_u64().map(|x| x as usize)).collect()).unwrap_or_default();
        let mut seen = vec![false; n];
        let mut out = Vec::with_capacity(n);
        fn visit(s: &Scene, i: usize, seen: &mut Vec<bool>, out: &mut Vec<usize>) {
            if i >= seen.len() || seen[i] {
                return;
            }
            seen[i] = true;
            out.push(i);
            let kids: Vec<usize> = s.nodes()[i].get("children").and_then(|v| v.as_array()).map(|a| a.iter().filter_map(|x| x.as_u64().map(|x| x as usize)).collect()).unwrap_or_default();
            for k in kids {
                visit(s, k, seen, out);
            }
        }
        for r in roots {
            visit(self.scene(), r, &mut seen, &mut out);
        }
        for i in 0..n {
            if !seen[i] {
                out.push(i);
            }
        }
        out.into_iter().map(|i| self.node_uids[i]).collect()
    }
    fn node_exists(&self, uid: u64) -> bool {
        self.node_uids.contains(&uid)
    }
    fn node_name(&self, uid: u64) -> PyResult<String> {
        let i = self.node_index(uid)?;
        Ok(self.scene().node_name(i))
    }
    fn set_node_name(&mut self, uid: u64, name: &str) -> PyResult<()> {
        let i = self.node_index(uid)?;
        self.ctx.scene.array_mut("nodes")[i]["name"] = json!(name);
        Ok(())
    }
    fn node_parent(&self, uid: u64) -> PyResult<Option<u64>> {
        let i = self.node_index(uid)?;
        Ok(self.scene().parents()[i].map(|p| self.node_uids[p]))
    }
    fn node_children(&self, uid: u64) -> PyResult<Vec<u64>> {
        let i = self.node_index(uid)?;
        let n = &self.scene().nodes()[i];
        Ok(n.get("children").and_then(|v| v.as_array()).map(|a| a.iter().filter_map(|x| x.as_u64()).filter_map(|c| self.node_uids.get(c as usize).copied()).collect()).unwrap_or_default())
    }
    /// Object type: 'MESH', 'ARMATURE' (a skin joint root is not detected yet), 'CAMERA', 'LIGHT' or 'EMPTY'.
    fn node_type(&self, uid: u64) -> PyResult<&'static str> {
        let i = self.node_index(uid)?;
        let n = &self.scene().nodes()[i];
        Ok(if n.get("mesh").is_some() {
            "MESH"
        } else if n.get("camera").is_some() {
            "CAMERA"
        } else if n.get("extensions").and_then(|e| e.get("KHR_lights_punctual")).is_some() {
            "LIGHT"
        } else {
            "EMPTY"
        })
    }
    fn node_extras(&self, uid: u64) -> PyResult<String> {
        let i = self.node_index(uid)?;
        Ok(self.scene().nodes()[i].get("extras").cloned().unwrap_or(json!({})).to_string())
    }
    fn set_node_extras(&mut self, uid: u64, extras: &str) -> PyResult<()> {
        let i = self.node_index(uid)?;
        let v: Value = serde_json::from_str(extras).map_err(|e| PyValueError::new_err(e.to_string()))?;
        let o = self.ctx.scene.array_mut("nodes")[i].as_object_mut().unwrap();
        if v.as_object().map(|m| m.is_empty()).unwrap_or(true) {
            o.remove("extras");
        } else {
            o.insert("extras".into(), v);
        }
        Ok(())
    }
    /// Values for the Python owner callbacks: location, rotation_quaternion, scale, matrix_local
    /// and matrix_world (16 floats, column major), Z-up.
    fn node_get(&self, uid: u64, key: &str) -> PyResult<Vec<f32>> {
        let i = self.node_index(uid)?;
        let (l, q, s) = node_trs_zup(self.scene(), i);
        Ok(match key {
            "location" => l.to_vec(),
            "rotation_quaternion" => q.to_vec(),
            "scale" => s.to_vec(),
            "matrix_basis" | "matrix_local" => flat16(&self.local_zup(i)),
            "matrix_world" => flat16(&self.world_zup(i)),
            _ => return Err(PyKeyError::new_err(format!("unknown object key '{key}'"))),
        })
    }
    fn node_set(&mut self, uid: u64, key: &str, v: Vec<f32>) -> PyResult<()> {
        let i = self.node_index(uid)?;
        match key {
            "location" if v.len() == 3 => self.set_trs_zup(i, Some([v[0], v[1], v[2]]), None, None),
            "rotation_quaternion" if v.len() == 4 => self.set_trs_zup(i, None, Some([v[0], v[1], v[2], v[3]]), None),
            "scale" if v.len() == 3 => self.set_trs_zup(i, None, None, Some([v[0], v[1], v[2]])),
            _ => return Err(PyKeyError::new_err(format!("cannot set object key '{key}' with {} values", v.len()))),
        }
        Ok(())
    }
    /// Set the parent (or None). The world matrix is not kept (like `obj.parent = p` in bpy
    /// with an identity parent inverse).
    fn set_node_parent(&mut self, uid: u64, parent: Option<u64>) -> PyResult<()> {
        let i = self.node_index(uid)?;
        let p = parent.map(|p| self.node_index(p)).transpose()?;
        let si = self.scene().doc().get("scene").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
        // Remove from old parent or scene roots.
        for n in self.ctx.scene.array_mut("nodes").iter_mut() {
            if let Some(c) = n.get_mut("children").and_then(|v| v.as_array_mut()) {
                c.retain(|x| x.as_u64() != Some(i as u64));
            }
            if n.get("children").and_then(|v| v.as_array()).map(|a| a.is_empty()).unwrap_or(false) {
                n.as_object_mut().unwrap().remove("children");
            }
        }
        if let Some(sc) = self.ctx.scene.array_mut("scenes").get_mut(si) {
            if let Some(r) = sc.get_mut("nodes").and_then(|v| v.as_array_mut()) {
                r.retain(|x| x.as_u64() != Some(i as u64));
            }
        }
        match p {
            Some(p) => {
                let n = &mut self.ctx.scene.array_mut("nodes")[p];
                let o = n.as_object_mut().unwrap();
                o.entry("children").or_insert_with(|| json!([])).as_array_mut().unwrap().push(json!(i));
            }
            None => {
                let sc = &mut self.ctx.scene.array_mut("scenes")[si];
                sc.as_object_mut().unwrap().entry("nodes").or_insert_with(|| json!([])).as_array_mut().unwrap().push(json!(i));
            }
        }
        Ok(())
    }
    /// Mesh data of an object (shared between objects that use the same glTF mesh).
    fn node_mesh(&mut self, uid: u64) -> PyResult<Option<MeshData>> {
        let i = self.node_index(uid)?;
        match self.scene().node_mesh(i) {
            Some(mi) => Ok(Some(MeshData { slot: self.mesh_slot(mi)? })),
            None => Ok(None),
        }
    }
    /// Number of objects that use the mesh of this object.
    fn node_mesh_users(&self, uid: u64) -> PyResult<usize> {
        let i = self.node_index(uid)?;
        Ok(self.scene().node_mesh(i).map(|m| self.scene().mesh_users(m)).unwrap_or(0))
    }
    /// Link a mesh to an object (a mesh that is not in the scene gets a new glTF mesh).
    fn set_node_mesh(&mut self, uid: u64, mesh: Option<PyRef<'_, MeshData>>) -> PyResult<()> {
        let i = self.node_index(uid)?;
        match mesh {
            None => {
                self.ctx.scene.array_mut("nodes")[i].as_object_mut().unwrap().remove("mesh");
            }
            Some(md) => {
                let mi = self.link_mesh(&md)?;
                self.ctx.scene.array_mut("nodes")[i]["mesh"] = json!(mi);
            }
        }
        Ok(())
    }
    /// Add a new object (with `mesh` or empty). Returns its uid.
    #[pyo3(signature = (name, mesh=None))]
    fn new_object(&mut self, name: &str, mesh: Option<PyRef<'_, MeshData>>) -> PyResult<u64> {
        let name = self.scene().unique_node_name(name);
        let ni = self.ctx.scene.add_object(&name, &[]).map_err(rt)?;
        // add_object made an empty mesh: remove the link and the mesh.
        let mi = self.scene().node_mesh(ni).unwrap();
        self.ctx.scene.array_mut("nodes")[ni].as_object_mut().unwrap().remove("mesh");
        self.ctx.scene.array_mut("meshes").remove(mi);
        let u = self.fresh();
        self.node_uids.push(u);
        if let Some(md) = mesh {
            let mi = self.link_mesh(&md)?;
            self.ctx.scene.array_mut("nodes")[ni]["mesh"] = json!(mi);
        }
        Ok(u)
    }
    /// Remove objects (their children go to the parent). Meshes with no user go away. A changed
    /// Python mesh is not written here: its slot keeps the data under its uid (`stamp`), and the
    /// next flush writes it if a node still uses it.
    fn remove_objects(&mut self, uids: Vec<u64>) -> PyResult<()> {
        let idx: Vec<usize> = uids.iter().map(|&u| self.node_index(u)).collect::<PyResult<_>>()?;
        self.stamp();
        let r = self.ctx.scene.remove_nodes(&idx).map_err(rt);
        self.ctx.scene.drop_unused_meshes();
        self.unstamp();
        r
    }
    // ---- meshes
    fn mesh_count(&self) -> usize {
        self.mesh_uids.len()
    }
    fn mesh_at(&mut self, mi: usize) -> PyResult<MeshData> {
        if mi >= self.mesh_uids.len() {
            return Err(PyKeyError::new_err("mesh index out of range"));
        }
        Ok(MeshData { slot: self.mesh_slot(mi)? })
    }
    // ---- materials
    fn material_count(&self) -> usize {
        self.scene().materials().len()
    }
    fn material_json(&self, i: usize) -> PyResult<String> {
        self.scene().materials().get(i).map(|m| m.to_string()).ok_or_else(|| PyKeyError::new_err("material index out of range"))
    }
    fn set_material_json(&mut self, i: usize, js: &str) -> PyResult<()> {
        let v: Value = serde_json::from_str(js).map_err(|e| PyValueError::new_err(e.to_string()))?;
        let mats = self.ctx.scene.array_mut("materials");
        let m = mats.get_mut(i).ok_or_else(|| PyKeyError::new_err("material index out of range"))?;
        *m = v;
        Ok(())
    }
    // ---- glTF document and images (lane M4-A: hcsmith.image, hcsmith._material)
    /// The glTF document JSON (without accessors, bufferViews and buffers).
    fn gltf_json(&self) -> String {
        self.scene().doc().to_string()
    }
    /// Number of glTF images.
    fn image_count(&self) -> usize {
        self.scene().data.images.len()
    }
    /// The encoded bytes of glTF image `i` (None when the external file was missing on load).
    fn image_data<'py>(&self, py: Python<'py>, i: usize) -> PyResult<Option<Bound<'py, pyo3::types::PyBytes>>> {
        let im = self.scene().data.images.get(i).ok_or_else(|| PyKeyError::new_err("image index out of range"))?;
        if im.missing_uri.is_some() || im.bytes.is_empty() {
            return Ok(None);
        }
        Ok(Some(pyo3::types::PyBytes::new(py, &im.bytes)))
    }
    /// Replace the bytes of glTF image `i` (a changed or packed image). The scene is then changed.
    fn set_image_data(&mut self, i: usize, mime: &str, data: &[u8]) -> PyResult<()> {
        let im = self.ctx.scene.data.images.get_mut(i).ok_or_else(|| PyKeyError::new_err("image index out of range"))?;
        im.mime = mime.to_string();
        im.bytes = data.to_vec();
        im.missing_uri = None;
        self.original = None;
        Ok(())
    }
    /// Add a name to the root `extensionsUsed` list, and to `extensionsRequired` when
    /// `required` is true (when it is not there).
    #[pyo3(signature = (name, required = false))]
    fn add_extension_used(&mut self, name: &str, required: bool) {
        let keys: &[&str] = if required { &["extensionsUsed", "extensionsRequired"] } else { &["extensionsUsed"] };
        for key in keys {
            let list = self.ctx.scene.array_mut(key);
            if !list.iter().any(|v| v.as_str() == Some(name)) {
                list.push(json!(name));
            }
        }
    }
    /// Add a glTF image with these encoded bytes. Returns the image index.
    fn add_image(&mut self, name: &str, data: &[u8]) -> usize {
        let mime = hcsmith_core::gltf::sniff_mime(data).to_string();
        self.ctx.scene.data.images.push(hcsmith_core::gltf::Image { mime, bytes: data.to_vec(), missing_uri: None });
        let imgs = self.ctx.scene.array_mut("images");
        imgs.push(json!({ "name": name }));
        imgs.len() - 1
    }
    /// Add a texture of image `source` with the sampler `sampler` (a JSON object, or "" for no
    /// sampler). Samplers are shared by value, like the Blender exporter. A WebP image goes in
    /// `EXT_texture_webp` with no fallback (the Blender exporter defaults), and the extension is
    /// then used and required. Returns the texture index.
    fn add_texture_ref(&mut self, source: usize, sampler: &str) -> PyResult<usize> {
        let webp = self.scene().data.images.get(source).ok_or_else(|| PyKeyError::new_err("image index out of range"))?.mime == "image/webp";
        let mut tex = if webp { json!({ "extensions": { "EXT_texture_webp": { "source": source } } }) } else { json!({ "source": source }) };
        if webp {
            for key in ["extensionsUsed", "extensionsRequired"] {
                let list = self.ctx.scene.array_mut(key);
                if !list.iter().any(|v| v.as_str() == Some("EXT_texture_webp")) {
                    list.push(json!("EXT_texture_webp"));
                }
            }
        }
        if !sampler.is_empty() {
            let smp: Value = serde_json::from_str(sampler).map_err(|e| PyValueError::new_err(e.to_string()))?;
            let list = self.ctx.scene.array_mut("samplers");
            let si = match list.iter().position(|s| *s == smp) {
                Some(si) => si,
                None => {
                    list.push(smp);
                    list.len() - 1
                }
            };
            tex["sampler"] = json!(si);
        }
        let list = self.ctx.scene.array_mut("textures");
        list.push(tex);
        Ok(list.len() - 1)
    }
    fn add_material(&mut self, name: &str) -> usize {
        self.ctx.scene.add_material(json!({"name": name, "pbrMetallicRoughness": {"baseColorFactor": [0.8, 0.8, 0.8, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.5}}))
    }
    // ---- ops
    /// Run one hcsmith op (JSON object with "op" and parameters). Returns the result JSON.
    fn run_op(&mut self, op_json: &str) -> PyResult<String> {
        let opv: Value = serde_json::from_str(op_json).map_err(|e| PyValueError::new_err(e.to_string()))?;
        self.flush(&MEM_EXPORT)?;
        let before: Vec<String> = self.scene().meshes().iter().map(|m| m.get("primitives").map(|p| p.to_string()).unwrap_or_default()).collect();
        self.stamp();
        let r = REGISTRY.with(|reg| hcsmith_core::ops::run_one(reg, &mut self.ctx, 0, &opv, &RunOptions::default()));
        // Map old mesh uids to their primitives before the op.
        let old: HashMap<u64, String> = self.mesh_uids.iter().copied().zip(before).collect();
        self.unstamp();
        // Meshes whose primitives changed: import again into the same slot.
        for (mi, uid) in self.mesh_uids.clone().into_iter().enumerate() {
            let Some(slot) = self.slots.get(&uid).cloned() else { continue };
            let now = self.scene().meshes()[mi].get("primitives").map(|p| p.to_string()).unwrap_or_default();
            if old.get(&uid) != Some(&now) {
                let m = self.import_mesh(mi)?;
                let mut s = slot.borrow_mut();
                s.mesh = m;
                s.dirty = false;
                self.doc_colors.remove(&uid);
            }
        }
        let ok = r.get("ok").and_then(|v| v.as_bool()).unwrap_or(true);
        if !ok {
            let msg = r.get("error").and_then(|v| v.as_str()).map(|s| s.to_string()).unwrap_or_else(|| r.to_string());
            return Err(PyRuntimeError::new_err(msg));
        }
        Ok(r.to_string())
    }
    /// The op list as JSON (name, group, doc, params).
    #[staticmethod]
    fn ops_json() -> String {
        REGISTRY.with(|reg| {
            Value::Array(
                reg.ops
                    .iter()
                    .map(|o| {
                        let params: Vec<Value> = o.params.iter().map(|p| json!({"name": p.name, "type": p.ty.name(), "doc": p.doc, "default": p.default, "required": p.default.is_none(), "choices": p.choices})).collect();
                        json!({"name": o.name, "group": o.group, "doc": o.doc, "params": params, "schema": hcsmith_core::spec::op_schema(o)})
                    })
                    .collect(),
            )
            .to_string()
        })
    }
}

/// Access for the lane native files (native_armature.rs, native_action.rs, ...): the core scene,
/// node indices and uids, and new nodes.
impl SceneData {
    /// The core scene. Call `flush_meshes` first when the glTF mesh data must be current.
    pub fn core_scene(&self) -> &Scene {
        &self.ctx.scene
    }
    /// The core scene, mutable. A lane that adds or removes nodes must use `push_node`.
    pub fn core_scene_mut(&mut self) -> &mut Scene {
        &mut self.ctx.scene
    }
    /// Write the changed Python meshes into the glTF document (with all colour layers, `MEM_EXPORT`).
    pub fn flush_meshes(&mut self) -> PyResult<()> {
        self.flush(&MEM_EXPORT)
    }
    /// The node index of an object uid.
    /// The Blender (Z-up) TRS of node `i`, with the camera and light axis correction.
    pub fn node_trs_blender(&self, i: usize) -> ([f32; 3], [f32; 4], [f32; 3]) {
        node_trs_zup(self.scene(), i)
    }
    /// Set the Blender (Z-up) TRS of node `i` (the inverse of `node_trs_blender`).
    pub fn set_node_trs_blender(&mut self, i: usize, l: [f32; 3], q: [f32; 4], s: [f32; 3]) {
        self.set_trs_zup(i, Some(l), Some(q), Some(s));
    }
    pub fn node_of(&self, uid: u64) -> PyResult<usize> {
        self.node_index(uid)
    }
    /// Run `f` on the scene with the node TRS of the load (`load_trs`) in the nodes that have other values now
    /// (a pose of `frame_set`). Then the current node values come back. Nodes without a load record (made after
    /// the load) keep their current values. Use it for the glTF mesh import (`from_gltf`): Blender makes the mesh
    /// data at the import, before a pose can change the joint nodes.
    pub fn with_load_trs<R>(&mut self, f: impl FnOnce(&Scene) -> R) -> R {
        let mut swap = self.load_trs_nodes();
        if swap.is_empty() {
            return f(&self.ctx.scene);
        }
        for (i, n) in swap.iter_mut() {
            std::mem::swap(&mut self.ctx.scene.array_mut("nodes")[*i], n);
        }
        let r = f(&self.ctx.scene);
        for (i, n) in swap {
            self.ctx.scene.array_mut("nodes")[i] = n;
        }
        r
    }
    /// A copy of the scene with the node TRS of the load (see `with_load_trs`), or None when no node has other
    /// values now. For a caller with a shared reference (`native_armature.rs` `read_arm`: the armature rest).
    pub fn load_trs_scene(&self) -> Option<Scene> {
        let swap = self.load_trs_nodes();
        if swap.is_empty() {
            return None;
        }
        let mut copy = self.ctx.scene.clone();
        for (i, n) in swap {
            copy.array_mut("nodes")[i] = n;
        }
        Some(copy)
    }
    /// The nodes whose TRS keys differ from the load values: (node index, the node with the load TRS keys).
    fn load_trs_nodes(&self) -> Vec<(usize, Value)> {
        let mut out: Vec<(usize, Value)> = Vec::new();
        for (i, uid) in self.node_uids.iter().enumerate() {
            let Some(rest) = self.load_trs.get(uid) else { continue };
            let Some(node) = self.ctx.scene.nodes().get(i) else { continue };
            if load_trs_of(node) == *rest {
                continue;
            }
            let mut n = node.clone();
            if let (Some(o), Some(r)) = (n.as_object_mut(), rest.as_object()) {
                for k in TRS_KEYS {
                    o.remove(k);
                }
                for (k, v) in r {
                    o.insert(k.clone(), v.clone());
                }
            }
            out.push((i, n));
        }
        out
    }
    /// Forget the load TRS of these nodes (a new rest: `armature_write_edit`, `skin_rebind`). A later mesh import
    /// uses their current TRS.
    pub fn forget_load_trs(&mut self, nodes: &[usize]) {
        for &n in nodes {
            if let Some(u) = self.node_uids.get(n) {
                self.load_trs.remove(u);
            }
        }
    }
    /// The object uid of a node index.
    pub fn uid_of(&self, node: usize) -> Option<u64> {
        self.node_uids.get(node).copied()
    }
    /// Add a glTF node (a JSON object) as a child of `parent` (a node index) or as a scene root.
    /// Returns (node index, uid).
    pub fn push_node(&mut self, node: Value, parent: Option<usize>) -> (usize, u64) {
        let nodes = self.ctx.scene.array_mut("nodes");
        nodes.push(node);
        let ni = nodes.len() - 1;
        match parent {
            Some(p) => {
                let o = self.ctx.scene.array_mut("nodes")[p].as_object_mut().unwrap();
                o.entry("children").or_insert_with(|| json!([])).as_array_mut().unwrap().push(json!(ni));
            }
            None => {
                let si = self.scene().doc().get("scene").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                if self.ctx.scene.array_mut("scenes").is_empty() {
                    self.ctx.scene.array_mut("scenes").push(json!({"nodes": []}));
                }
                let sc = &mut self.ctx.scene.array_mut("scenes")[si];
                sc.as_object_mut().unwrap().entry("nodes").or_insert_with(|| json!([])).as_array_mut().unwrap().push(json!(ni));
            }
        }
        let u = self.fresh();
        self.node_uids.push(u);
        (ni, u)
    }
}

impl SceneData {
    /// Record the node TRS of the nodes `from..` as their load values (`load_trs`).
    fn record_load_trs(&mut self, from: usize) {
        for i in from..self.node_uids.len().min(self.ctx.scene.nodes().len()) {
            let v = load_trs_of(&self.ctx.scene.nodes()[i]);
            self.load_trs.insert(self.node_uids[i], v);
        }
    }
    /// Import glTF mesh `mi` (Blender importer rules) with the node TRS of the load, and its shape key
    /// settings (weights as key values; lane M5-A).
    fn import_mesh(&mut self, mi: usize) -> PyResult<hcsmith_core::topomesh::TopoMesh> {
        self.with_load_trs(|scene| {
            let (mut m, _rep) = from_gltf(scene, mi).map_err(rt)?;
            if let Some(k) = hcsmith_core::shapekeys::import_key_info(scene, mi, &m) {
                hcsmith_core::shapekeys::set_key_info(&mut m, &k);
            }
            Ok(m)
        })
    }
    fn is_unchanged(&self) -> bool {
        match &self.original {
            Some((_, doc, nacc)) => {
                !self.slots.values().any(|s| s.borrow().dirty) && self.scene().data.accessors.len() == *nacc && self.scene().doc() == doc
            }
            None => false,
        }
    }
    fn link_mesh(&mut self, md: &MeshData) -> PyResult<usize> {
        let uid = md.slot.borrow().uid;
        if uid != 0 {
            if let Some(mi) = self.mesh_uids.iter().position(|&u| u == uid) {
                if self.slots.get(&uid).map(|s| Rc::ptr_eq(s, &md.slot)).unwrap_or(false) {
                    return Ok(mi);
                }
            }
        }
        let name = md.slot.borrow().mesh.name.clone();
        let meshes = self.ctx.scene.array_mut("meshes");
        meshes.push(json!({"name": name, "primitives": []}));
        let mi = meshes.len() - 1;
        let u = self.fresh();
        self.mesh_uids.push(u);
        {
            let mut s = md.slot.borrow_mut();
            s.uid = u;
            s.dirty = true;
        }
        self.slots.insert(u, md.slot.clone());
        Ok(mi)
    }
}

/// Combine two quaternions (w, x, y, z): a @ b. Used by tests.
pub fn qmul(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    mul_qt_qtqt(&a, &b)
}
