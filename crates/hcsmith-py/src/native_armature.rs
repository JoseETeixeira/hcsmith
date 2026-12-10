//! Native side of armatures, bones, poses, skin deform and vertex groups (hcsmith-core armature/).
//! Lane M5-B owns this file. The Python side is `_armature.py`.
//!
//! The functions take the `SceneData` of a scene and exchange JSON strings (Blender space, Z-up):
//! - armature: {"name", "node" (uid or null), "world" (16, column major), "bones": [{"name",
//!   "parent", "node", "head", "tail", "roll", "length", "use_connect", "use_deform",
//!   "use_inherit_rotation", "use_local_location", "inherit_scale", "matrix_local", "rotation_mode"}]}
//! - pose: [{"location", "rotation": [mode, v0, v1, v2, (v3)], "scale"}] in bone order. Mode is
//!   "QUATERNION" (w x y z), an Euler order (x y z) or "AXIS_ANGLE" (angle x y z).

use crate::native_scene::SceneData;
use hcsmith_core::armature::{self, amath, bone, deform, gltf_io, Armature, BonePose, PoseValues};
use hcsmith_core::bmath::{rotmode_from_name, ObRot, M4};
use pyo3::exceptions::{PyKeyError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use serde_json::{json, Value};
use std::cell::RefCell;
use std::collections::{BTreeSet, HashMap};
use hcsmith_core::armature::skin_save;
use hcsmith_core::mesh::MeshData as CoreMeshData;
use hcsmith_core::topomesh::{to_gltf_xf, ExportOptions, TopoMesh};
use std::hash::{Hash, Hasher};
use crate::native_mesh::MeshData;

fn rt<E: std::fmt::Display>(e: E) -> PyErr {
    PyRuntimeError::new_err(e.to_string())
}

fn flat(m: &M4) -> Vec<f32> {
    m.iter().flat_map(|c| c.iter().copied()).collect()
}

fn mode_name(m: i32) -> &'static str {
    match m {
        0 => "QUATERNION",
        -1 => "AXIS_ANGLE",
        1 => "XYZ",
        2 => "XZY",
        3 => "YXZ",
        4 => "YZX",
        5 => "ZXY",
        _ => "ZYX",
    }
}

pub fn pose_to_json(p: &PoseValues) -> Value {
    Value::Array(
        p.bones
            .iter()
            .map(|b| {
                let rot = match b.rotation {
                    ObRot::Quat(q) => json!(["QUATERNION", q[0], q[1], q[2], q[3]]),
                    ObRot::Euler(e, o) => json!([mode_name(o), e[0], e[1], e[2]]),
                    ObRot::AxisAngle(a, ang) => json!(["AXIS_ANGLE", ang, a[0], a[1], a[2]]),
                };
                json!({"location": b.location, "rotation": rot, "scale": b.scale})
            })
            .collect(),
    )
}

fn f3(v: &Value, d: [f32; 3]) -> [f32; 3] {
    match v.as_array() {
        Some(a) if a.len() == 3 => [a[0].as_f64().unwrap_or(d[0] as f64) as f32, a[1].as_f64().unwrap_or(d[1] as f64) as f32, a[2].as_f64().unwrap_or(d[2] as f64) as f32],
        _ => d,
    }
}

pub fn pose_from_json(v: &Value) -> PyResult<PoseValues> {
    let a = v.as_array().ok_or_else(|| PyValueError::new_err("pose: a list of bone channels"))?;
    let mut out = PoseValues::default();
    for b in a {
        let mut p = BonePose { location: f3(&b["location"], [0.0; 3]), scale: f3(&b["scale"], [1.0; 3]), ..Default::default() };
        if let Some(r) = b["rotation"].as_array() {
            let mode = r.first().and_then(|m| m.as_str()).unwrap_or("QUATERNION");
            let x: Vec<f32> = r.iter().skip(1).map(|x| x.as_f64().unwrap_or(0.0) as f32).collect();
            let m = rotmode_from_name(mode).ok_or_else(|| PyValueError::new_err(format!("rotation mode {mode}")))?;
            p.rotation = match m {
                0 if x.len() == 4 => ObRot::Quat([x[0], x[1], x[2], x[3]]),
                -1 if x.len() == 4 => ObRot::AxisAngle([x[1], x[2], x[3]], x[0]),
                o if o > 0 && x.len() == 3 => ObRot::Euler([x[0], x[1], x[2]], o),
                _ => return Err(PyValueError::new_err("pose: bad rotation values")),
            };
        }
        out.bones.push(p);
    }
    Ok(out)
}

fn arm_to_json(sd: &SceneData, arm: &Armature, world: &M4) -> Value {
    let rest = arm.rest_bones();
    let bones: Vec<Value> = arm
        .bones
        .iter()
        .zip(&arm.maps)
        .zip(&rest)
        .map(|((b, m), rb)| {
            let bm: Vec<f32> = rb.bone_mat.iter().flat_map(|c| c.iter().copied()).collect();
            json!({
                "bone_mat": bm, "head_rel": rb.head, "tail_rel": rb.tail,
                "name": b.name, "parent": b.parent, "node": sd.uid_of(b.node), "head": b.head, "tail": b.tail,
                "roll": b.roll, "length": b.length, "use_connect": b.use_connect, "use_deform": b.use_deform,
                "use_inherit_rotation": b.use_inherit_rotation, "use_local_location": b.use_local_location,
                "inherit_scale": b.inherit_scale.name(), "matrix_local": flat(&b.matrix_local),
                "rotation_mode": mode_name(m.rotation_mode),
            })
        })
        .collect();
    let node = if arm.node == usize::MAX { Value::Null } else { json!(sd.uid_of(arm.node)) };
    json!({"name": arm.name, "node": node, "world": flat(world), "bones": bones})
}

/// The node index for an object uid, or `usize::MAX` for None (the dummy root armature).
fn node_or_root(sd: &SceneData, uid: Option<u64>) -> PyResult<usize> {
    match uid {
        Some(u) => sd.node_of(u),
        None => Ok(usize::MAX),
    }
}

// Armature cache: (scene address, query uid) -> (structure signature, armature). The rest of a
// glTF joint without an inverse bind matrix comes from its node TRS, so a pose write must not
// change the rest: the armature stays in the cache while the scene structure is the same.
type CacheMap = HashMap<(usize, u64), (u64, Armature)>;
thread_local! {
    static CACHE: RefCell<CacheMap> = RefCell::new(HashMap::new());
}

fn sd_key(sd: &SceneData) -> usize {
    sd as *const SceneData as usize
}

/// A hash of the scene parts that the armature depends on, except the node TRS.
fn structure_sig(sd: &SceneData) -> u64 {
    let s = sd.core_scene();
    let mut h = std::collections::hash_map::DefaultHasher::new();
    let nodes = s.nodes();
    nodes.len().hash(&mut h);
    for n in nodes {
        for k in ["name", "children", "skin", "mesh"] {
            if let Some(v) = n.get(k) {
                k.hash(&mut h);
                v.to_string().hash(&mut h);
            }
        }
        if let Some(e) = n.get("extras") {
            if e.get("hcsmith_armature").is_some() || e.get("hcsmith_bone").is_some() {
                e.to_string().hash(&mut h);
            }
        }
    }
    for sk in s.skins() {
        sk.to_string().hash(&mut h);
    }
    h.finish()
}

fn read_arm(sd: &SceneData, uid: Option<u64>) -> PyResult<Armature> {
    let key = (sd_key(sd), uid.unwrap_or(u64::MAX));
    let sg = structure_sig(sd);
    if let Some(a) = CACHE.with(|c| c.borrow().get(&key).filter(|e| e.0 == sg).map(|e| e.1.clone())) {
        return Ok(a);
    }
    let n = node_or_root(sd, uid)?;
    // The rest of a glTF joint without an inverse bind matrix (and of the joints under a node that is not a
    // joint) comes from its node TRS: read it with the node TRS of the load, not with a pose of `frame_set`
    // (a structure change, for example a new object, makes the cache read the armature again).
    let arm = match sd.load_trs_scene() {
        Some(s) => Armature::from_scene(&s, n),
        None => Armature::from_scene(sd.core_scene(), n),
    }
    .map_err(rt)?;
    let akey = (key.0, if arm.node == usize::MAX { u64::MAX } else { sd.uid_of(arm.node).unwrap_or(u64::MAX - 1) });
    Ok(CACHE.with(|c| {
        let mut c = c.borrow_mut();
        if c.len() > 512 {
            c.clear();
        }
        let a = match c.get(&akey) {
            Some(e) if e.0 == sg => e.1.clone(),
            _ => {
                c.insert(akey, (sg, arm.clone()));
                arm
            }
        };
        c.insert(key, (sg, a.clone()));
        a
    }))
}

fn read(sd: &SceneData, uid: Option<u64>) -> PyResult<(Armature, PoseValues)> {
    let arm = read_arm(sd, uid)?;
    let pose = gltf_io::read_pose(sd.core_scene(), &arm);
    Ok((arm, pose))
}

fn forget(sd: &SceneData) {
    let k = sd_key(sd);
    CACHE.with(|c| c.borrow_mut().retain(|key, _| key.0 != k));
}

fn parse_pose(pose: &str) -> PyResult<PoseValues> {
    pose_from_json(&serde_json::from_str(pose).map_err(|e| PyValueError::new_err(e.to_string()))?)
}

/// The armatures of the scene: object uids, and None for a dummy root armature.
#[pyfunction]
fn armature_list(sd: PyRef<'_, SceneData>) -> Vec<Option<u64>> {
    gltf_io::list_armatures(sd.core_scene()).into_iter().map(|n| if n == usize::MAX { None } else { sd.uid_of(n) }).collect()
}

/// The armature of an object (armature, bone or skinned mesh; None = dummy root) as JSON.
#[pyfunction]
#[pyo3(signature = (sd, uid=None))]
fn armature_read(sd: PyRef<'_, SceneData>, uid: Option<u64>) -> PyResult<String> {
    let (arm, _) = read(&sd, uid)?;
    let w = armature::armature_world(sd.core_scene(), &arm);
    Ok(arm_to_json(&sd, &arm, &w).to_string())
}

/// The pose of the node TRS (JSON list of channels).
#[pyfunction]
#[pyo3(signature = (sd, uid=None))]
fn pose_read(sd: PyRef<'_, SceneData>, uid: Option<u64>) -> PyResult<String> {
    let (_, pose) = read(&sd, uid)?;
    Ok(pose_to_json(&pose).to_string())
}

/// Write a pose into the joint node TRS.
#[pyfunction]
#[pyo3(signature = (sd, uid, pose))]
fn pose_write(mut sd: PyRefMut<'_, SceneData>, uid: Option<u64>, pose: &str) -> PyResult<()> {
    let (arm, _) = read(&sd, uid)?;
    let v: Value = serde_json::from_str(pose).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let p = pose_from_json(&v)?;
    gltf_io::write_pose(sd.core_scene_mut(), &arm, &p).map_err(rt)
}

/// Pose matrices (armature space, 16 floats each) of a pose (JSON; "" = the node TRS pose).
/// `rest` = `pose_position == 'REST'`.
#[pyfunction]
#[pyo3(signature = (sd, uid, pose="", rest=false))]
fn pose_matrices(sd: PyRef<'_, SceneData>, uid: Option<u64>, pose: &str, rest: bool) -> PyResult<Vec<Vec<f32>>> {
    let (arm, fp) = read(&sd, uid)?;
    let p = if pose.is_empty() { fp } else { pose_from_json(&serde_json::from_str(pose).map_err(|e| PyValueError::new_err(e.to_string()))?)? };
    let rb = arm.rest_bones();
    let pm = if rest { armature::pose::where_is_rest(&rb) } else { armature::pose::where_is(&rb, &p.bones) };
    Ok(pm.iter().map(flat).collect())
}

/// The channel values of pose bone `k` for an armature-space matrix (`PoseBone.matrix` setter),
/// with the parents posed by `pose`.
#[pyfunction]
fn pose_matrix_to_channel(sd: PyRef<'_, SceneData>, uid: Option<u64>, pose: &str, k: usize, matrix: Vec<f32>) -> PyResult<String> {
    let (arm, _) = read(&sd, uid)?;
    let p = pose_from_json(&serde_json::from_str(pose).map_err(|e| PyValueError::new_err(e.to_string()))?)?;
    if k >= arm.bones.len() || matrix.len() != 16 {
        return Err(PyKeyError::new_err("bone index or matrix size"));
    }
    let rb = arm.rest_bones();
    let pm = armature::pose::where_is(&rb, &p.bones);
    let m: M4 = std::array::from_fn(|c| std::array::from_fn(|r| matrix[c * 4 + r]));
    let basis = armature::pose::mat_pose_to_bone(&rb, k, &pm, &m);
    let ch = armature::pose::pchan_apply_mat4(&basis, &p.bones.get(k).copied().unwrap_or_default(), false);
    Ok(pose_to_json(&PoseValues { bones: vec![ch] })[0].to_string())
}

/// The basis matrix (`PoseBone.matrix_basis`) of one channel.
#[pyfunction]
fn channel_matrix(channel: &str, connected: bool) -> PyResult<Vec<f32>> {
    let v: Value = serde_json::from_str(channel).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let p = pose_from_json(&json!([v]))?;
    Ok(flat(&armature::pose::pchan_to_mat4(&p.bones[0], connected)))
}

/// The channel values of a basis matrix in the rotation mode of `channel`.
#[pyfunction]
fn channel_from_matrix(channel: &str, matrix: Vec<f32>) -> PyResult<String> {
    let v: Value = serde_json::from_str(channel).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let p = pose_from_json(&json!([v]))?;
    if matrix.len() != 16 {
        return Err(PyValueError::new_err("matrix: 16 floats"));
    }
    let m: M4 = std::array::from_fn(|c| std::array::from_fn(|r| matrix[c * 4 + r]));
    let ch = armature::pose::pchan_apply_mat4(&m, &p.bones[0], false);
    Ok(pose_to_json(&PoseValues { bones: vec![ch] })[0].to_string())
}

/// The evaluated vertex positions (mesh object space, flat x y z) of a skinned mesh object, with
/// a pose (JSON; "" = the node TRS pose) or the rest position.
#[pyfunction]
#[pyo3(signature = (sd, mesh_uid, pose="", rest=false))]
fn evaluated_positions(mut sd: PyRefMut<'_, SceneData>, mesh_uid: u64, pose: &str, rest: bool) -> PyResult<Vec<f32>> {
    sd.flush_meshes()?;
    let n = sd.node_of(mesh_uid)?;
    let (arm, fp) = read(&sd, Some(mesh_uid))?;
    let p = if pose.is_empty() { fp } else { parse_pose(pose)? };
    // `deform::evaluated_positions_arm` with the mesh import of the load node TRS (`with_load_trs`): the rest
    // mesh does not change when a pose changes the joint nodes.
    let mi = sd.core_scene().node_mesh(n).ok_or_else(|| PyRuntimeError::new_err(format!("node {} has no mesh", sd.core_scene().node_name(n))))?;
    let (m, _) = sd.with_load_trs(|s| hcsmith_core::topomesh::from_gltf(s, mi)).map_err(rt)?;
    let aw = armature::armature_world(sd.core_scene(), &arm);
    let co = deform::deform_points(&arm, &aw, &aw, &m.positions, &m.vertex_groups, &m.dverts, &p, rest);
    Ok(co.iter().flat_map(|c| c.iter().copied()).collect())
}

/// Linear blend skin of positions (flat x y z, armature space) with the armature of `uid`, a pose
/// ("" = node TRS pose), vertex group names and weights (one list of (group, weight) per vertex).
#[pyfunction]
#[pyo3(signature = (sd, uid, positions, groups, dverts, pose="", rest=false))]
fn skin_positions(sd: PyRef<'_, SceneData>, uid: Option<u64>, positions: Vec<f32>, groups: Vec<String>, dverts: Vec<Vec<(u32, f32)>>, pose: &str, rest: bool) -> PyResult<Vec<f32>> {
    let (arm, fp) = read(&sd, uid)?;
    let p = if pose.is_empty() { fp } else { pose_from_json(&serde_json::from_str(pose).map_err(|e| PyValueError::new_err(e.to_string()))?)? };
    let rb = arm.rest_bones();
    let pm = if rest { armature::pose::where_is_rest(&rb) } else { armature::pose::where_is(&rb, &p.bones) };
    let chan = armature::pose::deform_matrices(&rb, &pm);
    let mut co: Vec<[f32; 3]> = positions.chunks(3).filter(|c| c.len() == 3).map(|c| [c[0], c[1], c[2]]).collect();
    deform::armature_deform(&arm, &rb, &chan, &groups, &dverts, &mut co, &amath::M4_IDENT, &amath::M4_IDENT, &deform::DeformOptions::default());
    Ok(co.iter().flat_map(|c| c.iter().copied()).collect())
}

/// Rest data of edit bones (JSON list of {"name", "parent", "head", "tail", "roll", flags...}):
/// `ED_armature_from_edit`. Returns the bones in Blender order with "matrix_local", "length",
/// "head", "tail" (after the short bone fix), "edit" (the index of the edit bone).
#[pyfunction]
fn edit_to_rest(edit: &str) -> PyResult<String> {
    let rest = rest_of_edit(edit)?;
    let out: Vec<Value> = rest
        .iter()
        .map(|r| json!({"edit": r.edit, "parent": r.parent, "head": r.arm_head, "tail": r.arm_tail, "roll": r.arm_roll, "length": r.length, "matrix_local": flat(&r.arm_mat), "use_connect": r.use_connect}))
        .collect();
    Ok(Value::Array(out).to_string())
}

/// The pose matrices (armature space, 16 floats each, in edit bone order) of the edit bones
/// `edit` (see `edit_to_rest`) and the pose channels `pose` (JSON, in edit bone order).
#[pyfunction]
fn edit_pose_matrices(edit: &str, pose: &str) -> PyResult<Vec<Vec<f32>>> {
    let rest = rest_of_edit(edit)?;
    let p = pose_from_json(&serde_json::from_str(pose).map_err(|e| PyValueError::new_err(e.to_string()))?)?;
    let bp: Vec<BonePose> = rest.iter().map(|r| p.bones.get(r.edit).copied().unwrap_or_default()).collect();
    let pm = armature::pose::where_is(&rest, &bp);
    let mut out = vec![Vec::new(); rest.len()];
    for (r, m) in rest.iter().zip(&pm) {
        out[r.edit] = flat(m);
    }
    Ok(out)
}

fn rest_of_edit(edit: &str) -> PyResult<Vec<bone::RestBone>> {
    let v: Value = serde_json::from_str(edit).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let a = v.as_array().ok_or_else(|| PyValueError::new_err("edit: a list"))?;
    let mut eb: Vec<bone::EditBone> = a
        .iter()
        .map(|b| {
            let mut e = bone::EditBone::new(b["name"].as_str().unwrap_or("Bone"));
            e.parent = b["parent"].as_u64().map(|p| p as usize);
            e.head = f3(&b["head"], [0.0; 3]);
            e.tail = f3(&b["tail"], [0.0; 3]);
            e.roll = b["roll"].as_f64().unwrap_or(0.0) as f32;
            e.use_connect = b["use_connect"].as_bool().unwrap_or(false);
            e.use_deform = b["use_deform"].as_bool().unwrap_or(true);
            e.use_inherit_rotation = b["use_inherit_rotation"].as_bool().unwrap_or(true);
            e.use_local_location = b["use_local_location"].as_bool().unwrap_or(true);
            e.inherit_scale = b["inherit_scale"].as_str().and_then(bone::InheritScale::from_name).unwrap_or_default();
            e
        })
        .collect();
    Ok(bone::armature_from_edit(&mut eb))
}

/// `EditBone.align_roll`: the roll for a head, tail and axis.
#[pyfunction]
fn ebone_align_roll(head: [f32; 3], tail: [f32; 3], axis: [f32; 3]) -> f32 {
    bone::ebone_roll_to_vector(head, tail, axis, false)
}

/// `EditBone.matrix` getter for (head, tail, roll).
#[pyfunction]
fn ebone_matrix(head: [f32; 3], tail: [f32; 3], roll: f32) -> Vec<f32> {
    let mut e = bone::EditBone::new("b");
    e.head = head;
    e.tail = tail;
    e.roll = roll;
    flat(&bone::ebone_to_mat4(&[e], 0))
}

/// `EditBone.matrix` setter: (head, tail, roll) for a matrix and the old head and tail.
#[pyfunction]
fn ebone_from_matrix(head: [f32; 3], tail: [f32; 3], matrix: Vec<f32>) -> PyResult<([f32; 3], [f32; 3], f32)> {
    if matrix.len() != 16 {
        return Err(PyValueError::new_err("matrix: 16 floats"));
    }
    let m: M4 = std::array::from_fn(|c| std::array::from_fn(|r| matrix[c * 4 + r]));
    let mut e = bone::EditBone::new("b");
    e.head = head;
    e.tail = tail;
    bone::ebone_from_mat4(&mut e, &m);
    Ok((e.head, e.tail, e.roll))
}

/// `vec_roll_to_mat3` (9 floats, column major) and `mat3_to_vec_roll`.
#[pyfunction]
fn vec_roll_to_mat3(vec: [f32; 3], roll: f32) -> Vec<f32> {
    bone::vec_roll_to_mat3(vec, roll).iter().flat_map(|c| c.iter().copied()).collect()
}

#[pyfunction]
fn mat3_to_vec_roll(m: Vec<f32>) -> PyResult<([f32; 3], f32)> {
    if m.len() != 9 {
        return Err(PyValueError::new_err("matrix: 9 floats"));
    }
    let m3 = [[m[0], m[1], m[2]], [m[3], m[4], m[5]], [m[6], m[7], m[8]]];
    Ok(bone::mat3_to_vec_roll(&m3))
}

/// Clear the armature cache of a scene (after a change that the structure hash does not see).
#[pyfunction]
fn armature_forget(sd: PyRef<'_, SceneData>) {
    forget(&sd);
}

/// Write the channel of pose bone `k` (JSON) into its joint node TRS.
#[pyfunction]
fn pose_set_bone(mut sd: PyRefMut<'_, SceneData>, uid: Option<u64>, k: usize, channel: &str) -> PyResult<()> {
    let arm = read_arm(&sd, uid)?;
    if k >= arm.bones.len() {
        return Err(PyKeyError::new_err("bone index out of range"));
    }
    let v: Value = serde_json::from_str(channel).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let p = pose_from_json(&json!([v]))?;
    let (t, r, s) = arm.maps[k].pose_to_node_trs(&p.bones[0]);
    gltf_io::set_node_trs(sd.core_scene_mut(), arm.bones[k].node, t, r, s).map_err(rt)
}

/// The evaluated positions (object space, flat) of the mesh data `md` of object `mesh_uid`,
/// deformed by the armature of `arm_uid` (`Object.evaluated_get(...).to_mesh()`). A glTF skinned
/// mesh node uses the armature world (importer rule); other objects use their node world.
#[pyfunction]
#[pyo3(signature = (sd, arm_uid, mesh_uid, md, pose="", rest=false))]
fn mesh_deform(sd: PyRef<'_, SceneData>, arm_uid: Option<u64>, mesh_uid: u64, md: PyRef<'_, MeshData>, pose: &str, rest: bool) -> PyResult<Vec<f32>> {
    let (arm, fp) = read(&sd, arm_uid)?;
    let p = if pose.is_empty() { fp } else { parse_pose(pose)? };
    let scene = sd.core_scene();
    let n = sd.node_of(mesh_uid)?;
    let aw = armature::armature_world(scene, &arm);
    let tw = if scene.nodes()[n].get("skin").is_some() { aw } else { gltf_io::node_world_blender(scene, Some(n)) };
    let slot = md.slot.borrow();
    let m = &slot.mesh;
    let co = deform::deform_points(&arm, &aw, &tw, &m.positions, &m.vertex_groups, &m.dverts, &p, rest);
    Ok(co.iter().flat_map(|c| c.iter().copied()).collect())
}

/// A key of the mesh data slot (the same for all wrappers of one mesh).
#[pyfunction]
fn mesh_slot_key(md: PyRef<'_, MeshData>) -> usize {
    std::rc::Rc::as_ptr(&md.slot) as usize
}

/// `object.vertex_group_limit_total` on mesh data: `subset` marks the groups. Returns the number
/// of removed weights.
#[pyfunction]
fn vgroup_limit_total(md: PyRef<'_, MeshData>, subset: Vec<bool>, limit: usize) -> usize {
    let mut slot = md.slot.borrow_mut();
    let n = armature::vgroup::limit_total(&mut slot.mesh.dverts, &subset, limit);
    if n > 0 {
        slot.dirty = true;
    }
    n
}

/// `object.vertex_group_normalize_all` on mesh data. Returns false when all groups are locked.
#[pyfunction]
#[pyo3(signature = (md, subset, lock_active=true, active=None))]
fn vgroup_normalize_all(md: PyRef<'_, MeshData>, subset: Vec<bool>, lock_active: bool, active: Option<usize>) -> bool {
    let mut slot = md.slot.borrow_mut();
    let ng = slot.mesh.vertex_groups.len();
    slot.dirty = true;
    armature::vgroup::normalize_all(&mut slot.mesh.dverts, &subset, lock_active, active, ng)
}

fn edit_from_json(b: &Value) -> bone::EditBone {
    let mut e = bone::EditBone::new(b["name"].as_str().unwrap_or("Bone"));
    e.parent = b["parent"].as_u64().map(|p| p as usize);
    e.head = f3(&b["head"], [0.0; 3]);
    e.tail = f3(&b["tail"], [0.0, 1.0, 0.0]);
    e.roll = b["roll"].as_f64().unwrap_or(0.0) as f32;
    e.use_connect = b["use_connect"].as_bool().unwrap_or(false);
    e.use_deform = b["use_deform"].as_bool().unwrap_or(true);
    e.use_inherit_rotation = b["use_inherit_rotation"].as_bool().unwrap_or(true);
    e.use_local_location = b["use_local_location"].as_bool().unwrap_or(true);
    e.inherit_scale = b["inherit_scale"].as_str().and_then(bone::InheritScale::from_name).unwrap_or_default();
    e
}

/// Write edit bones (JSON list in edit order: name, parent (edit index), head, tail, roll, flags,
/// rotation_mode, optional node uid) into the hcsmith armature object `uid`
/// (`ED_armature_from_edit`). `pose`: one channel for each edit bone ("" = rest). Joint nodes are
/// found by "node" or by name, or are made. Returns (the joint uids in edit order, the uids of the
/// old joint nodes that the caller must remove with `remove_objects`).
#[pyfunction]
#[pyo3(signature = (sd, uid, edit, pose=""))]
fn armature_write_edit(mut sd: PyRefMut<'_, SceneData>, uid: u64, edit: &str, pose: &str) -> PyResult<(Vec<u64>, Vec<u64>)> {
    let arma = sd.node_of(uid)?;
    let v: Value = serde_json::from_str(edit).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let a = v.as_array().ok_or_else(|| PyValueError::new_err("edit: a list"))?.clone();
    let mut eb: Vec<bone::EditBone> = a.iter().map(edit_from_json).collect();
    for (i, e) in eb.iter().enumerate() {
        if let Some(p) = e.parent {
            if p >= eb.len() || p == i {
                return Err(PyValueError::new_err(format!("edit bone {}: bad parent", e.name)));
            }
        }
    }
    let pose = if pose.is_empty() { PoseValues { bones: vec![BonePose::default(); eb.len()] } } else { parse_pose(pose)? };
    if pose.bones.len() != eb.len() {
        return Err(PyValueError::new_err("pose: one channel for each edit bone"));
    }
    if sd.core_scene().nodes()[arma].get("extras").and_then(|e| e.get("hcsmith_armature")).is_none() {
        return Err(PyValueError::new_err("the object is not an hcsmith armature"));
    }
    let old = gltf_io::hcsmith_bone_nodes(sd.core_scene(), arma);
    let mut used = vec![false; old.len()];
    let mut nodes: Vec<usize> = Vec::with_capacity(eb.len());
    for (i, b) in a.iter().enumerate() {
        let by_uid = b["node"].as_u64().and_then(|u| sd.node_of(u).ok());
        let found = by_uid.or_else(|| old.iter().enumerate().find(|(j, n)| !used[*j] && sd.core_scene().node_name(**n) == eb[i].name).map(|(_, &n)| n));
        let n = match found {
            Some(n) => n,
            None => sd.push_node(json!({"name": eb[i].name}), Some(arma)).0,
        };
        if let Some(j) = old.iter().position(|&x| x == n) {
            used[j] = true;
        }
        nodes.push(n);
    }
    let rest = bone::armature_from_edit(&mut eb);
    let scene = sd.core_scene_mut();
    let is_bone = |k: usize| nodes.contains(&k);
    // Children: the bone children in edit order first, then the other children.
    let mut parents_of: Vec<usize> = vec![arma];
    parents_of.extend(nodes.iter().copied());
    for &n in old.iter() {
        if !parents_of.contains(&n) {
            parents_of.push(n);
        }
    }
    for &pn in &parents_of {
        let mut kids: Vec<usize> = Vec::new();
        if nodes.contains(&pn) || pn == arma {
            for (i, e) in eb.iter().enumerate() {
                let want = match e.parent {
                    Some(p) => nodes[p],
                    None => arma,
                };
                if want == pn {
                    kids.push(nodes[i]);
                }
            }
        }
        let others: Vec<usize> = scene.nodes()[pn].get("children").and_then(|c| c.as_array()).map(|c| c.iter().filter_map(|x| x.as_u64().map(|x| x as usize)).filter(|&x| !is_bone(x)).collect()).unwrap_or_default();
        kids.extend(others);
        let o = scene.array_mut("nodes")[pn].as_object_mut().unwrap();
        if kids.is_empty() {
            o.remove("children");
        } else {
            o.insert("children".into(), json!(kids));
        }
    }
    // Bone nodes are not scene roots.
    for sc in scene.array_mut("scenes").iter_mut() {
        if let Some(r) = sc.get_mut("nodes").and_then(|x| x.as_array_mut()) {
            r.retain(|x| x.as_u64().map(|x| !nodes.contains(&(x as usize))).unwrap_or(true));
        }
    }
    for (k, rb) in rest.iter().enumerate() {
        let i = rb.edit;
        let mode = a[i]["rotation_mode"].as_str().unwrap_or("QUATERNION");
        let (t, r, s) = gltf_io::hcsmith_node_trs(&rest, k, &pose.bones[i]);
        let n = &mut scene.array_mut("nodes")[nodes[i]];
        n["name"] = json!(eb[i].name);
        let ex = n.as_object_mut().unwrap().entry("extras").or_insert_with(|| json!({}));
        if !ex.is_object() {
            *ex = json!({});
        }
        ex["hcsmith_bone"] = gltf_io::hcsmith_bone_extras(&eb[i], mode);
        gltf_io::set_node_trs(scene, nodes[i], t, r, s).map_err(rt)?;
    }
    let uids: Vec<u64> = nodes.iter().map(|&n| sd.uid_of(n).unwrap_or(0)).collect();
    let stale: Vec<u64> = old.iter().zip(&used).filter(|(_, u)| !**u).filter_map(|(n, _)| sd.uid_of(*n)).collect();
    // A new rest: a later mesh import uses the new bone node TRS, not the TRS of the load.
    let mut changed = nodes.clone();
    changed.push(arma);
    sd.forget_load_trs(&changed);
    forget(&sd);
    Ok((uids, stale))
}

/// `pose.armature_apply` (selected = false): the new edit bones (JSON, bone order, with "node"
/// uids) for the pose (JSON; "" = the node TRS pose). The caller writes them with
/// `armature_write_edit` and a rest pose.
#[pyfunction]
#[pyo3(signature = (sd, uid, pose=""))]
fn armature_apply_edit(sd: PyRef<'_, SceneData>, uid: Option<u64>, pose: &str) -> PyResult<String> {
    let (arm, fp) = read(&sd, uid)?;
    let p = if pose.is_empty() { fp } else { parse_pose(pose)? };
    let rb = arm.rest_bones();
    let pm = armature::pose::where_is(&rb, &p.bones);
    let lengths: Vec<f32> = rb.iter().map(|r| r.length).collect();
    let eb = armature::pose::apply_pose_as_rest(&arm.edit_bones(), &pm, &lengths);
    let out: Vec<Value> = eb
        .iter()
        .zip(&arm.bones)
        .zip(&arm.maps)
        .map(|((e, b), m)| {
            json!({"name": e.name, "parent": e.parent, "head": e.head, "tail": e.tail, "roll": e.roll, "use_connect": e.use_connect,
                   "use_deform": e.use_deform, "use_inherit_rotation": e.use_inherit_rotation, "use_local_location": e.use_local_location,
                   "inherit_scale": e.inherit_scale.name(), "rotation_mode": mode_name(m.rotation_mode), "node": sd.uid_of(b.node)})
        })
        .collect();
    Ok(Value::Array(out).to_string())
}

/// Set the inverse bind matrices of the skins that use the bones of armature `uid` to the
/// current joint worlds: IBM = inverse(joint world) * armature world (glTF space).
#[pyfunction]
fn skin_rebind(mut sd: PyRefMut<'_, SceneData>, uid: u64) -> PyResult<usize> {
    let arma = sd.node_of(uid)?;
    let scene = sd.core_scene_mut();
    let worlds = scene.world_matrices();
    let bones = gltf_io::hcsmith_bone_nodes(scene, arma);
    let mut count = 0;
    for si in 0..scene.skins().len() {
        let joints: Vec<usize> = scene.skins()[si].get("joints").and_then(|j| j.as_array()).map(|j| j.iter().filter_map(|x| x.as_u64().map(|x| x as usize)).collect()).unwrap_or_default();
        if joints.is_empty() || !joints.iter().all(|j| bones.contains(j)) {
            continue;
        }
        let mut vals = Vec::with_capacity(joints.len() * 16);
        for &j in &joints {
            let m = worlds[j].inverse() * worlds[arma];
            vals.extend(m.to_cols_array().iter().map(|x| *x as f32));
        }
        let mut acc = hcsmith_core::gltf::Accessor::from_f32(hcsmith_core::gltf::FLOAT, 16, false, &vals);
        acc.ty = "MAT4".into();
        let ai = scene.add_accessor(acc);
        scene.array_mut("skins")[si]["inverseBindMatrices"] = json!(ai);
        count += 1;
    }
    // A new bind: a later mesh import uses the current bone node TRS, not the TRS of the load.
    let mut changed = bones;
    changed.push(arma);
    sd.forget_load_trs(&changed);
    forget(&sd);
    Ok(count)
}

/// The skin that the Blender glTF exporter writes for armature `arm_uid` and the mesh data `md`
/// (JSON): joint names, inverse bind matrices (16 floats, column major), joint node TRS, and for
/// each vertex the glTF position (Y-up) and its (joint name, weight) list (4 influences).
#[pyfunction]
#[pyo3(signature = (sd, arm_uid, md, mesh_uid=None, def_bones=false, influences=4))]
fn export_skin_json(sd: PyRef<'_, SceneData>, arm_uid: Option<u64>, md: Option<PyRef<'_, MeshData>>, mesh_uid: Option<u64>, def_bones: bool, influences: usize) -> PyResult<String> {
    let arm = read_arm(&sd, arm_uid)?;
    let aw = armature::armature_world(sd.core_scene(), &arm);
    let sk = gltf_io::export_skin(&arm, &aw, def_bones);
    let names: Vec<String> = sk.joints.iter().map(|&k| arm.bones[k].name.clone()).collect();
    let (w, verts) = match &md {
        Some(md) => {
            let slot = md.slot.borrow();
            let m = &slot.mesh;
            // primitive_extract.py: skinned positions go to world space (`apply_mat_to_all` with
            // the mesh object world: float64 numpy, stored in float32), then Z-up to Y-up.
            let scene = sd.core_scene();
            let tw = match mesh_uid.map(|u| sd.node_of(u)).transpose()? {
                Some(n) if scene.nodes()[n].get("skin").is_none() => gltf_io::node_world_blender(scene, Some(n)),
                _ => aw,
            };
            let pos = |p: &[f32; 3]| -> [f32; 3] {
                std::array::from_fn(|r| {
                    let mut acc = 0f64;
                    for c in 0..3 {
                        acc += p[c] as f64 * tw[c][r] as f64;
                    }
                    (acc + tw[3][r] as f64) as f32
                })
            };
            (gltf_io::export_weights(&m.vertex_groups, &m.dverts, &names, influences), m.positions.iter().map(|p| { let w = pos(p); json!([w[0], w[2], -w[1]]) }).collect::<Vec<Value>>())
        }
        None => (Vec::new(), Vec::new()),
    };
    let weights: Vec<Value> = w
        .iter()
        .map(|(js, ws)| Value::Array(js.iter().zip(ws).filter(|(_, x)| **x != 0.0).map(|(j, x)| json!([names.get(*j as usize).cloned().unwrap_or_else(|| "neutral".into()), x])).collect()))
        .collect();
    let trs: Vec<Value> = sk.joint_trs.iter().map(|(t, r, s)| json!({"translation": t, "rotation": r, "scale": s})).collect();
    let parents: Vec<Value> = sk.joint_parent.iter().map(|p| json!(p)).collect();
    Ok(json!({"joints": names, "ibm": sk.inverse_bind.iter().map(flat).collect::<Vec<_>>(), "trs": trs, "parents": parents, "verts": verts, "weights": weights}).to_string())
}

// ---------------------------------------------------------------------------------------------
// Lane M5-B2: the skins on the save path (see hcsmith-core armature/skin_save.rs)
// ---------------------------------------------------------------------------------------------

/// One skin that a save writes: `skin` = the skin index, or None for a new skin (a mesh with
/// vertex groups whose parent is an armature object); `nodes` = the mesh nodes of a new skin.
pub struct SkinEntry {
    pub skin: Option<usize>,
    pub nodes: Vec<usize>,
    pub plan: skin_save::SkinPlan,
}

/// The skins that a save writes.
pub struct SkinSave {
    pub skins: Vec<SkinEntry>,
}

thread_local! {
    /// Scene address -> the skins that a flush wrote: a save writes their rest TRS in the file.
    static EXPORTED: RefCell<HashMap<usize, BTreeSet<usize>>> = RefCell::new(HashMap::new());
}

/// The skin and the node of the first node that uses mesh `mi` with a skin.
fn mesh_skin(scene: &hcsmith_core::scene::Scene, mi: usize) -> Option<(usize, usize)> {
    (0..scene.nodes().len()).find_map(|n| {
        let si = scene.nodes()[n].get("skin").and_then(|v| v.as_u64())? as usize;
        (scene.node_mesh(n) == Some(mi) && si < scene.skins().len()).then_some((si, n))
    })
}

/// The glTF primitives of `meshes` (glTF mesh index, mesh) with the Blender exporter rules
/// (`to_gltf_src`) and, for a mesh of a skinned node, `JOINTS_0` / `WEIGHTS_0`; and the skins
/// that the save must write again (`apply_skins`). `new_skins`: a mesh with vertex groups whose
/// parent is an armature object gets a new skin. Use it only for a saved copy: the in-memory
/// scene keeps such a mesh in its node frame, without a skin.
pub fn export_meshes(sd: &SceneData, meshes: &[(usize, &TopoMesh)], opt: &ExportOptions, new_skins: bool) -> PyResult<(Vec<(usize, Vec<CoreMeshData>)>, SkinSave)> {
    let scene = sd.core_scene();
    let mut plans: Vec<SkinEntry> = Vec::new();
    let mut out = Vec::with_capacity(meshes.len());
    let mut armatures: Option<Vec<usize>> = None;
    let parents = scene.parents();
    for &(mi, m) in meshes {
        // (plan index, object matrix of the mesh)
        let mut pick: Option<(usize, M4)> = None;
        if let Some((si, node)) = mesh_skin(scene, mi) {
            let i = match plans.iter().position(|e| e.skin == Some(si)) {
                Some(i) => Some(i),
                None => match sd.uid_of(node).map(|u| read_arm(sd, Some(u))) {
                    Some(Ok(arm)) => {
                        let aw = armature::armature_world(scene, &arm);
                        plans.push(SkinEntry { skin: Some(si), nodes: Vec::new(), plan: skin_save::plan_skin(&arm, &aw) });
                        Some(plans.len() - 1)
                    }
                    _ => None,
                },
            };
            // The object matrix of a skinned glTF mesh is the armature matrix (importer).
            pick = i.map(|i| (i, plans[i].plan.armature_world));
        } else if new_skins && !m.vertex_groups.is_empty() {
            // A mesh with vertex groups whose parent is an armature object gets a new skin
            // (`find_armature`; the Blender export writes a skin for the Armature modifier).
            let node = (0..scene.nodes().len()).find(|&n| scene.node_mesh(n) == Some(mi) && scene.nodes()[n].get("skin").is_none());
            let arms = armatures.get_or_insert_with(|| gltf_io::list_armatures(scene));
            if let Some((n, p)) = node.and_then(|n| parents[n].filter(|p| arms.contains(p)).map(|p| (n, p))) {
                let i = match plans.iter().position(|e| e.skin.is_none() && e.plan.armature_node == p) {
                    Some(i) => Some(i),
                    None => match sd.uid_of(p).map(|u| read_arm(sd, Some(u))) {
                        Some(Ok(arm)) if arm.node == p => {
                            let aw = armature::armature_world(scene, &arm);
                            plans.push(SkinEntry { skin: None, nodes: Vec::new(), plan: skin_save::plan_skin(&arm, &aw) });
                            Some(plans.len() - 1)
                        }
                        _ => None,
                    },
                };
                if let Some(i) = i {
                    plans[i].nodes.push(n);
                    pick = Some((i, gltf_io::node_world_blender(scene, Some(n))));
                }
            }
        }
        let pi = pick.map(|x| x.0);
        // primitive_extract.py: a skinned mesh goes to world space.
        let xf = pick.map(|(i, ow)| skin_save::skin_xf(&ow, &plans[i].plan.armature_world));
        let (mut prims, src) = to_gltf_xf(m, opt, xf.as_ref());
        {
            if let Some(pi) = pi {
                let plan = &mut plans[pi].plan;
                let mut w = gltf_io::export_weights(&m.vertex_groups, &m.dverts, &plan.names, 4);
                let nn = plan.names.len() as u32;
                let used: bool = src.iter().flatten().any(|&v| w.get(v as usize).is_some_and(|(j, x)| j.iter().zip(x).any(|(&j, &x)| j == nn && x != 0.0)));
                if used {
                    // A neutral_bone joint of an earlier save (a bone now) takes the weight again.
                    match plan.names.iter().position(|n| n == "neutral_bone") {
                        Some(k) => w.iter_mut().for_each(|(j, _)| j.iter_mut().filter(|x| **x == nn).for_each(|x| *x = k as u32)),
                        None => plan.neutral = true,
                    }
                }
                for (p, s) in prims.iter_mut().zip(&src) {
                    p.attrs.extend(skin_save::skin_attributes(&w, s));
                }
            }
        }
        out.push((mi, prims));
    }
    Ok((out, SkinSave { skins: plans }))
}

/// Write the skins of `save` into the scene of `sd` (in memory; the joint node TRS keep the pose).
/// `rewritten`: the meshes that got the primitives of `export_meshes`.
pub fn apply_skins(sd: &mut SceneData, save: &SkinSave, rewritten: &[usize]) -> PyResult<()> {
    if save.skins.is_empty() {
        return Ok(());
    }
    let rw: std::collections::HashSet<usize> = rewritten.iter().copied().collect();
    let old_sig = structure_sig(sd);
    for e in &save.skins {
        let (si, plan) = (new_skin(sd.core_scene_mut(), e), &e.plan);
        let si = &si;
        let neutral = if plan.neutral {
            match old_neutral(sd.core_scene(), *si, plan) {
                Some(n) => Some(n),
                None => {
                    let parent = (plan.armature_node != usize::MAX).then_some(plan.armature_node);
                    Some(sd.push_node(skin_save::neutral_node_json(), parent).0)
                }
            }
        } else {
            None
        };
        skin_save::write_skin(sd.core_scene_mut(), *si, plan, neutral, &rw).map_err(rt)?;
        let k = sd_key(sd);
        EXPORTED.with(|e| e.borrow_mut().entry(k).or_default().insert(*si));
    }
    // The armatures stay the same: keep the cached ones (a new read from the new inverse bind
    // matrices would give a rest with other float rounding).
    let (k, new_sig) = (sd_key(sd), structure_sig(sd));
    CACHE.with(|c| {
        for (key, e) in c.borrow_mut().iter_mut() {
            if key.0 == k && e.0 == old_sig {
                e.0 = new_sig;
            }
        }
    });
    Ok(())
}

/// The skin index of `e`: a new skin gets a skins entry and its mesh nodes get `skin`.
fn new_skin(scene: &mut hcsmith_core::scene::Scene, e: &SkinEntry) -> usize {
    if let Some(si) = e.skin {
        return si;
    }
    let skins = scene.array_mut("skins");
    skins.push(json!({"joints": []}));
    let si = skins.len() - 1;
    for &n in &e.nodes {
        scene.array_mut("nodes")[n]["skin"] = json!(si);
    }
    si
}

/// A `neutral_bone` joint node of an earlier save in skin `si` (not a joint of `plan`).
fn old_neutral(scene: &hcsmith_core::scene::Scene, si: usize, plan: &skin_save::SkinPlan) -> Option<usize> {
    let joints = scene.skins().get(si)?.get("joints")?.as_array()?;
    joints.iter().filter_map(|j| j.as_u64().map(|j| j as usize)).find(|&j| !plan.joints.contains(&j) && scene.nodes().get(j).and_then(|n| n.get("name")).and_then(|n| n.as_str()) == Some("neutral_bone"))
}

/// `apply_skins` for a save copy of the scene (no object uids), with the rest TRS of the joints.
pub fn apply_skins_copy(copy: &mut hcsmith_core::scene::Scene, save: &SkinSave, rewritten: &[usize]) -> PyResult<()> {
    let rw: std::collections::HashSet<usize> = rewritten.iter().copied().collect();
    for e in &save.skins {
        let (si, plan) = (new_skin(copy, e), &e.plan);
        let si = &si;
        let neutral = plan.neutral.then(|| old_neutral(copy, *si, plan).unwrap_or_else(|| skin_save::add_neutral_node(copy, plan.armature_node)));
        skin_save::write_skin(copy, *si, plan, neutral, &rw).map_err(rt)?;
        skin_save::write_rest_trs(copy, plan);
    }
    Ok(())
}

/// Before a save: write the rest TRS of the joints of the skins that a flush wrote (the Blender
/// export writes the rest, `export_rest_position_armature`). Returns the old nodes for `rest_trs_end`.
pub fn rest_trs_begin(sd: &mut SceneData) -> PyResult<Vec<(usize, Value)>> {
    let skins = EXPORTED.with(|e| e.borrow().get(&sd_key(sd)).cloned().unwrap_or_default());
    let mut undo = Vec::new();
    for si in skins {
        let Some((_, node)) = (0..sd.core_scene().meshes().len()).find_map(|mi| mesh_skin(sd.core_scene(), mi).filter(|x| x.0 == si)) else { continue };
        let Some(uid) = sd.uid_of(node) else { continue };
        let Ok(arm) = read_arm(sd, Some(uid)) else { continue };
        let aw = armature::armature_world(sd.core_scene(), &arm);
        let plan = skin_save::plan_skin(&arm, &aw);
        undo.extend(skin_save::write_rest_trs(sd.core_scene_mut(), &plan));
    }
    Ok(undo)
}

/// After a save: put back the joint nodes that `rest_trs_begin` changed.
pub fn rest_trs_end(sd: &mut SceneData, undo: Vec<(usize, Value)>) {
    skin_save::restore_nodes(sd.core_scene_mut(), undo);
}

pub fn register(_py: Python<'_>, m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(armature_list, m)?)?;
    m.add_function(wrap_pyfunction!(armature_read, m)?)?;
    m.add_function(wrap_pyfunction!(pose_read, m)?)?;
    m.add_function(wrap_pyfunction!(pose_write, m)?)?;
    m.add_function(wrap_pyfunction!(pose_matrices, m)?)?;
    m.add_function(wrap_pyfunction!(pose_matrix_to_channel, m)?)?;
    m.add_function(wrap_pyfunction!(channel_matrix, m)?)?;
    m.add_function(wrap_pyfunction!(channel_from_matrix, m)?)?;
    m.add_function(wrap_pyfunction!(evaluated_positions, m)?)?;
    m.add_function(wrap_pyfunction!(skin_positions, m)?)?;
    m.add_function(wrap_pyfunction!(edit_to_rest, m)?)?;
    m.add_function(wrap_pyfunction!(edit_pose_matrices, m)?)?;
    m.add_function(wrap_pyfunction!(ebone_align_roll, m)?)?;
    m.add_function(wrap_pyfunction!(ebone_matrix, m)?)?;
    m.add_function(wrap_pyfunction!(ebone_from_matrix, m)?)?;
    m.add_function(wrap_pyfunction!(vec_roll_to_mat3, m)?)?;
    m.add_function(wrap_pyfunction!(mat3_to_vec_roll, m)?)?;
    m.add_function(wrap_pyfunction!(armature_forget, m)?)?;
    m.add_function(wrap_pyfunction!(export_skin_json, m)?)?;
    m.add_function(wrap_pyfunction!(mesh_slot_key, m)?)?;
    m.add_function(wrap_pyfunction!(pose_set_bone, m)?)?;
    m.add_function(wrap_pyfunction!(mesh_deform, m)?)?;
    m.add_function(wrap_pyfunction!(vgroup_limit_total, m)?)?;
    m.add_function(wrap_pyfunction!(vgroup_normalize_all, m)?)?;
    m.add_function(wrap_pyfunction!(armature_write_edit, m)?)?;
    m.add_function(wrap_pyfunction!(armature_apply_edit, m)?)?;
    m.add_function(wrap_pyfunction!(skin_rebind, m)?)?;
    Ok(())
}
