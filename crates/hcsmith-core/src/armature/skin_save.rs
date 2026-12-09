//! Lane M5-B2: the skin part of the glTF save (the exporter skin port on the save path).
//!
//! A save that writes a changed skinned mesh again (`topomesh::to_gltf_src`) also writes:
//! - `JOINTS_n` / `WEIGHTS_n` for each exported vertex, from the vertex groups (`export_weights`,
//!   4 influences, `UNSIGNED_BYTE` when the largest joint index of the set is below 256);
//! - the skin of the mesh node again: the joints in the exporter order (`_sort_by_name`, depth
//!   first, all bones), the inverse bind matrices of the rest, a `neutral_bone` joint when a
//!   vertex has no weight, and the JOINTS remap of the other meshes that use the skin;
//! - in the saved file only: the rest TRS of the joint nodes (`export_rest_position_armature`).
//!   The scene in memory keeps its pose.
//!
//! Joint frames: when the joint node frames are the exporter frames (the usual case for a glTF
//! skin), the inverse bind matrices and the rest TRS are the values of `export_skin` (bit-equal
//! to the Blender export). Else (for example the hcsmith armature model, whose joint frame is the
//! bone frame without the exporter axis change) the node frames stay, so that the animation
//! channels of the joints stay correct: the rest TRS come from `NodeMap::pose_to_node_trs` of
//! the rest pose and the inverse bind matrices from these rest TRS.
//!
//! Like the exporter, the save writes skinned positions and normals in world space
//! (`skin_xf`, `topomesh::to_gltf_xf`) with world inverse bind matrices. The glTF file thus keeps
//! the space of the source file (the importer moved the vertices into the mesh object space).

use super::amath::{determinant_m3, py_inverted_safe, py_mul_m4};
use super::gltf_io::{export_skin, py_decompose, AXIS_BASIS_CHANGE};
use super::{Armature, BonePose};
use crate::bmath::M4;
use crate::gltf::{Accessor, FLOAT, UNSIGNED_BYTE, UNSIGNED_SHORT};
use crate::mesh::Attribute;
use crate::scene::Scene;
use crate::topomesh::ExportXf;
use crate::Result;
use glam::{DMat4, DQuat, DVec3};
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};

/// glTF node TRS: translation, rotation (x, y, z, w), scale.
pub type Trs = ([f32; 3], [f32; 4], [f32; 3]);

/// The skin of an armature for the save.
#[derive(Clone, Debug)]
pub struct SkinPlan {
    /// The joint node of each joint, in the exporter order.
    pub joints: Vec<usize>,
    /// The bone name of each joint (the `export_weights` joint names).
    pub names: Vec<String>,
    /// The inverse bind matrices (glTF, column major), world space.
    pub inverse_bind: Vec<M4>,
    /// The rest TRS of each joint node (glTF axes).
    pub rest_trs: Vec<Trs>,
    /// True: the joint node frames are the exporter frames.
    pub exporter_frames: bool,
    /// The armature node (`usize::MAX`: the joints are scene roots).
    pub armature_node: usize,
    /// The armature object matrix (Blender space).
    pub armature_world: M4,
    /// True: a vertex has no weight; the skin gets a `neutral_bone` joint.
    pub neutral: bool,
}

/// glTF TRS (Y-up) of a Blender-space TRS (`q` = w, x, y, z).
fn trs_to_gltf(t: [f32; 3], q: [f32; 4], s: [f32; 3]) -> Trs {
    ([t[0], t[2], -t[1]], [q[1], q[3], -q[2], q[0]], [s[0], s[2], s[1]])
}

fn trs_matrix(t: &Trs) -> DMat4 {
    let (t, r, s) = t;
    DMat4::from_scale_rotation_translation(
        DVec3::new(s[0] as f64, s[1] as f64, s[2] as f64),
        DQuat::from_xyzw(r[0] as f64, r[1] as f64, r[2] as f64, r[3] as f64).normalize(),
        DVec3::new(t[0] as f64, t[1] as f64, t[2] as f64),
    )
}

fn m4_of(m: &DMat4) -> M4 {
    let a = m.to_cols_array();
    std::array::from_fn(|c| std::array::from_fn(|r| a[c * 4 + r] as f32))
}

/// The skin plan of armature `arm` (armature object matrix `armature_world`, Blender space).
pub fn plan_skin(arm: &Armature, armature_world: &M4) -> SkinPlan {
    let world = export_skin(arm, armature_world, false);
    // The rest node TRS of each bone in the node frames (glTF axes).
    let node_rest: Vec<Trs> = arm
        .maps
        .iter()
        .map(|m| {
            let (t, q, s) = m.pose_to_node_trs(&BonePose::default());
            trs_to_gltf(t, q, s)
        })
        .collect();
    let exporter_frames = world.joints.iter().zip(&world.joint_trs).all(|(&k, (_, r, _))| {
        let n = node_rest[k].1;
        let d = (r[0] * n[0] + r[1] * n[1] + r[2] * n[2] + r[3] * n[3]).abs();
        1.0 - d < 1e-4
    });
    let names: Vec<String> = world.joints.iter().map(|&k| arm.bones[k].name.clone()).collect();
    let joints: Vec<usize> = world.joints.iter().map(|&k| arm.bones[k].node).collect();
    let (inverse_bind, rest_trs) = if exporter_frames {
        (world.inverse_bind, world.joint_trs)
    } else {
        // Armature-space rest matrix of each bone from the node rest TRS (parents first).
        let mut rest_world: Vec<Option<DMat4>> = vec![None; arm.bones.len()];
        fn world_of(k: usize, arm: &Armature, local: &[Trs], out: &mut Vec<Option<DMat4>>) -> DMat4 {
            if let Some(m) = out[k] {
                return m;
            }
            let l = trs_matrix(&local[k]);
            let m = match arm.bones[k].parent {
                Some(p) => world_of(p, arm, local, out) * l,
                None => l,
            };
            out[k] = Some(m);
            m
        }
        // The armature world in glTF axes: C @ armature_world @ C^-1.
        let c = DMat4::from_cols_array(&AXIS_BASIS_CHANGE.iter().flat_map(|x| x.iter().map(|&v| v as f64)).collect::<Vec<f64>>().try_into().unwrap());
        let aw = DMat4::from_cols_array(&armature_world.iter().flat_map(|x| x.iter().map(|&v| v as f64)).collect::<Vec<f64>>().try_into().unwrap());
        let awy = c * aw * c.inverse();
        let ibm = world.joints.iter().map(|&k| m4_of(&(awy * world_of(k, arm, &node_rest, &mut rest_world)).inverse())).collect();
        (ibm, world.joints.iter().map(|&k| node_rest[k]).collect())
    };
    SkinPlan { joints, names, inverse_bind, rest_trs, exporter_frames, armature_node: arm.node, armature_world: *armature_world, neutral: false }
}

fn m3_of(m: &M4) -> [[f32; 3]; 3] {
    std::array::from_fn(|c| std::array::from_fn(|r| m[c][r]))
}

/// mathutils 3x3 `Matrix @ Matrix`: float products, double sums.
fn py_mul_m3(a: &[[f32; 3]; 3], b: &[[f32; 3]; 3]) -> [[f32; 3]; 3] {
    std::array::from_fn(|c| {
        std::array::from_fn(|r| {
            let mut dot = 0f64;
            for k in 0..3 {
                dot += (a[k][r] * b[c][k]) as f64;
            }
            dot as f32
        })
    })
}

/// mathutils 3x3 `Matrix.inverted_safe()`: adjoint / det (a zero det adds 1e-8 to the diagonal).
fn py_inverted_safe_m3(m: &[[f32; 3]; 3]) -> [[f32; 3]; 3] {
    let mut a = *m;
    let det_of = |a: &[[f32; 3]; 3]| determinant_m3(a[0][0], a[0][1], a[0][2], a[1][0], a[1][1], a[1][2], a[2][0], a[2][1], a[2][2]);
    let mut det = det_of(&a);
    if det == 0.0 {
        for (i, c) in a.iter_mut().enumerate() {
            c[i] += 1e-8;
        }
        det = det_of(&a);
        if det == 0.0 {
            return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        }
    }
    // adjoint_m3_m3 (m[col][row]).
    let adj = [
        [a[1][1] * a[2][2] - a[1][2] * a[2][1], -a[0][1] * a[2][2] + a[0][2] * a[2][1], a[0][1] * a[1][2] - a[0][2] * a[1][1]],
        [-a[1][0] * a[2][2] + a[1][2] * a[2][0], a[0][0] * a[2][2] - a[0][2] * a[2][0], -a[0][0] * a[1][2] + a[0][2] * a[1][0]],
        [a[1][0] * a[2][1] - a[1][1] * a[2][0], -a[0][0] * a[2][1] + a[0][1] * a[2][0], a[0][0] * a[1][1] - a[0][1] * a[1][0]],
    ];
    std::array::from_fn(|c| std::array::from_fn(|r| adj[c][r] / det))
}

/// The exporter transforms of a skinned mesh with object matrix `object_world` and armature
/// object matrix `armature_world` (`primitive_extract.py`, Blender space).
pub fn skin_xf(object_world: &M4, armature_world: &M4) -> ExportXf {
    let apply = py_mul_m4(&py_inverted_safe(armature_world), object_world);
    let it = py_inverted_safe_m3(&m3_of(&apply));
    let itt: [[f32; 3]; 3] = std::array::from_fn(|c| std::array::from_fn(|r| it[r][c]));
    ExportXf { loc: *object_world, normal: py_mul_m3(&m3_of(armature_world), &itt) }
}

/// `JOINTS_n` and `WEIGHTS_n` of the exported vertices: `weights` = `export_weights` of all mesh
/// vertices, `src` = the mesh vertex of each exported vertex (`to_gltf_src`).
pub fn skin_attributes(weights: &[(Vec<u32>, Vec<f32>)], src: &[u32]) -> Vec<Attribute> {
    let sets = src.iter().filter_map(|&v| weights.get(v as usize)).map(|(j, _)| j.len() / 4).max().unwrap_or(0);
    let mut out = Vec::new();
    for s in 0..sets {
        let mut js = Vec::with_capacity(src.len() * 4);
        let mut ws = Vec::with_capacity(src.len() * 4);
        for &v in src {
            match weights.get(v as usize) {
                Some((j, w)) if j.len() >= (s + 1) * 4 => {
                    js.extend(j[s * 4..s * 4 + 4].iter().map(|&x| x as f32));
                    ws.extend_from_slice(&w[s * 4..s * 4 + 4]);
                }
                _ => {
                    js.extend([0.0; 4]);
                    ws.extend([0.0; 4]);
                }
            }
        }
        // primitive_attributes.py: UNSIGNED_BYTE when max(internal_joint) < 256.
        let ct = if js.iter().all(|&x| x < 256.0) { UNSIGNED_BYTE } else { UNSIGNED_SHORT };
        out.push(Attribute { semantic: format!("JOINTS_{s}"), comps: 4, data: js, component_type: ct, normalized: false });
        out.push(Attribute::new(&format!("WEIGHTS_{s}"), 4, ws));
    }
    out
}

/// The JSON of the `neutral_bone` node (`VExportTree.add_neutral_bones`).
pub fn neutral_node_json() -> Value {
    let (t, q, s) = py_decompose(&AXIS_BASIS_CHANGE);
    let mut n = json!({"name": "neutral_bone"});
    if t != [0.0; 3] {
        n["translation"] = json!(t);
    }
    if q != [1.0, 0.0, 0.0, 0.0] {
        n["rotation"] = json!([q[1], q[2], q[3], q[0]]);
    }
    if s != [1.0; 3] {
        n["scale"] = json!(s);
    }
    n
}

/// Add the `neutral_bone` node as a child of the armature node (or as a scene root) of a scene
/// without object uids (a save copy). Returns the node index.
pub fn add_neutral_node(scene: &mut Scene, armature_node: usize) -> usize {
    let nodes = scene.array_mut("nodes");
    nodes.push(neutral_node_json());
    let ni = nodes.len() - 1;
    if armature_node < ni {
        let o = scene.array_mut("nodes")[armature_node].as_object_mut().unwrap();
        o.entry("children").or_insert_with(|| json!([])).as_array_mut().unwrap().push(json!(ni));
    } else {
        let si = scene.data.doc.get("scene").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
        if let Some(sc) = scene.array_mut("scenes").get_mut(si) {
            sc.as_object_mut().unwrap().entry("nodes").or_insert_with(|| json!([])).as_array_mut().unwrap().push(json!(ni));
        }
    }
    ni
}

fn skin_joints(scene: &Scene, si: usize) -> Vec<usize> {
    scene.skins().get(si).and_then(|s| s.get("joints")).and_then(|j| j.as_array()).map(|j| j.iter().filter_map(|x| x.as_u64().map(|x| x as usize)).collect()).unwrap_or_default()
}

/// Write skin `si` of `scene` with `plan`: the joint list, the inverse bind matrices, and the
/// JOINTS remap of the meshes that use the skin and are not in `rewritten` (those got their skin
/// attributes from `skin_attributes` with `plan.names`). `neutral`: the `neutral_bone` node.
pub fn write_skin(scene: &mut Scene, si: usize, plan: &SkinPlan, neutral: Option<usize>, rewritten: &HashSet<usize>) -> Result<()> {
    let old = skin_joints(scene, si);
    let mut joints = plan.joints.clone();
    let mut ibm = plan.inverse_bind.clone();
    if let Some(n) = neutral {
        joints.push(n);
        // (axis_basis_change @ armature_world).inverted_safe().
        ibm.push(py_inverted_safe(&py_mul_m4(&AXIS_BASIS_CHANGE, &plan.armature_world)));
    }
    let new_of: HashMap<usize, u32> = joints.iter().enumerate().map(|(i, &n)| (n, i as u32)).collect();
    let fallback = neutral.and_then(|n| new_of.get(&n).copied()).unwrap_or(0);
    let remap: Vec<u32> = old.iter().map(|n| new_of.get(n).copied().unwrap_or(fallback)).collect();
    if remap.iter().enumerate().any(|(i, &x)| x != i as u32) || old.len() != joints.len() {
        let meshes: HashSet<usize> = (0..scene.nodes().len()).filter(|&n| scene.nodes()[n].get("skin").and_then(|s| s.as_u64()) == Some(si as u64)).filter_map(|n| scene.node_mesh(n)).filter(|m| !rewritten.contains(m)).collect();
        for mi in meshes {
            let np = scene.meshes()[mi].get("primitives").and_then(|p| p.as_array()).map(|p| p.len()).unwrap_or(0);
            for pi in 0..np {
                let attrs: Vec<(String, usize)> = scene.meshes()[mi]["primitives"][pi]
                    .get("attributes")
                    .and_then(|a| a.as_object())
                    .map(|a| a.iter().filter(|(k, _)| k.starts_with("JOINTS_")).filter_map(|(k, v)| v.as_u64().map(|v| (k.clone(), v as usize))).collect())
                    .unwrap_or_default();
                for (k, ai) in attrs {
                    let Some(acc) = scene.data.accessors.get(ai) else { continue };
                    let vals: Vec<f32> = acc.to_u32().iter().map(|&j| remap.get(j as usize).copied().unwrap_or(fallback) as f32).collect();
                    let ct = if vals.iter().all(|&x| x < 256.0) { UNSIGNED_BYTE } else { UNSIGNED_SHORT };
                    let a = Accessor::from_f32(ct, 4, false, &vals);
                    let ni = scene.add_accessor(a);
                    scene.array_mut("meshes")[mi]["primitives"][pi]["attributes"][k.as_str()] = json!(ni);
                }
            }
        }
    }
    let vals: Vec<f32> = ibm.iter().flat_map(|m| m.iter().flat_map(|c| c.iter().copied())).collect();
    let mut acc = Accessor::from_f32(FLOAT, 16, false, &vals);
    acc.ty = "MAT4".into();
    let ai = scene.add_accessor(acc);
    let skin = &mut scene.array_mut("skins")[si];
    skin["joints"] = json!(joints);
    skin["inverseBindMatrices"] = json!(ai);
    Ok(())
}

/// Write the rest TRS of `plan` into the joint nodes. Returns the old node JSON (for `restore_nodes`).
pub fn write_rest_trs(scene: &mut Scene, plan: &SkinPlan) -> Vec<(usize, Value)> {
    let mut old = Vec::with_capacity(plan.joints.len());
    for (&n, (t, r, s)) in plan.joints.iter().zip(&plan.rest_trs) {
        let Some(node) = scene.array_mut("nodes").get_mut(n) else { continue };
        old.push((n, node.clone()));
        let o = node.as_object_mut().unwrap();
        o.remove("matrix");
        o.insert("translation".into(), json!(t.map(|x| x as f64)));
        o.insert("rotation".into(), json!(r.map(|x| x as f64)));
        o.insert("scale".into(), json!(s.map(|x| x as f64)));
    }
    old
}

/// Put back the node JSON that `write_rest_trs` returned.
pub fn restore_nodes(scene: &mut Scene, old: Vec<(usize, Value)>) {
    for (n, v) in old.into_iter().rev() {
        if let Some(node) = scene.array_mut("nodes").get_mut(n) {
            *node = v;
        }
    }
}
