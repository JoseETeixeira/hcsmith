//! Armatures, bones, poses and skin deform. Lane M5-B owns this folder.
//!
//! Blender source: blenkernel `armature.cc` (`BKE_armature_where_is`, `vec_roll_to_mat3`,
//! `mat3_vec_to_roll`, `BKE_pose_where_is` without constraints), `armature_deform.cc`, the edit
//! bone code of `editors/armature` and the glTF importer (`vnode.py`, `node.py`). The types and
//! signatures below are the M5 step-0 contract: lane M5-C (actions, retarget) and M-MB code
//! against them. Change a signature only with the lead.
//!
//! Matrices are `m[col][row]` like Blender `float[4][4]` (`crate::bmath::M4`). All values are in
//! Blender space (Z-up), armature space for bones.
//!
//! Model in glTF (see `gltf_io`): a glTF skin gives an armature with the importer rules (rest at
//! the bind pose, `bone_heuristic`); an armature node with `extras.hcsmith_armature` and joints
//! with `extras.hcsmith_bone` give the hcsmith model (joint frame = bone frame). In both models the
//! joint node TRS hold the pose; `NodeMap` converts between node TRS and pose channels.

pub mod amath;
pub mod bone;
pub mod deform;
pub mod gltf_io;
pub mod pose;
pub mod skin_save;
pub mod vgroup;

pub use bone::InheritScale;

use crate::bmath::{ObRot, M4};
use crate::ops::Registry;
use crate::scene::Scene;
use crate::Result;

/// One bone in Blender order (depth first, parents before children).
#[derive(Clone, Debug)]
pub struct Bone {
    pub name: String,
    /// Index of the parent bone in `Armature::bones`.
    pub parent: Option<usize>,
    /// The glTF joint node of the bone.
    pub node: usize,
    /// Rest head and tail in armature space (`Bone.head_local`, `Bone.tail_local`).
    pub head: [f32; 3],
    pub tail: [f32; 3],
    /// The edit bone roll (`EditBone.roll`, armature space).
    pub roll: f32,
    pub use_connect: bool,
    pub use_deform: bool,
    /// `Bone.matrix_local`: the rest matrix in armature space (`arm_mat`).
    pub matrix_local: M4,
    pub length: f32,
    /// `Bone.use_inherit_rotation` (false = `BONE_HINGE`).
    pub use_inherit_rotation: bool,
    /// `Bone.use_local_location`.
    pub use_local_location: bool,
    /// `Bone.inherit_scale`.
    pub inherit_scale: InheritScale,
}

/// How the TRS of a joint node maps to the pose channels of its bone (glTF importer
/// `create_bones`): `vnode.trs()` = (rot_after) (node TRS) (rot_before), and
/// pose location = edit_r^-1 (t - edit_t), pose rotation = edit_r^-1 r.
#[derive(Clone, Copy, Debug)]
pub struct NodeMap {
    pub edit_t: [f32; 3],
    pub edit_r: [f32; 4],
    pub rot_before: [f32; 4],
    pub rot_after: [f32; 4],
    /// The rotation mode of the channel (`rotmode`: 0 quaternion, 1..6 Euler, -1 axis angle).
    pub rotation_mode: i32,
}

/// An armature object: the glTF node of the armature and its bones.
#[derive(Clone, Debug)]
pub struct Armature {
    pub name: String,
    /// The armature node (`extras.hcsmith_armature`, or the importer armature node).
    /// `usize::MAX`: the importer made the armature from its dummy root (the joints are scene
    /// roots); the armature object matrix is then the unit matrix.
    pub node: usize,
    pub bones: Vec<Bone>,
    /// One `NodeMap` for each bone.
    pub maps: Vec<NodeMap>,
}

/// The pose channel values of one bone (`PoseBone.location`, rotation in its mode, `scale`).
#[derive(Clone, Copy, Debug)]
pub struct BonePose {
    pub location: [f32; 3],
    pub rotation: ObRot,
    pub scale: [f32; 3],
}

impl Default for BonePose {
    fn default() -> Self {
        BonePose { location: [0.0; 3], rotation: ObRot::Quat([1.0, 0.0, 0.0, 0.0]), scale: [1.0; 3] }
    }
}

/// The pose of an armature: one `BonePose` for each bone, in `Armature::bones` order.
#[derive(Clone, Debug, Default)]
pub struct PoseValues {
    pub bones: Vec<BonePose>,
}

impl PoseValues {
    /// The rest pose of `arm` (identity channels).
    pub fn rest(arm: &Armature) -> PoseValues {
        PoseValues {
            bones: arm
                .bones
                .iter()
                .zip(arm.maps.iter().map(Some).chain(std::iter::repeat(None)))
                .map(|(_, m)| {
                    let mut p = BonePose::default();
                    match m.map(|m| m.rotation_mode).unwrap_or(0) {
                        0 => {}
                        -1 => p.rotation = ObRot::AxisAngle([0.0, 1.0, 0.0], 0.0),
                        o => p.rotation = ObRot::Euler([0.0; 3], o),
                    }
                    p
                })
                .collect(),
        }
    }
}

impl Armature {
    /// Read the armature of node `node` from the scene: bones in Blender order, rest at the bind
    /// pose (lane C rule), heads, tails and rolls from the hcsmith model or from the glTF importer
    /// rule (`bone_heuristic` BLENDER). `node` can be the armature node, a bone node or a skinned
    /// mesh node; `usize::MAX` is the dummy root armature.
    pub fn from_scene(scene: &Scene, node: usize) -> Result<Armature> {
        Ok(gltf_io::read_armature(scene, node, &gltf_io::ImportSettings::default())?.0)
    }

    /// `from_scene` and the pose of the node TRS (`pose.bones[]` after the import).
    pub fn from_scene_with_pose(scene: &Scene, node: usize) -> Result<(Armature, PoseValues)> {
        gltf_io::read_armature(scene, node, &gltf_io::ImportSettings::default())
    }

    /// The index of the bone with this name.
    pub fn bone(&self, name: &str) -> Option<usize> {
        self.bones.iter().position(|b| b.name == name)
    }

    /// The edit bones of the armature (head, tail, roll and flags).
    pub fn edit_bones(&self) -> Vec<bone::EditBone> {
        self.bones
            .iter()
            .map(|b| bone::EditBone {
                name: b.name.clone(),
                parent: b.parent,
                head: b.head,
                tail: b.tail,
                roll: b.roll,
                use_connect: b.use_connect,
                use_deform: b.use_deform,
                use_inherit_rotation: b.use_inherit_rotation,
                use_local_location: b.use_local_location,
                inherit_scale: b.inherit_scale,
            })
            .collect()
    }

    /// The rest bones (`ED_armature_from_edit`) in `bones` order.
    pub fn rest_bones(&self) -> Vec<bone::RestBone> {
        let mut eb = self.edit_bones();
        let mut rest = bone::armature_from_edit(&mut eb);
        // `bones` is in Blender order already; keep its order if the edit order differs.
        if rest.iter().enumerate().any(|(k, r)| r.edit != k) {
            let mut by_edit: Vec<Option<bone::RestBone>> = vec![None; rest.len()];
            let pos: Vec<usize> = rest.iter().map(|r| r.edit).collect();
            for r in rest.drain(..) {
                let e = r.edit;
                by_edit[e] = Some(r);
            }
            rest = by_edit.into_iter().map(|r| r.unwrap()).collect();
            for r in rest.iter_mut() {
                r.parent = r.parent.map(|p| pos[p]);
            }
        }
        rest
    }
}

/// `BKE_pose_where_is` without constraints: the pose matrix (`PoseBone.matrix`, armature space)
/// of each bone, in `Armature::bones` order.
pub fn evaluate(arm: &Armature, pose: &PoseValues) -> Vec<M4> {
    pose::where_is(&arm.rest_bones(), &pose.bones)
}

/// The world matrices of the bones: `armature_world @ pose_mat` (Blender space, Z-up).
pub fn evaluate_world(arm: &Armature, armature_world: &M4, pose: &PoseValues) -> Vec<M4> {
    evaluate(arm, pose).iter().map(|m| amath::mul_m4(armature_world, m)).collect()
}

/// The world matrix (Blender space) of the armature object of `arm` in `scene`.
pub fn armature_world(scene: &Scene, arm: &Armature) -> M4 {
    gltf_io::armature_world(scene, arm)
}

/// World joint positions (`matrix_world @ pose_bone.head`) of a pose, in `bones` order.
pub fn world_heads(arm: &Armature, armature_world: &M4, pose: &PoseValues) -> Vec<[f32; 3]> {
    evaluate_world(arm, armature_world, pose).iter().map(|m| [m[3][0], m[3][1], m[3][2]]).collect()
}

fn param(name: &'static str, ty: crate::ops::PType, default: Option<serde_json::Value>, doc: &'static str) -> crate::ops::Param {
    crate::ops::Param { name, ty, default, choices: &[], doc }
}

/// The `pose` op: set pose channels (Euler XYZ in degrees) and write the joint node TRS.
fn pose_op(ctx: &mut crate::ops::Ctx, a: &crate::ops::Args) -> Result<serde_json::Value> {
    use serde_json::{json, Value};
    let scene = &mut ctx.scene;
    let node = match a.opt_str("armature") {
        Some(n) => (0..scene.nodes().len()).find(|&i| scene.node_name(i) == n).ok_or_else(|| crate::Error::msg(format!("no node named '{n}'")))?,
        None => {
            let l = gltf_io::list_armatures(scene);
            if l.len() != 1 {
                let names: Vec<String> = l.iter().map(|&n| if n == usize::MAX { "(root)".into() } else { scene.node_name(n).to_string() }).collect();
                return Err(crate::Error::msg(format!("give armature: the scene has {} armatures [{}]", l.len(), names.join(", "))));
            }
            l[0]
        }
    };
    let (arm, mut pose) = Armature::from_scene_with_pose(scene, node)?;
    if a.bool("reset") {
        pose = PoseValues::rest(&arm);
    }
    let bones = a.raw("bones").as_object().ok_or_else(|| crate::Error::msg("bones: an object {bone name: {rot_deg, loc, scale}}"))?;
    let v3 = |v: &Value| -> Option<[f32; 3]> {
        let x = v.as_array()?;
        (x.len() == 3).then(|| [x[0].as_f64().unwrap_or(0.0) as f32, x[1].as_f64().unwrap_or(0.0) as f32, x[2].as_f64().unwrap_or(0.0) as f32])
    };
    let mut changed = Vec::new();
    for (name, ch) in bones {
        let k = arm.bone(name).ok_or_else(|| crate::Error::msg(format!("no bone '{name}'. Bones: {}", arm.bones.iter().map(|b| b.name.as_str()).collect::<Vec<_>>().join(", "))))?;
        let p = &mut pose.bones[k];
        if let Some(r) = ch.get("rot_deg").and_then(v3) {
            p.rotation = ObRot::Euler([r[0].to_radians(), r[1].to_radians(), r[2].to_radians()], 1);
        }
        if let Some(l) = ch.get("loc").and_then(v3) {
            p.location = l;
        }
        if let Some(s) = ch.get("scale").and_then(v3) {
            p.scale = s;
        }
        changed.push(k);
    }
    gltf_io::write_pose(scene, &arm, &pose)?;
    let heads = world_heads(&arm, &armature_world(scene, &arm), &pose);
    let out: serde_json::Map<String, Value> = changed.iter().map(|&k| (arm.bones[k].name.clone(), json!(heads[k]))).collect();
    Ok(json!({"armature": arm.name, "bones": arm.bones.len(), "world_heads": out}))
}

/// Add the armature ops.
pub fn register(reg: &mut Registry) {
    use crate::ops::PType;
    reg.add(crate::ops::OpSpec {
        name: "pose",
        group: "rig",
        doc: "Pose an armature: per bone rot_deg (Euler XYZ, degrees, bone axes, relative to the rest), loc, scale; writes the joint node TRS. Returns world bone heads (Blender Z-up).",
        params: vec![
            param("bones", PType::Any, None, "{bone: {rot_deg, loc, scale}}"),
            param("armature", PType::Str, Some(serde_json::Value::Null), "armature, bone or skinned mesh node; default: the only one"),
            param("reset", PType::Bool, Some(serde_json::json!(false)), "start from the rest pose"),
        ],
        run: std::sync::Arc::new(pose_op),
    });
    bone::register(reg);
    pose::register(reg);
    deform::register(reg);
    gltf_io::register(reg);
}
