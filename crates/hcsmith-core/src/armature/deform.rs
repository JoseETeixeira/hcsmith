//! Skin deform: `armature_deform.cc` (`armature_vert_task_with_mixer` with
//! `BoneDeformLinearMixer`, vertex groups, `use_deform`, no envelopes, no B-Bones, no dual
//! quaternions) and the evaluated mesh of a skinned glTF mesh. Lane M5-B owns this file.

use super::amath::*;
use super::bone::RestBone;
use super::{Armature, PoseValues};
use crate::bmath::M4;
use crate::ops::Registry;
use crate::scene::Scene;
use crate::{Error, Result};

pub fn register(_reg: &mut Registry) {}

/// The armature modifier settings that this port supports.
#[derive(Clone, Debug)]
pub struct DeformOptions {
    /// `use_vertex_groups` (`ARM_DEF_VGROUP`).
    pub use_vertex_groups: bool,
    /// `vertex_group` (a mask group name; empty = none) and `invert_vertex_group`.
    pub vertex_group: String,
    pub invert_vertex_group: bool,
}

impl Default for DeformOptions {
    fn default() -> Self {
        DeformOptions { use_vertex_groups: true, vertex_group: String::new(), invert_vertex_group: false }
    }
}

/// `BKE_armature_deform_coords_with_mesh` (linear blend): deform `coords` (target object space)
/// in place. `chan_mats` are the deform matrices (`pose::deform_matrices`) in `rest` order,
/// `group_names` the vertex groups of the target (`defbase`), `dverts` the weights of each vertex
/// (group index, weight) in `MDeformWeight` order. `target_world` and `armature_world` are the
/// object matrices.
#[allow(clippy::too_many_arguments)]
pub fn armature_deform(
    arm: &Armature,
    rest: &[RestBone],
    chan_mats: &[M4],
    group_names: &[String],
    dverts: &[Vec<(u32, f32)>],
    coords: &mut [[f32; 3]],
    target_world: &M4,
    armature_world: &M4,
    opt: &DeformOptions,
) {
    // pose_channel_by_vertex_group: the deforming bone of each group name.
    let by_group: Vec<Option<usize>> = group_names
        .iter()
        .map(|g| {
            let k = arm.bones.iter().position(|b| &b.name == g)?;
            if rest[k].use_deform { Some(k) } else { None }
        })
        .collect();
    let def_nr: Option<usize> = if opt.vertex_group.is_empty() { None } else { group_names.iter().position(|g| g == &opt.vertex_group) };
    // armature_to_target = target_world^-1 * armature_world; target_to_armature = its inverse.
    let (tw_inv, _) = invert_m4(target_world);
    let a2t = mul_m4(&tw_inv, armature_world);
    let (t2a, _) = invert_m4(&a2t);
    for (i, co_in) in coords.iter_mut().enumerate() {
        let dvert = dverts.get(i);
        let mut armature_weight = 1.0f32;
        if let (Some(d), Some(nr)) = (dvert, def_nr) {
            let mask = d.iter().find(|(g, _)| *g as usize == nr).map(|(_, w)| *w).unwrap_or(0.0);
            armature_weight = if opt.invert_vertex_group { 1.0 - mask } else { mask };
            if armature_weight == 0.0 {
                continue;
            }
        }
        let mut co = mul_m4_v3(&t2a, *co_in);
        let mut contrib = 0f32;
        let mut delta = [0f32; 3];
        if opt.use_vertex_groups {
            if let Some(d) = dvert {
                for &(g, w) in d {
                    let Some(Some(k)) = by_group.get(g as usize) else { continue };
                    if w == 0.0 {
                        continue;
                    }
                    let p = mul_m4_v3(&chan_mats[*k], co);
                    let dd = sub3(p, co);
                    delta = add3(delta, [w * dd[0], w * dd[1], w * dd[2]]);
                    contrib += w;
                }
            }
        }
        const CONTRIB_THRESHOLD: f32 = 0.0001;
        if contrib > CONTRIB_THRESHOLD {
            let scale_factor = armature_weight / contrib;
            co = add3(co, scale3(delta, scale_factor));
        }
        *co_in = mul_m4_v3(&a2t, co);
    }
}

/// The evaluated vertex positions (mesh object space) of the skinned mesh node `mesh_node`: the
/// bind-pose vertices of the glTF importer, deformed by the pose of the joint node TRS (or the
/// rest when `rest_position` is true, `pose_position = 'REST'`). The mesh object follows the
/// importer rule (child of the armature with the unit matrix), so the object matrices are equal.
pub fn evaluated_positions(scene: &Scene, mesh_node: usize, pose: Option<&PoseValues>, rest_position: bool) -> Result<Vec<[f32; 3]>> {
    let mi = scene.node_mesh(mesh_node).ok_or_else(|| Error::msg(format!("node {} has no mesh", scene.node_name(mesh_node))))?;
    let (m, _) = crate::topomesh::from_gltf(scene, mi)?;
    let (arm, file_pose) = Armature::from_scene_with_pose(scene, mesh_node)?;
    let pose = pose.cloned().unwrap_or(file_pose);
    let rest = arm.rest_bones();
    let pm = if rest_position { super::pose::where_is_rest(&rest) } else { super::pose::where_is(&rest, &pose.bones) };
    let chan = super::pose::deform_matrices(&rest, &pm);
    let mut co = m.positions.clone();
    let aw = super::armature_world(scene, &arm);
    armature_deform(&arm, &rest, &chan, &m.vertex_groups, &m.dverts, &mut co, &aw, &aw, &DeformOptions::default());
    Ok(co)
}

/// `evaluated_positions` with an armature that the caller holds (the rest stays fixed when the
/// node TRS changes).
pub fn evaluated_positions_arm(scene: &Scene, mesh_node: usize, arm: &Armature, pose: &PoseValues, rest_position: bool) -> Result<Vec<[f32; 3]>> {
    let mi = scene.node_mesh(mesh_node).ok_or_else(|| Error::msg(format!("node {} has no mesh", scene.node_name(mesh_node))))?;
    let (m, _) = crate::topomesh::from_gltf(scene, mi)?;
    let aw = super::armature_world(scene, arm);
    Ok(deform_points(arm, &aw, &aw, &m.positions, &m.vertex_groups, &m.dverts, pose, rest_position))
}

/// Deform points (object space of the target) with an armature, a pose, the vertex groups and
/// weights of the target, its world matrix and the armature world matrix.
#[allow(clippy::too_many_arguments)]
pub fn deform_points(arm: &Armature, armature_world: &M4, target_world: &M4, positions: &[[f32; 3]], groups: &[String], dverts: &[Vec<(u32, f32)>], pose: &PoseValues, rest_position: bool) -> Vec<[f32; 3]> {
    let rest = arm.rest_bones();
    let pm = if rest_position { super::pose::where_is_rest(&rest) } else { super::pose::where_is(&rest, &pose.bones) };
    let chan = super::pose::deform_matrices(&rest, &pm);
    let mut co = positions.to_vec();
    armature_deform(arm, &rest, &chan, groups, dverts, &mut co, target_world, armature_world, &DeformOptions::default());
    co
}
