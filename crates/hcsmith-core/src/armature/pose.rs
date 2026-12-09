//! Pose evaluation: `BKE_pchan_to_mat4`, `BKE_bone_parent_transform_calc_from_matrices`,
//! `BKE_armature_mat_bone_to_pose`, `BKE_pose_where_is_bone` and `BKE_pose_where_is` without
//! constraints (blenkernel `armature.cc`). Float32 like Blender. Lane M5-B owns this file.

use super::amath::*;
use super::bone::{InheritScale, RestBone};
use super::{BonePose, PoseValues};
use crate::bmath::{eulo_to_mat3, ObRot, M3, M4};
use crate::ops::Registry;

pub fn register(_reg: &mut Registry) {}

/// `BKE_pchan_rot_to_mat3`.
pub fn pchan_rot_to_mat3(rot: &ObRot) -> M3 {
    match *rot {
        ObRot::Euler(e, order) => eulo_to_mat3(e, order),
        ObRot::AxisAngle(axis, angle) => axis_angle_to_mat3(axis, angle),
        ObRot::Quat(q) => quat_to_mat3(normalize_qt(q)),
    }
}

/// `BKE_pchan_to_mat4` (`PoseBone.matrix_basis`): rotation times scale, and the location when the
/// bone is not connected.
pub fn pchan_to_mat4(p: &BonePose, connected: bool) -> M4 {
    let smat = size_to_mat3(p.scale);
    let rmat = pchan_rot_to_mat3(&p.rotation);
    let tmat = mul_m3(&rmat, &smat);
    let mut m = m4_from_m3(&tmat);
    if !connected {
        m[3][0] = p.location[0];
        m[3][1] = p.location[1];
        m[3][2] = p.location[2];
    }
    m
}

/// `BoneParentTransform`.
#[derive(Clone, Copy, Debug)]
pub struct BoneParentTransform {
    pub rotscale_mat: M4,
    pub loc_mat: M4,
    pub post_scale: V3,
}

/// `BKE_bone_parent_transform_calc_from_matrices` for the inherit modes FULL (with or without
/// `use_inherit_rotation`) and NONE_LEGACY, and `use_local_location`. Other inherit scale modes
/// use FULL (no file of the census uses them).
pub fn parent_transform(rb: &RestBone, offs_bone: &M4, parent_arm_mat: Option<&M4>, parent_pose_mat: Option<&M4>) -> BoneParentTransform {
    let mut bpt = BoneParentTransform { rotscale_mat: M4_IDENT, loc_mat: M4_IDENT, post_scale: [1.0; 3] };
    match (parent_pose_mat, parent_arm_mat) {
        (Some(ppose), Some(parm)) => {
            let use_rotation = rb.use_inherit_rotation;
            let mode = match rb.inherit_scale {
                InheritScale::NoneLegacy => InheritScale::NoneLegacy,
                _ => InheritScale::Full,
            };
            let full_transform = use_rotation && mode == InheritScale::Full;
            if full_transform {
                bpt.rotscale_mat = mul_m4(ppose, offs_bone);
            } else {
                let mut tmat;
                if use_rotation {
                    tmat = *ppose;
                    if mode == InheritScale::NoneLegacy {
                        // normalize_m4: each axis to unit length.
                        for c in 0..3 {
                            let (n, _) = normalize3([tmat[c][0], tmat[c][1], tmat[c][2]]);
                            tmat[c][0] = n[0];
                            tmat[c][1] = n[1];
                            tmat[c][2] = n[2];
                        }
                    }
                } else {
                    tmat = *parm;
                    if mode == InheritScale::Full {
                        let s = mat4_to_size(ppose);
                        rescale_m4(&mut tmat, s);
                    }
                }
                bpt.rotscale_mat = mul_m4(&tmat, offs_bone);
            }
            if !rb.use_local_location {
                let mut bone_loc = M4_IDENT;
                let l = mul_m4_v3(ppose, [offs_bone[3][0], offs_bone[3][1], offs_bone[3][2]]);
                bone_loc[3][0] = l[0];
                bone_loc[3][1] = l[1];
                bone_loc[3][2] = l[2];
                let tmat3 = m3_from_m4(ppose);
                let bone_rotscale = mul_m3(&tmat3, &M3_IDENT);
                let tmat4 = m4_from_m3(&bone_rotscale);
                bpt.loc_mat = mul_m4(&bone_loc, &tmat4);
            } else if !full_transform {
                bpt.loc_mat = mul_m4(ppose, offs_bone);
            } else {
                bpt.loc_mat = bpt.rotscale_mat;
            }
        }
        _ => {
            bpt.rotscale_mat = *offs_bone;
            if !rb.use_local_location {
                bpt.loc_mat = M4_IDENT;
                bpt.loc_mat[3][0] = offs_bone[3][0];
                bpt.loc_mat[3][1] = offs_bone[3][1];
                bpt.loc_mat[3][2] = offs_bone[3][2];
            } else {
                bpt.loc_mat = bpt.rotscale_mat;
            }
        }
    }
    bpt
}

/// `BKE_bone_parent_transform_apply`.
pub fn parent_transform_apply(bpt: &BoneParentTransform, inmat: &M4) -> M4 {
    let tmploc = [inmat[3][0], inmat[3][1], inmat[3][2]];
    let mut out = mul_m4(&bpt.rotscale_mat, inmat);
    let l = mul_m4_v3(&bpt.loc_mat, tmploc);
    out[3][0] = l[0];
    out[3][1] = l[1];
    out[3][2] = l[2];
    rescale_m4(&mut out, bpt.post_scale);
    out
}

/// `BKE_bone_parent_transform_calc_from_pchan` for rest bone `k` with the pose matrices of the
/// bones before it.
pub fn parent_transform_of(rest: &[RestBone], k: usize, pose_mats: &[M4]) -> BoneParentTransform {
    let rb = &rest[k];
    match rb.parent {
        Some(p) => {
            let offs = super::bone::offset_matrix(&rb.bone_mat, rb.head, rest[p].length);
            parent_transform(rb, &offs, Some(&rest[p].arm_mat), Some(&pose_mats[p]))
        }
        None => parent_transform(rb, &rb.arm_mat, None, None),
    }
}

/// `BKE_pose_where_is` without constraints and IK: the pose matrix (`PoseBone.matrix`, armature
/// space) of each rest bone. `pose.bones[k]` is the channel of `rest[k]`; a missing channel is
/// the rest channel.
pub fn where_is(rest: &[RestBone], pose: &[BonePose]) -> Vec<M4> {
    let mut out: Vec<M4> = Vec::with_capacity(rest.len());
    for k in 0..rest.len() {
        let p = pose.get(k).copied().unwrap_or_default();
        let chan = pchan_to_mat4(&p, rest[k].use_connect);
        let bpt = parent_transform_of(rest, k, &out);
        out.push(parent_transform_apply(&bpt, &chan));
    }
    out
}

/// `ARM_RESTPOS`: the pose matrices are the rest matrices.
pub fn where_is_rest(rest: &[RestBone]) -> Vec<M4> {
    rest.iter().map(|b| b.arm_mat).collect()
}

/// The deform matrices (`chan_mat` after `BKE_pose_where_is`): pose_mat * arm_mat^-1.
pub fn deform_matrices(rest: &[RestBone], pose_mats: &[M4]) -> Vec<M4> {
    rest.iter().zip(pose_mats).map(|(b, pm)| mul_m4(pm, &invert_m4(&b.arm_mat).0)).collect()
}

/// `PoseBone.head` and `PoseBone.tail` of a pose matrix (`BKE_pose_where_is_bone_tail`).
pub fn pose_head_tail(pose_mat: &M4, length: f32) -> (V3, V3) {
    let head = [pose_mat[3][0], pose_mat[3][1], pose_mat[3][2]];
    let vec = scale3([pose_mat[1][0], pose_mat[1][1], pose_mat[1][2]], length);
    (head, add3(head, vec))
}

/// `BKE_armature_mat_pose_to_bone` (`PoseBone.matrix` setter, then `BKE_pchan_apply_mat4`): the
/// channel matrix of rest bone `k` for the armature-space matrix `inmat`.
pub fn mat_pose_to_bone(rest: &[RestBone], k: usize, pose_mats: &[M4], inmat: &M4) -> M4 {
    let bpt = parent_transform_of(rest, k, pose_mats);
    let inv = BoneParentTransform {
        rotscale_mat: invert_m4(&bpt.rotscale_mat).0,
        loc_mat: invert_m4(&bpt.loc_mat).0,
        post_scale: bpt.post_scale.map(|s| if s != 0.0 { 1.0 / s } else { 0.0 }),
    };
    parent_transform_apply(&inv, inmat)
}

/// `BKE_pchan_apply_mat4(pchan, mat, use_compat)`: the channel values of a basis matrix, in the
/// rotation mode of `old` (the old Euler values are used for a compatible Euler).
pub fn pchan_apply_mat4(mat: &M4, old: &BonePose, use_compat: bool) -> BonePose {
    let (loc, rot, size) = crate::bmath::mat4_to_loc_rot_size(mat);
    let rotation = match old.rotation {
        ObRot::Quat(_) => ObRot::Quat(crate::bmath::mat3_normalized_to_quat(&rot)),
        ObRot::AxisAngle(..) => {
            // mat3_normalized_to_axis_angle: via the quaternion (quat_to_axis_angle).
            let q = crate::bmath::mat3_normalized_to_quat(&rot);
            let ha = q[0].clamp(-1.0, 1.0).acos();
            let si = ha.sin();
            let axis = if si.abs() < 1e-30 { [0.0, 1.0, 0.0] } else { [q[1] / si, q[2] / si, q[3] / si] };
            ObRot::AxisAngle(axis, ha * 2.0)
        }
        ObRot::Euler(old_e, order) => {
            if use_compat {
                ObRot::Euler(crate::bmath::mat3_normalized_to_compatible_eulo(old_e, order, &rot), order)
            } else {
                ObRot::Euler(crate::bmath::mat3_normalized_to_compatible_eulo([0.0; 3], order, &rot), order)
            }
        }
    };
    BonePose { location: loc, rotation, scale: size }
}

/// The pose matrices of a pose (rest bones from `Armature::rest_bones`).
pub fn evaluate_rest(rest: &[RestBone], pose: &PoseValues) -> Vec<M4> {
    where_is(rest, &pose.bones)
}

#[cfg(test)]
mod tests {
    use super::super::bone::{armature_from_edit, EditBone};
    use super::*;

    #[test]
    fn rest_pose_is_arm_mat() {
        let mut eb = vec![EditBone::new("a"), EditBone::new("b")];
        eb[0].tail = [0.0, 0.0, 1.0];
        eb[1].head = [0.0, 0.0, 1.0];
        eb[1].tail = [0.3, 0.2, 1.8];
        eb[1].parent = Some(0);
        eb[1].roll = 0.4;
        let rest = armature_from_edit(&mut eb);
        let pm = where_is(&rest, &[BonePose::default(), BonePose::default()]);
        for (b, m) in rest.iter().zip(&pm) {
            assert!(max_diff_m4(&b.arm_mat, m) < 1e-6);
        }
        // A rotation of the root moves the child head.
        let mut p = vec![BonePose::default(); 2];
        p[0].rotation = ObRot::Euler([0.0, 1.0, 0.0], 1);
        let pm = where_is(&rest, &p);
        let (h, _) = pose_head_tail(&pm[1], rest[1].length);
        assert!((h[2] - 1.0).abs() < 1e-5 && h[0].abs() < 1e-5);
        // pose_to_bone gives the channel back.
        let basis = mat_pose_to_bone(&rest, 0, &pm, &pm[0]);
        assert!(max_diff_m4(&basis, &pchan_to_mat4(&p[0], false)) < 1e-5);
    }
}

/// `POSE_OT_armature_apply` with `selected = false`: for each bone,
/// `applyarmature_set_edit_position` (head = pose head, tail = pose tail, roll from the pose
/// matrix with `mat3_vec_to_roll`). `edit`, `pose_mats` and `lengths` are in the same order. The
/// caller then runs `ED_armature_from_edit` and resets the pose channels.
pub fn apply_pose_as_rest(edit: &[super::bone::EditBone], pose_mats: &[M4], lengths: &[f32]) -> Vec<super::bone::EditBone> {
    edit.iter()
        .zip(pose_mats)
        .zip(lengths)
        .map(|((e, pm), &len)| {
            let mut e = e.clone();
            let (head, tail) = pose_head_tail(pm, len);
            e.head = head;
            e.tail = tail;
            let delta = sub3(e.tail, e.head);
            let pmat = m3_from_m4(pm);
            e.roll = super::bone::mat3_vec_to_roll(&pmat, delta);
            e
        })
        .collect()
}
