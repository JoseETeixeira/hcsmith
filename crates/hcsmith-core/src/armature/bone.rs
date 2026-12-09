//! Bone rest data: `vec_roll_to_mat3`, `mat3_vec_to_roll` and `BKE_armature_where_is` (blenkernel
//! `armature.cc`), the edit bone helpers of `armature_utils.cc` and `armature_edit.cc`
//! (`ED_armature_ebone_to_mat3`, `ED_armature_ebone_roll_to_vector`, `ED_armature_from_edit`) and
//! the RNA `EditBone.length` setter. Float32 like Blender. Lane M5-B owns this file.

use super::amath::*;
use crate::bmath::{M3, M4};
use crate::ops::Registry;

pub fn register(_reg: &mut Registry) {}

/// `vec_roll_to_mat3_normalized`: the rotation that takes +Y to the unit vector `nor`, then the roll
/// about `nor`.
pub fn vec_roll_to_mat3_normalized(nor: V3, roll: f32) -> M3 {
    const SAFE_THRESHOLD: f32 = 6.1e-3;
    const CRITICAL_THRESHOLD: f32 = 2.5e-4;
    const THRESHOLD_SQUARED: f32 = CRITICAL_THRESHOLD * CRITICAL_THRESHOLD;
    let (x, y, z) = (nor[0], nor[1], nor[2]);
    let mut theta = 1.0f32 + y;
    let theta_alt = x * x + z * z;
    let mut b = [[0f32; 3]; 3];
    if theta > SAFE_THRESHOLD || theta_alt > THRESHOLD_SQUARED {
        b[0][1] = -x;
        b[1][0] = x;
        b[1][1] = y;
        b[1][2] = z;
        b[2][1] = -z;
        if theta <= SAFE_THRESHOLD {
            theta = theta_alt * 0.5 + theta_alt * theta_alt * 0.125;
        }
        b[0][0] = 1.0 - x * x / theta;
        b[2][2] = 1.0 - z * z / theta;
        b[2][0] = -x * z / theta;
        b[0][2] = b[2][0];
    } else {
        b = M3_IDENT;
        b[0][0] = -1.0;
        b[1][1] = -1.0;
    }
    let r = axis_angle_normalized_to_mat3(nor, roll);
    mul_m3(&r, &b)
}

/// `vec_roll_to_mat3`: normalize `vec` first.
pub fn vec_roll_to_mat3(vec: V3, roll: f32) -> M3 {
    vec_roll_to_mat3_normalized(normalize3(vec).0, roll)
}

/// `mat3_vec_to_roll`: the roll of `mat` about `vec` (the twist of `vec_roll_to_mat3(vec, 0)^-1 * mat`).
pub fn mat3_vec_to_roll(mat: &M3, vec: V3) -> f32 {
    let vecmat = vec_roll_to_mat3(vec, 0.0);
    let (vecmatinv, _) = invert_m3(&vecmat);
    let rollmat = mul_m3(&vecmatinv, mat);
    let q = mat3_to_quat(&rollmat);
    quat_split_swing_and_twist_angle(q, 1)
}

/// `mat3_to_vec_roll`: (Y axis, roll).
pub fn mat3_to_vec_roll(mat: &M3) -> (V3, f32) {
    (mat[1], mat3_vec_to_roll(mat, mat[1]))
}

/// `quat_split_swing_and_twist` (the returned twist angle only).
pub fn quat_split_swing_and_twist_angle(q_in: Q4, axis: usize) -> f32 {
    let q = if q_in[0] < 0.0 { [-q_in[0], -q_in[1], -q_in[2], -q_in[3]] } else { q_in };
    let t = q[axis + 1].atan2(q[0]);
    2.0 * t
}

/// `BONE_INHERIT_SCALE_*` values (`Bone.inherit_scale`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum InheritScale {
    #[default]
    Full,
    FixShear,
    Average,
    None,
    NoneLegacy,
    Aligned,
}

impl InheritScale {
    pub fn name(self) -> &'static str {
        match self {
            InheritScale::Full => "FULL",
            InheritScale::FixShear => "FIX_SHEAR",
            InheritScale::Average => "AVERAGE",
            InheritScale::None => "NONE",
            InheritScale::NoneLegacy => "NONE_LEGACY",
            InheritScale::Aligned => "ALIGNED",
        }
    }
    pub fn from_name(s: &str) -> Option<InheritScale> {
        Some(match s {
            "FULL" => InheritScale::Full,
            "FIX_SHEAR" => InheritScale::FixShear,
            "AVERAGE" => InheritScale::Average,
            "NONE" => InheritScale::None,
            "NONE_LEGACY" => InheritScale::NoneLegacy,
            "ALIGNED" => InheritScale::Aligned,
            _ => return None,
        })
    }
}

/// An edit bone (`EditBone`): head, tail and roll in armature space. `ED_armature_ebone_add` sets
/// the defaults: no connect, deform on, full inheritance.
#[derive(Clone, Debug)]
pub struct EditBone {
    pub name: String,
    pub parent: Option<usize>,
    pub head: V3,
    pub tail: V3,
    pub roll: f32,
    pub use_connect: bool,
    pub use_deform: bool,
    /// False: `BONE_HINGE`.
    pub use_inherit_rotation: bool,
    /// False: `BONE_NO_LOCAL_LOCATION`.
    pub use_local_location: bool,
    pub inherit_scale: InheritScale,
}

impl EditBone {
    pub fn new(name: &str) -> EditBone {
        EditBone {
            name: name.to_string(),
            parent: None,
            head: [0.0; 3],
            tail: [0.0; 3],
            roll: 0.0,
            use_connect: false,
            use_deform: true,
            use_inherit_rotation: true,
            use_local_location: true,
            inherit_scale: InheritScale::Full,
        }
    }

    /// RNA `EditBone.length` getter (`len_v3v3`).
    pub fn length(&self) -> f32 {
        len3(sub3(self.tail, self.head))
    }

    /// RNA `EditBone.length` setter: the tail moves along the bone (a zero bone points along +Z).
    pub fn set_length(&mut self, length: f32) {
        let (mut d, l) = normalize3(sub3(self.tail, self.head));
        if l == 0.0 {
            d[2] = 1.0;
        }
        self.tail = madd3(self.head, d, length);
    }

    /// `EditBone.align_roll(vector)`: `ED_armature_ebone_roll_to_vector(bone, vector, false)`.
    pub fn align_roll(&mut self, align_axis: V3) {
        self.roll = ebone_roll_to_vector(self.head, self.tail, align_axis, false);
    }
}

/// `ED_armature_ebone_roll_to_vector`.
pub fn ebone_roll_to_vector(head: V3, tail: V3, align_axis: V3, axis_only: bool) -> f32 {
    let (nor, l) = normalize3(sub3(tail, head));
    if l <= f32::EPSILON || dot3(align_axis, nor).abs() >= 1.0 - f32::EPSILON {
        return 0.0;
    }
    let mat = vec_roll_to_mat3_normalized(nor, 0.0);
    let vec = project_v3_v3v3_normalized(align_axis, nor);
    let mut proj = sub3(align_axis, vec);
    if axis_only && angle_v3v3(proj, mat[2]) > std::f32::consts::FRAC_PI_2 {
        proj = [-proj[0], -proj[1], -proj[2]];
    }
    let roll = angle_v3v3(proj, mat[2]);
    let vec = cross3(mat[2], proj);
    if dot3(vec, nor) < 0.0 { -roll } else { roll }
}

/// `ED_armature_ebone_to_mat3`: a zero bone uses the direction and roll of its parent.
pub fn ebone_to_mat3(bones: &[EditBone], i: usize) -> M3 {
    let b = &bones[i];
    let mut roll = b.roll;
    let (mut delta, l) = normalize3(sub3(b.tail, b.head));
    if l == 0.0 {
        if let Some(p) = b.parent {
            delta = normalize3(sub3(bones[p].tail, bones[p].head)).0;
            roll = bones[p].roll;
        }
    }
    vec_roll_to_mat3_normalized(delta, roll)
}

/// `ED_armature_ebone_to_mat4` (`EditBone.matrix`).
pub fn ebone_to_mat4(bones: &[EditBone], i: usize) -> M4 {
    let mut m = m4_from_m3(&ebone_to_mat3(bones, i));
    m[3][0] = bones[i].head[0];
    m[3][1] = bones[i].head[1];
    m[3][2] = bones[i].head[2];
    m
}

/// `ED_armature_ebone_from_mat4` (`EditBone.matrix` setter): head to the translation, the tail
/// keeps the bone length along the new Y axis, the roll from the matrix.
pub fn ebone_from_mat4(b: &mut EditBone, mat: &M4) {
    let mat3 = m3_from_m4(mat);
    b.tail = sub3(b.tail, b.head);
    b.head = [mat[3][0], mat[3][1], mat[3][2]];
    b.tail = add3(b.tail, b.head);
    let len = len3(sub3(b.head, b.tail));
    let (vec, roll) = mat3_to_vec_roll(&mat3);
    b.tail = madd3(b.head, vec, len);
    b.roll = roll;
}

/// The rest data of one bone after `ED_armature_from_edit` (`Bone` in DNA).
#[derive(Clone, Debug)]
pub struct RestBone {
    /// Index of the edit bone.
    pub edit: usize,
    pub parent: Option<usize>,
    /// Head and tail relative to the parent tail, in parent bone space (`Bone.head`, `Bone.tail`).
    pub head: V3,
    pub tail: V3,
    /// The local roll (`Bone.roll`).
    pub roll: f32,
    pub length: f32,
    pub bone_mat: M3,
    pub arm_mat: M4,
    /// Armature-space head, tail and roll (`Bone.arm_head`, `arm_tail`, `arm_roll`).
    pub arm_head: V3,
    pub arm_tail: V3,
    pub arm_roll: f32,
    pub use_connect: bool,
    pub use_deform: bool,
    pub use_inherit_rotation: bool,
    pub use_local_location: bool,
    pub inherit_scale: InheritScale,
}

/// `BKE_armature_where_is_bone` (no recursion): `bone_mat`, `length` and `arm_mat` from the local
/// head, tail and roll.
pub fn where_is_bone(b: &mut RestBone, parent: Option<(&M4, f32)>) {
    let vec = sub3(b.tail, b.head);
    b.length = len3(vec);
    b.bone_mat = vec_roll_to_mat3(vec, b.roll);
    match parent {
        Some((parent_arm, parent_len)) => {
            let offs = offset_matrix(&b.bone_mat, b.head, parent_len);
            b.arm_mat = mul_m4(parent_arm, &offs);
        }
        None => {
            b.arm_mat = m4_from_m3(&b.bone_mat);
            b.arm_mat[3][0] = b.head[0];
            b.arm_mat[3][1] = b.head[1];
            b.arm_mat[3][2] = b.head[2];
        }
    }
}

/// `BKE_bone_offset_matrix_get`: bone_mat, the head and the parent length along Y.
pub fn offset_matrix(bone_mat: &M3, head: V3, parent_length: f32) -> M4 {
    let mut m = m4_from_m3(bone_mat);
    m[3][0] = head[0];
    m[3][1] = head[1] + parent_length;
    m[3][2] = head[2];
    m
}

/// The Blender bone order of edit bones: depth first from the roots, children in edit bone order
/// (`bonebase` and `childbase` lists, and the pose channel order).
pub fn bone_order(bones: &[EditBone]) -> Vec<usize> {
    let mut out = Vec::with_capacity(bones.len());
    fn visit(bones: &[EditBone], i: usize, out: &mut Vec<usize>, depth: usize) {
        if depth > bones.len() {
            return;
        }
        out.push(i);
        for (c, b) in bones.iter().enumerate() {
            if b.parent == Some(i) {
                visit(bones, c, out, depth + 1);
            }
        }
    }
    for (i, b) in bones.iter().enumerate() {
        if b.parent.is_none() {
            visit(bones, i, &mut out, 0);
        }
    }
    out
}

/// `ED_armature_from_edit`: the rest bones in Blender order (`bone_order`). Bones shorter than
/// 1e-6 get a tail at 2e-6 (along +Z when zero) and their children are disconnected (Blender 5).
/// The edit bones change like in Blender (tails of short bones, `use_connect` of their children).
pub fn armature_from_edit(edit: &mut [EditBone]) -> Vec<RestBone> {
    const THRESHOLD: f32 = 0.000001;
    const THRESHOLD_SQ: f32 = THRESHOLD * THRESHOLD;
    const ADJUSTED: f32 = 2.0 * THRESHOLD;
    for i in 0..edit.len() {
        let d = sub3(edit[i].tail, edit[i].head);
        let len_sq = dot3(d, d);
        if len_sq > THRESHOLD_SQ {
            continue;
        }
        let offset = if len_sq == 0.0 {
            [0.0, 0.0, ADJUSTED]
        } else {
            // normalize_v3_length(offset, ADJUSTED)
            let (n, _) = normalize3(d);
            scale3(n, ADJUSTED)
        };
        edit[i].tail = add3(edit[i].head, offset);
        for c in 0..edit.len() {
            if edit[c].parent == Some(i) {
                edit[c].use_connect = false;
            }
        }
    }
    let order = bone_order(edit);
    let mut pos = vec![usize::MAX; edit.len()];
    for (k, &e) in order.iter().enumerate() {
        pos[e] = k;
    }
    let mut rest: Vec<RestBone> = order
        .iter()
        .map(|&e| {
            let b = &edit[e];
            RestBone {
                edit: e,
                parent: b.parent.map(|p| pos[p]),
                head: [0.0; 3],
                tail: [0.0; 3],
                roll: 0.0,
                length: 0.0,
                bone_mat: M3_IDENT,
                arm_mat: M4_IDENT,
                arm_head: b.head,
                arm_tail: b.tail,
                arm_roll: b.roll,
                use_connect: b.use_connect,
                use_deform: b.use_deform,
                use_inherit_rotation: b.use_inherit_rotation,
                use_local_location: b.use_local_location,
                inherit_scale: b.inherit_scale,
            }
        })
        .collect();
    // armature_finalize_restpose: parents come first in `order`.
    for k in 0..rest.len() {
        let parent = rest[k].parent.map(|p| (rest[p].arm_mat, rest[p].arm_tail, rest[p].length));
        {
            let b = &mut rest[k];
            match parent {
                Some((parm, ptail, _)) => {
                    let (inv, _) = invert_m4(&parm);
                    b.head = mul_mat3_m4_v3(&inv, sub3(b.arm_head, ptail));
                    b.tail = mul_mat3_m4_v3(&inv, sub3(b.arm_tail, ptail));
                }
                None => {
                    b.head = b.arm_head;
                    b.tail = b.arm_tail;
                }
            }
            b.roll = 0.0;
        }
        let pl = parent.map(|(m, _, l)| (m, l));
        where_is_bone(&mut rest[k], pl.as_ref().map(|(m, l)| (m, *l)));
        let premat = ebone_to_mat3(edit, rest[k].edit);
        let (imat, _) = invert_m3(&premat);
        let postmat = m3_from_m4(&rest[k].arm_mat);
        let difmat = mul_m3(&imat, &postmat);
        rest[k].roll = -difmat[2][0].atan2(difmat[2][2]);
        where_is_bone(&mut rest[k], pl.as_ref().map(|(m, l)| (m, *l)));
    }
    rest
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roll_roundtrip() {
        for &(v, roll) in &[([0.3f32, 0.5, -0.8], 0.7f32), ([0.0, -1.0, 0.0], 0.2), ([1.0, 0.0, 0.0], -2.5), ([0.0, 1.0, 0.0], 1.0)] {
            let m = vec_roll_to_mat3(v, roll);
            let r = mat3_vec_to_roll(&m, v);
            assert!((r - roll).abs() < 1e-5, "{v:?} {roll} {r}");
        }
    }

    #[test]
    fn chain_rest() {
        let mut eb = vec![EditBone::new("a"), EditBone::new("b")];
        eb[0].tail = [0.0, 0.0, 1.0];
        eb[1].head = [0.0, 0.0, 1.0];
        eb[1].tail = [0.0, 1.0, 1.0];
        eb[1].parent = Some(0);
        eb[1].roll = 0.5;
        let rest = armature_from_edit(&mut eb);
        assert_eq!(rest.len(), 2);
        // Bone a points along +Z: its Y axis is +Z.
        assert!((rest[0].arm_mat[1][2] - 1.0).abs() < 1e-6);
        // Bone b: head at (0,0,1), roll 0.5 kept.
        assert!((rest[1].arm_mat[3][2] - 1.0).abs() < 1e-6);
        let (_, roll) = mat3_to_vec_roll(&m3_from_m4(&rest[1].arm_mat));
        assert!((roll - 0.5).abs() < 1e-5);
    }
}
