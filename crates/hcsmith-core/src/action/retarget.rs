//! Retarget: map a pose from one armature to another (a BVH clip, or a clip of another skin, onto a
//! glTF skin). Lane M5-C owns this file.
//!
//! The world-rest rule of an internal retarget tool: compare the source and target rest
//! frames in world space, apply the source rotation delta to the target rest orientation, then get
//! the local rotation under the posed target parent. For a mapped target bone `d` with source bone `s`:
//!
//! - `R_d(t) = R_s(t) @ R_s_rest^-1 @ R_d_rest` (world rotations, scale removed);
//! - the root bones (mapped bones without a mapped ancestor) also move:
//!   `head_d(t) = head_d_rest + k * (head_s(t) - head_s_rest)`, `k` = target leg length / source
//!   leg length;
//! - the other bones keep the head that the posed parent gives (FK);
//! - unmapped target bones keep their rest channels.
//!
//! The pose matrix `[R | head]` (armature space) goes into the pose channels like the Blender
//! `PoseBone.matrix` setter (`BKE_armature_mat_pose_to_bone`, `BKE_pchan_apply_mat4`), parents first.
//!
//! Stable contract (MotionBricks): [`map_pose`], [`rest_correction`], [`map_pose_world`].

use serde_json::{json, Value};

use super::gltf_anim;
use crate::armature::amath::{invert_m4, mul_m4, mul_m4_v3, sub3, V3};
use crate::bmath::M4;
use crate::armature::pose::{mat_pose_to_bone, parent_transform_apply, parent_transform_of, pchan_apply_mat4, pchan_to_mat4, where_is};
use crate::armature::{self, Armature, PoseValues};
use crate::bmath::M3;
use crate::ops::{opt, req, Ctx, OpSpec, PType, Registry};
use crate::scene::Scene;
use crate::{Error, Result};

/// The 3x3 rotation of a matrix (columns normalized).
fn rot3(m: &M4) -> M3 {
    let mut r: M3 = [[0.0; 3]; 3];
    for c in 0..3 {
        let l = (m[c][0] * m[c][0] + m[c][1] * m[c][1] + m[c][2] * m[c][2]).sqrt();
        let l = if l > 0.0 { l } else { 1.0 };
        for k in 0..3 {
            r[c][k] = m[c][k] / l;
        }
    }
    r
}

/// a @ b for column-major 3x3 matrices.
fn mul3(a: &M3, b: &M3) -> M3 {
    let mut r: M3 = [[0.0; 3]; 3];
    for c in 0..3 {
        for k in 0..3 {
            r[c][k] = a[0][k] * b[c][0] + a[1][k] * b[c][1] + a[2][k] * b[c][2];
        }
    }
    r
}

fn transpose3(a: &M3) -> M3 {
    std::array::from_fn(|c| std::array::from_fn(|k| a[k][c]))
}

fn head(m: &M4) -> V3 {
    [m[3][0], m[3][1], m[3][2]]
}

fn dist(a: V3, b: V3) -> f32 {
    let d = sub3(a, b);
    (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt()
}

/// Resolve (source, target) bone names to (target index, source index).
fn resolve(src: &Armature, dst: &Armature, bone_map: &[(String, String)]) -> Result<Vec<(usize, usize)>> {
    let mut out = Vec::new();
    for (s, d) in bone_map {
        let si = src.bone(s).ok_or_else(|| Error::msg(format!("retarget: source bone {s:?} does not exist")))?;
        let di = dst.bone(d).ok_or_else(|| Error::msg(format!("retarget: target bone {d:?} does not exist")))?;
        out.push((di, si));
    }
    Ok(out)
}

/// The rest correction of each pair of `bone_map` (source, target): `R_s_rest^-1 @ R_d_rest`, the
/// rotation from the source rest frame to the target rest frame (armature space). A pair with a
/// missing bone gives the unit matrix.
pub fn rest_correction(src: &Armature, dst: &Armature, bone_map: &[(String, String)]) -> Vec<M3> {
    bone_map
        .iter()
        .map(|(s, d)| match (src.bone(s), dst.bone(d)) {
            (Some(si), Some(di)) => mul3(&transpose3(&rot3(&src.bones[si].matrix_local)), &rot3(&dst.bones[di].matrix_local)),
            _ => [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        })
        .collect()
}

/// The mapped target bones without a mapped ancestor.
fn root_bones(dst: &Armature, mapped: &[Option<usize>]) -> Vec<usize> {
    (0..dst.bones.len())
        .filter(|&d| {
            if mapped[d].is_none() {
                return false;
            }
            let mut p = dst.bones[d].parent;
            while let Some(x) = p {
                if mapped[x].is_some() {
                    return false;
                }
                p = dst.bones[x].parent;
            }
            true
        })
        .collect()
}

/// The leg length ratio `k`: the mapped target bone with the lowest rest head (world Z), up the
/// parent chain to the root bone (not included); the sum of the head distances along the mapped
/// bones of that chain, target over source. 1 when there is no chain.
pub fn leg_scale(src: &Armature, src_world: &M4, dst: &Armature, dst_world: &M4, pairs: &[(usize, usize)]) -> f32 {
    let mut mapped = vec![None; dst.bones.len()];
    for &(d, s) in pairs {
        mapped[d] = Some(s);
    }
    let roots = root_bones(dst, &mapped);
    let dhead = |d: usize| mul_m4_v3(dst_world, head(&dst.bones[d].matrix_local));
    let shead = |s: usize| mul_m4_v3(src_world, head(&src.bones[s].matrix_local));
    let Some(low) = (0..dst.bones.len()).filter(|&d| mapped[d].is_some() && !roots.contains(&d)).min_by(|&a, &b| dhead(a)[2].partial_cmp(&dhead(b)[2]).unwrap_or(std::cmp::Ordering::Equal)) else {
        return 1.0;
    };
    let mut chain = vec![low];
    let mut p = dst.bones[low].parent;
    while let Some(x) = p {
        if roots.contains(&x) {
            break;
        }
        if mapped[x].is_some() {
            chain.push(x);
        }
        p = dst.bones[x].parent;
    }
    let (mut ld, mut ls) = (0f32, 0f32);
    for w in chain.windows(2) {
        ld += dist(dhead(w[0]), dhead(w[1]));
        ls += dist(shead(mapped[w[0]].unwrap()), shead(mapped[w[1]].unwrap()));
    }
    if ls > 0.0 && ld > 0.0 {
        ld / ls
    } else {
        1.0
    }
}

/// Map the pose of `src` (object matrix `src_world`) onto `dst` (object matrix `dst_world`) with
/// the world-rest rule. `bone_map` holds (source bone, target bone) names. `scale`: the root motion
/// scale (None: [`leg_scale`]).
pub fn map_pose_world(src: &Armature, src_world: &M4, pose: &PoseValues, dst: &Armature, dst_world: &M4, bone_map: &[(String, String)], scale: Option<f32>) -> Result<PoseValues> {
    map_pose_world_on(src, src_world, pose, dst, dst_world, bone_map, scale, None)
}

/// [`map_pose_world`] with the unmapped target bones at the channels of `base` (None: rest). The mapped
/// bones are solved under the posed parents of `base`, so their world matrices follow the rule.
#[allow(clippy::too_many_arguments)]
pub fn map_pose_world_on(src: &Armature, src_world: &M4, pose: &PoseValues, dst: &Armature, dst_world: &M4, bone_map: &[(String, String)], scale: Option<f32>, base: Option<&PoseValues>) -> Result<PoseValues> {
    let pairs = resolve(src, dst, bone_map)?;
    let k = scale.unwrap_or_else(|| leg_scale(src, src_world, dst, dst_world, &pairs));
    let src_rest = src.rest_bones();
    let src_mats = where_is(&src_rest, &pose.bones);
    let dst_rest = dst.rest_bones();
    let mut mapped = vec![None; dst.bones.len()];
    for &(d, s) in &pairs {
        mapped[d] = Some(s);
    }
    let roots = root_bones(dst, &mapped);
    let rw = rot3(dst_world);
    let rw_t = transpose3(&rw);
    let (dst_world_inv, _) = invert_m4(dst_world);
    let mut out = base.cloned().unwrap_or_else(|| PoseValues::rest(dst));
    let mut mats: Vec<M4> = Vec::with_capacity(dst_rest.len());
    for d in 0..dst_rest.len() {
        if let Some(s) = mapped[d] {
            let ws_rest = mul_m4(src_world, &src.bones[s].matrix_local);
            let ws = mul_m4(src_world, &src_mats[s]);
            let wd_rest = mul_m4(dst_world, &dst.bones[d].matrix_local);
            let r_world = mul3(&mul3(&rot3(&ws), &transpose3(&rot3(&ws_rest))), &rot3(&wd_rest));
            let r_arm = mul3(&rw_t, &r_world);
            let head_arm = if roots.contains(&d) {
                let hs = sub3(head(&ws), head(&ws_rest));
                let hw = head(&wd_rest);
                mul_m4_v3(&dst_world_inv, [hw[0] + k * hs[0], hw[1] + k * hs[1], hw[2] + k * hs[2]])
            } else {
                // FK head with the rest channel of this bone (the head does not depend on it).
                let bpt = parent_transform_of(&dst_rest, d, &mats);
                head(&parent_transform_apply(&bpt, &pchan_to_mat4(&out.bones[d], dst_rest[d].use_connect)))
            };
            let mut m: M4 = [[0.0; 4]; 4];
            for c in 0..3 {
                m[c] = [r_arm[c][0], r_arm[c][1], r_arm[c][2], 0.0];
            }
            m[3] = [head_arm[0], head_arm[1], head_arm[2], 1.0];
            let basis = mat_pose_to_bone(&dst_rest, d, &mats, &m);
            out.bones[d] = pchan_apply_mat4(&basis, &out.bones[d], false);
        }
        let bpt = parent_transform_of(&dst_rest, d, &mats);
        mats.push(parent_transform_apply(&bpt, &pchan_to_mat4(&out.bones[d], dst_rest[d].use_connect)));
    }
    Ok(out)
}

/// Map the pose of `src` onto `dst` (both armatures at the world origin). `bone_map` holds (source
/// bone, target bone) names. The step-0 contract: [`map_pose_world`] with unit object matrices.
pub fn map_pose(src: &Armature, dst: &Armature, bone_map: &[(String, String)], pose: &PoseValues) -> Result<PoseValues> {
    let id: M4 = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]];
    map_pose_world(src, &id, pose, dst, &id, bone_map, None)
}

/// The armature of an object name (an armature node, a bone node or a skinned mesh), or the first
/// armature of the scene.
pub fn find_armature(scene: &Scene, name: Option<&str>) -> Result<Armature> {
    match name {
        Some(n) => Armature::from_scene(scene, scene.find_object(n)?),
        None => {
            let list = armature::gltf_io::list_armatures(scene);
            let first = *list.first().ok_or_else(|| Error::msg("retarget: the scene has no armature"))?;
            Armature::from_scene(scene, first)
        }
    }
}

/// A retargeted clip: the target armature, one pose for each source frame, the root motion scale,
/// the source fps, the frame range and the source track name.
pub struct RetargetClip {
    pub dst: Armature,
    pub poses: Vec<PoseValues>,
    pub scale: f32,
    pub fps: f32,
    pub frames: (i32, i32),
    pub track_name: String,
    pub pairs: usize,
}

/// Retarget animation `anim` of the first (or the named) armature of `src_scene` onto the first (or
/// the named) armature of `dst_scene`. `map`: (target bone, source bone) names; empty: the bones
/// with the same names. `frames`: the frame range (default: the action range). `scale`: the root
/// motion scale (default: [`leg_scale`]).
#[allow(clippy::too_many_arguments)]
pub fn retarget_clip(src_scene: &Scene, src_object: Option<&str>, dst_scene: &Scene, dst_object: Option<&str>, map: &[(String, String)], anim: usize, frames: Option<(i32, i32)>, scale: Option<f32>) -> Result<RetargetClip> {
    let src = find_armature(src_scene, src_object)?;
    let dst = find_armature(dst_scene, dst_object)?;
    let map: Vec<(String, String)> = if map.is_empty() {
        dst.bones.iter().filter(|b| src.bone(&b.name).is_some()).map(|b| (b.name.clone(), b.name.clone())).collect()
    } else {
        map.iter().map(|(t, s)| (s.clone(), t.clone())).collect()
    };
    if map.is_empty() {
        return Err(Error::msg("retarget: no bone pairs (give map {target: source})"));
    }
    let fps = gltf_anim::scene_fps(src_scene);
    let imp = gltf_anim::import_armature_action(src_scene, &src, anim, fps)?;
    let fr = imp.action.frame_range();
    let (f0, f1) = frames.unwrap_or((fr[0] as i32, fr[1] as i32));
    let src_world = armature::armature_world(src_scene, &src);
    let dst_world = armature::armature_world(dst_scene, &dst);
    let pairs = resolve(&src, &dst, &map)?;
    let k = scale.unwrap_or_else(|| leg_scale(&src, &src_world, &dst, &dst_world, &pairs));
    let rest = PoseValues::rest(&src);
    let mut poses = Vec::new();
    for f in f0..=f1 {
        let ch = imp.action.evaluate(imp.slot, f as f32);
        let sp = super::apply_pose_channels(&src, &rest, None, &ch);
        poses.push(map_pose_world(&src, &src_world, &sp, &dst, &dst_world, &map, Some(k))?);
    }
    let track_name = gltf_anim::track_names(src_scene).get(anim).cloned().unwrap_or_else(|| "Retarget".into());
    Ok(RetargetClip { dst, poses, scale: k, fps, frames: (f0, f1), track_name, pairs: map.len() })
}

/// Load a clip file: glTF directly, other formats (BVH, FBX) through the importers.
pub fn load_source_path(p: &std::path::Path) -> Result<(Scene, Vec<String>)> {
    if crate::formats::is_gltf(p) {
        Ok((Scene::load(p)?, Vec::new()))
    } else {
        crate::formats::import(p, &json!({}))
    }
}

fn retarget_op(ctx: &mut Ctx, a: &crate::ops::Args) -> Result<Value> {
    let (src_scene, warnings) = load_source_path(&ctx.path(&a.str("source")))?;
    for w in warnings {
        ctx.warn(w);
    }
    let map: Vec<(String, String)> = match a.raw("map") {
        Value::Object(o) => o.iter().map(|(t, s)| (t.clone(), s.as_str().unwrap_or("").to_string())).collect(),
        _ => Vec::new(),
    };
    let clip = retarget_clip(&src_scene, None, &ctx.scene, a.opt_str("target").as_deref(), &map, a.int("anim") as usize, None, a.opt_num("scale").map(|x| x as f32))?;
    let name = a.opt_str("name").unwrap_or_else(|| clip.track_name.clone());
    let idx = gltf_anim::write_pose_clip(&mut ctx.scene, &clip.dst, &clip.poses, clip.fps, &name)?;
    Ok(json!({"animation": idx, "name": name, "frames": [clip.frames.0, clip.frames.1], "fps": clip.fps, "pairs": clip.pairs, "scale": clip.scale}))
}

pub fn register(reg: &mut Registry) {
    reg.add(OpSpec {
        name: "retarget",
        group: "rig",
        doc: "Clip (BVH or glTF skin) onto a scene armature: world-rest rule, leg-length root scale.",
        params: vec![
            req("source", PType::Str, ".bvh/.glb/.gltf clip"),
            opt("map", PType::Any, json!(null), "{target bone: source bone}"),
            opt("target", PType::Str, json!(null), "armature or skinned mesh"),
            opt("anim", PType::Int, json!(0), "source animation"),
            opt("scale", PType::Num, json!(null), "root scale; default: leg ratio"),
            opt("name", PType::Str, json!(null), ""),
        ],
        run: std::sync::Arc::new(retarget_op),
    });
}
