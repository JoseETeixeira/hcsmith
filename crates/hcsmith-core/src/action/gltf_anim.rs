//! glTF animation import and export (the Blender glTF importer and exporter animation paths).
//! Lane M5-C owns this file.
//!
//! Import: `io_scene_gltf2/blender/imp/animation.py`, `animation_node.py`, `animation_utils.py`
//! (one action for each glTF animation, named by its track name, layer `layer0`, one keyframe strip,
//! one slot for each animated object; bone channels relative to the edit bone; F-curves made with
//! `keyframe_points.add`, `foreach_set('co')` and `update()`).
//!
//! Export: `io_scene_gltf2/blender/exp/animation/action.py` and `sampled/` with the factory settings
//! (`export_animation_mode` ACTIONS, `export_force_sampling`, `export_optimize_animation_size`,
//! `export_optimize_animation_keep_anim_armature`, `export_frame_step`, `export_frame_range`,
//! `export_negative_frame` SLIDE, `export_reset_pose_bones`). hcsmith keeps the glTF joint nodes, so
//! a bone channel is the node TRS of the pose (`NodeMap::pose_to_node_trs`); the Blender exporter
//! writes its own bone frames, which give the same skin matrices.

use std::collections::HashSet;

use serde_json::{json, Value};

use super::fcurve::{self, BezTriple};
use super::{apply_pose_channels, escape_identifier, Action, Channel};
use crate::armature::amath::{conj_qt, invert_m4, mat3_to_quat, mul_qt, mul_qt_v3, py_mul_m4, quat_to_mat3, sub3, Q4, V3};
use crate::bmath::M4;
use crate::armature::gltf_io::{self, ImportSettings, VTree};
use crate::armature::{Armature, BonePose, NodeMap, PoseValues};
use crate::bmath::ObRot;
use crate::gltf::{Accessor, FLOAT};
use crate::ops::Registry;
use crate::scene::Scene;
use crate::{Error, Result};

// ------------------------------------------------------------------------------------------------
// Conversions (importer `set_convert_functions`, exporter `swizzle_yup`)
// ------------------------------------------------------------------------------------------------

fn loc_gltf_to_blender(v: &[f32]) -> V3 {
    [v[0], -v[2], v[1]]
}
fn quat_gltf_to_blender(v: &[f32]) -> Q4 {
    [v[3], v[0], -v[2], v[1]]
}
fn scale_gltf_to_blender(v: &[f32]) -> V3 {
    [v[0], v[2], v[1]]
}
fn loc_blender_to_gltf(v: V3) -> [f32; 3] {
    [v[0], v[2], -v[1]]
}
fn quat_blender_to_gltf(q: Q4) -> [f32; 4] {
    [q[1], q[3], -q[2], q[0]]
}
fn scale_blender_to_gltf(v: V3) -> [f32; 3] {
    [v[0], v[2], v[1]]
}

/// `vnode.scale_rot_swap_matrix(rot) @ s` (`nearby_signed_perm_matrix`, absolute values).
fn scale_rot_swap(rot: Q4, s: V3) -> V3 {
    if rot == [1.0, 0.0, 0.0, 0.0] {
        return s;
    }
    let q = quat_to_mat3(rot);
    let mut m: [[f32; 3]; 3] = std::array::from_fn(|r| std::array::from_fn(|c| q[c][r]));
    let sgn = |x: f32| if x > 0.0 { 1.0 } else { -1.0 };
    let (a, b, c) = (m[0][0].abs(), m[0][1].abs(), m[0][2].abs());
    let i = if a >= b && a >= c {
        0
    } else if b >= c {
        1
    } else {
        2
    };
    m[0][i] = sgn(m[0][i]);
    m[0][(i + 1) % 3] = 0.0;
    m[0][(i + 2) % 3] = 0.0;
    let (a, b) = (m[1][(i + 1) % 3].abs(), m[1][(i + 2) % 3].abs());
    let j = if a >= b { (i + 1) % 3 } else { (i + 2) % 3 };
    m[1][j] = sgn(m[1][j]);
    m[1][(j + 1) % 3] = 0.0;
    m[1][(j + 2) % 3] = 0.0;
    let k = 3 - i - j;
    m[2][k] = sgn(m[2][k]);
    m[2][(k + 1) % 3] = 0.0;
    m[2][(k + 2) % 3] = 0.0;
    let mut out = [0f32; 3];
    for (i, o) in out.iter_mut().enumerate() {
        let mut acc = 0f64;
        for (j, sj) in s.iter().enumerate() {
            acc += (m[j][i].abs() * sj) as f64;
        }
        *o = acc as f32;
    }
    out
}

/// `gltf2_blender_utils.find_unused_name`: `name`, `name.001`, ... (at most 63 UTF-8 bytes).
pub fn find_unused_name(haystack: &HashSet<String>, desired: &str) -> String {
    let mut stem: String = desired.chars().take(63).collect();
    let mut suffix = String::new();
    let mut cntr = 1;
    loop {
        let name = format!("{stem}{suffix}");
        if name.len() > 63 {
            stem.pop();
            continue;
        }
        if !haystack.contains(&name) {
            return name;
        }
        suffix = format!(".{cntr:03}");
        cntr += 1;
    }
}

/// The scene frame rate (`render.fps * render.fps_base`): the `extras.hcsmith_armature` values of a
/// BVH import, else the Blender factory value 24.
pub fn scene_fps(scene: &Scene) -> f32 {
    for n in scene.nodes() {
        if let Some(a) = n.get("extras").and_then(|e| e.get("hcsmith_armature")) {
            let fps = a.get("fps").and_then(|v| v.as_f64()).unwrap_or(24.0) as f32;
            let base = a.get("fps_base").and_then(|v| v.as_f64()).unwrap_or(1.0) as f32;
            return fps * base;
        }
    }
    24.0
}

// ------------------------------------------------------------------------------------------------
// Targets: the Blender objects of the importer (armatures with bones, other objects)
// ------------------------------------------------------------------------------------------------

/// The object that owns a slot: an armature (index into `Targets::arms`) or a glTF node object.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Owner {
    Armature(usize),
    Node(usize),
}

/// One importer armature: its node (`usize::MAX`: the dummy root), the bones and the pose after
/// the import (the node TRS).
pub struct TargetArmature {
    pub node: usize,
    pub arm: Armature,
    pub import_pose: PoseValues,
}

/// The importer view of the scene for animation (the vnode tree of `bone_heuristic` BLENDER).
pub struct Targets {
    pub tree: VTree,
    pub arms: Vec<TargetArmature>,
    /// For each glTF node: (armature index, bone index) when the node is a bone.
    pub bone_of: Vec<Option<(usize, usize)>>,
}

impl Targets {
    pub fn new(scene: &Scene) -> Targets {
        let settings = ImportSettings::default();
        let tree = gltf_io::compute_vtree(scene, &settings);
        let nn = scene.nodes().len();
        let mut arms = Vec::new();
        let mut bone_of = vec![None; nn];
        let mut cands: Vec<usize> = (0..nn).filter(|&n| tree.is_arma[n]).collect();
        if tree.is_arma[tree.n] {
            cands.push(tree.n);
        }
        for a in cands {
            if gltf_io::arma_bone_ids(&tree, a).is_empty() {
                continue;
            }
            let (arm, pose) = gltf_io::import_armature(scene, &tree, a, &settings);
            if arm.bones.is_empty() {
                continue;
            }
            let ai = arms.len();
            for (bi, b) in arm.bones.iter().enumerate() {
                if b.node < nn {
                    bone_of[b.node] = Some((ai, bi));
                }
            }
            arms.push(TargetArmature { node: if a == tree.n { usize::MAX } else { a }, arm, import_pose: pose });
        }
        Targets { tree, arms, bone_of }
    }

    /// The Blender object name of an owner (the slot name).
    pub fn owner_name(&self, scene: &Scene, o: Owner) -> String {
        match o {
            Owner::Armature(a) => self.arms[a].arm.name.clone(),
            Owner::Node(n) => scene.node_name(n),
        }
    }

    /// The owner of the animation of glTF node `n`: its armature for a bone, else the node.
    /// The object that owns the channels of node `n`: the armature of a bone, the armature of an
    /// armature node (its object channels share the armature slot: the importer keys its slot
    /// cache by object name), else the node.
    pub fn owner_of(&self, n: usize) -> Owner {
        match self.bone_of.get(n).copied().flatten() {
            Some((a, _)) => Owner::Armature(a),
            None => match self.arms.iter().position(|t| t.node == n) {
                Some(a) => Owner::Armature(a),
                None => Owner::Node(n),
            },
        }
    }
}

// ------------------------------------------------------------------------------------------------
// Import
// ------------------------------------------------------------------------------------------------

/// One imported glTF animation: the action and its slots.
pub struct ImportedAnimation {
    pub anim: usize,
    /// The NLA track name (`animation.track_name`); the action name before uniqueness.
    pub track_name: String,
    pub action: Action,
    pub slots: Vec<(Owner, i32)>,
}

/// The track names of all animations (`blender_gltf.py`: `anim.name or "Anim_%d"`, unique).
pub fn track_names(scene: &Scene) -> Vec<String> {
    let mut used = HashSet::new();
    let mut out = Vec::new();
    for (i, a) in scene.animations().iter().enumerate() {
        let desired = a.get("name").and_then(|v| v.as_str()).filter(|s| !s.is_empty()).map(|s| s.to_string()).unwrap_or_else(|| format!("Anim_{i}"));
        let n = find_unused_name(&used, &desired);
        used.insert(n.clone());
        out.push(n);
    }
    out
}

fn accessor_f32(scene: &Scene, a: Option<u64>) -> Result<(Vec<f32>, usize)> {
    let i = a.ok_or_else(|| Error::msg("animation sampler without accessor"))? as usize;
    let acc = scene.data.accessors.get(i).ok_or_else(|| Error::msg(format!("accessor {i} does not exist")))?;
    Ok((acc.to_f32(), acc.comps()))
}

/// `make_fcurve`: a new F-curve from (frame, value) pairs (skipped when the path exists).
fn make_fcurve(bag: &mut super::Channelbag, co: &[[f32; 2]], path: &str, index: i32, group: &str, interpolation: &str) {
    if bag.fcurve(path, index).is_some() {
        return;
    }
    let f = bag.fcurve_ensure(path, index, Some(group));
    for c in co {
        f.bezt.push(BezTriple { vec: [[0.0; 3], [c[0], c[1], 0.0], [0.0; 3]], select: [true; 3], ipo: fcurve::ipo::BEZ, h1: fcurve::hd::AUTO_ANIM, h2: fcurve::hd::AUTO_ANIM, ..Default::default() });
    }
    let ipo = match interpolation {
        "CUBICSPLINE" => fcurve::ipo::BEZ,
        "STEP" => fcurve::ipo::CONST,
        _ => fcurve::ipo::LIN,
    };
    for b in f.bezt.iter_mut() {
        b.ipo = ipo;
        if interpolation == "CUBICSPLINE" {
            b.h1 = fcurve::hd::AUTO;
            b.h2 = fcurve::hd::AUTO;
        }
    }
    f.update();
}

/// Import glTF animation `anim` like `BlenderAnimation.anim`: the action and its slots. `fps` is
/// `render.fps * render.fps_base`.
pub fn import_animation(scene: &Scene, tg: &Targets, anim: usize, track_name: &str, fps: f32) -> Result<ImportedAnimation> {
    let a = scene.animations().get(anim).ok_or_else(|| Error::msg(format!("animation {anim} does not exist")))?;
    let channels = a.get("channels").and_then(|v| v.as_array()).cloned().unwrap_or_default();
    let samplers = a.get("samplers").and_then(|v| v.as_array()).cloned().unwrap_or_default();
    let nn = scene.nodes().len();
    // node.animations[anim_idx]: the channel indices of each node, in channel order.
    let mut by_node: Vec<Vec<usize>> = vec![Vec::new(); nn];
    for (ci, c) in channels.iter().enumerate() {
        let Some(n) = c.get("target").and_then(|t| t.get("node")).and_then(|v| v.as_u64()) else { continue };
        if (n as usize) < nn {
            by_node[n as usize].push(ci);
        }
    }
    let mut action = Action::new(track_name);
    action.layers.push(super::Layer::new("layer0"));
    action.layers[0].strips.push(super::Strip::default());
    let mut slots: Vec<(Owner, i32)> = Vec::new();
    for (node, chans) in by_node.iter().enumerate() {
        for &ci in chans {
            let c = &channels[ci];
            let path = c.get("target").and_then(|t| t.get("path")).and_then(|v| v.as_str()).unwrap_or("");
            if !matches!(path, "translation" | "rotation" | "scale") {
                continue;
            }
            let owner = tg.owner_of(node);
            let handle = match slots.iter().find(|(o, _)| *o == owner) {
                Some(&(_, h)) => h,
                None => {
                    let h = action.slot_new("OBJECT", &tg.owner_name(scene, owner)).handle;
                    action.layers[0].strips[0].channelbag_ensure(h);
                    slots.push((owner, h));
                    h
                }
            };
            let s = c.get("sampler").and_then(|v| v.as_u64()).and_then(|i| samplers.get(i as usize)).ok_or_else(|| Error::msg("bad animation sampler"))?;
            let interp = s.get("interpolation").and_then(|v| v.as_str()).unwrap_or("LINEAR");
            let (keys, _) = accessor_f32(scene, s.get("input").and_then(|v| v.as_u64()))?;
            let (vals, comps) = accessor_f32(scene, s.get("output").and_then(|v| v.as_u64()))?;
            let mut rows: Vec<&[f32]> = vals.chunks_exact(comps.max(1)).collect();
            if interp == "CUBICSPLINE" {
                rows = rows.into_iter().skip(1).step_by(3).collect();
            }
            let rb = tg.tree.rot_before[node];
            let ra = tg.tree.rot_after[node];
            let bone = tg.bone_of[node].map(|(ai, bi)| (&tg.arms[ai].arm, bi));
            let (bpath, ncomp, mut values): (&str, usize, Vec<[f32; 4]>) = match path {
                "translation" => {
                    let mut v: Vec<[f32; 4]> = rows.iter().map(|r| loc_gltf_to_blender(r)).map(|l| mul_qt_v3(ra, l)).map(|l| [l[0], l[1], l[2], 0.0]).collect();
                    // Objects parented to a bone: from the bone tip back to the root.
                    if bone.is_none() {
                        if let Some(p) = tg.tree.parent[node] {
                            if p < tg.tree.is_bone.len() && tg.tree.is_bone[p] {
                                let len = tg.tree.bone_length[p] as f32;
                                for x in v.iter_mut() {
                                    x[1] += -len;
                                }
                            }
                        }
                    }
                    if let Some((arm, bi)) = bone {
                        let m = &arm.maps[bi];
                        let erc = conj_qt(m.edit_r);
                        for x in v.iter_mut() {
                            let l = mul_qt_v3(erc, sub3([x[0], x[1], x[2]], m.edit_t));
                            *x = [l[0], l[1], l[2], 0.0];
                        }
                    }
                    ("location", 3, v)
                }
                "rotation" => {
                    let mut v: Vec<[f32; 4]> = rows.iter().map(|r| quat_gltf_to_blender(r)).map(|q| mul_qt(mul_qt(ra, q), rb)).collect();
                    if let Some((arm, bi)) = bone {
                        let erc = conj_qt(arm.maps[bi].edit_r);
                        for q in v.iter_mut() {
                            *q = mul_qt(erc, *q);
                        }
                    }
                    ("rotation_quaternion", 4, v)
                }
                _ => {
                    let v: Vec<[f32; 4]> = rows.iter().map(|r| scale_rot_swap(rb, scale_gltf_to_blender(r))).map(|s| [s[0], s[1], s[2], 0.0]).collect();
                    ("scale", 3, v)
                }
            };
            if path == "rotation" {
                for i in 1..values.len() {
                    let (a, b) = (values[i], values[i - 1]);
                    let dot = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
                    if dot < 0.0 {
                        values[i] = [-a[0], -a[1], -a[2], -a[3]];
                    }
                }
            }
            let (data_path, group) = match bone {
                Some((arm, bi)) => {
                    let name = &arm.bones[bi].name;
                    (format!("pose.bones[\"{}\"].{}", escape_identifier(name), bpath), name.clone())
                }
                None => (bpath.to_string(), "Object Transforms".to_string()),
            };
            let frames: Vec<f32> = keys.iter().map(|&t| (t as f64 * fps as f64) as f32).collect();
            let bag = action.layers[0].strips[0].channelbag_mut(handle).expect("channel bag");
            for i in 0..ncomp {
                let co: Vec<[f32; 2]> = frames.iter().zip(&values).map(|(&f, v)| [f, v[i]]).collect();
                make_fcurve(bag, &co, &data_path, i as i32, &group, interp);
            }
        }
    }
    Ok(ImportedAnimation { anim, track_name: track_name.to_string(), action, slots })
}

/// Import all glTF animations (the actions of a Blender import, before name uniqueness).
pub fn import_all(scene: &Scene, tg: &Targets, fps: f32) -> Result<Vec<ImportedAnimation>> {
    let names = track_names(scene);
    (0..names.len()).map(|i| import_animation(scene, tg, i, &names[i], fps)).collect()
}

/// The action of one glTF animation for one armature, with its slot.
pub struct ImportedAction {
    pub action: Action,
    pub slot: i32,
}

/// The glTF importer action of animation `anim` for the bones of `arm` (the step-0 contract; the
/// bone channels use `arm.maps`).
pub fn import_armature_action(scene: &Scene, arm: &Armature, anim: usize, fps: f32) -> Result<ImportedAction> {
    let nn = scene.nodes().len();
    let mut tg = Targets { tree: gltf_io::compute_vtree(scene, &ImportSettings::default()), arms: Vec::new(), bone_of: vec![None; nn] };
    for (bi, b) in arm.bones.iter().enumerate() {
        if b.node < nn {
            tg.bone_of[b.node] = Some((0, bi));
            // The bone map of `arm` is the truth for the bone TRS (hcsmith model or importer).
            tg.tree.rot_before[b.node] = arm.maps[bi].rot_before;
            tg.tree.rot_after[b.node] = arm.maps[bi].rot_after;
        }
    }
    tg.arms.push(TargetArmature { node: arm.node, arm: arm.clone(), import_pose: PoseValues::rest(arm) });
    let names = track_names(scene);
    let name = names.get(anim).ok_or_else(|| Error::msg(format!("animation {anim} does not exist")))?;
    let imp = import_animation(scene, &tg, anim, name, fps)?;
    let slot = imp.slots.iter().find(|(o, _)| *o == Owner::Armature(0)).map(|s| s.1).unwrap_or(0);
    Ok(ImportedAction { action: imp.action, slot })
}

// ------------------------------------------------------------------------------------------------
// Export (sampled)
// ------------------------------------------------------------------------------------------------

/// The exporter animation settings (factory defaults).
#[derive(Clone, Debug)]
pub struct ExportSettings {
    pub frame_step: i32,
    /// `export_frame_range`: clamp to the scene range (frame_start, frame_end).
    pub frame_range: Option<(i32, i32)>,
    pub optimize: bool,
    pub keep_anim_armature: bool,
    pub keep_anim_object: bool,
    /// `render.fps * render.fps_base`.
    pub fps: f32,
    /// `export_negative_frame` SLIDE (else CROP).
    pub slide_negative: bool,
}

impl Default for ExportSettings {
    fn default() -> Self {
        ExportSettings { frame_step: 1, frame_range: None, optimize: true, keep_anim_armature: true, keep_anim_object: false, fps: 24.0, slide_negative: true }
    }
}

/// One action slot to export for one owner.
pub struct ExportItem<'a> {
    pub action: &'a Action,
    /// The glTF animation name (the action name).
    pub name: String,
    pub owner: Owner,
    pub slot: i32,
    /// The action is the active action of the owner (`animation_data.action`).
    pub active: bool,
}

/// One exported glTF channel: target node, path, interpolation, times and flat values.
#[derive(Clone, Debug)]
pub struct SampledChannel {
    pub node: usize,
    pub path: &'static str,
    pub interpolation: &'static str,
    pub times: Vec<f32>,
    pub values: Vec<f32>,
}

/// `prepare_actions_range`: (start, end, slide) of an action slot.
fn action_range(item: &ExportItem, st: &ExportSettings) -> (i32, i32, i32) {
    let fr = item.action.frame_range();
    let (mut start, mut end) = (fr[0] as i32, fr[1] as i32);
    if end - start == 1 {
        if let Some(bag) = item.action.channelbag(item.slot) {
            let mut lo = f32::INFINITY;
            let mut hi = f32::NEG_INFINITY;
            for f in &bag.fcurves {
                if let Some((a, b)) = f.calc_range() {
                    lo = lo.min(a);
                    hi = hi.max(b);
                }
            }
            if lo.is_finite() && hi.is_finite() {
                start = lo as i32;
                end = hi as i32;
            }
        }
    }
    if start < 0 && !st.slide_negative {
        start = 0;
    }
    if let Some((fs, fe)) = st.frame_range {
        start = start.max(fs);
        end = end.min(fe);
    }
    let slide = if st.slide_negative && start < 0 { start } else { 0 };
    (start, end, slide)
}

/// `get_gltf_interpolation` of the first key of the first F-curve of a property.
fn channel_interpolation(bag: Option<&super::Channelbag>, prefix: &str, props: &[&str]) -> Option<&'static str> {
    let bag = bag?;
    for f in &bag.fcurves {
        let Some(rest) = f.data_path.strip_prefix(prefix) else { continue };
        if props.contains(&rest) {
            return Some(match f.bezt.first().map(|b| b.ipo) {
                Some(fcurve::ipo::BEZ) => "CUBICSPLINE",
                Some(fcurve::ipo::CONST) => "STEP",
                _ => "LINEAR",
            });
        }
    }
    None
}

fn rot_quat(r: &ObRot) -> Q4 {
    let q = match *r {
        ObRot::Quat(q) => q,
        ObRot::Euler(e, o) => crate::bmath::eulo_to_quat(e, o),
        ObRot::AxisAngle(axis, angle) => {
            let l = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
            if l == 0.0 {
                [1.0, 0.0, 0.0, 0.0]
            } else {
                let (s, c) = (0.5 * angle).sin_cos();
                [c, axis[0] / l * s, axis[1] / l * s, axis[2] / l * s]
            }
        }
    };
    // Matrix.decompose(): the quaternion of the normalized rotation matrix.
    mat3_to_quat(&quat_to_mat3(crate::armature::amath::normalize_qt(q)))
}

/// `fcurve_is_constant` and the optimize rules: the kept sample indices (`None`: drop channel).
fn optimize_keys(basis: &[Vec<f32>], animated: bool, keep: bool, st: &ExportSettings) -> Option<Vec<usize>> {
    let n = basis.len();
    if n == 0 {
        return None;
    }
    let cst = (0..basis[0].len()).all(|c| {
        let (lo, hi) = basis.iter().fold((f32::INFINITY, f32::NEG_INFINITY), |(l, h), v| (l.min(v[c]), h.max(v[c])));
        ((hi as f64) - (lo as f64)) < 0.0001
    });
    let all: Vec<usize> = (0..n).collect();
    if !st.optimize {
        return if animated || keep || !cst { Some(all) } else { None };
    }
    if animated || keep {
        Some(if cst && n >= 2 { vec![0, n - 1] } else { all })
    } else if cst {
        None
    } else {
        Some(all)
    }
}

/// mathutils `EXPP_FloatsAreEqual` (Lomont compare, `max_diff` ULPs).
fn floats_are_equal(af: f32, bf: f32, max_diff: i32) -> bool {
    let ai = af.to_bits() as i32;
    let bi = bf.to_bits() as i32;
    let test = if ((ai ^ bi) as u32) >> 31 != 0 { -1i32 } else { 0 };
    let diff = (ai ^ (test & 0x7fff_ffff)).wrapping_sub(bi);
    let v1 = max_diff.wrapping_add(diff);
    let v2 = max_diff.wrapping_sub(diff);
    (v1 | v2) >= 0
}

/// mathutils `EXPP_VectorsAreEqual`: the `==` of `Vector` and `Quaternion`.
fn vectors_are_equal(a: &[f32], b: &[f32], max_diff: i32) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(&x, &y)| floats_are_equal(x, y, max_diff))
}

fn sampler_interpolation(kept: usize, animated: bool, chan_interp: Option<&'static str>, first_eq_last: bool) -> &'static str {
    let ci = chan_interp.unwrap_or("LINEAR");
    if kept > 2 {
        if ci == "STEP" {
            "STEP"
        } else {
            "LINEAR"
        }
    } else if kept == 1 {
        if !animated {
            "STEP"
        } else if ci == "CUBICSPLINE" {
            "LINEAR"
        } else {
            ci
        }
    } else if !animated || first_eq_last {
        "STEP"
    } else {
        "LINEAR"
    }
}

/// Sample the export channels of one action slot (`gather_action_armature_sampled` /
/// `gather_action_object_sampled`). `base` is the pose of the channels that the action does not
/// key (the import pose, or identity after `reset_bone_matrix`).
pub fn sample_item(scene: &Scene, tg: &Targets, item: &ExportItem, base: Option<&PoseValues>, st: &ExportSettings) -> Vec<SampledChannel> {
    let (start, end, slide) = action_range(item, st);
    let step = st.frame_step.max(1);
    let mut frames = Vec::new();
    let mut f = start;
    while f <= end {
        frames.push(f);
        f += step;
    }
    if frames.is_empty() {
        return Vec::new();
    }
    let times: Vec<f32> = frames.iter().map(|&f| ((f - slide) as f64 / st.fps as f64) as f32).collect();
    let bag = item.action.channelbag(item.slot);
    let mut out = Vec::new();
    match item.owner {
        Owner::Armature(ai) => {
            let ta = &tg.arms[ai];
            let arm = &ta.arm;
            let modes: Vec<i32> = arm.maps.iter().map(|m| m.rotation_mode).collect();
            let rest = PoseValues::rest(arm);
            let base = base.unwrap_or(&rest);
            let poses: Vec<PoseValues> = frames
                .iter()
                .map(|&fr| {
                    let ch: Vec<Channel> = item.action.evaluate(item.slot, fr as f32);
                    apply_pose_channels(arm, base, Some(&modes), &ch)
                })
                .collect();
            // The exporter cache (`armature_caching`): the bone matrix comes from the evaluated pose
            // matrices, `rest_mat^-1 @ parent.matrix^-1 @ bone.matrix` (root bone:
            // `matrix_local^-1 @ bone.matrix`), then `decompose()`. Its float noise decides the
            // constant tests and the 2-key interpolation, like in Blender.
            let rest_b = arm.rest_bones();
            let pose_mats: Vec<Vec<M4>> = poses.iter().map(|p| crate::armature::pose::where_is(&rest_b, &p.bones)).collect();
            let exp: Vec<Vec<(V3, Q4, V3)>> = pose_mats
                .iter()
                .map(|mats| {
                    (0..arm.bones.len())
                        .map(|bi| {
                            let b = &arm.bones[bi];
                            let m = match b.parent {
                                Some(p) => {
                                    let rest_mat = py_mul_m4(&invert_m4(&arm.bones[p].matrix_local).0, &b.matrix_local);
                                    py_mul_m4(&py_mul_m4(&invert_m4(&rest_mat).0, &invert_m4(&mats[p]).0), &mats[bi])
                                }
                                None => py_mul_m4(&invert_m4(&b.matrix_local).0, &mats[bi]),
                            };
                            crate::armature::gltf_io::py_decompose(&m)
                        })
                        .collect()
                })
                .collect();
            for (bi, b) in arm.bones.iter().enumerate() {
                let prefix = format!("pose.bones[\"{}\"].", escape_identifier(&b.name));
                let m: &NodeMap = &arm.maps[bi];
                let trs: Vec<(V3, Q4, V3)> = poses.iter().map(|p| m.pose_to_node_trs(&p.bones[bi])).collect();
                for (path, props) in [
                    ("translation", &["location"][..]),
                    ("rotation", &["rotation_quaternion", "rotation_euler", "rotation_axis_angle"][..]),
                    ("scale", &["scale"][..]),
                ] {
                    let ci = channel_interpolation(bag, &prefix, props);
                    let animated = ci.is_some();
                    let basis: Vec<Vec<f32>> = exp
                        .iter()
                        .map(|e| {
                            let (t, r, s) = e[bi];
                            match path {
                                "translation" => t.to_vec(),
                                "rotation" => r.to_vec(),
                                _ => s.to_vec(),
                            }
                        })
                        .collect();
                    let Some(kept) = optimize_keys(&basis, animated, st.keep_anim_armature, st) else { continue };
                    let first_eq_last = kept.len() == 2 && vectors_are_equal(&basis[kept[0]], &basis[kept[1]], 1);
                    let mut values = Vec::new();
                    let mut prev: Option<[f32; 4]> = None;
                    for &k in &kept {
                        let (t, r, s) = trs[k];
                        match path {
                            "translation" => values.extend_from_slice(&loc_blender_to_gltf(t)),
                            "rotation" => {
                                let mut q = quat_blender_to_gltf(r);
                                if let Some(p) = prev {
                                    if p[0] * q[0] + p[1] * q[1] + p[2] * q[2] + p[3] * q[3] < 0.0 {
                                        q = [-q[0], -q[1], -q[2], -q[3]];
                                    }
                                }
                                prev = Some(q);
                                values.extend_from_slice(&q);
                            }
                            _ => values.extend_from_slice(&scale_blender_to_gltf(s)),
                        }
                    }
                    out.push(SampledChannel {
                        node: b.node,
                        path,
                        interpolation: sampler_interpolation(kept.len(), animated, ci, first_eq_last),
                        times: kept.iter().map(|&k| times[k]).collect(),
                        values,
                    });
                }
            }
            // Object channels of the armature itself (only the animated ones).
            if ta.node != usize::MAX {
                out.extend(sample_object(scene, ta.node, item, bag, &frames, &times, st, true));
            }
        }
        Owner::Node(n) => out.extend(sample_object(scene, n, item, bag, &frames, &times, st, false)),
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn sample_object(scene: &Scene, node: usize, item: &ExportItem, bag: Option<&super::Channelbag>, frames: &[i32], times: &[f32], st: &ExportSettings, only_animated: bool) -> Vec<SampledChannel> {
    let nd = &scene.nodes()[node];
    let (bt, br, bs) = gltf_io::node_trs_blender(nd);
    let mut out = Vec::new();
    let vals: Vec<(V3, Q4, V3)> = frames
        .iter()
        .map(|&fr| {
            let (mut t, mut q, mut s) = (bt, br, bs);
            let mut eul: Option<[f32; 3]> = None;
            for (path, idx, v) in item.action.evaluate(item.slot, fr as f32) {
                let i = idx as usize;
                match path.as_str() {
                    "location" if i < 3 => t[i] = v,
                    "rotation_quaternion" if i < 4 => q[i] = v,
                    "rotation_euler" if i < 3 => eul.get_or_insert([0.0; 3])[i] = v,
                    "scale" if i < 3 => s[i] = v,
                    _ => {}
                }
            }
            if let Some(e) = eul {
                q = crate::bmath::eulo_to_quat(e, 1);
            }
            (t, rot_quat(&ObRot::Quat(q)), s)
        })
        .collect();
    for (path, props) in [("translation", &["location"][..]), ("rotation", &["rotation_quaternion", "rotation_euler", "rotation_axis_angle"][..]), ("scale", &["scale"][..])] {
        let ci = channel_interpolation(bag, "", props);
        let animated = ci.is_some();
        if only_animated && !animated {
            continue;
        }
        let basis: Vec<Vec<f32>> = vals
            .iter()
            .map(|(t, q, s)| match path {
                "translation" => t.to_vec(),
                "rotation" => q.to_vec(),
                _ => s.to_vec(),
            })
            .collect();
        let Some(kept) = optimize_keys(&basis, animated, st.keep_anim_object, st) else { continue };
        let first_eq_last = kept.len() == 2 && vectors_are_equal(&basis[kept[0]], &basis[kept[1]], 1);
        let mut values = Vec::new();
        for &k in &kept {
            let (t, q, s) = vals[k];
            match path {
                "translation" => values.extend_from_slice(&loc_blender_to_gltf(t)),
                "rotation" => values.extend_from_slice(&quat_blender_to_gltf(q)),
                _ => values.extend_from_slice(&scale_blender_to_gltf(s)),
            }
        }
        out.push(SampledChannel {
            node,
            path,
            interpolation: sampler_interpolation(kept.len(), animated, ci, first_eq_last),
            times: kept.iter().map(|&k| times[k]).collect(),
            values,
        });
    }
    out
}

/// The export order and base poses of the exporter (`gather_actions_animations`): for each owner,
/// its items in action name order; the pose bones reset to identity before an action that is not
/// the current one. Returns (animation name, channels) in name order, merged by name.
pub fn export_items(scene: &Scene, tg: &Targets, items: &[ExportItem], st: &ExportSettings) -> Vec<(String, Vec<SampledChannel>)> {
    let mut owners: Vec<Owner> = Vec::new();
    for it in items {
        if !owners.contains(&it.owner) {
            owners.push(it.owner);
        }
    }
    let mut merged: Vec<(String, Vec<SampledChannel>)> = Vec::new();
    for o in owners {
        let mut its: Vec<&ExportItem> = items.iter().filter(|i| i.owner == o).collect();
        its.sort_by_key(|i| i.action.name.to_lowercase());
        let mut current_is_active = true;
        for (k, it) in its.iter().enumerate() {
            // The first action keeps the current pose when it is the active action.
            if !(k == 0 && it.active) {
                current_is_active = false;
            }
            let base = match o {
                Owner::Armature(a) if current_is_active => Some(&tg.arms[a].import_pose),
                _ => None,
            };
            let ch = sample_item(scene, tg, it, base, st);
            if ch.is_empty() {
                continue;
            }
            match merged.iter_mut().find(|(n, _)| *n == it.name) {
                Some((_, v)) => v.extend(ch),
                None => merged.push((it.name.clone(), ch)),
            }
        }
    }
    merged.sort_by(|a, b| a.0.to_lowercase().cmp(&b.0.to_lowercase()));
    merged
}

/// Write sampled animations into the scene (new accessors and `animations` entries). With
/// `replace`, the old glTF animations are removed first. Returns the indices of the new animations.
pub fn write_animations(scene: &mut Scene, anims: &[(String, Vec<SampledChannel>)], replace: bool) -> Vec<usize> {
    if replace {
        scene.doc_mut()["animations"] = json!([]);
    }
    let mut out = Vec::new();
    for (name, chans) in anims {
        let mut samplers = Vec::new();
        let mut channels = Vec::new();
        for c in chans {
            let comps = c.values.len() / c.times.len().max(1);
            let mut ia = Accessor::from_f32(FLOAT, 1, false, &c.times);
            let lo = c.times.iter().cloned().fold(f32::INFINITY, f32::min);
            let hi = c.times.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            ia.min = Some(json!([lo]));
            ia.max = Some(json!([hi]));
            let oa = Accessor::from_f32(FLOAT, comps, false, &c.values);
            let ii = scene.add_accessor(ia);
            let oi = scene.add_accessor(oa);
            samplers.push(json!({"input": ii, "interpolation": c.interpolation, "output": oi}));
            channels.push(json!({"sampler": samplers.len() - 1, "target": {"node": c.node, "path": c.path}}));
        }
        let arr = scene.array_mut("animations");
        arr.push(json!({"name": name, "channels": channels, "samplers": samplers}));
        out.push(arr.len() - 1);
    }
    out
}

/// Write a pose clip as a glTF animation (step-0 contract): pose `i` at time `i / fps`, the node TRS
/// of each joint (`NodeMap::pose_to_node_trs`), LINEAR, quaternion sign kept continuous.
pub fn write_pose_clip(scene: &mut Scene, arm: &Armature, poses: &[PoseValues], fps: f32, name: &str) -> Result<usize> {
    if poses.is_empty() {
        return Err(Error::msg("write_clip: no poses"));
    }
    if fps <= 0.0 {
        return Err(Error::msg("write_clip: fps must be > 0"));
    }
    let times: Vec<f32> = (0..poses.len()).map(|i| (i as f64 / fps as f64) as f32).collect();
    let mut chans = Vec::new();
    for (bi, b) in arm.bones.iter().enumerate() {
        let m = &arm.maps[bi];
        let trs: Vec<(V3, Q4, V3)> = poses.iter().map(|p| m.pose_to_node_trs(p.bones.get(bi).unwrap_or(&BonePose::default()))).collect();
        let mut t = Vec::new();
        let mut r = Vec::new();
        let mut s = Vec::new();
        let mut prev: Option<[f32; 4]> = None;
        for &(tt, rr, ss) in &trs {
            t.extend_from_slice(&loc_blender_to_gltf(tt));
            let mut q = quat_blender_to_gltf(rr);
            if let Some(p) = prev {
                if p[0] * q[0] + p[1] * q[1] + p[2] * q[2] + p[3] * q[3] < 0.0 {
                    q = [-q[0], -q[1], -q[2], -q[3]];
                }
            }
            prev = Some(q);
            r.extend_from_slice(&q);
            s.extend_from_slice(&scale_blender_to_gltf(ss));
        }
        for (path, values) in [("translation", t), ("rotation", r), ("scale", s)] {
            chans.push(SampledChannel { node: b.node, path, interpolation: "LINEAR", times: times.clone(), values });
        }
    }
    Ok(write_animations(scene, &[(name.to_string(), chans)], false)[0])
}

/// Make sure that the doc value is an array (for `animations` before the first write).
#[allow(dead_code)]
fn ensure_array(v: &mut Value) {
    if !v.is_array() {
        *v = json!([]);
    }
}

pub fn register(_reg: &mut Registry) {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unused_names_get_a_suffix() {
        let mut h = HashSet::new();
        h.insert("Walk".to_string());
        assert_eq!(find_unused_name(&h, "Walk"), "Walk.001");
        assert_eq!(find_unused_name(&h, "Run"), "Run");
    }

    #[test]
    fn conversions_are_inverse() {
        let l = [1.0, 2.0, 3.0];
        assert_eq!(loc_blender_to_gltf(loc_gltf_to_blender(&l)), l);
        let q = [0.1, 0.2, 0.3, 0.9];
        assert_eq!(quat_blender_to_gltf(quat_gltf_to_blender(&q)), q);
        assert_eq!(scale_blender_to_gltf(scale_gltf_to_blender(&l)), l);
    }
}
