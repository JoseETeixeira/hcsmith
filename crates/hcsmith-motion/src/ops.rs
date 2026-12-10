//! The motion ops: motion_rig, motion_keys, motion_inbetween, motion_check, motion_export.
//! All docs are in the `motion` guide (hcsmith-cli guides/motion.md); the op docs here stay short.

use crate::rig::{SomaRig, m4_to_tf, model_to_runtime, pose_error};
use crate::runtime::{Model, Precision, model_dir};
use crate::soma::{self, Config, MAX_TOKENS, MIN_TOKENS, POSES_PER_TOKEN};
use crate::footlock;
use crate::xf::{self, Q, Tf};
use hcsmith_core::action::retarget::find_armature;
use hcsmith_core::action::{apply_pose_channels, gltf_anim};
use hcsmith_core::armature::amath::loc_quat_size_to_mat4;
use hcsmith_core::armature::pose::pchan_apply_mat4;
use hcsmith_core::armature::{self, Armature, BonePose, PoseValues};
use hcsmith_core::bmath::{M4, ObRot};
use hcsmith_core::ops::{Args, Ctx, OpSpec, PType, Registry, choice, opt, req};
use hcsmith_core::{Error, Result};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::ops::Mul;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

const MIN_FRAMES: usize = 18;
const MAX_FRAMES: usize = 58;

fn err(s: impl Into<String>) -> Error {
    Error::msg(s.into())
}
fn r6(x: f64) -> f64 {
    (x * 1e6).round() / 1e6
}

// ---- model cache (one load per process and precision) ----

fn model(prec: Precision, threads: usize, ort_lib: Option<&str>) -> std::result::Result<(Arc<Model>, bool), String> {
    static CACHE: OnceLock<Mutex<HashMap<String, Arc<Model>>>> = OnceLock::new();
    let key = format!("{prec:?}/{threads}");
    let c = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(m) = c.lock().unwrap().get(&key) {
        return Ok((m.clone(), true));
    }
    let m = Arc::new(Model::load(&model_dir(), prec, threads, ort_lib)?);
    c.lock().unwrap().insert(key, m.clone());
    Ok((m, false))
}

// ---- rig, clips and poses ----

fn bone_map_arg(a: &Args) -> Result<Vec<(String, String)>> {
    match a.raw("bone_map") {
        Value::Null => Ok(vec![]),
        Value::Object(o) => o
            .iter()
            .map(|(s, g)| g.as_str().map(|g| (s.clone(), g.to_string())).ok_or_else(|| err(format!("op '{}': bone_map values must be game bone names", a.op))))
            .collect(),
        _ => Err(err(format!("op '{}': bone_map must be {{SOMA joint: game bone}}", a.op))),
    }
}

fn make_rig(ctx: &Ctx, a: &Args) -> Result<SomaRig> {
    let arm = find_armature(&ctx.scene, a.opt_str("target").as_deref())?;
    let world = armature::armature_world(&ctx.scene, &arm);
    SomaRig::new(arm, world, bone_map_arg(a)?, a.bool("rest_match")).map_err(|e| err(format!("op '{}': {e}", a.op)))
}

/// Animation index from a name or an index.
fn anim_index(scene: &hcsmith_core::scene::Scene, v: &Value, op: &str) -> Result<usize> {
    let names = gltf_anim::track_names(scene);
    match v {
        Value::Number(n) => {
            let i = n.as_u64().unwrap_or(u64::MAX) as usize;
            if i < names.len() { Ok(i) } else { Err(err(format!("op '{op}': animation {i} does not exist ({} animations)", names.len()))) }
        }
        Value::String(s) => names.iter().position(|n| n == s).ok_or_else(|| err(format!("op '{op}': no animation '{s}'. Animations: {}", names.join(", ")))),
        _ => Err(err(format!("op '{op}': give the clip as a name or an index"))),
    }
}

/// Samples an armature animation at times in seconds.
struct ClipSampler {
    action: hcsmith_core::action::Action,
    slot: i32,
    fps: f32,
    range: [f32; 2],
}

impl ClipSampler {
    fn new(scene: &hcsmith_core::scene::Scene, arm: &Armature, anim: usize) -> Result<ClipSampler> {
        let fps = gltf_anim::scene_fps(scene);
        let imp = gltf_anim::import_armature_action(scene, arm, anim, fps)?;
        let range = imp.action.frame_range();
        Ok(ClipSampler { action: imp.action, slot: imp.slot, fps, range })
    }
    fn duration_s(&self) -> f32 {
        (self.range[1] - self.range[0]) / self.fps
    }
    fn pose(&self, arm: &Armature, time_s: f32) -> PoseValues {
        let f = (self.range[0] + time_s * self.fps).clamp(self.range[0], self.range[1]);
        apply_pose_channels(arm, &PoseValues::rest(arm), None, &self.action.evaluate(self.slot, f))
    }
}

fn q_blender(q: Q) -> [f32; 4] {
    [q.w, q.x, q.y, q.z]
}
fn q_from_blender(q: [f32; 4]) -> Q {
    Q::new(q[1], q[2], q[3], q[0])
}

/// Blender XYZ Euler (degrees) to a quaternion: R = Rz Ry Rx.
fn euler_xyz_deg(e: [f32; 3]) -> Q {
    let qx = Q::from_axis_angle([1.0, 0.0, 0.0], e[0].to_radians());
    let qy = Q::from_axis_angle([0.0, 1.0, 0.0], e[1].to_radians());
    let qz = Q::from_axis_angle([0.0, 0.0, 1.0], e[2].to_radians());
    qz.mul(qy).mul(qx)
}

fn set_rotation(b: &BonePose, q: Q) -> BonePose {
    let m = loc_quat_size_to_mat4(b.location, q_blender(q), b.scale);
    let mut out = pchan_apply_mat4(&m, b, false);
    out.location = b.location;
    out.scale = b.scale;
    out
}

fn rot_of(b: &BonePose) -> Q {
    let m = hcsmith_core::armature::pose::pchan_rot_to_mat3(&b.rotation);
    Q::from_cols(m[0], m[1], m[2])
}

/// Channel blend of two poses (unmapped bones between keys): location and scale linear, rotation slerp.
fn blend_pose(a: &PoseValues, b: &PoseValues, u: f32) -> PoseValues {
    let mut out = a.clone();
    for (i, (pa, pb)) in a.bones.iter().zip(&b.bones).enumerate() {
        out.bones[i] = blend_bone(pa, pb, u);
    }
    out
}

/// One bone channel set blended from `pa` to `pb` (location and scale linear, rotation slerp).
pub(crate) fn blend_bone(pa: &BonePose, pb: &BonePose, u: f32) -> BonePose {
    let l = |x: [f32; 3], y: [f32; 3]| [x[0] + (y[0] - x[0]) * u, x[1] + (y[1] - x[1]) * u, x[2] + (y[2] - x[2]) * u];
    let mut p = *pa;
    p.location = l(pa.location, pb.location);
    p.scale = l(pa.scale, pb.scale);
    p.rotation = match (pa.rotation, pb.rotation) {
        (ObRot::Quat(x), ObRot::Quat(y)) => {
            let (qa, mut qb) = (q_from_blender(x), q_from_blender(y));
            if qa.x * qb.x + qa.y * qb.y + qa.z * qb.z + qa.w * qb.w < 0.0 {
                qb = Q::new(-qb.x, -qb.y, -qb.z, -qb.w);
            }
            ObRot::Quat(q_blender(qa.normalize().slerp(qb.normalize(), u).normalize()))
        }
        (ObRot::Euler(x, o), ObRot::Euler(y, _)) => ObRot::Euler(l(x, y), o),
        _ => {
            let q = rot_of(pa).slerp(rot_of(pb), u);
            set_rotation(pa, q).rotation
        }
    };
    p
}

// ---- keys ----

#[derive(Clone)]
struct Key {
    frame: i64,
    pose: PoseValues,
    soma: Vec<Tf>,
    /// (clip sampler index, time in seconds) of a `source` key.
    src: Option<(usize, f32)>,
}

fn soma_heading(rig: &SomaRig, locals: &[Tf]) -> f32 {
    let w = soma::world_pose(locals, &rig.sk.parents, crate::xf::TI);
    let r = w[rig.binding.right_leg].p;
    let l = w[rig.binding.left_leg].p;
    let a = [r[0] - l[0], r[1] - l[1]];
    (a[0]).atan2(-a[1])
}

/// The key list from `keys`: a JSON list, or a file with a list or {"keys": [...]}.
fn key_list(ctx: &Ctx, a: &Args) -> Result<Vec<Value>> {
    let op = &a.op;
    Ok(match a.raw("keys") {
        Value::Array(v) => v.clone(),
        Value::String(p) => {
            let t = std::fs::read_to_string(ctx.path(p)).map_err(|e| err(format!("op '{op}': cannot read keys file {p}: {e}")))?;
            let v: Value = serde_json::from_str(&t).map_err(|e| err(format!("op '{op}': keys file {p}: {e}")))?;
            match v.get("keys").cloned().unwrap_or(v) {
                Value::Array(a) => a,
                _ => return Err(err(format!("op '{op}': keys file {p} has no key list"))),
            }
        }
        _ => return Err(err(format!("op '{op}': keys must be a list of key objects or a keys file path"))),
    })
}

fn resolve_keys(ctx: &Ctx, rig: &SomaRig, a: &Args, samplers: &mut Vec<(usize, ClipSampler)>) -> Result<Vec<Key>> {
    let op = a.op.clone();
    let list = key_list(ctx, a)?;
    if list.len() < 2 {
        return Err(err(format!("op '{op}': give at least 2 keys")));
    }
    let rest = PoseValues::rest(&rig.game);
    let rest_root_game = game_root(rig, &rest);
    let rest_heading = soma_heading(rig, &rig.rest_locals);
    let mut keys = Vec::new();
    for (i, k) in list.iter().enumerate() {
        let frame = k.get("frame").and_then(|f| f.as_i64()).ok_or_else(|| err(format!("op '{op}': key {i}: 'frame' (integer) is missing")))?;
        let mut pose = rest.clone();
        let mut src = None;
        if let Some(s) = k.get("source") {
            let anim = anim_index(&ctx.scene, s.get("clip").unwrap_or(&Value::Null), &op)?;
            let t = s.get("time_s").and_then(|v| v.as_f64()).ok_or_else(|| err(format!("op '{op}': key {i}: source needs 'time_s' (seconds)")))? as f32;
            let si = match samplers.iter().position(|(an, _)| *an == anim) {
                Some(si) => si,
                None => {
                    samplers.push((anim, ClipSampler::new(&ctx.scene, &rig.game, anim)?));
                    samplers.len() - 1
                }
            };
            let cs = &samplers[si].1;
            if t < 0.0 || t > cs.duration_s() + 1e-4 {
                return Err(err(format!("op '{op}': key {i}: time_s {t} is outside the clip (0 to {:.3} s)", cs.duration_s())));
            }
            pose = cs.pose(&rig.game, t);
            src = Some((si, t));
        }
        if let Some(Value::Object(o)) = k.get("pose") {
            for (bone, e) in o {
                let name = rig.map.iter().find(|(s, _)| s == bone).map(|(_, g)| g.clone()).unwrap_or_else(|| bone.clone());
                let bi = rig.game.bone(&name).ok_or_else(|| err(format!("op '{op}': key {i}: no bone '{bone}' (give a game bone or a mapped SOMA joint)")))?;
                let v: Vec<f32> = e.as_array().map(|x| x.iter().filter_map(|y| y.as_f64()).map(|y| y as f32).collect()).unwrap_or_default();
                if v.len() != 3 {
                    return Err(err(format!("op '{op}': key {i}: pose.{bone} must be [x_deg, y_deg, z_deg] (XYZ Euler of the pose channel)")));
                }
                pose.bones[bi] = set_rotation(&pose.bones[bi], euler_xyz_deg([v[0], v[1], v[2]]));
            }
        }
        let mut s = rig.to_soma(&pose).map_err(err)?;
        if let Some(h) = k.get("heading_deg").and_then(|v| v.as_f64()) {
            let cur = soma_heading(rig, &s) - rest_heading;
            let turn = Q::from_axis_angle([0.0, 0.0, 1.0], (h as f32).to_radians() - cur);
            s[0] = Tf::new(s[0].p, turn.mul(s[0].q).normalize());
        }
        if let Some(r) = k.get("root_m").and_then(|v| v.as_array()) {
            let r: Vec<f32> = r.iter().filter_map(|x| x.as_f64()).map(|x| x as f32).collect();
            if r.len() != 3 {
                return Err(err(format!("op '{op}': key {i}: root_m must be [x, y, z] (metres, game world, root bone head)")));
            }
            let sr = rig.rest_locals[0].p;
            s[0].p = [0, 1, 2].map(|c| sr[c] + rig.scale * (r[c] - rest_root_game[c]));
        }
        if k.get("heading_deg").is_some() || k.get("root_m").is_some() {
            pose = rig.to_game(&s, Some(&pose)).map_err(err)?;
        }
        keys.push(Key { frame, pose, soma: s, src });
    }
    for w in keys.windows(2) {
        if w[1].frame <= w[0].frame {
            return Err(err(format!("op '{op}': key frames must increase ({} then {})", w[0].frame, w[1].frame)));
        }
    }
    Ok(keys)
}

/// Segment plan: model frames at 30 Hz from key to key (both included), token count, time stretch.
struct Seg {
    frames30: f64,
    tokens: usize,
    stretch: f64,
}

fn plan(keys: &[Key], fps: f64, allow_resample: bool, op: &str) -> Result<Vec<Seg>> {
    let mut out = vec![];
    for (i, w) in keys.windows(2).enumerate() {
        let dt = (w[1].frame - w[0].frame) as f64 / fps;
        let l30 = dt * 30.0 + 1.0;
        if l30 > MAX_FRAMES as f64 + 1e-6 {
            return Err(err(format!(
                "op '{op}': segment {i} (frames {} to {}) is {:.1} model frames at 30 Hz; the limit is {MAX_FRAMES} (1.9 s). Add a key between them",
                w[0].frame, w[1].frame, l30
            )));
        }
        if l30 < MIN_FRAMES as f64 - 1e-6 && !allow_resample {
            return Err(err(format!(
                "op '{op}': segment {i} (frames {} to {}) is {:.1} model frames at 30 Hz; the minimum is {MIN_FRAMES} (0.6 s). Move the keys apart, or set allow_resample=true to compress the motion in time",
                w[0].frame, w[1].frame, l30
            )));
        }
        let tokens = (MIN_TOKENS..=MAX_TOKENS).min_by(|&a, &b| {
            let fa = (soma::valid_frame_count(a) as f64 - l30).abs();
            let fb = (soma::valid_frame_count(b) as f64 - l30).abs();
            fa.partial_cmp(&fb).unwrap()
        });
        let tokens = tokens.unwrap();
        let model_dt = (soma::valid_frame_count(tokens) - 1) as f64 / 30.0;
        out.push(Seg { frames30: l30, tokens, stretch: model_dt / dt });
    }
    Ok(out)
}

/// (C4) Anchor keys for short_segments = "warp": from the first key, the next anchor is the first key at least the
/// model minimum (MIN_FRAMES at 30 Hz) on; a short rest is joined to the last segment when it fits (MAX_FRAMES).
/// The first and the last key are always anchors.
fn anchor_keys(frames: &[i64], fps: f64) -> Vec<usize> {
    let last = frames.len() - 1;
    let l30 = |a: usize, b: usize| (frames[b] - frames[a]) as f64 / fps * 30.0 + 1.0;
    let (lo, hi) = (MIN_FRAMES as f64 - 1e-6, MAX_FRAMES as f64 + 1e-6);
    let mut out = vec![0];
    let mut i = 0;
    while i < last {
        match (i + 1..=last).find(|&j| l30(i, j) >= lo) {
            Some(j) => {
                if j < last && l30(j, last) < lo && l30(i, last) <= hi {
                    out.push(last);
                    break;
                }
                out.push(j);
                i = j;
            }
            None => {
                if out.len() > 1 && l30(out[out.len() - 2], last) <= hi {
                    out.pop();
                }
                out.push(last);
                break;
            }
        }
    }
    out
}

/// Rotation vector (axis x angle, rad) of a unit quaternion, short way.
fn qlog(q: Q) -> [f32; 3] {
    let q = if q.w < 0.0 { Q::new(-q.x, -q.y, -q.z, -q.w) } else { q };
    let s = (q.x * q.x + q.y * q.y + q.z * q.z).sqrt();
    if s < 1e-8 {
        return [2.0 * q.x, 2.0 * q.y, 2.0 * q.z];
    }
    let ang = 2.0 * s.atan2(q.w);
    [q.x / s * ang, q.y / s * ang, q.z / s * ang]
}

fn qexp(v: [f32; 3]) -> Q {
    let ang = xf::length(v);
    if ang < 1e-8 {
        return Q::new(0.5 * v[0], 0.5 * v[1], 0.5 * v[2], 1.0).normalize();
    }
    Q::from_axis_angle(xf::scale(v, 1.0 / ang), ang)
}

/// Cubic Hermite (non-uniform Catmull-Rom tangents) through the knots `(t, v)` at `x`; `period` > 0 = a loop
/// (the first knot equals the last), else one-sided tangents at the ends.
fn knot_spline(t: &[f64], v: &[[f32; 3]], period: f64, x: f64) -> [f32; 3] {
    let m = t.len();
    let k = (0..m - 1).find(|&k| x <= t[k + 1]).unwrap_or(m - 2);
    let tangent = |k: usize| -> [f32; 3] {
        let (tp, vp, tn, vn) = if k == 0 {
            if period > 0.0 { (t[m - 2] - period, v[m - 2], t[1], v[1]) } else { (t[0], v[0], t[1], v[1]) }
        } else if k == m - 1 {
            if period > 0.0 { (t[m - 2], v[m - 2], t[1] + period, v[1]) } else { (t[m - 2], v[m - 2], t[m - 1], v[m - 1]) }
        } else {
            (t[k - 1], v[k - 1], t[k + 1], v[k + 1])
        };
        let d = (tn - tp).max(1e-9) as f32;
        [(vn[0] - vp[0]) / d, (vn[1] - vp[1]) / d, (vn[2] - vp[2]) / d]
    };
    let h = (t[k + 1] - t[k]).max(1e-9);
    let u = ((x - t[k]) / h).clamp(0.0, 1.0) as f32;
    let (u2, u3) = (u * u, u * u * u);
    let (h00, h10, h01, h11) = (2.0 * u3 - 3.0 * u2 + 1.0, u3 - 2.0 * u2 + u, -2.0 * u3 + 3.0 * u2, u3 - u2);
    let (m0, m1) = (tangent(k), tangent(k + 1));
    let hf = h as f32;
    [0, 1, 2].map(|c| h00 * v[k][c] + h10 * hf * m0[c] + h01 * v[k + 1][c] + h11 * hf * m1[c])
}

/// (C4) Displacement warp: each key at output frame `kf[k]` gets the pose `targets[k]`. Per bone, the rotation
/// offset (key x model^-1, as a rotation vector) and the location offset are 0 at the anchor keys and the key
/// offsets at the other keys, joined by a smooth cubic over the key frames. Returns the largest rotation offset (deg).
fn key_warp(poses: &mut [PoseValues], kf: &[usize], targets: &[&PoseValues], anchors: &[usize], loop_: bool) -> f32 {
    let t: Vec<f64> = kf.iter().map(|&f| f as f64).collect();
    let period = if loop_ { t[t.len() - 1] - t[0] } else { 0.0 };
    let nb = poses[0].bones.len();
    let mut max_deg = 0f32;
    for b in 0..nb {
        let mut rv = vec![[0f32; 3]; kf.len()];
        let mut lv = vec![[0f32; 3]; kf.len()];
        for (k, &f) in kf.iter().enumerate() {
            if anchors.contains(&k) {
                continue;
            }
            let (m, g) = (&poses[f].bones[b], &targets[k].bones[b]);
            rv[k] = qlog((rot_of(g) * rot_of(m).inverse()).normalize());
            lv[k] = xf::sub(g.location, m.location);
            max_deg = max_deg.max(xf::length(rv[k]).to_degrees());
        }
        if rv.iter().chain(&lv).all(|v| v.iter().all(|x| x.abs() < 1e-9)) {
            continue;
        }
        for (f, pose) in poses.iter_mut().enumerate().take(kf[kf.len() - 1] + 1).skip(kf[0]) {
            let x = f as f64;
            let d = qexp(knot_spline(&t, &rv, period, x));
            let dl = knot_spline(&t, &lv, period, x);
            let m = pose.bones[b];
            let mut nbp = set_rotation(&m, (d * rot_of(&m)).normalize());
            nbp.location = xf::add(m.location, dl);
            pose.bones[b] = nbp;
        }
    }
    max_deg
}

/// (C4) Model time per output time of a segment: the stretch of a resampled segment (shorter than the model minimum,
/// `allow_resample`), else 1. Segments of normal length keep the C3 spans (their stretch, 0.9-1.05, is not used).
fn time_scale(seg: &Seg) -> f64 {
    if seg.frames30 < MIN_FRAMES as f64 - 1e-6 { seg.stretch } else { 1.0 }
}

/// Local transform blend (root position linear, rotations slerp; `u` may be outside 0..1).
fn interp(a: &[Tf], b: &[Tf], u: f32) -> Vec<Tf> {
    a.iter()
        .zip(b)
        .enumerate()
        .map(|(j, (x, y))| {
            let mut qy = y.q;
            if x.q.x * qy.x + x.q.y * qy.y + x.q.z * qy.z + x.q.w * qy.w < 0.0 {
                qy = Q::new(-qy.x, -qy.y, -qy.z, -qy.w);
            }
            let q = x.q.slerp(qy, u).normalize();
            let p = if j == 0 { crate::xf::lerp(x.p, y.p, u) } else { x.p };
            Tf::new(p, q)
        })
        .collect()
}

fn contact_ranges(c: &[[f32; 4]], start: i64) -> Value {
    let names = ["left_heel", "left_toe", "right_heel", "right_toe"];
    let mut out = serde_json::Map::new();
    for (k, n) in names.iter().enumerate() {
        let mut ranges = vec![];
        let mut open: Option<usize> = None;
        for (f, row) in c.iter().enumerate() {
            match (row[k] > 0.5, open) {
                (true, None) => open = Some(f),
                (false, Some(s)) => {
                    ranges.push(json!([start + s as i64, start + f as i64 - 1]));
                    open = None;
                }
                _ => {}
            }
        }
        if let Some(s) = open {
            ranges.push(json!([start + s as i64, start + c.len() as i64 - 1]));
        }
        out.insert(n.to_string(), Value::Array(ranges));
    }
    Value::Object(out)
}

// ---- ops ----

fn motion_rig(ctx: &mut Ctx, a: &Args) -> Result<Value> {
    let t0 = Instant::now();
    let rig = make_rig(ctx, a)?;
    // Round trip on the rest pose and on the frames of the scene clips (every 3rd frame).
    let mapped = rig.mapped_game_bones();
    let all: Vec<usize> = (0..rig.game.bones.len()).collect();
    let mut poses = vec![PoseValues::rest(&rig.game)];
    for anim in 0..gltf_anim::track_names(&ctx.scene).len() {
        if let Ok(cs) = ClipSampler::new(&ctx.scene, &rig.game, anim) {
            let n = ((cs.range[1] - cs.range[0]) / 3.0).floor() as i32;
            for k in 0..=n {
                poses.push(cs.pose(&rig.game, k as f32 * 3.0 / cs.fps));
            }
        }
    }
    let (mut em, mut ea) = ((0f32, 0f32), (0f32, 0f32));
    for p in &poses {
        let w0 = rig.game_world_mats(p);
        let s = rig.to_soma(p).map_err(err)?;
        let r = soma::represent(rig.sk, &rig.binding, &s, model_to_runtime());
        let back = rig.to_game(&r, Some(p)).map_err(err)?;
        let w1 = rig.game_world_mats(&back);
        let m = pose_error(&w0, &w1, &mapped);
        let x = pose_error(&w0, &w1, &all);
        em = (em.0.max(m.0), em.1.max(m.1));
        ea = (ea.0.max(x.0), ea.1.max(x.1));
    }
    let unmapped: Vec<&str> = rig.game.bones.iter().filter(|b| !rig.map.iter().any(|(_, g)| g == &b.name)).map(|b| b.name.as_str()).collect();
    Ok(json!({
        "armature": rig.game.name,
        "profile": rig.profile,
        "bone_map": rig.map.iter().map(|(s, g)| (s.clone(), json!(g))).collect::<serde_json::Map<String, Value>>(),
        "unmapped_bones": unmapped.len(),
        "scale": r6(rig.scale as f64),
        "yaw_deg": r6(rig.yaw_deg as f64),
        "rest_match_deg": rig.rest_match_deg.iter().map(|(n, d)| (n.clone(), json!((*d as f64 * 100.0).round() / 100.0))).collect::<serde_json::Map<String, Value>>(),
        "round_trip": {
            "poses": poses.len(),
            "mapped_max_m": em.0, "mapped_max_deg": em.1,
            "all_max_m": ea.0, "all_max_deg": ea.1,
            "note": "game -> SOMA -> model representation -> game, no model; unmapped bones restored"
        },
        "time_s": r6(t0.elapsed().as_secs_f64()),
    }))
}

fn game_root(rig: &SomaRig, pose: &PoseValues) -> [f32; 3] {
    let hips = rig.map.iter().find(|(s, _)| s == "Hips").and_then(|(_, g)| rig.game.bone(g)).unwrap();
    m4_to_tf(&rig.game_world_mats(pose)[hips]).p
}

fn key_summary(rig: &SomaRig, keys: &[Key], segs: &[Seg]) -> Value {
    json!({
        "keys": keys.iter().map(|k| json!({"frame": k.frame, "root_m": game_root(rig, &k.pose).map(|x| r6(x as f64)), "source": k.src.is_some()})).collect::<Vec<_>>(),
        "segments": segs.iter().enumerate().map(|(i, s)| json!({
            "frames": [keys[i].frame, keys[i + 1].frame],
            "model_frames_30hz": r6(s.frames30),
            "tokens": s.tokens,
            "model_frames": soma::valid_frame_count(s.tokens),
            "time_stretch": r6(s.stretch),
        })).collect::<Vec<_>>(),
    })
}

fn motion_keys(ctx: &mut Ctx, a: &Args) -> Result<Value> {
    let rig = make_rig(ctx, a)?;
    let mut samplers = vec![];
    let keys = resolve_keys(ctx, &rig, a, &mut samplers)?;
    let segs = plan(&keys, a.num("fps"), a.bool("allow_resample"), &a.op)?;
    let mut out = key_summary(&rig, &keys, &segs);
    if let Some(p) = a.opt_str("out") {
        let path = ctx.path(&p);
        let file = json!({"keys": key_list(ctx, a)?});
        std::fs::write(&path, serde_json::to_string_pretty(&file).unwrap()).map_err(|e| err(format!("op '{}': cannot write {}: {e}", a.op, path.display())))?;
        out["out"] = json!(path.display().to_string());
    }
    Ok(out)
}

fn motion_inbetween(ctx: &mut Ctx, a: &Args) -> Result<Value> {
    let op = a.op.clone();
    let t0 = Instant::now();
    let rig = make_rig(ctx, a)?;
    let fps = a.num("fps");
    if fps <= 0.0 {
        return Err(err(format!("op '{op}': fps must be > 0")));
    }
    let target_poses = a.int("target_poses");
    if !(1..=POSES_PER_TOKEN as i64).contains(&target_poses) {
        return Err(err(format!("op '{op}': target_poses must be 1 to 4")));
    }
    let target_poses = target_poses as usize;
    let velocity = a.str("velocity");
    let loop_ = a.bool("loop");
    let mut samplers = vec![];
    let mut keys = resolve_keys(ctx, &rig, a, &mut samplers)?;
    if loop_ {
        let first = keys[0].clone();
        let last = keys.last_mut().unwrap();
        last.pose = first.pose;
        last.soma = first.soma;
        last.src = first.src;
    }
    // (C3) In-place clip with a root travel: the model and the contact stage run in travel space (each key root moved
    // by travel x time); the travel comes off after them, and the in-place keys are put back.
    let tv = a.vec("travel_mps");
    if a.has("travel_mps") && tv.len() != 2 {
        return Err(err(format!("op '{op}': travel_mps must be [x, y] (m/s, world)")));
    }
    let travel = (tv.len() == 2).then(|| [tv[0] as f32, tv[1] as f32]);
    let keys_in_place = keys.clone();
    let f0 = keys[0].frame;
    // SOMA root offset (runtime space, scaled as `root_m`) of the travel at frame `f`.
    let travel_at = |f: i64| -> [f32; 3] {
        let t = travel.unwrap_or([0.0; 2]);
        let s = rig.scale * (f - f0) as f32 / fps as f32;
        [t[0] * s, t[1] * s, 0.0]
    };
    if travel.is_some() {
        for k in keys.iter_mut() {
            let d = travel_at(k.frame);
            k.soma[0].p = xf::add(k.soma[0].p, d);
            k.pose = rig.to_game(&k.soma, Some(&k.pose)).map_err(err)?;
        }
    }
    // (C4) short_segments = "warp": the model runs only between anchor keys that are at least the model minimum
    // apart; the keys between them are hit by a smooth displacement warp of the model output (key_warp).
    let short = a.str("short_segments");
    if short != "resample" && short != "warp" {
        return Err(err(format!("op '{op}': short_segments must be resample or warp")));
    }
    let all_keys = keys.clone();
    let anchors: Vec<usize> = if short == "warp" {
        anchor_keys(&keys.iter().map(|k| k.frame).collect::<Vec<_>>(), fps)
    } else {
        (0..keys.len()).collect()
    };
    if anchors.len() < all_keys.len() {
        keys = anchors.iter().map(|&i| all_keys[i].clone()).collect();
    }
    let segs = plan(&keys, fps, a.bool("allow_resample"), &op)?;
    let prec = Precision::parse(&a.str("precision")).map_err(|e| err(format!("op '{op}': {e}")))?;
    let tl = Instant::now();
    let (m, cached) = model(prec, a.int("threads").max(0) as usize, a.opt_str("ort_lib").as_deref()).map_err(|e| err(format!("op '{op}': {e}")))?;
    let load_s = tl.elapsed().as_secs_f64();
    let m2r = model_to_runtime();
    let sk = rig.sk;
    let n = keys.len();
    // Context and target poses of segment i.
    let src_poses = |si: usize, t: f32, count: usize, dir: f32| -> Vec<Vec<Tf>> {
        (0..count)
            .map(|j| {
                let tt = t + dir * j as f32 / 30.0;
                rig.to_soma(&samplers[si].1.pose(&rig.game, tt.max(0.0))).unwrap()
            })
            .collect()
    };
    // (C4) SOMA pose and length (frames at 30 Hz) of the key after the end key of segment i: the next key of the full
    // list; after the last key of a loop, the second key of the next cycle (one travel period on).
    let next_after = |i: usize| -> Option<(Vec<Tf>, f64)> {
        let full_end = anchors[i + 1];
        let l30 = |a: i64, b: i64| (b - a) as f64 / fps * 30.0 + 1.0;
        if full_end + 1 < all_keys.len() {
            let k = &all_keys[full_end + 1];
            Some((k.soma.clone(), l30(all_keys[full_end].frame, k.frame)))
        } else if loop_ && short == "warp" {
            let period = travel_at(all_keys[all_keys.len() - 1].frame);
            let mut s = all_keys[1].soma.clone();
            s[0].p = xf::add(s[0].p, period);
            Some((s, l30(all_keys[0].frame, all_keys[1].frame)))
        } else {
            None
        }
    };
    let mut raw: Vec<Option<soma::Motion>> = vec![None; n - 1];
    let mut seg_info = vec![json!(null); n - 1];
    let mut run_s = 0.0;
    let order: Vec<usize> = if loop_ { (0..n - 1).chain(std::iter::once(0)).collect() } else { (0..n - 1).collect() };
    for (pass, &i) in order.iter().enumerate() {
        let seg = &segs[i];
        let (ka, kb) = (&keys[i], &keys[i + 1]);
        let prev_i = if pass > 0 && i == 0 { n - 2 } else { i.saturating_sub(1) };
        let prev = if pass > 0 && i == 0 { raw[n - 2].as_ref() } else if i > 0 { raw[i - 1].as_ref() } else { None };
        // (C3) The loop pass of segment 0 takes its context from the last segment: one travel period back.
        let back = if pass > 0 && i == 0 { travel_at(keys[n - 1].frame) } else { [0.0; 3] };
        let mut used = velocity.clone();
        let context: Vec<Vec<Tf>> = match velocity.as_str() {
            "stop" => vec![ka.soma.clone(); POSES_PER_TOKEN],
            "clip" if ka.src.is_some() => {
                let (si, t) = ka.src.unwrap();
                let mut c = src_poses(si, t, POSES_PER_TOKEN, -1.0);
                c.reverse();
                c[POSES_PER_TOKEN - 1] = ka.soma.clone();
                c
            }
            _ => {
                if velocity == "clip" {
                    used = "spline".into();
                }
                if let Some(p) = prev {
                    // (C4) The previous segment ran at its own model time scale: on a change of scale, take the
                    // context poses at the time step of this segment (equal scales: the last poses, as before).
                    let r = time_scale(&segs[prev_i]) / time_scale(seg);
                    let mut c = if (r - 1.0).abs() < 1e-9 {
                        p.poses[p.frames - POSES_PER_TOKEN..].to_vec()
                    } else {
                        (0..POSES_PER_TOKEN)
                            .map(|j| {
                                let x = ((p.frames - 1) as f64 - (POSES_PER_TOKEN - 1 - j) as f64 * r).max(0.0);
                                let k0 = x.floor() as usize;
                                let k1 = (k0 + 1).min(p.frames - 1);
                                interp(&p.poses[k0], &p.poses[k1], (x - k0 as f64) as f32)
                            })
                            .collect()
                    };
                    for x in c.iter_mut() {
                        x[0].p = xf::sub(x[0].p, back);
                    }
                    c
                } else {
                    // (C4) Span in model frames: a resampled segment is `time_scale` times longer in the model.
                    let span = ((seg.frames30 - 1.0) * time_scale(seg)).max(1.0) as f32;
                    (0..POSES_PER_TOKEN).map(|j| interp(&ka.soma, &kb.soma, -((POSES_PER_TOKEN - 1 - j) as f32) / span)).collect()
                }
            }
        };
        let nt = if velocity == "stop" { 1 } else { target_poses };
        let target: Vec<Vec<Tf>> = if nt == 1 {
            vec![kb.soma.clone()]
        } else if used == "clip" && kb.src.is_some() {
            let (si, t) = kb.src.unwrap();
            let mut c = src_poses(si, t, nt, 1.0);
            c[0] = kb.soma.clone();
            c
        } else if let Some((next, frames30)) = next_after(i) {
            // (C4) The target poses move at the speed of the next key interval, in model frames of THIS segment.
            // The next key is the next key of the full list (warp: not only the anchors); on a loop the end key
            // continues into the next cycle (C3: static target poses there).
            let span = ((frames30 - 1.0) * time_scale(seg)).max(1.0) as f32;
            (0..nt).map(|j| interp(&kb.soma, &next, j as f32 / span)).collect()
        } else {
            vec![kb.soma.clone(); nt]
        };
        let cfg = Config { allowed_token_counts: vec![seg.tokens], correct_generated_diff: a.bool("endpoint_correction"), heading_alignment: [1.0, 0.0] };
        let tr = Instant::now();
        let g = soma::generate(&m, sk, &context, &target, &cfg, m2r).map_err(|e| err(format!("op '{op}': segment {i}: {e}")))?;
        let dt = tr.elapsed().as_secs_f64();
        run_s += dt;
        seg_info[i] = json!({
            "frames": [ka.frame, kb.frame], "tokens": seg.tokens, "model_frames": g.motion.frames,
            "time_stretch": r6(seg.stretch), "velocity": used, "target_poses": target.len(), "run_s": r6(dt),
        });
        raw[i] = Some(g.motion);
    }
    // Output frames at fps, back on the game rig.
    let mapped = rig.mapped_game_bones();
    let exact = a.bool("exact_keys");
    let mut poses: Vec<PoseValues> = Vec::new();
    let mut contacts: Vec<[f32; 4]> = Vec::new();
    // (output index, key index) of each key frame; segment output ranges.
    let mut key_at: Vec<(usize, usize)> = vec![(0, 0)];
    let mut seg_range: Vec<(usize, usize)> = vec![];
    for i in 0..n - 1 {
        let mo = raw[i].as_ref().unwrap();
        let (fa, fb) = (keys[i].frame, keys[i + 1].frame);
        let start = if i == 0 { fa } else { fa + 1 };
        let first = poses.len().saturating_sub(if i == 0 { 0 } else { 1 });
        for f in start..=fb {
            let u = (f - fa) as f32 / (fb - fa) as f32;
            let x = u * (mo.frames - 1) as f32;
            let k0 = (x.floor() as usize).min(mo.frames - 1);
            let k1 = (k0 + 1).min(mo.frames - 1);
            let w = x - k0 as f32;
            let locals = interp(&mo.poses[k0], &mo.poses[k1], w);
            let c0 = mo.contacts[k0];
            let c1 = mo.contacts[k1];
            contacts.push([0, 1, 2, 3].map(|c| c0[c] + (c1[c] - c0[c]) * w));
            let base = blend_pose(&keys[i].pose, &keys[i + 1].pose, u);
            poses.push(rig.to_game(&locals, Some(&base)).map_err(err)?);
        }
        key_at.push((poses.len() - 1, i + 1));
        seg_range.push((first, poses.len() - 1));
    }
    let seg_frames: Vec<(i64, i64)> = (0..n - 1).map(|i| (keys[i].frame, keys[i + 1].frame)).collect();
    let mut warp_report = Value::Null;
    if anchors.len() < all_keys.len() {
        let f0 = all_keys[0].frame;
        let kf: Vec<usize> = all_keys.iter().map(|k| (k.frame - f0) as usize).collect();
        let targets: Vec<&PoseValues> = all_keys.iter().map(|k| &k.pose).collect();
        let max_deg = key_warp(&mut poses, &kf, &targets, &anchors, loop_);
        key_at = kf.iter().enumerate().map(|(k, &f)| (f, k)).collect();
        keys = all_keys;
        warp_report = json!({"anchor_frames": anchors.iter().map(|&i| keys[i].frame).collect::<Vec<_>>(),
            "warped_keys": keys.len() - anchors.len(), "max_warp_deg": r6(max_deg as f64)});
    }
    // Foot lock (model contacts, two-bone leg IK); the key frames stay as the model made them.
    let foot_lock = a.bool("foot_lock");
    let contact_stage = a.bool("contact_stage");
    let contact_report = if contact_stage {
        let kf: Vec<usize> = key_at.iter().map(|k| k.0).collect();
        let release = a.int("plant_release_frames").max(0) as usize;
        let r = footlock::contact_feet(&rig, &mut poses, &kf, fps as f32, release).map_err(|e| err(format!("op '{op}': {e}")))?;
        json!(["left", "right"].iter().zip(r.iter()).map(|(s, l)| (s.to_string(), json!({
            "ground_runs": l.ground_runs, "plants": l.plants, "steps": l.steps, "step_windows": l.step_windows,
            "overlaps": l.overlaps, "changed_frames": l.changed_frames, "reach_misses": l.reach_misses,
            "max_shift_m": r6(l.max_shift_m as f64), "turn_steps_deg": l.turn_steps_deg,
            "ground": l.ground, "plant_frames": l.plant_frames}))).collect::<serde_json::Map<String, Value>>())
    } else {
        Value::Null
    };
    let lock_report = if foot_lock && !contact_stage {
        let kf: Vec<usize> = key_at.iter().map(|k| k.0).collect();
        let r = footlock::lock_feet(&rig, &mut poses, &contacts, &kf).map_err(|e| err(format!("op '{op}': {e}")))?;
        json!(["left", "right"].iter().zip(r.iter()).map(|(s, l)| (s.to_string(), json!({"locked_runs": l.runs, "steps": l.steps, "locked_frames": l.locked_frames, "max_shift_m": r6(l.max_shift_m as f64)}))).collect::<serde_json::Map<String, Value>>())
    } else {
        Value::Null
    };
    // (C5) Contact-phase timing from the reference cadence: each foot gets at least plant_pairs ground-band pairs
    // (the feet are re-timed between keys; in travel space, before the travel comes off).
    let pp = a.vec("plant_pairs");
    if a.has("plant_pairs") && pp.len() != 2 {
        return Err(err(format!("op '{op}': plant_pairs must be [left, right] (ground-band frame pairs per foot)")));
    }
    let retime_report = if pp.len() == 2 && (pp[0] > 0.0 || pp[1] > 0.0) {
        let kf: Vec<usize> = key_at.iter().map(|k| k.0).collect();
        let targets = [pp[0].max(0.0).round() as usize, pp[1].max(0.0).round() as usize];
        let max_rate = if a.has("retime_max_rate") { a.num("retime_max_rate") as f32 } else { 2.0 };
        if max_rate < 1.0 {
            return Err(err(format!("op '{op}': retime_max_rate must be 1 or more")));
        }
        let r = footlock::retime_feet(&rig, &mut poses, &kf, targets, max_rate, fps as f32).map_err(|e| err(format!("op '{op}': {e}")))?;
        json!(["left", "right"].iter().zip(r.iter()).map(|(s, l)| (s.to_string(), json!({
            "target_pairs": l.target_pairs, "pairs_before": l.pairs_before, "pairs_planned": l.pairs_planned,
            "moves": l.moves, "changed_frames": l.changed_frames,
            "raised_frames": l.raised_frames, "pairs_after_trim": l.pairs_after_trim}))).collect::<serde_json::Map<String, Value>>())
    } else {
        Value::Null
    };
    if travel.is_some() {
        for (j, p) in poses.iter_mut().enumerate() {
            let mut s = rig.to_soma(p).map_err(err)?;
            s[0].p = xf::sub(s[0].p, travel_at(keys[0].frame + j as i64));
            *p = rig.to_game(&s, Some(p)).map_err(err)?;
        }
        keys = keys_in_place;
    }
    let mut key_err = (0f32, 0f32);
    for &(f, k) in &key_at {
        let e = pose_error(&rig.game_world_mats(&keys[k].pose), &rig.game_world_mats(&poses[f]), &mapped);
        key_err = (key_err.0.max(e.0), key_err.1.max(e.1));
        if exact {
            poses[f] = keys[k].pose.clone();
        }
    }
    // Spike guard: joint_step and joint_noise of each segment (the frames are not changed).
    let step_limit = 30.0 * 30.0 / fps as f32;
    for (i, &(s, e)) in seg_range.iter().enumerate() {
        let st = joint_stats(&rig, &poses[s..=e]);
        let (step, sb, sf) = st.max_step();
        let (noise, nb) = st.max_noise();
        seg_info[i]["joint_step_deg"] = json!(r6(step as f64));
        seg_info[i]["joint_noise"] = json!(r6(noise as f64));
        let (fa, fb) = seg_frames[i];
        if step > step_limit {
            let f = keys[0].frame + (s + sf) as i64;
            ctx.warn(format!(
                "segment {i} (frames {fa} to {fb}): joint_step {step:.1} deg on {sb} at frames {} to {f} (limit {step_limit:.1} at {fps} fps). The model output is kept: add a key near frame {f}, or change target_poses or velocity",
                f - 1
            ));
        }
        if noise > 0.08 {
            ctx.warn(format!("segment {i} (frames {fa} to {fb}): joint_noise {noise:.3} on {nb} (limit 0.08). The model output is kept: add a key, or change target_poses or velocity"));
        }
    }
    let name = a.opt_str("name").unwrap_or_else(|| "motion".into());
    let idx = gltf_anim::write_pose_clip(&mut ctx.scene, &rig.game, &poses, fps as f32, &name)?;
    let mut out = json!({
        "animation": idx, "name": name, "frames": [keys[0].frame, keys[keys.len() - 1].frame], "fps": fps, "output_frames": poses.len(),
        "segments": seg_info, "precision": a.str("precision"), "device": "cpu",
        "key_error_before_restore_m": key_err.0, "key_error_before_restore_deg": key_err.1, "exact_keys": exact,
        "foot_lock": lock_report,
        "contact_stage": contact_report,
        "travel_mps": travel,
        "plant_timing": retime_report,
        "short_segments": short,
        "key_warp": warp_report,
        "foot_contacts": contact_ranges(&contacts, keys[0].frame),
        "model_load_s": r6(load_s), "model_cached": cached, "model_run_s": r6(run_s), "time_s": r6(t0.elapsed().as_secs_f64()),
    });
    if let Some(p) = a.opt_str("out") {
        let path = ctx.path(&p);
        ctx.scene.save(&path)?;
        out["out"] = json!(path.display().to_string());
    }
    Ok(out)
}

/// Joint rotation statistics of a clip (lib/checks.mjs 1): per bone the largest local rotation step between
/// two frames and the reversal rate.
struct JointStats {
    names: Vec<String>,
    /// (max step deg, frame index of the step end) per bone.
    step: Vec<(f32, usize)>,
    noise: Vec<f32>,
}

impl JointStats {
    fn max_step(&self) -> (f32, String, usize) {
        let (b, s) = self.step.iter().enumerate().fold((0, (0f32, 0usize)), |acc, (b, s)| if s.0 > acc.1.0 { (b, *s) } else { acc });
        (s.0, self.names.get(b).cloned().unwrap_or_default(), s.1)
    }
    fn max_noise(&self) -> (f32, String) {
        let (b, v) = self.noise.iter().enumerate().fold((0, 0f32), |acc, (b, v)| if *v > acc.1 { (b, *v) } else { acc });
        (v, if v > 0.0 { self.names[b].clone() } else { String::new() })
    }
    /// The `k` bones with the largest step: [bone, deg, frame].
    fn top_steps(&self, k: usize, first_frame: i64) -> Value {
        let mut v: Vec<(usize, (f32, usize))> = self.step.iter().cloned().enumerate().collect();
        v.sort_by(|a, b| b.1.0.partial_cmp(&a.1.0).unwrap());
        json!(v.iter().take(k).map(|(b, (d, f))| json!([self.names[*b], r6(*d as f64), first_frame + *f as i64])).collect::<Vec<_>>())
    }
}

fn joint_stats(rig: &SomaRig, poses: &[PoseValues]) -> JointStats {
    let nb = rig.game.bones.len();
    let wt: Vec<Vec<Tf>> = poses.iter().map(|p| rig.game_world_mats(p).iter().map(m4_to_tf).collect()).collect();
    let parents: Vec<Option<usize>> = rig.game.bones.iter().map(|b| b.parent).collect();
    let local = |f: usize, b: usize| -> Q {
        match parents[b] {
            Some(p) => wt[f][p].q.inverse().mul(wt[f][b].q).normalize(),
            None => wt[f][b].q,
        }
    };
    let ff = poses.len();
    let mut step = vec![(0f32, 0usize); nb];
    let mut noise = vec![0f32; nb];
    for b in 0..nb {
        let mut events = 0;
        for f in 1..ff {
            let s = qang(local(f - 1, b), local(f, b));
            if s > step[b].0 {
                step[b] = (s, f);
            }
            if f + 1 < ff {
                let (qa, qc, qd) = (local(f - 1, b), local(f, b), local(f + 1, b));
                let (s1, s2, across) = (qang(qa, qc), qang(qc, qd), qang(qa, qd));
                if s1 > 3.0 && s2 > 3.0 && across < 0.5 * (s1 + s2) {
                    events += 1;
                }
            }
        }
        noise[b] = events as f32 / (ff.saturating_sub(2)).max(1) as f32;
    }
    JointStats { names: rig.game.bones.iter().map(|b| b.name.clone()).collect(), step, noise }
}

// ---- motion_check ----

fn qang(a: Q, b: Q) -> f32 {
    let r = b.inverse().mul(a);
    let v = (r.x * r.x + r.y * r.y + r.z * r.z).sqrt();
    2.0 * v.atan2(r.w.abs()).to_degrees()
}

fn check_clip(rig: &SomaRig, poses: &[PoseValues], fps: f32, loop_: bool, keys: Option<&[(i64, PoseValues)]>, first_frame: i64, travel: [f32; 2]) -> Value {
    let nb = rig.game.bones.len();
    let world: Vec<Vec<M4>> = poses.iter().map(|p| rig.game_world_mats(p)).collect();
    let wt: Vec<Vec<Tf>> = world.iter().map(|w| w.iter().map(m4_to_tf).collect()).collect();
    let parents: Vec<Option<usize>> = rig.game.bones.iter().map(|b| b.parent).collect();
    let local = |f: usize, b: usize| -> Q {
        match parents[b] {
            Some(p) => wt[f][p].q.inverse().mul(wt[f][b].q).normalize(),
            None => wt[f][b].q,
        }
    };
    let rest_w: Vec<Tf> = rig.game_world_mats(&PoseValues::rest(&rig.game)).iter().map(m4_to_tf).collect();
    let rest_local = |b: usize| -> Q {
        match parents[b] {
            Some(p) => rest_w[p].q.inverse().mul(rest_w[b].q).normalize(),
            None => rest_w[b].q,
        }
    };
    let ff = poses.len();
    let zs: Vec<f32> = rest_w.iter().map(|t| t.p[2]).collect();
    let floor = zs.iter().cloned().fold(f32::INFINITY, f32::min);
    let height = (zs.iter().cloned().fold(f32::NEG_INFINITY, f32::max) - floor).max(1e-3);
    let mut checks = vec![];
    // joint noise and step (lib/checks.mjs 1).
    let st = joint_stats(rig, poses);
    let (worst_rate, worst_bone) = st.max_noise();
    let (max_step, step_bone, step_frame) = st.max_step();
    let step_limit = 30.0 * 30.0 / fps;
    checks.push(json!({"id": "joint_noise", "ok": worst_rate <= 0.08, "value": r6(worst_rate as f64), "limit": 0.08, "detail": format!("worst bone {worst_bone}")}));
    checks.push(json!({"id": "joint_step", "ok": max_step <= step_limit, "value": r6(max_step as f64), "limit": r6(step_limit as f64),
        "detail": format!("largest step on {step_bone}, clip frames {} to {step_frame}, at {fps} fps (30 deg at 30 fps)", step_frame.saturating_sub(1)),
        "worst_bones": st.top_steps(5, first_frame)}));
    // contacts: the mapped feet and their lowest descendant (lib/checks.mjs contactBones).
    let mut contacts = vec![];
    for side in ["LeftFoot", "RightFoot"] {
        if let Some(fb) = rig.map.iter().find(|(s, _)| s == side).and_then(|(_, g)| rig.game.bone(g)) {
            contacts.push(fb);
            let mut low = fb;
            for i in 0..nb {
                let mut p = parents[i];
                while let Some(x) = p {
                    if x == fb && zs[i] < zs[low] {
                        low = i;
                    }
                    p = parents[x];
                }
            }
            if low != fb {
                contacts.push(low);
            }
        }
    }
    let planted_limit = 0.03 * height;
    let (mut skate, mut planted, mut min_z) = (0f32, 0usize, f32::INFINITY);
    for &b in &contacts {
        let bottom = (0..ff).map(|f| wt[f][b].p[2]).fold(f32::INFINITY, f32::min);
        min_z = min_z.min(bottom);
        for f in 1..ff {
            let (p0, p1) = (wt[f - 1][b].p, wt[f][b].p);
            if p0[2] > bottom + planted_limit || p1[2] > bottom + planted_limit {
                continue;
            }
            // In-place clips: the root travel (lib/checks.mjs root_motion.offsets_xz) is added.
            let (dx, dy) = (p1[0] - p0[0] + travel[0] / fps, p1[1] - p0[1] + travel[1] / fps);
            skate += (dx * dx + dy * dy).sqrt() * fps;
            planted += 1;
        }
    }
    let skate_speed = if planted > 0 { skate / planted as f32 } else { 0.0 };
    checks.push(json!({"id": "foot_skate", "ok": skate_speed <= 0.12 * height, "value": r6(skate_speed as f64), "limit": r6((0.12 * height) as f64), "detail": "mean planted contact speed, m/s"}));
    let pen = floor - min_z;
    checks.push(json!({"id": "floor_penetration", "ok": pen <= 0.04 * height, "value": r6(pen as f64), "limit": r6((0.04 * height) as f64), "detail": format!("lowest contact {min_z:.3} m, rest floor {floor:.3} m")}));
    let float_frames = (0..ff).filter(|&f| contacts.iter().map(|&b| wt[f][b].p[2]).fold(f32::INFINITY, f32::min) - floor > 0.08 * height).count();
    checks.push(json!({"id": "floor_float", "severity": "warn", "ok": float_frames as f32 / ff as f32 <= 0.5, "value": r6(float_frames as f64 / ff as f64), "limit": 0.5}));
    // fingers (lib/checks.mjs 5).
    let finger_words = ["thumb", "index", "middle", "ring", "pinky", "finger"];
    let (mut finger, mut finger_bone) = (0f32, String::new());
    for (b, bone) in rig.game.bones.iter().enumerate().take(nb) {
        let lower = bone.name.to_lowercase();
        if !finger_words.iter().any(|w| lower.contains(w)) {
            continue;
        }
        for f in 0..ff {
            let x = qang(local(f, b), rest_local(b));
            if x > finger {
                finger = x;
                finger_bone = bone.name.clone();
            }
        }
    }
    if !finger_bone.is_empty() {
        checks.push(json!({"id": "fingers", "ok": finger <= 110.0, "value": r6(finger as f64), "limit": 110, "detail": finger_bone}));
    }
    if loop_ {
        let seam = (0..nb).map(|b| qang(local(0, b), local(ff - 1, b))).fold(0f32, f32::max);
        checks.push(json!({"id": "loop_seam", "ok": seam <= 8.0, "value": r6(seam as f64), "limit": 8}));
    }
    let moves = (0..nb).flat_map(|b| (1..ff).map(move |f| (b, f))).map(|(b, f)| qang(local(0, b), local(f, b))).fold(0f32, f32::max);
    checks.push(json!({"id": "moves", "ok": moves >= 3.0, "value": r6(moves as f64), "limit": 3}));
    // knees bent backwards (new): signed knee bend about the hip line, against the rest sign.
    let gb = |s: &str| rig.map.iter().find(|(a, _)| a == s).and_then(|(_, g)| rig.game.bone(g));
    if let (Some(lt), Some(rt)) = (gb("LeftLeg"), gb("RightLeg")) {
        let mut bad = 0;
        let mut worst = 0f32;
        for side in [("LeftLeg", "LeftShin", "LeftFoot"), ("RightLeg", "RightShin", "RightFoot")] {
            let (Some(a), Some(b), Some(c)) = (gb(side.0), gb(side.1), gb(side.2)) else { continue };
            for w in wt.iter().take(ff) {
                let right = crate::xf::sub(w[rt].p, w[lt].p);
                let t = crate::xf::sub(w[b].p, w[a].p);
                let s = crate::xf::sub(w[c].p, w[b].p);
                let x = crate::xf::cross(t, s);
                let sin = (x[0] * right[0] + x[1] * right[1] + x[2] * right[2]) / (crate::xf::length(t) * crate::xf::length(s) * crate::xf::length(right)).max(1e-9);
                let cos = (t[0] * s[0] + t[1] * s[1] + t[2] * s[2]) / (crate::xf::length(t) * crate::xf::length(s)).max(1e-9);
                let ang = sin.atan2(cos).to_degrees();
                // Normal flexion is negative (shin turns back about the right axis); positive = backwards.
                if ang > 5.0 {
                    bad += 1;
                }
                worst = worst.max(ang);
            }
        }
        checks.push(json!({"id": "knees_backwards", "ok": bad == 0, "value": bad, "limit": 0, "detail": format!("frames with a knee bent backwards more than 5 deg; largest {worst:.1} deg")}));
    }
    if let Some(ks) = keys {
        let mapped = rig.mapped_game_bones();
        let mut e = (0f32, 0f32);
        for (frame, kp) in ks {
            let f = (frame - first_frame) as usize;
            if f < ff {
                let x = pose_error(&rig.game_world_mats(kp), &world[f], &mapped);
                e = (e.0.max(x.0), e.1.max(x.1));
            }
        }
        checks.push(json!({"id": "key_error", "ok": e.0 <= 0.02, "value": r6(e.0 as f64), "limit": 0.02, "detail": format!("max mapped joint error at the keys, m ({:.2} deg)", e.1)}));
    }
    let failed: Vec<Value> = checks.iter().filter(|c| c["ok"] == json!(false) && c.get("severity").is_none()).map(|c| c["id"].clone()).collect();
    json!({"ok": failed.is_empty(), "failed": failed, "frames": ff, "fps": fps, "height_m": r6(height as f64), "checks": checks})
}

fn clip_poses(ctx: &Ctx, rig: &SomaRig, a: &Args) -> Result<(usize, Vec<PoseValues>, f32)> {
    let anim = anim_index(&ctx.scene, a.raw("clip"), &a.op)?;
    let cs = ClipSampler::new(&ctx.scene, &rig.game, anim)?;
    let fps = a.num("fps") as f32;
    let n = (cs.duration_s() * fps).round() as usize;
    Ok((anim, (0..=n).map(|k| cs.pose(&rig.game, k as f32 / fps)).collect(), fps))
}

fn motion_check(ctx: &mut Ctx, a: &Args) -> Result<Value> {
    let rig = make_rig(ctx, a)?;
    let (_, poses, fps) = clip_poses(ctx, &rig, a)?;
    let keys = if a.has("keys") {
        let mut s = vec![];
        let k = resolve_keys(ctx, &rig, a, &mut s)?;
        Some(k.into_iter().map(|k| (k.frame, k.pose)).collect::<Vec<_>>())
    } else {
        None
    };
    let first = keys.as_ref().map(|k| k[0].0).unwrap_or(0);
    let t = a.vec("travel_mps");
    if a.has("travel_mps") && t.len() != 2 {
        return Err(err(format!("op '{}': travel_mps must be [x, y] (m/s, world)", a.op)));
    }
    let travel = if t.len() == 2 { [t[0] as f32, t[1] as f32] } else { [0.0; 2] };
    let mut out = check_clip(&rig, &poses, fps, a.bool("loop"), keys.as_deref(), first, travel);
    out["travel_mps"] = json!(travel);
    Ok(out)
}

// ---- motion_export ----

/// Mixamo name of a SOMA joint.
const MIXAMO_NAMES: [(&str, &str); 22] = [
    ("Hips", "Hips"), ("Spine1", "Spine"), ("Spine2", "Spine1"), ("Chest", "Spine2"), ("Neck1", "Neck"), ("Head", "Head"),
    ("LeftShoulder", "LeftShoulder"), ("LeftArm", "LeftArm"), ("LeftForeArm", "LeftForeArm"), ("LeftHand", "LeftHand"),
    ("RightShoulder", "RightShoulder"), ("RightArm", "RightArm"), ("RightForeArm", "RightForeArm"), ("RightHand", "RightHand"),
    ("LeftLeg", "LeftUpLeg"), ("LeftShin", "LeftLeg"), ("LeftFoot", "LeftFoot"), ("LeftToeBase", "LeftToeBase"),
    ("RightLeg", "RightUpLeg"), ("RightShin", "RightLeg"), ("RightFoot", "RightFoot"), ("RightToeBase", "RightToeBase"),
];

/// Z-up (Blender) to glTF Y-up: (x, y, z) -> (x, z, -y).
fn to_yup(v: [f32; 3]) -> [f32; 3] {
    [v[0], v[2], -v[1]]
}
fn q_to_yup(q: Q) -> Q {
    Q::new(q.x, q.z, -q.y, q.w)
}

/// ZYX Euler (degrees) of a rotation for BVH channels `Zrotation Yrotation Xrotation` (q = Rz Ry Rx).
fn bvh_zyx(q: Q) -> [f32; 3] {
    let c0 = q.rotate([1.0, 0.0, 0.0]);
    let c1 = q.rotate([0.0, 1.0, 0.0]);
    let c2 = q.rotate([0.0, 0.0, 1.0]);
    // m[row][col]
    let m = [[c0[0], c1[0], c2[0]], [c0[1], c1[1], c2[1]], [c0[2], c1[2], c2[2]]];
    let y = (-m[2][0]).clamp(-1.0, 1.0).asin();
    let (z, x) = if m[2][0].abs() < 0.999_999 { (m[1][0].atan2(m[0][0]), m[2][1].atan2(m[2][2])) } else { ((-m[0][1]).atan2(m[1][1]), 0.0) };
    [z.to_degrees(), y.to_degrees(), x.to_degrees()]
}

fn write_bvh(rig: &SomaRig, poses: &[PoseValues], fps: f32) -> std::result::Result<(String, usize), String> {
    // Mapped game bones in SOMA order, with Mixamo names; parent = nearest mapped game ancestor.
    let mut joints: Vec<(String, usize)> = vec![];
    for (s, mx) in MIXAMO_NAMES {
        if let Some((_, g)) = rig.map.iter().find(|(a, _)| a == s) {
            joints.push((mx.to_string(), rig.game.bone(g).unwrap()));
        }
    }
    let idx_of = |b: usize| joints.iter().position(|(_, x)| *x == b);
    let parent: Vec<Option<usize>> = joints
        .iter()
        .map(|(_, b)| {
            let mut p = rig.game.bones[*b].parent;
            while let Some(x) = p {
                if let Some(i) = idx_of(x) {
                    return Some(i);
                }
                p = rig.game.bones[x].parent;
            }
            None
        })
        .collect();
    if parent.iter().filter(|p| p.is_none()).count() != 1 || parent[0].is_some() {
        return Err("bvh_mixamo: the mapped bones must form one tree with Hips at the root".into());
    }
    let rest: Vec<Tf> = rig.game_world_mats(&PoseValues::rest(&rig.game)).iter().map(m4_to_tf).collect();
    let mut text = String::from("HIERARCHY\n");
    fn emit(text: &mut String, j: usize, depth: usize, joints: &[(String, usize)], parent: &[Option<usize>], rest: &[Tf]) {
        let ind = "  ".repeat(depth);
        let (name, b) = &joints[j];
        let off = match parent[j] {
            None => [0.0; 3],
            Some(p) => to_yup(crate::xf::sub(rest[*b].p, rest[joints[p].1].p)),
        };
        if parent[j].is_none() {
            text.push_str(&format!("ROOT {name}\n{{\n  OFFSET {:.6} {:.6} {:.6}\n  CHANNELS 6 Xposition Yposition Zposition Zrotation Yrotation Xrotation\n", off[0], off[1], off[2]));
        } else {
            text.push_str(&format!("{ind}JOINT {name}\n{ind}{{\n{ind}  OFFSET {:.6} {:.6} {:.6}\n{ind}  CHANNELS 3 Zrotation Yrotation Xrotation\n", off[0], off[1], off[2]));
        }
        let kids: Vec<usize> = (0..joints.len()).filter(|&c| parent[c] == Some(j)).collect();
        if kids.is_empty() {
            text.push_str(&format!("{ind}  End Site\n{ind}  {{\n{ind}    OFFSET 0.000000 0.050000 0.000000\n{ind}  }}\n"));
        }
        for c in kids {
            emit(text, c, depth + 1, joints, parent, rest);
        }
        text.push_str(&format!("{ind}}}\n"));
    }
    emit(&mut text, 0, 0, &joints, &parent, &rest);
    text.push_str(&format!("MOTION\nFrames: {}\nFrame Time: {:.8}\n", poses.len(), 1.0 / fps));
    for p in poses {
        let w: Vec<Tf> = rig.game_world_mats(p).iter().map(m4_to_tf).collect();
        // World change from rest (Y-up); BVH local = parent change^-1 * own change (identity rest orientations).
        let delta: Vec<Q> = joints.iter().map(|(_, b)| q_to_yup(w[*b].q.mul(rest[*b].q.inverse()).normalize())).collect();
        let mut row = vec![];
        for (j, (_, b)) in joints.iter().enumerate() {
            let lq = match parent[j] {
                None => delta[j],
                Some(pj) => delta[pj].inverse().mul(delta[j]).normalize(),
            };
            if parent[j].is_none() {
                let pos = to_yup(w[*b].p);
                row.extend_from_slice(&pos);
            }
            row.extend_from_slice(&bvh_zyx(lq));
        }
        text.push_str(&row.iter().map(|v| format!("{v:.6}")).collect::<Vec<_>>().join(" "));
        text.push('\n');
    }
    Ok((text, joints.len()))
}

fn motion_export(ctx: &mut Ctx, a: &Args) -> Result<Value> {
    let path = ctx.path(&a.str("out"));
    match a.str("format").as_str() {
        "glb" => {
            let anim = anim_index(&ctx.scene, a.raw("clip"), &a.op)?;
            let mut s = ctx.scene.clone();
            let keep = s.animations()[anim].clone();
            s.doc_mut()["animations"] = json!([keep]);
            s.save(&path)?;
            Ok(json!({"out": path.display().to_string(), "format": "glb", "animation": anim}))
        }
        _ => {
            let rig = make_rig(ctx, a)?;
            let (anim, poses, fps) = clip_poses(ctx, &rig, a)?;
            let (text, joints) = write_bvh(&rig, &poses, fps).map_err(|e| err(format!("op '{}': {e}", a.op)))?;
            std::fs::write(&path, text).map_err(|e| err(format!("op '{}': cannot write {}: {e}", a.op, path.display())))?;
            Ok(json!({"out": path.display().to_string(), "format": "bvh_mixamo", "animation": anim, "joints": joints, "frames": poses.len(), "fps": fps, "units": "metres, Y-up, rotations = change from rest (identity rest orientations)"}))
        }
    }
}

// ---- registration ----

fn rig_params() -> Vec<hcsmith_core::ops::Param> {
    vec![
        opt("target", PType::Str, Value::Null, "armature or skinned mesh; default: first armature"),
        opt("bone_map", PType::Any, Value::Null, "{SOMA joint: game bone}; default: auto (Bip01, Mixamo)"),
        opt("rest_match", PType::Bool, json!(true), "match SOMA limb directions to the game rest"),
    ]
}

pub fn register(reg: &mut Registry) {
    let mut p = rig_params();
    reg.add(OpSpec { name: "motion_rig", group: "motion", doc: "Bind the scene armature to SOMA; report map, scale, round-trip error.", params: p.clone(), run: Arc::new(motion_rig) });
    p.extend([
        req("keys", PType::Any, "key list or keys file (see guide)"),
        opt("fps", PType::Num, json!(30), "frame rate of key frames and output"),
        opt("allow_resample", PType::Bool, json!(false), "compress segments under 18 frames"),
        opt("out", PType::Str, Value::Null, "write the keys file"),
    ]);
    reg.add(OpSpec { name: "motion_keys", group: "motion", doc: "Check keys and plan the segments (no model).", params: p.clone(), run: Arc::new(motion_keys) });
    let mut q = p.clone();
    q.retain(|x| x.name != "out");
    q.extend([
        choice("velocity", Some("spline"), &["spline", "clip", "stop"], "context and target motion"),
        opt("target_poses", PType::Int, json!(1), "1..4"),
        opt("exact_keys", PType::Bool, json!(true), "put the key poses back at key frames"),
        opt("endpoint_correction", PType::Bool, json!(true), "official end-pose correction"),
        opt("foot_lock", PType::Bool, json!(true), "hold planted feet (model contacts, leg IK)"),
        opt("contact_stage", PType::Bool, json!(false), "plants from foot height and speed, short lifted steps, turns split (replaces foot_lock)"),
        opt("plant_release_frames", PType::Int, json!(0), "contact stage: frames over which a plant hands the foot back to the model at a lift-off and takes it at a touch-down (0 = hold to the end)"),
        choice("short_segments", Some("resample"), &["resample", "warp"], "keys closer than the model minimum (18 frames at 30 Hz): resample = compress the model segment in time (needs allow_resample); warp = model between anchor keys, the other keys by a smooth displacement warp"),
        opt("travel_mps", PType::Vec2, Value::Null, "root travel of an in-place clip (m/s, world): model and contact stage run in travel space"),
        opt("plant_pairs", PType::Vec2, Value::Null, "contact-phase timing: ground-band frame pairs [left, right] per foot (foot + lowest toe bone, the foot_skate rule) from the reference cadence; a foot with fewer pairs is re-timed between keys (touch-down earlier, lift-off later)"),
        opt("retime_max_rate", PType::Num, json!(2.0), "plant_pairs: the fastest re-timed part, x clip speed (1 or more)"),
        opt("loop", PType::Bool, json!(false), "last key = first key; seamless"),
        choice("precision", Some("fp32"), &["fp32", "fp16"], ""),
        opt("threads", PType::Int, json!(4), "CPU threads"),
        opt("ort_lib", PType::Str, Value::Null, "libonnxruntime.so path"),
        opt("name", PType::Str, json!("motion"), "animation name"),
        opt("out", PType::Str, Value::Null, "save the scene (.glb)"),
    ]);
    reg.add(OpSpec { name: "motion_inbetween", group: "motion", doc: "MotionBricks in-betweening between keys; writes an animation.", params: q, run: Arc::new(motion_inbetween) });
    let mut c = rig_params();
    c.extend([
        req("clip", PType::Any, "animation name or index"),
        opt("keys", PType::Any, Value::Null, "keys for the key error"),
        opt("fps", PType::Num, json!(30), "sample rate"),
        opt("loop", PType::Bool, json!(false), "check the loop seam"),
        opt("travel_mps", PType::Vec2, Value::Null, "root travel of an in-place clip"),
    ]);
    reg.add(OpSpec { name: "motion_check", group: "motion", doc: "Clip checks (foot_skate, floor_penetration, joint_step, joint_noise); no engine.", params: c, run: Arc::new(motion_check) });
    let mut e = rig_params();
    e.extend([
        req("clip", PType::Any, "animation name or index"),
        choice("format", Some("glb"), &["glb", "bvh_mixamo"], ""),
        req("out", PType::Str, "file path"),
        opt("fps", PType::Num, json!(30), "bvh_mixamo sample rate"),
    ]);
    reg.add(OpSpec { name: "motion_export", group: "motion", doc: "Write one clip as .glb or Mixamo BVH.", params: e, run: Arc::new(motion_export) });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn keys(frames: &[i64]) -> Vec<Key> {
        frames.iter().map(|&frame| Key { frame, pose: PoseValues::default(), soma: vec![], src: None }).collect()
    }

    #[test]
    fn segment_plan_takes_the_nearest_token_count() {
        // 30 fps: 0 -> 36 = 37 frames at 30 Hz; 4t-6 = 38 at t = 11 (34 at t = 10).
        let p = plan(&keys(&[0, 36]), 30.0, false, "t").unwrap();
        assert_eq!(p[0].tokens, 11);
        assert!((p[0].stretch - 37.0 / 36.0).abs() < 1e-9);
        // 60 fps: 0 -> 60 = 1 s = 31 frames; t = 9 gives 30, t = 10 gives 34.
        let p = plan(&keys(&[0, 60]), 60.0, false, "t").unwrap();
        assert_eq!(p[0].tokens, 9);
        // The limits: 17 and 57 frames apart = 18 and 58 model frames.
        let p = plan(&keys(&[0, 17, 74]), 30.0, false, "t").unwrap();
        assert_eq!((p[0].tokens, p[1].tokens), (6, 16));
    }

    #[test]
    fn segment_plan_refuses_and_never_chains() {
        let e = plan(&keys(&[0, 20, 80]), 30.0, false, "t").err().unwrap().to_string();
        assert!(e.contains("segment 1") && e.contains("limit is 58") && e.contains("Add a key"), "{e}");
        let e = plan(&keys(&[0, 10]), 30.0, false, "t").err().unwrap().to_string();
        assert!(e.contains("minimum is 18") && e.contains("allow_resample"), "{e}");
        let p = plan(&keys(&[0, 10]), 30.0, true, "t").unwrap();
        assert_eq!(p[0].tokens, 6);
        assert!(p[0].stretch > 1.5);
        // allow_resample does not permit a segment over 58 frames.
        assert!(plan(&keys(&[0, 100]), 30.0, true, "t").is_err());
    }

    #[test]
    fn anchor_keys_keep_model_segments_at_the_minimum() {
        assert_eq!(anchor_keys(&[0, 6, 12, 18, 24], 30.0), vec![0, 4]);
        assert_eq!(anchor_keys(&[0, 12, 24], 30.0), vec![0, 2]);
        assert_eq!(anchor_keys(&[0, 36], 30.0), vec![0, 1]);
        assert_eq!(anchor_keys(&[0, 10], 30.0), vec![0, 1]);
        assert_eq!(anchor_keys(&[0, 6, 30, 36], 30.0), vec![0, 3]);
        assert_eq!(anchor_keys(&[0, 20, 40, 60, 80], 30.0), vec![0, 1, 2, 3, 4]);
        // 0..100 is too long for one segment: the anchors stay at 0, 50, 100.
        assert_eq!(anchor_keys(&[0, 10, 50, 60, 100], 30.0), vec![0, 2, 4]);
    }

    #[test]
    fn knot_spline_passes_the_knots_and_is_zero_at_zero_knots() {
        let t = [0.0, 6.0, 12.0, 18.0, 24.0];
        let v = [[0.0; 3], [0.3, -0.1, 0.0], [0.0, 0.2, 0.1], [-0.2, 0.0, 0.0], [0.0; 3]];
        for period in [0.0, 24.0] {
            for (k, &x) in t.iter().enumerate() {
                let y = knot_spline(&t, &v, period, x);
                assert!((0..3).all(|c| (y[c] - v[k][c]).abs() < 1e-6), "{period} {k} {y:?}");
            }
            let mut prev = knot_spline(&t, &v, period, 0.0);
            for f in 1..=24 {
                let y = knot_spline(&t, &v, period, f as f64);
                assert!((0..3).all(|c| (y[c] - prev[c]).abs() < 0.12), "{f} {y:?}");
                prev = y;
            }
        }
        let q = Q::from_axis_angle([0.0, 0.6, 0.8], 1.2);
        let r = qexp(qlog(q));
        assert!(qang(q, r) < 1e-3);
    }

    #[test]
    fn time_scale_is_the_stretch_only_on_resampled_segments() {
        // (C4) 6-frame keys at 30 fps: 7 frames at 30 Hz, 18 model frames (6 tokens) -> 17/6 model frames per frame.
        let p = plan(&keys(&[0, 6, 12]), 30.0, true, "t").unwrap();
        assert!((time_scale(&p[0]) - 17.0 / 6.0).abs() < 1e-9, "{}", time_scale(&p[0]));
        // A normal segment (37 frames at 30 Hz, stretch 37/36) keeps the C3 spans: scale 1.
        let p = plan(&keys(&[0, 36]), 30.0, false, "t").unwrap();
        assert!(p[0].stretch > 1.0 && time_scale(&p[0]) == 1.0);
        // The limit: 17 frames apart = 18 model frames = not resampled.
        let p = plan(&keys(&[0, 17]), 30.0, true, "t").unwrap();
        assert_eq!(time_scale(&p[0]), 1.0);
    }

    #[test]
    fn bvh_euler_order_is_zyx() {
        let q = euler_xyz_deg([10.0, -20.0, 30.0]);
        let zyx = bvh_zyx(q);
        let back = Q::from_axis_angle([0.0, 0.0, 1.0], zyx[0].to_radians())
            .mul(Q::from_axis_angle([0.0, 1.0, 0.0], zyx[1].to_radians()))
            .mul(Q::from_axis_angle([1.0, 0.0, 0.0], zyx[2].to_radians()));
        assert!(qang(q, back) < 1e-3, "{}", qang(q, back));
        assert!((zyx[0] - 30.0).abs() < 1e-3 && (zyx[1] + 20.0).abs() < 1e-3 && (zyx[2] - 10.0).abs() < 1e-3, "{zyx:?}");
    }
}
