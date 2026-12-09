//! Actions, F-curves, glTF animation, retarget and key edits. Lane M5-C owns this folder.
//!
//! Blender source: animrig `action.cc` and `evaluation.cc` (the layered action of Blender 5: layers,
//! strips, channel bags, slots), blenkernel `fcurve.cc` (F-curve evaluation in float32), the glTF
//! importer and exporter animation paths, import_anim.bvh retarget and the
//! AnimAide key tools.
//!
//! # Stable contract (M5 step 0, used by the MotionBricks add-on `hcsmith-motion`)
//!
//! Change these signatures only with the lead and lane M5-B:
//!
//! - [`sample`]`(scene, arm, anim, frame) -> PoseValues`: the pose channel values of `arm` at a float
//!   frame of glTF animation `anim`, like a Blender import of the GLB and `scene.frame_set(frame)`.
//! - [`write_clip`]`(scene, arm, poses, fps, name) -> anim index`: one pose for each frame, written as
//!   a glTF animation with LINEAR samplers (Blender exporter conventions: frame 1 at time 0).
//! - [`resample`]`(poses, fps_in, fps_out)`: time resample of a clip (linear location and scale,
//!   quaternion slerp, Euler linear).
//! - [`retarget::map_pose`] and [`retarget::rest_correction`]: see `retarget.rs`.
//! - `action_edit` modes `offset` and `blend` (see `edit.rs`): [`edit::offset_keys`], [`edit::blend_keys`].

pub mod edit;
pub mod fcurve;
pub mod gltf_anim;
pub mod retarget;

use crate::armature::{Armature, BonePose, PoseValues};
use crate::bmath::ObRot;
use crate::ops::Registry;
use crate::scene::Scene;
use crate::sidecar::{ActionBlob, Sidecar};
use crate::{Error, Result};
use fcurve::{BezTriple, FCurve};
use serde_json::Value;

/// `DNA_action_defaults.h`: the first slot handle of a new action is this value + 1.
pub const DEFAULT_LAST_SLOT_HANDLE: i32 = 0x37627bf5;

/// `ActionSlot`. The identifier has the two-letter ID type prefix ("OB" for objects).
#[derive(Clone, Debug, PartialEq)]
pub struct Slot {
    pub handle: i32,
    pub identifier: String,
    /// The RNA `target_id_type` (OBJECT, KEY, ...); "UNSPECIFIED" for an untyped slot.
    pub target_id_type: String,
}

impl Slot {
    /// `name_display`: the identifier without its ID type prefix.
    pub fn name_display(&self) -> &str {
        self.identifier.get(2..).unwrap_or("")
    }
}

/// Two-letter identifier prefix of an ID type (`BKE_idtype_idcode_to_name` code letters).
pub fn id_type_prefix(id_type: &str) -> &'static str {
    match id_type {
        "OBJECT" => "OB",
        "KEY" => "KE",
        "ARMATURE" => "AR",
        "MESH" => "ME",
        "MATERIAL" => "MA",
        "CAMERA" => "CA",
        "LIGHT" => "LA",
        "SCENE" => "SC",
        "WORLD" => "WO",
        "NODETREE" => "NT",
        _ => "XX",
    }
}

/// `ActionChannelbag`: the F-curves of one slot in one keyframe strip.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Channelbag {
    pub slot_handle: i32,
    pub fcurves: Vec<FCurve>,
    /// Action group names in order (`ActionGroup.name`).
    pub groups: Vec<String>,
}

impl Channelbag {
    /// `fcurves.find(data_path, index)`.
    pub fn fcurve(&self, data_path: &str, index: i32) -> Option<&FCurve> {
        self.fcurves.iter().find(|f| f.array_index == index && f.data_path == data_path)
    }
    pub fn fcurve_mut(&mut self, data_path: &str, index: i32) -> Option<&mut FCurve> {
        self.fcurves.iter_mut().find(|f| f.array_index == index && f.data_path == data_path)
    }
    /// `fcurves.ensure(data_path, index, group_name)`: the F-curve, made when missing.
    pub fn fcurve_ensure(&mut self, data_path: &str, index: i32, group: Option<&str>) -> &mut FCurve {
        if let Some(i) = self.fcurves.iter().position(|f| f.array_index == index && f.data_path == data_path) {
            return &mut self.fcurves[i];
        }
        let mut f = FCurve::new(data_path, index);
        if let Some(g) = group.filter(|g| !g.is_empty()) {
            if !self.groups.iter().any(|x| x == g) {
                self.groups.push(g.to_string());
            }
            f.group = Some(g.to_string());
        }
        self.fcurves.push(f);
        self.fcurves.last_mut().unwrap()
    }
}

/// `ActionStrip` of type KEYFRAME (the only strip type of Blender 5.2).
#[derive(Clone, Debug, PartialEq)]
pub struct Strip {
    pub frame_start: f32,
    pub frame_end: f32,
    pub frame_offset: f32,
    pub channelbags: Vec<Channelbag>,
}

impl Default for Strip {
    fn default() -> Self {
        Strip { frame_start: f32::NEG_INFINITY, frame_end: f32::INFINITY, frame_offset: 0.0, channelbags: Vec::new() }
    }
}

impl Strip {
    /// `Strip::contains_frame`.
    pub fn contains_frame(&self, frame: f32) -> bool {
        self.frame_start <= frame && frame <= self.frame_end
    }
    pub fn channelbag(&self, slot_handle: i32) -> Option<&Channelbag> {
        self.channelbags.iter().find(|c| c.slot_handle == slot_handle)
    }
    pub fn channelbag_mut(&mut self, slot_handle: i32) -> Option<&mut Channelbag> {
        self.channelbags.iter_mut().find(|c| c.slot_handle == slot_handle)
    }
    /// `channelbag(slot, ensure=True)`.
    pub fn channelbag_ensure(&mut self, slot_handle: i32) -> &mut Channelbag {
        if let Some(i) = self.channelbags.iter().position(|c| c.slot_handle == slot_handle) {
            return &mut self.channelbags[i];
        }
        self.channelbags.push(Channelbag { slot_handle, ..Default::default() });
        self.channelbags.last_mut().unwrap()
    }
}

/// `Layer::MixMode`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MixMode {
    Replace,
    Offset,
    Add,
    Subtract,
    Multiply,
}

/// `ActionLayer`.
#[derive(Clone, Debug, PartialEq)]
pub struct Layer {
    pub name: String,
    pub influence: f32,
    pub mix_mode: MixMode,
    pub strips: Vec<Strip>,
}

impl Layer {
    pub fn new(name: &str) -> Layer {
        Layer { name: name.to_string(), influence: 1.0, mix_mode: MixMode::Replace, strips: Vec::new() }
    }
}

/// A Blender 5 layered `Action`.
#[derive(Clone, Debug, PartialEq)]
pub struct Action {
    pub name: String,
    pub slots: Vec<Slot>,
    pub layers: Vec<Layer>,
    pub last_slot_handle: i32,
    /// `use_frame_range` (ACT_FRAME_RANGE), with `frame_start` and `frame_end`.
    pub use_frame_range: bool,
    pub frame_start: f32,
    pub frame_end: f32,
    pub use_cyclic: bool,
    pub use_fake_user: bool,
}

/// One animated value: (data path, array index, value).
pub type Channel = (String, i32, f32);

impl Action {
    /// `bpy.data.actions.new(name)`: no slots, no layers.
    pub fn new(name: &str) -> Action {
        Action {
            name: name.to_string(),
            slots: Vec::new(),
            layers: Vec::new(),
            last_slot_handle: DEFAULT_LAST_SLOT_HANDLE,
            use_frame_range: false,
            frame_start: 0.0,
            frame_end: 0.0,
            use_cyclic: false,
            use_fake_user: false,
        }
    }

    /// `is_empty`: no slots, no layers.
    pub fn is_empty(&self) -> bool {
        self.slots.is_empty() && self.layers.is_empty()
    }

    /// `slots.new(id_type, name)`: a new slot with a unique identifier.
    pub fn slot_new(&mut self, id_type: &str, name: &str) -> &Slot {
        self.last_slot_handle += 1;
        let mut identifier = format!("{}{}", id_type_prefix(id_type), name);
        // slot_identifier_ensure_unique: BLI_uniquename with ".001" suffixes.
        if self.slots.iter().any(|s| s.identifier == identifier) {
            let mut k = 1;
            loop {
                let cand = format!("{}{}.{:03}", id_type_prefix(id_type), name, k);
                if !self.slots.iter().any(|s| s.identifier == cand) {
                    identifier = cand;
                    break;
                }
                k += 1;
            }
        }
        self.slots.push(Slot { handle: self.last_slot_handle, identifier, target_id_type: id_type.to_string() });
        self.slots.last().unwrap()
    }

    pub fn slot(&self, handle: i32) -> Option<&Slot> {
        self.slots.iter().find(|s| s.handle == handle)
    }

    pub fn slot_by_identifier(&self, identifier: &str) -> Option<&Slot> {
        self.slots.iter().find(|s| s.identifier == identifier)
    }

    /// The keyframe strip of the first layer, made when missing (what `keyframe_insert` and the
    /// glTF importer use: `layers.new("layer0")`, `strips.new(type='KEYFRAME')`).
    pub fn keyframe_strip_ensure(&mut self) -> &mut Strip {
        if self.layers.is_empty() {
            self.layers.push(Layer::new("Layer"));
        }
        if self.layers[0].strips.is_empty() {
            self.layers[0].strips.push(Strip::default());
        }
        &mut self.layers[0].strips[0]
    }

    /// The channel bag of a slot in the first strip of the first layer.
    pub fn channelbag(&self, slot_handle: i32) -> Option<&Channelbag> {
        self.layers.first()?.strips.first()?.channelbag(slot_handle)
    }

    pub fn channelbag_mut(&mut self, slot_handle: i32) -> Option<&mut Channelbag> {
        self.layers.first_mut()?.strips.first_mut()?.channelbag_mut(slot_handle)
    }

    /// All F-curves (`legacy::fcurves_all`), in layer, strip and channel bag order.
    pub fn fcurves_all(&self) -> impl Iterator<Item = &FCurve> {
        self.layers.iter().flat_map(|l| l.strips.iter()).flat_map(|s| s.channelbags.iter()).flat_map(|c| c.fcurves.iter())
    }

    pub fn fcurves_all_mut(&mut self) -> impl Iterator<Item = &mut FCurve> {
        self.layers.iter_mut().flat_map(|l| l.strips.iter_mut()).flat_map(|s| s.channelbags.iter_mut()).flat_map(|c| c.fcurves.iter_mut())
    }

    /// `Action::get_frame_range_of_keys(false)` (`curve_frame_range`).
    pub fn curve_frame_range(&self) -> [f32; 2] {
        frame_range_of_fcurves(self.fcurves_all())
    }

    /// `Action::get_frame_range` (`frame_range`).
    pub fn frame_range(&self) -> [f32; 2] {
        if self.use_frame_range {
            return [self.frame_start, self.frame_end];
        }
        self.curve_frame_range()
    }

    /// `Action::get_frame_range_of_slot`.
    pub fn frame_range_of_slot(&self, slot_handle: i32) -> [f32; 2] {
        if self.use_frame_range {
            return [self.frame_start, self.frame_end];
        }
        let fc = self.layers.iter().flat_map(|l| l.strips.iter()).filter_map(move |s| s.channelbag(slot_handle)).flat_map(|c| c.fcurves.iter());
        frame_range_of_fcurves(fc)
    }

    /// `evaluate_action` (animrig evaluation.cc) for a slot at `eval_time`: the channels in F-curve
    /// order of the first layer that gives a result, then the other layers blended in.
    pub fn evaluate(&self, slot_handle: i32, eval_time: f32) -> Vec<Channel> {
        let mut result: Option<Vec<Channel>> = None;
        for layer in &self.layers {
            if layer.influence <= 0.0 {
                continue;
            }
            let lr = evaluate_layer(layer, slot_handle, eval_time);
            let Some(lr) = lr else { continue };
            match result.as_mut() {
                None => result = Some(lr),
                Some(res) => {
                    for (path, idx, v) in lr {
                        match res.iter_mut().find(|(p, i, _)| *i == idx && *p == path) {
                            None => res.push((path, idx, v * layer.influence)),
                            Some(last) => match layer.mix_mode {
                                MixMode::Replace => last.2 = v * layer.influence,
                                // Literal port: `math::interpolate(influence, last, value)`.
                                MixMode::Offset => last.2 = layer.influence * (1.0 - v) + last.2 * v,
                                MixMode::Add => last.2 += v * layer.influence,
                                MixMode::Subtract => last.2 -= v * layer.influence,
                                MixMode::Multiply => last.2 *= v * layer.influence,
                            },
                        }
                    }
                }
            }
        }
        result.unwrap_or_default()
    }

    /// Read one action of an M3 sidecar (`Sidecar::action` blob and the `actions` datablock).
    pub fn from_sidecar(sc: &Sidecar, name: &str) -> Result<Action> {
        let meta = sc.get("actions", name).ok_or_else(|| Error::msg(format!("sidecar: no action {name:?}")))?;
        let blob = sc.action(name)?;
        Action::from_blob(name, meta, &blob)
    }

    /// Build an action from the sidecar datablock `meta` and its decoded F-curve blob.
    pub fn from_blob(name: &str, meta: &Value, blob: &ActionBlob) -> Result<Action> {
        let mut act = Action::new(name);
        act.use_frame_range = meta["use_frame_range"].as_bool().unwrap_or(false);
        act.use_cyclic = meta["use_cyclic"].as_bool().unwrap_or(false);
        act.use_fake_user = meta["use_fake_user"].as_bool().unwrap_or(false);
        act.frame_start = meta["frame_start"].as_f64().unwrap_or(0.0) as f32;
        act.frame_end = meta["frame_end"].as_f64().unwrap_or(0.0) as f32;
        for s in meta["action"]["slots"].as_array().into_iter().flatten() {
            let handle = s["handle"].as_i64().unwrap_or(0) as i32;
            act.slots.push(Slot {
                handle,
                identifier: s["identifier"].as_str().unwrap_or("").to_string(),
                target_id_type: s["target_id_type"].as_str().unwrap_or("UNSPECIFIED").to_string(),
            });
            act.last_slot_handle = act.last_slot_handle.max(handle);
        }
        let arr = |n: &str| blob.arrays.iter().find(|(k, _)| k == n).map(|(_, a)| a);
        let f32s = |n: &str| -> Result<Vec<f32>> { arr(n).map(|a| a.to_f32()).transpose().map(|v| v.unwrap_or_default()) };
        let i32s = |n: &str| -> Result<Vec<i32>> { arr(n).map(|a| a.to_i32()).transpose().map(|v| v.unwrap_or_default()) };
        let co = f32s("co")?;
        let hl = f32s("handle_left")?;
        let hr = f32s("handle_right")?;
        let ip = i32s("interpolation")?;
        let ez = i32s("easing")?;
        let hlt = i32s("handle_left_type")?;
        let hrt = i32s("handle_right_type")?;
        let ty = i32s("type")?;
        let amp = f32s("amplitude")?;
        let back = f32s("back")?;
        let per = f32s("period")?;
        let g = |v: &Vec<f32>, i: usize| v.get(i).copied().unwrap_or(0.0);
        let gi = |v: &Vec<i32>, i: usize| v.get(i).copied().unwrap_or(0) as u8;
        let mut k = 0usize;
        for l in blob.header["layers"].as_array().into_iter().flatten() {
            let mut layer = Layer::new(l["name"].as_str().unwrap_or("Layer"));
            for s in l["strips"].as_array().into_iter().flatten() {
                let mut strip = Strip::default();
                for b in s["channelbags"].as_array().into_iter().flatten() {
                    let mut bag = Channelbag { slot_handle: b["slot_handle"].as_i64().unwrap_or(0) as i32, ..Default::default() };
                    bag.groups = b["groups"].as_array().into_iter().flatten().filter_map(|g| g.as_str().or_else(|| g["name"].as_str()).map(str::to_string)).collect();
                    for f in b["fcurves"].as_array().into_iter().flatten() {
                        let mut fc = FCurve::new(f[0].as_str().unwrap_or(""), f[1].as_i64().unwrap_or(0) as i32);
                        let n = f[2].as_u64().unwrap_or(0) as usize;
                        fc.extend = if f[3].as_str() == Some("LINEAR") { fcurve::EXTRAPOLATE_LINEAR } else { fcurve::EXTRAPOLATE_CONSTANT };
                        fc.group = f[4].as_str().map(str::to_string);
                        if f[5].as_i64().unwrap_or(0) != 0 || f[5].as_bool() == Some(true) {
                            fc.flag |= fcurve::flag::MUTED;
                        }
                        fc.auto_smoothing = if f[6].as_str() == Some("NONE") { fcurve::SMOOTH_NONE } else { fcurve::SMOOTH_CONT_ACCEL };
                        fc.color_mode = match f[7].as_str() {
                            Some("AUTO_RGB") => 1,
                            Some("CUSTOM") => 2,
                            Some("AUTO_YRGB") => 3,
                            _ => 0,
                        };
                        for _ in 0..n {
                            fc.bezt.push(BezTriple {
                                vec: [[g(&hl, 2 * k), g(&hl, 2 * k + 1), 0.0], [g(&co, 2 * k), g(&co, 2 * k + 1), 0.0], [g(&hr, 2 * k), g(&hr, 2 * k + 1), 0.0]],
                                ipo: gi(&ip, k),
                                easing: gi(&ez, k),
                                h1: gi(&hlt, k),
                                h2: gi(&hrt, k),
                                keyframe_type: gi(&ty, k),
                                auto_handle_type: 0,
                                select: [false; 3],
                                back: g(&back, k),
                                amplitude: g(&amp, k),
                                period: g(&per, k),
                            });
                            k += 1;
                        }
                        bag.fcurves.push(fc);
                    }
                    strip.channelbags.push(bag);
                }
                layer.strips.push(strip);
            }
            act.layers.push(layer);
        }
        Ok(act)
    }
}

fn evaluate_layer(layer: &Layer, slot_handle: i32, eval_time: f32) -> Option<Vec<Channel>> {
    let mut last_weak: Option<Vec<Channel>> = None;
    for strip in &layer.strips {
        if !strip.contains_frame(eval_time) {
            continue;
        }
        let t = eval_time - strip.frame_offset;
        let Some(bag) = strip.channelbag(slot_handle) else { continue };
        let res: Vec<Channel> = bag
            .fcurves
            .iter()
            .filter(|f| !f.data_path.is_empty() && !f.is_muted() && !f.is_empty())
            .map(|f| (f.data_path.clone(), f.array_index, f.evaluate(t)))
            .collect();
        if res.is_empty() {
            continue;
        }
        // `Strip::is_last_frame`: a result on the last frame of a strip is weak.
        if strip.frame_end == eval_time {
            last_weak = Some(res);
            continue;
        }
        return Some(res);
    }
    last_weak
}

fn frame_range_of_fcurves<'a>(fcurves: impl Iterator<Item = &'a FCurve>) -> [f32; 2] {
    let (mut min, mut max) = (999999999.0f32, -999999999.0f32);
    let mut found = false;
    for f in fcurves {
        if let Some((a, b)) = f.calc_range() {
            min = min.min(a);
            max = max.max(b);
            found = true;
        }
    }
    // MINAFRAMEF = -1048574, MAXFRAMEF = 1048574.
    if found { [min.max(-1048574.0), max.min(1048574.0)] } else { [0.0, 0.0] }
}

// ------------------------------------------------------------------------------------------------
// Pose channels of an action (animsys write of `pose.bones["name"].<prop>[index]`)
// ------------------------------------------------------------------------------------------------

/// Split `pose.bones["Name"].prop` into (bone name, prop). The name is unescaped
/// (`bpy.utils.escape_identifier`: backslash and double quote).
pub fn split_pose_path(path: &str) -> Option<(String, &str)> {
    let rest = path.strip_prefix("pose.bones[\"")?;
    let mut name = String::new();
    let mut chars = rest.char_indices();
    while let Some((i, c)) = chars.next() {
        match c {
            '\\' => {
                if let Some((_, n)) = chars.next() {
                    name.push(n);
                }
            }
            '"' => {
                let tail = rest.get(i + 1..)?;
                let prop = tail.strip_prefix("].")?;
                return Some((name, prop));
            }
            _ => name.push(c),
        }
    }
    None
}

/// `bpy.utils.escape_identifier`.
pub fn escape_identifier(s: &str) -> String {
    let mut o = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '\\' | '"' => {
                o.push('\\');
                o.push(c);
            }
            '\t' => o.push_str("\\t"),
            '\n' => o.push_str("\\n"),
            '\r' => o.push_str("\\r"),
            _ => o.push(c),
        }
    }
    o
}

/// The rotation mode of each bone (`PoseBone.rotation_mode` as a Blender rotmode: 0 quaternion,
/// 1..6 Euler orders, -1 axis angle). `None`: QUATERNION for all bones (glTF import default).
pub type RotModes<'a> = Option<&'a [i32]>;

/// Write evaluated channels into pose values: `pose.bones["B"].location`, `rotation_quaternion`,
/// `rotation_euler`, `rotation_axis_angle` and `scale`. `base` gives the values of channels that the
/// action does not animate. The rotation of each bone stays in its rotation mode.
pub fn apply_pose_channels(arm: &Armature, base: &PoseValues, modes: RotModes, channels: &[Channel]) -> PoseValues {
    let mut out = base.clone();
    if out.bones.len() < arm.bones.len() {
        out.bones.resize(arm.bones.len(), BonePose::default());
    }
    // Start each bone from its rotation in its rotation mode.
    let mode_of = |i: usize| modes.and_then(|m| m.get(i).copied()).unwrap_or(0);
    let mut quat: Vec<[f32; 4]> = Vec::with_capacity(arm.bones.len());
    let mut eul: Vec<[f32; 3]> = Vec::with_capacity(arm.bones.len());
    let mut aa: Vec<[f32; 4]> = Vec::with_capacity(arm.bones.len());
    for b in &out.bones {
        let (q, e, a) = match b.rotation {
            ObRot::Quat(q) => (q, [0.0; 3], [0.0, 0.0, 1.0, 0.0]),
            ObRot::Euler(e, _) => ([1.0, 0.0, 0.0, 0.0], e, [0.0, 0.0, 1.0, 0.0]),
            ObRot::AxisAngle(ax, ang) => ([1.0, 0.0, 0.0, 0.0], [0.0; 3], [ang, ax[0], ax[1], ax[2]]),
        };
        quat.push(q);
        eul.push(e);
        aa.push(a);
    }
    for (path, idx, v) in channels {
        let Some((bone, prop)) = split_pose_path(path) else { continue };
        let Some(bi) = arm.bone(&bone) else { continue };
        let i = *idx as usize;
        match prop {
            "location" if i < 3 => out.bones[bi].location[i] = *v,
            "scale" if i < 3 => out.bones[bi].scale[i] = *v,
            "rotation_quaternion" if i < 4 => quat[bi][i] = *v,
            "rotation_euler" if i < 3 => eul[bi][i] = *v,
            "rotation_axis_angle" if i < 4 => aa[bi][i] = *v,
            _ => {}
        }
    }
    for (bi, b) in out.bones.iter_mut().enumerate().take(arm.bones.len()) {
        b.rotation = match mode_of(bi) {
            0 => ObRot::Quat(quat[bi]),
            -1 => ObRot::AxisAngle([aa[bi][1], aa[bi][2], aa[bi][3]], aa[bi][0]),
            o => ObRot::Euler(eul[bi], o),
        };
    }
    out
}

// ------------------------------------------------------------------------------------------------
// Step-0 contract
// ------------------------------------------------------------------------------------------------

/// The pose of `arm` at `frame` (float frame) from glTF animation `anim`: the Blender glTF importer
/// action of the armature (`gltf_anim::import_action`), evaluated like `scene.frame_set(frame)`.
/// Bones that the animation does not move keep the rest pose (identity channels), like a fresh
/// import. Frame 0 is time 0 at the scene fps of the file (importer rule: frame = time * fps).
pub fn sample(scene: &Scene, arm: &Armature, anim: usize, frame: f32) -> Result<PoseValues> {
    let imp = gltf_anim::import_armature_action(scene, arm, anim, gltf_anim::scene_fps(scene))?;
    let ch = imp.action.evaluate(imp.slot, frame);
    Ok(apply_pose_channels(arm, &PoseValues::rest(arm), None, &ch))
}

/// Write the poses as a new glTF animation named `name`, one pose for each frame at `fps` (pose `i`
/// at time `i / fps`). The channels are the node TRS of each joint (Blender exporter conventions:
/// the joint local matrix is `parent_rest^-1 @ rest @ basis` converted to glTF Y-up, LINEAR
/// samplers, quaternion sign kept continuous). Returns the index of the new animation.
pub fn write_clip(scene: &mut Scene, arm: &Armature, poses: &[PoseValues], fps: f32, name: &str) -> Result<usize> {
    gltf_anim::write_pose_clip(scene, arm, poses, fps, name)
}

/// Resample a clip from `fps_in` to `fps_out`: frame `j` of the output is at time `j / fps_out`,
/// for all times within the input clip. Location and scale are linear, quaternions slerp (shortest
/// path), Euler and axis angle values are linear. The last output frame is the last input time when
/// the times do not align.
pub fn resample(poses: &[PoseValues], fps_in: f32, fps_out: f32) -> Vec<PoseValues> {
    if poses.len() < 2 || fps_in <= 0.0 || fps_out <= 0.0 || fps_in == fps_out {
        return poses.to_vec();
    }
    let dur = (poses.len() - 1) as f64 / fps_in as f64;
    let n = (dur * fps_out as f64 + 1e-6).floor() as usize + 1;
    let mut out = Vec::with_capacity(n + 1);
    for j in 0..n {
        let t = j as f64 / fps_out as f64;
        out.push(pose_at(poses, t * fps_in as f64));
    }
    let last_t = (n - 1) as f64 / fps_out as f64;
    if (dur - last_t) > 1e-6 {
        out.push(poses[poses.len() - 1].clone());
    }
    out
}

fn pose_at(poses: &[PoseValues], x: f64) -> PoseValues {
    let i0 = (x.floor() as usize).min(poses.len() - 1);
    let i1 = (i0 + 1).min(poses.len() - 1);
    let f = (x - i0 as f64) as f32;
    if f <= 0.0 || i0 == i1 {
        return poses[i0].clone();
    }
    let (a, b) = (&poses[i0], &poses[i1]);
    let lerp3 = |p: [f32; 3], q: [f32; 3]| [p[0] + (q[0] - p[0]) * f, p[1] + (q[1] - p[1]) * f, p[2] + (q[2] - p[2]) * f];
    PoseValues {
        bones: a
            .bones
            .iter()
            .zip(&b.bones)
            .map(|(p, q)| BonePose {
                location: lerp3(p.location, q.location),
                scale: lerp3(p.scale, q.scale),
                rotation: match (p.rotation, q.rotation) {
                    (ObRot::Quat(x), ObRot::Quat(y)) => ObRot::Quat(slerp(x, y, f)),
                    (ObRot::Euler(x, o), ObRot::Euler(y, _)) => ObRot::Euler(lerp3(x, y), o),
                    (ObRot::AxisAngle(x, ax), ObRot::AxisAngle(y, ay)) => ObRot::AxisAngle(lerp3(x, y), ax + (ay - ax) * f),
                    (r, _) => r,
                },
            })
            .collect(),
    }
}

/// Quaternion slerp (w, x, y, z) on the shortest path (`interp_qt_qtqt`).
pub fn slerp(a: [f32; 4], b: [f32; 4], t: f32) -> [f32; 4] {
    let mut cosom = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
    let mut q = a;
    if cosom < 0.0 {
        cosom = -cosom;
        q = [-a[0], -a[1], -a[2], -a[3]];
    }
    let (w0, w1) = if 1.0 - cosom > 0.0001 {
        let omega = cosom.acos();
        let sinom = omega.sin();
        (((1.0 - t) * omega).sin() / sinom, (t * omega).sin() / sinom)
    } else {
        (1.0 - t, t)
    };
    [w0 * q[0] + w1 * b[0], w0 * q[1] + w1 * b[1], w0 * q[2] + w1 * b[2], w0 * q[3] + w1 * b[3]]
}

/// Add the action ops.
pub fn register(reg: &mut Registry) {
    fcurve::register(reg);
    gltf_anim::register(reg);
    retarget::register(reg);
    edit::register(reg);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pose_path_split_and_escape() {
        let p = format!("pose.bones[\"{}\"].location", escape_identifier("a\"b\\c"));
        let (b, prop) = split_pose_path(&p).unwrap();
        assert_eq!(b, "a\"b\\c");
        assert_eq!(prop, "location");
    }

    #[test]
    fn slots_and_layers() {
        let mut a = Action::new("Walk");
        let h = a.slot_new("OBJECT", "Armature").handle;
        assert_eq!(h, DEFAULT_LAST_SLOT_HANDLE + 1);
        assert_eq!(a.slot_new("OBJECT", "Armature").identifier, "OBArmature.001");
        let bag = a.keyframe_strip_ensure().channelbag_ensure(h);
        let f = bag.fcurve_ensure("location", 0, Some("Object Transforms"));
        f.insert_vert(1.0, 0.0, Default::default(), Default::default());
        f.insert_vert(11.0, 2.0, Default::default(), Default::default());
        assert_eq!(a.frame_range(), [1.0, 11.0]);
        let ch = a.evaluate(h, 11.0);
        assert_eq!(ch, vec![("location".to_string(), 0, 2.0)]);
    }

    #[test]
    fn resample_keeps_ends() {
        let p = |x: f32| PoseValues { bones: vec![BonePose { location: [x, 0.0, 0.0], ..Default::default() }] };
        let clip: Vec<PoseValues> = (0..31).map(|i| p(i as f32)).collect();
        let r = resample(&clip, 30.0, 24.0);
        assert_eq!(r.len(), 25);
        assert_eq!(r[24].bones[0].location[0], 30.0);
        assert!((r[1].bones[0].location[0] - 1.25).abs() < 1e-6);
    }
}
