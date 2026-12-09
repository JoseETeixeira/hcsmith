//! Port of the Blender 5.2 `io_anim_bvh` add-on (`import_bvh.py`, `export_bvh.py`).
//!
//! Import: `read_bvh` is a line-for-line port (Python float and mathutils float32 steps). The
//! armature target (`bvh_node_dict2armature`) gives glTF nodes: one node for the armature object
//! and one joint node for each bone, with the Blender bone orientation (`vec_roll_to_mat3`, roll
//! 0). The joint node world matrix of each frame is the Blender `arm_ob.matrix_world @
//! pose_bone.matrix`. The object target (`bvh_node_dict2objects`) gives one node for each empty.
//! The keys go into one glTF animation (LINEAR, time = frame / fps, like the Blender glTF
//! importer `frame = time * fps`).
//!
//! Export: `write_armature` with the pose matrices that a glTF animation sampler gives.

use crate::axis::mat3_from_axis_conversion;
use crate::bmath::{eulo_to_mat3, mat3_normalized_to_compatible_eulo, mat3_normalized_to_quat, normalize_qt, quat_to_mat3, rotmode_from_name, M3};
use glam::{DMat3, DMat4, DQuat, DVec3};
use hcsmith_core::gltf::Accessor;
use hcsmith_core::Scene;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::path::Path;

const FLOAT: u32 = 5126;
/// `MAXBONENAME - 1`: the byte limit of a bone name.
const MAX_BONE_NAME: usize = 63;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Target {
    Armature,
    Object,
}

#[derive(Clone, Debug)]
pub struct BvhImportOptions {
    pub target: Target,
    /// FloatProperty: a float32 value.
    pub global_scale: f32,
    pub frame_start: i32,
    pub use_fps_scale: bool,
    pub update_scene_fps: bool,
    pub update_scene_duration: bool,
    pub use_cyclic: bool,
    /// "QUATERNION", "NATIVE" or an Euler order.
    pub rotate_mode: String,
    pub axis_forward: i32,
    pub axis_up: i32,
    /// The scene values before the import (Blender factory settings: 24, 1.0, 1, 250).
    pub scene_fps: i32,
    pub scene_fps_base: f32,
    pub scene_frame_start: i32,
    pub scene_frame_end: i32,
}

impl Default for BvhImportOptions {
    fn default() -> Self {
        BvhImportOptions {
            target: Target::Armature,
            global_scale: 1.0,
            frame_start: 1,
            use_fps_scale: false,
            update_scene_fps: false,
            update_scene_duration: false,
            use_cyclic: false,
            rotate_mode: "NATIVE".into(),
            axis_forward: 5,
            axis_up: 1,
            scene_fps: 24,
            scene_fps_base: 1.0,
            scene_frame_start: 1,
            scene_frame_end: 250,
        }
    }
}

#[derive(Clone, Debug)]
pub struct BvhNode {
    pub name: String,
    pub parent: Option<usize>,
    pub children: Vec<usize>,
    pub rest_head_world: [f32; 3],
    pub rest_head_local: [f32; 3],
    pub rest_tail_world: Option<[f32; 3]>,
    pub rest_tail_local: Option<[f32; 3]>,
    pub channels: [i64; 6],
    pub rot_order_str: &'static str,
    /// (lx, ly, lz, rx, ry, rz) for each frame; item 0 is the zero frame of the importer.
    pub anim_data: Vec<[f64; 6]>,
    pub has_loc: bool,
    pub has_rot: bool,
}

#[derive(Clone, Debug)]
pub struct BvhData {
    pub nodes: Vec<BvhNode>,
    pub frame_time: Option<f64>,
    pub frame_count: Option<i64>,
}

fn add3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn mul3(a: [f32; 3], f: f32) -> [f32; 3] {
    [a[0] * f, a[1] * f, a[2] * f]
}
/// mathutils `Vector.length`: `sqrt(dot_vn_vn())` (float dot, double sqrt).
fn length(a: [f32; 3]) -> f64 {
    let d: f32 = a[0] * a[0] + a[1] * a[1] + a[2] * a[2];
    (d as f64).sqrt()
}
/// mathutils `Vector.__eq__`: `EXPP_VectorsAreEqual(a, b, 3, 1)` (one ULP).
fn vec_eq(a: [f32; 3], b: [f32; 3]) -> bool {
    fn ulp_eq(a: f32, b: f32) -> bool {
        // EXPP_FloatsAreEqual: |a - b| <= 1 ULP in the two's complement integer form.
        let mut ai = a.to_bits() as i32;
        if ai < 0 {
            ai = i32::MIN.wrapping_sub(ai);
        }
        let mut bi = b.to_bits() as i32;
        if bi < 0 {
            bi = i32::MIN.wrapping_sub(bi);
        }
        (ai as i64 - bi as i64).abs() <= 1
    }
    (0..3).all(|i| ulp_eq(a[i], b[i]))
}

/// Python `float()` of a token.
fn py_float(s: &str) -> Result<f64, String> {
    let t = s.replace('_', "");
    t.parse::<f64>().map_err(|_| format!("could not convert string to float: '{s}'"))
}
fn py_int(s: &str) -> Result<i64, String> {
    s.replace('_', "").parse::<i64>().map_err(|_| format!("invalid literal for int() with base 10: '{s}'"))
}
/// `math.radians`.
fn radians(x: f64) -> f64 {
    x * (std::f64::consts::PI / 180.0)
}

fn eul_order_lookup(o: [Option<u8>; 3]) -> Option<&'static str> {
    Some(match o {
        [None, None, None] => "XYZ",
        [Some(0), Some(1), Some(2)] => "XYZ",
        [Some(0), Some(2), Some(1)] => "XZY",
        [Some(1), Some(0), Some(2)] => "YXZ",
        [Some(1), Some(2), Some(0)] => "YZX",
        [Some(2), Some(0), Some(1)] => "ZXY",
        [Some(2), Some(1), Some(0)] => "ZYX",
        _ => return None,
    })
}

fn reversed(s: &str) -> String {
    s.chars().rev().collect()
}

/// `read_bvh`.
pub fn read_bvh(text: &str, global_scale: f32) -> Result<BvhData, String> {
    let idx_err = || "list index out of range".to_string();
    // Text mode readlines (universal newlines), then `split()`; empty lines go away.
    let norm = text.replace("\r\n", "\n").replace('\r', "\n");
    let mut fl: Vec<Vec<String>> = norm.split('\n').map(|l| l.split_whitespace().map(|s| s.to_string()).collect::<Vec<_>>()).filter(|v: &Vec<String>| !v.is_empty()).collect();
    if fl.is_empty() {
        return Err(idx_err());
    }
    if fl[0][0].to_lowercase() != "hierarchy" {
        return Err("This is not a BVH file".into());
    }
    let gs = global_scale;
    let mut nodes: Vec<BvhNode> = Vec::new();
    let mut names: HashMap<String, usize> = HashMap::new();
    let mut serial: Vec<Option<usize>> = vec![None];
    let mut frame_count = None;
    let mut frame_time = None;
    let mut channel_index: i64 = -1;
    let mut li = 0usize;
    let vec3 = |l: &Vec<String>| -> Result<[f32; 3], String> {
        if l.len() < 4 {
            return Err(idx_err());
        }
        Ok([py_float(&l[1])? as f32, py_float(&l[2])? as f32, py_float(&l[3])? as f32])
    };
    while li + 1 < fl.len() {
        let first = fl[li][0].to_lowercase();
        if first == "root" || first == "joint" {
            if fl[li].len() > 2 {
                let joined = fl[li][1..].join("_");
                fl[li] = vec![fl[li][0].clone(), joined];
            }
            let mut name = fl[li].get(1).ok_or_else(idx_err)?.clone();
            if names.contains_key(&name) {
                let orig = name.clone();
                let mut k = 1;
                loop {
                    name = format!("{orig}.{k:03}");
                    if !names.contains_key(&name) {
                        break;
                    }
                    k += 1;
                }
            }
            li += 2;
            let rest_head_local = mul3(vec3(fl.get(li).ok_or_else(idx_err)?)?, gs);
            li += 1;
            let mut my_channel = [-1i64; 6];
            let mut my_rot_order: [Option<u8>; 3] = [None; 3];
            let mut rot_count = 0usize;
            let chans: Vec<String> = fl.get(li).ok_or_else(idx_err)?.iter().skip(2).cloned().collect();
            for c in &chans {
                let c = c.to_lowercase();
                channel_index += 1;
                let mut rot = |axis: u8, my_channel: &mut [i64; 6]| -> Result<(), String> {
                    my_channel[3 + axis as usize] = channel_index;
                    if rot_count >= 3 {
                        return Err("list assignment index out of range".into());
                    }
                    my_rot_order[rot_count] = Some(axis);
                    rot_count += 1;
                    Ok(())
                };
                match c.as_str() {
                    "xposition" => my_channel[0] = channel_index,
                    "yposition" => my_channel[1] = channel_index,
                    "zposition" => my_channel[2] = channel_index,
                    "xrotation" => rot(0, &mut my_channel)?,
                    "yrotation" => rot(1, &mut my_channel)?,
                    "zrotation" => rot(2, &mut my_channel)?,
                    _ => {}
                }
            }
            let parent = *serial.last().ok_or_else(idx_err)?;
            let rest_head_world = match parent {
                None => rest_head_local,
                Some(p) => add3(nodes[p].rest_head_world, rest_head_local),
            };
            let rot_order_str = eul_order_lookup(my_rot_order).ok_or_else(|| format!("{my_rot_order:?}"))?;
            let i = nodes.len();
            nodes.push(BvhNode {
                name: name.clone(),
                parent,
                children: vec![],
                rest_head_world,
                rest_head_local,
                rest_tail_world: None,
                rest_tail_local: None,
                channels: my_channel,
                rot_order_str,
                anim_data: vec![[0.0; 6]],
                has_loc: my_channel[0] != -1 || my_channel[1] != -1 || my_channel[2] != -1,
                has_rot: my_channel[3] != -1 || my_channel[4] != -1 || my_channel[5] != -1,
            });
            names.insert(name, i);
            serial.push(Some(i));
        }
        let line = fl.get(li).ok_or_else(idx_err)?.clone();
        if line[0].to_lowercase() == "end" && line.get(1).ok_or_else(idx_err)?.to_lowercase() == "site" {
            li += 2;
            let rest_tail = mul3(vec3(fl.get(li).ok_or_else(idx_err)?)?, gs);
            let last = serial.last().copied().flatten().ok_or_else(|| "'NoneType' object has no attribute 'rest_tail_world'".to_string())?;
            nodes[last].rest_tail_world = Some(add3(nodes[last].rest_head_world, rest_tail));
            nodes[last].rest_tail_local = Some(add3(nodes[last].rest_head_local, rest_tail));
            serial.push(None);
        }
        let line = fl.get(li).ok_or_else(idx_err)?.clone();
        if line.len() == 1 && line[0] == "}" {
            serial.pop().ok_or_else(|| "pop from empty list".to_string())?;
        }
        if line.len() == 1 && line[0].to_lowercase() == "motion" {
            li += 1;
            let l = fl.get(li).ok_or_else(idx_err)?;
            if l.len() == 2 && l[0].to_lowercase() == "frames:" {
                frame_count = Some(py_int(&l[1])?);
            }
            li += 1;
            let l = fl.get(li).ok_or_else(idx_err)?;
            if l.len() == 3 && l[0].to_lowercase() == "frame" && l[1].to_lowercase() == "time:" {
                frame_time = Some(py_float(&l[2])?);
            }
            li += 1;
            break;
        }
        li += 1;
    }
    // Motion lines.
    let gsd = gs as f64;
    while li < fl.len() {
        let line = &fl[li];
        let get = |c: i64| -> Result<f64, String> {
            let n = line.len() as i64;
            let k = if c < 0 { n + c } else { c };
            if k < 0 || k >= n {
                return Err(idx_err());
            }
            py_float(&line[k as usize])
        };
        for nd in nodes.iter_mut() {
            let ch = nd.channels;
            let mut v = [0f64; 6];
            for a in 0..3 {
                if ch[a] != -1 {
                    v[a] = gsd * get(ch[a])?;
                }
            }
            if ch[3] != -1 || ch[4] != -1 || ch[5] != -1 {
                for a in 3..6 {
                    v[a] = radians(get(ch[a])?);
                }
            }
            nd.anim_data.push(v);
        }
        li += 1;
    }
    for i in 0..nodes.len() {
        if let Some(p) = nodes[i].parent {
            nodes[p].children.push(i);
        }
    }
    for i in 0..nodes.len() {
        if nodes[i].rest_tail_world.is_none() {
            let ch = nodes[i].children.clone();
            if ch.is_empty() {
                nodes[i].rest_tail_world = Some(nodes[i].rest_head_world);
                nodes[i].rest_tail_local = Some(nodes[i].rest_head_local);
            } else if ch.len() == 1 {
                nodes[i].rest_tail_world = Some(nodes[ch[0]].rest_head_world);
                nodes[i].rest_tail_local = Some(add3(nodes[i].rest_head_local, nodes[ch[0]].rest_head_local));
            } else {
                let mut tw = [0f32; 3];
                let mut tl = [0f32; 3];
                for &c in &ch {
                    tw = add3(tw, nodes[c].rest_head_world);
                    tl = add3(tl, nodes[c].rest_head_local);
                }
                let f = (1.0 / ch.len() as f64) as f32;
                nodes[i].rest_tail_world = Some(mul3(tw, f));
                nodes[i].rest_tail_local = Some(add3(nodes[i].rest_head_local, mul3(tl, f)));
            }
        }
        let tl = nodes[i].rest_tail_local.unwrap();
        if length(sub3(tl, nodes[i].rest_head_local)) <= 0.001 * gsd {
            let mut tl = tl;
            let mut tw = nodes[i].rest_tail_world.unwrap();
            tl[1] = (tl[1] as f64 + gsd / 10.0) as f32;
            tw[1] = (tw[1] as f64 + gsd / 10.0) as f32;
            nodes[i].rest_tail_local = Some(tl);
            nodes[i].rest_tail_world = Some(tw);
        }
    }
    Ok(BvhData { nodes, frame_time, frame_count })
}

/// `vec_roll_to_mat3_normalized(nor, 0)`: Blender `float[3][3]` (`m[col][row]`).
pub fn vec_roll_to_mat3_normalized(nor: [f32; 3]) -> M3 {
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
        b = [[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]];
    }
    // The roll matrix of roll 0 is the unit matrix.
    b
}

/// `normalize_v3_v3` (float).
fn normalize_v3(a: [f32; 3]) -> [f32; 3] {
    let d = a[0] * a[0] + a[1] * a[1] + a[2] * a[2];
    if d > 1.0e-35 {
        let f = 1.0 / d.sqrt();
        [a[0] * f, a[1] * f, a[2] * f]
    } else {
        [0.0; 3]
    }
}

fn m3_to_d(m: &M3) -> DMat3 {
    DMat3::from_cols(
        DVec3::new(m[0][0] as f64, m[0][1] as f64, m[0][2] as f64),
        DVec3::new(m[1][0] as f64, m[1][1] as f64, m[1][2] as f64),
        DVec3::new(m[2][0] as f64, m[2][1] as f64, m[2][2] as f64),
    )
}
fn d_to_m3(m: &DMat3) -> M3 {
    let c = |v: DVec3| [v.x as f32, v.y as f32, v.z as f32];
    [c(m.x_axis), c(m.y_axis), c(m.z_axis)]
}
fn dv(a: [f32; 3]) -> DVec3 {
    DVec3::new(a[0] as f64, a[1] as f64, a[2] as f64)
}

/// `fcurve_eval_keyframes` of LINEAR keys with constant extension: one value for each component
/// (`keys[k]` holds the components of key k at time `times[k]`).
fn fcurve_eval(times: &[f32], keys: &[Vec<f32>], t: f32) -> Vec<f32> {
    let n = times.len();
    let comps = keys.first().map(|k| k.len()).unwrap_or(0);
    let eqt = |a: f32, b: f32| if a > b { a - b <= 0.0001 } else { b - a <= 0.0001 };
    if t <= times[0] {
        return keys[0].clone();
    }
    if times[n - 1] <= t {
        return keys[n - 1].clone();
    }
    // BKE_fcurve_bezt_binarysearch_index_ex (threshold 0.0001).
    let mut a = n;
    let mut exact = false;
    if eqt(t, times[0]) {
        a = 0;
        exact = true;
    } else if eqt(t, times[n - 1]) {
        a = n - 1;
        exact = true;
    } else {
        let (mut start, mut end) = (0i64, n as i64);
        while start <= end {
            let mid = start + (end - start) / 2;
            let midfra = times[mid as usize];
            if eqt(t, midfra) {
                a = mid as usize;
                exact = true;
                break;
            }
            if t > midfra {
                start = mid + 1;
            } else {
                end = mid - 1;
            }
        }
        if !exact {
            a = start as usize;
        }
    }
    if exact {
        return keys[a].clone();
    }
    let prev = if a > 0 { a - 1 } else { a };
    if (times[a] - t).abs() < 1.0e-8 {
        return keys[a].clone();
    }
    (0..comps)
        .map(|c| {
            let begin = keys[prev][c];
            let change = keys[a][c] - keys[prev][c];
            let duration = times[a] - times[prev];
            let time = t - times[prev];
            // BLI_easing_linear_ease.
            change * time / duration + begin
        })
        .collect()
}

/// Unique bone name (63 bytes, `.001` suffix).
fn bone_name(name: &str, used: &mut std::collections::HashSet<String>) -> String {
    let trunc = |s: &str, max: usize| -> String {
        let mut e = s.len().min(max);
        while !s.is_char_boundary(e) {
            e -= 1;
        }
        s[..e].to_string()
    };
    let mut n = trunc(name, MAX_BONE_NAME);
    if used.contains(&n) {
        let mut k = 1;
        loop {
            let suf = format!(".{k:03}");
            let c = format!("{}{}", trunc(&n, MAX_BONE_NAME - suf.len()), suf);
            if !used.contains(&c) {
                n = c;
                break;
            }
            k += 1;
        }
    }
    used.insert(n.clone());
    n
}

/// One glTF node of the result (Blender Z-up local transform).
struct OutNode {
    name: String,
    parent: Option<usize>,
    rest: DMat4,
    /// Keys: (frame, local matrix) for the translation and the rotation.
    loc_keys: Vec<(f32, DMat4)>,
    rot_keys: Vec<(f32, DMat4)>,
    extras: Value,
}

pub struct BvhImport {
    pub name: String,
    pub warnings: Vec<String>,
    /// The scene values after the import.
    pub scene_fps: i32,
    pub scene_fps_base: f32,
    pub scene_frame_end: i32,
    /// Index of the node that the importer selects (the armature) or None (object target).
    pub armature: Option<usize>,
    pub scene: Scene,
}

/// `bpy.path.display_name_from_filepath`.
fn display_name_from_filepath(path: &Path) -> String {
    let base = path.file_name().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
    match base.rfind('.') {
        Some(i) if i > 0 && base[..i].chars().any(|c| c != '.') => base[..i].to_string(),
        _ => base,
    }
}

/// `load()` of `import_bvh.py`: the scene of glTF nodes and the animation.
pub fn import_bvh(path: &Path, opt: &BvhImportOptions) -> Result<BvhImport, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{e}: '{}'", path.display()))?;
    let text = String::from_utf8_lossy(&bytes);
    let data = read_bvh(&text, opt.global_scale)?;
    let mut warnings = Vec::new();
    let mut fps = opt.scene_fps;
    let mut fps_base = opt.scene_fps_base;
    let mut frame_end = opt.scene_frame_end;
    let mut use_fps_scale = opt.use_fps_scale;
    let frame_time = match data.frame_time {
        Some(t) => t,
        None => {
            warnings.push("The BVH file does not contain frame duration in its MOTION section, assuming the BVH and Blender scene have the same frame rate".into());
            use_fps_scale = false;
            fps_base as f64 / fps as f64
        }
    };
    if opt.update_scene_fps {
        if frame_time == 0.0 {
            warnings.push("Unable to update scene frame rate, as the BVH file contains a zero frame duration in its MOTION section".into());
        } else {
            let new_fps = 1.0 / frame_time;
            fps = new_fps.round() as i32;
            fps_base = (fps as f64 / new_fps) as f32;
        }
        use_fps_scale = false;
    }
    if opt.update_scene_duration {
        match data.frame_count {
            None => warnings.push("Unable to extend the scene duration, as the BVH file does not contain the number of frames in its MOTION section".into()),
            Some(0) => {}
            Some(n) => {
                let last = if use_fps_scale {
                    let scene_fps = fps as f64 / fps_base as f64;
                    opt.frame_start as i64 + (n as f64 * frame_time * scene_fps).ceil() as i64
                } else {
                    opt.frame_start as i64 + n
                };
                if (frame_end as i64) < last {
                    frame_end = last as i32;
                }
            }
        }
    }
    let bvh_name = display_name_from_filepath(path);
    let frame_start = opt.frame_start.max(1);
    let rotmode_native = |s: &str| -> Result<String, String> {
        Ok(match opt.rotate_mode.as_str() {
            "NATIVE" => s.to_string(),
            m if rotmode_from_name(m).is_some() && m != "AXIS_ANGLE" => m.to_string(),
            m => return Err(format!("rotate_mode: enum \"{m}\" not found in ('QUATERNION', 'NATIVE', 'XYZ', 'XZY', 'YXZ', 'YZX', 'ZXY', 'ZYX')")),
        })
    };
    let nodes = &data.nodes;
    let mut out: Vec<OutNode> = Vec::new();
    let armature;
    match opt.target {
        Target::Armature => {
            // bpy_extras `axis_conversion()` gives the rows of the table that the C
            // `mat3_from_axis_conversion` gives as columns: the transpose.
            let g = mat3_from_axis_conversion(opt.axis_forward, opt.axis_up, 1, 2);
            let gm = DMat4::from_mat3(m3_to_d(&g).transpose());
            // Average bone length.
            let mut avg = 0.0f64;
            let mut nonzero = 0usize;
            for n in nodes {
                let l = length(sub3(n.rest_head_local, n.rest_tail_local.unwrap()));
                if l != 0.0 {
                    avg += l;
                    nonzero += 1;
                }
            }
            avg = if avg == 0.0 { 0.1 } else { avg / nonzero as f64 };
            let mut used = std::collections::HashSet::new();
            let mut heads: Vec<[f32; 3]> = Vec::new();
            let mut tails: Vec<[f32; 3]> = Vec::new();
            let mut bnames: Vec<String> = Vec::new();
            let mut zero: Vec<bool> = Vec::new();
            for n in nodes {
                bnames.push(bone_name(&n.name, &mut used));
                let head = n.rest_head_world;
                let mut tail = n.rest_tail_world.unwrap();
                let mut z = false;
                if length(sub3(head, tail)) < 0.001 {
                    match n.parent {
                        Some(p) => {
                            let ofs = sub3(nodes[p].rest_head_local, nodes[p].rest_tail_local.unwrap());
                            if length(ofs) != 0.0 {
                                tail = sub3(tail, ofs);
                            } else {
                                tail[1] = (tail[1] as f64 + avg) as f32;
                            }
                        }
                        None => tail[1] = (tail[1] as f64 + avg) as f32,
                    }
                    z = true;
                }
                heads.push(head);
                tails.push(tail);
                zero.push(z);
            }
            let mut connect = vec![false; nodes.len()];
            for (i, n) in nodes.iter().enumerate() {
                if let Some(p) = n.parent {
                    if !n.has_loc && !zero[p] && vec_eq(nodes[p].rest_tail_local.unwrap(), n.rest_head_local) {
                        connect[i] = true;
                        heads[i] = tails[p];
                    }
                }
            }
            // Bone rest matrices (armature space, BVH axes).
            let arm: Vec<DMat4> = (0..nodes.len())
                .map(|i| {
                    let nor = normalize_v3(sub3(tails[i], heads[i]));
                    let r = m3_to_d(&vec_roll_to_mat3_normalized(nor));
                    DMat4::from_cols(r.x_axis.extend(0.0), r.y_axis.extend(0.0), r.z_axis.extend(0.0), dv(heads[i]).extend(1.0))
                })
                .collect();
            let num_frame = {
                let n0 = nodes.first().map(|n| n.anim_data.len()).unwrap_or(0);
                if n0 > 1 { n0 - 1 } else { n0 }
            };
            let scene_fps = fps as f64 / fps_base as f64;
            let time: Vec<f32> = (0..num_frame)
                .map(|i| {
                    if i == 0 {
                        frame_start as f64 as f32
                    } else if use_fps_scale {
                        (frame_start as f64 + i as f64 * (fps as f64 * frame_time)) as f32
                    } else {
                        (frame_start as f64 + i as f64) as f32
                    }
                })
                .collect();
            let _ = scene_fps;
            out.push(OutNode {
                name: bvh_name.clone(),
                parent: None,
                rest: DMat4::IDENTITY,
                loc_keys: vec![],
                rot_keys: vec![],
                extras: json!({"hcsmith_armature": {"fps": fps, "fps_base": fps_base, "frame_start": opt.scene_frame_start, "frame_end": frame_end, "source": "bvh"}}),
            });
            for (i, n) in nodes.iter().enumerate() {
                let rotation_mode = if opt.rotate_mode == "QUATERNION" { "QUATERNION".to_string() } else { rotmode_native(n.rot_order_str)? };
                let a = arm[i];
                let base = match n.parent {
                    Some(p) => arm[p].inverse() * a,
                    None => gm * a,
                };
                let rb = DMat3::from_mat4(a);
                // bone_rest_matrix_inv: float32 like mathutils.
                let rbi = d_to_m3(&rb.inverse());
                let rbi_d = m3_to_d(&rbi);
                let rb32 = d_to_m3(&rb);
                let rb_d = m3_to_d(&rb32);
                let mut loc_keys = Vec::new();
                let mut rot_keys = Vec::new();
                let eul_mode = rotmode_from_name(&reversed(n.rot_order_str)).unwrap();
                let pose_mode = rotmode_from_name(&rotation_mode).unwrap();
                let mut prev_euler = [0f32; 3];
                // The F-curve key values (float32) of each frame.
                let mut loc_vals: Vec<Vec<f32>> = Vec::new();
                let mut rot_vals: Vec<Vec<f32>> = Vec::new();
                for f in 0..num_frame {
                    let ad = *n.anim_data.get(f + 1).ok_or_else(|| "list index out of range".to_string())?;
                    if n.has_loc {
                        let v = sub3([ad[0] as f32, ad[1] as f32, ad[2] as f32], n.rest_head_local);
                        let l = rbi_d * dv(v);
                        loc_vals.push(vec![l.x as f32, l.y as f32, l.z as f32]);
                    }
                    if n.has_rot {
                        let e = m3_to_d(&eulo_to_mat3([ad[3] as f32, ad[4] as f32, ad[5] as f32], eul_mode));
                        let mut m = d_to_m3(&(rbi_d * e * rb_d));
                        // normalize_m3 of Matrix.to_quaternion (mat4_to_quat) and Matrix.to_euler.
                        for c in m.iter_mut() {
                            *c = normalize_v3(*c);
                        }
                        if pose_mode == 0 {
                            rot_vals.push(mat3_normalized_to_quat(&m).to_vec());
                        } else {
                            let eul = mat3_normalized_to_compatible_eulo(prev_euler, pose_mode, &m);
                            prev_euler = eul;
                            rot_vals.push(eul.to_vec());
                        }
                    }
                }
                // Sample times: the keys, and each integer frame when keys are between frames.
                let mut samples: Vec<f32> = time.clone();
                if time.iter().any(|t| t.fract() != 0.0) && !time.is_empty() {
                    let (t0, t1) = (time[0], *time.last().unwrap());
                    let mut fr = t0.ceil() as i64;
                    while (fr as f32) <= t1 {
                        samples.push(fr as f32);
                        fr += 1;
                    }
                    samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
                    samples.dedup();
                }
                let connected = connect[i];
                for &t in &samples {
                    // BKE_pchan_to_mat4 with the evaluated F-curves.
                    let mut chan = DMat4::IDENTITY;
                    if n.has_loc && !connected {
                        let l = fcurve_eval(&time, &loc_vals, t);
                        chan.w_axis = DVec3::new(l[0] as f64, l[1] as f64, l[2] as f64).extend(1.0);
                    }
                    if n.has_rot {
                        let v = fcurve_eval(&time, &rot_vals, t);
                        let r = if pose_mode == 0 { quat_to_mat3(normalize_qt([v[0], v[1], v[2], v[3]])) } else { eulo_to_mat3([v[0], v[1], v[2]], pose_mode) };
                        let r = m3_to_d(&r);
                        chan.x_axis = r.x_axis.extend(0.0);
                        chan.y_axis = r.y_axis.extend(0.0);
                        chan.z_axis = r.z_axis.extend(0.0);
                    }
                    let local = base * chan;
                    if n.has_loc {
                        loc_keys.push((t, local));
                    }
                    if n.has_rot {
                        rot_keys.push((t, local));
                    }
                }
                let tail_len = length(sub3(tails[i], heads[i]));
                out.push(OutNode {
                    name: bnames[i].clone(),
                    parent: Some(n.parent.map(|p| p + 1).unwrap_or(0)),
                    rest: base,
                    loc_keys,
                    rot_keys,
                    extras: json!({"hcsmith_bone": {"length": tail_len, "use_connect": connect[i], "rotation_mode": rotation_mode, "bvh_name": n.name}}),
                });
            }
            armature = Some(0);
        }
        Target::Object => {
            // bvh_node_dict2objects: empties with delta transforms, no axis conversion.
            for n in nodes {
                let eul_mode = rotmode_from_name(&reversed(n.rot_order_str)).unwrap();
                let rest_t = DMat4::from_translation(dv(n.rest_head_local));
                let mut loc_keys = Vec::new();
                let mut rot_keys = Vec::new();
                let mut first = None;
                for (f, ad) in n.anim_data.iter().enumerate() {
                    let fr = (frame_start as i64 + f as i64) as f32;
                    let mut m = DMat4::IDENTITY;
                    if n.has_loc {
                        let d = sub3([ad[0] as f32, ad[1] as f32, ad[2] as f32], n.rest_head_world);
                        m.w_axis = (dv(add3(n.rest_head_local, d))).extend(1.0);
                    } else {
                        m.w_axis = dv(n.rest_head_local).extend(1.0);
                    }
                    if n.has_rot {
                        let e = m3_to_d(&eulo_to_mat3([ad[3] as f32, ad[4] as f32, ad[5] as f32], eul_mode));
                        m.x_axis = e.x_axis.extend(0.0);
                        m.y_axis = e.y_axis.extend(0.0);
                        m.z_axis = e.z_axis.extend(0.0);
                    }
                    if first.is_none() {
                        first = Some(m);
                    }
                    if n.has_loc {
                        loc_keys.push((fr, m));
                    }
                    if n.has_rot {
                        rot_keys.push((fr, m));
                    }
                }
                out.push(OutNode {
                    name: n.name.clone(),
                    parent: n.parent,
                    rest: first.unwrap_or(rest_t),
                    loc_keys,
                    rot_keys,
                    extras: json!({"hcsmith_bvh_empty": {"rotation_mode": reversed(n.rot_order_str)}}),
                });
            }
            for (i, n) in nodes.iter().enumerate() {
                if n.children.is_empty() {
                    let t = sub3(n.rest_tail_world.unwrap(), n.rest_head_world);
                    out.push(OutNode { name: format!("{}_end", n.name), parent: Some(i), rest: DMat4::from_translation(dv(t)), loc_keys: vec![], rot_keys: vec![], extras: Value::Null });
                }
            }
            // Object names are unique in bpy.data: a second "_end" name gets ".001".
            let mut used = std::collections::HashSet::new();
            for o in out.iter_mut() {
                let mut nm = o.name.clone();
                let mut k = 1;
                while used.contains(&nm) {
                    nm = format!("{}.{k:03}", o.name);
                    k += 1;
                }
                used.insert(nm.clone());
                o.name = nm;
            }
            armature = None;
        }
    }
    let scene = build_scene(&out, &bvh_name, fps as f64 / fps_base as f64)?;
    let _ = opt.use_cyclic;
    Ok(BvhImport { name: bvh_name, warnings, scene_fps: fps, scene_fps_base: fps_base, scene_frame_end: frame_end, armature, scene })
}

/// Blender Z-up matrix to glTF TRS (translation, rotation xyzw).
fn zup_to_gltf_trs(m: &DMat4) -> ([f64; 3], [f64; 4]) {
    let r = DMat3::from_mat4(*m);
    let q = DQuat::from_mat3(&r).normalize();
    let t = m.w_axis;
    ([t.x, t.z, -t.y], [q.x, q.z, -q.y, q.w])
}

fn build_scene(out: &[OutNode], anim_name: &str, fps: f64) -> Result<Scene, String> {
    let mut scene = Scene::new();
    let mut nodes_json: Vec<Value> = Vec::new();
    for o in out {
        let (t, r) = zup_to_gltf_trs(&o.rest);
        let mut n = json!({"name": o.name, "translation": t, "rotation": r});
        if !o.extras.is_null() {
            n["extras"] = o.extras.clone();
        }
        nodes_json.push(n);
    }
    for (i, o) in out.iter().enumerate() {
        if let Some(p) = o.parent {
            let c = nodes_json[p].as_object_mut().unwrap().entry("children").or_insert_with(|| json!([]));
            c.as_array_mut().unwrap().push(json!(i));
        }
    }
    let roots: Vec<usize> = out.iter().enumerate().filter(|(_, o)| o.parent.is_none()).map(|(i, _)| i).collect();
    *scene.array_mut("nodes") = nodes_json;
    scene.array_mut("scenes")[0]["nodes"] = json!(roots);
    let mut channels = Vec::new();
    let mut samplers = Vec::new();
    let mut inputs: HashMap<Vec<u32>, usize> = HashMap::new();
    for (i, o) in out.iter().enumerate() {
        for (path, keys) in [("translation", &o.loc_keys), ("rotation", &o.rot_keys)] {
            if keys.is_empty() {
                continue;
            }
            let times: Vec<f32> = keys.iter().map(|(f, _)| (*f as f64 / fps) as f32).collect();
            let key: Vec<u32> = times.iter().map(|t| t.to_bits()).collect();
            let input = match inputs.get(&key) {
                Some(&a) => a,
                None => {
                    let mut acc = Accessor::from_f32(FLOAT, 1, false, &times);
                    let (mn, mx) = acc.compute_min_max();
                    acc.min = Some(mn);
                    acc.max = Some(mx);
                    let a = scene.add_accessor(acc);
                    inputs.insert(key, a);
                    a
                }
            };
            let mut vals: Vec<f32> = Vec::new();
            let mut prev: Option<[f64; 4]> = None;
            for (_, m) in keys {
                let (t, mut r) = zup_to_gltf_trs(m);
                if path == "translation" {
                    vals.extend(t.iter().map(|&x| x as f32));
                } else {
                    // Keep the quaternion on the side of the previous key (shortest path).
                    if let Some(p) = prev {
                        if p[0] * r[0] + p[1] * r[1] + p[2] * r[2] + p[3] * r[3] < 0.0 {
                            r = [-r[0], -r[1], -r[2], -r[3]];
                        }
                    }
                    prev = Some(r);
                    vals.extend(r.iter().map(|&x| x as f32));
                }
            }
            let comps = if path == "translation" { 3 } else { 4 };
            let output = scene.add_accessor(Accessor::from_f32(FLOAT, comps, false, &vals));
            samplers.push(json!({"input": input, "output": output, "interpolation": "LINEAR"}));
            channels.push(json!({"sampler": samplers.len() - 1, "target": {"node": i, "path": path}}));
        }
    }
    if !channels.is_empty() {
        scene.array_mut("animations").push(json!({"name": anim_name, "channels": channels, "samplers": samplers}));
    }
    Ok(scene)
}

// ---------------------------------------------------------------------------------------------
// glTF animation sampling.

fn zup_local(scene: &Scene, i: usize, trs: Option<&NodeTrs>) -> DMat4 {
    let (t, r, s) = match trs {
        Some(x) => (x.t, x.r, x.s),
        None => node_trs(scene, i),
    };
    // glTF to Blender Z-up: location (x, -z, y), quaternion (w, x, -z, y), scale (x, z, y).
    let tz = DVec3::new(t.x, -t.z, t.y);
    let qz = DQuat::from_xyzw(r.x, -r.z, r.y, r.w).normalize();
    let sz = DVec3::new(s.x, s.z, s.y);
    DMat4::from_scale_rotation_translation(sz, qz, tz)
}

#[derive(Clone, Copy)]
struct NodeTrs {
    t: DVec3,
    r: DQuat,
    s: DVec3,
}

fn node_trs(scene: &Scene, i: usize) -> (DVec3, DQuat, DVec3) {
    let n = &scene.nodes()[i];
    if n.get("matrix").is_some() {
        let (s, r, t) = scene.node_local(i).to_scale_rotation_translation();
        return (t, r, s);
    }
    let v = |k: &str, d: [f64; 4], len: usize| -> [f64; 4] {
        let mut o = d;
        if let Some(a) = n.get(k).and_then(|v| v.as_array()) {
            for j in 0..len.min(a.len()) {
                o[j] = a[j].as_f64().unwrap_or(d[j]);
            }
        }
        o
    };
    let t = v("translation", [0.0; 4], 3);
    let r = v("rotation", [0.0, 0.0, 0.0, 1.0], 4);
    let s = v("scale", [1.0, 1.0, 1.0, 0.0], 3);
    (DVec3::new(t[0], t[1], t[2]), DQuat::from_xyzw(r[0], r[1], r[2], r[3]), DVec3::new(s[0], s[1], s[2]))
}

/// The sampled TRS of the nodes that an animation moves, at time `t` (seconds, float32 like
/// the key times).
fn sample_animation(scene: &Scene, anim: usize, t: f32) -> HashMap<usize, NodeTrs> {
    let mut res: HashMap<usize, NodeTrs> = HashMap::new();
    let Some(a) = scene.animations().get(anim) else { return res };
    let samplers = a.get("samplers").and_then(|v| v.as_array()).cloned().unwrap_or_default();
    for ch in a.get("channels").and_then(|v| v.as_array()).into_iter().flatten() {
        let Some(node) = ch.get("target").and_then(|t| t.get("node")).and_then(|v| v.as_u64()) else { continue };
        let node = node as usize;
        let path = ch.get("target").and_then(|t| t.get("path")).and_then(|v| v.as_str()).unwrap_or("");
        let Some(s) = ch.get("sampler").and_then(|v| v.as_u64()).and_then(|k| samplers.get(k as usize)) else { continue };
        let (Some(ia), Some(oa)) = (s.get("input").and_then(|v| v.as_u64()), s.get("output").and_then(|v| v.as_u64())) else { continue };
        let (Some(inp), Some(outp)) = (scene.data.accessors.get(ia as usize), scene.data.accessors.get(oa as usize)) else { continue };
        let times = inp.to_f32();
        let vals = outp.to_f32();
        let interp = s.get("interpolation").and_then(|v| v.as_str()).unwrap_or("LINEAR");
        let comps = match path {
            "translation" | "scale" => 3,
            "rotation" => 4,
            _ => continue,
        };
        let n = times.len();
        if n == 0 {
            continue;
        }
        let cubic = interp == "CUBICSPLINE";
        let val = |k: usize| -> Vec<f64> {
            let base = if cubic { (k * 3 + 1) * comps } else { k * comps };
            (0..comps).map(|c| vals.get(base + c).copied().unwrap_or(0.0) as f64).collect()
        };
        let v: Vec<f64> = if t.is_nan() || t <= times[0] {
            val(0)
        } else if t >= times[n - 1] {
            val(n - 1)
        } else {
            let k = times.partition_point(|&x| x <= t) - 1;
            if times[k] == t || interp == "STEP" {
                val(k)
            } else {
                let (t0, t1) = (times[k] as f64, times[k + 1] as f64);
                let u = (t as f64 - t0) / (t1 - t0);
                let (a, b) = (val(k), val(k + 1));
                if cubic {
                    let dt = t1 - t0;
                    let tan = |kk: usize, which: usize| -> Vec<f64> { (0..comps).map(|c| vals.get((kk * 3 + which) * comps + c).copied().unwrap_or(0.0) as f64 * dt).collect() };
                    let (b0, a1) = (tan(k, 2), tan(k + 1, 0));
                    let (u2, u3) = (u * u, u * u * u);
                    let mut r: Vec<f64> = (0..comps).map(|c| (2.0 * u3 - 3.0 * u2 + 1.0) * a[c] + (u3 - 2.0 * u2 + u) * b0[c] + (-2.0 * u3 + 3.0 * u2) * b[c] + (u3 - u2) * a1[c]).collect();
                    if comps == 4 {
                        let l = r.iter().map(|x| x * x).sum::<f64>().sqrt();
                        r.iter_mut().for_each(|x| *x /= l);
                    }
                    r
                } else if comps == 4 {
                    let qa = DQuat::from_xyzw(a[0], a[1], a[2], a[3]);
                    let qb = DQuat::from_xyzw(b[0], b[1], b[2], b[3]);
                    let q = qa.slerp(qb, u);
                    vec![q.x, q.y, q.z, q.w]
                } else {
                    (0..comps).map(|c| a[c] + (b[c] - a[c]) * u).collect()
                }
            }
        };
        let e = res.entry(node).or_insert_with(|| {
            let (t, r, s) = node_trs(scene, node);
            NodeTrs { t, r, s }
        });
        match path {
            "translation" => e.t = DVec3::new(v[0], v[1], v[2]),
            "rotation" => e.r = DQuat::from_xyzw(v[0], v[1], v[2], v[3]),
            _ => e.s = DVec3::new(v[0], v[1], v[2]),
        }
    }
    res
}

/// World matrices (Blender Z-up) of all nodes at time `t` of animation `anim` (None: rest).
pub fn world_matrices_zup(scene: &Scene, anim: Option<usize>, t: f32) -> Vec<DMat4> {
    let sampled = anim.map(|a| sample_animation(scene, a, t)).unwrap_or_default();
    let parents = scene.parents();
    let n = scene.nodes().len();
    let mut w: Vec<Option<DMat4>> = vec![None; n];
    fn get(i: usize, scene: &Scene, parents: &[Option<usize>], s: &HashMap<usize, NodeTrs>, w: &mut Vec<Option<DMat4>>, depth: usize) -> DMat4 {
        if let Some(m) = w[i] {
            return m;
        }
        let local = zup_local(scene, i, s.get(&i));
        let m = match parents[i] {
            Some(p) if depth < 1000 => get(p, scene, parents, s, w, depth + 1) * local,
            _ => local,
        };
        w[i] = Some(m);
        m
    }
    (0..n).map(|i| get(i, scene, &parents, &sampled, &mut w, 0)).collect()
}

/// The first animation that moves one of `nodes`.
pub fn animation_of(scene: &Scene, nodes: &[usize]) -> Option<usize> {
    scene.animations().iter().position(|a| {
        a.get("channels").and_then(|v| v.as_array()).into_iter().flatten().any(|c| c.get("target").and_then(|t| t.get("node")).and_then(|v| v.as_u64()).map(|n| nodes.contains(&(n as usize))).unwrap_or(false))
    })
}

/// Time (float32 seconds) of a frame.
pub fn frame_time_f32(frame: f64, fps: f64) -> f32 {
    ((frame as f32) as f64 / fps) as f32
}

// ---------------------------------------------------------------------------------------------
// Export.

#[derive(Clone, Debug)]
pub struct BvhExportOptions {
    pub global_scale: f32,
    pub frame_start: i32,
    pub frame_end: i32,
    pub rotate_mode: String,
    pub root_transform_only: bool,
    pub sort_children_by_names: bool,
}

impl Default for BvhExportOptions {
    fn default() -> Self {
        BvhExportOptions { global_scale: 1.0, frame_start: 0, frame_end: 0, rotate_mode: "NATIVE".into(), root_transform_only: false, sort_children_by_names: false }
    }
}

/// Python `"%.6f" % x`.
fn f6(x: f64) -> String {
    if x.is_nan() {
        return "nan".into();
    }
    if x.is_infinite() {
        return if x < 0.0 { "-inf".into() } else { "inf".into() };
    }
    let s = format!("{x:.6}");
    if x.is_sign_negative() && !s.starts_with('-') {
        format!("-{s}")
    } else {
        s
    }
}

fn ensure_rot_order(s: &str) -> String {
    let mut c: Vec<char> = s.chars().collect();
    c.sort();
    if s.len() == 3 && c == ['X', 'Y', 'Z'] {
        s.to_string()
    } else {
        "XYZ".into()
    }
}

struct ExBone {
    name: String,
    node: usize,
    parent: Option<usize>,
    head: [f32; 3],
    tail: [f32; 3],
    rest_arm: DMat4,
    use_connect: bool,
    rotation_mode: String,
}

/// `write_armature`: `root` is the armature node; its descendants are the bones.
pub fn export_bvh(scene: &Scene, root: usize, path: &Path, opt: &BvhExportOptions) -> Result<Vec<String>, String> {
    let warnings = Vec::new();
    let nodes = scene.nodes();
    let child_list = |i: usize| -> Vec<usize> { nodes[i].get("children").and_then(|v| v.as_array()).into_iter().flatten().filter_map(|v| v.as_u64()).map(|v| v as usize).filter(|&v| v < nodes.len()).collect() };
    let arm_extras = nodes[root].get("extras").and_then(|e| e.get("hcsmith_armature")).cloned().unwrap_or(Value::Null);
    let fps = arm_extras.get("fps").and_then(|v| v.as_i64()).unwrap_or(24) as f64;
    let fps_base = arm_extras.get("fps_base").and_then(|v| v.as_f64()).unwrap_or(1.0) as f32 as f64;
    // Bones: depth-first creation order under the armature node.
    let mut bones: Vec<ExBone> = Vec::new();
    let rest_w = world_matrices_zup(scene, None, 0.0);
    let root_inv = rest_w[root].inverse();
    fn walk(i: usize, parent: Option<usize>, child_list: &dyn Fn(usize) -> Vec<usize>, out: &mut Vec<(usize, Option<usize>)>) {
        let me = out.len();
        out.push((i, parent));
        for c in child_list(i) {
            walk(c, Some(me), child_list, out);
        }
    }
    let mut order = Vec::new();
    for c in child_list(root) {
        walk(c, None, &child_list, &mut order);
    }
    for &(n, parent) in &order {
        let a = root_inv * rest_w[n];
        let ex = nodes[n].get("extras").and_then(|e| e.get("hcsmith_bone")).cloned().unwrap_or(Value::Null);
        let len = ex.get("length").and_then(|v| v.as_f64()).unwrap_or(1.0);
        let head = a.w_axis.truncate();
        let y = a.y_axis.truncate().normalize_or_zero();
        let tail = head + y * len;
        bones.push(ExBone {
            name: scene.node_name(n),
            node: n,
            parent,
            head: [head.x as f32, head.y as f32, head.z as f32],
            tail: [tail.x as f32, tail.y as f32, tail.z as f32],
            rest_arm: a,
            use_connect: ex.get("use_connect").and_then(|v| v.as_bool()).unwrap_or(false),
            rotation_mode: ex.get("rotation_mode").and_then(|v| v.as_str()).unwrap_or("QUATERNION").to_string(),
        });
    }
    let (frame_start, frame_end) = if opt.frame_start == 0 && opt.frame_end == 0 {
        (arm_extras.get("frame_start").and_then(|v| v.as_i64()).unwrap_or(1) as i32, arm_extras.get("frame_end").and_then(|v| v.as_i64()).unwrap_or(250) as i32)
    } else {
        (opt.frame_start, opt.frame_end)
    };
    let gs = opt.global_scale;
    let rot_str = |b: &ExBone| -> String { if opt.rotate_mode == "NATIVE" { ensure_rot_order(&b.rotation_mode) } else { opt.rotate_mode.clone() } };
    // children: None -> roots, in bone order (optionally sorted by name).
    let mut children: Vec<Vec<usize>> = vec![vec![]; bones.len()];
    let mut roots: Vec<usize> = vec![];
    for (i, b) in bones.iter().enumerate() {
        match b.parent {
            Some(p) => children[p].push(i),
            None => roots.push(i),
        }
    }
    if opt.sort_children_by_names {
        for c in children.iter_mut() {
            c.sort_by(|a, b| bones[*a].name.cmp(&bones[*b].name));
        }
        roots.sort_by(|a, b| bones[*a].name.cmp(&bones[*b].name));
    }
    let mut o = String::new();
    o.push_str("HIERARCHY\n");
    let mut serialized: Vec<usize> = Vec::new();
    fn write_rec(i: usize, indent: usize, bones: &[ExBone], children: &[Vec<usize>], o: &mut String, serialized: &mut Vec<usize>, gs: f32, rot_str: &dyn Fn(&ExBone) -> String, root_only: bool) {
        let b = &bones[i];
        let ind = "\t".repeat(indent);
        let rs = rot_str(b);
        let mut loc = b.head;
        if let Some(p) = b.parent {
            loc = sub3(loc, bones[p].head);
        }
        o.push_str(&format!("{ind}{} {}\n", if indent > 0 { "JOINT" } else { "ROOT" }, b.name));
        o.push_str(&format!("{ind}{{\n"));
        let l = mul3(loc, gs);
        o.push_str(&format!("{ind}\tOFFSET {} {} {}\n", f6(l[0] as f64), f6(l[1] as f64), f6(l[2] as f64)));
        let rc: Vec<char> = rs.chars().collect();
        if (b.use_connect || root_only) && b.parent.is_some() {
            o.push_str(&format!("{ind}\tCHANNELS 3 {}rotation {}rotation {}rotation\n", rc[0], rc[1], rc[2]));
        } else {
            o.push_str(&format!("{ind}\tCHANNELS 6 Xposition Yposition Zposition {}rotation {}rotation {}rotation\n", rc[0], rc[1], rc[2]));
        }
        if !children[i].is_empty() {
            for &c in &children[i] {
                serialized.push(c);
                write_rec(c, indent + 1, bones, children, o, serialized, gs, rot_str, root_only);
            }
        } else {
            o.push_str(&format!("{ind}\tEnd Site\n"));
            o.push_str(&format!("{ind}\t{{\n"));
            let l = mul3(sub3(b.tail, b.head), gs);
            o.push_str(&format!("{ind}\t\tOFFSET {} {} {}\n", f6(l[0] as f64), f6(l[1] as f64), f6(l[2] as f64)));
            o.push_str(&format!("{ind}\t}}\n"));
        }
        o.push_str(&format!("{ind}}}\n"));
    }
    if roots.len() == 1 {
        serialized.push(roots[0]);
        write_rec(roots[0], 0, &bones, &children, &mut o, &mut serialized, gs, &rot_str, opt.root_transform_only);
    } else {
        let mut k = 0;
        let mut key = format!("__{k}");
        while bones.iter().any(|b| b.name == key) {
            k += 1;
            key = format!("__{k}");
        }
        o.push_str(&format!("ROOT {key}\n{{\n\tOFFSET 0.0 0.0 0.0\n\tCHANNELS 0\n"));
        for &r in &roots {
            serialized.push(r);
            write_rec(r, 1, &bones, &children, &mut o, &mut serialized, gs, &rot_str, opt.root_transform_only);
        }
        o.push_str("}\n");
    }
    o.push_str("MOTION\n");
    o.push_str(&format!("Frames: {}\n", frame_end - frame_start + 1));
    o.push_str(&format!("Frame Time: {}\n", f6(1.0 / (fps / fps_base))));
    let bone_nodes: Vec<usize> = bones.iter().map(|b| b.node).collect();
    let anim = animation_of(scene, &bone_nodes);
    let scene_fps = fps / fps_base;
    let mut prev: Vec<[f32; 3]> = vec![[0.0; 3]; bones.len()];
    for frame in frame_start..=frame_end {
        let t = frame_time_f32(frame as f64, scene_fps);
        let w = world_matrices_zup(scene, anim, t);
        let rinv = w[root].inverse();
        let pose: Vec<DMat4> = bones.iter().map(|b| rinv * w[b.node]).collect();
        for &i in &serialized {
            let b = &bones[i];
            let h = dv(b.head);
            let trans = DMat4::from_translation(h);
            let itrans = DMat4::from_translation(-h);
            let (mat_final, loc) = match b.parent {
                Some(p) => {
                    let m = itrans * (bones[p].rest_arm * pose[p].inverse() * pose[i] * b.rest_arm.inverse()) * trans;
                    let l = m.w_axis.truncate() + (h - dv(bones[p].head));
                    (m, l)
                }
                None => {
                    let m = itrans * (pose[i] * b.rest_arm.inverse()) * trans;
                    (m, m.w_axis.truncate() + h)
                }
            };
            let rs = rot_str(b);
            let rev = reversed(&rs);
            let mode = rotmode_from_name(&rev).unwrap_or(1);
            let mut m3: M3 = [[0.0; 3]; 3];
            for c in 0..3 {
                let col = normalize_v3([mat_final.col(c)[0] as f32, mat_final.col(c)[1] as f32, mat_final.col(c)[2] as f32]);
                m3[c] = col;
            }
            let rot = mat3_normalized_to_compatible_eulo(prev[i], mode, &m3);
            let skip_position = (b.use_connect || opt.root_transform_only) && b.parent.is_some();
            if !skip_position {
                let l = mul3([loc.x as f32, loc.y as f32, loc.z as f32], gs);
                o.push_str(&format!("{} {} {} ", f6(l[0] as f64), f6(l[1] as f64), f6(l[2] as f64)));
            }
            let order: Vec<usize> = rs.chars().map(|c| (c as u8 - b'X') as usize).collect();
            o.push_str(&format!("{} {} {} ", f6((rot[order[0]] as f64).to_degrees()), f6((rot[order[1]] as f64).to_degrees()), f6((rot[order[2]] as f64).to_degrees())));
            prev[i] = rot;
        }
        o.push('\n');
    }
    std::fs::write(path, o).map_err(|e| format!("{e}: '{}'", path.display()))?;
    Ok(warnings)
}

#[cfg(test)]
mod tests {
    use super::*;

    const SIMPLE: &str = "HIERARCHY\nROOT Hips\n{\n\tOFFSET 0 0 0\n\tCHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation\n\tJOINT Spine\n\t{\n\t\tOFFSET 0 10 0\n\t\tCHANNELS 3 Zrotation Xrotation Yrotation\n\t\tEnd Site\n\t\t{\n\t\t\tOFFSET 0 5 0\n\t\t}\n\t}\n}\nMOTION\nFrames: 2\nFrame Time: 0.033333\n0 1 2 0 0 0 0 0 0\n1 2 3 10 20 30 40 50 60\n";

    #[test]
    fn parse_simple() {
        let d = read_bvh(SIMPLE, 1.0).unwrap();
        assert_eq!(d.nodes.len(), 2);
        assert_eq!(d.nodes[0].rot_order_str, "ZXY");
        assert_eq!(d.nodes[1].rest_head_world, [0.0, 10.0, 0.0]);
        assert_eq!(d.nodes[1].rest_tail_world, Some([0.0, 15.0, 0.0]));
        assert_eq!(d.nodes[0].anim_data.len(), 3);
        assert_eq!(d.frame_count, Some(2));
        assert!((d.frame_time.unwrap() - 0.033333).abs() < 1e-12);
    }

    #[test]
    fn not_bvh() {
        assert_eq!(read_bvh("foo\nbar\n", 1.0).unwrap_err(), "This is not a BVH file");
    }

    #[test]
    fn roundtrip_matrices() {
        let dir = std::env::temp_dir().join(format!("hcsmith_bvh_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("simple.bvh");
        std::fs::write(&p, SIMPLE).unwrap();
        let a = import_bvh(&p, &BvhImportOptions::default()).unwrap();
        let q = dir.join("out.bvh");
        let eo = BvhExportOptions { frame_start: 1, frame_end: 2, ..Default::default() };
        export_bvh(&a.scene, 0, &q, &eo).unwrap();
        // The exporter writes armature space (Z-up): import it again without axis conversion.
        let b = import_bvh(&q, &BvhImportOptions { axis_forward: 1, axis_up: 2, ..Default::default() }).unwrap();
        for f in 1..=2 {
            let t = frame_time_f32(f as f64, 24.0);
            let wa = world_matrices_zup(&a.scene, Some(0), t);
            let wb = world_matrices_zup(&b.scene, Some(0), t);
            for (x, y) in wa.iter().zip(&wb) {
                // Heads and bone axes are equal (the roll can change, like in Blender).
                let d = (x.w_axis - y.w_axis).abs().max_element().max((x.y_axis - y.y_axis).abs().max_element());
                assert!(d < 1e-4, "frame {f}: {d}");
            }
        }
        // Spine: the Z-up world head at frame 1 is the BVH (0, 11, 2) mapped to (0, -2, 11).
        let w = world_matrices_zup(&a.scene, Some(0), frame_time_f32(1.0, 24.0));
        let h = w[2].w_axis;
        assert!((h.x - 0.0).abs() < 1e-5 && (h.y + 2.0).abs() < 1e-5 && (h.z - 11.0).abs() < 1e-5, "{h:?}");
        std::fs::remove_dir_all(&dir).ok();
    }
}
