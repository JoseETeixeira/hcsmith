//! SOMA retarget for game rigs: game pose -> SOMA pose (model input) -> game pose (model output).
//!
//! It uses the M5 armature and retarget API of hcsmith-core (`Armature`, `map_pose_world`, the world-rest
//! rule). The SOMA skeleton becomes an hcsmith `Armature` whose bone frames are the SOMA joint frames.
//!
//! Spaces: the game world is Blender space (Z-up, metres). The SOMA armature object sits in the game world:
//! a turn about Z so that its rest faces like the game rest (`yaw_deg`), and a move so that its rest hips
//! are above the game rest hips. SOMA poses for the model (`soma::generate`) have their root in the game
//! world (the runtime space); `MODEL_TO_RUNTIME` maps the Y-up model space to it.
//!
//! Rest match (`rest_match`): before the SOMA armature is made, each mapped SOMA limb joint turns (swing
//! only) so that the direction to its next mapped joint is the direction of the game rest. Then the game
//! rest pose maps to a SOMA pose with the same limb directions (an A-pose stays an A-pose).

use crate::soma::{self, Skeleton};
use crate::xf::{Q, Tf, V3};
use hcsmith_core::action::retarget::{map_pose_world, map_pose_world_on};
use hcsmith_core::armature::amath::{invert_m4, mul_m4, mul_m4_v3};
use hcsmith_core::armature::bone::{mat3_vec_to_roll, vec_roll_to_mat3};
use hcsmith_core::armature::pose::{mat_pose_to_bone, parent_transform_apply, parent_transform_of, pchan_apply_mat4, pchan_to_mat4};
use hcsmith_core::armature::{self, Armature, Bone, BonePose, InheritScale, NodeMap, PoseValues};
use hcsmith_core::bmath::{M3, M4};
use std::ops::Mul;
use std::sync::OnceLock;

const SKELETON_JSON: &str = include_str!("soma_skeleton.json");

/// The SOMA skeleton (77 joints, model space Y-up, metres): `soma_base_skel_minimal_no_root.usd`.
pub fn soma_skeleton() -> &'static Skeleton {
    static SK: OnceLock<Skeleton> = OnceLock::new();
    SK.get_or_init(|| {
        let v: serde_json::Value = serde_json::from_str(SKELETON_JSON).expect("soma_skeleton.json");
        let names = v["names"].as_array().unwrap().iter().map(|x| x.as_str().unwrap().to_string()).collect();
        let parents = v["parents"].as_array().unwrap().iter().map(|x| x.as_i64().unwrap() as i32).collect();
        let reference = v["reference"]
            .as_array()
            .unwrap()
            .iter()
            .map(|r| {
                let f: Vec<f32> = r.as_array().unwrap().iter().map(|x| x.as_f64().unwrap() as f32).collect();
                Tf::from7(&f)
            })
            .collect();
        Skeleton { names, parents, reference }
    })
}

/// Y-up model space to the Z-up runtime space: +90 degrees about X (`SpaceConverter(MUJOCO)`).
pub fn model_to_runtime() -> Tf {
    Tf::new([0.0; 3], Q::from_axis_angle([1.0, 0.0, 0.0], 90f32.to_radians()))
}

// ---- matrix <-> transform ----

pub fn tf_to_m4(t: Tf) -> M4 {
    let c0 = t.q.rotate([1.0, 0.0, 0.0]);
    let c1 = t.q.rotate([0.0, 1.0, 0.0]);
    let c2 = t.q.rotate([0.0, 0.0, 1.0]);
    [[c0[0], c0[1], c0[2], 0.0], [c1[0], c1[1], c1[2], 0.0], [c2[0], c2[1], c2[2], 0.0], [t.p[0], t.p[1], t.p[2], 1.0]]
}

fn ncol(m: &M4, c: usize) -> V3 {
    let v = [m[c][0], m[c][1], m[c][2]];
    let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if l > 0.0 { [v[0] / l, v[1] / l, v[2] / l] } else { v }
}

pub fn m4_to_tf(m: &M4) -> Tf {
    Tf::new([m[3][0], m[3][1], m[3][2]], Q::from_cols(ncol(m, 0), ncol(m, 1), ncol(m, 2)))
}

fn rot_m3(q: Q) -> M3 {
    [q.rotate([1.0, 0.0, 0.0]), q.rotate([0.0, 1.0, 0.0]), q.rotate([0.0, 0.0, 1.0])]
}

/// Shortest rotation from unit vector a to unit vector b.
pub(crate) fn rotation_between(a: V3, b: V3) -> Q {
    let d = a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    if d < -0.999_999 {
        let axis = if a[0].abs() < 0.9 { crate::xf::cross(a, [1.0, 0.0, 0.0]) } else { crate::xf::cross(a, [0.0, 1.0, 0.0]) };
        return Q::from_axis_angle(crate::xf::normalize(axis), std::f32::consts::PI);
    }
    let c = crate::xf::cross(a, b);
    Q::new(c[0], c[1], c[2], 1.0 + d).normalize()
}

pub fn quat_angle_deg(q: Q) -> f32 {
    let v = (q.x * q.x + q.y * q.y + q.z * q.z).sqrt();
    2.0 * v.atan2(q.w.abs()).to_degrees()
}

// ---- bone maps ----

/// (SOMA joint, Bip01 suffix) for 3ds Max Biped rigs (DK player, game humanoids).
const BIP01: [(&str, &str); 22] = [
    ("Hips", "Bip01_Pelvis"),
    ("Spine1", "Bip01_Spine"),
    ("Chest", "Bip01_Spine1"),
    ("Neck1", "Bip01_Neck"),
    ("Head", "Bip01_Head"),
    ("LeftShoulder", "Bip01_L_Clavicle"),
    ("LeftArm", "Bip01_L_UpperArm"),
    ("LeftForeArm", "Bip01_L_Forearm"),
    ("LeftHand", "Bip01_L_Hand"),
    ("RightShoulder", "Bip01_R_Clavicle"),
    ("RightArm", "Bip01_R_UpperArm"),
    ("RightForeArm", "Bip01_R_Forearm"),
    ("RightHand", "Bip01_R_Hand"),
    ("LeftLeg", "Bip01_L_Thigh"),
    ("LeftShin", "Bip01_L_Calf"),
    ("LeftFoot", "Bip01_L_Foot"),
    ("LeftToeBase", "Bip01_L_Toe0"),
    ("RightLeg", "Bip01_R_Thigh"),
    ("RightShin", "Bip01_R_Calf"),
    ("RightFoot", "Bip01_R_Foot"),
    ("RightToeBase", "Bip01_R_Toe0"),
    ("Spine2", "Bip01_Spine2"),
];

/// (SOMA joint, Mixamo name). SOMA `LeftLeg` is the thigh; Mixamo `LeftLeg` is the shin.
const MIXAMO: [(&str, &str); 22] = [
    ("Hips", "Hips"),
    ("Spine1", "Spine"),
    ("Spine2", "Spine1"),
    ("Chest", "Spine2"),
    ("Neck1", "Neck"),
    ("Head", "Head"),
    ("LeftShoulder", "LeftShoulder"),
    ("LeftArm", "LeftArm"),
    ("LeftForeArm", "LeftForeArm"),
    ("LeftHand", "LeftHand"),
    ("RightShoulder", "RightShoulder"),
    ("RightArm", "RightArm"),
    ("RightForeArm", "RightForeArm"),
    ("RightHand", "RightHand"),
    ("LeftLeg", "LeftUpLeg"),
    ("LeftShin", "LeftLeg"),
    ("LeftFoot", "LeftFoot"),
    ("LeftToeBase", "LeftToeBase"),
    ("RightLeg", "RightUpLeg"),
    ("RightShin", "RightLeg"),
    ("RightFoot", "RightFoot"),
    ("RightToeBase", "RightToeBase"),
];

/// The joints that a map must contain (heading, legs, root).
pub const REQUIRED: [&str; 9] = ["Hips", "LeftLeg", "RightLeg", "LeftShin", "RightShin", "LeftFoot", "RightFoot", "Spine1", "Head"];

fn find_suffix(arm: &Armature, pat: &str) -> Option<String> {
    arm.bones
        .iter()
        .find(|b| b.name == pat || b.name.ends_with(&format!("_{pat}")) || b.name.ends_with(&format!(":{pat}")))
        .map(|b| b.name.clone())
}

/// The automatic map (SOMA joint, game bone) and the profile name: Bip01 or Mixamo, whichever finds more
/// bones. With Bip01, `Chest` takes `Bip01_Spine2` when the rig has it.
pub fn auto_map(arm: &Armature) -> (Vec<(String, String)>, &'static str) {
    let run = |table: &[(&str, &str)]| -> Vec<(String, String)> {
        table.iter().filter_map(|(s, g)| find_suffix(arm, g).map(|n| (s.to_string(), n))).collect()
    };
    let mut bip = run(&BIP01);
    if bip.iter().any(|(s, _)| s == "Spine2") {
        // Three Biped spine joints: Spine1 <- Spine, Spine2 <- Spine1, Chest <- Spine2.
        let s1 = find_suffix(arm, "Bip01_Spine1").unwrap();
        let s2 = find_suffix(arm, "Bip01_Spine2").unwrap();
        for (s, g) in bip.iter_mut() {
            if s == "Spine2" {
                *g = s1.clone();
            } else if s == "Chest" {
                *g = s2.clone();
            }
        }
    }
    let mix = run(&MIXAMO);
    if mix.len() > bip.len() { (mix, "mixamo") } else { (bip, "bip01") }
}

// ---- the rig ----

/// A game armature bound to the SOMA skeleton.
pub struct SomaRig {
    pub game: Armature,
    pub game_world: M4,
    /// The SOMA armature (rest = matched rest) in its object space; `soma_world` places it in the game world.
    pub soma: Armature,
    pub soma_world: M4,
    pub sk: &'static Skeleton,
    pub binding: soma::Binding,
    /// (SOMA joint, game bone).
    pub map: Vec<(String, String)>,
    pub profile: String,
    /// Root motion scale game -> SOMA (SOMA leg length / game leg length).
    pub scale: f32,
    pub yaw_deg: f32,
    /// (SOMA joint, swing of the rest match in degrees).
    pub rest_match_deg: Vec<(String, f32)>,
    /// The SOMA rest pose (matched) as model input: root in the game world, others local.
    pub rest_locals: Vec<Tf>,
}

fn joint_heading(right: V3, left: V3) -> f32 {
    // Z-up: forward = Z x (right - left).
    let a = [right[0] - left[0], right[1] - left[1]];
    let f = [-a[1], a[0]];
    f[1].atan2(f[0])
}

fn bone_head_world(arm: &Armature, world: &M4, mats: &[M4], name: &str) -> V3 {
    let i = arm.bone(name).unwrap();
    mul_m4_v3(world, [mats[i][3][0], mats[i][3][1], mats[i][3][2]])
}

/// FK of local transforms (root local = world).
fn fk(sk: &Skeleton, locals: &[Tf]) -> Vec<Tf> {
    soma::world_pose(locals, &sk.parents, crate::xf::TI)
}

impl SomaRig {
    /// Bind `game` (object matrix `game_world`). `map`: (SOMA joint, game bone); empty = `auto_map`.
    pub fn new(game: Armature, game_world: M4, map: Vec<(String, String)>, rest_match: bool) -> Result<SomaRig, String> {
        let sk = soma_skeleton();
        let binding = soma::bind(sk)?;
        let (map, profile) = if map.is_empty() {
            let (m, p) = auto_map(&game);
            (m, p.to_string())
        } else {
            (map, "custom".to_string())
        };
        for (s, g) in &map {
            if sk.index(s).is_none() {
                return Err(format!("map: '{s}' is not a SOMA joint. SOMA joints: {}", soma::MODEL_JOINTS.join(", ")));
            }
            if game.bone(g).is_none() {
                return Err(format!("map: the rig has no bone '{g}'"));
            }
        }
        let missing: Vec<&str> = REQUIRED.iter().copied().filter(|r| !map.iter().any(|(s, _)| s == r)).collect();
        if !missing.is_empty() {
            return Err(format!(
                "map: no game bone for SOMA joints {} (profile {profile}). Give `bone_map` {{SOMA joint: game bone}}",
                missing.join(", ")
            ));
        }
        let gmap = |s: &str| map.iter().find(|(a, _)| a == s).map(|(_, g)| g.clone());
        // Game rest heads in the game world.
        let game_rest = armature::evaluate(&game, &PoseValues::rest(&game));
        let ghead = |s: &str| gmap(s).map(|g| bone_head_world(&game, &game_world, &game_rest, &g));
        // SOMA reference in the runtime space (Z-up), as locals: root world, others local.
        let m2r = model_to_runtime();
        let mut locals: Vec<Tf> = sk.reference.clone();
        locals[0] = m2r.mul(sk.reference[0]);
        let w0 = fk(sk, &locals);
        let si = |n: &str| sk.index(n).unwrap();
        // Facing: turn SOMA about Z so that its hip line matches the game hip line.
        let gh = joint_heading(ghead("RightLeg").unwrap(), ghead("LeftLeg").unwrap());
        let sh = joint_heading(w0[si("RightLeg")].p, w0[si("LeftLeg")].p);
        let yaw = gh - sh;
        let yq = Q::from_axis_angle([0.0, 0.0, 1.0], yaw);
        let gh0 = ghead("Hips").unwrap();
        let sh0 = yq.rotate(w0[0].p);
        let soma_obj = Tf::new([gh0[0] - sh0[0], gh0[1] - sh0[1], 0.0], yq);
        let soma_world = tf_to_m4(soma_obj);
        // Rest match in the SOMA object space.
        let mut rest_match_deg = Vec::new();
        if rest_match {
            let mapped: Vec<bool> = sk.names.iter().map(|n| gmap(n).is_some()).collect();
            let children: Vec<Vec<usize>> = (0..sk.len()).map(|j| (0..sk.len()).filter(|&c| sk.parents[c] == j as i32).collect()).collect();
            // Nearest mapped descendants of j.
            let next_mapped = |j: usize| -> Vec<usize> {
                let mut out = vec![];
                let mut stack: Vec<usize> = children[j].clone();
                while let Some(c) = stack.pop() {
                    if mapped[c] {
                        out.push(c);
                    } else {
                        stack.extend(children[c].iter().copied());
                    }
                }
                out
            };
            for j in 1..sk.len() {
                if !mapped[j] {
                    continue;
                }
                let next = next_mapped(j);
                if next.len() != 1 {
                    continue;
                }
                let c = next[0];
                let w = fk(sk, &locals);
                // Directions in the game world.
                let pj = soma_obj.mul(w[j]).p;
                let pc = soma_obj.mul(w[c]).p;
                let v = crate::xf::normalize(crate::xf::sub(pc, pj));
                let (Some(gj), Some(gc)) = (ghead(&sk.names[j]), ghead(&sk.names[c])) else { continue };
                let g = crate::xf::normalize(crate::xf::sub(gc, gj));
                if crate::xf::length(g) == 0.0 || crate::xf::length(v) == 0.0 {
                    continue;
                }
                // World swing q; in the SOMA object space: yq^-1 q yq.
                let q = rotation_between(v, g);
                let qo = yq.inverse().mul(q).mul(yq);
                let parent_w = w[sk.parents[j] as usize];
                let new_world_q = qo.mul(w[j].q);
                locals[j].q = parent_w.q.inverse().mul(new_world_q).normalize();
                rest_match_deg.push((sk.names[j].clone(), quat_angle_deg(q)));
            }
        }
        let rest_w = fk(sk, &locals);
        // The SOMA armature from the matched rest (object space = runtime space before soma_obj).
        let mut bones = Vec::with_capacity(sk.len());
        for j in 0..sk.len() {
            let t = rest_w[j];
            let r = rot_m3(t.q);
            let first_child = (0..sk.len()).find(|&c| sk.parents[c] == j as i32);
            let len = first_child.map(|c| crate::xf::length(crate::xf::sub(rest_w[c].p, t.p))).unwrap_or(0.05).max(0.01);
            let vec = [r[1][0] * len, r[1][1] * len, r[1][2] * len];
            let roll = mat3_vec_to_roll(&r, vec);
            let rr = vec_roll_to_mat3(vec, roll);
            let mut ml: M4 = [[0.0; 4]; 4];
            for c in 0..3 {
                ml[c] = [rr[c][0], rr[c][1], rr[c][2], 0.0];
            }
            ml[3] = [t.p[0], t.p[1], t.p[2], 1.0];
            bones.push(Bone {
                name: sk.names[j].clone(),
                parent: if sk.parents[j] < 0 { None } else { Some(sk.parents[j] as usize) },
                node: usize::MAX,
                head: t.p,
                tail: [t.p[0] + vec[0], t.p[1] + vec[1], t.p[2] + vec[2]],
                roll,
                use_connect: false,
                use_deform: true,
                matrix_local: ml,
                length: len,
                use_inherit_rotation: true,
                use_local_location: true,
                inherit_scale: InheritScale::Full,
            });
        }
        let maps = vec![NodeMap { edit_t: [0.0; 3], edit_r: [1.0, 0.0, 0.0, 0.0], rot_before: [1.0, 0.0, 0.0, 0.0], rot_after: [1.0, 0.0, 0.0, 0.0], rotation_mode: 0 }; sk.len()];
        let soma = Armature { name: "SOMA".into(), node: usize::MAX, bones, maps };
        // Root motion scale: SOMA / game, from the legs (thigh to foot, both sides).
        let leg = |h: &dyn Fn(&str) -> Option<V3>| -> f32 {
            let mut s = 0.0;
            for side in ["Left", "Right"] {
                let a = h(&format!("{side}Leg")).unwrap();
                let b = h(&format!("{side}Shin")).unwrap();
                let c = h(&format!("{side}Foot")).unwrap();
                s += crate::xf::length(crate::xf::sub(b, a)) + crate::xf::length(crate::xf::sub(c, b));
            }
            s
        };
        let sw = |n: &str| Some(soma_obj.mul(rest_w[si(n)]).p);
        let scale = leg(&sw) / leg(&ghead);
        let mut rest_locals = locals.clone();
        rest_locals[0] = soma_obj.mul(rest_w[0]);
        Ok(SomaRig { game, game_world, soma, soma_world, sk, binding, map, profile, scale, yaw_deg: yaw.to_degrees(), rest_match_deg, rest_locals })
    }

    fn pairs_game_to_soma(&self) -> Vec<(String, String)> {
        self.map.iter().map(|(s, g)| (g.clone(), s.clone())).collect()
    }

    /// Game pose -> SOMA locals (root in the game world, other joints local; reference offsets).
    pub fn to_soma(&self, pose: &PoseValues) -> Result<Vec<Tf>, String> {
        let sp = map_pose_world(&self.game, &self.game_world, pose, &self.soma, &self.soma_world, &self.pairs_game_to_soma(), Some(self.scale)).map_err(|e| e.to_string())?;
        let mats = armature::evaluate(&self.soma, &sp);
        let world: Vec<Tf> = mats.iter().map(|m| m4_to_tf(&mul_m4(&self.soma_world, m))).collect();
        let mut locals = Vec::with_capacity(world.len());
        for j in 0..world.len() {
            if self.sk.parents[j] < 0 {
                locals.push(world[j]);
            } else {
                let l = world[self.sk.parents[j] as usize].inverse().mul(world[j]);
                locals.push(Tf::new(self.sk.reference[j].p, l.q.normalize()));
            }
        }
        Ok(locals)
    }

    /// SOMA locals -> game pose. Unmapped game bones keep the channels of `base` (rest if None).
    pub fn to_game(&self, locals: &[Tf], base: Option<&PoseValues>) -> Result<PoseValues, String> {
        let world = fk(self.sk, locals);
        let (inv, _) = invert_m4(&self.soma_world);
        let rest = self.soma.rest_bones();
        let mut sp = PoseValues::rest(&self.soma);
        let mut mats: Vec<M4> = Vec::with_capacity(world.len());
        for j in 0..world.len() {
            let m = mul_m4(&inv, &tf_to_m4(world[j]));
            let basis = mat_pose_to_bone(&rest, j, &mats, &m);
            sp.bones[j] = pchan_apply_mat4(&basis, &BonePose::default(), false);
            let bpt = parent_transform_of(&rest, j, &mats);
            mats.push(parent_transform_apply(&bpt, &pchan_to_mat4(&sp.bones[j], rest[j].use_connect)));
        }
        let pairs: Vec<(String, String)> = self.map.clone();
        map_pose_world_on(&self.soma, &self.soma_world, &sp, &self.game, &self.game_world, &pairs, Some(1.0 / self.scale), base).map_err(|e| e.to_string())
    }

    /// World matrices of the game bones for a pose.
    pub fn game_world_mats(&self, pose: &PoseValues) -> Vec<M4> {
        armature::evaluate_world(&self.game, &self.game_world, pose)
    }

    /// Mapped game bone indices.
    pub fn mapped_game_bones(&self) -> Vec<usize> {
        self.map.iter().filter_map(|(_, g)| self.game.bone(g)).collect()
    }
}

/// Max position error (m) and rotation error (deg) between two sets of world matrices, over `bones`.
pub fn pose_error(a: &[M4], b: &[M4], bones: &[usize]) -> (f32, f32) {
    let mut ep = 0f32;
    let mut er = 0f32;
    for &i in bones {
        let ta = m4_to_tf(&a[i]);
        let tb = m4_to_tf(&b[i]);
        ep = ep.max(crate::xf::length(crate::xf::sub(ta.p, tb.p)));
        er = er.max(quat_angle_deg(ta.q.inverse().mul(tb.q)));
    }
    (ep, er)
}
