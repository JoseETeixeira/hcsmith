//! Foot lock on the game rig: two-bone leg IK that holds each planted foot on its contact point.
//!
//! `solve_two_bone_ik` is a port of motionbricks/animation/ik.py (MotionBricks v0.2.0):
//!   SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//!   SPDX-License-Identifier: Apache-2.0
//!   Derived from Daniel Holden's ik_two_bone implementation in controller.cpp
//!   (https://github.com/orangeduck/Motion-Matching, MIT, Copyright (c) 2021 Daniel Holden).
//! The lock logic (planted runs, horizontal correction, keys) is hcsmith code: the official code uses the IK
//! only for target pose pins.

use crate::rig::{SomaRig, m4_to_tf, rotation_between};
use std::ops::Mul;
use crate::xf::{self, Q, Tf, V3};
use hcsmith_core::armature::amath::{invert_m4, mul_m4};
use hcsmith_core::armature::pose::{mat_pose_to_bone, pchan_apply_mat4};
use hcsmith_core::armature::{self, PoseValues};
use hcsmith_core::bmath::M4;

const EPSILON: f32 = 1e-3;
/// Contact value (model output, 0..1) above which a heel or toe is planted.
pub const CONTACT_ON: f32 = 0.5;

fn dot(a: V3, b: V3) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// ik.py `solve_two_bone_ik`: world transforms of the chain start, middle and tip after the solve.
#[allow(clippy::too_many_arguments)]
pub fn solve_two_bone_ik(weight: f32, a_parent: Tf, a_w: Tf, b_w: Tf, c_w: Tf, t_w: Tf, use_hint: bool, hint: V3) -> (Tf, Tf, Tf) {
    let w = weight.clamp(0.0, 1.0);
    let (a, b, c) = (a_w.p, b_w.p, c_w.p);
    let t = xf::lerp(c, t_w.p, w);
    let l_ab = xf::length(xf::sub(b, a));
    let l_cb = xf::length(xf::sub(b, c));
    let l_at = xf::length(xf::sub(t, a)).clamp(EPSILON, l_ab + l_cb - EPSILON);
    let rot_axis = xf::normalize(if use_hint { xf::cross(xf::sub(c, a), xf::sub(hint, a)) } else { xf::cross(xf::sub(c, a), xf::sub(b, a)) });
    let ac_ab_0 = dot(rot_axis, xf::cross(xf::sub(c, a), xf::sub(b, a))).atan2(dot(xf::sub(c, a), xf::sub(b, a)));
    let ba_bc_0 = dot(rot_axis, xf::cross(xf::sub(a, b), xf::sub(c, b))).atan2(dot(xf::sub(a, b), xf::sub(c, b)));
    let ac_ab_1 = ((l_ab * l_ab + l_at * l_at - l_cb * l_cb) / (2.0 * l_ab * l_at)).clamp(-1.0, 1.0).acos();
    let ba_bc_1 = ((l_ab * l_ab + l_cb * l_cb - l_at * l_at) / (2.0 * l_ab * l_cb)).clamp(-1.0, 1.0).acos();
    let rot_a_local = Q::from_axis_angle(a_w.q.rotate_inv(rot_axis), ac_ab_1 - ac_ab_0);
    let rot_b_local = Q::from_axis_angle(b_w.q.rotate_inv(rot_axis), ba_bc_1 - ba_bc_0);
    let mut a_local = a_parent.inverse().mul(a_w).mul(Tf::new([0.0; 3], rot_a_local));
    let mut a_world = a_parent.mul(a_local);
    let ac_local = a_world.q.rotate_inv(xf::sub(c, a));
    let at_local = a_world.q.rotate_inv(xf::sub(t, a));
    a_local = a_local.mul(Tf::new([0.0; 3], rotation_between(xf::normalize(ac_local), xf::normalize(at_local))));
    a_world = a_parent.mul(a_local);
    let b_local = a_w.inverse().mul(b_w).mul(Tf::new([0.0; 3], rot_b_local));
    let b_world = a_world.mul(b_local);
    let c_world = b_world.mul(b_w.inverse().mul(c_w));
    (
        Tf::new(a_world.p, a_world.q.normalize()),
        Tf::new(b_world.p, b_world.q.normalize()),
        Tf::new(c_world.p, c_world.q.normalize().slerp(t_w.q, w).normalize()),
    )
}

/// Sets the world rotation and position of game bone `k` (the other bones keep their channels).
fn set_world(rig: &SomaRig, pose: &mut PoseValues, k: usize, new_w: Tf) {
    let world = rig.game_world_mats(pose);
    let old = m4_to_tf(&world[k]);
    let d = new_w.q.mul(old.q.inverse()).normalize();
    let m = world[k];
    let mut nm: M4 = m;
    for c in 0..3 {
        let v = d.rotate([m[c][0], m[c][1], m[c][2]]);
        nm[c] = [v[0], v[1], v[2], 0.0];
    }
    nm[3] = [new_w.p[0], new_w.p[1], new_w.p[2], 1.0];
    let arm_m = mul_m4(&invert_m4(&rig.game_world).0, &nm);
    let rest = rig.game.rest_bones();
    let mats = armature::evaluate(&rig.game, pose);
    let basis = mat_pose_to_bone(&rest, k, &mats, &arm_m);
    let old_bp = pose.bones[k];
    let mut bp = pchan_apply_mat4(&basis, &old_bp, false);
    bp.location = old_bp.location;
    bp.scale = old_bp.scale;
    pose.bones[k] = bp;
}

/// One leg of the game rig: thigh, calf, foot and toe bones.
struct Leg {
    thigh: usize,
    calf: usize,
    foot: usize,
    toe: Option<usize>,
    /// Contact columns (heel, toe) in the model contact output.
    cols: (usize, usize),
}

/// Lock result of one leg.
#[derive(Default, Debug)]
pub struct LegReport {
    pub runs: usize,
    /// Slides between two keys that became a step.
    pub steps: usize,
    pub locked_frames: usize,
    pub max_shift_m: f32,
}

const MIN_RUN: usize = 2;
/// Shortest free gap (frames) for a foot that travels more than 5 cm between two runs.
const MIN_GAP: usize = 8;
/// A lock holds only while the ankle target is within this part of the leg length from the hip.
const REACH: f32 = 0.97;
/// Two keys in one planted run with feet further apart than this: the foot is not locked between them.
const KEY_FOOT_GAP_M: f32 = 0.05;

fn smoothstep(u: f32) -> f32 {
    let u = u.clamp(0.0, 1.0);
    u * u * (3.0 - 2.0 * u)
}

/// Foot lock of the output frames `poses` (game rig).
/// 1. Planted frames of a leg: a model contact (heel or toe) is on, or the
///    foot or the toe is within 0.03 x height of its lowest point (the foot_skate rule). Runs are split at the key
///    frames (`key_frames`, 0-based in `poses`).
/// 2. Pivot per planted frame: the toe when the heel is up (heel-off), else the heel (the foot bone head).
/// 3. In a run the ankle gets a horizontal correction that cancels the motion of the pivot, frame by frame, so the
///    pivot stays; the correction is continuous when the pivot changes. A run that starts at a key (or has no key)
///    starts with no correction; a run that ends at a key is solved backward from it; a run between two keys gets a
///    linear term so that both keys stay. If the key feet are more than 5 cm apart, the model slides the foot
///    from key to key: the slide becomes a step (hold key A, lift in a sine arc over a short window at the middle
///    of the model slide while the foot moves and turns to key B, hold key B). The step windows of the two legs do
///    not overlap if the runs have room.
/// 4. Between runs and at keys outside runs (no correction), the correction changes smoothly over the free frames.
///    If the foot travels more than 5 cm in a free gap, it also lifts in a sine arc above the foot_skate band.
///
/// The leg IK moves the ankle; the height and the rotation of the foot stay as the model made them.
pub fn lock_feet(rig: &SomaRig, poses: &mut [PoseValues], contacts: &[[f32; 4]], key_frames: &[usize]) -> Result<[LegReport; 2], String> {
    let g = |s: &str| rig.map.iter().find(|(a, _)| a == s).and_then(|(_, b)| rig.game.bone(b));
    let mut legs = vec![];
    for (side, cols) in [("Left", (0, 1)), ("Right", (2, 3))] {
        let (Some(thigh), Some(calf), Some(foot)) = (g(&format!("{side}Leg")), g(&format!("{side}Shin")), g(&format!("{side}Foot"))) else {
            return Err(format!("foot_lock: the {side} leg is not mapped (thigh, shin, foot)"));
        };
        legs.push(Leg { thigh, calf, foot, toe: g(&format!("{side}ToeBase")), cols });
    }
    let (lt, rt) = (legs[0].thigh, legs[1].thigh);
    let n = poses.len();
    let rest: Vec<Tf> = rig.game_world_mats(&PoseValues::rest(&rig.game)).iter().map(m4_to_tf).collect();
    let zmin = rest.iter().map(|t| t.p[2]).fold(f32::INFINITY, f32::min);
    let height = (rest.iter().map(|t| t.p[2]).fold(f32::NEG_INFINITY, f32::max) - zmin).max(1e-3);
    let band = 0.03 * height;
    let anim: Vec<Vec<Tf>> = poses.iter().map(|p| rig.game_world_mats(p).iter().map(m4_to_tf).collect()).collect();
    let mut reports = [LegReport::default(), LegReport::default()];
    let mut windows: Vec<(usize, usize)> = vec![];
    for (li, leg) in legs.iter().enumerate() {
        let bottom = |m: usize| anim.iter().map(|w| w[m].p[2]).fold(f32::INFINITY, f32::min);
        let (hb, tb) = (bottom(leg.foot), leg.toe.map(bottom).unwrap_or(0.0));
        let heel_low = |f: usize| contacts[f][leg.cols.0] > CONTACT_ON || anim[f][leg.foot].p[2] <= hb + band;
        let toe_low = |f: usize| leg.toe.is_some_and(|t| contacts[f][leg.cols.1] > CONTACT_ON || anim[f][t].p[2] <= tb + band);
        // Pivot per frame: None = free.
        let pivot: Vec<Option<usize>> = (0..n)
            .map(|f| {
                let heel_up = leg.toe.is_some_and(|t| anim[f][leg.foot].p[2] - hb > anim[f][t].p[2] - tb + 0.02);
                match (heel_low(f), toe_low(f)) {
                    (_, true) if heel_up => leg.toe,
                    (true, _) => Some(leg.foot),
                    (false, true) => leg.toe,
                    _ => None,
                }
            })
            .collect();
        let xy = |f: usize, m: usize| [anim[f][m].p[0], anim[f][m].p[1]];
        let leg_len = xf::length(xf::sub(rest[leg.calf].p, rest[leg.thigh].p)) + xf::length(xf::sub(rest[leg.foot].p, rest[leg.calf].p));
        // Runs, split at keys.
        let mut parts: Vec<(usize, usize)> = vec![];
        let mut f = 0;
        while f < n {
            if pivot[f].is_some() {
                let s = f;
                while f + 1 < n && pivot[f + 1].is_some() {
                    f += 1;
                }
                let mut a = s;
                for &k in key_frames.iter().filter(|&&k| k > s && k < f) {
                    parts.push((a, k));
                    a = k;
                }
                parts.push((a, f));
            }
            f += 1;
        }
        parts.retain(|(a, b)| b + 1 - a >= MIN_RUN);
        // Per frame: (position correction xyz, foot world rotation for a step).
        let mut off: Vec<Option<([f32; 3], Option<Q>)>> = vec![None; n];
        for &(a, b) in &parts {
            let (ka, kb) = (key_frames.contains(&a), key_frames.contains(&b));
            let mut o = vec![[0f32; 2]; b + 1 - a];
            if kb && !ka {
                // Backward from the key at the end.
                for f in (a..b).rev() {
                    let p = pivot[f + 1].unwrap();
                    let (p1, p0) = (xy(f + 1, p), xy(f, p));
                    o[f - a] = [o[f + 1 - a][0] + p1[0] - p0[0], o[f + 1 - a][1] + p1[1] - p0[1]];
                }
            } else {
                for f in a + 1..=b {
                    let p = pivot[f].unwrap();
                    let (p1, p0) = (xy(f, p), xy(f - 1, p));
                    o[f - a] = [o[f - 1 - a][0] - (p1[0] - p0[0]), o[f - 1 - a][1] - (p1[1] - p0[1])];
                }
                if ka && kb {
                    let e = o[b - a];
                    if e[0].hypot(e[1]) > KEY_FOOT_GAP_M && b - a >= 6 {
                        // A step from key A to key B.
                        let (fa, fb) = (anim[a][leg.foot], anim[b][leg.foot]);
                        let travel: Vec<f32> = (a..=b)
                            .scan(0f32, |acc, f| {
                                if f > a {
                                    *acc += xf::length(xf::sub(anim[f][leg.foot].p, anim[f - 1][leg.foot].p));
                                }
                                Some(*acc)
                            })
                            .collect();
                        let total = *travel.last().unwrap();
                        let mid = a + travel.iter().position(|&t| t >= 0.5 * total).unwrap_or((b - a) / 2);
                        let hw = ((b - a) / 5).clamp(3, 6);
                        let fit = |c: usize| (c.saturating_sub(hw).max(a + 1), (c + hw).min(b - 1));
                        let mut w = fit(mid.clamp(a + 1 + hw, (b - 1).saturating_sub(hw).max(a + 1 + hw)));
                        for &(s0, e0) in &windows {
                            if w.0 <= e0 && s0 <= w.1 {
                                if e0 + 1 + 2 * hw < b {
                                    w = fit(e0 + 1 + hw);
                                } else if s0 > a + 1 + 2 * hw {
                                    w = fit(s0 - 1 - hw);
                                }
                            }
                        }
                        windows.push(w);
                        let lift = 2.0 * band;
                        for f in a..=b {
                            let u = if f < w.0 { 0.0 } else if f > w.1 { 1.0 } else { (f - w.0) as f32 / (w.1 - w.0).max(1) as f32 };
                            let su = smoothstep(u);
                            let mut p = xf::lerp(fa.p, fb.p, su);
                            p[2] += lift * (std::f32::consts::PI * u).sin();
                            let q = fa.q.slerp(if fa.q.x * fb.q.x + fa.q.y * fb.q.y + fa.q.z * fb.q.z + fa.q.w * fb.q.w < 0.0 { Q::new(-fb.q.x, -fb.q.y, -fb.q.z, -fb.q.w) } else { fb.q }, su).normalize();
                            off[f] = Some((xf::sub(p, anim[f][leg.foot].p), Some(q)));
                        }
                        reports[li].runs += 1;
                        reports[li].steps += 1;
                        continue;
                    }
                    for f in a..=b {
                        let u = (f - a) as f32 / (b - a).max(1) as f32;
                        o[f - a] = [o[f - a][0] - e[0] * u, o[f - a][1] - e[1] * u];
                    }
                }
            }
            // Reach: the lock ends where the ankle target is further from the hip than REACH x the leg length (a
            // straight leg cannot hold the foot; the foot steps from there).
            let reach_ok = |f: usize| {
                let t = xf::add(anim[f][leg.foot].p, [o[f - a][0], o[f - a][1], 0.0]);
                xf::length(xf::sub(t, anim[f][leg.thigh].p)) <= REACH * leg_len
            };
            let (mut a2, mut b2) = (a, b);
            if kb && !ka {
                while a2 < b2 && !(a2..=b2).all(&reach_ok) {
                    a2 += 1;
                }
            } else {
                while b2 > a2 && !(a2..=b2).all(&reach_ok) {
                    b2 -= 1;
                }
            }
            if !(a2..=b2).all(&reach_ok) || b2 + 1 - a2 < MIN_RUN {
                continue;
            }
            for f in a2..=b2 {
                off[f] = Some(([o[f - a][0], o[f - a][1], 0.0], None));
            }
            reports[li].runs += 1;
        }
        reports[li].locked_frames = off.iter().filter(|o| o.is_some()).count();
        for &k in key_frames {
            if k < n && off[k].is_none() {
                off[k] = Some(([0.0; 3], None));
            }
        }
        // A free gap where the foot travels more than 5 cm gets at least MIN_GAP frames: plain run frames next to
        // it become free (not keys, not step frames), so the swing is not too fast.
        let removable = |off: &[Option<([f32; 3], Option<Q>)>], f: usize| off[f].is_some_and(|o| o.1.is_none()) && !key_frames.contains(&f);
        let anchors: Vec<usize> = (0..n).filter(|&f| off[f].is_some()).collect();
        let mut widen: Vec<usize> = vec![];
        for w in anchors.windows(2) {
            let (p, q) = (w[0], w[1]);
            if q == p + 1 || q - p >= MIN_GAP {
                continue;
            }
            let (sp, sq) = (xf::add(anim[p][leg.foot].p, off[p].unwrap().0), xf::add(anim[q][leg.foot].p, off[q].unwrap().0));
            if (sq[0] - sp[0]).hypot(sq[1] - sp[1]) <= KEY_FOOT_GAP_M {
                continue;
            }
            let need = MIN_GAP - (q - p);
            let (mut lo, mut hi) = (p, q);
            for i in 0..need {
                if i % 2 == 0 && lo > 0 && removable(&off, lo) && !widen.contains(&lo) {
                    widen.push(lo);
                    lo -= 1;
                } else if hi < n - 1 && removable(&off, hi) {
                    widen.push(hi);
                    hi += 1;
                } else if lo > 0 && removable(&off, lo) && !widen.contains(&lo) {
                    widen.push(lo);
                    lo -= 1;
                }
            }
        }
        for f in widen {
            off[f] = None;
        }
        let anchors: Vec<usize> = (0..n).filter(|&f| off[f].is_some()).collect();
        for f in 0..n {
            let (o, rot) = match off[f] {
                Some(o) => o,
                None => {
                    let prev = anchors.iter().rev().find(|&&x| x < f).copied();
                    let next = anchors.iter().find(|&&x| x > f).copied();
                    let o = match (prev, next) {
                        (Some(p), Some(q)) => {
                            let (op, oq) = (off[p].unwrap().0, off[q].unwrap().0);
                            let u = (f - p) as f32 / (q - p) as f32;
                            let mut o = xf::lerp(op, oq, smoothstep(u));
                            // Swing lift: a free gap with more than 5 cm of horizontal travel clears the
                            // foot_skate band (a sine arc), so the foot steps and does not slide.
                            let (sp, sq) = (xf::add(anim[p][leg.foot].p, op), xf::add(anim[q][leg.foot].p, oq));
                            if (sq[0] - sp[0]).hypot(sq[1] - sp[1]) > KEY_FOOT_GAP_M {
                                let low = (p..=q).map(|g| anim[g][leg.foot].p[2]).fold(f32::INFINITY, f32::min);
                                let lift = (hb + 2.0 * band - low).max(0.0);
                                o[2] += lift * (std::f32::consts::PI * u).sin();
                            }
                            o
                        }
                        (Some(p), None) => off[p].unwrap().0,
                        (None, Some(q)) => off[q].unwrap().0,
                        (None, None) => [0.0; 3],
                    };
                    (o, None)
                }
            };
            let a = anim[f][leg.foot];
            let q = rot.unwrap_or(a.q);
            if xf::length(o) < 1e-5 && crate::rig::quat_angle_deg(q.inverse().mul(a.q)) < 1e-4 {
                continue;
            }
            apply(rig, &mut poses[f], leg, lt, rt, Tf::new(xf::add(a.p, o), q));
            let after = m4_to_tf(&rig.game_world_mats(&poses[f])[leg.foot]).p;
            reports[li].max_shift_m = reports[li].max_shift_m.max(xf::length(xf::sub(after, a.p)));
        }
    }
    Ok(reports)
}

/// Contact stage result of one leg.
#[derive(Default, Debug)]
pub struct ContactReport {
    pub ground_runs: usize,
    pub plants: usize,
    pub steps: usize,
    /// Step windows (first and last frame, 0-based) after the separation of the two feet.
    pub step_windows: Vec<[usize; 2]>,
    /// Steps that overlap a swing of the other foot (no room in the part).
    pub overlaps: usize,
    pub changed_frames: usize,
    /// Frames where the leg IK could not reach the target within 1 cm.
    pub reach_misses: usize,
    pub max_shift_m: f32,
    /// (C3) Steps that turn the foot with the signed path yaw, and their yaw (deg).
    pub turn_steps_deg: Vec<f32>,
    /// (C3) Ground runs (first and last frame) and the plants (first frame, last frame, anchor frame).
    pub ground: Vec<[usize; 2]>,
    pub plant_frames: Vec<[usize; 3]>,
}

/// Contact stage (see `contact`): plants from foot height and speed, pinned plants, short lifted steps, step windows
/// of the two feet apart. The leg IK moves the thigh, shin and foot; the key frames are not changed.
pub fn contact_feet(rig: &SomaRig, poses: &mut [PoseValues], key_frames: &[usize], fps: f32, release: usize) -> Result<[ContactReport; 2], String> {
    use crate::contact;
    let g = |s: &str| rig.map.iter().find(|(a, _)| a == s).and_then(|(_, b)| rig.game.bone(b));
    let mut legs = vec![];
    for (side, cols) in [("Left", (0, 1)), ("Right", (2, 3))] {
        let (Some(thigh), Some(calf), Some(foot)) = (g(&format!("{side}Leg")), g(&format!("{side}Shin")), g(&format!("{side}Foot"))) else {
            return Err(format!("contact_stage: the {side} leg is not mapped (thigh, shin, foot)"));
        };
        legs.push(Leg { thigh, calf, foot, toe: g(&format!("{side}ToeBase")), cols });
    }
    let (lt, rt) = (legs[0].thigh, legs[1].thigh);
    let rest: Vec<Tf> = rig.game_world_mats(&PoseValues::rest(&rig.game)).iter().map(m4_to_tf).collect();
    let zmin = rest.iter().map(|t| t.p[2]).fold(f32::INFINITY, f32::min);
    let height = (rest.iter().map(|t| t.p[2]).fold(f32::NEG_INFINITY, f32::max) - zmin).max(1e-3);
    let p = contact::Params { release, ..contact::Params::new(fps, 0.03 * height) };
    let anim: Vec<Vec<Tf>> = poses.iter().map(|x| rig.game_world_mats(x).iter().map(m4_to_tf).collect()).collect();
    let feet: Vec<Vec<Tf>> = legs.iter().map(|l| anim.iter().map(|w| w[l.foot]).collect()).collect();
    let toes: Vec<Option<Vec<f32>>> = legs.iter().map(|l| l.toe.map(|t| anim.iter().map(|w| w[t].p[2]).collect())).collect();
    let tracks: Vec<contact::Track> = (0..2).map(|i| contact::Track { foot: &feet[i], toe_z: toes[i].as_deref() }).collect();
    let mut plans = [contact::plan_leg(&tracks[0], key_frames, &p), contact::plan_leg(&tracks[1], key_frames, &p)];
    contact::separate(&mut plans, &p);
    let mut reports = [ContactReport::default(), ContactReport::default()];
    let orig: Vec<PoseValues> = poses.to_vec();
    for (li, leg) in legs.iter().enumerate() {
        let plan = &plans[li];
        // The toe bone and its children: they hold the anchor toe in a plant (toe_sources).
        let toe_tree: Vec<usize> = leg.toe.map_or(vec![], |t| {
            (0..rig.game.bones.len()).filter(|&b| {
                let mut x = Some(b);
                while let Some(i) = x {
                    if i == t {
                        return true;
                    }
                    x = rig.game.bones[i].parent;
                }
                false
            }).collect()
        });
        let toe_src = contact::toe_sources(poses.len(), key_frames, plan);
        let r = &mut reports[li];
        r.ground_runs = plan.ground.windows(2).filter(|w| !w[0] && w[1]).count() + usize::from(plan.ground.first() == Some(&true));
        r.plants = plan.plants.len();
        r.steps = plan.steps.len();
        r.step_windows = plan.steps.iter().map(|s| [s.w0, s.w1]).collect();
        r.overlaps = plan.steps.iter().filter(|s| s.overlap).count();
        r.turn_steps_deg = plan.steps.iter().filter_map(|s| s.yaw.map(|y| (y.to_degrees() * 10.0).round() / 10.0)).collect();
        r.plant_frames = plan.plants.iter().map(|x| [x.0, x.1, x.4]).collect();
        let mut f = 0;
        while f < plan.ground.len() {
            if plan.ground[f] {
                let s0 = f;
                while f + 1 < plan.ground.len() && plan.ground[f + 1] {
                    f += 1;
                }
                r.ground.push([s0, f]);
            }
            f += 1;
        }
        let targets = contact::render(&tracks[li], key_frames, plan);
        for (f, tgt) in targets.into_iter().enumerate() {
            if let Some((i, j, w)) = toe_src[f]
                && !key_frames.contains(&f)
            {
                for &b in &toe_tree {
                    poses[f].bones[b] = crate::ops::blend_bone(&orig[i].bones[b], &orig[j].bones[b], w);
                }
            }
            let Some(tgt) = tgt else { continue };
            let a = feet[li][f];
            if xf::length(xf::sub(tgt.p, a.p)) < 1e-5 && crate::rig::quat_angle_deg(tgt.q.inverse().mul(a.q)) < 1e-4 {
                continue;
            }
            apply(rig, &mut poses[f], leg, lt, rt, tgt);
            r.changed_frames += 1;
            let after = m4_to_tf(&rig.game_world_mats(&poses[f])[leg.foot]).p;
            if xf::length(xf::sub(after, tgt.p)) > 0.01 {
                r.reach_misses += 1;
            }
            r.max_shift_m = r.max_shift_m.max(xf::length(xf::sub(after, a.p)));
        }
    }
    Ok(reports)
}

/// (C5) Contact-phase timing result of one leg.
#[derive(Default, Debug)]
pub struct RetimeReport {
    pub target_pairs: usize,
    pub pairs_before: usize,
    /// Pairs of the plan (heights sampled at the new source times, before the leg IK).
    pub pairs_planned: usize,
    /// Moves: [first key, last key, source frame, output frame].
    pub moves: Vec<[usize; 4]>,
    pub changed_frames: usize,
    /// Trim: [frame, raise (m)] of the edge frames raised out of the band.
    pub raised_frames: Vec<[f32; 2]>,
    /// Pairs of the final foot motion (after the leg IK and the trim).
    pub pairs_after_trim: usize,
}

/// (C5) Contact-phase timing (see `contact::retime_foot`): each foot gets at least `targets` [left, right]
/// ground-band pairs (foot bone + its lowest descendant, the foot_skate rule) from the reference cadence. The foot
/// world transform of a re-timed frame is the one of its source time (the leg IK moves the thigh, shin and foot), and
/// the bones below the foot take their source-time values. The key frames and the rest of the body do not change.
pub fn retime_feet(rig: &SomaRig, poses: &mut [PoseValues], key_frames: &[usize], targets: [usize; 2], max_rate: f32, fps: f32) -> Result<[RetimeReport; 2], String> {
    let g = |s: &str| rig.map.iter().find(|(a, _)| a == s).and_then(|(_, b)| rig.game.bone(b));
    let nb = rig.game.bones.len();
    let parents: Vec<Option<usize>> = rig.game.bones.iter().map(|b| b.parent).collect();
    let below = |root: usize, i: usize| {
        let mut p = parents[i];
        while let Some(x) = p {
            if x == root {
                return true;
            }
            p = parents[x];
        }
        false
    };
    let mut legs = vec![];
    for (side, cols) in [("Left", (0, 1)), ("Right", (2, 3))] {
        let (Some(thigh), Some(calf), Some(foot)) = (g(&format!("{side}Leg")), g(&format!("{side}Shin")), g(&format!("{side}Foot"))) else {
            return Err(format!("plant_pairs: the {side} leg is not mapped (thigh, shin, foot)"));
        };
        legs.push(Leg { thigh, calf, foot, toe: g(&format!("{side}ToeBase")), cols });
    }
    let (lt, rt) = (legs[0].thigh, legs[1].thigh);
    let rest: Vec<Tf> = rig.game_world_mats(&PoseValues::rest(&rig.game)).iter().map(m4_to_tf).collect();
    let zmin = rest.iter().map(|t| t.p[2]).fold(f32::INFINITY, f32::min);
    let height = (rest.iter().map(|t| t.p[2]).fold(f32::NEG_INFINITY, f32::max) - zmin).max(1e-3);
    let band = 0.03 * height;
    let anim: Vec<Vec<Tf>> = poses.iter().map(|x| rig.game_world_mats(x).iter().map(m4_to_tf).collect()).collect();
    let orig: Vec<PoseValues> = poses.to_vec();
    let n = poses.len();
    let mut reports = [RetimeReport::default(), RetimeReport::default()];
    for (li, leg) in legs.iter().enumerate() {
        // Contact bones as motion_check / lib/checks.mjs: the foot and its lowest descendant (rest height).
        let mut low = leg.foot;
        for i in 0..nb {
            if below(leg.foot, i) && rest[i].p[2] < rest[low].p[2] {
                low = i;
            }
        }
        let mut bones = vec![leg.foot];
        if low != leg.foot {
            bones.push(low);
        }
        let hs: Vec<Vec<f32>> = bones.iter().map(|&b| anim.iter().map(|w| w[b].p[2]).collect()).collect();
        // Reach: in a re-timed frame the hip-to-ankle distance stays within the largest one of the leg motion (no
        // straight-knee snap; the pelvis is not re-timed).
        let reach = anim.iter().map(|w| xf::length(xf::sub(w[leg.foot].p, w[leg.thigh].p))).fold(0f32, f32::max);
        let foot_at = |x: f32| {
            let i = (x.floor() as usize).min(n - 1);
            let j = (i + 1).min(n - 1);
            xf::lerp(anim[i][leg.foot].p, anim[j][leg.foot].p, x - i as f32)
        };
        let sub: Vec<usize> = (0..nb).filter(|&i| below(leg.foot, i)).collect();
        // The leg bones whose joint_step and joint_noise the re-time and the trim must not make worse.
        let mut checked = vec![leg.thigh, leg.calf, leg.foot];
        checked.extend(sub.iter().copied());
        // Re-timed frame `f` (source time `x`) of `pose`: the foot at its source-time transform (leg IK), the bones
        // below the foot at their source-time values.
        let retime_frame = |pose: &mut PoseValues, x: f32| {
            let i = (x.floor() as usize).min(n - 1);
            let j = (i + 1).min(n - 1);
            let w = x - i as f32;
            let (a, b) = (anim[i][leg.foot], anim[j][leg.foot]);
            let bq = if a.q.x * b.q.x + a.q.y * b.q.y + a.q.z * b.q.z + a.q.w * b.q.w < 0.0 { Q::new(-b.q.x, -b.q.y, -b.q.z, -b.q.w) } else { b.q };
            let tgt = Tf::new(xf::lerp(a.p, b.p, w), a.q.slerp(bq, w).normalize());
            for &s in &sub {
                pose.bones[s] = crate::ops::blend_bone(&orig[i].bones[s], &orig[j].bones[s], w);
            }
            apply(rig, pose, leg, lt, rt, tgt);
        };
        // A changed window must not add reversal events (the joint_noise rule) on the leg bones, and its largest
        // joint_step stays under max(the window before, 25 deg).
        let not_worse = |before: &[PoseValues], after: &[PoseValues]| {
            let (e0, s0) = leg_quality(rig, before, &checked);
            let (e1, s1) = leg_quality(rig, after, &checked);
            e1.iter().zip(&e0).all(|(a, b)| a <= b) && s1 <= s0.max(25.0)
        };
        let feasible = |g: &[f32], k0: usize, k1: usize| {
            if !(k0..=k1).all(|f| xf::length(xf::sub(foot_at(g[f]), anim[f][leg.thigh].p)) <= reach + 1e-4) {
                return false;
            }
            let (a, b) = (k0.saturating_sub(1), (k1 + 1).min(n - 1));
            let mut win: Vec<PoseValues> = orig[a..=b].to_vec();
            for f in k0..=k1 {
                if (g[f] - f as f32).abs() >= 1e-5 && !key_frames.contains(&f) {
                    retime_frame(&mut win[f - a], g[f]);
                }
            }
            not_worse(&orig[a..=b], &win)
        };
        let rt_plan = crate::contact::retime_foot(&hs, band, key_frames, targets[li], max_rate, &feasible);
        let r = &mut reports[li];
        r.target_pairs = targets[li];
        r.pairs_before = rt_plan.pairs_before;
        r.pairs_planned = rt_plan.pairs_after;
        r.moves = rt_plan.moves.iter().map(|m| [m.k0, m.k1, m.b_old, m.b_new]).collect();
        for f in 0..n {
            let x = rt_plan.g[f];
            if (x - f as f32).abs() < 1e-5 || key_frames.contains(&f) {
                continue;
            }
            retime_frame(&mut poses[f], x);
            r.changed_frames += 1;
        }
        // A foot with more pairs than the reference: trim the sliding edge frames out of the band (raise the foot).
        let now: Vec<Vec<Tf>> = poses.iter().map(|x| rig.game_world_mats(x).iter().map(m4_to_tf).collect()).collect();
        let hs: Vec<Vec<f32>> = bones.iter().map(|&b| now.iter().map(|w| w[b].p[2]).collect()).collect();
        let xy: Vec<Vec<[f32; 2]>> = bones.iter().map(|&b| now.iter().map(|w| [w[b].p[0], w[b].p[1]]).collect()).collect();
        let timed: Vec<PoseValues> = poses.to_vec();
        let raise_frame = |pose: &mut PoseValues, f: usize, z: f32| {
            let a = now[f][leg.foot];
            apply(rig, pose, leg, lt, rt, Tf::new([a.p[0], a.p[1], a.p[2] + z], a.q));
        };
        let trim_ok = |raise: &[f32], f: usize, z: f32| {
            let (a, b) = (f.saturating_sub(2), (f + 2).min(n - 1));
            let mut win: Vec<PoseValues> = timed[a..=b].to_vec();
            for g in a..=b {
                let zz = if g == f { z } else { raise[g] };
                if zz > 0.0 && !key_frames.contains(&g) {
                    raise_frame(&mut win[g - a], g, zz);
                }
            }
            not_worse(&timed[a..=b], &win)
        };
        let raise = crate::contact::trim_foot(&hs, &xy, band, key_frames, targets[li], fps, &trim_ok);
        for (f, &z) in raise.iter().enumerate() {
            if z <= 0.0 || key_frames.contains(&f) {
                continue;
            }
            raise_frame(&mut poses[f], f, z);
            r.raised_frames.push([f as f32, (z * 1000.0).round() / 1000.0]);
            r.changed_frames += 1;
        }
        r.pairs_after_trim = {
            let fin: Vec<Vec<Tf>> = poses.iter().map(|x| rig.game_world_mats(x).iter().map(m4_to_tf).collect()).collect();
            let hs: Vec<Vec<f32>> = bones.iter().map(|&b| fin.iter().map(|w| w[b].p[2]).collect()).collect();
            let bots: Vec<f32> = hs.iter().map(|h| h.iter().copied().fold(f32::INFINITY, f32::min)).collect();
            let ident: Vec<f32> = (0..n).map(|f| f as f32).collect();
            crate::contact::band_pairs(&hs, &bots, band, &ident, 0, n - 1)
        };
    }
    Ok(reports)
}

/// (C5) Reversal events per bone (the joint_noise rule: steps over 3 deg each way, across under half of their sum)
/// and the largest step (deg) of the local rotations of `bones` over the frames of `poses`.
fn leg_quality(rig: &SomaRig, poses: &[PoseValues], bones: &[usize]) -> (Vec<usize>, f32) {
    let wt: Vec<Vec<Tf>> = poses.iter().map(|x| rig.game_world_mats(x).iter().map(m4_to_tf).collect()).collect();
    let local = |f: usize, b: usize| match rig.game.bones[b].parent {
        Some(p) => wt[f][p].q.inverse().mul(wt[f][b].q).normalize(),
        None => wt[f][b].q,
    };
    let ang = |a: Q, b: Q| crate::rig::quat_angle_deg(b.inverse().mul(a));
    let (mut events, mut step) = (vec![0usize; bones.len()], 0f32);
    for (k, &b) in bones.iter().enumerate() {
        for f in 1..poses.len() {
            let s1 = ang(local(f - 1, b), local(f, b));
            step = step.max(s1);
            if f + 1 < poses.len() {
                let s2 = ang(local(f, b), local(f + 1, b));
                let across = ang(local(f - 1, b), local(f + 1, b));
                if s1 > 3.0 && s2 > 3.0 && across < 0.5 * (s1 + s2) {
                    events[k] += 1;
                }
            }
        }
    }
    (events, step)
}

/// Moves the leg so that the foot (ankle) reaches `target.p` with the world rotation `target.q`.
fn apply(rig: &SomaRig, pose: &mut PoseValues, leg: &Leg, lt: usize, rt: usize, target: Tf) {
    let wt: Vec<Tf> = rig.game_world_mats(pose).iter().map(m4_to_tf).collect();
    let foot = wt[leg.foot];
    let parent = rig.game.bones[leg.thigh].parent.map(|x| wt[x]).unwrap_or(xf::TI);
    // Knee hint: forward of the hips (up x right), so that the knee bends forward.
    let right = xf::sub(wt[rt].p, wt[lt].p);
    let fwd = xf::normalize(xf::cross([0.0, 0.0, 1.0], right));
    let hint = xf::add(wt[leg.calf].p, xf::scale(fwd, 0.25));
    let (a, b, c) = solve_two_bone_ik(1.0, parent, wt[leg.thigh], wt[leg.calf], foot, target, true, hint);
    set_world(rig, pose, leg.thigh, a);
    set_world(rig, pose, leg.calf, b);
    set_world(rig, pose, leg.foot, c);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn two_bone_ik_reaches_the_target_and_keeps_the_lengths() {
        // A bent leg (a straight leg is shortened by the ik.py reach clamp of 1 mm, also at weight 0).
        let a = Tf::new([0.0, 0.0, 1.0], xf::QI);
        let b = Tf::new([0.0, -0.15, 0.576], xf::QI);
        let c = Tf::new([0.0, 0.0, 0.15], xf::QI);
        let (lab, lbc) = (xf::length(xf::sub(b.p, a.p)), xf::length(xf::sub(c.p, b.p)));
        let t = Tf::new([0.0, -0.2, 0.25], Q::from_axis_angle([0.0, 0.0, 1.0], 0.3));
        let hint = [0.0, -0.5, 0.55]; // the knee bends toward -Y (forward)
        let (ra, rb, rc) = solve_two_bone_ik(1.0, xf::TI, a, b, c, t, true, hint);
        assert!(xf::length(xf::sub(rc.p, t.p)) < 1e-4, "tip {:?}", rc.p);
        assert!((xf::length(xf::sub(rb.p, ra.p)) - lab).abs() < 1e-4);
        assert!((xf::length(xf::sub(rc.p, rb.p)) - lbc).abs() < 1e-4);
        assert!(rb.p[1] < -0.05, "the knee must bend toward the hint: {:?}", rb.p);
        assert!(crate::rig::quat_angle_deg(rc.q.inverse().mul(t.q)) < 1e-2);
        // Weight 0 keeps the input pose.
        let (_, _, rc0) = solve_two_bone_ik(0.0, xf::TI, a, b, c, t, true, hint);
        assert!(xf::length(xf::sub(rc0.p, c.p)) < 1e-5);
    }

    #[test]
    fn smoothstep_ends() {
        assert_eq!(smoothstep(0.0), 0.0);
        assert_eq!(smoothstep(1.0), 1.0);
        assert!((smoothstep(0.5) - 0.5).abs() < 1e-6);
    }
}
