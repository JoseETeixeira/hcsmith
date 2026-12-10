//! SOMA pose contract: input encode, output decode and endpoint correction.
//!
//! Port of NVlabs/motionbricks v0.2.0 (Apache-2.0, Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES):
//! `motionbricks/model/soma/kernels.py`, `model/soma/engine.py`, `model/engine.py`, `model/generation.py`,
//! `model/kernels.py`, `model/config.py`, `model/contract.py` and the functions of `utils/pose_utils.py`
//! that they call. The order of the float32 operations follows the Warp kernels.

use crate::runtime::{Feeds, LOCAL_POSE_DIM, Model, OUT_DIM, OUT_FRAMES, Prediction, SLOTS, TOKEN_COUNTS};
use crate::xf::{Q, TI, Tf, V3, cross, lerp, normalize, scale, sub};
use std::ops::Mul;

pub const SAMPLE_RATE: f32 = 30.0;
pub const POSES_PER_TOKEN: usize = 4;
pub const MIN_TOKENS: usize = 6;
pub const MAX_TOKENS: usize = 16;
pub const BOUNDARY_FRAMES: usize = POSES_PER_TOKEN - 1;
pub const MAX_VALID_FRAMES: usize = MAX_TOKENS * POSES_PER_TOKEN - 2 * BOUNDARY_FRAMES;
pub const FOOT_CONTACTS: usize = 4;
pub const DEFAULT_TOKEN_COUNTS: [usize; 7] = [8, 9, 10, 11, 12, 13, 14];

/// The 30 model joints in model order (`soma_n1.json`).
pub const MODEL_JOINTS: [&str; 30] = [
    "Hips", "Spine1", "Spine2", "Chest", "Neck1", "Neck2", "Head", "Jaw", "LeftEye", "RightEye", "LeftShoulder", "LeftArm",
    "LeftForeArm", "LeftHand", "LeftHandThumbEnd", "LeftHandMiddleEnd", "RightShoulder", "RightArm", "RightForeArm", "RightHand",
    "RightHandThumbEnd", "RightHandMiddleEnd", "LeftLeg", "LeftShin", "LeftFoot", "LeftToeBase", "RightLeg", "RightShin",
    "RightFoot", "RightToeBase",
];
const NMJ: usize = MODEL_JOINTS.len();

/// Valid frames for a token count: 4n - 6 (18 .. 58).
pub fn valid_frame_count(tokens: usize) -> usize {
    tokens * POSES_PER_TOKEN - 2 * BOUNDARY_FRAMES
}

/// The skeleton of the poses: joint names, parents (parent before child, root at 0, -1 = none) and the
/// reference local transforms.
#[derive(Clone, Debug)]
pub struct Skeleton {
    pub names: Vec<String>,
    pub parents: Vec<i32>,
    pub reference: Vec<Tf>,
}

impl Skeleton {
    pub fn len(&self) -> usize {
        self.names.len()
    }
    pub fn is_empty(&self) -> bool {
        self.names.is_empty()
    }
    pub fn index(&self, name: &str) -> Option<usize> {
        self.names.iter().position(|n| n == name)
    }
}

/// `MotionBricksInferenceConfig`.
#[derive(Clone, Debug)]
pub struct Config {
    pub allowed_token_counts: Vec<usize>,
    pub correct_generated_diff: bool,
    /// (x, z) in model space; (1, 0) faces +X.
    pub heading_alignment: [f32; 2],
}

impl Default for Config {
    fn default() -> Self {
        Config { allowed_token_counts: DEFAULT_TOKEN_COUNTS.to_vec(), correct_generated_diff: true, heading_alignment: [1.0, 0.0] }
    }
}

impl Config {
    pub fn check(&self) -> Result<(), String> {
        if self.allowed_token_counts.is_empty() {
            return Err("allowed_token_counts cannot be empty".into());
        }
        if self.allowed_token_counts.iter().any(|&c| !(MIN_TOKENS..=MAX_TOKENS).contains(&c)) {
            return Err(format!("allowed token counts must be {MIN_TOKENS} to {MAX_TOKENS}"));
        }
        let [x, z] = self.heading_alignment;
        if !x.is_finite() || !z.is_finite() || (x * x + z * z).sqrt() <= 1e-6 {
            return Err("heading_alignment must be a finite, non-zero direction".into());
        }
        Ok(())
    }
    pub fn allowed_token_bits(&self) -> u32 {
        self.allowed_token_counts.iter().fold(0u32, |b, &c| b | (1 << (c - MIN_TOKENS)))
    }
}

/// `_bind_pose_skeleton`: model joint -> pose joint, pose joint -> model joint (-1 = keep the reference).
#[derive(Clone, Debug)]
pub struct Binding {
    pub model_to_pose: Vec<usize>,
    pub pose_to_model: Vec<i32>,
    pub right_leg: usize,
    pub left_leg: usize,
}

pub fn bind(sk: &Skeleton) -> Result<Binding, String> {
    let mut model_to_pose = Vec::with_capacity(NMJ);
    let mut missing = vec![];
    for n in MODEL_JOINTS {
        match sk.index(n) {
            Some(i) => model_to_pose.push(i),
            None => missing.push(n),
        }
    }
    if !missing.is_empty() {
        return Err(format!("the skeleton is missing model joints: {}", missing.join(", ")));
    }
    if model_to_pose[0] != 0 {
        return Err("the skeleton must store the root (Hips) at index zero".into());
    }
    for (j, &p) in sk.parents.iter().enumerate() {
        if p >= j as i32 || (j > 0 && p < 0) {
            return Err(format!("joint {} must come after its parent", sk.names[j]));
        }
    }
    let mut pose_to_model = vec![-1i32; sk.len()];
    for (mj, &pj) in model_to_pose.iter().enumerate() {
        let parent = sk.parents[pj];
        if parent == -1 || pose_to_model[parent as usize] >= 0 {
            pose_to_model[pj] = mj as i32;
        }
    }
    Ok(Binding { model_to_pose, pose_to_model, right_leg: sk.index("RightLeg").unwrap(), left_leg: sk.index("LeftLeg").unwrap() })
}

/// `compute_world_poses` for one pose.
pub fn world_pose(local: &[Tf], parents: &[i32], root_tx: Tf) -> Vec<Tf> {
    let mut w = Vec::with_capacity(local.len());
    w.push(root_tx.mul(local[0]));
    for j in 1..local.len() {
        let p = w[parents[j] as usize];
        w.push(p.mul(local[j]));
    }
    w
}

/// `write_token_poses`: 1 to 4 poses, padded to 4 with the last one.
pub fn pad_token(poses: &[Vec<Tf>]) -> Result<Vec<Vec<Tf>>, String> {
    if !(1..=POSES_PER_TOKEN).contains(&poses.len()) {
        return Err(format!("a context or target token needs 1 to {POSES_PER_TOKEN} poses"));
    }
    Ok((0..POSES_PER_TOKEN).map(|i| poses[i.min(poses.len() - 1)].clone()).collect())
}

fn heading_from_hips(right: V3, left: V3) -> f32 {
    let across = [right[0] - left[0], 0.0, right[2] - left[2]];
    let l = crate::xf::length(across);
    if l <= 1.0e-6 {
        return 0.0;
    }
    let across = [across[0] / l, across[1] / l, across[2] / l];
    let fwd = cross([0.0, 1.0, 0.0], across);
    fwd[0].atan2(fwd[2])
}

fn rotation_from_6d(x_raw: V3, y_raw: V3) -> Q {
    let x = normalize(x_raw);
    let z = normalize(cross(x, y_raw));
    let y = cross(z, x);
    Q::from_cols(x, y, z)
}

/// `compute_guide_alignment_kernel`. `guide` = 8 world poses in model space.
pub fn guide_alignment(guide: &[Vec<Tf>], b: &Binding, heading: [f32; 2]) -> Tf {
    let last = &guide[POSES_PER_TOKEN - 1];
    let hips = last[0].p;
    let current = heading_from_hips(last[b.right_leg].p, last[b.left_leg].p);
    let desired = heading[0].atan2(heading[1]);
    Tf::new([hips[0], 0.0, hips[2]], Q::from_axis_angle([0.0, 1.0, 0.0], current - desired))
}

fn aligned(a: Tf, p: V3) -> V3 {
    a.q.rotate_inv(sub(p, a.p))
}

/// `encode_motionbricks_inputs_kernel` + `write_motionbricks_conditions_kernel`.
pub fn encode(guide: &[Vec<Tf>], b: &Binding, align: Tf, num_target_poses: usize, cfg: &Config) -> Feeds {
    let mut f = Feeds::zeros();
    let final_frame = 2 * POSES_PER_TOKEN - 1;
    for frame in 0..SLOTS {
        let next = if frame == POSES_PER_TOKEN - 1 { frame } else { (frame + 1).min(final_frame) };
        let (cur, nxt) = (&guide[frame], &guide[next]);
        let ch = aligned(align, cur[0].p);
        let nh = aligned(align, nxt[0].p);
        let chead = heading_from_hips(aligned(align, cur[b.right_leg].p), aligned(align, cur[b.left_leg].p));
        let nhead = heading_from_hips(aligned(align, nxt[b.right_leg].p), aligned(align, nxt[b.left_leg].p));
        let d = nhead - chead;
        let delta = d.sin().atan2(d.cos());
        let g = &mut f.global_root_values[frame * 5..frame * 5 + 5];
        g.copy_from_slice(&[ch[0], ch[1], ch[2], chead.cos(), chead.sin()]);
        let l = &mut f.local_root_values[frame * 4..frame * 4 + 4];
        l.copy_from_slice(&[delta * SAMPLE_RATE, (nh[0] - ch[0]) * SAMPLE_RATE, (nh[2] - ch[2]) * SAMPLE_RATE, ch[1]]);
        let root = [ch[0], 0.0, ch[2]];
        let lp = &mut f.local_poses[frame * LOCAL_POSE_DIM..(frame + 1) * LOCAL_POSE_DIM];
        for mj in 0..NMJ {
            let w = cur[b.model_to_pose[mj]];
            let jp = aligned(align, w.p);
            let jr = align.q.inverse().mul(w.q);
            if mj > 0 {
                let o = (mj - 1) * 3;
                let c = sub(jp, root);
                lp[o..o + 3].copy_from_slice(&c);
            }
            let o = (NMJ - 1) * 3 + mj * 6;
            let x = jr.rotate([1.0, 0.0, 0.0]);
            let y = jr.rotate([0.0, 1.0, 0.0]);
            lp[o..o + 6].copy_from_slice(&[x[0], x[1], x[2], y[0], y[1], y[2]]);
        }
    }
    write_conditions(&mut f, num_target_poses, cfg.allowed_token_bits());
    f
}

/// `write_motionbricks_conditions_kernel`.
pub fn write_conditions(f: &mut Feeds, num_target_poses: usize, bits: u32) {
    for i in 0..SLOTS {
        let v = (i < POSES_PER_TOKEN + num_target_poses) as i32;
        f.has_global_root_values[i] = v;
        f.has_local_poses[i] = v;
        f.has_local_root_values[i] = if i == POSES_PER_TOKEN - 1 || i == POSES_PER_TOKEN + num_target_poses - 1 { 0 } else { v };
    }
    for (i, v) in f.allowed_pred_num_tokens.iter_mut().enumerate().take(TOKEN_COUNTS) {
        *v = ((bits >> i) & 1) as i32;
    }
}

/// Decoded motion: `frames` poses of `sk.len()` local transforms, and 4 foot contacts per frame
/// (left heel, left toe, right heel, right toe).
#[derive(Clone, Debug)]
pub struct Motion {
    pub frames: usize,
    pub tokens: usize,
    pub poses: Vec<Vec<Tf>>,
    pub contacts: Vec<[f32; FOOT_CONTACTS]>,
}

fn read_rot(row: &[f32], off: usize) -> Q {
    let r = &row[off..off + 6];
    rotation_from_6d([r[0], r[1], r[2]], [r[3], r[4], r[5]])
}

/// One output frame (366 values) to local transforms (the joint loop of `decode_motionbricks_output_kernel`).
pub fn decode_frame(row: &[f32], sk: &Skeleton, b: &Binding, align: Tf, model_to_runtime: Tf) -> Vec<Tf> {
    let rot_off = 5 + (NMJ - 1) * 3;
    let hp = [row[0], row[1], row[2]];
    let hr = read_rot(row, rot_off);
    let hips = align.mul(Tf::new(hp, hr));
    let mut pose = vec![TI; sk.len()];
    pose[0] = model_to_runtime.mul(hips);
    for j in 1..sk.len() {
        let mj = b.pose_to_model[j];
        if mj < 0 {
            pose[j] = sk.reference[j];
            continue;
        }
        let pr = read_rot(row, rot_off + mj as usize * 6);
        let pmj = b.pose_to_model[sk.parents[j] as usize];
        let parent = read_rot(row, rot_off + pmj as usize * 6);
        pose[j] = Tf::new(sk.reference[j].p, parent.inverse().mul(pr).normalize());
    }
    pose
}

/// One pose through the model representation without the model: encode (slot 0), copy the root position
/// and the 6D rotations into an output row, decode. It shows what the model input and output keep.
pub fn represent(sk: &Skeleton, b: &Binding, pose: &[Tf], model_to_runtime: Tf) -> Vec<Tf> {
    let guide = vec![world_pose(pose, &sk.parents, model_to_runtime.inverse()); SLOTS];
    let align = guide_alignment(&guide, b, [1.0, 0.0]);
    let f = encode(&guide, b, align, 1, &Config::default());
    let mut row = vec![0f32; OUT_DIM];
    row[..5].copy_from_slice(&f.global_root_values[..5]);
    let np = (NMJ - 1) * 3;
    row[5..5 + np].copy_from_slice(&f.local_poses[..np]);
    row[5 + np..5 + np + NMJ * 6].copy_from_slice(&f.local_poses[np..np + NMJ * 6]);
    decode_frame(&row, sk, b, align, model_to_runtime)
}

/// `decode_motionbricks_output_kernel`.
pub fn decode(pred: &Prediction, sk: &Skeleton, b: &Binding, align: Tf, model_to_runtime: Tf) -> Motion {
    let m = &pred.motions;
    let raw_count = (pred.num_tokens.max(0) as usize * POSES_PER_TOKEN).min(OUT_FRAMES);
    let frames = raw_count.saturating_sub(2 * BOUNDARY_FRAMES);
    let first_contact = OUT_DIM - FOOT_CONTACTS;
    let mut poses = Vec::with_capacity(frames);
    let mut contacts = Vec::with_capacity(frames);
    for frame in 0..frames {
        let raw = BOUNDARY_FRAMES + frame;
        let mut c = [0f32; FOOT_CONTACTS];
        for (k, ck) in c.iter_mut().enumerate() {
            *ck = m[raw * OUT_DIM + first_contact + k].clamp(0.0, 1.0);
        }
        contacts.push(c);
        poses.push(decode_frame(&m[raw * OUT_DIM..(raw + 1) * OUT_DIM], sk, b, align, model_to_runtime));
    }
    Motion { frames, tokens: pred.num_tokens.max(0) as usize, poses, contacts }
}

fn blend_delta(d: Tf, w: f32) -> Tf {
    Tf::new(lerp([0.0; 3], d.p, w), crate::xf::QI.slerp(d.q, w))
}

fn root_delta(generated: Tf, guide: Tf) -> Tf {
    let r = generated.q.normalize().inverse().mul(guide.q.normalize());
    Tf::new(sub(guide.p, generated.p), r.normalize())
}

/// `compute_endpoint_deltas_kernel` + `apply_endpoint_deltas_kernel`: the first frame goes to the last
/// context pose, the last frame to the first target pose; the corrections fade across the motion.
pub fn endpoint_correct(mo: &mut Motion, last_context: &[Tf], first_target: &[Tf]) {
    let n = mo.frames;
    if n < 2 {
        return;
    }
    let nj = last_context.len();
    let mut sd = vec![TI; nj];
    let mut ed = vec![TI; nj];
    sd[0] = root_delta(mo.poses[0][0], last_context[0]);
    ed[0] = root_delta(mo.poses[n - 1][0], first_target[0]);
    for j in 1..nj {
        sd[j] = mo.poses[0][j].inverse().mul(last_context[j]);
        ed[j] = mo.poses[n - 1][j].inverse().mul(first_target[j]);
    }
    for (frame, pose) in mo.poses.iter_mut().enumerate() {
        let ew = frame as f32 / (n - 1) as f32;
        let sw = 1.0 - ew;
        let r = pose[0];
        let q = r.q.mul(crate::xf::QI.slerp(sd[0].q, sw)).mul(crate::xf::QI.slerp(ed[0].q, ew));
        let p = crate::xf::add(crate::xf::add(r.p, scale(sd[0].p, sw)), scale(ed[0].p, ew));
        pose[0] = Tf::new(p, q.normalize());
        for j in 1..nj {
            let c = pose[j].mul(blend_delta(sd[j], sw));
            pose[j] = c.mul(blend_delta(ed[j], ew));
        }
    }
}

/// Intermediate values of one generation (for parity tests and reports).
#[derive(Clone, Debug)]
pub struct Generation {
    pub alignment: Tf,
    pub feeds: Feeds,
    pub prediction: Prediction,
    pub decoded: Motion,
    pub motion: Motion,
}

/// `MotionBricksEngine.generate_animation` for SOMA: `context` = 4 poses, `target` = 1 to 4 poses, local
/// transforms of `sk`, root in runtime (world) space. `model_to_runtime` maps the Y-up model space to the
/// runtime space. `predict` runs the model (normally `Model::run`).
pub fn generate_with(
    sk: &Skeleton,
    context: &[Vec<Tf>],
    target: &[Vec<Tf>],
    cfg: &Config,
    model_to_runtime: Tf,
    predict: &mut dyn FnMut(&Feeds) -> Result<Prediction, String>,
) -> Result<Generation, String> {
    cfg.check()?;
    if context.len() != POSES_PER_TOKEN {
        return Err(format!("the context must contain {POSES_PER_TOKEN} poses"));
    }
    let b = bind(sk)?;
    for p in context.iter().chain(target) {
        if p.len() != sk.len() {
            return Err(format!("each pose must contain {} joints", sk.len()));
        }
    }
    let ctx = pad_token(context)?;
    let tgt = pad_token(target)?;
    let runtime_to_model = model_to_runtime.inverse();
    let guide: Vec<Vec<Tf>> = ctx.iter().chain(tgt.iter()).map(|p| world_pose(p, &sk.parents, runtime_to_model)).collect();
    let alignment = guide_alignment(&guide, &b, cfg.heading_alignment);
    let feeds = encode(&guide, &b, alignment, target.len(), cfg);
    let prediction = predict(&feeds)?;
    let tokens = prediction.num_tokens;
    if tokens < 0 || !cfg.allowed_token_counts.contains(&(tokens as usize)) {
        return Err(format!("the model selected {tokens} tokens, outside the allowed set {:?}", cfg.allowed_token_counts));
    }
    let decoded = decode(&prediction, sk, &b, alignment, model_to_runtime);
    let mut motion = decoded.clone();
    if cfg.correct_generated_diff {
        endpoint_correct(&mut motion, &ctx[POSES_PER_TOKEN - 1], &tgt[0]);
    }
    debug_assert_eq!(motion.frames, valid_frame_count(tokens as usize));
    Ok(Generation { alignment, feeds, prediction, decoded, motion })
}

pub fn generate(model: &Model, sk: &Skeleton, context: &[Vec<Tf>], target: &[Vec<Tf>], cfg: &Config, model_to_runtime: Tf) -> Result<Generation, String> {
    generate_with(sk, context, target, cfg, model_to_runtime, &mut |f| model.run(f))
}
