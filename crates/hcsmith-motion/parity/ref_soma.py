"""Parity reference: the official MotionBricks SOMA engine flow on CPU.

It calls the official Warp kernels (motionbricks/model/soma/kernels.py,
model/kernels.py, utils/pose_utils.py) on the Warp CPU device, in the order of
motionbricks/model/soma/engine.py and model/engine.py, and runs the ONNX model
with onnxruntime CPUExecutionProvider instead of TensorRT.

Usage: python -I ref_soma.py SRC_ROOT ONNX OUT.json [--case NAME]
Cases come from the Neutral walk clip (NVIDIA sample data: evaluation only).
"""

import json
import sys
import time

SRC, ONNX, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, SRC)

import numpy as np  # noqa: E402
import onnxruntime as ort  # noqa: E402
import warp as wp  # noqa: E402

wp.config.quiet = True
wp.init()
wp.set_device("cpu")

from motionbricks.io.bvh import load_bvh  # noqa: E402
from motionbricks.io.usd import load_skeleton_from_usd  # noqa: E402
from motionbricks.io.utils import SOMA_SKELETON_PRIM_PATH, get_asset_file  # noqa: E402
from motionbricks.model.config import MotionBricksInferenceConfig  # noqa: E402
from motionbricks.model.contract import (  # noqa: E402
    MODEL_CONTEXT_AND_TARGET_POSES, MODEL_MAX_VALID_FRAMES, MODEL_POSES_PER_TOKEN,
    MODEL_SAMPLE_RATE, valid_frame_count,
)
from motionbricks.model.kernels import write_motionbricks_conditions_kernel  # noqa: E402
from motionbricks.model.generation import write_token_poses  # noqa: E402
from motionbricks.model.soma import kernels  # noqa: E402
from motionbricks.utils.pose_utils import compute_world_poses  # noqa: E402
from motionbricks.utils.space_conversion_utils import FacingDirectionType, SpaceConverter  # noqa: E402

JOINTS = json.load(open(f"{SRC}/motionbricks/assets/onnx/soma/soma_n1.json"))["joint_names"]
WALK = f"{SRC}/assets/motions/soma/locomotion/bs_1d_linear/Neutral_walk_forward_002__A057.bvh"

# name: (context_end_s, target_start_s, target_pose_count, allowed_counts, heading, correct)
CASES = {
    "walk4": (1.0, 1.8, 4, tuple(range(8, 15)), (1.0, 0.0), True),
    "walk1": (1.0, 1.8, 1, tuple(range(8, 15)), (1.0, 0.0), True),
    "walk2_t10": (2.0, 3.4, 2, (10,), (0.6, -0.8), True),
    "walk3_raw": (0.5, 2.2, 3, tuple(range(6, 17)), (1.0, 0.0), False),
    "walk4_far": (1.5, 2.4, 4, tuple(range(8, 15)), (1.0, 0.0), True),
    "walk1_turn_t6": (2.5, 3.1, 1, (6,), (-0.3, 0.95), True),
    "walk4_t16": (0.4, 2.5, 4, (16,), (0.0, 1.0), True),
}
# Extra world offset of the sampled poses (Z-up runtime space): turn about Z, then move.
OFFSETS = {"walk4_far": (70.0, (3.0, -2.0, 0.0)), "walk1_turn_t6": (-135.0, (-12.5, 40.0, 0.0))}


def tf_np(arr):
    return np.array(arr.numpy(), dtype=np.float32, copy=True).reshape(-1, 7)


def tolist(a):
    return np.asarray(a, dtype=np.float64).ravel().tolist()


def main():
    skeleton = load_skeleton_from_usd(get_asset_file("human", "soma_base_skel_minimal_no_root.usd"), SOMA_SKELETON_PRIM_PATH)
    clip = load_bvh(WALK, skeleton)
    to_runtime = SpaceConverter(FacingDirectionType.MUJOCO).convert_transform(wp.transform_identity())
    runtime_to_model = wp.transform_inverse(to_runtime)
    nj = skeleton.num_joints
    parents = skeleton.parent_indices.numpy()

    # _bind_pose_skeleton
    model_to_pose = [skeleton.joint_index(n) for n in JOINTS]
    assert -1 not in model_to_pose and model_to_pose[0] == 0
    pose_to_model = np.full(nj, -1, dtype=np.int32)
    for mj, pj in enumerate(model_to_pose):
        p = parents[pj]
        if p == -1 or pose_to_model[p] >= 0:
            pose_to_model[pj] = mj
    right_leg, left_leg = skeleton.joint_index("RightLeg"), skeleton.joint_index("LeftLeg")
    w_model_to_pose = wp.array(model_to_pose, dtype=wp.int32)
    w_pose_to_model = wp.array(pose_to_model, dtype=wp.int32)

    t0 = time.perf_counter()
    sess = ort.InferenceSession(ONNX, providers=["CPUExecutionProvider"])
    load_s = time.perf_counter() - t0

    out = {
        "skeleton": {
            "names": skeleton.joint_names,
            "parents": parents.tolist(),
            "reference": tolist(tf_np(skeleton.reference_local_transforms)),
        },
        "model_to_runtime": list(to_runtime.p) + list(to_runtime.q),
        "model_joints": JOINTS,
        "onnx": ONNX,
        "ort_version": ort.__version__,
        "load_s": load_s,
        "cases": {},
    }
    only = sys.argv[sys.argv.index("--case") + 1] if "--case" in sys.argv else None
    for name, (ctx_end, tgt_start, ntgt, allowed, heading, correct) in CASES.items():
        if only and name != only:
            continue
        config = MotionBricksInferenceConfig(allowed_token_counts=allowed, heading_alignment=heading, correct_generated_diff=correct)
        off = to_runtime
        if name in OFFSETS:
            deg, mv = OFFSETS[name]
            off = wp.mul(wp.transform(wp.vec3(*mv), wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), wp.radians(deg))), to_runtime)
        ctx = wp.empty((4, nj), dtype=wp.transform)
        tgt = wp.empty((4, nj), dtype=wp.transform)
        for i in range(4):
            clip.sample(ctx_end - (3 - i) / MODEL_SAMPLE_RATE, ctx[i], root_offset=off)
            clip.sample(tgt_start + i / MODEL_SAMPLE_RATE, tgt[i], root_offset=off)
        ctx_tok = wp.empty((4, nj), dtype=wp.transform)
        tgt_tok = wp.empty((4, nj), dtype=wp.transform)
        write_token_poses(ctx, ctx_tok, None)
        write_token_poses(tgt[:ntgt], tgt_tok, None)

        # _encode_guide_poses
        guide_world = wp.empty((MODEL_CONTEXT_AND_TARGET_POSES, nj), dtype=wp.transform)
        alignment = wp.empty(1, dtype=wp.transform)
        compute_world_poses(ctx_tok, skeleton.parent_indices, guide_world[:MODEL_POSES_PER_TOKEN], runtime_to_model)
        compute_world_poses(tgt_tok, skeleton.parent_indices, guide_world[MODEL_POSES_PER_TOKEN:], runtime_to_model)
        wp.launch(kernels.compute_guide_alignment_kernel, dim=1,
                  inputs=[right_leg, left_leg, wp.vec2(*config.heading_alignment), guide_world], outputs=[alignment])
        g = wp.zeros((1, 8, 5), dtype=wp.float32)
        lr = wp.zeros((1, 8, 4), dtype=wp.float32)
        lp = wp.zeros((1, 8, 267), dtype=wp.float32)
        wp.launch(kernels.encode_motionbricks_inputs_kernel, dim=MODEL_CONTEXT_AND_TARGET_POSES,
                  inputs=[len(JOINTS), right_leg, left_leg, w_model_to_pose, guide_world, alignment], outputs=[g, lr, lp])
        hg = wp.zeros((1, 8), dtype=wp.int32)
        hl = wp.zeros((1, 8), dtype=wp.int32)
        hp = wp.zeros((1, 8), dtype=wp.int32)
        al = wp.zeros((1, 11), dtype=wp.int32)
        wp.launch(write_motionbricks_conditions_kernel, dim=11, inputs=[ntgt, config.allowed_token_bits()], outputs=[hg, hl, hp, al])
        feeds = {
            "global_root_values": g.numpy(), "local_root_values": lr.numpy(), "local_poses": lp.numpy(),
            "has_global_root_values": hg.numpy(), "has_local_root_values": hl.numpy(), "has_local_poses": hp.numpy(),
            "allowed_pred_num_tokens": al.numpy(),
        }
        times = []
        for _ in range(3):
            t0 = time.perf_counter()
            res = sess.run(None, feeds)
            times.append(time.perf_counter() - t0)
        outs = dict(zip([o.name for o in sess.get_outputs()], res))
        motions = outs["pred_global_motions"].astype(np.float32)
        ntok = outs["pred_num_tokens"].astype(np.int32)

        # _decode_generated_poses
        poses = wp.empty((MODEL_MAX_VALID_FRAMES, nj), dtype=wp.transform)
        contacts = wp.zeros((MODEL_MAX_VALID_FRAMES, 4), dtype=wp.float32)
        count = wp.empty(1, dtype=wp.int32)
        wp.launch(kernels.decode_motionbricks_output_kernel, dim=MODEL_MAX_VALID_FRAMES,
                  inputs=[len(JOINTS), nj, skeleton.parent_indices, w_pose_to_model, skeleton.reference_local_transforms,
                          alignment, to_runtime, wp.array(motions, dtype=wp.float32), wp.array(ntok, dtype=wp.int32)],
                  outputs=[poses, contacts, count])
        nf = int(count.numpy()[0])
        decoded = tf_np(poses)[: nf * nj]
        if correct:
            sd = wp.empty(nj, dtype=wp.transform)
            ed = wp.empty(nj, dtype=wp.transform)
            wp.launch(kernels.compute_endpoint_deltas_kernel, dim=nj, inputs=[count, ctx_tok, tgt_tok, poses], outputs=[sd, ed])
            wp.launch(kernels.apply_endpoint_deltas_kernel, dim=(MODEL_MAX_VALID_FRAMES, nj), inputs=[count, sd, ed], outputs=[poses])
        assert int(ntok[0]) in config.allowed_token_counts
        assert nf == valid_frame_count(int(ntok[0]))
        out["cases"][name] = {
            "target_poses": ntgt, "allowed": list(allowed), "heading": list(heading), "correct": correct,
            "context": tolist(tf_np(ctx)), "target": tolist(tf_np(tgt)[: ntgt * nj]),
            "alignment": tolist(tf_np(alignment)),
            "feeds": {k: tolist(v) for k, v in feeds.items()},
            "pred_num_tokens": int(ntok[0]),
            "pred_global_motions": tolist(motions),
            "frames": nf,
            "decoded": tolist(decoded),
            "final": tolist(tf_np(poses)[: nf * nj]),
            "contacts": tolist(contacts.numpy()[:nf]),
            "run_s": times,
        }
        print(name, "tokens", int(ntok[0]), "frames", nf, "run_s", [round(t, 4) for t in times], flush=True)
    json.dump(out, open(OUT, "w"))


main()

import resource
print("peak_rss_mb", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, flush=True)
