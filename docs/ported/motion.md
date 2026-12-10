# Ported MotionBricks code in hcsmith

`crates/hcsmith-motion` is GPL-3.0-or-later. It contains a port of NVIDIA MotionBricks v0.2.0
(https://github.com/NVlabs/motionbricks, commit `54fc563`), Apache-2.0,
"Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved."
The model weights (NVIDIA Open Model Agreement) and ONNX Runtime (MIT) are not part of hcsmith.

| hcsmith file | MotionBricks file | Ported part | Member | Date |
|---|---|---|---|---|
| `crates/hcsmith-motion/src/soma.rs` (`guide_alignment`, `encode`, `heading_from_hips`) | `motionbricks/model/soma/kernels.py` (`compute_guide_alignment_kernel`, `encode_motionbricks_inputs_kernel`, `_heading_from_hip_positions`) | Heading alignment of the last context pose, root values and 6D joint rotations of the 8 pose slots | m5c | 2026-12-08 |
| `soma.rs` (`write_conditions`, `pad_token`, `Config`) | `model/kernels.py`, `model/generation.py`, `model/config.py` | Condition masks, allowed token counts, padding of 1 to 4 poses | m5c | 2026-12-08 |
| `soma.rs` (`decode`, `rotation_from_6d`) | `model/soma/kernels.py` (`decode_motionbricks_output_kernel`, `_rotation_from_6d`) | Boundary frames, root placement, local rotations, foot contacts | m5c | 2026-12-08 |
| `soma.rs` (`endpoint_correct`) | `model/soma/kernels.py` (`compute_endpoint_deltas_kernel`, `apply_endpoint_deltas_kernel`), `utils/pose_utils.py` | Endpoint correction of root and joints | m5c | 2026-12-08 |
| `soma.rs` (`bind`, `world_pose`, `generate_with`) | `model/soma/engine.py`, `model/engine.py`, `utils/pose_utils.py` (`compute_world_poses`) | Skeleton binding and the generation flow | m5c | 2026-12-08 |
| `crates/hcsmith-motion/src/xf.rs` | `warp/native/quat.h`, `vec.h`, `spatial.h` (NVIDIA Warp, Apache-2.0) | float32 operation order of quaternion and transform math | m5c | 2026-12-08 |
| `crates/hcsmith-motion/src/footlock.rs` (`solve_two_bone_ik`) | `motionbricks/animation/ik.py` (`solve_two_bone_ik`; derived from Daniel Holden's `ik_two_bone`, MIT) | Two-bone IK with a bend hint and a weight. The foot lock around it (planted runs, pivots, steps, swing lift) is hcsmith code: the official code uses the IK only for target pose pins | m5c | 2026-12-08 |

## Parity test

Reference: `crates/hcsmith-motion/parity/ref_soma.py` runs the official kernels on the Warp CPU device, in the order of
`engine.py`, with onnxruntime `CPUExecutionProvider` in place of TensorRT. It needs a MotionBricks checkout
(`git lfs pull` for the SOMA skeleton USD and one sample clip; the sample clips are NVIDIA evaluation data, for tests only).

```sh
python -I crates/hcsmith-motion/parity/ref_soma.py MOTIONBRICKS_DIR MODEL_DIR/mmm_v6_soma_fp32.onnx ref.json
ORT_DYLIB_PATH=.../libonnxruntime.so cargo run --release -p hcsmith-motion --example parity -- ref.json
```

Result 2026-12-08 (onnxruntime 1.32.0, warp 1.20.0, 7 requests: 1 to 4 target poses, 6 to 16 tokens, turned and moved
roots, correction on and off): alignment, model inputs, decoded poses, corrected poses and foot contacts are
bit-equal (max difference 0; the limit is 1e-5). The raw model output of `ort` equals the Python onnxruntime output.
