Notes (motion): NVIDIA MotionBricks (SOMA model, ONNX, CPU) makes the motion between key poses on a humanoid rig.
The ops work on the scene armature. They do not use a window, a GPU or Blender.
- Setup (once): the model files `mmm_v6_soma_fp32.onnx` (758 MB) and `mmm_v6_soma_fp16.onnx` (380 MB) are in
  `~/.local/share/hcsmith/models/motionbricks/` (or `$HCSMITH_MODELS/motionbricks/`). The first load examines their
  SHA-256. The ONNX Runtime library is `~/.local/share/hcsmith/lib/libonnxruntime.so.1.*`, `$ORT_DYLIB_PATH` or
  `ort_lib`. The model licence is the NVIDIA Open Model Agreement. The model is not in the hcsmith repo.
- Cost: the first `motion_inbetween` of a process loads the model (7-16 s, about 1.3 GB RAM). Then each segment takes
  about 0.15 s. `hcsmith run` keeps the model for all ops of one run. FP16 is not faster on a CPU.
- `motion_rig` binds the armature to the SOMA skeleton (77 joints). The auto map knows Bip01 and Mixamo names. Else
  give `bone_map` {SOMA joint: game bone}. Necessary: Hips, Spine1, Head, Left/RightLeg (thigh), Left/RightShin,
  Left/RightFoot. Also map Chest, Neck1, the shoulders, arms, forearms, hands and toes. Read
  `round_trip.mapped_max_m`: it must be below 0.001 m. Unmapped bones (fingers, twist, props) blend the channels of
  the two keys.
- A key: `{"frame": 0, "source": {"clip": "Walk", "time_s": 0.5}, "pose": {"Bip01_L_UpperArm": [0, 0, 40]},
  "root_m": [0, -1.2, 0.95], "heading_deg": 90}`. Only `frame` (integer, at `fps`) is necessary.
  1. `source`: the pose of an animation of the scene (name or index) at `time_s`. Without `source`: the rest pose.
  2. `pose`: the XYZ Euler rotation (degrees) of the pose channel of a game bone or of a mapped SOMA joint. It
     replaces the rotation of that bone.
  3. `root_m`: the world position of the Hips bone (metres). `heading_deg`: a turn of the full body about Z, relative
     to the rest facing (positive = to the left).
  `keys` is a list of 2 or more keys, or the path of a JSON file with that list (or with {"keys": [...]}).
- Segments: the motion from one key to the next key is one model request. Its length at 30 Hz must be 18 to 58
  frames (0.6 s to 1.9 s). The ops refuse a longer segment: add a key between. The ops refuse a shorter segment,
  unless `allow_resample` is true: then the model makes 18 frames and the op compresses them in time. The model
  makes 4t-6 frames (t = 6..16 tokens). The op takes the nearest count and stretches it to the key frames
  (`time_stretch` in the result, 1.0 = no change). `motion_keys` shows this plan without the model.
- `velocity`: the motion into and out of each key.
  1. `spline` (default): the start of a segment continues the end of the segment before it. The first segment
     starts with the speed of a straight line to the next key.
  2. `clip`: the 4 frames before a `source` key and the `target_poses` frames after it come from its clip. A key
     without `source` uses `spline`.
  3. `stop`: the body stands still at each key.
  `target_poses` 2-4 gives the model more frames after the key (the start of the next motion).
- `foot_lock` (default true) removes foot slide after the model, on the game rig (two-bone leg IK; foot height and
  rotation as the model made them). A foot is planted when the model contact is on or when it is within 0.03 x
  height of its lowest point. A planted foot holds its pivot (the heel, or the toe in heel-off). A foot that the
  keys put at two places more than 5 cm apart makes a step (lift, move, turn) in place of the model slide
  (`steps` in the result). A foot that moves more than 5 cm between two plants lifts in an arc. A lock stops when
  the leg is 97 % straight. The key frames do not change. Set false to get the raw model frames.
- `contact_stage` (default false) replaces `foot_lock`: it plants the feet from foot height and speed, makes short
  lifted steps and splits a large turn. Use it for a keyed start or stop on a humanoid rig (a moving key into a still
  key) and for a strike with a contact key: `velocity` spline, `target_poses` 4, `exact_keys`, `endpoint_correction`,
  `allow_resample` and `contact_stage` true, `fps` 30. For other key sets keep `foot_lock`. `travel_mps`,
  `plant_pairs` and `short_segments` warp are test options for in-place loops and short keys.
- Spike guard: the result gives `joint_step_deg` and `joint_noise` for each segment, and a warning when a segment is
  over the `motion_check` limits. The op keeps the model output: add a key near the frame in the warning, or change
  `target_poses` or `velocity`.
- The result has `segments` (tokens, `time_stretch`, `run_s`), `foot_contacts` (frame ranges of the model contact
  output: heels and toes), `foot_lock` and `key_error_before_restore_m`. `exact_keys` (default true) puts the key poses back at
  the key frames. `loop`: the last key becomes the first key, and the op makes segment 0 again from the end of the
  last segment, so that the clip loops with no seam. `endpoint_correction` (default true, as in the official code)
  moves the model frames so that the segment ends on the key; false = the raw model frames. The last frame of the clip is equal to the first frame.
- `motion_check` samples one clip at `fps` and gives `ok`, `failed` and one record per check (value, limit):
  `joint_noise` (direction reversals per bone, max 0.08), `joint_step` (max 30 deg per frame at 30 fps; `worst_bones` = the 5 largest
  [bone, deg, frame]),
  `foot_skate` (mean planted foot speed, max 0.12 x height per s; for an in-place clip give the travel of the
  character as `travel_mps` [x, y], else the planted feet slide), `floor_penetration` (max 0.04 x height under the
  rest floor), `floor_float` (warning: frames with no foot near the floor, max 0.5), `fingers` (max 110 deg from
  rest), `loop_seam` (with `loop`, max 8 deg), `moves` (min 3 deg), `knees_backwards` (frames with a knee bent the
  wrong way more than 5 deg, max 0) and `key_error` (with `keys`: mapped bones at the key frames, max 0.02 m; frame
  0 of the clip = the first key).
- `motion_export`: `glb` writes the scene with only that animation. `bvh_mixamo` writes the mapped bones with Mixamo
  names: metres, Y-up, rest rotations identity, channels Zrotation Yrotation Xrotation, root position = Hips world
  position. An unmapped bone between two mapped bones adds no rotation in the BVH.
- Limits: humanoid rigs only. No hand or finger motion (the model has no fingers). No text prompt. The model does
  not know the scene (no obstacle, no contact with props). Use NVIDIA sample clips only for tests.

Example (a walk start: rest pose, then the walk clip at 0.5 s, 1.2 s later; then check the clip):
```json
[{"op":"motion_rig"},
 {"op":"motion_keys","keys":[{"frame":0},{"frame":36,"source":{"clip":"Walk","time_s":0.5}}]},
 {"op":"motion_inbetween","keys":[{"frame":0},{"frame":36,"source":{"clip":"Walk","time_s":0.5}}],"velocity":"clip","name":"walk_start"},
 {"op":"motion_check","clip":"walk_start"},
 {"op":"motion_export","clip":"walk_start","format":"bvh_mixamo","out":"walk_start.bvh"}]
```
