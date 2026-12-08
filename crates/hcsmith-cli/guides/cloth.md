Notes (cloth):
- Solver: `implicit` = Blender-equal results (bit-equal to Blender 5.2 in all tested cases: collision, self-collision,
  sewing, partial pins, layers); Blender setting names, time in Blender frames. `xpbd` = fast drape and previews; SI units.
- Pins: Blender goal = weight^4 (`pin_attribute` 0.5 gives 0.0625); goal 0.999 or more is fixed. The start shape is the rest shape.
- Read `settled_frame`, `edge_length_ratio` {min, max} (against the start shape), `vertices_inside_collider` and
  `self_check` {finite, vertex_count_kept, settled}. A non-finite position or a step above `max_step_m` stops the op
  with the frame number: raise `quality` / `xpbd_substeps`, or lower the stiffness.
- For "at rest" output use `stop_when_settled` with `settle_step_m` below your rest tolerance. If `settled` is false,
  run more `frames` or raise `xpbd_damping_per_s` (xpbd).
- xpbd, large cloth on few supports: raise `xpbd_substeps` until `edge_length_ratio.max` is in your limit.
- implicit: use the setting values of the Blender cloth modifier that you must match. A stiff cloth needs a high
  `quality`. Blender default stiffness stretches 30-40 %.

Example (a square tablecloth, a triangle grid 1.4 x 1.4 m at z 0.85, falls on a round table that the script makes;
the table is deleted before save):
```json
[{"op":"load","path":"tablecloth.glb"},
 {"op":"cylinder","name":"table","radius_m":0.45,"depth_m":0.75,"center_m":[0,0,0.375]},
 {"op":"cloth_sim","object":"tablecloth","colliders":["table"],"solver":"xpbd","frames":300,"xpbd_substeps":20,
  "xpbd_damping_per_s":4,"stop_when_settled":true,"settle_frames":10,"settle_step_m":0.0005,"settle_p95_m":0.0002},
 {"op":"delete","objects":"table"},
 {"op":"save","path":"tablecloth_draped.glb"}]
```
