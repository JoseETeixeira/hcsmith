Notes (sculpt): the ops weld glTF vertices that have the same position, change the shape, write it back and
calculate smooth normals again.
- Give the result, not the brush settings. The op finds the passes and the strength:
  - `target_displacement_m` (draw, inflate, crease, crease_sharp, blob, clay_strips): the peak displacement along
    the vertex normal in the brush direction (add = out, subtract = in; crease is subtract). The displacement goes
    down along the falloff curve to 0 at `radius_m` from the path. Read `target_displacement.reached_m` and `ok`.
  - `target_noise_reduction` (smooth): 0..1 of the noise RMS to remove. Read `noise.rms_before_m`,
    `noise.rms_after_m`, `noise.reduction`. The noise is the RMS distance from a surface fitted to the start
    positions around the region. If the surface around the region also has noise, the true reduction is less.
  - `region` (sphere `center_m` + `radius_m`, or tube `path_m` + `radius_m`, or a list): the vertices outside do
    not change. `region.verts_changed_outside` is 0. For smooth, use `radius_m` = 1.3 x the region radius.
  - `one_sided`: no vertex moves against the brush direction (`against_direction_max_m` is 0).
  - Every result has `self_check`: `ok` and `failed` (asked against reached). Each failed item is also a warning.
- `smooth_mode`: `laplacian` (Blender Smooth preset, default) makes convex parts smaller. `surface` (Blender
  Surface Smooth) keeps the shape better. `fit` (hcsmith, not Blender) moves each vertex toward the surface fitted
  around the region; it is the default with `target_noise_reduction`. Measured on a UV sphere (radius 0.6 m,
  96 x 48) with +-2.5 mm noise in a region of 0.15 m and `radius_m` 0.195: laplacian makes the noise larger
  (the cap sinks); surface stops at about 50 %; fit reached 50 %, 70 % and 85 % (an independent check found the
  same values within 0.3 points).
- Measured on the same sphere: inflate, one path point, `radius_m` 0.14, `target_displacement_m` 0.015 ->
  9 passes, 15.0 mm at the centre, 12.0 / 9.7 / 6.0 / 4.6 / 1.3 mm at 1/7 .. 6/7 of the radius. Crease along a path
  0.3 m long, `radius_m` 0.04, `target_displacement_m` 0.005 -> 2 passes (76 dabs), 5.0 mm deep.
- Without a target: one dab moves a vertex at most `radius_m` x `strength`^2 x brush factor x `overlap_factor`
  (draw, crease, blob 1; inflate 0.25; clay_strips 0.3). `overlap_factor` is in the result (0.2 at 10 % spacing).
  A long path gives a vertex about 1 / `overlap_factor` dabs; `repeat` runs the stroke again.
- `voxel_remesh`: parts thinner than one voxel become about one voxel thick. Blender "preserve volume" =
  `isovalue_m` 0.3 x voxel size. Read `watertight`, `shells`, `volume_m3`. Blender parity: vertex count within
  0.1 %, volume within 0.81 %.
- `subdivide`: edges with 3 or more faces, or with opposite winding, stay sharp. Limit: about 4 million output quads.
  Positions within 8e-7 m of Blender.
- `voxel_remesh` and `subdivide` give an error on a skinned object.

Example (a bump 6 mm high in a region, then remove half of the noise of a patch with a guaranteed region):
```json
[{"op":"sculpt_stroke","object":"Rock","brush":"draw","path_m":[[0.27,0.19,0.415]],"radius_m":0.05,"target_displacement_m":0.006,"region":{"center_m":[0.27,0.19,0.415],"radius_m":0.05},"one_sided":true},
 {"op":"sculpt_stroke","object":"Rock","brush":"smooth","path_m":[[0.2,-0.45,-0.2]],"radius_m":0.14,"target_noise_reduction":0.5,"region":{"center_m":[0.2,-0.45,-0.2],"radius_m":0.07}}]
```
