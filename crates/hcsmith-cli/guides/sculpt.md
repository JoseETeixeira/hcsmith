Notes (sculpt): the ops weld glTF vertices that have the same position, change the shape, write it back and
calculate smooth normals again.
- How far one stroke moves the surface (displacement):
  1. One dab moves a vertex at most `radius_m` x `strength`^2 x brush factor x `overlap_factor` x falloff.
     Brush factor: draw 1, crease 1, blob 1, inflate 0.25, clay_strips 0.3. Falloff is 1 at the dab centre.
  2. `overlap_factor` is in the result. It is 0.2 at the default spacing of draw, inflate, crease, blob and pinch
     (10 %). It is 1 for smooth, clay_strips, layer and grab.
  3. The stroke puts one dab every 2 x `radius_m` x `spacing_pct` / 100 along `path_m`. A path with one point = one dab.
     A vertex under a long path gets about 1 / `overlap_factor` dabs (5), so the path moves it about
     `radius_m` x `strength`^2 x brush factor.
  4. `repeat` runs the same stroke again: the displacement adds up.
  Worked numbers, measured with the tool (a `box` of 1.2 m, then `subdivide` levels 4 and `subdivide` levels 2: a
  rounded cube 1.11 m wide, 110,592 triangles; read `max_outward_m` / `max_inward_m` in your result):

  | Stroke | Dabs | Displacement at the centre |
  |---|---|---|
  | inflate, radius 0.25, strength 0.6, one path point on a face | 1 | 0.25 x 0.36 x 0.25 x 0.2 = 4.5 mm out |
  | same, `repeat` 2 | 2 | 9.0 mm out |
  | same, path 0.5 m long through the spot | 10 | 22.1 mm out |
  | draw, radius 0.2, strength 0.4, one path point on a face | 1 | 0.2 x 0.16 x 1 x 0.2 = 6.4 mm out |
  | flatten, radius 0.3, strength 0.3, path 0.6 m along a rounded edge | 7 | 7.5 mm in (1.1 mm out) |

  For a target displacement D at one spot: `repeat` = D / (one-dab value), rounded to a whole number. Example: 9 mm
  with inflate radius 0.25, strength 0.6 = 9.0 / 4.5 = `repeat` 2. For 7 mm, 7 / 4.5 = 1.6: `repeat` 2 gives 9.0 mm,
  and one draw dab at radius 0.2, strength 0.4 gives 6.4 mm. Then read `max_outward_m` and add or remove dabs.
- `smooth` moves each vertex toward the mean of its neighbours (`strength` 1.0 = 4 passes per dab). This makes a
  convex surface smaller: on a rounded edge of the cube above, radius 0.3, strength 1.0 moves the surface 1.1 mm in
  (one dab) and 1.7 mm in (`repeat` 2); strength 0.5 moves it 0.6 mm in. The Blender Smooth brush makes the surface
  smaller by the same amount (the port is equal to Blender within 1e-5 m on a UV sphere, a noisy grid and a Tripo mesh). The value
  changes with the curvature and the mesh density. If the size must stay: use a lower `strength`, or inflate the
  same spot after the smooth by the `max_inward_m` of the smooth result.
- Start with `strength` 0.2-0.5, then read `max_outward_m` / `max_inward_m` and `self_intersections_after`.
  Warnings tell when the path is far from the surface or no vertex moved.
- `voxel_remesh`: parts thinner than one voxel become about one voxel thick. Blender "preserve volume" =
  `isovalue_m` 0.3 x voxel size. Read `watertight`, `shells`, `volume_m3`. Blender parity: vertex count within
  0.1 %, volume within 0.81 %.
- `subdivide`: edges with 3 or more faces, or with opposite winding, stay sharp. Limit: about 4 million output quads.
  Positions within 8e-7 m of Blender.
- `voxel_remesh` and `subdivide` give an error on a skinned object.

Example (a 10 mm bump with one draw dab: 0.05 x 1.0^2 x 1 x 0.2 = 10 mm; then flatten a strip lower down; flatten needs 2 or
more path points):
```json
[{"op":"sculpt_stroke","object":"Rock","brush":"draw","path_m":[[0.0,-0.5,0.1]],"radius_m":0.05,"strength":1.0},
 {"op":"sculpt_stroke","object":"Rock","brush":"flatten","path_m":[[-0.15,-0.45,-0.2],[0.15,-0.45,-0.2]],"radius_m":0.08,"strength":0.5}]
```
