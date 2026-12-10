Notes (sculpt): the ops weld the glTF copies of a vertex (seams) like `inspect`, change the shape, write it back
and calculate smooth normals again.
- Scripted result (groove, ridge, dent, bump, clean patch): use `sculpt_displace`. Each vertex moves once, exact
  where f = 1. `path_displacement.ok` uses the vertex nearest to each path point (`nearest_vertex`); `min_m`..`max_m`
  give the surface on the path line, which is less deep between far-apart vertices. If `ok` is false, use `hardness`
  0.4 or `falloff` "constant" (flat bottom). To remove noise: `to_surface` "fit" with `falloff` "constant", or `to_surface` = an object with the
  clean shape (for example a primitive that you make first).
  `self_check` fails when `to_surface.reduction` < 0.8 x `amount` (another falloff keeps a part of the noise).
  Known limit: a region that crosses a seam of curvature (for example a cylinder into its cap) can move up to 0.4 mm.
- `sculpt_stroke`: give the result, not the brush settings. The op finds the passes and the strength:
  - `target_displacement_m` (draw, inflate, crease, crease_sharp, blob, clay_strips): displacement along the
    vertex normal (add = out, subtract = in; crease is subtract), down to 0 at `radius_m` from the path. With 2 or
    more `path_m` points the depth holds along the whole path, also at the ends: `target_displacement` gives min,
    mean and max along the path, and `ok` only when all are in `tolerance_pct` (on a curved surface about 6 % is
    possible). A run takes some seconds. For an exact depth, use `sculpt_displace`.
  - `target_noise_reduction` (smooth): 0..1 of the noise RMS to remove (`noise.reduction`, `noise.asked_rms_m`).
  - `region` (sphere `center_m` + `radius_m`, or tube `path_m` + `radius_m`, or a list): the vertices outside do
    not change. For smooth, use `radius_m` = 1.3 x the region radius. The region `path_m` is not projected: give
    points on the surface, about one per `radius_m`. If more than half of `path_dabs` are in
    `path_dabs_outside`, the target does not count.
  - `one_sided`: no vertex moves against the brush direction.
  - `self_check.ok` and `self_check.failed` compare asked and reached. Do not check again with your own scripts.
- `smooth_mode`: `fit` (default with a noise target) moves vertices toward the surface fitted around the region.
  The fit keeps the mean place of the region. `mean_signed_offset_m` (+ out, - in) = the mean move along the
  vertex normal of all vertices within 2/3 of the region radius (no region: 2/3 of `radius_m` from the path).
  `laplacian` (Blender Smooth) makes convex parts smaller. `surface` (Blender Surface Smooth) keeps the start
  shape, so it removes little of a large shape.
- Without a target, `repeat` runs the stroke again; `overlap_factor` is in the result.
- `voxel_remesh`: parts thinner than one voxel become about one voxel thick. Blender "preserve volume" =
  `isovalue_m` 0.3 x voxel size.
- `subdivide`: edges with 3 or more faces, or with opposite winding, stay sharp.
- `voxel_remesh` and `subdivide` give an error on a skinned object.

Example (a groove 5 mm deep along a path, a bump 6 mm high in a region, then remove half of the noise of a patch):
```json
[{"op":"sculpt_displace","object":"Rock","path_m":[[0.21,0.33,0.38],[0.27,0.36,0.39]],"radius_m":0.05,"displacement_m":-0.005,"hardness":0.4},
 {"op":"sculpt_stroke","object":"Rock","brush":"draw","path_m":[[0.27,0.19,0.415]],"radius_m":0.05,"target_displacement_m":0.006,"region":{"center_m":[0.27,0.19,0.415],"radius_m":0.05},"one_sided":true},
 {"op":"sculpt_stroke","object":"Rock","brush":"smooth","path_m":[[0.2,-0.45,-0.2]],"radius_m":0.14,"target_noise_reduction":0.5,"region":{"center_m":[0.2,-0.45,-0.2],"radius_m":0.07}}]
```
