Notes (sculpt): the ops weld the glTF copies of a vertex (seams) like `inspect`, change the shape, write it back
and calculate smooth normals again.
- Give the result, not the brush settings. The op finds the passes and the strength:
  - `target_displacement_m` (draw, inflate, crease, crease_sharp, blob, clay_strips): peak displacement along the
    vertex normal (add = out, subtract = in; crease is subtract), down to 0 at `radius_m` from the path.
  - `target_noise_reduction` (smooth): 0..1 of the noise RMS to remove (`noise.reduction`).
  - `region` (sphere `center_m` + `radius_m`, or tube `path_m` + `radius_m`, or a list): the vertices outside do
    not change. For smooth, use `radius_m` = 1.3 x the region radius. The region `path_m` is not projected: give
    points on the surface, about one per `radius_m`. If more than half of `path_dabs` are in
    `path_dabs_outside`, the target does not count.
  - `one_sided`: no vertex moves against the brush direction.
  - `self_check.ok` and `self_check.failed` compare asked and reached. Do not check again with your own scripts.
- `smooth_mode`: `fit` (default with a noise target) moves vertices toward the surface fitted around the region.
  `laplacian` (Blender Smooth) makes convex parts smaller. `surface` (Blender Surface Smooth) keeps the start
  shape, so it removes little of a large shape.
- Without a target, `repeat` runs the stroke again; `overlap_factor` is in the result.
- `voxel_remesh`: parts thinner than one voxel become about one voxel thick. Blender "preserve volume" =
  `isovalue_m` 0.3 x voxel size.
- `subdivide`: edges with 3 or more faces, or with opposite winding, stay sharp.
- `voxel_remesh` and `subdivide` give an error on a skinned object.

Example (a bump 6 mm high in a region, then remove half of the noise of a patch with a guaranteed region):
```json
[{"op":"sculpt_stroke","object":"Rock","brush":"draw","path_m":[[0.27,0.19,0.415]],"radius_m":0.05,"target_displacement_m":0.006,"region":{"center_m":[0.27,0.19,0.415],"radius_m":0.05},"one_sided":true},
 {"op":"sculpt_stroke","object":"Rock","brush":"smooth","path_m":[[0.2,-0.45,-0.2]],"radius_m":0.14,"target_noise_reduction":0.5,"region":{"center_m":[0.2,-0.45,-0.2],"radius_m":0.07}}]
```
