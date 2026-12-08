Notes (bake):
- Put both meshes in one scene: `load` the low file, then `append` the high file. Use the added names or a glob in `high`.
- `bake` needs `out`, `out_raw` or `target_material`. Delete the high objects before `save`, else the file keeps them.
- Two different distance settings. Do not mix them up:
  1. Ray settings (all passes; they find the high surface for each low texel): `cage_extrusion_m` and
     `max_ray_distance_m`. The ray starts `cage_extrusion_m` outside the low surface and goes in for at most
     `max_ray_distance_m`. Set `cage_extrusion_m` a little larger than the largest distance of the high surface
     outside the low surface. Set `max_ray_distance_m` to `cage_extrusion_m` plus the largest distance of the high
     surface inside the low surface. A task that gives "the ray distance" gives these values.
  2. AO distance (pass `ao` only): `ao_distance_m`, default 10 m = Blender with no world (Blender World > Ambient
     Occlusion > Distance). It is how far away a surface can be and still darken a texel. It is not a ray setting.
     The default is correct unless the task gives an AO distance. A short AO distance changes the result: the map
     gets lighter, with contact shadows only, and it does not match a Blender bake with the default.
- A texel with no hit is "missed": normal (128,128,255), other passes black.
- Self-check: `baked_share_of_uv` below about 0.95: increase `cage_extrusion_m` or `max_ray_distance_m`. Tangent
  normal: `share_z_positive` below 0.8 = rays miss or hit the back side. `texels_in_uv` 0 = no UV set `uv_set`.
- Blender parity (Tripo normal map): 97.7 % of texels within 0.5 deg. Margin "adjacent faces" is not available.

Example (a high mesh about 5 mm outside and 10 mm inside the low mesh: cage 0.006 m, max ray 0.006 + 0.010 = 0.016 m;
the AO pass keeps the default AO distance):
```json
[{"op":"load","path":"crate_low.glb"},
 {"op":"append","path":"crate_high.glb","prefix":"hi_"},
 {"op":"bake","pass":"normal","low":"crate","high":["hi_*"],"size_px":2048,"cage_extrusion_m":0.006,"max_ray_distance_m":0.016,
  "out":"crate_normal.png","target_material":"crate_mat"},
 {"op":"bake","pass":"ao","low":"crate","high":["hi_*"],"size_px":1024,"cage_extrusion_m":0.006,"max_ray_distance_m":0.016,
  "out":"crate_ao.png","target_material":"crate_mat"},
 {"op":"delete","objects":["hi_*"]},
 {"op":"save","path":"crate_baked.glb"}]
```
