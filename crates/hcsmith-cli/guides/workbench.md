**Workbench guide.** `render_workbench` gives the pixels of `blender -b` with `scene.render.engine =
"BLENDER_WORKBENCH"` (SOLID): clay previews, silhouettes, vertex colour and texture previews. It does not open a
window and it does not use a GPU. Use `render` for a quick look; use `render_workbench` when the image must match
a Blender Workbench render or when you need a real camera.
- `shading` keys (Blender names, Blender defaults): `light` STUDIO|FLAT; `color_type`
  MATERIAL|OBJECT|SINGLE|VERTEX|TEXTURE (MATERIAL); `single_color` [0.8,0.8,0.8]; `studio_light` "Default" or
  basic.sl, outdoor.sl, paint.sl, rim.sl, studio.sl; `studiolight_rotate_z` (degrees); `use_world_space_lighting`;
  `show_specular_highlight` (true); `show_backface_culling`; `show_cavity` with `cavity_type` WORLD|SCREEN|BOTH,
  `cavity_ridge_factor` and `cavity_valley_factor` (1), `curvature_ridge_factor` and `curvature_valley_factor` (0),
  `matcap_ssao_distance` (0.2), `matcap_ssao_attenuation` (1), `matcap_ssao_samples` (16).
- Colour rules (as Blender after the glTF import): MATERIAL = baseColorFactor when the material has no base
  colour texture, else 0.8 grey; roughness 0.4, metallic 0. TEXTURE = the first image of the material in the order
  emission, base colour, metallic-roughness, normal, occlusion. TEXTURE without a UV map and VERTEX without
  COLOR_0 use MATERIAL.
- The result has the camera that the op used (`camera.view_frame_local`: the 4 frame corners at distance 1).
- GAPs (NotImplementedError): `light` MATCAP, `color_type` RANDOM, `show_shadows`, `show_object_outline`,
  `show_xray`, `use_dof`, `render_aa` FXAA, materials with alpha < 1.
- Python (`hcsmith py`): `scene.render.engine = "BLENDER_WORKBENCH"`, `scene.display.shading`,
  `scene.display.render_aa`, a camera object, `bpy.ops.render.render(write_still=True)`.
  `bpy_extras.object_utils.world_to_camera_view`, `Camera.view_frame` and `Object.calc_matrix_camera` give the
  Blender camera values (within 0.01 px).
Example: {"op":"render_workbench","out":"clay.png","size_px":512,"shading":{"color_type":"SINGLE",
"show_cavity":true},"camera":{"type":"PERSP","location":[3,-4,2],"look_at":[0,0,1]}}
