**PBR render guide.** `render_pbr` gives the pixels of `blender -b` with `scene.render.engine = "BLENDER_EEVEE"`:
textured and lit review stills, product shots, turnarounds (`views`). It does not open a window and it does not use
a GPU. Use `render` for a quick look, `render_workbench` for clay and silhouettes, `render_pbr` for materials and light.
- Materials (as the Blender glTF importer makes them): base colour texture x factor x COLOR_0, metallic, roughness,
  normal map, emission, alpha MASK and BLEND. GGX specular and the Principled layers of EEVEE.
- Lights: the scene lights (POINT, SUN, SPOT, AREA with the Blender units, W and W/m2) or a `light_preset`. The
  presets aim at the shown objects and scale with their size: `three_point` (key, fill, rim), `rim` (two back lights
  and a weak fill, good against a dark world), `hdr_env` (no lights, the world is `hdr`). `auto` (default) uses the
  scene lights, or `three_point` when the scene has none. The result lists the lights that the render used.
- World: `world_color` (linear, Blender default 0.05), or `hdr` (equirectangular .hdr, .exr, .png, .jpg) with
  `hdr_strength` and `hdr_rotation_deg` (about Z). The world lights the scene (diffuse and reflections) and is the
  background when `background` is "world".
- Shadows: ray-traced, soft from the light `size` (`shadow_soft_size`, sun `angle`). `shadows: false` to turn off.
- Colour: `view_transform` AgX (Blender default), Filmic or Standard; `look` (AgX: Punchy, Greyscale, Very High
  Contrast ... Very Low Contrast; short names are good); `exposure`, `gamma`. hcsmith writes 8-bit PNG with no
  dither (Blender `dither_intensity` 1 adds noise of +-1 code; set it to 0 in Blender to compare pixels).
- Colour LUTs: AgX and Filmic need the Blender 5.2 colour management LUTs. The default build has a copy. Else give
  `ocio_dir` (or env HCSMITH_OCIO_DIR) = the folder `5.2/datafiles/colormanagement` of a Blender install. Standard
  needs no LUTs.
- GAPs (no error, the look is different): no indirect light (Cycles bounce light, EEVEE ray tracing), no subsurface,
  transmission, volumes or bloom; node shaders that glTF does not carry (Wireframe, Backfacing, Geometry nodes) show
  as their glTF base colour. The engine name CYCLES is not registered.
- Python (`hcsmith py`): `scene.render.engine = "BLENDER_EEVEE"`, `scene.eevee.taa_render_samples`,
  `scene.eevee.use_shadows`, `scene.world.color`, `scene.view_settings`, light and camera objects,
  `bpy.ops.render.render(write_still=True)`; `save_render` applies the view transform of the scene.
Example: {"op":"render_pbr","out":"shot.png","size_px":768,"light_preset":"three_point","look":"Punchy",
"camera":{"type":"PERSP","location":[2.5,-3,1.6],"look_at":[0,0,0.8],"lens_mm":60}}
