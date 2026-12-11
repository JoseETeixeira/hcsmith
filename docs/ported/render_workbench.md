# PORTED.md — Workbench engine and camera (lane M6-A)

Source: Blender 5.2.0 (`v5.2.0`), GPL-2.0-or-later. Rust: `crates/hcsmith-core/src/render/workbench.rs`,
`render/studiolight.rs`, `render/camera.rs`. Python: `crates/hcsmith-py/python/hcsmith/_render_workbench.py`.
Engine name: `BLENDER_WORKBENCH` (`scene.render.engine`). Op: `render_workbench` (extended doc group `workbench`: `hcsmith spec workbench`).
hcsmith uses a CPU raster. It does not open a window and it does not use a GPU.

| Blender function or data | Blender source | hcsmith (Rust or Python) |
|---|---|---|
| `BKE_camera_view_frame_ex` (draw size 1) | `blenkernel/intern/camera.cc` | `Camera::view_frame`; `Camera.view_frame` (Python) |
| `world_to_camera_view` | `scripts/modules/bpy_extras/object_utils.py` | `Camera::world_to_camera_view`; `hcsmith.bpy_extras.object_utils.world_to_camera_view` |
| `Object.calc_matrix_camera` | `makesrna/intern/rna_object_api.cc` | `Object.calc_matrix_camera` (Python, native `camera_winmat`) |
| `BLI_jitter_init`, `jitter1`, `jitter2` and the drand48 RNG (`BLI_rng_*`) | `blenlib/intern/jitter_2d.cc`, `rand.cc` | `jitter_init`, `jitterate1`, `jitterate2`, `Rng` |
| `AntiAliasingPass` sample setup (`init_samples`), `filter_blackman_harris`, `setup_taa_weights` | `draw/engines/workbench/workbench_effect_antialiasing.cc` | `taa_samples`, `filter_blackman_harris`, `taa_weights` |
| `workbench_effect_taa_frag` accumulation (log2 space, RGBA16F) and the resolve | `shaders/workbench_effect_taa_frag.glsl`, `workbench_effect_antialiasing.cc` | `render_collected` (TAA part) |
| `window_translate_m4` | `blenlib/intern/math_geom.cc` | `jittered_winmat` |
| `SceneState::init` (samples, `draw_cavity`, `draw_curvature`, background) and `ObjectState` (colour type fallbacks) | `workbench_state.cc` | `Settings::from_render`, `collect` |
| `Material` packing (`pack_data`), `float_pair_encode` and `float_pair_decode` | `workbench_materials.cc`, `shaders/workbench_common.bsl.hh` | `packed`, `float_pair` |
| `normal_encode`, `normal_decode` (sphere map, RG16F) | `shaders/workbench_common.bsl.hh` | `normal_store` |
| `get_world_lighting`, `brdf_approx`, wrapped diffuse, `fast_rcp` | `shaders/workbench_world_light.bsl.hh`, `workbench_world_light_lib.glsl` | `get_world_lighting` |
| `SceneResources::load_light` (world data, studio light rotation) | `workbench_resources.cc` | `world_data` |
| `CavityEffect::init`, `load_samples_buf`, `SceneResources::load_jitter_tx`, `BLI_hammersley_1d` | `workbench_effect_cavity.cc`, `workbench_resources.cc`, `blenlib/intern/rand.cc` | `CavityRes::new`, `radical_inverse` |
| `cavity_compute` (SSAO, Alchemy AO) | `shaders/workbench_cavity.bsl.hh` | `cavity_compute` |
| `curvature_compute`, `curvature_soft_clamp` | `shaders/workbench_curvature.bsl.hh` | `curvature_compute`, `curvature_soft_clamp` |
| The deferred resolve (`workbench::resolve::frag`) | `shaders/workbench_composite.bsl.hh` | `render_collected` (resolve part) |
| `eevee::lut::blue_noise` (channels 0 and 1) | `draw/engines/eevee/eevee_lut.cc` | `render/workbench_data/blue_noise_64x64_rg.f32` (copied values) |
| Studio light files `.sl` and the `StudioLight` parser (`READ_VAL` and the C `atof`) | `datafiles/studiolights/solid/*.sl`, `blenkernel/intern/studiolight.cc` | `render/studiolights/*.sl` (copied files), `StudioLight::parse` |
| The default solid light "Default" | `studiolight.cc` (`studiolight_add_default`) | `studiolight::default_light` |

## Not a port (hcsmith rules for Blender-equal pixels)

- The rasterizer is not Blender code. It follows the GPU rules that `blender -b` uses: the vertex stage in f32,
  8 sub-pixel bits (1/256 px), exact integer edge functions, the top-left fill rule and the f32 depth test (LESS_EQUAL).
- 16-bit float targets: the GPU of the `blender -b` oracle (NVIDIA, see the next item) stores a clear colour and a
  shader output in an RGBA16F target with round toward zero (`f16_rtz`); the blend unit rounds its sum to nearest
  (`f16_round`). hcsmith uses round toward zero for the world background (the clear), the TAA accumulation input and
  the TAA resolve.
  The Blender render result of an empty scene gives this for 7/7 channel values of 3 world colours, with
  `render_aa` OFF and 8. The G-buffer and composite writes keep round to nearest: on the clay gate set, round
  toward zero there made 2 of 20 meshes worse.
- Reference GPU of this f16 model: NVIDIA RTX 5080, OpenGL, driver 615.71.09. The PNG test set has 24 cases: 3 world
  colours, the views Standard and AgX, dither 0 and 1, `render_aa` OFF and 8. On the NVIDIA host, Blender and hcsmith
  give the same bytes in 24 of 24 cases. Blender 5.2 on Mesa 26.2.4 llvmpipe (software OpenGL) is different by one
  8-bit code in 6 of the 12 cases with `render_aa` 8 (all with dither 1). The float result for the world red 0.18 is
  0.17956543 on Mesa and 0.179931641 on NVIDIA. In the 12 cases with `render_aa` OFF, Mesa gives the same bytes.
  hcsmith keeps the NVIDIA model, because the parity oracle host uses that GPU.
- `color_type` TEXTURE: the image is the first texture node of the material, because no node is active after the
  glTF import. The order of the importer (`io_scene_gltf2/blender/imp/pbrMetallicRoughness.py`) is emission,
  base colour, metallic-roughness, normal, occlusion.

## GAPs (a clear NotImplementedError)

`light` MATCAP, `color_type` RANDOM, `show_shadows`, `show_object_outline`, `show_xray`, `use_dof`,
`render_aa` FXAA (SMAA), `shading.type` other than SOLID, and materials with alpha < 1 (the transparent pass).

## Gates (Blender 5.2 `blender -b`)

- Camera: 2000 points of 24 cameras within 0.01 px (`crates/hcsmith-core/tests/workbench.rs`).
- Silhouette IoU >= 0.995: 880 far-LOD views and 54 clothing views (clay, preview and review cameras). Drivers:
  `testdata/render/workbench/gate_sil.py`, `gate_sil_compare.py`.
- Clay colour PSNR >= 40 dB on 20 meshes (min 54.5 dB). Drivers: `testdata/render/workbench/gate_clay.py`,
  `gate_clay_compare.py`.
