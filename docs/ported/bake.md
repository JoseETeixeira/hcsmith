# PORTED.md — hcsmith-bake

Blender source: v5.2.0, commit `fbe6228` (sparse clone).
Rust crate: `crates/hcsmith-bake`
(below: `CRATE`). Licence of the crate: GPL-3.0-or-later (workspace licence; the Apache-2.0 Cycles parts need GPL-3.0 when they are combined with GPL code).
Cycles files are Apache-2.0; each Rust function that ports one names the file in its doc comment.

## Blender (GPL-2.0-or-later)

| Blender file | Function | Rust path | Note |
|---|---|---|---|
| `source/blender/render/intern/bake.cc` | `mesh_calc_tri_tessface` | `CRATE/src/tess.rs` `BakeMesh::from_scene` | glTF vertices 1:1, corner normals from `custom_normals.rs`, V flip |
| `source/blender/render/intern/bake.cc` | `RE_bake_pixels_populate`, `store_bake_pixel`, `RE_bake_mask_fill` | `CRATE/src/raster.rs` `populate` | last triangle wins; (u, v) = weights of corners 0 and 1 |
| `source/blender/render/intern/bake.cc` | `bake_differentials` | `CRATE/src/raster.rs` | du/dx, du/dy, dv/dx, dv/dy |
| `source/blender/render/intern/bake.cc` | `calc_point_from_barycentric_extrusion`, `cast_ray_highpoly`, `RE_bake_pixels_populate_from_objects` | `CRATE/src/cage.rs` `cage_ray`, `cast_all` | f32 with the Blender operation order (3 `normalize_v3`); nearest triangle from the f64 BVH, then the f32 watertight distance (`isect_ray_tri_watertight_v3`) and `len_squared < max²` decide hit or miss; of two coincident triangles the smaller f32 t wins |
| `source/blender/render/intern/bake.cc` | `RE_bake_normal_world_to_tangent`, `RE_bake_normal_world_to_object`, `RE_bake_normal_world_to_world`, `normal_compress` | `CRATE/src/passes.rs` `world_to_tangent`, `world_to_object`, `compress` | tsm = cols(T, sign * cross(N, T), N), inverse, normalize |
| `source/blender/render/intern/zbuf.cc` | `zbuf_alloc_span`, `zbuf_add_to_span`, `zspan_scanconvert` | `CRATE/src/raster.rs` | UV offsets -(0.5 + 0.001) / -(0.5 + 0.002), f32/f64 mix as in C |
| `source/blender/editors/object/object_bake_api.cc` | `bias_tangent_normal_pixels` | `CRATE/src/lib.rs` `bake_inner` (8-bit branch) | |
| `source/blender/editors/object/object_bake_api.cc` | `write_internal_bake_pixels` (quantize, margin, row order) | `CRATE/src/lib.rs` `bake_inner`, `to_u8`, `to_u16`, `flip_rows` | `unit_float_to_uchar_clamp`, `unit_float_to_ushort_clamp` |
| `source/blender/imbuf/intern/filter.cc` | `IMB_filter_extend` | `CRATE/src/margin.rs` `extend` | frontier form, byte-identical result (weights 1 corner, 2 edge; round on bytes) |
| `source/blender/render/intern/texture_margin.cc` | `generate_margin`, `TextureMarginMap` (`grow_dijkstra`, `lookup_pixels`, `lookup_pixel`, `lookup_pixel_polygon_neighborhood`, `build_tables`) | `CRATE/src/margin.rs` `adjacent_faces` | libstdc++ heap steps kept; `yy < w_` kept |
| `source/blender/blenlib/intern/math_interp.cc`, `BLI_math_interp.hh` | `interpolate_bilinear_border_byte` (SSE4), `interpolate_bilinear_border_fl` (SSE2) | `CRATE/src/margin.rs` | |
| `source/blender/editors/object/object_bake_api.cc` | `bake_init_api_data` (tangent normal forces margin extend) | `CRATE/src/lib.rs` `apply_margin` | |
| `source/blender/blenkernel/intern/mesh_tangent.cc` | `calc_uv_tangents` | `CRATE/src/tangent.rs` `mikk_tangents` | uses the `bevy_mikktspace` 1.0 crate (MIT/Apache-2.0), not a port of `mikktspace.hh` |
| `source/blender/blenkernel/intern/mesh_normals.cc` | `normals_calc_verts` (fallback when the glTF has no NORMAL) | `CRATE/src/tess.rs` `vert_normals` | |
| `source/blender/blenkernel/intern/mesh_normals.cc`, `source/blender/editors/mesh/mesh_data.cc`, `source/blender/editors/object/object_bake_api.cc` | `mesh_edges_sharp_tag` (shade smooth by angle), `ED_mesh_split_faces` (corner groups at sharp edges), `normals_calc_verts` of the split mesh | `CRATE/src/tess.rs` `BakeMesh::smooth_by_angle` | bake param `low_smooth_angle_deg`: low vertices joined by position as the glTF importer `merge_vertices`; cage rays use these vertex normals |
| `source/blender/blenlib/intern/math_color.cc`, `scripts/addons_core/io_scene_gltf2/blender/imp/mesh.py` (Apache-2.0) | `linearrgb_to_srgb_uchar4` (glTF COLOR_0 as BYTE_COLOR), `unit_float_to_uchar_clamp` | `CRATE/src/nodes.rs` `byte_color`, `unit_to_u8` | colour attribute names `Color`, `Color.001`; UV map names `UVMap`, `UVMap.001`; V = 1 - V(glTF) |
| `source/blender/blenkernel/intern/mesh_normals.cc` | `corner_fan_space_define`, `corner_space_custom_normal_to_data`, `corner_space_custom_data_to_normal`, fan traversal of `normals_calc_corners` (`collect_corner_info`, `calc_connecting_edge_info`, `traverse_fan_local_corners`, `accumulate_fan_normal`, `handle_fan_result_and_custom_normals`), `mesh_normals_corner_custom_set` (`use_vertices`) | `CRATE/src/custom_normals.rs` | corner normals bit-exact against Blender `Mesh.corner_normals` (ico, p7_low, Tripo high) |
| `source/blender/blenkernel/intern/mesh_normals.cc` | `normals_calc_faces` / `normal_calc_ngon` (Newell, also for triangles) | `CRATE/src/custom_normals.rs` `face_normal` | |
| `source/blender/blenlib/BLI_math_base.hh` | `safe_acos_approx` | `CRATE/src/custom_normals.rs` | |
| `scripts/addons_core/io_scene_gltf2/blender/imp/mesh.py` (Apache-2.0) | `set_poly_smoothing` (shading NORMALS), `mesh.validate()` face removal, `normals_split_custom_set_from_vertices` | `CRATE/src/custom_normals.rs` `import_corner_normals`, `validate_keep` | sharp_face = all three normals . face normal > 0.9999999 (f32) |

## Cycles (Apache-2.0)

| Cycles file | Function | Rust path | Note |
|---|---|---|---|
| `intern/cycles/kernel/integrator/init_from_bake.h` | bake ray setup, fast normal path | `CRATE/src/passes.rs` `world_normal`, `shade_normals` | `sd->wi` = smooth normal |
| `intern/cycles/kernel/svm/tex_coord.h:220` | `svm_node_normal_map` (tangent space) | `CRATE/src/passes.rs` `shade_normals_inner` | strength rule, backfacing flip |
| `intern/cycles/kernel/geom/triangle.h:211` | `triangle_smooth_normal_unnormalized_object_space` | `CRATE/src/passes.rs` `shade_normals_inner` | returns the normalized interpolated normal (the name is misleading) |
| `intern/cycles/kernel/closure/bsdf_util.h:322,399` | `ensure_valid_specular_reflection`, `maybe_ensure_valid_specular_reflection` | `CRATE/src/passes.rs` `valid_specular_reflection` | |
| `intern/cycles/kernel/svm/closure.h:273` | Principled BSDF closure normals and weights | `CRATE/src/passes.rs` `shade_normals_inner`, `CRATE/src/ggx.rs` `principled_weights` | multiscatter GGX energy (`microfacet_ggx_preserve_energy`), F82 metal Fss, generalized Schlick layering albedo |
| `intern/cycles/scene/shader.tables` | `table_ggx_E`, `table_ggx_Eavg`, `table_ggx_gen_schlick_ior_s` | `CRATE/src/ggx.rs` | copied values (Apache-2.0 notice kept) |
| `intern/cycles/kernel/util/lookup_table.h` | `lookup_table_read`, `_2D`, `_3D` | `CRATE/src/ggx.rs` `read`, `read_2d`, `read_3d` | |
| `intern/cycles/kernel/integrator/surface_shader.h:1112,1126` | `surface_shader_average_normal`, `surface_shader_ao` | `CRATE/src/passes.rs` `shade_normals_inner` | |
| `intern/cycles/kernel/integrator/shade_surface.h:668` | `integrate_surface_ao` | `CRATE/src/passes.rs` `ao_value` | cosine hemisphere; samples are Hammersley + per-texel rotation, not Sobol-Burley |
| `source/blender/blenkernel/intern/mesh_normals.cc` | `mix_normals_corner_to_vert` | `CRATE/src/custom_normals.rs` `mix_corner_to_vert` | `Mesh::vert_normals()` with custom normals; bit-exact |
| `intern/cycles/kernel/light/sample.h:169,225` | `shadow_ray_smooth_surface_offset`, `shadow_ray_offset` | `CRATE/src/passes.rs` `smooth_surface_offset`, `ao_value` | shadow terminator geometry offset 0.1 (Blender default), self-triangle skip; t >= 0 is a hit (tmin 0, Embree `tnear <= t`) |
| `intern/cycles/kernel/svm/image.h` + `util/color.h` | image lookup "Linear", sRGB to linear after interpolation | `CRATE/src/material.rs` `Materials::sample`, `srgb_to_linear` | |
| `intern/cycles/scene/shader_nodes.cpp`, `kernel/svm/svm.h` | node compile: implicit socket conversions (colour to float = luminance, vector to float = average), Emission, Add/Mix Shader, Principled emission, Map Range clamp node only for LINEAR and STEPPED | `CRATE/src/nodes.rs` `compile`, `Compiler::node`, `evaluate` | Pass emission with a node tree (hcsmith node API, `extras.hcsmith_nodes`); other node types give a NotImplemented error |
| `intern/cycles/kernel/svm/image.h`, `kernel/device/cpu/image.h`, `scene/image.cpp` | `svm_node_tex_image`, `svm_node_tex_image_box`, `interp_linear`, `interp_closest`, `frac`, wrap modes, byte alpha association, `NODE_IMAGE_ALPHA_UNASSOCIATE`, `COMPRESS_AS_SRGB` | `CRATE/src/nodes.rs` `image_texture`, `box_texture`, `NodeImage::interp`, `load_image` | byte images, rows bottom first; box projection with the object space normal |
| `intern/cycles/util/color.h`, `util/math_base.h` | `color_srgb_to_linear_sse2`, `fastpow24_sse2`, `fastpow_sse2`, `improve_5throot_solution_sse2` | `CRATE/src/nodes.rs` `srgb_to_linear_sse2`, `fastpow24`, `fastpow`, `improve_5throot` | `_mm_cvtps_epi32` rounds to nearest even |
| `intern/cycles/kernel/svm/mix.h`, `color_util.h`, `math.h`, `math_util.h`, `map_range.h`, `mapping.h`, `mapping_util.h`, `geometry.h`, `vertex_color.h`, `sepcomb_color.h`, `sepcomb_vector.h`, `util/transform.h` | `svm_mix` blend modes, `svm_math`, `svm_vector_math`, `svm_node_map_range` (smoothstep, smootherstep), `svm_mapping`, `euler_to_transform`, `svm_node_geometry`, `svm_node_vertex_color`, combine and separate colour and vector | `CRATE/src/nodes.rs` `svm_mix`, `svm_math`, `smoothstep`, `smootherstep`, `euler_rows`, `Compiler::node` | |

## Cycles light passes `diffuse` and `combined` (lane M6-D, Apache-2.0)

Cycles source: Blender v5.2.0 tag, `intern/cycles`.

| Cycles file | Function | Rust path | Note |
|---|---|---|---|
| `blender/session.cpp` | `bake_setup_pass` | `CRATE/src/combined.rs` `trace`, `evaluate` | DIFFUSE pass types (DIFFUSE, DIFFUSE_DIRECT, DIFFUSE_INDIRECT, DIFFUSE_COLOR) and COMBINED with the `pass_filter` flags |
| `scene/integrator.cpp` | `device_update` (filter closures, no direct light, no indirect light, clamps, filter glossy) | `CRATE/src/combined.rs` `trace` | Blender defaults: bounces 12 / diffuse 4 / glossy 4, indirect clamp 10, filter glossy 1.0 |
| `scene/pass.cpp`, `kernel/film/read.h`, `util/color.h` | `divide_type`, `film_get_pass_pixel_light_path`, `safe_divide_even_color` | `CRATE/src/combined.rs` `evaluate`, `safe_divide_even_color` | light divided by the summed diffuse colour when COLOR is off |
| `kernel/film/light_passes.h`, `kernel/film/data_passes.h` | `film_write_combined_pass`, `film_write_direct_light`, `film_clamp_light`, diffuse colour pass | `CRATE/src/combined.rs` `Acc` | diffuse share of the first bounce; bounce 1 = direct |
| `kernel/integrator/init_from_bake.h` | `integrator_init_from_bake`, `bake_jitter_barycentric` | `CRATE/src/combined.rs` `evaluate`, `jitter` | view ray along the smooth normal; sample 0 at the texel centre |
| `kernel/integrator/surface_shader.h`, `intersect_closest.h`, `path_state.h` | `surface_shader_prepare_closures`, `integrator_intersect_skip_lights`, `path_state_next` | `CRATE/src/combined.rs` `trace` | closure filter at the baked surface; emission filter everywhere; bounce limits |
| `kernel/svm/closure.h` | `svm_node_closure_bsdf` (Principled), `principled_bsdf_emission` | `CRATE/src/combined.rs` `closures` | metal F82 (B = 0), dielectric IOR 1.5, Lambert, `closure_layering_weight`; no transmission, coat, sheen, subsurface |
| `kernel/closure/bsdf_microfacet.h`, `bsdf_util.h` | `bsdf_microfacet_eval` (GGX), `microfacet_ggx_preserve_energy`, `generalized_schlick_fresnel`, `fresnel_f82`, `fresnel_dielectric` | `CRATE/src/combined.rs` `Micro`, `preserve_energy`, `fresnel_dielectric` | sampling: visible normals (Heitz 2018), not the Cycles sampler code |
| `scene/light.cpp`, `blender/light.cpp`, `kernel/light/point.h`, `spot.h`, `sun.h`, `area.h` | `copy_to_kernel`, `sync_light`, light sample and eval factors | `CRATE/src/light.rs` | sphere point/spot, sun cone, square area light (one side, spread 180 degrees); every light is sampled (no light tree) |

## Projection retexture (B3; the owner's game tools)

Licence: ported from the owner's game tools; relicensed GPL-3.0-or-later by the copyright owner, 2026-12-08.

| Source | Function | Rust path | Note |
|---|---|---|---|
| `game-project tools/export_mesh_projection_sources.py` | `export` (cameras, directions, span 1.14, distance 4 m, per-corner surface streams, `source.json`) | `CRATE/src/project.rs` `write_sources`, `surfaces`, `look_basis` | Workbench render is not ported: own flat raster (`render_view`), MAE 0.7-1.1/255 against Blender 5.2 |
| `game-project tools/build_mesh_projection.py` | `bake`, `depths`, `visible_depth`, `background_guard` | `CRATE/src/project.rs` `bake_projection_inner`, `depth_map`, `visible_depth`, `background_guard` | numpy float32/float64 order kept; byte-exact |
| `game-project tools/build_building_uv.py` | `samples`, `camera_project`, `image_sample` | `CRATE/src/project.rs` `samples`, `View::project`, `image_sample` | |
| `game-project tools/projection_atlas.py` | `raster_samples`, `srgb_to_linear`, `linear_to_srgb`, `normalize_normal_map`, `claim_texels`, `pad_maps` | `CRATE/src/project.rs`, `CRATE/src/edt.rs` `pad_maps` | |
| SciPy `ndimage/src/ni_morphology.c` (BSD-3-Clause) | `_ComputeFT`, `_VoronoiFT` (distance_transform_edt with indices) | `CRATE/src/edt.rs` `feature_transform` | same tie rule, so the gutter copies the same texel |
| SciPy `map_coordinates(order=1, mode='nearest')`, OpenCV `resize(INTER_LINEAR)` | | `CRATE/src/project.rs` `bilinear_nearest`, `resize_linear` | |
| Blender glTF import + mesh validate | duplicate faces removed | `CRATE/src/project.rs` `surfaces` | rule only |

Registration (SIFT RANSAC, contour ICP) stays in Python (`build_mesh_projection.register`). Modes
`unseen = tone/fill` (cKDTree tone transfer) and `--registered-foreground-support` are not ported.

## Not ported

- `intern/mikktspace/mikktspace.hh`: hcsmith uses bevy_mikktspace (tangents 99.983-100 % of corners <= 0.01 deg).
