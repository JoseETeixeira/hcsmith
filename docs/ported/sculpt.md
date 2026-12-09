# hcsmith-sculpt: ported Blender code

Blender 5.2.0, commit fbe6228. Licence of the sources: GPL-2.0-or-later.
The crate `crates/hcsmith-sculpt` is GPL-3.0-or-later (repository licence; the Blender sources allow it).

| Blender source (source/blender/...) | Function(s) | Rust path |
|---|---|---|
| blenkernel/intern/brush.cc:1608 | `BKE_brush_curve_strength` (all presets except Custom) | `src/brush.rs` `Curve::strength` |
| blenkernel/intern/brush.cc:1823 | `supports_accumulate` | `src/brush.rs` `Brush::accum` |
| blenkernel/intern/mesh_normals.cc:194 | `normals_calc_verts` (acos instead of `safe_acos_approx`) | `src/mesh.rs` `calc_vert_normals` |
| editors/sculpt_paint/mesh/sculpt.cc:598 | `create_boundary_info` | `src/mesh.rs` `build_topology` |
| editors/sculpt_paint/mesh/sculpt.cc:554 | `append_neighbors_to_vector` | `src/mesh.rs` `build_topology` |
| editors/sculpt_paint/mesh/sculpt.cc:8098 | `calc_vert_neighbors_interior_impl` | `src/mesh.rs` `interior_neighbors` |
| editors/sculpt_paint/mesh/sculpt.cc:2316, 2329 | `brush_flip`, `brush_strength` (feather 1, linear pressure curve) | `src/brush.rs` `Brush::flip`, `Brush::bstrength` |
| editors/sculpt_paint/mesh/sculpt.cc:5748 | `cache->accum` rules | `src/brush.rs` `Brush::accum` |
| editors/sculpt_paint/mesh/sculpt.cc:6911 | `calc_factors_common_mesh_indexed` (mask, front face, distances, radius filter, hardness, curve) | `src/sculpt.rs` `common_factors` |
| editors/sculpt_paint/mesh/sculpt.cc:7510, 7549 | `calc_brush_cube_distances`, `apply_hardness_to_distances` | `src/brush.rs` `cube_distance`, `apply_hardness` |
| editors/sculpt_paint/mesh/sculpt.cc:1440-1620, 2185-2300 | `area_normal_calc_weight`, `area_center_calc_weighted`, `calc_area_normal_and_center_node_mesh`, `calc_area_normal_and_center`, `calc_area_normal` | `src/sculpt.rs` `area_normal_center` |
| editors/sculpt_paint/mesh/sculpt.cc:3048 | `calc_brush_plane` (AREA plane) | `src/sculpt.rs` `calc_brush_plane` |
| editors/sculpt_paint/mesh/sculpt.cc:2720 | `update_sculpt_normal` | `src/sculpt.rs` `update_sculpt_normal` |
| editors/sculpt_paint/mesh/sculpt.cc:925 | `sculpt_brush_needs_normal` | `src/brush.rs` `Brush::needs_normal` |
| editors/sculpt_paint/mesh/sculpt.cc:3405 | `do_brush_action` (node mask, normal, dispatch, auto-smooth) | `src/sculpt.rs` `do_brush_action` |
| editors/sculpt_paint/mesh/sculpt.cc:3676, 3844 | `cache_calc_brushdata_symm`, `do_symmetrical_brush_actions` (mirror passes only) | `src/sculpt.rs` `Sculptor::step`, `symmetry_passes`, `symmetry_flip` |
| editors/sculpt_paint/mesh/sculpt.cc:4220 | `brush_delta_update` (grab delta rules) | `src/sculpt.rs` `Sculptor::step` |
| editors/sculpt_paint/mesh/sculpt.cc:5169 | `restore_from_undo_step_if_necessary` (grab) | `src/sculpt.rs` `Sculptor::step` |
| editors/sculpt_paint/mesh/sculpt.cc:7711, 7737 | `project_translations`, `clip_and_lock_translations` (axis locks only) | `src/sculpt.rs` `do_crease_or_blob`, `apply` |
| editors/sculpt_paint/mesh/brushes/draw.cc:185 | `do_draw_brush`, `calc_faces` | `src/sculpt.rs` `do_draw` |
| editors/sculpt_paint/mesh/brushes/inflate.cc:132 | `do_inflate_brush`, `calc_faces` | `src/sculpt.rs` `do_inflate` |
| editors/sculpt_paint/mesh/brushes/smooth.cc:34, 239 | `iteration_strengths`, `do_smooth_brush_mesh` | `src/sculpt.rs` `do_smooth` |
| editors/sculpt_paint/mesh/sculpt_smooth.cc:38 | `neighbor_data_average_mesh_check_loose` | `src/sculpt.rs` `do_smooth` |
| editors/sculpt_paint/mesh/brushes/surface_smooth.cc:58, 429 | `do_surface_smooth_brush_mesh`, `do_surface_smooth_brush` (Smooth deform type Surface; source: Blender main of 2026-12-08, not compared line by line with 5.2 fbe6228; defaults 0.5 / 0.5 / 4 iterations read from the 5.2 essentials Smooth brush with blender -b) | `src/sculpt.rs` `do_surface_smooth` |
| editors/sculpt_paint/mesh/sculpt_smooth.cc:420, 442 | `surface_smooth_laplacian_step`, `surface_smooth_displace_step` | `src/sculpt.rs` `do_surface_smooth` |
| editors/sculpt_paint/mesh/brushes/crease.cc:193 | `do_crease_or_blob_brush`, `calc_faces` | `src/sculpt.rs` `do_crease_or_blob` |
| editors/sculpt_paint/mesh/brushes/clay_strips.cc:63-307 | `calc_local_positions`, `apply_z_axis_factors`, `apply_plane_trim_factors`, `calc_faces`, `do_clay_strips_brush`, `calc_local_matrix`, `calc_node_mask` | `src/sculpt.rs` `do_clay_strips`, `local_matrix_inv`, `do_brush_action` |
| editors/sculpt_paint/mesh/brushes/plane.cc:100-480 | `calc_local_distances`, `scale_factors_by_height_and_depth`, `calc_translations`, `calc_faces`, `do_plane_brush`, `calc_node_mask` | `src/sculpt.rs` `do_plane` |
| editors/sculpt_paint/mesh/brushes/grab.cc:44-168 | `calc_faces`, `do_grab_brush` | `src/sculpt.rs` `do_grab` |
| editors/sculpt_paint/mesh/brushes/pinch.cc:59-174 | `calc_translations`, `calc_faces`, `do_pinch_brush` | `src/sculpt.rs` `do_pinch` |
| editors/sculpt_paint/mesh/brushes/layer.cc:40-389 | `offset_displacement_factors`, `clamp_displacement_factors`, `calc_translations`, `calc_faces` (no persistent base) | `src/sculpt.rs` `do_layer` |
| editors/sculpt_paint/mesh/brushes/mask.cc:40-207 | `apply_factors`, `clamp_mask`, `calc_faces` | `src/sculpt.rs` `do_mask` |
| editors/sculpt_paint/paint_stroke.cc:606, 668, 690 | `paint_space_stroke_spacing` (spacing rule), `paint_stroke_overlapped_curve`, `paint_stroke_integrate_overlap` | `src/stroke.rs` `run_stroke`, `src/brush.rs` `overlap_factor` |
| datafiles/assets/brushes/essentials_brushes-mesh_sculpt.blend | preset values (read with blender -b, sculpt/brush_defaults_5.2.json) | `src/brush.rs` `Brush::preset` |
| blenkernel/intern/mesh_remesh_voxel.cc:160-300 | `BKE_mesh_remesh_voxel`, `remesh_voxel_level_set_create`, `remesh_voxel_volume_to_mesh` (quad winding) | `src/remesh.rs` `voxel_remesh`, `voxel_remesh_op` |
| editors/object/object_remesh.cc:120-160 | `voxel_remesh_exec` (isovalue 0, 0.3 x voxel with preserve volume) | `src/remesh.rs` op param `isovalue_m` |
| OpenVDB 13 tools/MeshToVolume.h:2154-2220 | `VoxelizePolygons::voxelizeTriangle`, `updateDistance` (squared distance, 0.75 rule, tie = lower index) | `src/remesh.rs` step 1 |
| OpenVDB 13 tools/MeshToVolume.h:870-1140, 3052 | `SweepExteriorSign`, `seedFill`, `scanFill`, `traceExteriorBoundaries` (as one dense 6-connected flood) | `src/remesh.rs` step 2a |
| OpenVDB 13 tools/MeshToVolume.h:1368 | `ComputeIntersectingVoxelSign` | `src/remesh.rs` step 2b |
| OpenVDB 13 tools/MeshToVolume.h:1707, 1759 | `ValidateIntersectingVoxels`, `RemoveSelfIntersectingSurface` | `src/remesh.rs` steps 3a, 3b |
| OpenVDB 13 tools/MeshToVolume.h:3505-3600 | `TransformValues`, `signedFloodFillWithValues` (dense approximation: inactive = +-half width by flood side), `OffsetValues`, `Renormalize`, `MinCombine`, `InactivateValues` | `src/remesh.rs` steps 3c-3e |
| OpenVDB 13 math/FiniteDifference.h:325 | `GodunovsNormSqrd` | `src/remesh.rs` step 3d |
| OpenVDB tools/VolumeToMesh.h (adaptivity 0, by behaviour, not line by line) | one point per edge group of a cell, quads per crossing edge | `src/remesh.rs` step 4, `edge_group_table` |
| blenkernel/intern/subdiv_modifier.cc:26-40, subdiv.cc:55-80 | `BKE_subsurf_modifier_settings_init`, `vtx_boundary_interpolation_from_subsurf` (use_limit_surface off = uniform refinement) | `src/subdiv.rs` `refine`, `Boundary` |
| OpenSubdiv far/topologyRefinerFactory.cpp:230-310 | `prepareComponentTagsAndSharpness` (edge sharpness, non-manifold vertex rule) | `src/subdiv.rs` `refine` |
| OpenSubdiv vtr/level.cpp:1666-1712, 1880, 2016 | non-manifold edge tags (3+ faces, same direction), `orientIncidentComponents`, `testVertexNonManifoldCrease` | `src/subdiv.rs` `refine`, `test_nonmanifold_crease` |
| OpenSubdiv sdc Catmark masks (by rule: smooth, crease, corner; TRI_SUB_CATMARK) | vertex, edge and face point masks | `src/subdiv.rs` `refine` |

## Not ported (hcsmith code)

`src/control.rs` is hcsmith code, not a Blender port: `target_displacement_m`, `target_noise_reduction`, `region`,
`one_sided`, the noise measure (RMS distance from a polynomial surface fitted to the start positions around the
region) and `smooth_mode` "fit". These controls call the ported kernels and do not change them (numpy reference
parity: 108 of 108 cases, max 1.7e-16 m).

Sculpt round 3 (hcsmith code, not Blender):
- `src/control.rs` path measure: with 2 or more path points, `target_displacement_m` measures the displaced surface
  at a path sample every radius / 8 and reports min, mean and max along the path. Blender 5.2 `paint_space_stroke`
  stops at the last full spacing and has no end dab, so the ends get about half depth. The controller spaces the
  dabs equally with a dab on each end (`StrokeInput::end_dab`), a pressure gain along the path (`gain`) and a dab
  with half the radius on each end (`end_small`; not for brushes that use the stroke direction). The gains come
  from a falloff model (non-negative least squares) and then from the measured depths.
- `src/control.rs` smooth "fit" with a noise target: one move toward the fitted surface; the factor scale is
  bisected until the noise RMS is the asked value.
- `src/displace.rs` `sculpt_displace`: one exact move per vertex along its normal (`displacement_m`) or toward a
  reference surface (`to_surface`: "fit" or another object), with the curve and hardness of `src/brush.rs`.
These additions do not change the kernels: without the new fields, `run_stroke` spaces the dabs as before.

Parity runner: `crates/hcsmith-sculpt/tests/ref/parity.py` (Rust `examples/ref_dump` against the numpy reference
`tests/ref/sculpt_ref.py`; meshes in `testdata/sculpt`, the tripo case from `HCSMITH_PRIVATE_TESTDATA`, else
`~/.local/share/hcsmith/private-testdata`). 2026-12-08: 108 of 108 cases pass, max 1.7e-16 m.
