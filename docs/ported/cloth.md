# Ported Blender code in hcsmith-cloth

Source: Blender v5.2.0, commit fbe6228 (GPL-2.0-or-later). hcsmith is GPL-3.0-or-later (the Blender sources allow it).
Member: cloth. Date: 2026-12-08. Each Rust function keeps the Blender name in its doc comment.

| Rust file | Blender source file | Ported functions |
|---|---|---|
| crates/hcsmith-cloth/src/geom.rs | source/blender/blenlib/BLI_math_vector_inline.c, source/blender/blenlib/intern/math_geom.cc, math_matrix.cc | cross_v3_v3v3, dot_v3v3, madd_v3_v3fl, madd_v3_v3v3fl, interp_v3_v3v3, mid_v3_v3v3v3, normalize_v3_v3, normal_tri_v3, mul_m3_v3, closest_on_tri_to_point_v3, closest_to_line_v3, isect_seg_seg_v3, isect_ray_tri_v3, isect_line_plane_v3, point_in_slice_seg, isect_tri_tri_v3_ex |
| crates/hcsmith-cloth/src/implicit.rs | source/blender/simulation/intern/implicit_blender.cc | Implicit_Data, create_bfmatrix, mul_bfmatrix_lfvector, filter, cg_filtered, SIM_mass_spring_solver_create, _set_vertex_mass, _clear_constraints, _add_constraint_ndof0, _clear_forces, _add_block, _solve_velocities, _solve_positions, _apply_result, _force_gravity, _force_drag, _force_spring_linear, _force_spring_bending, _force_spring_angular, _force_spring_goal, bend_angle, dfdx_spring, dfdv_damp, fb, fbderiv, fbstar, fbstar_jacobi, spring_length, apply_spring, poly_avg |
| crates/hcsmith-cloth/src/cloth.rs | source/blender/blenkernel/intern/cloth.cc | ClothSimSettings / ClothCollSettings defaults, ClothVertex, ClothSpring, cloth_from_object, cloth_uses_vgroup, cloth_apply_vgroup (round 2: structural, shear and bending weights, pin pow4f, self and object collision exclusion flags), cloth_shrink_factor, cloth_build_springs (structural, shear, angular bending, sewing from loose edges; lane MS-D 2026-12-09: the quad and n-gon part, cloth_add_shear_bend_spring and the angular bending data of full faces, with `ClothInput.faces`), cloth_spring_angle, cloth_update_spring_lengths, do_step_cloth |
| crates/hcsmith-cloth/src/cloth.rs | source/blender/simulation/intern/SIM_mass_spring.cc | SIM_cloth_solver_init, cloth_setup_constraints, cloth_calc_spring_force (round 2: lin_stiffness and ang_stiffness scale with abs(max - base)), cloth_calc_force, cloth_solve_collisions, SIM_cloth_solve |
| crates/hcsmith-cloth/src/collision.rs | source/blender/blenkernel/intern/collision.cc | compute_collision_point_tri_tri, collision_compute_barycentric, collision_interpolateOnTriangle, cloth_collision_impulse_vert, cloth_collision_response_static, cloth_selfcollision_response_static, cloth_collision, cloth_selfcollision, cloth_bvh_collision |
| crates/hcsmith-cloth/src/collision.rs | source/blender/blenlib/intern/BLI_kdopbvh.cc | (round 2: full port, same tree shape and pair order) BVHTree, BVHNode, BLI_bvhtree_new (tree_type 4, 26-DOP axes 0..13, epsilon inflation), BLI_bvhtree_insert, BLI_bvhtree_balance, build_implicit_tree_helper, implicit_leafs_index, implicit_needed_branches, split_leafs, partition_nth_element, bvh_medianof3, bvh_partition, bvh_insertionsort, get_largest_axis, refit_kdop_hull, node_join, BLI_bvhtree_update_node, BLI_bvhtree_update_tree, tree_overlap_traverse, tree_overlap_traverse_self, BLI_bvhtree_overlap_ex and BLI_bvhtree_overlap_self (one task per root child when leaf_num > 1024, task pairs read from BLI_stack in LIFO order) |

| crates/hcsmith-cloth/src/cloth.rs (`blender_edges`) | source/blender/blenkernel/intern/mesh_calc_edges.cc | mesh_calc_edges order (round 2): existing edges first, then face edges in hash-map order (map = v_low & (maps - 1), maps = power_of_2_min(min(8, threads)) for 1000 or more faces, else 1), each map in face-corner order |
| crates/hcsmith-cloth/src/cloth.rs (`Cloth::new`) | source/blender/makesrna/intern/rna_cloth.cc | rna_ClothSettings_tension/compression/shear/bending_set (round 2): a base stiffness above its max sets the max to the base value |
| crates/hcsmith-cloth/src/collision.rs (`addmul2_d`, `madd2`) | source/blender/blenkernel/BKE_cloth.hh | VECADDMUL macro without parentheses (round 2): v += (a * w) * s, not a * (w * s) |

Licence: ported from the owner's game tools; relicensed GPL-3.0-or-later by the copyright owner, 2026-12-08. This applies to xpbd.rs, sdf.rs and the
drape.py, metric_relax.py, cloth_constraints.py and body GLB ports in drape.rs (table below).

Not ported from Blender (our code): crates/hcsmith-cloth/src/xpbd.rs and crates/hcsmith-cloth/src/sdf.rs are ports of our clothing studio
game-project clothing_studio/web/app/live-worker.js. crates/hcsmith-cloth/src/op.rs is new.
Not ported: hair springs, internal springs, pressure, collider motion (keyframed colliders; drape.py does not use them), shrink vertex group. Blender 5.2 ignores rest_shape_key on a Cloth modifier; the `drape` op has its own pattern rest (round 4).

## Round 3 (2026-12-08): the drape.py job

| Rust path | Source | Functions |
|---|---|---|
| crates/hcsmith-cloth/src/drape.rs | game-project clothing_studio/blender/drape.py (studio code, not Blender) | job read, weld (np.unique, np.add.at), `clearance`, family pin rules, meta pins, strap pins, mobility, sewing loose edges, solver settings, gravity ramp, convergence, displacement check, seam residual, unweld, frozen-layer collider, npz/report write |
| crates/hcsmith-cloth/src/drape.rs | .../clothing_studio/blender/metric_relax.py | `finish` (240 iterations; numpy float order: bincount sums, norm, fairing, projection) |
| crates/hcsmith-cloth/src/drape.rs | .../clothing_studio/blender/cloth_constraints.py | `cloth_mass` (numpy pairwise sum), `exclude_sewn_neighbours` (float32 KD distance) |
| crates/hcsmith-cloth/src/drape.rs | game-project clothing_studio/body/glb.py, fit/body_data.py | GLB accessor read, node matrices, skins, skinned body points (einsum order (p0+p2)+(p1+p3)) |
| crates/hcsmith-cloth/src/drape.rs | source/blender/python/mathutils/mathutils_bvhtree.cc (fbe6228) | `BVHTree.FromPolygons` (tree type 4, axis 6, epsilon 0), `find_nearest` callback `py_bvhtree_nearest_point_cb`; `Vector.dot` = `dot_vn_vn` (math_vector.cc, double sum from the last component) |
| crates/hcsmith-cloth/src/collision.rs | source/blender/blenlib/intern/BLI_kdopbvh.cc | `BLI_bvhtree_find_nearest`, `dfs_find_nearest_dfs`, `dfs_find_nearest_begin`, `calc_nearest_point_squared`, `main_axis` of the nodes |
| crates/hcsmith-cloth/src/npz.rs | NumPy .npy/.npz format, RFC 1951 inflate | npz read (stored + deflate, zip64 fields), npz write (stored) |
| crates/hcsmith-cloth/src/pool.rs | (new) | persistent thread pool for the parallel loops |
| crates/hcsmith-cloth/src/collision.rs | source/blender/blenkernel/intern/collision.cc, BLI_kdopbvh.cc (speed changes, same result) | overlap tasks split one level deeper and joined in the Blender task order (`join_reversed`); narrow-phase cache for pairs whose vertices did not move; impulses computed in parallel, merged in pair order; fast path only: separating-axis early-out (not for body pairs with a cloth point behind the body triangle), box and plane-height skip of point-triangle and edge-edge candidates, no `tx` update for vertices without an impulse |

## Round 4 (2026-12-08): the fixed drape (not Blender)

The `drape` op now does more than drape.py. `blender52=true` gives the old drape.py of Blender 5.2 again (bit-exact with `exact=true`).

| Change | Path | Reason |
|---|---|---|
| Rest shape `rest`: `pattern` (default) = the edited pattern (UV metres, as Blender `(u, 0, v)` f32), `arranged` = the 3D arrangement | crates/hcsmith-cloth/src/drape.rs | drape.py sets `rest_shape_key`, but Blender 5.2 ignores it. A probe (base mesh = pattern, key = arrangement) also gives the arranged rest. |
| Settle phase (`settle`, `max_frames`, `settle_tuning`): from frame 32, mean impulse per vertex, Coulomb friction 0.5 also at resting contacts, push-out x 0.5, air damping 2 to 40 over 8 frames; it runs until the drape.py settle rule holds | crates/hcsmith-cloth/src/cloth.rs, collision.rs, drape.rs | The Blender object collision response gives a resting contact a push-out velocity in each step with no friction. The per-vertex merge keeps the largest absolute value of each component (`impulse_one`), which gives a tangent push. Then the sleeves slide on the T-pose arms and the cloth does not settle, also after 120 or 240 frames. |
| Joint finish (`finish`): the 240 drape.py iterations without the last push, then rounds of 8 projection iterations and one clearance push until the largest push is below 0.2 mm (at most `finish_rounds`) | crates/hcsmith-cloth/src/drape.rs | The drape.py finish ends on a push that undoes the projection. |

Settings fields (not Blender): `mean_impulse`, `contact_mu`, `repulse_scale`, `full_contact_cancel`; `Cloth::velocity_scale`. Their defaults give the Blender result.

