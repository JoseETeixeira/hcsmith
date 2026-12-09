# bmesh.ops.bevel and _mod_bevel (lane M2-BEV)

Blender source: v5.2.0, commit `fbe6228`. Licence: GPL-2.0-or-later code, ported into GPL-3.0-or-later hcsmith.
Member: m2a. Date: 2026-12-08.

## Ported code

| hcsmith file | Blender file | Ported part |
|---|---|---|
| `crates/hcsmith-core/src/bm/ops_b_bevel.rs` | `source/blender/bmesh/operators/bmo_bevel.cc` | `bmo_bevel_exec` (op `bevel`) |
| `crates/hcsmith-core/src/bm/ops_b_bevel.rs` | `source/blender/modifiers/intern/MOD_bevel.cc` | `modify_mesh` edge and vertex selection (op `_mod_bevel`) |
| `crates/hcsmith-core/src/bm/ops_b_bevel.rs` | `source/blender/bmesh/tools/bmesh_bevel.cc` | structures, UV merge, `bev_create_ngon`, offset meet functions, profile plane |
| `crates/hcsmith-core/src/bm/ops_b_bevel_bound.rs` | `source/blender/bmesh/tools/bmesh_bevel.cc` | profiles, superellipse, `build_boundary`, miters, `adjust_offsets`, spacing, `bevel_limit_offset` |
| `crates/hcsmith-core/src/bm/ops_b_bevel_vmesh.rs` | `source/blender/bmesh/tools/bmesh_bevel.cc` | vertex meshes: ADJ, cube corner, pipe, tri corner, square out, CUTOFF, poly, trifan, `build_vmesh` |
| `crates/hcsmith-core/src/bm/ops_b_bevel_build.rs` | `source/blender/bmesh/tools/bmesh_bevel.cc` | edge order, `bevel_vert_construct`, rebuild of the old faces, edge polygons, face strength, `BM_mesh_bevel` |
| `crates/hcsmith-core/src/bm/ops_b_bevel_math.rs` | `source/blender/blenlib/intern/math_vector*.cc`, `math_geom.cc`, `math_matrix.cc` | the f32 BLI functions that the bevel code calls |

## Op `bevel` (`bmesh.ops.bevel`)

The arguments and the defaults are the same as the Blender operator. An enum takes the name or the
integer. When an enum argument is not given, the value is the first item of the enum.

| Argument | Type | Default | Values |
|---|---|---|---|
| `geom` | verts and edges | empty | Edges that are not manifold are ignored. |
| `offset` | float | 0.0 | If `offset <= 0`, the op changes nothing. |
| `offset_type` | enum | `OFFSET` | `OFFSET`, `WIDTH`, `DEPTH`, `PERCENT`, `ABSOLUTE` |
| `profile_type` | enum | `SUPERELLIPSE` | `CUSTOM` gives an error (no CurveProfile). |
| `segments` | int | 0 (used as 1) | |
| `profile` | float | 0.0 | 0.5 is round. |
| `affect` | enum | `VERTICES` | `VERTICES`, `EDGES` |
| `clamp_overlap` | bool | false | |
| `material` | int | 0 | -1 keeps the material of the face. |
| `loop_slide` | bool | false | |
| `mark_seam`, `mark_sharp` | bool | false | |
| `harden_normals` | bool | false | Sets the `custom_normal` loop data (see below). |
| `face_strength_mode` | enum | `NONE` | `NONE`, `NEW`, `AFFECTED`, `ALL` |
| `miter_outer`, `miter_inner` | enum | `SHARP` | `SHARP`, `PATCH`, `ARC` |
| `spread` | float | 0.0 | |
| `vmesh_method` | enum | `ADJ` | `ADJ`, `CUTOFF` |

Return slots (the Python names): `faces`, `edges`, `verts`. The order is the mesh slot order of the elements
with the tag, as in Blender (`BMO_slot_buffer_from_enabled_hflag`).

The weights come from the Float attributes `bevel_weight_vert` and `bevel_weight_edge` when they exist,
but `use_weights` is false, as in `bmo_bevel_exec`. Thus the op does not use the weights.

## Op `_mod_bevel` (Bevel modifier on a BMesh)

This op is a helper for the later modifier stack lane. It does the tag step of `MOD_bevel.cc`
`modify_mesh` and then `BM_mesh_bevel` with the modifier parameters. The names are the RNA names of
`BevelModifier`. Python reaches it through `hcsmith._bmesh._native_op("_mod_bevel")`, because
`hmesh.ops` blocks names that start with `_`.

| Argument | Default | Note |
|---|---|---|
| `width` | 0.1 | `value` |
| `offset_type` | `OFFSET` | |
| `segments` | 1 | |
| `profile` | 0.5 | |
| `affect` | `EDGES` | |
| `limit_method` | `ANGLE` | `NONE`, `ANGLE`, `WEIGHT`, `VGROUP` |
| `angle_limit` | 30 degrees, in radians | `threshold = cosf(angle_limit + 0.000000175f)` |
| `use_clamp_overlap` | true | |
| `loop_slide` | true | |
| `mark_seam`, `mark_sharp` | false | |
| `harden_normals` | false | |
| `material` | -1 | clamped to `[-1, material slots - 1]` |
| `face_strength_mode` | `NONE` | |
| `miter_outer`, `miter_inner` | `SHARP` | |
| `spread` | 0.1 | |
| `vmesh_method` | `ADJ` | |
| `profile_type` | `SUPERELLIPSE` | `CUSTOM` gives an error. |
| `vertex_group`, `invert_vertex_group` | `""`, false | `VGROUP` only |
| `vertex_weight`, `edge_weight` | `bevel_weight_vert`, `bevel_weight_edge` | Float attribute names |

The op changes the BMesh in place. The Blender modifier makes a new Mesh from the BMesh, so compare
the result after `to_mesh`.

## harden_normals

`bevel_harden_normals` is ported with the part of `BM_lnorspace_update` that it uses
(`bm_lnorspace_store` in `ops_b_bevel_build.rs`). If the BMesh has no `custom_normal` loop layer,
the op calls `bevel_edges_sharp_boundary` and adds the layer with zero data. Then the BMesh fan code
of `bmesh_mesh_normals.cc` runs:

- `bm_mesh_edges_sharp_tag`: each edge with faces gets `BM_ELEM_TAG` = smooth. The `edges` return
  slot shows this tag, as in Blender.
- `bm_mesh_loops_calc_normals_for_loop`: the fan spaces, the fan average of the custom normal data
  when it is not all equal, and the tag of each vertex with a smooth fan (the `verts` return slot).

The op uses the BMesh fan spaces, not the Mesh fan spaces. For a degenerate fan (faces with almost
opposite normals) the two codes give different spaces, because the fan normal is a very small sum.

## Limits

- `profile_type` `CUSTOM` is not ported (no CurveProfile in hcsmith). `regularize_profile_orientation`
  is only for the custom profile, so it is not ported.

## Known differences from Blender

These differences do not change the result of the gate programs, or they are in code paths where
Blender has undefined behaviour.

- The rebuilt old faces are killed in the order that they were added. Blender uses a pointer hash
  set, so its order depends on the addresses. Only the order of the free slots can change.
- `adjust_the_cycle_or_chain` least squares: hcsmith solves the normal equations with a dense f64 LU.
  Blender uses the Eigen sparse LU. The results can differ in the last bits.
- UV merge: the sum order of the UV buckets can differ in the last bit.
- `adjust_miter_coords`: when `isect_line_line_v3` fails, Blender reads an uninitialised `co3`.
  hcsmith uses the line point.
- `square_out_adj_vmesh`: Blender can write past the end of its array when the patch starts at the
  last boundary vertex. hcsmith does not write past the end.
