# Ported Blender code in hcsmith

hcsmith is GPL-3.0-or-later (see `LICENSE` and `THIRD_PARTY.md`). Each file that contains code ported from
Blender gets one row here: hcsmith file, Blender source file (v5.2.0, fbe6228), what was ported, member, date.

| hcsmith file | Blender file | Ported part | Member | Date |
|---|---|---|---|---|
| `crates/hcsmith-core/src/bvh.rs` (`tri_tri_intersect`) | `source/blender/blenlib/intern/math_geom.cc` (`isect_tri_tri_v3_ex`) | Triangle-triangle intersection test: float32 corners, plane sides in double rounded to float, no epsilon, coplanar pairs return false. `inspect` uses it, so its self-intersection count is the same as Blender `BVHTree.overlap` (7132 = 7132 on the Tripo scan). | build | 2026-12-08 |
| `crates/hcsmith-core/src/bvh.rs` (`self_overlap_pairs`, `tri_box_f32`) | `source/blender/blenlib/intern/BLI_kdopbvh.cc` (`BLI_bvhtree_new` epsilon = max(epsilon, FLT_EPSILON), `create_kdop_hull`, `tree_overlap_test`) | Box rule of the self-overlap pass: f32 corners, box larger by FLT_EPSILON on each side, boxes that touch overlap. Fixes bench P8 run 6 (0 against 2 pairs); 21 of 21 P8 judge counts now equal. | build | 2026-12-08 |

All other core code is written from scratch. These parts follow published methods, not Blender code:

- `holefill.rs`: minimum-weight hole triangulation (Liepa 2003 style dynamic programming) and a refine step.
- `uvunwrap.rs`: LSCM (Levy et al. 2002), solved with conjugate gradients; charts by normal angle; shelf packing.
- `bevel.rs`: edge bevel by angle (sector offset, rational Bezier profile, corner patches). It matches the
  Blender Bevel modifier (width type Offset, `loop_slide` off) in volume within 0.03 %, but it has no Blender code.
- `inspect.rs`: the rules of the bench script `analyze_glb.py`.
