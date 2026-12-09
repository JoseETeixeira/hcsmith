//! bmesh ops of lane M2-B: the ops that make elements (holes_fill, bisect_plane, subdivide_edges,
//! create_*, convex_hull, poke, bevel, duplicate, split, triangle_fill, beautify_fill, ...).
//!
//! Each op is a port of the Blender 5.2 operator (bmesh/operators/bmo_*.cc) on the M2-A `BMesh`:
//! new elements take the freed pool slots in the Blender make order (rule R-BMESH-POOL).
//!
//! Files: `ops_b_kernel.rs` (BMesh functions that `mesh.rs` does not have: `BM_edge_split`, loop
//! interpolation, ...), `ops_b_fill.rs` (holes_fill), `ops_b_prim.rs` (create_*, poke),
//! `ops_b_bisect.rs` (bisect_plane), `ops_b_subd.rs` (subdivide_edges), `ops_b_hull.rs` (convex_hull),
//! `ops_b_dupe.rs` (duplicate, split), `ops_b_xform.rs` (transform, translate, scale, rotate, smooth_vert),
//! `ops_b_connect.rs` (connect_verts), `ops_b_scanfill.rs` (BLI_scanfill), `ops_b_beautify.rs`
//! (beautify_fill, triangle_fill, BM_edge_rotate, BM_faces_join), `ops_b_create.rs` (contextual_create,
//! edgenet_prepare, edgeloop_fill), `ops_b_extrude.rs` (extrude_*), `ops_b_prim2.rs`
//! (create_grid, create_uvsphere, create_icosphere, create_monkey, create_circle, create_cone),
//! `ops_b_utils.rs` (`bmesh.utils.face_split` as `_utils_face_split`).

#[path = "ops_b_kernel.rs"]
pub mod ops_b_kernel;
#[path = "ops_b_fill.rs"]
pub mod ops_b_fill;
#[path = "ops_b_prim.rs"]
pub mod ops_b_prim;
#[path = "ops_b_bisect.rs"]
pub mod ops_b_bisect;
#[path = "ops_b_subd.rs"]
pub mod ops_b_subd;
#[path = "ops_b_hull.rs"]
pub mod ops_b_hull;
#[path = "ops_b_dupe.rs"]
pub mod ops_b_dupe;
#[path = "ops_b_xform.rs"]
pub mod ops_b_xform;
#[path = "ops_b_connect.rs"]
pub mod ops_b_connect;
#[path = "ops_b_scanfill.rs"]
pub mod ops_b_scanfill;
#[path = "ops_b_beautify.rs"]
pub mod ops_b_beautify;
#[path = "ops_b_create.rs"]
pub mod ops_b_create;
#[path = "ops_b_extrude.rs"]
pub mod ops_b_extrude;
#[path = "ops_b_prim2.rs"]
pub mod ops_b_prim2;
#[path = "ops_b_prim_tables.rs"]
pub mod ops_b_prim_tables;
#[path = "ops_b_utils.rs"]
pub mod ops_b_utils;
#[path = "ops_b_bevel.rs"]
pub mod ops_b_bevel;

use super::mesh::*;
use super::{elems, BmOp};
use serde_json::Value;

pub fn register(t: &mut Vec<BmOp>) {
    t.push(BmOp { name: "holes_fill", run: ops_b_fill::op_holes_fill });
    t.push(BmOp { name: "create_cube", run: ops_b_prim::op_create_cube });
    t.push(BmOp { name: "poke", run: ops_b_prim::op_poke });
    t.push(BmOp { name: "bisect_plane", run: ops_b_bisect::op_bisect_plane });
    t.push(BmOp { name: "subdivide_edges", run: ops_b_subd::op_subdivide_edges });
    t.push(BmOp { name: "convex_hull", run: ops_b_hull::op_convex_hull });
    t.push(BmOp { name: "duplicate", run: ops_b_dupe::op_duplicate });
    t.push(BmOp { name: "split", run: ops_b_dupe::op_split });
    t.push(BmOp { name: "transform", run: ops_b_xform::op_transform });
    t.push(BmOp { name: "translate", run: ops_b_xform::op_translate });
    t.push(BmOp { name: "scale", run: ops_b_xform::op_scale });
    t.push(BmOp { name: "rotate", run: ops_b_xform::op_rotate });
    t.push(BmOp { name: "smooth_vert", run: ops_b_xform::op_smooth_vert });
    t.push(BmOp { name: "connect_verts", run: ops_b_connect::op_connect_verts });
    t.push(BmOp { name: "beautify_fill", run: ops_b_beautify::op_beautify_fill });
    t.push(BmOp { name: "triangle_fill", run: ops_b_beautify::op_triangle_fill });
    t.push(BmOp { name: "edgenet_fill", run: ops_b_fill::op_edgenet_fill });
    t.push(BmOp { name: "edgenet_prepare", run: ops_b_create::op_edgenet_prepare });
    t.push(BmOp { name: "edgeloop_fill", run: ops_b_create::op_edgeloop_fill });
    t.push(BmOp { name: "contextual_create", run: ops_b_create::op_contextual_create });
    t.push(BmOp { name: "extrude_edge_only", run: ops_b_extrude::op_extrude_edge_only });
    t.push(BmOp { name: "extrude_vert_indiv", run: ops_b_extrude::op_extrude_vert_indiv });
    t.push(BmOp { name: "extrude_discrete_faces", run: ops_b_extrude::op_extrude_discrete_faces });
    t.push(BmOp { name: "extrude_face_region", run: ops_b_extrude::op_extrude_face_region });
    t.push(BmOp { name: "create_grid", run: ops_b_prim2::op_create_grid });
    t.push(BmOp { name: "create_uvsphere", run: ops_b_prim2::op_create_uvsphere });
    t.push(BmOp { name: "create_icosphere", run: ops_b_prim2::op_create_icosphere });
    t.push(BmOp { name: "create_monkey", run: ops_b_prim2::op_create_monkey });
    t.push(BmOp { name: "create_circle", run: ops_b_prim2::op_create_circle });
    t.push(BmOp { name: "create_cone", run: ops_b_prim2::op_create_cone });
    t.push(BmOp { name: "_utils_face_split", run: ops_b_utils::op_utils_face_split });
    t.push(BmOp { name: "bevel", run: ops_b_bevel::op_bevel });
    t.push(BmOp { name: "_mod_bevel", run: ops_b_bevel::op_mod_bevel });
}

/// Live elements of an argument (dead slots are skipped).
pub fn arg_verts(bm: &BMesh, args: &Value, key: &str) -> Vec<u32> {
    args.get(key).map(|a| elems(a, "v")).unwrap_or_default().into_iter().filter(|&v| bm.v.is_used(v)).collect()
}
pub fn arg_edges(bm: &BMesh, args: &Value, key: &str) -> Vec<u32> {
    args.get(key).map(|a| elems(a, "e")).unwrap_or_default().into_iter().filter(|&e| bm.e.is_used(e)).collect()
}
pub fn arg_faces(bm: &BMesh, args: &Value, key: &str) -> Vec<u32> {
    args.get(key).map(|a| elems(a, "f")).unwrap_or_default().into_iter().filter(|&f| bm.f.is_used(f)).collect()
}

/// The live elements of a mixed `geom` argument in list order: (kind, slot).
pub fn geom_slots(bm: &BMesh, args: &Value, key: &str) -> Vec<(char, u32)> {
    super::geom(args, key)
        .into_iter()
        .filter(|&(k, s)| match k {
            'v' => bm.v.is_used(s),
            'e' => bm.e.is_used(s),
            'f' => bm.f.is_used(s),
            _ => false,
        })
        .collect()
}

/// A `BMO_OP_SLOT_MAT` argument (Python rows) as a Blender `float[4][4]` (`m[col][row]`);
/// no argument gives the unit matrix (`BMO_slot_mat4_get`). A 3x3 matrix fills the upper left.
pub fn arg_mat4(args: &Value, key: &str) -> [[f32; 4]; 4] {
    let mut m = [[0f32; 4]; 4];
    for i in 0..4 {
        m[i][i] = 1.0;
    }
    if let Some(rows) = args.get(key).and_then(Value::as_array) {
        for (r, row) in rows.iter().enumerate().take(4) {
            if let Some(cols) = row.as_array() {
                for (c, x) in cols.iter().enumerate().take(4) {
                    m[c][r] = x.as_f64().unwrap_or(0.0) as f32;
                }
            }
        }
    }
    m
}

/// `mul_m4_v3(M, r)`.
pub fn mul_m4_v3(m: &[[f32; 4]; 4], r: [f32; 3]) -> [f32; 3] {
    let (x, y) = (r[0], r[1]);
    [
        x * m[0][0] + y * m[1][0] + m[2][0] * r[2] + m[3][0],
        x * m[0][1] + y * m[1][1] + m[2][1] * r[2] + m[3][1],
        x * m[0][2] + y * m[1][2] + m[2][2] * r[2] + m[3][2],
    ]
}

/// `mul_mat3_m4_v3(M, r)` (no translation).
pub fn mul_mat3_m4_v3(m: &[[f32; 4]; 4], r: [f32; 3]) -> [f32; 3] {
    let (x, y) = (r[0], r[1]);
    [
        x * m[0][0] + y * m[1][0] + m[2][0] * r[2],
        x * m[0][1] + y * m[1][1] + m[2][1] * r[2],
        x * m[0][2] + y * m[1][2] + m[2][2] * r[2],
    ]
}
