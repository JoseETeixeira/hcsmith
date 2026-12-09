//! Vertex transform ops of lane M2-B (bmo_utils.cc): transform, translate, scale, rotate, smooth_vert.

use crate::bm::mesh::*;
use crate::bm::ops_a::{exec, NORMALS_CALC};
use super::{arg_mat4, arg_verts, mul_m4_v3};
use crate::bm::{arg_bool, arg_f32, arg_vec3};
use serde_json::Value;

pub type M4 = [[f32; 4]; 4];

pub fn unit_m4() -> M4 {
    let mut m = [[0f32; 4]; 4];
    for i in 0..4 {
        m[i][i] = 1.0;
    }
    m
}

/// `mul_m4_m4m4(R, A, B)` (the SSE2 path: `R[i] = (B[i][0] A[0] + B[i][1] A[1]) + (B[i][2] A[2] + B[i][3] A[3])`).
pub fn mul_m4_m4m4(a: &M4, b: &M4) -> M4 {
    let mut r = [[0f32; 4]; 4];
    for i in 0..4 {
        for c in 0..4 {
            r[i][c] = (b[i][0] * a[0][c] + b[i][1] * a[1][c]) + (b[i][2] * a[2][c] + b[i][3] * a[3][c]);
        }
    }
    r
}

/// `invert_m4_m4`: Blender uses the Eigen inverse. hcsmith computes the inverse in double precision
/// (the result can differ by one float ulp).
pub fn invert_m4(m: &M4) -> M4 {
    let a: Vec<f64> = (0..16).map(|k| m[k / 4][k % 4] as f64).collect();
    let mut inv = [0f64; 16];
    inv[0] = a[5] * a[10] * a[15] - a[5] * a[11] * a[14] - a[9] * a[6] * a[15] + a[9] * a[7] * a[14] + a[13] * a[6] * a[11] - a[13] * a[7] * a[10];
    inv[4] = -a[4] * a[10] * a[15] + a[4] * a[11] * a[14] + a[8] * a[6] * a[15] - a[8] * a[7] * a[14] - a[12] * a[6] * a[11] + a[12] * a[7] * a[10];
    inv[8] = a[4] * a[9] * a[15] - a[4] * a[11] * a[13] - a[8] * a[5] * a[15] + a[8] * a[7] * a[13] + a[12] * a[5] * a[11] - a[12] * a[7] * a[9];
    inv[12] = -a[4] * a[9] * a[14] + a[4] * a[10] * a[13] + a[8] * a[5] * a[14] - a[8] * a[6] * a[13] - a[12] * a[5] * a[10] + a[12] * a[6] * a[9];
    inv[1] = -a[1] * a[10] * a[15] + a[1] * a[11] * a[14] + a[9] * a[2] * a[15] - a[9] * a[3] * a[14] - a[13] * a[2] * a[11] + a[13] * a[3] * a[10];
    inv[5] = a[0] * a[10] * a[15] - a[0] * a[11] * a[14] - a[8] * a[2] * a[15] + a[8] * a[3] * a[14] + a[12] * a[2] * a[11] - a[12] * a[3] * a[10];
    inv[9] = -a[0] * a[9] * a[15] + a[0] * a[11] * a[13] + a[8] * a[1] * a[15] - a[8] * a[3] * a[13] - a[12] * a[1] * a[11] + a[12] * a[3] * a[9];
    inv[13] = a[0] * a[9] * a[14] - a[0] * a[10] * a[13] - a[8] * a[1] * a[14] + a[8] * a[2] * a[13] + a[12] * a[1] * a[10] - a[12] * a[2] * a[9];
    inv[2] = a[1] * a[6] * a[15] - a[1] * a[7] * a[14] - a[5] * a[2] * a[15] + a[5] * a[3] * a[14] + a[13] * a[2] * a[7] - a[13] * a[3] * a[6];
    inv[6] = -a[0] * a[6] * a[15] + a[0] * a[7] * a[14] + a[4] * a[2] * a[15] - a[4] * a[3] * a[14] - a[12] * a[2] * a[7] + a[12] * a[3] * a[6];
    inv[10] = a[0] * a[5] * a[15] - a[0] * a[7] * a[13] - a[4] * a[1] * a[15] + a[4] * a[3] * a[13] + a[12] * a[1] * a[7] - a[12] * a[3] * a[5];
    inv[14] = -a[0] * a[5] * a[14] + a[0] * a[6] * a[13] + a[4] * a[1] * a[14] - a[4] * a[2] * a[13] - a[12] * a[1] * a[6] + a[12] * a[2] * a[5];
    inv[3] = -a[1] * a[6] * a[11] + a[1] * a[7] * a[10] + a[5] * a[2] * a[11] - a[5] * a[3] * a[10] - a[9] * a[2] * a[7] + a[9] * a[3] * a[6];
    inv[7] = a[0] * a[6] * a[11] - a[0] * a[7] * a[10] - a[4] * a[2] * a[11] + a[4] * a[3] * a[10] + a[8] * a[2] * a[7] - a[8] * a[3] * a[6];
    inv[11] = -a[0] * a[5] * a[11] + a[0] * a[7] * a[9] + a[4] * a[1] * a[11] - a[4] * a[3] * a[9] - a[8] * a[1] * a[7] + a[8] * a[3] * a[5];
    inv[15] = a[0] * a[5] * a[10] - a[0] * a[6] * a[9] - a[4] * a[1] * a[10] + a[4] * a[2] * a[9] + a[8] * a[1] * a[6] - a[8] * a[2] * a[5];
    let det = a[0] * inv[0] + a[1] * inv[4] + a[2] * inv[8] + a[3] * inv[12];
    let mut r = [[0f32; 4]; 4];
    if det == 0.0 {
        // EIG_invert_m4_m4 gives a zero matrix when the matrix is not invertible.
        return r;
    }
    for k in 0..16 {
        r[k / 4][k % 4] = (inv[k] / det) as f32;
    }
    r
}

/// `bmo_transform_exec`: `matrix` and `space` as Blender `float[4][4]`.
fn transform_impl(bm: &mut BMesh, verts: &[u32], mat: &M4, space: &M4, use_shapekey: bool) {
    let mut mat = *mat;
    if space.iter().flatten().any(|&x| x != 0.0) {
        let imat = invert_m4(space);
        // mul_m4_series(mat, imat_space, mat, mat_space)
        let s = mul_m4_m4m4(&imat, &mat);
        mat = mul_m4_m4m4(&s, space);
    }
    let shape_layers: Vec<usize> = if use_shapekey {
        bm.vdata.layers.iter().enumerate().filter(|(_, l)| matches!(l.role, Role::ShapeKey(_))).map(|(i, _)| i).collect()
    } else {
        vec![]
    };
    for &v in verts {
        bm.v[v].co = mul_m4_v3(&mat, bm.v[v].co);
        for &li in &shape_layers {
            let d = bm.vdata.layers[li].get(v);
            let co = [f32::from_bits(d[0]), f32::from_bits(d[1]), f32::from_bits(d[2])];
            let r = mul_m4_v3(&mat, co);
            bm.vdata.layers[li].set(v, &[r[0].to_bits(), r[1].to_bits(), r[2].to_bits()]);
        }
    }
}

/// `bmesh.ops.transform(bm, matrix, space, verts, use_shapekey)`.
pub fn transform(bm: &mut BMesh, verts: &[u32], mat: &M4, space: &M4, use_shapekey: bool) {
    exec(bm, NORMALS_CALC, |bm| transform_impl(bm, verts, mat, space, use_shapekey))
}

/// `bmesh.ops.smooth_vert(...)` (`bmo_smooth_vert_exec`).
#[allow(clippy::too_many_arguments)]
pub fn smooth_vert(bm: &mut BMesh, verts: &[u32], fac: f32, clip: [bool; 3], clip_dist: f32, axis: [bool; 3]) {
    exec(bm, NORMALS_CALC, |bm| {
        let mut cos: Vec<[f32; 3]> = Vec::with_capacity(verts.len());
        for &v in verts {
            let mut co = [0f32; 3];
            let mut j = 0;
            for e in bm.vert_edges(v) {
                let o = bm.v[bm.edge_other_vert(e, v)].co;
                co = [co[0] + o[0], co[1] + o[1], co[2] + o[2]];
                j += 1;
            }
            let vco = bm.v[v].co;
            if j == 0 {
                cos.push(vco);
                continue;
            }
            let f = 1.0f32 / j as f32;
            co = [co[0] * f, co[1] * f, co[2] * f];
            let s = 1.0f32 - fac;
            co = [s * vco[0] + fac * co[0], s * vco[1] + fac * co[1], s * vco[2] + fac * co[2]];
            for k in 0..3 {
                if clip[k] && vco[k].abs() <= clip_dist {
                    co[k] = 0.0;
                }
            }
            cos.push(co);
        }
        for (i, &v) in verts.iter().enumerate() {
            for k in 0..3 {
                if axis[k] {
                    bm.v[v].co[k] = cos[i][k];
                }
            }
        }
    })
}

fn space_arg(args: &Value) -> M4 {
    // BMO_slot_mat4_get: no argument gives the unit matrix.
    arg_mat4(args, "space")
}

pub fn op_transform(bm: &mut BMesh, args: &Value) -> Result<Value, String> {
    let verts = arg_verts(bm, args, "verts");
    transform(bm, &verts, &arg_mat4(args, "matrix"), &space_arg(args), arg_bool(args, "use_shapekey", false));
    Ok(Value::Null)
}

pub fn op_translate(bm: &mut BMesh, args: &Value) -> Result<Value, String> {
    let verts = arg_verts(bm, args, "verts");
    let vec = arg_vec3(args, "vec").unwrap_or([0.0; 3]);
    let mut mat = unit_m4();
    mat[3][0] = vec[0];
    mat[3][1] = vec[1];
    mat[3][2] = vec[2];
    transform(bm, &verts, &mat, &space_arg(args), arg_bool(args, "use_shapekey", false));
    Ok(Value::Null)
}

pub fn op_scale(bm: &mut BMesh, args: &Value) -> Result<Value, String> {
    let verts = arg_verts(bm, args, "verts");
    let vec = arg_vec3(args, "vec").unwrap_or([0.0; 3]);
    let mut mat = unit_m4();
    mat[0][0] = vec[0];
    mat[1][1] = vec[1];
    mat[2][2] = vec[2];
    transform(bm, &verts, &mat, &space_arg(args), arg_bool(args, "use_shapekey", false));
    Ok(Value::Null)
}

/// `bmesh.ops.rotate(bm, cent, matrix, verts, space)` (`bmo_rotate_exec`).
pub fn rotate(bm: &mut BMesh, verts: &[u32], center: [f32; 3], matrix: &M4, space: &M4, use_shapekey: bool) {
    // transform_pivot_set_m4(mat, center)
    let mut tmat = unit_m4();
    tmat[3][0] = center[0];
    tmat[3][1] = center[1];
    tmat[3][2] = center[2];
    let mut mat = mul_m4_m4m4(&tmat, matrix);
    tmat[3][0] = -center[0];
    tmat[3][1] = -center[1];
    tmat[3][2] = -center[2];
    mat = mul_m4_m4m4(&mat, &tmat);
    transform(bm, verts, &mat, space, use_shapekey);
}

pub fn op_rotate(bm: &mut BMesh, args: &Value) -> Result<Value, String> {
    let verts = arg_verts(bm, args, "verts");
    let center = arg_vec3(args, "cent").unwrap_or([0.0; 3]);
    rotate(bm, &verts, center, &arg_mat4(args, "matrix"), &space_arg(args), arg_bool(args, "use_shapekey", false));
    Ok(Value::Null)
}

pub fn op_smooth_vert(bm: &mut BMesh, args: &Value) -> Result<Value, String> {
    let verts = arg_verts(bm, args, "verts");
    smooth_vert(
        bm,
        &verts,
        arg_f32(args, "factor", 0.0),
        [arg_bool(args, "mirror_clip_x", false), arg_bool(args, "mirror_clip_y", false), arg_bool(args, "mirror_clip_z", false)],
        arg_f32(args, "clip_dist", 0.0),
        [arg_bool(args, "use_axis_x", false), arg_bool(args, "use_axis_y", false), arg_bool(args, "use_axis_z", false)],
    );
    Ok(Value::Null)
}
