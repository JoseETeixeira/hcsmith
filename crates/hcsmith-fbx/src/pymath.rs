//! The `mathutils` operations of the FBX add-on, in float32 like mathutils (`m[col][row]`).
//!
//! `Matrix @ Matrix` and `Matrix @ Vector` use float products with a double sum (`py_mul_m4`).
//! `inverted()` and `inverted_safe()` are `adjoint / determinant` (`matrix_invert_internal`).
//! `decompose()` is `mat4_to_loc_rot_size` + `mat3_normalized_to_quat_fast`.

pub use hcsmith_core::armature::amath::{M4_IDENT, Q4, V3};
use hcsmith_core::armature::amath::{py_mul_m4, py_mul_m4_v3};
pub use hcsmith_core::bmath::{M3, M4};

/// `Matrix @ Matrix`.
pub fn mul(a: &M4, b: &M4) -> M4 {
    py_mul_m4(a, b)
}

/// Left to right product of matrices (`a @ b @ c ...`).
pub fn chain(ms: &[&M4]) -> M4 {
    let mut r = *ms[0];
    for m in &ms[1..] {
        r = mul(&r, m);
    }
    r
}

/// `Matrix @ Vector` (w = 1).
pub fn mul_v3(m: &M4, v: V3) -> V3 {
    py_mul_m4_v3(m, v)
}

/// `Matrix.Translation(v)`.
pub fn translation(v: V3) -> M4 {
    let mut m = M4_IDENT;
    m[3][0] = v[0];
    m[3][1] = v[1];
    m[3][2] = v[2];
    m
}

/// `Matrix()` with the diagonal set (`m[0][0], m[1][1], m[2][2] = s`).
pub fn scale3(s: V3) -> M4 {
    let mut m = M4_IDENT;
    m[0][0] = s[0];
    m[1][1] = s[1];
    m[2][2] = s[2];
    m
}

/// `Matrix.Scale(f, 4)`.
pub fn scale(f: f32) -> M4 {
    scale3([f, f, f])
}

/// `Matrix.to_translation()`.
pub fn to_translation(m: &M4) -> V3 {
    [m[3][0], m[3][1], m[3][2]]
}

/// `Matrix.to_4x4()` of a 3x3 matrix.
pub fn m3_to_m4(m: &M3) -> M4 {
    let mut r = M4_IDENT;
    for c in 0..3 {
        for k in 0..3 {
            r[c][k] = m[c][k];
        }
    }
    r
}

pub fn m4_to_m3(m: &M4) -> M3 {
    [[m[0][0], m[0][1], m[0][2]], [m[1][0], m[1][1], m[1][2]], [m[2][0], m[2][1], m[2][2]]]
}

/// `Matrix.transposed()`.
pub fn transposed(m: &M4) -> M4 {
    let mut r = [[0f32; 4]; 4];
    for c in 0..4 {
        for k in 0..4 {
            r[c][k] = m[k][c];
        }
    }
    r
}

fn det2(a: f32, b: f32, c: f32, d: f32) -> f32 {
    a * d - b * c
}

#[allow(clippy::too_many_arguments)]
fn det3(a1: f32, a2: f32, a3: f32, b1: f32, b2: f32, b3: f32, c1: f32, c2: f32, c3: f32) -> f32 {
    a1 * det2(b2, b3, c2, c3) - b1 * det2(a2, a3, c2, c3) + c1 * det2(a2, a3, b2, b3)
}

/// `determinant_m4`.
pub fn determinant(m: &M4) -> f32 {
    let (a1, b1, c1, d1) = (m[0][0], m[0][1], m[0][2], m[0][3]);
    let (a2, b2, c2, d2) = (m[1][0], m[1][1], m[1][2], m[1][3]);
    let (a3, b3, c3, d3) = (m[2][0], m[2][1], m[2][2], m[2][3]);
    let (a4, b4, c4, d4) = (m[3][0], m[3][1], m[3][2], m[3][3]);
    a1 * det3(b2, b3, b4, c2, c3, c4, d2, d3, d4) - b1 * det3(a2, a3, a4, c2, c3, c4, d2, d3, d4) + c1 * det3(a2, a3, a4, b2, b3, b4, d2, d3, d4)
        - d1 * det3(a2, a3, a4, b2, b3, b4, c2, c3, c4)
}

/// `adjoint_m4_m4`.
pub fn adjoint(m: &M4) -> M4 {
    let (a1, b1, c1, d1) = (m[0][0], m[0][1], m[0][2], m[0][3]);
    let (a2, b2, c2, d2) = (m[1][0], m[1][1], m[1][2], m[1][3]);
    let (a3, b3, c3, d3) = (m[2][0], m[2][1], m[2][2], m[2][3]);
    let (a4, b4, c4, d4) = (m[3][0], m[3][1], m[3][2], m[3][3]);
    let mut r = [[0f32; 4]; 4];
    r[0][0] = det3(b2, b3, b4, c2, c3, c4, d2, d3, d4);
    r[1][0] = -det3(a2, a3, a4, c2, c3, c4, d2, d3, d4);
    r[2][0] = det3(a2, a3, a4, b2, b3, b4, d2, d3, d4);
    r[3][0] = -det3(a2, a3, a4, b2, b3, b4, c2, c3, c4);
    r[0][1] = -det3(b1, b3, b4, c1, c3, c4, d1, d3, d4);
    r[1][1] = det3(a1, a3, a4, c1, c3, c4, d1, d3, d4);
    r[2][1] = -det3(a1, a3, a4, b1, b3, b4, d1, d3, d4);
    r[3][1] = det3(a1, a3, a4, b1, b3, b4, c1, c3, c4);
    r[0][2] = det3(b1, b2, b4, c1, c2, c4, d1, d2, d4);
    r[1][2] = -det3(a1, a2, a4, c1, c2, c4, d1, d2, d4);
    r[2][2] = det3(a1, a2, a4, b1, b2, b4, d1, d2, d4);
    r[3][2] = -det3(a1, a2, a4, b1, b2, b4, c1, c2, c4);
    r[0][3] = -det3(b1, b2, b3, c1, c2, c3, d1, d2, d3);
    r[1][3] = det3(a1, a2, a3, c1, c2, c3, d1, d2, d3);
    r[2][3] = -det3(a1, a2, a3, b1, b2, b3, d1, d2, d3);
    r[3][3] = det3(a1, a2, a3, b1, b2, b3, c1, c2, c3);
    r
}

fn div_det(adj: &M4, det: f32) -> M4 {
    let mut r = [[0f32; 4]; 4];
    for c in 0..4 {
        for k in 0..4 {
            r[c][k] = adj[c][k] / det;
        }
    }
    r
}

/// `Matrix.inverted()`: None for a singular matrix (mathutils raises ValueError).
pub fn inverted(m: &M4) -> Option<M4> {
    let det = determinant(m);
    if det != 0.0 { Some(div_det(&adjoint(m), det)) } else { None }
}

/// `PSEUDOINVERSE_EPSILON` of mathutils.
const PSEUDOINVERSE_EPSILON: f32 = 1e-8;

/// `Matrix.inverted_safe()`.
pub fn inverted_safe(m: &M4) -> M4 {
    let mut det = determinant(m);
    let mut src = *m;
    if det == 0.0 {
        for i in 0..4 {
            src[i][i] += PSEUDOINVERSE_EPSILON;
        }
        det = determinant(&src);
        if det == 0.0 {
            src = M4_IDENT;
            det = 1.0;
        }
    }
    div_det(&adjoint(&src), det)
}

/// `normalize_v3` (float, `len_v3` = sqrtf of the float dot).
fn normalize_v3(v: [f32; 3]) -> ([f32; 3], f32) {
    let d = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
    if d > 1.0e-35 {
        let l = d.sqrt();
        let f = 1.0 / l;
        ([v[0] * f, v[1] * f, v[2] * f], l)
    } else {
        ([0.0; 3], 0.0)
    }
}

/// `Matrix.normalized()` (4x4: `normalize_m4_m4`).
pub fn normalized(m: &M4) -> M4 {
    let mut r = *m;
    for i in 0..3 {
        let (v, l) = normalize_v3([m[i][0], m[i][1], m[i][2]]);
        r[i][0] = v[0];
        r[i][1] = v[1];
        r[i][2] = v[2];
        r[i][3] = if l != 0.0 { m[i][3] / l } else { m[i][3] };
    }
    r[3] = m[3];
    r
}

/// `Matrix.decompose()`: location, quaternion (w, x, y, z), scale.
pub fn decompose(m: &M4) -> (V3, Q4, V3) {
    let (loc, rot, size) = hcsmith_core::bmath::mat4_to_loc_rot_size(m);
    (loc, hcsmith_core::bmath::mat3_normalized_to_quat(&rot), size)
}

/// `Euler(rad, order).to_matrix().to_4x4()`; order as the Blender name ("XYZ" ...).
pub fn euler_to_m4(rad: V3, order: &str) -> M4 {
    let o = hcsmith_core::bmath::rotmode_from_name(order).unwrap_or(1);
    m3_to_m4(&hcsmith_core::bmath::eulo_to_mat3(rad, o))
}

/// `units_convertor_iter("degree", "radian")`: Python double product, then float.
pub fn deg_to_rad(v: [f64; 3]) -> V3 {
    let conv = (std::f64::consts::PI * 2.0) / 360.0;
    [(v[0] * conv) as f32, (v[1] * conv) as f32, (v[2] * conv) as f32]
}

/// `array_to_matrix4`: 16 values in column order.
pub fn array_to_matrix4(a: &[f64]) -> M4 {
    let mut m = [[0f32; 4]; 4];
    for c in 0..4 {
        for k in 0..4 {
            m[c][k] = a.get(c * 4 + k).copied().unwrap_or(0.0) as f32;
        }
    }
    m
}

/// `matrix4_to_array`: 16 values in column order (float to double).
pub fn matrix4_to_array(m: &M4) -> Vec<f64> {
    m.iter().flat_map(|c| c.iter().map(|&x| x as f64)).collect()
}

/// `Matrix.Rotation(angle, 4, axis)` for the axes X, Y, Z (`axis_angle_to_mat3_single`).
pub fn rotation(angle: f32, axis: u8) -> M4 {
    let (s, c) = (angle.sin(), angle.cos());
    let m3: M3 = match axis {
        b'X' => [[1.0, 0.0, 0.0], [0.0, c, s], [0.0, -s, c]],
        b'Y' => [[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]],
        _ => [[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]],
    };
    m3_to_m4(&m3)
}

pub fn eq_m4(a: &M4, b: &M4) -> bool {
    a == b
}

// ---------------------------------------------------------------------------------------------
// bpy_extras.io_utils.axis_conversion
// ---------------------------------------------------------------------------------------------

/// `_axis_convert_matrix` (rows).
const AXIS_MATRIX: [[[f32; 3]; 3]; 23] = [
    [[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]],
    [[-1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, -1.0, 0.0]],
    [[-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]],
    [[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]],
    [[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]],
    [[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]],
    [[0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
    [[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
    [[0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [-1.0, 0.0, 0.0]],
    [[0.0, 0.0, -1.0], [0.0, -1.0, 0.0], [-1.0, 0.0, 0.0]],
    [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]],
    [[0.0, 1.0, 0.0], [0.0, 0.0, -1.0], [-1.0, 0.0, 0.0]],
    [[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]],
    [[0.0, 0.0, 1.0], [0.0, -1.0, 0.0], [1.0, 0.0, 0.0]],
    [[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]],
    [[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]],
    [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
    [[0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0]],
    [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
    [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]],
    [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]],
    [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]],
    [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]],
];

include!("axis_lut.rs");

/// `_axis_convert_num`: X Y Z -X -Y -Z -> 0..5.
pub fn axis_num(s: &str) -> Option<u32> {
    ["X", "Y", "Z", "-X", "-Y", "-Z"].iter().position(|&a| a == s).map(|i| i as u32)
}

/// `axis_conversion(from_forward, from_up, to_forward, to_up)` as a 3x3 matrix.
pub fn axis_conversion(from_forward: &str, from_up: &str, to_forward: &str, to_up: &str) -> Result<M3, String> {
    if from_forward == to_forward && from_up == to_up {
        return Ok([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);
    }
    let last = |s: &str| s.chars().last();
    if last(from_forward) == last(from_up) || last(to_forward) == last(to_up) {
        return Err("Invalid axis arguments passed, cannot use up/forward on the same axis".into());
    }
    let mut value = 0u32;
    for (i, a) in [from_forward, from_up, to_forward, to_up].iter().enumerate() {
        value |= axis_num(a).ok_or_else(|| format!("bad axis {a:?}"))? << (i * 3);
    }
    for (i, lut) in AXIS_LUT.iter().enumerate() {
        if lut.contains(&(value as u16)) {
            // Matrix(rows) -> m[col][row].
            let r = AXIS_MATRIX[i];
            return Ok([[r[0][0], r[1][0], r[2][0]], [r[0][1], r[1][1], r[2][1]], [r[0][2], r[1][2], r[2][2]]]);
        }
    }
    Err("unreachable axis conversion".into())
}

/// `axis_conversion(...).to_4x4()`.
pub fn axis_conversion4(from_forward: &str, from_up: &str, to_forward: &str, to_up: &str) -> Result<M4, String> {
    Ok(m3_to_m4(&axis_conversion(from_forward, from_up, to_forward, to_up)?))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn axis_default_fbx() {
        // FBX default (Y up, -Z forward) to Blender (Z up, Y forward): (x, y, z) -> (x, -z, y).
        let m = axis_conversion("-Z", "Y", "Y", "Z").unwrap();
        let v = [1.0f32, 2.0, 3.0];
        let r = [m[0][0] * v[0] + m[1][0] * v[1] + m[2][0] * v[2], m[0][1] * v[0] + m[1][1] * v[1] + m[2][1] * v[2], m[0][2] * v[0] + m[1][2] * v[1] + m[2][2] * v[2]];
        assert_eq!(r, [1.0, -3.0, 2.0]);
    }

    #[test]
    fn inverse() {
        let m = mul(&translation([1.0, 2.0, 3.0]), &scale(2.0));
        let i = inverted_safe(&m);
        let p = mul(&m, &i);
        for c in 0..4 {
            for k in 0..4 {
                assert!((p[c][k] - if c == k { 1.0 } else { 0.0 }).abs() < 1e-6);
            }
        }
    }
}
