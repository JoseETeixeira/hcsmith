//! Float32 matrix and vector helpers of blenlib (`math_matrix_c.cc`, `math_vector.cc`,
//! `math_rotation_c.cc`) and of mathutils, with the Blender operation order. Matrices are
//! `m[col][row]` (`crate::bmath::{M3, M4}`). Lane M5-B owns this file.

use crate::bmath::{M3, M4};

pub type V3 = [f32; 3];
pub type Q4 = [f32; 4];

pub const M3_IDENT: M3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
pub const M4_IDENT: M4 = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]];
pub const QT_IDENT: Q4 = [1.0, 0.0, 0.0, 0.0];

#[inline]
pub fn sub3(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
#[inline]
pub fn add3(a: V3, b: V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
#[inline]
pub fn scale3(a: V3, f: f32) -> V3 {
    [a[0] * f, a[1] * f, a[2] * f]
}
#[inline]
pub fn dot3(a: V3, b: V3) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
#[inline]
pub fn cross3(a: V3, b: V3) -> V3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
/// `len_v3` (float `sqrtf`).
#[inline]
pub fn len3(a: V3) -> f32 {
    dot3(a, a).sqrt()
}
/// `madd_v3_v3v3fl`: a + b * f.
#[inline]
pub fn madd3(a: V3, b: V3, f: f32) -> V3 {
    [a[0] + b[0] * f, a[1] + b[1] * f, a[2] + b[2] * f]
}

/// `normalize_v3_v3_length(r, a, 1)`: (normalized vector, old length). A vector with a squared
/// length of 1e-35 or less becomes zero (length 0).
pub fn normalize3(a: V3) -> (V3, f32) {
    let d = dot3(a, a);
    if d > 1.0e-35 {
        let d = d.sqrt();
        let f = 1.0 / d;
        ([a[0] * f, a[1] * f, a[2] * f], d)
    } else {
        ([0.0; 3], 0.0)
    }
}

/// mathutils `Vector.length` (double sum of float products, double `sqrt`).
pub fn py_length(a: V3) -> f64 {
    // dot_vn_vn: float products, double sum from the last item to the first.
    let mut d = 0f64;
    for i in (0..3).rev() {
        d += (a[i] * a[i]) as f64;
    }
    d.sqrt()
}

/// mathutils `Vector.normalized()` (`normalize_vn_vn`): `len_squared_vn` (double squares, summed
/// from the last item to the first), `d_sqrt = float(sqrt(d))`, then a float multiply by
/// `1.0f / d_sqrt`.
pub fn py_normalized(a: V3) -> V3 {
    let mut d = 0f64;
    for i in (0..3).rev() {
        d += (a[i] as f64) * (a[i] as f64);
    }
    if d > 1.0e-35 {
        let f = 1.0f32 / (d.sqrt() as f32);
        [a[0] * f, a[1] * f, a[2] * f]
    } else {
        [0.0; 3]
    }
}

/// `angle_normalized_v3v3` (the `asin` form, more precise than `acos` of the dot product).
pub fn angle_normalized_v3v3(v1: V3, v2: V3) -> f32 {
    if dot3(v1, v2) >= 0.0 {
        2.0 * safe_asinf(len3(sub3(v1, v2)) / 2.0)
    } else {
        let v2n = [-v2[0], -v2[1], -v2[2]];
        std::f32::consts::PI - 2.0 * safe_asinf(len3(sub3(v1, v2n)) / 2.0)
    }
}

/// `safe_asinf`.
fn safe_asinf(a: f32) -> f32 {
    if a <= -1.0 {
        -std::f32::consts::FRAC_PI_2
    } else if a >= 1.0 {
        std::f32::consts::FRAC_PI_2
    } else {
        a.asin()
    }
}

/// `angle_v3v3`: the angle between two vectors (normalized first).
pub fn angle_v3v3(a: V3, b: V3) -> f32 {
    let (va, _) = normalize3(a);
    let (vb, _) = normalize3(b);
    angle_normalized_v3v3(va, vb)
}

/// `project_v3_v3v3_normalized`: the projection of `p` on the unit vector `v`.
pub fn project_v3_v3v3_normalized(p: V3, v: V3) -> V3 {
    let mul = dot3(p, v);
    [mul * v[0], mul * v[1], mul * v[2]]
}

/// `axis_angle_normalized_to_mat3_ex`.
pub fn axis_angle_normalized_to_mat3_ex(axis: V3, s: f32, c: f32) -> M3 {
    let ico = 1.0 - c;
    let nsi = [axis[0] * s, axis[1] * s, axis[2] * s];
    let n00 = (axis[0] * axis[0]) * ico;
    let n01 = (axis[0] * axis[1]) * ico;
    let n11 = (axis[1] * axis[1]) * ico;
    let n02 = (axis[0] * axis[2]) * ico;
    let n12 = (axis[1] * axis[2]) * ico;
    let n22 = (axis[2] * axis[2]) * ico;
    [[n00 + c, n01 + nsi[2], n02 - nsi[1]], [n01 - nsi[2], n11 + c, n12 + nsi[0]], [n02 + nsi[1], n12 - nsi[0], n22 + c]]
}

/// `axis_angle_normalized_to_mat3`.
pub fn axis_angle_normalized_to_mat3(axis: V3, angle: f32) -> M3 {
    axis_angle_normalized_to_mat3_ex(axis, angle.sin(), angle.cos())
}

/// `axis_angle_to_mat3`: normalize the axis first; a zero axis gives the unit matrix.
pub fn axis_angle_to_mat3(axis: V3, angle: f32) -> M3 {
    let (n, len) = normalize3(axis);
    if len == 0.0 {
        return M3_IDENT;
    }
    axis_angle_normalized_to_mat3(n, angle)
}

/// `mul_m3_m3m3(R, A, B)`: A * B.
pub fn mul_m3(a: &M3, b: &M3) -> M3 {
    crate::bmath::mul_m3_m3m3(a, b)
}

/// `mul_m4_m4m4(R, A, B)`: A * B (SSE2 path: the two products of each half are summed first).
pub fn mul_m4(a: &M4, b: &M4) -> M4 {
    let mut r = [[0f32; 4]; 4];
    for i in 0..4 {
        for k in 0..4 {
            r[i][k] = (b[i][0] * a[0][k] + b[i][1] * a[1][k]) + (b[i][2] * a[2][k] + b[i][3] * a[3][k]);
        }
    }
    r
}

/// mathutils `Matrix @ Matrix` (4x4): each float product goes into a double sum.
pub fn py_mul_m4(a: &M4, b: &M4) -> M4 {
    let mut r = [[0f32; 4]; 4];
    for col in 0..4 {
        for row in 0..4 {
            let mut dot = 0f64;
            for item in 0..4 {
                dot += (a[item][row] * b[col][item]) as f64;
            }
            r[col][row] = dot as f32;
        }
    }
    r
}

/// mathutils `Matrix @ Vector` (4x4 with w = 1): float products, double sum.
pub fn py_mul_m4_v3(m: &M4, v: V3) -> V3 {
    let vv = [v[0], v[1], v[2], 1.0];
    let mut r = [0f32; 3];
    for (row, out) in r.iter_mut().enumerate() {
        let mut dot = 0f64;
        for (col, &x) in vv.iter().enumerate() {
            dot += (m[col][row] * x) as f64;
        }
        *out = dot as f32;
    }
    r
}

/// `mul_v3_m4v3`: m * (v, 1).
pub fn mul_m4_v3(m: &M4, v: V3) -> V3 {
    let (x, y) = (v[0], v[1]);
    [
        x * m[0][0] + y * m[1][0] + m[2][0] * v[2] + m[3][0],
        x * m[0][1] + y * m[1][1] + m[2][1] * v[2] + m[3][1],
        x * m[0][2] + y * m[1][2] + m[2][2] * v[2] + m[3][2],
    ]
}

/// `mul_mat3_m4_v3`: the 3x3 part of m times v.
pub fn mul_mat3_m4_v3(m: &M4, v: V3) -> V3 {
    let (x, y) = (v[0], v[1]);
    [x * m[0][0] + y * m[1][0] + m[2][0] * v[2], x * m[0][1] + y * m[1][1] + m[2][1] * v[2], x * m[0][2] + y * m[1][2] + m[2][2] * v[2]]
}

/// `copy_m4_m3` (translation zero).
pub fn m4_from_m3(m: &M3) -> M4 {
    [[m[0][0], m[0][1], m[0][2], 0.0], [m[1][0], m[1][1], m[1][2], 0.0], [m[2][0], m[2][1], m[2][2], 0.0], [0.0, 0.0, 0.0, 1.0]]
}

/// `copy_m3_m4`.
pub fn m3_from_m4(m: &M4) -> M3 {
    [[m[0][0], m[0][1], m[0][2]], [m[1][0], m[1][1], m[1][2]], [m[2][0], m[2][1], m[2][2]]]
}

/// `adjoint_m3_m3`.
fn adjoint_m3(m: &M3) -> M3 {
    [
        [m[1][1] * m[2][2] - m[1][2] * m[2][1], -m[0][1] * m[2][2] + m[0][2] * m[2][1], m[0][1] * m[1][2] - m[0][2] * m[1][1]],
        [-m[1][0] * m[2][2] + m[1][2] * m[2][0], m[0][0] * m[2][2] - m[0][2] * m[2][0], -m[0][0] * m[1][2] + m[0][2] * m[1][0]],
        [m[1][0] * m[2][1] - m[1][1] * m[2][0], -m[0][0] * m[2][1] + m[0][1] * m[2][0], m[0][0] * m[1][1] - m[0][1] * m[1][0]],
    ]
}

/// `invert_m3_m3`: adjoint times 1 / determinant. A singular matrix gives the adjoint (Blender
/// keeps it) and false.
pub fn invert_m3(m: &M3) -> (M3, bool) {
    let mut inv = adjoint_m3(m);
    let det = crate::bmath::determinant_m3(m);
    if det != 0.0 {
        let d = 1.0 / det;
        for c in inv.iter_mut() {
            for x in c.iter_mut() {
                *x *= d;
            }
        }
    }
    (inv, det != 0.0)
}

type P4 = [f32; 4];
#[inline]
fn sw(a: P4, b: P4, p: usize, q: usize, r: usize, s: usize) -> P4 {
    [a[p], a[q], b[r], b[s]]
}
#[inline]
fn movelh(a: P4, b: P4) -> P4 {
    [a[0], a[1], b[0], b[1]]
}
#[inline]
fn movehl(a: P4, b: P4) -> P4 {
    [b[2], b[3], a[2], a[3]]
}
#[inline]
fn pmul(a: P4, b: P4) -> P4 {
    [a[0] * b[0], a[1] * b[1], a[2] * b[2], a[3] * b[3]]
}
#[inline]
fn padd(a: P4, b: P4) -> P4 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]]
}
#[inline]
fn psub(a: P4, b: P4) -> P4 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2], a[3] - b[3]]
}
#[inline]
fn dup(a: P4, i: usize) -> P4 {
    [a[i]; 4]
}

/// `invert_m4_m4` (`EIG_invert_m4_m4`: Eigen 3.4 `computeInverseWithCheck` with threshold 0, the
/// SSE `compute_inverse_size4<float>` of `Eigen/src/LU/arch/InverseSize4.h`, the same lane
/// operations in the same order). A singular matrix gives zeros and false.
pub fn invert_m4(m: &M4) -> (M4, bool) {
    // Singular check: Eigen compares |determinant| > 0 (the value is only used for this test).
    let a64: [[f64; 4]; 4] = std::array::from_fn(|c| std::array::from_fn(|r| m[c][r] as f64));
    let det64 = {
        let s0 = a64[0][0] * a64[1][1] - a64[1][0] * a64[0][1];
        let s1 = a64[0][0] * a64[1][2] - a64[1][0] * a64[0][2];
        let s2 = a64[0][0] * a64[1][3] - a64[1][0] * a64[0][3];
        let s3 = a64[0][1] * a64[1][2] - a64[1][1] * a64[0][2];
        let s4 = a64[0][1] * a64[1][3] - a64[1][1] * a64[0][3];
        let s5 = a64[0][2] * a64[1][3] - a64[1][2] * a64[0][3];
        let c5 = a64[2][2] * a64[3][3] - a64[3][2] * a64[2][3];
        let c4 = a64[2][1] * a64[3][3] - a64[3][1] * a64[2][3];
        let c3 = a64[2][1] * a64[3][2] - a64[3][1] * a64[2][2];
        let c2 = a64[2][0] * a64[3][3] - a64[3][0] * a64[2][3];
        let c1 = a64[2][0] * a64[3][2] - a64[3][0] * a64[2][2];
        let c0 = a64[2][0] * a64[3][1] - a64[3][0] * a64[2][1];
        s0 * c5 - s1 * c4 + s2 * c3 + s3 * c2 - s4 * c1 + s5 * c0
    };
    if det64 == 0.0 || !det64.is_finite() {
        return ([[0.0; 4]; 4], false);
    }
    let (l1, l2, l3, l4) = (m[0], m[1], m[2], m[3]);
    // Column-major storage on both sides (StorageOrdersMatch).
    let a = movelh(l1, l2);
    let b = movehl(l2, l1);
    let c = movelh(l3, l4);
    let d = movehl(l4, l3);
    let mut ab = pmul(sw(a, a, 3, 3, 0, 0), b);
    ab = psub(ab, pmul(sw(a, a, 1, 1, 2, 2), sw(b, b, 2, 3, 0, 1)));
    let mut dc = pmul(sw(d, d, 3, 3, 0, 0), c);
    dc = psub(dc, pmul(sw(d, d, 1, 1, 2, 2), sw(c, c, 2, 3, 0, 1)));
    let mut da = pmul(sw(a, a, 3, 3, 1, 1), a);
    da = psub(da, movehl(da, da));
    let mut db = pmul(sw(b, b, 3, 3, 1, 1), b);
    db = psub(db, movehl(db, db));
    let mut dcd = pmul(sw(c, c, 3, 3, 1, 1), c);
    dcd = psub(dcd, movehl(dcd, dcd));
    let mut dd = pmul(sw(d, d, 3, 3, 1, 1), d);
    dd = psub(dd, movehl(dd, dd));
    let mut dt = pmul(sw(dc, dc, 0, 2, 1, 3), ab);
    dt = padd(dt, movehl(dt, dt));
    dt = padd(dt, sw(dt, dt, 1, 0, 0, 0));
    let d1 = pmul(da, dd);
    let d2 = pmul(db, dcd);
    let det = dup(psub(padd(d1, d2), dt), 0);
    let rd0 = 1.0f32 / det[0];
    let mut id = pmul(sw(c, c, 0, 0, 2, 2), movelh(ab, ab));
    id = padd(id, pmul(sw(c, c, 1, 1, 3, 3), movehl(ab, ab)));
    id = psub(pmul(d, dup(da, 0)), id);
    let mut ia = pmul(sw(b, b, 0, 0, 2, 2), movelh(dc, dc));
    ia = padd(ia, pmul(sw(b, b, 1, 1, 3, 3), movehl(dc, dc)));
    ia = psub(pmul(a, dup(dd, 0)), ia);
    let mut ib = pmul(d, sw(ab, ab, 3, 0, 3, 0));
    ib = psub(ib, pmul(sw(d, d, 1, 0, 3, 2), sw(ab, ab, 2, 1, 2, 1)));
    ib = psub(pmul(c, dup(db, 0)), ib);
    let mut ic = pmul(a, sw(dc, dc, 3, 0, 3, 0));
    ic = psub(ic, pmul(sw(a, a, 1, 0, 3, 2), sw(dc, dc, 2, 1, 2, 1)));
    ic = psub(pmul(b, dup(dcd, 0)), ic);
    let rd = [rd0, -rd0, -rd0, rd0];
    let ia = pmul(ia, rd);
    let ib = pmul(ib, rd);
    let ic = pmul(ic, rd);
    let id = pmul(id, rd);
    let r = [sw(ia, ib, 3, 1, 3, 1), sw(ia, ib, 2, 0, 2, 0), sw(ic, id, 3, 1, 3, 1), sw(ic, id, 2, 0, 2, 0)];
    (r, true)
}

/// `size_to_mat3`.
pub fn size_to_mat3(s: V3) -> M3 {
    [[s[0], 0.0, 0.0], [0.0, s[1], 0.0], [0.0, 0.0, s[2]]]
}

/// `mat4_to_size`: the lengths of the 3 axes.
pub fn mat4_to_size(m: &M4) -> V3 {
    [len3([m[0][0], m[0][1], m[0][2]]), len3([m[1][0], m[1][1], m[1][2]]), len3([m[2][0], m[2][1], m[2][2]])]
}

/// `rescale_m4`: multiply the 3 axes by `s`.
pub fn rescale_m4(m: &mut M4, s: V3) {
    for (c, f) in s.iter().enumerate() {
        for r in 0..3 {
            m[c][r] *= f;
        }
    }
}

/// `normalize_m3`: each axis to unit length.
pub fn normalize_m3(m: &M3) -> M3 {
    [normalize3(m[0]).0, normalize3(m[1]).0, normalize3(m[2]).0]
}

/// `mat3_to_quat`: normalize the axes, then `mat3_normalized_to_quat`.
pub fn mat3_to_quat(m: &M3) -> Q4 {
    crate::bmath::mat3_normalized_to_quat(&normalize_m3(m))
}

/// `mul_qt_v3`: rotate v by the unit quaternion q (w, x, y, z).
pub fn mul_qt_v3(q: Q4, v: V3) -> V3 {
    let mut r = v;
    let t0 = -q[1] * r[0] - q[2] * r[1] - q[3] * r[2];
    let t1 = q[0] * r[0] + q[2] * r[2] - q[3] * r[1];
    let t2 = q[0] * r[1] + q[3] * r[0] - q[1] * r[2];
    r[2] = q[0] * r[2] + q[1] * r[1] - q[2] * r[0];
    r[0] = t1;
    r[1] = t2;
    let t1 = t0 * -q[1] + r[0] * q[0] - r[1] * q[3] + r[2] * q[2];
    let t2 = t0 * -q[2] + r[1] * q[0] - r[2] * q[1] + r[0] * q[3];
    r[2] = t0 * -q[3] + r[2] * q[0] - r[0] * q[2] + r[1] * q[1];
    r[0] = t1;
    r[1] = t2;
    r
}

/// `mul_qt_qtqt`: a * b.
pub fn mul_qt(a: Q4, b: Q4) -> Q4 {
    crate::bmath::mul_qt_qtqt(a, b)
}

/// `conjugate_qt`.
pub fn conj_qt(q: Q4) -> Q4 {
    [q[0], -q[1], -q[2], -q[3]]
}

/// `quat_to_mat3` (double inside).
pub fn quat_to_mat3(q: Q4) -> M3 {
    crate::bmath::quat_to_mat3(q)
}

/// `normalize_qt`.
pub fn normalize_qt(q: Q4) -> Q4 {
    crate::bmath::normalize_qt(q)
}

/// mathutils `Matrix.Translation(t) @ Quaternion(r).to_matrix().to_4x4()`.
pub fn py_loc_quat(t: V3, r: Q4) -> M4 {
    let mut tm = M4_IDENT;
    tm[3][0] = t[0];
    tm[3][1] = t[1];
    tm[3][2] = t[2];
    py_mul_m4(&tm, &m4_from_m3(&quat_to_mat3(r)))
}

/// `loc_quat_size_to_mat4` (normalized quaternion).
pub fn loc_quat_size_to_mat4(loc: V3, q: Q4, size: V3) -> M4 {
    let r = quat_to_mat3(normalize_qt(q));
    [
        [r[0][0] * size[0], r[0][1] * size[0], r[0][2] * size[0], 0.0],
        [r[1][0] * size[1], r[1][1] * size[1], r[1][2] * size[1], 0.0],
        [r[2][0] * size[2], r[2][1] * size[2], r[2][2] * size[2], 0.0],
        [loc[0], loc[1], loc[2], 1.0],
    ]
}

/// `mat4_to_loc_rot_size` with the rotation as a quaternion (`mat3_normalized_to_quat`).
pub fn mat4_to_loc_quat_size(m: &M4) -> (V3, Q4, V3) {
    let (loc, rot, size) = crate::bmath::mat4_to_loc_rot_size(m);
    (loc, crate::bmath::mat3_normalized_to_quat(&rot), size)
}

/// Largest absolute difference of two matrices.
pub fn max_diff_m4(a: &M4, b: &M4) -> f32 {
    let mut d = 0f32;
    for c in 0..4 {
        for r in 0..4 {
            d = d.max((a[c][r] - b[c][r]).abs());
        }
    }
    d
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn invert_roundtrip() {
        let m = loc_quat_size_to_mat4([1.0, -2.0, 0.5], normalize_qt([0.9, 0.1, -0.3, 0.2]), [1.0, 2.0, 0.5]);
        let (i, ok) = invert_m4(&m);
        assert!(ok);
        assert!(max_diff_m4(&mul_m4(&m, &i), &M4_IDENT) < 1e-6);
    }
}

/// `determinant_m2` (blenlib).
#[inline]
pub fn determinant_m2(a: f32, b: f32, c: f32, d: f32) -> f32 {
    a * d - b * c
}

/// `determinant_m3` (blenlib, 9 values).
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn determinant_m3(a1: f32, a2: f32, a3: f32, b1: f32, b2: f32, b3: f32, c1: f32, c2: f32, c3: f32) -> f32 {
    a1 * determinant_m2(b2, b3, c2, c3) - b1 * determinant_m2(a2, a3, c2, c3) + c1 * determinant_m2(a2, a3, b2, b3)
}

/// `determinant_m4` (blenlib).
pub fn determinant_m4(m: &M4) -> f32 {
    let (a1, b1, c1, d1) = (m[0][0], m[0][1], m[0][2], m[0][3]);
    let (a2, b2, c2, d2) = (m[1][0], m[1][1], m[1][2], m[1][3]);
    let (a3, b3, c3, d3) = (m[2][0], m[2][1], m[2][2], m[2][3]);
    let (a4, b4, c4, d4) = (m[3][0], m[3][1], m[3][2], m[3][3]);
    a1 * determinant_m3(b2, b3, b4, c2, c3, c4, d2, d3, d4) - b1 * determinant_m3(a2, a3, a4, c2, c3, c4, d2, d3, d4)
        + c1 * determinant_m3(a2, a3, a4, b2, b3, b4, d2, d3, d4)
        - d1 * determinant_m3(a2, a3, a4, b2, b3, b4, c2, c3, c4)
}

/// `adjoint_m4_m4` (blenlib).
pub fn adjoint_m4(m: &M4) -> M4 {
    let (a1, b1, c1, d1) = (m[0][0], m[0][1], m[0][2], m[0][3]);
    let (a2, b2, c2, d2) = (m[1][0], m[1][1], m[1][2], m[1][3]);
    let (a3, b3, c3, d3) = (m[2][0], m[2][1], m[2][2], m[2][3]);
    let (a4, b4, c4, d4) = (m[3][0], m[3][1], m[3][2], m[3][3]);
    let mut r = [[0f32; 4]; 4];
    r[0][0] = determinant_m3(b2, b3, b4, c2, c3, c4, d2, d3, d4);
    r[1][0] = -determinant_m3(a2, a3, a4, c2, c3, c4, d2, d3, d4);
    r[2][0] = determinant_m3(a2, a3, a4, b2, b3, b4, d2, d3, d4);
    r[3][0] = -determinant_m3(a2, a3, a4, b2, b3, b4, c2, c3, c4);
    r[0][1] = -determinant_m3(b1, b3, b4, c1, c3, c4, d1, d3, d4);
    r[1][1] = determinant_m3(a1, a3, a4, c1, c3, c4, d1, d3, d4);
    r[2][1] = -determinant_m3(a1, a3, a4, b1, b3, b4, d1, d3, d4);
    r[3][1] = determinant_m3(a1, a3, a4, b1, b3, b4, c1, c3, c4);
    r[0][2] = determinant_m3(b1, b2, b4, c1, c2, c4, d1, d2, d4);
    r[1][2] = -determinant_m3(a1, a2, a4, c1, c2, c4, d1, d2, d4);
    r[2][2] = determinant_m3(a1, a2, a4, b1, b2, b4, d1, d2, d4);
    r[3][2] = -determinant_m3(a1, a2, a4, b1, b2, b4, c1, c2, c4);
    r[0][3] = -determinant_m3(b1, b2, b3, c1, c2, c3, d1, d2, d3);
    r[1][3] = determinant_m3(a1, a2, a3, c1, c2, c3, d1, d2, d3);
    r[2][3] = -determinant_m3(a1, a2, a3, b1, b2, b3, d1, d2, d3);
    r[3][3] = determinant_m3(a1, a2, a3, b1, b2, b3, c1, c2, c3);
    r
}

/// mathutils `Matrix.inverted_safe()` for 4x4 (`matrix_invert_safe_internal`): adjoint / det;
/// a zero determinant adds `PSEUDOINVERSE_EPSILON` (1e-8) to the diagonal first.
pub fn py_inverted_safe(m: &M4) -> M4 {
    let mut a = *m;
    let mut det = determinant_m4(&a);
    if det == 0.0 {
        for (i, c) in a.iter_mut().enumerate() {
            c[i] += 1e-8;
        }
        det = determinant_m4(&a);
        if det == 0.0 {
            return M4_IDENT;
        }
    }
    let adj = adjoint_m4(&a);
    let mut r = [[0f32; 4]; 4];
    for c in 0..4 {
        for rr in 0..4 {
            r[c][rr] = adj[c][rr] / det;
        }
    }
    r
}
