//! `hcsmith.math`: the `mathutils` classes with the same names and semantics (Blender v5.2.0
//! `source/blender/python/mathutils`). Values are stored as float32 like Blender; sums that
//! Blender does in double are done in double here too, in the same order.
//!
//! Wrapped values: a `Vector`, `Matrix`, `Quaternion` or `Euler` that an object hands out (for
//! example `obj.location`) has an owner. Reads get the current value from the owner and writes go
//! back to it, like the mathutils callbacks. An owner is any Python object with the methods
//! `_hcs_get(key) -> list[float]` and `_hcs_set(key, list[float])`.

use pyo3::exceptions::{PyAttributeError, PyBufferError, PyIndexError, PyRuntimeError, PyTypeError, PyValueError, PyZeroDivisionError};
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::{PyList, PySlice, PyTuple};
use std::os::raw::{c_char, c_int, c_void};
use std::ptr;

#[path = "noise.rs"]
pub mod noise;
#[path = "scanfill.rs"]
pub mod scanfill;

pub const EULER_HYPOT_EPSILON: f32 = 0.0000375;

// ------------------------------------------------------------------------------------------------
// Blender math kernels (blenlib), float32 unless Blender uses double.
// ------------------------------------------------------------------------------------------------

type M3 = [[f32; 3]; 3]; // m[col][row]
type M4 = [[f32; 4]; 4];

/// `dot_vn_vn`: products in float, sum in double, from the last item to the first.
pub fn dot_vn(a: &[f32], b: &[f32]) -> f64 {
    let mut d = 0.0f64;
    for i in (0..a.len().min(b.len())).rev() {
        d += (a[i] * b[i]) as f64;
    }
    d
}
/// `len_squared_vn`: squares in double, from the last item.
pub fn len_squared_vn(a: &[f32]) -> f64 {
    let mut d = 0.0f64;
    for i in (0..a.len()).rev() {
        let x = a[i] as f64;
        d += x * x;
    }
    d
}
/// `normalize_vn_vn`: returns the length (float).
pub fn normalize_vn(a: &mut [f32]) -> f32 {
    let d = len_squared_vn(a);
    if d > 1.0e-35 {
        let l = d.sqrt() as f32;
        let f = 1.0f32 / l;
        for x in a.iter_mut() {
            *x *= f;
        }
        l
    } else {
        a.iter_mut().for_each(|x| *x = 0.0);
        0.0
    }
}
#[inline]
pub fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
#[inline]
pub fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
#[inline]
pub fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
#[inline]
pub fn len3(a: [f32; 3]) -> f32 {
    dot3(a, a).sqrt()
}
/// `normalize_v3_v3` (`normalize_v3_v3_length` with 1.0).
pub fn normalize3(a: [f32; 3]) -> ([f32; 3], f32) {
    let d = dot3(a, a);
    if d > 1.0e-35 {
        let l = d.sqrt();
        let f = 1.0 / l;
        ([a[0] * f, a[1] * f, a[2] * f], l)
    } else {
        ([0.0; 3], 0.0)
    }
}
fn safe_acosf(a: f32) -> f32 {
    if a <= -1.0 {
        std::f32::consts::PI
    } else if a >= 1.0 {
        0.0
    } else {
        a.acos()
    }
}
fn safe_asinf(a: f32) -> f32 {
    if a <= -1.0 {
        -std::f32::consts::FRAC_PI_2
    } else if a >= 1.0 {
        std::f32::consts::FRAC_PI_2
    } else {
        a.asin()
    }
}
pub fn angle_normalized_v3v3(v1: [f32; 3], v2: [f32; 3]) -> f32 {
    if dot3(v1, v2) >= 0.0 {
        return 2.0 * safe_asinf(len3(sub3(v1, v2)) / 2.0);
    }
    let n = [-v2[0], -v2[1], -v2[2]];
    std::f32::consts::PI - 2.0 * safe_asinf(len3(sub3(v1, n)) / 2.0)
}
fn dot_qt(a: &[f32; 4], b: &[f32; 4]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]
}
pub fn mul_qt_qtqt(a: &[f32; 4], b: &[f32; 4]) -> [f32; 4] {
    let t0 = a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3];
    let t1 = a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2];
    let t2 = a[0] * b[2] + a[2] * b[0] + a[3] * b[1] - a[1] * b[3];
    let t3 = a[0] * b[3] + a[3] * b[0] + a[1] * b[2] - a[2] * b[1];
    [t0, t1, t2, t3]
}
pub fn mul_qt_v3(q: &[f32; 4], r: [f32; 3]) -> [f32; 3] {
    let mut r = r;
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
pub fn normalize_qt(q: &mut [f32; 4]) -> f32 {
    let len = dot_qt(q, q).sqrt();
    if len != 0.0 {
        let f = 1.0 / len;
        q.iter_mut().for_each(|x| *x *= f);
    } else {
        *q = [0.0, 1.0, 0.0, 0.0];
    }
    len
}
pub fn quat_to_mat3(q: &[f32; 4]) -> M3 {
    let s2 = std::f64::consts::SQRT_2;
    let q0 = s2 * q[0] as f64;
    let q1 = s2 * q[1] as f64;
    let q2 = s2 * q[2] as f64;
    let q3 = s2 * q[3] as f64;
    let qda = q0 * q1;
    let qdb = q0 * q2;
    let qdc = q0 * q3;
    let qaa = q1 * q1;
    let qab = q1 * q2;
    let qac = q1 * q3;
    let qbb = q2 * q2;
    let qbc = q2 * q3;
    let qcc = q3 * q3;
    [
        [(1.0 - qbb - qcc) as f32, (qdc + qab) as f32, (-qdb + qac) as f32],
        [(-qdc + qab) as f32, (1.0 - qaa - qcc) as f32, (qda + qbc) as f32],
        [(qdb + qac) as f32, (-qda + qbc) as f32, (1.0 - qaa - qbb) as f32],
    ]
}
pub fn axis_angle_normalized_to_quat(axis: [f32; 3], angle: f32) -> [f32; 4] {
    let phi = 0.5 * angle;
    let si = phi.sin();
    let co = phi.cos();
    [co, axis[0] * si, axis[1] * si, axis[2] * si]
}
pub fn axis_angle_to_quat(axis: [f32; 3], angle: f32) -> [f32; 4] {
    let (n, l) = normalize3(axis);
    if l != 0.0 { axis_angle_normalized_to_quat(n, angle) } else { [1.0, 0.0, 0.0, 0.0] }
}
pub fn axis_angle_normalized_to_mat3_ex(axis: [f32; 3], s: f32, c: f32) -> M3 {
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
pub fn axis_angle_to_mat3(axis: [f32; 3], angle: f32) -> M3 {
    let (n, l) = normalize3(axis);
    if l == 0.0 {
        return unit_m3();
    }
    axis_angle_normalized_to_mat3_ex(n, angle.sin(), angle.cos())
}
fn axis_angle_to_mat3_single(axis: char, angle: f32) -> M3 {
    let c = angle.cos();
    let s = angle.sin();
    match axis {
        'X' => [[1.0, 0.0, 0.0], [0.0, c, s], [0.0, -s, c]],
        'Y' => [[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]],
        _ => [[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]],
    }
}
pub fn unit_m3() -> M3 {
    [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
}
pub fn determinant_m3_array(m: &M3) -> f32 {
    m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[1][0] * (m[0][1] * m[2][2] - m[0][2] * m[2][1])
        + m[2][0] * (m[0][1] * m[1][2] - m[0][2] * m[1][1])
}
fn determinant_m2(a: f32, b: f32, c: f32, d: f32) -> f32 {
    a * d - b * c
}
#[allow(clippy::too_many_arguments)]
fn determinant_m3(a1: f32, a2: f32, a3: f32, b1: f32, b2: f32, b3: f32, c1: f32, c2: f32, c3: f32) -> f32 {
    a1 * determinant_m2(b2, b3, c2, c3) - b1 * determinant_m2(a2, a3, c2, c3) + c1 * determinant_m2(a2, a3, b2, b3)
}
fn determinant_m4(m: &M4) -> f32 {
    let (a1, b1, c1, d1) = (m[0][0], m[0][1], m[0][2], m[0][3]);
    let (a2, b2, c2, d2) = (m[1][0], m[1][1], m[1][2], m[1][3]);
    let (a3, b3, c3, d3) = (m[2][0], m[2][1], m[2][2], m[2][3]);
    let (a4, b4, c4, d4) = (m[3][0], m[3][1], m[3][2], m[3][3]);
    a1 * determinant_m3(b2, b3, b4, c2, c3, c4, d2, d3, d4) - b1 * determinant_m3(a2, a3, a4, c2, c3, c4, d2, d3, d4)
        + c1 * determinant_m3(a2, a3, a4, b2, b3, b4, d2, d3, d4)
        - d1 * determinant_m3(a2, a3, a4, b2, b3, b4, c2, c3, c4)
}
fn adjoint_m3(m: &M3) -> M3 {
    let (m00, m01, m02) = (m[0][0], m[0][1], m[0][2]);
    let (m10, m11, m12) = (m[1][0], m[1][1], m[1][2]);
    let (m20, m21, m22) = (m[2][0], m[2][1], m[2][2]);
    [
        [m11 * m22 - m12 * m21, -m01 * m22 + m02 * m21, m01 * m12 - m02 * m11],
        [-m10 * m22 + m12 * m20, m00 * m22 - m02 * m20, -m00 * m12 + m02 * m10],
        [m10 * m21 - m11 * m20, -m00 * m21 + m01 * m20, m00 * m11 - m01 * m10],
    ]
}
fn adjoint_m4(m: &M4) -> M4 {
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
fn normalize_m3(m: &M3) -> M3 {
    [normalize3(m[0]).0, normalize3(m[1]).0, normalize3(m[2]).0]
}
fn negate_m3(m: &mut M3) {
    for c in m.iter_mut() {
        for x in c.iter_mut() {
            *x = -*x;
        }
    }
}
pub fn mat3_normalized_to_quat_fast(mat: &M3) -> [f32; 4] {
    let mut q = [0f32; 4];
    if mat[2][2] < 0.0 {
        if mat[0][0] > mat[1][1] {
            let trace = 1.0 + mat[0][0] - mat[1][1] - mat[2][2];
            let mut s = 2.0 * trace.sqrt();
            if mat[1][2] < mat[2][1] {
                s = -s;
            }
            q[1] = 0.25 * s;
            s = 1.0 / s;
            q[0] = (mat[1][2] - mat[2][1]) * s;
            q[2] = (mat[0][1] + mat[1][0]) * s;
            q[3] = (mat[2][0] + mat[0][2]) * s;
            if trace == 1.0 && q[0] == 0.0 && q[2] == 0.0 && q[3] == 0.0 {
                q[1] = 1.0;
            }
        } else {
            let trace = 1.0 - mat[0][0] + mat[1][1] - mat[2][2];
            let mut s = 2.0 * trace.sqrt();
            if mat[2][0] < mat[0][2] {
                s = -s;
            }
            q[2] = 0.25 * s;
            s = 1.0 / s;
            q[0] = (mat[2][0] - mat[0][2]) * s;
            q[1] = (mat[0][1] + mat[1][0]) * s;
            q[3] = (mat[1][2] + mat[2][1]) * s;
            if trace == 1.0 && q[0] == 0.0 && q[1] == 0.0 && q[3] == 0.0 {
                q[2] = 1.0;
            }
        }
    } else if mat[0][0] < -mat[1][1] {
        let trace = 1.0 - mat[0][0] - mat[1][1] + mat[2][2];
        let mut s = 2.0 * trace.sqrt();
        if mat[0][1] < mat[1][0] {
            s = -s;
        }
        q[3] = 0.25 * s;
        s = 1.0 / s;
        q[0] = (mat[0][1] - mat[1][0]) * s;
        q[1] = (mat[2][0] + mat[0][2]) * s;
        q[2] = (mat[1][2] + mat[2][1]) * s;
        if trace == 1.0 && q[0] == 0.0 && q[1] == 0.0 && q[2] == 0.0 {
            q[3] = 1.0;
        }
    } else {
        let trace = 1.0 + mat[0][0] + mat[1][1] + mat[2][2];
        let mut s = 2.0 * trace.sqrt();
        q[0] = 0.25 * s;
        s = 1.0 / s;
        q[1] = (mat[1][2] - mat[2][1]) * s;
        q[2] = (mat[2][0] - mat[0][2]) * s;
        q[3] = (mat[0][1] - mat[1][0]) * s;
        if trace == 1.0 && q[1] == 0.0 && q[2] == 0.0 && q[3] == 0.0 {
            q[0] = 1.0;
        }
    }
    let l2 = dot_qt(&q, &q);
    if ((l2 - 1.0) as f64).abs() >= (0.0002f32 * 3.0) as f64 {
        normalize_qt(&mut q);
    }
    q
}
fn mat3_normalized_to_quat_with_checks(mut m: M3) -> [f32; 4] {
    let det = determinant_m3_array(&m);
    if !det.is_finite() {
        m = unit_m3();
    } else if det < 0.0 {
        negate_m3(&mut m);
    }
    mat3_normalized_to_quat_fast(&m)
}
pub fn mat3_to_quat(m: &M3) -> [f32; 4] {
    mat3_normalized_to_quat_with_checks(normalize_m3(m))
}

/// Euler orders: (axes, parity). Index 0 = XYZ ... 5 = ZYX (Blender `rotOrders`).
const ROT_ORDERS: [([usize; 3], bool); 6] =
    [([0, 1, 2], false), ([0, 2, 1], true), ([1, 0, 2], true), ([1, 2, 0], false), ([2, 0, 1], false), ([2, 1, 0], true)];
const ORDER_NAMES: [&str; 6] = ["XYZ", "XZY", "YXZ", "YZX", "ZXY", "ZYX"];

fn order_index(s: &str) -> PyResult<usize> {
    ORDER_NAMES.iter().position(|n| *n == s).ok_or_else(|| PyValueError::new_err(format!("invalid euler order '{s}'")))
}

pub fn eulo_to_mat3(e: [f32; 3], order: usize) -> M3 {
    let (ax, parity) = ROT_ORDERS[order];
    let (i, j, k) = (ax[0], ax[1], ax[2]);
    let (ti, tj, th) = if parity { (-e[i] as f64, -e[j] as f64, -e[k] as f64) } else { (e[i] as f64, e[j] as f64, e[k] as f64) };
    let (ci, cj, ch) = (ti.cos(), tj.cos(), th.cos());
    let (si, sj, sh) = (ti.sin(), tj.sin(), th.sin());
    let cc = ci * ch;
    let cs = ci * sh;
    let sc = si * ch;
    let ss = si * sh;
    let mut m = [[0f32; 3]; 3];
    m[i][i] = (cj * ch) as f32;
    m[j][i] = (sj * sc - cs) as f32;
    m[k][i] = (sj * cc + ss) as f32;
    m[i][j] = (cj * sh) as f32;
    m[j][j] = (sj * ss + cc) as f32;
    m[k][j] = (sj * cs - sc) as f32;
    m[i][k] = (-sj) as f32;
    m[j][k] = (cj * si) as f32;
    m[k][k] = (cj * ci) as f32;
    m
}
/// `eul_to_mat3` (XYZ): the same as `eulo_to_mat3` with order 0 (Blender uses a separate function
/// with the same double math).
pub fn eul_to_mat3(e: [f32; 3]) -> M3 {
    eulo_to_mat3(e, 0)
}
pub fn eulo_to_quat(e: [f32; 3], order: usize) -> [f32; 4] {
    if order == 0 {
        // eul_to_quat (float math)
        let ti = e[0] * 0.5;
        let tj = e[1] * 0.5;
        let th = e[2] * 0.5;
        let (ci, cj, ch) = (ti.cos(), tj.cos(), th.cos());
        let (si, sj, sh) = (ti.sin(), tj.sin(), th.sin());
        let cc = ci * ch;
        let cs = ci * sh;
        let sc = si * ch;
        let ss = si * sh;
        return [cj * cc + sj * ss, cj * sc - sj * cs, cj * ss + sj * cc, cj * cs - sj * sc];
    }
    let (ax, parity) = ROT_ORDERS[order];
    let (i, j, k) = (ax[0], ax[1], ax[2]);
    let ti = e[i] as f64 * 0.5;
    let tj = e[j] as f64 * if parity { -0.5 } else { 0.5 };
    let th = e[k] as f64 * 0.5;
    let (ci, cj, ch) = (ti.cos(), tj.cos(), th.cos());
    let (si, sj, sh) = (ti.sin(), tj.sin(), th.sin());
    let cc = ci * ch;
    let cs = ci * sh;
    let sc = si * ch;
    let ss = si * sh;
    let mut a = [0f64; 3];
    a[i] = cj * sc - sj * cs;
    a[j] = cj * ss + sj * cc;
    a[k] = cj * cs - sj * sc;
    let mut q = [(cj * cc + sj * ss) as f32, a[0] as f32, a[1] as f32, a[2] as f32];
    if parity {
        q[j + 1] = -q[j + 1];
    }
    q
}
fn mat3_normalized_to_eulo2(m: &M3, order: usize) -> ([f32; 3], [f32; 3]) {
    let (ax, parity) = ROT_ORDERS[order];
    let (i, j, k) = (ax[0], ax[1], ax[2]);
    let cy = m[i][i].hypot(m[i][j]);
    let mut e1 = [0f32; 3];
    let mut e2 = [0f32; 3];
    if cy > EULER_HYPOT_EPSILON {
        e1[i] = m[j][k].atan2(m[k][k]);
        e1[j] = (-m[i][k]).atan2(cy);
        e1[k] = m[i][j].atan2(m[i][i]);
        e2[i] = (-m[j][k]).atan2(-m[k][k]);
        e2[j] = (-m[i][k]).atan2(-cy);
        e2[k] = (-m[i][j]).atan2(-m[i][i]);
    } else {
        e1[i] = (-m[k][j]).atan2(m[j][j]);
        e1[j] = (-m[i][k]).atan2(cy);
        e1[k] = 0.0;
        e2 = e1;
    }
    if parity {
        e1 = [-e1[0], -e1[1], -e1[2]];
        e2 = [-e2[0], -e2[1], -e2[2]];
    }
    (e1, e2)
}
fn mat3_normalized_to_eul2(m: &M3) -> ([f32; 3], [f32; 3]) {
    let cy = m[0][0].hypot(m[0][1]);
    if cy > EULER_HYPOT_EPSILON {
        (
            [m[1][2].atan2(m[2][2]), (-m[0][2]).atan2(cy), m[0][1].atan2(m[0][0])],
            [(-m[1][2]).atan2(-m[2][2]), (-m[0][2]).atan2(-cy), (-m[0][1]).atan2(-m[0][0])],
        )
    } else {
        let e = [(-m[2][1]).atan2(m[1][1]), (-m[0][2]).atan2(cy), 0.0];
        (e, e)
    }
}
fn abs_sum(e: &[f32; 3]) -> f32 {
    e[0].abs() + e[1].abs() + e[2].abs()
}
pub fn mat3_normalized_to_eulo(m: &M3, order: usize) -> [f32; 3] {
    let (e1, e2) = if order == 0 { mat3_normalized_to_eul2(m) } else { mat3_normalized_to_eulo2(m, order) };
    if abs_sum(&e1) > abs_sum(&e2) { e2 } else { e1 }
}
pub fn compatible_eul(eul: &mut [f32; 3], old: &[f32; 3]) {
    let pi_thresh = std::f32::consts::PI;
    let pi_x2 = 2.0 * std::f32::consts::PI;
    let mut deul = [0f32; 3];
    for i in 0..3 {
        deul[i] = eul[i] - old[i];
        if deul[i] > pi_thresh {
            eul[i] -= ((deul[i] / pi_x2) + 0.5).floor() * pi_x2;
            deul[i] = eul[i] - old[i];
        } else if deul[i] < -pi_thresh {
            eul[i] += ((-deul[i] / pi_x2) + 0.5).floor() * pi_x2;
            deul[i] = eul[i] - old[i];
        }
    }
    let (mut i, mut j, mut k) = (0usize, 1usize, 2usize);
    while i < 3 {
        let pi = std::f64::consts::PI;
        if (deul[i].abs() as f64) > pi && (deul[j].abs() as f64) < pi / 2.0 && (deul[k].abs() as f64) < pi / 2.0 {
            if deul[i] > 0.0 {
                eul[i] -= pi_x2;
            } else {
                eul[i] += pi_x2;
            }
        }
        j = k;
        k = i;
        i += 1;
    }
}
fn mat3_normalized_to_compatible_eulo(m: &M3, old: &[f32; 3], order: usize) -> [f32; 3] {
    let (mut e1, mut e2) = if order == 0 { mat3_normalized_to_eul2(m) } else { mat3_normalized_to_eulo2(m, order) };
    compatible_eul(&mut e1, old);
    compatible_eul(&mut e2, old);
    let d1 = (e1[0] - old[0]).abs() + (e1[1] - old[1]).abs() + (e1[2] - old[2]).abs();
    let d2 = (e2[0] - old[0]).abs() + (e2[1] - old[1]).abs() + (e2[2] - old[2]).abs();
    if d1 > d2 { e2 } else { e1 }
}
fn interp_dot_slerp(t: f32, cosom: f32) -> [f32; 2] {
    let eps = 1e-4f32;
    if cosom.abs() < 1.0 - eps {
        let omega = cosom.acos();
        let sinom = omega.sin();
        [((1.0 - t) * omega).sin() / sinom, (t * omega).sin() / sinom]
    } else {
        [1.0 - t, t]
    }
}
/// Eigen `JacobiRotation<float>`: (c, s).
#[derive(Clone, Copy)]
struct JacobiRot {
    c: f32,
    s: f32,
}

impl JacobiRot {
    fn transpose(self) -> JacobiRot {
        JacobiRot { c: self.c, s: -self.s }
    }
    /// `operator*` (real scalars).
    fn mul(self, o: JacobiRot) -> JacobiRot {
        JacobiRot { c: self.c * o.c - self.s * o.s, s: self.c * o.s + self.s * o.c }
    }
    /// `makeJacobi(x, y, z)`.
    fn make_jacobi(x: f32, y: f32, z: f32) -> JacobiRot {
        let deno = 2.0f32 * y.abs();
        if deno < f32::MIN_POSITIVE {
            return JacobiRot { c: 1.0, s: 0.0 };
        }
        let tau = (x - z) / deno;
        let w = (tau * tau + 1.0f32).sqrt();
        let t = if tau > 0.0 { 1.0f32 / (tau + w) } else { 1.0f32 / (tau - w) };
        let sign_t = if t > 0.0 { 1.0f32 } else { -1.0f32 };
        let n = 1.0f32 / (t * t + 1.0f32).sqrt();
        let s = -sign_t * (y / y.abs()) * t.abs() * n;
        JacobiRot { c: n, s }
    }
}

/// Eigen `apply_rotation_in_the_plane` (scalar path): x' = c x + s y, y' = -s x + c y.
#[inline]
fn rot_apply(x: &mut f32, y: &mut f32, j: JacobiRot) {
    let (xi, yi) = (*x, *y);
    *x = j.c * xi + j.s * yi;
    *y = -j.s * xi + j.c * yi;
}

/// 3x3 work matrix in Eigen form: `a[r][c]`.
type E3 = [[f32; 3]; 3];

/// `MatrixBase::applyOnTheLeft(p, q, j)`: rotate rows p and q. A rotation with c == 1 and s == 0
/// does nothing (Eigen returns early).
fn apply_on_the_left(a: &mut E3, p: usize, q: usize, j: JacobiRot) {
    if j.c == 1.0 && j.s == 0.0 {
        return;
    }
    for c in 0..3 {
        let (mut x, mut y) = (a[p][c], a[q][c]);
        rot_apply(&mut x, &mut y, j);
        a[p][c] = x;
        a[q][c] = y;
    }
}

/// `MatrixBase::applyOnTheRight(p, q, j)`: rotate columns p and q with `j.transpose()`.
fn apply_on_the_right(a: &mut E3, p: usize, q: usize, j: JacobiRot) {
    let j = j.transpose();
    if j.c == 1.0 && j.s == 0.0 {
        return;
    }
    for r in 0..3 {
        let (mut x, mut y) = (a[r][p], a[r][q]);
        rot_apply(&mut x, &mut y, j);
        a[r][p] = x;
        a[r][q] = y;
    }
}

/// Eigen `internal::real_2x2_jacobi_svd`: returns (j_left, j_right).
fn real_2x2_jacobi_svd(a: &E3, p: usize, q: usize) -> (JacobiRot, JacobiRot) {
    let mut m = [[a[p][p], a[p][q]], [a[q][p], a[q][q]]];
    let t = m[0][0] + m[1][1];
    let d = m[1][0] - m[0][1];
    let rot1 = if d.abs() < f32::MIN_POSITIVE {
        JacobiRot { c: 1.0, s: 0.0 }
    } else {
        let u = t / d;
        let tmp = (1.0f32 + u * u).sqrt();
        JacobiRot { c: u / tmp, s: 1.0f32 / tmp }
    };
    if !(rot1.c == 1.0 && rot1.s == 0.0) {
        for c in 0..2 {
            let (mut x, mut y) = (m[0][c], m[1][c]);
            rot_apply(&mut x, &mut y, rot1);
            m[0][c] = x;
            m[1][c] = y;
        }
    }
    let j_right = JacobiRot::make_jacobi(m[0][0], m[0][1], m[1][1]);
    let j_left = rot1.mul(j_right.transpose());
    (j_left, j_right)
}

/// Blender `BLI_svd_m3` = `EIG_svd_square_matrix(3, ...)`: Eigen
/// `JacobiSVD<MatrixXf, NoQRPreconditioner>` with thin U and V, float32, step by step (Eigen
/// commit 8a1083e9 of Blender 5.2). Input and outputs are Blender `float[3][3]` (`m[col][row]`).
fn svd_m3(m3: &M3) -> (M3, [f32; 3], M3) {
    let precision = 2.0f32 * f32::EPSILON;
    let consider_as_zero = f32::MIN_POSITIVE;
    // Eigen A(r, c) = m3[c][r].
    let mut scale = 0.0f32;
    let mut nan = false;
    for c in 0..3 {
        for r in 0..3 {
            let v = m3[c][r].abs();
            if v.is_nan() {
                nan = true;
            }
            if v > scale {
                scale = v;
            }
        }
    }
    if nan || !scale.is_finite() {
        // InvalidInput: singular values zero, U and V are not set (Eigen keeps them uninitialized;
        // Blender then reads them). Use identity here.
        return (unit_m3(), [0.0; 3], unit_m3());
    }
    if scale == 0.0 {
        scale = 1.0;
    }
    let mut w: E3 = [[0.0; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            w[r][c] = m3[c][r] / scale;
        }
    }
    let mut u: E3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let mut v: E3 = u;
    // numext::maxi(a, b) = (a < b) ? b : a.
    let fmax = |a: f32, b: f32| if a < b { b } else { a };
    let mut max_diag = fmax(fmax(w[0][0].abs(), w[1][1].abs()), w[2][2].abs());
    let mut finished = false;
    while !finished {
        finished = true;
        for p in 1..3 {
            for q in 0..p {
                let threshold = fmax(consider_as_zero, precision * max_diag);
                if w[p][q].abs() > threshold || w[q][p].abs() > threshold {
                    finished = false;
                    let (j_left, j_right) = real_2x2_jacobi_svd(&w, p, q);
                    apply_on_the_left(&mut w, p, q, j_left);
                    apply_on_the_right(&mut u, p, q, j_left.transpose());
                    apply_on_the_right(&mut w, p, q, j_right);
                    apply_on_the_right(&mut v, p, q, j_right);
                    max_diag = fmax(max_diag, fmax(w[p][p].abs(), w[q][q].abs()));
                }
            }
        }
    }
    let mut sv = [0f32; 3];
    for i in 0..3 {
        let a = w[i][i];
        sv[i] = a.abs();
        if a < 0.0 {
            for r in 0..3 {
                u[r][i] = -u[r][i];
            }
        }
    }
    for x in sv.iter_mut() {
        *x *= scale;
    }
    for i in 0..3 {
        // maxCoeff(&pos) on the tail: the first maximum.
        let mut pos = i;
        for k in i + 1..3 {
            if sv[k] > sv[pos] {
                pos = k;
            }
        }
        if sv[pos] == 0.0 {
            break;
        }
        if pos != i {
            sv.swap(i, pos);
            for r in 0..3 {
                let t = u[r][pos];
                u[r][pos] = u[r][i];
                u[r][i] = t;
                let t = v[r][pos];
                v[r][pos] = v[r][i];
                v[r][i] = t;
            }
        }
    }
    let mut ru = [[0f32; 3]; 3];
    let mut rv = [[0f32; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            ru[c][r] = u[r][c];
            rv[c][r] = v[r][c];
        }
    }
    (ru, sv, rv)
}

/// Blender `mat3_polar_decompose` (M = U P): `BLI_svd_m3` (M = W S V*), U = W V*, P = V S V*.
fn mat3_polar_decompose(m: &M3) -> (M3, M3) {
    let (w, sval, v) = svd_m3(m);
    let s = [[sval[0], 0.0, 0.0], [0.0, sval[1], 0.0], [0.0, 0.0, sval[2]]];
    let mut vt = [[0f32; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            vt[i][j] = v[j][i];
        }
    }
    let u = mul_m3_m3m3(&w, &vt);
    let p = mul_m3_m3m3(&mul_m3_m3m3(&v, &s), &vt);
    (u, p)
}

/// Blender `interp_m3_m3m3`.
fn interp_m3_m3m3(a: &M3, b: &M3, t: f32) -> M3 {
    let (mut ua, mut pa) = mat3_polar_decompose(a);
    let (mut ub, mut pb) = mat3_polar_decompose(b);
    let neg = |m: &mut M3| m.iter_mut().flatten().for_each(|x| *x *= -1.0);
    if determinant_m3_array(&ua) < 0.0 {
        neg(&mut ua);
        neg(&mut pa);
    }
    if determinant_m3_array(&ub) < 0.0 {
        neg(&mut ub);
        neg(&mut pb);
    }
    let q = interp_qt_qtqt(&mat3_to_quat(&ua), &mat3_to_quat(&ub), t);
    let u = quat_to_mat3(&q);
    let s = 1.0 - t;
    let mut p = [[0f32; 3]; 3];
    for i in 0..3 {
        for k in 0..3 {
            p[i][k] = s * pa[i][k] + t * pb[i][k];
        }
    }
    mul_m3_m3m3(&u, &p)
}

pub fn interp_qt_qtqt(a: &[f32; 4], b: &[f32; 4], t: f32) -> [f32; 4] {
    let mut cosom = dot_qt(a, b);
    let quat = if cosom < 0.0 {
        cosom = -cosom;
        [-a[0], -a[1], -a[2], -a[3]]
    } else {
        *a
    };
    let w = interp_dot_slerp(t, cosom);
    [w[0] * quat[0] + w[1] * b[0], w[0] * quat[1] + w[1] * b[1], w[0] * quat[2] + w[1] * b[2], w[0] * quat[3] + w[1] * b[3]]
}
fn axis_dominant_v3_single(v: [f32; 3]) -> usize {
    let x = v[0].abs();
    let y = v[1].abs();
    let z = v[2].abs();
    if x > y {
        if x > z { 0 } else { 2 }
    } else if y > z {
        1
    } else {
        2
    }
}
fn ortho_v3_v3(v: [f32; 3]) -> [f32; 3] {
    match axis_dominant_v3_single(v) {
        0 => [-v[1] - v[2], v[0], v[0]],
        1 => [v[1], -v[0] - v[2], v[1]],
        _ => [v[2], v[2], -v[0] - v[1]],
    }
}
pub fn rotation_between_vecs_to_quat(v1: [f32; 3], v2: [f32; 3]) -> [f32; 4] {
    let (axis, l) = normalize3(cross3(v1, v2));
    if l > f32::EPSILON {
        let angle = angle_normalized_v3v3(v1, v2);
        axis_angle_normalized_to_quat(axis, angle)
    } else if dot3(v1, v2) > 0.0 {
        [1.0, 0.0, 0.0, 0.0]
    } else {
        axis_angle_to_quat(ortho_v3_v3(v1), std::f32::consts::PI)
    }
}
pub fn vec_to_quat(vec: [f32; 3], axis: i32, upflag: i32) -> [f32; 4] {
    let eps = 1e-4f32;
    let mut q = [1.0f32, 0.0, 0.0, 0.0];
    let len = len3(vec);
    if len == 0.0 {
        return q;
    }
    let mut axis = axis;
    let tvec = if axis > 2 {
        axis -= 3;
        vec
    } else {
        [-vec[0], -vec[1], -vec[2]]
    };
    let mut nor = [0f32; 3];
    let mut co;
    if axis == 0 {
        nor = [0.0, -tvec[2], tvec[1]];
        if tvec[1].abs() + tvec[2].abs() < eps {
            nor[1] = 1.0;
        }
        co = tvec[0];
    } else if axis == 1 {
        nor = [tvec[2], 0.0, -tvec[0]];
        if tvec[0].abs() + tvec[2].abs() < eps {
            nor[2] = 1.0;
        }
        co = tvec[1];
    } else {
        nor[0] = -tvec[1];
        nor[1] = tvec[0];
        nor[2] = 0.0;
        if tvec[0].abs() + tvec[1].abs() < eps {
            nor[0] = 1.0;
        }
        co = tvec[2];
    }
    co /= len;
    let (nor, _) = normalize3(nor);
    q = axis_angle_normalized_to_quat(nor, safe_acosf(co));
    if axis != upflag {
        let mat = quat_to_mat3(&q);
        let fp = mat[2];
        let angle = if axis == 0 {
            if upflag == 1 { 0.5 * fp[2].atan2(fp[1]) } else { -0.5 * fp[1].atan2(fp[2]) }
        } else if axis == 1 {
            if upflag == 0 { -0.5 * fp[2].atan2(fp[0]) } else { 0.5 * fp[0].atan2(fp[2]) }
        } else if upflag == 0 {
            0.5 * (-fp[1]).atan2(-fp[0])
        } else {
            -0.5 * (-fp[0]).atan2(-fp[1])
        };
        let co = angle.cos();
        let si = angle.sin() / len;
        let q2 = [co, tvec[0] * si, tvec[1] * si, tvec[2] * si];
        q = mul_qt_qtqt(&q2, &q);
    }
    q
}

// ------------------------------------------------------------------------------------------------
// Copies of other values. A method that has `&mut self` cannot borrow its own Python object again
// (`v @ v`); each `sync` keeps a copy of the receiver, and `take_copy` uses it when the borrow
// fails (the only object that is borrowed in this single-threaded module is the receiver).
// ------------------------------------------------------------------------------------------------

#[derive(Default)]
struct Receiver {
    vector: Option<Vec<f32>>,
    matrix: Option<(Vec<f32>, usize, usize)>,
    quaternion: Option<[f32; 4]>,
    euler: Option<([f32; 3], usize)>,
}

thread_local! {
    static RECEIVER: std::cell::RefCell<Receiver> = std::cell::RefCell::new(Receiver::default());
}

pub trait Snap: pyo3::PyClass<Frozen = pyo3::pyclass::boolean_struct::False> + Sized {
    fn sync_(&mut self, py: Python<'_>) -> PyResult<()>;
    fn plain(&self) -> Self;
    fn from_receiver() -> Option<Self>;
}
impl Snap for Vector {
    fn sync_(&mut self, py: Python<'_>) -> PyResult<()> {
        self.sync(py)
    }
    fn plain(&self) -> Self {
        Vector::new_plain(self.v.clone())
    }
    fn from_receiver() -> Option<Self> {
        RECEIVER.with(|r| r.borrow().vector.clone()).map(Vector::new_plain)
    }
}
impl Snap for Matrix {
    fn sync_(&mut self, py: Python<'_>) -> PyResult<()> {
        self.sync(py)
    }
    fn plain(&self) -> Self {
        Matrix::new_plain(self.m.clone(), self.rows, self.cols)
    }
    fn from_receiver() -> Option<Self> {
        RECEIVER.with(|r| r.borrow().matrix.clone()).map(|(m, r, c)| Matrix::new_plain(m, r, c))
    }
}
impl Snap for Quaternion {
    fn sync_(&mut self, py: Python<'_>) -> PyResult<()> {
        self.sync(py)
    }
    fn plain(&self) -> Self {
        Quaternion::new_plain(self.q)
    }
    fn from_receiver() -> Option<Self> {
        RECEIVER.with(|r| r.borrow().quaternion).map(Quaternion::new_plain)
    }
}
impl Snap for Euler {
    fn sync_(&mut self, py: Python<'_>) -> PyResult<()> {
        self.sync(py)
    }
    fn plain(&self) -> Self {
        Euler::new_plain(self.e, self.order)
    }
    fn from_receiver() -> Option<Self> {
        RECEIVER.with(|r| r.borrow().euler).map(|(e, o)| Euler::new_plain(e, o))
    }
}

/// A plain copy of the current value of `o` (synced with its owner).
pub fn take_copy<T: Snap>(py: Python<'_>, o: &Bound<'_, T>) -> PyResult<T> {
    match o.try_borrow_mut() {
        Ok(mut b) => {
            b.sync_(py)?;
            Ok(b.plain())
        }
        Err(_) => T::from_receiver().ok_or_else(|| PyRuntimeError::new_err("internal: value is borrowed")),
    }
}

// ------------------------------------------------------------------------------------------------
// Parsing and owners
// ------------------------------------------------------------------------------------------------

/// Read a sequence of numbers (Vector, tuple, list, numpy array, any iterable) as f32 values.
pub fn parse_floats(obj: &Bound<'_, PyAny>) -> PyResult<Vec<f32>> {
    if let Ok(v) = obj.cast::<Vector>() {
        let v = take_copy(obj.py(), &v)?;
        return Ok(v.v.clone());
    }
    if let Ok(q) = obj.cast::<Quaternion>() {
        let q = take_copy(obj.py(), &q)?;
        return Ok(q.q.to_vec());
    }
    if let Ok(e) = obj.cast::<Euler>() {
        let e = take_copy(obj.py(), &e)?;
        return Ok(e.e.to_vec());
    }
    if let Ok(c) = obj.cast::<Color>() {
        return Ok(c.borrow().c.to_vec());
    }
    let mut out = Vec::new();
    for item in obj.try_iter().map_err(|_| PyTypeError::new_err(format!("expected a sequence of numbers, not {}", type_name(obj))))? {
        let item = item?;
        let x: f64 = item.extract().map_err(|_| PyTypeError::new_err(format!("sequence item is not a number: {}", type_name(&item))))?;
        out.push(x as f32);
    }
    Ok(out)
}
fn type_name(o: &Bound<'_, PyAny>) -> String {
    o.get_type().name().map(|n| n.to_string()).unwrap_or_else(|_| "?".into())
}
pub fn parse_n(obj: &Bound<'_, PyAny>, n: usize, what: &str) -> PyResult<Vec<f32>> {
    let v = parse_floats(obj)?;
    if v.len() != n {
        return Err(PyValueError::new_err(format!("{what}: sequence size is {}, expected {n}", v.len())));
    }
    Ok(v)
}
pub fn parse3(obj: &Bound<'_, PyAny>, what: &str) -> PyResult<[f32; 3]> {
    let v = parse_n(obj, 3, what)?;
    Ok([v[0], v[1], v[2]])
}

#[derive(Debug)]
pub struct Owner {
    pub obj: Py<PyAny>,
    pub key: String,
}

impl Owner {
    pub fn new(obj: Py<PyAny>, key: &str) -> Owner {
        Owner { obj, key: key.to_string() }
    }
    fn get(&self, py: Python<'_>) -> PyResult<Vec<f32>> {
        let r = self.obj.bind(py).call_method1("_hcs_get", (self.key.as_str(),))?;
        let v: Vec<f64> = r.extract()?;
        Ok(v.into_iter().map(|x| x as f32).collect())
    }
    fn set(&self, py: Python<'_>, v: &[f32]) -> PyResult<()> {
        let vals: Vec<f64> = v.iter().map(|&x| x as f64).collect();
        self.obj.bind(py).call_method1("_hcs_set", (self.key.as_str(), vals))?;
        Ok(())
    }
}

fn fmt4(x: f32) -> String {
    format!("{:.4}", x as f64)
}
fn py_repr_float(py: Python<'_>, x: f32) -> String {
    pyo3::types::PyFloat::new(py, x as f64).repr().map(|r| r.to_string()).unwrap_or_else(|_| format!("{}", x))
}

/// EXPP_VectorsAreEqual with 1 ulp of tolerance (mathutils `==`).
fn floats_equal_ulp(a: f32, b: f32) -> bool {
    let ai = a.to_bits() as i32;
    let bi = b.to_bits() as i32;
    let ai = if ai < 0 { i32::MIN.wrapping_sub(ai) } else { ai };
    let bi = if bi < 0 { i32::MIN.wrapping_sub(bi) } else { bi };
    (ai as i64 - bi as i64).abs() <= 1
}
fn vectors_equal(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| floats_equal_ulp(*x, *y))
}

// ------------------------------------------------------------------------------------------------
// Buffer protocol of the mathutils types: a float32 buffer, format "f", like Blender
// (`numpy.asarray(vector)` is a float32 array). Matrix: shape (rows, cols) in column order (strides
// 4 and 4 * rows, Fortran-contiguous), as the column-major storage of Blender. Differences (Blender 5.2
// probe): hcsmith gives a read-only copy made at the export and refuses a writable request
// (BufferError). Blender gives a view of the live values, writable on request when the object is not
// frozen, and allows one export at a time.
// ------------------------------------------------------------------------------------------------

struct BufferData {
    data: Vec<f32>,
    shape: Vec<ffi::Py_ssize_t>,
    strides: Vec<ffi::Py_ssize_t>,
}

static FORMAT_F32: &[u8] = b"f\0";
const F32_BYTES: usize = std::mem::size_of::<f32>();

/// The object for a buffer export: a BufferError (not a panic) when it is borrowed.
fn buffer_borrow<'py, T: pyo3::PyClass<Frozen = pyo3::pyclass::boolean_struct::False>>(slf: &Bound<'py, T>) -> PyResult<PyRefMut<'py, T>> {
    slf.try_borrow_mut().map_err(|_| PyBufferError::new_err("the object is in use"))
}

/// Fill `view` with a read-only float32 copy of `data` (`shape`; C order, or column order if
/// `col_major`). `obj` gets a new reference.
unsafe fn export_f32(
    view: *mut ffi::Py_buffer,
    flags: c_int,
    obj: *mut ffi::PyObject,
    data: Vec<f32>,
    shape: &[usize],
    col_major: bool,
) -> PyResult<()> {
    unsafe {
        if view.is_null() {
            return Err(PyBufferError::new_err("View is null"));
        }
        if (flags & ffi::PyBUF_WRITABLE) == ffi::PyBUF_WRITABLE {
            return Err(PyBufferError::new_err("Object is not writable."));
        }
        // A column-order matrix is not C-contiguous: refuse a request that needs C order.
        let not_c = col_major && shape.iter().filter(|&&n| n > 1).count() > 1;
        let needs_c = (flags & ffi::PyBUF_C_CONTIGUOUS) == ffi::PyBUF_C_CONTIGUOUS
            || ((flags & ffi::PyBUF_ND) == ffi::PyBUF_ND && (flags & ffi::PyBUF_STRIDES) != ffi::PyBUF_STRIDES);
        if not_c && needs_c {
            return Err(PyBufferError::new_err("the matrix buffer is in column order (not C-contiguous)"));
        }
        let mut strides = vec![0 as ffi::Py_ssize_t; shape.len()];
        let mut stride = F32_BYTES as ffi::Py_ssize_t;
        let order: Vec<usize> = if col_major { (0..shape.len()).collect() } else { (0..shape.len()).rev().collect() };
        for i in order {
            strides[i] = stride;
            stride *= shape[i] as ffi::Py_ssize_t;
        }
        let mut b = Box::new(BufferData { data, shape: shape.iter().map(|&n| n as ffi::Py_ssize_t).collect(), strides });
        ffi::Py_INCREF(obj);
        (*view).obj = obj;
        (*view).buf = b.data.as_mut_ptr() as *mut c_void;
        (*view).len = (b.data.len() * F32_BYTES) as ffi::Py_ssize_t;
        (*view).readonly = 1;
        (*view).itemsize = F32_BYTES as ffi::Py_ssize_t;
        (*view).format =
            if (flags & ffi::PyBUF_FORMAT) == ffi::PyBUF_FORMAT { FORMAT_F32.as_ptr() as *mut c_char } else { ptr::null_mut() };
        // No PyBUF_ND: one dimension and no shape, as PyBuffer_FillInfo.
        let nd = (flags & ffi::PyBUF_ND) == ffi::PyBUF_ND;
        (*view).ndim = if nd { shape.len() as c_int } else { 1 };
        (*view).shape = if nd { b.shape.as_mut_ptr() } else { ptr::null_mut() };
        (*view).strides =
            if (flags & ffi::PyBUF_STRIDES) == ffi::PyBUF_STRIDES { b.strides.as_mut_ptr() } else { ptr::null_mut() };
        (*view).suboffsets = ptr::null_mut();
        (*view).internal = Box::into_raw(b) as *mut c_void;
        Ok(())
    }
}

/// Free the copy of `export_f32`.
unsafe fn release_f32(view: *mut ffi::Py_buffer) {
    unsafe {
        if !(*view).internal.is_null() {
            drop(Box::from_raw((*view).internal as *mut BufferData));
            (*view).internal = ptr::null_mut();
        }
    }
}

// ------------------------------------------------------------------------------------------------
// Vector
// ------------------------------------------------------------------------------------------------

/// mathutils.Vector: 2D, 3D or 4D (or more) float32 vector.
#[pyclass(name = "Vector", module = "hcsmith.math", unsendable, sequence, freelist = 64)]
pub struct Vector {
    pub v: Vec<f32>,
    pub owner: Option<Owner>,
    pub frozen: bool,
}

impl Vector {
    pub fn new_plain(v: Vec<f32>) -> Vector {
        Vector { v, owner: None, frozen: false }
    }
    pub fn wrapped(v: Vec<f32>, owner: Owner) -> Vector {
        Vector { v, owner: Some(owner), frozen: false }
    }
    pub fn sync(&mut self, py: Python<'_>) -> PyResult<()> {
        if let Some(o) = &self.owner {
            let v = o.get(py)?;
            if v.len() == self.v.len() {
                self.v = v;
            }
        }
        RECEIVER.with(|r| r.borrow_mut().vector = Some(self.v.clone()));
        Ok(())
    }
    fn write(&mut self, py: Python<'_>) -> PyResult<()> {
        if self.frozen {
            return Err(PyTypeError::new_err("Vector is frozen, cannot set values"));
        }
        if let Some(o) = &self.owner {
            o.set(py, &self.v)?;
        }
        Ok(())
    }
    pub fn v3(&self) -> [f32; 3] {
        [self.v[0], *self.v.get(1).unwrap_or(&0.0), *self.v.get(2).unwrap_or(&0.0)]
    }
    fn check_index(&self, i: isize) -> PyResult<usize> {
        let n = self.v.len() as isize;
        let j = if i < 0 { i + n } else { i };
        if j < 0 || j >= n {
            return Err(PyIndexError::new_err("vector[index]: out of range"));
        }
        Ok(j as usize)
    }
}

pub fn vec_obj(py: Python<'_>, v: Vec<f32>) -> PyResult<Py<Vector>> {
    Py::new(py, Vector::new_plain(v))
}

fn swizzle_index(c: char) -> Option<usize> {
    match c {
        'x' => Some(0),
        'y' => Some(1),
        'z' => Some(2),
        'w' => Some(3),
        _ => None,
    }
}

#[pymethods]
impl Vector {
    /// Buffer protocol: a read-only float32 copy (format "f"); see the buffer notes above.
    unsafe fn __getbuffer__(slf: Bound<'_, Self>, view: *mut ffi::Py_buffer, flags: c_int) -> PyResult<()> {
        let data = {
            let mut me = buffer_borrow(&slf)?;
            me.sync(slf.py())?;
            me.v.clone()
        };
        let n = data.len();
        unsafe { export_f32(view, flags, slf.as_ptr(), data, &[n], false) }
    }

    unsafe fn __releasebuffer__(_slf: Bound<'_, Self>, view: *mut ffi::Py_buffer) {
        unsafe { release_f32(view) }
    }

    #[new]
    #[pyo3(signature = (seq=None))]
    fn py_new(seq: Option<&Bound<'_, PyAny>>) -> PyResult<Vector> {
        match seq {
            None => Ok(Vector::new_plain(vec![0.0; 3])),
            Some(s) => {
                let v = parse_floats(s)?;
                if v.len() < 2 {
                    return Err(PyValueError::new_err("Vector(): invalid size, must be 2 or more"));
                }
                Ok(Vector::new_plain(v))
            }
        }
    }

    /// Create a vector of `size` items, all set to `fill`.
    #[staticmethod]
    #[pyo3(name = "Fill", signature = (size, fill=0.0))]
    fn fill(size: usize, fill: f64) -> PyResult<Vector> {
        if size < 2 {
            return Err(PyValueError::new_err("Vector.Fill(): invalid size"));
        }
        Ok(Vector::new_plain(vec![fill as f32; size]))
    }
    /// Create a vector from a range (like Python `range`).
    #[staticmethod]
    #[pyo3(name = "Range", signature = (start, stop=None, step=1))]
    fn range(start: i64, stop: Option<i64>, step: i64) -> PyResult<Vector> {
        let (a, b) = match stop {
            Some(s) => (start, s),
            None => (0, start),
        };
        if step == 0 {
            return Err(PyValueError::new_err("Vector.Range(): step must not be 0"));
        }
        let mut v = Vec::new();
        let mut x = a;
        while (step > 0 && x < b) || (step < 0 && x > b) {
            v.push(x as f32);
            x += step;
        }
        if v.len() < 2 {
            return Err(PyValueError::new_err("Vector.Range(): invalid size"));
        }
        Ok(Vector::new_plain(v))
    }
    /// Create a vector of `size` items evenly spaced from `start` to `end`.
    #[staticmethod]
    #[pyo3(name = "Linspace")]
    fn linspace(start: f64, end: f64, size: usize) -> PyResult<Vector> {
        if size < 2 {
            return Err(PyValueError::new_err("Vector.Linspace(): invalid size"));
        }
        let step = (end - start) / (size - 1) as f64;
        Ok(Vector::new_plain((0..size).map(|i| (start + step * i as f64) as f32).collect()))
    }
    /// Create a vector by repeating `vector` until it has `size` items.
    #[staticmethod]
    #[pyo3(name = "Repeat")]
    fn repeat(vector: &Bound<'_, PyAny>, size: usize) -> PyResult<Vector> {
        let v = parse_floats(vector)?;
        if size < 2 || v.is_empty() {
            return Err(PyValueError::new_err("Vector.Repeat(): invalid size"));
        }
        Ok(Vector::new_plain((0..size).map(|i| v[i % v.len()]).collect()))
    }

    fn __len__(&self) -> usize {
        self.v.len()
    }
    fn __getitem__(&mut self, py: Python<'_>, idx: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        self.sync(py)?;
        if let Ok(i) = idx.extract::<isize>() {
            let j = self.check_index(i)?;
            return Ok((self.v[j] as f64).into_pyobject(py)?.into_any().unbind());
        }
        if let Ok(s) = idx.cast::<PySlice>() {
            let ind = s.indices(self.v.len() as isize)?;
            let mut out = Vec::new();
            let mut k = ind.start;
            for _ in 0..ind.slicelength {
                out.push(self.v[k as usize] as f64);
                k += ind.step;
            }
            return Ok(PyTuple::new(py, out)?.into_any().unbind());
        }
        Err(PyTypeError::new_err("vector indices must be integers or slices"))
    }
    fn __setitem__(&mut self, py: Python<'_>, idx: &Bound<'_, PyAny>, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.sync(py)?;
        if let Ok(i) = idx.extract::<isize>() {
            let j = self.check_index(i)?;
            let x: f64 = value.extract()?;
            self.v[j] = x as f32;
            return self.write(py);
        }
        if let Ok(s) = idx.cast::<PySlice>() {
            let ind = s.indices(self.v.len() as isize)?;
            let vals = parse_floats(value)?;
            if vals.len() != ind.slicelength {
                return Err(PyValueError::new_err("vector[a:b] = value: size mismatch"));
            }
            let mut k = ind.start;
            for x in vals {
                self.v[k as usize] = x;
                k += ind.step;
            }
            return self.write(py);
        }
        Err(PyTypeError::new_err("vector indices must be integers or slices"))
    }
    fn __iter__(&mut self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.sync(py)?;
        let t = PyTuple::new(py, self.v.iter().map(|&x| x as f64))?;
        Ok(t.try_iter()?.into_any().unbind())
    }
    fn __repr__(&mut self, py: Python<'_>) -> PyResult<String> {
        self.sync(py)?;
        let parts: Vec<String> = self.v.iter().map(|&x| py_repr_float(py, x)).collect();
        Ok(format!("Vector(({}))", parts.join(", ")))
    }
    fn __str__(&mut self, py: Python<'_>) -> PyResult<String> {
        self.sync(py)?;
        let parts: Vec<String> = self.v.iter().map(|&x| fmt4(x)).collect();
        Ok(format!("<Vector ({})>", parts.join(", ")))
    }
    fn __getattr__(&mut self, py: Python<'_>, name: &str) -> PyResult<Py<PyAny>> {
        // Swizzle: 2 to 4 letters of x, y, z, w.
        let n = name.len();
        if (2..=4).contains(&n) && name.chars().all(|c| swizzle_index(c).is_some()) {
            self.sync(py)?;
            let mut out = Vec::new();
            for c in name.chars() {
                let i = swizzle_index(c).unwrap();
                if i >= self.v.len() {
                    return Err(PyAttributeError::new_err(format!("Vector swizzle '{name}': axis out of range")));
                }
                out.push(self.v[i]);
            }
            return Ok(vec_obj(py, out)?.into_any());
        }
        Err(PyAttributeError::new_err(format!("'Vector' object has no attribute '{name}'")))
    }
    fn __setattr__(&mut self, py: Python<'_>, name: &str, value: &Bound<'_, PyAny>) -> PyResult<()> {
        if name == "length" || name == "magnitude" {
            let x: f64 = value.extract().map_err(|_| PyTypeError::new_err("length must be set to a number"))?;
            return self.set_length(py, x);
        }
        if let Some(i) = (name.len() == 1).then(|| swizzle_index(name.chars().next().unwrap())).flatten() {
            self.sync(py)?;
            if i >= self.v.len() {
                return Err(PyAttributeError::new_err(format!("Vector has no axis '{name}'")));
            }
            let x: f64 = value.extract()?;
            self.v[i] = x as f32;
            return self.write(py);
        }
        let n = name.len();
        if (2..=4).contains(&n) && name.chars().all(|c| swizzle_index(c).is_some()) {
            self.sync(py)?;
            let vals = parse_n(value, n, "Vector swizzle assign")?;
            for (c, x) in name.chars().zip(vals) {
                let i = swizzle_index(c).unwrap();
                if i >= self.v.len() {
                    return Err(PyAttributeError::new_err(format!("Vector swizzle '{name}': axis out of range")));
                }
                self.v[i] = x;
            }
            return self.write(py);
        }
        Err(PyAttributeError::new_err(format!("'Vector' object attribute '{name}' is read-only or does not exist")))
    }
    #[getter]
    fn x(&mut self, py: Python<'_>) -> PyResult<f64> {
        self.sync(py)?;
        Ok(self.v[0] as f64)
    }
    #[getter]
    fn y(&mut self, py: Python<'_>) -> PyResult<f64> {
        self.sync(py)?;
        Ok(self.v[1] as f64)
    }
    #[getter]
    fn z(&mut self, py: Python<'_>) -> PyResult<f64> {
        self.sync(py)?;
        self.v.get(2).map(|&x| x as f64).ok_or_else(|| PyAttributeError::new_err("Vector.z: vector has no z axis"))
    }
    #[getter]
    fn w(&mut self, py: Python<'_>) -> PyResult<f64> {
        self.sync(py)?;
        self.v.get(3).map(|&x| x as f64).ok_or_else(|| PyAttributeError::new_err("Vector.w: vector has no w axis"))
    }
    /// Vector length (double precision, like mathutils).
    #[getter]
    fn length(&mut self, py: Python<'_>) -> PyResult<f64> {
        self.sync(py)?;
        Ok(dot_vn(&self.v, &self.v).sqrt())
    }
    #[setter(length)]
    fn set_length(&mut self, py: Python<'_>, value: f64) -> PyResult<()> {
        self.sync(py)?;
        if value < 0.0 {
            return Err(PyValueError::new_err("cannot set a vectors length to a negative value"));
        }
        if value == 0.0 {
            self.v.iter_mut().for_each(|x| *x = 0.0);
            return self.write(py);
        }
        let dot = dot_vn(&self.v, &self.v);
        if dot == 0.0 {
            return Ok(());
        }
        let dot = dot.sqrt();
        if dot == value {
            return Ok(());
        }
        // mul_vn_fl(vec, 1.0 / (dot / param)): the factor is computed in double.
        let f = (1.0 / (dot / value)) as f32;
        self.v.iter_mut().for_each(|x| *x *= f);
        self.write(py)
    }
    #[getter]
    fn magnitude(&mut self, py: Python<'_>) -> PyResult<f64> {
        self.length(py)
    }
    #[getter]
    fn length_squared(&mut self, py: Python<'_>) -> PyResult<f64> {
        self.sync(py)?;
        Ok(dot_vn(&self.v, &self.v))
    }
    #[getter]
    fn is_frozen(&self) -> bool {
        self.frozen
    }
    #[getter]
    fn is_wrapped(&self) -> bool {
        self.owner.is_some()
    }
    #[getter]
    fn owner(&self, py: Python<'_>) -> Option<Py<PyAny>> {
        self.owner.as_ref().map(|o| o.obj.clone_ref(py))
    }
    /// Make the vector immutable (then it is hashable).
    fn freeze(slf: Bound<'_, Self>) -> PyResult<Bound<'_, Self>> {
        {
            let mut s = slf.borrow_mut();
            if s.owner.is_some() {
                return Err(PyTypeError::new_err("Vector.freeze(): cannot freeze wrapped data"));
            }
            s.frozen = true;
        }
        Ok(slf)
    }
    fn __hash__(&self) -> PyResult<isize> {
        if !self.frozen {
            return Err(PyTypeError::new_err("Vector is not frozen (unhashable type)"));
        }
        let mut h: u64 = 1469598103934665603;
        for x in &self.v {
            h ^= x.to_bits() as u64;
            h = h.wrapping_mul(1099511628211);
        }
        Ok(h as isize)
    }
    fn copy(&mut self, py: Python<'_>) -> PyResult<Vector> {
        self.sync(py)?;
        Ok(Vector::new_plain(self.v.clone()))
    }
    fn __copy__(&mut self, py: Python<'_>) -> PyResult<Vector> {
        self.copy(py)
    }
    fn __deepcopy__(&mut self, py: Python<'_>, _memo: &Bound<'_, PyAny>) -> PyResult<Vector> {
        self.copy(py)
    }
    fn zero(&mut self, py: Python<'_>) -> PyResult<()> {
        self.v.iter_mut().for_each(|x| *x = 0.0);
        self.write(py)
    }
    fn negate(&mut self, py: Python<'_>) -> PyResult<()> {
        self.sync(py)?;
        self.v.iter_mut().for_each(|x| *x = -*x);
        self.write(py)
    }
    /// Normalize in place (a 4D vector: only x, y, z).
    fn normalize(&mut self, py: Python<'_>) -> PyResult<()> {
        self.sync(py)?;
        let n = if self.v.len() == 4 { 3 } else { self.v.len() };
        normalize_vn(&mut self.v[..n]);
        self.write(py)
    }
    fn normalized(&mut self, py: Python<'_>) -> PyResult<Vector> {
        self.sync(py)?;
        let mut v = self.v.clone();
        let n = if v.len() == 4 { 3 } else { v.len() };
        normalize_vn(&mut v[..n]);
        Ok(Vector::new_plain(v))
    }
    fn resize(&mut self, py: Python<'_>, size: usize) -> PyResult<()> {
        if self.owner.is_some() {
            return Err(PyTypeError::new_err("Vector.resize(): cannot resize wrapped data"));
        }
        self.sync(py)?;
        self.v.resize(size, 0.0);
        Ok(())
    }
    fn resized(&mut self, py: Python<'_>, size: usize) -> PyResult<Vector> {
        self.sync(py)?;
        let mut v = self.v.clone();
        v.resize(size, 0.0);
        Ok(Vector::new_plain(v))
    }
    fn resize_2d(&mut self, py: Python<'_>) -> PyResult<()> {
        self.resize(py, 2)
    }
    fn resize_3d(&mut self, py: Python<'_>) -> PyResult<()> {
        self.resize(py, 3)
    }
    fn resize_4d(&mut self, py: Python<'_>) -> PyResult<()> {
        if self.owner.is_some() {
            return Err(PyTypeError::new_err("Vector.resize_4d(): cannot resize wrapped data"));
        }
        self.sync(py)?;
        let n = self.v.len();
        self.v.resize(4, 0.0);
        if n < 4 {
            self.v[3] = 1.0;
        }
        Ok(())
    }
    fn to_2d(&mut self, py: Python<'_>) -> PyResult<Vector> {
        self.resized(py, 2)
    }
    fn to_3d(&mut self, py: Python<'_>) -> PyResult<Vector> {
        self.resized(py, 3)
    }
    fn to_4d(&mut self, py: Python<'_>) -> PyResult<Vector> {
        self.sync(py)?;
        let mut v = self.v.clone();
        let n = v.len();
        v.resize(4, 0.0);
        if n < 4 {
            v[3] = 1.0;
        }
        Ok(Vector::new_plain(v))
    }
    /// Tuple of the values, rounded to `precision` digits when given (Python `round`).
    #[pyo3(signature = (precision=-1))]
    fn to_tuple(&mut self, py: Python<'_>, precision: i32) -> PyResult<Py<PyTuple>> {
        self.sync(py)?;
        let builtins = py.import("builtins")?;
        let mut items: Vec<Py<PyAny>> = Vec::new();
        for &x in &self.v {
            if precision < 0 {
                items.push((x as f64).into_pyobject(py)?.into_any().unbind());
            } else {
                items.push(builtins.call_method1("round", (x as f64, precision))?.unbind());
            }
        }
        Ok(PyTuple::new(py, items)?.unbind())
    }
    /// Quaternion that points `track` along this vector with `up` as the up axis.
    #[pyo3(signature = (track="Y", up="Z"))]
    fn to_track_quat(&mut self, py: Python<'_>, track: &str, up: &str) -> PyResult<Quaternion> {
        self.sync(py)?;
        if self.v.len() != 3 {
            return Err(PyTypeError::new_err("Vector.to_track_quat(): only for 3D vectors"));
        }
        let track_i = match track {
            "X" => 0,
            "Y" => 1,
            "Z" => 2,
            "-X" => 3,
            "-Y" => 4,
            "-Z" => 5,
            _ => return Err(PyValueError::new_err("only X, -X, Y, -Y, Z or -Z for track axis")),
        };
        let up_i = match up {
            "X" => 0,
            "Y" => 1,
            "Z" => 2,
            _ => return Err(PyValueError::new_err("only X, Y or Z for up axis")),
        };
        if track_i == up_i {
            return Err(PyValueError::new_err("Can't have the same axis for track and up"));
        }
        // mathutils negates the vector first (a convention of vec_to_quat).
        let vec = [-self.v[0], -self.v[1], -self.v[2]];
        Ok(Quaternion::new_plain(vec_to_quat(vec, track_i, up_i)))
    }
    /// A vector at a right angle to this one.
    fn orthogonal(&mut self, py: Python<'_>) -> PyResult<Vector> {
        self.sync(py)?;
        if self.v.len() == 3 {
            Ok(Vector::new_plain(ortho_v3_v3(self.v3()).to_vec()))
        } else if self.v.len() == 2 {
            Ok(Vector::new_plain(vec![-self.v[1], self.v[0]]))
        } else {
            Err(PyValueError::new_err("Vector must be 3D or 2D"))
        }
    }
    /// Reflect this vector on a mirror with the normal `mirror`.
    fn reflect(&mut self, py: Python<'_>, mirror: &Bound<'_, PyAny>) -> PyResult<Vector> {
        self.sync(py)?;
        let m = parse_floats(mirror)?;
        let mut mirror3 = [m[0], m[1], *m.get(2).unwrap_or(&0.0)];
        let vec = [self.v[0], self.v[1], *self.v.get(2).unwrap_or(&0.0)];
        mirror3 = normalize3(mirror3).0;
        let dot2 = 2.0 * dot3(vec, mirror3);
        let r = [vec[0] + mirror3[0] * -dot2, vec[1] + mirror3[1] * -dot2, vec[2] + mirror3[2] * -dot2];
        Ok(Vector::new_plain(r[..self.v.len().min(3)].to_vec()))
    }
    fn cross(&mut self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        self.sync(py)?;
        let o = parse_n(other, self.v.len(), "Vector.cross(other)")?;
        match self.v.len() {
            3 => Ok(vec_obj(py, cross3(self.v3(), [o[0], o[1], o[2]]).to_vec())?.into_any()),
            2 => Ok(((self.v[0] * o[1] - self.v[1] * o[0]) as f64).into_pyobject(py)?.into_any().unbind()),
            _ => Err(PyValueError::new_err("Vector must be 2D or 3D")),
        }
    }
    fn dot(&mut self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<f64> {
        self.sync(py)?;
        let o = parse_n(other, self.v.len(), "Vector.dot(other)")?;
        Ok(dot_vn(&self.v, &o))
    }
    /// Angle in radians to `other`; `fallback` is returned when a vector has zero length.
    #[pyo3(signature = (other, fallback=None))]
    fn angle(&mut self, py: Python<'_>, other: &Bound<'_, PyAny>, fallback: Option<Py<PyAny>>) -> PyResult<Py<PyAny>> {
        self.sync(py)?;
        let n = self.v.len().min(3);
        let o = parse_n(other, self.v.len(), "Vector.angle(other)")?;
        let mut dot = 0f64;
        let mut ds = 0f64;
        let mut dother = 0f64;
        for x in 0..n {
            ds += self.v[x] as f64 * self.v[x] as f64;
            dother += o[x] as f64 * o[x] as f64;
            dot += self.v[x] as f64 * o[x] as f64;
        }
        if ds == 0.0 || dother == 0.0 {
            return match fallback {
                Some(f) => Ok(f),
                None => Err(PyValueError::new_err("Vector.angle(other): zero length vectors have no valid angle")),
            };
        }
        let a = dot / (ds.sqrt() * dother.sqrt());
        let a = a.clamp(-1.0, 1.0).acos();
        Ok(a.into_pyobject(py)?.into_any().unbind())
    }
    /// Signed angle between two 2D vectors.
    #[pyo3(signature = (other, fallback=None))]
    fn angle_signed(&mut self, py: Python<'_>, other: &Bound<'_, PyAny>, fallback: Option<Py<PyAny>>) -> PyResult<Py<PyAny>> {
        self.sync(py)?;
        if self.v.len() != 2 {
            return Err(PyValueError::new_err("Vector must be 2D"));
        }
        let o = parse_n(other, 2, "Vector.angle_signed(other)")?;
        if (self.v[0] == 0.0 && self.v[1] == 0.0) || (o[0] == 0.0 && o[1] == 0.0) {
            return match fallback {
                Some(f) => Ok(f),
                None => Err(PyValueError::new_err("Vector.angle_signed(other): zero length vectors have no valid angle")),
            };
        }
        // angle_signed_v2v2: atan2f(cross, dot)
        let perp_dot = (self.v[1] * o[0]) - (self.v[0] * o[1]);
        let r = perp_dot.atan2((self.v[0] * o[0]) + (self.v[1] * o[1]));
        Ok((r as f64).into_pyobject(py)?.into_any().unbind())
    }
    /// Quaternion that turns this vector onto `other`.
    fn rotation_difference(&mut self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<Quaternion> {
        self.sync(py)?;
        if self.v.len() != 3 {
            return Err(PyValueError::new_err("Vector.rotation_difference(): only for 3D vectors"));
        }
        let o = parse3(other, "Vector.rotation_difference(other)")?;
        let a = normalize3(self.v3()).0;
        let b = normalize3(o).0;
        Ok(Quaternion::new_plain(rotation_between_vecs_to_quat(a, b)))
    }
    /// Projection of this vector onto `other`.
    fn project(&mut self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<Vector> {
        self.sync(py)?;
        let o = parse_n(other, self.v.len(), "Vector.project(other)")?;
        let dot = dot_vn(&self.v, &o);
        let dot2 = dot_vn(&o, &o);
        if dot != 0.0 && dot2 != 0.0 {
            let f = (dot / dot2) as f32;
            Ok(Vector::new_plain(o.iter().map(|&x| x * f).collect()))
        } else {
            Ok(Vector::new_plain(vec![0.0; self.v.len()]))
        }
    }
    /// Linear interpolation: self * (1 - factor) + other * factor.
    fn lerp(&mut self, py: Python<'_>, other: &Bound<'_, PyAny>, factor: f64) -> PyResult<Vector> {
        self.sync(py)?;
        let o = parse_n(other, self.v.len(), "Vector.lerp(other)")?;
        let t = factor as f32;
        let s = 1.0f32 - t;
        Ok(Vector::new_plain(self.v.iter().zip(&o).map(|(&a, &b)| s * a + t * b).collect()))
    }
    /// Spherical interpolation.
    #[pyo3(signature = (other, factor, fallback=None))]
    fn slerp(&mut self, py: Python<'_>, other: &Bound<'_, PyAny>, factor: f64, fallback: Option<Py<PyAny>>) -> PyResult<Py<PyAny>> {
        self.sync(py)?;
        let n = self.v.len();
        let o = parse_n(other, n, "Vector.slerp(other)")?;
        let mut a = self.v.clone();
        let mut b = o.clone();
        let la = normalize_vn(&mut a);
        let lb = normalize_vn(&mut b);
        let fail = |fb: Option<Py<PyAny>>, msg: &str| -> PyResult<Py<PyAny>> {
            match fb {
                Some(f) => Ok(f),
                None => Err(PyValueError::new_err(format!("Vector.slerp(): {msg}"))),
            }
        };
        // Blender: normalize_vn_vn returns the length; fallbacks below FLT_EPSILON.
        if (la as f32) < f32::EPSILON || (lb as f32) < f32::EPSILON {
            return fail(fallback, "zero length vectors unsupported");
        }
        let cosom = dot_vn(&a, &b) as f32;
        if cosom < -1.0 + f32::EPSILON {
            return fail(fallback, "opposite vectors unsupported");
        }
        let w = interp_dot_slerp(factor as f32, cosom);
        // The result uses the normalized inputs (a unit vector).
        let out: Vec<f32> = (0..n).map(|i| (w[0] * a[i]) + (w[1] * b[i])).collect();
        Ok(vec_obj(py, out)?.into_any())
    }
    /// Rotate in place by a Matrix, Quaternion or Euler.
    fn rotate(&mut self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<()> {
        self.sync(py)?;
        if self.v.len() < 3 {
            if let Ok(m) = other.cast::<Matrix>() {
                let m = take_copy(py, &m)?;
                if m.rows == 2 && m.cols == 2 {
                    let (x, y) = (self.v[0], self.v[1]);
                    self.v[0] = m.get(0, 0) * x + m.get(0, 1) * y;
                    self.v[1] = m.get(1, 0) * x + m.get(1, 1) * y;
                    return self.write(py);
                }
            }
            return Err(PyValueError::new_err("Vector must be 3D or a 2D vector with a 2x2 matrix"));
        }
        let m = rotation_as_mat3(py, other)?;
        let v = self.v3();
        let r = mul_m3_v3(&m, v);
        self.v[0] = r[0];
        self.v[1] = r[1];
        self.v[2] = r[2];
        self.write(py)
    }

    // Arithmetic.
    fn __add__(&mut self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        self.sync(py)?;
        let o = match parse_floats(other) {
            Ok(o) => o,
            Err(_) => return Ok(py.NotImplemented()),
        };
        if o.len() != self.v.len() {
            return Err(PyValueError::new_err("Vector addition: vectors must have the same dimensions for this operation"));
        }
        Ok(vec_obj(py, self.v.iter().zip(&o).map(|(a, b)| a + b).collect())?.into_any())
    }
    fn __radd__(&mut self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        self.__add__(py, other)
    }
    fn __sub__(&mut self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        self.sync(py)?;
        let o = match parse_floats(other) {
            Ok(o) => o,
            Err(_) => return Ok(py.NotImplemented()),
        };
        if o.len() != self.v.len() {
            return Err(PyValueError::new_err("Vector subtraction: vectors must have the same dimensions for this operation"));
        }
        Ok(vec_obj(py, self.v.iter().zip(&o).map(|(a, b)| a - b).collect())?.into_any())
    }
    fn __rsub__(&mut self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        self.sync(py)?;
        let o = match parse_floats(other) {
            Ok(o) => o,
            Err(_) => return Ok(py.NotImplemented()),
        };
        if o.len() != self.v.len() {
            return Err(PyValueError::new_err("Vector subtraction: vectors must have the same dimensions for this operation"));
        }
        Ok(vec_obj(py, o.iter().zip(&self.v).map(|(a, b)| a - b).collect())?.into_any())
    }
    fn __mul__(&mut self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        self.sync(py)?;
        if let Ok(s) = other.extract::<f64>() {
            if other.cast::<Vector>().is_err() {
                let s = s as f32;
                return Ok(vec_obj(py, self.v.iter().map(|x| x * s).collect())?.into_any());
            }
        }
        if other.cast::<Matrix>().is_ok() || other.cast::<Quaternion>().is_ok() {
            return Err(PyTypeError::new_err("Element-wise multiplication: not supported between 'Vector' and this type; use '@'"));
        }
        if let Ok(o) = parse_floats(other) {
            if o.len() != self.v.len() {
                return Err(PyValueError::new_err("Vector multiplication: vectors must have the same dimensions for this operation"));
            }
            return Ok(vec_obj(py, self.v.iter().zip(&o).map(|(a, b)| a * b).collect())?.into_any());
        }
        Ok(py.NotImplemented())
    }
    fn __rmul__(&mut self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        self.__mul__(py, other)
    }
    fn __truediv__(&mut self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        self.sync(py)?;
        let s: f64 = match other.extract() {
            Ok(s) => s,
            Err(_) => return Ok(py.NotImplemented()),
        };
        let s = s as f32;
        if s == 0.0 {
            return Err(PyZeroDivisionError::new_err("Vector division: divide by zero error"));
        }
        let f = 1.0f32 / s;
        Ok(vec_obj(py, self.v.iter().map(|x| x * f).collect())?.into_any())
    }
    fn __matmul__(&mut self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        self.sync(py)?;
        if let Ok(m) = other.cast::<Matrix>() {
            // VECTOR @ MATRIX (row vector).
            let m = take_copy(py, &m)?;
            let r = m.row_vector_mul(&self.v)?;
            return Ok(vec_obj(py, r)?.into_any());
        }
        if other.cast::<Quaternion>().is_ok() {
            return Err(PyTypeError::new_err("Vector @ Quaternion is not supported; use Quaternion @ Vector"));
        }
        if let Ok(o) = parse_floats(other) {
            if o.len() != self.v.len() {
                return Err(PyValueError::new_err("Vector multiplication: vectors must have the same dimensions for this operation"));
            }
            return Ok(dot_vn(&self.v, &o).into_pyobject(py)?.into_any().unbind());
        }
        Ok(py.NotImplemented())
    }
    fn __neg__(&mut self, py: Python<'_>) -> PyResult<Vector> {
        self.sync(py)?;
        Ok(Vector::new_plain(self.v.iter().map(|x| -x).collect()))
    }
    fn __pos__(&mut self, py: Python<'_>) -> PyResult<Vector> {
        self.copy(py)
    }
    fn __iadd__(&mut self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<()> {
        self.sync(py)?;
        let o = parse_n(other, self.v.len(), "Vector +=")?;
        for (a, b) in self.v.iter_mut().zip(o) {
            *a += b;
        }
        self.write(py)
    }
    fn __isub__(&mut self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<()> {
        self.sync(py)?;
        let o = parse_n(other, self.v.len(), "Vector -=")?;
        for (a, b) in self.v.iter_mut().zip(o) {
            *a -= b;
        }
        self.write(py)
    }
    fn __imul__(&mut self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<()> {
        self.sync(py)?;
        if let Ok(s) = other.extract::<f64>() {
            let s = s as f32;
            self.v.iter_mut().for_each(|x| *x *= s);
            return self.write(py);
        }
        let o = parse_n(other, self.v.len(), "Vector *=")?;
        for (a, b) in self.v.iter_mut().zip(o) {
            *a *= b;
        }
        self.write(py)
    }
    fn __itruediv__(&mut self, py: Python<'_>, other: f64) -> PyResult<()> {
        self.sync(py)?;
        let s = other as f32;
        if s == 0.0 {
            return Err(PyZeroDivisionError::new_err("Vector division: divide by zero error"));
        }
        let f = 1.0f32 / s;
        self.v.iter_mut().for_each(|x| *x *= f);
        self.write(py)
    }
    fn __richcmp__(&mut self, py: Python<'_>, other: &Bound<'_, PyAny>, op: pyo3::basic::CompareOp) -> PyResult<Py<PyAny>> {
        use pyo3::basic::CompareOp;
        self.sync(py)?;
        let o = match other.cast::<Vector>() {
            Ok(o) => {
                let o = take_copy(py, &o)?;
                o.v.clone()
            }
            Err(_) => {
                return Ok(match op {
                    CompareOp::Eq => false.into_pyobject(py)?.to_owned().into_any().unbind(),
                    CompareOp::Ne => true.into_pyobject(py)?.to_owned().into_any().unbind(),
                    _ => py.NotImplemented(),
                });
            }
        };
        let r = match op {
            CompareOp::Eq => vectors_equal(&self.v, &o),
            CompareOp::Ne => !vectors_equal(&self.v, &o),
            _ => {
                if o.len() != self.v.len() {
                    return Err(PyTypeError::new_err("Vector comparison: vectors must have the same dimensions"));
                }
                let a = len_squared_vn(&self.v);
                let b = len_squared_vn(&o);
                match op {
                    CompareOp::Lt => a < b,
                    CompareOp::Le => a < b || (a - b).abs() < 1e-6,
                    CompareOp::Gt => a > b,
                    _ => a > b || (a - b).abs() < 1e-6,
                }
            }
        };
        Ok(r.into_pyobject(py)?.to_owned().into_any().unbind())
    }
    fn _hcs_get(&mut self, py: Python<'_>, _key: &str) -> PyResult<Vec<f64>> {
        self.sync(py)?;
        Ok(self.v.iter().map(|&x| x as f64).collect())
    }
}

pub fn mul_m3_v3(m: &M3, v: [f32; 3]) -> [f32; 3] {
    // mul_m3_v3: r[i] = M[0][i]*x + M[1][i]*y + M[2][i]*z
    [
        m[0][0] * v[0] + m[1][0] * v[1] + m[2][0] * v[2],
        m[0][1] * v[0] + m[1][1] * v[1] + m[2][1] * v[2],
        m[0][2] * v[0] + m[1][2] * v[1] + m[2][2] * v[2],
    ]
}

/// A rotation (Matrix 3x3/4x4, Quaternion or Euler) as a 3x3 matrix (mathutils `mathutils_any_to_rotmat`).
fn rotation_as_mat3(py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<M3> {
    if let Ok(e) = other.cast::<Euler>() {
        let e = take_copy(py, &e)?;
        return Ok(eulo_to_mat3(e.e, e.order));
    }
    if let Ok(q) = other.cast::<Quaternion>() {
        let q = take_copy(py, &q)?;
        let mut t = q.q;
        normalize_qt(&mut t);
        return Ok(quat_to_mat3(&t));
    }
    if let Ok(m) = other.cast::<Matrix>() {
        let m = take_copy(py, &m)?;
        if m.rows < 3 || m.cols < 3 {
            return Err(PyValueError::new_err("matrix must have 3 or more rows and columns"));
        }
        return Ok(normalize_m3(&m.as_m3()));
    }
    Err(PyTypeError::new_err("expected a Euler, Quaternion or Matrix"))
}

// ------------------------------------------------------------------------------------------------
// Matrix
// ------------------------------------------------------------------------------------------------

/// mathutils.Matrix: 2x2 to 4x4 float32 matrix. `m[row][col]`; storage is column major.
#[pyclass(name = "Matrix", module = "hcsmith.math", unsendable, sequence)]
pub struct Matrix {
    /// m[col * rows + row]
    pub m: Vec<f32>,
    pub rows: usize,
    pub cols: usize,
    pub owner: Option<Owner>,
    pub frozen: bool,
}

impl Matrix {
    pub fn new_plain(m: Vec<f32>, rows: usize, cols: usize) -> Matrix {
        Matrix { m, rows, cols, owner: None, frozen: false }
    }
    pub fn ident(n: usize) -> Matrix {
        let mut m = vec![0.0; n * n];
        for i in 0..n {
            m[i * n + i] = 1.0;
        }
        Matrix::new_plain(m, n, n)
    }
    #[inline]
    pub fn get(&self, row: usize, col: usize) -> f32 {
        self.m[col * self.rows + row]
    }
    #[inline]
    pub fn set(&mut self, row: usize, col: usize, x: f32) {
        self.m[col * self.rows + row] = x;
    }
    pub fn from_m4(m: &M4) -> Matrix {
        let mut v = Vec::with_capacity(16);
        for c in m {
            v.extend_from_slice(c);
        }
        Matrix::new_plain(v, 4, 4)
    }
    pub fn from_m3(m: &M3) -> Matrix {
        let mut v = Vec::with_capacity(9);
        for c in m {
            v.extend_from_slice(c);
        }
        Matrix::new_plain(v, 3, 3)
    }
    pub fn as_m4(&self) -> M4 {
        let mut r = [[0f32; 4]; 4];
        for c in 0..4 {
            for row in 0..4 {
                r[c][row] = if c < self.cols && row < self.rows { self.get(row, c) } else if c == row { 1.0 } else { 0.0 };
            }
        }
        r
    }
    /// `matrix_as_3x3` / `copy_m3_m4`.
    pub fn as_m3(&self) -> M3 {
        let mut r = [[0f32; 3]; 3];
        for c in 0..3 {
            for row in 0..3 {
                r[c][row] = self.get(row, c);
            }
        }
        r
    }
    pub fn sync(&mut self, py: Python<'_>) -> PyResult<()> {
        if let Some(o) = &self.owner {
            let v = o.get(py)?;
            if v.len() == self.m.len() {
                self.m = v;
            }
        }
        RECEIVER.with(|r| r.borrow_mut().matrix = Some((self.m.clone(), self.rows, self.cols)));
        Ok(())
    }
    fn write(&mut self, py: Python<'_>) -> PyResult<()> {
        if self.frozen {
            return Err(PyTypeError::new_err("Matrix is frozen, cannot set values"));
        }
        if let Some(o) = &self.owner {
            o.set(py, &self.m)?;
        }
        Ok(())
    }
    fn row_vector_mul(&self, v: &[f32]) -> PyResult<Vec<f32>> {
        // row_vector_multiplication: vec (len == rows, or 3 with 4x4) @ matrix
        let mut vc = v.to_vec();
        if self.rows != v.len() {
            if self.rows == 4 && v.len() == 3 {
                vc.push(1.0);
            } else {
                return Err(PyValueError::new_err("vector * matrix: matrix column size and the vector size must be the same"));
            }
        }
        let mut out = Vec::with_capacity(self.cols);
        for col in 0..self.cols {
            let mut dot = 0f64;
            for row in 0..self.rows {
                dot += (self.get(row, col) * vc[row]) as f64;
            }
            out.push(dot as f32);
        }
        if v.len() == 3 && out.len() == 4 {
            out.truncate(3);
        }
        Ok(out)
    }
    pub fn col_vector_mul(&self, v: &[f32]) -> PyResult<Vec<f32>> {
        let mut vc = v.to_vec();
        if self.cols != v.len() {
            if self.cols == 4 && v.len() == 3 {
                vc.push(1.0);
            } else {
                return Err(PyValueError::new_err(
                    "matrix * vector: len(matrix.col) and len(vector) must be the same, except for 4x4 matrix * 3D vector.",
                ));
            }
        }
        let mut out = Vec::with_capacity(self.rows);
        for row in 0..self.rows {
            let mut dot = 0f64;
            for col in 0..self.cols {
                dot += (self.get(row, col) * vc[col]) as f64;
            }
            out.push(dot as f32);
        }
        if v.len() == 3 && self.rows == 4 {
            out.truncate(3);
        }
        Ok(out)
    }
    pub fn matmul(&self, b: &Matrix) -> PyResult<Matrix> {
        if self.cols != b.rows {
            return Err(PyValueError::new_err("matrix1 * matrix2: matrix1 number of columns and the matrix2 number of rows must be the same"));
        }
        let mut m = vec![0f32; b.cols * self.rows];
        for col in 0..b.cols {
            for row in 0..self.rows {
                let mut dot = 0f64;
                for item in 0..self.cols {
                    dot += (self.get(row, item) * b.get(item, col)) as f64;
                }
                m[col * self.rows + row] = dot as f32;
            }
        }
        Ok(Matrix::new_plain(m, self.rows, b.cols))
    }
    fn determinant_internal(&self) -> f32 {
        match self.cols {
            2 => determinant_m2(self.get(0, 0), self.get(0, 1), self.get(1, 0), self.get(1, 1)),
            3 => determinant_m3(
                self.get(0, 0),
                self.get(0, 1),
                self.get(0, 2),
                self.get(1, 0),
                self.get(1, 1),
                self.get(1, 2),
                self.get(2, 0),
                self.get(2, 1),
                self.get(2, 2),
            ),
            _ => determinant_m4(&self.as_m4()),
        }
    }
    fn invert_internal(&self) -> Option<Vec<f32>> {
        let det = self.determinant_internal();
        if det == 0.0 {
            return None;
        }
        Some(self.invert_with_det(det))
    }
    /// `matrix_invert_with_det_n_internal`.
    fn invert_with_det(&self, det: f32) -> Vec<f32> {
        let n = self.cols;
        let adj: Vec<f32> = match n {
            2 => {
                // adjoint_m2_m2 on m[col][row]: R[0][0]=m[1][1], R[0][1]=-m[0][1], R[1][0]=-m[1][0], R[1][1]=m[0][0]
                let m = &self.m;
                vec![m[3], -m[1], -m[2], m[0]]
            }
            3 => {
                let a = adjoint_m3(&self.as_m3());
                a.iter().flat_map(|c| c.to_vec()).collect()
            }
            _ => {
                let a = adjoint_m4(&self.as_m4());
                a.iter().flat_map(|c| c.to_vec()).collect()
            }
        };
        adj.iter().map(|x| x / det).collect()
    }
    fn check_square(&self, what: &str) -> PyResult<()> {
        if self.rows != self.cols {
            return Err(PyValueError::new_err(format!("Matrix.{what}(): only square matrices are supported")));
        }
        Ok(())
    }
}

/// A Blender flat 3x3 array (`mat[col * 3 + row]`) as a 3x3 matrix, or as 4x4 after
/// `matrix_3x3_as_4x4` (the 4th row and column are 0 with m[3][3] = 1).
fn matrix_flat3_sized(mat: &[f32; 9], size: usize) -> Matrix {
    let mut m = Matrix::ident(size);
    for c in 0..3 {
        for r in 0..3 {
            m.set(r, c, mat[c * 3 + r]);
        }
    }
    m
}

pub fn mat_obj(py: Python<'_>, m: Matrix) -> PyResult<Py<Matrix>> {
    Py::new(py, m)
}

fn parse_matrix_rows(obj: &Bound<'_, PyAny>) -> PyResult<Matrix> {
    if let Ok(m) = obj.cast::<Matrix>() {
        let m = take_copy(obj.py(), &m)?;
        return Ok(Matrix::new_plain(m.m.clone(), m.rows, m.cols));
    }
    let mut rows: Vec<Vec<f32>> = Vec::new();
    for r in obj.try_iter()? {
        rows.push(parse_floats(&r?)?);
    }
    let nr = rows.len();
    if !(2..=4).contains(&nr) {
        return Err(PyValueError::new_err("Matrix(): expects no args or 2-4 numeric sequences"));
    }
    let nc = rows[0].len();
    if !(2..=4).contains(&nc) || rows.iter().any(|r| r.len() != nc) {
        return Err(PyValueError::new_err("Matrix(): rows must all have 2-4 items and the same size"));
    }
    let mut m = Matrix::new_plain(vec![0.0; nr * nc], nr, nc);
    for (r, row) in rows.iter().enumerate() {
        for (c, &x) in row.iter().enumerate() {
            m.set(r, c, x);
        }
    }
    Ok(m)
}

#[pymethods]
impl Matrix {
    /// Buffer protocol: a read-only float32 copy (format "f"); see the buffer notes above.
    unsafe fn __getbuffer__(slf: Bound<'_, Self>, view: *mut ffi::Py_buffer, flags: c_int) -> PyResult<()> {
        let (data, rows, cols) = {
            let mut me = buffer_borrow(&slf)?;
            me.sync(slf.py())?;
            let rows = me.rows;
            let cols = me.cols;
            let me = &*me;
            let data: Vec<f32> = (0..cols).flat_map(|c| (0..rows).map(move |r| me.get(r, c))).collect();
            (data, rows, cols)
        };
        unsafe { export_f32(view, flags, slf.as_ptr(), data, &[rows, cols], true) }
    }

    unsafe fn __releasebuffer__(_slf: Bound<'_, Self>, view: *mut ffi::Py_buffer) {
        unsafe { release_f32(view) }
    }

    #[new]
    #[pyo3(signature = (rows=None))]
    fn py_new(rows: Option<&Bound<'_, PyAny>>) -> PyResult<Matrix> {
        match rows {
            None => Ok(Matrix::ident(4)),
            Some(r) => parse_matrix_rows(r),
        }
    }
    /// Identity matrix of size n.
    #[staticmethod]
    #[pyo3(name = "Identity")]
    fn identity_py(size: usize) -> PyResult<Matrix> {
        if !(2..=4).contains(&size) {
            return Err(PyValueError::new_err("Matrix.Identity(): size must be between 2 and 4"));
        }
        Ok(Matrix::ident(size))
    }
    /// Rotation matrix: `angle` in radians, `size` 2, 3 or 4, `axis` 'X', 'Y', 'Z' or a 3D vector.
    #[staticmethod]
    #[pyo3(name = "Rotation", signature = (angle, size, axis=None))]
    fn rotation(angle: f64, size: usize, axis: Option<&Bound<'_, PyAny>>) -> PyResult<Matrix> {
        let a = angle as f32;
        // angle_wrap_rad (float)
        let pi = std::f32::consts::PI;
        let x = a + pi;
        let b = pi * 2.0;
        let a = (x - b * (x / b).floor()) - pi;
        if !(2..=4).contains(&size) {
            return Err(PyValueError::new_err("Matrix.Rotation(): can only return a 2x2 3x3 or 4x4 matrix"));
        }
        if size == 2 {
            if axis.is_some() {
                return Err(PyValueError::new_err("Matrix.Rotation(): cannot create a 2x2 rotation matrix around arbitrary axis"));
            }
            let (s, c) = (a.sin(), a.cos());
            // angle_to_mat2: m[0][0]=c, m[0][1]=s, m[1][0]=-s, m[1][1]=c
            return Ok(Matrix::new_plain(vec![c, s, -s, c], 2, 2));
        }
        let m3 = match axis {
            None => return Err(PyValueError::new_err("Matrix.Rotation(): axis of rotation for 3d and 4d matrices is required")),
            Some(ax) => {
                if let Ok(s) = ax.extract::<String>() {
                    let c = match s.as_str() {
                        "X" => 'X',
                        "Y" => 'Y',
                        "Z" => 'Z',
                        _ => return Err(PyValueError::new_err("Matrix.Rotation(): the axis argument must be 'X', 'Y', 'Z' or a 3D vector")),
                    };
                    axis_angle_to_mat3_single(c, a)
                } else {
                    let v = parse3(ax, "Matrix.Rotation(angle, size, axis)")?;
                    axis_angle_to_mat3(v, a)
                }
            }
        };
        let m = Matrix::from_m3(&m3);
        Ok(if size == 4 { m.to_4x4_inner() } else { m })
    }
    /// Translation matrix (4x4).
    #[staticmethod]
    #[pyo3(name = "Translation")]
    fn translation_py(vector: &Bound<'_, PyAny>) -> PyResult<Matrix> {
        let v = parse_floats(vector)?;
        if v.len() < 2 || v.len() > 4 {
            return Err(PyValueError::new_err("Matrix.Translation(): vector must be 2D-4D"));
        }
        let mut m = Matrix::ident(4);
        for i in 0..v.len().min(3) {
            m.set(i, 3, v[i]);
        }
        Ok(m)
    }
    /// Diagonal matrix from a vector.
    #[staticmethod]
    #[pyo3(name = "Diagonal")]
    fn diagonal(vector: &Bound<'_, PyAny>) -> PyResult<Matrix> {
        let v = parse_floats(vector)?;
        let n = v.len();
        if !(2..=4).contains(&n) {
            return Err(PyValueError::new_err("Matrix.Diagonal(): vector must be 2D-4D"));
        }
        let mut m = Matrix::new_plain(vec![0.0; n * n], n, n);
        for i in 0..n {
            m.set(i, i, v[i]);
        }
        Ok(m)
    }
    /// Scale matrix: `factor`, `size`, optional `axis` (scale only along that axis).
    #[staticmethod]
    #[pyo3(name = "Scale", signature = (factor, size, axis=None))]
    fn scale(factor: f64, size: usize, axis: Option<&Bound<'_, PyAny>>) -> PyResult<Matrix> {
        let f = factor as f32;
        if !(2..=4).contains(&size) {
            return Err(PyValueError::new_err("Matrix.Scale(): can only return a 2x2 3x3 or 4x4 matrix"));
        }
        let mut m = Matrix::ident(size);
        match axis {
            None => {
                for i in 0..size.min(3) {
                    m.set(i, i, f);
                }
            }
            Some(ax) => {
                let mut v = parse_floats(ax)?;
                v.resize(3, 0.0);
                let l = normalize_vn(&mut v[..size.min(3)]);
                let _ = l;
                let f1 = f - 1.0;
                let n = size.min(3);
                for r in 0..n {
                    for c in 0..n {
                        let base = if r == c { 1.0 } else { 0.0 };
                        m.set(r, c, base + (f1 * v[r] * v[c]));
                    }
                }
            }
        }
        Ok(m)
    }
    /// `Matrix.Shear(plane, size, factor)`: plane 'X' or 'Y' (size 2, float factor), 'XY', 'XZ'
    /// or 'YZ' (size 3 or 4, factor is a pair).
    #[staticmethod]
    #[pyo3(name = "Shear")]
    fn shear(plane: &str, size: i64, factor: &Bound<'_, PyAny>) -> PyResult<Matrix> {
        if !(2..=4).contains(&size) {
            return Err(PyValueError::new_err("Matrix.Shear(): can only return a 2x2 3x3 or 4x4 matrix"));
        }
        let mut mat = [0f32; 9];
        if size == 2 {
            let f = factor.extract::<f64>().map_err(|_| PyTypeError::new_err("Matrix.Shear(): the factor to be a float"))? as f32;
            mat[0] = 1.0;
            mat[3] = 1.0;
            match plane {
                "X" => mat[2] = f,
                "Y" => mat[1] = f,
                _ => return Err(PyValueError::new_err("Matrix.Shear(): expected: X, Y or wrong matrix size for shearing plane")),
            }
            return Ok(Matrix::new_plain(mat[..4].to_vec(), 2, 2));
        }
        let f = parse_n(factor, 2, "Matrix.Shear()")?;
        mat[0] = 1.0;
        mat[4] = 1.0;
        mat[8] = 1.0;
        match plane {
            "XY" => {
                mat[6] = f[0];
                mat[7] = f[1];
            }
            "XZ" => {
                mat[3] = f[0];
                mat[5] = f[1];
            }
            "YZ" => {
                mat[1] = f[0];
                mat[2] = f[1];
            }
            _ => return Err(PyValueError::new_err("Matrix.Shear(): expected: X, Y, XY, XZ, YZ")),
        }
        Ok(matrix_flat3_sized(&mat, size as usize))
    }
    /// `Matrix.OrthoProjection(axis, size)`: axis is a plane name ('X', 'Y'; 'XY', 'XZ', 'YZ') or a
    /// vector (the plane normal).
    #[staticmethod]
    #[pyo3(name = "OrthoProjection")]
    fn ortho_projection(axis: &Bound<'_, PyAny>, size: i64) -> PyResult<Matrix> {
        if !(2..=4).contains(&size) {
            return Err(PyValueError::new_err("Matrix.OrthoProjection(): can only return a 2x2 3x3 or 4x4 matrix"));
        }
        let mut mat = [0f32; 9];
        if let Ok(plane) = axis.extract::<String>() {
            if size == 2 {
                match plane.as_str() {
                    "X" => mat[0] = 1.0,
                    "Y" => mat[3] = 1.0,
                    _ => return Err(PyValueError::new_err(format!("Matrix.OrthoProjection(): unknown plane, expected: X, Y, not '{plane}'"))),
                }
            } else {
                match plane.as_str() {
                    "XY" => {
                        mat[0] = 1.0;
                        mat[4] = 1.0;
                    }
                    "XZ" => {
                        mat[0] = 1.0;
                        mat[8] = 1.0;
                    }
                    "YZ" => {
                        mat[4] = 1.0;
                        mat[8] = 1.0;
                    }
                    _ => return Err(PyValueError::new_err(format!("Matrix.OrthoProjection(): unknown plane, expected: XY, XZ, YZ, not '{plane}'"))),
                }
            }
        } else {
            let n = if size == 2 { 2 } else { 3 };
            let mut t = parse_n(axis, n, "Matrix.OrthoProjection(axis, size), invalid 'axis' arg")?;
            let mut norm = 0.0f32;
            for x in &t {
                norm += x * x;
            }
            let norm = norm.sqrt();
            for x in t.iter_mut() {
                *x /= norm;
            }
            if size == 2 {
                mat[0] = 1.0 - (t[0] * t[0]);
                mat[1] = -(t[0] * t[1]);
                mat[2] = -(t[0] * t[1]);
                mat[3] = 1.0 - (t[1] * t[1]);
            } else {
                mat[0] = 1.0 - (t[0] * t[0]);
                mat[1] = -(t[0] * t[1]);
                mat[2] = -(t[0] * t[2]);
                mat[3] = -(t[0] * t[1]);
                mat[4] = 1.0 - (t[1] * t[1]);
                mat[5] = -(t[1] * t[2]);
                mat[6] = -(t[0] * t[2]);
                mat[7] = -(t[1] * t[2]);
                mat[8] = 1.0 - (t[2] * t[2]);
            }
        }
        if size == 2 {
            return Ok(Matrix::new_plain(mat[..4].to_vec(), 2, 2));
        }
        Ok(matrix_flat3_sized(&mat, size as usize))
    }
    /// 4x4 matrix from location, rotation (Quaternion, Euler or 3x3 Matrix) and scale; any can be None.
    #[staticmethod]
    #[pyo3(name = "LocRotScale")]
    fn loc_rot_scale(py: Python<'_>, location: Option<&Bound<'_, PyAny>>, rotation: Option<&Bound<'_, PyAny>>, scale: Option<&Bound<'_, PyAny>>) -> PyResult<Matrix> {
        let mut m3 = unit_m3();
        if let Some(r) = rotation {
            if let Ok(q) = r.cast::<Quaternion>() {
                // quat_to_mat4 (no normalization).
                let q = take_copy(py, &q)?;
                m3 = quat_to_mat3(&q.q);
            } else if let Ok(e) = r.cast::<Euler>() {
                let e = take_copy(py, &e)?;
                m3 = eulo_to_mat3(e.e, e.order);
            } else if let Ok(mm) = r.cast::<Matrix>() {
                let mm = take_copy(py, &mm)?;
                m3 = mm.as_m3();
            } else {
                return Err(PyTypeError::new_err("LocRotScale(): rotation must be a Quaternion, Euler or Matrix"));
            }
        }
        if let Some(s) = scale {
            let s = parse3(s, "LocRotScale(scale)")?;
            for c in 0..3 {
                for r in 0..3 {
                    m3[c][r] *= s[c];
                }
            }
        }
        let mut m = Matrix::from_m3(&m3).to_4x4_inner();
        if let Some(l) = location {
            let l = parse3(l, "LocRotScale(location)")?;
            for i in 0..3 {
                m.set(i, 3, l[i]);
            }
        }
        Ok(m)
    }

    fn __len__(&mut self) -> usize {
        self.rows
    }
    fn __getitem__(slf: Bound<'_, Self>, idx: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let py = slf.py();
        let (rows, cols, data) = {
            let s = take_copy(py, &slf)?;
            (s.rows, s.cols, s.m.clone())
        };
        if let Ok(i) = idx.extract::<isize>() {
            let j = if i < 0 { i + rows as isize } else { i };
            if j < 0 || j as usize >= rows {
                return Err(PyIndexError::new_err("matrix[attribute]: array index out of range"));
            }
            let j = j as usize;
            let row: Vec<f32> = (0..cols).map(|c| data[c * rows + j]).collect();
            let v = Vector::wrapped(row, Owner::new(slf.clone().into_any().unbind(), &format!("row:{j}")));
            return Ok(Py::new(py, v)?.into_any());
        }
        if let Ok(s) = idx.cast::<PySlice>() {
            let ind = s.indices(rows as isize)?;
            let mut out: Vec<Py<PyAny>> = Vec::new();
            let mut k = ind.start;
            for _ in 0..ind.slicelength {
                let row: Vec<f32> = (0..cols).map(|c| data[c * rows + k as usize]).collect();
                out.push(Py::new(py, Vector::wrapped(row, Owner::new(slf.clone().into_any().unbind(), &format!("row:{k}"))))?.into_any());
                k += ind.step;
            }
            return Ok(PyTuple::new(py, out)?.into_any().unbind());
        }
        Err(PyTypeError::new_err("matrix indices must be integers or slices"))
    }
    fn __setitem__(&mut self, py: Python<'_>, idx: isize, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.sync(py)?;
        let j = if idx < 0 { idx + self.rows as isize } else { idx };
        if j < 0 || j as usize >= self.rows {
            return Err(PyIndexError::new_err("matrix[attribute] = x: bad row"));
        }
        let v = parse_n(value, self.cols, "matrix[i] = value")?;
        for (c, x) in v.into_iter().enumerate() {
            self.set(j as usize, c, x);
        }
        self.write(py)
    }
    fn _hcs_get(&mut self, py: Python<'_>, key: &str) -> PyResult<Vec<f64>> {
        self.sync(py)?;
        if let Some(r) = key.strip_prefix("row:") {
            let r: usize = r.parse().unwrap_or(0);
            return Ok((0..self.cols).map(|c| self.get(r, c) as f64).collect());
        }
        if let Some(c) = key.strip_prefix("col:") {
            let c: usize = c.parse().unwrap_or(0);
            return Ok((0..self.rows).map(|r| self.get(r, c) as f64).collect());
        }
        if key == "translation" {
            return Ok((0..3).map(|r| self.get(r, 3) as f64).collect());
        }
        Ok(self.m.iter().map(|&x| x as f64).collect())
    }
    fn _hcs_set(&mut self, py: Python<'_>, key: &str, vals: Vec<f64>) -> PyResult<()> {
        self.sync(py)?;
        if let Some(r) = key.strip_prefix("row:") {
            let r: usize = r.parse().unwrap_or(0);
            for (c, x) in vals.iter().enumerate().take(self.cols) {
                self.set(r, c, *x as f32);
            }
        } else if let Some(c) = key.strip_prefix("col:") {
            let c: usize = c.parse().unwrap_or(0);
            for (r, x) in vals.iter().enumerate().take(self.rows) {
                self.set(r, c, *x as f32);
            }
        } else if key == "translation" {
            for (r, x) in vals.iter().enumerate().take(3) {
                self.set(r, 3, *x as f32);
            }
        }
        self.write(py)
    }
    fn __iter__(slf: Bound<'_, Self>) -> PyResult<Py<PyAny>> {
        let rows = slf.borrow().rows;
        let mut out: Vec<Py<PyAny>> = Vec::new();
        for i in 0..rows {
            out.push(Matrix::__getitem__(slf.clone(), &(i as isize).into_pyobject(slf.py())?.into_any())?);
        }
        Ok(PyTuple::new(slf.py(), out)?.try_iter()?.into_any().unbind())
    }
    fn __repr__(&mut self, py: Python<'_>) -> PyResult<String> {
        self.sync(py)?;
        let rows: Vec<String> = (0..self.rows)
            .map(|r| format!("({})", (0..self.cols).map(|c| py_repr_float(py, self.get(r, c))).collect::<Vec<_>>().join(", ")))
            .collect();
        Ok(format!("Matrix(({}))", rows.join(",\n        ")))
    }
    fn __str__(&mut self, py: Python<'_>) -> PyResult<String> {
        self.sync(py)?;
        let rows: Vec<String> = (0..self.rows)
            .map(|r| format!("({})", (0..self.cols).map(|c| format!("{:>8}", fmt4(self.get(r, c)))).collect::<Vec<_>>().join(", ")))
            .collect();
        Ok(format!("<Matrix {}x{} {}>", self.rows, self.cols, rows.join("\n            ")))
    }
    #[getter]
    fn row(slf: Bound<'_, Self>) -> PyResult<Py<PyAny>> {
        let py = slf.py();
        let n = slf.borrow().rows;
        let mut out: Vec<Py<PyAny>> = Vec::new();
        for i in 0..n {
            out.push(Matrix::__getitem__(slf.clone(), &(i as isize).into_pyobject(py)?.into_any())?);
        }
        Ok(PyTuple::new(py, out)?.into_any().unbind())
    }
    #[getter]
    fn col(slf: Bound<'_, Self>) -> PyResult<Py<PyAny>> {
        let py = slf.py();
        let (rows, cols, data) = {
            let s = take_copy(py, &slf)?;
            (s.rows, s.cols, s.m.clone())
        };
        let mut out: Vec<Py<PyAny>> = Vec::new();
        for c in 0..cols {
            let v: Vec<f32> = (0..rows).map(|r| data[c * rows + r]).collect();
            out.push(Py::new(py, Vector::wrapped(v, Owner::new(slf.clone().into_any().unbind(), &format!("col:{c}"))))?.into_any());
        }
        Ok(PyTuple::new(py, out)?.into_any().unbind())
    }
    /// Translation part (wrapped: writes change the matrix).
    #[getter]
    fn translation(slf: Bound<'_, Self>) -> PyResult<Vector> {
        let py = slf.py();
        let v = {
            let s = take_copy(py, &slf)?;
            if s.rows != 4 || s.cols != 4 {
                return Err(PyAttributeError::new_err("Matrix.translation: matrix must be 4x4"));
            }
            vec![s.get(0, 3), s.get(1, 3), s.get(2, 3)]
        };
        Ok(Vector::wrapped(v, Owner::new(slf.into_any().unbind(), "translation")))
    }
    #[setter(translation)]
    fn set_translation(&mut self, py: Python<'_>, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.sync(py)?;
        if self.rows != 4 || self.cols != 4 {
            return Err(PyAttributeError::new_err("Matrix.translation: matrix must be 4x4"));
        }
        let v = parse3(value, "Matrix.translation = value")?;
        for (i, x) in v.into_iter().enumerate() {
            self.set(i, 3, x);
        }
        self.write(py)
    }
    #[getter]
    fn is_negative(&mut self, py: Python<'_>) -> PyResult<bool> {
        self.sync(py)?;
        Ok(determinant_m3_array(&self.as_m3()) < 0.0)
    }
    #[getter]
    fn is_orthogonal(&mut self, py: Python<'_>) -> PyResult<bool> {
        self.sync(py)?;
        let m = self.as_m3();
        let eps = 1e-6f32;
        for i in 0..3 {
            for j in (i + 1)..3 {
                if dot3(m[i], m[j]).abs() > eps {
                    return Ok(false);
                }
            }
        }
        Ok(true)
    }
    #[getter]
    fn median_scale(&mut self, py: Python<'_>) -> PyResult<f64> {
        self.sync(py)?;
        // mat3_to_scale: |M (1/sqrt(3), 1/sqrt(3), 1/sqrt(3))| (mul_m3_v3, len_v3).
        let m = self.as_m3();
        let u = 0.577_350_269_189_625_8_f64 as f32; // M_SQRT1_3
        let v = [m[0][0] * u + m[1][0] * u + m[2][0] * u, m[0][1] * u + m[1][1] * u + m[2][1] * u, m[0][2] * u + m[1][2] * u + m[2][2] * u];
        Ok(len3(v) as f64)
    }
    #[getter]
    fn is_frozen(&self) -> bool {
        self.frozen
    }
    #[getter]
    fn is_wrapped(&self) -> bool {
        self.owner.is_some()
    }
    fn freeze(slf: Bound<'_, Self>) -> PyResult<Bound<'_, Self>> {
        slf.borrow_mut().frozen = true;
        Ok(slf)
    }
    fn copy(&mut self, py: Python<'_>) -> PyResult<Matrix> {
        self.sync(py)?;
        Ok(Matrix::new_plain(self.m.clone(), self.rows, self.cols))
    }
    fn __copy__(&mut self, py: Python<'_>) -> PyResult<Matrix> {
        self.copy(py)
    }
    fn __deepcopy__(&mut self, py: Python<'_>, _memo: &Bound<'_, PyAny>) -> PyResult<Matrix> {
        self.copy(py)
    }
    fn determinant(&mut self, py: Python<'_>) -> PyResult<f64> {
        self.sync(py)?;
        self.check_square("determinant")?;
        Ok(self.determinant_internal() as f64)
    }
    /// Inverse; with `fallback` given, a singular matrix returns the fallback, else ValueError.
    #[pyo3(signature = (fallback=None))]
    fn inverted(&mut self, py: Python<'_>, fallback: Option<Py<PyAny>>) -> PyResult<Py<PyAny>> {
        self.sync(py)?;
        self.check_square("inverted")?;
        match self.invert_internal() {
            Some(m) => Ok(Py::new(py, Matrix::new_plain(m, self.rows, self.cols))?.into_any()),
            None => match fallback {
                Some(f) => Ok(f),
                None => Err(PyValueError::new_err("Matrix.invert(ed): matrix does not have an inverse")),
            },
        }
    }
    #[pyo3(signature = (fallback=None))]
    fn invert(&mut self, py: Python<'_>, fallback: Option<&Bound<'_, PyAny>>) -> PyResult<()> {
        self.sync(py)?;
        self.check_square("invert")?;
        match self.invert_internal() {
            Some(m) => self.m = m,
            None => match fallback {
                Some(f) => {
                    let fm = parse_matrix_rows(f)?;
                    self.m = fm.m;
                }
                None => return Err(PyValueError::new_err("Matrix.invert(ed): matrix does not have an inverse")),
            },
        }
        self.write(py)
    }
    /// Inverse that never fails (a singular matrix gets a small value on the diagonal first).
    fn inverted_safe(&mut self, py: Python<'_>) -> PyResult<Matrix> {
        self.sync(py)?;
        self.check_square("inverted_safe")?;
        if let Some(m) = self.invert_internal() {
            return Ok(Matrix::new_plain(m, self.rows, self.cols));
        }
        // matrix_invert_safe_internal: add PSEUDOINVERSE_EPSILON on the diagonal; the new
        // determinant is determinant_m2 / determinant_m3_array / determinant_m4. Zero gives unit.
        let mut t = Matrix::new_plain(self.m.clone(), self.rows, self.cols);
        let eps = 1e-8f32;
        for i in 0..self.rows {
            let x = t.get(i, i) + eps;
            t.set(i, i, x);
        }
        let det = match self.rows {
            2 => t.determinant_internal(),
            3 => determinant_m3_array(&t.as_m3()),
            _ => determinant_m4(&t.as_m4()),
        };
        if det == 0.0 {
            return Ok(Matrix::ident(self.rows));
        }
        Ok(Matrix::new_plain(t.invert_with_det(det), self.rows, self.cols))
    }
    fn invert_safe(&mut self, py: Python<'_>) -> PyResult<()> {
        let m = self.inverted_safe(py)?;
        self.m = m.m;
        self.write(py)
    }
    fn transposed(&mut self, py: Python<'_>) -> PyResult<Matrix> {
        self.sync(py)?;
        let mut t = Matrix::new_plain(vec![0.0; self.m.len()], self.cols, self.rows);
        for r in 0..self.rows {
            for c in 0..self.cols {
                t.set(c, r, self.get(r, c));
            }
        }
        Ok(t)
    }
    fn transpose(&mut self, py: Python<'_>) -> PyResult<()> {
        let t = self.transposed(py)?;
        self.m = t.m;
        self.rows = t.rows;
        self.cols = t.cols;
        self.write(py)
    }
    fn normalized(&mut self, py: Python<'_>) -> PyResult<Matrix> {
        self.sync(py)?;
        let mut t = Matrix::new_plain(self.m.clone(), self.rows, self.cols);
        let n = self.rows.min(3);
        for c in 0..self.cols.min(3) {
            let mut col: Vec<f32> = (0..n).map(|r| self.get(r, c)).collect();
            normalize_vn(&mut col);
            for (r, x) in col.into_iter().enumerate() {
                t.set(r, c, x);
            }
        }
        Ok(t)
    }
    fn normalize(&mut self, py: Python<'_>) -> PyResult<()> {
        let t = self.normalized(py)?;
        self.m = t.m;
        self.write(py)
    }
    fn zero(&mut self, py: Python<'_>) -> PyResult<()> {
        self.m.iter_mut().for_each(|x| *x = 0.0);
        self.write(py)
    }
    fn identity(&mut self, py: Python<'_>) -> PyResult<()> {
        self.check_square("identity")?;
        let n = self.rows;
        self.m = Matrix::ident(n).m;
        self.write(py)
    }
    fn to_3x3(&mut self, py: Python<'_>) -> PyResult<Matrix> {
        self.sync(py)?;
        Ok(Matrix::from_m3(&self.as_m3()))
    }
    fn to_4x4(&mut self, py: Python<'_>) -> PyResult<Matrix> {
        self.sync(py)?;
        Ok(self.to_4x4_inner())
    }
    fn to_2x2(&mut self, py: Python<'_>) -> PyResult<Matrix> {
        self.sync(py)?;
        let mut t = Matrix::ident(2);
        for r in 0..2 {
            for c in 0..2 {
                t.set(r, c, self.get(r, c));
            }
        }
        Ok(t)
    }
    /// Euler rotation (normalized 3x3 part); `euler_compat` keeps the result near an Euler.
    #[pyo3(signature = (order="XYZ", euler_compat=None))]
    fn to_euler(&mut self, py: Python<'_>, order: &str, euler_compat: Option<&Bound<'_, PyAny>>) -> PyResult<Euler> {
        self.sync(py)?;
        let o = order_index(order)?;
        let m = normalize_m3(&self.as_m3());
        let e = match euler_compat {
            Some(c) => {
                let c = parse3(c, "to_euler(euler_compat)")?;
                mat3_normalized_to_compatible_eulo(&m, &c, o)
            }
            None => mat3_normalized_to_eulo(&m, o),
        };
        Ok(Euler::new_plain(e, o))
    }
    fn to_quaternion(&mut self, py: Python<'_>) -> PyResult<Quaternion> {
        self.sync(py)?;
        if self.rows < 3 || self.cols < 3 || self.rows != self.cols {
            return Err(PyValueError::new_err("Matrix.to_quaternion(): inappropriate matrix size - expects 3x3 or 4x4 matrix"));
        }
        Ok(Quaternion::new_plain(mat3_to_quat(&self.as_m3())))
    }
    fn to_scale(&mut self, py: Python<'_>) -> PyResult<Vector> {
        self.sync(py)?;
        let m = self.as_m3();
        let (r0, s0) = normalize3(m[0]);
        let (r1, s1) = normalize3(m[1]);
        let (r2, s2) = normalize3(m[2]);
        let mut s = [s0, s1, s2];
        if determinant_m3_array(&[r0, r1, r2]) < 0.0 {
            s = [-s[0], -s[1], -s[2]];
        }
        Ok(Vector::new_plain(s.to_vec()))
    }
    fn to_translation(&mut self, py: Python<'_>) -> PyResult<Vector> {
        self.sync(py)?;
        Ok(Vector::new_plain(vec![self.get(0, 3), self.get(1, 3), self.get(2, 3)]))
    }
    /// (location, rotation Quaternion, scale) of a 4x4 matrix.
    fn decompose(&mut self, py: Python<'_>) -> PyResult<(Vector, Quaternion, Vector)> {
        self.sync(py)?;
        if self.rows != 4 || self.cols != 4 {
            return Err(PyValueError::new_err("Matrix.decompose(): inappropriate matrix size - expects 4x4 matrix"));
        }
        let m = self.as_m3();
        let (r0, s0) = normalize3(m[0]);
        let (r1, s1) = normalize3(m[1]);
        let (r2, s2) = normalize3(m[2]);
        let mut rot = [r0, r1, r2];
        let mut size = [s0, s1, s2];
        if determinant_m3_array(&rot) < 0.0 {
            negate_m3(&mut rot);
            size = [-size[0], -size[1], -size[2]];
        }
        let q = mat3_normalized_to_quat_fast(&rot);
        Ok((
            Vector::new_plain(vec![self.get(0, 3), self.get(1, 3), self.get(2, 3)]),
            Quaternion::new_plain(q),
            Vector::new_plain(size.to_vec()),
        ))
    }
    fn lerp(&mut self, py: Python<'_>, other: &Bound<'_, PyAny>, factor: f64) -> PyResult<Matrix> {
        self.sync(py)?;
        let o = parse_matrix_rows(other)?;
        if o.rows != self.rows || o.cols != self.cols {
            return Err(PyValueError::new_err("Matrix.lerp(): expects both matrix objects of the same dimensions"));
        }
        // Blender interp_m4_m4m4 / interp_m3_m3m3: polar decomposition, quaternion slerp of the
        // rotation part, linear interpolation of the scale part and of the location.
        let t = factor as f32;
        let n = self.rows;
        if !(n == self.cols && (n == 3 || n == 4)) {
            return Err(PyValueError::new_err("Matrix.lerp(): only 3x3 and 4x4 matrices supported"));
        }
        let m3 = |m: &[f32]| -> M3 {
            let mut r = [[0f32; 3]; 3];
            for c in 0..3 {
                for k in 0..3 {
                    r[c][k] = m[c * n + k];
                }
            }
            r
        };
        let r3 = interp_m3_m3m3(&m3(&self.m), &m3(&o.m), t);
        let mut out = vec![0f32; n * n];
        for c in 0..3 {
            for k in 0..3 {
                out[c * n + k] = r3[c][k];
            }
        }
        if n == 4 {
            let s = 1.0 - t;
            for k in 0..3 {
                out[12 + k] = s * self.m[12 + k] + t * o.m[12 + k];
            }
            out[15] = 1.0;
        }
        Ok(Matrix::new_plain(out, n, n))    }
    fn __matmul__(&mut self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        self.sync(py)?;
        if let Ok(o) = other.cast::<Matrix>() {
            let o = take_copy(py, &o)?;
            let r = self.matmul(&o)?;
            return Ok(Py::new(py, r)?.into_any());
        }
        if let Ok(v) = other.cast::<Vector>() {
            let v = take_copy(py, &v)?;
            let r = self.col_vector_mul(&v.v)?;
            return Ok(vec_obj(py, r)?.into_any());
        }
        Ok(py.NotImplemented())
    }
    fn __imatmul__(&mut self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<()> {
        self.sync(py)?;
        let o = parse_matrix_rows(other)?;
        let r = self.matmul(&o)?;
        self.m = r.m;
        self.rows = r.rows;
        self.cols = r.cols;
        self.write(py)
    }
    fn __mul__(&mut self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        self.sync(py)?;
        if let Ok(s) = other.extract::<f64>() {
            let s = s as f32;
            return Ok(Py::new(py, Matrix::new_plain(self.m.iter().map(|x| x * s).collect(), self.rows, self.cols))?.into_any());
        }
        if let Ok(o) = other.cast::<Matrix>() {
            let o = take_copy(py, &o)?;
            if o.rows != self.rows || o.cols != self.cols {
                return Err(PyValueError::new_err("matrix1 * matrix2: matrices must have the same dimensions for this operation"));
            }
            return Ok(Py::new(py, Matrix::new_plain(self.m.iter().zip(&o.m).map(|(a, b)| a * b).collect(), self.rows, self.cols))?.into_any());
        }
        Ok(py.NotImplemented())
    }
    fn __rmul__(&mut self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        self.__mul__(py, other)
    }
    fn __add__(&mut self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<Matrix> {
        self.sync(py)?;
        let o = parse_matrix_rows(other)?;
        if o.rows != self.rows || o.cols != self.cols {
            return Err(PyValueError::new_err("Matrix addition: matrices must have the same dimensions for this operation"));
        }
        Ok(Matrix::new_plain(self.m.iter().zip(&o.m).map(|(a, b)| a + b).collect(), self.rows, self.cols))
    }
    fn __sub__(&mut self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<Matrix> {
        self.sync(py)?;
        let o = parse_matrix_rows(other)?;
        if o.rows != self.rows || o.cols != self.cols {
            return Err(PyValueError::new_err("Matrix subtraction: matrices must have the same dimensions for this operation"));
        }
        Ok(Matrix::new_plain(self.m.iter().zip(&o.m).map(|(a, b)| a - b).collect(), self.rows, self.cols))
    }
    fn __invert__(&mut self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.inverted(py, None)
    }
    fn __richcmp__(&mut self, py: Python<'_>, other: &Bound<'_, PyAny>, op: pyo3::basic::CompareOp) -> PyResult<Py<PyAny>> {
        use pyo3::basic::CompareOp;
        self.sync(py)?;
        let eq = match other.cast::<Matrix>() {
            Ok(o) => {
                let o = take_copy(py, &o)?;
                o.rows == self.rows && o.cols == self.cols && vectors_equal(&self.m, &o.m)
            }
            Err(_) => false,
        };
        match op {
            CompareOp::Eq => Ok(eq.into_pyobject(py)?.to_owned().into_any().unbind()),
            CompareOp::Ne => Ok((!eq).into_pyobject(py)?.to_owned().into_any().unbind()),
            _ => Ok(py.NotImplemented()),
        }
    }
}

impl Matrix {
    pub fn to_4x4_inner(&self) -> Matrix {
        let mut t = Matrix::ident(4);
        for r in 0..self.rows.min(4) {
            for c in 0..self.cols.min(4) {
                t.set(r, c, self.get(r, c));
            }
        }
        t
    }
}

// ------------------------------------------------------------------------------------------------
// Quaternion
// ------------------------------------------------------------------------------------------------

/// mathutils.Quaternion (w, x, y, z).
#[pyclass(name = "Quaternion", module = "hcsmith.math", unsendable, sequence)]
pub struct Quaternion {
    pub q: [f32; 4],
    pub owner: Option<Owner>,
}

impl Quaternion {
    pub fn new_plain(q: [f32; 4]) -> Quaternion {
        Quaternion { q, owner: None }
    }
    pub fn sync(&mut self, py: Python<'_>) -> PyResult<()> {
        if let Some(o) = &self.owner {
            let v = o.get(py)?;
            if v.len() == 4 {
                self.q = [v[0], v[1], v[2], v[3]];
            }
        }
        RECEIVER.with(|r| r.borrow_mut().quaternion = Some(self.q));
        Ok(())
    }
    fn write(&mut self, py: Python<'_>) -> PyResult<()> {
        if let Some(o) = &self.owner {
            o.set(py, &self.q)?;
        }
        Ok(())
    }
}

#[pymethods]
impl Quaternion {
    /// Buffer protocol: a read-only float32 copy (format "f"); see the buffer notes above.
    unsafe fn __getbuffer__(slf: Bound<'_, Self>, view: *mut ffi::Py_buffer, flags: c_int) -> PyResult<()> {
        let data = {
            let mut me = buffer_borrow(&slf)?;
            me.sync(slf.py())?;
            me.q.to_vec()
        };
        unsafe { export_f32(view, flags, slf.as_ptr(), data, &[4], false) }
    }

    unsafe fn __releasebuffer__(_slf: Bound<'_, Self>, view: *mut ffi::Py_buffer) {
        unsafe { release_f32(view) }
    }

    #[new]
    #[pyo3(signature = (seq=None, angle=None))]
    fn py_new(seq: Option<&Bound<'_, PyAny>>, angle: Option<f64>) -> PyResult<Quaternion> {
        match (seq, angle) {
            (None, _) => Ok(Quaternion::new_plain([1.0, 0.0, 0.0, 0.0])),
            (Some(s), None) => {
                let v = parse_floats(s)?;
                match v.len() {
                    4 => Ok(Quaternion::new_plain([v[0], v[1], v[2], v[3]])),
                    3 => {
                        // exponential map
                        let mut q = [0f32; 4];
                        let (n, a) = normalize3([v[0], v[1], v[2]]);
                        if a != 0.0 {
                            q = axis_angle_normalized_to_quat(n, a);
                        } else {
                            q[0] = 1.0;
                        }
                        Ok(Quaternion::new_plain(q))
                    }
                    _ => Err(PyValueError::new_err("Quaternion(): expects a 4D or 3D sequence")),
                }
            }
            (Some(s), Some(a)) => {
                let axis = parse3(s, "Quaternion(axis, angle)")?;
                let a = a as f32;
                let pi = std::f32::consts::PI;
                let x = a + pi;
                let b = pi * 2.0;
                let a = (x - b * (x / b).floor()) - pi; // angle_wrap_rad
                Ok(Quaternion::new_plain(axis_angle_to_quat(axis, a)))
            }
        }
    }
    fn __len__(&self) -> usize {
        4
    }
    fn __getitem__(&mut self, py: Python<'_>, idx: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        self.sync(py)?;
        if let Ok(i) = idx.extract::<isize>() {
            let j = if i < 0 { i + 4 } else { i };
            if !(0..4).contains(&j) {
                return Err(PyIndexError::new_err("quaternion[index]: out of range"));
            }
            return Ok((self.q[j as usize] as f64).into_pyobject(py)?.into_any().unbind());
        }
        if let Ok(s) = idx.cast::<PySlice>() {
            let ind = s.indices(4)?;
            let mut out = Vec::new();
            let mut k = ind.start;
            for _ in 0..ind.slicelength {
                out.push(self.q[k as usize] as f64);
                k += ind.step;
            }
            return Ok(PyTuple::new(py, out)?.into_any().unbind());
        }
        Err(PyTypeError::new_err("quaternion indices must be integers or slices"))
    }
    fn __setitem__(&mut self, py: Python<'_>, idx: isize, value: f64) -> PyResult<()> {
        self.sync(py)?;
        let j = if idx < 0 { idx + 4 } else { idx };
        if !(0..4).contains(&j) {
            return Err(PyIndexError::new_err("quaternion[index] = x: index out of range"));
        }
        self.q[j as usize] = value as f32;
        self.write(py)
    }
    fn __iter__(&mut self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.sync(py)?;
        Ok(PyTuple::new(py, self.q.iter().map(|&x| x as f64))?.try_iter()?.into_any().unbind())
    }
    fn __repr__(&mut self, py: Python<'_>) -> PyResult<String> {
        self.sync(py)?;
        Ok(format!("Quaternion(({}))", self.q.iter().map(|&x| py_repr_float(py, x)).collect::<Vec<_>>().join(", ")))
    }
    fn __str__(&mut self, py: Python<'_>) -> PyResult<String> {
        self.sync(py)?;
        Ok(format!("<Quaternion (w={}, x={}, y={}, z={})>", fmt4(self.q[0]), fmt4(self.q[1]), fmt4(self.q[2]), fmt4(self.q[3])))
    }
    #[getter]
    fn w(&mut self, py: Python<'_>) -> PyResult<f64> {
        self.sync(py)?;
        Ok(self.q[0] as f64)
    }
    #[setter]
    fn set_w(&mut self, py: Python<'_>, v: f64) -> PyResult<()> {
        self.sync(py)?;
        self.q[0] = v as f32;
        self.write(py)
    }
    #[getter]
    fn x(&mut self, py: Python<'_>) -> PyResult<f64> {
        self.sync(py)?;
        Ok(self.q[1] as f64)
    }
    #[setter]
    fn set_x(&mut self, py: Python<'_>, v: f64) -> PyResult<()> {
        self.sync(py)?;
        self.q[1] = v as f32;
        self.write(py)
    }
    #[getter]
    fn y(&mut self, py: Python<'_>) -> PyResult<f64> {
        self.sync(py)?;
        Ok(self.q[2] as f64)
    }
    #[setter]
    fn set_y(&mut self, py: Python<'_>, v: f64) -> PyResult<()> {
        self.sync(py)?;
        self.q[2] = v as f32;
        self.write(py)
    }
    #[getter]
    fn z(&mut self, py: Python<'_>) -> PyResult<f64> {
        self.sync(py)?;
        Ok(self.q[3] as f64)
    }
    #[setter]
    fn set_z(&mut self, py: Python<'_>, v: f64) -> PyResult<()> {
        self.sync(py)?;
        self.q[3] = v as f32;
        self.write(py)
    }
    #[getter]
    fn magnitude(&mut self, py: Python<'_>) -> PyResult<f64> {
        self.sync(py)?;
        // sqrtf(dot_qtqt(q, q)): float.
        Ok(dot_qt(&self.q, &self.q).sqrt() as f64)
    }
    /// Rotation angle in radians (normalized quaternion).
    #[getter]
    fn angle(&mut self, py: Python<'_>) -> PyResult<f64> {
        self.sync(py)?;
        let mut t = self.q;
        normalize_qt(&mut t);
        // 2 * safe_acosf(w), then quat__axis_angle_sanitize (no wrap: only a non-finite angle
        // becomes 0).
        let a = 2.0 * safe_acosf(t[0]);
        Ok(if a.is_finite() { a as f64 } else { 0.0 })
    }
    #[getter]
    fn axis(&mut self, py: Python<'_>) -> PyResult<Vector> {
        self.sync(py)?;
        let mut t = self.q;
        normalize_qt(&mut t);
        let (axis, _) = quat_to_axis_angle(&t);
        Ok(Vector::new_plain(axis.to_vec()))
    }
    #[getter]
    fn is_wrapped(&self) -> bool {
        self.owner.is_some()
    }
    fn copy(&mut self, py: Python<'_>) -> PyResult<Quaternion> {
        self.sync(py)?;
        Ok(Quaternion::new_plain(self.q))
    }
    fn __copy__(&mut self, py: Python<'_>) -> PyResult<Quaternion> {
        self.copy(py)
    }
    fn __deepcopy__(&mut self, py: Python<'_>, _memo: &Bound<'_, PyAny>) -> PyResult<Quaternion> {
        self.copy(py)
    }
    fn normalize(&mut self, py: Python<'_>) -> PyResult<()> {
        self.sync(py)?;
        normalize_qt(&mut self.q);
        self.write(py)
    }
    fn normalized(&mut self, py: Python<'_>) -> PyResult<Quaternion> {
        self.sync(py)?;
        let mut t = self.q;
        normalize_qt(&mut t);
        Ok(Quaternion::new_plain(t))
    }
    fn conjugated(&mut self, py: Python<'_>) -> PyResult<Quaternion> {
        self.sync(py)?;
        Ok(Quaternion::new_plain([self.q[0], -self.q[1], -self.q[2], -self.q[3]]))
    }
    fn conjugate(&mut self, py: Python<'_>) -> PyResult<()> {
        self.sync(py)?;
        self.q = [self.q[0], -self.q[1], -self.q[2], -self.q[3]];
        self.write(py)
    }
    fn inverted(&mut self, py: Python<'_>) -> PyResult<Quaternion> {
        self.sync(py)?;
        Ok(Quaternion::new_plain(invert_qt(self.q)))
    }
    fn invert(&mut self, py: Python<'_>) -> PyResult<()> {
        self.sync(py)?;
        self.q = invert_qt(self.q);
        self.write(py)
    }
    fn identity(&mut self, py: Python<'_>) -> PyResult<()> {
        self.q = [1.0, 0.0, 0.0, 0.0];
        self.write(py)
    }
    fn negate(&mut self, py: Python<'_>) -> PyResult<()> {
        self.sync(py)?;
        self.q = [-self.q[0], -self.q[1], -self.q[2], -self.q[3]];
        self.write(py)
    }
    fn dot(&mut self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<f64> {
        self.sync(py)?;
        let o = parse_n(other, 4, "Quaternion.dot(other)")?;
        Ok(dot_qt(&self.q, &[o[0], o[1], o[2], o[3]]) as f64)
    }
    fn cross(&mut self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<Quaternion> {
        self.sync(py)?;
        let o = parse_n(other, 4, "Quaternion.cross(other)")?;
        Ok(Quaternion::new_plain(mul_qt_qtqt(&self.q, &[o[0], o[1], o[2], o[3]])))
    }
    /// Quaternion that turns this rotation into `other`.
    fn rotation_difference(&mut self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<Quaternion> {
        self.sync(py)?;
        let o = parse_n(other, 4, "Quaternion.rotation_difference(other)")?;
        let o = [o[0], o[1], o[2], o[3]];
        // rotation_between_quats_to_quat: tquat = conj(q1); tquat /= dot(q1,q1); q = tquat * q2
        let mut t = [self.q[0], -self.q[1], -self.q[2], -self.q[3]];
        let val = 1.0 / dot_qt(&t, &t);
        t.iter_mut().for_each(|x| *x *= val);
        Ok(Quaternion::new_plain(mul_qt_qtqt(&t, &o)))
    }
    fn slerp(&mut self, py: Python<'_>, other: &Bound<'_, PyAny>, factor: f64) -> PyResult<Quaternion> {
        self.sync(py)?;
        let o = parse_n(other, 4, "Quaternion.slerp(other)")?;
        let mut a = self.q;
        let mut b = [o[0], o[1], o[2], o[3]];
        normalize_qt(&mut a);
        normalize_qt(&mut b);
        Ok(Quaternion::new_plain(interp_qt_qtqt(&a, &b, factor as f32)))
    }
    /// Rotate in place by a Quaternion, Euler or Matrix.
    fn rotate(&mut self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<()> {
        self.sync(py)?;
        let other_rmat = rotation_as_mat3(py, other)?;
        let length = dot_qt(&self.q, &self.q).sqrt();
        let mut t = self.q;
        normalize_qt(&mut t);
        let self_rmat = quat_to_mat3(&t);
        let rmat = mul_m3_m3m3(&other_rmat, &self_rmat);
        let mut q = mat3_to_quat(&rmat);
        q.iter_mut().for_each(|x| *x *= length);
        self.q = q;
        self.write(py)
    }
    fn to_matrix(&mut self, py: Python<'_>) -> PyResult<Matrix> {
        self.sync(py)?;
        Ok(Matrix::from_m3(&quat_to_mat3(&self.q)))
    }
    #[pyo3(signature = (order="XYZ", euler_compat=None))]
    fn to_euler(&mut self, py: Python<'_>, order: &str, euler_compat: Option<&Bound<'_, PyAny>>) -> PyResult<Euler> {
        self.sync(py)?;
        let o = order_index(order)?;
        let mut t = self.q;
        normalize_qt(&mut t);
        let m = quat_to_mat3(&t);
        let e = match euler_compat {
            Some(c) => {
                let c = parse3(c, "to_euler(euler_compat)")?;
                mat3_normalized_to_compatible_eulo(&m, &c, o)
            }
            None => mat3_normalized_to_eulo(&m, o),
        };
        Ok(Euler::new_plain(e, o))
    }
    fn to_axis_angle(&mut self, py: Python<'_>) -> PyResult<(Vector, f64)> {
        self.sync(py)?;
        let mut t = self.q;
        normalize_qt(&mut t);
        let (mut axis, mut angle) = quat_to_axis_angle(&t);
        // quat__axis_angle_sanitize. The angle is not wrapped (0 to 2 pi).
        if axis == [0.0; 3] || !axis.iter().all(|x| x.is_finite()) {
            axis = [1.0, 0.0, 0.0];
        } else if axis.iter().all(|x| x.to_bits() & 0x7fff_ffff <= 10) {
            axis[0] = 1.0;
        }
        if !angle.is_finite() {
            angle = 0.0;
        }
        Ok((Vector::new_plain(axis.to_vec()), angle as f64))
    }
    fn to_exponential_map(&mut self, py: Python<'_>) -> PyResult<Vector> {
        self.sync(py)?;
        let mut t = self.q;
        normalize_qt(&mut t);
        let (axis, angle) = quat_to_axis_angle(&t);
        Ok(Vector::new_plain(axis.iter().map(|x| x * angle).collect()))
    }
    fn to_swing_twist(&mut self, py: Python<'_>, axis: &str) -> PyResult<(Quaternion, f64)> {
        self.sync(py)?;
        let a = match axis {
            "X" => 0,
            "Y" => 1,
            "Z" => 2,
            _ => return Err(PyValueError::new_err("Quaternion.to_swing_twist(): axis must be 'X', 'Y' or 'Z'")),
        };
        // quat_split_swing_and_twist: canonical quaternion (w >= 0), half twist angle from atan2f.
        let q = if self.q[0] < 0.0 { [-self.q[0], -self.q[1], -self.q[2], -self.q[3]] } else { self.q };
        let t = q[a + 1].atan2(q[0]);
        let (sin_t, cos_t) = (t.sin(), t.cos());
        let mut twist_inv = [cos_t, 0.0, 0.0, 0.0];
        twist_inv[a + 1] = -sin_t;
        let swing = mul_qt_qtqt(&q, &twist_inv);
        Ok((Quaternion::new_plain(swing), (2.0f32 * t) as f64))
    }
    fn make_compatible(&mut self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<()> {
        self.sync(py)?;
        let o = parse_n(other, 4, "Quaternion.make_compatible(other)")?;
        let mut a = self.q;
        let len = normalize_qt(&mut a);
        let mut b = [o[0], o[1], o[2], o[3]];
        normalize_qt(&mut b);
        // quat_to_compatible_quat
        let d_pos = sub4(a, b);
        let d_neg = add4(a, b);
        if dot_qt(&d_pos, &d_pos) > dot_qt(&d_neg, &d_neg) {
            a = [-a[0], -a[1], -a[2], -a[3]];
        }
        self.q = [a[0] * len, a[1] * len, a[2] * len, a[3] * len];
        self.write(py)
    }
    fn __matmul__(&mut self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        self.sync(py)?;
        if let Ok(o) = other.cast::<Quaternion>() {
            let o = take_copy(py, &o)?;
            return Ok(Py::new(py, Quaternion::new_plain(mul_qt_qtqt(&self.q, &o.q)))?.into_any());
        }
        if let Ok(v) = other.cast::<Vector>() {
            let v = take_copy(py, &v)?;
            if v.v.len() != 3 {
                return Err(PyValueError::new_err("only 3D vector rotations (with quats) currently supported"));
            }
            return Ok(vec_obj(py, mul_qt_v3(&self.q, v.v3()).to_vec())?.into_any());
        }
        Ok(py.NotImplemented())
    }
    fn __imatmul__(&mut self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<()> {
        self.sync(py)?;
        let o = parse_n(other, 4, "Quaternion @=")?;
        self.q = mul_qt_qtqt(&self.q, &[o[0], o[1], o[2], o[3]]);
        self.write(py)
    }
    fn __mul__(&mut self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        self.sync(py)?;
        if let Ok(s) = other.extract::<f64>() {
            let s = s as f32;
            return Ok(Py::new(py, Quaternion::new_plain(self.q.map(|x| x * s)))?.into_any());
        }
        if let Ok(o) = other.cast::<Quaternion>() {
            let o = take_copy(py, &o)?;
            let r = [self.q[0] * o.q[0], self.q[1] * o.q[1], self.q[2] * o.q[2], self.q[3] * o.q[3]];
            return Ok(Py::new(py, Quaternion::new_plain(r))?.into_any());
        }
        Ok(py.NotImplemented())
    }
    fn __rmul__(&mut self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        self.__mul__(py, other)
    }
    fn __add__(&mut self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<Quaternion> {
        self.sync(py)?;
        let o = parse_n(other, 4, "Quaternion addition")?;
        Ok(Quaternion::new_plain(add4(self.q, [o[0], o[1], o[2], o[3]])))
    }
    fn __sub__(&mut self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<Quaternion> {
        self.sync(py)?;
        let o = parse_n(other, 4, "Quaternion subtraction")?;
        Ok(Quaternion::new_plain(sub4(self.q, [o[0], o[1], o[2], o[3]])))
    }
    fn __neg__(&mut self, py: Python<'_>) -> PyResult<Quaternion> {
        self.sync(py)?;
        Ok(Quaternion::new_plain(self.q.map(|x| -x)))
    }
    fn __richcmp__(&mut self, py: Python<'_>, other: &Bound<'_, PyAny>, op: pyo3::basic::CompareOp) -> PyResult<Py<PyAny>> {
        use pyo3::basic::CompareOp;
        self.sync(py)?;
        let eq = match other.cast::<Quaternion>() {
            Ok(o) => {
                let o = take_copy(py, &o)?;
                vectors_equal(&self.q, &o.q)
            }
            Err(_) => false,
        };
        match op {
            CompareOp::Eq => Ok(eq.into_pyobject(py)?.to_owned().into_any().unbind()),
            CompareOp::Ne => Ok((!eq).into_pyobject(py)?.to_owned().into_any().unbind()),
            _ => Ok(py.NotImplemented()),
        }
    }
}

fn add4(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]]
}
fn sub4(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2], a[3] - b[3]]
}
fn invert_qt(q: [f32; 4]) -> [f32; 4] {
    let f = dot_qt(&q, &q);
    if f == 0.0 {
        return q;
    }
    let s = 1.0 / f;
    [q[0] * s, -q[1] * s, -q[2] * s, -q[3] * s]
}
fn quat_to_axis_angle(q: &[f32; 4]) -> ([f32; 3], f32) {
    let ha = q[0].acos();
    let mut si = ha.sin();
    let angle = ha * 2.0;
    if si.abs() < 0.0005 {
        si = 1.0;
    }
    let mut axis = [q[1] / si, q[2] / si, q[3] / si];
    if axis == [0.0, 0.0, 0.0] {
        axis[1] = 1.0;
    }
    (axis, angle)
}
/// `BKE_object_apply_mat4` for an object with an Euler rotation mode (no parent, zero deltas):
/// `mat4_to_loc_rot_size`, then `BKE_object_mat3_to_rot` (`mat3_normalized_to_quat`, the `drot`
/// correction, `quat_to_eulO`). Returns location, Euler and scale.
pub fn object_apply_mat4_eulo(m: &M4, order: usize) -> ([f32; 3], [f32; 3], [f32; 3]) {
    let mut rot = [[0f32; 3]; 3];
    let mut size = [0f32; 3];
    for c in 0..3 {
        let (r, l) = normalize3([m[c][0], m[c][1], m[c][2]]);
        rot[c] = r;
        size[c] = l;
    }
    if determinant_m3_array(&rot) < 0.0 {
        negate_m3(&mut rot);
        size = [-size[0], -size[1], -size[2]];
    }
    let quat = mat3_normalized_to_quat_with_checks(rot);
    let d = eulo_to_quat([0.0; 3], order);
    let quat = mul_qt_qtqt(&[d[0], -d[1], -d[2], -d[3]], &quat);
    let eul = mat3_normalized_to_eulo(&quat_to_mat3(&quat), order);
    ([m[3][0], m[3][1], m[3][2]], eul, size)
}
/// `BKE_object_to_mat4` for an Euler rotation mode (zero deltas): `eulO_to_mat3` of the rotation
/// and of `drot`, `mul_m3_m3m3(drot, rot)`, then the scale matrix, then `loc + dloc`.
pub fn object_to_mat4_eulo(loc: [f32; 3], eul: [f32; 3], size: [f32; 3], order: usize) -> M4 {
    let rot = mul_m3_m3m3(&eulo_to_mat3([0.0; 3], order), &eulo_to_mat3(eul, order));
    let mut smat = [[0f32; 3]; 3];
    for i in 0..3 {
        smat[i][i] = size[i] * 1.0;
    }
    let r = mul_m3_m3m3(&rot, &smat);
    [
        [r[0][0], r[0][1], r[0][2], 0.0],
        [r[1][0], r[1][1], r[1][2], 0.0],
        [r[2][0], r[2][1], r[2][2], 0.0],
        [loc[0] + 0.0, loc[1] + 0.0, loc[2] + 0.0, 1.0],
    ]
}
/// `mul_m4_m4m4` with the SSE2 sum order of Blender: `R[j] = (B[j][0] A[0] + B[j][1] A[1]) +
/// (B[j][2] A[2] + B[j][3] A[3])`. Private helper for the parent matrix of the Euler path; 16 floats
/// each, column major.
#[pyfunction]
pub fn _mul_m4_m4m4(a: Vec<f32>, b: Vec<f32>) -> PyResult<Vec<f32>> {
    if a.len() != 16 || b.len() != 16 {
        return Err(PyValueError::new_err("_mul_m4_m4m4: expected 16 floats for each matrix"));
    }
    let mut r = vec![0f32; 16];
    for j in 0..4 {
        for k in 0..4 {
            r[j * 4 + k] = (b[j * 4] * a[k] + b[j * 4 + 1] * a[4 + k]) + (b[j * 4 + 2] * a[8 + k] + b[j * 4 + 3] * a[12 + k]);
        }
    }
    Ok(r)
}
/// Private helper of `Object.matrix_world = M` (Euler rotation mode): `M` is 16 floats, column
/// major. Returns (location, euler, scale) as Blender stores them.
#[pyfunction]
pub fn _object_apply_mat4(m: Vec<f32>, order: &str) -> PyResult<(Vec<f32>, Vec<f32>, Vec<f32>)> {
    if m.len() != 16 {
        return Err(PyValueError::new_err("_object_apply_mat4: expected 16 floats"));
    }
    let mut m4 = [[0f32; 4]; 4];
    for c in 0..4 {
        for r in 0..4 {
            m4[c][r] = m[c * 4 + r];
        }
    }
    let (l, e, s) = object_apply_mat4_eulo(&m4, order_index(order)?);
    Ok((l.to_vec(), e.to_vec(), s.to_vec()))
}
/// Private helper of `Object.matrix_*` (Euler rotation mode): the matrix that the Blender
/// depsgraph composes, 16 floats, column major.
#[pyfunction]
pub fn _object_to_mat4(loc: Vec<f32>, eul: Vec<f32>, size: Vec<f32>, order: &str) -> PyResult<Vec<f32>> {
    if loc.len() != 3 || eul.len() != 3 || size.len() != 3 {
        return Err(PyValueError::new_err("_object_to_mat4: expected 3 floats for each value"));
    }
    let m = object_to_mat4_eulo([loc[0], loc[1], loc[2]], [eul[0], eul[1], eul[2]], [size[0], size[1], size[2]], order_index(order)?);
    Ok(m.iter().flat_map(|c| c.iter().copied()).collect())
}
pub fn mul_m3_m3m3(a: &M3, b: &M3) -> M3 {
    let mut r = [[0f32; 3]; 3];
    for j in 0..3 {
        for k in 0..3 {
            r[j][k] = b[j][0] * a[0][k] + b[j][1] * a[1][k] + b[j][2] * a[2][k];
        }
    }
    r
}

// ------------------------------------------------------------------------------------------------
// Euler
// ------------------------------------------------------------------------------------------------

/// mathutils.Euler (x, y, z in radians, `order` 'XYZ' ... 'ZYX').
#[pyclass(name = "Euler", module = "hcsmith.math", unsendable, sequence)]
pub struct Euler {
    pub e: [f32; 3],
    pub order: usize,
    pub owner: Option<Owner>,
}

impl Euler {
    pub fn new_plain(e: [f32; 3], order: usize) -> Euler {
        Euler { e, order, owner: None }
    }
    pub fn sync(&mut self, py: Python<'_>) -> PyResult<()> {
        if let Some(o) = &self.owner {
            let v = o.get(py)?;
            if v.len() == 3 {
                self.e = [v[0], v[1], v[2]];
            }
        }
        RECEIVER.with(|r| r.borrow_mut().euler = Some((self.e, self.order)));
        Ok(())
    }
    fn write(&mut self, py: Python<'_>) -> PyResult<()> {
        if let Some(o) = &self.owner {
            o.set(py, &self.e)?;
        }
        Ok(())
    }
}

#[pymethods]
impl Euler {
    /// Buffer protocol: a read-only float32 copy (format "f"); see the buffer notes above.
    unsafe fn __getbuffer__(slf: Bound<'_, Self>, view: *mut ffi::Py_buffer, flags: c_int) -> PyResult<()> {
        let data = {
            let mut me = buffer_borrow(&slf)?;
            me.sync(slf.py())?;
            me.e.to_vec()
        };
        unsafe { export_f32(view, flags, slf.as_ptr(), data, &[3], false) }
    }

    unsafe fn __releasebuffer__(_slf: Bound<'_, Self>, view: *mut ffi::Py_buffer) {
        unsafe { release_f32(view) }
    }

    #[new]
    #[pyo3(signature = (angles=None, order="XYZ"))]
    fn py_new(angles: Option<&Bound<'_, PyAny>>, order: &str) -> PyResult<Euler> {
        let o = order_index(order)?;
        match angles {
            None => Ok(Euler::new_plain([0.0; 3], o)),
            Some(a) => {
                let v = parse3(a, "Euler()")?;
                Ok(Euler::new_plain(v, o))
            }
        }
    }
    fn __len__(&self) -> usize {
        3
    }
    fn __getitem__(&mut self, py: Python<'_>, idx: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        self.sync(py)?;
        if let Ok(i) = idx.extract::<isize>() {
            let j = if i < 0 { i + 3 } else { i };
            if !(0..3).contains(&j) {
                return Err(PyIndexError::new_err("euler[attribute]: array index out of range"));
            }
            return Ok((self.e[j as usize] as f64).into_pyobject(py)?.into_any().unbind());
        }
        if let Ok(s) = idx.cast::<PySlice>() {
            let ind = s.indices(3)?;
            let mut out = Vec::new();
            let mut k = ind.start;
            for _ in 0..ind.slicelength {
                out.push(self.e[k as usize] as f64);
                k += ind.step;
            }
            return Ok(PyTuple::new(py, out)?.into_any().unbind());
        }
        Err(PyTypeError::new_err("euler indices must be integers or slices"))
    }
    fn __setitem__(&mut self, py: Python<'_>, idx: isize, value: f64) -> PyResult<()> {
        self.sync(py)?;
        let j = if idx < 0 { idx + 3 } else { idx };
        if !(0..3).contains(&j) {
            return Err(PyIndexError::new_err("euler[attribute] = x: array assignment index out of range"));
        }
        self.e[j as usize] = value as f32;
        self.write(py)
    }
    fn __iter__(&mut self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.sync(py)?;
        Ok(PyTuple::new(py, self.e.iter().map(|&x| x as f64))?.try_iter()?.into_any().unbind())
    }
    fn __repr__(&mut self, py: Python<'_>) -> PyResult<String> {
        self.sync(py)?;
        Ok(format!("Euler(({}), '{}')", self.e.iter().map(|&x| py_repr_float(py, x)).collect::<Vec<_>>().join(", "), ORDER_NAMES[self.order]))
    }
    fn __str__(&mut self, py: Python<'_>) -> PyResult<String> {
        self.sync(py)?;
        Ok(format!("<Euler (x={}, y={}, z={}), order='{}'>", fmt4(self.e[0]), fmt4(self.e[1]), fmt4(self.e[2]), ORDER_NAMES[self.order]))
    }
    #[getter]
    fn x(&mut self, py: Python<'_>) -> PyResult<f64> {
        self.sync(py)?;
        Ok(self.e[0] as f64)
    }
    #[setter]
    fn set_x(&mut self, py: Python<'_>, v: f64) -> PyResult<()> {
        self.sync(py)?;
        self.e[0] = v as f32;
        self.write(py)
    }
    #[getter]
    fn y(&mut self, py: Python<'_>) -> PyResult<f64> {
        self.sync(py)?;
        Ok(self.e[1] as f64)
    }
    #[setter]
    fn set_y(&mut self, py: Python<'_>, v: f64) -> PyResult<()> {
        self.sync(py)?;
        self.e[1] = v as f32;
        self.write(py)
    }
    #[getter]
    fn z(&mut self, py: Python<'_>) -> PyResult<f64> {
        self.sync(py)?;
        Ok(self.e[2] as f64)
    }
    #[setter]
    fn set_z(&mut self, py: Python<'_>, v: f64) -> PyResult<()> {
        self.sync(py)?;
        self.e[2] = v as f32;
        self.write(py)
    }
    #[getter]
    fn order(&self) -> &'static str {
        ORDER_NAMES[self.order]
    }
    #[setter(order)]
    fn set_order(&mut self, order: &str) -> PyResult<()> {
        self.order = order_index(order)?;
        Ok(())
    }
    #[getter]
    fn is_wrapped(&self) -> bool {
        self.owner.is_some()
    }
    fn copy(&mut self, py: Python<'_>) -> PyResult<Euler> {
        self.sync(py)?;
        Ok(Euler::new_plain(self.e, self.order))
    }
    fn __copy__(&mut self, py: Python<'_>) -> PyResult<Euler> {
        self.copy(py)
    }
    fn __deepcopy__(&mut self, py: Python<'_>, _memo: &Bound<'_, PyAny>) -> PyResult<Euler> {
        self.copy(py)
    }
    fn zero(&mut self, py: Python<'_>) -> PyResult<()> {
        self.e = [0.0; 3];
        self.write(py)
    }
    fn to_matrix(&mut self, py: Python<'_>) -> PyResult<Matrix> {
        self.sync(py)?;
        Ok(Matrix::from_m3(&eulo_to_mat3(self.e, self.order)))
    }
    fn to_quaternion(&mut self, py: Python<'_>) -> PyResult<Quaternion> {
        self.sync(py)?;
        Ok(Quaternion::new_plain(eulo_to_quat(self.e, self.order)))
    }
    /// Rotate around one axis ('X', 'Y' or 'Z') by `angle` radians.
    fn rotate_axis(&mut self, py: Python<'_>, axis: &str, angle: f64) -> PyResult<()> {
        self.sync(py)?;
        let a = match axis {
            "X" => 'X',
            "Y" => 'Y',
            "Z" => 'Z',
            _ => return Err(PyValueError::new_err("Euler.rotate_axis(): expected axis to be 'X', 'Y' or 'Z'")),
        };
        // rotate_eulO: mat1 = eulO_to_mat3(axis euler), mat2 = eulO_to_mat3(beul),
        // totmat = mat2 * mat1, mat3_to_eulO (normalizes first).
        let mut eul = [0f32; 3];
        eul[(a as u8 - b'X') as usize] = angle as f32;
        let mat1 = eulo_to_mat3(eul, self.order);
        let mat2 = eulo_to_mat3(self.e, self.order);
        let totmat = mul_m3_m3m3(&mat2, &mat1);
        self.e = mat3_normalized_to_eulo(&normalize_m3(&totmat), self.order);
        self.write(py)
    }
    fn rotate(&mut self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<()> {
        self.sync(py)?;
        let other_rmat = rotation_as_mat3(py, other)?;
        let self_rmat = eulo_to_mat3(self.e, self.order);
        let rmat = mul_m3_m3m3(&other_rmat, &self_rmat);
        let old = self.e;
        self.e = mat3_normalized_to_compatible_eulo(&rmat, &old, self.order);
        self.write(py)
    }
    fn make_compatible(&mut self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<()> {
        self.sync(py)?;
        let o = parse3(other, "Euler.make_compatible(other)")?;
        compatible_eul(&mut self.e, &o);
        self.write(py)
    }
    fn __richcmp__(&mut self, py: Python<'_>, other: &Bound<'_, PyAny>, op: pyo3::basic::CompareOp) -> PyResult<Py<PyAny>> {
        use pyo3::basic::CompareOp;
        self.sync(py)?;
        let eq = match other.cast::<Euler>() {
            Ok(o) => {
                let o = take_copy(py, &o)?;
                o.order == self.order && vectors_equal(&self.e, &o.e)
            }
            Err(_) => false,
        };
        match op {
            CompareOp::Eq => Ok(eq.into_pyobject(py)?.to_owned().into_any().unbind()),
            CompareOp::Ne => Ok((!eq).into_pyobject(py)?.to_owned().into_any().unbind()),
            _ => Ok(py.NotImplemented()),
        }
    }
}

// ------------------------------------------------------------------------------------------------
// Color
// ------------------------------------------------------------------------------------------------

/// mathutils.Color (r, g, b) with h, s, v access.
#[pyclass(name = "Color", module = "hcsmith.math", unsendable, sequence)]
pub struct Color {
    pub c: [f32; 3],
}

fn rgb_to_hsv(r: f32, g: f32, b: f32) -> [f32; 3] {
    // BLI rgb_to_hsv (float)
    let mut k = 0.0f32;
    let (mut r, mut g, mut b) = (r, g, b);
    if g < b {
        std::mem::swap(&mut g, &mut b);
        k = -1.0;
    }
    let mut min_gb = b;
    if r < g {
        std::mem::swap(&mut r, &mut g);
        k = -2.0 / 6.0 - k;
        min_gb = b.min(g);
    }
    let chroma = r - min_gb;
    let h = (k + (g - b) / (6.0 * chroma + 1e-20)).abs();
    let s = chroma / (r + 1e-20);
    [h, s, r]
}
fn hsv_to_rgb(h: f32, s: f32, v: f32) -> [f32; 3] {
    // hsv_to_rgb (BLI): nr = |h*6-3|-1 ...
    let nr = ((h * 6.0 - 3.0).abs() - 1.0).clamp(0.0, 1.0);
    let ng = (2.0 - (h * 6.0 - 2.0).abs()).clamp(0.0, 1.0);
    let nb = (2.0 - (h * 6.0 - 4.0).abs()).clamp(0.0, 1.0);
    [((nr - 1.0) * s + 1.0) * v, ((ng - 1.0) * s + 1.0) * v, ((nb - 1.0) * s + 1.0) * v]
}

#[pymethods]
impl Color {
    /// Buffer protocol: a read-only float32 copy (format "f"); see the buffer notes above.
    unsafe fn __getbuffer__(slf: Bound<'_, Self>, view: *mut ffi::Py_buffer, flags: c_int) -> PyResult<()> {
        let data = buffer_borrow(&slf)?.c.to_vec();
        unsafe { export_f32(view, flags, slf.as_ptr(), data, &[3], false) }
    }

    unsafe fn __releasebuffer__(_slf: Bound<'_, Self>, view: *mut ffi::Py_buffer) {
        unsafe { release_f32(view) }
    }

    #[new]
    #[pyo3(signature = (rgb=None))]
    fn py_new(rgb: Option<&Bound<'_, PyAny>>) -> PyResult<Color> {
        match rgb {
            None => Ok(Color { c: [0.0; 3] }),
            Some(r) => Ok(Color { c: parse3(r, "Color()")?.map(|x| x) }),
        }
    }
    fn __len__(&self) -> usize {
        3
    }
    /// `color[i]` or `color[a:b]` (a slice gives a tuple, like mathutils).
    fn __getitem__(&self, py: Python<'_>, idx: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        if let Ok(sl) = idx.cast::<PySlice>() {
            let ind = sl.indices(3)?;
            if ind.step != 1 {
                return Err(PyIndexError::new_err("slice steps not supported with color"));
            }
            let mut v = Vec::new();
            let mut k = ind.start;
            while k < ind.stop {
                v.push(self.c[k as usize] as f64);
                k += 1;
            }
            return Ok(PyTuple::new(py, v)?.into_any().unbind());
        }
        let i: isize = idx.extract().map_err(|_| PyTypeError::new_err(format!("color indices must be integers, not {}", type_name(idx))))?;
        let j = if i < 0 { i + 3 } else { i };
        if !(0..3).contains(&j) {
            return Err(PyIndexError::new_err("color[item]: array index out of range"));
        }
        Ok((self.c[j as usize] as f64).into_pyobject(py)?.into_any().unbind())
    }
    fn __setitem__(&mut self, idx: &Bound<'_, PyAny>, value: &Bound<'_, PyAny>) -> PyResult<()> {
        if let Ok(sl) = idx.cast::<PySlice>() {
            let ind = sl.indices(3)?;
            if ind.step != 1 {
                return Err(PyIndexError::new_err("slice steps not supported with color"));
            }
            let n = (ind.stop - ind.start).max(0) as usize;
            let vals = parse_n(value, n, "color[begin:end] = []")?;
            for (k, v) in vals.iter().enumerate() {
                self.c[ind.start as usize + k] = *v;
            }
            return Ok(());
        }
        let i: isize = idx.extract()?;
        let j = if i < 0 { i + 3 } else { i };
        if !(0..3).contains(&j) {
            return Err(PyIndexError::new_err("color[item] = x: array assignment index out of range"));
        }
        self.c[j as usize] = value.extract::<f64>()? as f32;
        Ok(())
    }
    fn __iter__(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let t = PyTuple::new(py, self.c.iter().map(|&x| x as f64))?;
        Ok(t.as_any().try_iter()?.into_any().unbind())
    }
    fn __repr__(&self, py: Python<'_>) -> String {
        format!("Color(({}))", self.c.iter().map(|&x| py_repr_float(py, x)).collect::<Vec<_>>().join(", "))
    }
    fn __str__(&self) -> String {
        format!("<Color (r={:.4}, g={:.4}, b={:.4})>", self.c[0], self.c[1], self.c[2])
    }
    fn __add__(&self, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let py = other.py();
        match other.cast::<Color>() {
            Ok(o) => {
                let o = o.borrow();
                Ok(Py::new(py, Color { c: [self.c[0] + o.c[0], self.c[1] + o.c[1], self.c[2] + o.c[2]] })?.into_any())
            }
            Err(_) => Ok(py.NotImplemented()),
        }
    }
    fn __sub__(&self, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let py = other.py();
        match other.cast::<Color>() {
            Ok(o) => {
                let o = o.borrow();
                Ok(Py::new(py, Color { c: [self.c[0] - o.c[0], self.c[1] - o.c[1], self.c[2] - o.c[2]] })?.into_any())
            }
            Err(_) => Ok(py.NotImplemented()),
        }
    }
    fn __iadd__(&mut self, other: PyRef<'_, Color>) {
        for i in 0..3 {
            self.c[i] += other.c[i];
        }
    }
    fn __isub__(&mut self, other: PyRef<'_, Color>) {
        for i in 0..3 {
            self.c[i] -= other.c[i];
        }
    }
    /// `color * float` (color * color is not supported, like mathutils).
    fn __mul__(&self, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let py = other.py();
        if other.cast::<Color>().is_ok() {
            return Err(PyTypeError::new_err("Color multiplication: not supported between 'Color' and 'Color' types"));
        }
        match other.extract::<f64>() {
            Ok(f) => {
                let f = f as f32;
                Ok(Py::new(py, Color { c: [self.c[0] * f, self.c[1] * f, self.c[2] * f] })?.into_any())
            }
            Err(_) => Ok(py.NotImplemented()),
        }
    }
    fn __rmul__(&self, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        self.__mul__(other)
    }
    fn __imul__(&mut self, other: f64) {
        let f = other as f32;
        for x in self.c.iter_mut() {
            *x *= f;
        }
    }
    fn __truediv__(&self, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let py = other.py();
        match other.extract::<f64>() {
            Ok(f) => {
                let f = f as f32;
                if f == 0.0 {
                    return Err(PyZeroDivisionError::new_err("Color division: divide by zero error"));
                }
                let f = 1.0f32 / f;
                Ok(Py::new(py, Color { c: [self.c[0] * f, self.c[1] * f, self.c[2] * f] })?.into_any())
            }
            Err(_) => Ok(py.NotImplemented()),
        }
    }
    fn __itruediv__(&mut self, other: f64) -> PyResult<()> {
        let f = other as f32;
        if f == 0.0 {
            return Err(PyZeroDivisionError::new_err("Color division: divide by zero error"));
        }
        let f = 1.0f32 / f;
        for x in self.c.iter_mut() {
            *x *= f;
        }
        Ok(())
    }
    fn __neg__(&self) -> Color {
        Color { c: [-self.c[0], -self.c[1], -self.c[2]] }
    }
    fn __richcmp__(&self, other: &Bound<'_, PyAny>, op: pyo3::basic::CompareOp) -> PyResult<Py<PyAny>> {
        let py = other.py();
        let eq = match other.cast::<Color>() {
            Ok(o) => vectors_equal(&self.c, &o.borrow().c),
            Err(_) => false,
        };
        match op {
            pyo3::basic::CompareOp::Eq => Ok(eq.into_pyobject(py)?.to_owned().into_any().unbind()),
            pyo3::basic::CompareOp::Ne => Ok((!eq).into_pyobject(py)?.to_owned().into_any().unbind()),
            _ => Ok(py.NotImplemented()),
        }
    }
    fn __copy__(&self) -> Color {
        Color { c: self.c }
    }
    fn __deepcopy__(&self, _memo: &Bound<'_, PyAny>) -> Color {
        Color { c: self.c }
    }
    #[getter]
    fn is_wrapped(&self) -> bool {
        false
    }
    #[setter]
    fn set_hsv(&mut self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        let h = parse_n(value, 3, "mathutils.Color.hsv = value")?;
        let c = |x: f32| x.clamp(0.0, 1.0);
        self.c = hsv_to_rgb(c(h[0]), c(h[1]), c(h[2]));
        Ok(())
    }
    #[getter]
    fn r(&self) -> f64 {
        self.c[0] as f64
    }
    #[setter]
    fn set_r(&mut self, v: f64) {
        self.c[0] = v as f32;
    }
    #[getter]
    fn g(&self) -> f64 {
        self.c[1] as f64
    }
    #[setter]
    fn set_g(&mut self, v: f64) {
        self.c[1] = v as f32;
    }
    #[getter]
    fn b(&self) -> f64 {
        self.c[2] as f64
    }
    #[setter]
    fn set_b(&mut self, v: f64) {
        self.c[2] = v as f32;
    }
    #[getter]
    fn h(&self) -> f64 {
        rgb_to_hsv(self.c[0], self.c[1], self.c[2])[0] as f64
    }
    #[setter]
    fn set_h(&mut self, v: f64) {
        let mut hsv = rgb_to_hsv(self.c[0], self.c[1], self.c[2]);
        hsv[0] = (v as f32).clamp(0.0, 1.0);
        self.c = hsv_to_rgb(hsv[0], hsv[1], hsv[2]);
    }
    #[getter]
    fn s(&self) -> f64 {
        rgb_to_hsv(self.c[0], self.c[1], self.c[2])[1] as f64
    }
    #[setter]
    fn set_s(&mut self, v: f64) {
        let mut hsv = rgb_to_hsv(self.c[0], self.c[1], self.c[2]);
        hsv[1] = (v as f32).clamp(0.0, 1.0);
        self.c = hsv_to_rgb(hsv[0], hsv[1], hsv[2]);
    }
    #[getter]
    fn v(&self) -> f64 {
        rgb_to_hsv(self.c[0], self.c[1], self.c[2])[2] as f64
    }
    #[setter]
    fn set_v(&mut self, v: f64) {
        let mut hsv = rgb_to_hsv(self.c[0], self.c[1], self.c[2]);
        hsv[2] = (v as f32).clamp(0.0, 1.0);
        self.c = hsv_to_rgb(hsv[0], hsv[1], hsv[2]);
    }
    #[getter]
    fn hsv(&self) -> (f64, f64, f64) {
        let h = rgb_to_hsv(self.c[0], self.c[1], self.c[2]);
        (h[0] as f64, h[1] as f64, h[2] as f64)
    }
    fn copy(&self) -> Color {
        Color { c: self.c }
    }
}

// ------------------------------------------------------------------------------------------------
// geometry
// ------------------------------------------------------------------------------------------------

fn opt_vec(py: Python<'_>, v: Option<[f32; 3]>) -> PyResult<Py<PyAny>> {
    match v {
        Some(v) => Ok(vec_obj(py, v.to_vec())?.into_any()),
        None => Ok(py.None()),
    }
}

/// `geometry.intersect_ray_tri(v1, v2, v3, ray, orig, clip=True)`: the hit point or None.
#[pyfunction]
#[pyo3(signature = (v1, v2, v3, ray, orig, clip=true))]
pub fn intersect_ray_tri(py: Python<'_>, v1: &Bound<'_, PyAny>, v2: &Bound<'_, PyAny>, v3: &Bound<'_, PyAny>, ray: &Bound<'_, PyAny>, orig: &Bound<'_, PyAny>, clip: bool) -> PyResult<Py<PyAny>> {
    let (a, b, c) = (parse3(v1, "v1")?, parse3(v2, "v2")?, parse3(v3, "v3")?);
    let (dir, o) = (parse3(ray, "ray")?, parse3(orig, "orig")?);
    let dir = normalize3(dir).0;
    let e1 = sub3(b, a);
    let e2 = sub3(c, a);
    let pvec = cross3(dir, e2);
    let det = dot3(e1, pvec);
    if det > -0.000001 && det < 0.000001 {
        return Ok(py.None());
    }
    let inv_det = 1.0 / det;
    let tvec = sub3(o, a);
    let u = dot3(tvec, pvec) * inv_det;
    if clip && !(0.0..=1.0).contains(&u) {
        return Ok(py.None());
    }
    let qvec = cross3(tvec, e1);
    let v = dot3(dir, qvec) * inv_det;
    if clip && (v < 0.0 || u + v > 1.0) {
        return Ok(py.None());
    }
    let t = dot3(e2, qvec) * inv_det;
    // The ray hit is behind the origin.
    if t < 0.0 {
        return Ok(py.None());
    }
    let p = [o[0] + dir[0] * t, o[1] + dir[1] * t, o[2] + dir[2] * t];
    opt_vec(py, Some(p))
}

/// `geometry.intersect_line_plane(line_a, line_b, plane_co, plane_no, no_flip=False)`.
#[pyfunction]
#[pyo3(signature = (line_a, line_b, plane_co, plane_no, no_flip=false))]
pub fn intersect_line_plane(py: Python<'_>, line_a: &Bound<'_, PyAny>, line_b: &Bound<'_, PyAny>, plane_co: &Bound<'_, PyAny>, plane_no: &Bound<'_, PyAny>, no_flip: bool) -> PyResult<Py<PyAny>> {
    let _ = no_flip;
    let (l1, l2) = (parse3(line_a, "line_a")?, parse3(line_b, "line_b")?);
    let (pco, pno) = (parse3(plane_co, "plane_co")?, parse3(plane_no, "plane_no")?);
    // isect_line_plane_v3
    let u = sub3(l2, l1);
    let dot = dot3(pno, u);
    if dot.abs() > f32::EPSILON {
        let h = sub3(l1, pco);
        let lambda = -dot3(pno, h) / dot;
        return opt_vec(py, Some([l1[0] + u[0] * lambda, l1[1] + u[1] * lambda, l1[2] + u[2] * lambda]));
    }
    Ok(py.None())
}

/// `geometry.intersect_point_line(pt, line_p1, line_p2)`: (closest point, factor).
#[pyfunction]
pub fn intersect_point_line(py: Python<'_>, pt: &Bound<'_, PyAny>, line_p1: &Bound<'_, PyAny>, line_p2: &Bound<'_, PyAny>) -> PyResult<(Py<PyAny>, f64)> {
    let p = parse_floats(pt)?;
    let size = p.len().clamp(2, 3);
    let mut p3 = [0f32; 3];
    p3[..size].copy_from_slice(&p[..size]);
    let a = parse_floats(line_p1)?;
    let b = parse_floats(line_p2)?;
    let mut a3 = [0f32; 3];
    let mut b3 = [0f32; 3];
    a3[..size.min(a.len())].copy_from_slice(&a[..size.min(a.len())]);
    b3[..size.min(b.len())].copy_from_slice(&b[..size.min(b.len())]);
    // closest_to_line_v3
    let u = sub3(b3, a3);
    let h = sub3(p3, a3);
    let lambda = dot3(u, h) / dot3(u, u);
    let cp = [a3[0] + u[0] * lambda, a3[1] + u[1] * lambda, a3[2] + u[2] * lambda];
    Ok((vec_obj(py, cp[..size].to_vec())?.into_any(), lambda as f64))
}

/// `geometry.closest_point_on_tri(pt, tri_p1, tri_p2, tri_p3)`.
#[pyfunction]
pub fn closest_point_on_tri(py: Python<'_>, pt: &Bound<'_, PyAny>, tri_p1: &Bound<'_, PyAny>, tri_p2: &Bound<'_, PyAny>, tri_p3: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    let p = parse3(pt, "pt")?;
    let (a, b, c) = (parse3(tri_p1, "tri_p1")?, parse3(tri_p2, "tri_p2")?, parse3(tri_p3, "tri_p3")?);
    // Blender closest_on_tri_to_point_v3 (float32).
    let q = hcsmith_core::kdopbvh::closest_on_tri_to_point_v3(&p, &a, &b, &c);
    Ok(vec_obj(py, q.to_vec())?.into_any())
}

/// `geometry.distance_point_to_plane(pt, plane_co, plane_no)`.
#[pyfunction]
pub fn distance_point_to_plane(pt: &Bound<'_, PyAny>, plane_co: &Bound<'_, PyAny>, plane_no: &Bound<'_, PyAny>) -> PyResult<f64> {
    let p = parse3(pt, "pt")?;
    let co = parse3(plane_co, "plane_co")?;
    let no = parse3(plane_no, "plane_no")?;
    // plane_from_point_normal_v3 + dist_signed_to_plane_v3
    let plane_d = -dot3(no, co);
    let len_sq = dot3(no, no);
    let side = dot3(no, p) + plane_d;
    let fac = side / len_sq;
    Ok((len_sq.sqrt() * fac) as f64)
}

/// `geometry.normal(*vectors)`: the normal of a triangle, quad or polygon.
#[pyfunction]
#[pyo3(signature = (*vectors))]
pub fn normal(py: Python<'_>, vectors: &Bound<'_, PyTuple>) -> PyResult<Py<PyAny>> {
    let items: Vec<Bound<'_, PyAny>> = if vectors.len() == 1 { vectors.get_item(0)?.try_iter()?.collect::<PyResult<_>>()? } else { vectors.iter().collect() };
    let pts: Vec<[f32; 3]> = items.iter().map(|v| parse3(v, "normal(vectors)")).collect::<PyResult<_>>()?;
    if pts.len() < 3 {
        return Err(PyValueError::new_err("Expected 3 or more vectors"));
    }
    // Blender normal_poly_v3 for all sizes: Newell from the last corner, then normalize_v3.
    let mut n = [0f32; 3];
    let mut prev = pts[pts.len() - 1];
    for &c in &pts {
        hcsmith_core::topomesh::add_newell(&mut n, prev, c);
        prev = c;
    }
    Ok(vec_obj(py, hcsmith_core::topomesh::normalize3(n).to_vec())?.into_any())
}

/// `geometry.area_tri(v1, v2, v3)` (2D or 3D).
#[pyfunction]
pub fn area_tri(v1: &Bound<'_, PyAny>, v2: &Bound<'_, PyAny>, v3: &Bound<'_, PyAny>) -> PyResult<f64> {
    let a = parse_floats(v1)?;
    let b = parse_floats(v2)?;
    let c = parse_floats(v3)?;
    if a.len() == 2 {
        // area_tri_v2: fabs(cross_tri_v2)*0.5
        let cr = (a[0] - b[0]) * (b[1] - c[1]) + (a[1] - b[1]) * (c[0] - b[0]);
        return Ok((0.5 * cr.abs()) as f64);
    }
    Ok(hcsmith_core::topomesh::area_tri([a[0], a[1], a[2]], [b[0], b[1], b[2]], [c[0], c[1], c[2]]) as f64)
}

/// Blender `transform_point_by_tri_v3(pt_tar, pt_src, tri_tar, tri_src)` (float32).
pub fn transform_point_by_tri_v3(pt_src: [f32; 3], tar: &[[f32; 3]; 3], src: &[[f32; 3]; 3]) -> [f32; 3] {
    let no_tar = hcsmith_core::topomesh::normal_tri(tar[0], tar[1], tar[2]);
    let no_src = hcsmith_core::topomesh::normal_tri(src[0], src[1], src[2]);
    // axis_dominant_v3_to_m3: rows are the ortho basis and the normal (transposed).
    let (b0, b1) = hcsmith_core::polyfill::ortho_basis_v3v3_v3(no_src);
    let m = [[b0[0], b1[0], no_src[0]], [b0[1], b1[1], no_src[1]], [b0[2], b1[2], no_src[2]]];
    let mul = |a: [f32; 3]| {
        [m[0][0] * a[0] + m[1][0] * a[1] + m[2][0] * a[2], m[0][1] * a[0] + m[1][1] * a[1] + m[2][1] * a[2], m[0][2] * a[0] + m[1][2] * a[1] + m[2][2] * a[2]]
    };
    let pt = mul(pt_src);
    let t = [mul(src[0]), mul(src[1]), mul(src[2])];
    // barycentric_weights_v2
    let cross_tri_v2 = |v1: [f32; 3], v2: [f32; 3], v3: [f32; 3]| (v1[0] - v2[0]) * (v2[1] - v3[1]) + (v1[1] - v2[1]) * (v3[0] - v2[0]);
    let mut w = [cross_tri_v2(t[1], t[2], pt), cross_tri_v2(t[2], t[0], pt), cross_tri_v2(t[0], t[1], pt)];
    let wtot = w[0] + w[1] + w[2];
    let f = 1.0f32 / wtot;
    w = [w[0] * f, w[1] * f, w[2] * f];
    if !(w[0].is_finite() && w[1].is_finite() && w[2].is_finite()) {
        w = [1.0f32 / 3.0; 3];
    }
    // interp_v3_v3v3v3
    let mut r = [0f32; 3];
    for i in 0..3 {
        r[i] = tar[0][i] * w[0] + tar[1][i] * w[1] + tar[2][i] * w[2];
    }
    let area_tar = hcsmith_core::topomesh::area_tri(tar[0], tar[1], tar[2]).sqrt();
    let area_src = (0.5f32 * cross_tri_v2(t[0], t[1], t[2])).abs().sqrt();
    let z_ofs_src = pt[2] - t[0][2];
    let f = (z_ofs_src / area_src) * area_tar;
    [r[0] + no_tar[0] * f, r[1] + no_tar[1] * f, r[2] + no_tar[2] * f]
}

/// `geometry.barycentric_transform(point, tri_a1, tri_a2, tri_a3, tri_b1, tri_b2, tri_b3)`.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn barycentric_transform(py: Python<'_>, point: &Bound<'_, PyAny>, tri_a1: &Bound<'_, PyAny>, tri_a2: &Bound<'_, PyAny>, tri_a3: &Bound<'_, PyAny>, tri_b1: &Bound<'_, PyAny>, tri_b2: &Bound<'_, PyAny>, tri_b3: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    let p = parse3(point, "point")?;
    let s = [parse3(tri_a1, "a1")?, parse3(tri_a2, "a2")?, parse3(tri_a3, "a3")?];
    let t = [parse3(tri_b1, "b1")?, parse3(tri_b2, "b2")?, parse3(tri_b3, "b3")?];
    let r = transform_point_by_tri_v3(p, &t, &s);
    Ok(vec_obj(py, r.to_vec())?.into_any())
}

/// `geometry.intersect_line_line(v1, v2, v3, v4)`: the two closest points, or None.
#[pyfunction]
pub fn intersect_line_line(py: Python<'_>, v1: &Bound<'_, PyAny>, v2: &Bound<'_, PyAny>, v3: &Bound<'_, PyAny>, v4: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    let a = parse_floats(v1)?;
    let size = a.len().clamp(2, 3);
    let get = |o: &Bound<'_, PyAny>| -> PyResult<[f32; 3]> {
        let v = parse_floats(o)?;
        let mut r = [0f32; 3];
        for i in 0..size.min(v.len()) {
            r[i] = v[i];
        }
        Ok(r)
    };
    let (p1, p2, p3, p4) = (get(v1)?, get(v2)?, get(v3)?, get(v4)?);
    // isect_line_line_epsilon_v3
    let a = sub3(p2, p1);
    let b = sub3(p4, p3);
    let c = sub3(p3, p1);
    let ab = cross3(a, b);
    let d = dot3(c, ab);
    let div = dot3(ab, ab);
    if div == 0.0 {
        return Ok(py.None());
    }
    let epsilon = 0.000001f32;
    let (i1, i2);
    if d.abs() <= epsilon {
        // coplanar
        let cb = cross3(c, b);
        let f = dot3(cb, ab) / div;
        let r = [p1[0] + a[0] * f, p1[1] + a[1] * f, p1[2] + a[2] * f];
        i1 = r;
        i2 = r;
    } else {
        // Offset the second line onto the plane of the first (project_v3_v3v3 on n = a x b).
        let n = cross3(a, b);
        let t0 = sub3(p1, p3);
        let t = if n == [0.0; 3] {
            [0.0; 3]
        } else {
            let mul = dot3(t0, n) / dot3(n, n);
            [n[0] * mul, n[1] * mul, n[2] * mul]
        };
        let v3t = [p3[0] + t[0], p3[1] + t[1], p3[2] + t[2]];
        let v4t = [p4[0] + t[0], p4[1] + t[1], p4[2] + t[2]];
        let c = sub3(v3t, p1);
        let a = sub3(p2, p1);
        let b = sub3(v4t, v3t);
        let ab = cross3(a, b);
        let cb = cross3(c, b);
        let f = dot3(cb, ab) / dot3(ab, ab);
        let r1 = [p1[0] + a[0] * f, p1[1] + a[1] * f, p1[2] + a[2] * f];
        i1 = r1;
        i2 = sub3(r1, t);
    }
    let t = PyTuple::new(py, [vec_obj(py, i1[..size].to_vec())?.into_any(), vec_obj(py, i2[..size].to_vec())?.into_any()])?;
    Ok(t.into_any().unbind())
}

/// `geometry.intersect_point_tri(pt, tri_p1, tri_p2, tri_p3)`: the point projected on the
/// triangle when it is inside, else None.
#[pyfunction]
pub fn intersect_point_tri(py: Python<'_>, pt: &Bound<'_, PyAny>, tri_p1: &Bound<'_, PyAny>, tri_p2: &Bound<'_, PyAny>, tri_p3: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    let p = parse3(pt, "pt")?;
    let (a, b, c) = (parse3(tri_p1, "tri_p1")?, parse3(tri_p2, "tri_p2")?, parse3(tri_p3, "tri_p3")?);
    // Blender isect_point_tri_v3: isect_point_tri_prism_v3, then closest_to_plane_v3.
    fn in_slice(p: [f32; 3], v1: [f32; 3], l1: [f32; 3], l2: [f32; 3]) -> bool {
        // closest_to_line_v3 (closest_to_ray_v3).
        let u = sub3(l2, l1);
        let cp = if u == [0.0; 3] {
            l1
        } else {
            let h = sub3(v1, l1);
            let lambda = dot3(u, h) / dot3(u, u);
            [l1[0] + u[0] * lambda, l1[1] + u[1] * lambda, l1[2] + u[2] * lambda]
        };
        let q = sub3(cp, v1);
        let q_sq = dot3(q, q);
        if q_sq == 0.0 {
            return false;
        }
        let rp = sub3(p, v1);
        let h = dot3(q, rp) / q_sq;
        (0.0..=1.0).contains(&h)
    }
    if !(in_slice(p, a, b, c) && in_slice(p, b, c, a) && in_slice(p, c, a, b)) {
        return Ok(py.None());
    }
    // cross_tri_v3
    let n1 = sub3(a, b);
    let n2 = sub3(b, c);
    let no = [n1[1] * n2[2] - n1[2] * n2[1], n1[2] * n2[0] - n1[0] * n2[2], n1[0] * n2[1] - n1[1] * n2[0]];
    let plane_d = -dot3(no, a);
    let len_sq = dot3(no, no);
    let side = dot3(p, no) + plane_d;
    let f = -side / len_sq;
    opt_vec(py, Some([p[0] + no[0] * f, p[1] + no[1] * f, p[2] + no[2] * f]))
}

/// `geometry.tessellate_polygon(polylines)`: triangles (index triples) of polylines.
/// Port of Blender's scan-fill path (`BKE_displist_fill` with `CU_FILL_SOLVER_SWEEP_LINE`), see
/// `scanfill.rs`. The triangle order and the vertex indices are the same as in Blender.
#[pyfunction]
pub fn tessellate_polygon(py: Python<'_>, veclist_list: &Bound<'_, PyAny>) -> PyResult<Py<PyList>> {
    if veclist_list.cast::<pyo3::types::PySequence>().is_err() {
        return Err(PyTypeError::new_err("expected a sequence of poly lines"));
    }
    let mut lines: Vec<Vec<[f32; 3]>> = Vec::new();
    let mut is_2d = true;
    for poly in veclist_list.try_iter()? {
        let poly = poly?;
        if poly.cast::<pyo3::types::PySequence>().is_err() {
            return Err(PyTypeError::new_err("One or more of the polylines is not a sequence of mathutils.Vector's"));
        }
        let mut line = Vec::new();
        for v in poly.try_iter()? {
            let v = parse_floats(&v?)?;
            if v.len() < 2 {
                return Err(PyValueError::new_err(format!(
                    "tessellate_polygon: parse coord: sequence size is {}, expected [2 - 3]",
                    v.len()
                )));
            }
            if v.len() >= 3 {
                is_2d = false;
                line.push([v[0], v[1], v[2]]);
            } else {
                line.push([v[0], v[1], 0.0]);
            }
        }
        lines.push(line);
    }
    let out = PyList::empty(py);
    for t in scanfill::tessellate_polylines(&lines, is_2d) {
        out.append(PyTuple::new(py, [t[0] as i32, t[1] as i32, t[2] as i32])?)?;
    }
    Ok(out.unbind())
}

/// `geometry.delaunay_2d_cdt(vert_coords, edges, faces, output_type, epsilon, need_ids=True)`:
/// the port of Blender `delaunay_2d_calc` (crates/hcsmith-core/src/delaunay.rs). Returns
/// `(vert_coords, edges, faces, orig_verts, orig_edges, orig_faces)`. `output_type` is the Blender
/// 5.2 `CDT_output_type` (0 FULL ... 7 VALID_BMESH_HOLES_NONZERO).
#[pyfunction]
#[pyo3(signature = (vert_coords, edges, faces, output_type, epsilon, need_ids=true))]
pub fn delaunay_2d_cdt(
    py: Python<'_>,
    vert_coords: &Bound<'_, PyAny>,
    edges: &Bound<'_, PyAny>,
    faces: &Bound<'_, PyAny>,
    output_type: i32,
    epsilon: f64,
    need_ids: bool,
) -> PyResult<Py<PyTuple>> {
    let prefix = "delaunay_2d_cdt";
    let mut verts: Vec<[f32; 2]> = Vec::new();
    for v in vert_coords.try_iter()? {
        let v = parse_floats(&v?)?;
        if v.len() != 2 {
            return Err(PyValueError::new_err(format!("{prefix}: sequence size is {}, expected 2", v.len())));
        }
        verts.push([v[0], v[1]]);
    }
    let mut in_edges: Vec<(i32, i32)> = Vec::new();
    for e in edges.try_iter()? {
        let e: Vec<i32> = e?.extract()?;
        if e.len() != 2 {
            return Err(PyValueError::new_err(format!("{prefix}: sequence size is {}, expected 2", e.len())));
        }
        in_edges.push((e[0], e[1]));
    }
    let mut in_faces: Vec<Vec<i32>> = Vec::new();
    for f in faces.try_iter()? {
        let f = f?;
        if f.cast::<pyo3::types::PySequence>().is_err() {
            return Err(PyValueError::new_err(format!("{prefix}: sequence expected to have subsequences")));
        }
        in_faces.push(f.extract()?);
    }
    let out = hcsmith_core::delaunay::delaunay_2d_cdt(&verts, &in_edges, &in_faces, output_type, epsilon as f32, need_ids);
    let vlist = PyList::empty(py);
    for v in &out.vert_coords {
        vlist.append(vec_obj(py, v.to_vec())?)?;
    }
    let elist = PyList::empty(py);
    for e in &out.edges {
        elist.append(PyTuple::new(py, [e.0 as i64, e.1 as i64])?)?;
    }
    let lol_i = |v: &Vec<Vec<i32>>| -> PyResult<Py<PyList>> {
        let l = PyList::empty(py);
        for x in v {
            l.append(PyList::new(py, x.iter().map(|&i| i as i64))?)?;
        }
        Ok(l.unbind())
    };
    let lol_u = |v: &Vec<Vec<u32>>| -> PyResult<Py<PyList>> {
        let l = PyList::empty(py);
        for x in v {
            l.append(PyList::new(py, x.iter().map(|&i| i as i64))?)?;
        }
        Ok(l.unbind())
    };
    let t = PyTuple::new(
        py,
        [
            vlist.into_any().unbind(),
            elist.into_any().unbind(),
            lol_i(&out.faces)?.into_any(),
            lol_u(&out.orig_verts)?.into_any(),
            lol_u(&out.orig_edges)?.into_any(),
            lol_u(&out.orig_faces)?.into_any(),
        ],
    )?;
    Ok(t.unbind())
}

/// `geometry.convex_hull_2d(points)`: indices of the hull points (counter-clockwise).
#[pyfunction]
pub fn convex_hull_2d(points: &Bound<'_, PyAny>) -> PyResult<Vec<usize>> {
    let mut pts: Vec<(f32, f32, usize)> = Vec::new();
    for (i, p) in points.try_iter()?.enumerate() {
        let v = parse_floats(&p?)?;
        pts.push((v[0], v[1], i));
    }
    if pts.len() < 3 {
        return Ok(pts.iter().map(|p| p.2).collect());
    }
    pts.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap().then(a.1.partial_cmp(&b.1).unwrap()));
    let cross = |o: (f32, f32, usize), a: (f32, f32, usize), b: (f32, f32, usize)| (a.0 - o.0) * (b.1 - o.1) - (a.1 - o.1) * (b.0 - o.0);
    let mut lower: Vec<(f32, f32, usize)> = Vec::new();
    for &p in &pts {
        while lower.len() >= 2 && cross(lower[lower.len() - 2], lower[lower.len() - 1], p) <= 0.0 {
            lower.pop();
        }
        lower.push(p);
    }
    let mut upper: Vec<(f32, f32, usize)> = Vec::new();
    for &p in pts.iter().rev() {
        while upper.len() >= 2 && cross(upper[upper.len() - 2], upper[upper.len() - 1], p) <= 0.0 {
            upper.pop();
        }
        upper.push(p);
    }
    lower.pop();
    upper.pop();
    Ok(lower.into_iter().chain(upper).map(|p| p.2).collect())
}

/// `geometry.intersect_line_sphere(line_a, line_b, sphere_co, sphere_radius, clip=True)`.
#[pyfunction]
#[pyo3(signature = (line_a, line_b, sphere_co, sphere_radius, clip=true))]
pub fn intersect_line_sphere(py: Python<'_>, line_a: &Bound<'_, PyAny>, line_b: &Bound<'_, PyAny>, sphere_co: &Bound<'_, PyAny>, sphere_radius: f64, clip: bool) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
    let (l1, l2, sp) = (parse3(line_a, "line_a")?, parse3(line_b, "line_b")?, parse3(sphere_co, "sphere_co")?);
    let r = sphere_radius as f32;
    let ldir = sub3(l2, l1);
    let a = dot3(ldir, ldir);
    let b = 2.0 * (ldir[0] * (l1[0] - sp[0]) + ldir[1] * (l1[1] - sp[1]) + ldir[2] * (l1[2] - sp[2]));
    let c = dot3(sp, sp) + dot3(l1, l1) - (2.0 * dot3(sp, l1)) - r * r;
    let i = b * b - 4.0 * a * c;
    let none = || -> PyResult<(Py<PyAny>, Py<PyAny>)> { Ok((py.None(), py.None())) };
    if i < 0.0 || a == 0.0 {
        return none();
    }
    let at = |mu: f32| [l1[0] + ldir[0] * mu, l1[1] + ldir[1] * mu, l1[2] + ldir[2] * mu];
    let ok = |mu: f32| !clip || (0.0..=1.0).contains(&mu);
    if i == 0.0 {
        let mu = -b / (2.0 * a);
        let p = if ok(mu) { opt_vec(py, Some(at(mu)))? } else { py.None() };
        return Ok((p, py.None()));
    }
    let isq = i.sqrt();
    let mu1 = (-b + isq) / (2.0 * a);
    let mu2 = (-b - isq) / (2.0 * a);
    let p1 = if ok(mu1) { opt_vec(py, Some(at(mu1)))? } else { py.None() };
    let p2 = if ok(mu2) { opt_vec(py, Some(at(mu2)))? } else { py.None() };
    Ok((p1, p2))
}

/// `mathutils.interpolate`-free helper: `geometry.interpolate_bezier(knot1, handle1, handle2, knot2, resolution)`.
#[pyfunction]
pub fn interpolate_bezier(py: Python<'_>, knot1: &Bound<'_, PyAny>, handle1: &Bound<'_, PyAny>, handle2: &Bound<'_, PyAny>, knot2: &Bound<'_, PyAny>, resolution: usize) -> PyResult<Py<PyList>> {
    let p: Vec<Vec<f32>> = [knot1, handle1, handle2, knot2].iter().map(|o| parse_floats(o)).collect::<PyResult<_>>()?;
    let dims = p.iter().map(|v| v.len()).max().unwrap_or(3);
    let out = PyList::empty(py);
    if resolution < 2 {
        return Err(PyValueError::new_err("resolution must be 2 or more"));
    }
    // BKE_curve_forward_diff_bezier per axis (float)
    let mut coords = vec![vec![0f32; dims]; resolution];
    for d in 0..dims {
        let q0 = *p[0].get(d).unwrap_or(&0.0);
        let q1 = *p[1].get(d).unwrap_or(&0.0);
        let q2 = *p[2].get(d).unwrap_or(&0.0);
        let q3 = *p[3].get(d).unwrap_or(&0.0);
        let it = resolution - 1;
        let f = it as f32;
        let rt0 = q0;
        let rt1 = 3.0 * (q1 - q0) / f;
        let f2 = f * f;
        let rt2 = 3.0 * (q0 - 2.0 * q1 + q2) / f2;
        let f3 = f * f * f;
        let rt3 = (q3 - q0 + 3.0 * (q1 - q2)) / f3;
        let mut q0 = rt0;
        let mut q1 = rt1 + rt2 + rt3;
        let mut q2 = 2.0 * rt2 + 6.0 * rt3;
        let q3 = 6.0 * rt3;
        for a in 0..=it {
            coords[a][d] = q0;
            q0 += q1;
            q1 += q2;
            q2 += q3;
        }
    }
    for c in coords {
        out.append(vec_obj(py, c)?)?;
    }
    Ok(out.unbind())
}

/// Blender `interp_weights_poly_v3` (mean value weights, float32).
pub fn interp_weights_poly_v3(v: &[[f32; 3]], co: [f32; 3]) -> Vec<f32> {
    let n = v.len();
    let mut w = vec![0f32; n];
    let mut max_value = 0f32;
    for p in v {
        for k in 0..3 {
            let d = (p[k] - co[k]).abs();
            // max_ff(a, b) = (a > b) ? a : b
            max_value = if max_value > d { max_value } else { d };
        }
    }
    let eps = 16.0f32 * f32::EPSILON * max_value;
    let eps_sq = eps * eps;
    let dir = |a: [f32; 3]| {
        let d = sub3(a, co);
        (d, len3(d))
    };
    let half_tan = |c: &([f32; 3], f32), nx: &([f32; 3], f32)| -> f32 {
        let area = len3(cross3(c.0, nx.0));
        if area != 0.0 {
            let dot = dot3(c.0, nx.0);
            let len = c.1 * nx.1;
            let r = (len - dot) / area;
            if r.is_finite() {
                return r;
            }
        }
        0.0
    };
    let dist_sq_seg = |p: [f32; 3], l1: [f32; 3], l2: [f32; 3]| -> f32 {
        // closest_to_line_segment_v3 (closest_to_ray_v3), len_squared_v3v3
        let u = sub3(l2, l1);
        let closest = if u == [0.0; 3] {
            l1
        } else {
            let h = sub3(p, l1);
            let lambda = dot3(u, h) / dot3(u, u);
            if lambda <= 0.0 {
                l1
            } else if lambda >= 1.0 {
                l2
            } else {
                [l1[0] + u[0] * lambda, l1[1] + u[1] * lambda, l1[2] + u[2] * lambda]
            }
        };
        let d = sub3(closest, p);
        dot3(d, d)
    };
    let mut i_curr = n - 1;
    let mut i_next = 0usize;
    let mut d_curr;
    let mut d_next = dir(v[i_curr]);
    {
        let d_prev = dir(v[(n + n - 2) % n]);
        d_curr = d_prev;
    }
    let mut ht_prev = half_tan(&d_curr, &d_next);
    let mut totweight = 0f32;
    let mut ix_flag = 0;
    while i_next < n {
        if d_next.1 < eps {
            ix_flag = 1;
            break;
        }
        if dist_sq_seg(co, v[i_curr], v[i_next]) < eps_sq {
            ix_flag = 2;
            break;
        }
        d_curr = d_next;
        d_next = dir(v[i_next]);
        let ht = half_tan(&d_curr, &d_next);
        w[i_curr] = (ht_prev + ht) / d_curr.1;
        totweight += w[i_curr];
        i_curr = i_next;
        i_next += 1;
        ht_prev = ht;
    }
    if ix_flag != 0 {
        w.iter_mut().for_each(|x| *x = 0.0);
        if ix_flag == 1 {
            w[i_curr] = 1.0;
        } else {
            // line_point_factor_v3
            let (l1, l2) = (v[i_curr], v[i_next]);
            let u = sub3(l2, l1);
            let h = sub3(co, l1);
            let dot = dot3(u, u);
            let fac = if dot > 0.0 { dot3(u, h) / dot } else { 0.0 };
            let fac = fac.clamp(0.0, 1.0);
            w[i_curr] = 1.0 - fac;
            w[i_next] = fac;
        }
    } else if totweight != 0.0 {
        for x in w.iter_mut() {
            *x /= totweight;
        }
    }
    w
}

/// `mathutils.interpolate.poly_3d_calc(veclist, pt)`: mean value weights of `pt` for the polygon.
#[pyfunction]
pub fn poly_3d_calc(veclist: &Bound<'_, PyAny>, pt: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
    let p = parse_floats(pt)?;
    if !(2..=3).contains(&p.len()) {
        return Err(PyValueError::new_err("pt must be a 2-3 dimensional vector"));
    }
    let co = [p[0], p[1], *p.get(2).unwrap_or(&0.0)];
    let mut vecs = Vec::new();
    for v in veclist.try_iter()? {
        vecs.push(parse3(&v?, "poly_3d_calc")?);
    }
    if vecs.is_empty() {
        return Ok(Vec::new());
    }
    Ok(interp_weights_poly_v3(&vecs, co).into_iter().map(|x| x as f64).collect())
}

/// Make a wrapped math value: `kind` is "Vector", "Quaternion", "Euler" or "Matrix" (4x4);
/// reads and writes go through `owner._hcs_get(key)` and `owner._hcs_set(key, values)`.
#[pyfunction]
#[pyo3(signature = (kind, owner, key, values, order=None))]
pub fn _wrapped(py: Python<'_>, kind: &str, owner: Py<PyAny>, key: &str, values: Vec<f64>, order: Option<&str>) -> PyResult<Py<PyAny>> {
    let v: Vec<f32> = values.into_iter().map(|x| x as f32).collect();
    let own = Owner::new(owner, key);
    Ok(match kind {
        "Vector" => Py::new(py, Vector::wrapped(v, own))?.into_any(),
        "Quaternion" if v.len() == 4 => Py::new(py, Quaternion { q: [v[0], v[1], v[2], v[3]], owner: Some(own) })?.into_any(),
        "Euler" if v.len() == 3 => Py::new(py, Euler { e: [v[0], v[1], v[2]], order: order_index(order.unwrap_or("XYZ"))?, owner: Some(own) })?.into_any(),
        "Matrix" if v.len() == 16 => Py::new(py, Matrix { m: v, rows: 4, cols: 4, owner: Some(own), frozen: false })?.into_any(),
        _ => return Err(PyValueError::new_err(format!("_wrapped: bad kind {kind} or size {}", v.len()))),
    })
}

/// Register `hcsmith.math` and `hcsmith.math.geometry`.
pub fn register(py: Python<'_>, parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let m = PyModule::new(py, "math")?;
    m.add("__doc__", "hcsmith.math: mathutils classes (Vector, Matrix, Quaternion, Euler, Color) and geometry, float32 like Blender.")?;
    m.add_class::<Vector>()?;
    m.add_class::<Matrix>()?;
    m.add_class::<Quaternion>()?;
    m.add_class::<Euler>()?;
    m.add_class::<Color>()?;
    m.add_function(wrap_pyfunction!(_wrapped, &m)?)?;
    m.add_function(wrap_pyfunction!(_object_apply_mat4, &m)?)?;
    m.add_function(wrap_pyfunction!(_object_to_mat4, &m)?)?;
    m.add_function(wrap_pyfunction!(_mul_m4_m4m4, &m)?)?;
    m.add("__name__", "hcsmith.math")?;
    let g = PyModule::new(py, "geometry")?;
    g.add("__doc__", "hcsmith.math.geometry: mathutils.geometry functions.")?;
    g.add("__name__", "hcsmith.math.geometry")?;
    g.add_function(wrap_pyfunction!(intersect_ray_tri, &g)?)?;
    g.add_function(wrap_pyfunction!(intersect_line_plane, &g)?)?;
    g.add_function(wrap_pyfunction!(intersect_point_line, &g)?)?;
    g.add_function(wrap_pyfunction!(intersect_line_line, &g)?)?;
    g.add_function(wrap_pyfunction!(intersect_point_tri, &g)?)?;
    g.add_function(wrap_pyfunction!(intersect_line_sphere, &g)?)?;
    g.add_function(wrap_pyfunction!(closest_point_on_tri, &g)?)?;
    g.add_function(wrap_pyfunction!(distance_point_to_plane, &g)?)?;
    g.add_function(wrap_pyfunction!(normal, &g)?)?;
    g.add_function(wrap_pyfunction!(area_tri, &g)?)?;
    g.add_function(wrap_pyfunction!(barycentric_transform, &g)?)?;
    g.add_function(wrap_pyfunction!(tessellate_polygon, &g)?)?;
    g.add_function(wrap_pyfunction!(delaunay_2d_cdt, &g)?)?;
    g.add_function(wrap_pyfunction!(convex_hull_2d, &g)?)?;
    g.add_function(wrap_pyfunction!(interpolate_bezier, &g)?)?;
    m.add_submodule(&g)?;
    let ip = PyModule::new(py, "interpolate")?;
    ip.add("__doc__", "hcsmith.math.interpolate: mathutils.interpolate functions.")?;
    ip.add("__name__", "hcsmith.math.interpolate")?;
    ip.add_function(wrap_pyfunction!(poly_3d_calc, &ip)?)?;
    m.add_submodule(&ip)?;
    noise::register(py, &m)?;
    crate::spatial::register(py, &m)?;
    parent.add_submodule(&m)?;
    let sys = py.import("sys")?;
    let modules = sys.getattr("modules")?;
    modules.set_item("hcsmith.math", &m)?;
    modules.set_item("hcsmith.math.geometry", &g)?;
    modules.set_item("hcsmith.math.interpolate", &ip)?;
    Ok(())
}
