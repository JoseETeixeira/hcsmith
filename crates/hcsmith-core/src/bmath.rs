//! Blender float rotation and object transform math (blenlib `math_rotation_c.cc`,
//! `math_matrix_c.cc` and blenkernel `object.cc`), with the same operation order.
//!
//! Matrices are `m[col][row]` like Blender `float[3][3]`. Rotation modes are the Blender
//! `rotmode` values: 0 quaternion, 1..6 Euler XYZ, XZY, YXZ, YZX, ZXY, ZYX, -1 axis angle.

pub type M3 = [[f32; 3]; 3];
pub type M4 = [[f32; 4]; 4];

const EULER_HYPOT_EPSILON: f32 = 0.0000375;
/// (axis i, j, k, parity) of each Euler order.
const ROT_ORDERS: [([usize; 3], bool); 6] = [([0, 1, 2], false), ([0, 2, 1], true), ([1, 0, 2], true), ([1, 2, 0], false), ([2, 0, 1], false), ([2, 1, 0], true)];

/// The Blender `rotmode` of a rotation mode name.
pub fn rotmode_from_name(s: &str) -> Option<i32> {
    Some(match s {
        "QUATERNION" => 0,
        "XYZ" => 1,
        "XZY" => 2,
        "YXZ" => 3,
        "YZX" => 4,
        "ZXY" => 5,
        "ZYX" => 6,
        "AXIS_ANGLE" => -1,
        _ => return None,
    })
}

fn order_info(order: i32) -> ([usize; 3], bool) {
    if order < 1 {
        ROT_ORDERS[0]
    } else if order < 6 {
        ROT_ORDERS[(order - 1) as usize]
    } else {
        ROT_ORDERS[5]
    }
}

pub fn eulo_to_mat3(e: [f32; 3], order: i32) -> M3 {
    let ([i, j, k], parity) = order_info(order);
    let (ti, tj, th) = if parity { (-(e[i] as f64), -(e[j] as f64), -(e[k] as f64)) } else { (e[i] as f64, e[j] as f64, e[k] as f64) };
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

pub fn eulo_to_quat(e: [f32; 3], order: i32) -> [f32; 4] {
    let ([i, j, k], parity) = order_info(order);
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

/// `quat_to_mat3` (double inside).
pub fn quat_to_mat3(q: [f32; 4]) -> M3 {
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

fn dot_qtqt(a: [f32; 4], b: [f32; 4]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]
}

pub fn normalize_qt(q: [f32; 4]) -> [f32; 4] {
    let len = dot_qtqt(q, q).sqrt();
    if len != 0.0 {
        let f = 1.0 / len;
        [q[0] * f, q[1] * f, q[2] * f, q[3] * f]
    } else {
        [0.0, 1.0, 0.0, 0.0]
    }
}

pub fn mul_qt_qtqt(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    let t0 = a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3];
    let t1 = a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2];
    let t2 = a[0] * b[2] + a[2] * b[0] + a[3] * b[1] - a[1] * b[3];
    let t3 = a[0] * b[3] + a[3] * b[0] + a[1] * b[2] - a[2] * b[1];
    [t0, t1, t2, t3]
}

/// `mul_m3_m3m3(R, A, B)`: R = A * B.
pub fn mul_m3_m3m3(a: &M3, b: &M3) -> M3 {
    let mut r = [[0f32; 3]; 3];
    for c in 0..3 {
        for row in 0..3 {
            r[c][row] = b[c][0] * a[0][row] + b[c][1] * a[1][row] + b[c][2] * a[2][row];
        }
    }
    r
}

pub fn determinant_m3(m: &M3) -> f32 {
    m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[1][0] * (m[0][1] * m[2][2] - m[0][2] * m[2][1]) + m[2][0] * (m[0][1] * m[1][2] - m[0][2] * m[1][1])
}

fn mat3_normalized_to_quat_fast(m: &M3) -> [f32; 4] {
    let mut q = [0f32; 4];
    if m[2][2] < 0.0 {
        if m[0][0] > m[1][1] {
            let trace = 1.0 + m[0][0] - m[1][1] - m[2][2];
            let mut s = 2.0 * trace.sqrt();
            if m[1][2] < m[2][1] {
                s = -s;
            }
            q[1] = 0.25 * s;
            s = 1.0 / s;
            q[0] = (m[1][2] - m[2][1]) * s;
            q[2] = (m[0][1] + m[1][0]) * s;
            q[3] = (m[2][0] + m[0][2]) * s;
            if trace == 1.0 && q[0] == 0.0 && q[2] == 0.0 && q[3] == 0.0 {
                q[1] = 1.0;
            }
        } else {
            let trace = 1.0 - m[0][0] + m[1][1] - m[2][2];
            let mut s = 2.0 * trace.sqrt();
            if m[2][0] < m[0][2] {
                s = -s;
            }
            q[2] = 0.25 * s;
            s = 1.0 / s;
            q[0] = (m[2][0] - m[0][2]) * s;
            q[1] = (m[0][1] + m[1][0]) * s;
            q[3] = (m[1][2] + m[2][1]) * s;
            if trace == 1.0 && q[0] == 0.0 && q[1] == 0.0 && q[3] == 0.0 {
                q[2] = 1.0;
            }
        }
    } else if m[0][0] < -m[1][1] {
        let trace = 1.0 - m[0][0] - m[1][1] + m[2][2];
        let mut s = 2.0 * trace.sqrt();
        if m[0][1] < m[1][0] {
            s = -s;
        }
        q[3] = 0.25 * s;
        s = 1.0 / s;
        q[0] = (m[0][1] - m[1][0]) * s;
        q[1] = (m[2][0] + m[0][2]) * s;
        q[2] = (m[1][2] + m[2][1]) * s;
        if trace == 1.0 && q[0] == 0.0 && q[1] == 0.0 && q[2] == 0.0 {
            q[3] = 1.0;
        }
    } else {
        let trace = 1.0 + m[0][0] + m[1][1] + m[2][2];
        let mut s = 2.0 * trace.sqrt();
        q[0] = 0.25 * s;
        s = 1.0 / s;
        q[1] = (m[1][2] - m[2][1]) * s;
        q[2] = (m[2][0] - m[0][2]) * s;
        q[3] = (m[0][1] - m[1][0]) * s;
        if trace == 1.0 && q[1] == 0.0 && q[2] == 0.0 && q[3] == 0.0 {
            q[0] = 1.0;
        }
    }
    let l2 = dot_qtqt(q, q);
    if ((l2 - 1.0f32) as f64).abs() >= (0.0002f32 * 3.0) as f64 {
        q = normalize_qt(q);
    }
    q
}

/// `mat3_normalized_to_quat` (with the determinant checks).
pub fn mat3_normalized_to_quat(m: &M3) -> [f32; 4] {
    let mut m = *m;
    let det = determinant_m3(&m);
    if !det.is_finite() {
        m = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    } else if det < 0.0 {
        for c in m.iter_mut() {
            for x in c.iter_mut() {
                *x = -*x;
            }
        }
    }
    mat3_normalized_to_quat_fast(&m)
}

fn mat3_normalized_to_eulo2(m: &M3, order: i32) -> ([f32; 3], [f32; 3]) {
    let ([i, j, k], parity) = order_info(order);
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
        for x in e1.iter_mut().chain(e2.iter_mut()) {
            *x = -*x;
        }
    }
    (e1, e2)
}

pub fn compatible_eul(eul: &mut [f32; 3], old: [f32; 3]) {
    let pi_thresh = std::f64::consts::PI as f32;
    let pi_x2 = 2.0f32 * std::f64::consts::PI as f32;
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
    let (mut j, mut k) = (1usize, 2usize);
    let mut i = 0usize;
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

pub fn mat3_normalized_to_compatible_eulo(old: [f32; 3], order: i32, m: &M3) -> [f32; 3] {
    let (mut e1, mut e2) = mat3_normalized_to_eulo2(m, order);
    compatible_eul(&mut e1, old);
    compatible_eul(&mut e2, old);
    let d1 = (e1[0] - old[0]).abs() + (e1[1] - old[1]).abs() + (e1[2] - old[2]).abs();
    let d2 = (e2[0] - old[0]).abs() + (e2[1] - old[1]).abs() + (e2[2] - old[2]).abs();
    if d1 > d2 { e2 } else { e1 }
}

fn normalize_v3_v3(a: [f32; 3]) -> ([f32; 3], f32) {
    let d = a[0] * a[0] + a[1] * a[1] + a[2] * a[2];
    if d > 1.0e-35 {
        let d = d.sqrt();
        let f = 1.0 / d;
        ([a[0] * f, a[1] * f, a[2] * f], d)
    } else {
        ([0.0; 3], 0.0)
    }
}

/// `mat4_to_loc_rot_size`.
pub fn mat4_to_loc_rot_size(w: &M4) -> ([f32; 3], M3, [f32; 3]) {
    let (r0, s0) = normalize_v3_v3([w[0][0], w[0][1], w[0][2]]);
    let (r1, s1) = normalize_v3_v3([w[1][0], w[1][1], w[1][2]]);
    let (r2, s2) = normalize_v3_v3([w[2][0], w[2][1], w[2][2]]);
    let mut rot = [r0, r1, r2];
    let mut size = [s0, s1, s2];
    if determinant_m3(&rot) < 0.0 {
        for c in rot.iter_mut() {
            for x in c.iter_mut() {
                *x = -*x;
            }
        }
        for x in size.iter_mut() {
            *x = -*x;
        }
    }
    ([w[3][0], w[3][1], w[3][2]], rot, size)
}

/// Rotation of an object: the values of its rotation mode.
#[derive(Clone, Copy, Debug)]
pub enum ObRot {
    Euler([f32; 3], i32),
    Quat([f32; 4]),
    AxisAngle([f32; 3], f32),
}

fn axis_angle_to_mat3(axis: [f32; 3], angle: f32) -> M3 {
    // axis_angle_to_mat3: normalize the axis, then axis_angle_normalized_to_mat3.
    let (n, len) = normalize_v3_v3(axis);
    if len == 0.0 {
        return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    }
    let (s, c) = (angle.sin(), angle.cos());
    let ic = 1.0 - c;
    let n00 = n[0] * n[0] * ic;
    let n01 = n[0] * n[1] * ic;
    let n11 = n[1] * n[1] * ic;
    let n02 = n[0] * n[2] * ic;
    let n12 = n[1] * n[2] * ic;
    let n22 = n[2] * n[2] * ic;
    let ns = [n[0] * s, n[1] * s, n[2] * s];
    [[n00 + c, n01 + ns[2], n02 - ns[1]], [n01 - ns[2], n11 + c, n12 + ns[0]], [n02 + ns[1], n12 - ns[0], n22 + c]]
}

/// `BKE_object_to_mat4` (no parent, no delta transforms).
pub fn object_to_mat4(loc: [f32; 3], rot: ObRot, scale: [f32; 3]) -> M4 {
    let sv = [scale[0] * 1.0, scale[1] * 1.0, scale[2] * 1.0];
    let smat = [[sv[0], 0.0, 0.0], [0.0, sv[1], 0.0], [0.0, 0.0, sv[2]]];
    let (rmat, dmat) = match rot {
        ObRot::Euler(e, order) => (eulo_to_mat3(e, order), eulo_to_mat3([0.0; 3], order)),
        ObRot::AxisAngle(axis, angle) => (axis_angle_to_mat3(axis, angle), axis_angle_to_mat3([0.0, 1.0, 0.0], 0.0)),
        ObRot::Quat(q) => (quat_to_mat3(normalize_qt(q)), quat_to_mat3(normalize_qt([1.0, 0.0, 0.0, 0.0]))),
    };
    let r = mul_m3_m3m3(&dmat, &rmat);
    let t = mul_m3_m3m3(&r, &smat);
    [[t[0][0], t[0][1], t[0][2], 0.0], [t[1][0], t[1][1], t[1][2], 0.0], [t[2][0], t[2][1], t[2][2], 0.0], [loc[0] + 0.0, loc[1] + 0.0, loc[2] + 0.0, 1.0]]
}

/// `BKE_object_apply_mat4(ob, mat, use_compat = true, use_parent = false)` for an object with the
/// rotation mode `rotmode` and the old Euler rotation `old_eul`. Returns (loc, rot, scale).
pub fn object_apply_mat4(m: &M4, rotmode: i32, old_eul: [f32; 3]) -> ([f32; 3], ObRot, [f32; 3]) {
    let (loc, rot, size) = mat4_to_loc_rot_size(m);
    let r = match rotmode {
        0 => {
            let q = mat3_normalized_to_quat(&rot);
            let mut dq = normalize_qt([1.0, 0.0, 0.0, 0.0]);
            dq = [dq[0], -dq[1], -dq[2], -dq[3]];
            ObRot::Quat(mul_qt_qtqt(dq, q))
        }
        -1 => {
            // Not used by the importers here.
            let q = mat3_normalized_to_quat(&rot);
            let ha = q[0].clamp(-1.0, 1.0).acos();
            let si = ha.sin();
            let axis = if si.abs() < 1e-30 { [0.0, 1.0, 0.0] } else { [q[1] / si, q[2] / si, q[3] / si] };
            ObRot::AxisAngle(axis, ha * 2.0)
        }
        order => {
            let q = mat3_normalized_to_quat(&rot);
            let mut dq = eulo_to_quat([0.0; 3], order);
            dq = [dq[0], -dq[1], -dq[2], -dq[3]];
            let q = mul_qt_qtqt(dq, q);
            // quat_to_compatible_eulO
            let um = quat_to_mat3(q);
            ObRot::Euler(mat3_normalized_to_compatible_eulo(old_eul, order, &um), order)
        }
    };
    let loc = [loc[0] - 0.0, loc[1] - 0.0, loc[2] - 0.0];
    let size = [size[0] / 1.0, size[1] / 1.0, size[2] / 1.0];
    (loc, r, size)
}
