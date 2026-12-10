//! float32 vector, quaternion and rigid transform math with the same operation order as NVIDIA Warp
//! (warp/native/vec.h, quat.h, spatial.h), so the SOMA port matches the official Warp kernels.
//! Quaternions are XYZW. A transform is (p, q) and applies q, then p.

use std::ops::Mul;

pub type V3 = [f32; 3];

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Q {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub w: f32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tf {
    pub p: V3,
    pub q: Q,
}

pub const QI: Q = Q { x: 0.0, y: 0.0, z: 0.0, w: 1.0 };
pub const TI: Tf = Tf { p: [0.0; 3], q: QI };

pub fn add(a: V3, b: V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
pub fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
pub fn scale(a: V3, s: f32) -> V3 {
    [a[0] * s, a[1] * s, a[2] * s]
}
pub fn length(a: V3) -> f32 {
    (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt()
}
/// vec.h normalize: divide by the length; zero vector if the length is 0.
pub fn normalize(a: V3) -> V3 {
    let l = length(a);
    if l > 0.0 { [a[0] / l, a[1] / l, a[2] / l] } else { [0.0; 3] }
}
pub fn cross(a: V3, b: V3) -> V3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
pub fn lerp(a: V3, b: V3, t: f32) -> V3 {
    add(scale(a, 1.0 - t), scale(b, t))
}

impl Q {
    pub fn new(x: f32, y: f32, z: f32, w: f32) -> Q {
        Q { x, y, z, w }
    }
    pub fn inverse(self) -> Q {
        Q::new(-self.x, -self.y, -self.z, self.w)
    }
    pub fn normalize(self) -> Q {
        let l = (self.x * self.x + self.y * self.y + self.z * self.z + self.w * self.w).sqrt();
        if l > 0.0 {
            let inv = 1.0 / l;
            Q::new(self.x * inv, self.y * inv, self.z * inv, self.w * inv)
        } else {
            QI
        }
    }
    pub fn from_axis_angle(axis: V3, angle: f32) -> Q {
        let half = angle * 0.5;
        let w = half.cos();
        let s = half.sin();
        Q::new(axis[0] * s, axis[1] * s, axis[2] * s, w)
    }
    pub fn rotate(self, v: V3) -> V3 {
        let q = self;
        let c = 2.0 * q.w * q.w - 1.0;
        let d = 2.0 * (q.x * v[0] + q.y * v[1] + q.z * v[2]);
        [
            v[0] * c + q.x * d + (q.y * v[2] - q.z * v[1]) * q.w * 2.0,
            v[1] * c + q.y * d + (q.z * v[0] - q.x * v[2]) * q.w * 2.0,
            v[2] * c + q.z * d + (q.x * v[1] - q.y * v[0]) * q.w * 2.0,
        ]
    }
    pub fn rotate_inv(self, v: V3) -> V3 {
        let q = self;
        let c = 2.0 * q.w * q.w - 1.0;
        let d = 2.0 * (q.x * v[0] + q.y * v[1] + q.z * v[2]);
        [
            v[0] * c + q.x * d - (q.y * v[2] - q.z * v[1]) * q.w * 2.0,
            v[1] * c + q.y * d - (q.z * v[0] - q.x * v[2]) * q.w * 2.0,
            v[2] * c + q.z * d - (q.x * v[1] - q.y * v[0]) * q.w * 2.0,
        ]
    }
    fn to_axis_angle(self) -> (V3, f32) {
        let v = [self.x, self.y, self.z];
        let n = normalize(v);
        let axis = if self.w < 0.0 { [-n[0], -n[1], -n[2]] } else { n };
        (axis, 2.0 * length(v).atan2(self.w.abs()))
    }
    /// quat.h quat_slerp: q0 * axis_angle(q0^-1 q1) scaled by t.
    pub fn slerp(self, q1: Q, t: f32) -> Q {
        let (axis, angle) = self.inverse().mul(q1).to_axis_angle();
        self.mul(Q::from_axis_angle(axis, t * angle))
    }
    /// quat.h quat_from_matrix; `m[row][col]`.
    pub fn from_matrix(m: [[f32; 3]; 3]) -> Q {
        let tr = m[0][0] + m[1][1] + m[2][2];
        let (mut x, mut y, mut z, mut w);
        if tr >= 0.0 {
            let mut h = (tr + 1.0).sqrt();
            w = 0.5 * h;
            h = 0.5 / h;
            x = (m[2][1] - m[1][2]) * h;
            y = (m[0][2] - m[2][0]) * h;
            z = (m[1][0] - m[0][1]) * h;
        } else {
            let mut d = 0;
            if m[1][1] > m[0][0] {
                d = 1;
            }
            if m[2][2] > m[d][d] {
                d = 2;
            }
            x = 0.0;
            y = 0.0;
            z = 0.0;
            w = 0.0;
            if d == 0 {
                let mut h = ((m[0][0] - (m[1][1] + m[2][2])) + 1.0).sqrt();
                x = 0.5 * h;
                h = 0.5 / h;
                y = (m[0][1] + m[1][0]) * h;
                z = (m[2][0] + m[0][2]) * h;
                w = (m[2][1] - m[1][2]) * h;
            } else if d == 1 {
                let mut h = ((m[1][1] - (m[2][2] + m[0][0])) + 1.0).sqrt();
                y = 0.5 * h;
                h = 0.5 / h;
                z = (m[1][2] + m[2][1]) * h;
                x = (m[0][1] + m[1][0]) * h;
                w = (m[0][2] - m[2][0]) * h;
            }
            if d == 2 {
                let mut h = ((m[2][2] - (m[0][0] + m[1][1])) + 1.0).sqrt();
                z = 0.5 * h;
                h = 0.5 / h;
                x = (m[2][0] + m[0][2]) * h;
                y = (m[1][2] + m[2][1]) * h;
                w = (m[1][0] - m[0][1]) * h;
            }
        }
        Q::new(x, y, z, w).normalize()
    }
    /// Matrix with columns a, b, c (`matrix_from_cols`), then `from_matrix`.
    pub fn from_cols(a: V3, b: V3, c: V3) -> Q {
        Q::from_matrix([[a[0], b[0], c[0]], [a[1], b[1], c[1]], [a[2], b[2], c[2]]])
    }
}

impl Tf {
    pub fn new(p: V3, q: Q) -> Tf {
        Tf { p, q }
    }
    pub fn inverse(self) -> Tf {
        let qi = self.q.inverse();
        let p = qi.rotate(self.p);
        Tf { p: [-p[0], -p[1], -p[2]], q: qi }
    }
    /// 7 floats: p xyz, q xyzw.
    pub fn from7(v: &[f32]) -> Tf {
        Tf { p: [v[0], v[1], v[2]], q: Q::new(v[3], v[4], v[5], v[6]) }
    }
    pub fn to7(self) -> [f32; 7] {
        [self.p[0], self.p[1], self.p[2], self.q.x, self.q.y, self.q.z, self.q.w]
    }
}

/// Hamilton product (`a.mul(b)` = `a * b`; `use std::ops::Mul` for the method form).
impl Mul for Q {
    type Output = Q;
    fn mul(self, b: Q) -> Q {
        let a = self;
        Q::new(
            a.w * b.x + b.w * a.x + a.y * b.z - b.y * a.z,
            a.w * b.y + b.w * a.y + a.z * b.x - b.z * a.x,
            a.w * b.z + b.w * a.z + a.x * b.y - b.x * a.y,
            a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
        )
    }
}

/// Transform composition: `a * b` applies b first, then a.
impl Mul for Tf {
    type Output = Tf;
    fn mul(self, b: Tf) -> Tf {
        Tf { p: add(self.q.rotate(b.p), self.p), q: self.q.mul(b.q) }
    }
}
