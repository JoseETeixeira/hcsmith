//! f32 vector helpers and geometry functions with the same operation order as Blender
//! (`BLI_math_vector_inline.c`, `math_geom.cc`, commit fbe6228). The same order gives bit-near
//! parity with the Blender cloth solver. Ported functions keep their Blender names in comments.

pub type V3 = [f32; 3];
pub type M3 = [[f32; 3]; 3];

pub const ZERO3: V3 = [0.0; 3];
pub const I3: M3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
pub const Z3: M3 = [[0.0; 3]; 3];
/// Blender `ALMOST_ZERO` / `FLT_EPSILON`.
pub const ALMOST_ZERO: f32 = f32::EPSILON;

#[inline(always)]
pub fn add(a: V3, b: V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
#[inline(always)]
pub fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
#[inline(always)]
pub fn mul(a: V3, f: f32) -> V3 {
    [a[0] * f, a[1] * f, a[2] * f]
}
#[inline(always)]
pub fn neg(a: V3) -> V3 {
    [-a[0], -a[1], -a[2]]
}
/// `dot_v3v3`
#[inline(always)]
pub fn dot(a: V3, b: V3) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
/// `cross_v3_v3v3`
#[inline(always)]
pub fn cross(a: V3, b: V3) -> V3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
/// `madd_v3_v3fl`: r += a * f
#[inline(always)]
pub fn madd(r: &mut V3, a: V3, f: f32) {
    r[0] += a[0] * f;
    r[1] += a[1] * f;
    r[2] += a[2] * f;
}
/// `madd_v3_v3v3fl`: a + b * f
#[inline(always)]
pub fn madd3(a: V3, b: V3, f: f32) -> V3 {
    [a[0] + b[0] * f, a[1] + b[1] * f, a[2] + b[2] * f]
}
#[inline(always)]
pub fn add_to(r: &mut V3, a: V3) {
    r[0] += a[0];
    r[1] += a[1];
    r[2] += a[2];
}
#[inline(always)]
pub fn sub_from(r: &mut V3, a: V3) {
    r[0] -= a[0];
    r[1] -= a[1];
    r[2] -= a[2];
}
#[inline(always)]
pub fn len_sq(a: V3) -> f32 {
    dot(a, a)
}
#[inline(always)]
pub fn len(a: V3) -> f32 {
    dot(a, a).sqrt()
}
#[inline(always)]
pub fn len_sq_v3v3(a: V3, b: V3) -> f32 {
    len_sq(sub(a, b))
}
#[inline(always)]
pub fn len_v3v3(a: V3, b: V3) -> f32 {
    len(sub(a, b))
}
/// `normalize_v3_v3`: returns (unit vector, length); zero below 1e-35 squared length.
#[inline(always)]
pub fn normalize(a: V3) -> (V3, f32) {
    let d = dot(a, a);
    if d > 1.0e-35 {
        let d = d.sqrt();
        (mul(a, 1.0 / d), d)
    } else {
        (ZERO3, 0.0)
    }
}
/// `interp_v3_v3v3`
#[inline(always)]
pub fn interp(a: V3, b: V3, t: f32) -> V3 {
    let s = 1.0 - t;
    [s * a[0] + t * b[0], s * a[1] + t * b[1], s * a[2] + t * b[2]]
}
/// `mid_v3_v3v3v3`
#[inline(always)]
pub fn mid3(a: V3, b: V3, c: V3) -> V3 {
    [(a[0] + b[0] + c[0]) / 3.0, (a[1] + b[1] + c[1]) / 3.0, (a[2] + b[2] + c[2]) / 3.0]
}
#[inline(always)]
pub fn is_zero(a: V3) -> bool {
    a[0] == 0.0 && a[1] == 0.0 && a[2] == 0.0
}

/// `normal_tri_v3`: unit normal of (v1, v2, v3); returns the length before normalize.
pub fn normal_tri(v1: V3, v2: V3, v3: V3) -> (V3, f32) {
    let n1 = [v1[0] - v2[0], v1[1] - v2[1], v1[2] - v2[2]];
    let n2 = [v2[0] - v3[0], v2[1] - v3[1], v2[2] - v3[2]];
    let n = [n1[1] * n2[2] - n1[2] * n2[1], n1[2] * n2[0] - n1[0] * n2[2], n1[0] * n2[1] - n1[1] * n2[0]];
    normalize(n)
}

// ---------------------------------------------------------------- 3x3 matrices (row major, Blender [3][3])

#[inline(always)]
pub fn m3_add(a: &M3, b: &M3) -> M3 {
    [add(a[0], b[0]), add(a[1], b[1]), add(a[2], b[2])]
}
#[inline(always)]
pub fn m3_sub(a: &M3, b: &M3) -> M3 {
    [sub(a[0], b[0]), sub(a[1], b[1]), sub(a[2], b[2])]
}
#[inline(always)]
pub fn m3_mul_f(a: &M3, f: f32) -> M3 {
    [mul(a[0], f), mul(a[1], f), mul(a[2], f)]
}
/// `outerproduct(r, a, b)`: r[i] = a * b[i]
#[inline(always)]
pub fn outer(a: V3, b: V3) -> M3 {
    [mul(a, b[0]), mul(a, b[1]), mul(a, b[2])]
}
/// `mul_m3_v3` (Blender column convention): r[k] = m[0][k] a0 + m[1][k] a1 + m[2][k] a2
#[inline(always)]
pub fn m3_mul_v3(m: &M3, a: V3) -> V3 {
    [
        m[0][0] * a[0] + m[1][0] * a[1] + m[2][0] * a[2],
        m[0][1] * a[0] + m[1][1] * a[1] + m[2][1] * a[2],
        m[0][2] * a[0] + m[1][2] * a[1] + m[2][2] * a[2],
    ]
}

// ---------------------------------------------------------------- math_geom.cc ports

/// `closest_on_tri_to_point_v3` (Ericson).
pub fn closest_on_tri_to_point(p: V3, v1: V3, v2: V3, v3: V3) -> V3 {
    let ab = sub(v2, v1);
    let mut ac = sub(v3, v1);
    let ap = sub(p, v1);
    let d1 = dot(ab, ap);
    let d2 = dot(ac, ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return v1;
    }
    let bp = sub(p, v2);
    let d3 = dot(ab, bp);
    let d4 = dot(ac, bp);
    if d3 >= 0.0 && d4 <= d3 {
        return v2;
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let ab_squared = d1 - d3;
        if ab_squared == 0.0 {
            return v1;
        }
        return madd3(v1, ab, d1 / ab_squared);
    }
    let cp = sub(p, v3);
    let d5 = dot(ab, cp);
    let d6 = dot(ac, cp);
    if d6 >= 0.0 && d5 <= d6 {
        return v3;
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let ac_squared = d2 - d6;
        if ac_squared == 0.0 {
            return v1;
        }
        return madd3(v1, ac, d2 / ac_squared);
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let bc_squared = (d4 - d3) + (d5 - d6);
        if bc_squared == 0.0 {
            return v2;
        }
        let r = mul(sub(v3, v2), (d4 - d3) / bc_squared);
        return add(r, v2);
    }
    let denom = 1.0 / (va + vb + vc);
    let v = vb * denom;
    let w = vc * denom;
    ac = mul(ac, w);
    let r = madd3(v1, ab, v);
    add(r, ac)
}

/// `isect_seg_seg_v3`: closest points of two segments.
pub fn isect_seg_seg(a0: V3, a1: V3, b0: V3, b1: V3) -> (V3, V3) {
    let a_dir = sub(a1, a0);
    let b_dir = sub(b1, b0);
    let a0b0 = sub(b0, a0);
    let crs_ab = cross(b_dir, a_dir);
    let nlen = len_sq(crs_ab);
    let (fac_a, fac_b);
    if nlen == 0.0 {
        let a0b1 = sub(b1, a0);
        let a1b0 = sub(b0, a1);
        let len_a = len_sq(a_dir);
        let len_b = len_sq(b_dir);
        if len_a != 0.0 {
            let fac1 = dot(a0b0, a_dir).clamp(0.0, len_a);
            let fac2 = dot(a0b1, a_dir).clamp(0.0, len_a);
            fac_a = (fac1 + fac2) / (2.0 * len_a);
        } else {
            fac_a = 0.0;
        }
        if len_b != 0.0 {
            let fac1 = (-dot(a0b0, b_dir)).clamp(0.0, len_b);
            let fac2 = (-dot(a1b0, b_dir)).clamp(0.0, len_b);
            fac_b = (fac1 + fac2) / (2.0 * len_b);
        } else {
            fac_b = 0.0;
        }
    } else {
        let c = sub(crs_ab, a0b0);
        let cray = cross(c, b_dir);
        let fa = dot(cray, crs_ab) / nlen;
        let cray = cross(c, a_dir);
        let fb = dot(cray, crs_ab) / nlen;
        fac_a = clampf(fa, 0.0, 1.0);
        fac_b = clampf(fb, 0.0, 1.0);
    }
    (madd3(a0, a_dir, fac_a), madd3(b0, b_dir, fac_b))
}

/// Blender `CLAMP` (keeps NaN like the C macro: `a < b ? b : (a > c ? c : a)`).
#[inline(always)]
fn clampf(a: f32, lo: f32, hi: f32) -> f32 {
    if a < lo {
        lo
    } else if a > hi {
        hi
    } else {
        a
    }
}

/// `isect_ray_tri_v3`: returns lambda.
pub fn isect_ray_tri(orig: V3, dir: V3, v0: V3, v1: V3, v2: V3) -> Option<f32> {
    let epsilon = 0.000_000_01f32;
    let e1 = sub(v1, v0);
    let e2 = sub(v2, v0);
    let p = cross(dir, e2);
    let a = dot(e1, p);
    if a > -epsilon && a < epsilon {
        return None;
    }
    let f = 1.0 / a;
    let s = sub(orig, v0);
    let u = f * dot(s, p);
    if u < 0.0 || u > 1.0 {
        return None;
    }
    let q = cross(s, e1);
    let v = f * dot(dir, q);
    if v < 0.0 || (u + v) > 1.0 {
        return None;
    }
    let lambda = f * dot(e2, q);
    if lambda < 0.0 {
        return None;
    }
    Some(lambda)
}

/// `isect_line_plane_v3`
pub fn isect_line_plane(l1: V3, l2: V3, plane_co: V3, plane_no: V3) -> Option<V3> {
    let u = sub(l2, l1);
    let h = sub(l1, plane_co);
    let d = dot(plane_no, u);
    if d.abs() > f32::EPSILON {
        let lambda = -dot(plane_no, h) / d;
        Some(madd3(l1, u, lambda))
    } else {
        None
    }
}

/// `point_in_slice_seg`
pub fn point_in_slice_seg(p: V3, l1: V3, l2: V3) -> bool {
    let normal = sub(l2, l1);
    let rp = sub(p, l1);
    let h = dot(normal, rp) / dot(normal, normal);
    !(h < 0.0 || h > 1.0)
}

/// `closest_to_line_v3`
pub fn closest_to_line(p: V3, l1: V3, l2: V3) -> V3 {
    let u = sub(l2, l1);
    if is_zero(u) {
        return l1;
    }
    let h = sub(p, l1);
    let lambda = dot(u, h) / dot(u, u);
    madd3(l1, u, lambda)
}

#[inline(always)]
fn sub_db(a: V3, b: V3) -> [f64; 3] {
    [a[0] as f64 - b[0] as f64, a[1] as f64 - b[1] as f64, a[2] as f64 - b[2] as f64]
}
#[inline(always)]
fn cross_db(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
#[inline(always)]
fn dot_db_fl(a: &[f64], b: V3) -> f64 {
    a[0] * b[0] as f64 + a[1] * b[1] as f64 + a[2] * b[2] as f64
}

/// `isect_tri_tri_v3_ex`: returns (intersects, i1, i2, tri_a_edge_isect_count).
pub fn isect_tri_tri_ex(tri_a: &[V3; 3], tri_b: &[V3; 3]) -> (bool, V3, V3, i32) {
    let mut cnt = 0;
    let mut r1 = ZERO3;
    let mut r2 = ZERO3;
    let mut side = [[0f32; 3]; 2];
    let ba = sub_db(tri_a[0], tri_a[1]);
    let bc = sub_db(tri_a[2], tri_a[1]);
    let pa = cross_db(ba, bc);
    let plane_a = [pa[0], pa[1], pa[2], -dot_db_fl(&pa, tri_a[1])];
    for k in 0..3 {
        side[1][k] = (dot_db_fl(&plane_a, tri_b[k]) + plane_a[3]) as f32;
    }
    if side[1][0] == 0.0 && side[1][1] == 0.0 && side[1][2] == 0.0 {
        return (false, r1, r2, cnt);
    }
    if (side[1][0] != 0.0 && side[1][1] != 0.0 && side[1][2] != 0.0) && (side[1][0] < 0.0) == (side[1][1] < 0.0) && (side[1][0] < 0.0) == (side[1][2] < 0.0) {
        return (false, r1, r2, cnt);
    }
    let ba = sub_db(tri_b[0], tri_b[1]);
    let bc = sub_db(tri_b[2], tri_b[1]);
    let pb = cross_db(ba, bc);
    let plane_b = [pb[0], pb[1], pb[2], -dot_db_fl(&pb, tri_b[1])];
    for k in 0..3 {
        side[0][k] = (dot_db_fl(&plane_b, tri_a[k]) + plane_b[3]) as f32;
    }
    if (side[0][0] != 0.0 && side[0][1] != 0.0 && side[0][2] != 0.0) && (side[0][0] < 0.0) == (side[0][1] < 0.0) && (side[0][0] < 0.0) == (side[0][2] < 0.0) {
        return (false, r1, r2, cnt);
    }
    let isect_dir = cross_db([plane_a[0], plane_a[1], plane_a[2]], [plane_b[0], plane_b[1], plane_b[2]]);
    let mut rmin = [0f32; 2];
    let mut rmax = [0f32; 2];
    let mut loc = [[ZERO3; 2]; 2];
    for i in 0..2 {
        let tri = if i == 0 { tri_a } else { tri_b };
        let s = side[i];
        let mut ti = if (s[0] != 0.0 && s[1] != 0.0) && (s[0] < 0.0) == (s[1] < 0.0) {
            [1usize, 2, 0]
        } else if (s[1] != 0.0 && s[2] != 0.0) && (s[1] < 0.0) == (s[2] < 0.0) {
            [2, 0, 1]
        } else {
            [0, 1, 2]
        };
        let dot_b = dot_db_fl(&isect_dir, tri[ti[1]]);
        let sidec = s[ti[1]];
        if sidec != 0.0 {
            let dot_a = dot_db_fl(&isect_dir, tri[ti[0]]);
            let dot_c = dot_db_fl(&isect_dir, tri[ti[2]]);
            let mut fac0 = sidec / (sidec - s[ti[0]]);
            let mut fac1 = sidec / (sidec - s[ti[2]]);
            let mut offset0 = fac0 as f64 * (dot_a - dot_b);
            let mut offset1 = fac1 as f64 * (dot_c - dot_b);
            if offset0 > offset1 {
                std::mem::swap(&mut offset0, &mut offset1);
                std::mem::swap(&mut fac0, &mut fac1);
                ti.swap(0, 2);
            }
            rmin[i] = (dot_b + offset0) as f32;
            rmax[i] = (dot_b + offset1) as f32;
            loc[i][0] = interp(tri[ti[1]], tri[ti[0]], fac0);
            loc[i][1] = interp(tri[ti[1]], tri[ti[2]], fac1);
        } else {
            rmin[i] = dot_b as f32;
            rmax[i] = dot_b as f32;
            loc[i][0] = tri[ti[1]];
            loc[i][1] = tri[ti[1]];
        }
    }
    if rmax[0] > rmin[1] && rmin[0] < rmax[1] {
        if rmin[0] >= rmin[1] {
            r1 = loc[0][0];
            if rmax[0] <= rmax[1] {
                r2 = loc[0][1];
                cnt = 2;
            } else {
                r2 = loc[1][1];
                cnt = 1;
            }
        } else if rmax[0] <= rmax[1] {
            r1 = loc[0][1];
            r2 = loc[1][0];
            cnt = 1;
        } else {
            r1 = loc[1][0];
            r2 = loc[1][1];
        }
        return (true, r1, r2, cnt);
    }
    (false, r1, r2, cnt)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn closest_point_inside_face() {
        let r = closest_on_tri_to_point([0.2, 0.2, 1.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]);
        assert!((r[0] - 0.2).abs() < 1e-6 && (r[1] - 0.2).abs() < 1e-6 && r[2] == 0.0);
    }
    #[test]
    fn tri_tri_cross() {
        let a = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let b = [[0.2, 0.2, -1.0], [0.2, 0.2, 1.0], [0.3, 0.6, 0.0]];
        assert!(isect_tri_tri_ex(&a, &b).0);
        let c = [[0.2, 0.2, 0.5], [0.4, 0.2, 1.0], [0.3, 0.6, 0.7]];
        assert!(!isect_tri_tri_ex(&a, &c).0);
    }
}
