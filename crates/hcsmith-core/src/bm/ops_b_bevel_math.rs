//! BLI math for the bevel port (Blender 5.2 `math_vector.cc`, `math_vector_inline.cc`,
//! `math_geom.cc`, `math_base_safe_inline.cc`, `math_matrix_c.cc`): single precision in the
//! Blender operation order.

pub type V3 = [f32; 3];
pub type M4 = [[f32; 4]; 4];

#[inline]
pub fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
#[inline]
pub fn add(a: V3, b: V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
#[inline]
pub fn mul(a: V3, f: f32) -> V3 {
    [a[0] * f, a[1] * f, a[2] * f]
}
/// `madd_v3_v3v3fl(r, a, b, f)`: `a + b * f`.
#[inline]
pub fn madd(a: V3, b: V3, f: f32) -> V3 {
    [a[0] + b[0] * f, a[1] + b[1] * f, a[2] + b[2] * f]
}
#[inline]
pub fn neg(a: V3) -> V3 {
    [-a[0], -a[1], -a[2]]
}
#[inline]
pub fn dot(a: V3, b: V3) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
#[inline]
pub fn cross(a: V3, b: V3) -> V3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
#[inline]
pub fn len_sq(a: V3) -> f32 {
    dot(a, a)
}
#[inline]
pub fn len(a: V3) -> f32 {
    dot(a, a).sqrt()
}
#[inline]
pub fn len_sq_v3v3(a: V3, b: V3) -> f32 {
    len_sq(sub(a, b))
}
#[inline]
pub fn len_v3v3(a: V3, b: V3) -> f32 {
    len(sub(a, b))
}
#[inline]
pub fn is_zero(a: V3) -> bool {
    a[0] == 0.0 && a[1] == 0.0 && a[2] == 0.0
}
/// `mid_v3_v3v3`.
#[inline]
pub fn mid(a: V3, b: V3) -> V3 {
    [0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1]), 0.5 * (a[2] + b[2])]
}
/// `interp_v3_v3v3`.
#[inline]
pub fn interp(a: V3, b: V3, t: f32) -> V3 {
    let s = 1.0 - t;
    [s * a[0] + t * b[0], s * a[1] + t * b[1], s * a[2] + t * b[2]]
}
/// `normalize_v3` (returns the vector and the old length).
#[inline]
pub fn normalize_len(a: V3) -> (V3, f32) {
    let d = dot(a, a);
    if d > 1.0e-35 {
        let d = d.sqrt();
        (mul(a, 1.0 / d), d)
    } else {
        ([0.0; 3], 0.0)
    }
}
#[inline]
pub fn normalize(a: V3) -> V3 {
    normalize_len(a).0
}
#[inline]
pub fn compare_ff(a: f32, b: f32, max_diff: f32) -> bool {
    (a - b).abs() <= max_diff
}
pub fn compare_v3v3(a: V3, b: V3, limit: f32) -> bool {
    compare_ff(a[0], b[0], limit) && compare_ff(a[1], b[1], limit) && compare_ff(a[2], b[2], limit)
}
#[inline]
pub fn safe_asinf(a: f32) -> f32 {
    a.clamp(-1.0, 1.0).asin()
}
#[inline]
pub fn safe_divide(a: f32, b: f32) -> f32 {
    if b != 0.0 {
        a / b
    } else {
        0.0
    }
}

/// `angle_normalized_v3v3`.
pub fn angle_normalized_v3v3(v1: V3, v2: V3) -> f32 {
    if dot(v1, v2) >= 0.0 {
        return 2.0 * safe_asinf(len_v3v3(v1, v2) / 2.0);
    }
    let v2n = neg(v2);
    std::f32::consts::PI - 2.0 * safe_asinf(len_v3v3(v1, v2n) / 2.0)
}
/// `angle_v3v3`.
pub fn angle_v3v3(a: V3, b: V3) -> f32 {
    angle_normalized_v3v3(normalize(a), normalize(b))
}
/// `angle_v3v3v3`: the angle at `b`.
pub fn angle_v3v3v3(a: V3, b: V3, c: V3) -> f32 {
    let v1 = normalize(sub(b, a));
    let v2 = normalize(sub(b, c));
    angle_normalized_v3v3(v1, v2)
}

/// `project_v3_v3v3`.
pub fn project_v3_v3v3(p: V3, v_proj: V3) -> V3 {
    if is_zero(v_proj) {
        return [0.0; 3];
    }
    let m = dot(p, v_proj) / dot(v_proj, v_proj);
    mul(v_proj, m)
}

/// `isect_line_line_v3` (epsilon 1e-6): 0 = no intersection, 1 = one point, 2 = the two nearest
/// points.
pub fn isect_line_line_v3(v1: V3, v2: V3, v3: V3, v4: V3) -> (i32, V3, V3) {
    let epsilon = 0.000001f32;
    let mut c = sub(v3, v1);
    let mut a = sub(v2, v1);
    let mut b = sub(v4, v3);
    let mut ab = cross(a, b);
    let d = dot(c, ab);
    let div = dot(ab, ab);
    if div == 0.0 {
        return (0, [0.0; 3], [0.0; 3]);
    }
    if d.abs() <= epsilon {
        let cb = cross(c, b);
        a = mul(a, dot(cb, ab) / div);
        let r = add(v1, a);
        return (1, r, r);
    }
    let mut t = sub(v1, v3);
    let n = cross(a, b);
    t = project_v3_v3v3(t, n);
    let v3t = add(v3, t);
    let v4t = add(v4, t);
    c = sub(v3t, v1);
    a = sub(v2, v1);
    b = sub(v4t, v3t);
    ab = cross(a, b);
    let cb = cross(c, b);
    a = mul(a, dot(cb, ab) / dot(ab, ab));
    let r1 = add(v1, a);
    let r2 = sub(r1, t);
    (2, r1, r2)
}

/// `isect_line_plane_v3`.
pub fn isect_line_plane_v3(l1: V3, l2: V3, plane_co: V3, plane_no: V3) -> Option<V3> {
    let u = sub(l2, l1);
    let h = sub(l1, plane_co);
    let d = dot(plane_no, u);
    if d.abs() > f32::EPSILON {
        let lambda = -dot(plane_no, h) / d;
        return Some(madd(l1, u, lambda));
    }
    None
}

/// `closest_to_ray_v3`: (point, lambda).
pub fn closest_to_ray_v3(p: V3, ray_orig: V3, ray_dir: V3) -> (V3, f32) {
    if is_zero(ray_dir) {
        return (ray_orig, 0.0);
    }
    let h = sub(p, ray_orig);
    let lambda = dot(ray_dir, h) / dot(ray_dir, ray_dir);
    (madd(ray_orig, ray_dir, lambda), lambda)
}
/// `closest_to_line_v3`.
pub fn closest_to_line_v3(p: V3, l1: V3, l2: V3) -> (V3, f32) {
    closest_to_ray_v3(p, l1, sub(l2, l1))
}
/// `closest_to_line_segment_v3`.
pub fn closest_to_line_segment_v3(p: V3, l1: V3, l2: V3) -> V3 {
    let (cp, lambda) = closest_to_line_v3(p, l1, l2);
    if lambda <= 0.0 {
        return l1;
    }
    if lambda >= 1.0 {
        return l2;
    }
    cp
}
/// `dist_squared_to_line_segment_v3`.
pub fn dist_squared_to_line_segment_v3(p: V3, l1: V3, l2: V3) -> f32 {
    len_sq_v3v3(closest_to_line_segment_v3(p, l1, l2), p)
}

/// `plane_from_point_normal_v3`.
pub fn plane_from_point_normal_v3(co: V3, no: V3) -> [f32; 4] {
    [no[0], no[1], no[2], -dot(no, co)]
}
#[inline]
fn plane_point_side_v3(plane: &[f32; 4], co: V3) -> f32 {
    dot(co, [plane[0], plane[1], plane[2]]) + plane[3]
}
/// `closest_to_plane_normalized_v3`.
pub fn closest_to_plane_normalized_v3(plane: &[f32; 4], pt: V3) -> V3 {
    let side = plane_point_side_v3(plane, pt);
    madd(pt, [plane[0], plane[1], plane[2]], -side)
}
/// `closest_to_plane_v3`.
pub fn closest_to_plane_v3(plane: &[f32; 4], pt: V3) -> V3 {
    let p3 = [plane[0], plane[1], plane[2]];
    let len_sq = len_sq(p3);
    let side = plane_point_side_v3(plane, pt);
    madd(pt, p3, -side / len_sq)
}
/// `dist_squared_to_plane_v3`.
pub fn dist_squared_to_plane_v3(p: V3, plane: &[f32; 4]) -> f32 {
    let len_sq = len_sq([plane[0], plane[1], plane[2]]);
    let side = plane_point_side_v3(plane, p);
    let fac = side / len_sq;
    len_sq * (fac * fac)
}

/// `axis_dominant_v3_to_m3` + `mul_v2_m3v3`: the two projection rows.
pub fn axis_dominant_rows(n: V3) -> (V3, V3) {
    let f = n[0] * n[0] + n[1] * n[1];
    if f > f32::EPSILON {
        let d = 1.0 / f.sqrt();
        let r1 = [n[1] * d, -n[0] * d, 0.0];
        let r2 = [-n[2] * r1[1], n[2] * r1[0], n[0] * r1[1] - n[1] * r1[0]];
        (r1, r2)
    } else {
        ([if n[2] < 0.0 { -1.0 } else { 1.0 }, 0.0, 0.0], [0.0, 1.0, 0.0])
    }
}
#[inline]
pub fn proj2(r: &(V3, V3), a: V3) -> [f32; 2] {
    [r.0[0] * a[0] + r.0[1] * a[1] + r.0[2] * a[2], r.1[0] * a[0] + r.1[1] * a[1] + r.1[2] * a[2]]
}
/// `cross_poly_v2`.
pub fn cross_poly_v2(v: &[[f32; 2]]) -> f32 {
    let n = v.len();
    let mut prev = v[n - 1];
    let mut c = 0f32;
    for &cur in v {
        c += (prev[0] - cur[0]) * (cur[1] + prev[1]);
        prev = cur;
    }
    c
}
/// `area_poly_v2`.
pub fn area_poly_v2(v: &[[f32; 2]]) -> f32 {
    (0.5 * cross_poly_v2(v)).abs()
}
/// `isect_point_poly_v2`.
pub fn isect_point_poly_v2(pt: [f32; 2], v: &[[f32; 2]]) -> bool {
    let n = v.len();
    let mut isect = false;
    let mut j = n - 1;
    for i in 0..n {
        if ((v[i][1] > pt[1]) != (v[j][1] > pt[1]))
            && (pt[0] < (v[j][0] - v[i][0]) * (pt[1] - v[i][1]) / (v[j][1] - v[i][1]) + v[i][0])
        {
            isect = !isect;
        }
        j = i;
    }
    isect
}

/// `interp_bilinear_quad_v3`.
pub fn interp_bilinear_quad_v3(d: &[V3; 4], u: f32, v: f32) -> V3 {
    let mut res = mul(d[0], (1.0 - u) * (1.0 - v));
    res = add(res, mul(d[1], u * (1.0 - v)));
    res = add(res, mul(d[2], u * v));
    add(res, mul(d[3], (1.0 - u) * v))
}

/// `mul_v3_m4v3` (`m[col][row]`).
pub fn mul_v3_m4v3(m: &M4, v: V3) -> V3 {
    let (x, y) = (v[0], v[1]);
    [
        x * m[0][0] + y * m[1][0] + m[2][0] * v[2] + m[3][0],
        x * m[0][1] + y * m[1][1] + m[2][1] * v[2] + m[3][1],
        x * m[0][2] + y * m[1][2] + m[2][2] * v[2] + m[3][2],
    ]
}
/// `mul_m4_v4`.
pub fn mul_m4_v4(m: &M4, v: [f32; 4]) -> [f32; 4] {
    let (x, y, z) = (v[0], v[1], v[2]);
    [
        x * m[0][0] + y * m[1][0] + z * m[2][0] + m[3][0] * v[3],
        x * m[0][1] + y * m[1][1] + z * m[2][1] + m[3][1] * v[3],
        x * m[0][2] + y * m[1][2] + z * m[2][2] + m[3][2] * v[3],
        x * m[0][3] + y * m[1][3] + z * m[2][3] + m[3][3] * v[3],
    ]
}
/// `invert_m4_m4` (the Eigen port of the armature lane).
pub fn invert_m4_m4(m: &M4) -> Option<M4> {
    let (inv, ok) = crate::armature::amath::invert_m4(m);
    if ok {
        Some(inv)
    } else {
        None
    }
}

/// `power_of_2_max_i`.
pub fn power_of_2_max_i(n: i32) -> i32 {
    if n <= 0 {
        return 1;
    }
    let mut n = n;
    // is_power_of_2_i(n) ? n : 2^(floor(log2(n)) + 1)
    if n & (n - 1) == 0 {
        return n;
    }
    while n & (n - 1) != 0 {
        n &= n - 1;
    }
    n * 2
}
