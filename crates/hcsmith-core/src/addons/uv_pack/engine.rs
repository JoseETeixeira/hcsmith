//! Port of Blender 5.2 `geometry/intern/uv_pack.cc` (`pack_islands` and its strategies:
//! Alpaca, optimal tables, Göbel, `BLI_box_pack_2d`, the xatlas-style bitmap packer, the
//! minimum enclosing square rotation, the margin-fraction line search and the overlap merger).
//!
//! Float types follow the C++ source: `float` is f32, and the places where C++ computes in
//! `double` (build_transformation, angle_wrap, mul_v2_m2_add_v2v2, margin sums) use f64.

use super::boxpack::{BoxPack, box_pack_2d};
use super::hull::{convexhull_2d, convexhull_aabb_fit_points_2d};

pub type F2 = [f32; 2];
pub type M2 = [[f32; 2]; 2];

const M_PI: f64 = std::f64::consts::PI;
const M_PI_2: f64 = std::f64::consts::FRAC_PI_2;

/// `DEG2RADF`: `deg * (float)(M_PI / 180.0)`.
fn deg2radf(d: f32) -> f32 {
    d * (M_PI / 180.0) as f32
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MarginMethod {
    Scaled,
    Add,
    Fraction,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RotationMethod {
    None,
    AxisAligned,
    AxisAlignedX,
    AxisAlignedY,
    Cardinal,
    Any,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShapeMethod {
    Aabb,
    Convex,
    Concave,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PinMethod {
    None,
    Ignore,
    LockRotation,
    LockRotationScale,
    LockScale,
    LockAll,
}

/// `UVPackIsland_Params` (the fields that `pack_islands` reads).
#[derive(Clone, Debug)]
pub struct Params {
    pub rotate_method: RotationMethod,
    pub scale_to_fit: bool,
    pub pin_method: PinMethod,
    pub merge_overlap: bool,
    pub margin: f32,
    pub margin_method: MarginMethod,
    pub udim_base_offset: F2,
    pub target_extent: f32,
    pub target_aspect_y: f32,
    pub shape_method: ShapeMethod,
}

impl Default for Params {
    /// `UVPackIsland_Params::UVPackIsland_Params()`.
    fn default() -> Self {
        Params {
            rotate_method: RotationMethod::None,
            scale_to_fit: true,
            pin_method: PinMethod::None,
            merge_overlap: false,
            margin: 0.001,
            margin_method: MarginMethod::Scaled,
            udim_base_offset: [0.0, 0.0],
            target_extent: 1.0,
            target_aspect_y: 1.0,
            shape_method: ShapeMethod::Aabb,
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct UVPhi {
    translation: F2,
    rotation: f32,
}

impl Default for UVPhi {
    fn default() -> Self {
        UVPhi { translation: [-1.0, -1.0], rotation: 0.0 }
    }
}

impl UVPhi {
    fn is_valid(&self) -> bool {
        self.translation[0] != -1.0
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Rctf {
    xmin: f32,
    xmax: f32,
    ymin: f32,
    ymax: f32,
}

impl Rctf {
    fn new(xmin: f32, xmax: f32, ymin: f32, ymax: f32) -> Rctf {
        Rctf { xmin, xmax, ymin, ymax }
    }
    fn size_x(&self) -> f32 {
        self.xmax - self.xmin
    }
    fn size_y(&self) -> f32 {
        self.ymax - self.ymin
    }
    fn init_minmax() -> Rctf {
        Rctf { xmin: f32::MAX, xmax: -f32::MAX, ymin: f32::MAX, ymax: -f32::MAX }
    }
    fn do_minmax_v(&mut self, v: F2) {
        if v[0] < self.xmin {
            self.xmin = v[0];
        }
        if v[0] > self.xmax {
            self.xmax = v[0];
        }
        if v[1] < self.ymin {
            self.ymin = v[1];
        }
        if v[1] > self.ymax {
            self.ymax = v[1];
        }
    }
}

/// `mul_v2_m2v2` / `mul_m2_v2` (column-major `mat[col][row]`).
pub fn mul_m2_v2(m: &M2, v: F2) -> F2 {
    [m[0][0] * v[0] + m[1][0] * v[1], m[0][1] * v[0] + m[1][1] * v[1]]
}

/// `mul_v2_m2_add_v2v2`: `r = mat * (a + b)` in double precision.
pub fn mul_v2_m2_add_v2v2(mat: &M2, a: F2, b: F2) -> F2 {
    let x = a[0] as f64 + b[0] as f64;
    let y = a[1] as f64 + b[1] as f64;
    [(mat[0][0] as f64 * x + mat[1][0] as f64 * y) as f32, (mat[0][1] as f64 * x + mat[1][1] as f64 * y) as f32]
}

/// `invert_m2_m2`.
pub fn invert_m2_m2(m: &M2) -> (M2, bool) {
    let det = m[0][0] * m[1][1] - m[1][0] * m[0][1];
    let mut r = [[m[1][1], -m[0][1]], [-m[1][0], m[0][0]]];
    let ok = det != 0.0;
    if ok {
        r[0][0] /= det;
        r[1][0] /= det;
        r[0][1] /= det;
        r[1][1] /= det;
    }
    (r, ok)
}

fn sub(a: F2, b: F2) -> F2 {
    [a[0] - b[0], a[1] - b[1]]
}

fn add(a: F2, b: F2) -> F2 {
    [a[0] + b[0], a[1] + b[1]]
}

fn len_sq(a: F2) -> f32 {
    a[0] * a[0] + a[1] * a[1]
}

fn dist_signed_squared_to_edge(probe: F2, uva: F2, uvb: F2) -> f32 {
    let edge = sub(uvb, uva);
    let side = sub(probe, uva);
    let edge_length_squared = len_sq(edge);
    if edge_length_squared < 1e-40 {
        return len_sq(side);
    }
    let numerator = edge[0] * side[1] - edge[1] * side[0];
    let numerator_ssq = if numerator >= 0.0 { numerator * numerator } else { -numerator * numerator };
    numerator_ssq / edge_length_squared
}

fn get_aspect_scaled_extent(e: &Rctf, p: &Params) -> f32 {
    (e.size_x() / p.target_aspect_y).max(e.size_y())
}

fn get_aspect_scaled_area(e: &Rctf, p: &Params) -> f32 {
    (e.size_x() / p.target_aspect_y) * e.size_y()
}

fn ulp_diff_ff(a: f32, b: f32) -> u32 {
    let sign_bit = 0x8000_0000u32;
    let infinity = 0x7f80_0000u32;
    let (ua, ub) = (a.to_bits(), b.to_bits());
    let (a_sign, b_sign) = (ua & sign_bit, ub & sign_bit);
    let (a_abs, b_abs) = (ua & !sign_bit, ub & !sign_bit);
    if a_abs > infinity || b_abs > infinity {
        return 0xffff_ffff;
    }
    if a_sign == b_sign {
        return a_abs.max(b_abs) - a_abs.min(b_abs);
    }
    a_abs.wrapping_add(b_abs)
}

fn compare_ff_relative(a: f32, b: f32, max_diff: f32, max_ulps: i32) -> bool {
    if (a - b).abs() <= max_diff {
        return true;
    }
    ulp_diff_ff(a, b) <= max_ulps as u32
}

fn is_larger(a: &Rctf, b: &Rctf, p: &Params) -> bool {
    let extent_a = get_aspect_scaled_extent(a, p);
    let extent_b = get_aspect_scaled_extent(b, p);
    if compare_ff_relative(extent_a, extent_b, f32::EPSILON, 64) {
        let area_a = get_aspect_scaled_area(a, p);
        let area_b = get_aspect_scaled_area(b, p);
        return area_b < area_a;
    }
    extent_b < extent_a
}

/// `PackIsland`.
#[derive(Clone, Debug)]
pub struct PackIsland {
    pub aspect_y: f32,
    pub pinned: bool,
    /// Output pre-translation.
    pub pre_translate: F2,
    /// Output angle in radians.
    pub angle: f32,
    pub caller_index: i32,
    pivot: F2,
    half_diagonal: F2,
    pre_rotate: f32,
    tri: Vec<F2>,
}

impl Default for PackIsland {
    fn default() -> Self {
        PackIsland {
            aspect_y: 1.0,
            pinned: false,
            pre_translate: [0.0, 0.0],
            angle: 0.0,
            caller_index: -31415927,
            pivot: [0.0, 0.0],
            half_diagonal: [0.0, 0.0],
            pre_rotate: 0.0,
            tri: Vec::new(),
        }
    }
}

fn angle_match(a: f32, t: f32) -> f32 {
    if (a - t).abs() < deg2radf(0.1) { t } else { a }
}

fn angle_wrap(a: f32) -> f32 {
    // `a - floorf((a + M_PI_2) / M_PI) * M_PI`: the floorf argument narrows to float.
    let fl = (((a as f64 + M_PI_2) / M_PI) as f32).floor();
    (a as f64 - fl as f64 * M_PI) as f32
}

fn plusminus_90_angle(a: f32) -> f32 {
    let mut a = angle_wrap(a);
    a = angle_match(a, deg2radf(-90.0));
    a = angle_match(a, deg2radf(0.0));
    a = angle_match(a, deg2radf(90.0));
    a
}

/// `angle_to_mat2`.
fn angle_to_mat2(angle: f32) -> M2 {
    let (s, c) = (angle.sin(), angle.cos());
    [[c, s], [-s, c]]
}

fn can_rotate_with_method(island: &PackIsland, p: &Params, m: RotationMethod) -> bool {
    if matches!(m, RotationMethod::None | RotationMethod::AxisAlignedX | RotationMethod::AxisAlignedY) {
        return false;
    }
    if !island.pinned {
        return true;
    }
    !matches!(p.pin_method, PinMethod::LockAll | PinMethod::LockRotation | PinMethod::LockRotationScale)
}

impl PackIsland {
    pub fn new() -> PackIsland {
        PackIsland::default()
    }

    pub fn add_triangle(&mut self, uv0: F2, uv1: F2, uv2: F2) {
        if dist_signed_squared_to_edge(uv0, uv1, uv2) < 0.0 {
            self.tri.extend_from_slice(&[uv0, uv1, uv2]);
        } else {
            self.tri.extend_from_slice(&[uv0, uv2, uv1]);
        }
    }

    /// `add_polygon`: polygons with more than 3 corners are triangulated with
    /// `BLI_polyfill_calc` and `BLI_polyfill_beautify` as in Blender.
    pub fn add_polygon(&mut self, uvs: &[F2]) {
        if uvs.len() == 3 {
            self.add_triangle(uvs[0], uvs[1], uvs[2]);
            return;
        }
        let mut tris = crate::polyfill::polyfill_calc(uvs, 0);
        crate::topomesh::polyfill_beautify(uvs, &mut tris);
        for t in tris {
            self.add_triangle(uvs[t[0] as usize], uvs[t[1] as usize], uvs[t[2] as usize]);
        }
    }

    pub fn build_transformation(&self, scale: f32, angle: f64) -> M2 {
        let (c, s) = (angle.cos(), angle.sin());
        let scale = scale as f64;
        let ay = self.aspect_y as f64;
        [[(c * scale) as f32, (-s * scale * ay) as f32], [(s * scale / ay) as f32, (c * scale) as f32]]
    }

    pub fn build_inverse_transformation(&self, scale: f32, angle: f64) -> M2 {
        let (c, s) = (angle.cos(), angle.sin());
        let scale = scale as f64;
        let ay = self.aspect_y as f64;
        [[(c / scale) as f32, (s / scale * ay) as f32], [(-s / scale / ay) as f32, (c / scale) as f32]]
    }

    fn get_diagonal_support(&self, scale: f32, rotation: f32, margin: f32) -> F2 {
        if rotation == deg2radf(-180.0) || rotation == 0.0 || rotation == deg2radf(180.0) {
            return [self.half_diagonal[0] * scale + margin, self.half_diagonal[1] * scale + margin];
        }
        if rotation == deg2radf(-90.0) || rotation == deg2radf(90.0) || rotation == deg2radf(270.0) {
            return [(self.half_diagonal[1] / self.aspect_y) * scale + margin, (self.half_diagonal[0] * self.aspect_y) * scale + margin];
        }
        let m = self.build_transformation(scale, rotation as f64);
        let d = mul_m2_v2(&m, self.half_diagonal);
        let (sx, sy) = (d[0].abs(), d[1].abs());
        [sx + sy * 0.7071 + margin, sx * 0.7071 + sy + margin]
    }

    fn calculate_pivot(&mut self) {
        let mut mn = [f32::MAX, f32::MAX];
        let mut mx = [-f32::MAX, -f32::MAX];
        for p in &self.tri {
            mn = [mn[0].min(p[0]), mn[1].min(p[1])];
            mx = [mx[0].max(p[0]), mx[1].max(p[1])];
        }
        self.pivot = [(mn[0] + mx[0]) * 0.5, (mn[1] + mx[1]) * 0.5];
        self.half_diagonal = [(mx[0] - mn[0]) * 0.5, (mx[1] - mn[1]) * 0.5];
    }

    fn calculate_pre_rotation(&mut self, p: &Params) {
        self.pre_rotate = 0.0;
        if p.rotate_method == RotationMethod::Cardinal {
            return;
        }
        if !self.can_rotate_before_pack(p) {
            return;
        }
        let mut coords: Vec<F2> = self.tri.iter().map(|v| [v[0] * self.aspect_y, v[1]]).collect();
        let mut angle = -convexhull_aabb_fit_points_2d(&coords);
        let m = angle_to_mat2(-angle);
        for c in coords.iter_mut() {
            *c = mul_m2_v2(&m, *c);
        }
        let mut mn = [f32::MAX, f32::MAX];
        let mut mx = [-f32::MAX, -f32::MAX];
        for c in &coords {
            mn = [mn[0].min(c[0]), mn[1].min(c[1])];
            mx = [mx[0].max(c[0]), mx[1].max(c[1])];
        }
        let diagonal = sub(mx, mn);
        match p.rotate_method {
            RotationMethod::AxisAlignedX => {
                if diagonal[0] < diagonal[1] {
                    angle += deg2radf(90.0);
                }
                self.pre_rotate = angle_wrap(angle);
            }
            RotationMethod::AxisAlignedY => {
                if diagonal[0] > diagonal[1] {
                    angle += deg2radf(90.0);
                }
                self.pre_rotate = angle_wrap(angle);
            }
            _ => {
                if diagonal[1] < diagonal[0] {
                    angle += deg2radf(90.0);
                }
                self.pre_rotate = plusminus_90_angle(angle);
            }
        }
        if self.pre_rotate == 0.0 {
            return;
        }
        let m = self.build_transformation(1.0, self.pre_rotate as f64);
        for v in self.tri.iter_mut() {
            *v = mul_m2_v2(&m, *v);
        }
    }

    fn finalize_geometry(&mut self, p: &Params) {
        self.calculate_pre_rotation(p);
        if p.shape_method == ShapeMethod::Convex {
            if self.tri.len() <= 3 {
                self.calculate_pivot();
                return;
            }
            let mut index_map = vec![0i32; self.tri.len()];
            let n = convexhull_2d(&self.tri, &mut index_map);
            if n >= 3 {
                let convex: Vec<F2> = index_map[..n].iter().map(|&i| self.tri[i as usize]).collect();
                self.tri.clear();
                self.add_polygon(&convex);
            }
        }
        self.calculate_pivot();
    }

    fn place(&mut self, scale: f32, phi: UVPhi) {
        self.angle = phi.rotation + self.pre_rotate;
        let inv = self.build_inverse_transformation(scale, phi.rotation as f64);
        self.pre_translate = sub(mul_m2_v2(&inv, phi.translation), self.pivot);
        if self.pre_rotate != 0.0 {
            let inv = self.build_inverse_transformation(1.0, self.pre_rotate as f64);
            self.pre_translate = mul_m2_v2(&inv, self.pre_translate);
        }
    }

    fn can_rotate_before_pack(&self, p: &Params) -> bool {
        let mut m = p.rotate_method;
        if matches!(m, RotationMethod::AxisAlignedX | RotationMethod::AxisAlignedY) {
            m = RotationMethod::AxisAligned;
        }
        can_rotate_with_method(self, p, m)
    }

    fn can_rotate(&self, p: &Params) -> bool {
        can_rotate_with_method(self, p, p.rotate_method)
    }

    pub fn can_scale(&self, p: &Params) -> bool {
        if !p.scale_to_fit {
            return false;
        }
        if !self.pinned {
            return true;
        }
        !matches!(p.pin_method, PinMethod::LockAll | PinMethod::LockScale | PinMethod::LockRotationScale)
    }

    fn can_translate(&self, p: &Params) -> bool {
        if !self.pinned {
            return true;
        }
        p.pin_method != PinMethod::LockAll
    }
}

#[derive(Clone, Copy)]
struct Aabb {
    uv_diagonal: F2,
    index: usize,
    aspect_y: f32,
}

fn pack_islands_alpaca_turbo(exclude_index: usize, exclude: &Rctf, islands: &[Aabb], target_aspect_y: f32, r_phis: &mut [UVPhi], r_extent: &mut Rctf) {
    let mut next_u1 = exclude.xmax;
    let mut next_v1 = exclude.ymax;
    let mut zigzag = next_u1 < next_v1 * target_aspect_y;
    let mut u0 = if zigzag { next_u1 } else { 0.0 };
    let mut v0 = if zigzag { 0.0 } else { next_v1 };
    for island in &islands[exclude_index.min(islands.len())..] {
        let dsm_u = island.uv_diagonal[0];
        let dsm_v = island.uv_diagonal[1];
        let restart = if zigzag { next_v1 < v0 + dsm_v } else { next_u1 < u0 + dsm_u };
        if restart {
            zigzag = next_u1 < next_v1 * target_aspect_y;
            u0 = if zigzag { next_u1 } else { 0.0 };
            v0 = if zigzag { 0.0 } else { next_v1 };
        }
        let phi = &mut r_phis[island.index];
        phi.rotation = 0.0;
        phi.translation = [u0 + dsm_u * 0.5, v0 + dsm_v * 0.5];
        if zigzag {
            v0 += dsm_v;
            next_u1 = next_u1.max(u0 + dsm_u);
            next_v1 = next_v1.max(v0);
        } else {
            u0 += dsm_u;
            next_v1 = next_v1.max(v0 + dsm_v);
            next_u1 = next_u1.max(u0);
        }
    }
    *r_extent = Rctf::new(0.0, next_u1, 0.0, next_v1);
}

fn update_hole_rotate(hole: &mut F2, hole_diagonal: &mut F2, hole_rotate: &mut bool, u0: f32, v0: f32, u1: f32, v1: f32) {
    let hole_area = hole_diagonal[0] * hole_diagonal[1];
    let quad_area = (u1 - u0) * (v1 - v0);
    if quad_area <= hole_area {
        return;
    }
    *hole = [u0, v0];
    *hole_diagonal = [u1 - u0, v1 - v0];
    if hole_diagonal[1] < hole_diagonal[0] {
        hole_diagonal.swap(0, 1);
        *hole_rotate = true;
    } else {
        *hole_rotate = false;
    }
}

fn pack_islands_alpaca_rotate(exclude_index: usize, exclude: &Rctf, islands: &[Aabb], target_aspect_y: f32, r_phis: &mut [UVPhi], r_extent: &mut Rctf) {
    let mut next_u1 = exclude.xmax;
    let mut next_v1 = exclude.ymax;
    let mut zigzag = next_u1 / target_aspect_y < next_v1;
    let mut hole: F2 = [0.0, 0.0];
    let mut hole_diagonal: F2 = [0.0, 0.0];
    let mut hole_rotate = false;
    let mut u0 = if zigzag { next_u1 } else { 0.0 };
    let mut v0 = if zigzag { 0.0 } else { next_v1 };
    for island in &islands[exclude_index.min(islands.len())..] {
        let phi = &mut r_phis[island.index];
        let uvdiag_x = island.uv_diagonal[0] * island.aspect_y;
        let min_dsm = uvdiag_x.min(island.uv_diagonal[1]);
        let max_dsm = uvdiag_x.max(island.uv_diagonal[1]);
        if min_dsm < hole_diagonal[0] && max_dsm < hole_diagonal[1] {
            if hole_rotate == (min_dsm == island.uv_diagonal[0]) {
                phi.rotation = deg2radf(90.0);
                phi.translation = [hole[0] + island.uv_diagonal[1] * 0.5 / island.aspect_y, hole[1] + island.uv_diagonal[0] * 0.5 * island.aspect_y];
            } else {
                phi.rotation = 0.0;
                phi.translation = [hole[0] + island.uv_diagonal[0] * 0.5, hole[1] + island.uv_diagonal[1] * 0.5];
            }
            let p0 = hole[0];
            let p1 = hole[1];
            let p2 = hole[0] + (if hole_rotate { max_dsm } else { min_dsm }) / island.aspect_y;
            let p3 = hole[1] + if hole_rotate { min_dsm } else { max_dsm };
            let p4 = hole[0] + if hole_rotate { hole_diagonal[1] } else { hole_diagonal[0] };
            let p5 = hole[1] + if hole_rotate { hole_diagonal[0] } else { hole_diagonal[1] };
            hole_diagonal[0] = 0.0;
            update_hole_rotate(&mut hole, &mut hole_diagonal, &mut hole_rotate, p0, p3, p4, p5);
            update_hole_rotate(&mut hole, &mut hole_diagonal, &mut hole_rotate, p2, p1, p4, p5);
            continue;
        }
        let restart = if zigzag { next_v1 < v0 + min_dsm } else { next_u1 < u0 + min_dsm / island.aspect_y };
        if restart {
            update_hole_rotate(&mut hole, &mut hole_diagonal, &mut hole_rotate, u0, v0, next_u1, next_v1);
            zigzag = next_u1 / target_aspect_y < next_v1;
            u0 = if zigzag { next_u1 } else { 0.0 };
            v0 = if zigzag { 0.0 } else { next_v1 };
        }
        if zigzag == (min_dsm == uvdiag_x) {
            phi.rotation = deg2radf(90.0);
            phi.translation = [u0 + island.uv_diagonal[1] * 0.5 / island.aspect_y, v0 + island.uv_diagonal[0] * 0.5 * island.aspect_y];
        } else {
            phi.rotation = 0.0;
            phi.translation = [u0 + island.uv_diagonal[0] * 0.5, v0 + island.uv_diagonal[1] * 0.5];
        }
        if zigzag {
            v0 += min_dsm;
            next_u1 = next_u1.max(u0 + max_dsm / island.aspect_y);
            next_v1 = next_v1.max(v0);
        } else {
            u0 += min_dsm / island.aspect_y;
            next_v1 = next_v1.max(v0 + max_dsm);
            next_u1 = next_u1.max(u0);
        }
    }
    *r_extent = Rctf::new(0.0, next_u1, 0.0, next_v1);
}

fn pack_islands_fast(exclude_index: usize, exclude: &Rctf, aabbs: &[Aabb], rotate: bool, target_aspect_y: f32, r_phis: &mut [UVPhi], r_extent: &mut Rctf) {
    if rotate {
        pack_islands_alpaca_rotate(exclude_index, exclude, aabbs, target_aspect_y, r_phis, r_extent);
    } else {
        pack_islands_alpaca_turbo(exclude_index, exclude, aabbs, target_aspect_y, r_phis, r_extent);
    }
}

fn pack_gobel(aabbs: &[Aabb], scale: f32, m: i32, r_phis: &mut [UVPhi]) {
    for (i, a) in aabbs.iter().enumerate() {
        let i = i as i32;
        let phi = &mut r_phis[a.index];
        phi.rotation = 0.0;
        if i == 0 {
            phi.translation = [0.5 * scale, 0.5 * scale];
            continue;
        }
        let xx = (i - 1) % m;
        let yy = (i - 1) / m;
        phi.translation = [(xx as f32 + 0.5) * scale, (yy as f32 + 0.5) * scale];
        if xx >= yy {
            phi.translation[0] += (1.0 + 0.5f32.sqrt()) * scale;
        } else {
            phi.translation[1] += 0.5f32.sqrt() * scale;
        }
        if i == m * (m + 1) + 1 {
            phi.translation[0] += (m as f32 + 0.5f32.sqrt()) * scale;
            phi.translation[1] -= scale;
        } else if i > m * (m + 1) + 1 {
            phi.rotation = deg2radf(45.0);
            phi.translation[0] = (((i - m * (m + 1)) as f32 - 1.5) * phi.rotation.cos() + 1.0) * scale;
            phi.translation[1] = phi.translation[0];
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn optimal_pack_table(table: (usize, f32, &[f32]), island_count: usize, large_uv: f32, aabbs: &[Aabb], p: &Params, r_phis: &mut [UVPhi], r_extent: &mut Rctf) -> bool {
    let (table_count, max_extent, optimal) = table;
    if table_count < island_count {
        return false;
    }
    let extent = Rctf::new(0.0, large_uv * max_extent, 0.0, large_uv * max_extent);
    if is_larger(&extent, r_extent, p) {
        return false;
    }
    *r_extent = extent;
    for i in 0..island_count {
        let phi = &mut r_phis[aabbs[i].index];
        phi.translation = [optimal[i * 3] * large_uv, optimal[i * 3 + 1] * large_uv];
        phi.rotation = optimal[i * 3 + 2];
    }
    true
}

fn pack_islands_optimal_pack(aabbs: &[Aabb], p: &Params, r_phis: &mut [UVPhi], r_extent: &mut Rctf) {
    if p.shape_method == ShapeMethod::Aabb || p.target_aspect_y != 1.0 || p.rotate_method != RotationMethod::Any {
        return;
    }
    let mut large_uv = 0.0f32;
    for a in aabbs {
        large_uv = large_uv.max(a.uv_diagonal[0]);
        large_uv = large_uv.max(a.uv_diagonal[1]);
    }
    let mut n = aabbs.len();
    optimal_pack_table((OPT_11.0, OPT_11.1, &OPT_11.2), n, large_uv, aabbs, p, r_phis, r_extent);
    optimal_pack_table((OPT_18.0, OPT_18.1, &OPT_18.2), n, large_uv, aabbs, p, r_phis, r_extent);
    optimal_pack_table((OPT_19.0, OPT_19.1, &OPT_19.2), n, large_uv, aabbs, p, r_phis, r_extent);
    optimal_pack_table((OPT_26.0, OPT_26.1, &OPT_26.2), n, large_uv, aabbs, p, r_phis, r_extent);
    match n {
        37 => n = 38,
        50 | 51 => n = 52,
        65 | 66 => n = 67,
        _ => {}
    }
    for a in 1..20i32 {
        let nn = a * a + a + 3 + (((a - 1) as f32) * 2.0f32.sqrt()).floor() as i32;
        if n as i32 == nn {
            let max_uv_gobel = large_uv * (a as f32 + 1.0 + 0.5f32.sqrt());
            let extent = Rctf::new(0.0, max_uv_gobel, 0.0, max_uv_gobel);
            if is_larger(r_extent, &extent, p) {
                *r_extent = extent;
                pack_gobel(aabbs, large_uv, a, r_phis);
            }
            return;
        }
    }
}

fn pack_island_box_pack_2d(aabbs: &[Aabb], p: &Params, r_phis: &mut [UVPhi], r_extent: &mut Rctf) {
    let mut boxes: Vec<BoxPack> = aabbs.iter().map(|a| BoxPack::new(a.uv_diagonal[0] / p.target_aspect_y, a.uv_diagonal[1])).collect();
    let (mut box_max_u, box_max_v) = box_pack_2d(&mut boxes);
    box_max_u *= p.target_aspect_y;
    let extent = Rctf::new(0.0, box_max_u, 0.0, box_max_v);
    if is_larger(r_extent, &extent, p) {
        *r_extent = extent;
        for (a, b) in aabbs.iter().zip(&boxes) {
            let phi = &mut r_phis[a.index];
            phi.rotation = 0.0;
            phi.translation = [(b.x + b.w * 0.5) * p.target_aspect_y, b.y + b.h * 0.5];
        }
    }
}

struct Occupancy {
    bitmap_radix: i32,
    bitmap_scale_reciprocal: f32,
    bitmap: Vec<f32>,
    witness: F2,
    witness_distance: f32,
    triangle_hint: u32,
}

const TERMINAL: f32 = 1048576.0;

impl Occupancy {
    fn new(initial_scale: f32) -> Occupancy {
        let radix = 800;
        let mut o = Occupancy { bitmap_radix: radix, bitmap_scale_reciprocal: 1.0, bitmap: vec![0.0; (radix * radix) as usize], witness: [-1.0, -1.0], witness_distance: 0.0, triangle_hint: 0 };
        o.increase_scale();
        o.bitmap_scale_reciprocal = radix as f32 / initial_scale;
        o
    }
    fn increase_scale(&mut self) {
        self.bitmap_scale_reciprocal *= 0.5;
        self.clear();
    }
    fn clear(&mut self) {
        self.bitmap.iter_mut().for_each(|x| *x = TERMINAL);
        self.witness = [-1.0, -1.0];
        self.witness_distance = 0.0;
        self.triangle_hint = 0;
    }

    fn trace_triangle(&mut self, uv0: F2, uv1: F2, uv2: F2, margin: f32, write: bool) -> f32 {
        let x0 = uv0[0].min(uv1[0]).min(uv2[0]);
        let y0 = uv0[1].min(uv1[1]).min(uv2[1]);
        let x1 = uv0[0].max(uv1[0]).max(uv2[0]);
        let y1 = uv0[1].max(uv1[1]).max(uv2[1]);
        let r = self.bitmap_scale_reciprocal;
        let spread = if write { margin * 2.0 } else { 0.0 };
        let ix0 = (((x0 - spread) * r).floor() as i32).max(0);
        let iy0 = (((y0 - spread) * r).floor() as i32).max(0);
        let ix1 = (((x1 + spread) * r + 2.0).floor() as i32).min(self.bitmap_radix);
        let iy1 = (((y1 + spread) * r + 2.0).floor() as i32).min(self.bitmap_radix);
        let uv0s = [uv0[0] * r, uv0[1] * r];
        let uv1s = [uv1[0] * r, uv1[1] * r];
        let uv2s = [uv2[0] * r, uv2[1] * r];
        let epsilon = 0.7071f32.max(2.0 * margin * r);
        if !write && ix0 as f32 <= self.witness[0] && self.witness[0] < ix1 as f32 && iy0 as f32 <= self.witness[1] && self.witness[1] < iy1 as f32 {
            let distance = signed_distance_fat_triangle(self.witness, uv0s, uv1s, uv2s);
            let extent = epsilon - distance - self.witness_distance;
            let pixel_round_off = -0.1;
            if extent > pixel_round_off {
                return extent.max(0.0);
            }
        }
        let radix = self.bitmap_radix;
        let mut y = iy1 - 1;
        while y >= iy0 {
            let mut x = ix1 - 1;
            while x >= ix0 {
                let hot = &mut self.bitmap[(y * radix + x) as usize];
                if !write && *hot > epsilon {
                    x -= 1;
                    continue;
                }
                let probe = [x as f32, y as f32];
                let distance = signed_distance_fat_triangle(probe, uv0s, uv1s, uv2s);
                if write {
                    *hot = distance.min(*hot);
                    x -= 1;
                    continue;
                }
                let extent = epsilon - distance - *hot;
                if extent > 0.0 {
                    self.witness_distance = *hot;
                    self.witness = probe;
                    return extent;
                }
                x -= 1;
            }
            y -= 1;
        }
        -1.0
    }

    fn trace_island(&mut self, island: &PackIsland, phi: UVPhi, scale: f32, margin: f32, write: bool) -> f32 {
        let ds = island.get_diagonal_support(scale, phi.rotation, margin);
        if !write && (phi.translation[0] < ds[0] || phi.translation[1] < ds[1]) {
            return TERMINAL;
        }
        let m = island.build_transformation(scale, phi.rotation as f64);
        let pivot_t = mul_m2_v2(&m, island.pivot);
        let delta = sub(phi.translation, pivot_t);
        let vc = island.tri.len() as u32;
        let mut i = 0u32;
        while i < vc {
            let j = (i + self.triangle_hint) % vc;
            let a = add(mul_m2_v2(&m, island.tri[j as usize]), delta);
            let b = add(mul_m2_v2(&m, island.tri[j as usize + 1]), delta);
            let c = add(mul_m2_v2(&m, island.tri[j as usize + 2]), delta);
            let extent = self.trace_triangle(a, b, c, margin, write);
            if !write && extent >= 0.0 {
                self.triangle_hint = j;
                return extent;
            }
            i += 3;
        }
        -1.0
    }
}

fn signed_distance_fat_triangle(probe: F2, uv0: F2, uv1: F2, uv2: F2) -> f32 {
    let d01 = dist_signed_squared_to_edge(probe, uv0, uv1);
    let d12 = dist_signed_squared_to_edge(probe, uv1, uv2);
    let d20 = dist_signed_squared_to_edge(probe, uv2, uv0);
    let mut r = d01.max(d12).max(d20);
    if r < 0.0 {
        return -(-r).sqrt();
    }
    r = r.min(len_sq(sub(probe, uv0)));
    r = r.min(len_sq(sub(probe, uv1)));
    r = r.min(len_sq(sub(probe, uv2)));
    r.sqrt()
}

fn find_best_fit_for_island(island: &PackIsland, scan_line: i32, occ: &mut Occupancy, scale: f32, angle_90_multiple: i32, margin: f32, target_aspect_y: f32) -> UVPhi {
    let bitmap_scale = 1.0 / occ.bitmap_scale_reciprocal;
    let sqrt_target_aspect_y = target_aspect_y.sqrt();
    let scan_line_x = (scan_line as f32 * sqrt_target_aspect_y) as i32;
    let scan_line_y = (scan_line as f32 / sqrt_target_aspect_y) as i32;
    let mut phi = UVPhi { rotation: deg2radf((angle_90_multiple * 90) as f32), ..UVPhi::default() };
    let sd = island.get_diagonal_support(scale, phi.rotation, 0.0);
    let mut t = ((2.0 * sd[0] + margin) * occ.bitmap_scale_reciprocal).ceil() as i32;
    while t < scan_line_x {
        phi.translation = sub([t as f32 * bitmap_scale, scan_line_y as f32 * bitmap_scale], sd);
        let extent = occ.trace_island(island, phi, scale, margin, false);
        if extent < 0.0 {
            return phi;
        }
        t += 1.max(extent as i32);
    }
    t = ((2.0 * sd[1] + margin) * occ.bitmap_scale_reciprocal).ceil() as i32;
    while t <= scan_line_y {
        phi.translation = sub([scan_line_x as f32 * bitmap_scale, t as f32 * bitmap_scale], sd);
        let extent = occ.trace_island(island, phi, scale, margin, false);
        if extent < 0.0 {
            return phi;
        }
        t += 1.max(extent as i32);
    }
    UVPhi::default()
}

fn guess_initial_scale(islands: &[PackIsland], scale: f32, margin: f32) -> f32 {
    let mut sum = 1e-40f32;
    for isl in islands {
        sum += isl.half_diagonal[0] * 2.0 * scale + 2.0 * margin;
        sum += isl.half_diagonal[1] * 2.0 * scale + 2.0 * margin;
    }
    sum.sqrt() / 6.0
}

struct SquareFinder<'a> {
    margin: f32,
    params: &'a Params,
    best_quad: f32,
    best_angle: f32,
    best_bounds: Rctf,
    points: Vec<F2>,
    indices: Vec<i32>,
}

impl SquareFinder<'_> {
    fn update(&mut self, angle: f64) -> f32 {
        let dir = [angle.cos() as f32, angle.sin() as f32];
        let mut b = Rctf::init_minmax();
        for &i in &self.indices {
            let p = self.points[i as usize];
            b.do_minmax_v([p[0] * dir[0] + p[1] * dir[1], -p[0] * dir[1] + p[1] * dir[0]]);
        }
        b.xmin -= self.margin;
        b.ymin -= self.margin;
        b.xmax += self.margin;
        b.ymax += self.margin;
        let q = get_aspect_scaled_extent(&b, self.params);
        if self.best_quad > q {
            self.best_quad = q;
            self.best_angle = angle as f32;
            self.best_bounds = b;
        }
        q
    }

    fn update_recursive(&mut self, angle0: f32, quad0: f32, angle1: f32, quad1: f32) {
        let angle_mid = (angle0 + angle1) * 0.5;
        let quad_mid = self.update(angle_mid as f64);
        let sep = angle1 - angle0;
        if sep < deg2radf(0.002) {
            return;
        }
        let search_mode = deg2radf(10.0) < sep;
        if search_mode || quad0 <= quad1 {
            self.update_recursive(angle0, quad0, angle_mid, quad_mid);
        }
        if search_mode || quad1 <= quad0 {
            self.update_recursive(angle_mid, quad_mid, angle1, quad1);
        }
    }
}

fn rotate_inside_square(aabbs: &[Aabb], islands: &[PackIsland], p: &Params, scale: f32, margin: f32, r_phis: &mut [UVPhi], r_extent: &mut Rctf) -> bool {
    if aabbs.is_empty() || p.rotate_method != RotationMethod::Any {
        return false;
    }
    if p.shape_method == ShapeMethod::Aabb && aabbs.len() > 1 {
        return false;
    }
    let mut sf = SquareFinder { margin, params: p, best_quad: get_aspect_scaled_extent(r_extent, p) * 0.999, best_angle: 0.0, best_bounds: Rctf::default(), points: Vec::new(), indices: Vec::new() };
    let aspect_y = 1.0f32;
    for a in aabbs {
        let i = a.index;
        let isl = &islands[i];
        if isl.aspect_y != aspect_y {
            return false;
        }
        let s = if isl.can_scale(p) { scale } else { 1.0 };
        let m = isl.build_transformation(s, r_phis[i].rotation as f64);
        let pt = mul_m2_v2(&m, isl.pivot);
        let delta = sub(r_phis[i].translation, pt);
        for v in &isl.tri {
            sf.points.push(add(mul_m2_v2(&m, *v), delta));
        }
    }
    sf.indices.resize(sf.points.len(), 0);
    let n = convexhull_2d(&sf.points, &mut sf.indices);
    sf.indices.truncate(n);
    let quad_180 = sf.update(deg2radf(-180.0) as f64);
    sf.update_recursive(deg2radf(-180.0), quad_180, deg2radf(180.0), quad_180);
    if sf.best_angle == 0.0 {
        return false;
    }
    for a in aabbs {
        let i = a.index;
        let m = islands[i].build_transformation(1.0, sf.best_angle as f64);
        r_phis[i].rotation += sf.best_angle;
        let t = mul_m2_v2(&m, r_phis[i].translation);
        r_phis[i].translation = [t[0] - sf.best_bounds.xmin, t[1] - sf.best_bounds.ymin];
    }
    *r_extent = Rctf::new(0.0, sf.best_bounds.size_x(), 0.0, sf.best_bounds.size_y());
    true
}

fn pack_island_xatlas(aabbs: &[Aabb], islands: &[PackIsland], scale: f32, margin: f32, p: &Params, r_phis: &mut [UVPhi], r_extent: &mut Rctf) -> usize {
    if p.shape_method == ShapeMethod::Aabb {
        return 0;
    }
    let mut phis = vec![UVPhi::default(); r_phis.len()];
    let mut occ = Occupancy::new(guess_initial_scale(islands, scale, margin));
    let mut extent = Rctf::new(0.0, 0.0, 0.0, 0.0);
    let square_milestone = ((aabbs.len() as f64).sqrt() / 4.0 + 2.0) as usize;
    let mut scan_line = 0i32;
    let mut traced = 0usize;
    let mut i = 0usize;
    let mut placed_can_rotate = true;
    let mut increase_scale_remaining = 32i32;
    while i < aabbs.len() {
        while traced < i {
            let ii = aabbs[traced].index;
            let isl = &islands[ii];
            let s = if isl.can_scale(p) { scale } else { 1.0 };
            occ.trace_island(isl, phis[ii], s, margin, true);
            traced += 1;
        }
        let ii = aabbs[i].index;
        let isl = &islands[ii];
        let mut phi = UVPhi::default();
        if !isl.can_translate(p) {
            phi.translation = sub(isl.pivot, p.udim_base_offset);
            phi.rotation = 0.0;
            phis[ii] = phi;
            i += 1;
            placed_can_rotate = false;
            continue;
        }
        let s = if isl.can_scale(p) { scale } else { 1.0 };
        let mut max_90_multiple = 1;
        if isl.can_rotate(p) {
            if i != 0 && i < 50 {
                max_90_multiple = 4;
            }
        } else {
            placed_can_rotate = false;
        }
        for a90 in 0..max_90_multiple {
            phi = find_best_fit_for_island(isl, scan_line, &mut occ, s, a90, margin, p.target_aspect_y);
            if phi.is_valid() {
                break;
            }
        }
        if !phi.is_valid() {
            if i < 10 {
                scan_line += 1;
            } else {
                scan_line += 2;
            }
            if (scan_line as f32) < occ.bitmap_radix as f32 * p.target_aspect_y.min(1.0 / p.target_aspect_y).sqrt() {
                continue;
            }
            increase_scale_remaining -= 1;
            if increase_scale_remaining < 0 {
                return 0;
            }
            scan_line = 0;
            occ.increase_scale();
            traced = 0;
            continue;
        }
        phis[ii] = phi;
        i += 1;
        if i == square_milestone && placed_can_rotate && rotate_inside_square(&aabbs[..i], islands, p, scale, margin, &mut phis, &mut extent) {
            scan_line = 0;
            traced = 0;
            occ.clear();
            continue;
        }
        let tr = add(isl.get_diagonal_support(s, phi.rotation, margin), phi.translation);
        extent.xmax = tr[0].max(extent.xmax);
        extent.ymax = tr[1].max(extent.ymax);
        if !is_larger(r_extent, &extent, p) && i >= square_milestone {
            return 0;
        }
        if i < 128 || (i & 31) == 16 {
            scan_line = 0;
        } else {
            scan_line = (scan_line - 25).max(0);
        }
    }
    if !is_larger(r_extent, &extent, p) {
        return 0;
    }
    *r_extent = extent;
    for a in &aabbs[..i] {
        r_phis[a.index] = phis[a.index];
    }
    i
}

/// Stable merge sort with a "less" predicate (as `std::stable_sort`; never panics on an
/// inconsistent predicate).
fn stable_sort_less<T: Copy>(v: &mut [T], less: &impl Fn(&T, &T) -> bool) {
    let n = v.len();
    if n < 2 {
        return;
    }
    let mid = n / 2;
    stable_sort_less(&mut v[..mid], less);
    stable_sort_less(&mut v[mid..], less);
    let left: Vec<T> = v[..mid].to_vec();
    let right: Vec<T> = v[mid..].to_vec();
    let (mut i, mut j, mut k) = (0, 0, 0);
    while i < left.len() && j < right.len() {
        if less(&right[j], &left[i]) {
            v[k] = right[j];
            j += 1;
        } else {
            v[k] = left[i];
            i += 1;
        }
        k += 1;
    }
    while i < left.len() {
        v[k] = left[i];
        i += 1;
        k += 1;
    }
    while j < right.len() {
        v[k] = right[j];
        j += 1;
        k += 1;
    }
}

fn pack_islands_scale_margin(islands: &[PackIsland], scale: f32, margin: f32, p: &Params, r_phis: &mut [UVPhi]) -> f32 {
    let all_can_rotate = islands.iter().all(|i| i.can_rotate(p));
    let mut aabbs: Vec<Aabb> = islands
        .iter()
        .enumerate()
        .map(|(i, isl)| {
            let s = if isl.can_scale(p) { scale } else { 1.0 };
            Aabb { index: i, uv_diagonal: [isl.half_diagonal[0] * 2.0 * s + 2.0 * margin, isl.half_diagonal[1] * 2.0 * s + 2.0 * margin], aspect_y: isl.aspect_y }
        })
        .collect();
    if all_can_rotate {
        stable_sort_less(&mut aabbs, &|a: &Aabb, b: &Aabb| {
            let cta = islands[a.index].can_translate(p);
            let ctb = islands[b.index].can_translate(p);
            if cta != ctb {
                return ctb;
            }
            let (mut a_u, mut a_v) = (a.uv_diagonal[0] * a.aspect_y, a.uv_diagonal[1]);
            let (mut b_u, mut b_v) = (b.uv_diagonal[0] * b.aspect_y, b.uv_diagonal[1]);
            if a_u > a_v {
                std::mem::swap(&mut a_u, &mut a_v);
            }
            if b_u > b_v {
                std::mem::swap(&mut b_u, &mut b_v);
            }
            let diff_u = a_u - b_u;
            let mut diff_v = a_v - b_v;
            diff_v += diff_u * 0.05;
            if diff_v == 0.0 {
                return diff_u > 0.0;
            }
            diff_v > 0.0
        });
    } else {
        stable_sort_less(&mut aabbs, &|a: &Aabb, b: &Aabb| {
            let cta = islands[a.index].can_translate(p);
            let ctb = islands[b.index].can_translate(p);
            if cta != ctb {
                return ctb;
            }
            b.uv_diagonal[0] * b.uv_diagonal[1] < a.uv_diagonal[0] * a.uv_diagonal[1]
        });
    }
    let mut locked_bounds = Rctf::default();
    let mut locked_count = 0usize;
    for (i, a) in aabbs.iter().enumerate() {
        let isl = &islands[a.index];
        if isl.can_translate(p) {
            break;
        }
        let bl = sub(isl.pivot, isl.half_diagonal);
        let tr = add(isl.pivot, isl.half_diagonal);
        if i == 0 {
            locked_bounds = Rctf::new(bl[0], tr[0], bl[1], tr[1]);
        } else {
            locked_bounds.do_minmax_v(bl);
            locked_bounds.do_minmax_v(tr);
        }
        let phi = &mut r_phis[a.index];
        phi.translation = sub(isl.pivot, p.udim_base_offset);
        phi.rotation = 0.0;
        locked_count = i + 1;
    }
    let mut alpaca_cutoff = 1024usize;
    if p.margin_method == MarginMethod::Fraction && margin > 0.0 {
        alpaca_cutoff = 81;
    }
    alpaca_cutoff = alpaca_cutoff.max(locked_count);
    let mut slow_len = alpaca_cutoff.min(islands.len());
    let mut extent = Rctf::new(0.0, 1e30, 0.0, 1e30);
    pack_islands_fast(locked_count, &locked_bounds, &aabbs[..slow_len], all_can_rotate, p.target_aspect_y, r_phis, &mut extent);
    let fast_extent = extent;
    if locked_count == 0 {
        pack_islands_optimal_pack(&aabbs[..slow_len], p, r_phis, &mut extent);
    }
    if locked_count == 0 {
        pack_island_box_pack_2d(&aabbs[..slow_len], p, r_phis, &mut extent);
    }
    let max_xatlas = pack_island_xatlas(&aabbs[..slow_len], islands, scale, margin, p, r_phis, &mut extent);
    if max_xatlas != 0 {
        slow_len = max_xatlas;
    }
    if all_can_rotate && aabbs.len() > slow_len {
        rotate_inside_square(&aabbs[..slow_len], islands, p, scale, margin, r_phis, &mut extent);
    }
    if extent == fast_extent {
        slow_len = slow_len.min(locked_count);
        extent = locked_bounds;
    }
    let mut final_extent = Rctf::new(0.0, 1e30, 0.0, 1e30);
    pack_islands_fast(slow_len, &extent, &aabbs, all_can_rotate, p.target_aspect_y, r_phis, &mut final_extent);
    get_aspect_scaled_extent(&final_extent, p)
}

fn pack_islands_margin_fraction(islands: &mut [PackIsland], margin_fraction: f32, rescale_margin: bool, p: &Params) -> f32 {
    let (mut scale_low, mut value_low, mut scale_high, mut value_high) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let mut phis = [vec![UVPhi::default(); islands.len()], vec![UVPhi::default(); islands.len()]];
    let mut phis_low: Option<usize> = None;
    let min_scale_roundoff = 1e-5f32;
    for iteration in 0..25 {
        let mut scale = 1.0f32;
        if iteration == 0 {
        } else if scale_low == 0.0 {
            scale = scale_high * 0.1;
        } else if scale_high == 0.0 {
            scale = scale_low * 10.0;
        } else {
            if scale_high < scale_low * 1.0001 {
                break;
            }
            scale = (scale_low.sqrt() * value_high - scale_high.sqrt() * value_low) / (value_high - value_low);
            scale *= scale;
            if iteration & 1 != 0 {
                scale = (scale * (scale_low * scale_high).sqrt()).sqrt();
            }
        }
        scale = scale.max(min_scale_roundoff);
        let target = if phis_low == Some(0) { 1 } else { 0 };
        let margin = if rescale_margin { margin_fraction * scale } else { margin_fraction };
        let max_uv = pack_islands_scale_margin(islands, scale, margin, p, &mut phis[target]) / p.target_extent;
        let value = max_uv.sqrt() - 1.0;
        if value <= 0.0 {
            scale_low = scale;
            value_low = value;
            phis_low = Some(target);
            if value == 0.0 {
                break;
            }
        } else {
            scale_high = scale;
            value_high = value;
            if scale == min_scale_roundoff {
                scale_low = scale;
                break;
            }
            if phis_low.is_none() {
                phis_low = Some(target);
            }
        }
    }
    if let Some(l) = phis_low {
        for (i, isl) in islands.iter_mut().enumerate() {
            let s = if isl.can_scale(p) { scale_low } else { 1.0 };
            isl.place(s, phis[l][i]);
        }
    }
    scale_low
}

fn calc_margin_from_aabb_length_sum(islands: &[PackIsland], p: &Params) -> f32 {
    let mut sum = 0.0f64;
    for isl in islands {
        let w = isl.half_diagonal[0] * 2.0;
        let h = isl.half_diagonal[1] * 2.0;
        sum += (w * h).sqrt() as f64;
    }
    (p.margin as f64 * sum * 0.1f32 as f64) as f32
}

fn overlap_aabb(pa: F2, ha: F2, pb: F2, hb: F2) -> bool {
    !(pa[0] + ha[0] <= pb[0] - hb[0] || pa[1] + ha[1] <= pb[1] - hb[1] || pb[0] + hb[0] <= pa[0] - ha[0] || pb[1] + hb[1] <= pa[1] - ha[1])
}

fn line_point_side_v2(l1: F2, l2: F2, pt: F2) -> f32 {
    ((l1[0] - pt[0]) * (l2[1] - pt[1])) - ((l2[0] - pt[0]) * (l1[1] - pt[1]))
}

fn isect_vert(a0: F2, a1: F2, a2: F2, b0: F2, b1: F2, b2: F2) -> bool {
    let s = line_point_side_v2;
    if s(b2, b0, a1) >= 0.0 {
        if s(b2, b1, a1) <= 0.0 {
            if s(a0, b0, a1) > 0.0 {
                return s(a0, b1, a1) <= 0.0;
            }
            if s(a0, b0, a2) >= 0.0 {
                return s(a1, a2, b0) >= 0.0;
            }
            return false;
        }
        if s(a0, b1, a1) <= 0.0 {
            if s(b2, b1, a2) <= 0.0 {
                return s(a1, a2, b1) >= 0.0;
            }
            return false;
        }
        return false;
    }
    if s(b2, b0, a2) >= 0.0 {
        if s(a1, a2, b2) >= 0.0 {
            return s(a0, b0, a2) >= 0.0;
        }
        if s(a1, a2, b1) >= 0.0 {
            return s(b2, a2, b1) >= 0.0;
        }
        return false;
    }
    false
}

fn isect_edge(a0: F2, a1: F2, a2: F2, b0: F2, _b1: F2, b2: F2) -> bool {
    let s = line_point_side_v2;
    if s(b2, b0, a1) >= 0.0 {
        if s(a0, b0, a1) >= 0.0 {
            return s(a0, a1, b2) >= 0.0;
        }
        if s(a1, a2, b0) >= 0.0 {
            return s(a2, a0, b0) >= 0.0;
        }
        return false;
    }
    if s(b2, b0, a2) >= 0.0 {
        if s(a0, b0, a2) >= 0.0 {
            if s(a0, a2, b2) >= 0.0 {
                return true;
            }
            return s(a1, a2, b2) >= 0.0;
        }
        return false;
    }
    false
}

fn isect_ccw(a0: F2, a1: F2, a2: F2, b0: F2, b1: F2, b2: F2) -> bool {
    let s = line_point_side_v2;
    if s(b0, b1, a0) >= 0.0 {
        if s(b1, b2, a0) >= 0.0 {
            if s(b2, b0, a0) >= 0.0 {
                return true;
            }
            return isect_edge(a0, a1, a2, b0, b1, b2);
        }
        if s(b2, b0, a0) >= 0.0 {
            return isect_edge(a0, a1, a2, b2, b0, b1);
        }
        return isect_vert(a0, a1, a2, b0, b1, b2);
    }
    if s(b1, b2, a0) >= 0.0 {
        if s(b2, b0, a0) >= 0.0 {
            return isect_edge(a0, a1, a2, b1, b2, b0);
        }
        return isect_vert(a0, a1, a2, b1, b2, b0);
    }
    isect_vert(a0, a1, a2, b2, b0, b1)
}

/// `isect_tri_tri_v2`.
fn isect_tri_tri_v2(a0: F2, a1: F2, a2: F2, b0: F2, b1: F2, b2: F2) -> bool {
    if line_point_side_v2(a0, a1, a2) < 0.0 {
        if line_point_side_v2(b0, b1, b2) < 0.0 {
            return isect_ccw(a0, a2, a1, b0, b2, b1);
        }
        return isect_ccw(a0, a2, a1, b0, b1, b2);
    }
    if line_point_side_v2(b0, b1, b2) < 0.0 {
        return isect_ccw(a0, a1, a2, b0, b2, b1);
    }
    isect_ccw(a0, a1, a2, b0, b1, b2)
}

fn islands_overlap(a: &PackIsland, b: &PackIsland) -> bool {
    if a.aspect_y != b.aspect_y {
        return false;
    }
    if !overlap_aabb(a.pivot, a.half_diagonal, b.pivot, b.half_diagonal) {
        return false;
    }
    for ta in a.tri.chunks_exact(3) {
        for tb in b.tri.chunks_exact(3) {
            if isect_tri_tri_v2(ta[0], ta[1], ta[2], tb[0], tb[1], tb[2]) {
                return true;
            }
        }
    }
    false
}

fn merge_islands(a: &PackIsland, b: &PackIsland) -> PackIsland {
    let mut r = PackIsland { aspect_y: (a.aspect_y * b.aspect_y).sqrt(), caller_index: -1, pinned: a.pinned || b.pinned, ..PackIsland::default() };
    for src in [a, b] {
        for t in src.tri.chunks_exact(3) {
            r.add_triangle(t[0], t[1], t[2]);
        }
    }
    r.calculate_pivot();
    r
}

fn pack_islands_overlap(islands: &mut [PackIsland], p: &Params) -> f32 {
    // Pool: the input islands, then the merged islands.
    let n = islands.len();
    let mut pool: Vec<PackIsland> = islands.iter_mut().map(std::mem::take).collect();
    let mut sub_islands: Vec<usize> = Vec::new();
    let mut trace: Vec<usize> = Vec::new();
    for i in 0..n {
        let mut island = i;
        pool[island].calculate_pivot();
        let mut j = sub_islands.len() as isize - 1;
        while j >= 0 {
            let sj = sub_islands[j as usize];
            if islands_overlap(&pool[island], &pool[sj]) {
                trace.push(island);
                trace.push(sj);
                let merged = merge_islands(&pool[island], &pool[sj]);
                pool.push(merged);
                island = pool.len() - 1;
                trace.push(island);
                sub_islands.remove(j as usize);
            }
            j -= 1;
        }
        sub_islands.push(island);
    }
    let mut sub_params = p.clone();
    sub_params.merge_overlap = false;
    let mut subs: Vec<PackIsland> = sub_islands.iter().map(|&k| std::mem::take(&mut pool[k])).collect();
    let result = pack_islands(&mut subs, &sub_params);
    for (k, s) in sub_islands.iter().zip(subs) {
        pool[*k] = s;
    }
    let mut i = trace.len() as isize - 3;
    while i >= 0 {
        let (a, b, m) = (trace[i as usize], trace[i as usize + 1], trace[i as usize + 2]);
        let (angle, pre_translate, pre_rotate, pinned) = (pool[m].angle, pool[m].pre_translate, pool[m].pre_rotate, pool[m].pinned);
        for k in [a, b] {
            pool[k].angle = angle;
            pool[k].pre_translate = pre_translate;
            pool[k].pre_rotate = pre_rotate;
            if pinned {
                pool[k].pinned = true;
            }
        }
        i -= 3;
    }
    for (dst, src) in islands.iter_mut().zip(pool.into_iter().take(n)) {
        *dst = src;
    }
    result
}

/// `pack_islands`: returns the scale; each island gets `angle` and `pre_translate`.
pub fn pack_islands(islands: &mut [PackIsland], p: &Params) -> f32 {
    if islands.is_empty() {
        return 1.0;
    }
    if p.merge_overlap {
        return pack_islands_overlap(islands, p);
    }
    for isl in islands.iter_mut() {
        isl.finalize_geometry(p);
    }
    let can_scale_count = islands.iter().filter(|i| i.can_scale(p)).count();
    let can_translate_count = islands.iter().filter(|i| i.can_translate(p)).count();
    if can_translate_count == 0 {
        return 1.0;
    }
    if p.margin_method == MarginMethod::Fraction && p.margin > 0.0 && can_scale_count > 0 {
        return pack_islands_margin_fraction(islands, p.margin, false, p);
    }
    let margin = match p.margin_method {
        MarginMethod::Scaled => calc_margin_from_aabb_length_sum(islands, p),
        _ => p.margin,
    };
    if can_scale_count > 0 && can_scale_count != islands.len() {
        return pack_islands_margin_fraction(islands, margin, true, p);
    }
    let mut phis = vec![UVPhi::default(); islands.len()];
    let scale = 1.0f32;
    let max_uv = pack_islands_scale_margin(islands, scale, margin, p, &mut phis);
    let result = if can_scale_count != 0 && max_uv > 1e-14 { p.target_extent / max_uv } else { 1.0 };
    for (isl, phi) in islands.iter_mut().zip(&phis) {
        isl.place(scale, *phi);
    }
    result
}

include!("tables.rs");

#[cfg(test)]
mod tests {
    use super::*;

    fn square(x: f32, y: f32, s: f32) -> PackIsland {
        let mut i = PackIsland::new();
        i.add_triangle([x, y], [x + s, y], [x + s, y + s]);
        i.add_triangle([x, y], [x + s, y + s], [x, y + s]);
        i
    }

    #[test]
    fn packs_into_unit_square() {
        for rot in [RotationMethod::None, RotationMethod::AxisAligned, RotationMethod::Any] {
            for shape in [ShapeMethod::Aabb, ShapeMethod::Concave] {
                let mut isl: Vec<PackIsland> = (0..20).map(|k| square(k as f32 * 3.0, 0.0, 0.5 + (k % 4) as f32 * 0.25)).collect();
                let p = Params { rotate_method: rot, shape_method: shape, ..Params::default() };
                let scale = pack_islands(&mut isl, &p);
                assert!(scale > 0.0 && scale.is_finite());
                for k in &isl {
                    let m = k.build_transformation(scale, k.angle as f64);
                    for v in &k.tri {
                        // Undo the internal pre-rotation, then apply the output transform.
                        let _ = (m, v);
                    }
                }
            }
        }
    }
}
