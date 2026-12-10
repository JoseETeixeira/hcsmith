//! REMESH modifier, modes BLOCKS, SMOOTH and SHARP: a port of Blender 5.2 `intern/dualcon`
//! (GPL-2.0-or-later, Blender Authors; the octree code of Tao Ju): `octree.cpp`, `octree.h`,
//! `Projections.cpp`, `Queue.h` and the `DualConInputReader` of `dualcon_c_api.cpp`. SHARP solves
//! its least squares problem with an Eigen `JacobiSVD<Matrix3f>` (MPL-2.0); `jacobi_svd3` is a port
//! of that algorithm for 3x3 float matrices.
//!
//! Arena design. The C++ code keeps the nodes in LIFO block allocators. When a node grows, it
//! allocates a larger node, copies the old one, frees it and then writes the new pointer into the
//! parent (`updateParent`, the return values of `addTriangle`, `locateCell`, `connectFace`). The port
//! keeps each node in an arena with a stable index and changes it in place. A grow, a copy and a
//! parent update then are the same as a change in place, because the C++ code reads no node through
//! an old pointer after a grow (each caller uses the returned or the parent-updated pointer). The
//! path lists (`PathList`, `PathElement`) are arenas too; a `delete` does nothing.
//!
//! The children of an internal node are a packed array in child-index order, as in the C++ code, so
//! that `get_child(get_child_count(i))` of an absent child `i` reads the same node as Blender. When
//! the C++ code reads past the packed array or reaches `exit(0)`, the port returns an error.

// `!(a > b)` keeps the NaN rule of the C++ comparisons that the port copies.
#![allow(clippy::neg_cmp_op_on_partial_ord)]
#![allow(clippy::needless_range_loop)]
// The port keeps the C++ form: the unused depth parameters, the late assignments of the Bresenham
// walk and the copy loops.
#![allow(clippy::only_used_in_recursion, clippy::needless_late_init, clippy::manual_memcpy)]

use std::collections::VecDeque;

const GRID_DIMENSION: i32 = 20;
const NUM_AXES: usize = 13;
const NIL: u32 = u32::MAX;

/// `DualConMode`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Mode {
    /// `DUALCON_CENTROID` (REMESH BLOCKS).
    Centroid,
    /// `DUALCON_MASS_POINT` (REMESH SMOOTH).
    MassPoint,
    /// `DUALCON_SHARP_FEATURES` (REMESH SHARP).
    Sharp,
}

/// Parameters of `dualcon()` (MOD_remesh.cc `modify_mesh`).
pub struct Params {
    pub mode: Mode,
    /// `DUALCON_FLOOD_FILL` (`use_remove_disconnected`).
    pub flood_fill: bool,
    pub threshold: f32,
    pub hermite_num: f32,
    pub scale: f32,
    pub depth: i32,
}

// Projections.cpp
const VERTMAP: [[i32; 3]; 8] = [[0, 0, 0], [0, 0, 1], [0, 1, 0], [0, 1, 1], [1, 0, 0], [1, 0, 1], [1, 1, 0], [1, 1, 1]];
const EDGEMAP: [[usize; 2]; 12] = [[0, 4], [1, 5], [2, 6], [3, 7], [0, 2], [1, 3], [4, 6], [5, 7], [0, 1], [2, 3], [4, 5], [6, 7]];

// octree.cpp
const FACE_MAP: [[usize; 4]; 6] = [[4, 8, 5, 9], [6, 10, 7, 11], [0, 8, 1, 10], [2, 9, 3, 11], [0, 4, 2, 6], [1, 5, 3, 7]];
const CELL_PROC_FACE_MASK: [[usize; 3]; 12] = [
    [0, 4, 0], [1, 5, 0], [2, 6, 0], [3, 7, 0], [0, 2, 1], [4, 6, 1],
    [1, 3, 1], [5, 7, 1], [0, 1, 2], [2, 3, 2], [4, 5, 2], [6, 7, 2],
];
const CELL_PROC_EDGE_MASK: [[usize; 5]; 6] = [[0, 1, 2, 3, 0], [4, 5, 6, 7, 0], [0, 4, 1, 5, 1], [2, 6, 3, 7, 1], [0, 2, 4, 6, 2], [1, 3, 5, 7, 2]];
const FACE_PROC_FACE_MASK: [[[usize; 3]; 4]; 3] = [
    [[4, 0, 0], [5, 1, 0], [6, 2, 0], [7, 3, 0]],
    [[2, 0, 1], [6, 4, 1], [3, 1, 1], [7, 5, 1]],
    [[1, 0, 2], [3, 2, 2], [5, 4, 2], [7, 6, 2]],
];
const FACE_PROC_EDGE_MASK: [[[usize; 6]; 4]; 3] = [
    [[1, 4, 0, 5, 1, 1], [1, 6, 2, 7, 3, 1], [0, 4, 6, 0, 2, 2], [0, 5, 7, 1, 3, 2]],
    [[0, 2, 3, 0, 1, 0], [0, 6, 7, 4, 5, 0], [1, 2, 0, 6, 4, 2], [1, 3, 1, 7, 5, 2]],
    [[1, 1, 0, 3, 2, 0], [1, 5, 4, 7, 6, 0], [0, 1, 5, 0, 4, 1], [0, 3, 7, 2, 6, 1]],
];
const EDGE_PROC_EDGE_MASK: [[[usize; 5]; 2]; 3] = [
    [[3, 2, 1, 0, 0], [7, 6, 5, 4, 0]],
    [[5, 1, 4, 0, 1], [7, 3, 6, 2, 1]],
    [[6, 4, 2, 0, 2], [7, 5, 3, 1, 2]],
];
const PROCESS_EDGE_MASK: [[usize; 4]; 3] = [[3, 2, 1, 0], [7, 5, 6, 4], [11, 10, 9, 8]];
const DIR_CELL: [[[i32; 3]; 4]; 3] = [
    [[0, -1, -1], [0, -1, 0], [0, 0, -1], [0, 0, 0]],
    [[-1, 0, -1], [-1, 0, 0], [0, 0, -1], [0, 0, 0]],
    [[-1, -1, 0], [-1, 0, 0], [0, -1, 0], [0, 0, 0]],
];
const DIR_EDGE: [[usize; 4]; 3] = [[3, 2, 1, 0], [7, 6, 5, 4], [11, 10, 9, 8]];
/// The `fcEdges` table of the leaf `floodFill`.
const FC_EDGES: [[[usize; 3]; 4]; 3] = [
    [[9, 2, 11], [8, 1, 10], [5, 1, 7], [4, 2, 6]],
    [[10, 6, 11], [8, 5, 9], [1, 5, 3], [0, 6, 2]],
    [[6, 10, 7], [4, 9, 5], [2, 9, 3], [0, 10, 1]],
];
const FC_CELLS: [usize; 4] = [1, 0, 1, 0];

// ---------------------------------------------------------------- Projections.cpp

fn cross_i(a: [i64; 3], b: [i64; 3]) -> [i64; 3] {
    [
        a[1].wrapping_mul(b[2]).wrapping_sub(a[2].wrapping_mul(b[1])),
        a[2].wrapping_mul(b[0]).wrapping_sub(a[0].wrapping_mul(b[2])),
        a[0].wrapping_mul(b[1]).wrapping_sub(a[1].wrapping_mul(b[0])),
    ]
}

fn dot_i(a: [i64; 3], b: [i64; 3]) -> i64 {
    a[0].wrapping_mul(b[0]).wrapping_add(a[1].wrapping_mul(b[1])).wrapping_add(a[2].wrapping_mul(b[2]))
}

/// `TriangleProjection` (the part that the children inherit).
struct TriProj {
    tri_proj: [[i64; 2]; NUM_AXES],
    norm: [f64; 3],
}

/// `CubeProjection`.
#[derive(Clone, Copy)]
struct CubeProj {
    origin: i64,
    edges: [i64; 3],
    min: i64,
    max: i64,
}

/// `CubeTriangleIsect` without the `inherit` pointer.
#[derive(Clone)]
struct Isect {
    cube: [CubeProj; NUM_AXES],
}

/// `CubeTriangleIsect(cube, tri, error, triind)`.
fn isect_new(cube: [[i64; 3]; 2], tri: [[i64; 3]; 3]) -> (Isect, TriProj) {
    // create_projection_axes
    let mut axes = [[0i64; 3]; NUM_AXES];
    axes[0] = [1, 0, 0];
    axes[1] = [0, 1, 0];
    axes[2] = [0, 0, 1];
    let mut tri_edges = [[0i64; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            tri_edges[i][j] = tri[(i + 1) % 3][j].wrapping_sub(tri[i][j]);
        }
    }
    axes[3] = cross_i(tri_edges[0], tri_edges[1]);
    let mut ct = 4;
    for i in 0..3 {
        for j in 0..3 {
            axes[ct] = cross_i(axes[j], tri_edges[i]);
            ct += 1;
        }
    }
    // The normal in double.
    let e1 = [tri[1][0] as f64 - tri[0][0] as f64, tri[1][1] as f64 - tri[0][1] as f64, tri[1][2] as f64 - tri[0][2] as f64];
    let e2 = [tri[2][0] as f64 - tri[1][0] as f64, tri[2][1] as f64 - tri[1][1] as f64, tri[2][2] as f64 - tri[1][2] as f64];
    let mut norm = [e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]];
    let mag = norm[0] * norm[0] + norm[1] * norm[1] + norm[2] * norm[2];
    if mag > 0.0 {
        let mag = mag.sqrt();
        norm = [norm[0] / mag, norm[1] / mag, norm[2] / mag];
    }
    let mut cubeedge = [[0i64; 3]; 3];
    for i in 0..3 {
        cubeedge[i][i] = cube[1][i] - cube[0][i];
    }
    let mut cp = [CubeProj { origin: 0, edges: [0; 3], min: 0, max: 0 }; NUM_AXES];
    for axis in 0..NUM_AXES {
        let c = &mut cp[axis];
        c.origin = dot_i(axes[axis], cube[0]);
        for i in 0..3 {
            c.edges[i] = dot_i(axes[axis], cubeedge[i]);
        }
        let (mut mx, mut mn) = (0i64, 0i64);
        for i in 1..8 {
            let p = (VERTMAP[i][0] as i64)
                .wrapping_mul(c.edges[0])
                .wrapping_add((VERTMAP[i][1] as i64).wrapping_mul(c.edges[1]))
                .wrapping_add((VERTMAP[i][2] as i64).wrapping_mul(c.edges[2]));
            mx = mx.max(p);
            mn = mn.min(p);
        }
        c.min = mn;
        c.max = mx;
    }
    let mut tp = TriProj { tri_proj: [[0; 2]; NUM_AXES], norm };
    for axis in 0..NUM_AXES {
        let v = [dot_i(axes[axis], tri[0]), dot_i(axes[axis], tri[1]), dot_i(axes[axis], tri[2])];
        let mut lo = v[0];
        let mut hi = v[0];
        for &x in &v[1..] {
            lo = x.min(lo);
            hi = x.max(hi);
        }
        tp.tri_proj[axis] = [lo, hi];
    }
    (Isect { cube: cp }, tp)
}

impl Isect {
    /// `CubeTriangleIsect(parent)`: the cube of a child (half size, same origin).
    fn child(&self) -> Isect {
        let mut c = self.cube;
        for p in c.iter_mut() {
            for e in p.edges.iter_mut() {
                *e >>= 1;
            }
            p.min >>= 1;
            p.max >>= 1;
        }
        Isect { cube: c }
    }

    fn box_mask(&self, tp: &TriProj) -> u8 {
        let mut bmask = [[0u8; 2]; 3];
        let child_len = self.cube[0].edges[0] >> 1;
        for i in 0..3 {
            let mid = self.cube[i].origin.wrapping_add(child_len);
            if mid >= tp.tri_proj[i][0] {
                bmask[i][0] = 1;
            }
            if mid < tp.tri_proj[i][1] {
                bmask[i][1] = 1;
            }
        }
        let mut boxmask = 0u8;
        let mut ct = 0;
        for i in 0..2 {
            for j in 0..2 {
                for k in 0..2 {
                    boxmask |= (bmask[0][i] & bmask[1][j] & bmask[2][k]) << ct;
                    ct += 1;
                }
            }
        }
        boxmask
    }

    fn shift(&mut self, off: [i32; 3]) {
        for p in self.cube.iter_mut() {
            let d = (off[0] as i64)
                .wrapping_mul(p.edges[0])
                .wrapping_add((off[1] as i64).wrapping_mul(p.edges[1]))
                .wrapping_add((off[2] as i64).wrapping_mul(p.edges[2]));
            p.origin = p.origin.wrapping_add(d);
        }
    }

    fn is_intersecting(&self, tp: &TriProj) -> bool {
        for i in 0..NUM_AXES {
            let p0 = self.cube[i].origin.wrapping_add(self.cube[i].min);
            let p1 = self.cube[i].origin.wrapping_add(self.cube[i].max);
            if p0 > tp.tri_proj[i][1] || p1 < tp.tri_proj[i][0] {
                return false;
            }
        }
        true
    }

    fn is_intersecting_primary(&self, tp: &TriProj, e: usize) -> bool {
        for i in 0..NUM_AXES {
            let p0 = self.cube[i].origin;
            let p1 = self.cube[i].origin.wrapping_add(self.cube[i].edges[e]);
            if p0 < p1 {
                if p0 > tp.tri_proj[i][1] || p1 < tp.tri_proj[i][0] {
                    return false;
                }
            } else if p1 > tp.tri_proj[i][1] || p0 < tp.tri_proj[i][0] {
                return false;
            }
        }
        true
    }

    fn intersection_primary(&self, tp: &TriProj, e: usize) -> f32 {
        let p0 = self.cube[3].origin;
        let p1 = self.cube[3].origin.wrapping_add(self.cube[3].edges[e]);
        let p2 = tp.tri_proj[3][1];
        let d = p1.wrapping_sub(p0);
        let alpha = if d == 0 {
            0.5
        } else {
            let a = p2.wrapping_sub(p0) as f64 / d as f64;
            if a < 0.0 || a > 1.0 {
                0.5
            } else {
                a
            }
        };
        alpha as f32
    }
}

// ---------------------------------------------------------------- Eigen JacobiSVD<Matrix3f>

type M3 = [[f32; 3]; 3]; // [row][col]

/// `JacobiRotation<float>` (c, s).
#[derive(Clone, Copy)]
struct Rot {
    c: f32,
    s: f32,
}

impl Rot {
    fn transpose(self) -> Rot {
        Rot { c: self.c, s: -self.s }
    }
    /// `operator*`.
    fn mul(self, o: Rot) -> Rot {
        Rot { c: self.c * o.c - self.s * o.s, s: self.c * o.s + self.s * o.c }
    }
}

/// `apply_rotation_in_the_plane`: x' = c x + s y, y' = -s x + c y.
#[inline]
fn rot_xy(x: f32, y: f32, j: Rot) -> (f32, f32) {
    (j.c * x + j.s * y, -j.s * x + j.c * y)
}

fn apply_left(m: &mut M3, p: usize, q: usize, j: Rot) {
    for k in 0..3 {
        let (a, b) = rot_xy(m[p][k], m[q][k], j);
        m[p][k] = a;
        m[q][k] = b;
    }
}

fn apply_right(m: &mut M3, p: usize, q: usize, j: Rot) {
    let j = j.transpose();
    for k in 0..3 {
        let (a, b) = rot_xy(m[k][p], m[k][q], j);
        m[k][p] = a;
        m[k][q] = b;
    }
}

/// `JacobiRotation::makeJacobi(x, y, z)`.
fn make_jacobi(x: f32, y: f32, z: f32) -> Rot {
    let deno = 2.0 * y.abs();
    if deno < f32::MIN_POSITIVE {
        return Rot { c: 1.0, s: 0.0 };
    }
    let tau = (x - z) / deno;
    let w = (tau * tau + 1.0).sqrt();
    let t = if tau > 0.0 { 1.0 / (tau + w) } else { 1.0 / (tau - w) };
    let sign_t = if t > 0.0 { 1.0f32 } else { -1.0 };
    let n = 1.0 / (t * t + 1.0).sqrt();
    Rot { c: n, s: -sign_t * (y / y.abs()) * t.abs() * n }
}

/// `internal::real_2x2_jacobi_svd`: (j_left, j_right).
fn real_2x2_jacobi_svd(w: &M3, p: usize, q: usize) -> (Rot, Rot) {
    let mut m = [[w[p][p], w[p][q]], [w[q][p], w[q][q]]];
    let t = m[0][0] + m[1][1];
    let d = m[1][0] - m[0][1];
    let rot1 = if d.abs() < f32::MIN_POSITIVE {
        Rot { c: 1.0, s: 0.0 }
    } else {
        let u = t / d;
        let tmp = (1.0 + u * u).sqrt();
        Rot { c: u / tmp, s: 1.0 / tmp }
    };
    for k in 0..2 {
        let (a, b) = rot_xy(m[0][k], m[1][k], rot1);
        m[0][k] = a;
        m[1][k] = b;
    }
    let jr = make_jacobi(m[0][0], m[0][1], m[1][1]);
    (rot1.mul(jr.transpose()), jr)
}

/// `std::max` (returns the first argument unless it is less than the second).
#[inline]
fn maxi(a: f32, b: f32) -> f32 {
    if a < b {
        b
    } else {
        a
    }
}

/// Eigen `JacobiSVD<Matrix3f, ComputeFullU | ComputeFullV>`: (U, singular values, V), or None for a
/// matrix with a value that is not finite (Eigen `InvalidInput`).
fn jacobi_svd3(a: &M3) -> Option<(M3, [f32; 3], M3)> {
    // Column-major maxCoeff; the order does not change the result of a max of finite values.
    let mut scale = 0.0f32;
    for c in 0..3 {
        for r in 0..3 {
            let v = a[r][c].abs();
            if v.is_nan() {
                return None;
            }
            scale = maxi(scale, v);
        }
    }
    if !scale.is_finite() {
        return None;
    }
    if scale == 0.0 {
        scale = 1.0;
    }
    let mut w = [[0.0f32; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            w[r][c] = a[r][c] / scale;
        }
    }
    let id = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let (mut u, mut v) = (id, id);
    let precision = 2.0 * f32::EPSILON;
    let consider_zero = f32::MIN_POSITIVE;
    let mut max_diag = maxi(maxi(w[0][0].abs(), w[1][1].abs()), w[2][2].abs());
    loop {
        let mut finished = true;
        for p in 1..3 {
            for q in 0..p {
                let threshold = maxi(consider_zero, precision * max_diag);
                if w[p][q].abs() > threshold || w[q][p].abs() > threshold {
                    finished = false;
                    let (jl, jr) = real_2x2_jacobi_svd(&w, p, q);
                    apply_left(&mut w, p, q, jl);
                    apply_right(&mut u, p, q, jl.transpose());
                    apply_right(&mut w, p, q, jr);
                    apply_right(&mut v, p, q, jr);
                    max_diag = maxi(max_diag, maxi(w[p][p].abs(), w[q][q].abs()));
                }
            }
        }
        if finished {
            break;
        }
    }
    let mut s = [0.0f32; 3];
    for i in 0..3 {
        let a = w[i][i];
        s[i] = a.abs();
        if a < 0.0 {
            for r in 0..3 {
                u[r][i] = -u[r][i];
            }
        }
    }
    for x in s.iter_mut() {
        *x *= scale;
    }
    for i in 0..3 {
        // maxCoeff(&pos) of the tail: the first maximum.
        let mut pos = 0;
        let mut mx = s[i];
        for k in (i + 1)..3 {
            if s[k] > mx {
                mx = s[k];
                pos = k - i;
            }
        }
        if mx == 0.0 {
            break;
        }
        if pos != 0 {
            let pos = pos + i;
            s.swap(i, pos);
            for r in 0..3 {
                u[r].swap(i, pos);
                v[r].swap(i, pos);
            }
        }
    }
    Some((u, s, v))
}

/// The sum of an Eigen coefficient-based product of inner size 3 (`redux` unrolls a0 + (a1 + a2)).
#[inline]
fn sum3(a0: f32, a1: f32, a2: f32) -> f32 {
    a0 + (a1 + a2)
}

/// `solve_least_squares` with `pseudoInverse(A, pinv, 0.1f)`.
fn solve_least_squares(half_a: &[f32; 6], b: &[f32; 3], mp: &[f32; 3]) -> Option<[f32; 3]> {
    let a: M3 = [[half_a[0], half_a[1], half_a[2]], [half_a[1], half_a[3], half_a[4]], [half_a[2], half_a[4], half_a[5]]];
    let (u, s, v) = jacobi_svd3(&a)?;
    let tol = 0.1f32;
    let mut d = [0.0f32; 3];
    for k in 0..3 {
        d[k] = if s[k].abs() > tol { 1.0 / s[k] } else { 0.0 };
    }
    let mut pinv = [[0.0f32; 3]; 3];
    for i in 0..3 {
        let p = [v[i][0] * d[0], v[i][1] * d[1], v[i][2] * d[2]];
        for j in 0..3 {
            pinv[i][j] = sum3(p[0] * u[j][0], p[1] * u[j][1], p[2] * u[j][2]);
        }
    }
    let nmp = [-mp[0], -mp[1], -mp[2]];
    let mut b2 = [0.0f32; 3];
    for i in 0..3 {
        b2[i] = b[i] + sum3(a[i][0] * nmp[0], a[i][1] * nmp[1], a[i][2] * nmp[2]);
    }
    let mut r = [0.0f32; 3];
    for i in 0..3 {
        r[i] = sum3(pinv[i][0] * b2[0], pinv[i][1] * b2[1], pinv[i][2] * b2[2]) + mp[i];
    }
    Some(r)
}

// ---------------------------------------------------------------- octree.h

/// `InternalNode`: the children are packed in child-index order.
#[derive(Clone, Copy, Default)]
struct Internal {
    has: u8,
    leaf: u8,
    ch: [u32; 8],
}

/// `LeafNode` with room for the 3 primary edge intersections (offset and normal).
#[derive(Clone, Copy, Default)]
struct Leaf {
    edge_parity: u16,
    primary: u8,
    signs: u8,
    minimizer: i32,
    flood: u16,
    e: [[f32; 4]; 3],
}

/// `PathElement`.
#[derive(Clone, Copy)]
struct PElem {
    pos: [i32; 3],
    next: u32,
}

/// `PathList`.
#[derive(Clone, Copy)]
struct PList {
    head: u32,
    tail: u32,
    length: i32,
    next: u32,
}

impl Internal {
    fn has_child(&self, i: usize) -> bool {
        (self.has >> i) & 1 != 0
    }
    fn is_child_leaf(&self, i: usize) -> bool {
        (self.leaf >> i) & 1 != 0
    }
    fn num(&self) -> usize {
        self.has.count_ones() as usize
    }
    /// `get_child_count(index)`.
    fn count(&self, i: usize) -> usize {
        (self.has & ((1u16 << i) - 1) as u8).count_ones() as usize
    }
}

struct Octree {
    ints: Vec<Internal>,
    leaves: Vec<Leaf>,
    elems: Vec<PElem>,
    lists: Vec<PList>,
    root: u32,
    dimen: i32,
    mindimen: i32,
    minshift: i32,
    max_depth: i32,
    origin: [f32; 3],
    range: f32,
    use_flood_fill: bool,
    thresh: f32,
    hermite_num: f32,
    mode: Mode,
    num_edge_table: [usize; 8],
    edge_count_table: [[usize; 3]; 8],
    /// Set when the C++ code reads past a packed child array or calls `exit(0)`.
    bad: Option<&'static str>,
    out_verts: Vec<[f32; 3]>,
    out_quads: Vec<[i32; 4]>,
}

impl Octree {
    fn new_internal(&mut self) -> u32 {
        self.ints.push(Internal::default());
        (self.ints.len() - 1) as u32
    }

    fn new_leaf(&mut self) -> u32 {
        self.leaves.push(Leaf::default());
        (self.leaves.len() - 1) as u32
    }

    /// `get_child(count)`; past the packed array: an error and the child 0 of the arena.
    fn get_child(&mut self, n: u32, count: usize) -> u32 {
        let nd = &self.ints[n as usize];
        if count < nd.num() {
            nd.ch[count]
        } else {
            self.bad.get_or_insert("dualcon reads past the children of an octree node");
            0
        }
    }

    /// `fill_children`: (children by index or NIL, leaf flags).
    fn fill_children(&self, n: u32) -> ([u32; 8], [bool; 8]) {
        let nd = &self.ints[n as usize];
        let mut chd = [NIL; 8];
        let mut leaf = [false; 8];
        let mut count = 0;
        for i in 0..8 {
            leaf[i] = nd.is_child_leaf(i);
            if nd.has_child(i) {
                chd[i] = nd.ch[count];
                count += 1;
            } else {
                leaf[i] = false;
            }
        }
        (chd, leaf)
    }

    /// The child `i` (present) or NIL, as the `chd` arrays of the contour and parity functions.
    fn child_or_nil(&self, n: u32, i: usize) -> u32 {
        let nd = &self.ints[n as usize];
        if nd.has_child(i) {
            nd.ch[nd.count(i)]
        } else {
            NIL
        }
    }

    /// Insert a child at index `i` (the packed position `count`): `addLeafChild`,
    /// `addInternalChild` and `addChild` in place.
    fn insert_child(&mut self, n: u32, i: usize, child: u32, leaf: bool) {
        let nd = &mut self.ints[n as usize];
        let count = nd.count(i);
        let num = nd.num();
        let mut k = num;
        while k > count {
            nd.ch[k] = nd.ch[k - 1];
            k -= 1;
        }
        nd.ch[count] = child;
        nd.has |= 1 << i;
        if leaf {
            nd.leaf |= 1 << i;
        }
    }

    fn build_tables(&mut self) {
        for i in 0..8 {
            let mut count = 0;
            for j in 0..3 {
                self.edge_count_table[i][j] = count;
                count += (i >> j) & 1;
            }
            self.num_edge_table[i] = count;
        }
    }

    // ---- leaf helpers

    fn get_sign(&self, l: u32, index: usize) -> i32 {
        ((self.leaves[l as usize].signs >> index) & 1) as i32
    }

    /// `getSignMask`. Blender builds with `-funsigned-char` (GCC, Clang) and `/J` (MSVC), so the
    /// `char signs` mask is 0 to 255.
    fn sign_mask(&self, l: u32) -> i32 {
        self.leaves[l as usize].signs as i32
    }

    fn edge_parity(&self, l: u32, index: usize) -> bool {
        (self.leaves[l as usize].edge_parity >> index) & 1 != 0
    }

    fn face_parity(&self, l: u32, index: usize) -> bool {
        let a: u32 = FACE_MAP[index].iter().map(|&e| self.edge_parity(l, e) as u32).sum();
        a & 1 != 0
    }

    fn stored(&self, l: u32, p: usize) -> bool {
        (self.leaves[l as usize].primary >> p) & 1 != 0
    }

    fn edge_count(&self, l: u32, p: usize) -> usize {
        self.edge_count_table[self.leaves[l as usize].primary as usize][p]
    }

    fn primal_edges_mask2(&self, l: u32) -> usize {
        let ep = self.leaves[l as usize].edge_parity;
        ((ep & 0x1) | ((ep & 0x10) >> 3) | ((ep & 0x100) >> 6)) as usize
    }

    /// `flipEdge(leaf, index, alpha)`: a new primary intersection (offset alpha, normal 0).
    fn flip_edge_alpha(&mut self, l: u32, index: usize, alpha: f32) {
        self.leaves[l as usize].edge_parity ^= 1 << index;
        if index & 3 == 0 {
            let ind = index / 4;
            if self.edge_parity(l, index) && !self.stored(l, ind) {
                let num = self.num_edge_table[self.leaves[l as usize].primary as usize] + 1;
                self.leaves[l as usize].primary |= 1 << ind;
                let count = self.edge_count(l, ind);
                let lf = &mut self.leaves[l as usize];
                let old = lf.e;
                lf.e[count] = [alpha, 0.0, 0.0, 0.0];
                for i in (count + 1)..num {
                    lf.e[i] = old[i - 1];
                }
            }
        }
    }

    /// `getEdgeIntersectionByIndex(st, index, pt, check)`.
    fn edge_isect_at(&mut self, st: [i32; 3], index: usize, check: bool) -> Option<[f32; 3]> {
        let l = if check { self.locate_leaf_check(st)? } else { self.locate_leaf(st) };
        if self.stored(l, index) {
            let off = self.leaves[l as usize].e[self.edge_count(l, index)][0];
            let mut pt = [st[0] as f32, st[1] as f32, st[2] as f32];
            pt[index] += off * self.mindimen as f32;
            return Some(pt);
        }
        None
    }

    /// `getEdgeIntersectionByIndex(leaf, index, st, len, pt, nm)`.
    fn edge_isect_leaf(&self, l: u32, index: usize, st: [i32; 3], len: i32) -> ([f32; 3], [f32; 3]) {
        let e = self.leaves[l as usize].e[self.edge_count(l, index)];
        let mut pt = [st[0] as f32, st[1] as f32, st[2] as f32];
        pt[index] += e[0] * len as f32;
        (pt, [e[1], e[2], e[3]])
    }

    /// `fillEdgeIntersections(leaf, st, len, pts, norms, parity)`.
    fn fill_edge_intersections(&mut self, l: u32, st: [i32; 3], len: i32) -> ([[f32; 3]; 12], [[f32; 3]; 12], [bool; 12]) {
        let mut pts = [[0.0f32; 3]; 12];
        let mut norms = [[0.0f32; 3]; 12];
        let mut parity = [false; 12];
        let pmask = [0, 4, 8];
        for i in 0..3 {
            if self.stored(l, i) {
                let (p, n) = self.edge_isect_leaf(l, i, st, len);
                pts[pmask[i]] = p;
                norms[pmask[i]] = n;
                parity[pmask[i]] = true;
            }
        }
        let fmask = [[6, 10], [2, 9], [1, 5]];
        let femask = [[1, 2], [0, 2], [0, 1]];
        for i in 0..3 {
            let mut nst = st;
            nst[i] += len;
            let Some(node) = self.locate_leaf_check(nst) else { continue };
            for k in 0..2 {
                if self.stored(node, femask[i][k]) {
                    let (p, n) = self.edge_isect_leaf(node, femask[i][k], nst, len);
                    pts[fmask[i][k]] = p;
                    norms[fmask[i][k]] = n;
                    parity[fmask[i][k]] = true;
                }
            }
        }
        let emask = [3, 7, 11];
        for i in 0..3 {
            let mut nst = [st[0] + len, st[1] + len, st[2] + len];
            nst[i] -= len;
            let Some(node) = self.locate_leaf_check(nst) else { continue };
            if self.stored(node, i) {
                let (p, n) = self.edge_isect_leaf(node, i, nst, len);
                pts[emask[i]] = p;
                norms[emask[i]] = n;
                parity[emask[i]] = true;
            }
        }
        (pts, norms, parity)
    }

    // ---- locate

    fn level_index(st: [i32; 3], i: i32) -> usize {
        ((((st[0] >> i) & 1) << 2) | (((st[1] >> i) & 1) << 1) | ((st[2] >> i) & 1)) as usize
    }

    /// `locateLeaf(st)` from the root.
    fn locate_leaf(&mut self, st: [i32; 3]) -> u32 {
        let mut node = self.root;
        let mut i = GRID_DIMENSION - 1;
        while i > GRID_DIMENSION - self.max_depth - 1 {
            let index = Self::level_index(st, i);
            let c = self.ints[node as usize].count(index);
            node = self.get_child(node, c);
            i -= 1;
        }
        node
    }

    /// `locateLeafCheck(st)`.
    fn locate_leaf_check(&self, st: [i32; 3]) -> Option<u32> {
        let mut node = self.root;
        let mut i = GRID_DIMENSION - 1;
        while i > GRID_DIMENSION - self.max_depth - 1 {
            let index = Self::level_index(st, i);
            let nd = &self.ints[node as usize];
            if !nd.has_child(index) {
                return None;
            }
            node = nd.ch[nd.count(index)];
            i -= 1;
        }
        Some(node)
    }

    /// `locateLeaf(parent, len, st)`.
    fn locate_leaf_from(&mut self, parent: u32, len: i32, st: [i32; 3]) -> u32 {
        let mut node = parent;
        let mut i = len / 2;
        while i >= self.mindimen {
            let index = (if st[0] & i != 0 { 4 } else { 0 }) | (if st[1] & i != 0 { 2 } else { 0 }) | (if st[2] & i != 0 { 1 } else { 0 });
            let c = self.ints[node as usize].count(index);
            node = self.get_child(node, c);
            i >>= 1;
        }
        node
    }

    // ---- scan conversion

    fn add_triangle(&mut self, vt: [[f32; 3]; 3]) {
        let dimen = self.dimen as f32;
        let mut trig = [[0i64; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                let v = dimen * (vt[i][j] - self.origin[j]) / self.range;
                trig[i][j] = v as i64;
            }
        }
        let d = self.dimen as i64;
        let (p, tp) = isect_new([[0, 0, 0], [d, d, d]], trig);
        let root = self.root;
        self.add_triangle_node(root, &p, &tp, self.max_depth);
    }

    fn add_triangle_node(&mut self, node: u32, p: &Isect, tp: &TriProj, height: i32) {
        const VERTDIFF: [[i32; 3]; 8] = [[0, 0, 0], [0, 0, 1], [0, 1, -1], [0, 0, 1], [1, -1, -1], [0, 0, 1], [0, 1, -1], [0, 0, 1]];
        let boxmask = p.box_mask(tp);
        let mut subp = p.child();
        let mut count = 0;
        let mut tempdiff = [0i32; 3];
        for i in 0..8 {
            for k in 0..3 {
                tempdiff[k] += VERTDIFF[i][k];
            }
            if boxmask & (1 << i) != 0 {
                subp.shift(tempdiff);
                tempdiff = [0; 3];
                if subp.is_intersecting(tp) {
                    if !self.ints[node as usize].has_child(i) {
                        if height == 1 {
                            let l = self.new_leaf();
                            self.insert_child(node, i, l, true);
                        } else {
                            let n = self.new_internal();
                            self.insert_child(node, i, n, false);
                        }
                    }
                    let chd = self.get_child(node, count);
                    if self.ints[node as usize].is_child_leaf(i) {
                        self.update_cell(chd, &subp, tp);
                    } else {
                        self.add_triangle_node(chd, &subp, tp, height - 1);
                    }
                }
            }
            if self.ints[node as usize].has_child(i) {
                count += 1;
            }
        }
    }

    fn update_cell(&mut self, l: u32, p: &Isect, tp: &TriProj) {
        let mask = [0, 4, 8];
        let (mut oldc, mut newc) = (0usize, 0usize);
        let mut e = [[0.0f32; 4]; 3];
        for i in 0..3 {
            if !self.edge_parity(l, mask[i]) {
                if p.is_intersecting_primary(tp, i) {
                    self.leaves[l as usize].edge_parity |= 1 << mask[i];
                    e[newc] = [p.intersection_primary(tp, i), tp.norm[0] as f32, tp.norm[1] as f32, tp.norm[2] as f32];
                    newc += 1;
                }
            } else {
                e[newc] = self.leaves[l as usize].e[oldc];
                oldc += 1;
                newc += 1;
            }
        }
        if newc > oldc {
            let lf = &mut self.leaves[l as usize];
            lf.e[..newc].copy_from_slice(&e[..newc]);
        }
    }

    fn prepare_primal_edges_mask(&mut self, node: u32) {
        let (chd, leaf) = self.fill_children(node);
        for i in 0..8 {
            if chd[i] == NIL {
                continue;
            }
            if leaf[i] {
                let m = self.primal_edges_mask2(chd[i]) as u8;
                self.leaves[chd[i] as usize].primary = m;
            } else {
                self.prepare_primal_edges_mask(chd[i]);
            }
        }
    }

    // ---- parity (resetMinimalEdges)

    fn cell_proc_parity(&mut self, node: u32, leaf: bool, depth: i32) {
        if node == NIL || leaf {
            return;
        }
        let mut chd = [NIL; 8];
        for i in 0..8 {
            chd[i] = self.child_or_nil(node, i);
        }
        let nd = self.ints[node as usize];
        for i in 0..8 {
            self.cell_proc_parity(chd[i], nd.is_child_leaf(i), depth - 1);
        }
        for m in &CELL_PROC_FACE_MASK {
            let nf = [chd[m[0]], chd[m[1]]];
            let lf = [nd.is_child_leaf(m[0]), nd.is_child_leaf(m[1])];
            self.face_proc_parity(nf, lf, [depth - 1; 2], depth - 1, m[2]);
        }
        for m in &CELL_PROC_EDGE_MASK {
            let ne = [chd[m[0]], chd[m[1]], chd[m[2]], chd[m[3]]];
            let le = [nd.is_child_leaf(m[0]), nd.is_child_leaf(m[1]), nd.is_child_leaf(m[2]), nd.is_child_leaf(m[3])];
            self.edge_proc_parity(ne, le, [depth - 1; 4], depth - 1, m[4]);
        }
    }

    fn face_proc_parity(&mut self, node: [u32; 2], leaf: [bool; 2], depth: [i32; 2], maxdep: i32, dir: usize) {
        if node[0] == NIL || node[1] == NIL {
            return;
        }
        if leaf[0] && leaf[1] {
            return;
        }
        let mut chd = [[NIL; 8]; 2];
        for j in 0..2 {
            if !leaf[j] {
                for i in 0..8 {
                    chd[j][i] = self.child_or_nil(node[j], i);
                }
            }
        }
        for i in 0..4 {
            let c = [FACE_PROC_FACE_MASK[dir][i][0], FACE_PROC_FACE_MASK[dir][i][1]];
            let mut nf = [NIL; 2];
            let mut lf = [false; 2];
            let mut df = [0; 2];
            for j in 0..2 {
                if leaf[j] {
                    lf[j] = leaf[j];
                    nf[j] = node[j];
                    df[j] = depth[j];
                } else {
                    lf[j] = self.ints[node[j] as usize].is_child_leaf(c[j]);
                    nf[j] = chd[j][c[j]];
                    df[j] = depth[j] - 1;
                }
            }
            self.face_proc_parity(nf, lf, df, maxdep - 1, FACE_PROC_FACE_MASK[dir][i][2]);
        }
        let orders = [[0, 0, 1, 1], [0, 1, 0, 1]];
        for i in 0..4 {
            let m = FACE_PROC_EDGE_MASK[dir][i];
            let c = [m[1], m[2], m[3], m[4]];
            let order = orders[m[0]];
            let mut ne = [NIL; 4];
            let mut le = [false; 4];
            let mut de = [0; 4];
            for j in 0..4 {
                let o = order[j];
                if leaf[o] {
                    le[j] = leaf[o];
                    ne[j] = node[o];
                    de[j] = depth[o];
                } else {
                    le[j] = self.ints[node[o] as usize].is_child_leaf(c[j]);
                    ne[j] = chd[o][c[j]];
                    de[j] = depth[o] - 1;
                }
            }
            self.edge_proc_parity(ne, le, de, maxdep - 1, m[5]);
        }
    }

    fn edge_proc_parity(&mut self, node: [u32; 4], leaf: [bool; 4], depth: [i32; 4], maxdep: i32, dir: usize) {
        if node.contains(&NIL) {
            return;
        }
        if leaf.iter().all(|&x| x) {
            // processEdgeParity
            let con = (0..4).any(|i| self.edge_parity(node[i], PROCESS_EDGE_MASK[dir][i]));
            if con {
                for i in 0..4 {
                    self.leaves[node[i] as usize].edge_parity |= 1 << PROCESS_EDGE_MASK[dir][i];
                }
            }
            return;
        }
        let mut chd = [[NIL; 8]; 4];
        for j in 0..4 {
            if !leaf[j] {
                for i in 0..8 {
                    chd[j][i] = self.child_or_nil(node[j], i);
                }
            }
        }
        for i in 0..2 {
            let m = EDGE_PROC_EDGE_MASK[dir][i];
            let mut ne = [NIL; 4];
            let mut le = [false; 4];
            let mut de = [0; 4];
            for j in 0..4 {
                if leaf[j] {
                    le[j] = leaf[j];
                    ne[j] = node[j];
                    de[j] = depth[j];
                } else {
                    le[j] = self.ints[node[j] as usize].is_child_leaf(m[j]);
                    ne[j] = chd[j][m[j]];
                    de[j] = depth[j] - 1;
                }
            }
            self.edge_proc_parity(ne, le, de, maxdep - 1, m[4]);
        }
    }

    // ---- paths (trace, patch)

    fn is_equal(&self, a: u32, b: u32) -> bool {
        self.elems[a as usize].pos == self.elems[b as usize].pos
    }

    fn enext(&self, e: u32) -> u32 {
        self.elems[e as usize].next
    }

    fn new_elem(&mut self, pos: [i32; 3], next: u32) -> u32 {
        self.elems.push(PElem { pos, next });
        (self.elems.len() - 1) as u32
    }

    fn new_list(&mut self, l: PList) -> u32 {
        self.lists.push(l);
        (self.lists.len() - 1) as u32
    }

    fn trace_root(&mut self) {
        let root = self.root;
        let _ = self.trace(root, [0, 0, 0], self.dimen, self.max_depth);
    }

    /// `trace(node, st, len, depth, paths)`: returns `paths`.
    fn trace(&mut self, node: u32, st: [i32; 3], len: i32, depth: i32) -> u32 {
        if self.bad.is_some() {
            return NIL;
        }
        let len = len >> 1;
        let mut nst = [[0i32; 3]; 8];
        let (chd, _) = self.fill_children(node);
        let mut chdpaths = [NIL; 8];
        for i in 0..8 {
            for j in 0..3 {
                nst[i][j] = st[j] + len * VERTMAP[i][j];
            }
            if chd[i] == NIL || self.ints[node as usize].is_child_leaf(i) {
                chdpaths[i] = NIL;
            } else {
                chdpaths[i] = self.trace(chd[i], nst[i], len, depth - 1);
            }
        }
        let (chd, chdleaf) = self.fill_children(node);
        let mut conn = [NIL; 12];
        for i in 0..12 {
            let c = [CELL_PROC_FACE_MASK[i][0], CELL_PROC_FACE_MASK[i][1]];
            let nf = [chd[c[0]], chd[c[1]]];
            let lf = [chdleaf[c[0]], chdleaf[c[1]]];
            let nstf = [nst[c[0]], nst[c[1]]];
            let mut p = NIL;
            self.find_paths(nf, lf, [depth - 1; 2], nstf, depth - 1, CELL_PROC_FACE_MASK[i][2], &mut p);
            conn[i] = p;
        }
        let mut rings = NIL;
        let pairs: [(usize, Option<usize>, usize); 12] = [
            (0, Some(1), 8), (2, Some(3), 9), (4, Some(5), 10), (6, Some(7), 11),
            (0, Some(2), 4), (4, Some(6), 5), (0, None, 6), (4, None, 7),
            (0, Some(4), 0), (0, None, 1), (0, None, 2), (0, None, 3),
        ];
        for &(a, b, c) in &pairs {
            let mut l1 = chdpaths[a];
            let l2 = b.map_or(NIL, |b| chdpaths[b]);
            self.combine_paths(&mut l1, l2, conn[c], &mut rings);
            chdpaths[a] = l1;
        }
        if rings != NIL {
            self.patch(node, st, len << 1, rings);
        }
        chdpaths[0]
    }

    #[allow(clippy::too_many_arguments)]
    fn find_paths(&mut self, node: [u32; 2], leaf: [bool; 2], depth: [i32; 2], st: [[i32; 3]; 2], maxdep: i32, dir: usize, paths: &mut u32) {
        if node[0] == NIL || node[1] == NIL {
            return;
        }
        if !(leaf[0] && leaf[1]) {
            let mut chd = [[NIL; 8]; 2];
            let mut chdleaf = [[false; 8]; 2];
            let mut nst = [[[0i32; 3]; 8]; 2];
            for j in 0..2 {
                if !leaf[j] {
                    let (c, l) = self.fill_children(node[j]);
                    chd[j] = c;
                    chdleaf[j] = l;
                    let len = self.dimen >> (self.max_depth - depth[j] + 1);
                    for i in 0..8 {
                        for k in 0..3 {
                            nst[j][i][k] = st[j][k] + len * VERTMAP[i][k];
                        }
                    }
                }
            }
            for i in 0..4 {
                let c = [FACE_PROC_FACE_MASK[dir][i][0], FACE_PROC_FACE_MASK[dir][i][1]];
                let mut nf = [NIL; 2];
                let mut lf = [false; 2];
                let mut df = [0; 2];
                let mut nstf = [[0; 3]; 2];
                for j in 0..2 {
                    if leaf[j] {
                        lf[j] = leaf[j];
                        nf[j] = node[j];
                        df[j] = depth[j];
                        nstf[j] = st[j];
                    } else {
                        lf[j] = chdleaf[j][c[j]];
                        nf[j] = chd[j][c[j]];
                        df[j] = depth[j] - 1;
                        nstf[j] = nst[j][c[j]];
                    }
                }
                self.find_paths(nf, lf, df, nstf, maxdep - 1, FACE_PROC_FACE_MASK[dir][i][2], paths);
            }
        } else {
            let ind = if depth[0] == maxdep { 0 } else { 1 };
            let fcind = 2 * dir + (1 - ind);
            if self.face_parity(node[ind], fcind) {
                let e2 = self.new_elem(st[1], NIL);
                let e1 = self.new_elem(st[0], e2);
                *paths = self.new_list(PList { head: e1, tail: e2, length: 2, next: *paths });
            }
        }
    }

    fn combine_paths(&mut self, list1: &mut u32, list2: u32, paths: u32, rings: &mut u32) {
        let mut list2 = list2;
        let mut nlist = NIL;
        let mut tpaths = paths;
        while tpaths != NIL {
            let mut singlist = tpaths;
            tpaths = self.lists[tpaths as usize].next;
            self.lists[singlist as usize].next = NIL;
            for which in 0..3 {
                let mut head = match which {
                    0 => *list1,
                    1 => list2,
                    _ => nlist,
                };
                let mut tlist = head;
                let mut pre = NIL;
                while tlist != NIL {
                    let t = self.combine_single_path(&mut head, pre, &mut tlist, &mut singlist);
                    if t != NIL {
                        singlist = t;
                        continue;
                    }
                    pre = tlist;
                    tlist = self.lists[tlist as usize].next;
                }
                match which {
                    0 => *list1 = head,
                    1 => list2 = head,
                    _ => nlist = head,
                }
            }
            let (h, t) = (self.lists[singlist as usize].head, self.lists[singlist as usize].tail);
            if self.is_equal(h, t) {
                let nh = self.enext(h);
                let s = &mut self.lists[singlist as usize];
                s.head = nh;
                s.length -= 1;
                self.elems[t as usize].next = nh;
                self.lists[singlist as usize].next = *rings;
                *rings = singlist;
            } else {
                self.lists[singlist as usize].next = nlist;
                nlist = singlist;
            }
        }
        // Append list2 and nlist to the end of list1.
        let mut tlist = *list1;
        if tlist != NIL {
            while self.lists[tlist as usize].next != NIL {
                tlist = self.lists[tlist as usize].next;
            }
            self.lists[tlist as usize].next = list2;
        } else {
            tlist = list2;
            *list1 = list2;
        }
        if tlist != NIL {
            while self.lists[tlist as usize].next != NIL {
                tlist = self.lists[tlist as usize].next;
            }
            self.lists[tlist as usize].next = nlist;
        } else {
            *list1 = nlist;
        }
    }

    fn reverse_list(&mut self, l: u32) {
        let head = self.lists[l as usize].head;
        let mut prev = head;
        let mut next = self.enext(prev);
        self.elems[prev as usize].next = NIL;
        while next != NIL {
            let tnext = self.enext(next);
            self.elems[next as usize].next = prev;
            prev = next;
            next = tnext;
        }
        let s = &mut self.lists[l as usize];
        s.tail = s.head;
        s.head = prev;
    }

    /// `combineSinglePath(head1, pre1, list1, head2, nullptr, list2)` where `head2` and `list2`
    /// are the same variable (`singlist`).
    fn combine_single_path(&mut self, head1: &mut u32, pre1: u32, list1: &mut u32, single: &mut u32) -> u32 {
        let (l1, l2) = (*list1, *single);
        let a = self.lists[l1 as usize];
        let b = self.lists[l2 as usize];
        if self.is_equal(a.head, b.head) || self.is_equal(a.tail, b.tail) {
            if a.length < b.length {
                self.reverse_list(l1);
            } else {
                self.reverse_list(l2);
            }
        }
        let a = self.lists[l1 as usize];
        let b = self.lists[l2 as usize];
        let nl = if self.is_equal(a.head, b.tail) {
            let temp = self.enext(a.head);
            self.elems[b.tail as usize].next = temp;
            PList { head: b.head, tail: a.tail, length: a.length + b.length - 1, next: NIL }
        } else if self.is_equal(a.tail, b.head) {
            let temp = self.enext(b.head);
            self.elems[a.tail as usize].next = temp;
            PList { head: a.head, tail: b.tail, length: a.length + b.length - 1, next: NIL }
        } else {
            return NIL;
        };
        let nl = self.new_list(nl);
        // deletePath(head1, pre1, list1)
        let cur = self.lists[l1 as usize].next;
        *list1 = cur;
        if pre1 == NIL {
            *head1 = cur;
        } else {
            self.lists[pre1 as usize].next = cur;
        }
        // deletePath(head2, nullptr, list2)
        *single = self.lists[l2 as usize].next;
        nl
    }

    fn patch(&mut self, node: u32, st: [i32; 3], len: i32, rings: u32) {
        if self.bad.is_some() {
            return;
        }
        if len == self.mindimen {
            self.bad.get_or_insert("dualcon calls exit(0) in patch (a ring at the leaf size)");
            return;
        }
        let x = self.patch_split(node, st, len, rings, 0);
        let y0 = self.patch_split(node, st, len, x.0, 1);
        let y1 = self.patch_split(node, st, len, x.1, 1);
        let mut z = [NIL; 8];
        for (k, y) in [y0.0, y0.1, y1.0, y1.1].into_iter().enumerate() {
            let r = self.patch_split(node, st, len, y, 2);
            z[2 * k] = r.0;
            z[2 * k + 1] = r.1;
        }
        let len = len >> 1;
        let mut count = 0;
        for i in 0..8 {
            if z[i] != NIL {
                let nori = [st[0] + len * VERTMAP[i][0], st[1] + len * VERTMAP[i][1], st[2] + len * VERTMAP[i][2]];
                if len == self.mindimen {
                    self.bad.get_or_insert("dualcon calls exit(0) in patch (a ring at the leaf size)");
                    return;
                }
                let c = self.get_child(node, count);
                self.patch(c, nori, len, z[i]);
            }
            if self.ints[node as usize].has_child(i) {
                count += 1;
            }
        }
    }

    fn patch_split(&mut self, node: u32, st: [i32; 3], len: i32, rings: u32, dir: usize) -> (u32, u32) {
        let (mut n1, mut n2) = (NIL, NIL);
        let mut r = rings;
        while r != NIL {
            let head = self.lists[r as usize].head;
            self.patch_split_single(node, st, len, head, dir, &mut n1, &mut n2);
            r = self.lists[r as usize].next;
        }
        (n1, n2)
    }

    #[allow(clippy::too_many_arguments)]
    fn patch_split_single(&mut self, node: u32, st: [i32; 3], len: i32, head: u32, dir: usize, n1: &mut u32, n2: &mut u32) {
        if head == NIL || self.bad.is_some() {
            return;
        }
        let (side, pre1, pre2) = self.find_pair(head, st[dir] + len / 2, dir);
        if side != 0 {
            let target = if side == -1 { &mut *n1 } else { &mut *n2 };
            let nr = PList { head, tail: NIL, length: 0, next: *target };
            *target = self.new_list(nr);
            return;
        }
        let (mut pre1, mut pre2) = (pre1, pre2);
        let nxt1 = self.enext(pre1);
        let nxt2 = self.enext(pre2);
        self.elems[pre1 as usize].next = nxt2;
        self.elems[pre2 as usize].next = nxt1;
        self.connect_face(node, st, len, dir, pre1, pre2);
        if self.bad.is_some() {
            return;
        }
        for p in [&mut pre1, &mut pre2] {
            let nx = self.enext(*p);
            if self.is_equal(*p, nx) {
                if *p == nx {
                    *p = NIL;
                } else {
                    let nn = self.enext(nx);
                    self.elems[*p as usize].next = nn;
                }
            }
        }
        pre1 = self.compress_ring(pre1);
        pre2 = self.compress_ring(pre2);
        self.patch_split_single(node, st, len, pre1, dir, n1, n2);
        self.patch_split_single(node, st, len, pre2, dir, n1, n2);
    }

    fn get_side(&self, e: u32, pos: i32, dir: usize) -> i32 {
        if self.elems[e as usize].pos[dir] < pos {
            -1
        } else {
            1
        }
    }

    /// `findPair`: (side, pre1, pre2).
    fn find_pair(&self, head: u32, pos: i32, dir: usize) -> (i32, u32, u32) {
        let mut side = self.get_side(head, pos, dir);
        let anchor = head;
        let mut ppre1 = head;
        let mut cur = self.enext(head);
        while cur != anchor && self.get_side(cur, pos, dir) == side {
            ppre1 = cur;
            cur = self.enext(cur);
        }
        if cur == anchor {
            return (side, NIL, NIL);
        }
        side = self.get_side(cur, pos, dir);
        let mut ppre2 = cur;
        cur = self.enext(cur);
        while self.get_side(cur, pos, dir) == side {
            ppre2 = cur;
            cur = self.enext(cur);
        }
        if side == -1 {
            std::mem::swap(&mut ppre1, &mut ppre2);
        }
        (0, ppre1, ppre2)
    }

    fn compress_ring(&mut self, ring: u32) -> u32 {
        if ring == NIL {
            return NIL;
        }
        let mut pre = self.enext(ring);
        let mut cur = self.enext(pre);
        let mut prepre = ring;
        let mut anchor = prepre;
        loop {
            while self.is_equal(cur, prepre) {
                if cur == prepre {
                    anchor = NIL;
                    break;
                }
                let cn = self.enext(cur);
                self.elems[prepre as usize].next = cn;
                pre = self.enext(prepre);
                cur = self.enext(pre);
                anchor = prepre;
            }
            if anchor == NIL {
                break;
            }
            prepre = pre;
            pre = cur;
            cur = self.enext(cur);
            if prepre == anchor {
                break;
            }
        }
        anchor
    }

    /// `getFacePoint`: (x, y, p, q).
    fn get_face_point(&mut self, e: u32, dir: usize) -> (i32, i32, f32, f32) {
        let pos = self.elems[e as usize].pos;
        let mut avg = [0.0f32; 3];
        let mut num = 0;
        for i in 0..4 {
            let edgeind = FACE_MAP[dir * 2][i];
            let mut nst = [0; 3];
            for j in 0..3 {
                nst[j] = pos[j] + self.mindimen * VERTMAP[EDGEMAP[edgeind][0]][j];
            }
            if let Some(off) = self.edge_isect_at(nst, edgeind / 4, true) {
                avg[0] += off[0];
                avg[1] += off[1];
                avg[2] += off[2];
                num += 1;
            }
        }
        if num == 0 {
            avg = [pos[0] as f32, pos[1] as f32, pos[2] as f32];
        } else {
            let n = num as f32;
            avg = [avg[0] / n, avg[1] / n, avg[2] / n];
        }
        let xdir = (dir + 1) % 3;
        let ydir = (dir + 2) % 3;
        let (xf, yf) = (avg[xdir], avg[ydir]);
        let x = pos[xdir] >> self.minshift;
        let y = pos[ydir] >> self.minshift;
        let p = (xf - pos[xdir] as f32) / self.mindimen as f32;
        let q = (yf - pos[ydir] as f32) / self.mindimen as f32;
        (x, y, p, q)
    }

    fn connect_face(&mut self, node: u32, st: [i32; 3], len: i32, dir: usize, f1: u32, f2: u32) {
        let pos = st[dir] + len / 2;
        let xdir = (dir + 1) % 3;
        let ydir = (dir + 2) % 3;
        let f2n = self.enext(f2);
        let (x1, y1, p1, q1) = self.get_face_point(f2n, dir);
        let (x2, y2, p2, q2) = self.get_face_point(f2, dir);
        let dx = x2 as f32 + p2 - x1 as f32 - p1;
        let dy = y2 as f32 + q2 - y1 as f32 - q1;
        let (mut rx, mut ry) = (p1, q1);
        let (mut incx, mut incy) = (1, 1);
        let (mut lx, mut ly, mut hx, mut hy) = (x1, y1, x2, y2);
        if x2 < x1 {
            incx = -1;
            rx = 1.0 - rx;
            lx = x2;
            hx = x1;
        }
        if y2 < y1 {
            incy = -1;
            ry = 1.0 - ry;
            ly = y2;
            hy = y1;
        }
        let sx = dx * incx as f32;
        let sy = dy * incy as f32;
        let mut ori = [0i32; 3];
        ori[dir] = pos / self.mindimen;
        ori[xdir] = x1;
        ori[ydir] = y1;
        let mut cur_ele_n = f1;
        let mut cur_ele_p = f2n;
        let p1pos = self.elems[f1 as usize].pos;
        let mut cur_n = self.locate_leaf_from(node, len, p1pos);
        let p2pos = self.elems[f2n as usize].pos;
        let mut cur_p = self.locate_leaf_from(node, len, p2pos);
        while ori[xdir] != x2 || ori[ydir] != y2 {
            if self.bad.is_some() {
                return;
            }
            let choice;
            let next;
            if sy * (1.0 - rx) > sx * (1.0 - ry) {
                let mut ch = 1;
                let mut nx = ori[ydir] + incy;
                if nx < ly || nx > hy {
                    ch = 4;
                    nx = ori[xdir] + incx;
                }
                choice = ch;
                next = nx;
            } else {
                let mut ch = 2;
                let mut nx = ori[xdir] + incx;
                if nx < lx || nx > hx {
                    ch = 3;
                    nx = ori[ydir] + incy;
                }
                choice = ch;
                next = nx;
            }
            let walkdir;
            let inc;
            let alpha;
            if choice & 1 != 0 {
                ori[ydir] = next;
                if choice == 1 {
                    rx += if sy == 0.0 { 0.0 } else { (1.0 - ry) * sx / sy };
                    ry = 0.0;
                }
                walkdir = 2;
                inc = incy;
                alpha = if x2 < x1 { 1.0 - rx } else { rx };
            } else {
                ori[xdir] = next;
                if choice == 2 {
                    ry += if sx == 0.0 { 0.0 } else { (1.0 - rx) * sy / sx };
                    rx = 0.0;
                }
                walkdir = 1;
                inc = incx;
                alpha = if y2 < y1 { 1.0 - ry } else { ry };
            }
            let nori = [ori[0] * self.mindimen, ori[1] * self.mindimen, ori[2] * self.mindimen];
            let (node_n, st_n, _) = self.locate_cell(node, st, len, nori, dir, 1);
            let (node_p, st_p, _) = self.locate_cell(node, st, len, nori, dir, 0);
            // updateParent(newnode, len, st): the arena node keeps its index.
            if self.elems[cur_ele_n as usize].pos != st_n {
                let cn = self.enext(cur_ele_n);
                let new_ele_n = if self.elems[cn as usize].pos != st_n {
                    let e = self.new_elem(st_n, cn);
                    self.elems[cur_ele_n as usize].next = e;
                    e
                } else {
                    cn
                };
                let a = self.elems[cur_ele_n as usize].pos;
                let b = self.elems[new_ele_n as usize].pos;
                cur_n = self.patch_adjacent(a, cur_n, b, node_n, walkdir, inc, dir, 1, alpha);
                cur_ele_n = new_ele_n;
            }
            if self.elems[cur_ele_p as usize].pos != st_p {
                let new_ele_p = if self.elems[f2 as usize].pos != st_p {
                    let e = self.new_elem(st_p, cur_ele_p);
                    self.elems[f2 as usize].next = e;
                    e
                } else {
                    f2
                };
                let a = self.elems[cur_ele_p as usize].pos;
                let b = self.elems[new_ele_p as usize].pos;
                cur_p = self.patch_adjacent(a, cur_p, b, node_p, walkdir, inc, dir, 0, alpha);
                cur_ele_p = new_ele_p;
            }
        }
    }

    /// `patchAdjacent`: flips the edge parity of both leaves; returns `leaf2`.
    #[allow(clippy::too_many_arguments)]
    fn patch_adjacent(&mut self, _st1: [i32; 3], leaf1: u32, _st2: [i32; 3], leaf2: u32, walkdir: usize, inc: i32, dir: usize, side: usize, alpha: f32) -> u32 {
        let edgedir = (dir + (3 - walkdir)) % 3;
        let incdir = (dir + walkdir) % 3;
        let ind1 = if edgedir == 1 { (dir + 3 - edgedir) % 3 - 1 } else { 2 - (dir + 3 - edgedir) % 3 };
        let ind2 = if edgedir == 1 { (incdir + 3 - edgedir) % 3 - 1 } else { 2 - (incdir + 3 - edgedir) % 3 };
        let eind1 = (edgedir << 2) | (side << ind1) | ((if inc > 0 { 1 } else { 0 }) << ind2);
        let eind2 = (edgedir << 2) | (side << ind1) | ((if inc > 0 { 0 } else { 1 }) << ind2);
        self.flip_edge_alpha(leaf1, eind1, alpha);
        self.flip_edge_alpha(leaf2, eind2, alpha);
        // updateParent(node, len, st1/st2, nleaf): the arena leaves keep their index.
        leaf2
    }

    /// `locateCell`: (leaf, rst, rlen). New cells are made on the way.
    fn locate_cell(&mut self, node: u32, st: [i32; 3], len: i32, ori: [i32; 3], dir: usize, side: i32) -> (u32, [i32; 3], i32) {
        let len = len >> 1;
        let mut ind = 0usize;
        for i in 0..3 {
            ind <<= 1;
            let hi = if i == dir && side == 1 { ori[i] > st[i] + len } else { ori[i] >= st[i] + len };
            if hi {
                ind |= 1;
            }
        }
        let rst = [st[0] + VERTMAP[ind][0] * len, st[1] + VERTMAP[ind][1] * len, st[2] + VERTMAP[ind][2] * len];
        let nd = self.ints[node as usize];
        if nd.has_child(ind) {
            let chd = nd.ch[nd.count(ind)];
            if nd.is_child_leaf(ind) {
                (chd, rst, len)
            } else {
                self.locate_cell(chd, rst, len, ori, dir, side)
            }
        } else if len == self.mindimen {
            let l = self.new_leaf();
            self.insert_child(node, ind, l, true);
            (l, rst, len)
        } else {
            let c = self.new_internal();
            let r = self.locate_cell(c, rst, len, ori, dir, side);
            self.insert_child(node, ind, c, false);
            r
        }
    }

    // ---- signs

    fn build_signs_root(&mut self) {
        let mut table = [0u8; 1 << 12];
        for i in 0..256usize {
            let mut ind = 0usize;
            for j in (0..12).rev() {
                ind <<= 1;
                if ((i >> EDGEMAP[j][0]) & 1) ^ ((i >> EDGEMAP[j][1]) & 1) != 0 {
                    ind |= 1;
                }
            }
            table[ind] = i as u8;
        }
        let root = self.root;
        self.build_signs(&table, root, false, 1);
    }

    fn build_signs(&mut self, table: &[u8; 4096], node: u32, is_leaf: bool, sg: i32) -> [i32; 8] {
        let mut rvalue = [0i32; 8];
        if node == NIL {
            return [sg; 8];
        }
        if !is_leaf {
            let (chd, leaf) = self.fill_children(node);
            rvalue[0] = sg;
            let oris = self.build_signs(table, chd[0], leaf[0], sg);
            for i in 1..8 {
                let cube = self.build_signs(table, chd[i], leaf[i], oris[i]);
                rvalue[i] = cube[i];
            }
        } else {
            let lf = &mut self.leaves[node as usize];
            lf.signs = table[lf.edge_parity as usize];
            if (sg ^ lf.signs as i32) & 1 != 0 {
                lf.signs = !lf.signs;
            }
            for i in 0..8 {
                rvalue[i] = self.get_sign(node, i);
            }
        }
        rvalue
    }

    // ---- flood fill

    fn clear_process_bits(&mut self, node: u32, height: i32) {
        if height == 0 {
            self.leaves[node as usize].flood = 0;
            return;
        }
        let (chd, _) = self.fill_children(node);
        for c in chd {
            if c != NIL {
                self.clear_process_bits(c, height - 1);
            }
        }
    }

    fn set_in_process_all(&mut self, st: [i32; 3], dir: usize) {
        for i in 0..4 {
            let nst = [st[0] + DIR_CELL[dir][i][0] * self.mindimen, st[1] + DIR_CELL[dir][i][1] * self.mindimen, st[2] + DIR_CELL[dir][i][2] * self.mindimen];
            match self.locate_leaf_check(nst) {
                Some(c) => self.leaves[c as usize].flood |= 1 << DIR_EDGE[dir][i],
                None => {
                    self.bad.get_or_insert("dualcon flood fill reads a cell that does not exist");
                }
            }
        }
    }

    fn flip_parity_all(&mut self, st: [i32; 3], dir: usize) {
        for i in 0..4 {
            let nst = [st[0] + DIR_CELL[dir][i][0] * self.mindimen, st[1] + DIR_CELL[dir][i][1] * self.mindimen, st[2] + DIR_CELL[dir][i][2] * self.mindimen];
            let c = self.locate_leaf(nst);
            self.leaves[c as usize].edge_parity ^= 1 << DIR_EDGE[dir][i];
        }
    }

    fn in_process(&self, l: u32, e: usize) -> bool {
        (self.leaves[l as usize].flood >> e) & 1 != 0
    }

    fn flood_fill_root(&mut self) {
        let root = self.root;
        self.clear_process_bits(root, self.max_depth);
        let mut threshold = self.flood_fill_node(root, [0, 0, 0], self.dimen, self.max_depth, 0);
        threshold = (threshold as f32 * self.thresh) as i32;
        self.clear_process_bits(root, self.max_depth);
        self.flood_fill_node(root, [0, 0, 0], self.dimen, self.max_depth, threshold);
    }

    fn flood_fill_node(&mut self, node: u32, st: [i32; 3], len: i32, height: i32, threshold: i32) -> i32 {
        if self.bad.is_some() {
            return 0;
        }
        if height == 0 {
            return self.flood_fill_leaf(node, st, len, threshold);
        }
        let mut maxtotal = 0;
        let len = len >> 1;
        let (chd, _) = self.fill_children(node);
        for i in 0..8 {
            if chd[i] != NIL {
                let nst = [st[0] + VERTMAP[i][0] * len, st[1] + VERTMAP[i][1] * len, st[2] + VERTMAP[i][2] * len];
                let d = self.flood_fill_node(chd[i], nst, len, height - 1, threshold);
                maxtotal = d.max(maxtotal);
            }
        }
        maxtotal
    }

    /// The edges of the 4 cells around the edge `(nst, dir)` that the walk visits next:
    /// for each `fcEdges` row, the first (s == 0) or the last edge with `test` true.
    fn walk_edges(&mut self, nst: [i32; 3], dir: usize, len: i32, by_parity: bool) -> Vec<([i32; 3], usize, u32, usize)> {
        let st_mask = [[0, -len, -len], [-len, 0, -len], [-len, -len, 0]];
        let mut cst = [[0i32; 3]; 2];
        for j in 0..3 {
            cst[0][j] = nst[j];
            cst[1][j] = nst[j] + st_mask[dir][j];
        }
        let cs = [self.locate_leaf(cst[0]), self.locate_leaf(cst[1])];
        let s = self.get_sign(cs[0], 0);
        let mut out = Vec::with_capacity(4);
        for find in 0..4 {
            let cind = FC_CELLS[find];
            let test = |o: &Octree, e: usize| if by_parity { o.edge_parity(cs[cind], e) } else { o.in_process(cs[cind], e) };
            let mut found = None;
            if s == 0 {
                for eind in 0..3 {
                    let e = FC_EDGES[dir][find][eind];
                    if test(self, e) {
                        found = Some(e);
                        break;
                    }
                }
            } else {
                for eind in (0..3).rev() {
                    let e = FC_EDGES[dir][find][eind];
                    if test(self, e) {
                        found = Some(e);
                        break;
                    }
                }
            }
            // "Wrong! this is not a consistent sign.": nothing.
            if let Some(edge) = found {
                let v = VERTMAP[EDGEMAP[edge][0]];
                let est = [cst[cind][0] + v[0] * len, cst[cind][1] + v[1] * len, cst[cind][2] + v[2] * len];
                out.push((est, edge / 4, cs[cind], edge));
            }
        }
        out
    }

    fn flood_fill_leaf(&mut self, leaf: u32, st: [i32; 3], len: i32, threshold: i32) -> i32 {
        let mut maxtotal = 0;
        for i in 0..12 {
            let par = self.edge_parity(leaf, i);
            let inp = self.in_process(leaf, i);
            if !(par && !inp) {
                continue;
            }
            let mut queue: VecDeque<([i32; 3], usize)> = VecDeque::new();
            let mut total = 1;
            let v = VERTMAP[EDGEMAP[i][0]];
            let mst = [st[0] + v[0] * len, st[1] + v[1] * len, st[2] + v[2] * len];
            let mdir = i / 4;
            self.set_in_process_all(mst, mdir);
            queue.push_back((mst, mdir));
            while let Some((nst, dir)) = queue.pop_front() {
                if self.bad.is_some() {
                    return 0;
                }
                for (est, edir, cell, edge) in self.walk_edges(nst, dir, len, true) {
                    if !self.in_process(cell, edge) {
                        self.set_in_process_all(est, edir);
                        queue.push_back((est, edir));
                        total += 1;
                    }
                }
            }
            if threshold == 0 {
                maxtotal = total.max(maxtotal);
                continue;
            }
            if total >= threshold {
                continue;
            }
            self.flip_parity_all(mst, mdir);
            queue.push_back((mst, mdir));
            while let Some((nst, dir)) = queue.pop_front() {
                if self.bad.is_some() {
                    return 0;
                }
                for (est, edir, cell, edge) in self.walk_edges(nst, dir, len, false) {
                    if self.edge_parity(cell, edge) {
                        self.flip_parity_all(est, edir);
                        queue.push_back((est, edir));
                    }
                }
            }
        }
        maxtotal
    }

    // ---- output

    fn count_intersection(&self, node: u32, height: i32, nedge: &mut usize, ncell: &mut usize) {
        if height > 0 {
            let nd = &self.ints[node as usize];
            for k in 0..nd.num() {
                self.count_intersection(nd.ch[k], height - 1, nedge, ncell);
            }
        } else {
            *nedge += self.num_edge_table[self.primal_edges_mask2(node)];
            let smask = self.sign_mask(node);
            if smask > 0 && smask < 255 {
                *ncell += 1;
            }
        }
    }

    fn compute_minimizer(&mut self, l: u32, st: [i32; 3], len: i32, rvalue: &mut [f32; 3]) -> Result<(), &'static str> {
        let (pts, norms, parity) = self.fill_edge_intersections(l, st, len);
        match self.mode {
            Mode::Centroid => {
                for k in 0..3 {
                    rvalue[k] = st[k] as f32 + (len / 2) as f32;
                }
            }
            Mode::MassPoint => {
                *rvalue = [0.0; 3];
                let mut ec = 0;
                for i in 0..12 {
                    if parity[i] {
                        for k in 0..3 {
                            rvalue[k] += pts[i][k];
                        }
                        ec += 1;
                    }
                }
                if ec != 0 {
                    let n = ec as f32;
                    for k in 0..3 {
                        rvalue[k] /= n;
                    }
                }
            }
            Mode::Sharp => {
                let mut mp = [0.0f32; 3];
                let mut ata = [0.0f32; 6];
                let mut atb = [0.0f32; 3];
                let mut ec = 0;
                for i in 0..12 {
                    if parity[i] {
                        let n = norms[i];
                        let p = pts[i];
                        ata[0] += n[0] * n[0];
                        ata[1] += n[0] * n[1];
                        ata[2] += n[0] * n[2];
                        ata[3] += n[1] * n[1];
                        ata[4] += n[1] * n[2];
                        ata[5] += n[2] * n[2];
                        let pn = p[0] * n[0] + p[1] * n[1] + p[2] * n[2];
                        atb[0] += n[0] * pn;
                        atb[1] += n[1] * pn;
                        atb[2] += n[2] * pn;
                        mp[0] += p[0];
                        mp[1] += p[1];
                        mp[2] += p[2];
                        ec += 1;
                    }
                }
                if ec != 0 {
                    let n = ec as f32;
                    for k in 0..3 {
                        mp[k] /= n;
                    }
                    *rvalue = solve_least_squares(&ata, &atb, &mp).ok_or("dualcon SHARP: the QEF matrix has a value that is not finite")?;
                }
                let nh1 = self.hermite_num * len as f32;
                let nh2 = (1.0 + self.hermite_num) * len as f32;
                let s = [st[0] as f32, st[1] as f32, st[2] as f32];
                if rvalue[0] < s[0] - nh1 || rvalue[1] < s[1] - nh1 || rvalue[2] < s[2] - nh1 || rvalue[0] > s[0] + nh2 || rvalue[1] > s[1] + nh2 || rvalue[2] > s[2] + nh2 {
                    *rvalue = mp;
                }
            }
        }
        Ok(())
    }

    fn generate_minimizer(&mut self, node: u32, st: [i32; 3], len: i32, height: i32, offset: &mut i32) -> Result<(), &'static str> {
        if height == 0 {
            let mut rvalue = [st[0] as f32 + (len / 2) as f32, st[1] as f32 + (len / 2) as f32, st[2] as f32 + (len / 2) as f32];
            self.compute_minimizer(node, st, len, &mut rvalue)?;
            for j in 0..3 {
                rvalue[j] = rvalue[j] * self.range / self.dimen as f32 + self.origin[j];
            }
            let smask = self.sign_mask(node);
            let mult = if smask > 0 && smask < 255 { 1 } else { 0 };
            for _ in 0..mult {
                self.out_verts.push(rvalue);
            }
            self.leaves[node as usize].minimizer = *offset;
            *offset += mult;
            return Ok(());
        }
        let len = len >> 1;
        let (chd, _) = self.fill_children(node);
        for i in 0..8 {
            if chd[i] != NIL {
                let nst = [st[0] + VERTMAP[i][0] * len, st[1] + VERTMAP[i][1] * len, st[2] + VERTMAP[i][2] * len];
                self.generate_minimizer(chd[i], nst, len, height - 1, offset)?;
            }
        }
        Ok(())
    }

    fn cell_proc_contour(&mut self, node: u32, leaf: bool, depth: i32) {
        if node == NIL || leaf {
            return;
        }
        let mut chd = [NIL; 8];
        for i in 0..8 {
            chd[i] = self.child_or_nil(node, i);
        }
        let nd = self.ints[node as usize];
        for i in 0..8 {
            self.cell_proc_contour(chd[i], nd.is_child_leaf(i), depth - 1);
        }
        for m in &CELL_PROC_FACE_MASK {
            let nf = [chd[m[0]], chd[m[1]]];
            let lf = [nd.is_child_leaf(m[0]), nd.is_child_leaf(m[1])];
            self.face_proc_contour(nf, lf, [depth - 1; 2], depth - 1, m[2]);
        }
        for m in &CELL_PROC_EDGE_MASK {
            let ne = [chd[m[0]], chd[m[1]], chd[m[2]], chd[m[3]]];
            let le = [nd.is_child_leaf(m[0]), nd.is_child_leaf(m[1]), nd.is_child_leaf(m[2]), nd.is_child_leaf(m[3])];
            self.edge_proc_contour(ne, le, [depth - 1; 4], depth - 1, m[4]);
        }
    }

    fn face_proc_contour(&mut self, node: [u32; 2], leaf: [bool; 2], depth: [i32; 2], maxdep: i32, dir: usize) {
        if node[0] == NIL || node[1] == NIL {
            return;
        }
        if leaf[0] && leaf[1] {
            return;
        }
        let mut chd = [[NIL; 8]; 2];
        for j in 0..2 {
            if !leaf[j] {
                for i in 0..8 {
                    chd[j][i] = self.child_or_nil(node[j], i);
                }
            }
        }
        for i in 0..4 {
            let c = [FACE_PROC_FACE_MASK[dir][i][0], FACE_PROC_FACE_MASK[dir][i][1]];
            let mut nf = [NIL; 2];
            let mut lf = [false; 2];
            let mut df = [0; 2];
            for j in 0..2 {
                if leaf[j] {
                    lf[j] = leaf[j];
                    nf[j] = node[j];
                    df[j] = depth[j];
                } else {
                    lf[j] = self.ints[node[j] as usize].is_child_leaf(c[j]);
                    nf[j] = chd[j][c[j]];
                    df[j] = depth[j] - 1;
                }
            }
            self.face_proc_contour(nf, lf, df, maxdep - 1, FACE_PROC_FACE_MASK[dir][i][2]);
        }
        let orders = [[0, 0, 1, 1], [0, 1, 0, 1]];
        for i in 0..4 {
            let m = FACE_PROC_EDGE_MASK[dir][i];
            let c = [m[1], m[2], m[3], m[4]];
            let order = orders[m[0]];
            let mut ne = [NIL; 4];
            let mut le = [false; 4];
            let mut de = [0; 4];
            for j in 0..4 {
                let o = order[j];
                if leaf[o] {
                    le[j] = leaf[o];
                    ne[j] = node[o];
                    de[j] = depth[o];
                } else {
                    le[j] = self.ints[node[o] as usize].is_child_leaf(c[j]);
                    ne[j] = chd[o][c[j]];
                    de[j] = depth[o] - 1;
                }
            }
            self.edge_proc_contour(ne, le, de, maxdep - 1, m[5]);
        }
    }

    fn edge_proc_contour(&mut self, node: [u32; 4], leaf: [bool; 4], depth: [i32; 4], maxdep: i32, dir: usize) {
        if node.contains(&NIL) {
            return;
        }
        if leaf.iter().all(|&x| x) {
            // processEdgeWrite
            let edgeind = PROCESS_EDGE_MASK[dir][3];
            if self.edge_parity(node[3], edgeind) {
                let flip = self.get_sign(node[3], EDGEMAP[edgeind][1]) > 0;
                let m = |i: usize| self.leaves[node[i] as usize].minimizer;
                let q = if flip { [m(2), m(3), m(1), m(0)] } else { [m(0), m(1), m(3), m(2)] };
                self.out_quads.push(q);
            }
            return;
        }
        let mut chd = [[NIL; 8]; 4];
        for j in 0..4 {
            if !leaf[j] {
                for i in 0..8 {
                    chd[j][i] = self.child_or_nil(node[j], i);
                }
            }
        }
        for i in 0..2 {
            let m = EDGE_PROC_EDGE_MASK[dir][i];
            let mut ne = [NIL; 4];
            let mut le = [false; 4];
            let mut de = [0; 4];
            for j in 0..4 {
                if leaf[j] {
                    le[j] = leaf[j];
                    ne[j] = node[j];
                    de[j] = depth[j];
                } else {
                    le[j] = self.ints[node[j] as usize].is_child_leaf(m[j]);
                    ne[j] = chd[j][m[j]];
                    de[j] = depth[j] - 1;
                }
            }
            self.edge_proc_contour(ne, le, de, maxdep - 1, m[4]);
        }
    }
}

/// `dualcon()` with the `DualConInputReader` of `dualcon_c_api.cpp`. `tris` are the corner
/// triangles as vertex indices; `bmin`/`bmax` are the bounds of all vertices. Returns the vertices
/// and the quads (in the `add_vert` and `add_quad` order).
#[allow(clippy::type_complexity)]
pub fn dualcon(co: &[[f32; 3]], tris: &[[u32; 3]], bmin: [f32; 3], bmax: [f32; 3], p: &Params) -> Result<(Vec<[f32; 3]>, Vec<[i32; 4]>), String> {
    if p.depth < 1 || p.depth > GRID_DIMENSION {
        return Err(format!("REMESH modifier: octree_depth {} is not solved (the dualcon grid has 2^{} cells)", p.depth, GRID_DIMENSION));
    }
    // DualConInputReader::reset (max uses the new min, but only min and maxsize are read later).
    let mut maxsize = 0.0f32;
    for i in 0..3 {
        let d = bmax[i] - bmin[i];
        maxsize = if d > maxsize { d } else { maxsize };
    }
    let mut origin = [0.0f32; 3];
    for i in 0..3 {
        origin[i] = (bmax[i] + bmin[i]) / 2.0 - maxsize / 2.0;
    }
    for o in origin.iter_mut() {
        *o -= maxsize * (1.0 / p.scale - 1.0) / 2.0;
    }
    maxsize *= 1.0 / p.scale;

    let dimen = 1i32 << GRID_DIMENSION;
    let mut o = Octree {
        ints: Vec::new(),
        leaves: Vec::new(),
        elems: Vec::new(),
        lists: Vec::new(),
        root: 0,
        dimen,
        mindimen: dimen >> p.depth,
        minshift: GRID_DIMENSION - p.depth,
        max_depth: p.depth,
        origin,
        range: maxsize,
        use_flood_fill: p.flood_fill,
        thresh: p.threshold,
        hermite_num: p.hermite_num,
        mode: p.mode,
        num_edge_table: [0; 8],
        edge_count_table: [[0; 3]; 8],
        bad: None,
        out_verts: Vec::new(),
        out_quads: Vec::new(),
    };
    o.build_tables();
    // The leaf 0 is the target of a bad child read; it is not in the tree.
    o.new_leaf();
    o.root = o.new_internal();

    // scanConvert
    for t in tris {
        let vt = [co[t[0] as usize], co[t[1] as usize], co[t[2] as usize]];
        if vt.iter().any(|v| v.iter().any(|x| x.is_nan())) {
            continue;
        }
        o.add_triangle(vt);
        if let Some(e) = o.bad {
            return Err(format!("REMESH modifier: {}", e));
        }
    }
    let root = o.root;
    o.cell_proc_parity(root, false, o.max_depth);
    o.prepare_primal_edges_mask(root);
    o.trace_root();
    o.trace_root();
    o.build_signs_root();
    if o.use_flood_fill {
        o.flood_fill_root();
        o.build_signs_root();
    }
    if let Some(e) = o.bad {
        return Err(format!("REMESH modifier: {}", e));
    }
    // writeOut
    let (mut nquads, mut nverts) = (0usize, 0usize);
    o.count_intersection(root, o.max_depth, &mut nquads, &mut nverts);
    let mut offset = 0;
    o.generate_minimizer(root, [0, 0, 0], dimen, o.max_depth, &mut offset).map_err(|e| format!("REMESH modifier: {}", e))?;
    o.cell_proc_contour(root, false, o.max_depth);
    if let Some(e) = o.bad {
        return Err(format!("REMESH modifier: {}", e));
    }
    if o.out_verts.len() != nverts || o.out_quads.len() != nquads {
        return Err(format!(
            "REMESH modifier: dualcon wrote {} of {} vertices and {} of {} quads (Blender leaves the rest undefined)",
            o.out_verts.len(),
            nverts,
            o.out_quads.len(),
            nquads
        ));
    }
    let nv = o.out_verts.len() as i32;
    if o.out_quads.iter().any(|q| q.iter().any(|&v| v < 0 || v >= nv)) {
        return Err("REMESH modifier: dualcon wrote a quad with a vertex index out of range".into());
    }
    Ok((o.out_verts, o.out_quads))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cube() -> (Vec<[f32; 3]>, Vec<[u32; 3]>) {
        let v = vec![[-1.0, -1.0, -1.0], [1.0, -1.0, -1.0], [1.0, 1.0, -1.0], [-1.0, 1.0, -1.0], [-1.0, -1.0, 1.0], [1.0, -1.0, 1.0], [1.0, 1.0, 1.0], [-1.0, 1.0, 1.0]];
        let q = [[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]];
        let mut t = Vec::new();
        for f in q {
            t.push([f[0], f[1], f[2]]);
            t.push([f[0], f[2], f[3]]);
        }
        (v, t)
    }

    #[test]
    fn svd_of_a_diagonal_and_a_full_matrix() {
        let (u, s, v) = jacobi_svd3(&[[1.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 2.0]]).unwrap();
        assert_eq!(s, [3.0, 2.0, 1.0]);
        assert_eq!(u[1][0].abs(), 1.0);
        assert_eq!(v[2][1].abs(), 1.0);
        let a = [[2.0, 1.0, 0.5], [1.0, 3.0, 0.25], [0.5, 0.25, 1.0]];
        let (u, s, v) = jacobi_svd3(&a).unwrap();
        for r in 0..3 {
            for c in 0..3 {
                let x: f32 = (0..3).map(|k| u[r][k] * s[k] * v[c][k]).sum();
                assert!((x - a[r][c]).abs() < 1e-5, "{r} {c} {x}");
            }
        }
    }

    #[test]
    fn cube_modes_give_closed_quad_meshes() {
        let (v, t) = cube();
        for mode in [Mode::Centroid, Mode::MassPoint, Mode::Sharp] {
            let p = Params { mode, flood_fill: true, threshold: 1.0, hermite_num: 1.0, scale: 0.9, depth: 4 };
            let (verts, quads) = dualcon(&v, &t, [-1.0; 3], [1.0; 3], &p).unwrap();
            assert!(!verts.is_empty() && !quads.is_empty(), "{mode:?}");
            // Closed: each edge is in two quads.
            let mut ec = std::collections::HashMap::new();
            for q in &quads {
                for k in 0..4 {
                    let (a, b) = (q[k], q[(k + 1) % 4]);
                    *ec.entry((a.min(b), a.max(b))).or_insert(0) += 1;
                }
            }
            assert!(ec.values().all(|&n| n == 2), "{mode:?}");
        }
    }
}
