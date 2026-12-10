//! Port of Blender `blenlib/intern/mesh_intersect.cc` (Blender v5.2.0, `WITH_GMP`): the exact
//! triangle mesh intersection of the EXACT boolean (`trimesh_nary_intersect`,
//! `trimesh_self_intersect`, `triangulate_polymesh`).
//!
//! The port runs serially. Blender runs some loops in parallel, but it creates all vertices and
//! the faces of the result in serial loops ("so that Boolean is repeatable regardless of
//! parallelism"), so the ids and the order are the same.
//!
//! - `Vert`, `Face`: owned by [`IMeshArena`] and addressed by index. The index is the `id`
//!   (`next_vert_id_++`, `next_face_id_++`).
//! - The BVH overlap pairs come from [`crate::kdopbvh`]. Blender sorts the pairs by
//!   `(indexA, indexB)`, so only the set of pairs matters: all ordered pairs of different leafs
//!   whose boxes touch (`BLI_bvhtree_overlap` without `BVH_OVERLAP_SELF`).
//! - The iterated maps (`itt_map`, `plane_cls`) use [`BliMap`] (Blender slot order).

#![allow(
    clippy::too_many_arguments,
    clippy::needless_range_loop,
    clippy::collapsible_if
)]

use super::bli_map::{BliKey, BliMap};
use super::cdt::{CdtInput, CdtResult, delaunay_2d_calc};
use super::exact::{Frac, Mpq, mpq_from_f64, mpq_get_d};
use crate::delaunay::{CDT_INSIDE, std_sort};
use crate::kdopbvh::{KdopBvh, normalize_v3};
use crate::polyfill::{axis_dominant_v3_to_m3_negate, mul_v2_m3v3, polyfill_calc};
use num_traits::{Signed, Zero};
use std::collections::HashMap;

pub const NO_INDEX: i32 = -1;
pub(crate) const FLT_EPSILON: f32 = f32::EPSILON;
const DBL_EPSILON: f64 = f64::EPSILON;

pub type Mpq3 = [Mpq; 3];

/* -------------------------------------------------------------------- */
/* Exact vector helpers.                                                 */
/* -------------------------------------------------------------------- */

pub(crate) fn sub3(a: &Mpq3, b: &Mpq3) -> Mpq3 {
    [&a[0] - &b[0], &a[1] - &b[1], &a[2] - &b[2]]
}

pub(crate) fn fr3(a: &Mpq3) -> [Frac; 3] {
    [Frac::of(&a[0]), Frac::of(&a[1]), Frac::of(&a[2])]
}

pub(crate) fn fsub3(a: &[Frac; 3], b: &[Frac; 3]) -> [Frac; 3] {
    [a[0].sub(&b[0]), a[1].sub(&b[1]), a[2].sub(&b[2])]
}

pub(crate) fn fdot3(a: &[Frac; 3], b: &[Frac; 3]) -> Frac {
    a[0].mul(&b[0]).add(&a[1].mul(&b[1])).add(&a[2].mul(&b[2]))
}

pub(crate) fn fcross3(a: &[Frac; 3], b: &[Frac; 3]) -> [Frac; 3] {
    [
        a[1].mul(&b[2]).sub(&a[2].mul(&b[1])),
        a[2].mul(&b[0]).sub(&a[0].mul(&b[2])),
        a[0].mul(&b[1]).sub(&a[1].mul(&b[0])),
    ]
}

/// `math::cross(a, b)` (exact).
fn cross3(a: &Mpq3, b: &Mpq3) -> Mpq3 {
    let c = fcross3(&fr3(a), &fr3(b));
    [c[0].to_mpq(), c[1].to_mpq(), c[2].to_mpq()]
}

/// `math::dot(a, b)` (exact).
fn dot3(a: &Mpq3, b: &Mpq3) -> Mpq {
    fdot3(&fr3(a), &fr3(b)).to_mpq()
}

/// `sgn(math::dot(a - b, n))`.
fn sign_dot_sub(a: &Mpq3, b: &Mpq3, n: &Mpq3) -> i32 {
    fdot3(&fsub3(&fr3(a), &fr3(b)), &fr3(n)).sign()
}

fn is_zero3(a: &Mpq3) -> bool {
    a[0].is_zero() && a[1].is_zero() && a[2].is_zero()
}

/// `math::dominant_axis` for `mpq3` and `double3`.
fn dominant_axis_mpq(a: &Mpq3) -> usize {
    let b = [a[0].abs(), a[1].abs(), a[2].abs()];
    if b[0] > b[1] {
        if b[0] > b[2] { 0 } else { 2 }
    } else if b[1] > b[2] {
        1
    } else {
        2
    }
}

fn dominant_axis_d(a: &[f64; 3]) -> usize {
    let b = [a[0].abs(), a[1].abs(), a[2].abs()];
    if b[0] > b[1] {
        if b[0] > b[2] { 0 } else { 2 }
    } else if b[1] > b[2] {
        1
    } else {
        2
    }
}

pub(crate) fn dsub(a: &[f64; 3], b: &[f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn dadd(a: &[f64; 3], b: &[f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

/// `math::dot` (`result = a[0] * b[0]; result += a[i] * b[i]`).
pub(crate) fn ddot(a: &[f64; 3], b: &[f64; 3]) -> f64 {
    let mut r = a[0] * b[0];
    r += a[1] * b[1];
    r += a[2] * b[2];
    r
}

fn dcross(a: &[f64; 3], b: &[f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn dabs(a: &[f64; 3]) -> [f64; 3] {
    [a[0].abs(), a[1].abs(), a[2].abs()]
}

/* -------------------------------------------------------------------- */
/* Vert, Plane, Face.                                                    */
/* -------------------------------------------------------------------- */

/// `meshintersect::Vert`.
#[derive(Clone, Debug)]
pub struct Vert {
    pub co_exact: Mpq3,
    pub co: [f64; 3],
    pub id: i32,
    pub orig: i32,
}

impl Vert {
    /// `Vert::hash()` (on the double coordinates).
    fn hash(&self) -> u64 {
        let mut x = self.co[0].to_bits();
        let mut y = self.co[1].to_bits();
        let mut z = self.co[2].to_bits();
        x = (x >> 56) ^ (x >> 46) ^ x;
        y = (y >> 55) ^ (y >> 45) ^ y;
        z = (z >> 54) ^ (z >> 44) ^ z;
        x ^ y ^ z
    }
}

/// `meshintersect::Plane`.
#[derive(Clone, Debug)]
pub struct Plane {
    pub norm_exact: Mpq3,
    pub d_exact: Mpq,
    pub norm: [f64; 3],
    pub d: f64,
}

impl Plane {
    /// `Plane(const mpq3 &norm_exact, const mpq_class &d_exact)`.
    fn new_exact(norm_exact: Mpq3, d_exact: Mpq) -> Plane {
        let norm = [
            mpq_get_d(&norm_exact[0]),
            mpq_get_d(&norm_exact[1]),
            mpq_get_d(&norm_exact[2]),
        ];
        let d = mpq_get_d(&d_exact);
        Plane {
            norm_exact,
            d_exact,
            norm,
            d,
        }
    }

    /// `Plane(const double3 &norm, double d)`: the exact part is "not populated" (zero).
    fn new_double(norm: [f64; 3], d: f64) -> Plane {
        Plane {
            norm_exact: [Mpq::zero(), Mpq::zero(), Mpq::zero()],
            d_exact: Mpq::zero(),
            norm,
            d,
        }
    }

    pub fn exact_populated(&self) -> bool {
        !is_zero3(&self.norm_exact)
    }

    /// `Plane::make_canonical()`.
    fn make_canonical(&mut self) {
        if !self.norm_exact[0].is_zero() {
            let den = self.norm_exact[0].clone();
            self.norm_exact = [
                Mpq::from_integer(1.into()),
                &self.norm_exact[1] / &den,
                &self.norm_exact[2] / &den,
            ];
            self.d_exact = &self.d_exact / &den;
        } else if !self.norm_exact[1].is_zero() {
            let den = self.norm_exact[1].clone();
            self.norm_exact = [
                Mpq::zero(),
                Mpq::from_integer(1.into()),
                &self.norm_exact[2] / &den,
            ];
            self.d_exact = &self.d_exact / &den;
        } else if !self.norm_exact[2].is_zero() {
            let den = self.norm_exact[2].clone();
            self.norm_exact = [Mpq::zero(), Mpq::zero(), Mpq::from_integer(1.into())];
            self.d_exact = &self.d_exact / &den;
        } else {
            self.d_exact = Mpq::zero();
        }
        self.norm = [
            mpq_get_d(&self.norm_exact[0]),
            mpq_get_d(&self.norm_exact[1]),
            mpq_get_d(&self.norm_exact[2]),
        ];
        self.d = mpq_get_d(&self.d_exact);
    }
}

impl PartialEq for Plane {
    /// `Plane::operator==` (exact fields).
    fn eq(&self, o: &Plane) -> bool {
        self.norm_exact == o.norm_exact && self.d_exact == o.d_exact
    }
}

impl BliKey for Plane {
    /// `Plane::hash()` (on the double fields).
    fn bli_hash(&self) -> u64 {
        let mut x = self.norm[0].to_bits();
        let mut y = self.norm[1].to_bits();
        let mut z = self.norm[2].to_bits();
        let mut d = self.d.to_bits();
        x = (x >> 56) ^ (x >> 46) ^ x;
        y = (y >> 55) ^ (y >> 45) ^ y;
        z = (z >> 54) ^ (z >> 44) ^ z;
        d = (d >> 53) ^ (d >> 43) ^ d;
        x ^ y ^ z ^ d
    }
}

/// `meshintersect::Face`. `vert` holds arena vertex indices.
#[derive(Clone, Debug)]
pub struct Face {
    pub vert: Vec<usize>,
    pub edge_orig: Vec<i32>,
    pub is_intersect: Vec<bool>,
    pub plane: Option<Box<Plane>>,
    pub id: i32,
    pub orig: i32,
}

impl Face {
    pub fn size(&self) -> usize {
        self.vert.len()
    }
}

/* -------------------------------------------------------------------- */
/* IMeshArena and IMesh.                                                 */
/* -------------------------------------------------------------------- */

/// The `blender::parallel_sort` build: `Tbb` = `tbb::parallel_sort` (the Blender release
/// build), `Serial` = `std::sort` (a build without `WITH_TBB`, the GMP oracle).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SortMode {
    #[default]
    Tbb,
    Serial,
}

/// `blender::parallel_sort` in the build that `mode` names.
pub(crate) fn parallel_sort<T: Clone>(v: &mut [T], mode: SortMode, less: &impl Fn(&T, &T) -> bool) {
    match mode {
        SortMode::Serial => std_sort(v, less),
        SortMode::Tbb => tbb_parallel_sort(v, less),
    }
}

/// oneTBB `tbb::parallel_sort` (`oneapi/tbb/parallel_sort.h`). The order of equal keys comes
/// from the range splits (`quick_sort_range::split_range`) and the `std::sort` of each leaf.
/// The port splits each range of 500 or more items, as `auto_partitioner` does until its depth
/// limit (about 500 * 2^9 items), so the result does not depend on the thread count there.
pub(crate) fn tbb_parallel_sort<T: Clone>(v: &mut [T], less: &impl Fn(&T, &T) -> bool) {
    const MIN_PARALLEL_SIZE: usize = 500;
    if v.len() < MIN_PARALLEL_SIZE {
        std_sort(v, less);
        return;
    }
    // `parallel_quick_sort`: an input that is sorted already stays as it is.
    if (1..v.len()).all(|k| !less(&v[k], &v[k - 1])) {
        return;
    }
    tbb_quick_sort_range(v, less);
}

fn tbb_quick_sort_range<T: Clone>(v: &mut [T], less: &impl Fn(&T, &T) -> bool) {
    const GRAINSIZE: usize = 500;
    if v.len() < GRAINSIZE {
        std_sort(v, less);
        return;
    }
    let j = tbb_split_range(v, less);
    let (left, right) = v.split_at_mut(j);
    tbb_quick_sort_range(left, less);
    tbb_quick_sort_range(&mut right[1..], less);
}

fn tbb_median_of_three<T>(
    a: &[T],
    l: usize,
    m: usize,
    r: usize,
    less: &impl Fn(&T, &T) -> bool,
) -> usize {
    if less(&a[l], &a[m]) {
        if less(&a[m], &a[r]) {
            m
        } else if less(&a[l], &a[r]) {
            r
        } else {
            l
        }
    } else if less(&a[r], &a[m]) {
        m
    } else if less(&a[r], &a[l]) {
        r
    } else {
        l
    }
}

/// `quick_sort_range::split_range`: the pivot goes to its final index `j`, which it returns.
fn tbb_split_range<T: Clone>(a: &mut [T], less: &impl Fn(&T, &T) -> bool) -> usize {
    let size = a.len();
    let off = size / 8;
    let m1 = tbb_median_of_three(a, 0, off, off * 2, less);
    let m2 = tbb_median_of_three(a, off * 3, off * 4, off * 5, less);
    let m3 = tbb_median_of_three(a, off * 6, off * 7, size - 1, less);
    let m = tbb_median_of_three(a, m1, m2, m3, less);
    if m != 0 {
        a.swap(0, m);
    }
    let mut i = 0;
    let mut j = size;
    'partition: loop {
        loop {
            j -= 1;
            if !less(&a[0], &a[j]) {
                break;
            }
        }
        loop {
            if i == j {
                break 'partition;
            }
            i += 1;
            if !less(&a[i], &a[0]) {
                break;
            }
        }
        if i == j {
            break;
        }
        a.swap(i, j);
    }
    a.swap(j, 0);
    j
}

/// `IMeshArena`: owns the vertices (de-duplicated on the exact coordinates) and the faces.
#[derive(Default)]
pub struct IMeshArena {
    pub verts: Vec<Vert>,
    pub faces: Vec<Face>,
    vset: HashMap<u64, Vec<usize>>,
    /// The `parallel_sort` build to copy (`Tbb` by default, as the Blender release).
    pub sort_mode: SortMode,
}

impl IMeshArena {
    pub fn new() -> IMeshArena {
        IMeshArena::default()
    }

    pub fn vert(&self, v: usize) -> &Vert {
        &self.verts[v]
    }

    pub fn face(&self, f: usize) -> &Face {
        &self.faces[f]
    }

    fn find(&self, probe: &Vert) -> Option<usize> {
        let bucket = self.vset.get(&probe.hash())?;
        bucket
            .iter()
            .copied()
            .find(|&v| self.verts[v].co_exact == probe.co_exact)
    }

    /// `add_or_find_vert(const mpq3 &co, int orig)`.
    pub fn add_or_find_vert_mpq(&mut self, co: Mpq3, orig: i32) -> usize {
        let dco = [mpq_get_d(&co[0]), mpq_get_d(&co[1]), mpq_get_d(&co[2])];
        self.add_or_find(co, dco, orig)
    }

    /// `add_or_find_vert(const double3 &co, int orig)`.
    pub fn add_or_find_vert_double(&mut self, co: [f64; 3], orig: i32) -> usize {
        let mco = [
            mpq_from_f64(co[0]),
            mpq_from_f64(co[1]),
            mpq_from_f64(co[2]),
        ];
        self.add_or_find(mco, co, orig)
    }

    fn add_or_find(&mut self, mco: Mpq3, dco: [f64; 3], orig: i32) -> usize {
        let vtry = Vert {
            co_exact: mco,
            co: dco,
            id: NO_INDEX,
            orig: NO_INDEX,
        };
        if let Some(v) = self.find(&vtry) {
            return v;
        }
        let id = self.verts.len();
        let h = vtry.hash();
        self.verts.push(Vert {
            id: id as i32,
            orig,
            ..vtry
        });
        self.vset.entry(h).or_default().push(id);
        id
    }

    /// `find_vert(const mpq3 &co)`.
    pub fn find_vert(&self, co: &Mpq3) -> Option<usize> {
        let dco = [mpq_get_d(&co[0]), mpq_get_d(&co[1]), mpq_get_d(&co[2])];
        self.find(&Vert {
            co_exact: co.clone(),
            co: dco,
            id: NO_INDEX,
            orig: NO_INDEX,
        })
    }

    /// `add_face(verts, orig, edge_origs, is_intersect)`.
    pub fn add_face(
        &mut self,
        verts: Vec<usize>,
        orig: i32,
        edge_origs: Vec<i32>,
        is_intersect: Vec<bool>,
    ) -> usize {
        let id = self.faces.len();
        self.faces.push(Face {
            vert: verts,
            edge_orig: edge_origs,
            is_intersect,
            plane: None,
            id: id as i32,
            orig,
        });
        id
    }

    /// `add_face(verts, orig, edge_origs)`.
    pub fn add_face_eo(&mut self, verts: Vec<usize>, orig: i32, edge_origs: Vec<i32>) -> usize {
        let n = verts.len();
        self.add_face(verts, orig, edge_origs, vec![false; n])
    }

    /// `Face::populate_plane(need_exact)`.
    pub fn populate_plane(&mut self, f: usize, need_exact: bool) {
        if let Some(p) = &self.faces[f].plane {
            if !need_exact || p.exact_populated() {
                return;
            }
        }
        let face = &self.faces[f];
        let plane = if need_exact {
            let normal_exact = if face.size() > 3 {
                // math::cross_poly (Newell's method).
                let co: Vec<[Frac; 3]> = face
                    .vert
                    .iter()
                    .map(|&v| fr3(&self.verts[v].co_exact))
                    .collect();
                let nv = co.len();
                let mut n = [
                    Frac::of(&Mpq::zero()),
                    Frac::of(&Mpq::zero()),
                    Frac::of(&Mpq::zero()),
                ];
                let mut prev = nv - 1;
                for cur in 0..nv {
                    let (p, c) = (&co[prev], &co[cur]);
                    n[0] = n[0].add(&p[1].sub(&c[1]).mul(&p[2].add(&c[2])));
                    n[1] = n[1].add(&p[2].sub(&c[2]).mul(&p[0].add(&c[0])));
                    n[2] = n[2].add(&p[0].sub(&c[0]).mul(&p[1].add(&c[1])));
                    prev = cur;
                }
                [n[0].to_mpq(), n[1].to_mpq(), n[2].to_mpq()]
            } else {
                let v0 = &self.verts[face.vert[0]].co_exact;
                let v1 = &self.verts[face.vert[1]].co_exact;
                let v2 = &self.verts[face.vert[2]].co_exact;
                cross3(&sub3(v0, v2), &sub3(v1, v2))
            };
            let d_exact = -dot3(&normal_exact, &self.verts[face.vert[0]].co_exact);
            Plane::new_exact(normal_exact, d_exact)
        } else {
            let normal = if face.size() > 3 {
                let co: Vec<[f64; 3]> = face.vert.iter().map(|&v| self.verts[v].co).collect();
                let nv = co.len();
                let mut n = [0.0f64; 3];
                let mut prev = nv - 1;
                for cur in 0..nv {
                    let (p, c) = (co[prev], co[cur]);
                    n[0] += (p[1] - c[1]) * (p[2] + c[2]);
                    n[1] += (p[2] - c[2]) * (p[0] + c[0]);
                    n[2] += (p[0] - c[0]) * (p[1] + c[1]);
                    prev = cur;
                }
                n
            } else {
                let v0 = self.verts[face.vert[0]].co;
                let v1 = self.verts[face.vert[1]].co;
                let v2 = self.verts[face.vert[2]].co;
                dcross(&dsub(&v0, &v2), &dsub(&v1, &v2))
            };
            let d = -ddot(&normal, &self.verts[face.vert[0]].co);
            Plane::new_double(normal, d)
        };
        self.faces[f].plane = Some(Box::new(plane));
    }

    fn plane(&self, f: usize) -> &Plane {
        self.faces[f].plane.as_ref().expect("plane populated")
    }
}

/// `IMesh`: a list of arena faces. `None` is a removed face (`erase_face_positions`).
#[derive(Clone, Debug, Default)]
pub struct IMesh {
    pub faces: Vec<Option<usize>>,
    /// `vert_` after `populate_vert` (arena vertex indices).
    pub verts: Vec<usize>,
    pub vert_populated: bool,
}

impl IMesh {
    pub fn from_faces(faces: Vec<usize>) -> IMesh {
        IMesh {
            faces: faces.into_iter().map(Some).collect(),
            verts: Vec::new(),
            vert_populated: false,
        }
    }

    pub fn face_size(&self) -> usize {
        self.faces.len()
    }

    /// `face(i)` of a mesh without removed faces.
    pub fn face(&self, i: usize) -> usize {
        self.faces[i].expect("face")
    }

    /// `IMesh::populate_vert()`: the vertices in first-use order, then sorted with the
    /// `fix_order` rule (input vertices by `orig`, then the new ones by `id`).
    pub fn populate_vert(&mut self, arena: &IMeshArena) {
        if self.vert_populated {
            return;
        }
        let mut seen = vec![false; arena.verts.len()];
        let mut vs = Vec::new();
        for f in self.faces.iter().flatten() {
            for &v in &arena.faces[*f].vert {
                if !seen[v] {
                    seen[v] = true;
                    vs.push(v);
                }
            }
        }
        // `parallel_sort`: vertices of different input meshes can have the same `orig` (Blender
        // sets the index inside its own mesh), so the order of equal keys must be the order of
        // the build (libstdc++ `std::sort`, or `tbb::parallel_sort` from 500 items).
        parallel_sort(&mut vs, arena.sort_mode, &|&a: &usize, &b: &usize| {
            let (va, vb) = (&arena.verts[a], &arena.verts[b]);
            if va.orig != NO_INDEX && vb.orig != NO_INDEX {
                return va.orig < vb.orig;
            }
            if va.orig != NO_INDEX {
                return true;
            }
            if vb.orig != NO_INDEX {
                return false;
            }
            va.id < vb.id
        });
        self.verts = vs;
        self.vert_populated = true;
    }

    pub fn set_dirty_verts(&mut self) {
        self.vert_populated = false;
        self.verts.clear();
    }

    /// `IMesh::erase_face_positions`: true if the face was removed (set to `None`).
    pub fn erase_face_positions(
        &mut self,
        f_index: usize,
        face_pos_erase: &[bool],
        arena: &mut IMeshArena,
    ) -> bool {
        let cur = self.face(f_index);
        let cur_len = arena.faces[cur].size();
        let to_erase_num = face_pos_erase[..cur_len].iter().filter(|&&e| e).count();
        if to_erase_num == 0 {
            return false;
        }
        let new_len = cur_len - to_erase_num;
        if new_len < 3 {
            self.faces[f_index] = None;
            return true;
        }
        let cf = &arena.faces[cur];
        let mut nv = Vec::with_capacity(new_len);
        let mut ne = Vec::with_capacity(new_len);
        let mut ni = Vec::with_capacity(new_len);
        for i in 0..cur_len {
            if !face_pos_erase[i] {
                nv.push(cf.vert[i]);
                ne.push(cf.edge_orig[i]);
                ni.push(cf.is_intersect[i]);
            }
        }
        let orig = cf.orig;
        self.faces[f_index] = Some(arena.add_face(nv, orig, ne, ni));
        false
    }

    /// `IMesh::remove_null_faces`.
    pub fn remove_null_faces(&mut self) {
        self.faces.retain(|f| f.is_some());
    }
}

/* -------------------------------------------------------------------- */
/* Bounding boxes.                                                       */
/* -------------------------------------------------------------------- */

/// `meshintersect::BoundingBox` (float).
#[derive(Clone, Copy, Debug)]
pub struct BoundingBox {
    pub min: [f32; 3],
    pub max: [f32; 3],
}

impl Default for BoundingBox {
    fn default() -> Self {
        BoundingBox {
            min: [f32::MAX; 3],
            max: [-f32::MAX; 3],
        }
    }
}

impl BoundingBox {
    /// `combine(const double3 &p)`: `math::min_max(float3(p), min, max)`.
    pub(crate) fn combine_point(&mut self, p: &[f64; 3]) {
        for i in 0..3 {
            let v = p[i] as f32;
            if v < self.min[i] {
                self.min[i] = v;
            }
            if v > self.max[i] {
                self.max[i] = v;
            }
        }
    }

    /// `combine(const BoundingBox &bb)`: `math::min` / `math::max` per component.
    fn combine_bb(&mut self, bb: &BoundingBox) {
        for i in 0..3 {
            self.min[i] = if bb.min[i] < self.min[i] {
                bb.min[i]
            } else {
                self.min[i]
            };
            self.max[i] = if self.max[i] < bb.max[i] {
                bb.max[i]
            } else {
                self.max[i]
            };
        }
    }

    pub(crate) fn expand(&mut self, pad: f32) {
        for i in 0..3 {
            self.min[i] -= pad;
            self.max[i] += pad;
        }
    }
}

/// `bbs_might_intersect` = `isect_aabb_aabb_v3` (strict).
pub(crate) fn bbs_might_intersect(a: &BoundingBox, b: &BoundingBox) -> bool {
    a.min[0] < b.max[0]
        && a.min[1] < b.max[1]
        && a.min[2] < b.max[2]
        && b.min[0] < a.max[0]
        && b.min[1] < a.max[1]
        && b.min[2] < a.max[2]
}

/// `calc_face_bounding_boxes`.
fn calc_face_bounding_boxes(m: &IMesh, arena: &IMeshArena) -> Vec<BoundingBox> {
    let n = m.face_size();
    let mut ans = vec![BoundingBox::default(); n];
    let mut max_abs_val = 0.0f64;
    for i in 0..n {
        let mut max_abs = 0.0f64;
        for &v in &arena.faces[m.face(i)].vert {
            let co = &arena.verts[v].co;
            ans[i].combine_point(co);
            for k in 0..3 {
                // max_dd
                let a = co[k].abs();
                max_abs = if max_abs > a { max_abs } else { a };
            }
        }
        max_abs_val = if max_abs > max_abs_val {
            max_abs
        } else {
            max_abs_val
        };
    }
    let pad_factor = 10.0f32;
    // `float pad = max_abs_val == 0.0f ? FLT_EPSILON : 2 * FLT_EPSILON * max_abs_val;`
    let mut pad: f32 = if max_abs_val == 0.0 {
        FLT_EPSILON
    } else {
        ((2.0f32 * FLT_EPSILON) as f64 * max_abs_val) as f32
    };
    pad *= pad_factor;
    for bb in ans.iter_mut() {
        bb.expand(pad);
    }
    ans
}

/* -------------------------------------------------------------------- */
/* Coplanar clusters.                                                    */
/* -------------------------------------------------------------------- */

#[derive(Clone, Debug, Default)]
struct CoplanarCluster {
    tris: Vec<usize>,
    bb: BoundingBox,
}

impl CoplanarCluster {
    fn new(t: usize, bb: &BoundingBox) -> CoplanarCluster {
        let mut c = CoplanarCluster::default();
        c.add_tri(t, bb);
        c
    }
    fn add_tri(&mut self, t: usize, bb: &BoundingBox) {
        self.tris.push(t);
        self.bb.combine_bb(bb);
    }
}

struct CoplanarClusterInfo {
    clusters: Vec<CoplanarCluster>,
    tri_cluster: Vec<i32>,
}

impl CoplanarClusterInfo {
    fn new(numtri: usize) -> Self {
        CoplanarClusterInfo {
            clusters: Vec::new(),
            tri_cluster: vec![-1; numtri],
        }
    }
    fn tri_cluster(&self, t: usize) -> i32 {
        self.tri_cluster[t]
    }
    fn add_cluster(&mut self, cl: CoplanarCluster) {
        let c = self.clusters.len();
        for &t in &cl.tris {
            self.tri_cluster[t] = c as i32;
        }
        self.clusters.push(cl);
    }
}

/* -------------------------------------------------------------------- */
/* Triangle-triangle intersection.                                       */
/* -------------------------------------------------------------------- */

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum IttKind {
    None,
    Point,
    Segment,
    Coplanar,
}

#[derive(Clone, Debug)]
struct IttValue {
    p1: Option<Mpq3>,
    p2: Option<Mpq3>,
    t_source: i32,
    kind: IttKind,
}

impl IttValue {
    fn none() -> IttValue {
        IttValue {
            p1: None,
            p2: None,
            t_source: -1,
            kind: IttKind::None,
        }
    }
    fn kind(k: IttKind) -> IttValue {
        IttValue {
            kind: k,
            ..IttValue::none()
        }
    }
}

/// `project_3d_to_2d`.
fn project_3d_to_2d(p: &Mpq3, proj_axis: usize) -> [Mpq; 2] {
    match proj_axis {
        0 => [p[1].clone(), p[2].clone()],
        1 => [p[0].clone(), p[2].clone()],
        _ => [p[0].clone(), p[1].clone()],
    }
}

/// `supremum_dot_cross`.
fn supremum_dot_cross(a: &[f64; 3], b: &[f64; 3]) -> f64 {
    let abs_a = dabs(a);
    let abs_b = dabs(b);
    let c = [
        abs_a[1] * abs_b[2] + abs_a[2] * abs_b[1],
        abs_a[2] * abs_b[0] + abs_a[0] * abs_b[2],
        abs_a[0] * abs_b[1] + abs_a[1] * abs_b[0],
    ];
    ddot(&c, &c)
}

const INDEX_DOT_PLANE_COORDS: i32 = 15;
const INDEX_DOT_CROSS: i32 = 11;
const INDEX_PLANE_SIDE: i32 = 3 + 2 * INDEX_DOT_PLANE_COORDS;

/// `filter_plane_side`.
fn filter_plane_side(
    p: &[f64; 3],
    plane_p: &[f64; 3],
    plane_no: &[f64; 3],
    abs_p: &[f64; 3],
    abs_plane_p: &[f64; 3],
    abs_plane_no: &[f64; 3],
) -> i32 {
    let d = ddot(&dsub(p, plane_p), plane_no);
    if d == 0.0 {
        return 0;
    }
    let supremum = ddot(&dadd(abs_p, abs_plane_p), abs_plane_no);
    let err_bound = supremum * INDEX_PLANE_SIDE as f64 * DBL_EPSILON;
    if d.abs() > err_bound {
        return if d > 0.0 { 1 } else { -1 };
    }
    0
}

/// `tti_interp(a, b, c, n)` = `a - alpha * (a - b)`, `alpha = dot(a - c, n) / dot(a - b, n)`.
fn tti_interp(a: &Mpq3, b: &Mpq3, c: &Mpq3, n: &Mpq3) -> Mpq3 {
    let (fa, fb, fc, fnn) = (fr3(a), fr3(b), fr3(c), fr3(n));
    let ab = fsub3(&fa, &fb);
    let ac = fsub3(&fa, &fc);
    let den = fdot3(&ab, &fnn);
    let num = fdot3(&ac, &fnn);
    // alpha = num / den; result_i = a_i - alpha * ab_i.
    let alpha = Frac {
        n: &num.n * &den.d,
        d: &num.d * &den.n,
    };
    let one = |k: usize| {
        let r = fa[k].sub(&alpha.mul(&ab[k]));
        // Normalize the sign of the denominator (Mpq::new does it).
        r.to_mpq()
    };
    [one(0), one(1), one(2)]
}

/// `tti_above(a, b, c, ad)` = `sgn(dot(ad, cross(b - a, c - a)))`.
fn tti_above(a: &Mpq3, b: &Mpq3, c: &Mpq3, ad: &[Frac; 3]) -> i32 {
    let fa = fr3(a);
    let ba = fsub3(&fr3(b), &fa);
    let ca = fsub3(&fr3(c), &fa);
    let n = fcross3(&ba, &ca);
    fdot3(ad, &n).sign()
}

/// `itt_canon2`.
fn itt_canon2(
    p1: &Mpq3,
    q1: &Mpq3,
    r1: &Mpq3,
    p2: &Mpq3,
    q2: &Mpq3,
    r2: &Mpq3,
    n1: &Mpq3,
    n2: &Mpq3,
) -> IttValue {
    let p1p2 = fsub3(&fr3(p2), &fr3(p1));
    let (intersect_1, intersect_2);
    if tti_above(p1, q1, r2, &p1p2) > 0 {
        if tti_above(p1, r1, r2, &p1p2) <= 0 {
            if tti_above(p1, r1, q2, &p1p2) > 0 {
                intersect_1 = tti_interp(p1, r1, p2, n2);
                intersect_2 = tti_interp(p2, r2, p1, n1);
            } else {
                intersect_1 = tti_interp(p2, q2, p1, n1);
                intersect_2 = tti_interp(p2, r2, p1, n1);
            }
        } else {
            return IttValue::kind(IttKind::None);
        }
    } else if tti_above(p1, q1, q2, &p1p2) < 0 {
        return IttValue::kind(IttKind::None);
    } else if tti_above(p1, r1, q2, &p1p2) >= 0 {
        intersect_1 = tti_interp(p1, r1, p2, n2);
        intersect_2 = tti_interp(p1, q1, p2, n2);
    } else {
        intersect_1 = tti_interp(p2, q2, p1, n1);
        intersect_2 = tti_interp(p1, q1, p2, n2);
    }
    if intersect_1 == intersect_2 {
        return IttValue {
            p1: Some(intersect_1),
            ..IttValue::kind(IttKind::Point)
        };
    }
    IttValue {
        p1: Some(intersect_1),
        p2: Some(intersect_2),
        ..IttValue::kind(IttKind::Segment)
    }
}

/// `itt_canon1`.
fn itt_canon1(
    p1: &Mpq3,
    q1: &Mpq3,
    r1: &Mpq3,
    p2: &Mpq3,
    q2: &Mpq3,
    r2: &Mpq3,
    n1: &Mpq3,
    n2: &Mpq3,
    sp2: i32,
    sq2: i32,
    sr2: i32,
) -> IttValue {
    if sp2 > 0 {
        if sq2 > 0 {
            return itt_canon2(p1, r1, q1, r2, p2, q2, n1, n2);
        }
        if sr2 > 0 {
            return itt_canon2(p1, r1, q1, q2, r2, p2, n1, n2);
        }
        return itt_canon2(p1, q1, r1, p2, q2, r2, n1, n2);
    }
    if sp2 < 0 {
        if sq2 < 0 {
            return itt_canon2(p1, q1, r1, r2, p2, q2, n1, n2);
        }
        if sr2 < 0 {
            return itt_canon2(p1, q1, r1, q2, r2, p2, n1, n2);
        }
        return itt_canon2(p1, r1, q1, p2, q2, r2, n1, n2);
    }
    if sq2 < 0 {
        if sr2 >= 0 {
            return itt_canon2(p1, r1, q1, q2, r2, p2, n1, n2);
        }
        return itt_canon2(p1, q1, r1, p2, q2, r2, n1, n2);
    }
    if sq2 > 0 {
        if sr2 > 0 {
            return itt_canon2(p1, r1, q1, p2, q2, r2, n1, n2);
        }
        return itt_canon2(p1, q1, r1, q2, r2, p2, n1, n2);
    }
    if sr2 > 0 {
        return itt_canon2(p1, q1, r1, r2, p2, q2, n1, n2);
    }
    if sr2 < 0 {
        return itt_canon2(p1, r1, q1, r2, p2, q2, n1, n2);
    }
    IttValue::kind(IttKind::Coplanar)
}

/// `intersect_tri_tri(tm, t1, t2)`.
fn intersect_tri_tri(tm: &IMesh, arena: &IMeshArena, t1: usize, t2: usize) -> IttValue {
    let tri1 = arena.face(tm.face(t1));
    let tri2 = arena.face(tm.face(t2));
    let vp1 = arena.vert(tri1.vert[0]);
    let vq1 = arena.vert(tri1.vert[1]);
    let vr1 = arena.vert(tri1.vert[2]);
    let vp2 = arena.vert(tri2.vert[0]);
    let vq2 = arena.vert(tri2.vert[1]);
    let vr2 = arena.vert(tri2.vert[2]);
    let plane1 = tri1.plane.as_ref().unwrap();
    let plane2 = tri2.plane.as_ref().unwrap();

    let (d_p1, d_q1, d_r1) = (&vp1.co, &vq1.co, &vr1.co);
    let (d_p2, d_q2, d_r2) = (&vp2.co, &vq2.co, &vr2.co);
    let d_n2 = &plane2.norm;
    let abs_d_p1 = dabs(d_p1);
    let abs_d_q1 = dabs(d_q1);
    let abs_d_r1 = dabs(d_r1);
    let abs_d_r2 = dabs(d_r2);
    let abs_d_n2 = dabs(d_n2);
    let mut sp1 = filter_plane_side(d_p1, d_r2, d_n2, &abs_d_p1, &abs_d_r2, &abs_d_n2);
    let mut sq1 = filter_plane_side(d_q1, d_r2, d_n2, &abs_d_q1, &abs_d_r2, &abs_d_n2);
    let mut sr1 = filter_plane_side(d_r1, d_r2, d_n2, &abs_d_r1, &abs_d_r2, &abs_d_n2);
    if (sp1 > 0 && sq1 > 0 && sr1 > 0) || (sp1 < 0 && sq1 < 0 && sr1 < 0) {
        return IttValue::kind(IttKind::None);
    }
    let d_n1 = &plane1.norm;
    let abs_d_p2 = dabs(d_p2);
    let abs_d_q2 = dabs(d_q2);
    let abs_d_n1 = dabs(d_n1);
    let mut sp2 = filter_plane_side(d_p2, d_r1, d_n1, &abs_d_p2, &abs_d_r1, &abs_d_n1);
    let mut sq2 = filter_plane_side(d_q2, d_r1, d_n1, &abs_d_q2, &abs_d_r1, &abs_d_n1);
    let mut sr2 = filter_plane_side(d_r2, d_r1, d_n1, &abs_d_r2, &abs_d_r1, &abs_d_n1);
    if (sp2 > 0 && sq2 > 0 && sr2 > 0) || (sp2 < 0 && sq2 < 0 && sr2 < 0) {
        return IttValue::kind(IttKind::None);
    }

    let (p1, q1, r1) = (&vp1.co_exact, &vq1.co_exact, &vr1.co_exact);
    let (p2, q2, r2) = (&vp2.co_exact, &vq2.co_exact, &vr2.co_exact);
    let n2 = &plane2.norm_exact;
    if sp1 == 0 {
        sp1 = sign_dot_sub(p1, r2, n2);
    }
    if sq1 == 0 {
        sq1 = sign_dot_sub(q1, r2, n2);
    }
    if sr1 == 0 {
        sr1 = sign_dot_sub(r1, r2, n2);
    }
    if (sp1 * sq1 > 0) && (sp1 * sr1 > 0) {
        return IttValue::kind(IttKind::None);
    }
    let n1 = &plane1.norm_exact;
    if sp2 == 0 {
        sp2 = sign_dot_sub(p2, r1, n1);
    }
    if sq2 == 0 {
        sq2 = sign_dot_sub(q2, r1, n1);
    }
    if sr2 == 0 {
        sr2 = sign_dot_sub(r2, r1, n1);
    }
    if (sp2 * sq2 > 0) && (sp2 * sr2 > 0) {
        return IttValue::kind(IttKind::None);
    }

    let mut ans = if sp1 > 0 {
        if sq1 > 0 {
            itt_canon1(r1, p1, q1, p2, r2, q2, n1, n2, sp2, sr2, sq2)
        } else if sr1 > 0 {
            itt_canon1(q1, r1, p1, p2, r2, q2, n1, n2, sp2, sr2, sq2)
        } else {
            itt_canon1(p1, q1, r1, p2, q2, r2, n1, n2, sp2, sq2, sr2)
        }
    } else if sp1 < 0 {
        if sq1 < 0 {
            itt_canon1(r1, p1, q1, p2, q2, r2, n1, n2, sp2, sq2, sr2)
        } else if sr1 < 0 {
            itt_canon1(q1, r1, p1, p2, q2, r2, n1, n2, sp2, sq2, sr2)
        } else {
            itt_canon1(p1, q1, r1, p2, r2, q2, n1, n2, sp2, sr2, sq2)
        }
    } else if sq1 < 0 {
        if sr1 >= 0 {
            itt_canon1(q1, r1, p1, p2, r2, q2, n1, n2, sp2, sr2, sq2)
        } else {
            itt_canon1(p1, q1, r1, p2, q2, r2, n1, n2, sp2, sq2, sr2)
        }
    } else if sq1 > 0 {
        if sr1 > 0 {
            itt_canon1(p1, q1, r1, p2, r2, q2, n1, n2, sp2, sr2, sq2)
        } else {
            itt_canon1(q1, r1, p1, p2, q2, r2, n1, n2, sp2, sq2, sr2)
        }
    } else if sr1 > 0 {
        itt_canon1(r1, p1, q1, p2, q2, r2, n1, n2, sp2, sq2, sr2)
    } else if sr1 < 0 {
        itt_canon1(r1, p1, q1, p2, r2, q2, n1, n2, sp2, sr2, sq2)
    } else {
        IttValue::kind(IttKind::Coplanar)
    };
    if ans.kind == IttKind::Coplanar {
        ans.t_source = t2 as i32;
    }
    ans
}

/* -------------------------------------------------------------------- */
/* CDT of triangles with intersections.                                  */
/* -------------------------------------------------------------------- */

struct CdtData {
    /// Index of the face (in the arena) whose plane is `t_plane`.
    t_plane_face: usize,
    vert: Vec<[Mpq; 2]>,
    edge: Vec<(i32, i32)>,
    face: Vec<Vec<i32>>,
    input_face: Vec<usize>,
    is_reversed: Vec<bool>,
    cdt_out: CdtResult<Mpq>,
    verts_to_edge: BliMap<(i32, i32), i32>,
    proj_axis: usize,
}

impl CdtData {
    fn new(t_plane_face: usize, proj_axis: usize) -> CdtData {
        CdtData {
            t_plane_face,
            vert: Vec::new(),
            edge: Vec::new(),
            face: Vec::new(),
            input_face: Vec::new(),
            is_reversed: Vec::new(),
            cdt_out: CdtResult::default(),
            verts_to_edge: BliMap::default(),
            proj_axis,
        }
    }
}

fn prepare_need_vert(cd: &mut CdtData, p3d: &Mpq3) -> i32 {
    let p2d = project_3d_to_2d(p3d, cd.proj_axis);
    cd.vert.push(p2d);
    (cd.vert.len() - 1) as i32
}

/// `unproject_cdt_vert`.
fn unproject_cdt_vert(cd: &CdtData, arena: &IMeshArena, p2d: &[Mpq; 2]) -> Mpq3 {
    let plane = arena.plane(cd.t_plane_face);
    let n = &plane.norm_exact;
    let d = &plane.d_exact;
    match cd.proj_axis {
        0 => {
            let num = -(&n[1] * &p2d[0] + &n[2] * &p2d[1] + d);
            [&num / &n[0], p2d[0].clone(), p2d[1].clone()]
        }
        1 => {
            let num = -(&n[0] * &p2d[0] + &n[2] * &p2d[1] + d);
            [p2d[0].clone(), &num / &n[1], p2d[1].clone()]
        }
        _ => {
            let num = -(&n[0] * &p2d[0] + &n[1] * &p2d[1] + d);
            [p2d[0].clone(), p2d[1].clone(), &num / &n[2]]
        }
    }
}

fn prepare_need_edge(cd: &mut CdtData, p1: &Mpq3, p2: &Mpq3) {
    let v1 = prepare_need_vert(cd, p1);
    let v2 = prepare_need_vert(cd, p2);
    cd.edge.push((v1, v2));
}

fn prepare_need_tri(cd: &mut CdtData, tm: &IMesh, arena: &IMeshArena, t: usize) {
    let tri = arena.face(tm.face(t));
    let v0 = prepare_need_vert(cd, &arena.vert(tri.vert[0]).co_exact);
    let v1 = prepare_need_vert(cd, &arena.vert(tri.vert[1]).co_exact);
    let v2 = prepare_need_vert(cd, &arena.vert(tri.vert[2]).co_exact);
    let tplane = tri.plane.as_ref().unwrap();
    let rev = if !tplane.norm_exact[cd.proj_axis].is_negative() {
        cd.proj_axis == 1
    } else {
        cd.proj_axis != 1
    };
    if rev {
        cd.face.push(vec![v0, v2, v1]);
    } else {
        cd.face.push(vec![v0, v1, v2]);
    }
    cd.input_face.push(t);
    cd.is_reversed.push(rev);
}

fn prepare_cdt_input(tm: &IMesh, arena: &IMeshArena, t: usize, itts: &[IttValue]) -> CdtData {
    let f = tm.face(t);
    let proj_axis = dominant_axis_mpq(&arena.plane(f).norm_exact);
    let mut ans = CdtData::new(f, proj_axis);
    prepare_need_tri(&mut ans, tm, arena, t);
    for itt in itts {
        match itt.kind {
            IttKind::None => {}
            IttKind::Point => {
                prepare_need_vert(&mut ans, itt.p1.as_ref().unwrap());
            }
            IttKind::Segment => {
                prepare_need_edge(&mut ans, itt.p1.as_ref().unwrap(), itt.p2.as_ref().unwrap());
            }
            IttKind::Coplanar => {
                prepare_need_tri(&mut ans, tm, arena, itt.t_source as usize);
            }
        }
    }
    ans
}

fn prepare_cdt_input_for_cluster(
    tm: &IMesh,
    arena: &IMeshArena,
    clinfo: &CoplanarClusterInfo,
    c: usize,
    itts: &[IttValue],
) -> CdtData {
    let cl = &clinfo.clusters[c];
    let t0 = cl.tris[0];
    let f0 = tm.face(t0);
    let proj_axis = dominant_axis_mpq(&arena.plane(f0).norm_exact);
    let mut ans = CdtData::new(f0, proj_axis);
    for &t in &cl.tris {
        prepare_need_tri(&mut ans, tm, arena, t);
    }
    for itt in itts {
        match itt.kind {
            IttKind::Point => {
                prepare_need_vert(&mut ans, itt.p1.as_ref().unwrap());
            }
            IttKind::Segment => {
                prepare_need_edge(&mut ans, itt.p1.as_ref().unwrap(), itt.p2.as_ref().unwrap());
            }
            _ => {}
        }
    }
    ans
}

fn sorted_int_pair(p: (i32, i32)) -> (i32, i32) {
    if p.0 <= p.1 { p } else { (p.1, p.0) }
}

fn populate_cdt_edge_map(verts_to_edge: &mut BliMap<(i32, i32), i32>, cdt_out: &CdtResult<Mpq>) {
    verts_to_edge.reserve(cdt_out.edge.len() as i64);
    for (e, &edge) in cdt_out.edge.iter().enumerate() {
        verts_to_edge.add(sorted_int_pair(edge), e as i32);
    }
}

/// `do_cdt`.
fn do_cdt(cd: &mut CdtData) {
    let input = CdtInput {
        vert: std::mem::take(&mut cd.vert),
        edge: std::mem::take(&mut cd.edge),
        face: std::mem::take(&mut cd.face),
        epsilon: Mpq::zero(),
        need_ids: true,
    };
    cd.cdt_out = delaunay_2d_calc(&input, CDT_INSIDE);
    cd.vert = input.vert;
    cd.edge = input.edge;
    cd.face = input.face;
    const MAKE_EDGE_MAP_THRESHOLD: usize = 15;
    if cd.cdt_out.edge.len() >= MAKE_EDGE_MAP_THRESHOLD {
        let mut m = BliMap::default();
        populate_cdt_edge_map(&mut m, &cd.cdt_out);
        cd.verts_to_edge = m;
    }
}

/// `get_cdt_edge_orig`: (orig, is_intersect).
fn get_cdt_edge_orig(
    i0: i32,
    i1: i32,
    cd: &CdtData,
    in_tm: &IMesh,
    arena: &IMeshArena,
) -> (i32, bool) {
    let foff = cd.cdt_out.face_edge_offset;
    let mut e = NO_INDEX;
    if !cd.verts_to_edge.is_empty() {
        let vpair = sorted_int_pair((i0, i1));
        e = *cd.verts_to_edge.get(&vpair).unwrap_or(&NO_INDEX);
    } else {
        for (ee, &edge) in cd.cdt_out.edge.iter().enumerate() {
            if (edge.0 == i0 && edge.1 == i1) || (edge.0 == i1 && edge.1 == i0) {
                e = ee as i32;
                break;
            }
        }
    }
    if e == NO_INDEX {
        return (NO_INDEX, false);
    }
    let mut face_eorig = NO_INDEX;
    let mut have_non_face_eorig = false;
    for &orig_index in &cd.cdt_out.edge_orig[e as usize] {
        if orig_index >= foff {
            if face_eorig == NO_INDEX {
                let in_face_index = (orig_index / foff) as usize - 1;
                let pos = (orig_index % foff) as usize;
                let in_tm_face_index = cd.input_face[in_face_index];
                let facep = arena.face(in_tm.face(in_tm_face_index));
                let is_rev = cd.is_reversed[in_face_index];
                let eorig = if is_rev {
                    facep.edge_orig[2 - pos]
                } else {
                    facep.edge_orig[pos]
                };
                if eorig != NO_INDEX {
                    face_eorig = eorig;
                }
            }
        } else {
            if !have_non_face_eorig {
                have_non_face_eorig = true;
            }
            if face_eorig != NO_INDEX && have_non_face_eorig {
                break;
            }
        }
    }
    if face_eorig != NO_INDEX {
        return (face_eorig, false);
    }
    if have_non_face_eorig {
        return (NO_INDEX, true);
    }
    (NO_INDEX, false)
}

/// `cdt_tri_as_imesh_face`.
fn cdt_tri_as_imesh_face(
    cdt_out_t: usize,
    cdt_in_t: usize,
    cd: &CdtData,
    tm: &IMesh,
    arena: &mut IMeshArena,
) -> usize {
    let cdt_out = &cd.cdt_out;
    let t_orig = arena.face(tm.face(cd.input_face[cdt_in_t])).orig;
    let i0 = cdt_out.face[cdt_out_t][0];
    let i1 = cdt_out.face[cdt_out_t][1];
    let i2 = cdt_out.face[cdt_out_t][2];
    let v0co = unproject_cdt_vert(cd, arena, &cdt_out.vert[i0 as usize]);
    let v1co = unproject_cdt_vert(cd, arena, &cdt_out.vert[i1 as usize]);
    let v2co = unproject_cdt_vert(cd, arena, &cdt_out.vert[i2 as usize]);
    let v0 = arena.add_or_find_vert_mpq(v0co, NO_INDEX);
    let v1 = arena.add_or_find_vert_mpq(v1co, NO_INDEX);
    let v2 = arena.add_or_find_vert_mpq(v2co, NO_INDEX);
    let facep = if cd.is_reversed[cdt_in_t] {
        let (oe0, is0) = get_cdt_edge_orig(i0, i2, cd, tm, arena);
        let (oe1, is1) = get_cdt_edge_orig(i2, i1, cd, tm, arena);
        let (oe2, is2) = get_cdt_edge_orig(i1, i0, cd, tm, arena);
        arena.add_face(
            vec![v0, v2, v1],
            t_orig,
            vec![oe0, oe1, oe2],
            vec![is0, is1, is2],
        )
    } else {
        let (oe0, is0) = get_cdt_edge_orig(i0, i1, cd, tm, arena);
        let (oe1, is1) = get_cdt_edge_orig(i1, i2, cd, tm, arena);
        let (oe2, is2) = get_cdt_edge_orig(i2, i0, cd, tm, arena);
        arena.add_face(
            vec![v0, v1, v2],
            t_orig,
            vec![oe0, oe1, oe2],
            vec![is0, is1, is2],
        )
    };
    arena.populate_plane(facep, false);
    facep
}

/* -------------------------------------------------------------------- */
/* Polygon triangulation.                                                */
/* -------------------------------------------------------------------- */

/// `is_quad_flip_first_third`.
fn is_quad_flip_first_third(v1: &[f64; 3], v2: &[f64; 3], v3: &[f64; 3], v4: &[f64; 3]) -> bool {
    let d_12 = dsub(v2, v1);
    let d_13 = dsub(v3, v1);
    let d_14 = dsub(v4, v1);
    let cross_a = dcross(&d_12, &d_13);
    let cross_b = dcross(&d_14, &d_13);
    ddot(&cross_a, &cross_b) > 0.0
}

/// `polyfill_triangulate_poly`.
fn polyfill_triangulate_poly(f: usize, arena: &mut IMeshArena) -> Vec<usize> {
    let flen = arena.faces[f].size();
    if arena.faces[f].plane.is_none() {
        arena.populate_plane(f, false);
    }
    let pn = arena.plane(f).norm;
    let (no, _) = normalize_v3([pn[0] as f32, pn[1] as f32, pn[2] as f32]);
    let face = arena.faces[f].clone();
    if flen == 4 {
        let (v0, v1, v2, v3) = (face.vert[0], face.vert[1], face.vert[2], face.vert[3]);
        let (eo_01, eo_12, eo_23, eo_30) = (
            face.edge_orig[0],
            face.edge_orig[1],
            face.edge_orig[2],
            face.edge_orig[3],
        );
        let c = |v: usize| arena.verts[v].co;
        let (f0, f1);
        if is_quad_flip_first_third(&c(v0), &c(v1), &c(v2), &c(v3)) {
            f0 = arena.add_face_eo(vec![v0, v1, v3], face.orig, vec![eo_01, -1, eo_30]);
            f1 = arena.add_face_eo(vec![v1, v2, v3], face.orig, vec![eo_12, eo_23, -1]);
        } else {
            f0 = arena.add_face_eo(vec![v0, v1, v2], face.orig, vec![eo_01, eo_12, -1]);
            f1 = arena.add_face_eo(vec![v0, v2, v3], face.orig, vec![-1, eo_23, eo_30]);
        }
        return vec![f0, f1];
    }
    let axis_mat = axis_dominant_v3_to_m3_negate(no);
    let projverts: Vec<[f32; 2]> = face
        .vert
        .iter()
        .map(|&v| {
            let d = arena.verts[v].co;
            mul_v2_m3v3(&axis_mat, [d[0] as f32, d[1] as f32, d[2] as f32])
        })
        .collect();
    let tris = polyfill_calc(&projverts, 1);
    let mut ans = Vec::with_capacity(tris.len());
    for tri in &tris {
        let mut eo = [NO_INDEX; 3];
        let mut v = [0usize; 3];
        let mut last = 0;
        for k in 0..3 {
            v[k] = face.vert[tri[k] as usize];
            eo[k] = if (tri[k] as usize + 1) % flen == tri[(k + 1) % 3] as usize {
                face.edge_orig[tri[k] as usize]
            } else {
                NO_INDEX
            };
            // Blender adds the face inside the `k` loop (3 faces for each triangle; the last
            // one is kept). The two other faces only use face ids, so the port adds them too.
            last = arena.add_face_eo(v.to_vec(), face.orig, eo.to_vec());
        }
        ans.push(last);
    }
    ans
}

/// `exact_triangulate_poly`.
fn exact_triangulate_poly(f: usize, arena: &mut IMeshArena) -> Vec<usize> {
    let flen = arena.faces[f].size();
    if arena.faces[f].plane.is_none() {
        arena.populate_plane(f, false);
    }
    let poly_normal = arena.plane(f).norm;
    let axis = dominant_axis_d(&poly_normal);
    let rev1 = axis == 1;
    let rev2 = poly_normal[axis] < 0.0;
    let rev = rev1 ^ rev2;
    let face = arena.faces[f].clone();
    let mut in_verts: Vec<[Mpq; 2]> = vec![[Mpq::zero(), Mpq::zero()]; flen];
    for i in 0..flen {
        let ii = if rev { flen - i - 1 } else { i };
        let co = &arena.verts[face.vert[ii]].co_exact;
        let mut k = 0;
        for j in 0..3 {
            if j != axis {
                in_verts[ii][k] = co[j].clone();
                k += 1;
            }
        }
    }
    let input = CdtInput {
        vert: in_verts,
        edge: Vec::new(),
        face: vec![(0..flen as i32).collect()],
        epsilon: Mpq::zero(),
        need_ids: true,
    };
    let cdt_out = delaunay_2d_calc(&input, CDT_INSIDE);
    let n_tris = cdt_out.face.len();
    let mut ans = Vec::with_capacity(n_tris);
    for t in 0..n_tris {
        let mut i_v_out = [0i32; 3];
        let mut v = [0usize; 3];
        let mut eo = [NO_INDEX; 3];
        for i in 0..3 {
            i_v_out[i] = cdt_out.face[t][i];
            if cdt_out.vert_orig[i_v_out[i] as usize].is_empty() {
                return polyfill_triangulate_poly(f, arena);
            }
            v[i] = face.vert[cdt_out.vert_orig[i_v_out[i] as usize][0] as usize];
        }
        let mut verts_to_edge = BliMap::default();
        populate_cdt_edge_map(&mut verts_to_edge, &cdt_out);
        let foff = cdt_out.face_edge_offset;
        for i in 0..3 {
            let vpair = sorted_int_pair((i_v_out[i], i_v_out[(i + 1) % 3]));
            let e_out = *verts_to_edge.get(&vpair).unwrap_or(&NO_INDEX);
            eo[i] = NO_INDEX;
            for &orig in &cdt_out.edge_orig[e_out as usize] {
                if orig >= foff {
                    let pos = (orig % foff) as usize;
                    eo[i] = face.edge_orig[pos];
                    break;
                }
            }
        }
        let nf = if rev {
            arena.add_face_eo(vec![v[0], v[2], v[1]], face.orig, vec![eo[2], eo[1], eo[0]])
        } else {
            arena.add_face_eo(vec![v[0], v[1], v[2]], face.orig, vec![eo[0], eo[1], eo[2]])
        };
        ans.push(nf);
    }
    ans
}

/// `face_is_degenerate`.
fn face_is_degenerate(arena: &IMeshArena, f: usize) -> bool {
    let face = arena.face(f);
    let (v0, v1, v2) = (face.vert[0], face.vert[1], face.vert[2]);
    if v0 == v1 || v0 == v2 || v1 == v2 {
        return true;
    }
    let (c0, c1, c2) = (
        &arena.verts[v0].co,
        &arena.verts[v1].co,
        &arena.verts[v2].co,
    );
    let da = dsub(c2, c0);
    let db = dsub(c2, c1);
    let dab = dcross(&da, &db);
    let dab_length_squared = ddot(&dab, &dab);
    let err_bound = supremum_dot_cross(&dab, &dab) * INDEX_DOT_CROSS as f64 * DBL_EPSILON;
    if dab_length_squared > err_bound {
        return false;
    }
    let a = fsub3(
        &fr3(&arena.verts[v2].co_exact),
        &fr3(&arena.verts[v0].co_exact),
    );
    let b = fsub3(
        &fr3(&arena.verts[v2].co_exact),
        &fr3(&arena.verts[v1].co_exact),
    );
    let ab = fcross3(&a, &b);
    ab[0].sign() == 0 && ab[1].sign() == 0 && ab[2].sign() == 0
}

/// `any_degenerate_tris_fast`.
fn any_degenerate_tris_fast(arena: &IMeshArena, triangulation: &[usize]) -> bool {
    for &f in triangulation {
        let face = arena.face(f);
        let (v0, v1, v2) = (face.vert[0], face.vert[1], face.vert[2]);
        if v0 == v1 || v0 == v2 || v1 == v2 {
            return true;
        }
        let (c0, c1, c2) = (
            &arena.verts[v0].co,
            &arena.verts[v1].co,
            &arena.verts[v2].co,
        );
        let da = dsub(c2, c0);
        let db = dsub(c2, c1);
        let da_length_squared = ddot(&da, &da);
        let db_length_squared = ddot(&db, &db);
        if da_length_squared == 0.0 || db_length_squared == 0.0 {
            return true;
        }
        let dab = dcross(&da, &db);
        let dab_length_squared = ddot(&dab, &dab);
        let sin_squared_t = dab_length_squared / (da_length_squared * db_length_squared);
        if sin_squared_t < 1e-8 {
            return true;
        }
    }
    false
}

/// `triangulate_poly`.
fn triangulate_poly(f: usize, arena: &mut IMeshArena) -> Vec<usize> {
    let ans = polyfill_triangulate_poly(f, arena);
    if any_degenerate_tris_fast(arena, &ans) {
        return exact_triangulate_poly(f, arena);
    }
    ans
}

/// `triangulate_polymesh(imesh, arena)`.
pub fn triangulate_polymesh(imesh: &IMesh, arena: &mut IMeshArena) -> IMesh {
    for i in 0..imesh.face_size() {
        let f = imesh.face(i);
        if arena.faces[f].plane.is_none() && arena.faces[f].size() >= 4 {
            arena.populate_plane(f, false);
        }
    }
    let mut face_tris = Vec::with_capacity(3 * imesh.face_size());
    for i in 0..imesh.face_size() {
        let f = imesh.face(i);
        if arena.faces[f].size() == 3 {
            face_tris.push(f);
        } else {
            face_tris.extend(triangulate_poly(f, arena));
        }
    }
    IMesh::from_faces(face_tris)
}

/* -------------------------------------------------------------------- */
/* Overlaps and subdivision.                                             */
/* -------------------------------------------------------------------- */

/// `TriOverlaps`: the sorted overlap pairs and the first pair of each triangle.
struct TriOverlaps {
    overlap: Vec<(i32, i32)>,
    first_overlap: Vec<i32>,
}

impl TriOverlaps {
    fn new(
        tm: &IMesh,
        arena: &IMeshArena,
        tri_bb: &[BoundingBox],
        nshapes: i32,
        shape_fn: &dyn Fn(i32) -> i32,
        use_self: bool,
    ) -> TriOverlaps {
        let n = tm.face_size();
        let mut tree = KdopBvh::new(n.max(1), FLT_EPSILON, 8, 6);
        let two_trees_no_self = nshapes == 2 && !use_self;
        let mut tree_b = if two_trees_no_self {
            Some(KdopBvh::new(n.max(1), FLT_EPSILON, 8, 6))
        } else {
            None
        };
        let shapes: Vec<i32> = (0..n)
            .map(|t| shape_fn(arena.face(tm.face(t)).orig))
            .collect();
        for t in 0..n {
            let bb = &tri_bb[t];
            let pts = [bb.min, bb.max];
            let shape = shapes[t];
            if two_trees_no_self {
                if shape == 0 {
                    tree.insert(t as i32, &pts);
                } else if shape == 1 {
                    tree_b.as_mut().unwrap().insert(t as i32, &pts);
                }
            } else if shape != -1 {
                tree.insert(t as i32, &pts);
            }
        }
        tree.balance();
        // `BLI_bvhtree_overlap`: the traverse skips `node1 == node2`, so one tree gives no `(t, t)`.
        let mut overlap: Vec<(i32, i32)> = if let Some(tb) = tree_b.as_mut() {
            tb.balance();
            if tree.leaf_num() == 0 || tb.leaf_num() == 0 {
                Vec::new()
            } else {
                KdopBvh::overlap(&tree, tb, false, |_, _| true).unwrap_or_default()
            }
        } else if tree.leaf_num() == 0 {
            Vec::new()
        } else if nshapes == 1 {
            KdopBvh::overlap(&tree, &tree, true, |_, _| true).unwrap_or_default()
        } else {
            // `only_different_shapes`: Blender compares the face `orig` values.
            KdopBvh::overlap(&tree, &tree, true, |a, b| {
                arena.face(tm.face(a as usize)).orig != arena.face(tm.face(b as usize)).orig
            })
            .unwrap_or_default()
        };
        if two_trees_no_self {
            let m = overlap.len();
            for i in 0..m {
                let (a, b) = overlap[i];
                overlap.push((b, a));
            }
        }
        overlap.sort();
        let mut first_overlap = vec![-1i32; n];
        for (i, &(a, _)) in overlap.iter().enumerate() {
            if first_overlap[a as usize] == -1 {
                first_overlap[a as usize] = i as i32;
            }
        }
        TriOverlaps {
            overlap,
            first_overlap,
        }
    }
}

fn canon_int_pair(a: i32, b: i32) -> (i32, i32) {
    if a > b { (b, a) } else { (a, b) }
}

/// `calc_overlap_itts`.
fn calc_overlap_itts(
    itt_map: &mut BliMap<(i32, i32), IttValue>,
    tm: &IMesh,
    arena: &IMeshArena,
    ov: &TriOverlaps,
) {
    let mut intersect_pairs = Vec::new();
    for &(a, b) in &ov.overlap {
        let key = canon_int_pair(a, b);
        if !itt_map.contains(&key) {
            itt_map.add_new(key, IttValue::none());
            intersect_pairs.push(key);
        }
    }
    for key in intersect_pairs {
        let itt = intersect_tri_tri(tm, arena, key.0 as usize, key.1 as usize);
        itt_map.add_overwrite(key, itt);
    }
}

/// `calc_subdivided_non_cluster_tris`.
fn calc_subdivided_non_cluster_tris(
    r_tri_subdivided: &mut [Vec<usize>],
    tm: &IMesh,
    itt_map: &BliMap<(i32, i32), IttValue>,
    clinfo: &CoplanarClusterInfo,
    ov: &TriOverlaps,
    arena: &mut IMeshArena,
) {
    let overlap = &ov.overlap;
    let overlap_num = overlap.len();
    let mut ranges: Vec<(usize, usize, usize)> = Vec::new();
    let mut overlap_index = 0usize;
    while overlap_index < overlap_num {
        let t = overlap[overlap_index].0;
        let mut i = overlap_index;
        while i + 1 < overlap_num && overlap[i + 1].0 == t {
            i += 1;
        }
        if clinfo.tri_cluster(t as usize) == NO_INDEX {
            let len = i - overlap_index + 1;
            if !(len == 1 && overlap[overlap_index].1 == t) {
                ranges.push((t as usize, overlap_index, len));
            }
        }
        overlap_index = i + 1;
    }
    let mut cd_data: Vec<Option<CdtData>> = Vec::with_capacity(ranges.len());
    for &(t, start, len) in &ranges {
        let mut itts = Vec::new();
        for j in start..start + len {
            let t_other = overlap[j].1;
            let key = canon_int_pair(t as i32, t_other);
            let itt = itt_map.get(&key).cloned().unwrap_or_else(IttValue::none);
            if itt.kind != IttKind::None {
                itts.push(itt);
            }
        }
        // Blender makes `Vector<ITT_value, 100> itts(otr.len)`: `len` default (INONE) values
        // before the appended ones, so `itts.size() > 0` is always true and each range gets a
        // CDT (the INONE values add nothing to the CDT input).
        let mut cd = prepare_cdt_input(tm, arena, t, &itts);
        do_cdt(&mut cd);
        cd_data.push(Some(cd));
    }
    for (k, cdd) in cd_data.iter().enumerate() {
        if let Some(cd) = cdd {
            if !cd.vert.is_empty() {
                let t = ranges[k].0;
                r_tri_subdivided[t] = extract_subdivided_tri(cd, tm, t, arena);
            }
        }
    }
    for t in 0..tm.face_size() {
        if r_tri_subdivided[t].is_empty() && clinfo.tri_cluster(t) == NO_INDEX {
            r_tri_subdivided[t] = vec![tm.face(t)];
        }
    }
}

/// `extract_subdivided_tri`.
fn extract_subdivided_tri(
    cd: &CdtData,
    in_tm: &IMesh,
    t: usize,
    arena: &mut IMeshArena,
) -> Vec<usize> {
    let mut t_in_cdt: i64 = -1;
    for (i, &f) in cd.input_face.iter().enumerate() {
        if f == t {
            t_in_cdt = i as i64;
        }
    }
    if t_in_cdt == -1 {
        return Vec::new();
    }
    let mut faces = Vec::new();
    for f in 0..cd.cdt_out.face.len() {
        if cd.cdt_out.face_orig[f].contains(&(t_in_cdt as u32)) {
            faces.push(cdt_tri_as_imesh_face(
                f,
                t_in_cdt as usize,
                cd,
                in_tm,
                arena,
            ));
        }
    }
    faces
}

/// `calc_cluster_tris`.
fn calc_cluster_tris(
    tri_subdivided: &mut [Vec<usize>],
    tm: &IMesh,
    clinfo: &CoplanarClusterInfo,
    cluster_subdivided: &[CdtData],
    arena: &mut IMeshArena,
) {
    for (c, cl) in clinfo.clusters.iter().enumerate() {
        let cd = &cluster_subdivided[c];
        let n_cluster_tris = cl.tris.len();
        let mut face_vec: Vec<Vec<usize>> = vec![Vec::new(); n_cluster_tris];
        for cdt_out_t in 0..cd.cdt_out.face.len() {
            for &cdt_in_t in &cd.cdt_out.face_orig[cdt_out_t] {
                let f = cdt_tri_as_imesh_face(cdt_out_t, cdt_in_t as usize, cd, tm, arena);
                face_vec[cdt_in_t as usize].push(f);
            }
        }
        for (cdt_in_t, &tm_t) in cd.input_face.iter().enumerate() {
            tri_subdivided[tm_t] = std::mem::take(&mut face_vec[cdt_in_t]);
        }
    }
}

/// `calc_cluster_subdivided`.
fn calc_cluster_subdivided(
    clinfo: &CoplanarClusterInfo,
    c: usize,
    tm: &IMesh,
    arena: &IMeshArena,
    ov: &TriOverlaps,
    itt_map: &BliMap<(i32, i32), IttValue>,
) -> CdtData {
    let cl = &clinfo.clusters[c];
    let mut itts = Vec::new();
    let ovspan = &ov.overlap;
    for &t in &cl.tris {
        let first_i = ov.first_overlap[t];
        if first_i == -1 {
            continue;
        }
        let mut i = first_i as usize;
        while i < ovspan.len() && ovspan[i].0 == t as i32 {
            let t_other = ovspan[i].1;
            if clinfo.tri_cluster(t_other as usize) != c as i32 {
                let key = canon_int_pair(t as i32, t_other);
                if let Some(itt) = itt_map.get(&key) {
                    if itt.kind != IttKind::None && itt.kind != IttKind::Coplanar {
                        itts.push(itt.clone());
                    }
                }
            }
            i += 1;
        }
    }
    let mut cd = prepare_cdt_input_for_cluster(tm, arena, clinfo, c, &itts);
    do_cdt(&mut cd);
    cd
}

/// `find_clusters`.
fn find_clusters(
    tm: &IMesh,
    arena: &IMeshArena,
    tri_bb: &[BoundingBox],
    itt_map: &BliMap<(i32, i32), IttValue>,
) -> CoplanarClusterInfo {
    let mut ans = CoplanarClusterInfo::new(tm.face_size());
    // VectorSet<int>: insertion order.
    let mut maybe_coplanar_tris: Vec<usize> = Vec::new();
    let mut in_set = vec![false; tm.face_size()];
    for (key, value) in itt_map.iter() {
        if value.kind == IttKind::Coplanar {
            for t in [key.0 as usize, key.1 as usize] {
                if !in_set[t] {
                    in_set[t] = true;
                    maybe_coplanar_tris.push(t);
                }
            }
        }
    }
    if maybe_coplanar_tris.is_empty() {
        return ans;
    }
    let mut plane_cls: BliMap<Plane, Vec<CoplanarCluster>> = BliMap::new_large();
    plane_cls.reserve(maybe_coplanar_tris.len() as i64);
    for &t in &maybe_coplanar_tris {
        let mut tplane = (**arena.face(tm.face(t)).plane.as_ref().unwrap()).clone();
        tplane.make_canonical();
        if let Some(curcls) = plane_cls.get_mut(&tplane) {
            let mut int_cls = Vec::new();
            let mut no_int_cls = Vec::new();
            for (k, cl) in curcls.iter().enumerate() {
                if bbs_might_intersect(&tri_bb[t], &cl.bb) {
                    int_cls.push(k);
                } else {
                    no_int_cls.push(k);
                }
            }
            if int_cls.is_empty() {
                curcls.push(CoplanarCluster::new(t, &tri_bb[t]));
            } else if int_cls.len() == 1 {
                curcls[int_cls[0]].add_tri(t, &tri_bb[t]);
            } else {
                let mut mergecl = CoplanarCluster::default();
                mergecl.add_tri(t, &tri_bb[t]);
                for &k in &int_cls {
                    for &tt in &curcls[k].tris.clone() {
                        mergecl.add_tri(tt, &tri_bb[tt]);
                    }
                }
                let mut newvec = vec![mergecl];
                for &k in &no_int_cls {
                    newvec.push(curcls[k].clone());
                }
                *curcls = newvec;
            }
        } else {
            plane_cls.add_new(tplane, vec![CoplanarCluster::new(t, &tri_bb[t])]);
        }
    }
    for (_, cls) in plane_cls.iter() {
        for cl in cls {
            if cl.tris.len() > 1 {
                ans.add_cluster(cl.clone());
            }
        }
    }
    ans
}

/// `has_degenerate_tris` / `remove_degenerate_tris`.
fn remove_degenerate_tris(tm_in: &IMesh, arena: &IMeshArena) -> Option<IMesh> {
    let any = (0..tm_in.face_size()).any(|i| face_is_degenerate(arena, tm_in.face(i)));
    if !any {
        return None;
    }
    let faces: Vec<usize> = (0..tm_in.face_size())
        .map(|i| tm_in.face(i))
        .filter(|&f| !face_is_degenerate(arena, f))
        .collect();
    Some(IMesh::from_faces(faces))
}

/// `trimesh_self_intersect(tm_in, arena)`.
pub fn trimesh_self_intersect(tm_in: &IMesh, arena: &mut IMeshArena) -> IMesh {
    trimesh_nary_intersect(tm_in, 1, &|_| 0, true, arena)
}

/// `trimesh_nary_intersect(tm_in, nshapes, shape_fn, use_self, arena)`.
pub fn trimesh_nary_intersect(
    tm_in: &IMesh,
    nshapes: i32,
    shape_fn: &dyn Fn(i32) -> i32,
    use_self: bool,
    arena: &mut IMeshArena,
) -> IMesh {
    let cleaned = remove_degenerate_tris(tm_in, arena);
    let tm_clean: &IMesh = cleaned.as_ref().unwrap_or(tm_in);
    let tri_bb = calc_face_bounding_boxes(tm_clean, arena);
    let tri_ov = TriOverlaps::new(tm_clean, arena, &tri_bb, nshapes, shape_fn, use_self);
    let n = tm_clean.face_size();
    for t in 0..n {
        if tri_ov.first_overlap[t] != -1 {
            arena.populate_plane(tm_clean.face(t), true);
        }
    }
    let mut tri_subdivided: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut itt_map: BliMap<(i32, i32), IttValue> = BliMap::new_large();
    itt_map.reserve(tri_ov.overlap.len() as i64);
    calc_overlap_itts(&mut itt_map, tm_clean, arena, &tri_ov);
    let clinfo = find_clusters(tm_clean, arena, &tri_bb, &itt_map);
    calc_subdivided_non_cluster_tris(
        &mut tri_subdivided,
        tm_clean,
        &itt_map,
        &clinfo,
        &tri_ov,
        arena,
    );
    let cluster_subdivided: Vec<CdtData> = (0..clinfo.clusters.len())
        .map(|c| calc_cluster_subdivided(&clinfo, c, tm_clean, arena, &tri_ov, &itt_map))
        .collect();
    calc_cluster_tris(
        &mut tri_subdivided,
        tm_clean,
        &clinfo,
        &cluster_subdivided,
        arena,
    );
    IMesh::from_faces(tri_subdivided.into_iter().flatten().collect())
}
