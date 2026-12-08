//! Cage rays from the low surface to the high surfaces.
//!
//! Port of `calc_point_from_barycentric_extrusion`, `cast_ray_highpoly` and
//! `RE_bake_pixels_populate_from_objects` (Blender `source/blender/render/intern/bake.cc`, commit fbe6228,
//! GPL-2.0-or-later). Ray casts use the hcsmith core BVH in world space (Z-up metres).

use crate::raster::BakePixel;
use crate::tess::BakeMesh;
use glam::{DMat4, DVec3, Mat3, Mat4, Vec3};
use hcsmith_core::bvh::Bvh;
use rayon::prelude::*;

/// A surface point on a high object (or on the low object when there are no high objects).
#[derive(Clone, Copy, Debug)]
pub struct SurfHit {
    /// Index into the high list (usize::MAX = the low object itself).
    pub obj: usize,
    pub tri: u32,
    /// Weights of corners 0, 1, 2.
    pub w: [f32; 3],
    /// World position (Z-up metres).
    pub p: DVec3,
}

pub struct HighSet<'a> {
    pub meshes: Vec<&'a BakeMesh>,
    pub bvhs: Vec<Bvh>,
}

impl<'a> HighSet<'a> {
    pub fn new(meshes: Vec<&'a BakeMesh>) -> HighSet<'a> {
        let bvhs = meshes.iter().map(|m| Bvh::new(m.world_tris())).collect();
        HighSet { meshes, bvhs }
    }
}

/// Cage ray of one low texel: origin and direction in world space.
pub fn cage_ray(low: &BakeMesh, px: &BakePixel, extrusion: f32) -> (DVec3, DVec3) {
    let (co, dir) = cage_ray_f32(low, px, extrusion, &mat4_f32(low.obmat), &Mat3::from_mat4(mat4_f32(low.obmat.inverse())));
    (co.as_dvec3(), dir.as_dvec3())
}

/// Cast the cage rays of all covered texels. Texels with a miss get `prim = -1` in `px`.
/// `max_ray_distance_m = 0` means no limit (Blender rule).
///
/// The nearest triangle comes from the f64 core BVH without a distance limit. Then the hit is accepted
/// as `cast_ray_highpoly` does it, in f32: the watertight distance on that triangle
/// (`isect_ray_tri_watertight_v3`), `hit.co = co + dir * t`, and `len_squared(hit_world - co) < max²`.
/// This makes the hit or miss decision match Blender also when the high surface is near the limit
/// (for example max ray distance = cage extrusion).
pub fn cast_all(low: &BakeMesh, px: &mut [BakePixel], high: &HighSet, extrusion_m: f32, max_ray_distance_m: f32) -> Vec<Option<SurfHit>> {
    let mut limit_sq = max_ray_distance_m * max_ray_distance_m;
    if limit_sq == 0.0 {
        limit_sq = f32::MAX;
    }
    let mat = mat4_f32(low.obmat);
    let imat3 = Mat3::from_mat4(mat4_f32(low.obmat.inverse()));
    let high_m: Vec<(Mat4, Mat4)> = high.meshes.iter().map(|m| (mat4_f32(m.obmat), mat4_f32(m.obmat.inverse()))).collect();
    let hits: Vec<Option<SurfHit>> = px
        .par_iter()
        .map(|p| {
            if p.prim < 0 {
                return None;
            }
            let (co, dir) = cage_ray_f32(low, p, extrusion_m, &mat, &imat3);
            let (co_d, dir_d) = (co.as_dvec3(), dir.as_dvec3());
            let mut best: Option<SurfHit> = None;
            let mut best_sq = limit_sq;
            for (i, b) in high.bvhs.iter().enumerate() {
                let m = high.meshes[i];
                let (obmat, imat) = &high_m[i];
                let co_high = mul_m4_v3(imat, co);
                let dir_high = normalize_v3(mul_mat3_m4_v3(imat, dir));
                // f32 squared world distance of the hit on triangle `h.tri` (None: no f32 hit).
                let dist_sq_of = |h: &hcsmith_core::bvh::Hit| -> Option<f32> {
                    let tri = m.tris[h.tri];
                    let t = isect_ray_tri_watertight(co_high, dir_high, [m.pos[tri[0] as usize], m.pos[tri[1] as usize], m.pos[tri[2] as usize]])
                        .unwrap_or(h.t as f32);
                    if t < 0.0 {
                        return None;
                    }
                    let d = mul_m4_v3(obmat, co_high + dir_high * t) - co;
                    Some(d.x * d.x + d.y * d.y + d.z * d.z)
                };
                // The f64 nearest hit, then (at the f32 limit or a shared edge) the next triangle on the ray.
                let mut first = b.raycast(co_d, dir_d, T_MIN, 1e30);
                // Coincident faces (duplicate shells in scan / Tripo meshes) give two triangles at the
                // same f64 t. Blender keeps the smaller f32 watertight t (strict `<`), and the vertex order
                // of the copies changes the last bits of t. On an exact f32 tie the f64 BVH order stays
                // (the Blender kdop BVH visit order is not ported).
                if let Some(h) = &first {
                    let e = 1e-9 * h.t.abs().max(1.0);
                    if let Some(h2) = b.raycast_skip(co_d, dir_d, h.t - e, h.t + e, Some(h.tri)) {
                        let tf = |x: &hcsmith_core::bvh::Hit| {
                            let tri = m.tris[x.tri];
                            isect_ray_tri_watertight(co_high, dir_high, [m.pos[tri[0] as usize], m.pos[tri[1] as usize], m.pos[tri[2] as usize]]).unwrap_or(f32::MAX)
                        };
                        if tf(&h2) < tf(h) {
                            first = Some(h2);
                        }
                    }
                }
                let mut cands = [first, None];
                if let Some(h) = &first
                    && dist_sq_of(h).is_none_or(|d| d >= best_sq)
                {
                    cands[1] = b.raycast_skip(co_d, dir_d, T_MIN, 1e30, Some(h.tri));
                }
                for h in cands.into_iter().flatten() {
                    if let Some(dist_sq) = dist_sq_of(&h)
                        && dist_sq < best_sq
                    {
                        best_sq = dist_sq;
                        let w = [h.bary[0] as f32, h.bary[1] as f32, h.bary[2] as f32];
                        best = Some(SurfHit { obj: i, tri: h.tri as u32, w, p: h.point });
                    }
                }
            }
            best
        })
        .collect();
    for (p, h) in px.iter_mut().zip(&hits) {
        if h.is_none() {
            p.prim = -1;
        }
    }
    hits
}

/// Lower t limit of the f64 search: a little below 0, because Blender (watertight, f32) accepts t >= 0.
const T_MIN: f64 = -1e-7;

fn mat4_f32(m: DMat4) -> Mat4 {
    Mat4::from_cols_array(&m.to_cols_array().map(|x| x as f32))
}

/// Blender `mul_m4_v3` (f32, same sum order).
fn mul_m4_v3(m: &Mat4, v: Vec3) -> Vec3 {
    let c = m.to_cols_array_2d();
    Vec3::new(
        v.x * c[0][0] + v.y * c[1][0] + c[2][0] * v.z + c[3][0],
        v.x * c[0][1] + v.y * c[1][1] + c[2][1] * v.z + c[3][1],
        v.x * c[0][2] + v.y * c[1][2] + c[2][2] * v.z + c[3][2],
    )
}

/// Blender `mul_v3_mat3_m4v3` (rotation part only, f32).
fn mul_mat3_m4_v3(m: &Mat4, v: Vec3) -> Vec3 {
    let c = m.to_cols_array_2d();
    Vec3::new(
        c[0][0] * v.x + c[1][0] * v.y + c[2][0] * v.z,
        c[0][1] * v.x + c[1][1] * v.y + c[2][1] * v.z,
        c[0][2] * v.x + c[1][2] * v.y + c[2][2] * v.z,
    )
}

/// Blender `mul_transposed_mat3_m4_v3` (f32).
fn mul_transposed_mat3_v3(m: &Mat3, v: Vec3) -> Vec3 {
    let c = m.to_cols_array_2d();
    Vec3::new(
        c[0][0] * v.x + c[0][1] * v.y + c[0][2] * v.z,
        c[1][0] * v.x + c[1][1] * v.y + c[1][2] * v.z,
        c[2][0] * v.x + c[2][1] * v.y + c[2][2] * v.z,
    )
}

/// Blender `normalize_v3` (multiply by `1 / sqrt(dot)`; zero when `dot <= 1e-35`).
fn normalize_v3(v: Vec3) -> Vec3 {
    let d = v.x * v.x + v.y * v.y + v.z * v.z;
    if d > 1.0e-35 { v * (1.0 / d.sqrt()) } else { Vec3::ZERO }
}

/// Blender `isect_ray_tri_watertight_v3` with `isect_ray_tri_watertight_v3_precalc` (f32). Returns the distance.
fn isect_ray_tri_watertight(org: Vec3, dir: Vec3, v: [Vec3; 3]) -> Option<f32> {
    let da = dir.abs();
    // axis_dominant_v3_single
    let kz = if da.x > da.y {
        if da.x > da.z { 0 } else { 2 }
    } else if da.y > da.z {
        1
    } else {
        2
    };
    let mut kx = if kz != 2 { kz + 1 } else { 0 };
    let mut ky = if kx != 2 { kx + 1 } else { 0 };
    if dir[kz] < 0.0 {
        std::mem::swap(&mut kx, &mut ky);
    }
    let inv_dir_z = 1.0 / dir[kz];
    let (sx, sy, sz) = (dir[kx] * inv_dir_z, dir[ky] * inv_dir_z, inv_dir_z);
    let a = v[0] - org;
    let b = v[1] - org;
    let c = v[2] - org;
    let ax = a[kx] - sx * a[kz];
    let ay = a[ky] - sy * a[kz];
    let bx = b[kx] - sx * b[kz];
    let by = b[ky] - sy * b[kz];
    let cx = c[kx] - sx * c[kz];
    let cy = c[ky] - sy * c[kz];
    let u = cx * by - cy * bx;
    let vv = ax * cy - ay * cx;
    let w = bx * ay - by * ax;
    if (u < 0.0 || vv < 0.0 || w < 0.0) && (u > 0.0 || vv > 0.0 || w > 0.0) {
        return None;
    }
    let det = u + vv + w;
    if det == 0.0 || !det.is_finite() {
        return None;
    }
    let t = (u * a[kz] + vv * b[kz] + w * c[kz]) * sz;
    let sign_t = f32::from_bits(t.to_bits() ^ (det.to_bits() & 0x8000_0000));
    if sign_t < 0.0 {
        return None;
    }
    Some(t * (1.0 / det))
}

/// Port of `calc_point_from_barycentric_extrusion` in f32 with the same operation order
/// (`interp_barycentric_tri_v3`, three `normalize_v3` steps, `mul_m4_v3`, `mul_transposed_mat3_m4_v3`).
fn cage_ray_f32(low: &BakeMesh, px: &BakePixel, extrusion: f32, mat: &Mat4, imat3: &Mat3) -> (Vec3, Vec3) {
    let t = px.prim as usize;
    let tri = low.tris[t];
    let (u, v) = (px.u, px.v);
    let interp = |d: [Vec3; 3]| -> Vec3 {
        let mut r = d[0] * u;
        r += d[1] * v;
        r += d[2] * (1.0 - u - v);
        r
    };
    let p = |k: usize| low.pos[tri[k] as usize];
    let mut coord = interp([p(0), p(1), p(2)]);
    let mut dir = if low.smooth[t] {
        let n = |k: usize| low.vert_n[tri[k] as usize];
        normalize_v3(interp([n(0), n(1), n(2)]))
    } else {
        low.face_n[t]
    };
    coord += dir * extrusion;
    dir = -normalize_v3(dir);
    (mul_m4_v3(mat, coord), normalize_v3(mul_transposed_mat3_v3(imat3, dir)))
}

/// Texels of the low object itself (no high objects): the surface point is the texel point.
pub fn self_hits(low: &BakeMesh, px: &[BakePixel]) -> Vec<Option<SurfHit>> {
    px.par_iter()
        .map(|p| {
            if p.prim < 0 {
                return None;
            }
            let t = p.prim as usize;
            let tri = low.tris[t];
            let w = [p.u, p.v, 1.0 - p.u - p.v];
            let mut q = DVec3::ZERO;
            for k in 0..3 {
                q += low.pos[tri[k] as usize].as_dvec3() * w[k] as f64;
            }
            Some(SurfHit { obj: usize::MAX, tri: t as u32, w, p: low.obmat.transform_point3(q) })
        })
        .collect()
}
