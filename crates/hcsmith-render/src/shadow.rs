//! Shadows of the PBR raster: exact ray casts against a BVH of all scene triangles (`hcsmith_core::bvh`), one
//! ray for each light, TAA sample and pixel, to a random point of the light shape (soft shadows from the light
//! size and the sun angle; the TAA samples average them). Alpha MASK and BLEND surfaces let light through
//! where they are transparent (EEVEE "transparent shadows").

use crate::geom::{Geometry, Tri};
use glam::{DVec3, Vec3};
use hcsmith_core::bvh::Bvh;

pub struct ShadowBvh {
    bvh: Bvh,
    /// The ray start offset (metres): a small part of the scene size.
    pub eps: f32,
    any_alpha: bool,
}

/// Cycles `shadow_terminator_geometry_offset` (object default 0.1).
pub const TERMINATOR_CUTOFF: f32 = 0.1;

/// Cycles `shadow_ray_offset` with `shadow_ray_smooth_surface_offset` (the Hanika 2021 parabolic surface
/// through the vertex normals): the ray start of a smooth triangle moves to the smooth surface near the shadow
/// terminator, so a coarse mesh with smooth normals has no flat-triangle self shadows. `b`: barycentrics of
/// the point; `side`: +1 or -1, the vertex normals to the side of the shading normal `n`; `ng`: the geometric
/// normal on the side of the eye; `l`: the unit direction to the light.
pub fn terminator_offset(t: &Tri, b: Vec3, side: f32, n: Vec3, ng: Vec3, l: Vec3) -> Vec3 {
    let (nl, ngl) = (n.dot(l), ng.dot(l));
    let amount = if nl < TERMINATOR_CUTOFF {
        (2.0 - (ngl + nl) / TERMINATOR_CUTOFF).clamp(0.0, 1.0)
    } else {
        (1.0 - ngl / TERMINATOR_CUTOFF).clamp(0.0, 1.0)
    };
    if amount <= 0.0 {
        return Vec3::ZERO;
    }
    let p = t.p[0] * b.x + t.p[1] * b.y + t.p[2] * b.z;
    let mut off = Vec3::ZERO;
    for (i, w) in [b.x, b.y, b.z].into_iter().enumerate() {
        let vn = t.n[i] * side;
        let d = (p - t.p[i]).dot(vn).min(0.0);
        off -= vn * (d * w);
    }
    off * amount
}

impl ShadowBvh {
    pub fn new(geo: &Geometry) -> ShadowBvh {
        let tris: Vec<[DVec3; 3]> = geo.tris.iter().map(|t| t.p.map(|p| p.as_dvec3())).collect();
        let (mut lo, mut hi) = (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY));
        for t in &geo.tris {
            for p in t.p {
                lo = lo.min(p);
                hi = hi.max(p);
            }
        }
        let size = if lo.x.is_finite() { (hi - lo).length() } else { 1.0 };
        let any_alpha = geo.materials.iter().any(|m| m.alpha_mode == "MASK" || m.alpha_mode == "BLEND");
        ShadowBvh { bvh: Bvh::new(tris), eps: (size * 2e-5).max(1e-5), any_alpha }
    }

    /// The light visibility (0 or 1) from `p` (on triangle `self_tri`, geometric normal `ng` on the lit side)
    /// along the unit direction `d` up to the distance `dist`. `u` is the random value for BLEND surfaces.
    pub fn visible(&self, geo: &Geometry, p: Vec3, ng: Vec3, self_tri: usize, d: Vec3, dist: f32, u: f32) -> bool {
        let o = (p + ng * self.eps).as_dvec3();
        let dd = d.as_dvec3();
        let t_max = (dist - self.eps).max(0.0) as f64;
        if !self.any_alpha {
            return !self.bvh.occluded(o, dd, 0.0, t_max, Some(self_tri));
        }
        let (mut t0, mut skip) = (0.0f64, Some(self_tri));
        for _ in 0..32 {
            let Some(h) = self.bvh.raycast_skip(o, dd, t0, t_max, skip) else { return true };
            let b = Vec3::new(h.bary[0] as f32, h.bary[1] as f32, h.bary[2] as f32);
            if !geo.transparent_at(h.tri, b, u) {
                return false;
            }
            t0 = h.t;
            skip = Some(h.tri);
        }
        false
    }
}
