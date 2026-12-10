//! Pass values at the surface points.
//!
//! - normal: Cycles bake fast path (`intern/cycles/kernel/integrator/init_from_bake.h`, Apache-2.0):
//!   the smooth shading normal of the hit triangle in world space. Then the conversion to tangent,
//!   object or world space: port of `RE_bake_normal_world_to_tangent`, `_to_object`, `_to_world` and
//!   `normal_compress` (Blender `source/blender/render/intern/bake.cc`, commit fbe6228, GPL-2.0-or-later).
//! - ao: cosine-weighted hemisphere rays around the shading normal, `ao_distance_m` long; the value is
//!   the unoccluded share (Cycles `integrate_surface_ao` + AO pass, Apache-2.0).
//! - base_color, emission, roughness, metallic, texture: glTF material values at the hit point.

use crate::cage::{HighSet, SurfHit};
use crate::material::{Materials, srgb4};
use crate::raster::BakePixel;
use crate::tess::BakeMesh;
use glam::{DVec3, Mat3, Vec2, Vec3, Vec4};
use hcsmith_core::bvh::Bvh;
use rayon::prelude::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pass {
    Normal,
    Ao,
    BaseColor,
    Emission,
    Roughness,
    Metallic,
    Texture,
    Position,
    /// Cycles DIFFUSE light pass (`combined.rs`, lane M6-D).
    Diffuse,
    /// Cycles COMBINED light pass (`combined.rs`, lane M6-D).
    Combined,
}

pub const PASSES: &[&str] = &["normal", "ao", "base_color", "emission", "roughness", "metallic", "texture", "position", "diffuse", "combined"];

impl Pass {
    pub fn parse(s: &str) -> Option<Pass> {
        Some(match s {
            "normal" => Pass::Normal,
            "ao" => Pass::Ao,
            "base_color" => Pass::BaseColor,
            "emission" => Pass::Emission,
            "roughness" => Pass::Roughness,
            "metallic" => Pass::Metallic,
            "texture" => Pass::Texture,
            "position" => Pass::Position,
            "diffuse" => Pass::Diffuse,
            "combined" => Pass::Combined,
            _ => return None,
        })
    }
    /// Colour passes get sRGB encoding on a byte target by default.
    pub fn default_srgb(&self) -> bool {
        matches!(self, Pass::BaseColor | Pass::Emission | Pass::Diffuse | Pass::Combined)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Space {
    Tangent,
    Object,
    World,
}

/// Swizzle axis: index 0..2 and sign.
#[derive(Clone, Copy, Debug)]
pub struct Axis {
    pub index: usize,
    pub sign: f32,
}

pub const SWIZZLE: &[&str] = &["+X", "+Y", "+Z", "-X", "-Y", "-Z"];

pub fn parse_axis(s: &str) -> Option<Axis> {
    let i = SWIZZLE.iter().position(|x| *x == s)?;
    Some(Axis { index: i % 3, sign: if i < 3 { 1.0 } else { -1.0 } })
}

/// The surface mesh of a hit.
pub fn hit_mesh<'a>(low: &'a BakeMesh, high: &'a HighSet, h: &SurfHit) -> &'a BakeMesh {
    if h.obj == usize::MAX { low } else { high.meshes[h.obj] }
}

/// World shading normal at a hit (Cycles: normalize(transform_direction_transposed(itfm, N))).
pub fn world_normal(m: &BakeMesh, h: &SurfHit) -> Vec3 {
    let n = m.shading_normal(h.tri as usize, h.w);
    (m.normal_matrix() * n.as_dvec3()).normalize_or_zero().as_vec3()
}

/// Shading normals at a hit, world space: (normal pass value, AO normal).
///
/// Cycles rules (Apache-2.0): with no normal map on the material, the normal pass takes the fast path
/// (`init_from_bake.h`: smooth normal, no flip). With a normal map (a link into the BSDF Normal input
/// sets SD_HAS_BUMP, `shader_nodes.cpp:2172`), the pass is the closure normal: the tangent-space
/// normal map (`svm_node_normal_map`, `svm/tex_coord.h:220`) in the MikkTSpace frame of the high mesh,
/// flipped on backfacing triangles (geometric normal against the smooth normal). AO uses the diffuse
/// closure normal (the mapped normal) when the material has a diffuse part (metallic < 1), else the
/// smooth normal; both get the backfacing flip (`surface_shader_ao`).
pub fn shade_normals(m: &BakeMesh, h: &SurfHit, mats: Option<&Materials>, use_map: bool) -> (Vec3, Vec3) {
    shade_normals_inner(m, h, mats, use_map, true)
}

fn shade_normals_inner(m: &BakeMesh, h: &SurfHit, mats: Option<&Materials>, use_map: bool, correct: bool) -> (Vec3, Vec3) {
    let t = h.tri as usize;
    let nm = m.normal_matrix();
    let to_world = |v: Vec3| (nm * v.as_dvec3()).normalize_or_zero().as_vec3();
    let n_smooth = m.shading_normal(t, h.w);
    let ng = m.face_n[t];
    let backfacing = ng.dot(n_smooth) < 0.0;
    let sd_n = if backfacing { -n_smooth } else { n_smooth };
    let prim = &m.prims[m.tri_prim[t] as usize];
    let mat = prim.material.and_then(|i| mats.and_then(|ms| ms.mats.get(i)));
    let nref = if use_map { mat.and_then(|mt| mt.slots.get("normalTexture")) } else { None };
    let Some(r) = nref.filter(|r| m.has_uv(r.uv_set) && m.tangent_uv == Some(r.uv_set)) else {
        // Fast path (pass) / no bump (AO).
        return (to_world(n_smooth), to_world(sd_n));
    };
    let ms = mats.unwrap();
    let c = t * 3;
    let uv = m.uvs[r.uv_set][c] * h.w[0] + m.uvs[r.uv_set][c + 1] * h.w[1] + m.uvs[r.uv_set][c + 2] * h.w[2];
    let s = ms.sample(r, uv);
    let mut col = Vec3::new(2.0 * (s.x - 0.5), 2.0 * (s.y - 0.5), 2.0 * (s.z - 0.5));
    let strength = mat.map(|mt| mt.normal_scale).unwrap_or(1.0);
    // `triangle_smooth_normal_unnormalized_object_space` (geom/triangle.h:211) returns
    // safe_normalize(interpolated corner normals) despite its name; zero falls back to Ng.
    let normal = if m.smooth[t] { n_smooth } else { ng };
    col.x *= strength;
    col.y *= strength;
    col.z = 1.0 + (col.z - 1.0) * strength.clamp(0.0, 1.0);
    let ts = [m.tangents[c], m.tangents[c + 1], m.tangents[c + 2]];
    let tangent = ts[0].truncate() * h.w[0] + ts[1].truncate() * h.w[1] + ts[2].truncate() * h.w[2];
    let sign = ts[0].w * h.w[0] + ts[1].w * h.w[1] + ts[2].w * h.w[2];
    let b = normal.cross(tangent) * sign;
    let mut n = (tangent * col.x + b * col.y + normal * col.z).normalize_or_zero();
    if n == Vec3::ZERO || !n.is_finite() {
        n = sd_n;
    } else if backfacing {
        n = -n;
    }
    let mapped = to_world(n);
    let metallic = material_value(Pass::Metallic, m, h, ms, "").x.clamp(0.0, 1.0);
    let ao_n = if metallic < 1.0 - 1e-5 { mapped } else { to_world(sd_n) };
    // Normal pass = weighted mean of the closure normals (`surface_shader_average_normal`). Specular
    // closures use the corrected normal (`ensure_valid_specular_reflection`, bump map correction on).
    let ng_w = to_world(if backfacing { -ng } else { ng });
    let wi = to_world(n_smooth);
    let valid = if (ng_w - mapped).length_squared() == 0.0 { mapped } else { valid_specular_reflection(ng_w, wi, mapped) };
    if valid == mapped || !correct {
        return (mapped, ao_n);
    }
    let base = material_value(Pass::BaseColor, m, h, ms, "");
    let rough = material_value(Pass::Roughness, m, h, ms, "").x;
    // Closure weights (`svm/closure.h`, Principled, multiscatter GGX): metal and dielectric specular
    // use the corrected normal, diffuse the mapped normal; energy terms from the Cycles GGX tables.
    let (w_metal, w_dielectric, w_diff) = crate::ggx::principled_weights([base.x, base.y, base.z], metallic, rough, wi.dot(valid));
    let w_spec = w_metal + w_dielectric;
    let pass_n = (valid * w_spec + mapped * w_diff).normalize_or_zero();
    (if pass_n == Vec3::ZERO { mapped } else { pass_n }, ao_n)
}

/// Debug: (mapped normal before the specular correction, geometric normal after the flip), world.
pub fn shade_debug(m: &BakeMesh, h: &SurfHit, mats: Option<&Materials>) -> (Vec3, Vec3) {
    let t = h.tri as usize;
    let nm = m.normal_matrix();
    let n_smooth = m.shading_normal(t, h.w);
    let ng = m.face_n[t];
    let bf = ng.dot(n_smooth) < 0.0;
    let ngw = (nm * (if bf { -ng } else { ng }).as_dvec3()).normalize_or_zero().as_vec3();
    // shade_normals without the correction: call with a mesh copy is heavy; repeat the map code.
    let (mapped, _) = shade_normals_inner(m, h, mats, true, false);
    (mapped, ngw)
}

/// Cycles `ensure_valid_specular_reflection` (`closure/bsdf_util.h:322`, Apache-2.0).
pub fn valid_specular_reflection(ng: Vec3, i: Vec3, n: Vec3) -> Vec3 {
    let r = n * (2.0 * n.dot(i)) - i;
    let iz = i.dot(ng);
    let threshold = (0.9 * iz).min(0.01);
    if ng.dot(r) >= threshold {
        return n;
    }
    let x0 = n - ng * n.dot(ng);
    let x = x0.try_normalize().unwrap_or(n);
    let ix = i.dot(x);
    let a = ix * ix + iz * iz;
    let b = 2.0 * (a + iz * threshold);
    let c = (threshold + iz) * (threshold + iz);
    let disc = (b * b - 4.0 * a * c).max(0.0).sqrt();
    let nz2 = if ix < 0.0 { 0.25 * (b + disc) / a } else { 0.25 * (b - disc) / a };
    let nx = (1.0 - nz2).max(0.0).sqrt();
    let nz = nz2.max(0.0).sqrt();
    x * nx + ng * nz
}

/// `normal_compress`.
pub fn compress(n: Vec3, sw: &[Axis; 3]) -> [f32; 3] {
    let a = n.to_array();
    let mut o = [0f32; 3];
    for i in 0..3 {
        o[i] = sw[i].sign * a[sw[i].index] / 2.0 + 0.5 + 1e-5;
    }
    o
}

/// World normal to the tangent space of the low texel (`RE_bake_normal_world_to_tangent`).
pub fn world_to_tangent(low: &BakeMesh, px: &BakePixel, nor_world: Vec3) -> Vec3 {
    let t = px.prim as usize;
    let smooth = low.smooth[t];
    let (u, v) = (px.u, px.v);
    let w = 1.0 - u - v;
    let c = t * 3;
    let ts = [low.tangents[c], low.tangents[c + 1], low.tangents[c + 2]];
    let normal = if smooth { low.corner_n[c] * u + low.corner_n[c + 1] * v + low.corner_n[c + 2] * w } else { low.face_n[t] };
    let tangent = ts[0].truncate() * u + ts[1].truncate() * v + ts[2].truncate() * w;
    let sign = if ts[0].w * u + ts[1].w * v + ts[2].w * w < 0.0 { -1.0 } else { 1.0 };
    let binormal = normal.cross(tangent) * sign;
    let tsm = Mat3::from_cols(tangent, binormal, normal);
    // mul_transposed_mat3_m4_v3(mat, nor): world to object by the transpose of obmat.
    let m3 = glam::DMat3::from_mat4(low.obmat).as_mat3();
    let nor = m3.transpose() * nor_world;
    let det = tsm.determinant();
    let itsm = if det != 0.0 { tsm.inverse() } else { Mat3::IDENTITY };
    (itsm * nor).normalize_or_zero()
}

/// World normal to object space (`RE_bake_normal_world_to_object`).
pub fn world_to_object(low: &BakeMesh, nor_world: Vec3) -> Vec3 {
    let im = glam::DMat3::from_mat4(low.obmat.inverse()).as_mat3();
    (im * nor_world).normalize_or_zero()
}

/// Deterministic low-discrepancy 2D point `s` of `n` for texel `seed` (Hammersley + Cranley-Patterson).
fn sample2(s: u32, n: u32, seed: u32) -> Vec2 {
    let h = hash(seed);
    let r1 = (h & 0xffff) as f32 / 65536.0;
    let r2 = (h >> 16) as f32 / 65536.0;
    let a = (s as f32 + 0.5) / n as f32 + r1;
    let b = (s.reverse_bits() as f64 / 4294967296.0) as f32 + r2;
    Vec2::new(a.fract(), b.fract())
}

fn hash(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846ca68b);
    x ^= x >> 16;
    x
}

/// AO occluder BVHs (world space) and the scene node of each one.
pub struct Occluders<'a> {
    pub bvhs: &'a [Bvh],
    pub nodes: &'a [usize],
}

/// Cycles `shadow_ray_smooth_surface_offset` (`light/sample.h:169`, Apache-2.0): offset of the ray
/// start from the flat triangle toward the smooth (Phong-like) surface, world space.
pub(crate) fn smooth_surface_offset(m: &BakeMesh, h: &SurfHit, ng: DVec3) -> DVec3 {
    let t = h.tri as usize;
    let tri = m.tris[t];
    let v = [m.pos[tri[0] as usize], m.pos[tri[1] as usize], m.pos[tri[2] as usize]];
    let c = t * 3;
    let nn = [m.corner_n[c], m.corner_n[c + 1], m.corner_n[c + 2]];
    let (u, vv, w) = (h.w[0], h.w[1], h.w[2]);
    let p = v[0] * u + v[1] * vv + v[2] * w;
    let n_obj = nn[0] * u + nn[1] * vv + nn[2] * w;
    let n = glam::DMat3::from_mat4(m.obmat) * n_obj.as_dvec3();
    let a = (nn[2] - nn[0]).dot(v[0] - v[2]);
    let b = (nn[2] - nn[1]).dot(v[1] - v[2]);
    let cc = (nn[1] - nn[0]).dot(v[1] - v[0]);
    let mut hh = a * u * (u - 1.0) + (a + b + cc) * u * vv + b * vv * (vv - 1.0);
    if n.dot(ng) > 0.0 {
        let h0 = (v[1] - v[0]).dot(nn[0]).max((v[2] - v[0]).dot(nn[0])).max(0.0);
        let h1 = (v[0] - v[1]).dot(nn[1]).max((v[2] - v[1]).dot(nn[1])).max(0.0);
        let h2 = (v[0] - v[2]).dot(nn[2]).max((v[1] - v[2]).dot(nn[2])).max(0.0);
        let h0 = ((v[0] - p).dot(nn[0]) + h0).max(0.0);
        let h1 = ((v[1] - p).dot(nn[1]) + h1).max(0.0);
        let h2 = ((v[2] - p).dot(nn[2]) + h2).max(0.0);
        hh = h0.min(h1).min(h2).max(hh * 0.5);
    } else {
        let h0 = (v[0] - v[1]).dot(nn[0]).max((v[0] - v[2]).dot(nn[0])).max(0.0);
        let h1 = (v[1] - v[0]).dot(nn[1]).max((v[1] - v[2]).dot(nn[1])).max(0.0);
        let h2 = (v[2] - v[0]).dot(nn[2]).max((v[2] - v[1]).dot(nn[2])).max(0.0);
        let h0 = ((p - v[0]).dot(nn[0]) + h0).max(0.0);
        let h1 = ((p - v[1]).dot(nn[1]) + h1).max(0.0);
        let h2 = ((p - v[2]).dot(nn[2]) + h2).max(0.0);
        hh = (-(h0.min(h1).min(h2))).min(hh * 0.5);
    }
    n * hh as f64
}

/// Shadow terminator geometry offset of Cycles objects (Blender default 0.1).
const SHADOW_TERMINATOR_GEOMETRY_OFFSET: f64 = 0.1;

/// Unoccluded share of `samples` cosine-weighted rays around the AO normal.
///
/// Cycles `integrate_surface_ao` (`integrator/shade_surface.h:668`): ray start from
/// `shadow_ray_offset` (`light/sample.h:225`), the shaded triangle is skipped when the ray leaves
/// on the geometric-normal side, max distance = world AO distance.
pub fn ao_value(m: &BakeMesh, h: &SurfHit, ao_n: Vec3, occ: &Occluders, samples: u32, dist_m: f64, seed: u32) -> f32 {
    let n = ao_n.as_dvec3();
    if n == DVec3::ZERO {
        return 1.0;
    }
    let t = h.tri as usize;
    let nm = m.normal_matrix();
    let ng0 = (nm * m.face_n[t].as_dvec3()).normalize_or_zero();
    let ns0 = (nm * m.shading_normal(t, h.w).as_dvec3()).normalize_or_zero();
    // sd->Ng and sd->N are flipped on backfacing triangles.
    let backfacing = m.face_n[t].dot(m.shading_normal(t, h.w)) < 0.0;
    let (sd_ng, sd_n) = if backfacing { (-ng0, -ns0) } else { (ng0, ns0) };
    let self_idx = occ.nodes.iter().position(|&nd| nd == m.node);
    let (tb, bb) = n.any_orthonormal_pair();
    // Cycles: ray.tmin = 0, and Embree accepts `tnear <= t`. So a coincident surface (t = 0 exactly,
    // for example a duplicate shell in a scan or Tripo mesh) blocks the ray. The core test is `t > t_min`.
    let t_min = -f64::MIN_POSITIVE;
    let mut open = 0u32;
    for s in 0..samples {
        let r = sample2(s, samples, seed);
        let rad = (r.x as f64).sqrt();
        let phi = std::f64::consts::TAU * r.y as f64;
        let z = (1.0 - r.x as f64).max(0.0).sqrt();
        let d = (tb * (rad * phi.cos()) + bb * (rad * phi.sin()) + n * z).normalize();
        // shadow_ray_offset.
        let mut o = h.p;
        let mut skip_self = true;
        if m.smooth[t] {
            let cut = SHADOW_TERMINATOR_GEOMETRY_OFFSET;
            let mut nl = sd_n.dot(d);
            let transmit = nl < 0.0;
            nl = nl.abs();
            let ng = if transmit { -sd_ng } else { sd_ng };
            let ngl = ng.dot(d);
            let amount = if nl < cut { (2.0 - (ngl + nl) / cut).clamp(0.0, 1.0) } else { (1.0 - ngl / cut).clamp(0.0, 1.0) };
            if amount > 0.0 {
                o += smooth_surface_offset(m, h, ng) * amount;
                skip_self = ngl > 0.0;
            }
        }
        // Any-hit query; the shaded triangle is skipped as Cycles `ray.self.prim` does.
        let blocked = occ.bvhs.iter().enumerate().any(|(bi, bv)| {
            let skip = if skip_self && Some(bi) == self_idx { Some(t) } else { None };
            bv.occluded(o, d, t_min, dist_m, skip)
        });
        if !blocked {
            open += 1;
        }
    }
    open as f32 / samples as f32
}

/// Material value at a hit (linear RGBA). `slot` is used by `Pass::Texture`.
pub fn material_value(pass: Pass, m: &BakeMesh, h: &SurfHit, mats: &Materials, slot: &str) -> Vec4 {
    let t = h.tri as usize;
    let prim = &m.prims[m.tri_prim[t] as usize];
    let uv_at = |set: usize| -> Vec2 {
        if !m.has_uv(set) {
            return Vec2::ZERO;
        }
        let c = t * 3;
        m.uvs[set][c] * h.w[0] + m.uvs[set][c + 1] * h.w[1] + m.uvs[set][c + 2] * h.w[2]
    };
    let vcol = || -> Vec4 {
        match &m.color0 {
            Some(c) => c[t * 3] * h.w[0] + c[t * 3 + 1] * h.w[1] + c[t * 3 + 2] * h.w[2],
            None => Vec4::ONE,
        }
    };
    let Some(mat) = prim.material.and_then(|i| mats.mats.get(i)) else {
        // glTF default material: base colour 1, metallic 1, roughness 1, no emission.
        return match pass {
            Pass::BaseColor => vcol(),
            Pass::Emission => Vec4::new(0.0, 0.0, 0.0, 1.0),
            Pass::Roughness | Pass::Metallic => Vec4::ONE,
            _ => Vec4::ONE,
        };
    };
    match pass {
        Pass::BaseColor => {
            let mut c = mat.base_factor * vcol();
            if let Some(r) = &mat.base_tex {
                c *= srgb4(mats.sample(r, uv_at(r.uv_set)));
            }
            c
        }
        Pass::Emission => {
            let mut c = Vec4::new(mat.emissive_factor[0], mat.emissive_factor[1], mat.emissive_factor[2], 1.0) * mat.emissive_strength;
            c.w = 1.0;
            if let Some(r) = &mat.emissive_tex {
                let s = srgb4(mats.sample(r, uv_at(r.uv_set)));
                c = Vec4::new(c.x * s.x, c.y * s.y, c.z * s.z, 1.0);
            }
            c
        }
        Pass::Roughness | Pass::Metallic => {
            let mut v = if pass == Pass::Roughness { mat.roughness } else { mat.metallic };
            if let Some(r) = &mat.mr_tex {
                let s = mats.sample(r, uv_at(r.uv_set));
                v *= if pass == Pass::Roughness { s.y } else { s.z };
            }
            Vec4::new(v, v, v, 1.0)
        }
        Pass::Texture => match mat.slots.get(slot) {
            Some(r) => mats.sample(r, uv_at(r.uv_set)),
            None => Vec4::new(0.0, 0.0, 0.0, 0.0),
        },
        _ => Vec4::ONE,
    }
}

/// Compute pass values for all texels with a hit (parallel). Returns linear RGBA (not compressed).
#[allow(clippy::too_many_arguments)]
pub fn evaluate(pass: Pass, low: &BakeMesh, high: &HighSet, hits: &[Option<SurfHit>], mats: Option<&Materials>, occ: &Occluders, samples: u32, ao_dist_m: f64, slot: &str, use_map: bool) -> Vec<Option<Vec4>> {
    hits.par_iter()
        .enumerate()
        .map(|(i, h)| {
            let h = h.as_ref()?;
            let m = hit_mesh(low, high, h);
            Some(match pass {
                Pass::Normal => shade_normals(m, h, mats, use_map).0.extend(1.0),
                Pass::Position => {
                    // Point from the triangle weights (as Cycles), Z-up world metres.
                    let t = m.tris[h.tri as usize];
                    let mut q = DVec3::ZERO;
                    for k in 0..3 {
                        q += m.pos[t[k] as usize].as_dvec3() * h.w[k] as f64;
                    }
                    m.obmat.transform_point3(q).as_vec3().extend(1.0)
                }
                Pass::Ao => {
                    let a = ao_value(m, h, shade_normals(m, h, mats, use_map).1, occ, samples, ao_dist_m, i as u32);
                    Vec4::new(a, a, a, 1.0)
                }
                Pass::Texture if slot == "debug_mapped" => shade_debug(m, h, mats).0.extend(1.0),
                Pass::Texture if slot == "debug_ng" => shade_debug(m, h, mats).1.extend(1.0),
                Pass::Texture if slot == "debug_t" || slot == "debug_n" || slot == "debug_c" => {
                    let c = h.tri as usize * 3;
                    let w = h.w;
                    if slot == "debug_t" {
                        let t = m.tangents[c] * w[0] + m.tangents[c + 1] * w[1] + m.tangents[c + 2] * w[2];
                        t
                    } else if slot == "debug_n" {
                        (m.corner_n[c] * w[0] + m.corner_n[c + 1] * w[1] + m.corner_n[c + 2] * w[2]).extend(1.0)
                    } else {
                        let ms = mats.expect("materials");
                        let mat = m.prims[m.tri_prim[h.tri as usize] as usize].material.and_then(|i| ms.mats.get(i));
                        match mat.and_then(|mt| mt.slots.get("normalTexture")) {
                            Some(r) => {
                                let uv = m.uvs[r.uv_set][c] * w[0] + m.uvs[r.uv_set][c + 1] * w[1] + m.uvs[r.uv_set][c + 2] * w[2];
                                ms.sample(r, uv)
                            }
                            None => Vec4::ZERO,
                        }
                    }
                }
                Pass::Texture if slot == "debug_tangent" => {
                    let c = h.tri as usize * 3;
                    let t = m.tangents[c].truncate() * h.w[0] + m.tangents[c + 1].truncate() * h.w[1] + m.tangents[c + 2].truncate() * h.w[2];
                    let tw = (glam::DMat3::from_mat4(m.obmat) * t.as_dvec3()).normalize_or_zero().as_vec3();
                    // Cycles Tangent node: cross(N, normalize(cross(T, N))) with sd->N.
                    let ns = m.shading_normal(h.tri as usize, h.w);
                    let ns = if m.face_n[h.tri as usize].dot(ns) < 0.0 { -ns } else { ns };
                    let nw = (m.normal_matrix() * ns.as_dvec3()).normalize_or_zero().as_vec3();
                    nw.cross(tw.cross(nw).normalize_or_zero()).extend(1.0)
                }
                _ => material_value(pass, m, h, mats.expect("materials"), slot),
            })
        })
        .collect()
}
