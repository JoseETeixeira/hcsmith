//! Light bake passes `diffuse` and `combined` (lane M6-D): a CPU path tracer with the Cycles bake rules.
//!
//! Port of these Cycles parts (Blender v5.2.0, `intern/cycles`, Apache-2.0):
//! - `blender/session.cpp` `bake_setup_pass`: DIFFUSE with the filter flags DIRECT, INDIRECT, COLOR (pass types
//!   DIFFUSE, DIFFUSE_DIRECT, DIFFUSE_INDIRECT, DIFFUSE_COLOR; without COLOR the light is divided by the diffuse
//!   colour, `film/read.h` + `util/color.h` `safe_divide_even_color`); COMBINED with EMIT, DIRECT, INDIRECT,
//!   DIFFUSE, GLOSSY, TRANSMISSION (`scene/integrator.cpp`: no direct light = no light sampling at bounce 0 and no
//!   lights or background at bounce 1; no indirect light = max bounce 1; closure filters at the baked surface,
//!   emission filter at all surfaces).
//! - `integrator/init_from_bake.h`: the view ray along the smooth normal, sample 0 at the texel centre, the
//!   sub-texel jitter (`bake_jitter_barycentric`) of the other samples.
//! - `film/light_passes.h`: the diffuse share of the first bounce (`pass_diffuse_weight`), direct = bounce 1 hits
//!   and bounce 0 light samples, indirect = all later light; `film_clamp_light` (indirect clamp 10 x 3).
//! - `svm/closure.h` Principled BSDF (glTF material: IOR 1.5, specular IOR level 0.5, white specular tint,
//!   multiscatter GGX): metal (F82 tint), dielectric specular (generalized Schlick), Lambert diffuse, layer weights
//!   (`closure_layering_weight`), emission.
//! - `closure/bsdf_microfacet.h` GGX eval, pdf and energy preservation; `closure/bsdf_diffuse.h`;
//!   `surface_shader.h` (closure selection by sample weight, `filter_glossy` blur with the Blender default 1.0).
//! - `integrator/path_state.h` bounce limits (Blender defaults: total 12, diffuse 4, glossy 4).
//!
//! Not ported (a clear error or a documented limit): transmission, coat, sheen, subsurface, alpha (the glTF
//! base colour alpha is not used), procedural node materials, light linking, the light threshold of the light tree.
//! Lights: next event estimation of every light, BSDF rays for the world and emissive surfaces (no MIS): the
//! expectation is the same as Cycles, the noise is different.

use crate::cage::{HighSet, SurfHit};
use crate::ggx::{GGX_E, GGX_EAVG, GGX_GEN_SCHLICK_IOR_S, f0_from_ior, fresnel_dielectric_fss, read, read_2d, read_3d};
use crate::light::LightScene;
use crate::material::Materials;
use crate::passes::{Pass, hit_mesh, material_value, valid_specular_reflection};
use crate::raster::BakePixel;
use crate::tess::BakeMesh;
use glam::{DVec3, Vec3, Vec4};
use hcsmith_core::bvh::Bvh;
use hcsmith_core::{Error, Result, Scene};
use rayon::prelude::*;
use std::f32::consts::PI;

/// Blender bake `pass_filter` flags.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PassFilter {
    pub emit: bool,
    pub direct: bool,
    pub indirect: bool,
    pub color: bool,
    pub diffuse: bool,
    pub glossy: bool,
    pub transmission: bool,
}

pub const FILTER_FLAGS: &[&str] = &["emit", "direct", "indirect", "color", "diffuse", "glossy", "transmission"];

impl Default for PassFilter {
    /// Blender default: all flags.
    fn default() -> Self {
        PassFilter { emit: true, direct: true, indirect: true, color: true, diffuse: true, glossy: true, transmission: true }
    }
}

impl PassFilter {
    pub fn parse(list: &[String]) -> Result<PassFilter> {
        let mut f = PassFilter { emit: false, direct: false, indirect: false, color: false, diffuse: false, glossy: false, transmission: false };
        for s in list {
            match s.to_ascii_lowercase().as_str() {
                "emit" => f.emit = true,
                "direct" => f.direct = true,
                "indirect" => f.indirect = true,
                "color" => f.color = true,
                "diffuse" => f.diffuse = true,
                "glossy" => f.glossy = true,
                "transmission" => f.transmission = true,
                o => return Err(Error::msg(format!("bake: bad pass_filter flag '{o}'. Valid: {}", FILTER_FLAGS.join(", ")))),
            }
        }
        Ok(f)
    }
}

/// Settings of a light bake.
#[derive(Clone, Copy, Debug)]
pub struct LightBake {
    pub pass: Pass,
    pub filter: PassFilter,
    pub samples: u32,
    pub seed: u32,
    pub use_map: bool,
}

// Blender 5.2 Cycles defaults (kernel values are the Blender values + 1, `scene/integrator.cpp`).
const MAX_BOUNCE: u32 = 12 + 1;
const MAX_DIFFUSE_BOUNCE: u32 = 4 + 1;
const MAX_GLOSSY_BOUNCE: u32 = 4 + 1;
const CLAMP_INDIRECT: f32 = 10.0 * 3.0;
const FILTER_GLOSSY: f32 = 1.0;
const SHADOW_TERMINATOR_GEOMETRY_OFFSET: f64 = 0.1;
const CLOSURE_WEIGHT_CUTOFF: f32 = 1e-5;

/// Small deterministic random stream (SplitMix64).
struct Rng(u64);

impl Rng {
    fn new(seed: u32, texel: u64, sample: u32) -> Rng {
        let mut r = Rng((seed as u64) << 40 ^ texel.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (sample as u64).wrapping_mul(0xD1B5_4A32_D192_ED03));
        r.next();
        r
    }
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn f(&mut self) -> f64 {
        (self.next() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }
    fn f2(&mut self) -> [f64; 2] {
        [self.f(), self.f()]
    }
}

/// A GGX closure (reflection only).
#[derive(Clone, Copy, Debug)]
struct Micro {
    weight: Vec3,
    n: Vec3,
    alpha: f32,
    energy_scale: f32,
    /// Metal: F82 tint with B = 0 (f0 per channel). Dielectric: generalized Schlick with exponent -eta.
    metal: bool,
    f0: Vec3,
    eta: f32,
    sample_weight: f32,
}

/// The closures at a shading point.
#[derive(Clone, Debug, Default)]
struct Closures {
    diffuse: Option<(Vec3, Vec3, f32)>, // weight, normal, sample weight
    micro: Vec<Micro>,
    emission: Vec3,
}

/// A shading point.
struct Sd<'a> {
    m: &'a BakeMesh,
    mesh_idx: usize,
    h: SurfHit,
    wi: Vec3,
    /// Geometric and smooth normals, flipped to the side of `wi` (Cycles SD_BACKFACING).
    ng: Vec3,
    n: Vec3,
}

fn avg(v: Vec3) -> f32 {
    (v.x + v.y + v.z) / 3.0
}

fn max3(v: Vec3) -> f32 {
    v.x.max(v.y).max(v.z)
}

/// `safe_divide_even_color`.
pub fn safe_divide_even_color(a: Vec3, b: Vec3) -> Vec3 {
    let mut x = if b.x != 0.0 { a.x / b.x } else { 0.0 };
    let mut y = if b.y != 0.0 { a.y / b.y } else { 0.0 };
    let mut z = if b.z != 0.0 { a.z / b.z } else { 0.0 };
    if b.x == 0.0 {
        if b.y == 0.0 {
            x = z;
            y = z;
        } else if b.z == 0.0 {
            x = y;
            z = y;
        } else {
            x = 0.5 * (y + z);
        }
    } else if b.y == 0.0 {
        if b.z == 0.0 {
            y = x;
            z = x;
        } else {
            y = 0.5 * (x + z);
        }
    } else if b.z == 0.0 {
        z = 0.5 * (x + y);
    }
    Vec3::new(x, y, z)
}

fn safe_div3(a: Vec3, b: Vec3) -> Vec3 {
    Vec3::new(if b.x != 0.0 { a.x / b.x } else { 0.0 }, if b.y != 0.0 { a.y / b.y } else { 0.0 }, if b.z != 0.0 { a.z / b.z } else { 0.0 })
}

/// `fresnel_dielectric` (unpolarized).
fn fresnel_dielectric(cos_i: f32, eta: f32) -> f32 {
    let eta_cos_t_sq = eta * eta - (1.0 - cos_i * cos_i);
    if eta_cos_t_sq <= 0.0 {
        return 1.0;
    }
    let ci = cos_i.abs();
    let ct = -eta_cos_t_sq.max(0.0).sqrt() / eta;
    let rs = (ci + eta * ct) / (ci - eta * ct);
    let rp = (ct + eta * ci) / (eta * ci - ct);
    0.5 * (rs * rs + rp * rp)
}

fn ggx_lambda(alpha2: f32, cos_n: f32) -> f32 {
    let t = alpha2 * (1.0 / (cos_n * cos_n) - 1.0).max(0.0);
    0.5 * ((1.0 + t).sqrt() - 1.0)
}

fn ggx_d(alpha2: f32, cos_nh: f32) -> f32 {
    let c2 = (cos_nh * cos_nh).min(1.0);
    let om = 1.0 - c2;
    alpha2 / (PI * (om + alpha2 * c2).powi(2))
}

impl Micro {
    fn fresnel(&self, cos_hi: f32) -> Vec3 {
        if self.metal {
            // fresnel_f82 with B = 0: Schlick with exponent 5.
            let s = (1.0 - cos_hi).clamp(0.0, 1.0);
            let s5 = s * s * s * s * s;
            (self.f0 + (Vec3::ONE - self.f0) * s5).clamp(Vec3::ZERO, Vec3::ONE)
        } else {
            let f_real = fresnel_dielectric(cos_hi, self.eta);
            let f0r = f0_from_ior(self.eta);
            let s = ((f_real - f0r) / (1.0 - f0r)).clamp(0.0, 1.0);
            self.f0 + (Vec3::ONE - self.f0) * s
        }
    }

    /// Cycles `bsdf_microfacet_ggx_eval` (reflection): eval (with the cosine and the closure weight) and pdf.
    fn eval(&self, wi: Vec3, wo: Vec3, alpha: f32) -> (Vec3, f32) {
        let cos_ni = self.n.dot(wi);
        let cos_no = self.n.dot(wo);
        if cos_ni <= 0.0 || cos_no <= 0.0 {
            return (Vec3::ZERO, 0.0);
        }
        let h = (wi + wo).normalize_or_zero();
        if h == Vec3::ZERO {
            return (Vec3::ZERO, 0.0);
        }
        let cos_hi = h.dot(wi);
        let f = self.fresnel(cos_hi);
        let a2 = alpha * alpha;
        let d = ggx_d(a2, self.n.dot(h));
        let li = ggx_lambda(a2, cos_ni);
        let lo = ggx_lambda(a2, cos_no);
        let common = d / cos_ni * 0.25;
        let pdf = common / (1.0 + li);
        (f * (common / (1.0 + lo + li)) * self.energy_scale * self.weight, pdf)
    }

    /// Visible normal sampling (Heitz 2018) of the GGX distribution: the outgoing direction.
    fn sample(&self, wi: Vec3, alpha: f32, r: [f64; 2]) -> Option<Vec3> {
        let n = self.n;
        let (t, b) = n.any_orthonormal_pair();
        let wl = Vec3::new(wi.dot(t), wi.dot(b), wi.dot(n));
        if wl.z <= 0.0 {
            return None;
        }
        let vh = Vec3::new(alpha * wl.x, alpha * wl.y, wl.z).normalize();
        let lensq = vh.x * vh.x + vh.y * vh.y;
        let t1 = if lensq > 0.0 { Vec3::new(-vh.y, vh.x, 0.0) / lensq.sqrt() } else { Vec3::X };
        let t2 = vh.cross(t1);
        let rr = (r[0] as f32).sqrt();
        let phi = 2.0 * PI * r[1] as f32;
        let p1 = rr * phi.cos();
        let mut p2 = rr * phi.sin();
        let s = 0.5 * (1.0 + vh.z);
        p2 = (1.0 - s) * (1.0 - p1 * p1).max(0.0).sqrt() + s * p2;
        let nh = t1 * p1 + t2 * p2 + vh * (1.0 - p1 * p1 - p2 * p2).max(0.0).sqrt();
        let hl = Vec3::new(alpha * nh.x, alpha * nh.y, nh.z.max(0.0)).normalize_or_zero();
        let h = t * hl.x + b * hl.y + n * hl.z;
        let wo = h * (2.0 * wi.dot(h)) - wi;
        Some(wo.normalize_or_zero())
    }
}

/// GGX energy preservation (`microfacet_ggx_preserve_energy`): (darkening per channel, energy_scale).
fn preserve_energy(rough: f32, mu: f32, fss: Vec3) -> (Vec3, f32) {
    let e = read_2d(&GGX_E, rough, mu, 0, 32, 32);
    let e_avg = read(&GGX_EAVG, rough, 0, 32);
    let missing = (1.0 - e) / e;
    let energy_scale = 1.0 + missing;
    if fss == Vec3::ONE {
        return (Vec3::ONE, energy_scale);
    }
    let fms = fss * e_avg / (Vec3::ONE - fss * (1.0 - e_avg));
    ((Vec3::ONE + fms * missing) / energy_scale, energy_scale)
}

/// The Principled BSDF closures of the material at a shading point (`svm_node_closure_bsdf`).
fn closures(sd: &Sd, mats: &Materials, use_map: bool, use_emission: bool) -> Closures {
    let mut c = Closures::default();
    let h = &sd.h;
    let base4 = material_value(Pass::BaseColor, sd.m, h, mats, "");
    let base = Vec3::new(base4.x, base4.y, base4.z).max(Vec3::ZERO);
    let metallic = material_value(Pass::Metallic, sd.m, h, mats, "").x.clamp(0.0, 1.0);
    let rough = material_value(Pass::Roughness, sd.m, h, mats, "").x.clamp(0.0, 1.0);
    if use_emission {
        c.emission = material_value(Pass::Emission, sd.m, h, mats, "").truncate();
    }
    let n = closure_normal(sd, mats, use_map);
    // maybe_ensure_valid_specular_reflection.
    let n_spec = if n == sd.ng { n } else { valid_specular_reflection(sd.ng, sd.wi, n) };
    let alpha = rough * rough;
    let mut weight = Vec3::ONE;
    let mu = sd.wi.dot(n_spec);
    if metallic > CLOSURE_WEIGHT_CUTOFF {
        let f0 = base.min(Vec3::ONE);
        // F82 tint, white tint: B = 0, Fss = mix(F0, 1, 1/21).
        let fss = (f0 + (Vec3::ONE - f0) * (1.0 / 21.0)).clamp(Vec3::ZERO, Vec3::ONE);
        let (dark, es) = preserve_energy(rough, mu, fss);
        let w = weight * metallic * dark;
        // Sample weight: average(weight) * average(albedo estimate) * average(darkening) (setup order).
        let s = read_3d(&GGX_GEN_SCHLICK_IOR_S, rough, mu, 0.5, 16, 16, 16);
        let albedo = f0 + (Vec3::ONE - f0) * s;
        let sw = avg(weight * metallic) * avg(albedo) * avg(dark);
        c.micro.push(Micro { weight: w, n: n_spec, alpha, energy_scale: es, metal: true, f0, eta: 1.0, sample_weight: sw });
        weight *= 1.0 - metallic;
    }
    // Dielectric specular: IOR 1.5, specular IOR level 0.5 (no change), white tint.
    let eta = 1.5f32;
    let f0 = f0_from_ior(eta);
    if max3(weight) > 0.0 {
        let fss_d = fresnel_dielectric_fss(eta);
        let s = ((fss_d - f0) / (1.0 - f0)).clamp(0.0, 1.0);
        let fss = f0 + (1.0 - f0) * s;
        let (dark, es) = preserve_energy(rough, mu, Vec3::splat(fss));
        let w = weight * dark;
        let z = ((eta - 1.0) / (eta + 1.0)).abs().sqrt();
        let st = read_3d(&GGX_GEN_SCHLICK_IOR_S, rough, mu, z, 16, 16, 16);
        let fa = f0 + (1.0 - f0) * st;
        let sw = avg(weight) * fa * avg(dark);
        c.micro.push(Micro { weight: w, n: n_spec, alpha, energy_scale: es, metal: false, f0: Vec3::splat(f0), eta, sample_weight: sw });
        // closure_layering_weight(albedo = w * F, weight).
        let albedo = w * fa;
        weight *= (1.0 - max3(safe_div3(albedo, weight))).clamp(0.0, 1.0);
    }
    let dw = base * weight;
    if max3(dw) > 0.0 {
        c.diffuse = Some((dw, n, avg(dw)));
    }
    c
}

/// The closure normal: the normal map of the material (`svm_node_normal_map`, tangent space) or the smooth
/// normal; flipped on the back side (as `passes::shade_normals`).
fn closure_normal(sd: &Sd, mats: &Materials, use_map: bool) -> Vec3 {
    let m = sd.m;
    let h = &sd.h;
    let t = h.tri as usize;
    let backfacing = sd.n.dot(world_n(m, m.shading_normal(t, h.w))) < 0.0;
    let prim = &m.prims[m.tri_prim[t] as usize];
    let mat = prim.material.and_then(|i| mats.mats.get(i));
    let nref = if use_map { mat.and_then(|mt| mt.slots.get("normalTexture")) } else { None };
    let Some(r) = nref.filter(|r| m.has_uv(r.uv_set) && m.tangent_uv == Some(r.uv_set)) else {
        return sd.n;
    };
    let c = t * 3;
    let uv = m.uvs[r.uv_set][c] * h.w[0] + m.uvs[r.uv_set][c + 1] * h.w[1] + m.uvs[r.uv_set][c + 2] * h.w[2];
    let s = mats.sample(r, uv);
    let mut col = Vec3::new(2.0 * (s.x - 0.5), 2.0 * (s.y - 0.5), 2.0 * (s.z - 0.5));
    let strength = mat.map(|mt| mt.normal_scale).unwrap_or(1.0);
    let normal = if m.smooth[t] { m.shading_normal(t, h.w) } else { m.face_n[t] };
    col.x *= strength;
    col.y *= strength;
    col.z = 1.0 + (col.z - 1.0) * strength.clamp(0.0, 1.0);
    let ts = [m.tangents[c], m.tangents[c + 1], m.tangents[c + 2]];
    let tangent = ts[0].truncate() * h.w[0] + ts[1].truncate() * h.w[1] + ts[2].truncate() * h.w[2];
    let sign = ts[0].w * h.w[0] + ts[1].w * h.w[1] + ts[2].w * h.w[2];
    let b = normal.cross(tangent) * sign;
    let n = (tangent * col.x + b * col.y + normal * col.z).normalize_or_zero();
    if n == Vec3::ZERO || !n.is_finite() {
        return sd.n;
    }
    let nw = world_n(m, n);
    if backfacing { -nw } else { nw }
}

fn world_n(m: &BakeMesh, n: Vec3) -> Vec3 {
    (m.normal_matrix() * n.as_dvec3()).normalize_or_zero().as_vec3()
}

impl Closures {
    /// Eval (with cosine and weights) of all closures for `wo`: (diffuse part, glossy part, mixture pdf).
    /// `alpha_min` = the `filter_glossy` blur roughness.
    fn eval(&self, sd: &Sd, wo: Vec3, alpha_min: f32) -> (Vec3, Vec3, f32) {
        // Reflection only: `wo` must be on the side of the geometric normal.
        if sd.ng.dot(wo) <= 0.0 {
            return (Vec3::ZERO, Vec3::ZERO, 0.0);
        }
        let total = self.sample_weight_sum();
        if total <= 0.0 {
            return (Vec3::ZERO, Vec3::ZERO, 0.0);
        }
        let mut ed = Vec3::ZERO;
        let mut eg = Vec3::ZERO;
        let mut pdf = 0.0;
        if let Some((w, n, sw)) = self.diffuse {
            let c = n.dot(wo);
            if c > 0.0 {
                ed += w * (c / PI);
                pdf += sw / total * c / PI;
            }
        }
        for mc in &self.micro {
            let (e, p) = mc.eval(sd.wi, wo, mc.alpha.max(alpha_min));
            eg += e;
            pdf += mc.sample_weight / total * p;
        }
        (ed, eg, pdf)
    }

    fn sample_weight_sum(&self) -> f32 {
        self.diffuse.map(|d| d.2).unwrap_or(0.0) + self.micro.iter().map(|m| m.sample_weight).sum::<f32>()
    }

    /// Sample a direction: (wo, diffuse eval, glossy eval, pdf, label diffuse).
    fn sample(&self, sd: &Sd, alpha_min: f32, rng: &mut Rng) -> Option<(Vec3, Vec3, Vec3, f32, bool)> {
        let total = self.sample_weight_sum();
        if total <= 0.0 {
            return None;
        }
        let mut pick = rng.f() as f32 * total;
        let r = rng.f2();
        let mut wo = None;
        let mut is_diffuse = false;
        if let Some((_, n, sw)) = self.diffuse {
            if pick < sw {
                wo = Some(cos_hemisphere(n, r));
                is_diffuse = true;
            } else {
                pick -= sw;
            }
        }
        if wo.is_none() {
            let mut chosen = self.micro.last()?;
            for mc in &self.micro {
                if pick < mc.sample_weight {
                    chosen = mc;
                    break;
                }
                pick -= mc.sample_weight;
            }
            wo = chosen.sample(sd.wi, chosen.alpha.max(alpha_min), r);
        }
        let wo = wo?;
        if wo == Vec3::ZERO {
            return None;
        }
        let (ed, eg, pdf) = self.eval(sd, wo, alpha_min);
        if pdf <= 0.0 {
            return None;
        }
        Some((wo, ed, eg, pdf, is_diffuse))
    }
}

fn cos_hemisphere(n: Vec3, r: [f64; 2]) -> Vec3 {
    let rad = (r[0] as f32).sqrt();
    let phi = 2.0 * PI * r[1] as f32;
    let (t, b) = n.any_orthonormal_pair();
    (t * (rad * phi.cos()) + b * (rad * phi.sin()) + n * (1.0 - r[0] as f32).max(0.0).sqrt()).normalize()
}

/// The ray-visible meshes of the bake.
pub struct World<'a> {
    pub meshes: Vec<BakeMesh>,
    pub bvhs: Vec<Bvh>,
    pub lights: &'a LightScene,
}

impl<'a> World<'a> {
    /// All mesh objects of the scene, except `hidden` (the low object of a selected-to-active bake).
    pub fn new(scene: &Scene, hidden: Option<usize>, lights: &'a LightScene, mats: &mut Materials, use_map: bool) -> Result<World<'a>> {
        let mut meshes = vec![];
        for node in 0..scene.nodes().len() {
            if Some(node) == hidden || scene.node_mesh(node).is_none() {
                continue;
            }
            let mut bm = BakeMesh::from_scene(scene, node)?;
            let used: Vec<usize> = bm.prims.iter().filter_map(|pr| pr.material).collect();
            mats.decode_for(scene, &used, &["baseColorTexture", "metallicRoughnessTexture", "emissiveTexture", "normalTexture"])?;
            if use_map {
                let set = used.iter().find_map(|&mi| mats.mats.get(mi).and_then(|mt| mt.slots.get("normalTexture")).map(|r| r.uv_set));
                if let Some(set) = set {
                    if bm.has_uv(set) {
                        bm.ensure_tangents(set);
                    }
                }
            }
            meshes.push(bm);
        }
        let bvhs = meshes.iter().map(|m| Bvh::new(m.world_tris())).collect();
        Ok(World { meshes, bvhs, lights })
    }

    fn closest(&self, o: DVec3, d: DVec3, skip: Option<(usize, usize)>) -> Option<(usize, hcsmith_core::bvh::Hit)> {
        let mut best: Option<(usize, hcsmith_core::bvh::Hit)> = None;
        for (i, b) in self.bvhs.iter().enumerate() {
            let tmax = best.map(|x| x.1.t).unwrap_or(f64::INFINITY);
            let s = skip.filter(|s| s.0 == i).map(|s| s.1);
            if let Some(h) = b.raycast_skip(o, d, -f64::MIN_POSITIVE, tmax, s) {
                if best.is_none_or(|x| h.t < x.1.t) {
                    best = Some((i, h));
                }
            }
        }
        best
    }

    fn occluded(&self, o: DVec3, d: DVec3, tmax: f64, skip: Option<(usize, usize)>) -> bool {
        self.bvhs.iter().enumerate().any(|(i, b)| {
            let s = skip.filter(|s| s.0 == i).map(|s| s.1);
            b.occluded(o, d, -f64::MIN_POSITIVE, tmax, s)
        })
    }
}

/// Shadow ray start and self skip (`shadow_ray_offset`, `light/sample.h`).
fn shadow_origin(sd: &Sd, d: DVec3) -> (DVec3, bool) {
    let m = sd.m;
    let t = sd.h.tri as usize;
    let mut o = sd.h.p;
    let mut skip_self = true;
    if m.smooth[t] {
        let sd_n = sd.n.as_dvec3();
        let sd_ng = sd.ng.as_dvec3();
        let cut = SHADOW_TERMINATOR_GEOMETRY_OFFSET;
        let mut nl = sd_n.dot(d);
        let transmit = nl < 0.0;
        nl = nl.abs();
        let ng = if transmit { -sd_ng } else { sd_ng };
        let ngl = ng.dot(d);
        let amount = if nl < cut { (2.0 - (ngl + nl) / cut).clamp(0.0, 1.0) } else { (1.0 - ngl / cut).clamp(0.0, 1.0) };
        if amount > 0.0 {
            o += crate::passes::smooth_surface_offset(m, &sd.h, ng) * amount;
            skip_self = ngl > 0.0;
        }
    }
    (o, skip_self)
}

fn clamp_light(mut l: Vec3, bounce: i32) -> Vec3 {
    if !l.is_finite() {
        l = Vec3::new(if l.x.is_finite() { l.x } else { 0.0 }, if l.y.is_finite() { l.y } else { 0.0 }, if l.z.is_finite() { l.z } else { 0.0 });
    }
    if bounce > 0 {
        let s = l.x.abs() + l.y.abs() + l.z.abs();
        if s > CLAMP_INDIRECT {
            l *= CLAMP_INDIRECT / s;
        }
    }
    l
}

/// Sums of one texel over all samples.
#[derive(Clone, Copy, Default)]
struct Acc {
    combined: Vec3,
    diff_direct: Vec3,
    diff_indirect: Vec3,
    diff_color: Vec3,
}

impl Acc {
    /// Write a light contribution. `bounce` = the path bounce of the light (0 = direct), `dw` = the diffuse share
    /// of the first bounce.
    fn add(&mut self, l: Vec3, bounce: i32, dw: Vec3) {
        let l = clamp_light(l, bounce);
        self.combined += l;
        if bounce == 0 {
            self.diff_direct += l * dw;
        } else {
            self.diff_indirect += l * dw;
        }
    }
}

fn make_sd<'a>(world: &'a World, mesh_idx: usize, mut h: SurfHit, wi: Vec3) -> Sd<'a> {
    let m = &world.meshes[mesh_idx];
    let t = h.tri as usize;
    // P from the world-space corners (Cycles `triangle_point_normal` on transformed vertices): a point on a
    // face that lies on another surface stays exactly on it, so the rays hit that surface at t = 0 as in Cycles.
    let c = &world.bvhs[mesh_idx].tris[t];
    h.p = c[0] * h.w[0] as f64 + c[1] * h.w[1] as f64 + c[2] * h.w[2] as f64;
    let ng = world_n(m, m.face_n[t]);
    let n = world_n(m, m.shading_normal(t, h.w));
    let back = ng.dot(wi) < 0.0;
    Sd { m, mesh_idx, h, wi, ng: if back { -ng } else { ng }, n: if back { -n } else { n } }
}

/// One path from the bake point. Returns the sums of this sample.
fn trace(world: &World, mats: &Materials, lb: &LightBake, start: &Sd, rng: &mut Rng, acc: &mut Acc) {
    let f = lb.filter;
    let is_diffuse_pass = lb.pass == Pass::Diffuse;
    // DIFFUSE bake: glossy and transmission closures off at the baked surface; emission on.
    let (use_diff0, use_gloss0, use_emission) = if is_diffuse_pass { (true, false, true) } else { (f.diffuse, f.glossy, f.emit) };
    let (use_direct, use_indirect) = if is_diffuse_pass || lb.pass == Pass::Combined {
        if is_diffuse_pass && !f.direct && !f.indirect { (false, false) } else { (f.direct, f.indirect) }
    } else {
        (true, true)
    };
    let max_bounce = if use_indirect { MAX_BOUNCE } else { 1 };
    let mut throughput = Vec3::ONE;
    let mut dw = Vec3::ONE;
    let mut bounce: u32 = 0;
    let mut diffuse_bounce = 0;
    let mut glossy_bounce = 0;
    let mut min_ray_pdf = f32::MAX;
    let mut terminate_after = false;
    let mut sd_store;
    let mut sd: &Sd = start;
    loop {
        let mut cl = closures(sd, mats, lb.use_map, use_emission);
        if bounce == 0 {
            // Diffuse colour pass (surface_shader_diffuse, throughput 1): the diffuse closure weight.
            if let Some((w, _, _)) = cl.diffuse {
                acc.diff_color += w;
            }
            if is_diffuse_pass && !f.direct && !f.indirect {
                // DIFFUSE_COLOR: no light paths.
                return;
            }
            if !use_diff0 {
                cl.diffuse = None;
            }
            if !use_gloss0 {
                cl.micro.clear();
            }
        }
        // Emission of this surface.
        if cl.emission != Vec3::ZERO {
            let l = throughput * cl.emission;
            if bounce == 0 {
                acc.combined += l;
            } else {
                acc.add(l, bounce as i32 - 1, dw);
            }
        }
        if terminate_after {
            break;
        }
        // Russian roulette (Cycles: min bounce 0, sqrt of the largest throughput channel).
        if bounce > 0 {
            let q = max3(throughput.abs()).sqrt().min(1.0);
            if q <= 0.0 || (q < 1.0 && rng.f() as f32 >= q) {
                break;
            }
            throughput /= q;
        }
        // filter_glossy blur of the closures after the first bounce.
        let blur_pdf = FILTER_GLOSSY * min_ray_pdf;
        let alpha_min = if blur_pdf < 1.0 { (1.0 - blur_pdf).sqrt() * 0.5 } else { 0.0 };
        // Next event estimation of each light.
        if !(bounce == 0 && !use_direct) {
            for li in 0..world.lights.lights.len() {
                let Some(ls) = world.lights.sample(li, sd.h.p, rng.f2()) else { continue };
                let wo = ls.d.as_vec3();
                let (ed, eg, _) = cl.eval(sd, wo, alpha_min);
                let e = ed + eg;
                if e == Vec3::ZERO {
                    continue;
                }
                let (o, skip_self) = shadow_origin(sd, ls.d);
                let tmax = if ls.t.is_finite() { (ls.t - (o - sd.h.p).length()).max(0.0) } else { f64::INFINITY };
                let skip = if skip_self { Some((sd.mesh_idx, sd.h.tri as usize)) } else { None };
                if world.occluded(o, ls.d, tmax, skip) {
                    continue;
                }
                let l = throughput * e * ls.l_over_pdf;
                let w = if bounce == 0 { safe_div3(ed, e) } else { dw };
                acc.add(l, bounce as i32, w);
            }
        }
        // Scatter.
        let Some((wo, ed, eg, pdf, is_diffuse)) = cl.sample(sd, alpha_min, rng) else { break };
        let e = ed + eg;
        if e == Vec3::ZERO {
            break;
        }
        throughput *= e / pdf;
        if bounce == 0 {
            dw = safe_div3(ed, e);
        }
        bounce += 1;
        min_ray_pdf = min_ray_pdf.min(pdf);
        if bounce >= max_bounce {
            terminate_after = true;
        }
        if is_diffuse {
            diffuse_bounce += 1;
            if diffuse_bounce >= MAX_DIFFUSE_BOUNCE {
                terminate_after = true;
            }
        } else {
            glossy_bounce += 1;
            if glossy_bounce >= MAX_GLOSSY_BOUNCE {
                terminate_after = true;
            }
        }
        let d = wo.as_dvec3();
        match world.closest(sd.h.p, d, Some((sd.mesh_idx, sd.h.tri as usize))) {
            Some((mi, hit)) => {
                let w = [hit.bary[0] as f32, hit.bary[1] as f32, hit.bary[2] as f32];
                let h = SurfHit { obj: mi, tri: hit.tri as u32, w, p: hit.point };
                sd_store = make_sd(world, mi, h, -wo);
                sd = &sd_store;
            }
            None => {
                // Background: skipped at bounce 1 when direct light is off.
                if !(bounce == 1 && !use_direct) {
                    acc.add(throughput * world.lights.world, bounce as i32 - 1, dw);
                }
                break;
            }
        }
    }
}

/// `bake_jitter_barycentric` (Blender convention: u, v = weights of corners 0 and 1).
fn jitter(u: f32, v: f32, px: &BakePixel, mut r: [f64; 2], rng: &mut Rng) -> (f32, f32) {
    for _ in 0..10 {
        let ju = u + (r[0] as f32 - 0.5) * px.du_dx + (r[1] as f32 - 0.5) * px.du_dy;
        let jv = v + (r[0] as f32 - 0.5) * px.dv_dx + (r[1] as f32 - 0.5) * px.dv_dy;
        if ju > 0.0 && jv > 0.0 && ju + jv < 1.0 {
            return (ju, jv);
        }
        r = rng.f2();
    }
    (u, v)
}

/// Pass values of a light bake for all texels with a hit (linear RGBA).
#[allow(clippy::too_many_arguments)]
pub fn evaluate(scene: &Scene, low: &BakeMesh, high: &HighSet, hits: &[Option<SurfHit>], px: &[BakePixel], mats: &mut Materials, lb: &LightBake) -> Result<Vec<Option<Vec4>>> {
    let lights = LightScene::from_scene(scene)?;
    let hidden = if high.meshes.is_empty() { None } else { Some(low.node) };
    let world = World::new(scene, hidden, &lights, mats, lb.use_map)?;
    let mats: &Materials = mats;
    let n = lb.samples.max(1);
    let f = lb.filter;
    let out = hits
        .par_iter()
        .enumerate()
        .map(|(i, h)| {
            let h = h.as_ref()?;
            let m0 = hit_mesh(low, high, h);
            let mesh_idx = world.meshes.iter().position(|m| m.node == m0.node)?;
            let mut acc = Acc::default();
            for s in 0..n {
                let mut rng = Rng::new(lb.seed, i as u64, s);
                let mut hh = *h;
                if s > 0 {
                    let r = rng.f2();
                    let (u, v) = jitter(h.w[0], h.w[1], &px[i], r, &mut rng);
                    if (u, v) != (h.w[0], h.w[1]) {
                        hh.w = [u, v, 1.0 - u - v];
                        let t = m0.tris[h.tri as usize];
                        let mut q = DVec3::ZERO;
                        for k in 0..3 {
                            q += m0.pos[t[k] as usize].as_dvec3() * hh.w[k] as f64;
                        }
                        hh.p = m0.obmat.transform_point3(q);
                    }
                }
                // The view ray comes along the smooth normal (init_from_bake.h): wi = N.
                let wi = world_n(m0, m0.shading_normal(hh.tri as usize, hh.w));
                let sd = make_sd(&world, mesh_idx, SurfHit { obj: mesh_idx, ..hh }, wi);
                trace(&world, mats, lb, &sd, &mut rng, &mut acc);
            }
            let inv = 1.0 / n as f32;
            let v = match lb.pass {
                Pass::Diffuse => {
                    if !f.direct && !f.indirect {
                        acc.diff_color * inv
                    } else {
                        let mut l = Vec3::ZERO;
                        if f.direct {
                            l += acc.diff_direct;
                        }
                        if f.indirect {
                            l += acc.diff_indirect;
                        }
                        if f.color { l * inv } else { safe_divide_even_color(l, acc.diff_color) }
                    }
                }
                _ => acc.combined * inv,
            };
            Some(v.extend(1.0))
        })
        .collect();
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn even_color_divide_is_cycles() {
        assert_eq!(safe_divide_even_color(Vec3::new(1.0, 2.0, 3.0), Vec3::new(0.5, 0.0, 1.0)), Vec3::new(2.0, 2.5, 3.0));
        assert_eq!(safe_divide_even_color(Vec3::new(1.0, 2.0, 3.0), Vec3::new(0.0, 0.0, 1.0)), Vec3::new(3.0, 3.0, 3.0));
        assert_eq!(safe_divide_even_color(Vec3::new(1.0, 2.0, 3.0), Vec3::ZERO), Vec3::ZERO);
    }

    #[test]
    fn ggx_sampling_matches_its_pdf() {
        // The mean of eval / pdf over sampled directions equals the hemispherical albedo of the lobe, and the
        // VNDF pdf integrates to 1 over the reflected directions with cos_no > 0 (white furnace, no Fresnel).
        let mc = Micro { weight: Vec3::ONE, n: Vec3::Z, alpha: 0.3, energy_scale: 1.0, metal: true, f0: Vec3::ONE, eta: 1.0, sample_weight: 1.0 };
        let wi = Vec3::new(0.4, 0.0, 0.9).normalize();
        let mut rng = Rng::new(1, 2, 3);
        let mut est = 0.0f64;
        let k = 20000;
        for _ in 0..k {
            let Some(wo) = mc.sample(wi, 0.3, rng.f2()) else { continue };
            let (e, p) = mc.eval(wi, wo, 0.3);
            if p > 0.0 {
                est += (e.x / p) as f64;
            }
        }
        est /= k as f64;
        // Single-scatter albedo of GGX alpha 0.3 at mu 0.9 (Cycles table ggx_E) within the noise.
        let e = read_2d(&GGX_E, 0.3f32.sqrt(), 0.9, 0, 32, 32) as f64;
        assert!((est - e).abs() < 0.01, "{est} vs {e}");
    }
}
