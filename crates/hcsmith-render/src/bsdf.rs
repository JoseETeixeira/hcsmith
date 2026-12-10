//! The Principled BSDF subset of EEVEE (Blender 5.2) for the PBR raster: GGX with the separable Smith masking
//! (`eevee_bxdf_microfacet.bsl.hh` `bxdf_ggx_D`, `bxdf_ggx_smith_G1`, `bxdf_ggx_eval_reflection`), the split-sum
//! BRDF table (`eevee_bxdf_lut.bsl.hh` `GGXBrdfClosure`, made here at first use by the same integral), the
//! multiple-scattering scale (`eevee_nodetree_lib.bsl.hh` `F_brdf_multi_scatter`, `bsdf_lut`) and the layer
//! weights of `node_bsdf_principled` (`gpu_shader_material_principled.glsl`): metallic, specular (dielectric),
//! diffuse. Not in the subset: sheen, coat, transmission, subsurface, thin film, anisotropy.

use glam::{Vec2, Vec3};
use std::f32::consts::PI;
use std::sync::OnceLock;

/// `bxdf_ggx_D`.
pub fn ggx_d(nh: f32, a2: f32) -> f32 {
    let nh2 = nh * nh;
    let d = (1.0 - nh2) + a2 * nh2;
    a2 / (PI * d * d)
}

/// `bxdf_ggx_smith_G1`.
pub fn smith_g1(nx: f32, a2: f32) -> f32 {
    let nx = nx.max(1e-8);
    2.0 / (1.0 + (1.0 + a2 * (1.0 / (nx * nx) - 1.0)).sqrt())
}

/// GGX alpha of a Principled roughness (`alpha = roughness^2`, with the `do_clamp` floor of EEVEE).
pub fn alpha(roughness: f32) -> f32 {
    (roughness * roughness).max(1e-3)
}

/// `bxdf_ggx_eval_reflection` throughput: the BRDF (Fresnel = 1) times cos(N, L), in the frame of `n`.
pub fn ggx_throughput(n: Vec3, l: Vec3, v: Vec3, a: f32) -> f32 {
    let nv = n.dot(v);
    let nl = n.dot(l);
    if nv <= 0.0 || nl <= 0.0 {
        return 0.0;
    }
    let h = (l + v).normalize_or_zero();
    let a2 = a * a;
    0.25 * smith_g1(nv, a2) * smith_g1(nl, a2) / nv * ggx_d(n.dot(h).max(1e-8), a2)
}

/// The pdf (solid angle) of `sample_vndf` for the direction `l`.
pub fn vndf_pdf(n: Vec3, l: Vec3, v: Vec3, a: f32) -> f32 {
    let nv = n.dot(v);
    if nv <= 0.0 || n.dot(l) <= 0.0 {
        return 0.0;
    }
    let h = (l + v).normalize_or_zero();
    let a2 = a * a;
    smith_g1(nv, a2) * ggx_d(n.dot(h).max(1e-8), a2) / (4.0 * nv)
}

/// Visible-normal sampling of the GGX (Heitz 2018) in the tangent frame (z = normal): the reflected direction.
pub fn sample_vndf_local(v: Vec3, a: f32, u: Vec2) -> Vec3 {
    let vh = Vec3::new(a * v.x, a * v.y, v.z).normalize();
    let lensq = vh.x * vh.x + vh.y * vh.y;
    let t1 = if lensq > 0.0 { Vec3::new(-vh.y, vh.x, 0.0) / lensq.sqrt() } else { Vec3::X };
    let t2 = vh.cross(t1);
    let r = u.x.sqrt();
    let phi = 2.0 * PI * u.y;
    let p1 = r * phi.cos();
    let mut p2 = r * phi.sin();
    let s = 0.5 * (1.0 + vh.z);
    p2 = (1.0 - s) * (1.0 - p1 * p1).max(0.0).sqrt() + s * p2;
    let nh = t1 * p1 + t2 * p2 + vh * (1.0 - p1 * p1 - p2 * p2).max(0.0).sqrt();
    let ne = Vec3::new(a * nh.x, a * nh.y, nh.z.max(0.0)).normalize();
    2.0 * v.dot(ne) * ne - v
}

/// An orthonormal frame (t, b) for `n`.
pub fn frame(n: Vec3) -> (Vec3, Vec3) {
    let s = if n.z >= 0.0 { 1.0 } else { -1.0 };
    let a = -1.0 / (s + n.z);
    let b = n.x * n.y * a;
    (Vec3::new(1.0 + s * n.x * n.x * a, s * b, -s * n.x), Vec3::new(b, s + n.y * n.y * a, -n.y))
}

/// The 2D GGX BRDF table (`GGXBrdfClosure`): x = roughness, y = sqrt(1 - cos(theta)); (scale, bias).
const LUT_N: usize = 32;

fn brdf_table() -> &'static Vec<[f32; 2]> {
    static T: OnceLock<Vec<[f32; 2]>> = OnceLock::new();
    T.get_or_init(|| {
        let ns = 1024u32;
        let mut t = vec![[0f32; 2]; LUT_N * LUT_N];
        for iy in 0..LUT_N {
            for ix in 0..LUT_N {
                let rough = ix as f32 / (LUT_N - 1) as f32;
                let y = iy as f32 / (LUT_N - 1) as f32;
                let a = (rough * rough).max(1e-4);
                let nv = (1.0 - y * y).clamp(1e-4, 0.9999);
                let v = Vec3::new((1.0 - nv * nv).sqrt(), 0.0, nv);
                let (mut sc, mut bi) = (0.0f64, 0.0f64);
                for k in 0..ns {
                    // Hammersley point set.
                    let u = Vec2::new((k as f32 + 0.5) / ns as f32, (k.reverse_bits() as f64 / 4294967296.0) as f32);
                    let l = sample_vndf_local(v, a, u);
                    if l.z <= 0.0 {
                        continue;
                    }
                    let h = (v + l).normalize();
                    let vh = v.dot(h).clamp(0.0, 1.0);
                    // weight = throughput / pdf = G1(L) for the visible-normal sampling.
                    let w = smith_g1(l.z, a * a);
                    let s = (1.0 - vh).powi(5).clamp(0.0, 1.0);
                    sc += ((1.0 - s) * w) as f64;
                    bi += (s * w) as f64;
                }
                t[iy * LUT_N + ix] = [(sc / ns as f64) as f32, (bi / ns as f64) as f32];
            }
        }
        t
    })
}

/// `GGXBrdfData::sample_utility_tx`: (scale, bias) at cos(theta) and roughness (bilinear).
pub fn brdf_lut(cos_theta: f32, roughness: f32) -> (f32, f32) {
    let t = brdf_table();
    let x = roughness.clamp(0.0, 1.0) * (LUT_N - 1) as f32;
    let y = (1.0 - cos_theta).clamp(0.0, 1.0).sqrt() * (LUT_N - 1) as f32;
    let (x0, y0) = ((x.floor() as usize).min(LUT_N - 2), (y.floor() as usize).min(LUT_N - 2));
    let (fx, fy) = (x - x0 as f32, y - y0 as f32);
    let g = |i: usize, j: usize| t[j * LUT_N + i];
    let mut o = [0f32; 2];
    for (k, ok) in o.iter_mut().enumerate() {
        let a = g(x0, y0)[k] * (1.0 - fx) + g(x0 + 1, y0)[k] * fx;
        let b = g(x0, y0 + 1)[k] * (1.0 - fx) + g(x0 + 1, y0 + 1)[k] * fx;
        *ok = a * (1.0 - fy) + b * fy;
    }
    (o[0], o[1])
}

/// `F0_from_ior`.
pub fn f0_from_ior(ior: f32) -> f32 {
    let f = (ior - 1.0) / (ior + 1.0);
    f * f
}

/// The closures of the Principled subset at one shading point: diffuse colour (Lambert weight x base colour)
/// and the reflection colour (the split-sum reflectance of the metallic and specular layers).
#[derive(Clone, Copy, Debug)]
pub struct Closures {
    pub diffuse: Vec3,
    pub reflection: Vec3,
    pub roughness: f32,
}

/// `node_bsdf_principled` for base colour, metallic, roughness, IOR, specular IOR level 0.5, specular tint
/// white, alpha handled by the caller, `do_multiscatter` on (the Blender default: Multiscatter GGX).
pub fn principled(base: Vec3, metallic: f32, roughness: f32, ior: f32, nv: f32) -> Closures {
    let metallic = metallic.clamp(0.0, 1.0);
    let roughness = roughness.clamp(0.0, 1.0);
    let base = base.max(Vec3::ZERO);
    let clamped = base.min(Vec3::ONE);
    let nv = nv.clamp(0.0, 1.0);
    let (scale, bias) = brdf_lut(nv, roughness);
    let mut weight = 1.0f32;
    let mut reflection = Vec3::ZERO;
    if metallic > 0.0 {
        // brdf_f82_tint_lut with F82 = specular tint = white (b = 0), multiple scattering.
        let f0 = clamped;
        let fss_ess = f0 * scale + Vec3::ONE * bias;
        let ems = 1.0 - (scale + bias);
        let favg = f0 + (Vec3::ONE - f0) / 21.0;
        let metallic_brdf = fss_ess / (Vec3::ONE - favg * ems);
        reflection = metallic_brdf * (weight * metallic);
        weight *= (1.0 - metallic).max(0.0);
    }
    // Specular (dielectric): bsdf_lut with F90 = saturate(2.33 / 0.33 * f0) for IOR > 1.
    let reflectance = if (ior - 1.0).abs() < 1e-6 {
        0.0
    } else {
        let f = ((ior - 1.0) / (ior + 1.0)).abs();
        let f0 = f * f;
        let f90 = (2.33 / 0.33 * f).clamp(0.0, 1.0);
        // The multiple-scattering scale of a dielectric is near 1 (its Ess includes the transmission), so it
        // is not applied.
        f0 * scale + f90 * bias
    };
    reflection += Vec3::splat(weight * reflectance);
    weight *= (1.0 - reflectance).max(0.0);
    Closures { diffuse: clamped.max(Vec3::ZERO) * weight, reflection, roughness }
}

/// The directional albedo of the GGX lobe with Fresnel 1 (the normalization of the light lobe integral).
pub fn lobe_albedo(nv: f32, roughness: f32) -> f32 {
    let (s, b) = brdf_lut(nv.clamp(0.0, 1.0), roughness);
    (s + b).max(1e-4)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn brdf_table_is_energy_bounded_and_smooth_is_white_furnace() {
        for &r in &[0.0f32, 0.3, 0.6, 1.0] {
            for &c in &[0.1f32, 0.5, 1.0] {
                let (s, b) = brdf_lut(c, r);
                assert!(s >= 0.0 && b >= 0.0 && s + b <= 1.001, "{r} {c} {s} {b}");
            }
        }
        // Smooth GGX at normal view loses almost no energy.
        let (s, b) = brdf_lut(1.0, 0.0);
        assert!((s + b) > 0.98, "{s} {b}");
        // Rough GGX at a grazing view loses energy.
        assert!(lobe_albedo(0.2, 1.0) < 0.9);
    }

    #[test]
    fn principled_dielectric_and_metal() {
        let d = principled(Vec3::splat(0.8), 0.0, 0.5, 1.5, 1.0);
        assert!((d.reflection.x - 0.04).abs() < 0.01, "{:?}", d.reflection);
        assert!((d.diffuse.x - 0.8 * (1.0 - d.reflection.x)).abs() < 1e-4);
        let m = principled(Vec3::new(1.0, 0.5, 0.2), 1.0, 0.2, 1.5, 1.0);
        assert_eq!(m.diffuse, Vec3::ZERO);
        assert!((m.reflection.x - 1.0).abs() < 0.05 && (m.reflection.y - 0.5).abs() < 0.05, "{:?}", m.reflection);
    }

    #[test]
    fn vndf_samples_match_the_pdf() {
        // Mean of throughput / pdf over VNDF samples = mean G1(L) <= 1.
        let v = Vec3::new(0.6, 0.0, 0.8);
        let a = 0.3;
        let mut acc = 0.0;
        for k in 0..256u32 {
            let u = Vec2::new((k as f32 + 0.5) / 256.0, (k.reverse_bits() as f64 / 4294967296.0) as f32);
            let l = sample_vndf_local(v, a, u);
            let p = vndf_pdf(Vec3::Z, l, v, a);
            if p > 0.0 {
                acc += ggx_throughput(Vec3::Z, l, v, a) / p;
            }
        }
        let m = acc / 256.0;
        assert!(m > 0.8 && m <= 1.0001, "{m}");
    }
}
