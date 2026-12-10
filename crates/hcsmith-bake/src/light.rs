//! Scene lights and world of the light bake passes `diffuse` and `combined` (lane M6-D).
//!
//! The lights come from the M6 step 0 data: `KHR_lights_punctual` lights with the Blender values in the
//! extras `hcsmith_light` (type, color, energy, shadow_soft_size, spot_size, spot_blend, size, angle). A light
//! with no extras gets its Blender values back from the glTF values (the Blender 5.2 exporter rule: point and spot
//! intensity = W / (4 pi) * 683, sun intensity = W/m2 * 683). The world is the colour of the world in the scene
//! extras (`hcsmith_world`, `hcsmith_worlds`), as a constant Background (strength 1).
//!
//! Light models: port of Cycles `scene/light.cpp` (`PointLight`, `SpotLight`, `SunLight`, `AreaLight`
//! `copy_to_kernel`), `blender/light.cpp` (`sync_light`) and `kernel/light/{point,spot,sun,area}.h`
//! (Blender v5.2.0, Apache-2.0): radiance = strength * eval_fac, strength = color * energy.
//! - point / spot: sphere of radius r (`is_sphere`), eval_fac = 1 / (4 pi r^2) / pi; r = 0: eval_fac = 1 / (4 pi).
//! - spot: `spot_light_attenuation` = smoothstep((cos - cos_half_spot_angle) / ((1 - cos_half_spot_angle) * blend)).
//! - sun: uniform cone of half angle angle / 2, eval_fac = 1 / (pi sin^2(angle / 2)); angle = 0: eval_fac = 1.
//! - area: square of side `size`, one side (the light -Z axis), eval_fac = 1 / (size^2 pi), spread 180 degrees.
//!
//! Each light is sampled for each shading point (next event estimation of all lights). The estimate has the
//! same expectation as the Cycles light tree with MIS; only the noise differs. Space: Z-up world metres.

use glam::{DVec3, Vec3};
use hcsmith_core::scene::axes;
use hcsmith_core::{Error, Result, Scene};
use serde_json::Value;
use std::f64::consts::PI;

/// Blender 5.2 glTF exporter constant (lm per W).
const W_TO_LM: f64 = 683.0;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum LightKind {
    Point,
    Spot,
    Sun,
    Area,
}

#[derive(Clone, Debug)]
pub struct Light {
    pub name: String,
    pub kind: LightKind,
    /// color * energy (W, or W/m2 for a sun).
    pub strength: Vec3,
    /// Position (point, spot, area).
    pub co: DVec3,
    /// Direction of the light (the object -Z axis), unit.
    pub dir: DVec3,
    /// Area light axes (object X and Y), unit.
    pub axis_u: DVec3,
    pub axis_v: DVec3,
    /// Area light side, metres.
    pub size: f64,
    /// Point and spot radius (`shadow_soft_size`), metres.
    pub radius: f64,
    pub cos_half_spot_angle: f64,
    pub spot_smooth: f64,
    /// Sun: half of the angle (radians).
    pub sun_half_angle: f64,
}

/// The lights and the world of a scene.
#[derive(Clone, Debug, Default)]
pub struct LightScene {
    pub lights: Vec<Light>,
    /// Constant world radiance (Background colour * strength 1). Zero when the scene has no world.
    pub world: Vec3,
}

/// One light sample seen from a shading point.
#[derive(Clone, Copy, Debug)]
pub struct LightSample {
    /// Unit direction from the shading point to the light.
    pub d: DVec3,
    /// Distance to the light surface (f64::INFINITY for a sun).
    pub t: f64,
    /// Radiance divided by the solid-angle pdf of the sample.
    pub l_over_pdf: Vec3,
}

fn num(v: &Value, k: &str, d: f64) -> f64 {
    v.get(k).and_then(|x| x.as_f64()).unwrap_or(d)
}

fn vec3(v: &Value, k: &str, d: [f64; 3]) -> [f64; 3] {
    match v.get(k).and_then(|x| x.as_array()) {
        Some(a) if a.len() >= 3 => [a[0].as_f64().unwrap_or(d[0]), a[1].as_f64().unwrap_or(d[1]), a[2].as_f64().unwrap_or(d[2])],
        _ => d,
    }
}

impl LightScene {
    /// Read the lights and the world of the scene. Unknown values get the Blender 5.2 defaults.
    pub fn from_scene(scene: &Scene) -> Result<LightScene> {
        let doc = scene.doc();
        let defs = doc.pointer("/extensions/KHR_lights_punctual/lights").and_then(|x| x.as_array()).cloned().unwrap_or_default();
        let worlds = scene.world_matrices();
        let mut lights = vec![];
        for (ni, node) in scene.nodes().iter().enumerate() {
            let Some(li) = node.pointer("/extensions/KHR_lights_punctual/light").and_then(|x| x.as_u64()) else { continue };
            let def = defs.get(li as usize).ok_or_else(|| Error::msg(format!("bake: light {li} of node '{}' is not in KHR_lights_punctual", scene.node_name(ni))))?;
            lights.push(light_from(def, worlds[ni], scene.node_name(ni))?);
        }
        let mut world = Vec3::ZERO;
        if let Some(si) = doc.get("scene").and_then(|x| x.as_u64()).or(Some(0)) {
            let ex = doc.pointer(&format!("/scenes/{si}/extras"));
            if let Some(name) = ex.and_then(|e| e.get("hcsmith_world")).and_then(|x| x.as_str()) {
                let list = ex.and_then(|e| e.get("hcsmith_worlds")).and_then(|x| x.as_array()).cloned().unwrap_or_default();
                let w = list.iter().find(|w| w.get("name").and_then(|x| x.as_str()) == Some(name));
                // Blender 5.2 World default colour (0.05, 0.05, 0.05).
                let c = w.map(|w| vec3(w, "color", [0.05, 0.05, 0.05])).unwrap_or([0.05, 0.05, 0.05]);
                world = Vec3::new(c[0] as f32, c[1] as f32, c[2] as f32);
            }
        }
        Ok(LightScene { lights, world })
    }

    /// Sample light `i` from `p` (normal `n` of the shading point). `r` = two uniform numbers in [0, 1).
    /// None: no light reaches `p` in this sample (back side of an area light, outside the spot cone).
    pub fn sample(&self, i: usize, p: DVec3, r: [f64; 2]) -> Option<LightSample> {
        let l = &self.lights[i];
        match l.kind {
            LightKind::Sun => {
                let to_sun = -l.dir;
                let (d, pdf, eval_fac) = if l.sun_half_angle > 0.0 {
                    let one_minus_cos = 2.0 * (0.5 * l.sun_half_angle).sin().powi(2);
                    let d = sample_uniform_cone(to_sun, one_minus_cos, r);
                    (d, 1.0 / (2.0 * PI * one_minus_cos), 1.0 / (PI * l.sun_half_angle.sin().powi(2)))
                } else {
                    (to_sun, 1.0, 1.0)
                };
                Some(LightSample { d, t: f64::INFINITY, l_over_pdf: l.strength * (eval_fac / pdf) as f32 })
            }
            LightKind::Point | LightKind::Spot => {
                let lv = p - l.co;
                let d_sq = lv.length_squared();
                let dist = d_sq.sqrt();
                if dist == 0.0 {
                    return None;
                }
                let light_n = lv / dist;
                let r_sq = l.radius * l.radius;
                let (d, t, pdf, eval_fac) = if l.radius > 0.0 {
                    if d_sq <= r_sq {
                        // Inside the sphere: Cycles samples the cosine hemisphere; not supported here.
                        return None;
                    }
                    let one_minus_cos = sin_sqr_to_one_minus_cos(r_sq / d_sq);
                    let d = sample_uniform_cone(-light_n, one_minus_cos, r);
                    let cos_theta = -d.dot(light_n);
                    // Law of cosines (point.h): distance to the near side of the sphere.
                    let t = dist * cos_theta - (r_sq - d_sq + d_sq * cos_theta * cos_theta).max(0.0).sqrt();
                    (d, t, 1.0 / (2.0 * PI * one_minus_cos), 1.0 / (4.0 * PI * r_sq) / PI)
                } else {
                    // Delta point: pdf in area measure 1, solid angle pdf = d^2.
                    (-light_n, dist, d_sq, 1.0 / (4.0 * PI))
                };
                let mut fac = eval_fac;
                if l.kind == LightKind::Spot {
                    // spot_light_attenuation of the ray from the light to the point.
                    let z = (-d).dot(l.dir);
                    fac *= smoothstep((z - l.cos_half_spot_angle) * l.spot_smooth);
                    if fac == 0.0 {
                        return None;
                    }
                }
                Some(LightSample { d, t, l_over_pdf: l.strength * (fac / pdf) as f32 })
            }
            LightKind::Area => {
                let q = l.co + l.axis_u * ((r[0] - 0.5) * l.size) + l.axis_v * ((r[1] - 0.5) * l.size);
                let v = q - p;
                let t = v.length();
                if t == 0.0 {
                    return None;
                }
                let d = v / t;
                let cos_l = (-d).dot(l.dir);
                if cos_l <= 0.0 {
                    return None;
                }
                let area = l.size * l.size;
                let eval_fac = 1.0 / (area * PI);
                // pdf (solid angle) = (1 / area) * t^2 / cos_l.
                let pdf = t * t / (area * cos_l);
                Some(LightSample { d, t, l_over_pdf: l.strength * (eval_fac / pdf) as f32 })
            }
        }
    }
}

fn light_from(def: &Value, m_gltf: glam::DMat4, name: String) -> Result<Light> {
    let ex = def.pointer("/extras/hcsmith_light");
    let gtype = def.get("type").and_then(|x| x.as_str()).unwrap_or("point");
    let color = vec3(def, "color", [1.0, 1.0, 1.0]);
    let (kind, energy, radius, spot_size, spot_blend, size, angle) = match ex {
        Some(e) => {
            let kind = match e.get("type").and_then(|x| x.as_str()).unwrap_or("POINT") {
                "SUN" => LightKind::Sun,
                "SPOT" => LightKind::Spot,
                "AREA" => LightKind::Area,
                "POINT" => LightKind::Point,
                o => return Err(Error::msg(format!("bake: light '{name}': type {o} is not supported (POINT, SUN, SPOT, AREA)"))),
            };
            (
                kind,
                num(e, "energy", 10.0),
                num(e, "shadow_soft_size", 0.0),
                num(e, "spot_size", 45f64.to_radians()),
                num(e, "spot_blend", 0.15),
                num(e, "size", 0.25),
                num(e, "angle", 0.526f64.to_radians()),
            )
        }
        None => {
            // Plain glTF light: Blender values from the exporter rule, radius 0.
            let inten = num(def, "intensity", 1.0);
            match gtype {
                "directional" => (LightKind::Sun, inten / W_TO_LM, 0.0, 0.0, 0.0, 0.0, 0.0),
                "spot" => {
                    let outer = def.pointer("/spot/outerConeAngle").and_then(|x| x.as_f64()).unwrap_or(PI / 4.0);
                    let inner = def.pointer("/spot/innerConeAngle").and_then(|x| x.as_f64()).unwrap_or(0.0);
                    let blend = if outer > 0.0 { ((outer - inner) / outer).clamp(0.0, 1.0) } else { 0.0 };
                    (LightKind::Spot, inten * 4.0 * PI / W_TO_LM, 0.0, 2.0 * outer, blend, 0.0, 0.0)
                }
                _ => (LightKind::Point, inten * 4.0 * PI / W_TO_LM, 0.0, 0.0, 0.0, 0.0, 0.0),
            }
        }
    };
    let ex_color = ex.map(|e| vec3(e, "color", color)).unwrap_or(color);
    let strength = Vec3::new((ex_color[0] * energy) as f32, (ex_color[1] * energy) as f32, (ex_color[2] * energy) as f32);
    // Light node: the glTF light shines along the node -Z axis (the Blender exporter axis correction maps the
    // Blender light -Z onto it). The node scale is not used (Blender lights with scale 1).
    let co = axes::gltf_to_zup(m_gltf.transform_point3(DVec3::ZERO));
    let dir = axes::gltf_to_zup(m_gltf.transform_vector3(DVec3::NEG_Z)).normalize_or_zero();
    let axis_u = axes::gltf_to_zup(m_gltf.transform_vector3(DVec3::X)).normalize_or_zero();
    let axis_v = dir.cross(axis_u).normalize_or_zero();
    if dir == DVec3::ZERO {
        return Err(Error::msg(format!("bake: light '{name}' has a degenerate node matrix")));
    }
    let cos_half = (spot_size * 0.5).cos();
    let spot_smooth = if spot_blend > 0.0 && cos_half < 1.0 { 1.0 / ((1.0 - cos_half) * spot_blend) } else { f64::INFINITY };
    Ok(Light { name, kind, strength, co, dir, axis_u, axis_v, size, radius, cos_half_spot_angle: cos_half, spot_smooth, sun_half_angle: angle * 0.5 })
}

/// Cycles `smoothstepf`.
fn smoothstep(f: f64) -> f64 {
    if f.is_nan() {
        return 0.0;
    }
    if f <= 0.0 {
        0.0
    } else if f >= 1.0 {
        1.0
    } else {
        f * f * (3.0 - 2.0 * f)
    }
}

/// Cycles `sin_sqr_to_one_minus_cos`.
fn sin_sqr_to_one_minus_cos(s_sq: f64) -> f64 {
    if s_sq < 0.0004 {
        0.5 * s_sq
    } else {
        1.0 - (1.0 - s_sq).max(0.0).sqrt()
    }
}

/// Uniform direction in the cone around `n` with 1 - cos(half angle) = `one_minus_cos`.
pub fn sample_uniform_cone(n: DVec3, one_minus_cos: f64, r: [f64; 2]) -> DVec3 {
    let cos_t = 1.0 - one_minus_cos * r[0];
    let sin_t = (1.0 - cos_t * cos_t).max(0.0).sqrt();
    let phi = 2.0 * PI * r[1];
    let (t, b) = n.any_orthonormal_pair();
    (t * (sin_t * phi.cos()) + b * (sin_t * phi.sin()) + n * cos_t).normalize()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mean_irradiance(ls: &LightScene, p: DVec3, n: DVec3, k: u32) -> f64 {
        let mut s = 0.0;
        for i in 0..k {
            let r = [(i as f64 + 0.5) / k as f64, ((i as u64 * 2654435761) % 65536) as f64 / 65536.0];
            if let Some(x) = ls.sample(0, p, r) {
                s += x.l_over_pdf.x as f64 * x.d.dot(n).max(0.0);
            }
        }
        s / k as f64
    }

    fn one(kind: LightKind, co: DVec3, dir: DVec3, radius: f64, size: f64, angle: f64) -> LightScene {
        let axis_u = dir.any_orthonormal_pair().0;
        LightScene {
            lights: vec![Light {
                name: "L".into(),
                kind,
                strength: Vec3::splat(100.0),
                co,
                dir,
                axis_u,
                axis_v: dir.cross(axis_u),
                size,
                radius,
                cos_half_spot_angle: 0.0,
                spot_smooth: f64::INFINITY,
                sun_half_angle: angle * 0.5,
            }],
            world: Vec3::ZERO,
        }
    }

    #[test]
    fn irradiance_matches_the_light_units() {
        // Point light 100 W at 2 m: E = 100 / (4 pi 4); a sphere light gives the same E.
        let e = 100.0 / (4.0 * PI * 4.0);
        let p = DVec3::ZERO;
        let n = DVec3::Z;
        let pt = one(LightKind::Point, DVec3::new(0.0, 0.0, 2.0), DVec3::NEG_Z, 0.0, 0.0, 0.0);
        assert!((mean_irradiance(&pt, p, n, 16) - e).abs() < 1e-6 * e);
        let sph = one(LightKind::Point, DVec3::new(0.0, 0.0, 2.0), DVec3::NEG_Z, 0.3, 0.0, 0.0);
        assert!((mean_irradiance(&sph, p, n, 4096) - e).abs() < 2e-3 * e);
        // Sun 100 W/m2 straight down: E = 100 (small angle and zero angle).
        let sun = one(LightKind::Sun, DVec3::ZERO, DVec3::NEG_Z, 0.0, 0.0, 0.0);
        assert!((mean_irradiance(&sun, p, n, 4) - 100.0).abs() < 1e-6);
        let sun2 = one(LightKind::Sun, DVec3::ZERO, DVec3::NEG_Z, 0.0, 0.0, 0.1);
        assert!((mean_irradiance(&sun2, p, n, 4096) - 100.0).abs() < 0.05);
        // Small area light 100 W far away (d = 10 m) facing the point: E = 100 / (pi d^2) (Lambert emitter).
        let ar = one(LightKind::Area, DVec3::new(0.0, 0.0, 10.0), DVec3::NEG_Z, 0.0, 0.1, 0.0);
        let ea = 100.0 / (PI * 100.0);
        assert!((mean_irradiance(&ar, p, n, 256) - ea).abs() < 1e-3 * ea);
        // Back side of an area light: no light.
        let back = one(LightKind::Area, DVec3::new(0.0, 0.0, 10.0), DVec3::Z, 0.0, 0.1, 0.0);
        assert_eq!(mean_irradiance(&back, p, n, 16), 0.0);
    }
}
