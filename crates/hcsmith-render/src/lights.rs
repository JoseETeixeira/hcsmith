//! Scene lights with the Blender light units, evaluated as EEVEE (Blender 5.2) does.
//!
//! Ported from `draw/engines/eevee/eevee_light.cc` (`Light::sync`, `shape_parameters_set`,
//! `shape_radiance_get`, `attenuation_radius_get`, `to_light_type`), `shaders/eevee_light_lib.bsl.hh`
//! (attenuation, light shape corners), `shaders/eevee_light_eval.bsl.hh` (`eval_single_closure`) and
//! `shaders/eevee_ltc_lib.bsl.hh` (`evaluate_quad`, `evaluate_disk`, `solve_cubic`, `edge_integral_vec`).
//! The diffuse closure uses the identity LTC matrix (`LTC_LAMBERT_MAT`). EEVEE reads the horizon-clipped
//! sphere integral from a table (`UTIL_DISK_INTEGRAL_LAYER`); this port computes it with the exact formula of
//! the clipped sphere (Snyder), [`diffuse_sphere_integral`].
//!
//! Space: Z-up world metres. A light shines along its local -Z axis (Blender rule).

use glam::{DMat4, DVec3, Vec2, Vec3};
use hcsmith_core::scene::{Scene, axes};
use serde_json::Value;
use std::f32::consts::{FRAC_1_PI, FRAC_PI_2, PI};

/// `eLightType` of EEVEE.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LightType {
    Sun,
    OmniSphere,
    OmniDisk,
    SpotSphere,
    SpotDisk,
    Rect,
    Ellipse,
}

/// The Blender values of a light (`bpy.types.Light` names) and its object matrix.
#[derive(Clone, Debug)]
pub struct LightValues {
    /// POINT, SUN, SPOT, AREA.
    pub kind: String,
    pub color: [f32; 3],
    /// W (POINT, SPOT, AREA) or W/m2 (SUN).
    pub energy: f32,
    /// `Light.exposure` (Blender 4+): the power is `energy * 2^exposure`.
    pub exposure: f32,
    pub shadow_soft_size: f32,
    pub spot_size: f32,
    pub spot_blend: f32,
    /// AREA: SQUARE, RECTANGLE, DISK, ELLIPSE.
    pub shape: String,
    pub size: f32,
    pub size_y: f32,
    /// SUN angular diameter (radians).
    pub angle: f32,
    pub use_shadow: bool,
    pub use_soft_falloff: bool,
    pub diffuse_factor: f32,
    pub specular_factor: f32,
    /// Object world matrix, Z-up (Blender axes: the light shines along local -Z).
    pub world: DMat4,
}

impl LightValues {
    /// The Blender 5.2 values of `bpy.data.lights.new(name, kind)`.
    pub fn new(kind: &str) -> LightValues {
        LightValues {
            kind: kind.to_string(),
            color: [1.0; 3],
            energy: 10.0,
            exposure: 0.0,
            shadow_soft_size: 0.25,
            spot_size: 45f32.to_radians(),
            spot_blend: 0.15,
            shape: "SQUARE".into(),
            size: 0.25,
            size_y: 0.25,
            angle: 0.526f32.to_radians(),
            use_shadow: true,
            use_soft_falloff: true,
            diffuse_factor: 1.0,
            specular_factor: 1.0,
            world: DMat4::IDENTITY,
        }
    }

    /// Values from JSON with the Blender names (missing keys keep the `new` values).
    pub fn from_json(v: &Value, world: DMat4) -> Result<LightValues, String> {
        let kind = v.get("type").and_then(|t| t.as_str()).unwrap_or("POINT");
        if !["POINT", "SUN", "SPOT", "AREA"].contains(&kind) {
            return Err(format!("light type '{kind}' is not supported (POINT, SUN, SPOT, AREA)"));
        }
        let mut l = LightValues::new(kind);
        let f = |k: &str, d: f32| v.get(k).and_then(|x| x.as_f64()).map(|x| x as f32).unwrap_or(d);
        let b = |k: &str, d: bool| v.get(k).and_then(|x| x.as_bool()).unwrap_or(d);
        if let Some(c) = v.get("color").and_then(|c| c.as_array()) {
            for (i, x) in c.iter().take(3).enumerate() {
                l.color[i] = x.as_f64().unwrap_or(1.0) as f32;
            }
        }
        l.energy = f("energy", l.energy);
        l.exposure = f("exposure", l.exposure);
        l.shadow_soft_size = f("shadow_soft_size", l.shadow_soft_size);
        l.spot_size = f("spot_size", l.spot_size);
        l.spot_blend = f("spot_blend", l.spot_blend);
        if let Some(s) = v.get("shape").and_then(|x| x.as_str()) {
            if !["SQUARE", "RECTANGLE", "DISK", "ELLIPSE"].contains(&s) {
                return Err(format!("area light shape '{s}' is not supported (SQUARE, RECTANGLE, DISK, ELLIPSE)"));
            }
            l.shape = s.into();
        }
        l.size = f("size", l.size);
        l.size_y = f("size_y", l.size_y);
        l.angle = f("angle", l.angle);
        l.use_shadow = b("use_shadow", l.use_shadow);
        l.use_soft_falloff = b("use_soft_falloff", l.use_soft_falloff);
        l.diffuse_factor = f("diffuse_factor", l.diffuse_factor);
        l.specular_factor = f("specular_factor", l.specular_factor);
        l.world = world;
        Ok(l)
    }
}

/// The lights of the scene: nodes with a `KHR_lights_punctual` light. The Blender values are in the light
/// `extras.hcsmith_light` (hcsmith Python API); a glTF light without them uses the glTF values (the rule of
/// the Blender 5.2 glTF importer: W = cd * 4 pi / 683 for point and spot, W/m2 = lux / 683 for sun).
pub fn scene_lights(scene: &Scene) -> Result<Vec<LightValues>, String> {
    let doc = scene.doc();
    let Some(list) = doc.pointer("/extensions/KHR_lights_punctual/lights").and_then(|l| l.as_array()) else {
        return Ok(vec![]);
    };
    let worlds = scene.world_matrices();
    let visible = scene.visible_nodes();
    let mut out = Vec::new();
    for (i, n) in scene.nodes().iter().enumerate() {
        let Some(li) = n.pointer("/extensions/KHR_lights_punctual/light").and_then(|x| x.as_u64()) else { continue };
        if !visible.get(i).copied().unwrap_or(false) {
            continue;
        }
        let Some(lj) = list.get(li as usize) else { continue };
        let w = worlds[i];
        // glTF Y-up world matrix -> Blender Z-up object matrix (the Blender light axes are the glTF node
        // axes, see hcsmith-py native_scene.rs `node_trs_zup`).
        let c = |k: usize| axes::gltf_to_zup(w.col(k).truncate());
        let world = DMat4::from_cols(c(0).extend(0.0), c(1).extend(0.0), c(2).extend(0.0), c(3).extend(1.0));
        let l = match lj.pointer("/extras/hcsmith_light") {
            Some(v) => LightValues::from_json(v, world)?,
            None => {
                let t = lj.get("type").and_then(|t| t.as_str()).unwrap_or("point");
                let kind = match t {
                    "directional" => "SUN",
                    "spot" => "SPOT",
                    _ => "POINT",
                };
                let mut l = LightValues::new(kind);
                l.world = world;
                if let Some(c) = lj.get("color").and_then(|c| c.as_array()) {
                    for (k, x) in c.iter().take(3).enumerate() {
                        l.color[k] = x.as_f64().unwrap_or(1.0) as f32;
                    }
                }
                let inten = lj.get("intensity").and_then(|x| x.as_f64()).unwrap_or(1.0) as f32;
                l.energy = if kind == "SUN" { inten / 683.0 } else { inten * 4.0 * PI / 683.0 };
                l.shadow_soft_size = 0.0;
                if kind == "SPOT" {
                    let outer = lj.pointer("/spot/outerConeAngle").and_then(|x| x.as_f64()).unwrap_or(std::f64::consts::FRAC_PI_4) as f32;
                    let inner = lj.pointer("/spot/innerConeAngle").and_then(|x| x.as_f64()).unwrap_or(0.0) as f32;
                    l.spot_size = 2.0 * outer;
                    l.spot_blend = if outer > 0.0 { (outer - inner) / outer } else { 0.0 };
                }
                l
            }
        };
        out.push(l);
    }
    Ok(out)
}

/// One light, prepared for evaluation (EEVEE `LightData`).
#[derive(Clone, Debug)]
pub struct Light {
    pub kind: LightType,
    /// `color`: power x colour.
    pub color: Vec3,
    pub position: Vec3,
    pub x_axis: Vec3,
    pub y_axis: Vec3,
    pub z_axis: Vec3,
    /// Diffuse and specular power (shape radiance x the light factor).
    pub power_diffuse: f32,
    pub power_specular: f32,
    pub influence_invsqr: f32,
    /// Sphere or disk radius (local lights).
    pub shape_radius: f32,
    /// Area half size (x, y).
    pub area_size: [f32; 2],
    /// Sun disk radius (tan of the half angle) and the shadow half angle.
    pub sun_radius: f32,
    pub spot_size_inv: [f32; 2],
    pub spot_mul: f32,
    pub spot_bias: f32,
    pub use_shadow: bool,
    /// Shadow ray data: the sun half angle; the local light radius.
    pub shadow_angle: f32,
    pub shadow_radius: f32,
    pub values: LightValues,
}

impl Light {
    pub fn is_sun(&self) -> bool {
        self.kind == LightType::Sun
    }
    pub fn is_area(&self) -> bool {
        matches!(self.kind, LightType::Rect | LightType::Ellipse)
    }
    pub fn is_spot(&self) -> bool {
        matches!(self.kind, LightType::SpotSphere | LightType::SpotDisk)
    }
    pub fn is_sphere(&self) -> bool {
        matches!(self.kind, LightType::OmniSphere | LightType::SpotSphere)
    }

    /// `Light::sync` and `shape_parameters_set` (no light linking, no shadow jitter).
    pub fn new(l: &LightValues, light_threshold: f32) -> Light {
        let kind = match l.kind.as_str() {
            "SUN" => LightType::Sun,
            "SPOT" => if l.use_soft_falloff { LightType::SpotDisk } else { LightType::SpotSphere },
            "AREA" => if l.shape == "DISK" || l.shape == "ELLIPSE" { LightType::Ellipse } else { LightType::Rect },
            _ => if l.use_soft_falloff { LightType::OmniDisk } else { LightType::OmniSphere },
        };
        let power = l.energy * 2f32.powf(l.exposure); // BKE_light_power
        let color = Vec3::from(l.color) * power;
        // normalize_and_get_size, then the handedness fix.
        let m = l.world.as_mat4();
        let (mut x, mut y, z) = (m.col(0).truncate(), m.col(1).truncate(), m.col(2).truncate());
        let scale = Vec3::new(x.length(), y.length(), z.length());
        x = x.normalize_or_zero();
        y = y.normalize_or_zero();
        let z = z.normalize_or_zero();
        if x.cross(y).dot(z) < 0.0 {
            y = -y;
        }
        let mut lt = Light {
            kind,
            color,
            position: m.col(3).truncate(),
            x_axis: x,
            y_axis: y,
            z_axis: z,
            power_diffuse: 0.0,
            power_specular: 0.0,
            influence_invsqr: 0.0,
            shape_radius: 0.0,
            area_size: [0.0; 2],
            sun_radius: 0.0,
            spot_size_inv: [1.0; 2],
            spot_mul: 0.0,
            spot_bias: 1.0,
            use_shadow: l.use_shadow,
            shadow_angle: 0.0,
            shadow_radius: 0.0,
            values: l.clone(),
        };
        let local = kind != LightType::Sun;
        if local {
            let max_power = l.color.iter().copied().fold(f32::MIN, f32::max) * (power / 100.0).abs();
            let surface_max_power = l.diffuse_factor.max(l.specular_factor) * max_power;
            let r = (surface_max_power / light_threshold).sqrt();
            lt.influence_invsqr = if r * r != 0.0 { 1.0 / (r * r) } else { 0.0 };
        }
        match kind {
            LightType::Sun => {
                let half = l.angle.min(179.9f32.to_radians()) / 2.0;
                lt.shadow_angle = if half > 0.0 { half.max(1e-8) } else { 0.0 };
                lt.sun_radius = half.tan().clamp(0.001, 20.0);
            }
            LightType::Rect | LightType::Ellipse => {
                let irregular = l.shape == "RECTANGLE" || l.shape == "ELLIPSE";
                let mut s = [l.size, if irregular { l.size_y } else { l.size }];
                s[0] *= scale.x / 2.0;
                s[1] *= scale.y / 2.0;
                lt.shadow_radius = (s[0] * s[0] + s[1] * s[1]).sqrt();
                if s[0] * s[1] < 0.00001 {
                    lt.influence_invsqr = f32::INFINITY; // culled (influence radius 0)
                }
                lt.area_size = [s[0].max(0.003), s[1].max(0.003)];
                lt.shape_radius = (lt.area_size[0].hypot(lt.area_size[1]) / 2.0).max(0.001);
            }
            _ => {
                if lt.is_spot() {
                    let spot_size = (l.spot_size * 0.5).cos();
                    let spot_blend = (1.0 - spot_size) * l.spot_blend;
                    lt.spot_size_inv = [scale.z / scale.x.max(1e-8), scale.z / scale.y.max(1e-8)];
                    lt.spot_mul = 1.0 / spot_blend.max(1e-8);
                    lt.spot_bias = -spot_size * lt.spot_mul;
                }
                lt.shadow_radius = if l.shadow_soft_size > 0.0 { l.shadow_soft_size.max(1e-8) } else { 0.0 };
                lt.shape_radius = l.shadow_soft_size.max(0.001);
            }
        }
        let shape_power = match kind {
            LightType::Rect | LightType::Ellipse => {
                let mut area = lt.area_size[0] * lt.area_size[1] * 4.0;
                if kind == LightType::Ellipse {
                    area *= PI / 4.0;
                }
                FRAC_1_PI / area
            }
            LightType::Sun => FRAC_1_PI * (1.0 + 1.0 / (lt.sun_radius * lt.sun_radius)),
            _ => {
                let area = 4.0 * PI * lt.shape_radius * lt.shape_radius;
                1.0 / (area * PI)
            }
        };
        lt.power_diffuse = l.diffuse_factor * shape_power;
        lt.power_specular = l.specular_factor * shape_power;
        lt
    }

    /// `light_vector_get`: unit vector from `p` to the light and the distance (1 for the sun).
    pub fn vector(&self, p: Vec3) -> (Vec3, f32) {
        if self.is_sun() {
            (self.z_axis, 1.0)
        } else {
            let d = self.position - p;
            let len = d.length();
            (d / len, len)
        }
    }

    fn to_local_dir(&self, v: Vec3) -> Vec3 {
        Vec3::new(v.dot(self.x_axis), v.dot(self.y_axis), v.dot(self.z_axis))
    }

    /// `light_attenuation_surface` x `light_attenuation_facing` (not translucent).
    pub fn attenuation(&self, l: Vec3, dist: f32, n: Vec3) -> f32 {
        let mut a = 1.0;
        if !self.is_sun() {
            if self.is_spot() {
                let ll = self.to_local_dir(l);
                let q = [ll.x * self.spot_size_inv[0] / ll.z, ll.y * self.spot_size_inv[1] / ll.z];
                let ellipse = 1.0 / (1.0 + q[0] * q[0] + q[1] * q[1]).sqrt();
                let spotmask = smoothstep(0.0, 1.0, ellipse * self.spot_mul + self.spot_bias);
                a = if ll.z > 0.0 { spotmask } else { 0.0 };
            } else if self.is_area() {
                a = if l.dot(self.z_axis) > 0.0 { 1.0 } else { 0.0 };
            }
            // light_influence_attenuation
            let factor = dist * dist * self.influence_invsqr;
            let fac = (1.0 - factor * factor).clamp(0.0, 1.0);
            a *= fac * fac;
        }
        // light_attenuation_facing
        let shape_r = if self.is_sun() {
            self.sun_radius
        } else if self.is_area() {
            self.area_size[0].hypot(self.area_size[1])
        } else {
            self.shape_radius
        };
        let sin_solid = shape_r / dist;
        let d = sin_solid + l.dot(n);
        a * ((d + 0.1) * 10.0).clamp(0.0, 1.0)
    }

    /// `light_shape_corners`: the corners of the light shape, relative to the shading point.
    fn corners(&self, l: Vec3, dist: f32) -> [Vec3; 4] {
        let c = l * dist;
        if self.kind == LightType::Rect {
            let (px, py) = (self.x_axis * self.area_size[0], self.y_axis * self.area_size[1]);
            let v0 = px - py;
            let v1 = px + py;
            return [v0 + c, v1 + c, -v0 + c, -v1 + c];
        }
        let (px, py) = if self.is_area() { (self.x_axis, self.y_axis) } else { make_orthonormal_basis(l) };
        let size = if self.is_sphere() {
            let r = self.shape_radius;
            [r / (1.0 - (r / dist).powi(2)).max(1e-8).sqrt(); 2]
        } else if self.is_sun() {
            [self.sun_radius; 2]
        } else if self.is_area() {
            self.area_size
        } else {
            [self.shape_radius; 2]
        };
        let v0 = px * -size[0] + py * -size[1];
        let v1 = px * size[0] + py * -size[1];
        [v0 + c, v1 + c, -v0 + c, Vec3::ZERO]
    }

    /// `light_ltc` for the diffuse closure (identity LTC matrix): the horizon-clipped cosine form factor.
    pub fn ltc_diffuse(&self, n: Vec3, v: Vec3, l: Vec3, dist: f32) -> f32 {
        if self.is_sphere() && dist < self.shape_radius {
            return 1.0;
        }
        let c = self.corners(l, dist);
        if self.kind == LightType::Rect { evaluate_quad(c, n, v) } else { evaluate_disk(n, v, [c[0], c[1], c[2]]) }
    }

    /// The diffuse light (radiance per unit albedo) at `p` with the shading normal `n`, view vector `v`
    /// (from `p` to the eye), and the shadow factor `shadow` (1 = lit). `eval_single_closure`.
    pub fn eval_diffuse(&self, p: Vec3, n: Vec3, v: Vec3, shadow: f32) -> Vec3 {
        let (l, dist) = self.vector(p);
        let att = self.attenuation(l, dist, n);
        if att < 1e-6 {
            return Vec3::ZERO;
        }
        let att = att * self.power_diffuse;
        if att < 1e-30 {
            return Vec3::ZERO;
        }
        self.color * (self.ltc_diffuse(n, v, l, dist) * att * shadow)
    }
}

/// A direction from a shading point to a point of the light shape.
#[derive(Clone, Copy, Debug)]
pub struct LightSample {
    /// Unit direction from the shading point to the light point.
    pub dir: Vec3,
    /// Distance to the light point (a large value for the sun).
    pub dist: f32,
    /// Probability density of `dir` (solid angle).
    pub pdf: f32,
}

/// A uniform direction in the cone around the unit axis `a` with cos(half angle) `cos_max`.
fn cone_dir(a: Vec3, cos_max: f32, u: Vec2) -> Vec3 {
    let cos_t = 1.0 - u.x * (1.0 - cos_max);
    let sin_t = (1.0 - cos_t * cos_t).max(0.0).sqrt();
    let phi = 2.0 * PI * u.y;
    let (t, b) = make_orthonormal_basis(a);
    (t * (sin_t * phi.cos()) + b * (sin_t * phi.sin()) + a * cos_t).normalize()
}

impl Light {
    /// The specular radiance of the light shape (`light.color * power[LIGHT_SPECULAR]`).
    pub fn radiance_specular(&self) -> Vec3 {
        self.color * self.power_specular
    }

    /// The sphere radius for the shape samples of a point or spot light, and the cone of the sun.
    fn sun_cos_max(&self) -> f32 {
        let half = self.sun_radius.atan();
        half.cos()
    }

    /// A point of the light shape for the shading point `p` (random numbers `u` in [0, 1)^2). The
    /// shapes: sphere (point and spot, radius `shadow_soft_size`), rectangle and ellipse (area), cone (sun).
    pub fn sample(&self, p: Vec3, u: Vec2) -> Option<LightSample> {
        match self.kind {
            LightType::Sun => {
                let cm = self.sun_cos_max();
                let dir = cone_dir(self.z_axis, cm, u);
                Some(LightSample { dir, dist: 1e30, pdf: 1.0 / (2.0 * PI * (1.0 - cm)).max(1e-12) })
            }
            LightType::Rect | LightType::Ellipse => {
                let (sx, sy) = (self.area_size[0], self.area_size[1]);
                let (a, b, area) = if self.kind == LightType::Rect {
                    ((u.x * 2.0 - 1.0) * sx, (u.y * 2.0 - 1.0) * sy, 4.0 * sx * sy)
                } else {
                    let r = u.x.sqrt();
                    let t = 2.0 * PI * u.y;
                    (r * t.cos() * sx, r * t.sin() * sy, PI * sx * sy)
                };
                let q = self.position + self.x_axis * a + self.y_axis * b;
                let d = q - p;
                let dist = d.length();
                if dist <= 0.0 {
                    return None;
                }
                let dir = d / dist;
                // The light emits along its -Z: the shading point must be on that side.
                let cos_l = dir.dot(self.z_axis);
                if cos_l <= 0.0 {
                    return None;
                }
                Some(LightSample { dir, dist, pdf: dist * dist / (area * cos_l) })
            }
            _ => {
                let d = self.position - p;
                let dist = d.length();
                let r = self.shape_radius;
                if dist <= r {
                    return None;
                }
                let axis = d / dist;
                let sin2 = (r / dist).powi(2);
                let cm = (1.0 - sin2).max(0.0).sqrt();
                let dir = cone_dir(axis, cm, u);
                // Distance to the sphere surface along dir.
                let b = dir.dot(d);
                let c = dist * dist - r * r;
                let t = b - (b * b - c).max(0.0).sqrt();
                Some(LightSample { dir, dist: t.max(0.0), pdf: 1.0 / (2.0 * PI * (1.0 - cm)).max(1e-12) })
            }
        }
    }

    /// The pdf of `sample` for the direction `dir` from `p`, and the distance to the light; None when `dir`
    /// does not hit the light shape.
    pub fn hit(&self, p: Vec3, dir: Vec3) -> Option<(f32, f32)> {
        match self.kind {
            LightType::Sun => {
                let cm = self.sun_cos_max();
                (dir.dot(self.z_axis) >= cm).then(|| (1e30, 1.0 / (2.0 * PI * (1.0 - cm)).max(1e-12)))
            }
            LightType::Rect | LightType::Ellipse => {
                let den = dir.dot(self.z_axis);
                if den <= 0.0 {
                    return None;
                }
                let t = (self.position - p).dot(self.z_axis) / den;
                if t <= 0.0 {
                    return None;
                }
                let q = p + dir * t - self.position;
                let (a, b) = (q.dot(self.x_axis) / self.area_size[0], q.dot(self.y_axis) / self.area_size[1]);
                let (inside, area) = if self.kind == LightType::Rect {
                    (a.abs() <= 1.0 && b.abs() <= 1.0, 4.0 * self.area_size[0] * self.area_size[1])
                } else {
                    (a * a + b * b <= 1.0, PI * self.area_size[0] * self.area_size[1])
                };
                inside.then(|| (t, t * t / (area * den)))
            }
            _ => {
                let d = self.position - p;
                let dist = d.length();
                let r = self.shape_radius;
                if dist <= r {
                    return None;
                }
                let b = dir.dot(d);
                let c = dist * dist - r * r;
                let disc = b * b - c;
                if b <= 0.0 || disc < 0.0 {
                    return None;
                }
                let cm = (1.0 - (r / dist).powi(2)).max(0.0).sqrt();
                Some((b - disc.sqrt(), 1.0 / (2.0 * PI * (1.0 - cm)).max(1e-12)))
            }
        }
    }
}

fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// `make_orthonormal_basis` (Blender `gpu_shader_math_vector_lib`): two axes perpendicular to `n`.
pub fn make_orthonormal_basis(n: Vec3) -> (Vec3, Vec3) {
    let t = if n.x.abs() < 0.99999 { Vec3::new(0.0, n.z, -n.y).normalize() } else { Vec3::new(-n.z, 0.0, n.x).normalize() };
    let b = n.cross(t);
    (t, b)
}

/// The horizon-clipped sphere integral divided by the form factor (the table `UTIL_DISK_INTEGRAL_LAYER`):
/// a sphere of form factor `ff` = sin^2(sigma) whose centre direction has `avg_dir_z` = cos(theta) to the normal.
pub fn diffuse_sphere_integral(avg_dir_z: f32, ff: f32) -> f32 {
    if ff <= 0.0 {
        return avg_dir_z.max(0.0);
    }
    let cos_t = avg_dir_z.clamp(-1.0, 1.0) as f64;
    let s2 = (ff as f64).min(1.0);
    let ill = if cos_t * cos_t > s2 {
        std::f64::consts::PI * s2 * cos_t.max(0.0)
    } else {
        let sin_t = (1.0 - cos_t * cos_t).sqrt().max(1e-12);
        let x = (1.0 / s2 - 1.0).max(0.0).sqrt();
        let y = (-x * (cos_t / sin_t)).clamp(-1.0, 1.0);
        let sin_t_sqrt_y = sin_t * (1.0 - y * y).sqrt();
        let a = if x > 0.0 { (sin_t_sqrt_y / x).atan() } else { std::f64::consts::FRAC_PI_2 };
        (cos_t * y.acos() - x * sin_t_sqrt_y) * s2 + a
    };
    (ill.max(0.0) / (std::f64::consts::PI * s2)) as f32
}

/// `tangent_basis(N, V)`: rows T1, T2, N.
fn tangent_basis(n: Vec3, v: Vec3) -> [Vec3; 3] {
    let nv = n.dot(v);
    if nv > 0.999999 {
        // from_up_axis(N)
        let (t, b) = make_orthonormal_basis(n);
        return [t, b, n];
    }
    let t1 = (v - n * nv).normalize();
    let t2 = n.cross(t1);
    [t1, t2, n]
}

fn edge_integral_vec(v1: Vec3, v2: Vec3) -> Vec3 {
    let x = v1.dot(v2);
    let y = x.abs();
    let a = 0.8543985 + (0.4965155 + 0.0145206 * y) * y;
    let b = 3.4175940 + (4.1616724 + y) * y;
    let v = a / b;
    let theta_sintheta = if x > 0.0 { v } else { 0.5 / (1.0 - x * x).max(1e-7).sqrt() - v };
    v1.cross(v2) * theta_sintheta
}

/// `ltc::evaluate_quad` with the identity LTC matrix.
pub fn evaluate_quad(corners: [Vec3; 4], n: Vec3, v: Vec3) -> f32 {
    let t = tangent_basis(n, v);
    let c = corners.map(|p| Vec3::new(t[0].dot(p), t[1].dot(p), t[2].dot(p)).normalize());
    let avg = edge_integral_vec(c[0], c[1]) + edge_integral_vec(c[1], c[2]) + edge_integral_vec(c[2], c[3]) + edge_integral_vec(c[3], c[0]);
    let ff_inv = 1.0 / avg.dot(avg).sqrt();
    let avg_z = avg.z * ff_inv;
    let ff = (1.0 / ff_inv).clamp(0.0, 1.0);
    ff * diffuse_sphere_integral(avg_z, ff)
}

/// `detail::solve_cubic`.
fn solve_cubic(c: [f32; 4]) -> [f32; 3] {
    let mut coefs = c;
    coefs[0] /= coefs[3];
    coefs[1] /= coefs[3];
    coefs[2] /= coefs[3];
    coefs[1] /= 3.0;
    coefs[2] /= 3.0;
    let (a, b, cc, d) = (coefs[3], coefs[2], coefs[1], coefs[0]);
    let delta = [-coefs[2] * coefs[2] + coefs[1], -coefs[1] * coefs[2] + coefs[0], coefs[2] * coefs[0] - coefs[1] * coefs[1]];
    let discr = 4.0 * delta[0] * delta[2] - delta[1] * delta[1];
    let sqrt_discr = discr.clamp(0.0, f32::MAX).sqrt();
    let xlc;
    {
        let c_a = delta[0];
        let d_a = -2.0 * b * delta[0] + delta[1];
        let theta = sqrt_discr.atan2(-d_a) / 3.0;
        let s = 2.0 * (-c_a).sqrt();
        let x1a = s * theta.cos();
        let x3a = s * (theta + (2.0 / 3.0) * PI).cos();
        let xl = if x1a + x3a > 2.0 * b { x1a } else { x3a };
        xlc = [xl - b, a];
    }
    let xsc;
    {
        let c_d = delta[2];
        let d_d = -d * delta[1] + 2.0 * cc * delta[2];
        let theta = (d * sqrt_discr).atan2(-d_d) / 3.0;
        let s = 2.0 * (-c_d).sqrt();
        let x1d = s * theta.cos();
        let x3d = s * (theta + (2.0 / 3.0) * PI).cos();
        let xs = if x1d + x3d < 2.0 * cc { x1d } else { x3d };
        xsc = [-d, xs + cc];
    }
    let e = xlc[1] * xsc[1];
    let f = -xlc[0] * xsc[1] - xlc[1] * xsc[0];
    let g = xlc[0] * xsc[0];
    let xmc = [cc * f - b * g, -b * f + cc * e];
    let mut root = [xsc[0] / xsc[1], xmc[0] / xmc[1], xlc[0] / xlc[1]];
    if root[0] < root[1] && root[0] < root[2] {
        root = [root[1], root[0], root[2]];
    } else if root[2] < root[0] && root[2] < root[1] {
        root = [root[0], root[2], root[1]];
    }
    root
}

/// `ltc::evaluate_disk` with the identity LTC matrix. `p`: three corner points of the disk bound, relative
/// to the shading point.
pub fn evaluate_disk(n: Vec3, v: Vec3, p: [Vec3; 3]) -> f32 {
    let t = tangent_basis(n, v);
    let r = |x: Vec3| Vec3::new(t[0].dot(x), t[1].dot(x), t[2].dot(x));
    let l = [r(p[0]), r(p[1]), r(p[2])];
    let c = 0.5 * (l[0] + l[2]);
    let mut v1 = 0.5 * (l[1] - l[2]);
    let mut v2 = 0.5 * (l[1] - l[0]);
    let d11 = v1.dot(v1);
    let d22 = v2.dot(v2);
    let d12 = v1.dot(v2);
    let (a, mut inv_b);
    if d12.abs() / (d11 * d22).sqrt() > 0.0007 {
        let tr = d11 + d22;
        let det = (-d12 * d12 + d11 * d22).sqrt();
        let u = 0.5 * (tr - 2.0 * det).sqrt();
        let vv = 0.5 * (tr + 2.0 * det).sqrt();
        let e_max = (u + vv) * (u + vv);
        let e_min = (u - vv) * (u - vv);
        let (a1, a2) = if d11 > d22 {
            (d12 * v1 + (e_max - d11) * v2, d12 * v1 + (e_min - d11) * v2)
        } else {
            (d12 * v2 + (e_max - d22) * v1, d12 * v2 + (e_min - d22) * v1)
        };
        a = 1.0 / e_max;
        inv_b = e_min;
        v1 = a1.normalize();
        v2 = a2.normalize();
    } else {
        a = 1.0 / d11;
        inv_b = d22;
        v1 *= a.sqrt();
        v2 *= 1.0 / inv_b.sqrt();
    }
    let mut v3 = v1.cross(v2).normalize();
    if c.dot(v3) < 0.0 {
        v3 = -v3;
    }
    let ll = v3.dot(c);
    let inv_l = 1.0 / ll;
    let x0 = v1.dot(c) * inv_l;
    let y0 = v2.dot(c) * inv_l;
    let ab = a * inv_b;
    inv_b *= inv_l * inv_l;
    let tt = 1.0 + x0 * x0;
    let c0 = ab * inv_b;
    let c1 = ab * (tt + y0 * y0) - c0 - inv_b;
    let c2 = inv_b - ab * tt - (1.0 + y0 * y0);
    let roots = solve_cubic([c0, c1, c2, 1.0]);
    let (e1, e2, e3) = (roots[0], roots[1], roots[2]);
    let avg = Vec3::new(ab * x0 / (ab - e2), y0 / (1.0 - e2), 1.0);
    let avg = (v1 * avg.x + v2 * avg.y + v3 * avg.z).normalize();
    let l1 = 1.0 / (-e3 / e2).sqrt();
    let l2 = 1.0 / (-e1 / e2).sqrt();
    let ff = (l1 * l2 / ((1.0 + l1 * l1) * (1.0 + l2 * l2)).sqrt()).clamp(0.0, 1.0);
    ff * diffuse_sphere_integral(avg.z, ff)
}

#[allow(dead_code)]
const _HALF_PI: f32 = FRAC_PI_2;

/// Convert to f32 vectors.
pub fn v3(d: DVec3) -> Vec3 {
    d.as_vec3()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sphere_integral_is_cos_above_horizon_and_zero_below() {
        assert!((diffuse_sphere_integral(0.8, 0.01) - 0.8).abs() < 1e-6);
        assert_eq!(diffuse_sphere_integral(-0.5, 0.01), 0.0);
        let h = diffuse_sphere_integral(0.0, 0.01);
        assert!(h > 0.0 && h < 0.1, "{h}");
    }

    #[test]
    fn small_point_light_is_inverse_square() {
        // 100 W point light 2 m above a surface: E = P / (4 pi d^2), diffuse radiance / albedo = E / pi.
        let mut v = LightValues::new("POINT");
        v.energy = 100.0;
        v.shadow_soft_size = 0.01;
        v.world = DMat4::from_translation(DVec3::new(0.0, 0.0, 2.0));
        let l = Light::new(&v, 1e-9);
        let out = l.eval_diffuse(Vec3::ZERO, Vec3::Z, Vec3::Z, 1.0);
        let want = 100.0 / (4.0 * PI * 4.0) / PI;
        assert!((out.x / want - 1.0).abs() < 1e-3, "{} vs {want}", out.x);
    }

    #[test]
    fn sun_gives_strength_cos_over_pi() {
        let mut v = LightValues::new("SUN");
        v.energy = 3.0;
        // Rotation 60 deg about X: the light +Z axis is (0, -sin 60, cos 60).
        v.world = DMat4::from_rotation_x(60f64.to_radians());
        let l = Light::new(&v, 0.01);
        let out = l.eval_diffuse(Vec3::ZERO, Vec3::Z, Vec3::Z, 1.0);
        let want = 3.0 * 0.5 / PI;
        assert!((out.x / want - 1.0).abs() < 2e-3, "{} vs {want}", out.x);
    }

    #[test]
    fn area_quad_matches_disk_for_a_small_light() {
        let mut v = LightValues::new("AREA");
        v.energy = 50.0;
        v.size = 0.1;
        v.world = DMat4::from_translation(DVec3::new(0.0, 0.0, 3.0));
        let rect = Light::new(&v, 1e-9).eval_diffuse(Vec3::ZERO, Vec3::Z, Vec3::Z, 1.0).x;
        // Small area light: E = P / (pi d^2) (Lambertian emitter, radiant intensity P/pi along the axis).
        let want = 50.0 / (PI * 9.0) / PI;
        assert!((rect / want - 1.0).abs() < 5e-3, "{rect} vs {want}");
        v.shape = "DISK".into();
        let disk = Light::new(&v, 1e-9).eval_diffuse(Vec3::ZERO, Vec3::Z, Vec3::Z, 1.0).x;
        assert!((disk / want - 1.0).abs() < 5e-3, "{disk} vs {want}");
    }
}
