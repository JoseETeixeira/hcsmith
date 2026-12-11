//! Workbench render engine `BLENDER_WORKBENCH` (lane M6-A): the SOLID mode as `blender -b` renders it, on the CPU.
//!
//! Port of Blender v5.2.0 `draw/engines/workbench` (GPL-2.0-or-later):
//! - `workbench_effect_antialiasing.cc`: `TaaSamples::init_samples` (with `BLI_jitter_init`, blenlib
//!   `jitter_2d.cc`, and the `RandomNumberGenerator` of `BLI_rand.hh`), `filter_blackman_harris`,
//!   `setup_taa_weights`, the projection jitter (`window_translate_m4`), the accumulation in log2 space
//!   (`workbench_effect_taa_frag.glsl`) and the resolve (`workbench_effect_smaa_frag.glsl` stage 2 with
//!   mix factor 0).
//! - `workbench_state.cc` (`SceneState::init`: background colour, sample count, colour type fallbacks),
//!   `workbench_engine.cc` (`get_material`), `workbench_private.hh` (`Material::pack_data`),
//!   `workbench_resources.cc` (world data from the studio light, world space lighting rotation).
//! - Shaders: `workbench_prepass.bsl.hh` (`frag_opaque`), `workbench_material.bsl.hh`,
//!   `workbench_image.bsl.hh` (alpha cutoff 0.1), `workbench_common.bsl.hh` (normal and float pair
//!   encoding), `workbench_world_light.bsl.hh` (`get_world_lighting`, `fast_rcp`), `workbench_composite.bsl.hh`.
//!
//! The GPU buffer formats are kept where they change values: normals in 10-bit signed vertex data, the
//! RG16F normal and RGBA16F material targets, the RGBA16F colour and TAA accumulation targets.
//!
//! Supported: `light` STUDIO and FLAT; `color_type` MATERIAL, OBJECT, SINGLE, VERTEX, TEXTURE;
//! `studio_light` (the system `.sl` lights and "Default"), `use_world_space_lighting`, `studiolight_rotate_z`,
//! `show_specular_highlight`, `show_backface_culling`; `render_aa` OFF, 5, 8, 11, 16, 32; `film_transparent`;
//! background WORLD and VIEWPORT. Not supported (a clear error): MATCAP (EXR matcap images), RANDOM,
//! `show_cavity`, `show_shadows`, `show_object_outline`, `show_xray`, depth of field, `render_aa` FXAA (SMAA),
//! transparent materials (alpha < 1).

use super::camera::{Camera, CameraType};
use super::engines::{ImageF32, RenderSettings, register_engine};
use super::studiolight::StudioLight;
use super::texture::{Texture, decode_cached};
use crate::scene::{Scene, axes};
use crate::{Error, Result};
use glam::{DMat3, DMat4, DVec2, DVec3, DVec4, Vec3, Vec4};
use serde_json::Value;
use std::collections::HashMap;

/// The Blender engine name.
pub const ENGINE: &str = "BLENDER_WORKBENCH";

/// Register the engine in the render engine table.
pub fn register() {
    register_engine(ENGINE, render_engine);
}

fn unsupported(what: &str) -> Error {
    Error::msg(format!("NotImplementedError: BLENDER_WORKBENCH in hcsmith does not support {what}"))
}

// ------------------------------------------------------------------------------------------------
// TAA samples (workbench_effect_antialiasing.cc, BLI_jitter_init)
// ------------------------------------------------------------------------------------------------

/// `blender::RandomNumberGenerator` (drand48 rules).
struct Rng(u64);

impl Rng {
    fn new(seed: u32) -> Rng {
        Rng(((seed as u64) << 16) | 0x330E)
    }
    fn step(&mut self) {
        self.0 = 0x5DEECE66Du64.wrapping_mul(self.0).wrapping_add(0xB) & 0x0000_FFFF_FFFF_FFFF;
    }
    fn get_double(&mut self) -> f64 {
        self.step();
        ((self.0 >> 17) as u32 as i32) as f64 / 2147483648.0
    }
}

fn jitterate1(jit1: &mut [[f32; 2]], jit2: &mut [[f32; 2]], radius1: f32) {
    let num = jit1.len();
    for i in (0..num).rev() {
        let (mut dvecx, mut dvecy) = (0.0f32, 0.0f32);
        let (mut x, mut y) = (jit1[i][0], jit1[i][1]);
        for j in (0..num).rev() {
            if i == j {
                continue;
            }
            let mut vecx = jit1[j][0] - x - 1.0;
            let mut vecy = jit1[j][1] - y - 1.0;
            for _ in 0..3 {
                for step in 0..3 {
                    if vecx.abs() < radius1 && vecy.abs() < radius1 {
                        let mut len = (vecx * vecx + vecy * vecy).sqrt();
                        if len > 0.0 && len < radius1 {
                            len /= radius1;
                            dvecx += vecx / len;
                            dvecy += vecy / len;
                        }
                    }
                    if step < 2 {
                        vecx += 1.0;
                    }
                }
                vecx -= 2.0;
                vecy += 1.0;
            }
        }
        x -= dvecx / 18.0;
        y -= dvecy / 18.0;
        x -= x.floor();
        y -= y.floor();
        jit2[i] = [x, y];
    }
    jit1.copy_from_slice(jit2);
}

fn jitterate2(jit1: &mut [[f32; 2]], jit2: &mut [[f32; 2]], radius2: f32) {
    let num = jit1.len();
    for i in (0..num).rev() {
        let (mut dvecx, mut dvecy) = (0.0f32, 0.0f32);
        let (mut x, mut y) = (jit1[i][0], jit1[i][1]);
        for j in (0..num).rev() {
            if i == j {
                continue;
            }
            let mut vecx = jit1[j][0] - x - 1.0;
            let mut vecy = jit1[j][1] - y - 1.0;
            for k in 0..3 {
                if vecx.abs() < radius2 {
                    dvecx += vecx * radius2;
                }
                if k < 2 {
                    vecx += 1.0;
                }
            }
            for k in 0..3 {
                if vecy.abs() < radius2 {
                    dvecy += vecy * radius2;
                }
                if k < 2 {
                    vecy += 1.0;
                }
            }
        }
        x -= dvecx / 2.0;
        y -= dvecy / 2.0;
        x -= x.floor();
        y -= y.floor();
        jit2[i] = [x, y];
    }
    jit1.copy_from_slice(jit2);
}

/// `BLI_jitter_init`.
fn jitter_init(num: usize) -> Vec<[f32; 2]> {
    let mut jit = vec![[0.0f32; 2]; num];
    if num == 0 {
        return jit;
    }
    let number_fl = num as f32;
    let number_fl_sqrt = number_fl.sqrt();
    let rad1 = 1.0 / number_fl_sqrt;
    let rad2 = 1.0 / number_fl;
    let rad3 = number_fl_sqrt / number_fl;
    let mut rng = Rng::new(31415926u32.wrapping_add(num as u32));
    let mut x = 0.0f32;
    for (i, j) in jit.iter_mut().enumerate() {
        j[0] = x + rad1 * (0.5 - rng.get_double()) as f32;
        j[1] = i as f32 / number_fl + rad1 * (0.5 - rng.get_double()) as f32;
        x += rad3;
        x -= x.floor();
    }
    let mut jit2 = vec![[0.0f32; 2]; num];
    for _ in 0..24 {
        jitterate1(&mut jit, &mut jit2, rad1);
        jitterate1(&mut jit, &mut jit2, rad1);
        jitterate2(&mut jit, &mut jit2, rad2);
    }
    for j in jit.iter_mut() {
        j[0] -= 0.5;
        j[1] -= 0.5;
    }
    jit
}

/// `TaaSamples::init_samples`: `n` offsets in [-1, 1] (sample 0 is the centre).
pub fn taa_samples(n: usize) -> Vec<[f32; 2]> {
    let mut s = jitter_init(n);
    let mut closest_index = 0;
    let mut closest = 1.0f32;
    for (i, v) in s.iter().enumerate() {
        let d = v[0] * v[0] + v[1] * v[1];
        if d < closest {
            closest = d;
            closest_index = i;
        }
    }
    let c = s[closest_index];
    for v in s.iter_mut() {
        let (x, y) = (v[0] - c[0], v[1] - c[1]);
        let (x, y) = ((x + 0.5) % 1.0, (y + 0.5) % 1.0);
        *v = [x * 2.0 - 1.0, y * 2.0 - 1.0];
    }
    if closest_index != 0 {
        s.swap(0, closest_index);
    }
    for i in 0..n.saturating_sub(2) {
        let mut sq = 0.0f32;
        let mut index = i;
        for j in i + 1..n {
            let (dx, dy) = (s[i][0] - s[j][0], s[i][1] - s[j][1]);
            let d = dx * dx + dy * dy;
            if d > sq {
                sq = d;
                index = j;
            }
        }
        s.swap(i + 1, index);
    }
    s
}

fn filter_blackman_harris(x: f32, width: f32) -> f32 {
    if x > width * 0.5 {
        return 0.0;
    }
    let x = (2.0 * std::f64::consts::PI * ((x / width + 0.5).clamp(0.0, 1.0)) as f64) as f32;
    0.35875 - 0.48829 * x.cos() + 0.14128 * (2.0 * x).cos() - 0.01168 * (3.0 * x).cos()
}

/// `setup_taa_weights`: 9 weights (x outer, y inner, -1..1) and their sum.
pub fn taa_weights(offset: [f32; 2]) -> ([f32; 9], f32) {
    let mut w = [0.0f32; 9];
    let mut sum = 0.0f32;
    let mut i = 0;
    for x in -1..=1 {
        for y in -1..=1 {
            let (cx, cy) = (x as f32 - offset[0], y as f32 - offset[1]);
            let r = (cx * cx + cy * cy).sqrt();
            let wt = filter_blackman_harris(r, 2.0);
            sum += wt;
            w[i] = wt;
            i += 1;
        }
    }
    (w, sum)
}

// ------------------------------------------------------------------------------------------------
// Number formats
// ------------------------------------------------------------------------------------------------

/// Round an f32 to the nearest IEEE half value (round to nearest even), as a GPU 16-bit float target.
/// The fixed-function blend (the TAA accumulation) rounds its sum this way.
pub fn f16_round(v: f32) -> f32 {
    if !v.is_finite() {
        return v;
    }
    let a = v.abs();
    if a >= 65520.0 {
        return f32::INFINITY.copysign(v);
    }
    if a < 6.103_515_6e-5 {
        // Subnormal halves: a step of 2^-24.
        let q = (a as f64 * 16777216.0).round_ties_even() / 16777216.0;
        return (q as f32).copysign(v);
    }
    let bits = a.to_bits();
    // Keep 10 mantissa bits of 23: round the 13 low bits to nearest even.
    let low = bits & 0x1FFF;
    let mut hi = bits & !0x1FFF;
    if low > 0x1000 || (low == 0x1000 && (hi & 0x2000) != 0) {
        hi += 0x2000;
    }
    f32::from_bits(hi).copysign(v)
}

/// Convert an f32 to an IEEE half value with round toward zero (the 13 low mantissa bits are cut). The
/// `blender -b` oracle GPU stores a clear colour and a shader output in an RGBA16F target this way: the world
/// background, the TAA accumulation input and the TAA resolve (measured: 7/7 channel values of 3 world colours).
pub fn f16_rtz(v: f32) -> f32 {
    if !v.is_finite() {
        return v;
    }
    let a = v.abs();
    if a >= 65536.0 {
        return 65504.0f32.copysign(v);
    }
    if a < 6.103_515_6e-5 {
        // Subnormal halves: a step of 2^-24.
        let q = (a as f64 * 16777216.0).trunc() / 16777216.0;
        return (q as f32).copysign(v);
    }
    f32::from_bits(a.to_bits() & !0x1FFF).copysign(v)
}

/// `unit_float_to_uchar_clamp`.
fn unit_to_u8(v: f32) -> u32 {
    if v <= 0.0 {
        0
    } else if v > 1.0 - 0.5 / 255.0 {
        255
    } else {
        (255.0 * v + 0.5) as u32
    }
}

/// A normal component in the 10-bit signed vertex format (`GPU_COMP_I10`, normalized).
fn i10(v: f32) -> f32 {
    let q = ((v.clamp(-1.0, 1.0) * 511.0) as i32).clamp(-512, 511);
    (q as f32 / 511.0).max(-1.0)
}

// ------------------------------------------------------------------------------------------------
// Settings
// ------------------------------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Lighting {
    Studio,
    Flat,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum ColorType {
    Material,
    Object,
    Single,
    Vertex,
    Texture,
}

/// `show_cavity`: the SSAO cavity (`cavity_type` WORLD or BOTH) and the curvature (SCREEN or BOTH).
#[derive(Clone, Copy)]
struct Cavity {
    ssao: bool,
    curvature: bool,
    valley_factor: f32,
    ridge_factor: f32,
    curvature_ridge_factor: f32,
    curvature_valley_factor: f32,
    distance: f32,
    attenuation: f32,
    ssao_samples: usize,
}

struct Settings {
    lighting: Lighting,
    color_type: ColorType,
    single_color: [f32; 3],
    studio: StudioLight,
    use_specular: bool,
    world_space: bool,
    rotate_z: f32,
    backface_culling: bool,
    samples: usize,
    draw_aa: bool,
    background: [f32; 4],
    hidden: Vec<String>,
    cavity: Option<Cavity>,
    /// glTF material index -> (diffuse rgba, roughness, metallic) of the Blender material.
    materials: HashMap<usize, ([f32; 4], f32, f32)>,
    object_colors: HashMap<String, [f32; 4]>,
}

fn get<'a>(v: &'a Value, path: &[&str]) -> Option<&'a Value> {
    let mut v = v;
    for p in path {
        v = v.get(*p)?;
    }
    Some(v)
}

fn f3(v: Option<&Value>, d: [f32; 3]) -> [f32; 3] {
    match v.and_then(|v| v.as_array()) {
        Some(a) if a.len() >= 3 => [0, 1, 2].map(|i| a[i].as_f64().unwrap_or(d[i] as f64) as f32),
        _ => d,
    }
}

fn f4(v: &Value) -> Option<[f32; 4]> {
    let a = v.as_array()?;
    if a.len() < 3 {
        return None;
    }
    Some([0, 1, 2, 3].map(|i| a.get(i).and_then(|x| x.as_f64()).unwrap_or(1.0) as f32))
}

impl Settings {
    fn from_render(st: &RenderSettings) -> Result<Settings> {
        let x = &st.extra;
        let sh = |k: &str| get(x, &["shading", k]);
        let shs = |k: &str, d: &str| sh(k).and_then(|v| v.as_str()).unwrap_or(d).to_string();
        let shb = |k: &str, d: bool| sh(k).and_then(|v| v.as_bool()).unwrap_or(d);
        let lighting = match shs("light", "STUDIO").as_str() {
            "STUDIO" => Lighting::Studio,
            "FLAT" => Lighting::Flat,
            "MATCAP" => return Err(unsupported("shading.light 'MATCAP' (the matcap images are EXR files)")),
            l => return Err(Error::msg(format!("bad shading.light '{l}' (STUDIO, MATCAP, FLAT)"))),
        };
        let color_type = match shs("color_type", "MATERIAL").as_str() {
            "MATERIAL" => ColorType::Material,
            "OBJECT" => ColorType::Object,
            "SINGLE" => ColorType::Single,
            "VERTEX" => ColorType::Vertex,
            "TEXTURE" => ColorType::Texture,
            "RANDOM" => return Err(unsupported("shading.color_type 'RANDOM'")),
            c => return Err(Error::msg(format!("bad shading.color_type '{c}' (MATERIAL, OBJECT, RANDOM, SINGLE, VERTEX, TEXTURE)"))),
        };
        if shs("type", "SOLID") != "SOLID" {
            return Err(unsupported(&format!("shading.type '{}' (only SOLID)", shs("type", "SOLID"))));
        }
        for (k, what) in [("show_shadows", "shading.show_shadows"), ("show_object_outline", "shading.show_object_outline"), ("show_xray", "shading.show_xray"), ("use_dof", "shading.use_dof")] {
            if shb(k, false) {
                return Err(unsupported(what));
            }
        }
        let aa = get(x, &["workbench", "render_aa"]).and_then(|v| v.as_str()).unwrap_or("8").to_string();
        let (samples, draw_aa) = match aa.as_str() {
            "OFF" => (1, false),
            "FXAA" => return Err(unsupported("display.render_aa 'FXAA' (SMAA)")),
            "5" => (5, true),
            "8" => (8, true),
            "11" => (11, true),
            "16" => (16, true),
            "32" => (32, true),
            a => return Err(Error::msg(format!("bad display.render_aa '{a}' (OFF, FXAA, 5, 8, 11, 16, 32)"))),
        };
        let background = if st.film_transparent {
            [0.0; 4]
        } else if shs("background_type", "THEME") == "VIEWPORT" {
            let c = f3(sh("background_color"), [0.0; 3]);
            [c[0], c[1], c[2], 1.0]
        } else {
            match get(x, &["world", "color"]) {
                Some(c) => {
                    let c = f3(Some(c), [0.05; 3]);
                    [c[0], c[1], c[2], 1.0]
                }
                None => [0.0; 4],
            }
        };
        let mut materials = HashMap::new();
        if let Some(m) = get(x, &["workbench", "materials"]).and_then(|v| v.as_object()) {
            for (k, v) in m {
                let (Ok(i), Some(a)) = (k.parse::<usize>(), v.as_array()) else { continue };
                if a.len() >= 6 {
                    let g = |j: usize| a[j].as_f64().unwrap_or(0.0) as f32;
                    materials.insert(i, ([g(0), g(1), g(2), g(3)], g(4), g(5)));
                }
            }
        }
        let mut object_colors = HashMap::new();
        if let Some(m) = get(x, &["workbench", "object_colors"]).and_then(|v| v.as_object()) {
            for (k, v) in m {
                if let Some(c) = f4(v) {
                    object_colors.insert(k.clone(), c);
                }
            }
        }
        let hidden = get(x, &["workbench", "hidden"]).and_then(|v| v.as_array()).map(|a| a.iter().filter_map(|s| s.as_str().map(String::from)).collect()).unwrap_or_default();
        let studio = StudioLight::find(&shs("studio_light", "Default"))?;
        let cavity = if shb("show_cavity", false) {
            let ct = shs("cavity_type", "WORLD");
            let (ssao, curvature) = match ct.as_str() {
                "WORLD" => (true, false),
                "SCREEN" => (false, true),
                "BOTH" => (true, true),
                c => return Err(Error::msg(format!("bad shading.cavity_type '{c}' (WORLD, SCREEN, BOTH)"))),
            };
            let shf = |k: &str, d: f64| sh(k).and_then(|v| v.as_f64()).unwrap_or(d) as f32;
            let wb = |k: &str| get(x, &["workbench", k]).and_then(|v| v.as_f64());
            let ssao_samples = wb("ssao_samples").unwrap_or(16.0) as i64;
            if !(1..=500).contains(&ssao_samples) {
                return Err(Error::msg(format!("bad display.matcap_ssao_samples {ssao_samples} (1 to 500)")));
            }
            Some(Cavity {
                ssao,
                curvature,
                valley_factor: shf("cavity_valley_factor", 1.0),
                ridge_factor: shf("cavity_ridge_factor", 1.0),
                curvature_ridge_factor: shf("curvature_ridge_factor", 0.0),
                curvature_valley_factor: shf("curvature_valley_factor", 0.0),
                distance: wb("ssao_distance").unwrap_or(0.2) as f32,
                attenuation: wb("ssao_attenuation").unwrap_or(1.0) as f32,
                ssao_samples: ssao_samples as usize,
            })
        } else {
            None
        };
        Ok(Settings {
            lighting,
            color_type,
            single_color: f3(sh("single_color"), [0.8; 3]),
            use_specular: shb("show_specular_highlight", true) && studio.specular_highlight_pass,
            studio,
            world_space: shb("use_world_space_lighting", false),
            rotate_z: sh("studiolight_rotate_z").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32,
            backface_culling: shb("show_backface_culling", false),
            samples,
            draw_aa,
            background,
            hidden,
            cavity,
            materials,
            object_colors,
        })
    }
}

// ------------------------------------------------------------------------------------------------
// Scene geometry
// ------------------------------------------------------------------------------------------------

/// The `Material` of the Workbench (base colour; `vertex` = take the vertex colour) and its packed data.
#[derive(Clone, Copy)]
struct WbMat {
    base: [f32; 3],
    vertex: bool,
    roughness: f32,
    metallic: f32,
    alpha_u8: u32,
    tex: Option<(usize, bool)>,
}

/// `Material::pack_data` then the `material_data_get` decode: (roughness, metallic, alpha byte).
fn packed(metallic: f32, roughness: f32, alpha: f32) -> (f32, f32, u32) {
    let r = unit_to_u8(roughness.sqrt());
    let m = unit_to_u8(metallic);
    (r as f32 * (1.0 / 255.0), m as f32 * (1.0 / 255.0), unit_to_u8(alpha))
}

struct Tri {
    /// World positions (Z-up).
    p: [DVec3; 3],
    /// World normals (normal matrix applied; not normalized).
    n: [DVec3; 3],
    col: [Vec3; 3],
    uv: [[f32; 2]; 3],
    mat: u32,
    /// The object id of the curvature (`object_id_tx`): 1 + the node index (0 is the background).
    obj: u32,
}

struct Geometry {
    tris: Vec<Tri>,
    mats: Vec<WbMat>,
    textures: Vec<std::sync::Arc<Texture>>,
}

/// The Blender viewport values of a glTF material as the Blender 5.2 glTF importer sets them
/// (`set_viewport_color`: base colour factor without a base colour texture; roughness 0.4, metallic 0).
fn import_view(m: &Value) -> ([f32; 4], f32, f32) {
    let mut c = [0.8, 0.8, 0.8, 1.0];
    if let Some(pbr) = m.get("pbrMetallicRoughness") {
        if pbr.get("baseColorTexture").is_none() {
            c = pbr.get("baseColorFactor").and_then(f4).unwrap_or([1.0; 4]);
        }
    } else {
        c = [1.0; 4];
    }
    (c, 0.4, 0.0)
}

fn collect(scene: &Scene, s: &Settings) -> Result<Geometry> {
    let mut g = Geometry { tris: Vec::new(), mats: Vec::new(), textures: Vec::new() };
    let mut tex_map: HashMap<usize, Option<usize>> = HashMap::new();
    let mut mat_map: HashMap<(Option<usize>, bool, bool, String), u32> = HashMap::new();
    let nodes = if scene.instances().is_empty() { vec![] } else { scene.select_objects("*")? };
    let worlds = scene.world_matrices();
    for node in nodes {
        let name = scene.node_name(node);
        if s.hidden.iter().any(|h| *h == name) {
            continue;
        }
        let Some(mesh) = scene.node_mesh(node) else { continue };
        let world = worlds[node];
        let nm = DMat3::from_mat4(world).inverse().transpose();
        for pi in 0..scene.prim_count(mesh) {
            let md = scene.read_prim(mesh, pi)?;
            if md.mode != 4 {
                continue;
            }
            let has_color = md.attr("COLOR_0").is_some();
            let uva = md.attr("TEXCOORD_0");
            // ObjectState: TEXTURE without a UV map and VERTEX without a colour attribute fall back to MATERIAL.
            let mut ct = s.color_type;
            if (ct == ColorType::Texture && uva.is_none()) || (ct == ColorType::Vertex && !has_color) {
                ct = ColorType::Material;
            }
            let key = (md.material, ct == ColorType::Vertex, ct == ColorType::Texture, if ct == ColorType::Object { name.clone() } else { String::new() });
            let mi = if let Some(&k) = mat_map.get(&key) {
                k
            } else {
                let wm = match ct {
                    ColorType::Single => {
                        let (r, m, a) = packed(0.0, 0.4, 1.0);
                        WbMat { base: s.single_color, vertex: false, roughness: r, metallic: m, alpha_u8: a, tex: None }
                    }
                    ColorType::Object => {
                        let c = s.object_colors.get(&name).copied().unwrap_or([1.0; 4]);
                        let (r, m, a) = packed(0.0, 0.4, c[3]);
                        WbMat { base: [c[0], c[1], c[2]], vertex: false, roughness: r, metallic: m, alpha_u8: a, tex: None }
                    }
                    ColorType::Vertex => {
                        let (r, m, a) = packed(0.0, 0.4, 1.0);
                        WbMat { base: [-1.0; 3], vertex: true, roughness: r, metallic: m, alpha_u8: a, tex: None }
                    }
                    ColorType::Material | ColorType::Texture => {
                        let (c, rough, metal) = match md.material {
                            Some(i) => s.materials.get(&i).copied().unwrap_or_else(|| import_view(&scene.materials()[i])),
                            // BKE_material_default_empty: grey 0.8, roughness 0.4.
                            None => ([0.8, 0.8, 0.8, 1.0], 0.4, 0.0),
                        };
                        let (r, m, a) = packed(metal, rough, c[3]);
                        let mut tex = None;
                        if ct == ColorType::Texture {
                            if let Some(i) = md.material {
                                // The Workbench image is the first texture node of the material (no node is active after the
                                // glTF import): the importer makes them in the order emission, base colour, metallic-roughness,
                                // normal, occlusion (sRGB for the first two, Non-Color for the others), then the extensions.
                                let slots = [("emissiveTexture", true), ("baseColorTexture", true), ("metallicRoughnessTexture", false), ("normalTexture", false), ("occlusionTexture", false)];
                                let found = slots.iter().find_map(|&(slot, srgb)| scene.material_image(i, slot).map(|v| (v, srgb, slot)));
                                if found.is_none() {
                                    let ext = scene.materials()[i].get("extensions").map(|e| e.to_string()).unwrap_or_default();
                                    if ext.contains("Texture\"") {
                                        return Err(unsupported("color_type 'TEXTURE' with only KHR_materials extension textures"));
                                    }
                                }
                                if let Some(((img, uvset), srgb, slot)) = found {
                                    if uvset != 0 {
                                        return Err(unsupported(&format!("a {slot} on a UV map other than the first")));
                                    }
                                    let t = *tex_map.entry(img).or_insert_with(|| {
                                        scene.data.images.get(img).and_then(|im| decode_cached(&im.bytes)).map(|tx| {
                                            g.textures.push(tx);
                                            g.textures.len() - 1
                                        })
                                    });
                                    tex = t.map(|t| (t, srgb));
                                }
                            }
                        }
                        WbMat { base: [c[0], c[1], c[2]], vertex: false, roughness: r, metallic: m, alpha_u8: a, tex }
                    }
                };
                if wm.alpha_u8 != 255 {
                    return Err(unsupported(&format!("transparent materials (object '{name}': alpha < 1 goes to the Workbench transparent pass)")));
                }
                g.mats.push(wm);
                let k = (g.mats.len() - 1) as u32;
                mat_map.insert(key, k);
                k
            };
            let nrm = md.attr("NORMAL");
            let cola = md.attr("COLOR_0");
            for f in 0..md.tri_count() {
                let t = md.tri(f);
                let p = t.map(|v| axes::gltf_to_zup(world.transform_point3(md.pos(v).as_dvec3())));
                let fnrm = (p[1] - p[0]).cross(p[2] - p[0]).normalize_or_zero();
                let n = match nrm {
                    Some(a) => t.map(|v| axes::gltf_to_zup(nm * a.vec3(v).as_dvec3())),
                    None => [fnrm; 3],
                };
                let col = match (cola, g.mats[mi as usize].vertex) {
                    (Some(a), true) => t.map(|v| {
                        let r = a.row(v);
                        Vec3::new(r[0], r.get(1).copied().unwrap_or(0.0), r.get(2).copied().unwrap_or(0.0))
                    }),
                    _ => [Vec3::ZERO; 3],
                };
                let uv = match (uva, g.mats[mi as usize].tex.is_some()) {
                    (Some(a), true) => t.map(|v| [a.row(v)[0], a.row(v)[1]]),
                    _ => [[0.0; 2]; 3],
                };
                g.tris.push(Tri { p, n, col, uv, mat: mi, obj: node as u32 + 1 });
            }
        }
    }
    Ok(g)
}

// ------------------------------------------------------------------------------------------------
// Lighting (workbench_world_light.bsl.hh)
// ------------------------------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct LightData {
    dir: Vec3,
    spec: Vec3,
    diff: Vec3,
    wrap: f32,
}

struct World {
    lights: [LightData; 4],
    ambient: Vec3,
    use_specular: bool,
}

fn world_data(s: &Settings, viewmat: &DMat4) -> World {
    // get_world_shading_rotation_matrix: R = V * rotZ(-rot_z); swap columns 1 and 2; negate column 2.
    let rot = if s.world_space {
        let v = DMat3::from_mat4(*viewmat);
        let r = v * DMat3::from_rotation_z(-(s.rotate_z as f64));
        Some(DMat3::from_cols(r.col(0), r.col(2), -r.col(1)))
    } else {
        None
    };
    let lights = s.studio.light.map(|sl| {
        if sl.flag != 0 {
            let v = DVec3::new(sl.vec[0] as f64, sl.vec[1] as f64, sl.vec[2] as f64);
            let d = match rot {
                Some(r) => (r * v).as_vec3(),
                None => v.as_vec3(),
            };
            LightData { dir: d, spec: Vec3::from(sl.spec), diff: Vec3::from(sl.col), wrap: sl.smooth }
        } else {
            LightData { dir: Vec3::X, spec: Vec3::ZERO, diff: Vec3::ZERO, wrap: 0.0 }
        }
    });
    World { lights, ambient: Vec3::from(s.studio.light_ambient), use_specular: s.use_specular }
}

fn fast_rcp(v: f32) -> f32 {
    f32::from_bits(0x7eef370bu32.wrapping_sub(v.to_bits()))
}

fn wrapped_lighting(nl: f32, w: f32) -> f32 {
    let w1 = w + 1.0;
    ((nl + w) * fast_rcp(w1 * w1)).clamp(0.0, 1.0)
}

fn mix3(a: Vec3, b: Vec3, t: f32) -> Vec3 {
    a * (1.0 - t) + b * t
}

fn get_world_lighting(w: &World, base: Vec3, roughness: f32, metallic: f32, n: Vec3, i: Vec3) -> Vec3 {
    let (mut specular_color, diffuse_color) = if w.use_specular {
        (mix3(Vec3::splat(0.05), base, metallic), mix3(base, Vec3::ZERO, metallic))
    } else {
        (Vec3::ZERO, base)
    };
    let mut specular_light = w.ambient;
    let mut diffuse_light = w.ambient;
    if w.use_specular {
        // R = -reflect(I, N) = -(I - 2 dot(N, I) N).
        let r = -(i - 2.0 * n.dot(i) * n);
        for l in &w.lights {
            let half_dir = (l.dir + i).normalize();
            let wrapped_nl = l.dir.dot(r);
            let spec_angle = half_dir.dot(n).clamp(0.0, 1.0);
            let spec_nl = l.dir.dot(n).clamp(0.0, 1.0);
            let gloss = (1.0 - roughness) * (1.0 - l.wrap);
            let shininess = (10.0 * gloss + 1.0).exp2();
            let normalization = shininess * 0.125 + 1.0;
            let mut spec_light = spec_angle.powf(shininess) * spec_nl * normalization;
            let wv = l.wrap * (1.0 - roughness) + roughness;
            let spec_env = wrapped_lighting(wrapped_nl, wv);
            let ww = l.wrap * l.wrap;
            spec_light = spec_light * (1.0 - ww) + spec_env * ww;
            specular_light += spec_light * l.spec;
        }
        let nv = n.dot(i).clamp(0.0, 1.0);
        let fresnel = (-8.35 * nv).exp2() * (1.0 - roughness);
        specular_color = mix3(specular_color, Vec3::ONE, fresnel);
    }
    specular_light *= specular_color;
    for l in &w.lights {
        let d = wrapped_lighting(l.dir.dot(n), l.wrap);
        diffuse_light += d * l.diff;
    }
    let spec_energy = specular_color.dot(Vec3::splat(0.33333));
    diffuse_light *= diffuse_color * (1.0 - spec_energy);
    diffuse_light + specular_light
}

// ------------------------------------------------------------------------------------------------
// Raster
// ------------------------------------------------------------------------------------------------

/// A clip space vertex with its attributes.
#[derive(Clone, Copy)]
struct CV {
    c: DVec4,
    n: Vec3,
    col: Vec3,
    uv: [f32; 2],
}

fn lerp_cv(a: &CV, b: &CV, t: f64) -> CV {
    let tf = t as f32;
    CV {
        c: a.c + (b.c - a.c) * t,
        n: a.n + (b.n - a.n) * tf,
        col: a.col + (b.col - a.col) * tf,
        uv: [a.uv[0] + (b.uv[0] - a.uv[0]) * tf, a.uv[1] + (b.uv[1] - a.uv[1]) * tf],
    }
}

/// Clip a polygon against `dot(plane, c) >= 0`.
fn clip_poly(poly: Vec<CV>, plane: DVec4) -> Vec<CV> {
    let mut out = Vec::with_capacity(poly.len() + 2);
    for i in 0..poly.len() {
        let a = &poly[i];
        let b = &poly[(i + 1) % poly.len()];
        let (da, db) = (plane.dot(a.c), plane.dot(b.c));
        if da >= 0.0 {
            out.push(*a);
        }
        if (da >= 0.0) != (db >= 0.0) {
            out.push(lerp_cv(a, b, da / (da - db)));
        }
    }
    out
}

/// The sub-pixel precision of the GPU rasterizer (8 bits).
const SUBPIXEL: f64 = 256.0;

/// A screen triangle: window positions (x right, y down, pixels), depth 0..1, 1/w, attributes / w.
struct STri {
    p: [DVec2; 3],
    /// The window positions on the 1/256 pixel grid of the GPU rasterizer (y down).
    q: [[i64; 2]; 3],
    z: [f64; 3],
    iw: [f64; 3],
    n: [Vec3; 3],
    col: [Vec3; 3],
    uv: [[f32; 2]; 3],
    front: bool,
    mat: u32,
    obj: u32,
}

/// The G-buffer of one sample: depth, the decoded normal (view space), the material colour and data.
struct GBuf {
    depth: Vec<f32>,
    normal: Vec<Vec3>,
    color: Vec<Vec3>,
    rm: Vec<[f32; 2]>,
    obj: Vec<u32>,
}

/// Sphere map normal encode (RG16F) and decode (`normal_encode`, `normal_decode`).
fn normal_store(front: bool, n: Vec3) -> Vec3 {
    let n = if front { n } else { -n }.normalize();
    let p = (n.z * 8.0 + 8.0).sqrt();
    let ex = f16_round((n.x / p + 0.5).clamp(0.0, 1.0));
    let ey = f16_round((n.y / p + 0.5).clamp(0.0, 1.0));
    let (fx, fy) = (ex * 4.0 - 2.0, ey * 4.0 - 2.0);
    let f = fx * fx + fy * fy;
    let g = (1.0 - f / 4.0).sqrt();
    Vec3::new(fx * g, fy * g, 1.0 - f / 2.0)
}

/// `float_pair_encode` then `float_pair_decode` (roughness 5 bits, metallic 3 bits).
fn float_pair(roughness: f32, metallic: f32) -> [f32; 2] {
    let iv1 = (roughness * 31.0) as i32;
    let iv2 = ((metallic * 7.0) as i32) << 5;
    let idata = iv1 | iv2;
    [(idata & 0x1F) as f32 * (1.0 / 31.0), (idata >> 5) as f32 * (1.0 / 7.0)]
}

#[allow(clippy::too_many_arguments)]
fn raster_band(tris: &[STri], ids: &[u32], g: &Geometry, w: usize, y0: usize, y1: usize, cull: bool, out: &mut GBuf) {
    for &k in ids {
        let t = &tris[k as usize];
        if cull && !t.front {
            continue;
        }
        let (a, b, c) = (t.p[0], t.p[1], t.p[2]);
        let qv = t.q;
        let area = (qv[1][0] - qv[0][0]) * (qv[2][1] - qv[0][1]) - (qv[1][1] - qv[0][1]) * (qv[2][0] - qv[0][0]);
        let lo = a.min(b).min(c);
        let hi = a.max(b).max(c);
        let xs = (lo.x - 0.5).ceil().max(0.0) as i64;
        let xe = ((hi.x - 0.5).floor()).min(w as f64 - 1.0) as i64;
        let ys = ((lo.y - 0.5).ceil().max(y0 as f64)) as i64;
        let ye = ((hi.y - 0.5).floor()).min(y1 as f64 - 1.0) as i64;
        if xs > xe || ys > ye {
            continue;
        }
        let inv = 1.0 / area as f64;
        // Edge e_i is the edge opposite to vertex i, as exact integer edge functions on the sub-pixel grid.
        let edges = [(qv[1], qv[2]), (qv[2], qv[0]), (qv[0], qv[1])];
        // Top-left rule: a sample exactly on an edge is in the triangle only for a top or a left edge.
        let owns = edges.map(|(p, q)| {
            let (mut dx, mut dy) = (q[0] - p[0], q[1] - p[1]);
            if area < 0 {
                (dx, dy) = (-dx, -dy);
            }
            (dy == 0 && dx > 0) || dy < 0
        });
        let mat = &g.mats[t.mat as usize];
        let half = SUBPIXEL as i64 / 2;
        for y in ys..=ye {
            for x in xs..=xe {
                let sq = [x * SUBPIXEL as i64 + half, y * SUBPIXEL as i64 + half];
                let mut bc = [0.0f64; 3];
                let mut inside = true;
                for (e, &(p0, p1)) in edges.iter().enumerate() {
                    let ev = (p1[0] - p0[0]) * (sq[1] - p0[1]) - (p1[1] - p0[1]) * (sq[0] - p0[0]);
                    let ev = if area < 0 { -ev } else { ev };
                    if ev < 0 || (ev == 0 && !owns[e]) {
                        inside = false;
                        break;
                    }
                    bc[e] = ev as f64 * inv.abs();
                }
                if !inside {
                    continue;
                }
                let z = (t.z[0] * bc[0] + t.z[1] * bc[1] + t.z[2] * bc[2]) as f32;
                let i = (y as usize - y0) * w + x as usize;
                if !(z <= out.depth[i]) {
                    continue;
                }
                // Perspective-correct attributes.
                let pw = [bc[0] * t.iw[0], bc[1] * t.iw[1], bc[2] * t.iw[2]];
                let s = pw[0] + pw[1] + pw[2];
                let wts = [(pw[0] / s) as f32, (pw[1] / s) as f32, (pw[2] / s) as f32];
                let base = if mat.vertex {
                    t.col[0] * wts[0] + t.col[1] * wts[1] + t.col[2] * wts[2]
                } else if let Some(ti) = mat.tex {
                    let uv = [
                        t.uv[0][0] * wts[0] + t.uv[1][0] * wts[1] + t.uv[2][0] * wts[2],
                        t.uv[0][1] * wts[0] + t.uv[1][1] * wts[1] + t.uv[2][1] * wts[2],
                    ];
                    let c: Vec4 = g.textures[ti.0].sample(uv, ti.1);
                    // image_color: straight alpha; the alpha cutoff 0.1 discards the fragment.
                    if c.w < 0.1 {
                        continue;
                    }
                    c.truncate()
                } else {
                    Vec3::from(mat.base)
                };
                let n = t.n[0] * wts[0] + t.n[1] * wts[1] + t.n[2] * wts[2];
                out.depth[i] = z;
                out.normal[i] = normal_store(t.front, n);
                out.color[i] = Vec3::new(f16_round(base.x), f16_round(base.y), f16_round(base.z));
                out.rm[i] = float_pair(mat.roughness, mat.metallic);
                out.obj[i] = t.obj;
            }
        }
    }
}

impl GBuf {
    fn new(n: usize) -> GBuf {
        GBuf { depth: vec![1.0; n], normal: vec![Vec3::Z; n], color: vec![Vec3::ZERO; n], rm: vec![[0.0; 2]; n], obj: vec![0; n] }
    }
}

// ------------------------------------------------------------------------------------------------
// Cavity (workbench_effect_cavity.cc, workbench_cavity.bsl.hh, workbench_curvature.bsl.hh)
// ------------------------------------------------------------------------------------------------

/// `eevee::lut::blue_noise[64][64]`, channels 0 and 1 (f32 little endian, row y then column x).
static BLUE_NOISE_RG: &[u8] = include_bytes!("workbench_data/blue_noise_64x64_rg.f32");

/// The `max_samples_` of `CavityEffect`.
const CAVITY_MAX_SAMPLES: usize = 512;

/// `BLI_hammersley_1d`: the radical inverse in base 2.
fn radical_inverse(n: u32) -> f64 {
    n.reverse_bits() as f64 * 2.328_306_436_538_696_3e-10
}

/// The uniform values and the textures of the cavity for one render.
struct CavityRes {
    cfg: Cavity,
    ssao_samples: usize,
    max_iter: usize,
    /// `cavity_samples` (x, y: direction; z: distance from the disk centre).
    samples: Vec<[f32; 3]>,
    /// `jitter_tx` (RGBA16F, 64 x 64, row = GL y).
    jitter: Vec<[f32; 4]>,
    curvature_ridge: f32,
    curvature_valley: f32,
}

impl CavityRes {
    fn new(cfg: Cavity, samples_len: usize) -> CavityRes {
        let ssao = cfg.ssao_samples;
        let sample_count = (samples_len * ssao).min(CAVITY_MAX_SAMPLES);
        let max_iter = (sample_count / ssao).max(1);
        // load_samples_buf
        let iteration_samples_inv = 1.0f32 / ssao as f32;
        let samples = (0..sample_count)
            .map(|i| {
                let it_add = (i / ssao) as f32 * 0.499f32;
                let r = ((i as f32 + 0.5 + it_add) * iteration_samples_inv) % 1.0;
                let dphi = radical_inverse(i as u32);
                let phi = ((dphi as f32 * 2.0f32) as f64 * std::f64::consts::PI + it_add as f64) as f32;
                [phi.cos(), phi.sin(), r]
            })
            .collect();
        // load_jitter_tx
        let total_samples_inv = 1.0f32 / sample_count as f32;
        let jitter = (0..64 * 64)
            .map(|k| {
                let rd = |c: usize| f32::from_le_bytes(BLUE_NOISE_RG[(k * 2 + c) * 4..(k * 2 + c) * 4 + 4].try_into().unwrap());
                let phi = ((rd(0) * 2.0f32) as f64 * std::f64::consts::PI) as f32;
                let bn = (rd(1) - 0.5).clamp(-0.499, 0.499);
                [phi.cos(), phi.sin(), bn * total_samples_inv, rd(1)].map(f16_round)
            })
            .collect();
        let sq = |v: f32| v * v;
        CavityRes {
            cfg,
            ssao_samples: ssao,
            max_iter,
            samples,
            jitter,
            curvature_ridge: 0.5 / sq(cfg.curvature_ridge_factor).max(1e-4),
            curvature_valley: 0.7 / sq(cfg.curvature_valley_factor).max(1e-4),
        }
    }
}

/// `drw_point_screen_to_view` with the inverse projection of the sample.
fn screen_to_view(wininv: &glam::Mat4, uv: glam::Vec2, depth: f32) -> Vec3 {
    let v = *wininv * Vec4::new(uv.x * 2.0 - 1.0, uv.y * 2.0 - 1.0, depth * 2.0 - 1.0, 1.0);
    v.truncate() / v.w
}

/// `cavity_compute` for the pixel (x, y) (y down); the G-buffer is the full frame.
#[allow(clippy::too_many_arguments)]
fn cavity_compute(c: &CavityRes, range: (usize, usize), gb: &GBuf, w: usize, h: usize, x: usize, y: usize, winmat: &glam::Mat4, wininv: &glam::Mat4) -> (f32, f32) {
    let i = y * w + x;
    let depth = gb.depth[i];
    if depth == 1.0 || depth == 0.0 {
        return (0.0, 0.0);
    }
    let y_gl = h - 1 - y;
    let screenco = glam::Vec2::new((x as f32 + 0.5) / w as f32, (y_gl as f32 + 0.5) / h as f32);
    let position = screen_to_view(wininv, screenco, depth);
    let normal = gb.normal[i];
    let noise = c.jitter[(y_gl % 64) * 64 + x % 64];
    let homcoord = winmat.z_axis.w * position.z + winmat.w_axis.w;
    let offset = glam::Vec2::new(winmat.x_axis.x * c.cfg.distance / homcoord, winmat.y_axis.y * c.cfg.distance / homcoord) * 0.5;
    let rot_x = glam::Vec2::new(noise[0], noise[1]);
    let rot_y = glam::Vec2::new(-rot_x.y, rot_x.x);
    let (mut cavities, mut edges) = (0.0f32, 0.0f32);
    for sc in &c.samples[range.0..range.1.min(CAVITY_MAX_SAMPLES)] {
        let d = glam::Vec2::new(sc[0], sc[1]);
        let dir_jittered = glam::Vec2::new(d.dot(rot_x), d.dot(rot_y)) * (sc[2] + noise[2]);
        let uv = screenco + dir_jittered * offset;
        if (uv.x - 0.5).abs() > 0.5 || (uv.y - 0.5).abs() > 0.5 {
            continue;
        }
        // Nearest texel, clamp to edge.
        let tx = ((uv.x * w as f32).floor() as usize).min(w - 1);
        let ty = ((uv.y * h as f32).floor() as usize).min(h - 1);
        let mut s_depth = gb.depth[(h - 1 - ty) * w + tx];
        let is_background = s_depth == 1.0;
        if is_background {
            s_depth = depth;
        }
        let mut s_pos = screen_to_view(wininv, uv, s_depth);
        if is_background {
            s_pos.z -= c.cfg.distance;
        }
        let dir = s_pos - position;
        let len = dir.length();
        let f_cavities = dir.dot(normal);
        let f_edge = -f_cavities;
        let f_bias = 0.05 * len + 0.0001;
        let attenuation = 1.0 / (len * (1.0 + len * len * c.cfg.attenuation));
        if f_cavities > -f_bias {
            cavities += f_cavities * attenuation;
        }
        if f_edge > f_bias {
            edges += f_edge * attenuation;
        }
    }
    let count_inv = 1.0 / (range.1 - range.0) as f32;
    cavities *= count_inv;
    edges *= count_inv;
    ((cavities * c.cfg.valley_factor).clamp(0.0, 1.0), edges * c.cfg.ridge_factor)
}

fn curvature_soft_clamp(curvature: f32, control: f32) -> f32 {
    if curvature < 0.5 / control {
        return curvature * (1.0 - curvature * control);
    }
    0.25 / control
}

/// `curvature_compute` for the pixel (x, y) (y down; up is the row above).
fn curvature_compute(c: &CavityRes, gb: &GBuf, w: usize, h: usize, x: usize, y: usize) -> f32 {
    let at = |dx: i64, dy: i64| ((y as i64 + dy).clamp(0, h as i64 - 1) as usize) * w + (x as i64 + dx).clamp(0, w as i64 - 1) as usize;
    let (up, down, right, left) = (at(0, -1), at(0, 1), at(1, 0), at(-1, 0));
    let (ou, od, or, ol) = (gb.obj[up], gb.obj[down], gb.obj[right], gb.obj[left]);
    if ou != od || or != ol {
        return 0.0;
    }
    if ou == or && or == 0 {
        return 0.0;
    }
    let normal_diff = (gb.normal[up].y - gb.normal[down].y) + (gb.normal[right].x - gb.normal[left].x);
    if normal_diff < 0.0 {
        -2.0 * curvature_soft_clamp(-normal_diff, c.curvature_valley)
    } else {
        2.0 * curvature_soft_clamp(normal_diff, c.curvature_ridge)
    }
}

// ------------------------------------------------------------------------------------------------
// Engine
// ------------------------------------------------------------------------------------------------

/// The jittered projection of `window_translate_m4` for a sample offset `o` (in [-1, 1]).
fn jittered_winmat(cam: &Camera, winmat: DMat4, o: [f32; 2], w: usize, h: usize) -> DMat4 {
    let (x, y) = (o[0] as f64 / w as f64, o[1] as f64 / h as f64);
    let mut m = winmat;
    if cam.kind == CameraType::Persp {
        // len1 * winmat[0][0] with len1 = 1 / |persmat row 0 (xyz)|, persmat = winmat * viewmat (orthonormal).
        let (w00, w20, w11, w21) = (m.x_axis.x, m.z_axis.x, m.y_axis.y, m.z_axis.y);
        let fx = w00 / (w00 * w00 + w20 * w20).sqrt();
        let fy = w11 / (w11 * w11 + w21 * w21).sqrt();
        m.z_axis.x -= fx * x;
        m.z_axis.y -= fy * y;
    } else {
        m.w_axis.x += x;
        m.w_axis.y += y;
    }
    m
}

/// Render one frame (the engine function of the table).
pub fn render_engine(scene: &Scene, cam: &Camera, st: &RenderSettings) -> Result<ImageF32> {
    let s = Settings::from_render(st)?;
    let g = collect(scene, &s)?;
    render_collected(&g, &s, cam, st)
}

fn render_collected(g: &Geometry, s: &Settings, cam: &Camera, st: &RenderSettings) -> Result<ImageF32> {
    let (w, h) = st.size();
    let viewmat = cam.view_matrix();
    let winmat = cam.winmat(w, h, st.pixel_aspect_x, st.pixel_aspect_y);
    let world = world_data(&s, &viewmat);
    let vrot = DMat3::from_mat4(viewmat);
    let viewmat_f = viewmat.as_mat4();
    // Vertex stage once: view-space normals in the 10-bit format, view positions.
    let views: Vec<([DVec4; 3], [Vec3; 3])> = g
        .tris
        .iter()
        .map(|t| {
            // The vertex shader works in f32.
            let pv = t.p.map(|p| (viewmat_f * p.as_vec3().extend(1.0)).as_dvec4());
            let nv = t.n.map(|n| {
                let v = (vrot * n).normalize_or_zero().as_vec3();
                Vec3::new(i10(v.x), i10(v.y), i10(v.z))
            });
            (pv, nv)
        })
        .collect();
    let samples = if s.draw_aa { taa_samples(s.samples) } else { vec![[0.0, 0.0]] };
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1).clamp(1, 8);
    let band_h = (h / (threads * 4)).max(16);
    let nbands = h.div_ceil(band_h);
    let n_px = w * h;
    // The RGBA16F clear of the colour target (`GPU_framebuffer_multi_clear`): round toward zero.
    let bg = Vec4::from(s.background.map(f16_rtz));
    let mut accum = vec![Vec4::ZERO; n_px];
    let mut weight_accum = 0.0f32;
    let mut last_color: Vec<Vec4> = Vec::new();
    let cav = s.cavity.map(|c| CavityRes::new(c, samples.len()));
    for (si, &o) in samples.iter().enumerate() {
        let wm = if s.draw_aa { jittered_winmat(cam, winmat, o, w, h) } else { winmat };
        let inv_wm = wm.inverse();
        let wm_f = wm.as_mat4();
        // Clip and project.
        let mut stris: Vec<STri> = Vec::with_capacity(g.tris.len());
        for (t, (pv, nv)) in g.tris.iter().zip(&views) {
            let cv: Vec<CV> = (0..3).map(|k| CV { c: (wm_f * pv[k].as_vec4()).as_dvec4(), n: nv[k], col: t.col[k], uv: t.uv[k] }).collect();
            let inside = |c: &DVec4| c.z >= -c.w && c.z <= c.w;
            let poly = if cv.iter().all(|v| inside(&v.c)) {
                cv
            } else {
                let p = clip_poly(cv, DVec4::new(0.0, 0.0, 1.0, 1.0));
                if p.len() < 3 {
                    continue;
                }
                let p = clip_poly(p, DVec4::new(0.0, 0.0, -1.0, 1.0));
                if p.len() < 3 {
                    continue;
                }
                p
            };
            let sv: Vec<([i64; 2], f64, f64, &CV)> = poly
                .iter()
                .map(|v| {
                    let iw = 1.0 / v.c.w;
                    let ndc = v.c.truncate() * iw;
                    // The viewport transform in f32, then the 8 sub-pixel bits of the GPU rasterizer.
                    let (hw, hh) = (w as f32 * 0.5, h as f32 * 0.5);
                    let xw = (ndc.x as f32).mul_add(hw, hw);
                    let yw = (ndc.y as f32).mul_add(hh, hh);
                    let qx = (xw as f64 * SUBPIXEL).round_ties_even() as i64;
                    let qy = (h as i64) * SUBPIXEL as i64 - (yw as f64 * SUBPIXEL).round_ties_even() as i64;
                    ([qx, qy], ndc.z * 0.5 + 0.5, iw, v)
                })
                .collect();
            for k in 1..sv.len() - 1 {
                let tri = [&sv[0], &sv[k], &sv[k + 1]];
                let q = tri.map(|v| v.0);
                let p = q.map(|v| DVec2::new(v[0] as f64, v[1] as f64) / SUBPIXEL);
                // Front face: counter-clockwise with y up = negative area with y down.
                let area_down = (q[1][0] - q[0][0]) * (q[2][1] - q[0][1]) - (q[1][1] - q[0][1]) * (q[2][0] - q[0][0]);
                if area_down == 0 {
                    continue;
                }
                stris.push(STri {
                    p,
                    q,
                    z: tri.map(|v| v.1),
                    iw: tri.map(|v| v.2),
                    n: tri.map(|v| v.3.n),
                    col: tri.map(|v| v.3.col),
                    uv: tri.map(|v| v.3.uv),
                    front: area_down < 0,
                    mat: t.mat,
                    obj: t.obj,
                });
            }
        }
        let mut bins: Vec<Vec<u32>> = vec![Vec::new(); nbands];
        for (k, t) in stris.iter().enumerate() {
            let ylo = (t.p[0].y.min(t.p[1].y).min(t.p[2].y) - 0.5).ceil().max(0.0);
            let yhi = (t.p[0].y.max(t.p[1].y).max(t.p[2].y) - 0.5).floor();
            if !(ylo <= yhi) || yhi < 0.0 || ylo >= h as f64 {
                continue;
            }
            let (ylo, yhi) = (ylo as usize, (yhi as usize).min(h - 1));
            for bin in bins.iter_mut().take(yhi / band_h + 1).skip(ylo / band_h) {
                bin.push(k as u32);
            }
        }
        // Raster band by band in parallel, then join the bands into the full-frame G-buffer.
        let mut bands: Vec<(usize, GBuf)> = Vec::with_capacity(nbands);
        {
            let jobs = std::sync::Mutex::new((0..nbands).collect::<Vec<usize>>());
            let done = std::sync::Mutex::new(&mut bands);
            let (stris, bins, g, s) = (&stris, &bins, &g, &s);
            std::thread::scope(|sc| {
                for _ in 0..threads {
                    sc.spawn(|| loop {
                        let job = jobs.lock().unwrap().pop();
                        let Some(bi) = job else { break };
                        let y0 = bi * band_h;
                        let y1 = (y0 + band_h).min(h);
                        let mut gb = GBuf::new((y1 - y0) * w);
                        raster_band(stris, &bins[bi], g, w, y0, y1, s.backface_culling, &mut gb);
                        done.lock().unwrap().push((bi, gb));
                    });
                }
            });
        }
        bands.sort_by_key(|b| b.0);
        let mut gb = GBuf::new(0);
        for (_, b) in bands {
            gb.depth.extend(b.depth);
            gb.normal.extend(b.normal);
            gb.color.extend(b.color);
            gb.rm.extend(b.rm);
            gb.obj.extend(b.obj);
        }
        // The cavity values of this sample (`CavityEffect::init`).
        let cav_sample = cav.as_ref().map(|c| {
            let sample = si % c.max_iter;
            (c.ssao_samples * sample, c.ssao_samples * (sample + 1))
        });
        let wm_inv_f = inv_wm.as_mat4();
        // Resolve (the deferred composite pass), band by band in parallel.
        let mut color = vec![Vec4::ZERO; n_px];
        {
            let jobs: std::sync::Mutex<Vec<(usize, &mut [Vec4])>> = std::sync::Mutex::new(color.chunks_mut(band_h * w).enumerate().collect());
            let (gb, world, s, cav, wm_f) = (&gb, &world, &s, &cav, &wm_f);
            std::thread::scope(|sc| {
                for _ in 0..threads {
                    sc.spawn(|| loop {
                        let job = jobs.lock().unwrap().pop();
                        let Some((bi, out)) = job else { break };
                        let y0 = bi * band_h;
                        for (k, px) in out.iter_mut().enumerate() {
                            let i = y0 * w + k;
                            if gb.depth[i] == 1.0 {
                                *px = bg;
                                continue;
                            }
                            let (x, y) = (i % w, i / w);
                            let mut rgb = match s.lighting {
                                Lighting::Flat => gb.color[i],
                                Lighting::Studio => {
                                    let incident = if cam.kind == CameraType::Persp {
                                        // drw_point_screen_to_view(uv, 0.5), then normalize(-P).
                                        let ndc = DVec4::new((x as f64 + 0.5) / w as f64 * 2.0 - 1.0, (h as f64 - y as f64 - 0.5) / h as f64 * 2.0 - 1.0, 0.0, 1.0);
                                        let pv = inv_wm * ndc;
                                        (-(pv.truncate() / pv.w)).normalize().as_vec3()
                                    } else {
                                        Vec3::Z
                                    };
                                    get_world_lighting(world, gb.color[i], gb.rm[i][0], gb.rm[i][1], gb.normal[i], incident)
                                }
                            };
                            if let (Some(c), Some(range)) = (cav, cav_sample) {
                                let (cavities, edges) = if c.cfg.ssao { cavity_compute(c, range, gb, w, h, x, y, wm_f, &wm_inv_f) } else { (0.0, 0.0) };
                                let curvature = if c.cfg.curvature { curvature_compute(c, gb, w, h, x, y) } else { 0.0 };
                                rgb *= ((1.0 - cavities) * (1.0 + edges) * (1.0 + curvature)).clamp(0.0, 4.0);
                            }
                            *px = Vec4::new(f16_round(rgb.x), f16_round(rgb.y), f16_round(rgb.z), 1.0);
                        }
                    });
                }
            });
        }
        if !s.draw_aa {
            last_color = color;
            break;
        }
        // TAA accumulation (log2 space, 3x3 neighbours, clamp to edge; y of the weights goes up).
        let (wts, wsum) = taa_weights(o);
        let first = si == 0;
        for y in 0..h {
            for x in 0..w {
                let mut acc = Vec4::ZERO;
                let mut k = 0;
                for dx in -1i64..=1 {
                    for dy in -1i64..=1 {
                        let nx = (x as i64 + dx).clamp(0, w as i64 - 1) as usize;
                        let ny = (y as i64 - dy).clamp(0, h as i64 - 1) as usize;
                        let c = color[ny * w + nx].clamp(Vec4::ZERO, Vec4::splat(1e10));
                        let c = Vec4::new((c.x + 1.0).log2(), (c.y + 1.0).log2(), (c.z + 1.0).log2(), c.w);
                        acc += c * wts[k];
                        k += 1;
                    }
                }
                let a = &mut accum[y * w + x];
                // The shader output goes into the RGBA16F target with round toward zero; the blend sum rounds to
                // nearest. Reference: Blender on NVIDIA RTX 5080, OpenGL, driver 615.71.09. Mesa llvmpipe can be
                // one 8-bit code different with AA on and dither 1 (docs/ported/render_workbench.md).
                let acc = acc.to_array().map(f16_rtz);
                *a = if first {
                    Vec4::from(acc)
                } else {
                    let s = (*a + Vec4::from(acc)).to_array().map(f16_round);
                    Vec4::from(s)
                };
            }
        }
        weight_accum += wsum;
    }
    let px: Vec<[f32; 4]> = if s.draw_aa {
        accum
            .iter()
            .map(|a| {
                let o = *a / weight_accum;
                let mut c = [o.x.exp2() - 1.0, o.y.exp2() - 1.0, o.z.exp2() - 1.0, o.w];
                if c[3] > 0.999 {
                    c[3] = 1.0;
                }
                // The resolve shader output into the RGBA16F colour target: round toward zero.
                c.map(f16_rtz)
            })
            .collect()
    } else {
        last_color.iter().map(|c| c.to_array()).collect()
    };
    Ok(ImageF32 { w, h, px })
}

// ------------------------------------------------------------------------------------------------
// The op `render_workbench`
// ------------------------------------------------------------------------------------------------

/// The values of the op `render_workbench`.
pub struct OpRender<'a> {
    pub view: &'a str,
    pub width: usize,
    pub height: usize,
    /// Object glob; the other objects are hidden (`hide_render`).
    pub objects: &'a str,
    /// None = transparent (`film_transparent`); else the background as a display colour 0..1.
    pub background: Option<[f32; 3]>,
    /// The `scene.display.shading` values (Blender names), the `camera` and `render_aa` op values,
    /// `matcap_ssao_distance`, `matcap_ssao_attenuation`, `matcap_ssao_samples`.
    pub workbench: &'a Value,
}

fn vec3_of(v: &Value, what: &str) -> Result<DVec3> {
    match v.as_array() {
        Some(a) if a.len() == 3 && a.iter().all(|x| x.is_number()) => Ok(DVec3::new(a[0].as_f64().unwrap(), a[1].as_f64().unwrap(), a[2].as_f64().unwrap())),
        _ => Err(Error::msg(format!("op 'render_workbench': camera.{what} must be [x,y,z]; got {v}"))),
    }
}

/// The camera of the op: `workbench.camera`, or (when it is not given) an ORTHO camera fitted to the geometry
/// from `view`, with the margin of the preview engine (90 % of the frame).
fn op_camera(o: &OpRender, g: &Geometry) -> Result<Camera> {
    let c = o.workbench.get("camera").unwrap_or(&Value::Null);
    if c.is_null() {
        let (right, up, fwd) = super::view_basis(o.view)?;
        let mut lo = DVec2::splat(f64::INFINITY);
        let mut hi = DVec2::splat(f64::NEG_INFINITY);
        let (mut dlo, mut dhi) = (f64::INFINITY, f64::NEG_INFINITY);
        for t in &g.tris {
            for p in &t.p {
                let q = DVec2::new(p.dot(right), p.dot(up));
                lo = lo.min(q);
                hi = hi.max(q);
                dlo = dlo.min(p.dot(fwd));
                dhi = dhi.max(p.dot(fwd));
            }
        }
        if g.tris.is_empty() {
            (lo, hi, dlo, dhi) = (DVec2::splat(-1.0), DVec2::splat(1.0), -1.0, 1.0);
        }
        let ext = (hi - lo).max(DVec2::splat(1e-6));
        let px_per_m = (o.width as f64 / ext.x).min(o.height as f64 / ext.y) * 0.9;
        let mut cam = Camera::fitted_ortho(right, up, fwd, (lo + hi) * 0.5, px_per_m, o.width, o.height, 1.0 - dlo);
        cam.clip_start = 0.0;
        cam.clip_end = dhi - dlo + 2.0;
        return Ok(cam);
    }
    let Some(m) = c.as_object() else {
        return Err(Error::msg(format!("op 'render_workbench': camera must be an object; got {c}")));
    };
    const KEYS: &[&str] = &["type", "location", "look_at", "up", "rotation_deg", "lens_mm", "fov_deg", "ortho_scale_m", "sensor_fit", "sensor_width_mm", "sensor_height_mm", "shift_x", "shift_y", "clip_start", "clip_end"];
    if let Some(k) = m.keys().find(|k| !KEYS.contains(&k.as_str())) {
        return Err(Error::msg(format!("op 'render_workbench': unknown camera key '{k}'. Valid: {}", KEYS.join(", "))));
    }
    let num = |k: &str, d: f64| -> Result<f64> {
        match m.get(k) {
            None => Ok(d),
            Some(v) => v.as_f64().ok_or_else(|| Error::msg(format!("op 'render_workbench': camera.{k} must be a number; got {v}"))),
        }
    };
    let d = Camera::default();
    let kind = match m.get("type").and_then(|v| v.as_str()).unwrap_or("PERSP") {
        "PERSP" => CameraType::Persp,
        "ORTHO" => CameraType::Ortho,
        t => return Err(Error::msg(format!("op 'render_workbench': camera.type '{t}' (PERSP, ORTHO)"))),
    };
    let sensor_fit = match m.get("sensor_fit").and_then(|v| v.as_str()).unwrap_or("AUTO") {
        "AUTO" => super::camera::SensorFit::Auto,
        "HORIZONTAL" => super::camera::SensorFit::Horizontal,
        "VERTICAL" => super::camera::SensorFit::Vertical,
        t => return Err(Error::msg(format!("op 'render_workbench': camera.sensor_fit '{t}' (AUTO, HORIZONTAL, VERTICAL)"))),
    };
    let loc = vec3_of(m.get("location").ok_or_else(|| Error::msg("op 'render_workbench': camera needs 'location' [x,y,z]"))?, "location")?;
    let world = match (m.get("look_at"), m.get("rotation_deg")) {
        (Some(_), Some(_)) => return Err(Error::msg("op 'render_workbench': camera takes 'look_at' or 'rotation_deg', not both")),
        (Some(t), None) => {
            let up = match m.get("up") {
                Some(u) => vec3_of(u, "up")?,
                None => DVec3::Z,
            };
            Camera::look_at(loc, vec3_of(t, "look_at")?, up)
        }
        (None, Some(r)) => {
            // Blender XYZ Euler (degrees): R = Rz * Ry * Rx.
            let r = vec3_of(r, "rotation_deg")?;
            let q = glam::DQuat::from_euler(glam::EulerRot::ZYX, r.z.to_radians(), r.y.to_radians(), r.x.to_radians());
            DMat4::from_rotation_translation(q, loc)
        }
        (None, None) => return Err(Error::msg("op 'render_workbench': camera needs 'look_at' [x,y,z] or 'rotation_deg' [x,y,z]")),
    };
    let sensor_width_mm = num("sensor_width_mm", d.sensor_width_mm)?;
    let mut cam = Camera {
        kind,
        world,
        lens_mm: num("lens_mm", d.lens_mm)?,
        sensor_width_mm,
        sensor_height_mm: num("sensor_height_mm", d.sensor_height_mm)?,
        sensor_fit,
        ortho_scale_m: num("ortho_scale_m", d.ortho_scale_m)?,
        shift_x: num("shift_x", 0.0)?,
        shift_y: num("shift_y", 0.0)?,
        clip_start: num("clip_start", d.clip_start)?,
        clip_end: num("clip_end", d.clip_end)?,
    };
    if let Some(f) = m.get("fov_deg") {
        if m.contains_key("lens_mm") {
            return Err(Error::msg("op 'render_workbench': camera takes 'lens_mm' or 'fov_deg', not both"));
        }
        // Blender `Camera.angle`: the field of view along the sensor size of the fit.
        let f = f.as_f64().filter(|f| *f > 0.0 && *f < 180.0).ok_or_else(|| Error::msg(format!("op 'render_workbench': camera.fov_deg must be in (0, 180); got {f}")))?;
        cam.lens_mm = cam.sensor_size() / 2.0 / (f.to_radians() / 2.0).tan();
    }
    if !(cam.lens_mm > 0.0 && cam.ortho_scale_m > 0.0 && cam.clip_end > cam.clip_start && cam.clip_start >= 0.0) {
        return Err(Error::msg("op 'render_workbench': camera needs lens_mm > 0, ortho_scale_m > 0 and 0 <= clip_start < clip_end"));
    }
    Ok(cam)
}

fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
}

/// The op `render_workbench`: the frame as 8-bit sRGB (the Standard view transform), RGBA when
/// the background is transparent (straight alpha), and the info JSON.
pub fn op_render(scene: &Scene, o: &OpRender) -> Result<(super::Image8, Value)> {
    let wb = o.workbench;
    if !(wb.is_object() || wb.is_null()) {
        return Err(Error::msg(format!("op 'render_workbench': shading must be an object; got {wb}")));
    }
    let mut shading = serde_json::Map::new();
    let mut extra_wb = serde_json::Map::new();
    if let Some(m) = wb.as_object() {
        for (k, v) in m {
            match k.as_str() {
                "camera" => {}
                "render_aa" => {
                    extra_wb.insert("render_aa".into(), Value::String(v.as_str().map(String::from).unwrap_or_else(|| v.to_string())));
                }
                "matcap_ssao_distance" => {
                    extra_wb.insert("ssao_distance".into(), v.clone());
                }
                "matcap_ssao_attenuation" => {
                    extra_wb.insert("ssao_attenuation".into(), v.clone());
                }
                "matcap_ssao_samples" => {
                    extra_wb.insert("ssao_samples".into(), v.clone());
                }
                "light" | "color_type" | "single_color" | "studio_light" | "show_specular_highlight" | "use_world_space_lighting" | "studiolight_rotate_z" | "show_backface_culling" | "show_cavity" | "cavity_type" | "cavity_ridge_factor" | "cavity_valley_factor" | "curvature_ridge_factor" | "curvature_valley_factor" | "show_shadows" | "show_object_outline" | "show_xray" | "use_dof" => {
                    shading.insert(k.clone(), v.clone());
                }
                _ => return Err(Error::msg(format!("op 'render_workbench': unknown shading key '{k}'. Valid: light, color_type, single_color, studio_light, show_specular_highlight, use_world_space_lighting, studiolight_rotate_z, show_backface_culling, show_cavity, cavity_type, cavity_ridge_factor, cavity_valley_factor, curvature_ridge_factor, curvature_valley_factor, matcap_ssao_distance, matcap_ssao_attenuation, matcap_ssao_samples"))),
            }
        }
    }
    if let Some(r) = shading.get_mut("studiolight_rotate_z") {
        // The op takes degrees; Blender stores radians.
        let deg = r.as_f64().ok_or_else(|| Error::msg("op 'render_workbench': shading.studiolight_rotate_z must be a number (degrees)"))?;
        *r = serde_json::json!(deg.to_radians());
    }
    if let Some(bg) = o.background {
        shading.insert("background_type".into(), Value::from("VIEWPORT"));
        shading.insert("background_color".into(), serde_json::json!(bg.map(srgb_to_linear)));
    }
    let shown: Vec<usize> = if scene.instances().is_empty() { Vec::new() } else { scene.select_objects(o.objects)? };
    let hidden: Vec<Value> = (0..scene.nodes().len()).filter(|n| !shown.contains(n)).map(|n| Value::String(scene.node_name(n))).collect();
    extra_wb.insert("hidden".into(), Value::Array(hidden));
    let st = RenderSettings {
        engine: ENGINE.into(),
        resolution_x: o.width.max(1),
        resolution_y: o.height.max(1),
        resolution_percentage: 100,
        film_transparent: o.background.is_none(),
        extra: serde_json::json!({"shading": shading, "workbench": extra_wb}),
        ..Default::default()
    };
    let s = Settings::from_render(&st)?;
    let g = collect(scene, &s)?;
    let cam = op_camera(o, &g)?;
    let img = render_collected(&g, &s, &cam, &st)?;
    // Byte output of a float render: straight alpha, the sRGB transfer, unit_float_to_uchar_clamp.
    let to_u8 = |v: f32| -> u8 {
        if v <= 0.0 {
            0
        } else if v > 1.0 - 0.5 / 255.0 {
            255
        } else {
            (255.0 * v + 0.5) as u8
        }
    };
    let mut px = Vec::with_capacity(img.px.len());
    let mut alpha = Vec::with_capacity(img.px.len());
    for p in &img.px {
        let a = p[3];
        let un = |c: f32| if a > 0.0 && a < 1.0 { c / a } else { c };
        px.push([0, 1, 2].map(|k| to_u8(super::texture::lin_to_srgb(un(p[k])))));
        alpha.push(to_u8(a));
    }
    let out = super::Image8 { w: img.w, h: img.h, px, alpha: if o.background.is_none() { Some(alpha) } else { None } };
    let vf = cam.view_frame(None);
    let info = serde_json::json!({
        "engine": "workbench",
        "size": [img.w, img.h],
        "triangles": g.tris.len(),
        "camera": {
            "type": if cam.kind == CameraType::Persp { "PERSP" } else { "ORTHO" },
            "location": cam.world.w_axis.truncate().to_array(),
            "lens_mm": cam.lens_mm,
            "ortho_scale_m": cam.ortho_scale_m,
            "clip_start": cam.clip_start,
            "clip_end": cam.clip_end,
            "view_frame_local": vf.map(|v| v.to_array()),
        },
    });
    Ok((out, info))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cavity_tables() {
        assert_eq!(BLUE_NOISE_RG.len(), 64 * 64 * 2 * 4);
        let first = f32::from_le_bytes(BLUE_NOISE_RG[0..4].try_into().unwrap());
        assert_eq!(first, 0.367188);
        assert_eq!(radical_inverse(1), 0.5);
        assert_eq!(radical_inverse(3), 0.75);
        let cfg = Cavity { ssao: true, curvature: false, valley_factor: 1.0, ridge_factor: 1.0, curvature_ridge_factor: 0.0, curvature_valley_factor: 0.0, distance: 0.2, attenuation: 1.0, ssao_samples: 16 };
        let c = CavityRes::new(cfg, 8);
        assert_eq!((c.samples.len(), c.max_iter), (128, 8));
        assert_eq!(c.samples[0], [1.0, 0.0, 0.5 / 16.0]);
        // Sample 16 is the first of the second iteration: it_add = 0.499.
        assert!((c.samples[16][2] - (16.5 + 0.499) / 16.0 % 1.0).abs() < 1e-6);
        // 1 sample (render_aa OFF): 16 SSAO samples, 1 iteration; 64 samples of 32 TAA samples cap at 512.
        assert_eq!(CavityRes::new(cfg, 1).samples.len(), 16);
        assert_eq!(CavityRes::new(Cavity { ssao_samples: 64, ..cfg }, 32).samples.len(), 512);
        assert_eq!(c.curvature_ridge, 0.5 / 1e-4);
    }

    #[test]
    fn f16_rounding() {
        assert_eq!(f16_round(1.0), 1.0);
        assert_eq!(f16_round(1.0 + 1.0 / 2048.0), 1.0); // tie to even
        assert_eq!(f16_round(1.0 + 3.0 / 2048.0), 1.0 + 2.0 / 1024.0);
        assert_eq!(f16_round(0.1), 0.099975586);
        assert_eq!(f16_round(-0.3), -0.30004883);
    }

    #[test]
    fn background_is_a_half_value_rounded_toward_zero() {
        // Blender 5.2 BLENDER_WORKBENCH render result (OPEN_EXR 32 bit) of an empty scene, 64 x 48: the world
        // colour after the RGBA16F clear (render_aa OFF) and after the 8-sample TAA accumulation and resolve.
        let cases: [([f32; 3], [f32; 3], [f32; 3]); 3] = [
            ([0.18, 0.3, 0.5], [0.179931641, 0.299804688, 0.5], [0.179931641, 0.299316406, 0.499755859]),
            ([0.050876088; 3], [0.0508728027; 3], [0.0508117676; 3]),
            ([0.9, 0.6, 0.002], [0.899902344, 0.599609375, 0.00199890137], [0.899414062, 0.599609375, 0.00199890137]),
        ];
        for (world, off, aa8) in cases {
            for (aa, expect) in [("OFF", off), ("8", aa8)] {
                let st = RenderSettings {
                    engine: ENGINE.into(),
                    resolution_x: 8,
                    resolution_y: 6,
                    extra: serde_json::json!({"world": {"color": world}, "workbench": {"render_aa": aa}}),
                    ..Default::default()
                };
                let img = render_engine(&Scene::default(), &Camera::default(), &st).unwrap();
                for px in &img.px {
                    for k in 0..3 {
                        assert_eq!(px[k], expect[k], "world {world:?} render_aa {aa} channel {k}");
                    }
                    assert_eq!(px[3], 1.0);
                }
            }
        }
    }

    #[test]
    fn f16_round_toward_zero() {
        assert_eq!(f16_rtz(0.18), 0.179931641);
        assert_eq!(f16_rtz(-0.6), -0.599609375);
        assert_eq!(f16_rtz(0.002), 0.00199890137);
        assert_eq!(f16_rtz(1.0), 1.0);
        assert_eq!(f16_rtz(1e-6), 9.536743e-7); // subnormal half: 16 x 2^-24
        assert_eq!(f16_rtz(1e9), 65504.0);
    }

    #[test]
    fn taa_sample_tables() {
        for n in [5usize, 8, 11, 16, 32] {
            let s = taa_samples(n);
            assert_eq!(s.len(), n);
            assert_eq!(s[0], [0.0, 0.0], "{n}: sample 0 is the centre");
            // fmodf keeps the sign: a value can be a little below -1 (as in Blender).
            assert!(s.iter().all(|v| v[0] > -2.0 && v[0] <= 1.0 && v[1] > -2.0 && v[1] <= 1.0));
            let (_, sum) = taa_weights(s[0]);
            assert!(sum > 0.5);
        }
    }

    #[test]
    fn packed_material_data() {
        // sqrt(0.4) -> 161 / 255; then 5 bits: int(0.6314 * 31) = 19 -> 19 / 31.
        let (r, m, a) = packed(0.0, 0.4, 1.0);
        assert_eq!((r, m, a), (161.0 / 255.0, 0.0, 255));
        assert_eq!(float_pair(r, m), [19.0 / 31.0, 0.0]);
    }
}
