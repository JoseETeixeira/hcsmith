//! MTL materials: the `MTLMaterial` data of Blender 5.2 (`obj_export_mtl.hh`), the MTL reader
//! (`MTLParser::parse_and_store`, `obj_import_file_reader.cc`) and the MTL to Principled BSDF
//! values of the importer (`set_bsdf_socket_values`, `obj_import_mtl.cc`).

use crate::textparse::*;
use serde_json::{Value, json};
use std::path::Path;

/// `MTLTexMapType` order (`tex_map_type_to_string`).
pub const TEX_MAP_NAMES: [&str; 10] = ["map_Kd", "map_Pm", "map_Ks", "map_Ns", "map_Pr", "map_Ps", "refl", "map_Ke", "map_d", "map_Bump"];

#[derive(Clone, Debug, PartialEq)]
pub struct MtlTexMap {
    pub translation: [f32; 3],
    pub scale: [f32; 3],
    /// 0 flat, 1 sphere (`SHD_PROJ_*`).
    pub projection_sphere: bool,
    pub image_path: String,
    pub mtl_dir_path: String,
}

impl Default for MtlTexMap {
    fn default() -> Self {
        MtlTexMap { translation: [0.0; 3], scale: [1.0; 3], projection_sphere: false, image_path: String::new(), mtl_dir_path: String::new() }
    }
}

impl MtlTexMap {
    pub fn is_valid(&self) -> bool {
        !self.image_path.is_empty()
    }
}

/// `MTLMaterial`: negative values mean "not set".
#[derive(Clone, Debug, PartialEq)]
pub struct MtlMaterial {
    pub spec_exponent: f32,
    pub ambient_color: [f32; 3],
    pub color: [f32; 3],
    pub spec_color: [f32; 3],
    pub emission_color: [f32; 3],
    pub ior: f32,
    pub alpha: f32,
    pub transmit_color: [f32; 3],
    pub roughness: f32,
    pub metallic: f32,
    pub sheen: f32,
    pub cc_thickness: f32,
    pub cc_roughness: f32,
    pub aniso: f32,
    pub aniso_rot: f32,
    pub illum_mode: i32,
    pub texture_maps: [MtlTexMap; 10],
    pub normal_strength: f32,
}

impl Default for MtlMaterial {
    fn default() -> Self {
        MtlMaterial {
            spec_exponent: -1.0,
            ambient_color: [-1.0; 3],
            color: [-1.0; 3],
            spec_color: [-1.0; 3],
            emission_color: [-1.0; 3],
            ior: -1.0,
            alpha: -1.0,
            transmit_color: [-1.0; 3],
            roughness: -1.0,
            metallic: -1.0,
            sheen: -1.0,
            cc_thickness: -1.0,
            cc_roughness: -1.0,
            aniso: -1.0,
            aniso_rot: -1.0,
            illum_mode: -1,
            texture_maps: Default::default(),
            normal_strength: -1.0,
        }
    }
}

/// Texture map index of `MTLTexMapType`.
pub mod tex {
    pub const COLOR: usize = 0;
    pub const METALLIC: usize = 1;
    pub const SPECULAR: usize = 2;
    pub const SPECULAR_EXPONENT: usize = 3;
    pub const ROUGHNESS: usize = 4;
    pub const SHEEN: usize = 5;
    pub const REFLECTION: usize = 6;
    pub const EMISSION: usize = 7;
    pub const ALPHA: usize = 8;
    pub const NORMAL: usize = 9;
}

fn kw(s: &[u8], p: &mut usize, end: usize, k: &[u8]) -> bool {
    let n = k.len();
    if end - *p < n + 1 || &s[*p..*p + n] != k || s[*p + n] > b' ' {
        return false;
    }
    *p += n + 1;
    true
}

fn tex_type(s: &[u8], p: &mut usize, end: usize) -> Option<usize> {
    use tex::*;
    if kw(s, p, end, b"map_Kd") {
        return Some(COLOR);
    }
    if kw(s, p, end, b"map_Ks") {
        return Some(SPECULAR);
    }
    if kw(s, p, end, b"map_Ns") {
        return Some(SPECULAR_EXPONENT);
    }
    if kw(s, p, end, b"map_d") {
        return Some(ALPHA);
    }
    if kw(s, p, end, b"refl") || kw(s, p, end, b"map_refl") {
        return Some(REFLECTION);
    }
    if kw(s, p, end, b"map_Ke") {
        return Some(EMISSION);
    }
    if kw(s, p, end, b"bump") || kw(s, p, end, b"map_Bump") || kw(s, p, end, b"map_bump") {
        return Some(NORMAL);
    }
    if kw(s, p, end, b"map_Pr") {
        return Some(ROUGHNESS);
    }
    if kw(s, p, end, b"map_Pm") {
        return Some(METALLIC);
    }
    if kw(s, p, end, b"map_Ps") {
        return Some(SHEEN);
    }
    None
}

const UNSUPPORTED_OPTIONS: [(&[u8], usize); 9] =
    [(b"-blendu", 1), (b"-blendv", 1), (b"-boost", 1), (b"-cc", 1), (b"-clamp", 1), (b"-imfchan", 1), (b"-mm", 2), (b"-t", 3), (b"-texres", 1)];

fn parse_texture_option(s: &[u8], p: &mut usize, end: usize, mat: &mut MtlMaterial, key: usize) -> bool {
    *p = drop_whitespace(s, *p, end);
    if kw(s, p, end, b"-o") {
        let mut v = [0f32; 3];
        *p = parse_floats(s, *p, end, 0.0, &mut v, true);
        mat.texture_maps[key].translation = v;
        return true;
    }
    if kw(s, p, end, b"-s") {
        let mut v = [0f32; 3];
        *p = parse_floats(s, *p, end, 1.0, &mut v, true);
        mat.texture_maps[key].scale = v;
        return true;
    }
    if kw(s, p, end, b"-bm") {
        let (q, v) = parse_float(s, *p, end, 1.0, true, true);
        *p = q;
        mat.normal_strength = v;
        return true;
    }
    if kw(s, p, end, b"-type") {
        *p = drop_whitespace(s, *p, end);
        mat.texture_maps[key].projection_sphere = true;
        *p = drop_non_whitespace(s, *p, end);
        return true;
    }
    for (opt, n) in UNSUPPORTED_OPTIONS {
        if kw(s, p, end, opt) {
            for _ in 0..n {
                *p = drop_whitespace(s, *p, end);
                *p = drop_non_whitespace(s, *p, end);
            }
            return true;
        }
    }
    false
}

/// Parse one MTL file into `materials` (`lookup_or_add`: a repeated name updates the material).
pub fn parse_mtl_file(buf: &[u8], mtl_dir: &Path, materials: &mut Vec<(String, MtlMaterial)>) {
    // BLI_path_split_dir_part: the directory with its trailing slash.
    let mut dir = mtl_dir.to_string_lossy().to_string();
    if !dir.is_empty() && !dir.ends_with('/') {
        dir.push('/');
    }
    let mut cur: Option<usize> = None;
    let mut pos = 0;
    while pos < buf.len() {
        // read_next_line
        let start = pos;
        while pos < buf.len() && buf[pos] != b'\n' {
            pos += 1;
        }
        let line = &buf[start..pos];
        if pos < buf.len() {
            pos += 1;
        }
        let s = line;
        let end = s.len();
        let mut p = drop_whitespace(s, 0, end);
        if p == end {
            continue;
        }
        if kw(s, &mut p, end, b"newmtl") {
            let name = String::from_utf8_lossy(trim(&s[p..end])).to_string();
            let i = match materials.iter().position(|(n, _)| *n == name) {
                Some(i) => i,
                None => {
                    materials.push((name, MtlMaterial::default()));
                    materials.len() - 1
                }
            };
            cur = Some(i);
            continue;
        }
        let Some(ci) = cur else { continue };
        let m = &mut materials[ci].1;
        let f1 = |p: usize, fb: f32| parse_float(s, p, end, fb, true, false).1;
        let f3 = |p: usize, fb: f32| {
            let mut v = [0f32; 3];
            parse_floats(s, p, end, fb, &mut v, false);
            v
        };
        if kw(s, &mut p, end, b"Ns") {
            m.spec_exponent = f1(p, 324.0);
        } else if kw(s, &mut p, end, b"Ka") {
            m.ambient_color = f3(p, 0.0);
        } else if kw(s, &mut p, end, b"Kd") {
            m.color = f3(p, 0.8);
        } else if kw(s, &mut p, end, b"Ks") {
            m.spec_color = f3(p, 0.5);
        } else if kw(s, &mut p, end, b"Ke") {
            m.emission_color = f3(p, 0.0);
        } else if kw(s, &mut p, end, b"Ni") {
            m.ior = f1(p, 1.45);
        } else if kw(s, &mut p, end, b"d") {
            m.alpha = f1(p, 1.0);
        } else if kw(s, &mut p, end, b"illum") {
            m.illum_mode = f1(p, 1.0) as i32;
        } else if kw(s, &mut p, end, b"Pr") {
            m.roughness = f1(p, 0.5);
        } else if kw(s, &mut p, end, b"Pm") {
            m.metallic = f1(p, 0.0);
        } else if kw(s, &mut p, end, b"Ps") {
            m.sheen = f1(p, 0.0);
        } else if kw(s, &mut p, end, b"Pc") {
            m.cc_thickness = f1(p, 0.0);
        } else if kw(s, &mut p, end, b"Pcr") {
            m.cc_roughness = f1(p, 0.0);
        } else if kw(s, &mut p, end, b"aniso") {
            m.aniso = f1(p, 0.0);
        } else if kw(s, &mut p, end, b"anisor") {
            m.aniso_rot = f1(p, 0.0);
        } else if kw(s, &mut p, end, b"Kt") || kw(s, &mut p, end, b"Tf") {
            m.transmit_color = f3(p, 0.0);
        } else {
            // parse_texture_map
            let rest = &s[p..end];
            if !(rest.starts_with(b"map_") || rest.starts_with(b"refl") || rest.starts_with(b"bump")) {
                continue;
            }
            let Some(key) = tex_type(s, &mut p, end) else { continue };
            m.texture_maps[key].mtl_dir_path = dir.clone();
            while parse_texture_option(s, &mut p, end, m, key) {}
            m.texture_maps[key].image_path = String::from_utf8_lossy(trim(&s[p..end])).to_string();
        }
    }
}

/// Principled BSDF socket values that the Blender importer sets (`set_bsdf_socket_values`).
#[derive(Clone, Debug, PartialEq)]
pub struct BsdfValues {
    pub base_color: Option<[f32; 3]>,
    pub specular: f32,
    pub roughness: f32,
    pub metallic: f32,
    pub ior: Option<f32>,
    pub alpha: Option<f32>,
    pub emission_color: Option<[f32; 3]>,
    pub emission_strength: Option<f32>,
    pub blend: bool,
    pub sheen: Option<f32>,
    pub coat_weight: Option<f32>,
    pub coat_roughness: Option<f32>,
    pub anisotropic: Option<f32>,
    pub anisotropic_rotation: Option<f32>,
    pub transmission: Option<f32>,
}

pub fn bsdf_values(m: &MtlMaterial) -> BsdfValues {
    let illum = m.illum_mode;
    let (mut hl, mut tr, mut refl, mut glass) = (false, false, false, false);
    match illum {
        -1 | 1 => {}
        2 => hl = true,
        3 => refl = true,
        4 => {
            glass = true;
            refl = true;
            tr = true;
        }
        5 => refl = true,
        6 | 7 => {
            refl = true;
            tr = true;
        }
        8 => refl = true,
        9 => {
            glass = true;
            tr = true;
        }
        _ => {}
    }
    let mut specular = (m.spec_color[0] + m.spec_color[1] + m.spec_color[2]) / 3.0;
    if specular < 0.0 {
        specular = if hl { 1.0 } else { 0.0 };
    }
    let mut roughness = if m.spec_exponent < 0.0 {
        if hl { 0.0 } else { 1.0 }
    } else {
        let c = m.spec_exponent.min(1000.0).max(0.0);
        1.0 - (c / 1000.0).sqrt()
    };
    let mut metallic = (m.ambient_color[0] + m.ambient_color[1] + m.ambient_color[2]) / 3.0;
    if refl {
        if metallic < 0.0 {
            metallic = 1.0;
        }
    } else {
        metallic = 0.0;
    }
    let mut ior = m.ior;
    if ior < 0.0 {
        if tr {
            ior = 1.0;
        }
        if glass {
            ior = 1.5;
        }
    }
    let mut alpha = m.alpha;
    if tr && alpha < 0.0 {
        alpha = 1.0;
    }
    if m.roughness >= 0.0 {
        roughness = m.roughness;
    }
    if m.metallic >= 0.0 {
        metallic = m.metallic;
    }
    let base_color = if m.color.iter().all(|&c| c >= 0.0) { Some(m.color) } else { None };
    let mut emission_strength = if m.texture_maps[tex::EMISSION].is_valid() { Some(1.0) } else { None };
    let mut emission_color = None;
    let e = m.emission_color;
    if e.iter().all(|&c| c >= 0.0) {
        let s = e[0].max(e[1].max(e[2]));
        if s > 1.0 {
            emission_color = Some([e[0] / s, e[1] / s, e[2] / s]);
            emission_strength = Some(s);
        } else {
            emission_color = Some(e);
            emission_strength = Some(1.0);
        }
    }
    let transmission = (m.transmit_color[0] + m.transmit_color[1] + m.transmit_color[2]) / 3.0;
    BsdfValues {
        base_color,
        specular,
        roughness,
        metallic,
        ior: if ior > 0.0 { Some(ior) } else { None },
        alpha: if alpha != -1.0 { Some(alpha) } else { None },
        emission_color,
        emission_strength,
        blend: tr || (alpha >= 0.0 && alpha < 1.0),
        sheen: if m.sheen >= 0.0 { Some(m.sheen) } else { None },
        coat_weight: if m.cc_thickness >= 0.0 { Some(0.25 * m.cc_thickness) } else { None },
        coat_roughness: if m.cc_roughness >= 0.0 { Some(m.cc_roughness) } else { None },
        anisotropic: if m.aniso >= 0.0 { Some(m.aniso) } else { None },
        anisotropic_rotation: if m.aniso_rot >= 0.0 { Some(m.aniso_rot) } else { None },
        transmission: if transmission >= 0.0 { Some(transmission) } else { None },
    }
}

/// The MTL record as JSON (kept in the material `extras.hcsmith_mtl`, for the OBJ exporter).
pub fn mtl_to_json(m: &MtlMaterial) -> Value {
    let maps: Vec<Value> = m
        .texture_maps
        .iter()
        .enumerate()
        .filter(|(_, t)| t.is_valid())
        .map(|(i, t)| json!({"type": TEX_MAP_NAMES[i], "path": t.image_path, "dir": t.mtl_dir_path, "offset": t.translation, "scale": t.scale, "sphere": t.projection_sphere}))
        .collect();
    json!({
        "Ns": m.spec_exponent, "Ka": m.ambient_color, "Kd": m.color, "Ks": m.spec_color, "Ke": m.emission_color,
        "Ni": m.ior, "d": m.alpha, "Tf": m.transmit_color, "Pr": m.roughness, "Pm": m.metallic, "Ps": m.sheen,
        "Pc": m.cc_thickness, "Pcr": m.cc_roughness, "aniso": m.aniso, "anisor": m.aniso_rot, "illum": m.illum_mode,
        "bm": m.normal_strength, "maps": maps,
    })
}

/// A glTF material for an MTL material (the Principled BSDF values of the Blender importer).
/// `extras.hcsmith_bsdf` keeps the BSDF values; `extras.hcsmith_mtl` keeps the MTL record.
pub fn gltf_material(name: &str, m: &MtlMaterial) -> Value {
    let b = bsdf_values(m);
    let bc = b.base_color.unwrap_or([0.8, 0.8, 0.8]);
    let alpha = b.alpha.unwrap_or(1.0);
    let mut mat = json!({
        "name": name,
        "pbrMetallicRoughness": {"baseColorFactor": [bc[0], bc[1], bc[2], alpha], "metallicFactor": b.metallic, "roughnessFactor": b.roughness},
    });
    if let Some(e) = b.emission_color {
        let s = b.emission_strength.unwrap_or(1.0);
        mat["emissiveFactor"] = json!([e[0] * s.min(1.0), e[1] * s.min(1.0), e[2] * s.min(1.0)]);
    }
    if b.blend {
        mat["alphaMode"] = json!("BLEND");
    }
    let bsdf = json!({
        "Base Color": b.base_color, "Specular IOR Level": b.specular, "Roughness": b.roughness, "Metallic": b.metallic,
        "IOR": b.ior, "Alpha": b.alpha, "Emission Color": b.emission_color, "Emission Strength": b.emission_strength,
        "Sheen Weight": b.sheen, "Coat Weight": b.coat_weight, "Coat Roughness": b.coat_roughness,
        "Anisotropic": b.anisotropic, "Anisotropic Rotation": b.anisotropic_rotation, "Transmission Weight": b.transmission,
    });
    mat["extras"] = json!({"hcsmith_bsdf": bsdf, "hcsmith_mtl": mtl_to_json(m)});
    mat
}
