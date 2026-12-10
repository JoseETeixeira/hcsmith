//! Node-tree emission evaluator (lane M6-E): the Cycles EMIT value of a material whose shader node
//! tree is stored in the material extras as `hcsmith_nodes` (written by the hcsmith node API,
//! `hcsmith/_material.py`, format version 1: nodes by name, inputs by socket identifier, only the
//! values that differ from the Blender 5.2 defaults, links `[from_node, from_socket, to_node, to_socket]`).
//!
//! Port of Cycles v5.2.0 (Apache-2.0): `kernel/svm/image.h` (`svm_image_texture`,
//! `svm_node_tex_image_box`), `kernel/device/cpu/image.h` (`interp_closest`, `interp_linear`, wrap
//! modes), `util/image_metadata.cpp` (`conform_pixels_to_metadata_type`: alpha association of byte
//! images), `util/color.h` (`color_srgb_to_linear_sse2`, `fastpow24_sse2`), `kernel/svm/mix.h` and
//! `color_util.h` (`svm_node_mix_color`, `svm_mix_*`), `kernel/svm/math_util.h` (`svm_math`,
//! `svm_vector_math`), `kernel/svm/map_range.h`, `kernel/svm/mapping_util.h`, `kernel/svm/convert.h`
//! (implicit socket conversion), `kernel/svm/vertex_color.h`, `kernel/geom/object.h`
//! (`object_inverse_normal_transform`). The Blender side: the glTF importer stores COLOR_0 as a
//! BYTE_COLOR attribute (`linearrgb_to_srgb_uchar4`), so colour attributes are quantized here as well.
//!
//! Only the nodes on the path from the active Material Output `Surface` input are read. A node type,
//! mode or linked output that is not in the tables below is an error (no silent result).

use crate::cage::{HighSet, SurfHit};
use crate::material::{Materials, linear_to_srgb, srgb_to_linear};
use crate::passes::{Pass, hit_mesh, material_value};
use crate::tess::BakeMesh;
use glam::{DMat3, DVec3, Vec3, Vec4};
use hcsmith_core::{Error, Result, Scene};
use rayon::prelude::*;
use serde_json::Value;
use std::collections::HashMap;

/// Node types that the evaluator reads (Blender `bl_idname`).
pub const SUPPORTED: &[&str] = &[
    "ShaderNodeOutputMaterial",
    "ShaderNodeEmission",
    "ShaderNodeAddShader",
    "ShaderNodeMixShader",
    "ShaderNodeBsdfPrincipled",
    "ShaderNodeBsdfDiffuse",
    "ShaderNodeBsdfGlossy",
    "ShaderNodeBsdfTransparent",
    "ShaderNodeHoldout",
    "ShaderNodeTexImage",
    "ShaderNodeUVMap",
    "ShaderNodeMapping",
    "ShaderNodeMix",
    "ShaderNodeRGB",
    "ShaderNodeValue",
    "ShaderNodeMath",
    "ShaderNodeVectorMath",
    "ShaderNodeNewGeometry",
    "ShaderNodeSeparateXYZ",
    "ShaderNodeCombineXYZ",
    "ShaderNodeMapRange",
    "ShaderNodeCombineColor",
    "ShaderNodeSeparateColor",
    "ShaderNodeVertexColor",
    "NodeReroute",
];

/// A socket value (Cycles SVM stack types: float, float3; colours carry alpha 1 like Blender sockets).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum V {
    F(f32),
    V3(Vec3),
    C(Vec4),
}

/// Scene linear Rec.709 luminance (Cycles `linear_rgb_to_gray` with the Blender OCIO coefficients).
const RGB_TO_Y: Vec3 = Vec3::new(0.2126729, 0.7151522, 0.0721750);

impl V {
    /// Implicit conversion to float (Cycles `svm_node_convert`: colour -> gray, vector -> average).
    pub fn f(self) -> f32 {
        match self {
            V::F(x) => x,
            V::V3(v) => (v.x + v.y + v.z) * (1.0 / 3.0),
            V::C(c) => c.truncate().dot(RGB_TO_Y),
        }
    }
    pub fn v3(self) -> Vec3 {
        match self {
            V::F(x) => Vec3::splat(x),
            V::V3(v) => v,
            V::C(c) => c.truncate(),
        }
    }
    pub fn c(self) -> Vec4 {
        match self {
            V::F(x) => Vec4::new(x, x, x, 1.0),
            V::V3(v) => v.extend(1.0),
            V::C(c) => c,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Ext {
    Repeat,
    Extend,
    Clip,
    Mirror,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Interp {
    Closest,
    Linear,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Proj {
    Flat,
    Box,
}

#[derive(Clone, Copy, Debug)]
enum Kind {
    Emission,
    AddShader,
    MixShader,
    Principled,
    /// A BSDF with no emission (Diffuse, Glossy, Transparent, Holdout).
    NoEmission,
    TexImage { image: Option<usize>, ext: Ext, interp: Interp, proj: Proj, blend: f32, unassociate: bool },
    UvMap { set: usize },
    Mapping { ty: u8 },
    /// data: 0 float, 1 vector (uniform), 2 vector (non-uniform), 3 RGBA.
    Mix { data: u8, blend: u8, clamp_f: bool, clamp_r: bool },
    Rgb,
    Value,
    Math { op: u8, clamp: bool },
    VectorMath { op: u8 },
    NewGeometry,
    SeparateXyz,
    CombineXyz,
    /// interp: 0 linear, 1 stepped, 2 smoothstep, 3 smootherstep.
    MapRange { interp: u8, clamp: bool },
    CombineColor,
    SeparateColor,
    VertexColor { layer: usize },
    Reroute,
}

#[derive(Clone, Copy, Debug)]
enum Src {
    Const(V),
    /// Node index, output slot.
    Link(usize, usize),
}

#[derive(Clone, Debug)]
struct CNode {
    kind: Kind,
    ins: Vec<Src>,
    /// Constant outputs (RGB, Value).
    out_const: V,
}

/// A compiled tree: the nodes on the emission path and the source of the output `Surface`.
#[derive(Clone, Debug)]
pub struct Tree {
    nodes: Vec<CNode>,
    surface: Option<Src>,
}

/// A byte image as Cycles stores it: rows bottom first, alpha associated when Cycles does it.
pub struct NodeImage {
    pub w: usize,
    pub h: usize,
    px: Vec<[u8; 4]>,
    /// NODE_IMAGE_COMPRESS_AS_SRGB (byte image in the sRGB colour space).
    srgb: bool,
    /// Colour space "Non-Color" (data): no alpha association.
    data: bool,
}

/// The node trees of the materials of a scene (material index -> tree) and their images.
pub struct NodeMats {
    pub trees: HashMap<usize, Tree>,
    pub images: Vec<NodeImage>,
}

// ------------------------------------------------------------------------------------------ tables

/// Input identifiers (in slot order) and Blender 5.2 defaults of a node type.
fn input_table(ty: &str) -> &'static [(&'static str, V)] {
    const C1: V = V::C(Vec4::ONE);
    const C5: V = V::C(Vec4::new(0.5, 0.5, 0.5, 1.0));
    const C8: V = V::C(Vec4::new(0.8, 0.8, 0.8, 1.0));
    const Z3: V = V::V3(Vec3::ZERO);
    const O3: V = V::V3(Vec3::ONE);
    const H3: V = V::V3(Vec3::new(0.5, 0.5, 0.5));
    const K1: V = V::C(Vec4::new(0.0, 0.0, 0.0, 1.0));
    match ty {
        "ShaderNodeOutputMaterial" => &[("Surface", V::F(0.0))],
        "ShaderNodeEmission" => &[("Color", C1), ("Strength", V::F(1.0))],
        "ShaderNodeAddShader" => &[("Shader", V::F(0.0)), ("Shader_001", V::F(0.0))],
        "ShaderNodeMixShader" => &[("Fac", V::F(0.5)), ("Shader", V::F(0.0)), ("Shader_001", V::F(0.0))],
        "ShaderNodeBsdfPrincipled" => &[("Emission Color", C1), ("Emission Strength", V::F(0.0))],
        "ShaderNodeTexImage" => &[("Vector", Z3)],
        "ShaderNodeMapping" => &[("Vector", Z3), ("Location", Z3), ("Rotation", Z3), ("Scale", O3)],
        "ShaderNodeMix" => &[
            ("Factor_Float", V::F(1.0)),
            ("Factor_Vector", H3),
            ("A_Float", V::F(0.0)),
            ("B_Float", V::F(0.0)),
            ("A_Vector", Z3),
            ("B_Vector", Z3),
            ("A_Color", C5),
            ("B_Color", C5),
        ],
        "ShaderNodeMath" => &[("Value", V::F(0.5)), ("Value_001", V::F(0.5)), ("Value_002", V::F(0.5))],
        "ShaderNodeVectorMath" => &[("Vector", Z3), ("Vector_001", Z3), ("Vector_002", Z3), ("Scale", V::F(1.0))],
        "ShaderNodeSeparateXYZ" => &[("Vector", Z3)],
        "ShaderNodeCombineXYZ" => &[("X", V::F(0.0)), ("Y", V::F(0.0)), ("Z", V::F(0.0))],
        "ShaderNodeMapRange" => &[
            ("Value", V::F(1.0)),
            ("From Min", V::F(0.0)),
            ("From Max", V::F(1.0)),
            ("To Min", V::F(0.0)),
            ("To Max", V::F(1.0)),
            ("Steps", V::F(4.0)),
        ],
        "ShaderNodeCombineColor" => &[("Red", V::F(0.0)), ("Green", V::F(0.0)), ("Blue", V::F(0.0))],
        "ShaderNodeSeparateColor" => &[("Color", C8)],
        "NodeReroute" => &[("Input", K1)],
        _ => &[],
    }
}

/// Output identifiers that the evaluator computes (index = output slot).
fn output_table(ty: &str) -> &'static [&'static str] {
    match ty {
        "ShaderNodeEmission" => &["Emission"],
        "ShaderNodeAddShader" | "ShaderNodeMixShader" => &["Shader"],
        "ShaderNodeBsdfPrincipled" | "ShaderNodeBsdfDiffuse" | "ShaderNodeBsdfGlossy" | "ShaderNodeBsdfTransparent" => &["BSDF"],
        "ShaderNodeHoldout" => &["Holdout"],
        "ShaderNodeTexImage" => &["Color", "Alpha"],
        "ShaderNodeUVMap" => &["UV"],
        "ShaderNodeMapping" => &["Vector"],
        // Result_Rotation is not supported.
        "ShaderNodeMix" => &["Result_Float", "Result_Vector", "Result_Color"],
        "ShaderNodeRGB" => &["Color"],
        "ShaderNodeValue" | "ShaderNodeMath" => &["Value"],
        "ShaderNodeVectorMath" => &["Vector", "Value"],
        // Tangent, Incoming, Parametric, Pointiness and Random Per Island are not supported.
        "ShaderNodeNewGeometry" => &["Position", "Normal", "True Normal", "Backfacing"],
        "ShaderNodeSeparateXYZ" | "ShaderNodeSeparateColor" => &["X", "Y", "Z"],
        "ShaderNodeCombineXYZ" => &["Vector"],
        "ShaderNodeMapRange" => &["Result"],
        "ShaderNodeCombineColor" => &["Color"],
        "ShaderNodeVertexColor" => &["Color", "Alpha"],
        "NodeReroute" => &["Output"],
        _ => &[],
    }
}

fn out_slot(ty: &str, ident: &str) -> Option<usize> {
    // Separate Color outputs are Red, Green, Blue.
    let ident = match (ty, ident) {
        ("ShaderNodeSeparateColor", "Red") => "X",
        ("ShaderNodeSeparateColor", "Green") => "Y",
        ("ShaderNodeSeparateColor", "Blue") => "Z",
        _ => ident,
    };
    output_table(ty).iter().position(|s| *s == ident)
}

const MIX_BLENDS: &[&str] = &["MIX", "ADD", "MULTIPLY", "SUBTRACT", "SCREEN", "DIVIDE", "DIFFERENCE", "DARKEN", "LIGHTEN", "OVERLAY"];
const MATH_OPS: &[&str] = &["ADD", "SUBTRACT", "MULTIPLY", "DIVIDE", "MULTIPLY_ADD", "POWER", "MINIMUM", "MAXIMUM", "ABSOLUTE", "LESS_THAN", "GREATER_THAN"];
const VMATH_OPS: &[&str] = &["ADD", "SUBTRACT", "MULTIPLY", "DIVIDE", "SCALE", "DOT_PRODUCT", "LENGTH", "NORMALIZE"];
const MAP_RANGE: &[&str] = &["LINEAR", "STEPPED", "SMOOTHSTEP", "SMOOTHERSTEP"];

// --------------------------------------------------------------------------------------- loading

fn gap(mat: &str, node: &str, what: String) -> Error {
    Error::msg(format!("bake: material '{mat}', node '{node}': {what} is not supported by the node evaluator (NotImplemented). Supported node types: {}", SUPPORTED.join(", ")))
}

fn json_v(v: &Value, like: V) -> Option<V> {
    match like {
        V::F(_) => v.as_f64().map(|x| V::F(x as f32)),
        V::V3(_) => {
            let a = v.as_array()?;
            Some(V::V3(Vec3::new(a.first()?.as_f64()? as f32, a.get(1)?.as_f64()? as f32, a.get(2)?.as_f64()? as f32)))
        }
        V::C(_) => {
            let a = v.as_array()?;
            let g = |i: usize, d: f32| a.get(i).and_then(|x| x.as_f64()).map(|x| x as f32).unwrap_or(d);
            Some(V::C(Vec4::new(g(0, 0.0), g(1, 0.0), g(2, 0.0), g(3, 1.0))))
        }
    }
}

fn prop<'a>(d: &'a Value, k: &str) -> Option<&'a Value> {
    d.get("props").and_then(|p| p.get(k))
}

fn prop_str<'a>(d: &'a Value, k: &str, default: &'a str) -> &'a str {
    prop(d, k).and_then(|v| v.as_str()).unwrap_or(default)
}

fn prop_bool(d: &Value, k: &str, default: bool) -> bool {
    prop(d, k).and_then(|v| v.as_bool()).unwrap_or(default)
}

/// UV map name -> TEXCOORD index (Blender glTF importer names: "UVMap", "UVMap.001", ...; "" = the render UV map 0).
fn uv_set_of(name: &str) -> Option<usize> {
    if name.is_empty() || name == "UVMap" {
        return Some(0);
    }
    name.strip_prefix("UVMap.").and_then(|s| s.parse().ok())
}

/// Colour attribute name -> COLOR_n index (importer names "Color", "Color.001", ...; "" = the render colour 0).
fn color_set_of(name: &str) -> Option<usize> {
    if name.is_empty() || name == "Color" {
        return Some(0);
    }
    name.strip_prefix("Color.").and_then(|s| s.parse().ok())
}

impl NodeMats {
    /// Read the `hcsmith_nodes` trees of the given materials (others are skipped).
    pub fn load(scene: &Scene, used: &[usize]) -> Result<NodeMats> {
        let mut out = NodeMats { trees: HashMap::new(), images: vec![] };
        let mut image_keys: HashMap<String, usize> = HashMap::new();
        let mats = scene.materials();
        for &mi in used {
            if out.trees.contains_key(&mi) {
                continue;
            }
            let Some(mj) = mats.get(mi) else { continue };
            let Some(data) = mj.get("extras").and_then(|e| e.get("hcsmith_nodes")) else { continue };
            let name = scene.material_name(mi);
            let tree = compile(scene, &name, data, &mut out.images, &mut image_keys)?;
            out.trees.insert(mi, tree);
        }
        Ok(out)
    }
}

fn load_image(scene: &Scene, mat: &str, node: &str, r: &Value) -> Result<NodeImage> {
    let bytes = match r.get("gltf_image").and_then(|v| v.as_u64()) {
        Some(i) => scene.data.images.get(i as usize).map(|im| im.bytes.clone()).ok_or_else(|| Error::msg(format!("bake: material '{mat}', node '{node}': glTF image {i} does not exist")))?,
        None => {
            let fp = r.get("filepath").and_then(|v| v.as_str()).ok_or_else(|| Error::msg(format!("bake: material '{mat}', node '{node}': the image has no glTF image and no file path")))?;
            std::fs::read(fp).map_err(|e| Error::msg(format!("bake: material '{mat}', node '{node}': cannot read image '{fp}': {e}")))?
        }
    };
    let img = image::load_from_memory(&bytes).map_err(|e| Error::msg(format!("bake: material '{mat}', node '{node}': cannot decode image: {e}")))?;
    if !matches!(img.color(), image::ColorType::L8 | image::ColorType::La8 | image::ColorType::Rgb8 | image::ColorType::Rgba8) {
        return Err(gap(mat, node, format!("an image of type {:?} (only 8-bit images)", img.color())));
    }
    let d = img.to_rgba8();
    let (w, h) = (d.width() as usize, d.height() as usize);
    let cs = r.get("colorspace").and_then(|v| v.as_str()).unwrap_or("sRGB");
    let data = matches!(cs, "Non-Color" | "Raw" | "Data");
    let srgb = cs == "sRGB";
    if !data && !srgb {
        return Err(gap(mat, node, format!("image colour space '{cs}' (only sRGB and Non-Color)")));
    }
    let am = r.get("alpha_mode").and_then(|v| v.as_str()).unwrap_or("STRAIGHT");
    let straight = am == "STRAIGHT";
    let ignore = am == "NONE";
    // Blender ImBuf rows are bottom first.
    let mut px = vec![[0u8; 4]; w * h];
    for y in 0..h {
        for x in 0..w {
            let mut p = d.get_pixel(x as u32, (h - 1 - y) as u32).0;
            if ignore {
                p[3] = 255;
            }
            // conform_pixels_to_metadata_type: associate alpha in the byte buffer (util_image_multiply_native).
            if straight && !data {
                for c in 0..3 {
                    p[c] = ((p[c] as u32 * p[3] as u32) / 255) as u8;
                }
            }
            px[y * w + x] = p;
        }
    }
    Ok(NodeImage { w, h, px, srgb, data })
}

fn compile(scene: &Scene, mat: &str, data: &Value, images: &mut Vec<NodeImage>, image_keys: &mut HashMap<String, usize>) -> Result<Tree> {
    let ver = data.get("version").and_then(|v| v.as_u64()).unwrap_or(0);
    if ver != 1 {
        return Err(Error::msg(format!("bake: material '{mat}': hcsmith_nodes version {ver} (only version 1)")));
    }
    let nodes: Vec<&Value> = data.get("nodes").and_then(|v| v.as_array()).map(|a| a.iter().collect()).unwrap_or_default();
    let by_name: HashMap<&str, usize> = nodes.iter().enumerate().filter_map(|(i, d)| d.get("name").and_then(|v| v.as_str()).map(|n| (n, i))).collect();
    // links: to (node, socket) -> from (node, socket)
    let mut link_to: HashMap<(usize, String), (usize, String)> = HashMap::new();
    for l in data.get("links").and_then(|v| v.as_array()).into_iter().flatten() {
        let a: Vec<&str> = l.as_array().map(|a| a.iter().filter_map(|x| x.as_str()).collect()).unwrap_or_default();
        if a.len() != 4 {
            continue;
        }
        let (Some(&f), Some(&t)) = (by_name.get(a[0]), by_name.get(a[2])) else { continue };
        link_to.insert((t, a[3].to_string()), (f, a[1].to_string()));
    }
    // Active material output: is_active_output, target ALL or CYCLES; else the first output node.
    let outs: Vec<usize> = (0..nodes.len()).filter(|&i| nodes[i].get("type").and_then(|v| v.as_str()) == Some("ShaderNodeOutputMaterial")).collect();
    let target_ok = |i: usize| matches!(prop_str(nodes[i], "target", "ALL"), "ALL" | "CYCLES");
    let out = outs.iter().copied().find(|&i| prop_bool(nodes[i], "is_active_output", false) && target_ok(i)).or_else(|| outs.iter().copied().find(|&i| target_ok(i)));
    let mut c = Compiler { scene, mat, nodes: &nodes, link_to: &link_to, map: HashMap::new(), out: vec![], images, image_keys, alpha_used: HashMap::new() };
    // First pass: which TexImage nodes have a linked Alpha output (NODE_IMAGE_ALPHA_UNASSOCIATE).
    for ((_, _), (f, s)) in link_to.iter() {
        if s == "Alpha" && nodes[*f].get("type").and_then(|v| v.as_str()) == Some("ShaderNodeTexImage") {
            c.alpha_used.insert(*f, true);
        }
    }
    let surface = match out {
        Some(o) => match link_to.get(&(o, "Surface".to_string())) {
            Some((f, s)) => Some(c.link(*f, s)?),
            None => None,
        },
        None => None,
    };
    Ok(Tree { nodes: c.out, surface })
}

struct Compiler<'a> {
    scene: &'a Scene,
    mat: &'a str,
    nodes: &'a [&'a Value],
    link_to: &'a HashMap<(usize, String), (usize, String)>,
    /// json node index -> compiled index
    map: HashMap<usize, usize>,
    out: Vec<CNode>,
    images: &'a mut Vec<NodeImage>,
    image_keys: &'a mut HashMap<String, usize>,
    alpha_used: HashMap<usize, bool>,
}

impl Compiler<'_> {
    fn name(&self, j: usize) -> String {
        self.nodes[j].get("name").and_then(|v| v.as_str()).unwrap_or("?").to_string()
    }

    fn link(&mut self, j: usize, socket: &str) -> Result<Src> {
        let ty = self.nodes[j].get("type").and_then(|v| v.as_str()).unwrap_or("").to_string();
        let slot = out_slot(&ty, socket).ok_or_else(|| gap(self.mat, &self.name(j), format!("output '{socket}' of {ty}")))?;
        let n = self.node(j)?;
        Ok(Src::Link(n, slot))
    }

    fn node(&mut self, j: usize) -> Result<usize> {
        if let Some(&n) = self.map.get(&j) {
            return Ok(n);
        }
        let d = self.nodes[j];
        let name = self.name(j);
        let ty = d.get("type").and_then(|v| v.as_str()).unwrap_or("").to_string();
        if !SUPPORTED.contains(&ty.as_str()) || ty == "ShaderNodeOutputMaterial" {
            return Err(gap(self.mat, &name, format!("node type {ty}")));
        }
        let pick = |list: &[&str], key: &str, default: &str| -> Result<u8> {
            let v = prop_str(d, key, default);
            list.iter().position(|x| *x == v).map(|i| i as u8).ok_or_else(|| gap(self.mat, &name, format!("{ty} {key} '{v}'")))
        };
        let kind = match ty.as_str() {
            "ShaderNodeEmission" => Kind::Emission,
            "ShaderNodeAddShader" => Kind::AddShader,
            "ShaderNodeMixShader" => Kind::MixShader,
            "ShaderNodeBsdfPrincipled" => Kind::Principled,
            "ShaderNodeBsdfDiffuse" | "ShaderNodeBsdfGlossy" | "ShaderNodeBsdfTransparent" | "ShaderNodeHoldout" => Kind::NoEmission,
            "ShaderNodeTexImage" => {
                let ext = match prop_str(d, "extension", "REPEAT") {
                    "REPEAT" => Ext::Repeat,
                    "EXTEND" => Ext::Extend,
                    "CLIP" => Ext::Clip,
                    "MIRROR" => Ext::Mirror,
                    e => return Err(gap(self.mat, &name, format!("image extension '{e}'"))),
                };
                let interp = match prop_str(d, "interpolation", "Linear") {
                    "Linear" => Interp::Linear,
                    "Closest" => Interp::Closest,
                    e => return Err(gap(self.mat, &name, format!("image interpolation '{e}'"))),
                };
                let proj = match prop_str(d, "projection", "FLAT") {
                    "FLAT" => Proj::Flat,
                    "BOX" => Proj::Box,
                    e => return Err(gap(self.mat, &name, format!("image projection '{e}'"))),
                };
                let blend = prop(d, "projection_blend").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32;
                let image = match prop(d, "image") {
                    Some(r) if r.is_object() => {
                        let key = format!("{}|{}|{}|{}", r.get("gltf_image").map(|v| v.to_string()).unwrap_or_default(), r.get("filepath").and_then(|v| v.as_str()).unwrap_or(""), r.get("colorspace").and_then(|v| v.as_str()).unwrap_or(""), r.get("alpha_mode").and_then(|v| v.as_str()).unwrap_or(""));
                        match self.image_keys.get(&key) {
                            Some(&i) => Some(i),
                            None => {
                                let im = load_image(self.scene, self.mat, &name, r)?;
                                self.images.push(im);
                                self.image_keys.insert(key, self.images.len() - 1);
                                Some(self.images.len() - 1)
                            }
                        }
                    }
                    _ => None,
                };
                let unassociate = self.alpha_used.contains_key(&j) && image.map(|i| !self.images[i].data).unwrap_or(false);
                Kind::TexImage { image, ext, interp, proj, blend, unassociate }
            }
            "ShaderNodeUVMap" => {
                let n = prop_str(d, "uv_map", "");
                Kind::UvMap { set: uv_set_of(n).ok_or_else(|| gap(self.mat, &name, format!("UV map name '{n}' (names of the glTF importer: UVMap, UVMap.001, ...)")))? }
            }
            "ShaderNodeMapping" => Kind::Mapping { ty: pick(&["POINT", "TEXTURE", "VECTOR", "NORMAL"], "vector_type", "POINT")? },
            "ShaderNodeMix" => {
                let data = match (prop_str(d, "data_type", "FLOAT"), prop_str(d, "factor_mode", "UNIFORM")) {
                    ("FLOAT", _) => 0,
                    ("VECTOR", "UNIFORM") => 1,
                    ("VECTOR", _) => 2,
                    ("RGBA", _) => 3,
                    (t, _) => return Err(gap(self.mat, &name, format!("Mix data type '{t}'"))),
                };
                Kind::Mix { data, blend: pick(MIX_BLENDS, "blend_type", "MIX")?, clamp_f: prop_bool(d, "clamp_factor", true), clamp_r: prop_bool(d, "clamp_result", false) }
            }
            "ShaderNodeRGB" => Kind::Rgb,
            "ShaderNodeValue" => Kind::Value,
            "ShaderNodeMath" => Kind::Math { op: pick(MATH_OPS, "operation", "ADD")?, clamp: prop_bool(d, "use_clamp", false) },
            "ShaderNodeVectorMath" => Kind::VectorMath { op: pick(VMATH_OPS, "operation", "ADD")? },
            "ShaderNodeNewGeometry" => Kind::NewGeometry,
            "ShaderNodeSeparateXYZ" => Kind::SeparateXyz,
            "ShaderNodeCombineXYZ" => Kind::CombineXyz,
            "ShaderNodeMapRange" => {
                if prop_str(d, "data_type", "FLOAT") != "FLOAT" {
                    return Err(gap(self.mat, &name, "Map Range data type FLOAT_VECTOR".into()));
                }
                Kind::MapRange { interp: pick(MAP_RANGE, "interpolation_type", "LINEAR")?, clamp: prop_bool(d, "clamp", true) }
            }
            "ShaderNodeCombineColor" | "ShaderNodeSeparateColor" => {
                let m = prop_str(d, "mode", "RGB");
                if m != "RGB" {
                    return Err(gap(self.mat, &name, format!("colour mode '{m}'")));
                }
                if ty == "ShaderNodeCombineColor" { Kind::CombineColor } else { Kind::SeparateColor }
            }
            "ShaderNodeVertexColor" => {
                let n = prop_str(d, "layer_name", "");
                Kind::VertexColor { layer: color_set_of(n).ok_or_else(|| gap(self.mat, &name, format!("colour attribute name '{n}' (names of the glTF importer: Color, Color.001, ...)")))? }
            }
            "NodeReroute" => Kind::Reroute,
            _ => return Err(gap(self.mat, &name, format!("node type {ty}"))),
        };
        // Constant outputs.
        let out_const = match kind {
            Kind::Rgb => d.get("outputs").and_then(|o| o.get("Color")).and_then(|v| json_v(v, V::C(Vec4::ZERO))).unwrap_or(V::C(Vec4::new(0.5, 0.5, 0.5, 1.0))),
            Kind::Value => d.get("outputs").and_then(|o| o.get("Value")).and_then(|v| v.as_f64()).map(|x| V::F(x as f32)).unwrap_or(V::F(0.0)),
            _ => V::F(0.0),
        };
        // Reserve the index (a tree is acyclic, so a node does not reach itself).
        let idx = self.out.len();
        self.out.push(CNode { kind, ins: vec![], out_const });
        self.map.insert(j, idx);
        let mut ins = vec![];
        for (ident, default) in input_table(&ty) {
            let link = self.link_to.get(&(j, ident.to_string())).cloned();
            let src = match link {
                Some((f, s)) => self.link(f, &s)?,
                None => {
                    let v = d.get("inputs").and_then(|i| i.get(*ident)).and_then(|v| json_v(v, *default)).unwrap_or(*default);
                    Src::Const(v)
                }
            };
            ins.push(src);
        }
        // TexImage: an unlinked Vector is the default UV map (Cycles ATTR_STD_UV).
        if let Kind::TexImage { .. } = kind {
            if !self.link_to.contains_key(&(j, "Vector".to_string())) {
                ins[0] = Src::Const(V::F(f32::NAN));
            }
        }
        self.out[idx].ins = ins;
        Ok(idx)
    }
}

// ------------------------------------------------------------------------------------- evaluation

/// The shading point (Cycles ShaderData for the bake point).
pub struct Shade<'a> {
    pub m: &'a BakeMesh,
    pub tri: usize,
    pub w: [f32; 3],
    /// World position (f32, Cycles P).
    pub p: Vec3,
    /// World smooth normal (sd->N) and true normal (sd->Ng).
    pub n: Vec3,
    pub ng: Vec3,
}

impl<'a> Shade<'a> {
    pub fn new(m: &'a BakeMesh, h: &SurfHit) -> Shade<'a> {
        let t = h.tri as usize;
        let tr = m.tris[t];
        let mut q = DVec3::ZERO;
        for k in 0..3 {
            q += m.obmat.transform_point3(m.pos[tr[k] as usize].as_dvec3()) * h.w[k] as f64;
        }
        let nm = m.normal_matrix();
        let n = (nm * m.shading_normal(t, h.w).as_dvec3()).normalize_or_zero().as_vec3();
        let ng = (nm * m.face_n[t].as_dvec3()).normalize_or_zero().as_vec3();
        Shade { m, tri: t, w: h.w, p: q.as_vec3(), n, ng }
    }

    fn uv(&self, set: usize) -> Vec3 {
        if !self.m.has_uv(set) {
            return Vec3::ZERO;
        }
        let c = self.tri * 3;
        let u = &self.m.uvs[set];
        // Blender UV: v = 1 - v_glTF (importer, f32).
        let f = |k: usize| glam::Vec2::new(u[c + k].x, 1.0 - u[c + k].y);
        let uv = f(0) * self.w[0] + f(1) * self.w[1] + f(2) * self.w[2];
        Vec3::new(uv.x, uv.y, 0.0)
    }

    /// Colour attribute COLOR_<set>: (linear colour, alpha) after the BYTE_COLOR round trip of the importer.
    fn vcol(&self, set: usize) -> (Vec3, f32) {
        let Some(c) = (if set == 0 { self.m.color0.as_ref() } else { None }) else {
            return (Vec3::ZERO, 0.0);
        };
        let k = self.tri * 3;
        let mut rgb = Vec3::ZERO;
        let mut a = 0.0;
        for i in 0..3 {
            let b = byte_color(c[k + i]);
            rgb += b.truncate() * self.w[i];
            a += b.w * self.w[i];
        }
        (rgb, a)
    }
}

/// Blender `unit_float_to_uchar_clamp`.
fn unit_to_u8(v: f32) -> u8 {
    if v <= 0.0 {
        0
    } else if v > 1.0 - 0.5 / 255.0 {
        255
    } else {
        (255.0 * v + 0.5) as u8
    }
}

/// glTF linear colour -> Blender BYTE_COLOR (`linearrgb_to_srgb_uchar4`) -> Cycles linear float.
fn byte_color(c: Vec4) -> Vec4 {
    let b = |x: f32| unit_to_u8(linear_to_srgb(x));
    let r = [b(c.x), b(c.y), b(c.z), unit_to_u8(c.w)];
    let f = 1.0 / 255.0;
    Vec4::new(srgb_to_linear(r[0] as f32 * f), srgb_to_linear(r[1] as f32 * f), srgb_to_linear(r[2] as f32 * f), r[3] as f32 * f)
}

/// Cycles `fastpow_sse2` (bit tricks, `_mm_cvtps_epi32` rounds to nearest even).
fn fastpow(arg: f32, exp: u32, e2coeff: u32) -> f32 {
    let ret = arg * f32::from_bits(e2coeff);
    let ret = (ret.to_bits() as i32) as f32;
    let ret = ret * f32::from_bits(exp);
    f32::from_bits((ret.round_ties_even() as i32) as u32)
}

fn improve_5throot(old: f32, x: f32) -> f32 {
    let a2 = old * old;
    let a4 = a2 * a2;
    let t = x / a4;
    4.0f32.mul_add(old, t) * (1.0 / 5.0)
}

/// Cycles `fastpow24_sse2`: powf(x, 2.4).
fn fastpow24(arg: f32) -> f32 {
    let mut x = fastpow(arg, 0x3F4CCCCD, 0x4F55A7FB);
    let arg2 = arg * arg;
    let arg4 = arg2 * arg2;
    x = improve_5throot(x, arg4);
    x = improve_5throot(x, arg4);
    x = improve_5throot(x, arg4);
    x * (x * x)
}

/// Cycles `color_srgb_to_linear_sse2` (the CPU kernels use SSE2).
pub fn srgb_to_linear_sse2(c: f32) -> f32 {
    if c < 0.04045 {
        (c * (1.0 / 12.92)).max(0.0)
    } else {
        fastpow24((c + 0.055) * (1.0 / 1.055))
    }
}

/// Cycles `frac`: integer part toward minus infinity and the rest.
fn frac(x: f32) -> (f32, i32) {
    let i = (x as i32) - if x < 0.0 { 1 } else { 0 };
    (x - i as f32, i)
}

fn wrap_periodic(x: i32, w: i32) -> i32 {
    let x = x % w;
    if x < 0 { x + w } else { x }
}

fn wrap_mirror(x: i32, w: i32) -> i32 {
    let m = (x + (x < 0) as i32).abs() % (2 * w);
    if m >= w { 2 * w - m - 1 } else { m }
}

impl NodeImage {
    fn read(&self, x: i32, y: i32) -> Vec4 {
        let p = self.px[y as usize * self.w + x as usize];
        let f = 1.0 / 255.0;
        Vec4::new(p[0] as f32 * f, p[1] as f32 * f, p[2] as f32 * f, p[3] as f32 * f)
    }

    fn read_clip(&self, x: i32, y: i32) -> Vec4 {
        if x < 0 || x >= self.w as i32 || y < 0 || y >= self.h as i32 { Vec4::ZERO } else { self.read(x, y) }
    }

    /// `kernel_image_interp` (full image) for `ImageInterpolator<uchar4>`.
    fn interp(&self, u: f32, v: f32, ext: Ext, interp: Interp) -> Vec4 {
        let (w, h) = (self.w as i32, self.h as i32);
        let x = u * self.w as f32;
        let y = v * self.h as f32;
        match interp {
            Interp::Closest => {
                let (_, mut ix) = frac(x);
                let (_, mut iy) = frac(y);
                match ext {
                    Ext::Repeat => {
                        ix = wrap_periodic(ix, w);
                        iy = wrap_periodic(iy, h);
                    }
                    Ext::Clip => {
                        if ix < 0 || ix >= w || iy < 0 || iy >= h {
                            return Vec4::ZERO;
                        }
                    }
                    Ext::Extend => {
                        ix = ix.clamp(0, w - 1);
                        iy = iy.clamp(0, h - 1);
                    }
                    Ext::Mirror => {
                        ix = wrap_mirror(ix, w);
                        iy = wrap_mirror(iy, h);
                    }
                }
                self.read(ix, iy)
            }
            Interp::Linear => {
                let (tx, mut ix) = frac(x - 0.5);
                let (ty, mut iy) = frac(y - 0.5);
                let (nix, niy);
                match ext {
                    Ext::Repeat => {
                        ix = wrap_periodic(ix, w);
                        nix = wrap_periodic(ix + 1, w);
                        iy = wrap_periodic(iy, h);
                        niy = wrap_periodic(iy + 1, h);
                    }
                    Ext::Clip => {
                        if ix < -1 || ix >= w || iy < -1 || iy >= h {
                            return Vec4::ZERO;
                        }
                        let (nix, niy) = (ix + 1, iy + 1);
                        return self.read_clip(ix, iy) * ((1.0 - ty) * (1.0 - tx)) + self.read_clip(nix, iy) * ((1.0 - ty) * tx) + self.read_clip(ix, niy) * (ty * (1.0 - tx)) + self.read_clip(nix, niy) * (ty * tx);
                    }
                    Ext::Extend => {
                        nix = (ix + 1).clamp(0, w - 1);
                        ix = ix.clamp(0, w - 1);
                        niy = (iy + 1).clamp(0, h - 1);
                        iy = iy.clamp(0, h - 1);
                    }
                    Ext::Mirror => {
                        nix = wrap_mirror(ix + 1, w);
                        ix = wrap_mirror(ix, w);
                        niy = wrap_mirror(iy + 1, h);
                        iy = wrap_mirror(iy, h);
                    }
                }
                self.read(ix, iy) * ((1.0 - ty) * (1.0 - tx)) + self.read(nix, iy) * ((1.0 - ty) * tx) + self.read(ix, niy) * (ty * (1.0 - tx)) + self.read(nix, niy) * (ty * tx)
            }
        }
    }
}

/// `svm_image_texture`.
fn image_texture(img: &NodeImage, u: f32, v: f32, ext: Ext, interp: Interp, unassociate: bool) -> Vec4 {
    let mut r = img.interp(u, v, ext, interp);
    let alpha = r.w;
    if unassociate && alpha != 1.0 && alpha != 0.0 {
        r /= alpha;
        r.w = alpha;
    }
    if img.srgb {
        r = Vec4::new(srgb_to_linear_sse2(r.x), srgb_to_linear_sse2(r.y), srgb_to_linear_sse2(r.z), r.w);
    }
    r
}

/// Missing image (Cycles IMAGE_MISSING_RGBA).
const MISSING: Vec4 = Vec4::new(1.0, 0.0, 1.0, 1.0);

fn saturate(x: f32) -> f32 {
    x.clamp(0.0, 1.0)
}

fn interp3(a: Vec3, b: Vec3, t: f32) -> Vec3 {
    a + t * (b - a)
}

fn svm_mix(blend: u8, t: f32, c1: Vec3, c2: Vec3) -> Vec3 {
    match blend {
        0 => interp3(c1, c2, t),
        1 => interp3(c1, c1 + c2, t),
        2 => interp3(c1, c1 * c2, t),
        3 => interp3(c1, c1 - c2, t),
        4 => {
            let tm = 1.0 - t;
            Vec3::ONE - (Vec3::splat(tm) + t * (Vec3::ONE - c2)) * (Vec3::ONE - c1)
        }
        5 => {
            let tm = 1.0 - t;
            let d = |a: f32, b: f32| if b != 0.0 { tm * a + t * a / b } else { a };
            Vec3::new(d(c1.x, c2.x), d(c1.y, c2.y), d(c1.z, c2.z))
        }
        6 => interp3(c1, (c1 - c2).abs(), t),
        7 => interp3(c1, c1.min(c2), t),
        8 => interp3(c1, c1.max(c2), t),
        _ => {
            let tm = 1.0 - t;
            let o = |a: f32, b: f32| if a < 0.5 { a * (tm + 2.0 * t * b) } else { 1.0 - (tm + 2.0 * t * (1.0 - b)) * (1.0 - a) };
            Vec3::new(o(c1.x, c2.x), o(c1.y, c2.y), o(c1.z, c2.z))
        }
    }
}

fn safe_divide(a: f32, b: f32) -> f32 {
    if b != 0.0 { a / b } else { 0.0 }
}

fn safe_powf(a: f32, b: f32) -> f32 {
    if a < 0.0 && b != (b as i32) as f32 {
        return 0.0;
    }
    a.powf(b)
}

fn svm_math(op: u8, a: f32, b: f32, c: f32) -> f32 {
    match op {
        0 => a + b,
        1 => a - b,
        2 => a * b,
        3 => safe_divide(a, b),
        4 => a * b + c,
        5 => safe_powf(a, b),
        6 => a.min(b),
        7 => a.max(b),
        8 => a.abs(),
        9 => (a < b) as u8 as f32,
        _ => (a > b) as u8 as f32,
    }
}

fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    if x < e0 {
        0.0
    } else if x >= e1 {
        1.0
    } else {
        let t = (x - e0) / (e1 - e0);
        (3.0 - 2.0 * t) * (t * t)
    }
}

fn smootherstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = safe_divide(x - e0, e1 - e0).clamp(0.0, 1.0);
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

/// Cycles `euler_to_transform` rows (XYZ order).
fn euler_rows(e: Vec3) -> [Vec3; 3] {
    let (cx, cy, cz) = (e.x.cos(), e.y.cos(), e.z.cos());
    let (sx, sy, sz) = (e.x.sin(), e.y.sin(), e.z.sin());
    [
        Vec3::new(cy * cz, sy * sx * cz - cx * sz, sy * cx * cz + sx * sz),
        Vec3::new(cy * sz, sy * sx * sz + cx * cz, sy * cx * sz - sx * cz),
        Vec3::new(-sy, cy * sx, cy * cx),
    ]
}

fn xf_dir(r: &[Vec3; 3], a: Vec3) -> Vec3 {
    Vec3::new(r[0].dot(a), r[1].dot(a), r[2].dot(a))
}

fn xf_dir_t(r: &[Vec3; 3], a: Vec3) -> Vec3 {
    r[0] * a.x + r[1] * a.y + r[2] * a.z
}

fn safe_div3(a: Vec3, b: Vec3) -> Vec3 {
    Vec3::new(safe_divide(a.x, b.x), safe_divide(a.y, b.y), safe_divide(a.z, b.z))
}

fn safe_normalize(a: Vec3) -> Vec3 {
    let l = a.length();
    if l != 0.0 { a / l } else { a }
}

type Memo = Vec<Option<[V; 4]>>;

impl Tree {
    /// Emission of the Surface shader (Cycles EMIT pass value), linear RGB.
    pub fn emission(&self, imgs: &[NodeImage], sd: &Shade) -> Vec3 {
        let Some(s) = self.surface else { return Vec3::ZERO };
        let mut memo: Memo = vec![None; self.nodes.len()];
        self.shader(imgs, sd, &s, &mut memo)
    }

    fn shader(&self, imgs: &[NodeImage], sd: &Shade, s: &Src, memo: &mut Memo) -> Vec3 {
        let Src::Link(n, _) = *s else { return Vec3::ZERO };
        let node = &self.nodes[n];
        match node.kind {
            Kind::Emission => {
                let c = self.input(imgs, sd, &node.ins[0], memo).c().truncate();
                let st = self.input(imgs, sd, &node.ins[1], memo).f();
                c * st
            }
            Kind::Principled => {
                let c = self.input(imgs, sd, &node.ins[0], memo).c().truncate();
                let st = self.input(imgs, sd, &node.ins[1], memo).f();
                c * st
            }
            Kind::AddShader => self.shader(imgs, sd, &node.ins[0], memo) + self.shader(imgs, sd, &node.ins[1], memo),
            Kind::MixShader => {
                let f = saturate(self.input(imgs, sd, &node.ins[0], memo).f());
                let a = self.shader(imgs, sd, &node.ins[1], memo);
                let b = self.shader(imgs, sd, &node.ins[2], memo);
                a * (1.0 - f) + b * f
            }
            Kind::Reroute => self.shader(imgs, sd, &node.ins[0], memo),
            _ => Vec3::ZERO,
        }
    }

    fn input(&self, imgs: &[NodeImage], sd: &Shade, s: &Src, memo: &mut Memo) -> V {
        match *s {
            Src::Const(v) => v,
            Src::Link(n, slot) => self.eval(imgs, sd, n, memo)[slot],
        }
    }

    fn eval(&self, imgs: &[NodeImage], sd: &Shade, n: usize, memo: &mut Memo) -> [V; 4] {
        if let Some(v) = memo[n] {
            return v;
        }
        let node = &self.nodes[n];
        let z = V::F(0.0);
        let i = |k: usize, memo: &mut Memo| self.input(imgs, sd, &node.ins[k], memo);
        let out: [V; 4] = match node.kind {
            Kind::TexImage { image, ext, interp, proj, blend, unassociate } => {
                let co = match node.ins[0] {
                    Src::Const(V::F(x)) if x.is_nan() => sd.uv(0),
                    _ => i(0, memo).v3(),
                };
                let f = match image {
                    None => MISSING,
                    Some(im) => {
                        let img = &imgs[im];
                        match proj {
                            Proj::Flat => image_texture(img, co.x, co.y, ext, interp, unassociate),
                            Proj::Box => box_texture(img, sd, co, blend, ext, interp, unassociate),
                        }
                    }
                };
                [V::C(f.truncate().extend(1.0)), V::F(f.w), z, z]
            }
            Kind::UvMap { set } => [V::V3(sd.uv(set)), z, z, z],
            Kind::Mapping { ty } => {
                let v = i(0, memo).v3();
                let loc = i(1, memo).v3();
                let rot = euler_rows(i(2, memo).v3());
                let sc = i(3, memo).v3();
                let r = match ty {
                    0 => xf_dir(&rot, v * sc) + loc,
                    1 => safe_div3(xf_dir_t(&rot, v - loc), sc),
                    2 => xf_dir(&rot, v * sc),
                    _ => safe_normalize(xf_dir(&rot, safe_div3(v, sc))),
                };
                [V::V3(r), z, z, z]
            }
            Kind::Mix { data, blend, clamp_f, clamp_r } => match data {
                0 => {
                    let mut t = i(0, memo).f();
                    if clamp_f {
                        t = saturate(t);
                    }
                    let (a, b) = (i(2, memo).f(), i(3, memo).f());
                    [V::F(a * (1.0 - t) + b * t), z, z, z]
                }
                1 | 2 => {
                    let t = if data == 1 { Vec3::splat(i(0, memo).f()) } else { i(1, memo).v3() };
                    let t = if clamp_f { t.clamp(Vec3::ZERO, Vec3::ONE) } else { t };
                    let (a, b) = (i(4, memo).v3(), i(5, memo).v3());
                    [z, V::V3(a * (Vec3::ONE - t) + b * t), z, z]
                }
                _ => {
                    let mut t = i(0, memo).f();
                    if clamp_f {
                        t = saturate(t);
                    }
                    let (a, b) = (i(6, memo).c().truncate(), i(7, memo).c().truncate());
                    let mut r = svm_mix(blend, t, a, b);
                    if clamp_r {
                        r = r.clamp(Vec3::ZERO, Vec3::ONE);
                    }
                    [z, z, V::C(r.extend(1.0)), z]
                }
            },
            Kind::Rgb | Kind::Value => [node.out_const, z, z, z],
            Kind::Math { op, clamp } => {
                let (a, b, c) = (i(0, memo).f(), i(1, memo).f(), i(2, memo).f());
                let mut r = svm_math(op, a, b, c);
                if clamp {
                    r = saturate(r);
                }
                [V::F(r), z, z, z]
            }
            Kind::VectorMath { op } => {
                let (a, b) = (i(0, memo).v3(), i(1, memo).v3());
                let s = i(3, memo).f();
                let (v, f) = match op {
                    0 => (a + b, 0.0),
                    1 => (a - b, 0.0),
                    2 => (a * b, 0.0),
                    3 => (safe_div3(a, b), 0.0),
                    4 => (a * s, 0.0),
                    5 => (Vec3::ZERO, a.dot(b)),
                    6 => (Vec3::ZERO, a.length()),
                    _ => (safe_normalize(a), 0.0),
                };
                [V::V3(v), V::F(f), z, z]
            }
            Kind::NewGeometry => [V::V3(sd.p), V::V3(sd.n), V::V3(sd.ng), V::F(0.0)],
            Kind::SeparateXyz => {
                let v = i(0, memo).v3();
                [V::F(v.x), V::F(v.y), V::F(v.z), z]
            }
            Kind::SeparateColor => {
                let v = i(0, memo).c();
                [V::F(v.x), V::F(v.y), V::F(v.z), z]
            }
            Kind::CombineXyz => [V::V3(Vec3::new(i(0, memo).f(), i(1, memo).f(), i(2, memo).f())), z, z, z],
            Kind::CombineColor => [V::C(Vec4::new(i(0, memo).f(), i(1, memo).f(), i(2, memo).f(), 1.0)), z, z, z],
            Kind::MapRange { interp, clamp } => {
                let value = i(0, memo).f();
                let (fmin, fmax, tmin, tmax, steps) = (i(1, memo).f(), i(2, memo).f(), i(3, memo).f(), i(4, memo).f(), i(5, memo).f());
                let mut r = if fmax != fmin {
                    let factor = match interp {
                        0 => (value - fmin) / (fmax - fmin),
                        1 => {
                            let f = (value - fmin) / (fmax - fmin);
                            if steps > 0.0 { (f * (steps + 1.0)).floor() / steps } else { 0.0 }
                        }
                        2 => {
                            if fmin > fmax { 1.0 - smoothstep(fmax, fmin, value) } else { smoothstep(fmin, fmax, value) }
                        }
                        _ => {
                            if fmin > fmax { 1.0 - smootherstep(fmax, fmin, value) } else { smootherstep(fmin, fmax, value) }
                        }
                    };
                    tmin + factor * (tmax - tmin)
                } else {
                    0.0
                };
                // MapRangeNode::compile adds a clamp node for LINEAR and STEPPED (CLAMP_RANGE).
                if clamp && interp <= 1 {
                    r = if tmin > tmax { r.clamp(tmax, tmin) } else { r.clamp(tmin, tmax) };
                }
                [V::F(r), z, z, z]
            }
            Kind::VertexColor { layer } => {
                let (c, a) = sd.vcol(layer);
                [V::C(c.extend(1.0)), V::F(a), z, z]
            }
            Kind::Reroute => [i(0, memo), z, z, z],
            _ => [z, z, z, z],
        };
        memo[n] = Some(out);
        out
    }
}

/// `svm_node_tex_image_box`.
fn box_texture(img: &NodeImage, sd: &Shade, co: Vec3, blend: f32, ext: Ext, interp: Interp, unassociate: bool) -> Vec4 {
    // Object space normal: object_inverse_normal_transform = safe_normalize(transpose(tfm) * N).
    let m3 = DMat3::from_mat4(sd.m.obmat).as_mat3();
    let n = safe_normalize(m3.transpose() * sd.n);
    let signed_n = n;
    let mut n = n.abs();
    n /= n.x + n.y + n.z;
    let mut weight = Vec3::ZERO;
    let limit = 0.5 * (1.0 + blend);
    if n.x > limit * (n.x + n.y) && n.x > limit * (n.x + n.z) {
        weight.x = 1.0;
    } else if n.y > limit * (n.x + n.y) && n.y > limit * (n.y + n.z) {
        weight.y = 1.0;
    } else if n.z > limit * (n.x + n.z) && n.z > limit * (n.y + n.z) {
        weight.z = 1.0;
    } else if blend > 0.0 {
        if n.z < (1.0 - limit) * (n.y + n.x) {
            weight.x = n.x / (n.x + n.y);
            weight.x = saturate((weight.x - 0.5 * (1.0 - blend)) / blend);
            weight.y = 1.0 - weight.x;
        } else if n.x < (1.0 - limit) * (n.y + n.z) {
            weight.y = n.y / (n.y + n.z);
            weight.y = saturate((weight.y - 0.5 * (1.0 - blend)) / blend);
            weight.z = 1.0 - weight.y;
        } else if n.y < (1.0 - limit) * (n.x + n.z) {
            weight.x = n.x / (n.x + n.z);
            weight.x = saturate((weight.x - 0.5 * (1.0 - blend)) / blend);
            weight.z = 1.0 - weight.x;
        } else {
            weight.x = ((2.0 - limit) * n.x + (limit - 1.0)) / (2.0 * limit - 1.0);
            weight.y = ((2.0 - limit) * n.y + (limit - 1.0)) / (2.0 * limit - 1.0);
            weight.z = ((2.0 - limit) * n.z + (limit - 1.0)) / (2.0 * limit - 1.0);
        }
    } else {
        weight.x = 1.0;
    }
    let mut f = Vec4::ZERO;
    if weight.x > 0.0 {
        let u = if signed_n.x < 0.0 { 1.0 - co.y } else { co.y };
        f += weight.x * image_texture(img, u, co.z, ext, interp, unassociate);
    }
    if weight.y > 0.0 {
        let u = if signed_n.y > 0.0 { 1.0 - co.x } else { co.x };
        f += weight.y * image_texture(img, u, co.z, ext, interp, unassociate);
    }
    if weight.z > 0.0 {
        let u = if signed_n.z > 0.0 { 1.0 - co.y } else { co.y };
        f += weight.z * image_texture(img, u, co.x, ext, interp, unassociate);
    }
    f
}

/// Pass emission for all texels: the node tree of the hit material when it has one, else the glTF
/// material value (`passes::material_value`).
pub fn evaluate(low: &BakeMesh, high: &HighSet, hits: &[Option<SurfHit>], mats: &Materials, nm: &NodeMats) -> Vec<Option<Vec4>> {
    hits.par_iter()
        .map(|h| {
            let h = h.as_ref()?;
            let m = hit_mesh(low, high, h);
            let mi = m.prims[m.tri_prim[h.tri as usize] as usize].material;
            Some(match mi.and_then(|i| nm.trees.get(&i)) {
                Some(tree) => tree.emission(&nm.images, &Shade::new(m, h)).extend(1.0),
                None => material_value(Pass::Emission, m, h, mats, ""),
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fastpow24_close_to_powf() {
        for i in 1..1000 {
            let x = i as f32 / 999.0 * 1.06;
            let a = fastpow24(x);
            let b = x.powf(2.4);
            assert!((a - b).abs() <= 2e-6 * b.max(1e-3), "{x}: {a} vs {b}");
        }
        assert_eq!(srgb_to_linear_sse2(0.0), 0.0);
        assert!((srgb_to_linear_sse2(1.0) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn byte_color_alpha_quantized() {
        let c = byte_color(Vec4::new(0.2, 0.5, 1.0, 0.3));
        assert_eq!(c.w, 77.0 / 255.0);
        assert!((c.z - 1.0).abs() < 1e-6);
    }

    #[test]
    fn mix_and_map_range() {
        assert_eq!(svm_mix(2, 1.0, Vec3::new(0.5, 0.5, 0.5), Vec3::new(0.2, 0.4, 1.0)), Vec3::new(0.5, 0.5, 0.5) + 1.0 * (Vec3::new(0.1, 0.2, 0.5) - Vec3::new(0.5, 0.5, 0.5)));
        assert_eq!(smoothstep(-2.0, 10.0, -3.0), 0.0);
        assert_eq!(smoothstep(-2.0, 10.0, 10.0), 1.0);
        assert!((smoothstep(-2.0, 10.0, 4.0) - 0.5).abs() < 1e-6);
    }

    #[test]
    fn image_linear_repeat_wraps() {
        let img = NodeImage { w: 2, h: 1, px: vec![[0, 0, 0, 255], [255, 255, 255, 255]], srgb: false, data: true };
        // u = 0: halfway between the last and the first texel (periodic).
        let v = img.interp(0.0, 0.5, Ext::Repeat, Interp::Linear);
        assert!((v.x - 0.5).abs() < 1e-6);
        let v = img.interp(0.0, 0.5, Ext::Extend, Interp::Linear);
        assert_eq!(v.x, 0.0);
    }
}
