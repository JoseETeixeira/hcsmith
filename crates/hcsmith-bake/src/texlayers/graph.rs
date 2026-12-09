//! Shader node graph of `texture_layers`: JSON parse, Ucupaint layer stack compile, evaluation.
//!
//! The nodes are ports of the Cycles SVM nodes (Blender v5.2.0, Apache-2.0): `svm/math_util.h`
//! (`svm_math`), `svm/color_util.h` (`svm_mix`), `svm/mix.h`, `svm/ramp_util.h` (`rgb_ramp_lookup`),
//! `svm/invert.h`, `svm/mapping_util.h`, `svm/map_range.h`, `svm/clamp.h`, `svm/ao.h`, `svm/displace.h`
//! (`svm_node_set_bump`), `svm/normal_map` part of `svm/tex_coord.h`, `svm/noisetex.h`, `svm/image.h`.
//! Socket type conversions follow `svm/convert.h`: colour to float = scene-linear luminance, vector to
//! float = average, float to colour or vector = (f, f, f).
//!
//! The layer stack (Ucupaint `yp` model: channels, layers, masks, modifiers, blend modes) compiles into
//! the same nodes that Ucupaint generates: a Mix node per layer and channel, masks multiplied into the
//! layer factor, the height channel through a Bump node into the normal.

use super::image::{Extension, Image, Interp};
use super::noise::{NoiseParams, noise_texture};
use hcsmith_core::{Error, Result};
use serde_json::{Map, Value};
use std::collections::HashMap;

/// Luminance of the Blender 5.2 OCIO config (scene linear Rec.709, `rgb_to_y`).
pub const RGB_TO_Y: [f32; 3] = [0.212_672_9, 0.715_152_2, 0.072_175];

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Kind {
    Float,
    Color,
    Vector,
}

pub type V4 = [f32; 4];

#[derive(Clone, Copy, Debug)]
pub struct Ref {
    pub node: usize,
    pub socket: u8,
}

#[derive(Clone, Debug)]
pub enum Input {
    Const(V4, Kind),
    Link(Ref),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MathOp {
    Add,
    Subtract,
    Multiply,
    Divide,
    Power,
    Logarithm,
    Sqrt,
    InvSqrt,
    Absolute,
    Minimum,
    Maximum,
    LessThan,
    GreaterThan,
    Round,
    Floor,
    Ceil,
    Fraction,
    Modulo,
    FlooredModulo,
    Trunc,
    Snap,
    Sine,
    Cosine,
    Tangent,
    Arctan2,
    Sign,
    Exponent,
    Compare,
    MultiplyAdd,
    SmoothMin,
    SmoothMax,
}

const MATH_OPS: &[(&str, MathOp)] = &[
    ("ADD", MathOp::Add),
    ("SUBTRACT", MathOp::Subtract),
    ("MULTIPLY", MathOp::Multiply),
    ("DIVIDE", MathOp::Divide),
    ("POWER", MathOp::Power),
    ("LOGARITHM", MathOp::Logarithm),
    ("SQRT", MathOp::Sqrt),
    ("INVERSE_SQRT", MathOp::InvSqrt),
    ("ABSOLUTE", MathOp::Absolute),
    ("MINIMUM", MathOp::Minimum),
    ("MAXIMUM", MathOp::Maximum),
    ("LESS_THAN", MathOp::LessThan),
    ("GREATER_THAN", MathOp::GreaterThan),
    ("ROUND", MathOp::Round),
    ("FLOOR", MathOp::Floor),
    ("CEIL", MathOp::Ceil),
    ("FRACT", MathOp::Fraction),
    ("MODULO", MathOp::Modulo),
    ("FLOORED_MODULO", MathOp::FlooredModulo),
    ("TRUNC", MathOp::Trunc),
    ("SNAP", MathOp::Snap),
    ("SINE", MathOp::Sine),
    ("COSINE", MathOp::Cosine),
    ("TANGENT", MathOp::Tangent),
    ("ARCTAN2", MathOp::Arctan2),
    ("SIGN", MathOp::Sign),
    ("EXPONENT", MathOp::Exponent),
    ("COMPARE", MathOp::Compare),
    ("MULTIPLY_ADD", MathOp::MultiplyAdd),
    ("SMOOTH_MIN", MathOp::SmoothMin),
    ("SMOOTH_MAX", MathOp::SmoothMax),
];

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Blend {
    Mix,
    Add,
    Multiply,
    Screen,
    Overlay,
    Subtract,
    Divide,
    Difference,
    Exclusion,
    Darken,
    Lighten,
    Dodge,
    Burn,
    Hue,
    Saturation,
    Value,
    Color,
    SoftLight,
    LinearLight,
}

pub const BLENDS: &[(&str, Blend)] = &[
    ("MIX", Blend::Mix),
    ("ADD", Blend::Add),
    ("MULTIPLY", Blend::Multiply),
    ("SCREEN", Blend::Screen),
    ("OVERLAY", Blend::Overlay),
    ("SUBTRACT", Blend::Subtract),
    ("DIVIDE", Blend::Divide),
    ("DIFFERENCE", Blend::Difference),
    ("EXCLUSION", Blend::Exclusion),
    ("DARKEN", Blend::Darken),
    ("LIGHTEN", Blend::Lighten),
    ("DODGE", Blend::Dodge),
    ("BURN", Blend::Burn),
    ("HUE", Blend::Hue),
    ("SATURATION", Blend::Saturation),
    ("VALUE", Blend::Value),
    ("COLOR", Blend::Color),
    ("SOFT_LIGHT", Blend::SoftLight),
    ("LINEAR_LIGHT", Blend::LinearLight),
];

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum TexCo {
    Uv(usize),
    Object,
    Generated,
    Normal,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum GeoOut {
    Position,
    Normal,
    TrueNormal,
}

#[derive(Clone, Debug)]
pub enum Node {
    Const(V4, Kind),
    TexCoord(TexCo),
    Geometry(GeoOut),
    /// Generic attribute (glTF custom attribute or COLOR_n). Sockets: color, vector, fac, alpha.
    Attribute(String),
    /// Vertex colour COLOR_0. Sockets: color, alpha.
    VertexColor,
    Mapping {
        vector: Input,
        kind: u8,
        location: Input,
        rotation: Input,
        scale: Input,
    },
    /// Image texture. Sockets: color, alpha.
    Image {
        image: usize,
        vector: Option<Input>,
        box_blend: Option<f32>,
        interp: Interp,
        ext: Extension,
    },
    /// Noise texture (3D fBM). Sockets: fac, color.
    Noise {
        vector: Option<Input>,
        scale: Input,
        detail: Input,
        roughness: Input,
        lacunarity: Input,
        distortion: Input,
        normalize: bool,
    },
    Math {
        op: MathOp,
        a: Input,
        b: Input,
        c: Input,
        clamp: bool,
    },
    Mix {
        blend: Blend,
        fac: Input,
        a: Input,
        b: Input,
        clamp_factor: bool,
        clamp_result: bool,
        float: bool,
    },
    /// Color ramp: table of 256 RGBA entries. Sockets: color, alpha.
    Ramp {
        fac: Input,
        table: Vec<V4>,
        interpolate: bool,
    },
    RgbToBw(Input),
    Invert {
        fac: Input,
        color: Input,
    },
    SeparateXyz(Input),
    CombineXyz(Input, Input, Input),
    MapRange {
        value: Input,
        from_min: Input,
        from_max: Input,
        to_min: Input,
        to_max: Input,
        clamp: bool,
    },
    Clamp {
        value: Input,
        min: Input,
        max: Input,
    },
    /// Ambient Occlusion node. Sockets: color, ao.
    Ao {
        color: Input,
        distance: Input,
        normal: Option<Input>,
        samples: u32,
        only_local: bool,
        inside: bool,
    },
    /// Tissue curvature weight of the vertices (0.5 flat), interpolated.
    Curvature,
    Bump {
        strength: Input,
        distance: Input,
        height: Input,
        normal: Option<Input>,
        invert: bool,
        filter_width: f32,
    },
    /// Bevel node (`svm_bevel`): normal averaged over the surface within `radius`.
    Bevel {
        radius: Input,
        samples: u32,
        normal: Option<Input>,
    },
    /// Ucupaint edge detect mask: Bevel normal against the shading normal (`cross` or `dot`).
    EdgeDetect {
        radius: Input,
        samples: u32,
        dot: bool,
    },
    NormalMap {
        color: Input,
        strength: Input,
        uv_set: usize,
    },
}

pub struct Graph {
    pub nodes: Vec<Node>,
    pub names: HashMap<String, usize>,
    pub images: Vec<Image>,
    pub image_names: HashMap<String, usize>,
    pub outputs: Vec<(String, Input)>,
    /// UV sets that need MikkTSpace tangents (normal map nodes).
    pub tangent_sets: Vec<usize>,
    pub uses_curvature: bool,
}

/// Output channels of a stack (Ucupaint channel names).
pub const CHANNELS: &[&str] = &[
    "base_color",
    "roughness",
    "metallic",
    "ao",
    "height",
    "normal",
    "emission",
    "alpha",
];

fn err<T>(s: impl Into<String>) -> Result<T> {
    Err(Error::msg(format!("texture_layers: {}", s.into())))
}

fn f(v: &Value) -> Option<f32> {
    v.as_f64().map(|x| x as f32)
}

fn arr(v: &Value) -> Option<Vec<f32>> {
    v.as_array().map(|a| a.iter().filter_map(f).collect())
}

pub fn node_kind(n: &Node, socket: u8) -> Kind {
    match n {
        Node::Const(_, k) => *k,
        Node::TexCoord(_)
        | Node::Geometry(_)
        | Node::Mapping { .. }
        | Node::CombineXyz(..)
        | Node::Bump { .. }
        | Node::NormalMap { .. }
        | Node::Bevel { .. } => Kind::Vector,
        Node::Attribute(_) => match socket {
            0 => Kind::Color,
            1 => Kind::Vector,
            _ => Kind::Float,
        },
        Node::VertexColor | Node::Image { .. } | Node::Ramp { .. } => {
            if socket == 0 {
                Kind::Color
            } else {
                Kind::Float
            }
        }
        Node::Noise { .. } => {
            if socket == 0 {
                Kind::Float
            } else {
                Kind::Color
            }
        }
        Node::Ao { .. } => {
            if socket == 0 {
                Kind::Color
            } else {
                Kind::Float
            }
        }
        Node::Mix { float, .. } => {
            if *float {
                Kind::Float
            } else {
                Kind::Color
            }
        }
        Node::Invert { .. } => Kind::Color,
        Node::Math { .. }
        | Node::RgbToBw(_)
        | Node::SeparateXyz(_)
        | Node::MapRange { .. }
        | Node::Clamp { .. }
        | Node::Curvature
        | Node::EdgeDetect { .. } => Kind::Float,
    }
}

fn socket_index(n: &Node, s: &str) -> Option<u8> {
    let s = s.to_ascii_lowercase();
    Some(match n {
        Node::Attribute(_) => match s.as_str() {
            "color" => 0,
            "vector" => 1,
            "fac" => 2,
            "alpha" => 3,
            _ => return None,
        },
        Node::VertexColor | Node::Image { .. } | Node::Ramp { .. } => match s.as_str() {
            "color" => 0,
            "alpha" => 1,
            _ => return None,
        },
        Node::Noise { .. } => match s.as_str() {
            "fac" => 0,
            "color" => 1,
            _ => return None,
        },
        Node::Ao { .. } => match s.as_str() {
            "color" => 0,
            "ao" => 1,
            _ => return None,
        },
        Node::SeparateXyz(_) => match s.as_str() {
            "x" => 0,
            "y" => 1,
            "z" => 2,
            _ => return None,
        },
        _ => {
            if s.is_empty()
                || s == "value"
                || s == "result"
                || s == "vector"
                || s == "normal"
                || s == "color"
                || s == "fac"
            {
                0
            } else {
                return None;
            }
        }
    })
}

/// Default socket of a node reference "@name" (Blender: the first output).
fn default_socket(_n: &Node) -> u8 {
    0
}

/// Parse context: JSON node definitions are compiled on demand (named nodes may refer to each other).
pub struct Builder<'a> {
    pub g: Graph,
    defs: &'a Map<String, Value>,
    pending: Vec<String>,
    load_image: &'a dyn Fn(&str, bool) -> Result<Image>,
}

impl<'a> Builder<'a> {
    fn add(&mut self, n: Node) -> usize {
        if let Node::NormalMap { uv_set, .. } = &n {
            if !self.g.tangent_sets.contains(uv_set) {
                self.g.tangent_sets.push(*uv_set);
            }
        }
        if matches!(n, Node::Curvature) {
            self.g.uses_curvature = true;
        }
        self.g.nodes.push(n);
        self.g.nodes.len() - 1
    }

    fn named(&mut self, name: &str) -> Result<usize> {
        if let Some(&i) = self.g.names.get(name) {
            return Ok(i);
        }
        if self.pending.iter().any(|p| p == name) {
            return err(format!(
                "node '{name}' refers to itself (cycle: {} -> {name})",
                self.pending.join(" -> ")
            ));
        }
        let defs: &'a Map<String, Value> = self.defs;
        let Some(def) = defs.get(name) else {
            let known: Vec<&String> = defs.keys().collect();
            return err(format!("unknown node '@{name}'. Nodes: {known:?}"));
        };
        self.pending.push(name.to_string());
        let n = self.node(def, name)?;
        self.pending.pop();
        let i = self.add(n);
        self.g.names.insert(name.to_string(), i);
        Ok(i)
    }

    /// An input: number, [r,g,b(,a)] / [x,y,z], "@node" / "@node:socket", or an inline node object.
    pub fn input(&mut self, v: &Value, want: Kind, what: &str) -> Result<Input> {
        match v {
            Value::Number(_) => {
                let x = f(v).unwrap();
                Ok(Input::Const([x, x, x, 1.0], Kind::Float))
            }
            Value::Bool(b) => {
                let x = if *b { 1.0 } else { 0.0 };
                Ok(Input::Const([x, x, x, 1.0], Kind::Float))
            }
            Value::Array(_) => {
                let a = arr(v).unwrap_or_default();
                if a.len() < 3 || a.len() > 4 {
                    return err(format!(
                        "{what}: a colour/vector constant has 3 or 4 numbers, got {v}"
                    ));
                }
                Ok(Input::Const(
                    [a[0], a[1], a[2], *a.get(3).unwrap_or(&1.0)],
                    if want == Kind::Vector {
                        Kind::Vector
                    } else {
                        Kind::Color
                    },
                ))
            }
            Value::String(s) => {
                let Some(r) = s.strip_prefix('@') else {
                    return err(format!(
                        "{what}: a node reference starts with '@' (for example \"@noise1\" or \"@img:alpha\"), got \"{s}\""
                    ));
                };
                let (name, sock) = match r.split_once(':') {
                    Some((a, b)) => (a, Some(b)),
                    None => (r, None),
                };
                let i = self.named(name)?;
                let socket = match sock {
                    None => default_socket(&self.g.nodes[i]),
                    Some(sn) => socket_index(&self.g.nodes[i], sn).ok_or_else(|| {
                        Error::msg(format!(
                            "texture_layers: {what}: node '{name}' has no output '{sn}'"
                        ))
                    })?,
                };
                Ok(Input::Link(Ref { node: i, socket }))
            }
            Value::Object(o) => {
                let sock = o
                    .get("output")
                    .and_then(|s| s.as_str())
                    .map(|s| s.to_string());
                let n = self.node(v, what)?;
                let i = self.add(n);
                let socket = match (&self.g.nodes[i], sock) {
                    (Node::TexCoord(_), _) | (Node::Geometry(_), _) => 0,
                    (nd, Some(sn)) => socket_index(nd, &sn).unwrap_or(0),
                    (nd, None) => default_socket(nd),
                };
                Ok(Input::Link(Ref { node: i, socket }))
            }
            Value::Null => err(format!("{what}: missing input")),
        }
    }

    fn opt_input(
        &mut self,
        o: &Map<String, Value>,
        k: &str,
        default: Value,
        want: Kind,
        what: &str,
    ) -> Result<Input> {
        match o.get(k) {
            Some(v) => self.input(v, want, &format!("{what}.{k}")),
            None => self.input(&default, want, &format!("{what}.{k}")),
        }
    }

    pub fn image_index(&mut self, v: &Value, what: &str) -> Result<usize> {
        // "name" (from "images") or {"path": ..., "colorspace": ...}.
        let (key, path, srgb) = match v {
            Value::String(s) => match self.g.image_names.get(s) {
                Some(&i) => return Ok(i),
                None => (s.clone(), s.clone(), true),
            },
            Value::Object(o) => {
                let p = o.get("path").and_then(|p| p.as_str()).ok_or_else(|| {
                    Error::msg(format!("texture_layers: {what}: image needs 'path'"))
                })?;
                let cs = o
                    .get("colorspace")
                    .and_then(|c| c.as_str())
                    .unwrap_or("sRGB");
                (format!("{p}|{cs}"), p.to_string(), !is_data_space(cs))
            }
            _ => {
                return err(format!(
                    "{what}: 'image' is a name from \"images\" or {{\"path\": ..., \"colorspace\": ...}}"
                ));
            }
        };
        if let Some(&i) = self.g.image_names.get(&key) {
            return Ok(i);
        }
        let img = (self.load_image)(&path, srgb)?;
        self.g.images.push(img);
        let i = self.g.images.len() - 1;
        self.g.image_names.insert(key, i);
        Ok(i)
    }

    fn node(&mut self, v: &Value, what: &str) -> Result<Node> {
        let Some(o) = v.as_object() else {
            return err(format!("{what}: a node is an object with \"type\""));
        };
        let ty = o.get("type").and_then(|t| t.as_str()).unwrap_or("");
        let gs = |k: &str| o.get(k).and_then(|x| x.as_str()).map(|s| s.to_string());
        let gb = |k: &str, d: bool| o.get(k).and_then(|x| x.as_bool()).unwrap_or(d);
        let gf = |k: &str, d: f32| o.get(k).and_then(f).unwrap_or(d);
        let w = what;
        Ok(match ty {
            "value" => {
                let x = gf("value", 0.0);
                Node::Const([x, x, x, 1.0], Kind::Float)
            }
            "rgb" => {
                let a = o
                    .get("color")
                    .and_then(arr)
                    .unwrap_or(vec![0.5, 0.5, 0.5, 1.0]);
                Node::Const([a[0], a[1], a[2], *a.get(3).unwrap_or(&1.0)], Kind::Color)
            }
            "texcoord" | "uvmap" => {
                let out = gs("output")
                    .unwrap_or_else(|| "uv".into())
                    .to_ascii_lowercase();
                Node::TexCoord(match out.as_str() {
                    "uv" => {
                        TexCo::Uv(o.get("uv_set").and_then(|x| x.as_u64()).unwrap_or(0) as usize)
                    }
                    "object" => TexCo::Object,
                    "generated" => TexCo::Generated,
                    "normal" => TexCo::Normal,
                    _ => {
                        return err(format!(
                            "{w}: texcoord output must be uv, object, generated or normal"
                        ));
                    }
                })
            }
            "geometry" => Node::Geometry(
                match gs("output")
                    .unwrap_or_else(|| "normal".into())
                    .to_ascii_lowercase()
                    .as_str()
                {
                    "position" => GeoOut::Position,
                    "normal" => GeoOut::Normal,
                    "true_normal" => GeoOut::TrueNormal,
                    _ => {
                        return err(format!(
                            "{w}: geometry output must be position, normal or true_normal"
                        ));
                    }
                },
            ),
            "attribute" => Node::Attribute(gs("name").ok_or_else(|| {
                Error::msg(format!("texture_layers: {w}: attribute needs 'name'"))
            })?),
            "vertex_color" => Node::VertexColor,
            "mapping" => {
                let kind = match gs("vector_type")
                    .unwrap_or_else(|| "POINT".into())
                    .to_ascii_uppercase()
                    .as_str()
                {
                    "POINT" => 0,
                    "TEXTURE" => 1,
                    "VECTOR" => 2,
                    "NORMAL" => 3,
                    _ => {
                        return err(format!(
                            "{w}: mapping vector_type must be POINT, TEXTURE, VECTOR or NORMAL"
                        ));
                    }
                };
                Node::Mapping {
                    vector: self.opt_input(
                        o,
                        "vector",
                        serde_json::json!({"type": "texcoord", "output": "uv"}),
                        Kind::Vector,
                        w,
                    )?,
                    kind,
                    location: self.opt_input(
                        o,
                        "location",
                        serde_json::json!([0.0, 0.0, 0.0]),
                        Kind::Vector,
                        w,
                    )?,
                    rotation: self.opt_input(
                        o,
                        "rotation",
                        serde_json::json!([0.0, 0.0, 0.0]),
                        Kind::Vector,
                        w,
                    )?,
                    scale: self.opt_input(
                        o,
                        "scale",
                        serde_json::json!([1.0, 1.0, 1.0]),
                        Kind::Vector,
                        w,
                    )?,
                }
            }
            "image" => {
                let iv = o.get("image").cloned().unwrap_or(Value::Null);
                let image = self.image_index(&iv, w)?;
                let proj = gs("projection")
                    .unwrap_or_else(|| "FLAT".into())
                    .to_ascii_uppercase();
                let box_blend = match proj.as_str() {
                    "FLAT" => None,
                    "BOX" => Some(gf("blend", 0.0)),
                    _ => return err(format!("{w}: image projection must be FLAT or BOX")),
                };
                let interp = Interp::parse(&gs("interpolation").unwrap_or_else(|| "Linear".into())).ok_or_else(|| Error::msg(format!("texture_layers: {w}: interpolation must be Linear, Closest, Cubic or Smart")))?;
                let ext = Extension::parse(&gs("extension").unwrap_or_else(|| "REPEAT".into()))
                    .ok_or_else(|| {
                        Error::msg(format!(
                            "texture_layers: {w}: extension must be REPEAT, EXTEND, CLIP or MIRROR"
                        ))
                    })?;
                let vector = match o.get("vector") {
                    Some(v) => Some(self.input(v, Kind::Vector, &format!("{w}.vector"))?),
                    None => None,
                };
                Node::Image {
                    image,
                    vector,
                    box_blend,
                    interp,
                    ext,
                }
            }
            "noise" => {
                let nt = gs("noise_type").unwrap_or_else(|| "FBM".into());
                if nt.to_ascii_uppercase() != "FBM"
                    || gs("dimensions").map(|d| d != "3D").unwrap_or(false)
                {
                    return err(format!(
                        "{w}: noise supports noise_type FBM and dimensions 3D"
                    ));
                }
                Node::Noise {
                    vector: match o.get("vector") {
                        Some(v) => Some(self.input(v, Kind::Vector, &format!("{w}.vector"))?),
                        None => None,
                    },
                    scale: self.opt_input(o, "scale", 5.0.into(), Kind::Float, w)?,
                    detail: self.opt_input(o, "detail", 2.0.into(), Kind::Float, w)?,
                    roughness: self.opt_input(o, "roughness", 0.5.into(), Kind::Float, w)?,
                    lacunarity: self.opt_input(o, "lacunarity", 2.0.into(), Kind::Float, w)?,
                    distortion: self.opt_input(o, "distortion", 0.0.into(), Kind::Float, w)?,
                    normalize: gb("normalize", true),
                }
            }
            "math" => {
                let opn = gs("op")
                    .or_else(|| gs("operation"))
                    .unwrap_or_else(|| "ADD".into())
                    .to_ascii_uppercase();
                let op = MATH_OPS
                    .iter()
                    .find(|(n, _)| *n == opn)
                    .map(|x| x.1)
                    .ok_or_else(|| {
                        Error::msg(format!(
                            "texture_layers: {w}: unknown math op '{opn}'. Valid: {}",
                            MATH_OPS.iter().map(|x| x.0).collect::<Vec<_>>().join(", ")
                        ))
                    })?;
                Node::Math {
                    op,
                    a: self.opt_input(o, "a", 0.5.into(), Kind::Float, w)?,
                    b: self.opt_input(o, "b", 0.5.into(), Kind::Float, w)?,
                    c: self.opt_input(o, "c", 0.5.into(), Kind::Float, w)?,
                    clamp: gb("clamp", false),
                }
            }
            "mix" => {
                let bn = gs("blend")
                    .unwrap_or_else(|| "MIX".into())
                    .to_ascii_uppercase();
                let blend = parse_blend(&bn, w)?;
                let float = gs("data_type")
                    .map(|d| d.eq_ignore_ascii_case("FLOAT"))
                    .unwrap_or(false);
                if float && blend != Blend::Mix {
                    return err(format!("{w}: a FLOAT mix uses blend MIX"));
                }
                let k = if float { Kind::Float } else { Kind::Color };
                Node::Mix {
                    blend,
                    fac: self.opt_input(o, "fac", 0.5.into(), Kind::Float, w)?,
                    a: self.opt_input(o, "a", serde_json::json!([0.5, 0.5, 0.5, 1.0]), k, w)?,
                    b: self.opt_input(o, "b", serde_json::json!([0.5, 0.5, 0.5, 1.0]), k, w)?,
                    clamp_factor: gb("clamp_factor", true),
                    clamp_result: gb("clamp_result", false),
                    float,
                }
            }
            "ramp" => {
                let stops = o.get("stops").and_then(|s| s.as_array()).ok_or_else(|| {
                    Error::msg(format!(
                        "texture_layers: {w}: ramp needs 'stops': [[pos, [r,g,b,a]], ...]"
                    ))
                })?;
                let mut st: Vec<(f32, V4)> = Vec::new();
                for s in stops {
                    let pos = s.get(0).and_then(f);
                    let c = s.get(1).and_then(arr);
                    match (pos, c) {
                        (Some(p), Some(c)) if c.len() >= 3 => {
                            st.push((p, [c[0], c[1], c[2], *c.get(3).unwrap_or(&1.0)]))
                        }
                        _ => return err(format!("{w}: bad ramp stop {s}")),
                    }
                }
                if st.is_empty() {
                    return err(format!("{w}: ramp needs at least one stop"));
                }
                let interp = gs("interpolation")
                    .unwrap_or_else(|| "LINEAR".into())
                    .to_ascii_uppercase();
                if interp != "LINEAR" && interp != "CONSTANT" {
                    return err(format!(
                        "{w}: ramp interpolation must be LINEAR or CONSTANT"
                    ));
                }
                Node::Ramp {
                    fac: self.opt_input(o, "fac", 0.5.into(), Kind::Float, w)?,
                    table: ramp_table(&st, interp == "CONSTANT"),
                    interpolate: interp != "CONSTANT",
                }
            }
            "rgb_to_bw" => Node::RgbToBw(self.opt_input(
                o,
                "color",
                serde_json::json!([0.5, 0.5, 0.5, 1.0]),
                Kind::Color,
                w,
            )?),
            "invert" => Node::Invert {
                fac: self.opt_input(o, "fac", 1.0.into(), Kind::Float, w)?,
                color: self.opt_input(
                    o,
                    "color",
                    serde_json::json!([0.0, 0.0, 0.0, 1.0]),
                    Kind::Color,
                    w,
                )?,
            },
            "separate_xyz" => Node::SeparateXyz(self.opt_input(
                o,
                "vector",
                serde_json::json!([0.0, 0.0, 0.0]),
                Kind::Vector,
                w,
            )?),
            "combine_xyz" => Node::CombineXyz(
                self.opt_input(o, "x", 0.0.into(), Kind::Float, w)?,
                self.opt_input(o, "y", 0.0.into(), Kind::Float, w)?,
                self.opt_input(o, "z", 0.0.into(), Kind::Float, w)?,
            ),
            "map_range" => Node::MapRange {
                value: self.opt_input(o, "value", 1.0.into(), Kind::Float, w)?,
                from_min: self.opt_input(o, "from_min", 0.0.into(), Kind::Float, w)?,
                from_max: self.opt_input(o, "from_max", 1.0.into(), Kind::Float, w)?,
                to_min: self.opt_input(o, "to_min", 0.0.into(), Kind::Float, w)?,
                to_max: self.opt_input(o, "to_max", 1.0.into(), Kind::Float, w)?,
                clamp: gb("clamp", true),
            },
            "clamp" => Node::Clamp {
                value: self.opt_input(o, "value", 1.0.into(), Kind::Float, w)?,
                min: self.opt_input(o, "min", 0.0.into(), Kind::Float, w)?,
                max: self.opt_input(o, "max", 1.0.into(), Kind::Float, w)?,
            },
            "ao" => Node::Ao {
                color: self.opt_input(
                    o,
                    "color",
                    serde_json::json!([1.0, 1.0, 1.0, 1.0]),
                    Kind::Color,
                    w,
                )?,
                distance: self.opt_input(o, "distance", 1.0.into(), Kind::Float, w)?,
                normal: match o.get("normal") {
                    Some(v) => Some(self.input(v, Kind::Vector, &format!("{w}.normal"))?),
                    None => None,
                },
                samples: o
                    .get("samples")
                    .and_then(|x| x.as_u64())
                    .unwrap_or(16)
                    .clamp(1, 128) as u32,
                only_local: gb("only_local", false),
                inside: gb("inside", false),
            },
            "curvature" => Node::Curvature,
            "bump" => Node::Bump {
                strength: self.opt_input(o, "strength", 1.0.into(), Kind::Float, w)?,
                distance: self.opt_input(o, "distance", 1.0.into(), Kind::Float, w)?,
                height: self.opt_input(o, "height", 1.0.into(), Kind::Float, w)?,
                normal: match o.get("normal") {
                    Some(v) => Some(self.input(v, Kind::Vector, &format!("{w}.normal"))?),
                    None => None,
                },
                invert: gb("invert", false),
                filter_width: gf("filter_width", 0.1),
            },
            "bevel" => Node::Bevel {
                radius: self.opt_input(o, "radius", 0.05.into(), Kind::Float, w)?,
                samples: o
                    .get("samples")
                    .and_then(|x| x.as_u64())
                    .unwrap_or(4)
                    .clamp(1, 128) as u32,
                normal: match o.get("normal") {
                    Some(v) => Some(self.input(v, Kind::Vector, &format!("{w}.normal"))?),
                    None => None,
                },
            },
            "edge_detect" => {
                let method = gs("method")
                    .unwrap_or_else(|| "CROSS".into())
                    .to_ascii_uppercase();
                if method != "CROSS" && method != "DOT" {
                    return err(format!("{w}: edge_detect method must be CROSS or DOT"));
                }
                Node::EdgeDetect {
                    radius: self.opt_input(o, "radius", 0.05.into(), Kind::Float, w)?,
                    samples: o
                        .get("samples")
                        .and_then(|x| x.as_u64())
                        .unwrap_or(8)
                        .clamp(1, 128) as u32,
                    dot: method == "DOT",
                }
            }
            "normal_map" => {
                if gs("space")
                    .map(|s| !s.eq_ignore_ascii_case("TANGENT"))
                    .unwrap_or(false)
                {
                    return err(format!("{w}: normal_map supports space TANGENT"));
                }
                Node::NormalMap {
                    color: self.opt_input(
                        o,
                        "color",
                        serde_json::json!([0.5, 0.5, 1.0, 1.0]),
                        Kind::Color,
                        w,
                    )?,
                    strength: self.opt_input(o, "strength", 1.0.into(), Kind::Float, w)?,
                    uv_set: o.get("uv_set").and_then(|x| x.as_u64()).unwrap_or(0) as usize,
                }
            }
            "" => return err(format!("{w}: node has no \"type\"")),
            t => {
                return err(format!(
                    "{w}: unknown node type '{t}'. Valid: value, rgb, texcoord, geometry, attribute, vertex_color, mapping, image, noise, math, mix, ramp, rgb_to_bw, invert, separate_xyz, combine_xyz, map_range, clamp, ao, curvature, bump, bevel, edge_detect, normal_map"
                ));
            }
        })
    }
}

fn is_data_space(cs: &str) -> bool {
    let c = cs.to_ascii_lowercase();
    c == "non-color"
        || c == "non_color"
        || c == "noncolor"
        || c == "data"
        || c == "raw"
        || c == "linear"
}

fn parse_blend(bn: &str, w: &str) -> Result<Blend> {
    let bn = bn.to_ascii_uppercase();
    BLENDS
        .iter()
        .find(|(n, _)| *n == bn)
        .map(|x| x.1)
        .ok_or_else(|| {
            Error::msg(format!(
                "texture_layers: {w}: unknown blend '{bn}'. Valid: {}",
                BLENDS.iter().map(|x| x.0).collect::<Vec<_>>().join(", ")
            ))
        })
}

/// `BKE_colorband_evaluate_table_rgba` with 256 entries (LINEAR or CONSTANT colour band).
pub fn ramp_table(stops: &[(f32, V4)], constant: bool) -> Vec<V4> {
    let mut st = stops.to_vec();
    st.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    let n = 256;
    (0..n)
        .map(|i| {
            let x = i as f32 / (n - 1) as f32;
            if x <= st[0].0 {
                return st[0].1;
            }
            let last = st[st.len() - 1];
            if x >= last.0 {
                return last.1;
            }
            let k = st.iter().position(|s| s.0 > x).unwrap_or(st.len() - 1);
            let (a, b) = (st[k - 1], st[k]);
            if constant {
                return a.1;
            }
            let t = if b.0 > a.0 {
                (x - a.0) / (b.0 - a.0)
            } else {
                0.0
            };
            let mut c = [0f32; 4];
            for j in 0..4 {
                c[j] = (1.0 - t) * a.1[j] + t * b.1[j];
            }
            c
        })
        .collect()
}

/// Build the graph: `{"images": {...}, "nodes": {...}, "outputs": {...}}` and/or the layer stack
/// `{"channels": {...}, "layers": [...], "bump": {...}}`.
pub fn build(stack: &Value, load_image: &dyn Fn(&str, bool) -> Result<Image>) -> Result<Graph> {
    let empty = Map::new();
    let defs = stack
        .get("nodes")
        .and_then(|n| n.as_object())
        .unwrap_or(&empty);
    let mut b = Builder {
        g: Graph {
            nodes: vec![],
            names: HashMap::new(),
            images: vec![],
            image_names: HashMap::new(),
            outputs: vec![],
            tangent_sets: vec![],
            uses_curvature: false,
        },
        defs,
        pending: vec![],
        load_image,
    };
    if let Some(imgs) = stack.get("images").and_then(|i| i.as_object()) {
        for (name, spec) in imgs {
            let (path, cs) = match spec {
                Value::String(p) => (p.clone(), "sRGB".to_string()),
                Value::Object(o) => (
                    o.get("path")
                        .and_then(|p| p.as_str())
                        .ok_or_else(|| {
                            Error::msg(format!("texture_layers: images.{name}: needs 'path'"))
                        })?
                        .to_string(),
                    o.get("colorspace")
                        .and_then(|c| c.as_str())
                        .unwrap_or("sRGB")
                        .to_string(),
                ),
                _ => {
                    return err(format!(
                        "images.{name}: a path or {{\"path\", \"colorspace\"}}"
                    ));
                }
            };
            let img = load_image(&path, !is_data_space(&cs))?;
            b.g.images.push(img);
            let i = b.g.images.len() - 1;
            b.g.image_names.insert(name.clone(), i);
        }
    }
    // Named nodes (all, so that errors show even for unused ones).
    let keys: Vec<String> = defs.keys().cloned().collect();
    for k in &keys {
        b.named(k)?;
    }
    let mut outs: Vec<(String, Input)> = Vec::new();
    if stack.get("layers").is_some() || stack.get("channels").is_some() {
        compile_stack(&mut b, stack, &mut outs)?;
    }
    if let Some(o) = stack.get("outputs").and_then(|o| o.as_object()) {
        for (ch, v) in o {
            if !CHANNELS.contains(&ch.as_str()) {
                return err(format!(
                    "outputs: unknown channel '{ch}'. Valid: {}",
                    CHANNELS.join(", ")
                ));
            }
            let want = match ch.as_str() {
                "base_color" | "emission" => Kind::Color,
                "normal" => Kind::Vector,
                _ => Kind::Float,
            };
            let inp = b.input(v, want, &format!("outputs.{ch}"))?;
            outs.retain(|(c, _)| c != ch);
            outs.push((ch.clone(), inp));
        }
    }
    if outs.is_empty() {
        return err("the stack has no outputs: give \"layers\" (with \"channels\") or \"outputs\"");
    }
    b.g.outputs = outs;
    Ok(b.g)
}

/// Ucupaint layer stack to nodes. Channel order bottom to top = order in "layers".
fn compile_stack(b: &mut Builder, stack: &Value, outs: &mut Vec<(String, Input)>) -> Result<()> {
    let empty = Map::new();
    let chans = stack
        .get("channels")
        .and_then(|c| c.as_object())
        .unwrap_or(&empty);
    let layers = stack
        .get("layers")
        .and_then(|l| l.as_array())
        .cloned()
        .unwrap_or_default();
    let mut current: Vec<(String, Input, Kind)> = Vec::new();
    for (name, def) in chans {
        if !CHANNELS.contains(&name.as_str()) || name == "normal" {
            if name == "normal" {
                continue;
            }
            return err(format!(
                "channels: unknown channel '{name}'. Valid: {}",
                CHANNELS.join(", ")
            ));
        }
        let kind = if name == "base_color" || name == "emission" {
            Kind::Color
        } else {
            Kind::Float
        };
        let d = def.get("default").cloned().unwrap_or(match name.as_str() {
            "base_color" => serde_json::json!([0.8, 0.8, 0.8, 1.0]),
            "roughness" => 0.5.into(),
            "ao" | "alpha" => 1.0.into(),
            "height" => 0.5.into(),
            "emission" => serde_json::json!([0.0, 0.0, 0.0, 1.0]),
            _ => 0.0.into(),
        });
        let inp = b.input(&d, kind, &format!("channels.{name}.default"))?;
        current.push((name.clone(), inp, kind));
    }
    for (li, layer) in layers.iter().enumerate() {
        let lw = format!("layers[{li}]");
        if !layer
            .get("enable")
            .and_then(|e| e.as_bool())
            .unwrap_or(true)
        {
            continue;
        }
        let src = match layer.get("source") {
            Some(s) => Some(b.input(s, Kind::Color, &format!("{lw}.source"))?),
            None => None,
        };
        let src = match (src, layer.get("modifiers")) {
            (Some(s), Some(m)) => Some(apply_modifiers(b, s, m, &format!("{lw}.modifiers"))?),
            (s, _) => s,
        };
        // Layer factor: intensity x masks.
        let mut fac: Input = b.input(
            &layer.get("intensity").cloned().unwrap_or(1.0.into()),
            Kind::Float,
            &format!("{lw}.intensity"),
        )?;
        if let Some(alpha) = layer.get("alpha") {
            let a = b.input(alpha, Kind::Float, &format!("{lw}.alpha"))?;
            fac = math(b, MathOp::Multiply, fac, a, false);
        }
        if let Some(masks) = layer.get("masks").and_then(|m| m.as_array()) {
            let mut m: Option<Input> = None;
            for (mi, mask) in masks.iter().enumerate() {
                let mw = format!("{lw}.masks[{mi}]");
                if !mask.get("enable").and_then(|e| e.as_bool()).unwrap_or(true) {
                    continue;
                }
                let s = mask
                    .get("source")
                    .ok_or_else(|| Error::msg(format!("texture_layers: {mw}: needs 'source'")))?;
                let mut v = b.input(s, Kind::Float, &format!("{mw}.source"))?;
                if let Some(md) = mask.get("modifiers") {
                    v = apply_modifiers(b, v, md, &format!("{mw}.modifiers"))?;
                }
                let blend = parse_blend(
                    mask.get("blend")
                        .and_then(|x| x.as_str())
                        .unwrap_or("MULTIPLY"),
                    &mw,
                )?;
                let inten = b.input(
                    &mask.get("intensity").cloned().unwrap_or(1.0.into()),
                    Kind::Float,
                    &format!("{mw}.intensity"),
                )?;
                let clamp = mask.get("clamp").and_then(|c| c.as_bool()).unwrap_or(false);
                m = Some(match m {
                    // The first mask: mix of 1 (no mask) and the mask value with its blend.
                    None => mix(
                        b,
                        blend,
                        inten,
                        Input::Const([1.0; 4], Kind::Float),
                        v,
                        clamp,
                        true,
                    ),
                    Some(prev) => mix(b, blend, inten, prev, v, clamp, true),
                });
            }
            if let Some(m) = m {
                fac = math(b, MathOp::Multiply, fac, m, false);
            }
        }
        let lchans = layer
            .get("channels")
            .and_then(|c| c.as_object())
            .cloned()
            .unwrap_or_default();
        for (cn, cdef) in &lchans {
            let cw = format!("{lw}.channels.{cn}");
            if !cdef.get("enable").and_then(|e| e.as_bool()).unwrap_or(true) {
                continue;
            }
            let Some(slot) = current.iter().position(|c| &c.0 == cn) else {
                return err(format!(
                    "{cw}: the stack has no channel '{cn}'. Add it to \"channels\""
                ));
            };
            let kind = current[slot].2;
            let val = match cdef.get("source") {
                Some(s) => {
                    let mut v = b.input(s, kind, &format!("{cw}.source"))?;
                    if let Some(md) = cdef.get("modifiers") {
                        v = apply_modifiers(b, v, md, &format!("{cw}.modifiers"))?;
                    }
                    v
                }
                None => match &src {
                    Some(s) => s.clone(),
                    None => return err(format!("{cw}: needs 'source' (the layer has no source)")),
                },
            };
            let blend = parse_blend(
                cdef.get("blend").and_then(|x| x.as_str()).unwrap_or("MIX"),
                &cw,
            )?;
            let ci = b.input(
                &cdef.get("intensity").cloned().unwrap_or(1.0.into()),
                Kind::Float,
                &format!("{cw}.intensity"),
            )?;
            let cfac = math(b, MathOp::Multiply, fac.clone(), ci, false);
            let clamp = cdef.get("clamp").and_then(|c| c.as_bool()).unwrap_or(false);
            let prev = current[slot].1.clone();
            current[slot].1 = mix(b, blend, cfac, prev, val, clamp, kind == Kind::Float);
        }
    }
    let mut normal_in: Option<Input> = None;
    if let Some(n) = chans.get("normal") {
        if let Some(s) = n.get("source") {
            normal_in = Some(b.input(s, Kind::Vector, "channels.normal.source")?);
        }
    }
    for (name, inp, _) in &current {
        outs.push((name.clone(), inp.clone()));
    }
    let height = current
        .iter()
        .find(|c| c.0 == "height")
        .map(|c| c.1.clone());
    if let Some(h) = height {
        let bump = stack.get("bump").cloned().unwrap_or(Value::Null);
        let bf = |k: &str, d: f32| bump.get(k).and_then(f).unwrap_or(d);
        let n = Node::Bump {
            strength: Input::Const([bf("strength", 1.0); 4], Kind::Float),
            distance: Input::Const([bf("distance", 0.1); 4], Kind::Float),
            height: h,
            normal: normal_in.clone(),
            invert: bump
                .get("invert")
                .and_then(|x| x.as_bool())
                .unwrap_or(false),
            filter_width: bf("filter_width", 0.1),
        };
        let i = b.add(n);
        outs.push(("normal".into(), Input::Link(Ref { node: i, socket: 0 })));
    } else if let Some(n) = normal_in {
        outs.push(("normal".into(), n));
    }
    Ok(())
}

fn math(b: &mut Builder, op: MathOp, a: Input, c: Input, clamp: bool) -> Input {
    let i = b.add(Node::Math {
        op,
        a,
        b: c,
        c: Input::Const([0.0; 4], Kind::Float),
        clamp,
    });
    Input::Link(Ref { node: i, socket: 0 })
}

fn mix(
    b: &mut Builder,
    blend: Blend,
    fac: Input,
    a: Input,
    v: Input,
    clamp: bool,
    float_out: bool,
) -> Input {
    let i = b.add(Node::Mix {
        blend,
        fac,
        a,
        b: v,
        clamp_factor: true,
        clamp_result: clamp,
        float: false,
    });
    if float_out {
        // Grey colour to float: take the red channel (a luminance conversion would scale by 1.0000001).
        let j = b.add(Node::SeparateXyz(Input::Link(Ref { node: i, socket: 0 })));
        return Input::Link(Ref { node: j, socket: 0 });
    }
    Input::Link(Ref { node: i, socket: 0 })
}

/// Ucupaint modifiers: invert, ramp, rgb_to_bw / rgb_to_intensity, math, multiplier (value x), clamp.
fn apply_modifiers(b: &mut Builder, mut v: Input, mods: &Value, w: &str) -> Result<Input> {
    let Some(list) = mods.as_array() else {
        return err(format!("{w}: modifiers is a list"));
    };
    for (k, m) in list.iter().enumerate() {
        let mw = format!("{w}[{k}]");
        let ty = m.get("type").and_then(|t| t.as_str()).unwrap_or("");
        let i = match ty {
            "invert" => b.add(Node::Invert {
                fac: Input::Const([1.0; 4], Kind::Float),
                color: v.clone(),
            }),
            "rgb_to_bw" | "rgb_to_intensity" => b.add(Node::RgbToBw(v.clone())),
            "ramp" => {
                let mut mm = m.as_object().cloned().unwrap_or_default();
                mm.insert("type".into(), "ramp".into());
                let mut n = b.node(&Value::Object(mm), &mw)?;
                if let Node::Ramp { fac, .. } = &mut n {
                    *fac = v.clone();
                }
                b.add(n)
            }
            "math" => {
                let opn = m
                    .get("op")
                    .and_then(|x| x.as_str())
                    .unwrap_or("MULTIPLY")
                    .to_ascii_uppercase();
                let op = MATH_OPS
                    .iter()
                    .find(|(n, _)| *n == opn)
                    .map(|x| x.1)
                    .ok_or_else(|| {
                        Error::msg(format!("texture_layers: {mw}: unknown math op '{opn}'"))
                    })?;
                let val = b.input(
                    &m.get("value").cloned().unwrap_or(0.0.into()),
                    Kind::Float,
                    &mw,
                )?;
                b.add(Node::Math {
                    op,
                    a: v.clone(),
                    b: val,
                    c: Input::Const([0.0; 4], Kind::Float),
                    clamp: m.get("clamp").and_then(|c| c.as_bool()).unwrap_or(false),
                })
            }
            "multiplier" => {
                let val = b.input(
                    &m.get("value").cloned().unwrap_or(1.0.into()),
                    Kind::Float,
                    &mw,
                )?;
                b.add(Node::Mix {
                    blend: Blend::Multiply,
                    fac: Input::Const([1.0; 4], Kind::Float),
                    a: v.clone(),
                    b: val,
                    clamp_factor: true,
                    clamp_result: m.get("clamp").and_then(|c| c.as_bool()).unwrap_or(false),
                    float: false,
                })
            }
            "clamp" => b.add(Node::Clamp {
                value: v.clone(),
                min: Input::Const([0.0; 4], Kind::Float),
                max: Input::Const([1.0; 4], Kind::Float),
            }),
            _ => {
                return err(format!(
                    "{mw}: unknown modifier '{ty}'. Valid: invert, rgb_to_bw, ramp, math, multiplier, clamp"
                ));
            }
        };
        v = Input::Link(Ref { node: i, socket: 0 });
    }
    Ok(v)
}

// ---------------------------------------------------------------- evaluation helpers

pub fn to_float(v: V4, k: Kind) -> f32 {
    match k {
        Kind::Float => v[0],
        Kind::Color => RGB_TO_Y[0] * v[0] + RGB_TO_Y[1] * v[1] + RGB_TO_Y[2] * v[2],
        Kind::Vector => (v[0] + v[1] + v[2]) * (1.0 / 3.0),
    }
}

pub fn to_vec(v: V4, k: Kind) -> [f32; 3] {
    match k {
        Kind::Float => [v[0]; 3],
        _ => [v[0], v[1], v[2]],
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

fn safe_logf(a: f32, b: f32) -> f32 {
    if a <= 0.0 || b <= 0.0 {
        return 0.0;
    }
    safe_divide(a.ln(), b.ln())
}

fn safe_modulo(a: f32, b: f32) -> f32 {
    if b != 0.0 { a % b } else { 0.0 }
}

fn smoothminf(a: f32, b: f32, k: f32) -> f32 {
    if k != 0.0 {
        let h = (k - (a - b).abs()).max(0.0) / k;
        a.min(b) - h * h * h * k * (1.0 / 6.0)
    } else {
        a.min(b)
    }
}

pub fn svm_math(op: MathOp, a: f32, b: f32, c: f32) -> f32 {
    match op {
        MathOp::Add => a + b,
        MathOp::Subtract => a - b,
        MathOp::Multiply => a * b,
        MathOp::Divide => safe_divide(a, b),
        MathOp::Power => safe_powf(a, b),
        MathOp::Logarithm => safe_logf(a, b),
        MathOp::Sqrt => {
            if a > 0.0 {
                a.sqrt()
            } else {
                0.0
            }
        }
        MathOp::InvSqrt => 1.0 / a.sqrt(),
        MathOp::Absolute => a.abs(),
        MathOp::Minimum => a.min(b),
        MathOp::Maximum => a.max(b),
        MathOp::LessThan => (a < b) as i32 as f32,
        MathOp::GreaterThan => (a > b) as i32 as f32,
        MathOp::Round => (a + 0.5).floor(),
        MathOp::Floor => a.floor(),
        MathOp::Ceil => a.ceil(),
        MathOp::Fraction => a - a.floor(),
        MathOp::Modulo => safe_modulo(a, b),
        MathOp::FlooredModulo => {
            if b != 0.0 {
                a - (a / b).floor() * b
            } else {
                0.0
            }
        }
        MathOp::Trunc => {
            if a >= 0.0 {
                a.floor()
            } else {
                a.ceil()
            }
        }
        MathOp::Snap => safe_divide(a, b).floor() * b,
        MathOp::Sine => a.sin(),
        MathOp::Cosine => a.cos(),
        MathOp::Tangent => a.tan(),
        MathOp::Arctan2 => a.atan2(b),
        MathOp::Sign => {
            if a == 0.0 {
                0.0
            } else if a > 0.0 {
                1.0
            } else {
                -1.0
            }
        }
        MathOp::Exponent => a.exp(),
        MathOp::Compare => {
            if a == b || (a - b).abs() <= c.max(f32::EPSILON) {
                1.0
            } else {
                0.0
            }
        }
        MathOp::MultiplyAdd => a * b + c,
        MathOp::SmoothMin => smoothminf(a, b, c),
        MathOp::SmoothMax => -smoothminf(-a, -b, c),
    }
}

fn rgb_to_hsv(rgb: [f32; 3]) -> [f32; 3] {
    let cmax = rgb[0].max(rgb[1].max(rgb[2]));
    let cmin = rgb[0].min(rgb[1].min(rgb[2]));
    let cdelta = cmax - cmin;
    let v = cmax;
    let s = if cmax != 0.0 { cdelta / cmax } else { 0.0 };
    let mut h;
    if s != 0.0 {
        let c = [
            (cmax - rgb[0]) / cdelta,
            (cmax - rgb[1]) / cdelta,
            (cmax - rgb[2]) / cdelta,
        ];
        h = if rgb[0] == cmax {
            c[2] - c[1]
        } else if rgb[1] == cmax {
            2.0 + c[0] - c[2]
        } else {
            4.0 + c[1] - c[0]
        };
        h /= 6.0;
        if h < 0.0 {
            h += 1.0;
        }
    } else {
        h = 0.0;
    }
    [h, s, v]
}

fn hsv_to_rgb(hsv: [f32; 3]) -> [f32; 3] {
    let (mut h, s, v) = (hsv[0], hsv[1], hsv[2]);
    if s != 0.0 {
        if h == 1.0 {
            h = 0.0;
        }
        h *= 6.0;
        let i = h.floor();
        let f = h - i;
        let p = v * (1.0 - s);
        let q = v * (1.0 - (s * f));
        let t = v * (1.0 - (s * (1.0 - f)));
        match i as i32 {
            0 => [v, t, p],
            1 => [q, v, p],
            2 => [p, v, t],
            3 => [p, q, v],
            4 => [t, p, v],
            _ => [v, p, q],
        }
    } else {
        [v, v, v]
    }
}

fn interp3(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    [
        a[0] + t * (b[0] - a[0]),
        a[1] + t * (b[1] - a[1]),
        a[2] + t * (b[2] - a[2]),
    ]
}

/// `svm_mix` (colour blend modes of the Mix node, `color_util.h`).
pub fn svm_mix(blend: Blend, t: f32, c1: [f32; 3], c2: [f32; 3]) -> [f32; 3] {
    let tm = 1.0 - t;
    let map = |g: &dyn Fn(usize) -> f32| [g(0), g(1), g(2)];
    match blend {
        Blend::Mix => interp3(c1, c2, t),
        Blend::Add => interp3(c1, map(&|k| c1[k] + c2[k]), t),
        Blend::Multiply => interp3(c1, map(&|k| c1[k] * c2[k]), t),
        Blend::Screen => map(&|k| 1.0 - (tm + t * (1.0 - c2[k])) * (1.0 - c1[k])),
        Blend::Overlay => map(&|k| {
            if c1[k] < 0.5 {
                c1[k] * (tm + 2.0 * t * c2[k])
            } else {
                1.0 - (tm + 2.0 * t * (1.0 - c2[k])) * (1.0 - c1[k])
            }
        }),
        Blend::Subtract => interp3(c1, map(&|k| c1[k] - c2[k]), t),
        Blend::Divide => map(&|k| {
            if c2[k] != 0.0 {
                tm * c1[k] + t * c1[k] / c2[k]
            } else {
                c1[k]
            }
        }),
        Blend::Difference => interp3(c1, map(&|k| (c1[k] - c2[k]).abs()), t),
        Blend::Exclusion => {
            let r = interp3(c1, map(&|k| c1[k] + c2[k] - 2.0 * c1[k] * c2[k]), t);
            r.map(|x| x.max(0.0))
        }
        Blend::Darken => interp3(c1, map(&|k| c1[k].min(c2[k])), t),
        Blend::Lighten => interp3(c1, map(&|k| c1[k].max(c2[k])), t),
        Blend::Dodge => map(&|k| {
            if c1[k] != 0.0 {
                let tmp = 1.0 - t * c2[k];
                if tmp <= 0.0 {
                    1.0
                } else {
                    let r = c1[k] / tmp;
                    if r > 1.0 { 1.0 } else { r }
                }
            } else {
                c1[k]
            }
        }),
        Blend::Burn => map(&|k| {
            let tmp = tm + t * c2[k];
            if tmp <= 0.0 {
                0.0
            } else {
                (1.0 - (1.0 - c1[k]) / tmp).clamp(0.0, 1.0)
            }
        }),
        Blend::Hue => {
            let hsv2 = rgb_to_hsv(c2);
            if hsv2[1] != 0.0 {
                let mut hsv = rgb_to_hsv(c1);
                hsv[0] = hsv2[0];
                interp3(c1, hsv_to_rgb(hsv), t)
            } else {
                c1
            }
        }
        Blend::Saturation => {
            let mut hsv = rgb_to_hsv(c1);
            if hsv[1] != 0.0 {
                let hsv2 = rgb_to_hsv(c2);
                hsv[1] = tm * hsv[1] + t * hsv2[1];
                hsv_to_rgb(hsv)
            } else {
                c1
            }
        }
        Blend::Value => {
            let mut hsv = rgb_to_hsv(c1);
            let hsv2 = rgb_to_hsv(c2);
            hsv[2] = tm * hsv[2] + t * hsv2[2];
            hsv_to_rgb(hsv)
        }
        Blend::Color => {
            let hsv2 = rgb_to_hsv(c2);
            if hsv2[1] != 0.0 {
                let mut hsv = rgb_to_hsv(c1);
                hsv[0] = hsv2[0];
                hsv[1] = hsv2[1];
                interp3(c1, hsv_to_rgb(hsv), t)
            } else {
                c1
            }
        }
        Blend::SoftLight => map(&|k| {
            let scr = 1.0 - (1.0 - c2[k]) * (1.0 - c1[k]);
            tm * c1[k] + t * ((1.0 - c1[k]) * c2[k] * c1[k] + c1[k] * scr)
        }),
        Blend::LinearLight => map(&|k| c1[k] + t * (2.0 * c2[k] + -1.0)),
    }
}

/// `rgb_ramp_lookup` (no extrapolation).
pub fn ramp_lookup(table: &[V4], fac: f32, interpolate: bool) -> V4 {
    let n = table.len();
    let f = fac.clamp(0.0, 1.0) * (n - 1) as f32;
    let i = (f as i32).clamp(0, n as i32 - 1) as usize;
    let t = f - i as f32;
    let mut r = table[i];
    if interpolate && t > 0.0 {
        for k in 0..4 {
            r[k] = (1.0 - t) * r[k] + t * table[i + 1][k];
        }
    }
    r
}

/// Euler XYZ rotation (Cycles `euler_to_transform`: rows of Rz * Ry * Rx), applied to a vector.
pub fn euler_rotate(r: [f32; 3], v: [f32; 3]) -> [f32; 3] {
    let (cx, cy, cz) = (r[0].cos(), r[1].cos(), r[2].cos());
    let (sx, sy, sz) = (r[0].sin(), r[1].sin(), r[2].sin());
    let m = [
        [cy * cz, sy * sx * cz - cx * sz, sy * cx * cz + sx * sz],
        [cy * sz, sy * sx * sz + cx * cz, sy * cx * sz - sx * cz],
        [-sy, cy * sx, cy * cx],
    ];
    [0, 1, 2].map(|i| m[i][0] * v[0] + m[i][1] * v[1] + m[i][2] * v[2])
}

/// Mapping node (`svm_mapping`): POINT, TEXTURE, VECTOR, NORMAL.
pub fn svm_mapping(
    kind: u8,
    v: [f32; 3],
    loc: [f32; 3],
    rot: [f32; 3],
    scale: [f32; 3],
) -> [f32; 3] {
    match kind {
        0 => {
            let s = [v[0] * scale[0], v[1] * scale[1], v[2] * scale[2]];
            let r = euler_rotate(rot, s);
            [r[0] + loc[0], r[1] + loc[1], r[2] + loc[2]]
        }
        1 => {
            // Inverse of POINT: rotate^-1 (v - loc) / scale.
            let d = [v[0] - loc[0], v[1] - loc[1], v[2] - loc[2]];
            let r = euler_rotate_inverse(rot, d);
            [
                safe_divide(r[0], scale[0]),
                safe_divide(r[1], scale[1]),
                safe_divide(r[2], scale[2]),
            ]
        }
        2 => euler_rotate(rot, [v[0] * scale[0], v[1] * scale[1], v[2] * scale[2]]),
        _ => {
            let s = [
                safe_divide(v[0], scale[0]),
                safe_divide(v[1], scale[1]),
                safe_divide(v[2], scale[2]),
            ];
            let r = euler_rotate(rot, s);
            let l = (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]).sqrt();
            if l > 0.0 { r.map(|x| x / l) } else { r }
        }
    }
}

fn euler_rotate_inverse(r: [f32; 3], v: [f32; 3]) -> [f32; 3] {
    // Transpose of the rotation.
    let x = euler_rotate(r, [1.0, 0.0, 0.0]);
    let y = euler_rotate(r, [0.0, 1.0, 0.0]);
    let z = euler_rotate(r, [0.0, 0.0, 1.0]);
    [
        x[0] * v[0] + x[1] * v[1] + x[2] * v[2],
        y[0] * v[0] + y[1] * v[1] + y[2] * v[2],
        z[0] * v[0] + z[1] * v[1] + z[2] * v[2],
    ]
}

pub fn noise_params(
    scale: f32,
    detail: f32,
    roughness: f32,
    lacunarity: f32,
    distortion: f32,
    normalize: bool,
) -> NoiseParams {
    NoiseParams {
        scale,
        detail,
        roughness,
        lacunarity,
        distortion,
        normalize,
    }
}

pub fn noise_eval(co: [f32; 3], np: &NoiseParams, color: bool) -> (f32, [f32; 3]) {
    noise_texture(co, np, color)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mix_and_ramp() {
        assert_eq!(
            svm_mix(Blend::Multiply, 1.0, [0.5, 0.5, 0.5], [0.5, 1.0, 0.0]),
            [0.25, 0.5, 0.0]
        );
        let t = ramp_table(
            &[(0.0, [0.0, 0.0, 0.0, 1.0]), (1.0, [1.0, 1.0, 1.0, 1.0])],
            false,
        );
        let r = ramp_lookup(&t, 0.25, true);
        assert!((r[0] - 0.25).abs() < 1e-5);
        assert_eq!(svm_math(MathOp::Compare, 1.0, 1.2, 0.5), 1.0);
    }

    #[test]
    fn stack_compiles() {
        let s = serde_json::json!({
            "channels": {"base_color": {"default": [0.5, 0.5, 0.5, 1.0]}, "roughness": {}, "height": {}},
            "layers": [
                {"source": {"type": "noise", "scale": 3.0}, "masks": [{"source": {"type": "geometry", "output": "normal"}, "blend": "MULTIPLY"}],
                 "channels": {"base_color": {"blend": "MULTIPLY"}, "height": {"blend": "ADD", "intensity": 0.2}}}
            ],
            "bump": {"distance": 0.01}
        });
        let g = build(&s, &|_p, _s| Err(Error::msg("no images"))).unwrap();
        let names: Vec<&str> = g.outputs.iter().map(|o| o.0.as_str()).collect();
        assert!(
            names.contains(&"base_color") && names.contains(&"normal"),
            "{names:?}"
        );
    }
}
