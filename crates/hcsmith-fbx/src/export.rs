//! FBX export: a port of Blender 5.2 `io_scene_fbx/export_fbx_bin.py` (`save_single`) and the
//! export parts of `fbx_utils.py`, on a glTF scene.
//!
//! The glTF scene is first read as the Blender data that the add-on reads (`Model` below):
//! objects (one for each node that is not a joint), meshes (the import cache, else `from_gltf`),
//! armatures (`Armature::from_scene` with the hcsmith model), actions (one for each glTF
//! animation and object) and materials. Then the add-on rules write the FBX elements.
//!
//! Rules that differ from Blender (the gate lists them):
//! - UUIDs come from a FNV-1a hash of the add-on keys (Python `hash()` of a str is random).
//! - The export state is the node TRS of the scene (Blender exports the state at the current
//!   frame, with the active actions applied).
//! - Cameras and lights are written as empties. Tangent space, subdivision and edge creases are
//!   not written. NLA strips do not exist in glTF.

use crate::encode;
use crate::parse::{Elem, Prop};
use crate::pymath::*;
use crate::{Opts, R};
use hcsmith_core::Scene;
use hcsmith_core::armature::amath::{invert_m4, mul_m4};
use hcsmith_core::armature::gltf_io::{self, node_trs_blender, set_node_trs_blender};
use hcsmith_core::armature::{Armature, PoseValues};
use hcsmith_core::bmath::{ObRot, mat3_normalized_to_compatible_eulo, normalize_qt, object_to_mat4, quat_to_mat3};
use hcsmith_core::topomesh::{Domain, NormalDomain, TopoMesh, linearrgb_to_srgb, unit_float_to_uchar_clamp};
use serde_json::{Map, Value};
use std::collections::{HashMap, HashSet};
use std::path::Path;

const FBX_VERSION: u32 = 7400;
const FBX_HEADER_VERSION: i32 = 1003;
const FBX_SCENEINFO_VERSION: i32 = 100;
const FBX_TEMPLATES_VERSION: i32 = 100;
const FBX_MODELS_VERSION: i32 = 232;
const FBX_GEOMETRY_VERSION: i32 = 124;
const FBX_GEOMETRY_NORMAL_VERSION: i32 = 101;
const FBX_GEOMETRY_SMOOTHING_VERSION: i32 = 102;
const FBX_GEOMETRY_VCOLOR_VERSION: i32 = 101;
const FBX_GEOMETRY_UV_VERSION: i32 = 101;
const FBX_GEOMETRY_MATERIAL_VERSION: i32 = 101;
const FBX_GEOMETRY_LAYER_VERSION: i32 = 100;
const FBX_GEOMETRY_SHAPE_VERSION: i32 = 100;
const FBX_DEFORMER_SHAPE_VERSION: i32 = 100;
const FBX_DEFORMER_SHAPECHANNEL_VERSION: i32 = 100;
const FBX_POSE_BIND_VERSION: i32 = 100;
const FBX_DEFORMER_SKIN_VERSION: i32 = 101;
const FBX_DEFORMER_CLUSTER_VERSION: i32 = 100;
const FBX_MATERIAL_VERSION: i32 = 102;
const FBX_TEXTURE_VERSION: i32 = 202;
const FBX_ANIM_KEY_VERSION: i32 = 4008;
const FBX_KTIME: i64 = 46186158000;
const APP_VENDOR: &str = "Blender Foundation";
const APP_NAME: &str = "Blender (stable FBX IO)";
const APP_VER: &str = "5.2.0";
const ADDON_VER: &str = "5.15.0";

const FBX_FRAMERATES: &[(f64, i32)] = &[
    (-1.0, 14),
    (120.0, 1),
    (100.0, 2),
    (60.0, 3),
    (50.0, 4),
    (48.0, 5),
    (30.0, 6),
    (30.0, 7),
    (30.0 / 1.001, 9),
    (30.0 / 1.001, 8),
    (25.0, 10),
    (24.0, 11),
    (24.0 / 1.001, 13),
    (96.0, 15),
    (72.0, 16),
    (60.0 / 1.001, 17),
    (120.0 / 1.001, 18),
];

fn right_hand_axes(up: &str, fwd: &str) -> Option<[(i32, i32); 3]> {
    Some(match (up, fwd) {
        ("X", "-Y") => [(0, 1), (1, 1), (2, 1)],
        ("X", "Y") => [(0, 1), (1, -1), (2, -1)],
        ("X", "-Z") => [(0, 1), (2, 1), (1, -1)],
        ("X", "Z") => [(0, 1), (2, -1), (1, 1)],
        ("-X", "-Y") => [(0, -1), (1, 1), (2, -1)],
        ("-X", "Y") => [(0, -1), (1, -1), (2, 1)],
        ("-X", "-Z") => [(0, -1), (2, 1), (1, 1)],
        ("-X", "Z") => [(0, -1), (2, -1), (1, -1)],
        ("Y", "-X") => [(1, 1), (0, 1), (2, -1)],
        ("Y", "X") => [(1, 1), (0, -1), (2, 1)],
        ("Y", "-Z") => [(1, 1), (2, 1), (0, 1)],
        ("Y", "Z") => [(1, 1), (2, -1), (0, -1)],
        ("-Y", "-X") => [(1, -1), (0, 1), (2, 1)],
        ("-Y", "X") => [(1, -1), (0, -1), (2, -1)],
        ("-Y", "-Z") => [(1, -1), (2, 1), (0, -1)],
        ("-Y", "Z") => [(1, -1), (2, -1), (0, 1)],
        ("Z", "-X") => [(2, 1), (0, 1), (1, 1)],
        ("Z", "X") => [(2, 1), (0, -1), (1, -1)],
        ("Z", "-Y") => [(2, 1), (1, 1), (0, -1)],
        ("Z", "Y") => [(2, 1), (1, -1), (0, 1)],
        ("-Z", "-X") => [(2, -1), (0, 1), (1, -1)],
        ("-Z", "X") => [(2, -1), (0, -1), (1, 1)],
        ("-Z", "-Y") => [(2, -1), (1, 1), (0, 1)],
        ("-Z", "Y") => [(2, -1), (1, -1), (0, -1)],
        _ => return None,
    })
}

// ---------------------------------------------------------------------------------------------
// Options
// ---------------------------------------------------------------------------------------------

/// `bpy.ops.export_scene.fbx` options (names and defaults of the Blender 5.2 operator).
#[derive(Clone, Debug)]
pub struct ExportOptions {
    pub global_scale: f64,
    pub apply_unit_scale: bool,
    pub apply_scale_options: String,
    pub use_space_transform: bool,
    pub bake_space_transform: bool,
    pub object_types: Vec<String>,
    pub use_mesh_modifiers: bool,
    pub mesh_smooth_type: String,
    pub colors_type: String,
    pub prioritize_active_color: bool,
    pub use_mesh_edges: bool,
    pub use_tspace: bool,
    pub use_triangles: bool,
    pub use_custom_props: bool,
    pub add_leaf_bones: bool,
    pub primary_bone_axis: String,
    pub secondary_bone_axis: String,
    pub use_armature_deform_only: bool,
    pub armature_nodetype: String,
    pub bake_anim: bool,
    pub bake_anim_use_all_bones: bool,
    pub bake_anim_use_nla_strips: bool,
    pub bake_anim_use_all_actions: bool,
    pub bake_anim_force_startend_keying: bool,
    pub bake_anim_step: f64,
    pub bake_anim_simplify_factor: f64,
    pub path_mode: String,
    pub embed_textures: bool,
    pub axis_forward: String,
    pub axis_up: String,
}

pub const EXPORT_OPTIONS: &[&str] = &[
    "use_selection",
    "use_visible",
    "use_active_collection",
    "collection",
    "global_scale",
    "apply_unit_scale",
    "apply_scale_options",
    "use_space_transform",
    "bake_space_transform",
    "object_types",
    "use_mesh_modifiers",
    "use_mesh_modifiers_render",
    "mesh_smooth_type",
    "colors_type",
    "prioritize_active_color",
    "use_subsurf",
    "use_mesh_edges",
    "use_tspace",
    "use_triangles",
    "use_custom_props",
    "add_leaf_bones",
    "primary_bone_axis",
    "secondary_bone_axis",
    "use_armature_deform_only",
    "armature_nodetype",
    "bake_anim",
    "bake_anim_use_all_bones",
    "bake_anim_use_nla_strips",
    "bake_anim_use_all_actions",
    "bake_anim_force_startend_keying",
    "bake_anim_step",
    "bake_anim_simplify_factor",
    "path_mode",
    "embed_textures",
    "batch_mode",
    "use_batch_own_dir",
    "use_metadata",
    "axis_forward",
    "axis_up",
];

const AXES: &[&str] = &["X", "Y", "Z", "-X", "-Y", "-Z"];

pub fn export_options(v: &Value) -> R<ExportOptions> {
    let o = Opts::new("fbx export", v, EXPORT_OPTIONS)?;
    for k in ["use_selection", "use_visible", "use_active_collection", "use_subsurf"] {
        if o.b(k, false)? {
            return Err(format!("fbx export: {k} is not supported (a glTF scene has no selection, collections or modifiers)"));
        }
    }
    if !o.s("collection", "")?.is_empty() {
        return Err("fbx export: collection is not supported".into());
    }
    if o.choice("batch_mode", "OFF", &["OFF", "SCENE", "COLLECTION", "SCENE_COLLECTION", "ACTIVE_SCENE_COLLECTION"])? != "OFF" {
        return Err("fbx export: only batch_mode OFF is supported".into());
    }
    let _ = o.b("use_batch_own_dir", true)?;
    let _ = o.b("use_metadata", true)?;
    let _ = o.b("use_mesh_modifiers_render", true)?;
    let opt = ExportOptions {
        global_scale: o.f("global_scale", 1.0)?,
        apply_unit_scale: o.b("apply_unit_scale", true)?,
        apply_scale_options: o.choice("apply_scale_options", "FBX_SCALE_NONE", &["FBX_SCALE_NONE", "FBX_SCALE_UNITS", "FBX_SCALE_CUSTOM", "FBX_SCALE_ALL"])?,
        use_space_transform: o.b("use_space_transform", true)?,
        bake_space_transform: o.b("bake_space_transform", false)?,
        object_types: o.set("object_types", &["EMPTY", "CAMERA", "LIGHT", "ARMATURE", "MESH", "OTHER"], &["EMPTY", "CAMERA", "LIGHT", "ARMATURE", "MESH", "OTHER"])?,
        use_mesh_modifiers: o.b("use_mesh_modifiers", true)?,
        mesh_smooth_type: o.choice("mesh_smooth_type", "OFF", &["OFF", "FACE", "EDGE", "SMOOTH_GROUP"])?,
        colors_type: o.choice("colors_type", "SRGB", &["NONE", "SRGB", "LINEAR"])?,
        prioritize_active_color: o.b("prioritize_active_color", false)?,
        use_mesh_edges: o.b("use_mesh_edges", false)?,
        use_tspace: o.b("use_tspace", false)?,
        use_triangles: o.b("use_triangles", false)?,
        use_custom_props: o.b("use_custom_props", false)?,
        add_leaf_bones: o.b("add_leaf_bones", true)?,
        primary_bone_axis: o.choice("primary_bone_axis", "Y", AXES)?,
        secondary_bone_axis: o.choice("secondary_bone_axis", "X", AXES)?,
        use_armature_deform_only: o.b("use_armature_deform_only", false)?,
        armature_nodetype: o.choice("armature_nodetype", "NULL", &["NULL", "ROOT", "LIMBNODE"])?,
        bake_anim: o.b("bake_anim", true)?,
        bake_anim_use_all_bones: o.b("bake_anim_use_all_bones", true)?,
        bake_anim_use_nla_strips: o.b("bake_anim_use_nla_strips", true)?,
        bake_anim_use_all_actions: o.b("bake_anim_use_all_actions", true)?,
        bake_anim_force_startend_keying: o.b("bake_anim_force_startend_keying", true)?,
        bake_anim_step: o.f("bake_anim_step", 1.0)?,
        bake_anim_simplify_factor: o.f("bake_anim_simplify_factor", 1.0)?,
        path_mode: o.choice("path_mode", "AUTO", &["AUTO", "ABSOLUTE", "RELATIVE", "MATCH", "STRIP", "COPY"])?,
        embed_textures: o.b("embed_textures", false)?,
        axis_forward: o.choice("axis_forward", "-Z", AXES)?,
        axis_up: o.choice("axis_up", "Y", AXES)?,
    };
    if opt.axis_forward.trim_start_matches('-') == opt.axis_up.trim_start_matches('-') {
        return Err("fbx export: axis_forward and axis_up must use different axes".into());
    }
    if !(0.01..=100.0).contains(&opt.bake_anim_step) {
        return Err("fbx export: bake_anim_step must be in 0.01..100".into());
    }
    if !(0.0..=100.0).contains(&opt.bake_anim_simplify_factor) {
        return Err("fbx export: bake_anim_simplify_factor must be in 0..100".into());
    }
    if !(0.001..=1000.0).contains(&opt.global_scale) {
        return Err("fbx export: global_scale must be in 0.001..1000".into());
    }
    Ok(opt)
}

// ---------------------------------------------------------------------------------------------
// Element helpers (fbx_utils elem_*)
// ---------------------------------------------------------------------------------------------

fn s(b: &[u8]) -> Prop {
    Prop::Str(b.to_vec())
}

fn su(t: &str) -> Prop {
    Prop::Str(t.as_bytes().to_vec())
}

fn name_class(name: &[u8], cls: &[u8]) -> Prop {
    let mut v = name.to_vec();
    v.extend_from_slice(b"\x00\x01");
    v.extend_from_slice(cls);
    Prop::Str(v)
}

fn el(id: &[u8], props: Vec<Prop>) -> Elem {
    let mut e = Elem::new(id);
    e.props = props;
    e
}

trait Push {
    fn push(&mut self, id: &[u8], props: Vec<Prop>) -> &mut Elem;
}

impl Push for Elem {
    fn push(&mut self, id: &[u8], props: Vec<Prop>) -> &mut Elem {
        self.elems.push(el(id, props));
        self.elems.last_mut().unwrap()
    }
}

/// A property value of `elem_props_set`.
#[derive(Clone, Debug)]
enum PV {
    None,
    I(i64),
    F(f64),
    V(Vec<f64>),
    S(String),
}

impl PV {
    fn same(&self, o: &PV) -> bool {
        match (self, o) {
            (PV::None, PV::None) => true,
            (PV::I(a), PV::I(b)) => a == b,
            (PV::I(a), PV::F(b)) | (PV::F(b), PV::I(a)) => *a as f64 == *b,
            (PV::F(a), PV::F(b)) => a == b,
            (PV::V(a), PV::V(b)) => a == b,
            (PV::S(a), PV::S(b)) => a == b,
            _ => false,
        }
    }
}

/// `FBX_PROPERTIES_DEFINITIONS`: (type 1, type 2, value kind: 'i' int32, 'l' int64, 'd' double,
/// 'v' 3 doubles, 's' string, '-' none).
fn ptype(name: &str) -> (&'static [u8], &'static [u8], char) {
    match name {
        "p_bool" => (b"bool", b"", 'i'),
        "p_integer" => (b"int", b"Integer", 'i'),
        "p_ulonglong" => (b"ULongLong", b"", 'l'),
        "p_double" => (b"double", b"Number", 'd'),
        "p_number" => (b"Number", b"", 'd'),
        "p_enum" => (b"enum", b"", 'i'),
        "p_vector_3d" => (b"Vector3D", b"Vector", 'v'),
        "p_vector" => (b"Vector", b"", 'v'),
        "p_color_rgb" => (b"ColorRGB", b"Color", 'v'),
        "p_color" => (b"Color", b"", 'v'),
        "p_string" => (b"KString", b"", 's'),
        "p_string_url" => (b"KString", b"Url", 's'),
        "p_timestamp" => (b"KTime", b"Time", 'l'),
        "p_datetime" => (b"DateTime", b"", 's'),
        "p_object" => (b"object", b"", '-'),
        "p_compound" => (b"Compound", b"", '-'),
        "p_lcl_translation" => (b"Lcl Translation", b"", 'v'),
        "p_lcl_rotation" => (b"Lcl Rotation", b"", 'v'),
        "p_lcl_scaling" => (b"Lcl Scaling", b"", 'v'),
        "p_visibility" => (b"Visibility", b"", 'd'),
        "p_visibility_inheritance" => (b"Visibility Inheritance", b"", 'i'),
        "p_roll" => (b"Roll", b"", 'd'),
        "p_opticalcenterx" => (b"OpticalCenterX", b"", 'd'),
        "p_opticalcentery" => (b"OpticalCenterY", b"", 'd'),
        "p_fov" => (b"FieldOfView", b"", 'd'),
        "p_fov_x" => (b"FieldOfViewX", b"", 'd'),
        "p_fov_y" => (b"FieldOfViewY", b"", 'd'),
        _ => panic!("unknown property type {name}"),
    }
}

fn pv_f(v: &PV) -> f64 {
    match v {
        PV::I(i) => *i as f64,
        PV::F(f) => *f,
        _ => 0.0,
    }
}

fn pv_i(v: &PV) -> i64 {
    match v {
        PV::I(i) => *i,
        PV::F(f) => *f as i64,
        _ => 0,
    }
}

/// `_elem_props_set`.
fn props_set_raw(props: &mut Elem, pt: &str, name: &[u8], value: &PV, flags: &[u8]) {
    let (t0, t1, kind) = ptype(pt);
    let mut p = vec![s(name), s(t0), s(t1), s(flags)];
    match kind {
        'i' => p.push(Prop::I32(pv_i(value) as i32)),
        'l' => p.push(Prop::I64(pv_i(value))),
        'd' => p.push(Prop::F64(pv_f(value))),
        'v' => {
            if let PV::V(v) = value {
                p.extend(v.iter().map(|&x| Prop::F64(x)));
            }
        }
        's' => {
            if let PV::S(t) = value {
                p.push(su(t));
            }
        }
        _ => {}
    }
    props.push(b"P", p);
}

fn flags(animatable: bool, animated: bool, custom: bool) -> &'static [u8] {
    if animatable {
        if animated || custom {
            return if custom { b"A+U" } else { b"A+" };
        }
        return b"A";
    }
    if custom { b"A+U" } else { b"" }
}

fn props_set(props: &mut Elem, pt: &str, name: &[u8], value: PV) {
    props_set_raw(props, pt, name, &value, flags(false, false, false));
}

fn props_set_custom(props: &mut Elem, pt: &str, name: &[u8], value: PV) {
    props_set_raw(props, pt, name, &value, flags(false, false, true));
}

/// A template property: (name, value, type, animatable).
type TProp = (Vec<u8>, PV, &'static str, bool);

#[derive(Clone)]
struct Template {
    type_name: &'static [u8],
    prop_type_name: &'static [u8],
    props: Vec<TProp>,
    users: usize,
    written: bool,
}

/// `elem_props_template_init` result: [value, ptype, anim, written] by name.
struct TmplInst {
    items: Vec<(Vec<u8>, PV, &'static str, bool, bool)>,
}

fn tmpl_init(templates: &[(&'static str, Template)], key: &str) -> TmplInst {
    match templates.iter().find(|(k, _)| *k == key) {
        Some((_, t)) => TmplInst { items: t.props.iter().map(|(n, v, p, a)| (n.clone(), v.clone(), *p, *a, t.written)).collect() },
        None => TmplInst { items: Vec::new() },
    }
}

impl TmplInst {
    /// `elem_props_template_set`.
    fn set(&mut self, props: &mut Elem, pt: &'static str, name: &[u8], value: PV, animatable: bool, animated: bool) {
        if let Some(it) = self.items.iter_mut().find(|x| x.0 == name) {
            if !animated {
                if it.4 && it.2 == pt && it.1.same(&value) {
                    return;
                }
                props_set_raw(props, pt, name, &value, flags(it.3, animated, false));
                it.4 = true;
                return;
            }
        }
        props_set_raw(props, pt, name, &value, flags(animatable, animated, false));
    }
    /// `elem_props_template_finalize`.
    fn finalize(&self, props: &mut Elem) {
        for (name, value, pt, anim, written) in &self.items {
            if *written {
                continue;
            }
            props_set_raw(props, pt, name, value, flags(*anim, false, false));
        }
    }
}

fn v3(v: [f64; 3]) -> PV {
    PV::V(v.to_vec())
}

fn tp(name: &str, v: PV, pt: &'static str, anim: bool) -> TProp {
    (name.as_bytes().to_vec(), v, pt, anim)
}

fn template_model() -> Vec<TProp> {
    let z = || v3([0.0; 3]);
    let f = || PV::I(0);
    vec![
        tp("QuaternionInterpolate", PV::I(0), "p_enum", false),
        tp("RotationOffset", z(), "p_vector_3d", false),
        tp("RotationPivot", z(), "p_vector_3d", false),
        tp("ScalingOffset", z(), "p_vector_3d", false),
        tp("ScalingPivot", z(), "p_vector_3d", false),
        tp("TranslationActive", f(), "p_bool", false),
        tp("TranslationMin", z(), "p_vector_3d", false),
        tp("TranslationMax", z(), "p_vector_3d", false),
        tp("TranslationMinX", f(), "p_bool", false),
        tp("TranslationMinY", f(), "p_bool", false),
        tp("TranslationMinZ", f(), "p_bool", false),
        tp("TranslationMaxX", f(), "p_bool", false),
        tp("TranslationMaxY", f(), "p_bool", false),
        tp("TranslationMaxZ", f(), "p_bool", false),
        tp("RotationOrder", PV::I(0), "p_enum", false),
        tp("RotationSpaceForLimitOnly", f(), "p_bool", false),
        tp("RotationStiffnessX", PV::F(0.0), "p_double", false),
        tp("RotationStiffnessY", PV::F(0.0), "p_double", false),
        tp("RotationStiffnessZ", PV::F(0.0), "p_double", false),
        tp("AxisLen", PV::F(10.0), "p_double", false),
        tp("PreRotation", z(), "p_vector_3d", false),
        tp("PostRotation", z(), "p_vector_3d", false),
        tp("RotationActive", f(), "p_bool", false),
        tp("RotationMin", z(), "p_vector_3d", false),
        tp("RotationMax", z(), "p_vector_3d", false),
        tp("RotationMinX", f(), "p_bool", false),
        tp("RotationMinY", f(), "p_bool", false),
        tp("RotationMinZ", f(), "p_bool", false),
        tp("RotationMaxX", f(), "p_bool", false),
        tp("RotationMaxY", f(), "p_bool", false),
        tp("RotationMaxZ", f(), "p_bool", false),
        tp("InheritType", PV::I(0), "p_enum", false),
        tp("ScalingActive", f(), "p_bool", false),
        tp("ScalingMin", z(), "p_vector_3d", false),
        tp("ScalingMax", v3([1.0; 3]), "p_vector_3d", false),
        tp("ScalingMinX", f(), "p_bool", false),
        tp("ScalingMinY", f(), "p_bool", false),
        tp("ScalingMinZ", f(), "p_bool", false),
        tp("ScalingMaxX", f(), "p_bool", false),
        tp("ScalingMaxY", f(), "p_bool", false),
        tp("ScalingMaxZ", f(), "p_bool", false),
        tp("GeometricTranslation", z(), "p_vector_3d", false),
        tp("GeometricRotation", z(), "p_vector_3d", false),
        tp("GeometricScaling", v3([1.0; 3]), "p_vector_3d", false),
        tp("MinDampRangeX", PV::F(0.0), "p_double", false),
        tp("MinDampRangeY", PV::F(0.0), "p_double", false),
        tp("MinDampRangeZ", PV::F(0.0), "p_double", false),
        tp("MaxDampRangeX", PV::F(0.0), "p_double", false),
        tp("MaxDampRangeY", PV::F(0.0), "p_double", false),
        tp("MaxDampRangeZ", PV::F(0.0), "p_double", false),
        tp("MinDampStrengthX", PV::F(0.0), "p_double", false),
        tp("MinDampStrengthY", PV::F(0.0), "p_double", false),
        tp("MinDampStrengthZ", PV::F(0.0), "p_double", false),
        tp("MaxDampStrengthX", PV::F(0.0), "p_double", false),
        tp("MaxDampStrengthY", PV::F(0.0), "p_double", false),
        tp("MaxDampStrengthZ", PV::F(0.0), "p_double", false),
        tp("PreferedAngleX", PV::F(0.0), "p_double", false),
        tp("PreferedAngleY", PV::F(0.0), "p_double", false),
        tp("PreferedAngleZ", PV::F(0.0), "p_double", false),
        tp("LookAtProperty", PV::None, "p_object", false),
        tp("UpVectorProperty", PV::None, "p_object", false),
        tp("Show", PV::I(1), "p_bool", false),
        tp("NegativePercentShapeSupport", PV::I(1), "p_bool", false),
        tp("DefaultAttributeIndex", PV::I(-1), "p_integer", false),
        tp("Freeze", f(), "p_bool", false),
        tp("LODBox", f(), "p_bool", false),
        tp("Lcl Translation", z(), "p_lcl_translation", true),
        tp("Lcl Rotation", z(), "p_lcl_rotation", true),
        tp("Lcl Scaling", v3([1.0; 3]), "p_lcl_scaling", true),
        tp("Visibility", PV::F(1.0), "p_visibility", true),
        tp("Visibility Inheritance", PV::I(1), "p_visibility_inheritance", false),
    ]
}

fn template_null() -> Vec<TProp> {
    vec![tp("Color", v3([0.8, 0.8, 0.8]), "p_color_rgb", false), tp("Size", PV::F(100.0), "p_double", false), tp("Look", PV::I(1), "p_enum", false)]
}

fn template_geometry() -> Vec<TProp> {
    vec![
        tp("Color", v3([0.8, 0.8, 0.8]), "p_color_rgb", false),
        tp("BBoxMin", v3([0.0; 3]), "p_vector_3d", false),
        tp("BBoxMax", v3([0.0; 3]), "p_vector_3d", false),
        tp("Primary Visibility", PV::I(1), "p_bool", false),
        tp("Casts Shadows", PV::I(1), "p_bool", false),
        tp("Receive Shadows", PV::I(1), "p_bool", false),
    ]
}

fn template_material() -> Vec<TProp> {
    vec![
        tp("ShadingModel", PV::S("Phong".into()), "p_string", false),
        tp("MultiLayer", PV::I(0), "p_bool", false),
        tp("EmissiveColor", v3([0.0; 3]), "p_color", true),
        tp("EmissiveFactor", PV::F(1.0), "p_number", true),
        tp("AmbientColor", v3([0.2; 3]), "p_color", true),
        tp("AmbientFactor", PV::F(1.0), "p_number", true),
        tp("DiffuseColor", v3([0.8; 3]), "p_color", true),
        tp("DiffuseFactor", PV::F(1.0), "p_number", true),
        tp("TransparentColor", v3([0.0; 3]), "p_color", true),
        tp("TransparencyFactor", PV::F(0.0), "p_number", true),
        tp("Opacity", PV::F(1.0), "p_number", true),
        tp("NormalMap", v3([0.0; 3]), "p_vector_3d", false),
        tp("Bump", v3([0.0; 3]), "p_vector_3d", false),
        tp("BumpFactor", PV::F(1.0), "p_double", false),
        tp("DisplacementColor", v3([0.0; 3]), "p_color_rgb", false),
        tp("DisplacementFactor", PV::F(1.0), "p_double", false),
        tp("VectorDisplacementColor", v3([0.0; 3]), "p_color_rgb", false),
        tp("VectorDisplacementFactor", PV::F(1.0), "p_double", false),
        tp("SpecularColor", v3([0.2; 3]), "p_color", true),
        tp("SpecularFactor", PV::F(1.0), "p_number", true),
        tp("Shininess", PV::F(20.0), "p_number", true),
        tp("ShininessExponent", PV::F(20.0), "p_number", true),
        tp("ReflectionColor", v3([0.0; 3]), "p_color", true),
        tp("ReflectionFactor", PV::F(1.0), "p_number", true),
    ]
}

fn template_texture_file() -> Vec<TProp> {
    vec![
        tp("TextureTypeUse", PV::I(0), "p_enum", false),
        tp("AlphaSource", PV::I(2), "p_enum", false),
        tp("Texture alpha", PV::F(1.0), "p_double", false),
        tp("PremultiplyAlpha", PV::I(1), "p_bool", false),
        tp("CurrentTextureBlendMode", PV::I(1), "p_enum", false),
        tp("CurrentMappingType", PV::I(0), "p_enum", false),
        tp("UVSet", PV::S("default".into()), "p_string", false),
        tp("WrapModeU", PV::I(0), "p_enum", false),
        tp("WrapModeV", PV::I(0), "p_enum", false),
        tp("UVSwap", PV::I(0), "p_bool", false),
        tp("Translation", v3([0.0; 3]), "p_vector_3d", false),
        tp("Rotation", v3([0.0; 3]), "p_vector_3d", false),
        tp("Scaling", v3([1.0; 3]), "p_vector_3d", false),
        tp("TextureRotationPivot", v3([0.0; 3]), "p_vector_3d", false),
        tp("TextureScalingPivot", v3([0.0; 3]), "p_vector_3d", false),
        tp("UseMaterial", PV::I(0), "p_bool", false),
        tp("UseMipMap", PV::I(0), "p_bool", false),
    ]
}

fn template_video() -> Vec<TProp> {
    vec![
        tp("Width", PV::I(0), "p_integer", false),
        tp("Height", PV::I(0), "p_integer", false),
        tp("Path", PV::S(String::new()), "p_string_url", false),
        tp("AccessMode", PV::I(0), "p_enum", false),
        tp("StartFrame", PV::I(0), "p_integer", false),
        tp("StopFrame", PV::I(0), "p_integer", false),
        tp("Offset", PV::I(0), "p_timestamp", false),
        tp("PlaySpeed", PV::F(0.0), "p_double", false),
        tp("FreeRunning", PV::I(0), "p_bool", false),
        tp("Loop", PV::I(0), "p_bool", false),
        tp("InterlaceMode", PV::I(0), "p_enum", false),
        tp("ImageSequence", PV::I(0), "p_bool", false),
        tp("ImageSequenceOffset", PV::I(0), "p_integer", false),
        tp("FrameRate", PV::F(0.0), "p_double", false),
        tp("LastFrame", PV::I(0), "p_integer", false),
    ]
}

fn template_animstack() -> Vec<TProp> {
    vec![
        tp("Description", PV::S(String::new()), "p_string", false),
        tp("LocalStart", PV::I(0), "p_timestamp", false),
        tp("LocalStop", PV::I(0), "p_timestamp", false),
        tp("ReferenceStart", PV::I(0), "p_timestamp", false),
        tp("ReferenceStop", PV::I(0), "p_timestamp", false),
    ]
}

fn template_animlayer() -> Vec<TProp> {
    vec![
        tp("Weight", PV::F(100.0), "p_number", true),
        tp("Mute", PV::I(0), "p_bool", false),
        tp("Solo", PV::I(0), "p_bool", false),
        tp("Lock", PV::I(0), "p_bool", false),
        tp("Color", v3([0.8, 0.8, 0.8]), "p_color_rgb", false),
        tp("BlendMode", PV::I(0), "p_enum", false),
        tp("RotationAccumulationMode", PV::I(0), "p_enum", false),
        tp("ScaleAccumulationMode", PV::I(0), "p_enum", false),
        tp("BlendModeBypass", PV::I(0), "p_ulonglong", false),
    ]
}

fn tmpl(type_name: &'static [u8], prop_type_name: &'static [u8], props: Vec<TProp>, users: usize) -> Template {
    Template { type_name, prop_type_name, props, users, written: false }
}

/// `fbx_templates_generate`: writes the ObjectType elements and sets the `written` flags.
fn templates_generate(defs: &mut Elem, templates: &mut [(&'static str, Template)]) {
    let mut groups: Vec<(&'static [u8], Vec<usize>, usize)> = Vec::new();
    for (i, (_, t)) in templates.iter().enumerate() {
        match groups.iter_mut().find(|g| g.0 == t.type_name) {
            Some(g) => {
                // A dict by prop_type_name: a second template of the same sub type replaces the first.
                if let Some(pos) = g.1.iter().position(|&j| templates[j].1.prop_type_name == t.prop_type_name) {
                    g.1[pos] = i;
                } else {
                    g.1.push(i);
                }
                g.2 += t.users;
            }
            None => groups.push((t.type_name, vec![i], t.users)),
        }
    }
    for (type_name, subs, users) in groups {
        let te = defs.push(b"ObjectType", vec![s(type_name)]);
        te.push(b"Count", vec![Prop::I32(users as i32)]);
        let chosen = if subs.len() == 1 {
            subs[0]
        } else {
            let mut best = subs[0];
            let (mut max_users, mut max_props) = (-1i64, -1i64);
            for &j in &subs {
                let t = &templates[j].1;
                let (u, p) = (t.users as i64, t.props.len() as i64);
                if u > max_users || (u == max_users && p > max_props) {
                    max_users = u;
                    max_props = p;
                    best = j;
                }
            }
            best
        };
        templates[chosen].1.written = true;
        let t = templates[chosen].1.clone();
        if !t.prop_type_name.is_empty() && !t.props.is_empty() {
            let pt = te.push(b"PropertyTemplate", vec![s(t.prop_type_name)]);
            let props = pt.push(b"Properties70", vec![]);
            for (name, value, ptn, anim) in &t.props {
                props_set_raw(props, ptn, name, value, flags(*anim, false, false));
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// UUIDs
// ---------------------------------------------------------------------------------------------

struct Uuids {
    by_key: HashMap<String, i64>,
    used: HashSet<i64>,
}

impl Uuids {
    /// `get_fbx_uuid_from_key` with a FNV-1a hash in place of Python `hash()`.
    fn get(&mut self, key: &str) -> i64 {
        if let Some(&u) = self.by_key.get(key) {
            return u;
        }
        let mut h: u64 = 0xcbf29ce484222325;
        for b in key.bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
        let mut uuid = (h >> 1) as i64;
        if uuid > 1_000_000_000 {
            let t = uuid % 1_000_000_000;
            if !self.used.contains(&t) {
                uuid = t;
            }
        }
        while self.used.contains(&uuid) {
            uuid += 1;
        }
        self.used.insert(uuid);
        self.by_key.insert(key.to_string(), uuid);
        uuid
    }
}

// ---------------------------------------------------------------------------------------------
// The Blender data of a glTF scene
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq)]
enum Kind {
    Empty,
    Mesh,
    Armature,
}

struct Obj {
    name: String,
    node: usize,
    kind: Kind,
    parent: Option<usize>,
    /// Bone index (Blender order) of a bone parent.
    parent_bone: Option<usize>,
    mpi: M4,
    loc: V3,
    rot: V3,
    scale: V3,
    hide: bool,
    mesh: Option<usize>,
    materials: Vec<Option<usize>>,
    arm: Option<usize>,
    /// The armature object of the armature modifier.
    modifier: Option<usize>,
    custom: Map<String, Value>,
}

impl Obj {
    fn basis(&self) -> M4 {
        object_to_mat4(self.loc, ObRot::Euler(self.rot, 1), self.scale)
    }
}

struct ArmData {
    arm: Armature,
    pose: PoseValues,
    /// `pose.bones[].matrix` (armature space) of the export state.
    pose_mats: Vec<M4>,
    custom: Vec<Map<String, Value>>,
}

struct MeshData {
    m: TopoMesh,
    key: String,
    shape_values: Vec<f32>,
}

/// One sampled glTF channel: frames (snapped), values (components per key), path.
#[derive(Clone)]
struct Chan {
    frames: Vec<f64>,
    values: Vec<f32>,
    comps: usize,
}

impl Chan {
    /// F-curve value (linear, constant outside the keys) of each component at frame `f`.
    fn sample(&self, f: f64) -> Vec<f32> {
        let n = self.frames.len();
        let c = self.comps;
        let at = |k: usize| self.values[k * c..k * c + c].to_vec();
        if n == 0 {
            return vec![0.0; c];
        }
        if f <= self.frames[0] {
            return at(0);
        }
        if f >= self.frames[n - 1] {
            return at(n - 1);
        }
        let j = self.frames.partition_point(|&x| x <= f);
        let (f0, f1) = (self.frames[j - 1], self.frames[j]);
        let fac = ((f - f0) / (f1 - f0)) as f32;
        let (a, b) = (at(j - 1), at(j));
        a.iter().zip(&b).map(|(x, y)| x + (y - x) * fac).collect()
    }
}

#[derive(Default, Clone)]
struct NodeChans {
    t: Option<Chan>,
    r: Option<Chan>,
    s: Option<Chan>,
}

struct Action {
    name: String,
    /// Object of the channels: the node owner object, or a mesh for weights only.
    object: usize,
    obj: Option<NodeChans>,
    /// Bone index -> channels.
    bones: Vec<(usize, NodeChans)>,
    /// Mesh weights (shape key values).
    weights: Option<Chan>,
    frame_range: (f32, f32),
}

struct Model {
    objects: Vec<Obj>,
    arms: Vec<ArmData>,
    meshes: Vec<MeshData>,
    actions: Vec<Action>,
    /// The active action of each object.
    active: HashMap<usize, usize>,
    /// The active shape key action of each mesh object.
    active_shape: HashMap<usize, usize>,
    fps: i32,
    fps_base: f32,
    warnings: Vec<String>,
}

/// The order of the ID lists in `bpy.data` (`id_sort_by_name`: `BLI_strcasecmp`, ASCII `tolower` per byte).
/// Names that are equal without case keep the byte order.
fn id_name_cmp(a: &str, b: &str) -> std::cmp::Ordering {
    let la = a.bytes().map(|c| c.to_ascii_lowercase());
    let lb = b.bytes().map(|c| c.to_ascii_lowercase());
    la.cmp(lb).then_with(|| a.cmp(b))
}

fn unique_name(used: &mut HashSet<String>, want: &str) -> String {
    let want = if want.is_empty() { "Object" } else { want };
    let mut n = want.to_string();
    let (base, mut k) = match want.rsplit_once('.') {
        Some((b, num)) if num.len() == 3 && num.chars().all(|c| c.is_ascii_digit()) => (b.to_string(), num.parse::<i32>().unwrap()),
        _ => (want.to_string(), 0),
    };
    while used.contains(&n) {
        k += 1;
        n = format!("{base}.{k:03}");
    }
    used.insert(n.clone());
    n
}

fn extras<'a>(scene: &'a Scene, n: usize, key: &str) -> Option<&'a Value> {
    scene.nodes().get(n)?.get("extras")?.get(key)
}

/// Snap a glTF time (seconds) to a frame: frames near an integer become the integer.
fn time_to_frame(t: f32, fps: f64) -> f64 {
    let f = t as f64 * fps;
    let r = f.round();
    if (f - r).abs() < 1e-3 { r } else { f }
}

fn read_model(scene: &Scene, warnings: &mut Vec<String>) -> R<Model> {
    let nodes = scene.nodes();
    let nn = nodes.len();
    let parents = scene.parents();
    // Armatures.
    let arm_ids = gltf_io::list_armatures(scene);
    let mut arms = Vec::new();
    // node -> (armature index, bone index)
    let mut joint_of: HashMap<usize, (usize, usize)> = HashMap::new();
    let mut arm_node: Vec<Option<usize>> = Vec::new();
    for &a in &arm_ids {
        let (arm, pose) = gltf_io::read_armature(scene, a, &gltf_io::ImportSettings::default()).map_err(|e| e.0)?;
        let ai = arms.len();
        for (bi, b) in arm.bones.iter().enumerate() {
            joint_of.insert(b.node, (ai, bi));
        }
        let pose_mats = hcsmith_core::armature::evaluate(&arm, &pose);
        let custom = arm.bones.iter().map(|b| extras(scene, b.node, "hcsmith_bone").and_then(|e| e.get("custom")).and_then(Value::as_object).cloned().unwrap_or_default()).collect();
        arm_node.push(if a == usize::MAX { None } else { Some(a) });
        arms.push(ArmData { arm, pose, pose_mats, custom });
    }
    // Objects: every node that is not a joint, in node order; a dummy root armature gets an object.
    let mut used = HashSet::new();
    let mut objects: Vec<Obj> = Vec::new();
    let mut obj_of: Vec<Option<usize>> = vec![None; nn];
    let fps_ex = (0..nn).find_map(|n| extras(scene, n, "hcsmith_armature")).cloned();
    let fps = fps_ex.as_ref().and_then(|e| e.get("fps")).and_then(Value::as_i64).unwrap_or(24) as i32;
    let fps_base = fps_ex.as_ref().and_then(|e| e.get("fps_base")).and_then(Value::as_f64).unwrap_or(1.0) as f32;
    for n in 0..nn {
        if joint_of.contains_key(&n) {
            continue;
        }
        let nd = &nodes[n];
        let name = nd.get("name").and_then(Value::as_str).unwrap_or("");
        let want = if name.is_empty() { format!("Node_{n}") } else { name.to_string() };
        let name = unique_name(&mut used, &want);
        let ai = arm_node.iter().position(|x| *x == Some(n));
        let kind = if ai.is_some() {
            Kind::Armature
        } else if nd.get("mesh").is_some() {
            Kind::Mesh
        } else {
            Kind::Empty
        };
        let fx = extras(scene, n, "hcsmith_fbx_object");
        let mpi = fx.and_then(|e| e.get("matrix_parent_inverse")).and_then(Value::as_array).map(|a| a.iter().map(|x| x.as_f64().unwrap_or(0.0)).collect::<Vec<_>>()).filter(|a| a.len() == 16).map(|a| array_to_matrix4(&a)).unwrap_or(M4_IDENT);
        let hide = fx.and_then(|e| e.get("hide_viewport")).and_then(Value::as_bool).unwrap_or(false);
        let custom = fx.and_then(|e| e.get("custom")).and_then(Value::as_object).cloned().unwrap_or_default();
        obj_of[n] = Some(objects.len());
        objects.push(Obj { name, node: n, kind, parent: None, parent_bone: None, mpi, loc: [0.0; 3], rot: [0.0; 3], scale: [1.0; 3], hide, mesh: None, materials: Vec::new(), arm: ai, modifier: None, custom });
    }
    for (ai, an) in arm_node.iter().enumerate() {
        if an.is_none() {
            let name = unique_name(&mut used, &arms[ai].arm.name.clone());
            objects.push(Obj { name, node: usize::MAX, kind: Kind::Armature, parent: None, parent_bone: None, mpi: M4_IDENT, loc: [0.0; 3], rot: [0.0; 3], scale: [1.0; 3], hide: false, mesh: None, materials: Vec::new(), arm: Some(ai), modifier: None, custom: Map::new() });
        }
    }
    let arm_obj = |ai: usize, objects: &[Obj]| -> usize { objects.iter().position(|o| o.arm == Some(ai)).unwrap() };
    // Parents and object values.
    let nobj = objects.len();
    for oi in 0..nobj {
        let n = objects[oi].node;
        if n == usize::MAX {
            continue;
        }
        let mut pre = objects[oi].mpi;
        match parents[n] {
            Some(p) => match joint_of.get(&p) {
                Some(&(ai, bi)) => {
                    objects[oi].parent = Some(arm_obj(ai, &objects));
                    objects[oi].parent_bone = Some(bi);
                    pre = mul(&translation([0.0, arms[ai].arm.bones[bi].length, 0.0]), &pre);
                }
                None => objects[oi].parent = obj_of[p],
            },
            None => {
                // A joint root of a dummy armature: no parent.
            }
        }
        let (l, r, sc) = match scene.source_object(n) {
            Some([l, e, sc]) if objects[oi].mpi == M4_IDENT && objects[oi].parent_bone.is_none() => (l, e, sc),
            _ => {
                let (t, q, sc) = node_trs_blender(&nodes[n]);
                let local = hcsmith_core::armature::amath::loc_quat_size_to_mat4(t, q, sc);
                let basis = mul(&inverted_safe(&pre), &local);
                let (l, q, sc) = decompose(&basis);
                (l, quat_to_euler_xyz(q, None), sc)
            }
        };
        objects[oi].loc = l;
        objects[oi].rot = r;
        objects[oi].scale = sc;
    }
    // Meshes, materials, skins.
    let mut meshes: Vec<MeshData> = Vec::new();
    let mut mesh_of_gltf: HashMap<usize, usize> = HashMap::new();
    for oi in 0..nobj {
        let n = objects[oi].node;
        if n == usize::MAX || objects[oi].kind != Kind::Mesh {
            continue;
        }
        let gm = nodes[n]["mesh"].as_u64().unwrap_or(0) as usize;
        let skin = nodes[n].get("skin").and_then(Value::as_u64).map(|x| x as usize);
        let from_source = scene.source_mesh(gm).is_some();
        let mi = match mesh_of_gltf.get(&gm) {
            Some(&m) => m,
            None => {
                let mut m = match scene.source_mesh(gm) {
                    Some(m) => m.clone(),
                    None => hcsmith_core::topomesh::from_gltf_with(scene, gm, skin, &Default::default()).map_err(|e| e.0)?.0,
                };
                if let Some(name) = scene.meshes()[gm].get("name").and_then(Value::as_str) {
                    m.name = name.to_string();
                }
                let w: Vec<f32> = nodes[n].get("weights").or_else(|| scene.meshes()[gm].get("weights")).and_then(Value::as_array).map(|a| a.iter().map(|x| x.as_f64().unwrap_or(0.0) as f32).collect()).unwrap_or_default();
                let mut sv = vec![0.0f32; m.shape_keys.len()];
                for (k, v) in w.iter().enumerate().take(sv.len()) {
                    sv[k] = *v;
                }
                meshes.push(MeshData { key: String::new(), m, shape_values: sv });
                mesh_of_gltf.insert(gm, meshes.len() - 1);
                meshes.len() - 1
            }
        };
        objects[oi].mesh = Some(mi);
        objects[oi].materials = meshes[mi].m.materials.clone();
        if let Some(sk) = skin {
            let j0 = scene.skins().get(sk).and_then(|s| s.get("joints")).and_then(Value::as_array).and_then(|a| a.first()).and_then(Value::as_u64).map(|x| x as usize);
            if let Some(&(ai, _)) = j0.and_then(|j| joint_of.get(&j)) {
                let ao = arm_obj(ai, &objects);
                objects[oi].modifier = Some(ao);
                // Blender glTF importer `vnode.py::move_skinned_meshes`: a glTF skinned mesh ignores its node
                // transform, and `skin_into_bind_pose` gives the vertices in armature space. The mesh object
                // becomes a child of the armature with the identity transform (when the node has no animation
                // and no children; else Blender makes a new child object, which the port does not do).
                let fx = extras(scene, n, "hcsmith_fbx_object");
                let skin_object = fx.and_then(|e| e.get("skin_object")).filter(|_| from_source);
                if let Some(so) = skin_object {
                    // The unchanged source mesh of an FBX import (vertices in object space): the Blender object
                    // values that the import keeps (`scene.rs`, skinned mesh in armature space in the glTF).
                    let v3 = |k: &str| -> Option<[f32; 3]> {
                        let a = so.get(k)?.as_array()?;
                        Some([a.first()?.as_f64()? as f32, a.get(1)?.as_f64()? as f32, a.get(2)?.as_f64()? as f32])
                    };
                    if let (Some(l), Some(r), Some(sc)) = (v3("loc"), v3("rot"), v3("scale")) {
                        let o = &mut objects[oi];
                        o.loc = l;
                        o.rot = r;
                        o.scale = sc;
                    }
                } else if !from_source && hcsmith_core::topomesh::ImportOptions::default().skin_into_bind_pose {
                    let animated = scene.animations().iter().any(|an| {
                        an.get("channels").and_then(Value::as_array).into_iter().flatten().any(|ch| ch.get("target").and_then(|t| t.get("node")).and_then(Value::as_u64) == Some(n as u64))
                    });
                    let children = nodes[n].get("children").and_then(Value::as_array).is_some_and(|c| !c.is_empty());
                    if !animated && !children {
                        let o = &mut objects[oi];
                        o.parent = Some(ao);
                        o.parent_bone = None;
                        o.mpi = M4_IDENT;
                        o.loc = [0.0; 3];
                        o.rot = [0.0; 3];
                        o.scale = [1.0; 3];
                    } else {
                        warnings.push(format!("fbx export: skinned mesh node {:?} has an animation or children; its node transform stays (Blender makes a new child object of the armature)", objects[oi].name));
                    }
                }
            }
        }
        if objects[oi].modifier.is_none() {
            // An armature modifier with no glTF skin (a mesh with no vertex groups): the FBX import extras.
            let want = extras(scene, n, "hcsmith_fbx_object").and_then(|e| e.get("armature_modifier")).and_then(Value::as_str);
            if let Some(want) = want {
                objects[oi].modifier = arm_node.iter().position(|x| x.is_some_and(|an| nodes[an].get("name").and_then(Value::as_str) == Some(want))).map(|ai| arm_obj(ai, &objects));
            }
        }
    }
    // Mesh names are unique in bpy.data.meshes.
    let mut used_me = HashSet::new();
    for md in meshes.iter_mut() {
        md.m.name = unique_name(&mut used_me, &md.m.name.clone());
        md.key = format!("BMesh#{}", md.m.name);
    }
    // Actions.
    let real_fps = fps as f64 / fps_base as f64;
    let mut actions: Vec<Action> = Vec::new();
    for anim in scene.animations() {
        let aname = anim.get("name").and_then(Value::as_str).unwrap_or("Action").to_string();
        let a_fps = anim.get("extras").and_then(|e| e.get("hcsmith_action")).map(|e| e.get("fps").and_then(Value::as_i64).unwrap_or(fps as i64) as f64 / e.get("fps_base").and_then(Value::as_f64).unwrap_or(fps_base as f64) as f32 as f64).unwrap_or(real_fps);
        let samplers = anim.get("samplers").and_then(Value::as_array).cloned().unwrap_or_default();
        let mut per: Vec<Action> = Vec::new();
        for ch in anim.get("channels").and_then(Value::as_array).into_iter().flatten() {
            let Some(node) = ch.get("target").and_then(|t| t.get("node")).and_then(Value::as_u64).map(|x| x as usize) else { continue };
            let path = ch.get("target").and_then(|t| t.get("path")).and_then(Value::as_str).unwrap_or("");
            let Some(sp) = ch.get("sampler").and_then(Value::as_u64).and_then(|i| samplers.get(i as usize)) else { continue };
            let read = |k: &str| -> Option<Vec<f32>> { sp.get(k).and_then(Value::as_u64).and_then(|i| scene.data.accessors.get(i as usize)).map(|a| a.to_f32()) };
            let (Some(input), Some(output)) = (read("input"), read("output")) else { continue };
            if input.is_empty() {
                continue;
            }
            let frames: Vec<f64> = input.iter().map(|&t| time_to_frame(t, a_fps)).collect();
            let comps = output.len() / input.len();
            let interp = sp.get("interpolation").and_then(Value::as_str).unwrap_or("LINEAR");
            let values = if interp == "CUBICSPLINE" {
                // Keep the value of each key (in tangent, value, out tangent).
                output.chunks(comps / 3).skip(1).step_by(3).flatten().copied().collect()
            } else {
                output
            };
            let comps = values.len() / input.len();
            let chan = Chan { frames, values, comps };
            let (owner, bone) = match joint_of.get(&node) {
                Some(&(ai, bi)) => (arm_obj(ai, &objects), Some(bi)),
                None => match obj_of.get(node).copied().flatten() {
                    Some(o) => (o, None),
                    None => continue,
                },
            };
            let ai = match per.iter().position(|a| a.object == owner) {
                Some(p) => p,
                None => {
                    per.push(Action { name: aname.clone(), object: owner, obj: None, bones: Vec::new(), weights: None, frame_range: (0.0, 0.0) });
                    per.len() - 1
                }
            };
            let act = &mut per[ai];
            if path == "weights" {
                act.weights = Some(chan);
                continue;
            }
            let nc = match bone {
                Some(bi) => match act.bones.iter().position(|x| x.0 == bi) {
                    Some(p) => &mut act.bones[p].1,
                    None => {
                        act.bones.push((bi, NodeChans::default()));
                        &mut act.bones.last_mut().unwrap().1
                    }
                },
                None => act.obj.get_or_insert_with(NodeChans::default),
            };
            match path {
                "translation" => nc.t = Some(chan),
                "rotation" => nc.r = Some(chan),
                "scale" => nc.s = Some(chan),
                _ => {}
            }
        }
        let multi = per.len() > 1;
        for mut a in per {
            if multi {
                a.name = format!("{}|{}", objects[a.object].name, a.name);
            }
            let mut fr = (f32::MAX, f32::MIN);
            let mut scan = |c: &Option<Chan>| {
                if let Some(c) = c {
                    for &f in &c.frames {
                        fr.0 = fr.0.min(f as f32);
                        fr.1 = fr.1.max(f as f32);
                    }
                }
            };
            if let Some(o) = &a.obj {
                scan(&o.t);
                scan(&o.r);
                scan(&o.s);
            }
            for (_, b) in &a.bones {
                scan(&b.t);
                scan(&b.r);
                scan(&b.s);
            }
            scan(&a.weights);
            a.frame_range = if fr.0 <= fr.1 { fr } else { (0.0, 0.0) };
            actions.push(a);
        }
    }
    // Action names are unique in bpy.data.actions.
    let mut used_act = HashSet::new();
    for a in actions.iter_mut() {
        a.name = unique_name(&mut used_act, &a.name.clone());
    }
    let mut active = HashMap::new();
    let mut active_shape = HashMap::new();
    for (i, a) in actions.iter().enumerate() {
        if a.obj.is_some() || !a.bones.is_empty() {
            active.entry(a.object).or_insert(i);
        }
        if a.weights.is_some() {
            active_shape.entry(a.object).or_insert(i);
        }
    }
    let _ = warnings;
    Ok(Model { objects, arms, meshes, actions, active, active_shape, fps, fps_base, warnings: Vec::new() })
}

/// `Quaternion.to_euler('XYZ'[, compat])`.
fn quat_to_euler_xyz(q: Q4, compat: Option<V3>) -> V3 {
    let m = quat_to_mat3(normalize_qt(q));
    match compat {
        Some(c) => mat3_normalized_to_compatible_eulo(c, 1, &m),
        None => {
            // mat3_normalized_to_eulO: the smaller of the two solutions.
            let (i, j, k) = (0, 1, 2);
            let cy = m[i][i].hypot(m[i][j]);
            let (e1, e2) = if cy > 0.0000375 {
                (
                    [m[j][k].atan2(m[k][k]), (-m[i][k]).atan2(cy), m[i][j].atan2(m[i][i])],
                    [(-m[j][k]).atan2(-m[k][k]), (-m[i][k]).atan2(-cy), (-m[i][j]).atan2(-m[i][i])],
                )
            } else {
                let e = [(-m[k][j]).atan2(m[j][j]), (-m[i][k]).atan2(cy), 0.0];
                (e, e)
            };
            if e1[0].abs() + e1[1].abs() + e1[2].abs() > e2[0].abs() + e2[1].abs() + e2[2].abs() { e2 } else { e1 }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Export state (ObjectWrapper)
// ---------------------------------------------------------------------------------------------

/// An FBX object: a Blender object or a bone (`ObjectWrapper`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Ob {
    Obj(usize),
    Bone(usize, usize),
}

struct State<'a> {
    md: &'a Model,
    /// Object basis matrices and pose matrices (changed during the bake).
    basis: Vec<M4>,
    pose_mats: Vec<Vec<M4>>,
    shape_values: Vec<Vec<f32>>,
    global_matrix: M4,
    global_matrix_inv: M4,
    bake_space_transform: bool,
    bone_correction: Option<M4>,
    bone_correction_inv: Option<M4>,
    parented_to_armature: HashSet<usize>,
}

impl<'a> State<'a> {
    fn arm_of(&self, oi: usize) -> &ArmData {
        &self.md.arms[self.md.objects[oi].arm.unwrap()]
    }

    /// `BKE_object_get_parent_matrix` of object `oi` (world of the parent, or of the bone tail).
    fn parent_matrix(&self, oi: usize) -> M4 {
        let o = &self.md.objects[oi];
        let p = o.parent.unwrap();
        let pw = self.world(p);
        match o.parent_bone {
            Some(b) => {
                let ad = self.arm_of(p);
                let pm = self.pose_mats[self.md.objects[p].arm.unwrap()][b];
                let len = ad.arm.bones[b].length;
                let mut t = pm;
                for k in 0..3 {
                    t[3][k] += pm[1][k] * len;
                }
                mul_m4(&pw, &t)
            }
            None => pw,
        }
    }

    /// `Object.matrix_world`.
    fn world(&self, oi: usize) -> M4 {
        let o = &self.md.objects[oi];
        let local = mul_m4(&o.mpi, &self.basis[oi]);
        match o.parent {
            None => local,
            Some(_) => mul_m4(&self.parent_matrix(oi), &local),
        }
    }

    fn parent(&self, ob: Ob) -> Option<Ob> {
        match ob {
            Ob::Obj(oi) => {
                let o = &self.md.objects[oi];
                match (o.parent, o.parent_bone) {
                    (Some(p), Some(b)) => Some(Ob::Bone(p, b)),
                    (Some(p), None) => Some(Ob::Obj(p)),
                    _ => None,
                }
            }
            Ob::Bone(a, b) => match self.arm_of(a).arm.bones[b].parent {
                Some(pb) => Some(Ob::Bone(a, pb)),
                None => Some(Ob::Obj(a)),
            },
        }
    }

    fn matrix_local(&self, ob: Ob) -> M4 {
        match ob {
            Ob::Obj(oi) => match self.md.objects[oi].parent {
                Some(_) => mul_m4(&invert_m4(&self.parent_matrix(oi)).0, &self.world(oi)),
                None => self.world(oi),
            },
            Ob::Bone(a, b) => {
                let pm = &self.pose_mats[self.md.objects[a].arm.unwrap()];
                match self.arm_of(a).arm.bones[b].parent {
                    Some(p) => mul(&inverted_safe(&pm[p]), &pm[b]),
                    None => pm[b],
                }
            }
        }
    }

    fn matrix_global(&self, ob: Ob) -> M4 {
        match ob {
            Ob::Obj(oi) => self.world(oi),
            Ob::Bone(a, b) => mul(&self.world(a), &self.pose_mats[self.md.objects[a].arm.unwrap()][b]),
        }
    }

    fn matrix_rest_local(&self, ob: Ob) -> M4 {
        match ob {
            Ob::Bone(a, b) => {
                let bones = &self.arm_of(a).arm.bones;
                match bones[b].parent {
                    Some(p) => mul(&inverted_safe(&bones[p].matrix_local), &bones[b].matrix_local),
                    None => bones[b].matrix_local,
                }
            }
            _ => self.matrix_local(ob),
        }
    }

    fn matrix_rest_global(&self, ob: Ob) -> M4 {
        match ob {
            Ob::Bone(a, b) => mul(&self.world(a), &self.arm_of(a).arm.bones[b].matrix_local),
            _ => self.matrix_global(ob),
        }
    }

    fn use_bake_space_transform(&self, ob: Ob) -> bool {
        match ob {
            Ob::Obj(oi) => self.bake_space_transform && matches!(self.md.objects[oi].kind, Kind::Mesh | Kind::Empty),
            _ => false,
        }
    }

    /// `ObjectWrapper.fbx_object_matrix`.
    fn fbx_object_matrix(&self, ob: Ob, rest: bool, local_space: bool, global_space: bool) -> M4 {
        let is_bone = matches!(ob, Ob::Bone(..));
        let has_parent = self.parent(ob).is_some();
        let mut is_global = !local_space && (global_space || !(is_bone || has_parent));
        if let Ob::Obj(oi) = ob {
            is_global = is_global || self.parented_to_armature.contains(&oi);
        }
        let mut matrix = if rest { self.matrix_rest_local(ob) } else { self.matrix_local(ob) };
        let parent = self.parent(ob);
        if is_bone {
            if !is_global {
                if let (Some(bci), Some(Ob::Bone(..))) = (&self.bone_correction_inv, parent) {
                    matrix = mul(bci, &matrix);
                }
            }
            if let Some(bc) = &self.bone_correction {
                matrix = mul(&matrix, bc);
            }
        }
        if let (Ob::Obj(_), Some(Ob::Bone(a, b))) = (ob, parent) {
            let bone = &self.arm_of(a).arm.bones[b];
            let len = py_len3([bone.tail[0] - bone.head[0], bone.tail[1] - bone.head[1], bone.tail[2] - bone.head[2]]);
            matrix = mul(&translation([0.0, len, 0.0]), &matrix);
        }
        if let Some(p) = parent {
            if is_global {
                matrix = mul(&if rest { self.matrix_rest_global(p) } else { self.matrix_global(p) }, &matrix);
            } else if self.use_bake_space_transform(p) {
                matrix = mul(&if rest { self.matrix_rest_local(p) } else { self.matrix_local(p) }, &matrix);
                let par_mat = self.fbx_object_matrix(p, rest, true, false);
                matrix = mul(&inverted_safe(&par_mat), &matrix);
            }
        }
        if self.use_bake_space_transform(ob) {
            matrix = mul(&matrix, &self.global_matrix_inv);
        }
        if is_global {
            matrix = mul(&self.global_matrix, &matrix);
        }
        matrix
    }

    /// `fbx_object_tx`: (loc, rot XYZ Euler radians, scale).
    fn fbx_object_tx(&self, ob: Ob, rest: bool, compat: Option<V3>) -> (V3, V3, V3) {
        let m = self.fbx_object_matrix(ob, rest, false, false);
        let (l, q, sc) = decompose(&m);
        (l, quat_to_euler_xyz(q, compat), sc)
    }
}

/// `Vector.length` of a float vector: double sqrt, stored as float.
fn py_len3(v: V3) -> f32 {
    hcsmith_core::armature::amath::py_length(v) as f32
}

fn rad2deg(v: V3) -> [f64; 3] {
    let c = 360.0 / (std::f64::consts::PI * 2.0);
    [v[0] as f64 * c, v[1] as f64 * c, v[2] as f64 * c]
}

fn d3(v: V3) -> [f64; 3] {
    [v[0] as f64, v[1] as f64, v[2] as f64]
}

// ---------------------------------------------------------------------------------------------
// Animation (AnimationCurveNodeWrapper)
// ---------------------------------------------------------------------------------------------

#[derive(Clone)]
struct Acnw {
    /// (elem key, fbx group, fbx gname, fbx item names)
    groups: Vec<(String, String, String, Vec<String>)>,
    force_keying: bool,
    force_startend: bool,
    defaults: Vec<f64>,
    times: Vec<i64>,
    values: Vec<Vec<f64>>,
    mask: Vec<Vec<bool>>,
}

impl Acnw {
    fn new(elem_key: &str, kind: &str, force_keying: bool, force_startend: bool, defaults: Vec<f64>) -> Acnw {
        let (g, n, items): (&str, &str, &[&str]) = match kind {
            "LCL_TRANSLATION" => ("Lcl Translation", "T", &["X", "Y", "Z"]),
            "LCL_ROTATION" => ("Lcl Rotation", "R", &["X", "Y", "Z"]),
            "LCL_SCALING" => ("Lcl Scaling", "S", &["X", "Y", "Z"]),
            _ => ("DeformPercent", "DeformPercent", &["DeformPercent"]),
        };
        Acnw {
            groups: vec![(elem_key.to_string(), g.to_string(), n.to_string(), items.iter().map(|s| s.to_string()).collect())],
            force_keying,
            force_startend,
            defaults,
            times: Vec::new(),
            values: Vec::new(),
            mask: Vec::new(),
        }
    }
    fn is_true(&self) -> bool {
        self.mask.iter().any(|m| m.iter().any(|&x| x))
    }
    fn set_keyframes(&mut self, times: Vec<i64>, values: Vec<Vec<f64>>) {
        self.mask = values.iter().map(|v| vec![true; v.len()]).collect();
        self.times = times;
        self.values = values;
    }
    /// `simplify`.
    fn simplify(&mut self, fac: f64, force_keep: bool) {
        if self.times.is_empty() && self.values.is_empty() {
            return;
        }
        if fac == 0.0 {
            return;
        }
        let min_reldiff_fac = fac * 1.0e-3;
        let min_absdiff_fac = 0.1;
        for (vals, mask) in self.values.iter().zip(self.mask.iter_mut()) {
            mask.iter_mut().for_each(|m| *m = false);
            let n = vals.len();
            if n == 0 {
                continue;
            }
            for i in 1..n {
                let (p, c) = (vals[i - 1], vals[i]);
                if (c - p).abs() > min_reldiff_fac * (c.abs() + p.abs()).max(min_absdiff_fac) {
                    mask[i - 1] = true;
                    mask[i] = true;
                }
            }
            // The nearest enabled previous sample of each disabled sample.
            let mut p_idx: Vec<usize> = (1..n).collect();
            for i in 0..n - 1 {
                if !mask[i + 1] {
                    p_idx[i] = 0;
                }
            }
            for i in 1..p_idx.len() {
                p_idx[i] = p_idx[i].max(p_idx[i - 1]);
            }
            let to_check: Vec<usize> = (0..n - 1).filter(|&i| !mask[i + 1] && vals[i] != vals[i + 1]).collect();
            let enough: Vec<bool> = to_check
                .iter()
                .map(|&i| {
                    let c = vals[i + 1];
                    let pv = vals[p_idx[i]];
                    (c - pv).abs() > min_reldiff_fac * (c.abs() + pv.abs()).max(min_absdiff_fac)
                })
                .collect();
            if enough.iter().any(|&x| x) {
                let mut new_p_idx: i64 = -1;
                let mut new_p_val = -1.0f64;
                let mut new_abs_p_val = -1.0f64;
                for (k, &cur) in to_check.iter().enumerate() {
                    let c_val = vals[cur + 1];
                    let c_abs = c_val.abs();
                    let old_p = p_idx[cur] as i64;
                    let mut e = enough[k];
                    if new_p_idx > old_p {
                        e = (c_val - new_p_val).abs() > min_reldiff_fac * (c_abs + new_abs_p_val).max(min_absdiff_fac);
                    }
                    if e {
                        mask[cur + 1] = true;
                        new_p_idx = cur as i64;
                        new_p_val = c_val;
                        new_abs_p_val = c_abs;
                    }
                }
            }
        }
        let all_keyed = self.force_keying || (force_keep && !self.is_true());
        let keyed: Vec<bool> = if all_keyed { vec![true; self.mask.len()] } else { self.mask.iter().map(|m| m.iter().any(|&x| x)).collect() };
        if self.force_startend {
            for (k, m) in keyed.iter().zip(self.mask.iter_mut()) {
                if *k && !m.is_empty() {
                    m[0] = true;
                    let l = m.len() - 1;
                    m[l] = true;
                }
            }
        }
    }
}

/// One curve: (curve key, default value, times, values, write flag).
type Curve = (String, f64, Vec<i64>, Vec<f64>, bool);
/// Curve node: fbx prop -> (curve node key, curves (item, curve), name).
type CurveNodes = Vec<(String, (String, Vec<(String, Curve)>, String))>;

struct AnimStack {
    stack_key: String,
    layer_key: String,
    name: Vec<u8>,
    /// elem key -> curve nodes.
    items: Vec<(String, CurveNodes)>,
    f_start: f64,
    f_end: f64,
}

// ---------------------------------------------------------------------------------------------
// save
// ---------------------------------------------------------------------------------------------

/// `export_fbx_bin.save` (batch_mode OFF, all objects).
pub fn save(scene: &Scene, path: &Path, opt: &ExportOptions) -> R<Vec<String>> {
    let mut warnings = Vec::new();
    let md = read_model(scene, &mut warnings)?;
    let root = build(scene, &md, path, opt, &mut warnings)?;
    let bytes = encode::write(&root, FBX_VERSION);
    std::fs::write(path, bytes).map_err(|e| format!("fbx export: {}: {e}", path.display()))?;
    warnings.extend(md.warnings.iter().cloned());
    Ok(warnings)
}

fn key_ob(md: &Model, ob: Ob) -> String {
    match ob {
        Ob::Obj(oi) => format!("BObject#{}", md.objects[oi].name),
        Ob::Bone(a, b) => format!("BObject#{}|BBone#{}", md.objects[a].name, md.arms[md.objects[a].arm.unwrap()].arm.bones[b].name),
    }
}

fn name_ob(md: &Model, ob: Ob) -> String {
    match ob {
        Ob::Obj(oi) => md.objects[oi].name.clone(),
        Ob::Bone(a, b) => md.arms[md.objects[a].arm.unwrap()].arm.bones[b].name.clone(),
    }
}

fn mat_array(m: &M4) -> Prop {
    Prop::ArrF64(matrix4_to_array(m))
}

/// Unique rows (`fast_first_axis_unique` with inverse): rows sorted by their u32 words.
fn unique_rows_f64(rows: &[Vec<f64>]) -> (Vec<Vec<f64>>, Vec<i32>) {
    let key = |r: &Vec<f64>| -> Vec<u32> {
        r.iter()
            .flat_map(|&x| {
                let b = if x == 0.0 { 0u64 } else { x.to_bits() };
                [(b & 0xffff_ffff) as u32, (b >> 32) as u32]
            })
            .collect()
    };
    unique_by_words(rows, key)
}

fn unique_rows_f32(rows: &[Vec<f32>]) -> (Vec<Vec<f32>>, Vec<i32>) {
    let key = |r: &Vec<f32>| -> Vec<u32> { r.iter().map(|&x| if x == 0.0 { 0 } else { x.to_bits() }).collect() };
    unique_by_words(rows, key)
}

fn unique_by_words<T: Clone>(rows: &[Vec<T>], key: impl Fn(&Vec<T>) -> Vec<u32>) -> (Vec<Vec<T>>, Vec<i32>) {
    let keys: Vec<Vec<u32>> = rows.iter().map(&key).collect();
    let mut order: Vec<usize> = (0..rows.len()).collect();
    // One word: uint32; two words: uint64 (high word last); more: UCS4 string (word order).
    let cmp = |a: &Vec<u32>, b: &Vec<u32>| -> std::cmp::Ordering {
        if a.len() == 2 {
            ((a[1] as u64) << 32 | a[0] as u64).cmp(&((b[1] as u64) << 32 | b[0] as u64))
        } else {
            a.cmp(b)
        }
    };
    order.sort_by(|&x, &y| cmp(&keys[x], &keys[y]));
    let mut uniq: Vec<Vec<T>> = Vec::new();
    let mut inv = vec![0i32; rows.len()];
    let mut last: Option<usize> = None;
    for &i in &order {
        if let Some(l) = last {
            if keys[l] == keys[i] {
                inv[i] = (uniq.len() - 1) as i32;
                continue;
            }
        }
        uniq.push(rows[i].clone());
        inv[i] = (uniq.len() - 1) as i32;
        last = Some(i);
    }
    (uniq, inv)
}

/// `np.isclose(a, b, atol, rtol)`.
fn isclose(a: f64, b: f64, atol: f64, rtol: f64) -> bool {
    (a - b).abs() <= atol + rtol * b.abs()
}

/// Civil date of a Unix time (UTC).
fn civil(secs: i64) -> (i64, i64, i64, i64, i64, i64) {
    let days = secs.div_euclid(86400);
    let rem = secs.rem_euclid(86400);
    let z = days + 719468;
    let era = z.div_euclid(146097);
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    (if m <= 2 { y + 1 } else { y }, m, d, rem / 3600, rem % 3600 / 60, rem % 60)
}

#[allow(clippy::too_many_lines)]
fn build(scene: &Scene, md: &Model, path: &Path, opt: &ExportOptions, warnings: &mut Vec<String>) -> R<Elem> {
    let mut uu = Uuids { by_key: HashMap::new(), used: HashSet::new() };
    // Settings (save_single).
    let mut object_types: HashSet<String> = opt.object_types.iter().cloned().collect();
    if object_types.contains("OTHER") {
        object_types.extend(["CURVE", "SURFACE", "FONT", "META"].map(String::from));
    }
    let gm_axes = if opt.use_space_transform { axis_conversion4("Y", "Z", &opt.axis_forward, &opt.axis_up)? } else { M4_IDENT };
    let mut unit_scale: f64 = if opt.apply_unit_scale { 100.0 } else { 100.0 };
    let mut global_matrix = gm_axes;
    match opt.apply_scale_options.as_str() {
        "FBX_SCALE_NONE" => {
            global_matrix = mul(&scale((unit_scale * opt.global_scale) as f32), &global_matrix);
            unit_scale = 1.0;
        }
        "FBX_SCALE_UNITS" => global_matrix = mul(&scale(opt.global_scale as f32), &global_matrix),
        "FBX_SCALE_CUSTOM" => {
            global_matrix = mul(&scale(unit_scale as f32), &global_matrix);
            unit_scale = opt.global_scale;
        }
        _ => unit_scale *= opt.global_scale,
    }
    // Matrix.median_scale: the mean of the column lengths of the 3x3 part.
    let gscale = {
        let m3 = m4_to_m3(&global_matrix);
        let l = |c: usize| ((m3[c][0] * m3[c][0] + m3[c][1] * m3[c][1] + m3[c][2] * m3[c][2]) as f32).sqrt();
        (l(0) + l(1) + l(2)) / 3.0
    } as f64;
    let global_matrix_inv = inverted(&global_matrix).ok_or("fbx export: singular global matrix")?;
    let global_matrix_inv_t = transposed(&global_matrix_inv);
    let (bone_correction, bone_correction_inv) = if (opt.primary_bone_axis.as_str(), opt.secondary_bone_axis.as_str()) != ("Y", "X") {
        let c = axis_conversion4(&opt.secondary_bone_axis, &opt.primary_bone_axis, "X", "Y")?;
        (Some(c), inverted(&c))
    } else {
        (None, None)
    };
    if opt.use_tspace {
        warnings.push("fbx export: use_tspace is not supported; no tangent space written".into());
    }
    if opt.mesh_smooth_type == "SMOOTH_GROUP" {
        warnings.push("fbx export: mesh_smooth_type SMOOTH_GROUP is not supported; FACE written".into());
    }
    let fps = md.fps as f64 / md.fps_base as f64;

    // Objects (sorted by name), filtered by type.
    let type_ok = |k: Kind| -> bool {
        match k {
            Kind::Empty => object_types.contains("EMPTY"),
            Kind::Mesh => object_types.contains("MESH"),
            Kind::Armature => object_types.contains("ARMATURE"),
        }
    };
    let mut order: Vec<usize> = (0..md.objects.len()).filter(|&i| type_ok(md.objects[i].kind)).collect();
    order.sort_by(|&a, &b| md.objects[a].name.cmp(&md.objects[b].name));
    let mut objects: Vec<Ob> = order.iter().map(|&i| Ob::Obj(i)).collect();
    let in_objects = |objs: &[Ob], o: Ob| objs.contains(&o);

    let mut st = State {
        md,
        basis: md.objects.iter().map(Obj::basis).collect(),
        pose_mats: md.arms.iter().map(|a| a.pose_mats.clone()).collect(),
        shape_values: md.meshes.iter().map(|m| m.shape_values.clone()).collect(),
        global_matrix,
        global_matrix_inv,
        bake_space_transform: opt.bake_space_transform,
        bone_correction,
        bone_correction_inv,
        parented_to_armature: HashSet::new(),
    };
    // The export state is the scene state at the current frame: Blender evaluates the active action of
    // each object (and the shape key actions) at `scene.frame_current` (1 after a factory start).
    let mut act_objs: Vec<(usize, usize)> = md.active.iter().map(|(&o, &a)| (o, a)).collect();
    act_objs.sort_unstable();
    for (oi, ai) in act_objs {
        apply_action(&mut st, md, oi, ai, FRAME_CURRENT);
    }
    apply_shape_actions(&mut st, md, FRAME_CURRENT);

    // data_empties, data_meshes.
    let mut data_empties: Vec<(Ob, String)> = objects.iter().filter(|o| matches!(o, Ob::Obj(i) if md.objects[*i].kind == Kind::Empty)).map(|&o| (o, format!("{}|Empty", key_ob(md, o)))).collect();
    let data_meshes: Vec<(usize, usize)> = order.iter().filter(|&&i| md.objects[i].kind == Kind::Mesh).map(|&i| (i, md.objects[i].mesh.unwrap())).collect();
    // Shape keys.
    let geom_mat_co = if opt.bake_space_transform { Some(global_matrix) } else { None };
    let geom_mat_no = if opt.bake_space_transform {
        let mut m = global_matrix_inv_t;
        m[3] = [0.0, 0.0, 0.0, m[3][3]];
        Some(normalized(&m))
    } else {
        None
    };
    // me -> (me_key, shapes_key, [(shape name, channel key, geom key, cos, nors, idx)])
    #[allow(clippy::type_complexity)]
    let mut data_shapes: Vec<(usize, String, Vec<(String, String, String, Vec<f64>, Vec<f64>, Vec<i32>)>)> = Vec::new();
    for &(_, mi) in &data_meshes {
        let me = &md.meshes[mi];
        if me.m.shape_keys.is_empty() || data_shapes.iter().any(|x| x.0 == mi) {
            continue;
        }
        let shapes_key = format!("{}|Shape", me.key);
        let cos_nors = |co: &[[f32; 3]]| -> (Vec<f64>, Vec<f64>) {
            // `KeyBlock.normals_vertex_get` (`BKE_keyblock_mesh_calc_normals`): `normals_calc_verts` of the
            // key positions, the true normals; custom normals of the mesh are not used.
            let mut t = me.m.clone();
            t.positions = co.to_vec();
            let nors = t.vertex_normals_true();
            (vcos(co, geom_mat_co.as_ref()), vcos(&nors, geom_mat_no.as_ref()))
        };
        let base = cos_nors(&me.m.positions);
        let mut shapes = Vec::new();
        for k in &me.m.shape_keys {
            let sv = cos_nors(&k.co);
            let (mut co, mut no, mut idx) = (Vec::new(), Vec::new(), Vec::new());
            if sv.0 != base.0 {
                let nv = me.m.positions.len();
                for v in 0..nv {
                    let similar = (0..3).all(|c| isclose(sv.0[v * 3 + c], base.0[v * 3 + c], 0.0, 1e-6) && isclose(sv.1[v * 3 + c], base.1[v * 3 + c], 1e-4, 1e-6));
                    if !similar {
                        for c in 0..3 {
                            co.push(sv.0[v * 3 + c] - base.0[v * 3 + c]);
                            no.push(sv.1[v * 3 + c] - base.1[v * 3 + c]);
                        }
                        idx.push(v as i32);
                    }
                }
            }
            if idx.is_empty() {
                co = vec![0.0; 3];
                no = vec![0.0; 3];
                idx = vec![0];
            }
            let sk = format!("BShapeKey#{}", k.name);
            shapes.push((k.name.clone(), format!("{}|Shape|{sk}", me.key), format!("{}|Geometry|{sk}", me.key), co, no, idx));
        }
        data_shapes.push((mi, shapes_key, shapes));
    }
    // Armatures.
    // arm object -> [(mesh object, skin key, clusters [(bone, cluster key)])]
    #[allow(clippy::type_complexity)]
    let mut data_skin: Vec<(usize, Vec<(usize, String, Vec<(usize, String)>)>)> = Vec::new();
    let mut data_bones: Vec<(Ob, String)> = Vec::new();
    let mut arm_parents: HashSet<(usize, usize)> = HashSet::new();
    let objs_snapshot: Vec<Ob> = objects.clone();
    for &o in &objs_snapshot {
        let Ob::Obj(ai) = o else { continue };
        if md.objects[ai].kind != Kind::Armature {
            continue;
        }
        data_empties.push((o, format!("{}|Empty", key_ob(md, o))));
        let ad = &md.arms[md.objects[ai].arm.unwrap()];
        let nb = ad.arm.bones.len();
        let mut use_b = vec![!opt.use_armature_deform_only; nb];
        if opt.use_armature_deform_only {
            for b in 0..nb {
                if ad.arm.bones[b].use_deform {
                    use_b[b] = true;
                    let mut p = ad.arm.bones[b].parent;
                    while let Some(x) = p {
                        use_b[x] = true;
                        p = ad.arm.bones[x].parent;
                    }
                }
            }
        }
        let bones: Vec<usize> = (0..nb).filter(|&b| use_b[b]).collect();
        if bones.is_empty() {
            continue;
        }
        for &b in &bones {
            data_bones.push((Ob::Bone(ai, b), format!("{}|Data", key_ob(md, Ob::Bone(ai, b)))));
        }
        let mut defs = Vec::new();
        for &mo in &objs_snapshot {
            let Ob::Obj(mi) = mo else { continue };
            if md.objects[mi].kind != Kind::Mesh || md.objects[mi].modifier != Some(ai) {
                continue;
            }
            let me = &md.meshes[md.objects[mi].mesh.unwrap()];
            let clusters = bones.iter().map(|&b| (b, format!("BObject#{}|{}|BBone#{}|SubDeformerCluster", md.objects[ai].name, me.key, ad.arm.bones[b].name))).collect();
            defs.push((mi, format!("BObject#{}|{}|DeformerSkin", md.objects[ai].name, me.key), clusters));
            arm_parents.insert((ai, mi));
            st.parented_to_armature.insert(mi);
        }
        if !defs.is_empty() {
            data_skin.push((ai, defs));
        }
        objects.extend(bones.iter().map(|&b| Ob::Bone(ai, b)));
    }
    // Leaf bones: (name, parent uuid, node uuid, attr uuid, matrix, hide, size).
    let mut leaf_bones: Vec<(String, i64, i64, i64, M4, bool, f64)> = Vec::new();
    if opt.add_leaf_bones {
        for &(bo, _) in &data_bones {
            let Ob::Bone(a, b) = bo else { continue };
            let has_child = data_bones.iter().any(|&(x, _)| matches!(x, Ob::Bone(a2, c) if a2 == a && md.arms[md.objects[a].arm.unwrap()].arm.bones[c].parent == Some(b)));
            if has_child {
                continue;
            }
            let bone = &md.arms[md.objects[a].arm.unwrap()].arm.bones[b];
            let pkey = key_ob(md, bo);
            let len = py_len3([bone.tail[0] - bone.head[0], bone.tail[1] - bone.head[1], bone.tail[2] - bone.head[2]]);
            let mut m = translation([0.0, len, 0.0]);
            if let Some(bci) = &bone_correction_inv {
                m = mul(bci, &m);
            }
            if let Some(bc) = &bone_correction {
                m = mul(&m, bc);
            }
            let size = 0.1f32 as f64 * (gscale * 33.0);
            leaf_bones.push((format!("{}_end", bone.name), uu.get(&pkey), uu.get(&format!("{pkey}_end_node")), uu.get(&format!("{pkey}_end_nodeattr")), m, false, size));
        }
    }
    // Materials (objects order, slot order).
    let mut data_materials: Vec<(usize, String)> = Vec::new();
    for &o in &objects {
        let Ob::Obj(oi) = o else { continue };
        for &m in md.objects[oi].materials.iter().flatten() {
            if !data_materials.iter().any(|x| x.0 == m) {
                data_materials.push((m, format!("BMaterial#{}", scene.material_name(m))));
            }
        }
    }
    // Textures: (material, socket) -> (key, fbx prop), videos: image -> (key, [(material, socket)]).
    let sockets: &[(&str, &[u8])] = &[
        ("base_color_texture", b"DiffuseColor"),
        ("alpha_texture", b"TransparencyFactor"),
        ("emission_strength_texture", b"EmissiveFactor"),
        ("emission_color_texture", b"EmissiveColor"),
        ("normalmap_texture", b"NormalMap"),
        ("specular_texture", b"SpecularFactor"),
        ("roughness_texture", b"Shininess"),
        ("roughness_texture", b"ShininessExponent"),
        ("metallic_texture", b"ReflectionFactor"),
    ];
    let mat_tex = |m: usize| -> Vec<(String, usize)> { material_textures(scene, m) };
    let mut data_textures: Vec<((usize, String), (String, Vec<u8>, usize))> = Vec::new();
    let mut data_videos: Vec<(usize, String, Vec<(usize, String)>)> = Vec::new();
    for &(m, ref mkey) in &data_materials {
        let texs = mat_tex(m);
        for &(sock, fbx_name) in sockets {
            let slot = sock.trim_end_matches("_texture");
            let Some(&(_, img)) = texs.iter().find(|(s, _)| s == slot) else { continue };
            let k = (m, sock.to_string());
            match data_textures.iter_mut().find(|x| x.0 == k) {
                Some(x) => x.1.1 = fbx_name.to_vec(),
                None => data_textures.push((k.clone(), (format!("{mkey}|{sock}"), fbx_name.to_vec(), img))),
            }
            match data_videos.iter_mut().find(|x| x.0 == img) {
                Some(v) => {
                    if !v.2.contains(&k) {
                        v.2.push(k)
                    }
                }
                None => data_videos.push((img, format!("BImage#{}", image_name(scene, img)), vec![k])),
            }
        }
    }

    // Animations.
    let mut animations: Vec<AnimStack> = Vec::new();
    let mut animated: HashSet<(String, String)> = HashSet::new();
    if opt.bake_anim {
        animations = fbx_animations(&mut st, &objects, &data_shapes, md, opt, fps, &mut uu, warnings);
        for a in &animations {
            for (ek, nodes) in &a.items {
                for (prop, _) in nodes {
                    animated.insert((ek.clone(), prop.clone()));
                }
            }
        }
    }

    // Templates.
    let mut templates: Vec<(&'static str, Template)> = vec![("GlobalSettings", tmpl(b"GlobalSettings", b"", vec![], 1))];
    if !data_empties.is_empty() {
        templates.push(("Null", tmpl(b"NodeAttribute", b"FbxNull", template_null(), data_empties.len())));
    }
    if !data_bones.is_empty() {
        templates.push(("Bone", tmpl(b"NodeAttribute", b"LimbNode", vec![], data_bones.len())));
    }
    if !data_meshes.is_empty() {
        let mut keys: Vec<&str> = data_meshes.iter().map(|&(_, mi)| md.meshes[mi].key.as_str()).collect();
        keys.sort();
        keys.dedup();
        let nbr = keys.len() + data_shapes.iter().map(|x| x.2.len()).sum::<usize>();
        templates.push(("Geometry", tmpl(b"Geometry", b"FbxMesh", template_geometry(), nbr)));
    }
    if !objects.is_empty() {
        templates.push(("Model", tmpl(b"Model", b"FbxNode", template_model(), objects.len())));
    }
    if !arm_parents.is_empty() {
        templates.push(("BindPose", tmpl(b"Pose", b"", vec![], arm_parents.len())));
    }
    if !data_skin.is_empty() || !data_shapes.is_empty() {
        let mut nbr = 0;
        if !data_skin.is_empty() {
            nbr += data_skin.len();
            nbr += data_skin.iter().flat_map(|x| x.1.iter()).map(|d| d.2.len()).sum::<usize>();
        }
        if !data_shapes.is_empty() {
            nbr += data_shapes.len();
            nbr += data_shapes.iter().map(|x| x.2.len()).sum::<usize>();
        }
        templates.push(("Deformers", tmpl(b"Deformer", b"", vec![], nbr)));
    }
    if !data_materials.is_empty() {
        templates.push(("Material", tmpl(b"Material", b"FbxSurfacePhong", template_material(), data_materials.len())));
    }
    if !data_textures.is_empty() {
        templates.push(("TextureFile", tmpl(b"Texture", b"FbxFileTexture", template_texture_file(), data_textures.len())));
    }
    if !data_videos.is_empty() {
        templates.push(("Video", tmpl(b"Video", b"FbxVideo", template_video(), data_videos.len())));
    }
    if !animations.is_empty() {
        let n = animations.len();
        let mut nbr_acnodes = 0;
        let mut nbr_acurves = 0;
        for a in &animations {
            for (_, nodes) in &a.items {
                for (_, (_, curves, _)) in nodes {
                    nbr_acnodes += 1;
                    nbr_acurves += curves.iter().filter(|c| !c.1.2.is_empty()).count();
                }
            }
        }
        templates.push(("AnimationStack", tmpl(b"AnimationStack", b"FbxAnimStack", template_animstack(), n)));
        templates.push(("AnimationLayer", tmpl(b"AnimationLayer", b"FbxAnimLayer", template_animlayer(), n)));
        templates.push(("AnimationCurveNode", tmpl(b"AnimationCurveNode", b"FbxAnimCurveNode", vec![tp("d", PV::None, "p_compound", false)], nbr_acnodes)));
        templates.push(("AnimationCurve", tmpl(b"AnimationCurve", b"", vec![], nbr_acurves)));
    }
    let templates_users: usize = templates.iter().map(|t| t.1.users).sum();

    // Connections.
    let mut conns: Vec<(&'static [u8], i64, i64, Option<Vec<u8>>)> = Vec::new();
    for &o in &objects {
        if let Ob::Obj(oi) = o {
            let par = st.parent(o);
            let par_ok = par.map(|p| in_objects(&objects, p)).unwrap_or(false);
            match par {
                Some(p) if par_ok && !(matches!(p, Ob::Obj(pa) if arm_parents.contains(&(pa, oi)))) => conns.push((b"OO", uu.get(&key_ob(md, o)), uu.get(&key_ob(md, p)), None)),
                _ => conns.push((b"OO", uu.get(&key_ob(md, o)), 0, None)),
            }
        }
    }
    for &(bo, _) in &data_bones {
        let p = st.parent(bo).unwrap();
        if !in_objects(&objects, p) {
            continue;
        }
        conns.push((b"OO", uu.get(&key_ob(md, bo)), uu.get(&key_ob(md, p)), None));
    }
    for &o in &objects {
        match o {
            Ob::Bone(..) => {
                let k = data_bones.iter().find(|x| x.0 == o).unwrap().1.clone();
                conns.push((b"OO", uu.get(&k), uu.get(&key_ob(md, o)), None));
            }
            Ob::Obj(oi) => match md.objects[oi].kind {
                Kind::Empty | Kind::Armature => {
                    let k = data_empties.iter().find(|x| x.0 == o).unwrap().1.clone();
                    conns.push((b"OO", uu.get(&k), uu.get(&key_ob(md, o)), None));
                }
                Kind::Mesh => {
                    let k = md.meshes[md.objects[oi].mesh.unwrap()].key.clone();
                    conns.push((b"OO", uu.get(&k), uu.get(&key_ob(md, o)), None));
                }
            },
        }
    }
    for lb in &leaf_bones {
        conns.push((b"OO", lb.2, lb.1, None));
        conns.push((b"OO", lb.3, lb.2, None));
    }
    for (mi, shapes_key, shapes) in &data_shapes {
        conns.push((b"OO", uu.get(shapes_key), uu.get(&md.meshes[*mi].key), None));
        for sh in shapes {
            conns.push((b"OO", uu.get(&sh.1), uu.get(shapes_key), None));
            conns.push((b"OO", uu.get(&sh.2), uu.get(&sh.1), None));
        }
    }
    for (ai, defs) in &data_skin {
        for (mo, skin_key, clusters) in defs {
            let mk = md.meshes[md.objects[*mo].mesh.unwrap()].key.clone();
            conns.push((b"OO", uu.get(skin_key), uu.get(&mk), None));
            for (b, ck) in clusters {
                conns.push((b"OO", uu.get(ck), uu.get(skin_key), None));
                conns.push((b"OO", uu.get(&key_ob(md, Ob::Bone(*ai, *b))), uu.get(ck), None));
            }
        }
    }
    // mesh -> material -> fbx index
    let mut mesh_mat_idx: HashMap<usize, Vec<(usize, i32)>> = HashMap::new();
    for &o in &objects {
        let Ob::Obj(oi) = o else { continue };
        let mut idx = 0;
        let mut done: Vec<usize> = Vec::new();
        for &m in md.objects[oi].materials.iter().flatten() {
            if done.contains(&m) {
                continue;
            }
            done.push(m);
            let mk = data_materials.iter().find(|x| x.0 == m).unwrap().1.clone();
            conns.push((b"OO", uu.get(&mk), uu.get(&key_ob(md, o)), None));
            if md.objects[oi].kind != Kind::Mesh {
                continue;
            }
            let me = md.objects[oi].mesh.unwrap();
            let e = mesh_mat_idx.entry(me).or_default();
            if !e.iter().any(|x| x.0 == m) {
                e.push((m, idx));
            } else {
                warnings.push(format!("Cannot register a valid material index for '{}' from '{}' mesh, '{}' object", scene.material_name(m), md.meshes[me].m.name, md.objects[oi].name));
            }
            idx += 1;
        }
    }
    for ((m, _), (tk, prop, _)) in &data_textures {
        let mk = data_materials.iter().find(|x| x.0 == *m).unwrap().1.clone();
        conns.push((b"OP", uu.get(tk), uu.get(&mk), Some(prop.clone())));
    }
    for (_, vk, texs) in &data_videos {
        for k in texs {
            let tk = data_textures.iter().find(|x| &x.0 == k).unwrap().1.0.clone();
            conns.push((b"OO", uu.get(vk), uu.get(&tk), None));
        }
    }
    for a in &animations {
        let sid = uu.get(&a.stack_key);
        let lid = uu.get(&a.layer_key);
        conns.push((b"OO", lid, sid, None));
        for (ek, nodes) in &a.items {
            let eid = uu.get(ek);
            for (prop, (nk, curves, _)) in nodes {
                let nid = uu.get(nk);
                conns.push((b"OO", nid, lid, None));
                conns.push((b"OP", nid, eid, Some(prop.as_bytes().to_vec())));
                for (item, c) in curves {
                    if !c.2.is_empty() {
                        conns.push((b"OP", uu.get(&c.0), nid, Some(item.as_bytes().to_vec())));
                    }
                }
            }
        }
    }

    // Root elements.
    let mut root = Elem::new(b"");
    let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs() as i64).unwrap_or(0);
    let (yy, mo, dd, hh, mi, ss) = civil(now);
    let creator = format!("{APP_NAME} - {APP_VER} - {ADDON_VER}");
    {
        let hx = root.push(b"FBXHeaderExtension", vec![]);
        hx.push(b"FBXHeaderVersion", vec![Prop::I32(FBX_HEADER_VERSION)]);
        hx.push(b"FBXVersion", vec![Prop::I32(FBX_VERSION as i32)]);
        hx.push(b"EncryptionType", vec![Prop::I32(0)]);
        let ct = hx.push(b"CreationTimeStamp", vec![]);
        for (k, v) in [("Version", 1000), ("Year", yy), ("Month", mo), ("Day", dd), ("Hour", hh), ("Minute", mi), ("Second", ss), ("Millisecond", 0)] {
            ct.push(k.as_bytes(), vec![Prop::I32(v as i32)]);
        }
        hx.push(b"Creator", vec![su(&creator)]);
        let si = hx.push(b"SceneInfo", vec![name_class(b"GlobalInfo", b"SceneInfo"), s(b"UserData")]);
        si.push(b"Type", vec![s(b"UserData")]);
        si.push(b"Version", vec![Prop::I32(FBX_SCENEINFO_VERSION)]);
        let meta = si.push(b"MetaData", vec![]);
        meta.push(b"Version", vec![Prop::I32(FBX_SCENEINFO_VERSION)]);
        for k in ["Title", "Subject", "Author", "Keywords", "Revision", "Comment"] {
            meta.push(k.as_bytes(), vec![s(b"")]);
        }
        let props = si.push(b"Properties70", vec![]);
        props_set(props, "p_string_url", b"DocumentUrl", PV::S("/foobar.fbx".into()));
        props_set(props, "p_string_url", b"SrcDocumentUrl", PV::S("/foobar.fbx".into()));
        props_set(props, "p_compound", b"Original", PV::None);
        props_set(props, "p_string", b"Original|ApplicationVendor", PV::S(APP_VENDOR.into()));
        props_set(props, "p_string", b"Original|ApplicationName", PV::S(APP_NAME.into()));
        props_set(props, "p_string", b"Original|ApplicationVersion", PV::S(APP_VER.into()));
        props_set(props, "p_datetime", b"Original|DateTime_GMT", PV::S("01/01/1970 00:00:00.000".into()));
        props_set(props, "p_string", b"Original|FileName", PV::S("/foobar.fbx".into()));
        props_set(props, "p_compound", b"LastSaved", PV::None);
        props_set(props, "p_string", b"LastSaved|ApplicationVendor", PV::S(APP_VENDOR.into()));
        props_set(props, "p_string", b"LastSaved|ApplicationName", PV::S(APP_NAME.into()));
        props_set(props, "p_string", b"LastSaved|ApplicationVersion", PV::S(APP_VER.into()));
        props_set(props, "p_datetime", b"LastSaved|DateTime_GMT", PV::S("01/01/1970 00:00:00.000".into()));
        props_set(props, "p_string", b"Original|ApplicationNativeFile", PV::S(String::new()));
    }
    root.push(b"FileId", vec![Prop::Bytes(b"FooBar".to_vec())]);
    root.push(b"CreationTime", vec![su(&format!("{yy:04}-{mo:02}-{dd:02} {hh:02}:{mi:02}:{ss:02}:000"))]);
    root.push(b"Creator", vec![su(&creator)]);
    {
        let gs = root.push(b"GlobalSettings", vec![]);
        gs.push(b"Version", vec![Prop::I32(1000)]);
        let props = gs.push(b"Properties70", vec![]);
        let [up, front, coord] = right_hand_axes(&opt.axis_up, &opt.axis_forward).ok_or("fbx export: bad axes")?;
        props_set(props, "p_integer", b"UpAxis", PV::I(up.0 as i64));
        props_set(props, "p_integer", b"UpAxisSign", PV::I(up.1 as i64));
        props_set(props, "p_integer", b"FrontAxis", PV::I(front.0 as i64));
        props_set(props, "p_integer", b"FrontAxisSign", PV::I(front.1 as i64));
        props_set(props, "p_integer", b"CoordAxis", PV::I(coord.0 as i64));
        props_set(props, "p_integer", b"CoordAxisSign", PV::I(coord.1 as i64));
        props_set(props, "p_integer", b"OriginalUpAxis", PV::I(-1));
        props_set(props, "p_integer", b"OriginalUpAxisSign", PV::I(1));
        props_set(props, "p_double", b"UnitScaleFactor", PV::F(unit_scale));
        props_set(props, "p_double", b"OriginalUnitScaleFactor", PV::F(unit_scale));
        props_set(props, "p_color_rgb", b"AmbientColor", v3([0.0; 3]));
        props_set(props, "p_string", b"DefaultCamera", PV::S("Producer Perspective".into()));
        let (mut fbx_fps, mut mode) = (fps, 14);
        for &(r, m) in FBX_FRAMERATES {
            if fps == r || (fps - r).abs() / fps.abs().max(r.abs()) <= 1e-6 {
                fbx_fps = r;
                mode = m;
                break;
            }
        }
        props_set(props, "p_enum", b"TimeMode", PV::I(mode as i64));
        props_set(props, "p_timestamp", b"TimeSpanStart", PV::I(0));
        props_set(props, "p_timestamp", b"TimeSpanStop", PV::I(FBX_KTIME));
        props_set(props, "p_double", b"CustomFrameRate", PV::F(fbx_fps));
    }
    {
        let docs = root.push(b"Documents", vec![]);
        docs.push(b"Count", vec![Prop::I32(1)]);
        let doc = docs.push(b"Document", vec![Prop::I64(uu.get("__FBX_Document__Scene")), su("Scene"), su("Scene")]);
        let props = doc.push(b"Properties70", vec![]);
        props_set(props, "p_object", b"SourceObject", PV::None);
        props_set(props, "p_string", b"ActiveAnimStackName", PV::S(String::new()));
        doc.push(b"RootNode", vec![Prop::I64(0)]);
    }
    root.push(b"References", vec![]);
    {
        let defs = root.push(b"Definitions", vec![]);
        defs.push(b"Version", vec![Prop::I32(FBX_TEMPLATES_VERSION)]);
        defs.push(b"Count", vec![Prop::I32(templates_users as i32)]);
        templates_generate(defs, &mut templates);
    }

    // Objects.
    let mut ob_el = Elem::new(b"Objects");
    // Empties (and armatures).
    for (o, k) in &data_empties {
        let name = name_ob(md, *o).into_bytes();
        let null = ob_el.push(b"NodeAttribute", vec![Prop::I64(uu.get(k)), name_class(&name, b"NodeAttribute"), s(b"Null")]);
        let mut t = tmpl_init(&templates, "Null");
        let mut props = el(b"Properties70", vec![]);
        t.finalize(&mut props);
        if opt.use_custom_props {
            if let Ob::Obj(oi) = o {
                if md.objects[*oi].kind == Kind::Armature {
                    // Armature data custom properties are not kept in glTF.
                }
            }
        }
        null.push(b"TypeFlags", vec![s(b"Null")]);
        null.elems.insert(1, props);
        let _ = &mut t;
    }
    // Meshes.
    let mut done_meshes: HashSet<usize> = HashSet::new();
    for &(oi, mi) in &data_meshes {
        if !done_meshes.insert(mi) {
            continue;
        }
        let shapes = data_shapes.iter().find(|x| x.0 == mi);
        write_mesh(&mut ob_el, &mut uu, &templates, md, &st, oi, mi, shapes, mesh_mat_idx.get(&mi), opt, geom_mat_co.as_ref(), geom_mat_no.as_ref());
    }
    // Models.
    for &o in &objects {
        let obj_type: &[u8] = match o {
            Ob::Bone(..) => b"LimbNode",
            Ob::Obj(oi) => match md.objects[oi].kind {
                Kind::Armature => match opt.armature_nodetype.as_str() {
                    "ROOT" => b"Root",
                    "LIMBNODE" => b"LimbNode",
                    _ => b"Null",
                },
                Kind::Mesh => b"Mesh",
                Kind::Empty => b"Null",
            },
        };
        let k = key_ob(md, o);
        let (loc, rot, sc) = st.fbx_object_tx(o, false, None);
        let rot = rad2deg(rot);
        let mut t = tmpl_init(&templates, "Model");
        let mut props = el(b"Properties70", vec![]);
        t.set(&mut props, "p_lcl_translation", b"Lcl Translation", v3(d3(loc)), true, animated.contains(&(k.clone(), "Lcl Translation".to_string())));
        t.set(&mut props, "p_lcl_rotation", b"Lcl Rotation", v3(rot), true, animated.contains(&(k.clone(), "Lcl Rotation".to_string())));
        t.set(&mut props, "p_lcl_scaling", b"Lcl Scaling", v3(d3(sc)), true, animated.contains(&(k.clone(), "Lcl Scaling".to_string())));
        let hide = match o {
            Ob::Obj(oi) => md.objects[oi].hide,
            Ob::Bone(..) => false,
        };
        t.set(&mut props, "p_visibility", b"Visibility", PV::F(if hide { 0.0 } else { 1.0 }), false, false);
        t.set(&mut props, "p_integer", b"DefaultAttributeIndex", PV::I(0), false, false);
        t.set(&mut props, "p_enum", b"InheritType", PV::I(1), false, false);
        if opt.use_custom_props {
            let custom = match o {
                Ob::Obj(oi) => md.objects[oi].custom.clone(),
                Ob::Bone(a, b) => md.arms[md.objects[a].arm.unwrap()].custom.get(b).cloned().unwrap_or_default(),
            };
            custom_props(&mut props, &custom);
        }
        t.finalize(&mut props);
        let model = ob_el.push(b"Model", vec![Prop::I64(uu.get(&k)), name_class(name_ob(md, o).as_bytes(), b"Model"), s(obj_type)]);
        model.push(b"Version", vec![Prop::I32(FBX_MODELS_VERSION)]);
        model.elems.push(props);
        model.push(b"MultiLayer", vec![Prop::I32(0)]);
        model.push(b"MultiTake", vec![Prop::I32(0)]);
        model.push(b"Shading", vec![Prop::Char(1)]);
        model.push(b"Culling", vec![s(b"CullingOff")]);
    }
    // Armatures: bone attributes, bind poses, skins, clusters.
    for &o in &objects {
        let Ob::Obj(ai) = o else { continue };
        if md.objects[ai].kind != Kind::Armature {
            continue;
        }
        let mat_world_arm = st.fbx_object_matrix(o, false, false, true);
        let bones: Vec<Ob> = data_bones.iter().filter(|x| matches!(x.0, Ob::Bone(a, _) if a == ai)).map(|x| x.0).filter(|b| objects.contains(b)).collect();
        for &bo in &bones {
            let dk = data_bones.iter().find(|x| x.0 == bo).unwrap().1.clone();
            let fb = ob_el.push(b"NodeAttribute", vec![Prop::I64(uu.get(&dk)), name_class(name_ob(md, bo).as_bytes(), b"NodeAttribute"), s(b"LimbNode")]);
            let mut t = tmpl_init(&templates, "Bone");
            let mut props = el(b"Properties70", vec![]);
            t.set(&mut props, "p_double", b"Size", PV::F(0.1f32 as f64 * 33.0), false, false);
            t.finalize(&mut props);
            fb.push(b"TypeFlags", vec![s(b"Skeleton")]);
            fb.elems.insert(1, props);
        }
        let Some((_, defs)) = data_skin.iter().find(|x| x.0 == ai) else { continue };
        for (mo, skin_key, clusters) in defs {
            let me = &md.meshes[md.objects[*mo].mesh.unwrap()];
            let (mat_world_obj, mat_world_bones) = bindpose(&mut ob_el, &mut uu, md, &st, *mo, me, Some((ai, mat_world_arm)), &bones);
            let sk = ob_el.push(b"Deformer", vec![Prop::I64(uu.get(skin_key)), name_class(md.objects[ai].name.as_bytes(), b"Deformer"), s(b"Skin")]);
            sk.push(b"Version", vec![Prop::I32(FBX_DEFORMER_SKIN_VERSION)]);
            sk.push(b"Link_DeformAcuracy", vec![Prop::F64(50.0)]);
            let ad = &md.arms[md.objects[ai].arm.unwrap()];
            // Vertex groups of the bones: vertex -> weight (weight != 0).
            let vg_of: Vec<Option<usize>> = clusters.iter().map(|(b, _)| me.m.vertex_groups.iter().position(|g| g == &ad.arm.bones[*b].name)).collect();
            let mut vgroups: HashMap<usize, Vec<(i32, f64)>> = HashMap::new();
            for (v, dv) in me.m.dverts.iter().enumerate() {
                for &(g, w) in dv {
                    if w != 0.0 && vg_of.contains(&Some(g as usize)) {
                        let e = vgroups.entry(g as usize).or_default();
                        match e.iter_mut().find(|x| x.0 == v as i32) {
                            Some(x) => x.1 = w as f64,
                            None => e.push((v as i32, w as f64)),
                        }
                    }
                }
            }
            for ((b, ck), vg) in clusters.iter().zip(&vg_of) {
                let bo = Ob::Bone(ai, *b);
                let cl = ob_el.push(b"Deformer", vec![Prop::I64(uu.get(ck)), name_class(ad.arm.bones[*b].name.as_bytes(), b"SubDeformer"), s(b"Cluster")]);
                cl.push(b"Version", vec![Prop::I32(FBX_DEFORMER_CLUSTER_VERSION)]);
                cl.push(b"UserData", vec![s(b""), s(b"")]);
                if let Some(list) = vg.and_then(|g| vgroups.get(&g)).filter(|l| !l.is_empty()) {
                    cl.push(b"Indexes", vec![Prop::ArrI32(list.iter().map(|x| x.0).collect())]);
                    cl.push(b"Weights", vec![Prop::ArrF64(list.iter().map(|x| x.1).collect())]);
                }
                let wb = mat_world_bones.iter().find(|x| x.0 == bo).map(|x| x.1).unwrap_or(M4_IDENT);
                cl.push(b"Transform", vec![mat_array(&mul(&inverted_safe(&wb), &mat_world_obj))]);
                cl.push(b"TransformLink", vec![mat_array(&wb)]);
                cl.push(b"TransformAssociateModel", vec![mat_array(&mat_world_arm)]);
            }
        }
    }
    // Leaf bones.
    for (name, _, node_uuid, attr_uuid, m, hide, size) in &leaf_bones {
        let fb = ob_el.push(b"NodeAttribute", vec![Prop::I64(*attr_uuid), name_class(name.as_bytes(), b"NodeAttribute"), s(b"LimbNode")]);
        let mut t = tmpl_init(&templates, "Bone");
        let mut props = el(b"Properties70", vec![]);
        t.set(&mut props, "p_double", b"Size", PV::F(*size), false, false);
        t.finalize(&mut props);
        fb.push(b"TypeFlags", vec![s(b"Skeleton")]);
        fb.elems.insert(1, props);
        let (loc, q, sc) = decompose(m);
        let rot = rad2deg(quat_to_euler_xyz(q, None));
        let mut t = tmpl_init(&templates, "Model");
        let mut props = el(b"Properties70", vec![]);
        t.set(&mut props, "p_lcl_translation", b"Lcl Translation", v3(d3(loc)), false, false);
        t.set(&mut props, "p_lcl_rotation", b"Lcl Rotation", v3(rot), false, false);
        t.set(&mut props, "p_lcl_scaling", b"Lcl Scaling", v3(d3(sc)), false, false);
        t.set(&mut props, "p_visibility", b"Visibility", PV::F(if *hide { 0.0 } else { 1.0 }), false, false);
        t.set(&mut props, "p_integer", b"DefaultAttributeIndex", PV::I(0), false, false);
        t.set(&mut props, "p_enum", b"InheritType", PV::I(1), false, false);
        t.finalize(&mut props);
        let model = ob_el.push(b"Model", vec![Prop::I64(*node_uuid), name_class(name.as_bytes(), b"Model"), s(b"LimbNode")]);
        model.push(b"Version", vec![Prop::I32(FBX_MODELS_VERSION)]);
        model.elems.push(props);
        model.push(b"MultiLayer", vec![Prop::I32(0)]);
        model.push(b"MultiTake", vec![Prop::I32(0)]);
        model.push(b"Shading", vec![Prop::Char(1)]);
        model.push(b"Culling", vec![s(b"CullingOff")]);
    }
    // Materials.
    for (m, mk) in &data_materials {
        let w = material_wrap(scene, *m);
        let mut t = tmpl_init(&templates, "Material");
        let mut props = el(b"Properties70", vec![]);
        let bc = d3(w.base_color);
        t.set(&mut props, "p_string", b"ShadingModel", PV::S("Phong".into()), false, false);
        t.set(&mut props, "p_color", b"DiffuseColor", v3(bc), false, false);
        t.set(&mut props, "p_number", b"DiffuseFactor", PV::F(1.0), false, false);
        t.set(&mut props, "p_color", b"EmissiveColor", v3(d3(w.emission_color)), false, false);
        t.set(&mut props, "p_number", b"EmissiveFactor", PV::F(w.emission_strength as f64), false, false);
        t.set(&mut props, "p_color", b"AmbientColor", v3([0.0; 3]), false, false);
        t.set(&mut props, "p_number", b"AmbientFactor", PV::F(0.0), false, false);
        let alpha = w.alpha as f64;
        if alpha < 1.0e-5 || alpha > 1.0 - 1.0e-5 {
            t.set(&mut props, "p_color", b"TransparentColor", v3([1.0 - alpha; 3]), false, false);
        } else {
            t.set(&mut props, "p_color", b"TransparentColor", v3(bc), false, false);
        }
        t.set(&mut props, "p_number", b"TransparencyFactor", PV::F(1.0 - alpha), false, false);
        t.set(&mut props, "p_number", b"Opacity", PV::F(alpha), false, false);
        t.set(&mut props, "p_vector_3d", b"NormalMap", v3([0.0; 3]), false, false);
        t.set(&mut props, "p_double", b"BumpFactor", PV::F(w.normalmap_strength as f64), false, false);
        t.set(&mut props, "p_color", b"SpecularColor", v3(bc), false, false);
        t.set(&mut props, "p_number", b"SpecularFactor", PV::F(w.specular as f64 / 2.0), false, false);
        let mut shin = (1.0 - w.roughness as f64) * 10.0;
        shin *= shin;
        t.set(&mut props, "p_number", b"Shininess", PV::F(shin), false, false);
        t.set(&mut props, "p_number", b"ShininessExponent", PV::F(shin), false, false);
        t.set(&mut props, "p_color", b"ReflectionColor", v3(bc), false, false);
        t.set(&mut props, "p_number", b"ReflectionFactor", PV::F(w.metallic as f64), false, false);
        t.finalize(&mut props);
        let fm = ob_el.push(b"Material", vec![Prop::I64(uu.get(mk)), name_class(scene.material_name(*m).as_bytes(), b"Material"), s(b"")]);
        fm.push(b"Version", vec![Prop::I32(FBX_MATERIAL_VERSION)]);
        fm.push(b"ShadingModel", vec![s(b"Phong")]);
        fm.push(b"MultiLayer", vec![Prop::I32(0)]);
        fm.elems.push(props);
    }
    // Textures and videos.
    let base_dst = path.parent().map(Path::to_path_buf).unwrap_or_default();
    let fbm = base_dst.join(format!("{}.fbm", path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default()));
    let mut vid_paths: HashMap<usize, (String, String)> = HashMap::new();
    for (img, _, _) in &data_videos {
        vid_paths.insert(*img, image_paths(scene, *img, &base_dst, &fbm, opt, warnings)?);
    }
    for ((_, sock), (tk, _, img)) in &data_textures {
        let (fabs, frel) = vid_paths[img].clone();
        let mut t = tmpl_init(&templates, "TextureFile");
        let mut props = el(b"Properties70", vec![]);
        let has_alpha = image_has_alpha(scene, *img);
        t.set(&mut props, "p_enum", b"AlphaSource", PV::I(if has_alpha { 2 } else { 0 }), false, false);
        t.set(&mut props, "p_bool", b"PremultiplyAlpha", PV::I(if has_alpha { 1 } else { 0 }), false, false);
        t.set(&mut props, "p_enum", b"CurrentMappingType", PV::I(0), false, false);
        t.set(&mut props, "p_enum", b"WrapModeU", PV::I(0), false, false);
        t.set(&mut props, "p_enum", b"WrapModeV", PV::I(0), false, false);
        t.set(&mut props, "p_vector_3d", b"Translation", v3([0.0; 3]), false, false);
        t.set(&mut props, "p_vector_3d", b"Rotation", v3([0.0; 3]), false, false);
        t.set(&mut props, "p_vector_3d", b"Scaling", v3([1.0; 3]), false, false);
        t.set(&mut props, "p_bool", b"UseMaterial", PV::I(1), false, false);
        t.set(&mut props, "p_bool", b"UseMipMap", PV::I(0), false, false);
        t.finalize(&mut props);
        let ft = ob_el.push(b"Texture", vec![Prop::I64(uu.get(tk)), name_class(sock.as_bytes(), b"Texture"), s(b"")]);
        ft.push(b"Type", vec![s(b"TextureVideoClip")]);
        ft.push(b"Version", vec![Prop::I32(FBX_TEXTURE_VERSION)]);
        ft.push(b"TextureName", vec![name_class(sock.as_bytes(), b"Texture")]);
        ft.push(b"Media", vec![name_class(image_name(scene, *img).as_bytes(), b"Video")]);
        ft.push(b"FileName", vec![su(&fabs)]);
        ft.push(b"RelativeFilename", vec![su(&frel)]);
        ft.elems.push(props);
    }
    let mut embedded: HashSet<String> = HashSet::new();
    for (img, vk, _) in &data_videos {
        let (fabs, frel) = vid_paths[img].clone();
        let mut t = tmpl_init(&templates, "Video");
        let mut props = el(b"Properties70", vec![]);
        t.set(&mut props, "p_string_url", b"Path", PV::S(fabs.clone()), false, false);
        t.finalize(&mut props);
        let fv = ob_el.push(b"Video", vec![Prop::I64(uu.get(vk)), name_class(image_name(scene, *img).as_bytes(), b"Video"), s(b"Clip")]);
        fv.push(b"Type", vec![s(b"Clip")]);
        fv.elems.push(props);
        fv.push(b"UseMipMap", vec![Prop::I32(0)]);
        fv.push(b"Filename", vec![su(&fabs)]);
        fv.push(b"RelativeFilename", vec![su(&frel)]);
        if opt.embed_textures && opt.path_mode == "COPY" && embedded.insert(fabs.clone()) {
            let bytes = scene.data.images.get(*img).map(|i| i.bytes.clone()).unwrap_or_default();
            fv.push(b"Content", vec![Prop::Bytes(bytes)]);
        }
    }
    // Animations.
    for a in &animations {
        let mut t = tmpl_init(&templates, "AnimationStack");
        let mut props = el(b"Properties70", vec![]);
        let start = (a.f_start / fps * FBX_KTIME as f64) as i64;
        let end = (a.f_end / fps * FBX_KTIME as f64) as i64;
        t.set(&mut props, "p_timestamp", b"LocalStart", PV::I(start), false, false);
        t.set(&mut props, "p_timestamp", b"LocalStop", PV::I(end), false, false);
        t.set(&mut props, "p_timestamp", b"ReferenceStart", PV::I(start), false, false);
        t.set(&mut props, "p_timestamp", b"ReferenceStop", PV::I(end), false, false);
        t.finalize(&mut props);
        let st_el = ob_el.push(b"AnimationStack", vec![Prop::I64(uu.get(&a.stack_key)), name_class(&a.name, b"AnimStack"), s(b"")]);
        st_el.elems.push(props);
        ob_el.push(b"AnimationLayer", vec![Prop::I64(uu.get(&a.layer_key)), name_class(&a.name, b"AnimLayer"), s(b"")]);
        for (_, nodes) in &a.items {
            for (_, (nk, curves, nname)) in nodes {
                let mut t = tmpl_init(&templates, "AnimationCurveNode");
                let mut props = el(b"Properties70", vec![]);
                let mut curve_els = Vec::new();
                for (item, (ck, defv, times, vals, _)) in curves {
                    t.set(&mut props, "p_number", item.as_bytes(), PV::F(*defv), true, false);
                    if !times.is_empty() {
                        let mut ac = el(b"AnimationCurve", vec![Prop::I64(uu.get(ck)), name_class(b"", b"AnimCurve"), s(b"")]);
                        ac.push(b"Default", vec![Prop::F64(*defv)]);
                        ac.push(b"KeyVer", vec![Prop::I32(FBX_ANIM_KEY_VERSION)]);
                        ac.push(b"KeyTime", vec![Prop::ArrI64(times.clone())]);
                        ac.push(b"KeyValueFloat", vec![Prop::ArrF32(vals.iter().map(|&v| v as f32).collect())]);
                        ac.push(b"KeyAttrFlags", vec![Prop::ArrI32(vec![(1 << 2) | (1 << 8) | (1 << 13) | (1 << 14)])]);
                        ac.push(b"KeyAttrDataFloat", vec![Prop::ArrF32(vec![0.0, 0.0, 9.419963346924634e-30, 0.0])]);
                        ac.push(b"KeyAttrRefCount", vec![Prop::ArrI32(vec![times.len() as i32])]);
                        curve_els.push(ac);
                    }
                }
                t.finalize(&mut props);
                let mut acn = el(b"AnimationCurveNode", vec![Prop::I64(uu.get(nk)), name_class(nname.as_bytes(), b"AnimCurveNode"), s(b"")]);
                acn.elems.push(props);
                ob_el.elems.push(acn);
                ob_el.elems.extend(curve_els);
            }
        }
    }
    root.elems.push(ob_el);
    // Connections.
    {
        let c = root.push(b"Connections", vec![]);
        for (t, a, b, p) in &conns {
            let mut props = vec![s(t), Prop::I64(*a), Prop::I64(*b)];
            if let Some(p) = p {
                props.push(Prop::Str(p.clone()));
            }
            c.push(b"C", props);
        }
    }
    // Takes.
    {
        let takes = root.push(b"Takes", vec![]);
        takes.push(b"Current", vec![s(b"")]);
        for a in &animations {
            let start = (a.f_start / fps * FBX_KTIME as f64) as i64;
            let end = (a.f_end / fps * FBX_KTIME as f64) as i64;
            let take = takes.push(b"Take", vec![Prop::Str(a.name.clone())]);
            let mut fname = a.name.clone();
            fname.extend_from_slice(b".tak");
            take.push(b"FileName", vec![Prop::Str(fname)]);
            take.push(b"LocalTime", vec![Prop::I64(start), Prop::I64(end)]);
            take.push(b"ReferenceTime", vec![Prop::I64(start), Prop::I64(end)]);
        }
    }
    Ok(root)
}

/// `vcos_transformed` / `nors_transformed`: float vectors to doubles, with an optional matrix.
fn vcos(v: &[[f32; 3]], m: Option<&M4>) -> Vec<f64> {
    let mut out = Vec::with_capacity(v.len() * 3);
    match m {
        None => {
            for p in v {
                out.extend([p[0] as f64, p[1] as f64, p[2] as f64]);
            }
        }
        Some(m) => {
            for p in v {
                for r in 0..3 {
                    let mut acc = 0.0f64;
                    for c in 0..3 {
                        acc += m[c][r] as f64 * p[c] as f64;
                    }
                    out.push(acc + m[3][r] as f64);
                }
            }
        }
    }
    out
}

fn custom_props(props: &mut Elem, custom: &Map<String, Value>) {
    for (k, v) in custom {
        match v {
            Value::String(t) => props_set_custom(props, "p_string", k.as_bytes(), PV::S(t.clone())),
            Value::Bool(b) => props_set_custom(props, "p_integer", k.as_bytes(), PV::I(*b as i64)),
            Value::Number(n) if n.is_i64() => props_set_custom(props, "p_integer", k.as_bytes(), PV::I(n.as_i64().unwrap())),
            Value::Number(n) => props_set_custom(props, "p_double", k.as_bytes(), PV::F(n.as_f64().unwrap_or(0.0))),
            Value::Array(a) if a.len() == 3 => props_set_custom(props, "p_vector", k.as_bytes(), PV::V(a.iter().map(|x| x.as_f64().unwrap_or(0.0)).collect())),
            other => props_set_custom(props, "p_string", k.as_bytes(), PV::S(other.to_string())),
        }
    }
}

/// `fbx_data_bindpose_element`: (mesh world matrix, bone world rest matrices).
#[allow(clippy::too_many_arguments)]
fn bindpose(root: &mut Elem, uu: &mut Uuids, md: &Model, st: &State, me_obj: usize, me: &MeshData, arm: Option<(usize, M4)>, bones: &[Ob]) -> (M4, Vec<(Ob, M4)>) {
    let arm_obj = arm.map(|a| a.0).unwrap_or(me_obj);
    let key = format!("BObject#{}|{}|BindPose", md.objects[arm_obj].name, me.key);
    let n = 1 + if arm_obj != me_obj { 1 } else { 0 } + bones.len();
    let mat_world_obj = st.fbx_object_matrix(Ob::Obj(me_obj), false, false, true);
    let pose = root.push(b"Pose", vec![Prop::I64(uu.get(&key)), name_class(me.m.name.as_bytes(), b"Pose"), s(b"BindPose")]);
    pose.push(b"Type", vec![s(b"BindPose")]);
    pose.push(b"Version", vec![Prop::I32(FBX_POSE_BIND_VERSION)]);
    pose.push(b"NbPoseNodes", vec![Prop::I32(n as i32)]);
    let pn = pose.push(b"PoseNode", vec![]);
    pn.push(b"Node", vec![Prop::I64(uu.get(&key_ob(md, Ob::Obj(me_obj))))]);
    pn.push(b"Matrix", vec![mat_array(&mat_world_obj)]);
    if let Some((a, mwa)) = arm {
        if a != me_obj {
            let pn = pose.push(b"PoseNode", vec![]);
            pn.push(b"Node", vec![Prop::I64(uu.get(&key_ob(md, Ob::Obj(a))))]);
            pn.push(b"Matrix", vec![mat_array(&mwa)]);
        }
    }
    let mut out = Vec::new();
    for &bo in bones {
        let m = st.fbx_object_matrix(bo, true, false, true);
        out.push((bo, m));
        let pn = pose.push(b"PoseNode", vec![]);
        pn.push(b"Node", vec![Prop::I64(uu.get(&key_ob(md, bo)))]);
        pn.push(b"Matrix", vec![mat_array(&m)]);
    }
    (mat_world_obj, out)
}

/// `fbx_data_mesh_elements` (and `fbx_data_mesh_shapes_elements`).
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn write_mesh(
    root: &mut Elem,
    uu: &mut Uuids,
    templates: &[(&'static str, Template)],
    md: &Model,
    st: &State,
    me_obj: usize,
    mi: usize,
    shapes: Option<&(usize, String, Vec<(String, String, String, Vec<f64>, Vec<f64>, Vec<i32>)>)>,
    mat_idx: Option<&Vec<(usize, i32)>>,
    opt: &ExportOptions,
    geom_mat_co: Option<&M4>,
    geom_mat_no: Option<&M4>,
) {
    let me = &md.meshes[mi];
    let mut mesh = me.m.clone();
    if opt.use_triangles {
        mesh.triangulate_bmesh(None, hcsmith_core::topomesh::QuadMethod::Beauty, hcsmith_core::topomesh::NgonMethod::Beauty);
    }
    let m = &mesh;
    let do_bake = st.use_bake_space_transform(Ob::Obj(me_obj));
    let co_m = if do_bake { geom_mat_co } else { None };
    let no_m = if do_bake { geom_mat_no } else { None };
    let mut t = tmpl_init(templates, "Geometry");
    let mut props = el(b"Properties70", vec![]);
    let mut geom = el(b"Geometry", vec![Prop::I64(uu.get(&me.key)), name_class(m.name.as_bytes(), b"Geometry"), s(b"Mesh")]);
    geom.push(b"GeometryVersion", vec![Prop::I32(FBX_GEOMETRY_VERSION)]);
    geom.push(b"Vertices", vec![Prop::ArrF64(vcos(&m.positions, co_m))]);
    let nf = m.faces_len();
    let nl = m.corner_verts.len();
    // Edges: the first loop of each edge, in loop order.
    let mut seen = vec![false; m.edges.len()];
    let mut eli: Vec<i32> = Vec::new();
    let mut edge_idx: Vec<usize> = Vec::new();
    for l in 0..nl {
        let e = m.corner_edges[l] as usize;
        if e < seen.len() && !seen[e] {
            seen[e] = true;
            eli.push(l as i32);
            edge_idx.push(e);
        }
    }
    let mut pvi: Vec<i32> = m.corner_verts.iter().map(|&v| v as i32).collect();
    for f in 0..nf {
        let last = m.face_offsets[f + 1] as usize - 1;
        pvi[last] ^= -1;
    }
    geom.push(b"PolygonVertexIndex", vec![Prop::ArrI32(pvi)]);
    geom.push(b"Edges", vec![Prop::ArrI32(eli)]);
    let smooth = opt.mesh_smooth_type.as_str();
    if matches!(smooth, "FACE" | "EDGE" | "SMOOTH_GROUP") {
        let (map, ps): (&[u8], Vec<i32>) = if smooth == "EDGE" {
            let counts = {
                let mut c = vec![0u32; m.edges.len()];
                for &e in &m.corner_edges {
                    c[e as usize] += 1;
                }
                c
            };
            let mut sharp: Vec<bool> = (0..m.edges.len()).map(|e| m.sharp_edge.get(e).copied().unwrap_or(false) || counts[e] > 2).collect();
            for f in 0..nf {
                if m.sharp_face.get(f).copied().unwrap_or(false) {
                    for l in m.face(f) {
                        sharp[m.corner_edges[l] as usize] = true;
                    }
                }
            }
            (b"ByEdge", edge_idx.iter().map(|&e| (!sharp[e]) as i32).collect())
        } else {
            (b"ByPolygon", (0..nf).map(|f| (!m.sharp_face.get(f).copied().unwrap_or(false)) as i32).collect())
        };
        let ls = geom.push(b"LayerElementSmoothing", vec![Prop::I32(0)]);
        ls.push(b"Version", vec![Prop::I32(FBX_GEOMETRY_SMOOTHING_VERSION)]);
        ls.push(b"Name", vec![s(b"")]);
        ls.push(b"MappingInformationType", vec![s(map)]);
        ls.push(b"ReferenceInformationType", vec![s(b"Direct")]);
        ls.push(b"Smoothing", vec![Prop::ArrI32(ps)]);
    }
    // Normals.
    {
        let (src, mapping): (Vec<[f32; 3]>, &[u8]) = match m.normals_domain() {
            NormalDomain::Point => (m.vertex_normals_blender(), b"ByVertice"),
            _ => (m.corner_normals(), b"ByPolygonVertex"),
        };
        let nors = vcos(&src, no_m);
        let ln = geom.push(b"LayerElementNormal", vec![Prop::I32(0)]);
        ln.push(b"Version", vec![Prop::I32(FBX_GEOMETRY_NORMAL_VERSION)]);
        ln.push(b"Name", vec![s(b"")]);
        ln.push(b"MappingInformationType", vec![s(mapping)]);
        ln.push(b"ReferenceInformationType", vec![s(b"IndexToDirect")]);
        if mapping == b"ByVertice" || shapes.is_some() {
            let n = nors.len() / 3;
            ln.push(b"Normals", vec![Prop::ArrF64(nors)]);
            ln.push(b"NormalsIndex", vec![Prop::ArrI32((0..n as i32).collect())]);
        } else {
            let rows: Vec<Vec<f64>> = nors.chunks(3).map(|c| c.iter().map(|&x| if x == 0.0 { 0.0 } else { x }).collect()).collect();
            let (u, inv) = unique_rows_f64(&rows);
            ln.push(b"Normals", vec![Prop::ArrF64(u.concat())]);
            ln.push(b"NormalsIndex", vec![Prop::ArrI32(inv)]);
        }
    }
    // Colors.
    let vcolnumber = if opt.colors_type == "NONE" { 0 } else { m.color_layers.len() };
    for (ci, cl) in m.color_layers.iter().enumerate().take(vcolnumber) {
        let srgb = opt.colors_type == "SRGB";
        let conv = |c: [f32; 4]| -> Vec<f32> {
            if srgb {
                let b = |x: f32| unit_float_to_uchar_clamp(linearrgb_to_srgb(x)) as f32 / 255.0;
                vec![b(c[0]), b(c[1]), b(c[2]), unit_float_to_uchar_clamp(c[3]) as f32 / 255.0]
            } else {
                c.to_vec()
            }
        };
        let rows: Vec<Vec<f32>> = cl.data.iter().map(|&c| conv(c).iter().map(|&x| if x == 0.0 { 0.0 } else { x }).collect()).collect();
        let (u, inv) = unique_rows_f32(&rows);
        let idx: Vec<i32> = if cl.domain == Domain::Point { m.corner_verts.iter().map(|&v| inv[v as usize]).collect() } else { inv };
        let lc = geom.push(b"LayerElementColor", vec![Prop::I32(ci as i32)]);
        lc.push(b"Version", vec![Prop::I32(FBX_GEOMETRY_VCOLOR_VERSION)]);
        lc.push(b"Name", vec![su(&cl.name)]);
        lc.push(b"MappingInformationType", vec![s(b"ByPolygonVertex")]);
        lc.push(b"ReferenceInformationType", vec![s(b"IndexToDirect")]);
        lc.push(b"Colors", vec![Prop::ArrF64(u.concat().iter().map(|&x| x as f64).collect())]);
        lc.push(b"ColorIndex", vec![Prop::ArrI32(idx)]);
    }
    // UVs.
    let uvnumber = m.uv_layers.len();
    if uvnumber > 0 {
        let mut perm_v: Vec<usize> = (0..nl).collect();
        perm_v.sort_by_key(|&l| m.corner_verts[l]);
        for (ui, ul) in m.uv_layers.iter().enumerate() {
            let key = |l: usize| -> u64 {
                let uv = ul.data[l];
                let a = if uv[0] == 0.0 { 0 } else { uv[0].to_bits() };
                let b = if uv[1] == 0.0 { 0 } else { uv[1].to_bits() };
                (b as u64) << 32 | a as u64
            };
            let mut perm = perm_v.clone();
            perm.sort_by_key(|&l| key(l));
            let mut uvs: Vec<f64> = Vec::new();
            let mut idx = vec![0i32; nl];
            let mut count = -1i32;
            for (k, &l) in perm.iter().enumerate() {
                let uniq = k == 0 || key(l) != key(perm[k - 1]) || m.corner_verts[l] != m.corner_verts[perm[k - 1]];
                if uniq {
                    count += 1;
                    let uv = ul.data[l];
                    uvs.push(if uv[0] == 0.0 { 0.0 } else { uv[0] as f64 });
                    uvs.push(if uv[1] == 0.0 { 0.0 } else { uv[1] as f64 });
                }
                idx[l] = count;
            }
            let lu = geom.push(b"LayerElementUV", vec![Prop::I32(ui as i32)]);
            lu.push(b"Version", vec![Prop::I32(FBX_GEOMETRY_UV_VERSION)]);
            lu.push(b"Name", vec![su(&ul.name)]);
            lu.push(b"MappingInformationType", vec![s(b"ByPolygonVertex")]);
            lu.push(b"ReferenceInformationType", vec![s(b"IndexToDirect")]);
            lu.push(b"UV", vec![Prop::ArrF64(uvs)]);
            lu.push(b"UVIndex", vec![Prop::ArrI32(idx)]);
        }
    }
    // Materials.
    if let Some(mi_map) = mat_idx {
        let slots = &md.objects[me_obj].materials;
        if !mi_map.is_empty() && !slots.is_empty() {
            let lm = geom.push(b"LayerElementMaterial", vec![Prop::I32(0)]);
            lm.push(b"Version", vec![Prop::I32(FBX_GEOMETRY_MATERIAL_VERSION)]);
            lm.push(b"Name", vec![s(b"")]);
            let multiple = mi_map.len() > 1;
            let has_attr = m.material_index.iter().any(|&x| x != 0);
            let fbx_of = |mat: Option<usize>| -> Option<i32> { mat.and_then(|x| mi_map.iter().find(|y| y.0 == x).map(|y| y.1)) };
            if multiple && has_attr {
                let (def_i, def_ma) = slots.iter().enumerate().find_map(|(i, &s)| fbx_of(s).map(|f| (i, f))).unwrap();
                let lim = slots.len() as u32;
                let blmat: Vec<i32> = slots.iter().map(|&s| fbx_of(s).unwrap_or(def_ma)).collect();
                let pm: Vec<i32> = (0..nf).map(|f| m.material_index.get(f).copied().unwrap_or(0)).map(|x| if (x as u32) >= lim { def_i as i32 } else { x }).map(|x| blmat[x as usize]).collect();
                lm.push(b"MappingInformationType", vec![s(b"ByPolygon")]);
                lm.push(b"ReferenceInformationType", vec![s(b"IndexToDirect")]);
                lm.push(b"Materials", vec![Prop::ArrI32(pm)]);
            } else {
                lm.push(b"MappingInformationType", vec![s(b"AllSame")]);
                lm.push(b"ReferenceInformationType", vec![s(b"IndexToDirect")]);
                let all = if multiple { slots.iter().find_map(|&s| fbx_of(s)).unwrap_or(0) } else { 0 };
                lm.push(b"Materials", vec![Prop::ArrI32(vec![all])]);
            }
        }
    }
    // Layers.
    {
        let layer = geom.push(b"Layer", vec![Prop::I32(0)]);
        layer.push(b"Version", vec![Prop::I32(FBX_GEOMETRY_LAYER_VERSION)]);
        let mut le = |t: &[u8], i: i32| {
            let e = layer.push(b"LayerElement", vec![]);
            e.push(b"Type", vec![s(t)]);
            e.push(b"TypedIndex", vec![Prop::I32(i)]);
        };
        le(b"LayerElementNormal", 0);
        if matches!(smooth, "FACE" | "EDGE" | "SMOOTH_GROUP") {
            le(b"LayerElementSmoothing", 0);
        }
        if vcolnumber > 0 {
            le(b"LayerElementColor", 0);
        }
        if uvnumber > 0 {
            le(b"LayerElementUV", 0);
        }
        if mat_idx.is_some() {
            le(b"LayerElementMaterial", 0);
        }
    }
    let extra = vcolnumber.max(uvnumber).saturating_sub(1);
    for k in 1..=extra {
        let vcolidx = if k < vcolnumber { k } else { 0 };
        let uvidx = if k < uvnumber { k } else { 0 };
        let layer = geom.push(b"Layer", vec![Prop::I32(vcolidx.max(uvidx) as i32)]);
        layer.push(b"Version", vec![Prop::I32(FBX_GEOMETRY_LAYER_VERSION)]);
        if vcolidx > 0 {
            let e = layer.push(b"LayerElement", vec![]);
            e.push(b"Type", vec![s(b"LayerElementColor")]);
            e.push(b"TypedIndex", vec![Prop::I32(vcolidx as i32)]);
        }
        if uvidx > 0 {
            let e = layer.push(b"LayerElement", vec![]);
            e.push(b"Type", vec![s(b"LayerElementUV")]);
            e.push(b"TypedIndex", vec![Prop::I32(uvidx as i32)]);
        }
    }
    // Shapes.
    let mut shape_elems: Vec<Elem> = Vec::new();
    if let Some((_, shapes_key, list)) = shapes {
        let mut channels = Vec::new();
        for (name, ck, gk, co, no, idx) in list {
            channels.push((ck.clone(), name.clone(), vec![100.0f64; idx.len()]));
            let mut g = el(b"Geometry", vec![Prop::I64(uu.get(gk)), name_class(name.as_bytes(), b"Geometry"), s(b"Shape")]);
            let gt = tmpl_init(templates, "Geometry");
            let mut gp = el(b"Properties70", vec![]);
            gt.finalize(&mut gp);
            g.elems.push(gp);
            g.push(b"Version", vec![Prop::I32(FBX_GEOMETRY_SHAPE_VERSION)]);
            g.push(b"Indexes", vec![Prop::ArrI32(idx.clone())]);
            g.push(b"Vertices", vec![Prop::ArrF64(co.clone())]);
            let mut no = no.clone();
            if no.iter().all(|x| x.abs() < 1.1e-6) {
                no[0] = 1.1e-6;
            }
            g.push(b"Normals", vec![Prop::ArrF64(no)]);
            shape_elems.push(g);
        }
        let mut tmp = Elem::new(b"");
        bindpose(&mut tmp, uu, md, st, me_obj, me, None, &[]);
        shape_elems.extend(tmp.elems);
        let mut bs = el(b"Deformer", vec![Prop::I64(uu.get(shapes_key)), name_class(m.name.as_bytes(), b"Deformer"), s(b"BlendShape")]);
        bs.push(b"Version", vec![Prop::I32(FBX_DEFORMER_SHAPE_VERSION)]);
        shape_elems.push(bs);
        for (k, (ck, name, w)) in channels.into_iter().enumerate() {
            let value = st.shape_values[mi].get(k).copied().unwrap_or(0.0) as f64 * 100.0;
            let mut ch = el(b"Deformer", vec![Prop::I64(uu.get(&ck)), name_class(name.as_bytes(), b"SubDeformer"), s(b"BlendShapeChannel")]);
            ch.push(b"Version", vec![Prop::I32(FBX_DEFORMER_SHAPECHANNEL_VERSION)]);
            ch.push(b"DeformPercent", vec![Prop::F64(value)]);
            ch.push(b"FullWeights", vec![Prop::ArrF64(w)]);
            shape_elems.push(ch);
            t.set(&mut props, "p_number", name.as_bytes(), PV::F(value), true, false);
        }
    }
    t.finalize(&mut props);
    geom.elems.insert(0, props);
    root.elems.push(geom);
    root.elems.extend(shape_elems);
}

/// Principled BSDF values of a glTF material (`PrincipledBSDFWrapper` after the importers).
struct Wrap {
    base_color: V3,
    alpha: f32,
    emission_color: V3,
    emission_strength: f32,
    normalmap_strength: f32,
    specular: f32,
    roughness: f32,
    metallic: f32,
}

fn material_wrap(scene: &Scene, m: usize) -> Wrap {
    let mj = &scene.materials()[m];
    let pbr = mj.get("pbrMetallicRoughness");
    let f = |v: Option<&Value>, d: f64| -> f32 { v.and_then(Value::as_f64).unwrap_or(d) as f32 };
    let bc = pbr.and_then(|p| p.get("baseColorFactor")).and_then(Value::as_array).cloned().unwrap_or_default();
    let c = |i: usize| bc.get(i).and_then(Value::as_f64).unwrap_or(1.0) as f32;
    let ex = mj.get("extras").and_then(|e| e.get("hcsmith_fbx_material"));
    let em = mj.get("emissiveFactor").and_then(Value::as_array).cloned().unwrap_or_default();
    let e = |i: usize| em.get(i).and_then(Value::as_f64).unwrap_or(0.0) as f32;
    let (emission_color, emission_strength) = match ex {
        Some(x) => {
            let ec = x.get("emission_color").and_then(Value::as_array).cloned().unwrap_or_default();
            let g = |i: usize| ec.get(i).and_then(Value::as_f64).unwrap_or(0.0) as f32;
            ([g(0), g(1), g(2)], f(x.get("emission_strength"), 1.0))
        }
        None => ([e(0), e(1), e(2)], 1.0),
    };
    Wrap {
        base_color: [c(0), c(1), c(2)],
        alpha: c(3),
        emission_color,
        emission_strength,
        normalmap_strength: ex.map(|x| f(x.get("normalmap_strength"), 1.0)).unwrap_or_else(|| f(mj.get("normalTexture").and_then(|n| n.get("scale")), 1.0)),
        specular: ex.map(|x| f(x.get("specular"), 0.5)).unwrap_or(0.5),
        roughness: f(pbr.and_then(|p| p.get("roughnessFactor")), 1.0),
        metallic: f(pbr.and_then(|p| p.get("metallicFactor")), 1.0),
    }
}

/// The texture slots of a material: (wrapper slot, image index).
fn material_textures(scene: &Scene, m: usize) -> Vec<(String, usize)> {
    let mj = &scene.materials()[m];
    let img_of_tex = |t: usize| -> Option<usize> { scene.textures().get(t).and_then(|x| x.get("source")).and_then(Value::as_u64).map(|x| x as usize) };
    if let Some(list) = mj.get("extras").and_then(|e| e.get("hcsmith_fbx_material")).and_then(|x| x.get("textures")).and_then(Value::as_array) {
        // The extras hold the image index of the import; map it to the scene images by order.
        let mut out = Vec::new();
        for it in list {
            let (Some(slot), Some(_)) = (it.get(0).and_then(Value::as_str), it.get(1).and_then(Value::as_u64)) else { continue };
            let tex = match slot {
                "base_color" | "alpha" => mj.get("pbrMetallicRoughness").and_then(|p| p.get("baseColorTexture")),
                "normalmap" => mj.get("normalTexture"),
                "emission_color" => mj.get("emissiveTexture"),
                _ => None,
            };
            if let Some(img) = tex.and_then(|t| t.get("index")).and_then(Value::as_u64).and_then(|t| img_of_tex(t as usize)) {
                out.push((slot.to_string(), img));
            }
        }
        return out;
    }
    let mut out = Vec::new();
    if let Some(i) = mj.get("pbrMetallicRoughness").and_then(|p| p.get("baseColorTexture")).and_then(|t| t.get("index")).and_then(Value::as_u64).and_then(|t| img_of_tex(t as usize)) {
        out.push(("base_color".to_string(), i));
    }
    if let Some(i) = mj.get("normalTexture").and_then(|t| t.get("index")).and_then(Value::as_u64).and_then(|t| img_of_tex(t as usize)) {
        out.push(("normalmap".to_string(), i));
    }
    if let Some(i) = mj.get("emissiveTexture").and_then(|t| t.get("index")).and_then(Value::as_u64).and_then(|t| img_of_tex(t as usize)) {
        out.push(("emission_color".to_string(), i));
    }
    out
}

fn image_name(scene: &Scene, img: usize) -> String {
    scene.image_json().get(img).and_then(|i| i.get("name")).and_then(Value::as_str).map(str::to_string).unwrap_or_else(|| format!("Image_{img}"))
}

fn image_has_alpha(scene: &Scene, img: usize) -> bool {
    // Image.alpha_mode is STRAIGHT for loaded images (the Blender default).
    let _ = (scene, img);
    true
}

/// `_gen_vid_path`: (absolute path, relative path). Without a source path the image bytes go to
/// `<name>.fbm/` next to the FBX file.
fn image_paths(scene: &Scene, img: usize, base_dst: &Path, fbm: &Path, opt: &ExportOptions, warnings: &mut Vec<String>) -> R<(String, String)> {
    let src = scene.image_json().get(img).and_then(|i| i.get("extras")).and_then(|e| e.get("hcsmith_fbx_path")).and_then(Value::as_str).map(str::to_string).filter(|p| Path::new(p).is_file());
    let abs = match src {
        Some(p) if opt.path_mode != "COPY" => normpath_abs(Path::new(&p)),
        _ => {
            let bytes = scene.data.images.get(img).map(|i| i.bytes.clone()).unwrap_or_default();
            let ext = match hcsmith_core::gltf::sniff_mime(&bytes) {
                "image/png" => "png",
                "image/jpeg" => "jpg",
                _ => "bin",
            };
            let name = image_name(scene, img);
            let fname = if Path::new(&name).extension().is_some() { name } else { format!("{name}.{ext}") };
            if !opt.embed_textures {
                std::fs::create_dir_all(fbm).map_err(|e| format!("fbx export: {}: {e}", fbm.display()))?;
                std::fs::write(fbm.join(&fname), &bytes).map_err(|e| format!("fbx export: {e}"))?;
                warnings.push(format!("fbx export: image {fname:?} written to {}", fbm.display()));
            }
            normpath_abs(&fbm.join(&fname))
        }
    };
    // `bpy_extras.io_utils.path_reference`: a glTF scene has no blend file, so the source paths are absolute
    // (MATCH gives ABSOLUTE); AUTO is RELATIVE only for a file inside the export folder; the images that
    // hcsmith writes (no source file, or COPY) are in the `.fbm` folder next to the FBX file.
    let base = normpath_abs(base_dst);
    let mode = match opt.path_mode.as_str() {
        "AUTO" if is_subdir(&abs, &base) => "RELATIVE",
        "AUTO" | "MATCH" => "ABSOLUTE",
        "COPY" => "RELATIVE",
        m => m,
    };
    let rel = match mode {
        "ABSOLUTE" => abs.clone(),
        "STRIP" => Path::new(&abs).file_name().map(|x| x.to_string_lossy().into_owned()).unwrap_or_default(),
        _ => pathdiff(Path::new(&abs), Path::new(&base)),
    };
    Ok((abs, rel))
}

/// `os.path.normpath(os.path.abspath(p))`: lexical, symbolic links stay.
fn normpath_abs(p: &Path) -> String {
    let p = if p.is_absolute() { p.to_path_buf() } else { std::env::current_dir().unwrap_or_default().join(p) };
    let mut out: Vec<std::path::Component> = Vec::new();
    for c in p.components() {
        match c {
            std::path::Component::CurDir => {}
            std::path::Component::ParentDir => {
                if matches!(out.last(), Some(std::path::Component::Normal(_))) {
                    out.pop();
                }
            }
            c => out.push(c),
        }
    }
    out.iter().collect::<std::path::PathBuf>().to_string_lossy().into_owned()
}

/// `bpy.path.is_subdir` (POSIX: `normcase` does nothing).
fn is_subdir(path: &str, directory: &str) -> bool {
    path.len() > directory.len() && path.starts_with(&format!("{}/", directory.trim_end_matches('/')))
}

/// `os.path.relpath` of two normalized absolute paths.
fn pathdiff(p: &Path, base: &Path) -> String {
    let pc: Vec<_> = p.components().collect();
    let bc: Vec<_> = base.components().collect();
    let mut i = 0;
    while i < pc.len() && i < bc.len() && pc[i] == bc[i] {
        i += 1;
    }
    let mut out = std::path::PathBuf::new();
    for _ in i..bc.len() {
        out.push("..");
    }
    for c in &pc[i..] {
        out.push(c);
    }
    out.to_string_lossy().into_owned()
}

// ---------------------------------------------------------------------------------------------
// fbx_animations
// ---------------------------------------------------------------------------------------------

/// The pose channel values of a joint node TRS (glTF values).
fn pose_from_trs(arm: &Armature, b: usize, t: &[f32], r: &[f32], sc: &[f32]) -> hcsmith_core::armature::BonePose {
    let mut node = serde_json::json!({});
    node["translation"] = serde_json::json!([t[0], t[1], t[2]]);
    node["rotation"] = serde_json::json!([r[0], r[1], r[2], r[3]]);
    node["scale"] = serde_json::json!([sc[0], sc[1], sc[2]]);
    let (bt, br, bs) = node_trs_blender(&node);
    arm.maps[b].trs_to_pose(bt, br, bs)
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn fbx_animations(
    st: &mut State,
    objects: &[Ob],
    data_shapes: &[(usize, String, Vec<(String, String, String, Vec<f64>, Vec<f64>, Vec<i32>)>)],
    md: &Model,
    opt: &ExportOptions,
    fps: f64,
    _uu: &mut Uuids,
    warnings: &mut Vec<String>,
) -> Vec<AnimStack> {
    let mut out = Vec::new();
    if !opt.bake_anim_use_all_actions {
        if !opt.bake_anim_use_nla_strips {
            warnings.push("fbx export: the scene frame range bake (no NLA, no all actions) is not supported".into());
        }
        return out;
    }
    // Action order of bpy.data.actions: by name, without case (BLI_strcasecmp: ASCII tolower per byte,
    // no natural number order). `blender -b` 5.2 gives ['_x', 'a10', 'a9', 'Abc', 'abd', 'root|b', 'SK_M|a', 'Z'].
    let mut act_order: Vec<usize> = (0..md.actions.len()).collect();
    act_order.sort_by(|&a, &b| id_name_cmp(&md.actions[a].name, &md.actions[b].name));
    for &o in objects {
        let Ob::Obj(oi) = o else { continue };
        if !md.active.contains_key(&oi) {
            continue;
        }
        for &ai in &act_order {
            let act = &md.actions[ai];
            if act.obj.is_none() && act.bones.is_empty() {
                continue;
            }
            // Path resolution: bone channels need the same bones in this object.
            if !act.bones.is_empty() {
                let Some(arm) = md.objects[oi].arm else { continue };
                let src_arm = &md.arms[md.objects[act.object].arm.unwrap()].arm;
                let ok = act.bones.iter().all(|(b, _)| md.arms[arm].arm.bone(&src_arm.bones[*b].name).is_some());
                if !ok {
                    continue;
                }
            }
            if let Some(a) = animations_do(st, objects, data_shapes, md, opt, fps, oi, ai) {
                out.push(a);
            }
        }
    }
    out
}

/// `fbx_animations_do` for (object, action), `start_zero` and `force_keep` on.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn animations_do(
    st: &mut State,
    all_objects: &[Ob],
    data_shapes: &[(usize, String, Vec<(String, String, String, Vec<f64>, Vec<f64>, Vec<i32>)>)],
    md: &Model,
    opt: &ExportOptions,
    fps: f64,
    oi: usize,
    ai: usize,
) -> Option<AnimStack> {
    let act = &md.actions[ai];
    let (f_start, f_end) = (act.frame_range.0 as f64, act.frame_range.1 as f64);
    let mut objs: Vec<Ob> = vec![Ob::Obj(oi)];
    if md.objects[oi].kind == Kind::Armature {
        objs.extend(all_objects.iter().copied().filter(|x| matches!(x, Ob::Bone(a, _) if *a == oi)));
    }
    let objs: Vec<Ob> = all_objects.iter().copied().filter(|x| objs.contains(x)).collect();
    let simplify = opt.bake_anim_simplify_factor;
    let force_sek = opt.bake_anim_force_startend_keying;
    // Backup of the state.
    let basis0 = st.basis.clone();
    let pose0 = st.pose_mats.clone();
    let shapes0 = st.shape_values.clone();
    let mut anim_ob: Vec<(Ob, [Acnw; 3])> = Vec::new();
    let mut p_rots: Vec<V3> = Vec::new();
    for &ob in &objs {
        if let Ob::Obj(x) = ob {
            if st.parented_to_armature.contains(&x) {
                continue;
            }
        }
        let (loc, rot, sc) = st.fbx_object_tx(ob, false, None);
        let k = key_ob(md, ob);
        let force_key = simplify == 0.0 || (matches!(ob, Ob::Bone(..)) && opt.bake_anim_use_all_bones);
        anim_ob.push((
            ob,
            [
                Acnw::new(&k, "LCL_TRANSLATION", force_key, force_sek, d3(loc).to_vec()),
                Acnw::new(&k, "LCL_ROTATION", force_key, force_sek, rad2deg(rot).to_vec()),
                Acnw::new(&k, "LCL_SCALING", force_key, force_sek, d3(sc).to_vec()),
            ],
        ));
        p_rots.push(rot);
    }
    let force_key = simplify == 0.0;
    // Shapes: (acnw, mesh, key index)
    let mut anim_shapes: Vec<(Acnw, usize, usize)> = Vec::new();
    for (mi, _, shapes) in data_shapes {
        for (k, (name, ck, _, _, _, _)) in shapes.iter().enumerate() {
            let mut a = Acnw::new(ck, "SHAPE_KEY", force_key, force_sek, vec![0.0]);
            a.groups.push((md.meshes[*mi].key.clone(), name.clone(), name.clone(), vec![name.clone()]));
            anim_shapes.push((a, *mi, k));
        }
    }
    // Frames.
    let step = opt.bake_anim_step;
    let mut frames = Vec::new();
    let mut f = f_start;
    let stop = f64::from_bits(f_end.to_bits() + if f_end >= 0.0 { 1 } else { u64::MAX });
    let mut k = 0;
    while f < stop {
        frames.push(f);
        k += 1;
        f = f_start + k as f64 * step;
    }
    let ktimes: Vec<i64> = frames.iter().map(|&f| ((f - f_start) / fps * FBX_KTIME as f64) as i64).collect();
    let nfr = frames.len();
    let mut ob_vals: Vec<[Vec<Vec<f64>>; 3]> = anim_ob.iter().map(|_| [vec![Vec::with_capacity(nfr); 3], vec![Vec::with_capacity(nfr); 3], vec![Vec::with_capacity(nfr); 3]]).collect();
    let mut shape_vals: Vec<Vec<f64>> = anim_shapes.iter().map(|_| Vec::with_capacity(nfr)).collect();
    for &fr in &frames {
        // frame_set: int frame + subframe, evaluated as a float frame.
        let fe = (fr as i64) as f64 + (fr - (fr as i64) as f64);
        apply_action(st, md, oi, ai, fe);
        apply_shape_actions(st, md, fe);
        for (i, (ob, _)) in anim_ob.iter().enumerate() {
            let (loc, rot, sc) = st.fbx_object_tx(*ob, false, Some(p_rots[i]));
            p_rots[i] = rot;
            for c in 0..3 {
                ob_vals[i][0][c].push(loc[c] as f64);
                ob_vals[i][1][c].push(rot[c] as f64);
                ob_vals[i][2][c].push(sc[c] as f64);
            }
        }
        for (i, (_, mi, k)) in anim_shapes.iter().enumerate() {
            shape_vals[i].push(st.shape_values[*mi][*k] as f64);
        }
    }
    st.basis = basis0;
    st.pose_mats = pose0;
    st.shape_values = shapes0;
    let mut all: Vec<Acnw> = Vec::new();
    for ((_, mut a), mut v) in anim_ob.into_iter().zip(ob_vals) {
        for x in v[1].iter_mut() {
            for y in x.iter_mut() {
                *y *= 180.0 / std::f64::consts::PI;
            }
        }
        let [v0, v1, v2] = std::mem::take(&mut v);
        a[0].set_keyframes(ktimes.clone(), v0);
        a[1].set_keyframes(ktimes.clone(), v1);
        a[2].set_keyframes(ktimes.clone(), v2);
        all.extend(a);
    }
    for ((mut a, _, _), v) in anim_shapes.into_iter().zip(shape_vals) {
        a.set_keyframes(ktimes.clone(), vec![v.iter().map(|x| x * 100.0).collect()]);
        all.push(a);
    }
    let ref_id = format!("BObject#{}|BAction#{}", md.objects[oi].name, act.name);
    let base = format!("BScene#Scene|{ref_id}");
    let mut items: Vec<(String, CurveNodes)> = Vec::new();
    for mut a in all {
        a.simplify(simplify, true);
        if !a.is_true() {
            continue;
        }
        let curves: Vec<(Vec<i64>, Vec<f64>)> = a.values.iter().zip(&a.mask).map(|(v, m)| (a.times.iter().zip(m).filter(|x| *x.1).map(|x| *x.0).collect(), v.iter().zip(m).filter(|x| *x.1).map(|x| *x.0).collect())).collect();
        for (ek, group, gname, props) in &a.groups {
            let gk = format!("{base}|{ek}|{group}|AnimCurveNode");
            let mut cs = Vec::new();
            for ((c, dv), item) in curves.iter().zip(&a.defaults).zip(props) {
                let item = format!("d|{item}");
                let ck = format!("{base}|{ek}|{group}|{item}|AnimCurve");
                cs.push((item, (ck, *dv, c.0.clone(), c.1.clone(), !c.0.is_empty())));
            }
            let pos = match items.iter().position(|x| &x.0 == ek) {
                Some(p) => p,
                None => {
                    items.push((ek.clone(), Vec::new()));
                    items.len() - 1
                }
            };
            let nodes = &mut items[pos].1;
            match nodes.iter_mut().find(|x| &x.0 == group) {
                Some(x) => x.1 = (gk, cs, gname.clone()),
                None => nodes.push((group.clone(), (gk, cs, gname.clone()))),
            }
        }
    }
    if items.is_empty() {
        return None;
    }
    let name = format!("{}|{}", md.objects[oi].name, act.name).into_bytes();
    Some(AnimStack { stack_key: format!("{base}|AnimStack"), layer_key: format!("{base}|AnimLayer"), name, items, f_start: 0.0, f_end: f_end - f_start })
}

/// `scene.frame_current` of a new Blender scene.
const FRAME_CURRENT: f64 = 1.0;

/// Set the shape key values of each mesh from its active shape key action at frame `f`.
fn apply_shape_actions(st: &mut State, md: &Model, f: f64) {
    for (mi, vals) in st.shape_values.iter_mut().enumerate() {
        let Some(&sa) = md.objects.iter().position(|o| o.mesh == Some(mi)).and_then(|o| md.active_shape.get(&o)) else { continue };
        if let Some(w) = &md.actions[sa].weights {
            for (k, x) in w.sample(f).iter().enumerate() {
                if k < vals.len() {
                    vals[k] = *x;
                }
            }
        }
    }
}

/// Set the object basis and the pose of object `oi` from action `ai` at frame `f`.
fn apply_action(st: &mut State, md: &Model, oi: usize, ai: usize, f: f64) {
    let act = &md.actions[ai];
    if let Some(oc) = &act.obj {
        let n = md.objects[oi].node;
        let mut node = if n == usize::MAX { serde_json::json!({}) } else { serde_json::json!({}) };
        let o = &md.objects[oi];
        // Current values as the defaults of channels that are not in the action.
        let pre = match (o.parent, o.parent_bone) {
            (Some(p), Some(b)) => mul(&translation([0.0, md.arms[md.objects[p].arm.unwrap()].arm.bones[b].length, 0.0]), &o.mpi),
            _ => o.mpi,
        };
        let cur = mul(&pre, &st.basis[oi]);
        let (l, q, sc) = decompose(&cur);
        set_node_trs_blender(&mut node, l, q, sc);
        if let Some(c) = &oc.t {
            node["translation"] = serde_json::json!(c.sample(f));
        }
        if let Some(c) = &oc.r {
            node["rotation"] = serde_json::json!(c.sample(f));
        }
        if let Some(c) = &oc.s {
            node["scale"] = serde_json::json!(c.sample(f));
        }
        let (t, q, sc) = node_trs_blender(&node);
        let local = hcsmith_core::armature::amath::loc_quat_size_to_mat4(t, q, sc);
        st.basis[oi] = mul(&inverted_safe(&pre), &local);
    }
    if !act.bones.is_empty() {
        if let Some(arm_i) = md.objects[oi].arm {
            let ad = &md.arms[arm_i];
            let src_arm = &md.arms[md.objects[act.object].arm.unwrap()].arm;
            let mut pose = ad.pose.clone();
            for (b, nc) in &act.bones {
                let Some(tb) = ad.arm.bone(&src_arm.bones[*b].name) else { continue };
                // Current node TRS of the bone as the defaults.
                let (t0, r0, s0) = ad.arm.maps[tb].pose_to_node_trs(&pose.bones[tb]);
                let mut node = serde_json::json!({});
                set_node_trs_blender(&mut node, t0, r0, s0);
                let g = |k: &str| -> Vec<f32> { node[k].as_array().unwrap().iter().map(|x| x.as_f64().unwrap() as f32).collect() };
                let t = nc.t.as_ref().map(|c| c.sample(f)).unwrap_or_else(|| g("translation"));
                let r = nc.r.as_ref().map(|c| c.sample(f)).unwrap_or_else(|| g("rotation"));
                let sc = nc.s.as_ref().map(|c| c.sample(f)).unwrap_or_else(|| g("scale"));
                pose.bones[tb] = pose_from_trs(&ad.arm, tb, &t, &r, &sc);
            }
            st.pose_mats[arm_i] = hcsmith_core::armature::evaluate(&ad.arm, &pose);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn id_order_is_blender_order() {
        // Order of bpy.data.actions in `blender -b` 5.2 for these names.
        let want = ["_x", "a10", "a9", "Abc", "abd", "root|b", "SK_M|a", "Z"];
        let mut v: Vec<&str> = vec!["root|b", "SK_M|a", "Abc", "abd", "a10", "a9", "_x", "Z"];
        v.sort_by(|a, b| id_name_cmp(a, b));
        assert_eq!(v, want);
    }

    #[test]
    fn path_reference_auto() {
        assert!(is_subdir("/a/b/c.png", "/a/b"));
        assert!(is_subdir("/a/b/c.png", "/a/b/"));
        assert!(!is_subdir("/a/bc.png", "/a/b"));
        assert!(!is_subdir("/a/b", "/a/b"));
        assert_eq!(normpath_abs(Path::new("/a/./b/../c")), "/a/c");
        assert_eq!(pathdiff(Path::new("/a/b/x.fbm/t.png"), Path::new("/a/b")), "x.fbm/t.png");
        assert_eq!(pathdiff(Path::new("/a/t.png"), Path::new("/a/b")), "../t.png");
    }

    #[test]
    fn euler_of_identity_is_zero() {
        let e = quat_to_euler_xyz([1.0, 0.0, 0.0, 0.0], None);
        assert!(e.iter().all(|x| x.abs() < 1e-12), "{e:?}");
    }
}
