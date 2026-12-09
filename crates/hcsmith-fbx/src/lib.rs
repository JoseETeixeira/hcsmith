//! hcsmith-fbx: FBX read and write, a Rust port of the Blender 5.2 `io_scene_fbx` add-on.
//!
//! - `parse` and `encode`: `parse_fbx.py` and `encode_bin.py` (binary FBX 7100 to 7700, zlib).
//! - `import`, `geom`, `props`: `import_fbx.py` (`load`), the Blender data of the import.
//! - `scene`: the import as a glTF scene (hcsmith armature model, skin, morph targets, animations).
//! - `export`: `export_fbx_bin.py` (`save_single`) from a glTF scene.
//!
//! Lane M4-B owns this crate. `register` adds the `.fbx` format to the `load`, `append` and `save`
//! ops (`hcsmith_core::formats`); the Python binding is `crates/hcsmith-py/src/native_fbx.rs`.

pub mod encode;
pub mod export;
pub mod geom;
pub mod import;
pub mod parse;
pub mod props;
pub mod pymath;
pub mod scene;

use hcsmith_core::Scene;
use hcsmith_core::formats::{self, Format};
use hcsmith_core::ops::Registry;
use serde_json::{Map, Value};
use std::path::Path;

pub const VERSION: &str = env!("CARGO_PKG_VERSION");

type R<T> = Result<T, String>;

/// The options object of an op, with a check of the names.
pub struct Opts<'a> {
    what: &'static str,
    map: Map<String, Value>,
    known: &'a [&'a str],
}

impl<'a> Opts<'a> {
    pub fn new(what: &'static str, v: &Value, known: &'a [&'a str]) -> R<Opts<'a>> {
        let map = match v {
            Value::Null => Map::new(),
            Value::Object(m) => m.clone(),
            _ => return Err(format!("{what}: options must be an object")),
        };
        let bad: Vec<&String> = map.keys().filter(|k| !known.contains(&k.as_str())).collect();
        if !bad.is_empty() {
            return Err(format!("{what}: unknown options {bad:?}. Options: {}", known.join(", ")));
        }
        Ok(Opts { what, map, known })
    }
    pub fn f(&self, k: &str, d: f64) -> R<f64> {
        debug_assert!(self.known.contains(&k));
        match self.map.get(k) {
            None => Ok(d),
            Some(v) => v.as_f64().ok_or_else(|| format!("{}: {k} must be a number", self.what)),
        }
    }
    pub fn b(&self, k: &str, d: bool) -> R<bool> {
        match self.map.get(k) {
            None => Ok(d),
            Some(v) => v.as_bool().ok_or_else(|| format!("{}: {k} must be true or false", self.what)),
        }
    }
    pub fn s(&self, k: &str, d: &str) -> R<String> {
        match self.map.get(k) {
            None => Ok(d.to_string()),
            Some(v) => v.as_str().map(str::to_string).ok_or_else(|| format!("{}: {k} must be a string", self.what)),
        }
    }
    pub fn choice(&self, k: &str, d: &str, all: &[&str]) -> R<String> {
        let s = self.s(k, d)?;
        if all.contains(&s.as_str()) { Ok(s) } else { Err(format!("{}: {k}: enum {s:?} not found in {all:?}", self.what)) }
    }
    /// A set of enum names (`object_types`).
    pub fn set(&self, k: &str, d: &[&str], all: &[&str]) -> R<Vec<String>> {
        match self.map.get(k) {
            None => Ok(d.iter().map(|s| s.to_string()).collect()),
            Some(Value::Array(a)) => {
                let mut out = Vec::new();
                for x in a {
                    let s = x.as_str().ok_or_else(|| format!("{}: {k} must be a list of strings", self.what))?;
                    if !all.contains(&s) {
                        return Err(format!("{}: {k}: enum {s:?} not found in {all:?}", self.what));
                    }
                    out.push(s.to_string());
                }
                Ok(out)
            }
            Some(_) => Err(format!("{}: {k} must be a list of strings", self.what)),
        }
    }
}

const AXES: &[&str] = &["X", "Y", "Z", "-X", "-Y", "-Z"];

pub const IMPORT_OPTIONS: &[&str] = &[
    "use_manual_orientation",
    "global_scale",
    "bake_space_transform",
    "use_custom_normals",
    "colors_type",
    "use_image_search",
    "use_alpha_decals",
    "decal_offset",
    "use_anim",
    "anim_offset",
    "use_subsurf",
    "use_custom_props",
    "use_custom_props_enum_as_string",
    "ignore_leaf_bones",
    "force_connect_children",
    "automatic_bone_orientation",
    "primary_bone_axis",
    "secondary_bone_axis",
    "use_prepost_rot",
    "axis_forward",
    "axis_up",
    "mtl_name_collision_mode",
];

/// `bpy.ops.import_scene.fbx` options from JSON (operator names and defaults).
pub fn import_options(v: &Value) -> R<import::ImportOptions> {
    let o = Opts::new("fbx import", v, IMPORT_OPTIONS)?;
    let d = import::ImportOptions::default();
    let opt = import::ImportOptions {
        use_manual_orientation: o.b("use_manual_orientation", d.use_manual_orientation)?,
        axis_forward: o.choice("axis_forward", &d.axis_forward, AXES)?,
        axis_up: o.choice("axis_up", &d.axis_up, AXES)?,
        global_scale: o.f("global_scale", d.global_scale)?,
        bake_space_transform: o.b("bake_space_transform", d.bake_space_transform)?,
        use_custom_normals: o.b("use_custom_normals", d.use_custom_normals)?,
        colors_type: o.choice("colors_type", &d.colors_type, &["NONE", "SRGB", "LINEAR"])?,
        use_image_search: o.b("use_image_search", d.use_image_search)?,
        use_alpha_decals: o.b("use_alpha_decals", d.use_alpha_decals)?,
        decal_offset: o.f("decal_offset", d.decal_offset)?,
        use_anim: o.b("use_anim", d.use_anim)?,
        anim_offset: o.f("anim_offset", d.anim_offset)?,
        use_subsurf: o.b("use_subsurf", d.use_subsurf)?,
        use_custom_props: o.b("use_custom_props", d.use_custom_props)?,
        use_custom_props_enum_as_string: o.b("use_custom_props_enum_as_string", d.use_custom_props_enum_as_string)?,
        ignore_leaf_bones: o.b("ignore_leaf_bones", d.ignore_leaf_bones)?,
        force_connect_children: o.b("force_connect_children", d.force_connect_children)?,
        automatic_bone_orientation: o.b("automatic_bone_orientation", d.automatic_bone_orientation)?,
        primary_bone_axis: o.choice("primary_bone_axis", &d.primary_bone_axis, AXES)?,
        secondary_bone_axis: o.choice("secondary_bone_axis", &d.secondary_bone_axis, AXES)?,
        use_prepost_rot: o.b("use_prepost_rot", d.use_prepost_rot)?,
        mtl_name_collision_mode: o.choice("mtl_name_collision_mode", &d.mtl_name_collision_mode, &["MAKE_UNIQUE", "REFERENCE_EXISTING"])?,
    };
    if opt.axis_forward.trim_start_matches('-') == opt.axis_up.trim_start_matches('-') {
        return Err("fbx import: axis_forward and axis_up must use different axes".into());
    }
    Ok(opt)
}

/// Read an FBX file into a new glTF scene.
pub fn import_fbx(path: &Path, o: &Value) -> R<(Scene, Vec<String>)> {
    let opt = import_options(o)?;
    let imp = import::load(path, &opt)?;
    scene::to_scene(&imp)
}

/// Write the scene to a binary FBX file.
pub fn save_fbx(scene: &Scene, path: &Path, o: &Value) -> R<Vec<String>> {
    let opt = export::export_options(o)?;
    export::save(scene, path, &opt)
}

/// Register the `.fbx` format (load, append, save).
pub fn register(_reg: &mut Registry) {
    formats::register(Format {
        ext: ".fbx",
        doc: "Autodesk FBX binary (port of Blender 5.2 io_scene_fbx; reads 7100-7700, writes 7400). \
Import gives meshes, materials, textures, empties, armatures (extras.hcsmith_armature on the armature node, \
extras.hcsmith_bone on each joint node), skin weights, shape keys as morph targets and one glTF animation \
for each action. Import options (bpy.ops.import_scene.fbx names and defaults): use_manual_orientation false, \
axis_forward '-Z', axis_up 'Y', global_scale 1.0, bake_space_transform false, use_custom_normals true, \
colors_type 'SRGB', use_image_search true, use_alpha_decals false, decal_offset 0.0, use_anim true, \
anim_offset 1.0, use_subsurf false, use_custom_props true, use_custom_props_enum_as_string true, \
ignore_leaf_bones false, force_connect_children false, automatic_bone_orientation false, \
primary_bone_axis 'Y', secondary_bone_axis 'X', use_prepost_rot true, mtl_name_collision_mode 'MAKE_UNIQUE'. \
Save options (bpy.ops.export_scene.fbx): global_scale 1.0, apply_unit_scale true, apply_scale_options \
'FBX_SCALE_NONE', use_space_transform true, bake_space_transform false, object_types [EMPTY CAMERA LIGHT \
ARMATURE MESH OTHER], mesh_smooth_type 'OFF', colors_type 'SRGB', use_triangles false, use_custom_props false, \
add_leaf_bones true, primary_bone_axis 'Y', secondary_bone_axis 'X', use_armature_deform_only false, \
armature_nodetype 'NULL', bake_anim true, bake_anim_use_all_bones true, bake_anim_use_all_actions true, \
bake_anim_force_startend_keying true, bake_anim_step 1.0, bake_anim_simplify_factor 1.0, path_mode 'AUTO', \
embed_textures false, axis_forward '-Z', axis_up 'Y'.",
        import: Some(import_fbx),
        save: Some(save_fbx),
    });
}
