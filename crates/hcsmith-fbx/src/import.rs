//! FBX import: a port of Blender 5.2 `io_scene_fbx/import_fbx.py` (`load`). The result is the
//! Blender data that the add-on makes (objects, meshes, armatures with edit bones, pose bones,
//! vertex groups, shape keys, materials, actions); `build.rs` turns it into a glTF scene.

use crate::geom::{GeomSettings, read_geom, unique_id, unique_in};
use crate::parse::{Elem, Prop, parse_file};
use crate::props::{Props, custom_properties, elem_kind, elem_last, elem_name, elem_uuid, split_name_class};
use crate::pymath::*;
use hcsmith_core::armature::BonePose;
use hcsmith_core::armature::amath::py_length;
use hcsmith_core::armature::bone::{EditBone, ebone_from_mat4};
use hcsmith_core::armature::pose::pchan_apply_mat4;
use hcsmith_core::bmath::{ObRot, mat3_normalized_to_compatible_eulo, object_apply_mat4, object_to_mat4};
use hcsmith_core::topomesh::{ShapeKey, TopoMesh};
use serde_json::{Map, Value};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

type R<T> = Result<T, String>;

pub const FBX_KTIME_V7: i64 = 46186158000;
pub const FBX_KTIME_V8: i64 = 141120000;

/// `FBX_FRAMERATES` (rate, time mode).
const FBX_FRAMERATES: &[(f64, i64)] = &[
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

/// `RIGHT_HAND_AXES`: (up, forward) -> ((up axis, sign), (front axis, sign), (coord axis, sign)).
const RIGHT_HAND_AXES: &[((&str, &str), [(i64, i64); 3])] = &[
    (("X", "-Y"), [(0, 1), (1, 1), (2, 1)]),
    (("X", "Y"), [(0, 1), (1, -1), (2, -1)]),
    (("X", "-Z"), [(0, 1), (2, 1), (1, -1)]),
    (("X", "Z"), [(0, 1), (2, -1), (1, 1)]),
    (("-X", "-Y"), [(0, -1), (1, 1), (2, -1)]),
    (("-X", "Y"), [(0, -1), (1, -1), (2, 1)]),
    (("-X", "-Z"), [(0, -1), (2, 1), (1, 1)]),
    (("-X", "Z"), [(0, -1), (2, -1), (1, -1)]),
    (("Y", "-X"), [(1, 1), (0, 1), (2, -1)]),
    (("Y", "X"), [(1, 1), (0, -1), (2, 1)]),
    (("Y", "-Z"), [(1, 1), (2, 1), (0, 1)]),
    (("Y", "Z"), [(1, 1), (2, -1), (0, -1)]),
    (("-Y", "-X"), [(1, -1), (0, 1), (2, 1)]),
    (("-Y", "X"), [(1, -1), (0, -1), (2, -1)]),
    (("-Y", "-Z"), [(1, -1), (2, 1), (0, -1)]),
    (("-Y", "Z"), [(1, -1), (2, -1), (0, 1)]),
    (("Z", "-X"), [(2, 1), (0, 1), (1, 1)]),
    (("Z", "X"), [(2, 1), (0, -1), (1, -1)]),
    (("Z", "-Y"), [(2, 1), (1, 1), (0, -1)]),
    (("Z", "Y"), [(2, 1), (1, -1), (0, 1)]),
    (("-Z", "-X"), [(2, -1), (0, 1), (1, -1)]),
    (("-Z", "X"), [(2, -1), (0, -1), (1, 1)]),
    (("-Z", "-Y"), [(2, -1), (1, 1), (0, 1)]),
    (("-Z", "Y"), [(2, -1), (1, -1), (0, -1)]),
];

/// `bpy.ops.import_scene.fbx` options (names and defaults of the Blender 5.2 operator).
#[derive(Clone, Debug)]
pub struct ImportOptions {
    pub use_manual_orientation: bool,
    pub axis_forward: String,
    pub axis_up: String,
    pub global_scale: f64,
    pub bake_space_transform: bool,
    pub use_custom_normals: bool,
    pub colors_type: String,
    pub use_image_search: bool,
    pub use_alpha_decals: bool,
    pub decal_offset: f64,
    pub use_anim: bool,
    pub anim_offset: f64,
    pub use_subsurf: bool,
    pub use_custom_props: bool,
    pub use_custom_props_enum_as_string: bool,
    pub ignore_leaf_bones: bool,
    pub force_connect_children: bool,
    pub automatic_bone_orientation: bool,
    pub primary_bone_axis: String,
    pub secondary_bone_axis: String,
    pub use_prepost_rot: bool,
    pub mtl_name_collision_mode: String,
}

impl Default for ImportOptions {
    fn default() -> Self {
        ImportOptions {
            use_manual_orientation: false,
            axis_forward: "-Z".into(),
            axis_up: "Y".into(),
            global_scale: 1.0,
            bake_space_transform: false,
            use_custom_normals: true,
            colors_type: "SRGB".into(),
            use_image_search: true,
            use_alpha_decals: false,
            decal_offset: 0.0,
            use_anim: true,
            anim_offset: 1.0,
            use_subsurf: false,
            use_custom_props: true,
            use_custom_props_enum_as_string: true,
            ignore_leaf_bones: false,
            force_connect_children: false,
            automatic_bone_orientation: false,
            primary_bone_axis: "Y".into(),
            secondary_bone_axis: "X".into(),
            use_prepost_rot: true,
            mtl_name_collision_mode: "MAKE_UNIQUE".into(),
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Result: the Blender data of the import
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq)]
pub enum ObData {
    Empty,
    Mesh(usize),
    Armature(usize),
    Camera,
    Light,
}

/// A Blender object after the import.
#[derive(Clone, Debug)]
pub struct BlObject {
    pub name: String,
    pub data: ObData,
    pub loc: V3,
    /// XYZ Euler (radians).
    pub rot: V3,
    pub scale: V3,
    pub parent: Option<usize>,
    /// Parent bone name (`parent_type` BONE).
    pub parent_bone: Option<String>,
    pub matrix_parent_inverse: M4,
    pub hide_viewport: bool,
    pub color: [f32; 3],
    /// The armature modifier object.
    pub armature: Option<usize>,
    pub custom: Map<String, Value>,
    /// FBX type of the model (`Mesh`, `Null`, `LimbNode`, `Camera`, `Light`, ...).
    pub fbx_type: String,
}

impl BlObject {
    pub fn matrix_basis(&self) -> M4 {
        object_to_mat4(self.loc, ObRot::Euler(self.rot, 1), self.scale)
    }
    /// `matrix_basis` setter (`BKE_object_apply_mat4(ob, mat, false, false)`).
    pub fn set_matrix_basis(&mut self, m: &M4) {
        let (l, r, s) = object_apply_mat4(m, 1, [0.0; 3]);
        self.loc = l;
        if let ObRot::Euler(e, _) = r {
            self.rot = e;
        }
        self.scale = s;
    }
}

/// An armature datablock: edit bones (head, tail, roll in armature space) and the pose.
#[derive(Clone, Debug, Default)]
pub struct BlArmature {
    pub name: String,
    pub bones: Vec<EditBone>,
    /// The pose channels after the import (one for each bone, quaternion mode).
    pub pose: Vec<BonePose>,
    pub custom: Vec<Map<String, Value>>,
}

/// A material: the Principled BSDF values of `blen_read_material` and its textures.
#[derive(Clone, Debug, Default)]
pub struct BlMaterial {
    pub name: String,
    pub base_color: [f64; 3],
    pub specular: f64,
    pub roughness: f64,
    pub alpha: f64,
    pub metallic: f64,
    pub normalmap_strength: f64,
    pub emission_strength: f64,
    pub emission_color: [f64; 3],
    /// (wrapper slot, image index): "base_color", "specular", "metallic", "alpha", "roughness",
    /// "normalmap", "emission_color", "emission_strength".
    pub textures: Vec<(String, usize)>,
}

#[derive(Clone, Debug, Default)]
pub struct BlImage {
    pub name: String,
    pub filepath: String,
    /// Packed or read bytes (None: the file is missing; Blender makes a placeholder).
    pub data: Option<Vec<u8>>,
}

/// The F-curves of one object or pose bone in an action: the same key frames for all channels.
#[derive(Clone, Debug)]
pub struct ChannelCurves {
    /// Pose bone name, or None for the object.
    pub bone: Option<String>,
    pub frames: Vec<f32>,
    pub loc: Vec<V3>,
    /// Quaternion (w, x, y, z) for pose bones, XYZ Euler (x, y, z, 0) for objects.
    pub rot: Vec<[f32; 4]>,
    pub scale: Vec<V3>,
}

/// Shape key value curves (`key_blocks["name"].value`).
#[derive(Clone, Debug)]
pub struct ShapeCurve {
    pub mesh: usize,
    pub key: String,
    pub frames: Vec<f32>,
    pub values: Vec<f32>,
}

#[derive(Clone, Debug)]
pub struct BlAction {
    pub name: String,
    /// The object of the action (`id_data`); None for a shape key action.
    pub object: Option<usize>,
    pub curves: Vec<ChannelCurves>,
    pub shape_curves: Vec<ShapeCurve>,
}

#[derive(Clone, Debug, Default)]
pub struct Imported {
    pub objects: Vec<BlObject>,
    pub meshes: Vec<TopoMesh>,
    /// Shape key values of each mesh (key name, value) after the import.
    pub shape_values: Vec<Vec<(String, f32)>>,
    pub armatures: Vec<BlArmature>,
    pub materials: Vec<BlMaterial>,
    pub images: Vec<BlImage>,
    pub actions: Vec<BlAction>,
    /// The first action of each object (`animation_data.action`).
    pub active_action: HashMap<usize, usize>,
    pub fps: i32,
    pub fps_base: f32,
    pub version: u32,
    pub warnings: Vec<String>,
}

// ---------------------------------------------------------------------------------------------
// Transform data
// ---------------------------------------------------------------------------------------------

/// `FBXTransformData`.
#[derive(Clone, Debug)]
pub struct TransformData {
    pub loc: [f64; 3],
    pub geom_loc: [f64; 3],
    pub rot: [f64; 3],
    pub rot_ofs: [f64; 3],
    pub rot_piv: [f64; 3],
    pub pre_rot: [f64; 3],
    pub pst_rot: [f64; 3],
    pub rot_ord: &'static str,
    pub geom_rot: [f64; 3],
    pub sca: [f64; 3],
    pub sca_ofs: [f64; 3],
    pub sca_piv: [f64; 3],
    pub geom_sca: [f64; 3],
}

fn v32(v: [f64; 3]) -> V3 {
    [v[0] as f32, v[1] as f32, v[2] as f32]
}

fn to_rot(rot: [f64; 3], ord: &str) -> M4 {
    euler_to_m4(deg_to_rad(rot), ord)
}

/// `blen_read_object_transform_preprocess`.
fn transform_preprocess(p: &Props, use_prepost_rot: bool) -> TransformData {
    let z = [0.0; 3];
    let one = [1.0; 3];
    let is_rot_act = p.boolean(b"RotationActive", false);
    let (pre_rot, pst_rot, rot_ord) = if is_rot_act {
        let (a, b) = if use_prepost_rot { (p.vec3(b"PreRotation", z), p.vec3(b"PostRotation", z)) } else { (z, z) };
        let ord = match p.integer(b"RotationOrder", 0) {
            0 => "XYZ",
            1 => "XZY",
            2 => "YZX",
            3 => "YXZ",
            4 => "ZXY",
            5 => "ZYX",
            _ => "XYZ",
        };
        (a, b, ord)
    } else {
        (z, z, "XYZ")
    };
    TransformData {
        loc: p.vec3(b"Lcl Translation", z),
        rot: p.vec3(b"Lcl Rotation", z),
        sca: p.vec3(b"Lcl Scaling", one),
        geom_loc: p.vec3(b"GeometricTranslation", z),
        geom_rot: p.vec3(b"GeometricRotation", z),
        geom_sca: p.vec3(b"GeometricScaling", one),
        rot_ofs: p.vec3(b"RotationOffset", z),
        rot_piv: p.vec3(b"RotationPivot", z),
        sca_ofs: p.vec3(b"ScalingOffset", z),
        sca_piv: p.vec3(b"ScalingPivot", z),
        pre_rot,
        pst_rot,
        rot_ord,
    }
}

/// `blen_read_object_transform_do`: (base @ geom, base, geom).
fn transform_do(t: &TransformData) -> (M4, M4, M4) {
    let lcl_translation = translation(v32(t.loc));
    let geom_loc = translation(v32(t.geom_loc));
    let lcl_rot = to_rot(t.rot, t.rot_ord); // @ rot_alt_mat (identity)
    let pre_rot = to_rot(t.pre_rot, "XYZ");
    let pst_rot = to_rot(t.pst_rot, "XYZ");
    let geom_rot = to_rot(t.geom_rot, "XYZ");
    let rot_ofs = translation(v32(t.rot_ofs));
    let rot_piv = translation(v32(t.rot_piv));
    let sca_ofs = translation(v32(t.sca_ofs));
    let sca_piv = translation(v32(t.sca_piv));
    let lcl_scale = scale3(v32(t.sca));
    let geom_scale = scale3(v32(t.geom_sca));
    let lcl_rot = mul(&lcl_rot, &M4_IDENT);
    let base = chain(&[
        &lcl_translation,
        &rot_ofs,
        &rot_piv,
        &pre_rot,
        &lcl_rot,
        &inverted_safe(&pst_rot),
        &inverted_safe(&rot_piv),
        &sca_ofs,
        &sca_piv,
        &lcl_scale,
        &inverted_safe(&sca_piv),
    ]);
    let geom = chain(&[&geom_loc, &geom_rot, &geom_scale]);
    (mul(&base, &geom), base, geom)
}

// ---------------------------------------------------------------------------------------------
// Helper nodes (FbxImportHelperNode)
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq)]
enum BlData {
    None,
    Mesh(usize),
    Camera,
    Light,
}

#[derive(Clone, Debug)]
struct HNode {
    fbx: Option<usize>,
    fbx_name: String,
    fbx_type: Option<Vec<u8>>,
    fbx_data_elem: Option<usize>,
    bl_data: BlData,
    bl_obj: Option<usize>,
    /// Bone index in the armature of `bl_obj`.
    bl_bone: Option<usize>,
    transform: Option<TransformData>,
    is_root: bool,
    is_bone: bool,
    is_armature: bool,
    armature: Option<usize>,
    has_bone_children: bool,
    is_leaf: bool,
    pre_matrix: Option<M4>,
    bind_matrix: Option<M4>,
    matrix: Option<M4>,
    matrix_as_parent: Option<M4>,
    matrix_geom: Option<M4>,
    post_matrix: Option<M4>,
    bone_child_matrix: Option<M4>,
    anim_compensation_matrix: Option<M4>,
    meshes: Option<Vec<usize>>,
    clusters: Vec<(usize, Vec<usize>)>,
    armature_setup: Vec<(usize, (M4, Option<M4>))>,
    parent: Option<usize>,
    children: Vec<usize>,
}

impl HNode {
    fn new(fbx: Option<(usize, &Elem)>, bl_data: BlData, transform: Option<TransformData>, is_bone: bool) -> HNode {
        let (m, mp, mg) = match &transform {
            Some(t) => {
                let (a, b, c) = transform_do(t);
                (Some(a), Some(b), Some(c))
            }
            None => (None, None, None),
        };
        HNode {
            fbx: fbx.map(|f| f.0),
            fbx_name: fbx.map(|f| elem_name(f.1)).unwrap_or_else(|| "Unknown".into()),
            fbx_type: fbx.map(|f| elem_kind(f.1).to_vec()),
            fbx_data_elem: None,
            bl_data,
            bl_obj: None,
            bl_bone: None,
            transform,
            is_root: false,
            is_bone,
            is_armature: false,
            armature: None,
            has_bone_children: false,
            is_leaf: false,
            pre_matrix: None,
            bind_matrix: None,
            matrix: m,
            matrix_as_parent: mp,
            matrix_geom: mg,
            post_matrix: None,
            bone_child_matrix: None,
            anim_compensation_matrix: None,
            meshes: None,
            clusters: Vec::new(),
            armature_setup: Vec::new(),
            parent: None,
            children: Vec::new(),
        }
    }
    fn ignore(&self) -> bool {
        self.is_leaf
    }
    fn type_is(&self, t: &[&[u8]]) -> bool {
        self.fbx_type.as_deref().map(|x| t.contains(&x)).unwrap_or(false)
    }
}

struct Tree {
    n: Vec<HNode>,
}

impl Tree {
    fn set_parent(&mut self, c: usize, p: Option<usize>) {
        if let Some(old) = self.n[c].parent {
            self.n[old].children.retain(|&x| x != c);
        }
        self.n[c].parent = p;
        if let Some(p) = p {
            self.n[p].children.push(c);
        }
    }

    fn get_matrix(&self, i: usize) -> M4 {
        let h = &self.n[i];
        let mut m = h.matrix.unwrap_or(M4_IDENT);
        if let Some(p) = &h.pre_matrix {
            m = mul(p, &m);
        }
        if let Some(p) = &h.post_matrix {
            m = mul(&m, p);
        }
        m
    }

    fn get_bind_matrix(&self, i: usize) -> M4 {
        let h = &self.n[i];
        let mut m = h.bind_matrix.unwrap_or(M4_IDENT);
        if let Some(p) = &h.pre_matrix {
            m = mul(p, &m);
        }
        if let Some(p) = &h.post_matrix {
            m = mul(&m, p);
        }
        m
    }

    fn get_world_matrix_as_parent(&self, i: usize) -> M4 {
        let mut m = match self.n[i].parent {
            Some(p) => self.get_world_matrix_as_parent(p),
            None => M4_IDENT,
        };
        if let Some(mp) = &self.n[i].matrix_as_parent {
            m = mul(&m, mp);
        }
        m
    }

    fn get_world_matrix(&self, i: usize) -> M4 {
        let mut m = match self.n[i].parent {
            Some(p) => self.get_world_matrix_as_parent(p),
            None => M4_IDENT,
        };
        if let Some(mm) = &self.n[i].matrix {
            m = mul(&m, mm);
        }
        m
    }

    fn mark_leaf_bones(&mut self, i: usize) {
        if self.n[i].is_bone && self.n[i].children.len() == 1 {
            let c = self.n[i].children[0];
            if self.n[c].is_bone && self.n[c].children.is_empty() {
                self.n[c].is_leaf = true;
            }
        }
        for c in self.n[i].children.clone() {
            self.mark_leaf_bones(c);
        }
    }

    fn do_bake_transform(&self, i: usize, s: &Settings) -> bool {
        let h = &self.n[i];
        s.bake_space_transform && h.type_is(&[b"Mesh", b"Null"]) && !h.is_armature && !h.is_bone
    }

    fn find_correction_matrix(&mut self, i: usize, s: &Settings, parent_correction_inv: Option<M4>) -> R<()> {
        if let Some(p) = self.n[i].parent {
            if self.n[p].is_root || self.do_bake_transform(p, s) {
                self.n[i].pre_matrix = Some(s.global_matrix);
            }
        }
        if let Some(pci) = &parent_correction_inv {
            let pm = self.n[i].pre_matrix.unwrap_or(M4_IDENT);
            self.n[i].pre_matrix = Some(mul(pci, &pm));
        }
        let mut correction: Option<M4> = None;
        if self.n[i].is_bone {
            if s.automatic_bone_orientation {
                let bone_children: Vec<usize> = self.n[i].children.iter().copied().filter(|&c| self.n[c].is_bone).collect();
                if bone_children.is_empty() {
                    if let Some(p) = self.n[i].parent {
                        if self.n[p].is_bone {
                            correction = parent_correction_inv.and_then(|m| inverted(&m));
                        }
                    }
                } else {
                    let pick = |vec: V3| -> V3 {
                        let mut a = [0.0, 0.0, if vec[2] >= 0.0 { 1.0 } else { -1.0 }];
                        if vec[0].abs() > vec[1].abs() {
                            if vec[0].abs() > vec[2].abs() {
                                a = [if vec[0] >= 0.0 { 1.0 } else { -1.0 }, 0.0, 0.0];
                            }
                        } else if vec[1].abs() > vec[2].abs() {
                            a = [0.0, if vec[1] >= 0.0 { 1.0 } else { -1.0 }, 0.0];
                        }
                        a
                    };
                    let mut best_axis: V3 = [1.0, 0.0, 0.0];
                    if bone_children.len() == 1 {
                        best_axis = pick(to_translation(&self.get_bind_matrix(bone_children[0])));
                    } else {
                        let locs: Vec<V3> = bone_children
                            .iter()
                            .map(|&c| to_translation(&self.get_bind_matrix(c)))
                            .filter(|l| py_length(*l) > 0.0)
                            .map(hcsmith_core::armature::amath::py_normalized)
                            .collect();
                        let mut best_angle = -1.0f64;
                        for vec in &locs {
                            let test = pick(*vec);
                            let mut max_angle = 1.0f64;
                            for l in &locs {
                                // Vector.dot: double sum of float products.
                                let d = test[0] as f64 * l[0] as f64 + test[1] as f64 * l[1] as f64 + test[2] as f64 * l[2] as f64;
                                max_angle = max_angle.min(d);
                            }
                            if best_angle < max_angle {
                                best_angle = max_angle;
                                best_axis = test;
                            }
                        }
                    }
                    let mut to_up = if best_axis[2] >= 0.0 { "Z" } else { "-Z" };
                    if best_axis[0].abs() > best_axis[1].abs() {
                        if best_axis[0].abs() > best_axis[2].abs() {
                            to_up = if best_axis[0] >= 0.0 { "X" } else { "-X" };
                        }
                    } else if best_axis[1].abs() > best_axis[2].abs() {
                        to_up = if best_axis[1] >= 0.0 { "Y" } else { "-Y" };
                    }
                    let to_forward = if to_up != "X" && to_up != "-X" { "X" } else { "Y" };
                    if (to_up, to_forward) != ("Y", "X") {
                        correction = Some(axis_conversion4("X", "Y", to_forward, to_up)?);
                    }
                }
            } else {
                correction = s.bone_correction_matrix;
            }
        } else if self.n[i].type_is(&[b"Camera"]) {
            correction = Some(s.mat_convert_camera);
        } else if self.n[i].type_is(&[b"Light"]) {
            correction = Some(s.mat_convert_light);
        }
        self.n[i].post_matrix = correction;
        if self.do_bake_transform(i, s) {
            let pm = self.n[i].post_matrix.unwrap_or(M4_IDENT);
            self.n[i].post_matrix = Some(mul(&s.global_matrix_inv, &pm));
        }
        let cinv = correction.map(|c| inverted_safe(&c));
        for c in self.n[i].children.clone() {
            self.find_correction_matrix(c, s, cinv)?;
        }
        Ok(())
    }

    fn find_armature_bones(&mut self, i: usize, arm: usize) {
        for c in self.n[i].children.clone() {
            if self.n[c].is_bone {
                self.n[c].armature = Some(arm);
                self.find_armature_bones(c, arm);
            }
        }
    }

    fn find_armatures(&mut self, i: usize) {
        let needs = self.n[i].children.iter().any(|&c| self.n[c].is_bone);
        if needs {
            let arm = if self.n[i].type_is(&[b"Null", b"Root"]) {
                self.n[i].is_armature = true;
                i
            } else {
                let mut a = HNode::new(None, BlData::None, None, false);
                a.fbx_name = "Armature".into();
                a.is_armature = true;
                self.n.push(a);
                let a = self.n.len() - 1;
                for c in self.n[i].children.clone() {
                    if self.n[c].is_bone {
                        self.set_parent(c, Some(a));
                    }
                }
                self.set_parent(a, Some(i));
                a
            };
            self.find_armature_bones(arm, arm);
        }
        for c in self.n[i].children.clone() {
            if self.n[c].is_armature || self.n[c].is_bone {
                continue;
            }
            self.find_armatures(c);
        }
    }

    fn find_bone_children(&mut self, i: usize) -> bool {
        let mut has = false;
        for c in self.n[i].children.clone() {
            has |= self.find_bone_children(c);
        }
        self.n[i].has_bone_children = has;
        self.n[i].is_bone || has
    }

    fn find_fake_bones(&mut self, i: usize, in_armature: bool, objs: &[(i64, &Elem)]) {
        let mut in_arm = in_armature;
        if in_arm && !self.n[i].is_bone && self.n[i].has_bone_children {
            self.n[i].is_bone = true;
            if !self.n[i].type_is(&[b"Null", b"Root"]) {
                let fbx = self.n[i].fbx.map(|f| (f, objs[f].1));
                let node = HNode::new(fbx, self.n[i].bl_data.clone(), None, false);
                self.n.push(node);
                let node = self.n.len() - 1;
                self.n[i].fbx = None;
                self.n[i].bl_data = BlData::None;
                for c in self.n[i].children.clone() {
                    if self.n[c].is_bone || self.n[c].has_bone_children {
                        continue;
                    }
                    self.set_parent(c, Some(node));
                }
                self.set_parent(node, Some(i));
            }
        }
        if self.n[i].is_armature {
            in_arm = true;
        }
        for c in self.n[i].children.clone() {
            self.find_fake_bones(c, in_arm, objs);
        }
    }

    fn make_bind_pose_local(&mut self, i: usize, parent_matrix: Option<M4>) {
        let pm = parent_matrix.unwrap_or(M4_IDENT);
        let bind = match self.n[i].bind_matrix {
            Some(b) => Some(mul(&inverted_safe(&pm), &b)),
            None => self.n[i].matrix,
        };
        self.n[i].bind_matrix = bind;
        let pm = match bind {
            Some(b) => mul(&pm, &b),
            None => pm,
        };
        for c in self.n[i].children.clone() {
            self.make_bind_pose_local(c, Some(pm));
        }
    }

    fn collect_skeleton_meshes(&self, i: usize, meshes: &mut Vec<usize>) {
        for (_, m) in &self.n[i].clusters {
            for &x in m {
                if !meshes.contains(&x) {
                    meshes.push(x);
                }
            }
        }
        for &c in &self.n[i].children {
            if self.n[c].meshes.as_ref().map(|m| m.is_empty()).unwrap_or(true) {
                self.collect_skeleton_meshes(c, meshes);
            }
        }
    }

    fn collect_armature_meshes(&mut self, i: usize) {
        if self.n[i].is_armature {
            let inv = inverted_safe(&self.get_world_matrix(i));
            let mut meshes = Vec::new();
            for c in self.n[i].children.clone() {
                self.collect_armature_meshes(c);
                if self.n[c].meshes.as_ref().map(|m| m.is_empty()).unwrap_or(true) {
                    self.collect_skeleton_meshes(c, &mut meshes);
                }
            }
            for &m in &meshes {
                let old = self.n[m].matrix.unwrap_or(M4_IDENT);
                let nm = mul(&inv, &self.get_world_matrix(m));
                self.n[m].matrix = Some(nm);
                self.n[m].anim_compensation_matrix = Some(mul(&inverted_safe(&old), &nm));
                self.set_parent(m, Some(i));
            }
            self.n[i].meshes = Some(meshes);
        } else {
            for c in self.n[i].children.clone() {
                self.collect_armature_meshes(c);
            }
        }
    }
}

/// `FBXImportSettings` (the parts the port uses).
struct Settings {
    global_matrix: M4,
    global_matrix_inv: M4,
    bake_space_transform: bool,
    bone_correction_matrix: Option<M4>,
    automatic_bone_orientation: bool,
    force_connect_children: bool,
    mat_convert_camera: M4,
    mat_convert_light: M4,
    use_custom_props: bool,
    enum_as_string: bool,
}

/// `similar_values_iter` (e = 1e-6), on float vectors read as Python floats.
fn similar_values_iter(a: V3, b: V3) -> bool {
    if a == b {
        return true;
    }
    for k in 0..3 {
        let (x, y) = (a[k] as f64, b[k] as f64);
        if x != y && (x - y).abs() / x.abs().max(y.abs()) > 1e-6 {
            return false;
        }
    }
    true
}

/// `ED_armature_ebone_unique_name`.
fn unique_bone_name(bones: &[EditBone], want: &str) -> String {
    let used: Vec<String> = bones.iter().map(|b| b.name.clone()).collect();
    unique_in(&used, want)
}

struct Builder<'a> {
    objs: &'a [(i64, &'a Elem)],
    tmpl_model: Option<&'a Elem>,
    s: &'a Settings,
    out: Imported,
    t: Tree,
    /// Mesh index of each `BlData::Mesh`.
    used_object_names: Vec<String>,
}

impl<'a> Builder<'a> {
    fn new_object(&mut self, name: &str, data: ObData) -> usize {
        let n = unique_id(&self.used_object_names, name, "Object");
        self.used_object_names.push(n.clone());
        self.out.objects.push(BlObject {
            name: n,
            data,
            loc: [0.0; 3],
            rot: [0.0; 3],
            scale: [1.0; 3],
            parent: None,
            parent_bone: None,
            matrix_parent_inverse: M4_IDENT,
            hide_viewport: false,
            color: [1.0; 3],
            armature: None,
            custom: Map::new(),
            fbx_type: String::new(),
        });
        self.out.objects.len() - 1
    }

    /// `build_skeleton`: returns the bone index.
    fn build_skeleton(&mut self, i: usize, arm: usize, parent_matrix: M4, parent_bone_size: f64) -> usize {
        let a = match self.out.objects[self.t.n[arm].bl_obj.unwrap()].data {
            ObData::Armature(a) => a,
            _ => unreachable!(),
        };
        let name = unique_bone_name(&self.out.armatures[a].bones, &self.t.n[i].fbx_name);
        let mut eb = EditBone::new(&name);
        eb.head = [0.0; 3];
        eb.tail = [0.0; 3];
        let custom = match (self.s.use_custom_props, self.t.n[i].fbx_data_elem) {
            (true, Some(d)) => custom_properties(self.objs[d].1, self.s.enum_as_string),
            _ => Map::new(),
        };
        self.out.armatures[a].bones.push(eb);
        self.out.armatures[a].custom.push(custom);
        let bi = self.out.armatures[a].bones.len() - 1;
        self.t.n[i].bl_obj = self.t.n[arm].bl_obj;
        self.t.n[i].bl_bone = Some(bi);
        let mut bone_size = 0.0f64;
        let mut count = 0;
        for &c in &self.t.n[i].children {
            if self.t.n[c].is_bone {
                bone_size += py_length(to_translation(&self.t.get_bind_matrix(c)));
                count += 1;
            }
        }
        if count > 0 {
            bone_size /= count as f64;
        } else {
            bone_size = parent_bone_size;
        }
        let bone_tail: V3 = [0.0, (1.0f64 * 0.01f64.max(bone_size)) as f32, 0.0];
        self.out.armatures[a].bones[bi].tail = bone_tail;
        let bone_matrix = mul(&parent_matrix, &normalized(&self.t.get_bind_matrix(i)));
        ebone_from_mat4(&mut self.out.armatures[a].bones[bi], &bone_matrix);
        let force = self.s.force_connect_children;
        // connect_ctx: None = connected (no more), Some(None) = ..., Some(Some(..)) = list.
        enum Ctx {
            Start,
            Done,
            List(V3, u32, Vec<Option<usize>>),
        }
        let mut ctx = Ctx::Start;
        let child_connect = |bones: &mut Vec<EditBone>, ctx: &mut Ctx, par: usize, child: Option<usize>, head: Option<V3>| {
            let child_head = match child {
                Some(c) => {
                    bones[c].parent = Some(par);
                    bones[c].head
                }
                None => head.unwrap(),
            };
            if similar_values_iter(bones[par].tail, child_head) {
                if let Some(c) = child {
                    // rna_EditBone_connected_set: the head moves to the parent tail.
                    bones[c].use_connect = true;
                    bones[c].head = bones[par].tail;
                }
                *ctx = Ctx::Done;
            } else if force && !matches!(ctx, Ctx::Done) {
                match ctx {
                    Ctx::Start => *ctx = Ctx::List(child_head, 1, vec![child]),
                    Ctx::List(sum, n, list) => {
                        *sum = [sum[0] + child_head[0], sum[1] + child_head[1], sum[2] + child_head[2]];
                        *n += 1;
                        list.push(child);
                    }
                    Ctx::Done => {}
                }
            }
        };
        for c in self.t.n[i].children.clone() {
            if self.t.n[c].is_leaf && force {
                let h = to_translation(&mul(&bone_matrix, &normalized(&self.t.get_bind_matrix(c))));
                child_connect(&mut self.out.armatures[a].bones, &mut ctx, bi, None, Some(h));
            } else if self.t.n[c].is_bone && !self.t.n[c].ignore() {
                let cb = self.build_skeleton(c, arm, bone_matrix, bone_size);
                child_connect(&mut self.out.armatures[a].bones, &mut ctx, bi, Some(cb), None);
            }
        }
        // child_connect_finalize.
        if force {
            if let Ctx::List(sum, n, list) = &ctx {
                let bones = &mut self.out.armatures[a].bones;
                // Vector /= int: multiply by the float reciprocal.
                let rn = 1.0f32 / *n as f32;
                let par_tail = [sum[0] * rn, sum[1] * rn, sum[2] * rn];
                let head = bones[bi].head;
                let d = [par_tail[0] - head[0], par_tail[1] - head[1], par_tail[2] - head[2]];
                if py_length(d) < 1e-2 {
                    let v = hcsmith_core::armature::amath::py_normalized([bones[bi].tail[0] - head[0], bones[bi].tail[1] - head[1], bones[bi].tail[2] - head[2]]);
                    bones[bi].tail = [head[0] + v[0] * 0.01, head[1] + v[1] * 0.01, head[2] + v[2] * 0.01];
                } else {
                    bones[bi].tail = par_tail;
                }
                for c in list.iter().flatten() {
                    if similar_values_iter(par_tail, bones[*c].head) {
                        bones[*c].use_connect = true;
                        bones[*c].head = bones[bi].tail;
                    }
                }
            }
        }
        if force {
            let b = &self.out.armatures[a].bones[bi];
            let bmat = hcsmith_core::armature::bone::ebone_to_mat4(&self.out.armatures[a].bones, bi);
            let head_to_origin = inverted_safe(&bmat);
            let tail_to_head = translation([b.head[0] - b.tail[0], b.head[1] - b.tail[1], b.head[2] - b.tail[2]]);
            self.t.n[i].bone_child_matrix = Some(chain(&[&head_to_origin, &tail_to_head, &bone_matrix]));
        } else {
            self.t.n[i].bone_child_matrix = Some(translation([-bone_tail[0], -bone_tail[1], -bone_tail[2]]));
        }
        bi
    }

    /// `build_node_obj`.
    fn build_node_obj(&mut self, i: usize) -> Option<usize> {
        if let Some(o) = self.t.n[i].bl_obj {
            return Some(o);
        }
        let f = self.t.n[i].fbx?;
        if self.t.n[i].is_bone {
            return None;
        }
        let data = match self.t.n[i].bl_data {
            BlData::None => ObData::Empty,
            BlData::Mesh(m) => ObData::Mesh(m),
            BlData::Camera => ObData::Camera,
            BlData::Light => ObData::Light,
        };
        let name = self.t.n[i].fbx_name.clone();
        let o = self.new_object(&name, data);
        self.t.n[i].bl_obj = Some(o);
        let p = Props::new(Some(self.objs[f].1), self.tmpl_model);
        let c = p.vec3(b"Color", [0.8, 0.8, 0.8]);
        let m = self.t.get_matrix(i);
        let ob = &mut self.out.objects[o];
        ob.color = [c[0] as f32, c[1] as f32, c[2] as f32];
        ob.hide_viewport = p.visibility(b"Visibility", 1.0) == 0.0;
        ob.set_matrix_basis(&m);
        ob.fbx_type = String::from_utf8_lossy(self.t.n[i].fbx_type.as_deref().unwrap_or(b"")).into_owned();
        if self.s.use_custom_props {
            ob.custom = custom_properties(self.objs[f].1, self.s.enum_as_string);
        }
        Some(o)
    }

    fn build_skeleton_children(&mut self, i: usize) -> Option<usize> {
        if self.t.n[i].is_bone {
            for c in self.t.n[i].children.clone() {
                if self.t.n[c].ignore() {
                    continue;
                }
                self.build_skeleton_children(c);
            }
            None
        } else {
            let o = self.build_node_obj(i)?;
            for c in self.t.n[i].children.clone() {
                if self.t.n[c].ignore() {
                    continue;
                }
                self.build_skeleton_children(c);
            }
            Some(o)
        }
    }

    fn link_skeleton_children(&mut self, i: usize) -> Option<usize> {
        if self.t.n[i].is_bone {
            for c in self.t.n[i].children.clone() {
                if self.t.n[c].ignore() {
                    continue;
                }
                if let Some(co) = self.t.n[c].bl_obj {
                    if Some(co) != self.t.n[i].bl_obj {
                        let arm_obj = self.t.n[i].bl_obj.unwrap();
                        let a = match self.out.objects[arm_obj].data {
                            ObData::Armature(a) => a,
                            _ => unreachable!(),
                        };
                        let bname = self.out.armatures[a].bones[self.t.n[i].bl_bone.unwrap()].name.clone();
                        let bcm = self.t.n[i].bone_child_matrix.unwrap_or(M4_IDENT);
                        self.t.n[c].pre_matrix = Some(match self.t.n[c].pre_matrix {
                            Some(p) => mul(&bcm, &p),
                            None => bcm,
                        });
                        let m = self.t.get_matrix(c);
                        let ob = &mut self.out.objects[co];
                        ob.parent = Some(arm_obj);
                        ob.parent_bone = Some(bname);
                        ob.matrix_parent_inverse = M4_IDENT;
                        ob.set_matrix_basis(&m);
                    }
                }
                self.link_skeleton_children(c);
            }
            None
        } else {
            let o = self.t.n[i].bl_obj;
            for c in self.t.n[i].children.clone() {
                if self.t.n[c].ignore() {
                    continue;
                }
                if let Some(co) = self.link_skeleton_children(c) {
                    self.out.objects[co].parent = o;
                }
            }
            o
        }
    }

    fn set_pose_matrix(&mut self, i: usize, a: usize) {
        let bi = self.t.n[i].bl_bone.unwrap();
        let m = mul(&inverted_safe(&self.t.get_bind_matrix(i)), &self.t.get_matrix(i));
        let p = pchan_apply_mat4(&m, &BonePose::default(), false);
        let arm = &mut self.out.armatures[a];
        if arm.pose.len() <= bi {
            arm.pose.resize(bi + 1, BonePose::default());
        }
        arm.pose[bi] = p;
        if self.s.use_custom_props {
            if let Some(f) = self.t.n[i].fbx {
                let c = custom_properties(self.objs[f].1, self.s.enum_as_string);
                for (k, v) in c {
                    arm.custom[bi].insert(k, v);
                }
            }
        }
        for c in self.t.n[i].children.clone() {
            if self.t.n[c].ignore() {
                continue;
            }
            if self.t.n[c].is_bone {
                self.set_pose_matrix(c, a);
            }
        }
    }

    fn build_hierarchy(&mut self, i: usize) -> Option<usize> {
        if self.t.n[i].is_armature {
            let name = self.t.n[i].fbx_name.clone();
            let used: Vec<String> = self.out.armatures.iter().map(|a| a.name.clone()).collect();
            let aname = unique_id(&used, &name, "Armature");
            self.out.armatures.push(BlArmature { name: aname, ..Default::default() });
            let a = self.out.armatures.len() - 1;
            let o = self.new_object(&name, ObData::Armature(a));
            self.t.n[i].bl_obj = Some(o);
            let m = self.t.get_matrix(i);
            self.out.objects[o].set_matrix_basis(&m);
            self.out.objects[o].fbx_type = String::from_utf8_lossy(self.t.n[i].fbx_type.as_deref().unwrap_or(b"")).into_owned();
            if let (Some(f), true) = (self.t.n[i].fbx, self.s.use_custom_props) {
                self.out.objects[o].custom = custom_properties(self.objs[f].1, self.s.enum_as_string);
            }
            for c in self.t.n[i].children.clone() {
                if self.t.n[c].ignore() {
                    continue;
                }
                if self.t.n[c].is_bone {
                    self.build_skeleton(c, i, M4_IDENT, 1.0);
                }
            }
            // mode_set OBJECT: ED_armature_from_edit (done when the armature is read back).
            let nb = self.out.armatures[a].bones.len();
            self.out.armatures[a].pose = vec![BonePose::default(); nb];
            for c in self.t.n[i].children.clone() {
                if self.t.n[c].ignore() {
                    continue;
                }
                if self.t.n[c].is_bone {
                    self.set_pose_matrix(c, a);
                }
            }
            for c in self.t.n[i].children.clone() {
                if self.t.n[c].ignore() {
                    continue;
                }
                self.build_skeleton_children(c);
            }
            Some(o)
        } else if self.t.n[i].fbx.is_some() && !self.t.n[i].is_bone {
            let o = self.build_node_obj(i);
            for c in self.t.n[i].children.clone() {
                self.build_hierarchy(c);
            }
            o
        } else {
            for c in self.t.n[i].children.clone() {
                self.build_hierarchy(c);
            }
            None
        }
    }

    fn add_vgroup(&mut self, indices: &[i64], weights: &[f64], name: &str, meshes: &[usize]) {
        if indices.is_empty() {
            return;
        }
        for &mn in meshes {
            let Some(o) = self.t.n[mn].bl_obj else { continue };
            let ObData::Mesh(mi) = self.out.objects[o].data else { continue };
            let m = &mut self.out.meshes[mi];
            let g = match m.vertex_groups.iter().position(|x| x == name) {
                Some(g) => g,
                None => {
                    m.vertex_groups.push(name.to_string());
                    m.vertex_groups.len() - 1
                }
            } as u32;
            if m.dverts.len() != m.positions.len() {
                m.dverts = vec![Vec::new(); m.positions.len()];
            }
            for (&vi, &w) in indices.iter().zip(weights) {
                if vi < 0 || vi as usize >= m.dverts.len() {
                    continue;
                }
                let w = w as f32;
                let dv = &mut m.dverts[vi as usize];
                match dv.iter_mut().find(|x| x.0 == g) {
                    Some(x) => x.1 = w,
                    None => dv.push((g, w)),
                }
            }
        }
    }

    fn cluster_iw(&self, c: usize) -> (Vec<i64>, Vec<f64>) {
        let e = self.objs[c].1;
        (e.child_prop0(b"Indexes").and_then(Prop::i64_array).unwrap_or_default(), e.child_prop0(b"Weights").and_then(Prop::f64_array).unwrap_or_default())
    }

    fn bone_name(&self, i: usize) -> String {
        let o = self.t.n[i].bl_obj.unwrap();
        let ObData::Armature(a) = self.out.objects[o].data else { unreachable!() };
        self.out.armatures[a].bones[self.t.n[i].bl_bone.unwrap()].name.clone()
    }

    fn set_bone_weights(&mut self, i: usize) {
        let ignored: Vec<usize> = self.t.n[i].children.iter().copied().filter(|&c| self.t.n[c].is_bone && self.t.n[c].ignore() && !self.t.n[c].clusters.is_empty()).collect();
        let name = self.bone_name(i);
        if !ignored.is_empty() {
            for (cl, meshes) in self.t.n[i].clusters.clone() {
                let mut combined: Vec<(i64, Vec<f64>)> = Vec::new();
                let mut merge = |iw: (Vec<i64>, Vec<f64>)| {
                    for (ix, w) in iw.0.into_iter().zip(iw.1) {
                        match combined.iter_mut().find(|x| x.0 == ix) {
                            Some(x) => x.1.push(w),
                            None => combined.push((ix, vec![w])),
                        }
                    }
                };
                merge(self.cluster_iw(cl));
                for &c in &ignored {
                    for (ccl, cmeshes) in &self.t.n[c].clusters {
                        if meshes.iter().any(|m| cmeshes.contains(m)) {
                            merge(self.cluster_iw(*ccl));
                        }
                    }
                }
                let idx: Vec<i64> = combined.iter().map(|x| x.0).collect();
                let ws: Vec<f64> = combined.iter().map(|x| if x.1.len() > 1 { x.1.iter().sum() } else { x.1[0] }).collect();
                self.add_vgroup(&idx, &ws, &name, &meshes);
            }
            let all: Vec<usize> = self.t.n[i].clusters.iter().flat_map(|(_, m)| m.iter().copied()).collect();
            for &c in &ignored {
                for (ccl, cmeshes) in self.t.n[c].clusters.clone() {
                    if !cmeshes.iter().any(|m| all.contains(m)) {
                        let (ix, w) = self.cluster_iw(ccl);
                        self.add_vgroup(&ix, &w, &name, &cmeshes);
                    }
                }
            }
        } else {
            for (cl, meshes) in self.t.n[i].clusters.clone() {
                let (ix, w) = self.cluster_iw(cl);
                self.add_vgroup(&ix, &w, &name, &meshes);
            }
        }
        for c in self.t.n[i].children.clone() {
            if self.t.n[c].is_bone && !self.t.n[c].ignore() {
                self.set_bone_weights(c);
            }
        }
    }

    fn link_hierarchy(&mut self, i: usize) -> Option<usize> {
        if self.t.n[i].is_armature {
            let arm = self.t.n[i].bl_obj.unwrap();
            for c in self.t.n[i].children.clone() {
                if self.t.n[c].ignore() {
                    continue;
                }
                if let Some(co) = self.link_skeleton_children(c) {
                    self.out.objects[co].parent = Some(arm);
                }
            }
            if let Some(meshes) = self.t.n[i].meshes.clone() {
                for mn in meshes {
                    let Some(&(_, (mmat, amat))) = self.t.n[mn].armature_setup.iter().find(|x| x.0 == i) else { continue };
                    let Some(me_obj) = self.t.n[mn].bl_obj else { continue };
                    let amat = amat.or(self.t.n[i].bind_matrix);
                    let mut amat = mul(&self.s.global_matrix, &amat.unwrap_or(M4_IDENT));
                    if let Some(g) = &self.t.n[i].matrix_geom {
                        amat = mul(&amat, g);
                    }
                    let mut mmat = mul(&self.s.global_matrix, &mmat);
                    if let Some(g) = &self.t.n[mn].matrix_geom {
                        mmat = mul(&mmat, g);
                    }
                    let basis = self.out.objects[me_obj].matrix_basis();
                    let mpi = chain(&[&inverted_safe(&amat), &mmat, &inverted_safe(&basis)]);
                    self.out.objects[me_obj].matrix_parent_inverse = mpi;
                    self.out.objects[me_obj].armature = Some(arm);
                }
            }
            for c in self.t.n[i].children.clone() {
                if self.t.n[c].ignore() {
                    continue;
                }
                if self.t.n[c].is_bone {
                    self.set_bone_weights(c);
                }
            }
            Some(arm)
        } else if let Some(o) = self.t.n[i].bl_obj {
            for c in self.t.n[i].children.clone() {
                if let Some(co) = self.link_hierarchy(c) {
                    self.out.objects[co].parent = Some(o);
                }
            }
            Some(o)
        } else {
            for c in self.t.n[i].children.clone() {
                self.link_hierarchy(c);
            }
            None
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Animation curves
// ---------------------------------------------------------------------------------------------

/// `blen_read_animation_curve` (with `blen_read_invalid_animation_curve` for times that do not
/// increase).
fn read_curve(c: &Elem) -> (Vec<i64>, Vec<f64>) {
    let times = c.child_prop0(b"KeyTime").and_then(Prop::i64_array).unwrap_or_default();
    let values = c.child_prop0(b"KeyValueFloat").and_then(Prop::f64_array).unwrap_or_default();
    let n = times.len().min(values.len());
    let (times, values) = (times[..n].to_vec(), values[..n].to_vec());
    if times.windows(2).all(|w| w[1] > w[0]) {
        return (times, values);
    }
    let mut sorted: Vec<i64> = times.clone();
    sorted.sort_unstable();
    sorted.dedup();
    let mut idx: i64 = 0;
    let mut indices = Vec::with_capacity(sorted.len());
    for &t in &sorted {
        if idx >= 0 && times[idx as usize] < t {
            idx += 1;
            if idx as usize >= times.len() {
                idx = -1;
            }
        }
        indices.push(idx);
    }
    let at = |k: i64| -> usize { if k < 0 { (times.len() as i64 + k) as usize } else { k as usize } };
    let mut out_t = Vec::new();
    let mut out_v = Vec::new();
    for (j, &k) in indices.iter().enumerate() {
        let it = times[at(k)];
        let iv = values[at(k)];
        let v = if k <= 0 && j < indices.iter().position(|&x| x > 0).unwrap_or(indices.len()) {
            iv
        } else {
            let pt = times[at(k - 1)];
            let pv = values[at(k - 1)];
            let ifac = (sorted[j] - pt) as f64 / (it - pt) as f64;
            (iv - pv) * ifac + pv
        };
        if it >= sorted[j] {
            out_t.push(sorted[j]);
            out_v.push(v);
        }
    }
    (out_t, out_v)
}

/// `np.interp(x, xp, fp, left=left)` (right = the last value).
fn interp(x: f64, xp: &[f64], fp: &[f64], left: f64) -> f64 {
    if xp.is_empty() {
        return left;
    }
    if x < xp[0] {
        return left;
    }
    if x > xp[xp.len() - 1] {
        return fp[fp.len() - 1];
    }
    let j = match xp.binary_search_by(|p| p.partial_cmp(&x).unwrap()) {
        Ok(j) => return fp[j],
        Err(j) => j,
    };
    let (x0, x1, y0, y1) = (xp[j - 1], xp[j], fp[j - 1], fp[j]);
    let slope = (y1 - y0) / (x1 - x0);
    slope * (x - x0) + y0
}

/// `_combine_curve_keyframe_times`.
/// The third value is true for each array that is still the float32 `KeyValueFloat` array (no
/// `np.interp`, which gives float64): `np.deg2rad` then calculates in float32.
fn combine_times(curves: &[(Vec<i64>, Vec<f64>)], initial: &[f64]) -> (Vec<i64>, Vec<Vec<f64>>, Vec<bool>) {
    if curves.len() == 1 {
        return (curves[0].0.clone(), vec![curves[0].1.clone()], vec![true]);
    }
    let mut all: Vec<i64> = curves.iter().flat_map(|c| c.0.iter().copied()).collect();
    all.sort_unstable();
    all.dedup();
    let mut is_f32 = Vec::with_capacity(curves.len());
    let vals = curves
        .iter()
        .zip(initial)
        .map(|((t, v), &init)| {
            if all.len() == t.len() {
                is_f32.push(true);
                v.clone()
            } else {
                is_f32.push(false);
                let xp: Vec<f64> = t.iter().map(|&x| x as f64).collect();
                all.iter().map(|&x| interp(x as f64, &xp, v, init)).collect()
            }
        })
        .collect();
    (all, vals, is_f32)
}

// ---------------------------------------------------------------------------------------------
// load
// ---------------------------------------------------------------------------------------------

fn unit(b: &[u8]) -> String {
    String::from_utf8_lossy(b).into_owned()
}

/// `import_fbx.load`.
pub fn load(path: &Path, opt: &ImportOptions) -> R<Imported> {
    let (root, version) = parse_file(path)?;
    if version < 7100 {
        return Err(format!("Version {version} unsupported, must be 7100 or later"));
    }
    let basedir = path.parent().map(Path::to_path_buf).unwrap_or_default();
    let mut warnings = Vec::new();
    let fbx_settings = root.find(b"GlobalSettings");
    let fbx_settings_props = fbx_settings.and_then(|s| s.find(b"Properties70"));
    if fbx_settings_props.is_none() {
        return Err(format!("No 'GlobalSettings' found in file {:?}", path.display().to_string()));
    }
    let sp = Props(fbx_settings_props, None);
    let unit_scale = sp.number(b"UnitScaleFactor", 1.0);
    // units_blender_to_fbx_factor: the factory scene (unit system METRIC, scale_length 1).
    let global_scale = opt.global_scale * (unit_scale / 100.0);
    let (axis_up, axis_forward) = if !opt.use_manual_orientation {
        let key = [
            (sp.integer(b"UpAxis", 2), sp.integer(b"UpAxisSign", 1)),
            (sp.integer(b"FrontAxis", 1), sp.integer(b"FrontAxisSign", 1)),
            (sp.integer(b"CoordAxis", 0), sp.integer(b"CoordAxisSign", 1)),
        ];
        RIGHT_HAND_AXES.iter().find(|(_, v)| *v == key).map(|(k, _)| (k.0.to_string(), k.1.to_string())).unwrap_or(("Z".into(), "Y".into()))
    } else {
        (opt.axis_up.clone(), opt.axis_forward.clone())
    };
    let gs = global_scale as f32;
    let global_matrix = mul(&scale(gs), &axis_conversion4(&axis_forward, &axis_up, "Y", "Z")?);
    let global_matrix_inv = inverted(&global_matrix).ok_or("singular global matrix")?;
    let gmit = transposed(&global_matrix_inv);
    let bone_correction_matrix = if !opt.automatic_bone_orientation && (opt.primary_bone_axis.as_str(), opt.secondary_bone_axis.as_str()) != ("Y", "X") {
        Some(axis_conversion4("X", "Y", &opt.secondary_bone_axis, &opt.primary_bone_axis)?)
    } else {
        None
    };
    // Frame rate.
    let custom_fps = sp.number(b"CustomFrameRate", 25.0);
    let time_mode = sp.integer_opt(b"TimeMode");
    let mut real_fps = time_mode.and_then(|tm| FBX_FRAMERATES[1..].iter().rev().find(|(_, e)| *e == tm).map(|(v, _)| *v)).unwrap_or(custom_fps);
    if real_fps <= 0.0 {
        real_fps = 25.0;
    }
    // Python round(): half to even.
    let fps = real_fps.round_ties_even() as i32;
    let fps_base = (fps as f64 / real_fps) as f32;

    let s = Settings {
        global_matrix,
        global_matrix_inv,
        bake_space_transform: opt.bake_space_transform,
        bone_correction_matrix,
        automatic_bone_orientation: opt.automatic_bone_orientation,
        force_connect_children: opt.force_connect_children,
        mat_convert_camera: inverted(&rotation((std::f64::consts::PI / 2.0) as f32, b'Y')).unwrap(),
        mat_convert_light: inverted(&rotation((std::f64::consts::PI / 2.0) as f32, b'X')).unwrap(),
        use_custom_props: opt.use_custom_props,
        enum_as_string: opt.use_custom_props_enum_as_string,
    };
    let fbx_defs = root.find(b"Definitions");
    let fbx_nodes = root.find(b"Objects").ok_or_else(|| format!("No 'Objects' found in file {:?}", path.display().to_string()))?;
    let fbx_connections = root.find(b"Connections").ok_or_else(|| format!("No 'Connections' found in file {:?}", path.display().to_string()))?;
    // Templates.
    let mut templates: HashMap<(Vec<u8>, Vec<u8>), &Elem> = HashMap::new();
    if let Some(d) = fbx_defs {
        for def in &d.elems {
            if def.id == b"ObjectType" {
                for sub in &def.elems {
                    if sub.id == b"PropertyTemplate" {
                        let k0 = def.props.first().and_then(Prop::as_bytes).unwrap_or(b"").to_vec();
                        let k1 = sub.props.first().and_then(Prop::as_bytes).unwrap_or(b"").to_vec();
                        templates.insert((k0, k1), sub);
                    }
                }
            }
        }
    }
    let tmpl = |a: &[u8], b: &[u8]| -> Option<&Elem> { templates.get(&(a.to_vec(), b.to_vec())).copied().or_else(|| templates.get(&(a.to_vec(), b[1..].to_vec())).copied()) };
    // Nodes table (uuid order of the file; a repeated uuid keeps its first place, the last value).
    let mut objs: Vec<(i64, &Elem)> = Vec::new();
    let mut by_uuid: HashMap<i64, usize> = HashMap::new();
    for o in &fbx_nodes.elems {
        let u = elem_uuid(o);
        match by_uuid.get(&u) {
            Some(&i) => objs[i] = (u, o),
            None => {
                by_uuid.insert(u, objs.len());
                objs.push((u, o));
            }
        }
    }
    // Connections.
    let mut cmap: HashMap<i64, Vec<(i64, &Elem)>> = HashMap::new();
    let mut cmap_rev: HashMap<i64, Vec<(i64, &Elem)>> = HashMap::new();
    for l in &fbx_connections.elems {
        if let (Some(Prop::I64(a)), Some(Prop::I64(b))) = (l.props.get(1), l.props.get(2)) {
            cmap.entry(*a).or_default().push((*b, l));
            cmap_rev.entry(*b).or_default().push((*a, l));
        }
    }
    let ctype = |l: &Elem| -> Vec<u8> { l.props.first().and_then(Prop::as_bytes).unwrap_or(b"").to_vec() };
    let clink = |l: &Elem| -> Vec<u8> { l.props.get(3).and_then(Prop::as_bytes).unwrap_or(b"").to_vec() };

    let mut out = Imported { fps, fps_base, version, ..Default::default() };
    // Per table entry: the Blender data.
    #[derive(Clone, Copy, PartialEq)]
    enum TData {
        None,
        Mesh(usize),
        Material(usize),
        Image(usize),
        Camera,
        Light,
    }
    let mut tdata = vec![TData::None; objs.len()];
    // Meshes.
    let gsettings = GeomSettings {
        geom_mat_co: if opt.bake_space_transform { Some(global_matrix) } else { None },
        geom_mat_no: if opt.bake_space_transform {
            let mut m = gmit;
            m[3] = [0.0, 0.0, 0.0, m[3][3]];
            Some(normalized(&m))
        } else {
            None
        },
        use_custom_normals: opt.use_custom_normals,
        colors_type: opt.colors_type.clone(),
    };
    let mut mesh_names: Vec<String> = Vec::new();
    for (k, (_, o)) in objs.iter().enumerate() {
        if o.id == b"Geometry" && elem_last(o) == b"Mesh" {
            let mut m = read_geom(o, &gsettings, &mut warnings);
            m.name = unique_id(&mesh_names, &m.name, "Mesh");
            mesh_names.push(m.name.clone());
            out.meshes.push(m);
            out.shape_values.push(Vec::new());
            tdata[k] = TData::Mesh(out.meshes.len() - 1);
        }
    }
    // Materials.
    let tm = tmpl(b"Material", b"KFbxSurfacePhong");
    let mut mat_names: Vec<String> = Vec::new();
    for (k, (_, o)) in objs.iter().enumerate() {
        if o.id != b"Material" {
            continue;
        }
        let name = elem_name(o);
        if opt.mtl_name_collision_mode == "REFERENCE_EXISTING" {
            if let Some(mi) = out.materials.iter().position(|m| m.name == name) {
                tdata[k] = TData::Material(mi);
                continue;
            }
        }
        let p = Props::new(Some(o), tm);
        let mut m = BlMaterial { name: unique_id(&mat_names, &name, "Material"), ..Default::default() };
        mat_names.push(m.name.clone());
        m.base_color = p.vec3(b"DiffuseColor", [1.0; 3]);
        m.specular = p.number(b"SpecularFactor", 0.25) * 2.0;
        let shin = p.number(b"Shininess", 20.0).max(0.0);
        m.roughness = 1.0 - shin.sqrt() / 10.0;
        let mut alpha = 1.0 - p.number(b"TransparencyFactor", 0.0);
        if alpha == 1.0 || alpha == 0.0 {
            alpha = match p.no_template().number_opt(b"Opacity") {
                Some(a) => a,
                None => 1.0 - p.vec3(b"TransparentColor", [0.0; 3])[0],
            };
        }
        m.alpha = alpha;
        m.metallic = p.number(b"ReflectionFactor", 0.0);
        m.normalmap_strength = p.number(b"BumpFactor", 1.0);
        m.emission_strength = p.number(b"EmissiveFactor", 1.0);
        m.emission_color = p.vec3(b"EmissiveColor", [0.0; 3]);
        // The wrapper writes node socket values: float32, clamped to the socket range
        // (node_shader_bsdf_principled.cc, node_shader_normal_map.cc).
        let sock = |v: f64, lo: f32, hi: f32| (v as f32).clamp(lo, hi) as f64;
        m.specular = sock(m.specular, 0.0, 1.0);
        m.roughness = sock(m.roughness, 0.0, 1.0);
        m.alpha = sock(m.alpha, 0.0, 1.0);
        m.metallic = sock(m.metallic, 0.0, 1.0);
        m.normalmap_strength = sock(m.normalmap_strength, 0.0, 10.0);
        m.emission_strength = sock(m.emission_strength, 0.0, 1_000_000.0);
        m.base_color = m.base_color.map(|c| c as f32 as f64);
        m.emission_color = m.emission_color.map(|c| c as f32 as f64);
        out.materials.push(m);
        tdata[k] = TData::Material(out.materials.len() - 1);
    }
    // Textures (Video first, then Texture).
    let mut image_cache: HashMap<String, usize> = HashMap::new();
    for pass in [b"Video".as_slice(), b"Texture".as_slice()] {
        for (k, (_, o)) in objs.iter().enumerate() {
            if o.id != pass {
                continue;
            }
            let name = elem_name(o);
            let rel = o.child_str(b"RelativeFilename").map(unit).filter(|s| !s.is_empty());
            let mut filepath = match rel {
                Some(r) => basedir.join(r.trim_start_matches('/').trim_start_matches('\\')).to_string_lossy().into_owned(),
                None => o.child_str(b"FileName").map(unit).unwrap_or_default(),
            };
            if filepath.is_empty() {
                filepath = o.child_str(b"Filename").map(unit).unwrap_or_default();
            }
            if filepath.is_empty() {
                filepath = name.clone();
            } else {
                filepath = filepath.replace('\\', "/");
            }
            let content = o.find(b"Content").and_then(Elem::prop0).and_then(Prop::as_bytes).filter(|d| !d.is_empty()).map(|d| d.to_vec());
            if let Some(&ii) = image_cache.get(&filepath) {
                if out.images[ii].data.is_none() {
                    out.images[ii].data = content;
                }
                tdata[k] = TData::Image(ii);
                continue;
            }
            let data = content.or_else(|| load_image(&filepath, &basedir, opt.use_image_search));
            let base = Path::new(&name).file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or(name.clone());
            out.images.push(BlImage { name: base, filepath: filepath.clone(), data });
            let ii = out.images.len() - 1;
            image_cache.insert(filepath, ii);
            tdata[k] = TData::Image(ii);
        }
    }
    // Cameras and lights.
    for (k, (_, o)) in objs.iter().enumerate() {
        if o.id == b"NodeAttribute" {
            match elem_last(o) {
                b"Camera" => tdata[k] = TData::Camera,
                b"Light" => tdata[k] = TData::Light,
                _ => {}
            }
        }
    }
    let tdata_bl = |t: TData| -> BlData {
        match t {
            TData::Mesh(m) => BlData::Mesh(m),
            TData::Camera => BlData::Camera,
            TData::Light => BlData::Light,
            _ => BlData::None,
        }
    };

    // Objects and armatures.
    let tmpl_model = tmpl(b"Model", b"KFbxNode");
    let mut t = Tree { n: Vec::new() };
    let mut root_h = HNode::new(None, BlData::None, None, false);
    root_h.is_root = true;
    t.n.push(root_h);
    let mut helper: Vec<(i64, usize)> = vec![(0, 0)];
    let mut helper_of: HashMap<i64, usize> = HashMap::new();
    helper_of.insert(0, 0);
    for (k, (u, o)) in objs.iter().enumerate() {
        if o.id != b"Model" {
            continue;
        }
        let p = Props::new(Some(o), tmpl_model);
        let td = transform_preprocess(&p, opt.use_prepost_rot);
        let is_bone = matches!(elem_kind(o), b"LimbNode" | b"Limb");
        t.n.push(HNode::new(Some((k, o)), tdata_bl(tdata[k]), Some(td), is_bone));
        let hi = t.n.len() - 1;
        helper.push((*u, hi));
        helper_of.insert(*u, hi);
    }
    for l in &fbx_connections.elems {
        if ctype(l) != b"OO" {
            continue;
        }
        let (Some(Prop::I64(src)), Some(Prop::I64(dst))) = (l.props.get(1), l.props.get(2)) else { continue };
        let Some(&parent) = helper_of.get(dst) else { continue };
        match helper_of.get(src) {
            Some(&child) => t.set_parent(child, Some(parent)),
            None => {
                let Some(&k) = by_uuid.get(src) else { continue };
                let o = objs[k].1;
                if o.id != b"Geometry" && o.id != b"NodeAttribute" {
                    continue;
                }
                let bd = tdata_bl(tdata[k]);
                t.n[parent].bl_data = bd.clone();
                if bd == BlData::None {
                    t.n[parent].fbx_data_elem = Some(k);
                }
            }
        }
    }
    t.find_armatures(0);
    t.find_bone_children(0);
    t.find_fake_bones(0, false, &objs);
    if opt.ignore_leaf_bones {
        t.mark_leaf_bones(0);
    }
    // Bind poses.
    for (_, o) in &objs {
        if o.id != b"Pose" || elem_kind(o) != b"BindPose" {
            continue;
        }
        for pn in o.find_all(b"PoseNode") {
            let node = pn.find(b"Node").map(elem_uuid).unwrap_or(0);
            let mat = pn.find(b"Matrix").and_then(Elem::prop0).and_then(Prop::f64_array).map(|a| array_to_matrix4(&a));
            if let (Some(&h), Some(m)) = (helper_of.get(&node), mat) {
                t.n[h].bind_matrix = Some(m);
            }
        }
    }
    // Clusters.
    for &(hu, hi) in &helper {
        if !t.n[hi].is_bone {
            continue;
        }
        for (cu, cl) in cmap.get(&hu).cloned().unwrap_or_default() {
            if ctype(cl) != b"OO" {
                continue;
            }
            let Some(&ck) = by_uuid.get(&cu) else { continue };
            let c = objs[ck].1;
            if c.id != b"Deformer" || elem_kind(c) != b"Cluster" {
                continue;
            }
            let m4 = |id: &[u8]| c.find(id).and_then(Elem::prop0).and_then(Prop::f64_array).map(|a| array_to_matrix4(&a));
            let tx_mesh = m4(b"Transform").unwrap_or(M4_IDENT);
            let tx_bone = m4(b"TransformLink");
            let tx_arm = m4(b"TransformAssociateModel");
            let mut mesh_matrix = tx_mesh;
            if let Some(tb) = tx_bone {
                mesh_matrix = mul(&tb, &mesh_matrix);
                t.n[hi].bind_matrix = Some(tb);
            }
            let mut meshes = Vec::new();
            for (su, sl) in cmap.get(&cu).cloned().unwrap_or_default() {
                if ctype(sl) != b"OO" {
                    continue;
                }
                let Some(&sk) = by_uuid.get(&su) else { continue };
                let sk_e = objs[sk].1;
                if sk_e.id != b"Deformer" || elem_kind(sk_e) != b"Skin" {
                    continue;
                }
                for (mu, ml) in cmap.get(&su).cloned().unwrap_or_default() {
                    if ctype(ml) != b"OO" {
                        continue;
                    }
                    let Some(&mk) = by_uuid.get(&mu) else { continue };
                    let me = objs[mk].1;
                    if me.id != b"Geometry" || elem_kind(me) != b"Mesh" {
                        continue;
                    }
                    for (ou, ol) in cmap.get(&mu).cloned().unwrap_or_default() {
                        if ctype(ol) != b"OO" {
                            continue;
                        }
                        let Some(&mn) = helper_of.get(&ou) else { continue };
                        let arm = t.n[hi].armature.unwrap_or(0);
                        if let Some(x) = t.n[mn].armature_setup.iter_mut().find(|x| x.0 == arm) {
                            x.1 = (mesh_matrix, tx_arm);
                        } else {
                            t.n[mn].armature_setup.push((arm, (mesh_matrix, tx_arm)));
                        }
                        if !meshes.contains(&mn) {
                            meshes.push(mn);
                        }
                    }
                }
            }
            t.n[hi].clusters.push((ck, meshes));
        }
    }
    t.make_bind_pose_local(0, None);
    t.collect_armature_meshes(0);
    t.find_correction_matrix(0, &s, None)?;
    let mut b = Builder { objs: &objs, tmpl_model, s: &s, out, t, used_object_names: Vec::new() };
    b.build_hierarchy(0);
    b.link_hierarchy(0);
    let Builder { mut out, t, .. } = b;

    // Shape keys.
    let mut blend_shape_channels: HashMap<i64, Vec<(usize, String)>> = HashMap::new();
    {
        let conns = |src: i64, id: &[u8], kind: &[u8]| -> Vec<(i64, usize)> {
            let mut seen = Vec::new();
            let mut r = Vec::new();
            for (dst, l) in cmap.get(&src).cloned().unwrap_or_default() {
                if ctype(l) != b"OO" {
                    continue;
                }
                let Some(&k) = by_uuid.get(&dst) else { continue };
                let e = objs[k].1;
                if e.id != id || elem_kind(e) != kind || seen.contains(&dst) {
                    continue;
                }
                seen.push(dst);
                r.push((dst, k));
            }
            r
        };
        let mut chan_shapes: HashMap<i64, usize> = HashMap::new();
        // mesh -> (objects, [(bc_uuid, shape elem, channel elem)])
        let mut mesh_to_shapes: Vec<(usize, Vec<usize>, Vec<(i64, usize, usize)>)> = Vec::new();
        for (sk, (su, se)) in objs.iter().enumerate() {
            if se.id != b"Geometry" || elem_kind(se) != b"Shape" {
                continue;
            }
            for (bcu, bck) in conns(*su, b"Deformer", b"BlendShapeChannel") {
                *chan_shapes.entry(bcu).or_default() += 1;
                for (bsu, _) in conns(bcu, b"Deformer", b"BlendShape") {
                    for (_mu, mk) in conns(bsu, b"Geometry", b"Mesh") {
                        let TData::Mesh(mi) = tdata[mk] else { continue };
                        let pos = match mesh_to_shapes.iter().position(|x| x.0 == mi) {
                            Some(p) => p,
                            None => {
                                let mut obs = Vec::new();
                                for (ou, ol) in cmap.get(&objs[mk].0).cloned().unwrap_or_default() {
                                    if ctype(ol) != b"OO" {
                                        continue;
                                    }
                                    if let Some(&h) = helper_of.get(&ou) {
                                        if let Some(o) = t.n[h].bl_obj {
                                            obs.push(o);
                                        }
                                    }
                                }
                                mesh_to_shapes.push((mi, obs, Vec::new()));
                                mesh_to_shapes.len() - 1
                            }
                        };
                        mesh_to_shapes[pos].2.push((bcu, sk, bck));
                    }
                }
            }
        }
        for (mi, obs, shapes) in mesh_to_shapes {
            if obs.is_empty() {
                continue;
            }
            for (bcu, sk, bck) in shapes {
                if chan_shapes.get(&bcu).copied().unwrap_or(0) > 1 {
                    return Err("FBX in-between Shapes are not currently supported".into());
                }
                let se = objs[sk].1;
                let bce = objs[bck].1;
                let kname = elem_name(se);
                let indices = se.child_prop0(b"Indexes").and_then(Prop::i64_array).unwrap_or_default();
                let mut dv = se.child_prop0(b"Vertices").and_then(Prop::f64_array).unwrap_or_default();
                dv.truncate(dv.len() - dv.len() % 3);
                let weight = bce.child_prop0(b"DeformPercent").and_then(Prop::as_f64).unwrap_or(100.0) / 100.0;
                let m = &mut out.meshes[mi];
                if m.shape_keys.is_empty() {
                    // shape_key_add("Basis") is implicit: `TopoMesh::shape_keys` holds the keys after the basis.
                }
                let used: Vec<String> = std::iter::once("Basis".to_string()).chain(m.shape_keys.iter().map(|k| k.name.clone())).collect();
                let kname = unique_in(&used, &kname);
                let mut co = m.positions.clone();
                if dv.iter().any(|&x| x != 0.0) {
                    for (j, &vi) in indices.iter().enumerate() {
                        if let (Some(c), Some(d)) = (co.get_mut(vi as usize), dv.get(j * 3..j * 3 + 3)) {
                            // float32 += float64 values (numpy casts the sum to float32).
                            *c = [(c[0] as f64 + d[0]) as f32, (c[1] as f64 + d[1]) as f32, (c[2] as f64 + d[2]) as f32];
                        }
                    }
                }
                m.shape_keys.push(ShapeKey { name: kname.clone(), co });
                out.shape_values[mi].push((kname.clone(), weight as f32));
                blend_shape_channels.entry(bcu).or_default().push((mi, kname));
            }
        }
    }

    // Animations.
    if opt.use_anim {
        let mut fbx_ktime = if version >= 8000 { FBX_KTIME_V8 } else { FBX_KTIME_V7 };
        if let Some(h) = root.find(b"FBXHeaderExtension") {
            if h.child_prop0(b"FBXHeaderVersion").and_then(Prop::as_i64).unwrap_or(0) >= 1004 {
                if let Some(of) = h.find(b"OtherFlags") {
                    if let Some(tc) = of.find(b"TCDefinition") {
                        fbx_ktime = match tc.prop0().and_then(Prop::as_i64) {
                            Some(0) => FBX_KTIME_V8,
                            Some(127) => FBX_KTIME_V7,
                            _ => FBX_KTIME_V8,
                        };
                    }
                }
            }
        }
        read_animations(&objs, &by_uuid, &cmap, &helper_of, &t, &mut out, &blend_shape_channels, opt.anim_offset, fps, fbx_ktime, &mut warnings)?;
    }

    // Assign materials.
    for &(hu, hi) in &helper {
        let Some(o) = t.n[hi].bl_obj else { continue };
        let ObData::Mesh(mi) = out.objects[o].data else { continue };
        let mats: Vec<usize> = cmap_rev
            .get(&hu)
            .cloned()
            .unwrap_or_default()
            .iter()
            .filter(|(u, _)| *u != 0)
            .filter_map(|(u, _)| by_uuid.get(u).copied())
            .filter(|&k| objs[k].1.id == b"Material")
            .filter_map(|k| if let TData::Material(m) = tdata[k] { Some(m) } else { None })
            .collect();
        if mats.is_empty() {
            continue;
        }
        let m = &mut out.meshes[mi];
        let n = m.materials.len();
        if n == 0 {
            m.materials = mats.iter().map(|&x| Some(x)).collect();
        } else if n == mats.len() {
            if m.materials.iter().zip(&mats).any(|(a, b)| *a != Some(*b)) {
                warnings.push(format!("{}: object material slots (link OBJECT) are not kept; the mesh slots stay", out.objects[o].name));
            }
        } else if n < mats.len() {
            m.materials.extend(mats[n..].iter().map(|&x| Some(x)));
        }
    }
    for m in out.meshes.iter_mut() {
        // validate_material_indices.
        let maxi = m.materials.len().max(1) as i32 - 1;
        for x in m.material_index.iter_mut() {
            if *x < 0 || *x > maxi {
                *x = 0;
            }
        }
    }
    // Assign textures.
    for (k, (mu, o)) in objs.iter().enumerate() {
        if o.id != b"Material" {
            continue;
        }
        let TData::Material(mi) = tdata[k] else { continue };
        for (tu, l) in cmap_rev.get(mu).cloned().unwrap_or_default() {
            let Some(&tk) = by_uuid.get(&tu) else { continue };
            if objs[tk].1.id != b"Texture" {
                continue;
            }
            let TData::Image(ii) = tdata[tk] else { continue };
            if ctype(l) != b"OP" {
                continue;
            }
            let slot = match clink(l).as_slice() {
                b"DiffuseColor" | b"3dsMax|maps|texmap_diffuse" => "base_color",
                b"SpecularColor" | b"SpecularFactor" => "specular",
                b"ReflectionColor" | b"ReflectionFactor" | b"3dsMax|maps|texmap_reflection" => "metallic",
                b"TransparentColor" | b"TransparencyFactor" => "alpha",
                b"ShininessExponent" => "roughness",
                b"NormalMap" | b"Bump" | b"3dsMax|maps|texmap_bump" => "normalmap",
                b"EmissiveColor" => "emission_color",
                b"EmissiveFactor" => "emission_strength",
                other => {
                    warnings.push(format!("material link {:?} ignored", unit(other)));
                    continue;
                }
            };
            out.materials[mi].textures.retain(|(s, _)| s != slot);
            out.materials[mi].textures.push((slot.to_string(), ii));
        }
    }
    // A 32-bit DiffuseColor image also drives the alpha (`alpha_texture.copy_from(base_color_texture)`).
    for (k, (mu, o)) in objs.iter().enumerate() {
        if o.id != b"Material" {
            continue;
        }
        let TData::Material(mi) = tdata[k] else { continue };
        let mut diffuse = None;
        for (tu, l) in cmap_rev.get(mu).cloned().unwrap_or_default() {
            let Some(&tk) = by_uuid.get(&tu) else { continue };
            if objs[tk].1.id != b"Texture" || ctype(l) != b"OP" || clink(l).as_slice() != b"DiffuseColor" {
                continue;
            }
            if let TData::Image(ii) = tdata[tk] {
                diffuse = Some(ii);
            }
        }
        if let Some(ii) = diffuse {
            if out.images[ii].data.as_deref().map(image_depth_is_32).unwrap_or(false) {
                out.materials[mi].textures.retain(|(s, _)| s != "alpha");
                out.materials[mi].textures.push(("alpha".to_string(), ii));
            }
        }
    }
    let _ = split_name_class;
    out.warnings = warnings;
    Ok(out)
}

/// `ImBuf.planes == 32` of an encoded image: PNG RGBA 8 bit, or TGA 32 bit.
fn image_depth_is_32(b: &[u8]) -> bool {
    if b.len() > 26 && b.starts_with(b"\x89PNG\r\n\x1a\n") {
        return b[24] == 8 && b[25] == 6;
    }
    if b.len() > 18 && matches!(b[2], 2 | 10) {
        return b[16] == 32;
    }
    false
}

/// `image_utils.load_image(filepath, dirname=basedir, place_holder=True, recursive=...)`: the file
/// bytes, or None (placeholder).
fn load_image(filepath: &str, basedir: &Path, recursive: bool) -> Option<Vec<u8>> {
    let p = PathBuf::from(filepath);
    if p.is_file() {
        return std::fs::read(&p).ok();
    }
    let base = Path::new(filepath).file_name()?.to_string_lossy().into_owned();
    let cand = basedir.join(&base);
    if cand.is_file() {
        return std::fs::read(&cand).ok();
    }
    if recursive {
        // bpy_extras.image_utils: os.walk(dirname), case-insensitive name match.
        let want = base.to_lowercase();
        let mut stack = vec![basedir.to_path_buf()];
        let mut seen = 0;
        while let Some(d) = stack.pop() {
            seen += 1;
            if seen > 20000 {
                break;
            }
            let Ok(rd) = std::fs::read_dir(&d) else { continue };
            let mut ents: Vec<_> = rd.flatten().collect();
            ents.sort_by_key(|e| e.file_name());
            for e in ents {
                let p = e.path();
                if p.is_dir() {
                    stack.push(p);
                } else if e.file_name().to_string_lossy().to_lowercase() == want {
                    return std::fs::read(&p).ok();
                }
            }
        }
    }
    None
}

#[allow(clippy::too_many_arguments)]
fn read_animations(
    objs: &[(i64, &Elem)],
    by_uuid: &HashMap<i64, usize>,
    cmap: &HashMap<i64, Vec<(i64, &Elem)>>,
    helper_of: &HashMap<i64, usize>,
    t: &Tree,
    out: &mut Imported,
    blend_shape_channels: &HashMap<i64, Vec<(usize, String)>>,
    anim_offset: f64,
    fps: i32,
    fbx_ktime: i64,
    _warnings: &mut Vec<String>,
) -> R<()> {
    let ctype = |l: &Elem| -> Vec<u8> { l.props.first().and_then(Prop::as_bytes).unwrap_or(b"").to_vec() };
    let clink = |l: &Elem| -> Vec<u8> { l.props.get(3).and_then(Prop::as_bytes).unwrap_or(b"").to_vec() };
    // Item: a helper node or a shape key (mesh, key name).
    #[derive(Clone, PartialEq)]
    enum Item {
        Node(usize),
        Shape(usize, String),
    }
    // stacks: as_uuid -> layers (al_uuid -> items (item -> curve nodes (acn -> prop)))
    let mut stacks: Vec<(i64, Vec<(i64, Vec<(Item, Vec<(i64, Vec<u8>)>)>)>)> = Vec::new();
    for (u, o) in objs {
        if o.id == b"AnimationStack" && elem_kind(o).is_empty() {
            stacks.push((*u, Vec::new()));
        }
    }
    let astacks_of = |al: i64, stacks: &Vec<(i64, Vec<(i64, Vec<(Item, Vec<(i64, Vec<u8>)>)>)>)>| -> Vec<usize> {
        let mut r = Vec::new();
        for (asu, l) in cmap.get(&al).cloned().unwrap_or_default() {
            if ctype(l) != b"OO" {
                continue;
            }
            let Some(&k) = by_uuid.get(&asu) else { continue };
            let e = objs[k].1;
            if e.id != b"AnimationStack" || !elem_kind(e).is_empty() {
                continue;
            }
            if let Some(si) = stacks.iter().position(|s| s.0 == asu) {
                r.push(si);
            }
        }
        r
    };
    for (u, o) in objs {
        if o.id == b"AnimationLayer" && elem_kind(o).is_empty() {
            for si in astacks_of(*u, &stacks) {
                if !stacks[si].1.iter().any(|x| x.0 == *u) {
                    stacks[si].1.push((*u, Vec::new()));
                }
            }
        }
    }
    // Curve nodes: acn -> channel -> curve (first wins).
    let mut curvenodes: HashMap<i64, Vec<(u8, usize)>> = HashMap::new();
    for (acn, o) in objs {
        if o.id != b"AnimationCurveNode" || !elem_kind(o).is_empty() {
            continue;
        }
        curvenodes.insert(*acn, Vec::new());
        let mut items: Vec<(Item, Vec<u8>)> = Vec::new();
        for (n, l) in cmap.get(acn).cloned().unwrap_or_default() {
            if ctype(l) != b"OP" {
                continue;
            }
            let prop = clink(l);
            match prop.as_slice() {
                b"Lcl Translation" | b"Lcl Rotation" | b"Lcl Scaling" => {
                    if let Some(&h) = helper_of.get(&n) {
                        if !t.n[h].is_root {
                            items.push((Item::Node(h), prop));
                        }
                    }
                }
                b"DeformPercent" => {
                    if let Some(kbs) = blend_shape_channels.get(&n) {
                        for (mi, k) in kbs {
                            items.push((Item::Shape(*mi, k.clone()), prop.clone()));
                        }
                    }
                }
                _ => {}
            }
        }
        for (al, l) in cmap.get(acn).cloned().unwrap_or_default() {
            if ctype(l) != b"OO" {
                continue;
            }
            let Some(&k) = by_uuid.get(&al) else { continue };
            let e = objs[k].1;
            if e.id != b"AnimationLayer" || !elem_kind(e).is_empty() {
                continue;
            }
            for si in astacks_of(al, &stacks) {
                let Some(li) = stacks[si].1.iter().position(|x| x.0 == al) else { continue };
                let layer_items = &mut stacks[si].1[li].1;
                for (it, p) in &items {
                    let pos = match layer_items.iter().position(|x| &x.0 == it) {
                        Some(p) => p,
                        None => {
                            layer_items.push((it.clone(), Vec::new()));
                            layer_items.len() - 1
                        }
                    };
                    let cn = &mut layer_items[pos].1;
                    match cn.iter_mut().find(|x| x.0 == *acn) {
                        Some(x) => x.1 = p.clone(),
                        None => cn.push((*acn, p.clone())),
                    }
                }
            }
        }
    }
    for (k, (ac, o)) in objs.iter().enumerate() {
        if o.id != b"AnimationCurve" || !elem_kind(o).is_empty() {
            continue;
        }
        for (acn, l) in cmap.get(ac).cloned().unwrap_or_default() {
            if ctype(l) != b"OP" {
                continue;
            }
            let Some(&nk) = by_uuid.get(&acn) else { continue };
            let ne = objs[nk].1;
            if ne.id != b"AnimationCurveNode" || !elem_kind(ne).is_empty() || !curvenodes.contains_key(&acn) {
                continue;
            }
            let ch = match clink(l).as_slice() {
                b"d|X" => 0u8,
                b"d|Y" => 1,
                b"d|Z" => 2,
                b"d|DeformPercent" | b"d|FocalLength" | b"d|FocusDistance" => 0,
                _ => continue,
            };
            let v = curvenodes.get_mut(&acn).unwrap();
            // curvenodes[acn][ac] = (curve, channel): one entry per curve.
            v.push((ch, k));
        }
    }
    // blen_read_animations.
    let timefac = fps as f64 / fbx_ktime as f64;
    let to_frames = |times: &[i64]| -> Vec<f32> { times.iter().map(|&t| ((t as f64) * timefac + anim_offset) as f32).collect() };
    let mut action_index: HashMap<(i64, i64, usize, bool), usize> = HashMap::new();
    for (asu, layers) in &stacks {
        let stack_name = elem_name(objs[by_uuid[asu]].1);
        for (alu, items) in layers {
            let layer_name = elem_name(objs[by_uuid[alu]].1);
            for (item, cnodes) in items {
                // id_data.
                let (id_obj, is_shape): (usize, bool) = match item {
                    Item::Node(h) => {
                        let Some(o) = t.n[*h].bl_obj else { continue };
                        let ob = &out.objects[o];
                        if matches!(ob.data, ObData::Mesh(_)) {
                            if let Some(p) = ob.parent {
                                if matches!(out.objects[p].data, ObData::Armature(_)) {
                                    continue;
                                }
                            }
                        }
                        (o, false)
                    }
                    Item::Shape(mi, _) => (*mi, true),
                };
                let key = (*asu, *alu, id_obj, is_shape);
                let ai = match action_index.get(&key) {
                    Some(&a) => a,
                    None => {
                        let id_name = if is_shape { format!("Key_{}", out.meshes[id_obj].name) } else { out.objects[id_obj].name.clone() };
                        let name = if stack_name == layer_name { format!("{id_name}|{stack_name}") } else { format!("{id_name}|{stack_name}|{layer_name}") };
                        let used: Vec<String> = out.actions.iter().map(|a| a.name.clone()).collect();
                        out.actions.push(BlAction { name: unique_in(&used, &name), object: if is_shape { None } else { Some(id_obj) }, curves: Vec::new(), shape_curves: Vec::new() });
                        let a = out.actions.len() - 1;
                        action_index.insert(key, a);
                        if !is_shape {
                            out.active_action.entry(id_obj).or_insert(a);
                        }
                        a
                    }
                };
                // fbx_curves: prop -> channel -> curve (first wins).
                let mut fbx_curves: Vec<(Vec<u8>, Vec<(u8, usize)>)> = Vec::new();
                for (acn, prop) in cnodes {
                    let pos = match fbx_curves.iter().position(|x| &x.0 == prop) {
                        Some(p) => p,
                        None => {
                            fbx_curves.push((prop.clone(), Vec::new()));
                            fbx_curves.len() - 1
                        }
                    };
                    for &(ch, ck) in curvenodes.get(acn).map(|v| v.as_slice()).unwrap_or(&[]) {
                        if !fbx_curves[pos].1.iter().any(|x| x.0 == ch) {
                            fbx_curves[pos].1.push((ch, ck));
                        }
                    }
                }
                if fbx_curves.iter().all(|x| x.1.is_empty()) && fbx_curves.is_empty() {
                    continue;
                }
                match item {
                    Item::Shape(mi, kname) => {
                        for (prop, chans) in &fbx_curves {
                            if prop != b"DeformPercent" {
                                continue;
                            }
                            for &(_, ck) in chans {
                                let (times, values) = read_curve(objs[ck].1);
                                out.actions[ai].shape_curves.push(ShapeCurve { mesh: *mi, key: kname.clone(), frames: to_frames(&times), values: values.iter().map(|v| (v / 100.0) as f32).collect() });
                            }
                        }
                    }
                    Item::Node(h) => {
                        let h = *h;
                        let td = t.n[h].transform.clone().unwrap();
                        let mut tv: Vec<(Vec<i64>, Vec<f64>)> = Vec::new();
                        let mut initial = Vec::new();
                        let mut keys: Vec<(u8, u8)> = Vec::new(); // (prop 0 loc 1 rot 2 sca, channel)
                        for (prop, chans) in &fbx_curves {
                            let pk = match prop.as_slice() {
                                b"Lcl Translation" => 0u8,
                                b"Lcl Rotation" => 1,
                                b"Lcl Scaling" => 2,
                                _ => continue,
                            };
                            for &(ch, ck) in chans {
                                let c = read_curve(objs[ck].1);
                                keys.push((pk, ch));
                                initial.push(match pk {
                                    0 => td.loc[ch as usize],
                                    1 => td.rot[ch as usize],
                                    _ => td.sca[ch as usize],
                                });
                                tv.push(c);
                            }
                        }
                        if tv.is_empty() {
                            continue;
                        }
                        let (times, vals, is_f32) = combine_times(&tv, &initial);
                        let curves = transformation_curves(t, out, h, &td, &vals, &is_f32, &keys);
                        let bone = if t.n[h].is_bone {
                            let o = t.n[h].bl_obj.unwrap();
                            let ObData::Armature(a) = out.objects[o].data else { unreachable!() };
                            Some(out.armatures[a].bones[t.n[h].bl_bone.unwrap()].name.clone())
                        } else {
                            None
                        };
                        let frames = to_frames(&times);
                        out.actions[ai].curves.push(ChannelCurves { bone, frames, loc: curves.0, rot: curves.1, scale: curves.2 });
                    }
                }
            }
        }
    }
    Ok(())
}

/// `_transformation_curves_gen`: the pose bone or object channels of each key.
fn transformation_curves(t: &Tree, out: &Imported, h: usize, td: &TransformData, vals: &[Vec<f64>], is_f32: &[bool], keys: &[(u8, u8)]) -> (Vec<V3>, Vec<[f32; 4]>, Vec<V3>) {
    let node = &t.n[h];
    let is_bone = node.is_bone;
    let (mut rot_quat_prev, mut rot_eul_prev) = if is_bone {
        let o = node.bl_obj.unwrap();
        let ObData::Armature(a) = out.objects[o].data else { unreachable!() };
        let p = out.armatures[a].pose[node.bl_bone.unwrap()];
        let q = match p.rotation {
            ObRot::Quat(q) => q,
            _ => [1.0, 0.0, 0.0, 0.0],
        };
        (q, [0.0f32; 3])
    } else {
        ([1.0, 0.0, 0.0, 0.0], out.objects[node.bl_obj.unwrap()].rot)
    };
    let mut pre = if is_bone { inverted_safe(&t.get_bind_matrix(h)) } else { M4_IDENT };
    if let Some(p) = &node.pre_matrix {
        pre = mul(&pre, p);
    }
    let mut post = node.anim_compensation_matrix.unwrap_or(M4_IDENT);
    if let Some(p) = &node.post_matrix {
        post = mul(&post, p);
    }
    let mut lcl_t = v32(td.loc);
    let mut lcl_r = deg_to_rad(td.rot);
    let mut lcl_s = v32(td.sca);
    // _blen_read_object_transform_do_anim.
    let geom_loc = translation(v32(td.geom_loc));
    let pre_rot = to_rot(td.pre_rot, "XYZ");
    let pst_rot_inv = inverted_safe(&to_rot(td.pst_rot, "XYZ"));
    let geom_rot = to_rot(td.geom_rot, "XYZ");
    let rot_ofs = translation(v32(td.rot_ofs));
    let rot_piv = translation(v32(td.rot_piv));
    let rot_piv_inv = inverted_safe(&rot_piv);
    let sca_ofs = translation(v32(td.sca_ofs));
    let sca_piv = translation(v32(td.sca_piv));
    let sca_piv_inv = inverted_safe(&sca_piv);
    let geom_scale = scale3(v32(td.geom_sca));
    let geom_mat = chain(&[&geom_loc, &geom_rot, &geom_scale]);
    let post_lcl_translation = chain(&[&rot_ofs, &rot_piv, &pre_rot]);
    let post_lcl_rotation = chain(&[&M4_IDENT, &pst_rot_inv, &rot_piv_inv, &sca_ofs, &sca_piv]);
    let post_lcl_scaling = chain(&[&sca_piv_inv, &geom_mat, &post]);
    let pre_is_ident = pre == M4_IDENT;
    let n = vals.first().map(|v| v.len()).unwrap_or(0);
    let (mut locs, mut rots, mut scas) = (Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n));
    let deg = (std::f64::consts::PI) / 180.0;
    for f in 0..n {
        for (k, &(pk, ch)) in keys.iter().enumerate() {
            let v = vals[k][f];
            match pk {
                0 => lcl_t[ch as usize] = v as f32,
                // np.deg2rad: x * (pi / 180), in float32 for a float32 array, else in double.
                1 if is_f32[k] => lcl_r[ch as usize] = (v as f32) * (std::f32::consts::PI / 180.0f32),
                1 => lcl_r[ch as usize] = (v * deg) as f32,
                _ => lcl_s[ch as usize] = v as f32,
            }
        }
        let tm = translation(lcl_t);
        let rm = euler_to_m4(lcl_r, td.rot_ord);
        let sm = scale3(lcl_s);
        let mat = if pre_is_ident {
            chain(&[&tm, &post_lcl_translation, &rm, &post_lcl_rotation, &sm, &post_lcl_scaling])
        } else {
            chain(&[&pre, &tm, &post_lcl_translation, &rm, &post_lcl_rotation, &sm, &post_lcl_scaling])
        };
        let (loc, mut q, sca) = decompose(&mat);
        let rot = if is_bone {
            let d = rot_quat_prev[0] * q[0] + rot_quat_prev[1] * q[1] + rot_quat_prev[2] * q[2] + rot_quat_prev[3] * q[3];
            if d < 0.0 {
                q = [-q[0], -q[1], -q[2], -q[3]];
            }
            rot_quat_prev = q;
            q
        } else {
            // Quaternion.to_euler('XYZ', prev): normalize, quat_to_mat3, compatible Euler.
            let qn = hcsmith_core::bmath::normalize_qt(q);
            let m3 = hcsmith_core::bmath::quat_to_mat3(qn);
            let e = mat3_normalized_to_compatible_eulo(rot_eul_prev, 1, &m3);
            rot_eul_prev = e;
            [e[0], e[1], e[2], 0.0]
        };
        locs.push(loc);
        rots.push(rot);
        scas.push(sca);
    }
    (locs, rots, scas)
}
