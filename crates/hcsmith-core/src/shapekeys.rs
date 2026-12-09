//! Shape keys: add, edit, mix and export (glTF morph targets). Lane M5-A owns this file.
//!
//! Blender source (5.2): blenkernel `key.cc` (`BKE_keyblock_add`, `key_evaluate_relative_float3`,
//! `get_weights_array`, `BKE_keyblock_mesh_calc_normals`), `object.cc` (`insert_meshkey`,
//! `BKE_object_shapekey_remove`), makesrna `rna_key.cc` and `rna_object_api.cc` (value, slider and
//! name rules, `shape_key_add`), blenlib `BLI_uniquename`, and the glTF add-on (importer
//! `BlenderNode.set_morph_weights`, exporter `PrimitiveCreator.__get_positions` / `__get_normals`,
//! `get_sk_exported`, `obj_data.__gather_weights` / `__gather_extras`).
//!
//! Model: the positions of the reference key ("Basis") are `TopoMesh.positions`; the other key
//! blocks are `TopoMesh.shape_keys` in Blender order. The key block settings (value, slider range,
//! mute, relative key, vertex group, interpolation) are in `TopoMesh.extras["hcsmith_key"]`, so that
//! they follow the mesh through copies and BMesh round trips. A mesh with shape keys and no
//! settings gets the glTF importer defaults (`KeyInfo::importer_default`).
//!
//! The Python side is `_shapekeys.py`; the native side is `native_shapekeys.rs`.

use crate::ops::{OpSpec, PType, Registry, opt, req};
use crate::scene::Scene;
use crate::sidecar::Sidecar;
use crate::topomesh::{ImportOptions, ShapeKey, TopoMesh, from_gltf_with, shapekey_names};
use crate::{Error, Result};
use serde_json::{Map, Value, json};
use std::collections::HashMap;
use std::sync::Arc;

/// The key of the shape key settings in `TopoMesh.extras`.
pub const META: &str = "hcsmith_key";
/// `KeyBlock.name` is `char[64]`.
const NAME_MAX: usize = 64;
/// `SHAPEKEY_SLIDER_TOL` (rna_key.cc).
const SLIDER_TOL: f32 = 0.001;

/// One key block (`KeyBlock`) without its positions.
#[derive(Clone, Debug, PartialEq)]
pub struct Block {
    pub name: String,
    /// `curval`.
    pub value: f32,
    pub slider_min: f32,
    pub slider_max: f32,
    pub mute: bool,
    /// `KeyBlock.relative`: the index of the relative key in the key block list (0 = reference).
    pub relative: usize,
    /// `vgroup`.
    pub vertex_group: String,
    /// `KEY_LINEAR`, `KEY_CARDINAL`, `KEY_BSPLINE` or `KEY_CATMULL_ROM`.
    pub interpolation: String,
    pub lock_shape: bool,
}

impl Block {
    /// `BKE_keyblock_add`: curval 0, slider 0..1, relative 0, `KEY_LINEAR`.
    pub fn new(name: &str) -> Block {
        Block {
            name: name.to_string(),
            value: 0.0,
            slider_min: 0.0,
            slider_max: 1.0,
            mute: false,
            relative: 0,
            vertex_group: String::new(),
            interpolation: "KEY_LINEAR".into(),
            lock_shape: false,
        }
    }

    /// `rna_ShapeKey_value_set`: clamp to the slider range.
    pub fn set_value(&mut self, v: f32) {
        self.value = clampf(v, self.slider_min, self.slider_max);
    }

    /// `rna_ShapeKey_slider_min_set` and the `rna_ShapeKey_update_minmax` update.
    pub fn set_slider_min(&mut self, v: f32) {
        self.slider_min = clampf(v, -10.0, self.slider_max - SLIDER_TOL);
        self.update_minmax();
    }

    /// `rna_ShapeKey_slider_max_set` and the `rna_ShapeKey_update_minmax` update.
    pub fn set_slider_max(&mut self, v: f32) {
        self.slider_max = clampf(v, self.slider_min + SLIDER_TOL, 10.0);
        self.update_minmax();
    }

    fn update_minmax(&mut self) {
        if !(self.value >= self.slider_min && self.value <= self.slider_max) {
            self.value = clampf(self.value, self.slider_min, self.slider_max);
        }
    }

    fn to_json(&self) -> Value {
        json!({"name": self.name, "value": self.value, "slider_min": self.slider_min, "slider_max": self.slider_max,
               "mute": self.mute, "relative": self.relative, "vertex_group": self.vertex_group,
               "interpolation": self.interpolation, "lock_shape": self.lock_shape})
    }

    fn from_json(v: &Value) -> Block {
        let f = |k: &str, d: f32| v.get(k).and_then(Value::as_f64).map(|x| x as f32).unwrap_or(d);
        let s = |k: &str, d: &str| v.get(k).and_then(Value::as_str).unwrap_or(d).to_string();
        Block {
            name: s("name", ""),
            value: f("value", 0.0),
            slider_min: f("slider_min", 0.0),
            slider_max: f("slider_max", 1.0),
            mute: v.get("mute").and_then(Value::as_bool).unwrap_or(false),
            relative: v.get("relative").and_then(Value::as_u64).unwrap_or(0) as usize,
            vertex_group: s("vertex_group", ""),
            interpolation: s("interpolation", "KEY_LINEAR"),
            lock_shape: v.get("lock_shape").and_then(Value::as_bool).unwrap_or(false),
        }
    }
}

/// `CLAMP(a, b, c)`: `if a < b then b else if a > c then c`.
fn clampf(a: f32, lo: f32, hi: f32) -> f32 {
    if a < lo {
        lo
    } else if a > hi {
        hi
    } else {
        a
    }
}

/// The `Key` datablock of a mesh: `blocks[0]` is the reference key (its positions are the mesh
/// positions), `blocks[i]` for i >= 1 is `TopoMesh.shape_keys[i - 1]`.
#[derive(Clone, Debug, PartialEq)]
pub struct KeyInfo {
    /// `Key.name` (the glTF importer sets it to the mesh name).
    pub name: String,
    pub use_relative: bool,
    pub eval_time: f32,
    pub blocks: Vec<Block>,
}

impl KeyInfo {
    /// The state after the Blender glTF importer: `shape_key_add(name='Basis')` (value 1.0), then a
    /// key for each morph target with value 0.0.
    pub fn importer_default(m: &TopoMesh, name: &str) -> KeyInfo {
        let mut blocks = vec![Block { value: 1.0, ..Block::new("Basis") }];
        for k in &m.shape_keys {
            blocks.push(Block::new(&k.name));
        }
        KeyInfo { name: name.to_string(), use_relative: true, eval_time: 0.0, blocks }
    }

    pub fn names(&self) -> Vec<String> {
        self.blocks.iter().map(|b| b.name.clone()).collect()
    }

    pub fn index(&self, name: &str) -> Option<usize> {
        self.blocks.iter().position(|b| b.name == name)
    }

    fn to_json(&self) -> Value {
        json!({"name": self.name, "use_relative": self.use_relative, "eval_time": self.eval_time,
               "blocks": self.blocks.iter().map(Block::to_json).collect::<Vec<_>>()})
    }
}

/// True when the mesh has a `Key` (settings, or shape keys from a file).
pub fn has_key(m: &TopoMesh) -> bool {
    !m.shape_keys.is_empty() || m.extras.as_ref().and_then(|e| e.get(META)).is_some()
}

/// The `Key` of a mesh, or None. The blocks follow `TopoMesh.shape_keys` by name: a key that an op
/// added without settings gets the `BKE_keyblock_add` defaults; settings of removed keys drop out.
pub fn key_info(m: &TopoMesh) -> Option<KeyInfo> {
    let stored = m.extras.as_ref().and_then(|e| e.get(META));
    let Some(v) = stored else {
        if m.shape_keys.is_empty() {
            return None;
        }
        return Some(KeyInfo::importer_default(m, &m.name));
    };
    let blocks: Vec<Block> = v.get("blocks").and_then(Value::as_array).into_iter().flatten().map(Block::from_json).collect();
    let mut out = KeyInfo {
        name: v.get("name").and_then(Value::as_str).unwrap_or("Key").to_string(),
        use_relative: v.get("use_relative").and_then(Value::as_bool).unwrap_or(true),
        eval_time: v.get("eval_time").and_then(Value::as_f64).unwrap_or(0.0) as f32,
        blocks: Vec::new(),
    };
    out.blocks.push(blocks.first().cloned().unwrap_or_else(|| Block { value: 1.0, ..Block::new("Basis") }));
    for k in &m.shape_keys {
        let b = blocks.iter().skip(1).find(|b| b.name == k.name).cloned().unwrap_or_else(|| Block::new(&k.name));
        out.blocks.push(b);
    }
    let n = out.blocks.len();
    for b in out.blocks.iter_mut() {
        if b.relative >= n {
            b.relative = 0;
        }
    }
    Some(out)
}

/// Store the settings. The block names must be the reference name, then `TopoMesh.shape_keys` names.
pub fn set_key_info(m: &mut TopoMesh, k: &KeyInfo) {
    let mut e = match m.extras.take() {
        Some(Value::Object(o)) => o,
        _ => Map::new(),
    };
    e.insert(META.into(), k.to_json());
    m.extras = Some(Value::Object(e));
}

/// `BKE_object_shapekey_free`: remove the `Key` (settings and all key blocks).
pub fn clear(m: &mut TopoMesh) {
    m.shape_keys.clear();
    if let Some(Value::Object(o)) = m.extras.as_mut() {
        o.remove(META);
    }
    if matches!(&m.extras, Some(Value::Object(o)) if o.is_empty()) {
        m.extras = None;
    }
}

/// The positions of key block `i` (0 = reference = the mesh positions).
pub fn block_co(m: &TopoMesh, i: usize) -> &[[f32; 3]] {
    if i == 0 { &m.positions } else { &m.shape_keys[i - 1].co }
}

/// `BLI_uniquename(&key->block, kb, "Key", '.', ...)` with `BLI_string_split_name_number`.
pub fn unique_block_name(used: &[String], want: &str) -> String {
    let mut name = truncate_utf8(if want.is_empty() { "Key" } else { want }, NAME_MAX - 1);
    if !used.iter().any(|u| u == &name) {
        return name;
    }
    let (left, mut number) = split_name_number(&name);
    loop {
        number += 1;
        let num = format!(".{number:03}");
        let cand = if left.is_empty() || num.len() + 1 >= NAME_MAX { num.clone() } else { format!("{}{num}", truncate_utf8(&left, NAME_MAX - 1 - num.len())) };
        if !used.iter().any(|u| u == &cand) {
            name = cand;
            return name;
        }
    }
}

/// `BLI_string_split_name_number(name, '.')`.
fn split_name_number(name: &str) -> (String, i32) {
    let Some(di) = name.rfind('.') else { return (name.to_string(), 0) };
    if di + 1 < name.len() {
        let num = &name[di + 1..];
        if !num.bytes().all(|c| c.is_ascii_digit()) {
            return (name.to_string(), 0);
        }
        if let Ok(n) = num.parse::<i32>() {
            return (name[..di].to_string(), n);
        }
    }
    (name.to_string(), 0)
}

/// `BLI_strncpy_utf8`: at most `max` bytes, cut at a character boundary.
fn truncate_utf8(s: &str, max: usize) -> String {
    if s.len() <= max {
        return s.to_string();
    }
    let mut end = max;
    while !s.is_char_boundary(end) {
        end -= 1;
    }
    s[..end].to_string()
}

/// `get_weights_array`: the weight of `vgroup` for each vertex, or None (full weight) when the name
/// is empty, the mesh has no deform weights, or no group has the name.
pub fn vgroup_weights(m: &TopoMesh, vgroup: &str) -> Option<Vec<f32>> {
    if vgroup.is_empty() || m.dverts.is_empty() {
        return None;
    }
    let g = m.vertex_groups.iter().position(|n| n == vgroup)? as u32;
    Some(m.dverts.iter().map(|dv| dv.iter().find(|x| x.0 == g).map(|x| x.1).unwrap_or(0.0)).collect())
}

/// `key_evaluate_relative_float3` (`do_mesh_key` for `KEY_RELATIVE`): the reference positions plus
/// `weight * (key - relative key)` of each key that is not muted and has a value that is not 0.
/// The float operations and their order are the Blender ones (float32).
pub fn evaluate_relative(m: &TopoMesh, k: &KeyInfo) -> Vec<[f32; 3]> {
    let n = m.positions.len();
    let mut out = m.positions.clone();
    for (bi, kb) in k.blocks.iter().enumerate() {
        if bi == 0 {
            continue;
        }
        let from = block_co(m, bi);
        if kb.mute || from.len() != n {
            continue;
        }
        let curval = kb.value;
        if curval == 0.0 {
            continue;
        }
        if kb.relative >= k.blocks.len() {
            continue;
        }
        let reffrom = block_co(m, kb.relative);
        if reffrom.len() != n {
            continue;
        }
        let weights = vgroup_weights(m, &kb.vertex_group);
        for i in 0..n {
            let weight = match &weights {
                Some(w) => w[i] * curval,
                None => curval,
            };
            for c in 0..3 {
                out[i][c] += weight * (from[i][c] - reffrom[i][c]);
            }
        }
    }
    out
}

/// `BKE_key_evaluate_object` for a mesh: the mixed positions (relative keys). Absolute keys
/// (`use_relative` False) are not ported: they give the reference positions.
pub fn evaluate(m: &TopoMesh) -> Option<Vec<[f32; 3]>> {
    let k = key_info(m)?;
    if !k.use_relative {
        return Some(m.positions.clone());
    }
    Some(evaluate_relative(m, &k))
}

/// `Object.shape_key_add(name, from_mix)` (`insert_meshkey`, then the RNA `curval = 1.0` clamped to
/// the slider range). Returns the index of the new key block.
pub fn add_key(m: &mut TopoMesh, name: &str, from_mix: bool) -> usize {
    let existing = key_info(m);
    let newkey = existing.is_none();
    let mut k = existing.unwrap_or(KeyInfo { name: "Key".into(), use_relative: true, eval_time: 0.0, blocks: Vec::new() });
    let co = if newkey || !from_mix {
        m.positions.clone()
    } else if k.use_relative {
        evaluate_relative(m, &k)
    } else {
        m.positions.clone()
    };
    let name = unique_block_name(&k.names(), name);
    let mut b = Block::new(&name);
    b.set_value(1.0);
    k.blocks.push(b);
    if k.blocks.len() > 1 {
        m.shape_keys.push(ShapeKey { name, co });
    }
    set_key_info(m, &k);
    k.blocks.len() - 1
}

/// `BKE_object_shapekey_remove`: relative indices move, a removed reference key gives its place to
/// the next block, whose positions become the mesh positions. The last removal removes the `Key`.
pub fn remove_key(m: &mut TopoMesh, index: usize) -> Result<()> {
    let mut k = key_info(m).ok_or_else(|| Error::msg("the mesh has no shape keys"))?;
    if index >= k.blocks.len() {
        return Err(Error::msg(format!("shape key index {index} out of range ({} keys)", k.blocks.len())));
    }
    for rkb in k.blocks.iter_mut() {
        if rkb.relative == index {
            rkb.relative = 0;
        } else if rkb.relative >= index && rkb.relative > 0 {
            rkb.relative -= 1;
        }
    }
    k.blocks.remove(index);
    if index == 0 {
        if !m.shape_keys.is_empty() {
            let first = m.shape_keys.remove(0);
            if first.co.len() == m.positions.len() {
                m.positions = first.co;
            }
        }
    } else {
        m.shape_keys.remove(index - 1);
    }
    if k.blocks.is_empty() {
        clear(m);
        return Ok(());
    }
    set_key_info(m, &k);
    Ok(())
}

/// `BKE_keyblock_rename`: a unique name in the key block list. Returns the new name.
pub fn rename_key(m: &mut TopoMesh, index: usize, want: &str) -> Result<String> {
    let mut k = key_info(m).ok_or_else(|| Error::msg("the mesh has no shape keys"))?;
    if index >= k.blocks.len() {
        return Err(Error::msg(format!("shape key index {index} out of range ({} keys)", k.blocks.len())));
    }
    let others: Vec<String> = k.blocks.iter().enumerate().filter(|(i, _)| *i != index).map(|(_, b)| b.name.clone()).collect();
    let mut name = truncate_utf8(want, NAME_MAX - 1);
    if name.is_empty() || others.contains(&name) {
        name = unique_block_name(&others, &name);
    }
    k.blocks[index].name = name.clone();
    if index > 0 {
        m.shape_keys[index - 1].name = name.clone();
    }
    set_key_info(m, &k);
    Ok(name)
}

// ---------------------------------------------------------------------------------------------
// Normals of a key block
// ---------------------------------------------------------------------------------------------

/// `BKE_keyblock_mesh_calc_normals` with corner normals (`ShapeKey.normals_split_get`): the mesh
/// with the key positions, `normals_calc_faces`, then `normals_calc_corners` with the sharp edges,
/// sharp faces and custom normals of the mesh.
pub fn key_corner_normals(m: &TopoMesh, co: &[[f32; 3]]) -> Vec<[f32; 3]> {
    let t = TopoMesh {
        positions: co.to_vec(),
        edges: m.edges.clone(),
        face_offsets: m.face_offsets.clone(),
        corner_verts: m.corner_verts.clone(),
        corner_edges: m.corner_edges.clone(),
        sharp_face: m.sharp_face.clone(),
        sharp_edge: m.sharp_edge.clone(),
        custom_normals: m.custom_normals.clone(),
        ..Default::default()
    };
    let nf = t.faces_len();
    let fnorm: Vec<[f32; 3]> = (0..nf).map(|f| t.face_normal_true(f)).collect();
    t.normals_calc_corners(&fnorm, &t.sharp_edge, t.custom_normals.as_deref(), false).0
}

/// `ShapeKey.normals_vertex_get` (`normals_calc_verts` with the key positions).
pub fn key_vertex_normals(m: &TopoMesh, co: &[[f32; 3]]) -> Vec<[f32; 3]> {
    let mut t = TopoMesh { positions: co.to_vec(), face_offsets: m.face_offsets.clone(), corner_verts: m.corner_verts.clone(), ..Default::default() };
    t.edges = m.edges.clone();
    t.vertex_normals_true()
}

/// `ShapeKey.normals_polygon_get` (`normals_calc_faces` with the key positions).
pub fn key_face_normals(m: &TopoMesh, co: &[[f32; 3]]) -> Vec<[f32; 3]> {
    let t = TopoMesh { positions: co.to_vec(), face_offsets: m.face_offsets.clone(), corner_verts: m.corner_verts.clone(), ..Default::default() };
    (0..t.faces_len()).map(|f| t.face_normal_true(f)).collect()
}

// ---------------------------------------------------------------------------------------------
// glTF: importer weights, exporter morph targets
// ---------------------------------------------------------------------------------------------

/// The glTF importer settings of a mesh (`BlenderMesh.create` and `BlenderNode.set_morph_weights`):
/// `Key.name` = mesh name, Basis value 1.0, keys value 0.0, then the weights of the first node that
/// uses the mesh (or the mesh weights) with the slider range made larger when necessary.
pub fn import_key_info(scene: &Scene, mesh: usize, m: &TopoMesh) -> Option<KeyInfo> {
    if m.shape_keys.is_empty() {
        return None;
    }
    let mut k = KeyInfo::importer_default(m, &m.name);
    let names = shapekey_names(scene, mesh);
    let node_w = scene.nodes().iter().find(|n| n.get("mesh").and_then(Value::as_u64) == Some(mesh as u64)).and_then(|n| n.get("weights")).and_then(Value::as_array).filter(|a| !a.is_empty());
    let mesh_w = scene.meshes().get(mesh).and_then(|mj| mj.get("weights")).and_then(Value::as_array);
    let weights: Vec<f32> = node_w.or(mesh_w).into_iter().flatten().map(|w| w.as_f64().unwrap_or(0.0) as f32).collect();
    for (i, w) in weights.iter().enumerate() {
        let Some(Some(name)) = names.get(i) else { continue };
        let Some(bi) = k.index(name) else { continue };
        let kb = &mut k.blocks[bi];
        if *w < kb.slider_min {
            kb.set_slider_min(*w);
        }
        if *w > kb.slider_max {
            kb.set_slider_max(*w);
        }
        kb.set_value(*w);
    }
    Some(k)
}

/// `get_sk_exported`: not the first block, not muted, not relative to itself.
pub fn exported_blocks(k: &KeyInfo) -> Vec<usize> {
    (1..k.blocks.len()).filter(|&i| !k.blocks[i].mute && k.blocks[i].relative != i).collect()
}

/// Morph target data of a mesh with the Blender exporter rules (Z-up; `to_gltf` swaps the axes).
#[derive(Clone, Debug)]
pub struct MorphExport {
    /// `extras.targetNames` (an empty list is possible: Blender writes it when the `Key` has more
    /// than one block).
    pub names: Vec<String>,
    /// `mesh.weights` (the key values).
    pub weights: Vec<f32>,
    /// The positions of the relative key of the first exported key (the exporter `locs`). The
    /// exporter writes these as POSITION.
    pub base: Vec<[f32; 3]>,
    /// Position deltas of each exported key (`key - base`, NaN -> 0), one item for each vertex.
    pub locs: Vec<Vec<[f32; 3]>>,
    /// Exporter NORMAL when morph normals are on: the corner normals of the relative key of the first
    /// exported key, rounded to 4 digits, normalized, zero -> (0, 0, 1).
    pub base_normals: Option<Vec<[f32; 3]>>,
    /// Normal deltas of each exported key (rounded key normals, zero -> (0, 0, 1), minus
    /// `base_normals`), one item for each corner.
    pub normals: Vec<Vec<[f32; 3]>>,
}

/// numpy `np.round(x, 4)` on float32 (like `topomesh::round4`).
fn round4(x: f32) -> f32 {
    (x * 10000.0).round_ties_even() / 10000.0
}

/// `PrimitiveCreator.normalize_vecs` for one float32 row: `np.linalg.norm(axis=1)` (sqrt of
/// `(x*x + y*y) + z*z`), then a division where the norm is not 0.
fn normalize_vec(r: [f32; 3]) -> [f32; 3] {
    let l = ((r[0] * r[0] + r[1] * r[1]) + r[2] * r[2]).sqrt();
    if l != 0.0 { [r[0] / l, r[1] / l, r[2] / l] } else { r }
}

/// `np.nan_to_num` on float32: NaN -> 0, +-inf -> +-f32::MAX.
fn nan_to_num(x: f32) -> f32 {
    if x.is_nan() {
        0.0
    } else if x == f32::INFINITY {
        f32::MAX
    } else if x == f32::NEG_INFINITY {
        f32::MIN
    } else {
        x
    }
}

/// The exporter morph data, or None when the mesh has no `Key` (no morph targets, no weights, no
/// `targetNames`). `morph_normal`: `export_normals and export_morph_normal`.
pub fn morph_export(m: &TopoMesh, morph_normal: bool) -> Option<MorphExport> {
    let k = key_info(m)?;
    let ex = exported_blocks(&k);
    let names: Vec<String> = ex.iter().map(|&i| k.blocks[i].name.clone()).collect();
    let weights: Vec<f32> = ex.iter().map(|&i| k.blocks[i].value).collect();
    let n = m.positions.len();
    let ok = |co: &[[f32; 3]]| co.len() == n;
    if ex.is_empty() || !ex.iter().all(|&i| ok(block_co(m, i))) || !ok(block_co(m, k.blocks[ex[0]].relative)) {
        return Some(MorphExport { names, weights, base: m.positions.clone(), locs: vec![], base_normals: None, normals: vec![] });
    }
    let rel0 = k.blocks[ex[0]].relative;
    let base: Vec<[f32; 3]> = block_co(m, rel0).to_vec();
    let locs: Vec<Vec<[f32; 3]>> = ex
        .iter()
        .map(|&i| block_co(m, i).iter().zip(&base).map(|(a, b)| [nan_to_num(a[0] - b[0]), nan_to_num(a[1] - b[1]), nan_to_num(a[2] - b[2])]).collect())
        .collect();
    // A skinned mesh (Blender: an Armature modifier): the exporter transforms the normals with the
    // armature and object matrices and normalizes them again. hcsmith keeps the glTF skin with
    // identity object matrices, so only the second `normalize_vecs` changes the values.
    let skinned = !m.skin.is_empty();
    let (base_normals, normals) = if morph_normal && m.faces_len() > 0 {
        let bn: Vec<[f32; 3]> = key_corner_normals(m, &base)
            .into_iter()
            .map(|nv| {
                let mut v = normalize_vec([round4(nv[0]), round4(nv[1]), round4(nv[2])]);
                if skinned {
                    v = normalize_vec(v);
                }
                if v[0] == 0.0 && v[1] == 0.0 && v[2] == 0.0 { [v[0], v[1], 1.0] } else { v }
            })
            .collect();
        let ns: Vec<Vec<[f32; 3]>> = ex
            .iter()
            .map(|&i| {
                key_corner_normals(m, block_co(m, i))
                    .into_iter()
                    .zip(&bn)
                    .map(|(nv, b)| {
                        let mut r = [round4(nv[0]), round4(nv[1]), round4(nv[2])];
                        if skinned {
                            r = normalize_vec(r);
                        }
                        if r[0] == 0.0 && r[1] == 0.0 && r[2] == 0.0 {
                            r[2] = 1.0;
                        }
                        [r[0] - b[0], r[1] - b[1], r[2] - b[2]]
                    })
                    .collect()
            })
            .collect();
        (Some(bn), ns)
    } else {
        (None, vec![])
    };
    Some(MorphExport { names, weights, base, locs, base_normals, normals })
}

/// Write `weights` and `extras.targetNames` of a glTF mesh JSON like the Blender exporter
/// (`__gather_weights`, `__gather_extras`): both only when the `Key` has more than one block; an
/// empty weight list is not written. Other extras stay.
pub fn write_mesh_json(mesh_json: &mut Value, m: &TopoMesh, morph: bool) {
    let Some(o) = mesh_json.as_object_mut() else { return };
    o.remove("weights");
    if let Some(Value::Object(e)) = o.get_mut("extras") {
        e.remove("targetNames");
        if e.is_empty() {
            o.remove("extras");
        }
    }
    if !morph {
        return;
    }
    let Some(k) = key_info(m) else { return };
    if k.blocks.len() <= 1 {
        return;
    }
    let ex = exported_blocks(&k);
    let w: Vec<Value> = ex.iter().map(|&i| json!(k.blocks[i].value as f64)).collect();
    if !w.is_empty() {
        o.insert("weights".into(), Value::Array(w));
    }
    let names: Vec<Value> = ex.iter().map(|&i| json!(k.blocks[i].name)).collect();
    let e = o.entry("extras").or_insert_with(|| json!({}));
    if !e.is_object() {
        *e = json!({});
    }
    e.as_object_mut().unwrap().insert("targetNames".into(), Value::Array(names));
}

// ---------------------------------------------------------------------------------------------
// M3 sidecar: the key blocks of a converted .blend
// ---------------------------------------------------------------------------------------------

/// What `apply_sidecar` did for one mesh.
#[derive(Clone, Debug, Default)]
pub struct SidecarReport {
    pub key: String,
    pub blocks: usize,
    /// GLB vertices (the hcsmith mesh) and source vertices (the .blend mesh).
    pub verts: usize,
    pub source_verts: usize,
    /// GLB vertices whose source vertex is found by exact float32 data.
    pub exact: usize,
    /// GLB vertices with more than one source vertex of equal data and different key positions.
    pub ambiguous: usize,
    /// GLB vertices with no source vertex.
    pub missing: usize,
    /// Source vertices that no GLB vertex uses (loose vertices are not exported).
    pub unused_source: usize,
    /// For each GLB vertex: the source vertex index.
    pub map: Vec<u32>,
}

impl SidecarReport {
    pub fn to_json(&self) -> Value {
        json!({"key": self.key, "blocks": self.blocks, "verts": self.verts, "source_verts": self.source_verts,
               "exact": self.exact, "ambiguous": self.ambiguous, "missing": self.missing, "unused_source": self.unused_source})
    }
}

/// The Blender `matrix_world` (row-major 4x4 lists in the sidecar) of the object that the exporter
/// used for a skinned mesh: the exporter applies it to `locs` (`apply_mat_to_all`).
fn skinned_matrix(sc: &Sidecar, scene: &Scene, mesh: usize) -> Option<[[f64; 4]; 4]> {
    let node = scene.nodes().iter().find(|n| n.get("mesh").and_then(Value::as_u64) == Some(mesh as u64) && n.get("skin").is_some())?;
    let name = node.get("name").and_then(Value::as_str)?;
    let mw = sc.get("objects", name)?.get("matrix_world")?.as_array()?;
    let mut out = [[0f64; 4]; 4];
    for (r, row) in mw.iter().enumerate().take(4) {
        for (c, x) in row.as_array()?.iter().enumerate().take(4) {
            out[r][c] = x.as_f64()?;
        }
    }
    Some(out)
}

/// `apply_mat_to_all(matrix, vectors)` (float32 vectors, float64 matrix, cast back to float32).
fn apply_mat(mw: &[[f64; 4]; 4], v: [f32; 3]) -> [f32; 3] {
    let x = [v[0] as f64, v[1] as f64, v[2] as f64];
    let mut r = [0f32; 3];
    for i in 0..3 {
        r[i] = (x[0] * mw[i][0] + x[1] * mw[i][1] + x[2] * mw[i][2] + mw[i][3]) as f32;
    }
    r
}

fn bits3(v: [f32; 3]) -> [u32; 3] {
    [v[0].to_bits(), v[1].to_bits(), v[2].to_bits()]
}

/// Put the key blocks of the sidecar `Key` of glTF mesh `mesh` into `m` (the mesh as hcsmith
/// imported it from the GLB). The .blend positions are in the source vertex order; the GLB has its
/// own vertex order (glTF splits vertices at seams). For each GLB vertex the source vertex is the one
/// whose exporter data is equal in float32: POSITION = `apply_mat_to_all(matrix_world, basis)` for a
/// skinned mesh, else the basis, and each morph target co = POSITION + (key - POSITION).
/// The key positions and the reference positions (the mesh positions) then come from the sidecar
/// arrays, byte for byte. Returns None when the sidecar has no `Key` for the mesh.
pub fn apply_sidecar(sc: &Sidecar, scene: &Scene, mesh: usize, m: &mut TopoMesh) -> Result<Option<SidecarReport>> {
    let Some(mesh_name) = scene.meshes().get(mesh).and_then(|mj| mj.get("name")).and_then(Value::as_str) else { return Ok(None) };
    let Some(me) = sc.get("meshes", mesh_name) else { return Ok(None) };
    let Some(key) = me.get("shape_keys").and_then(|r| sc.resolve(r)) else { return Ok(None) };
    let kbs: Vec<Value> = key["keys"]["key_blocks"].as_array().cloned().unwrap_or_default();
    if kbs.is_empty() {
        return Ok(None);
    }
    let ref_name = key["keys"]["reference_key"].as_str().unwrap_or("");
    if kbs[0]["name"].as_str() != Some(ref_name) {
        return Err(Error::msg(format!("sidecar key {:?}: the reference key {ref_name:?} is not the first block", key["name"])));
    }
    let mut cos: Vec<Vec<[f32; 3]>> = Vec::with_capacity(kbs.len());
    for kb in &kbs {
        let a = sc.array(&kb["co"])?.to_f32()?;
        cos.push(a.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect());
    }
    let nsrc = cos[0].len();
    if cos.iter().any(|c| c.len() != nsrc) {
        return Err(Error::msg(format!("sidecar key {:?}: the key blocks have different lengths", key["name"])));
    }
    let names: Vec<String> = kbs.iter().map(|kb| kb["name"].as_str().unwrap_or("").to_string()).collect();
    // The GLB data in the hcsmith vertex order, before the bind pose (no skin).
    let (raw, _) = from_gltf_with(scene, mesh, None, &ImportOptions { skin_into_bind_pose: false, skinning: false })?;
    if raw.positions.len() != m.positions.len() {
        return Err(Error::msg(format!("mesh {mesh_name:?}: {} GLB vertices without skin, {} with skin", raw.positions.len(), m.positions.len())));
    }
    let mw = skinned_matrix(sc, scene, mesh);
    let tr = |v: [f32; 3]| match &mw {
        Some(mw) => apply_mat(mw, v),
        None => v,
    };
    // Exporter data of each source vertex.
    let src_pos: Vec<[f32; 3]> = cos[0].iter().map(|&v| tr(v)).collect();
    let morph_ix: Vec<(usize, usize)> = raw.shape_keys.iter().enumerate().filter_map(|(gi, sk)| names.iter().position(|n| n == &sk.name).filter(|&si| si > 0).map(|si| (gi, si))).collect();
    let src_morph = |si: usize, v: usize| -> [f32; 3] {
        let p = src_pos[v];
        let q = tr(cos[si][v]);
        let d = [nan_to_num(q[0] - p[0]), nan_to_num(q[1] - p[1]), nan_to_num(q[2] - p[2])];
        [p[0] + d[0], p[1] + d[1], p[2] + d[2]]
    };
    let mut by_pos: HashMap<[u32; 3], Vec<u32>> = HashMap::with_capacity(nsrc);
    for (i, p) in src_pos.iter().enumerate() {
        by_pos.entry(bits3(*p)).or_default().push(i as u32);
    }
    let mut rep = SidecarReport { key: key["name"].as_str().unwrap_or("").to_string(), blocks: kbs.len(), verts: raw.positions.len(), source_verts: nsrc, ..Default::default() };
    let mut map = vec![u32::MAX; raw.positions.len()];
    let mut used = vec![false; nsrc];
    for (j, p) in raw.positions.iter().enumerate() {
        let Some(cands) = by_pos.get(&bits3(*p)) else {
            rep.missing += 1;
            continue;
        };
        let good: Vec<u32> = cands.iter().copied().filter(|&v| morph_ix.iter().all(|&(gi, si)| bits3(src_morph(si, v as usize)) == bits3(raw.shape_keys[gi].co[j]))).collect();
        if good.is_empty() {
            rep.missing += 1;
            continue;
        }
        let v0 = good[0] as usize;
        if good.len() > 1 && good.iter().any(|&v| cos.iter().any(|c| bits3(c[v as usize]) != bits3(c[v0]))) {
            rep.ambiguous += 1;
        } else {
            rep.exact += 1;
        }
        map[j] = good[0];
        used[v0] = true;
    }
    rep.unused_source = used.iter().filter(|u| !**u).count();
    if rep.missing > 0 {
        return Err(Error::msg(format!("sidecar key {:?}: {} of {} GLB vertices have no source vertex", rep.key, rep.missing, rep.verts)));
    }
    // The key blocks: names, settings and positions of the .blend.
    let pick = |c: &Vec<[f32; 3]>| -> Vec<[f32; 3]> { map.iter().map(|&v| c[v as usize]).collect() };
    m.positions = pick(&cos[0]);
    m.shape_keys = (1..kbs.len()).map(|i| ShapeKey { name: names[i].clone(), co: pick(&cos[i]) }).collect();
    let blocks: Vec<Block> = kbs
        .iter()
        .map(|kb| Block {
            name: kb["name"].as_str().unwrap_or("").to_string(),
            value: kb["value"].as_f64().unwrap_or(0.0) as f32,
            slider_min: kb["slider_min"].as_f64().unwrap_or(0.0) as f32,
            slider_max: kb["slider_max"].as_f64().unwrap_or(1.0) as f32,
            mute: kb["mute"].as_bool().unwrap_or(false),
            relative: kb["relative_key"].as_str().and_then(|r| names.iter().position(|n| n == r)).unwrap_or(0),
            vertex_group: kb["vertex_group"].as_str().unwrap_or("").to_string(),
            interpolation: kb["interpolation"].as_str().unwrap_or("KEY_LINEAR").to_string(),
            lock_shape: kb["lock_shape"].as_bool().unwrap_or(false),
        })
        .collect();
    let info = KeyInfo {
        name: key["name"].as_str().unwrap_or("Key").to_string(),
        use_relative: key["use_relative"].as_bool().unwrap_or(true),
        eval_time: key["eval_time"].as_f64().unwrap_or(0.0) as f32,
        blocks,
    };
    set_key_info(m, &info);
    rep.map = map;
    Ok(Some(rep))
}

// ---------------------------------------------------------------------------------------------
// Op
// ---------------------------------------------------------------------------------------------

/// Add the shape key ops.
pub fn register(reg: &mut Registry) {
    reg.add(OpSpec {
        name: "shape_key_from_mesh",
        group: "rig",
        doc: "Add a shape key to `object` from the mesh of `target` (same vertex order and count; object-space positions, like Join as Shapes). \
              A first key adds the Basis. The glTF mesh gets morph targets, weights and targetNames like the Blender exporter.",
        params: vec![
            req("object", PType::Str, "object that gets the key"),
            req("target", PType::Str, "object whose mesh gives the key positions"),
            opt("name", PType::Str, json!(""), "key name (default: target name)"),
            opt("value", PType::Num, json!(0.0), "key value (glTF weight)"),
        ],
        run: Arc::new(|ctx, a| {
            let ob = ctx.scene.find_object(&a.str("object"))?;
            let tg = ctx.scene.find_object(&a.str("target"))?;
            let tmi = ctx.scene.node_mesh(tg).ok_or_else(|| Error::msg(format!("{:?} has no mesh", a.str("target"))))?;
            let (tm, _) = crate::topomesh::from_gltf(&ctx.scene, tmi)?;
            let mi = ctx.scene.make_mesh_unique(ob)?;
            let (mut m, _) = crate::topomesh::from_gltf(&ctx.scene, mi)?;
            if let Some(k) = import_key_info(&ctx.scene, mi, &m) {
                set_key_info(&mut m, &k);
            }
            if tm.positions.len() != m.positions.len() {
                return Err(Error::msg(format!("vertex counts differ: {} has {}, {} has {}", a.str("object"), m.positions.len(), a.str("target"), tm.positions.len())));
            }
            let name = a.opt_str("name").filter(|s| !s.is_empty()).unwrap_or_else(|| ctx.scene.node_name(tg));
            let value = a.num("value") as f32;
            let idx = add_key_from(&mut m, &name, &tm.positions, value);
            let prims = crate::topomesh::to_gltf(&m, &crate::topomesh::ExportOptions::default());
            ctx.scene.write_mesh(mi, &prims)?;
            write_mesh_json(&mut ctx.scene.array_mut("meshes")[mi], &m, true);
            let k = key_info(&m).unwrap();
            let moved = tm.positions.iter().zip(&m.positions).filter(|(a, b)| a != b).count();
            Ok(json!({"object": ctx.scene.node_name(ob), "key": k.blocks[idx].name, "index": idx, "keys": k.names(),
                      "moved_vertices": moved, "morph_targets": prims.iter().map(|p| p.targets.len()).max().unwrap_or(0)}))
        }),
    });
}

/// Join as Shapes for one target: a Basis first when the mesh has no `Key`, then a key with the given
/// positions and value. Returns the index of the new key block.
pub fn add_key_from(m: &mut TopoMesh, name: &str, co: &[[f32; 3]], value: f32) -> usize {
    if key_info(m).is_none() {
        add_key(m, "Basis", false);
    }
    let idx = add_key(m, name, false);
    m.shape_keys[idx - 1].co = co.to_vec();
    let mut k = key_info(m).unwrap();
    k.blocks[idx].set_value(value);
    set_key_info(m, &k);
    idx
}

#[cfg(test)]
mod tests {
    use super::*;

    fn quad() -> TopoMesh {
        TopoMesh::from_pydata("q", &[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]], &[], &[vec![0, 1, 2, 3]]).unwrap()
    }

    #[test]
    fn unique_names_like_blender() {
        let used = vec!["Key".to_string(), "Key.001".to_string()];
        assert_eq!(unique_block_name(&used, "Key"), "Key.002");
        assert_eq!(unique_block_name(&used, "Key.001"), "Key.002");
        assert_eq!(unique_block_name(&used, "Smile"), "Smile");
        assert_eq!(unique_block_name(&used, ""), "Key.002");
    }

    #[test]
    fn add_mix_remove() {
        let mut m = quad();
        assert_eq!(add_key(&mut m, "Basis", true), 0);
        assert!(m.shape_keys.is_empty());
        assert_eq!(add_key(&mut m, "Up", false), 1);
        for p in m.shape_keys[0].co.iter_mut() {
            p[2] = 1.0;
        }
        let mut k = key_info(&m).unwrap();
        assert_eq!(k.blocks[0].value, 1.0);
        assert_eq!(k.blocks[1].value, 1.0);
        k.blocks[1].set_value(0.25);
        set_key_info(&mut m, &k);
        let mix = evaluate(&m).unwrap();
        assert_eq!(mix[0][2], 0.25);
        // from_mix copies the mix.
        let i = add_key(&mut m, "Mix", true);
        assert_eq!(m.shape_keys[i - 1].co[2][2], 0.25);
        // Remove the reference: the next key gives the positions.
        remove_key(&mut m, 0).unwrap();
        assert_eq!(m.positions[0][2], 1.0);
        let k = key_info(&m).unwrap();
        assert_eq!(k.names(), vec!["Up", "Mix"]);
    }

    #[test]
    fn value_and_slider_rules() {
        let mut b = Block::new("k");
        b.set_value(2.0);
        assert_eq!(b.value, 1.0);
        b.set_slider_max(3.0);
        b.set_value(2.0);
        assert_eq!(b.value, 2.0);
        b.set_slider_max(1.5);
        assert_eq!(b.value, 1.5);
        b.set_slider_min(5.0);
        assert_eq!(b.slider_min, 1.5 - SLIDER_TOL);
    }

    #[test]
    fn morph_export_deltas() {
        let mut m = quad();
        add_key(&mut m, "Basis", false);
        let i = add_key(&mut m, "Up", false);
        m.shape_keys[i - 1].co[1] = [1.0, 0.0, 0.5];
        let e = morph_export(&m, true).unwrap();
        assert_eq!(e.names, vec!["Up"]);
        assert_eq!(e.locs[0][1], [0.0, 0.0, 0.5]);
        assert_eq!(e.normals.len(), 1);
        let mut j = json!({"name": "q", "primitives": []});
        write_mesh_json(&mut j, &m, true);
        assert_eq!(j["extras"]["targetNames"], json!(["Up"]));
        assert_eq!(j["weights"], json!([1.0]));
    }
}
