//! Ops registry: typed parameters with units, validation with errors that list valid choices, and
//! a runner that prints a compact JSON diff and self-check after each op. Plugin crates add ops
//! with `Registry::add`.

use crate::scene::Scene;
use crate::{Error, Result};
use glam::{DVec2, DVec3};
use serde_json::{Map, Value, json};
use std::path::{Path, PathBuf};
use std::sync::Arc;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PType {
    Str,
    Num,
    Int,
    Bool,
    Vec2,
    Vec3,
    Vec4,
    /// One string or a list of strings.
    StrList,
    /// A list of [u, v] points and arc objects (profiles).
    Points,
    /// A number or a list of 2 numbers (for example size_px).
    NumOrVec2,
    Any,
}

impl PType {
    pub fn name(&self) -> &'static str {
        match self {
            PType::Str => "string",
            PType::Num => "number",
            PType::Int => "integer",
            PType::Bool => "bool",
            PType::Vec2 => "[n,n]",
            PType::Vec3 => "[x,y,z]",
            PType::Vec4 => "[n,n,n,n]",
            PType::StrList => "string or [string]",
            PType::Points => "[[u,v] | {arc_to,center,dir}]",
            PType::NumOrVec2 => "n or [w,h]",
            PType::Any => "json",
        }
    }
}

#[derive(Clone, Debug)]
pub struct Param {
    pub name: &'static str,
    pub ty: PType,
    /// None = required. Some(Value::Null) = optional without default.
    pub default: Option<Value>,
    pub choices: &'static [&'static str],
    pub doc: &'static str,
}

pub fn req(name: &'static str, ty: PType, doc: &'static str) -> Param {
    Param { name, ty, default: None, choices: &[], doc }
}
pub fn opt(name: &'static str, ty: PType, default: Value, doc: &'static str) -> Param {
    Param { name, ty, default: Some(default), choices: &[], doc }
}
pub fn choice(name: &'static str, default: Option<&'static str>, choices: &'static [&'static str], doc: &'static str) -> Param {
    Param { name, ty: PType::Str, default: default.map(|d| json!(d)), choices, doc }
}

pub type OpFn = Arc<dyn Fn(&mut Ctx, &Args) -> Result<Value> + Send + Sync>;

#[derive(Clone)]
pub struct OpSpec {
    pub name: &'static str,
    pub group: &'static str,
    pub doc: &'static str,
    pub params: Vec<Param>,
    pub run: OpFn,
}

/// Validated op arguments (defaults filled).
pub struct Args {
    pub op: String,
    pub map: Map<String, Value>,
    pub given: Vec<String>,
}

impl Args {
    pub fn raw(&self, k: &str) -> &Value {
        self.map.get(k).unwrap_or(&Value::Null)
    }
    pub fn has(&self, k: &str) -> bool {
        !self.raw(k).is_null()
    }
    pub fn given(&self, k: &str) -> bool {
        self.given.iter().any(|g| g == k)
    }
    pub fn str(&self, k: &str) -> String {
        self.raw(k).as_str().unwrap_or("").to_string()
    }
    pub fn opt_str(&self, k: &str) -> Option<String> {
        self.raw(k).as_str().map(|s| s.to_string())
    }
    pub fn num(&self, k: &str) -> f64 {
        self.raw(k).as_f64().unwrap_or(0.0)
    }
    pub fn opt_num(&self, k: &str) -> Option<f64> {
        self.raw(k).as_f64()
    }
    pub fn int(&self, k: &str) -> i64 {
        self.raw(k).as_i64().unwrap_or(0)
    }
    pub fn bool(&self, k: &str) -> bool {
        self.raw(k).as_bool().unwrap_or(false)
    }
    pub fn vec(&self, k: &str) -> Vec<f64> {
        self.raw(k).as_array().map(|a| a.iter().map(|x| x.as_f64().unwrap_or(0.0)).collect()).unwrap_or_default()
    }
    pub fn vec3(&self, k: &str) -> DVec3 {
        let v = self.vec(k);
        DVec3::new(*v.first().unwrap_or(&0.0), *v.get(1).unwrap_or(&0.0), *v.get(2).unwrap_or(&0.0))
    }
    pub fn opt_vec3(&self, k: &str) -> Option<DVec3> {
        if self.has(k) { Some(self.vec3(k)) } else { None }
    }
    pub fn strs(&self, k: &str) -> Vec<String> {
        match self.raw(k) {
            Value::String(s) => vec![s.clone()],
            Value::Array(a) => a.iter().filter_map(|x| x.as_str().map(|s| s.to_string())).collect(),
            _ => vec![],
        }
    }
}

/// Run context: the scene and run settings.
pub struct Ctx {
    pub scene: Scene,
    /// Base folder for relative paths.
    pub base: PathBuf,
    pub warnings: Vec<String>,
    pub blender: String,
    /// Cut history for each object (boolean difference), to find a later union that fills a cut.
    pub cuts: std::collections::HashMap<String, crate::csgtools::CutHistory>,
}

impl Ctx {
    pub fn new(base: &Path) -> Ctx {
        Ctx { scene: Scene::new(), base: base.to_path_buf(), warnings: vec![], blender: std::env::var("HCSMITH_BLENDER").unwrap_or_else(|_| "blender".into()), cuts: Default::default() }
    }
    pub fn path(&self, p: &str) -> PathBuf {
        let pb = PathBuf::from(p);
        if pb.is_absolute() { pb } else { self.base.join(pb) }
    }
    pub fn warn(&mut self, s: impl Into<String>) {
        self.warnings.push(s.into());
    }
}

#[derive(Clone, Default)]
pub struct Registry {
    pub ops: Vec<OpSpec>,
}

fn check_type(op: &str, p: &Param, v: &Value) -> Result<Value> {
    let bad = |want: &str| Error::msg(format!("op '{op}': parameter '{}' must be {want} ({}), got {}", p.name, p.doc, short(v)));
    if v.is_null() {
        return Ok(Value::Null);
    }
    let nums = |n: usize| -> Result<Value> {
        let a = v.as_array().ok_or_else(|| bad(p.ty.name()))?;
        if a.len() != n || a.iter().any(|x| !x.is_number()) {
            return Err(bad(p.ty.name()));
        }
        Ok(v.clone())
    };
    let out = match p.ty {
        PType::Str => {
            let s = v.as_str().ok_or_else(|| bad("a string"))?;
            if !p.choices.is_empty() && !p.choices.contains(&s) {
                return Err(Error::msg(format!("op '{op}': bad value '{s}' for '{}'. Valid: {}", p.name, p.choices.join(", "))));
            }
            v.clone()
        }
        PType::Num => {
            if !v.is_number() {
                return Err(bad("a number"));
            }
            v.clone()
        }
        PType::Int => {
            if let Some(f) = v.as_f64() {
                if f.fract() == 0.0 {
                    json!(f as i64)
                } else {
                    return Err(bad("an integer"));
                }
            } else {
                return Err(bad("an integer"));
            }
        }
        PType::Bool => {
            if !v.is_boolean() {
                return Err(bad("true or false"));
            }
            v.clone()
        }
        PType::Vec2 => nums(2)?,
        PType::Vec3 => nums(3)?,
        PType::Vec4 => {
            let a = v.as_array().ok_or_else(|| bad("[r,g,b] or [r,g,b,a]"))?;
            if !(a.len() == 3 || a.len() == 4) || a.iter().any(|x| !x.is_number()) {
                return Err(bad("[r,g,b] or [r,g,b,a]"));
            }
            let mut a = a.clone();
            if a.len() == 3 {
                a.push(json!(1.0));
            }
            Value::Array(a)
        }
        PType::StrList => match v {
            Value::String(_) => v.clone(),
            Value::Array(a) if a.iter().all(|x| x.is_string()) => v.clone(),
            _ => return Err(bad("a string or a list of strings")),
        },
        PType::NumOrVec2 => {
            if v.is_number() {
                json!([v.clone(), v.clone()])
            } else {
                nums(2)?
            }
        }
        PType::Points | PType::Any => v.clone(),
    };
    Ok(out)
}

fn short(v: &Value) -> String {
    let s = v.to_string();
    if s.len() > 60 { format!("{}...", &s[..60]) } else { s }
}

impl Registry {
    pub fn add(&mut self, op: OpSpec) {
        self.ops.retain(|o| o.name != op.name);
        self.ops.push(op);
    }
    pub fn get(&self, name: &str) -> Option<&OpSpec> {
        self.ops.iter().find(|o| o.name == name)
    }
    pub fn names(&self) -> Vec<&'static str> {
        self.ops.iter().map(|o| o.name).collect()
    }

    /// Validate an op object and fill defaults.
    pub fn validate(&self, opv: &Value) -> Result<(&OpSpec, Args)> {
        let o = opv.as_object().ok_or_else(|| Error::msg(format!("an op must be a JSON object like {{\"op\": \"box\", ...}}, got {}", short(opv))))?;
        let name = o.get("op").and_then(|v| v.as_str()).ok_or_else(|| Error::msg(format!("op object has no \"op\" name. Valid ops: {}", self.names().join(", "))))?;
        let spec = self.get(name).ok_or_else(|| {
            let close: Vec<&str> = self.names().into_iter().filter(|n| n.contains(name) || name.contains(n)).collect();
            Error::msg(format!("unknown op '{name}'.{} Valid ops: {}", if close.is_empty() { String::new() } else { format!(" Did you mean: {}?", close.join(", ")) }, self.names().join(", ")))
        })?;
        let mut map = Map::new();
        let mut given = Vec::new();
        for k in o.keys() {
            if k == "op" || k == "comment" || k == "_" {
                continue;
            }
            if !spec.params.iter().any(|p| p.name == k) {
                let hint = unit_hint(k, spec);
                return Err(Error::msg(format!(
                    "op '{name}': unknown parameter '{k}'.{hint} Valid: {}",
                    spec.params.iter().map(|p| p.name).collect::<Vec<_>>().join(", ")
                )));
            }
        }
        for p in &spec.params {
            match o.get(p.name) {
                Some(v) if !v.is_null() => {
                    map.insert(p.name.into(), check_type(name, p, v)?);
                    given.push(p.name.to_string());
                }
                _ => match &p.default {
                    None => return Err(Error::msg(format!("op '{name}': missing required parameter '{}' ({}: {})", p.name, p.ty.name(), p.doc))),
                    Some(d) => {
                        map.insert(p.name.into(), check_type(name, p, d)?);
                    }
                },
            }
        }
        Ok((spec, Args { op: name.to_string(), map, given }))
    }
}

/// Suggest the parameter with a unit suffix when the agent forgot it (rot -> rot_deg).
fn unit_hint(k: &str, spec: &OpSpec) -> String {
    for p in &spec.params {
        if p.name.starts_with(k) && (p.name.ends_with("_deg") || p.name.ends_with("_m") || p.name.ends_with("_px") || p.name.ends_with("_s")) {
            return format!(" Did you mean '{}'? (units are part of the name)", p.name);
        }
    }
    String::new()
}

/// Short summary of one object for diffs (Z-up metres).
pub fn object_summary(scene: &Scene, node: usize, full_check: bool) -> Value {
    object_summary_at(scene, node, scene.world_matrices()[node], |_| full_check)
}

/// `object_summary` with the world matrix of the node (glTF space) given, so that a loop over many
/// objects reads the world matrices once. `full_check` gets the triangle count (one mesh read).
pub fn object_summary_at(scene: &Scene, node: usize, world: glam::DMat4, full_check: impl Fn(usize) -> bool) -> Value {
    let name = scene.node_name(node);
    let Ok((pos, tris)) = crate::inspect::object_world_tris_at(scene, node, world) else { return json!({"name": name}) };
    let full_check = full_check(tris.len());
    let mut mats = Vec::new();
    if let Some(m) = scene.node_mesh(node) {
        for p in scene.meshes()[m].get("primitives").and_then(|v| v.as_array()).into_iter().flatten() {
            if let Some(mi) = p.get("material").and_then(|v| v.as_u64()) {
                let n = scene.material_name(mi as usize);
                if !mats.contains(&n) {
                    mats.push(n);
                }
            }
        }
    }
    let r = |v: [f64; 3]| -> Value { json!([round4(v[0]), round4(v[1]), round4(v[2])]) };
    if full_check {
        let st = crate::inspect::analyze_tris(&pos, &tris, crate::inspect::DEFAULT_WELD_M, false);
        let mut o = json!({"name": name, "tris": st.tris, "size_m": r(st.size), "bbox_min_m": r(st.bbox_min), "bbox_max_m": r(st.bbox_max),
               "watertight": st.watertight, "boundary_edges": st.boundary_edges, "nonmanifold_edges": st.nonmanifold_edges_gt2,
               "shells": st.shells, "volume_m3": round6(st.signed_volume_m3), "materials": mats});
        if let Some(g) = st.genus {
            o["genus"] = json!(g);
        }
        if st.inconsistent_winding_edges > 0 {
            o["inconsistent_winding_edges"] = json!(st.inconsistent_winding_edges);
        }
        o
    } else {
        let mut lo = DVec3::splat(f64::INFINITY);
        let mut hi = DVec3::splat(f64::NEG_INFINITY);
        for p in &pos {
            lo = lo.min(*p);
            hi = hi.max(*p);
        }
        if pos.is_empty() {
            lo = DVec3::ZERO;
            hi = DVec3::ZERO;
        }
        json!({"name": name, "tris": tris.len(), "size_m": r((hi - lo).to_array()), "bbox_min_m": r(lo.to_array()), "bbox_max_m": r(hi.to_array()), "materials": mats})
    }
}

pub fn round4(x: f64) -> f64 {
    (x * 1e4).round() / 1e4
}
pub fn round6(x: f64) -> f64 {
    (x * 1e6).round() / 1e6
}

/// Signature of every object, to find what an op changed: name, node, world matrix and a key. The key is
/// the mesh JSON, the world matrix, the JSON of the materials of this object and the skin flag, as a compact
/// token stream: two keys are equal if and only if the JSON texts and the `{:?}` text of the matrix are equal. All names
/// and keys are in two shared buffers (no allocation for each object), and each mesh and each material is
/// encoded once for each walk, not once for each user.
struct Sigs {
    names: String,
    keys: Vec<u8>,
    items: Vec<SigItem>,
}

struct SigItem {
    node: usize,
    world: glam::DMat4,
    name: std::ops::Range<usize>,
    key: std::ops::Range<usize>,
}

impl Sigs {
    fn name(&self, k: usize) -> &str {
        &self.names[self.items[k].name.clone()]
    }
    fn key(&self, k: usize) -> &[u8] {
        &self.keys[self.items[k].key.clone()]
    }
}

fn signatures(scene: &Scene) -> Sigs {
    let insts = scene.instances();
    let (nodes, meshes, materials) = (scene.nodes(), scene.meshes(), scene.materials());
    let mut names = String::new();
    let mut keys = Vec::new();
    let mut mats = Vec::new();
    let mut mesh_at: Vec<Option<std::ops::Range<usize>>> = vec![None; meshes.len()];
    let mut mat_at: Vec<Option<std::ops::Range<usize>>> = vec![None; materials.len()];
    let mut items = Vec::with_capacity(insts.len());
    for i in &insts {
        let n0 = names.len();
        match nodes.get(i.node).and_then(|n| n.get("name")).and_then(|v| v.as_str()) {
            Some(s) => names.push_str(s),
            None => names.push_str(&scene.node_name(i.node)),
        }
        let k0 = keys.len();
        match meshes.get(i.mesh) {
            Some(m) => {
                keys.push(1);
                match mesh_at[i.mesh].clone() {
                    Some(r) => keys.extend_from_within(r),
                    None => {
                        let s0 = keys.len();
                        enc_value(m, &mut keys);
                        mesh_at[i.mesh] = Some(s0..keys.len());
                    }
                }
                // Materials of this object only (an op that adds other materials does not change it).
                for k in m.get("primitives").and_then(|v| v.as_array()).into_iter().flatten().filter_map(|p| p.get("material").and_then(|x| x.as_u64())) {
                    let k = k as usize;
                    if let Some(x) = materials.get(k) {
                        let r = mat_at[k].get_or_insert_with(|| {
                            let s0 = mats.len();
                            enc_value(x, &mut mats);
                            s0..mats.len()
                        });
                        keys.push(2);
                        keys.extend_from_slice(&mats[r.clone()]);
                    }
                }
            }
            None => keys.push(0),
        }
        keys.push(3);
        for x in i.world.to_cols_array() {
            // `{:?}` prints every NaN as "NaN": one token for all NaN bit patterns.
            keys.extend_from_slice(&(if x.is_nan() { f64::NAN.to_bits() } else { x.to_bits() }).to_le_bytes());
        }
        keys.push(i.skin.is_some() as u8);
        items.push(SigItem { node: i.node, world: i.world, name: n0..names.len(), key: k0..keys.len() });
    }
    Sigs { names, keys, items }
}

/// Token stream of a JSON value: equal streams for equal JSON texts. Numbers keep their kind (1 and 1.0
/// print differently); maps keep their key order (the text does too).
fn enc_value(v: &Value, out: &mut Vec<u8>) {
    match v {
        Value::Null => out.push(0),
        Value::Bool(b) => out.push(if *b { 2 } else { 1 }),
        Value::Number(n) => {
            if let Some(u) = n.as_u64() {
                out.push(3);
                out.extend_from_slice(&u.to_le_bytes());
            } else if let Some(i) = n.as_i64() {
                out.push(4);
                out.extend_from_slice(&i.to_le_bytes());
            } else {
                out.push(5);
                out.extend_from_slice(&n.as_f64().map(|f| f.to_bits()).unwrap_or(0).to_le_bytes());
            }
        }
        Value::String(s) => {
            out.push(6);
            enc_str(s, out);
        }
        Value::Array(a) => {
            out.push(7);
            out.extend_from_slice(&(a.len() as u64).to_le_bytes());
            for x in a {
                enc_value(x, out);
            }
        }
        Value::Object(o) => {
            out.push(8);
            out.extend_from_slice(&(o.len() as u64).to_le_bytes());
            for (k, x) in o {
                enc_str(k, out);
                enc_value(x, out);
            }
        }
    }
}

fn enc_str(s: &str, out: &mut Vec<u8>) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

/// FxHash (rustc): a fast hash for the name maps of one diff. The names come from the scene; the maps live
/// for one op only.
#[derive(Default, Clone, Copy)]
struct FxHasher(u64);

impl std::hash::Hasher for FxHasher {
    fn write(&mut self, bytes: &[u8]) {
        let mut c = bytes.chunks_exact(8);
        for w in &mut c {
            self.add(u64::from_le_bytes(w.try_into().unwrap()));
        }
        for &b in c.remainder() {
            self.add(b as u64);
        }
    }
    fn write_u8(&mut self, b: u8) {
        self.add(b as u64);
    }
    fn write_usize(&mut self, x: usize) {
        self.add(x as u64);
    }
    fn finish(&self) -> u64 {
        self.0
    }
}

impl FxHasher {
    fn add(&mut self, w: u64) {
        self.0 = (self.0.rotate_left(5) ^ w).wrapping_mul(0x51_7c_c1_b7_27_22_0a_95);
    }
}

type FxBuild = std::hash::BuildHasherDefault<FxHasher>;

#[derive(Clone, Debug)]
pub struct RunOptions {
    /// Stop at the first failed op (default true).
    pub stop_on_error: bool,
    /// Watertight check on changed objects up to this many triangles (bigger: size only).
    pub check_max_tris: usize,
}

impl Default for RunOptions {
    fn default() -> Self {
        RunOptions { stop_on_error: true, check_max_tris: 200_000 }
    }
}

/// Run one op object; returns the JSON line for it.
pub fn run_one(reg: &Registry, ctx: &mut Ctx, i: usize, opv: &Value, ro: &RunOptions) -> Value {
    run_one_sigs(reg, ctx, i, opv, ro, None).0
}

/// `run_one` with the signatures of the scene before the op when the caller has them (the signatures after
/// the previous op, with no change to the scene between). Returns the signatures after the op (None when the
/// op failed: a failed op can leave a partial change).
fn run_one_sigs(reg: &Registry, ctx: &mut Ctx, i: usize, opv: &Value, ro: &RunOptions, before: Option<Sigs>) -> (Value, Option<Sigs>) {
    let t0 = std::time::Instant::now();
    let before = before.unwrap_or_else(|| signatures(&ctx.scene));
    ctx.warnings.clear();
    let res = reg.validate(opv).and_then(|(spec, args)| (spec.run)(ctx, &args).map(|r| (args.op.clone(), r)));
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    let opname = opv.get("op").and_then(|v| v.as_str()).unwrap_or("?").to_string();
    match res {
        Ok((op, result)) => {
            let after = signatures(&ctx.scene);
            // Indices into `after.items`.
            let mut changed = Vec::new();
            let mut added = Vec::new();
            // Hash lookups by name (first entry of a name wins, as a linear find did): one pass over each list,
            // not a scan of `before` for each object (technique of Angelo 2.3.0 `object_delete_exec`).
            let mut before_by_name: std::collections::HashMap<&str, usize, FxBuild> = std::collections::HashMap::with_capacity_and_hasher(before.items.len(), FxBuild::default());
            for k in 0..before.items.len() {
                before_by_name.entry(before.name(k)).or_insert(k);
            }
            for k in 0..after.items.len() {
                match before_by_name.get(after.name(k)) {
                    Some(&b) if before.key(b) == after.key(k) => {}
                    Some(_) => changed.push(k),
                    None => added.push(k),
                }
            }
            let after_names: std::collections::HashSet<&str, FxBuild> = (0..after.items.len()).map(|k| after.name(k)).collect();
            let removed: Vec<String> = (0..before.items.len()).map(|k| before.name(k)).filter(|b| !after_names.contains(b)).map(String::from).collect();
            // The cut history stays valid only while boolean is the only op that changes the object.
            for r in &removed {
                ctx.cuts.remove(r);
            }
            if op != "boolean" {
                for &k in &changed {
                    ctx.cuts.remove(after.name(k));
                }
            }
            // The world matrix of each object comes from the signature walk (no other pass over the scene), and
            // each summary reads the mesh once.
            let summ = |k: usize| object_summary_at(&ctx.scene, after.items[k].node, after.items[k].world, |tris| tris <= ro.check_max_tris);
            let mut line = Map::new();
            line.insert("i".into(), json!(i));
            line.insert("op".into(), json!(op));
            line.insert("ok".into(), json!(true));
            line.insert("ms".into(), json!((ms * 10.0).round() / 10.0));
            if !result.is_null() {
                line.insert("result".into(), result);
            }
            if !added.is_empty() {
                line.insert("added".into(), Value::Array(added.iter().map(|&k| summ(k)).collect()));
            }
            if !changed.is_empty() {
                line.insert("changed".into(), Value::Array(changed.iter().map(|&k| summ(k)).collect()));
            }
            if !removed.is_empty() {
                line.insert("removed".into(), json!(removed));
            }
            if !ctx.warnings.is_empty() {
                line.insert("warnings".into(), json!(ctx.warnings));
            }
            (Value::Object(line), Some(after))
        }
        Err(e) => (json!({"i": i, "op": opname, "ok": false, "ms": (ms * 10.0).round() / 10.0, "error": e.0}), None),
    }
}

/// Run a list of ops. Returns one JSON line per op that ran. The signatures after one op are the signatures
/// before the next op: nothing changes the scene between two ops of the list.
pub fn run_ops(reg: &Registry, ctx: &mut Ctx, ops: &[Value], ro: &RunOptions, mut emit: impl FnMut(&Value)) -> bool {
    let mut all_ok = true;
    let mut sigs = None;
    for (i, op) in ops.iter().enumerate() {
        let (line, after) = run_one_sigs(reg, ctx, i, op, ro, sigs.take());
        sigs = after;
        let ok = line.get("ok").and_then(|v| v.as_bool()).unwrap_or(false);
        emit(&line);
        if !ok {
            all_ok = false;
            if ro.stop_on_error {
                break;
            }
        }
    }
    all_ok
}

/// Parse a profile list: [u,v] points and {"arc_to":[u,v],"center":[u,v],"dir":"ccw"|"cw"}.
pub fn parse_points(v: &Value) -> Result<Vec<crate::model::ProfileItem>> {
    use crate::model::ProfileItem;
    let a = v.as_array().ok_or_else(|| Error::msg("points must be a list like [[u,v], [u,v], ...]"))?;
    let mut out = Vec::new();
    for (k, it) in a.iter().enumerate() {
        if let Some(p) = it.as_array() {
            if p.len() != 2 || !p.iter().all(|x| x.is_number()) {
                return Err(Error::msg(format!("points[{k}] must be [u,v] (two numbers, metres)")));
            }
            out.push(ProfileItem::Point(DVec2::new(p[0].as_f64().unwrap(), p[1].as_f64().unwrap())));
        } else if let Some(o) = it.as_object() {
            let g = |key: &str| -> Result<DVec2> {
                let p = o.get(key).and_then(|x| x.as_array()).ok_or_else(|| Error::msg(format!("points[{k}]: arc needs '{key}': [u,v]")))?;
                if p.len() != 2 {
                    return Err(Error::msg(format!("points[{k}]: '{key}' must be [u,v]")));
                }
                Ok(DVec2::new(p[0].as_f64().unwrap_or(0.0), p[1].as_f64().unwrap_or(0.0)))
            };
            for key in o.keys() {
                if !["arc_to", "center", "dir"].contains(&key.as_str()) {
                    return Err(Error::msg(format!("points[{k}]: unknown arc key '{key}'. Valid: arc_to, center, dir")));
                }
            }
            let dir = o.get("dir").and_then(|x| x.as_str()).unwrap_or("ccw");
            if dir != "ccw" && dir != "cw" {
                return Err(Error::msg(format!("points[{k}]: bad dir '{dir}'. Valid: ccw, cw (seen with +u right, +v up)")));
            }
            out.push(ProfileItem::Arc { to: g("arc_to")?, center: g("center")?, ccw: dir == "ccw" });
        } else {
            return Err(Error::msg(format!("points[{k}] must be [u,v] or {{\"arc_to\":[u,v],\"center\":[u,v],\"dir\":\"ccw\"}}")));
        }
    }
    Ok(out)
}

#[cfg(test)]
mod signature_tests {
    //! `signatures` (token key) against a test-only copy of the old string key. Two objects have equal token
    //! keys if and only if all parts of the old key are equal, with the material texts as a list. The old key
    //! joins the material JSON texts with no separator, so two different lists of number materials can give
    //! the same old key (`[1, 23]` and `[12, 3]` both give "123"). That is the only class where the two keys
    //! do not agree. The test uses a corpus of scenes. It does not examine NaN values with different bits (see
    //! `nan_world`).
    use super::*;

    /// The old signature, copied from main 0fae1c8 with no change (only the name).
    fn old_signatures(scene: &Scene) -> Vec<(String, usize, String)> {
        let w = scene.world_matrices();
        scene
            .instances()
            .iter()
            .map(|i| {
                let m = scene.meshes().get(i.mesh);
                let mesh = m.map(|m| m.to_string()).unwrap_or_default();
                // Materials of this object only (an op that adds other materials does not change it).
                let mats: String = m
                    .and_then(|m| m.get("primitives"))
                    .and_then(|v| v.as_array())
                    .into_iter()
                    .flatten()
                    .filter_map(|p| p.get("material").and_then(|x| x.as_u64()))
                    .filter_map(|k| scene.materials().get(k as usize).map(|x| x.to_string()))
                    .collect();
                (scene.node_name(i.node), i.node, format!("{mesh}|{:?}|{mats}|{}", w[i.node].to_cols_array(), i.skin.is_some()))
            })
            .collect()
    }

    /// The parts of the old key of each object: mesh text, matrix text, material texts (a list, not joined)
    /// and skin flag. `items` makes sure that the parts give the old key of `old_signatures`.
    type Parts = (String, String, Vec<String>, bool);

    fn old_parts(scene: &Scene) -> Vec<Parts> {
        let w = scene.world_matrices();
        scene
            .instances()
            .iter()
            .map(|i| {
                let m = scene.meshes().get(i.mesh);
                let mats = m
                    .and_then(|m| m.get("primitives"))
                    .and_then(|v| v.as_array())
                    .into_iter()
                    .flatten()
                    .filter_map(|p| p.get("material").and_then(|x| x.as_u64()))
                    .filter_map(|k| scene.materials().get(k as usize).map(|x| x.to_string()))
                    .collect();
                (m.map(|m| m.to_string()).unwrap_or_default(), format!("{:?}", w[i.node].to_cols_array()), mats, i.skin.is_some())
            })
            .collect()
    }

    struct Item {
        /// Scene index and object name, for the assert messages.
        label: String,
        old: String,
        new: Vec<u8>,
        parts: Parts,
    }

    /// The objects of all scenes. The names and nodes of the token signature must be the old ones.
    fn items(scenes: &[Scene]) -> Vec<Item> {
        let mut out = Vec::new();
        for (i, s) in scenes.iter().enumerate() {
            let (old, new, parts) = (old_signatures(s), signatures(s), old_parts(s));
            assert_eq!(old.len(), new.items.len());
            for (k, ((name, node, key), p)) in old.into_iter().zip(parts).enumerate() {
                assert_eq!((name.as_str(), node), (new.name(k), new.items[k].node));
                assert_eq!(key, format!("{}|{}|{}|{}", p.0, p.1, p.2.concat(), p.3));
                out.push(Item { label: format!("scene {i} {name}"), old: key, new: new.key(k).to_vec(), parts: p });
            }
        }
        out
    }

    const NAME: &str = "Boîte|\"雪\"\\";

    /// A temporary folder that is removed also when the test fails.
    struct TempDir(PathBuf);

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    /// Run the ops on a new context in `dir` and return a copy of the scene after each op. The ops in `fail`
    /// must fail. Each op runs with `run_one`: only the scenes are of interest here.
    fn run_seq(dir: &Path, ops: &[Value], fail: &[usize]) -> Vec<Scene> {
        let reg = crate::registry();
        let ro = RunOptions { stop_on_error: false, ..Default::default() };
        let mut ctx = Ctx::new(dir);
        let mut out = Vec::new();
        for (i, op) in ops.iter().enumerate() {
            let line = run_one(&reg, &mut ctx, i, op, &ro);
            assert_eq!(line["ok"], json!(!fail.contains(&i)), "{line}");
            out.push(ctx.scene.clone());
        }
        out
    }

    fn mesh_of(s: &Scene, name: &str) -> usize {
        s.node_mesh(s.find_object(name).unwrap()).unwrap()
    }

    /// The object NAME gets `n` primitives (copies of its first primitive) with materials 0..n, and the
    /// scene gets the material list `mats`.
    fn with_materials(base: &Scene, n: usize, mats: Value) -> Scene {
        let mut s = base.clone();
        let m = mesh_of(&s, NAME);
        let prims = s.doc_mut()["meshes"][m]["primitives"].as_array_mut().unwrap();
        let first = prims[0].clone();
        *prims = (0..n)
            .map(|k| {
                let mut p = first.clone();
                p["material"] = json!(k);
                p
            })
            .collect();
        s.doc_mut()["materials"] = mats;
        s
    }

    /// JSON edge cases: a matrix with a signed zero, empty and nested JSON values, and
    /// unicode in the mesh and material extras. The scene also has a node with no name, an empty name and a
    /// name used two times (`items` compares the names).
    fn edge(base: &Scene, number: Value, signed: f64) -> Scene {
        let mut s = with_materials(base, 2, json!([{"name": "m0"}, {"name": "m1"}]));
        let n: Vec<usize> = [NAME, "n1", "n2", "n3"].iter().map(|x| s.find_object(x).unwrap()).collect();
        let m = mesh_of(&s, NAME);
        let d = s.doc_mut();
        d["nodes"][n[1]].as_object_mut().unwrap().remove("name");
        d["nodes"][n[2]]["name"] = json!("");
        d["nodes"][n[3]]["name"] = json!(NAME);
        let n0 = d["nodes"][n[0]].as_object_mut().unwrap();
        n0.remove("translation");
        n0.insert("matrix".into(), json!([1, signed, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]));
        d["meshes"][m]["extras"] = json!({"雪|\"\\": [null, true, "", [], {}, ["|", "\n", number]]});
        d["materials"][0]["extras"] = json!({"number": number, "unicode": "雪"});
        s
    }

    /// A parent and a child matrix with 1e308 entries: inf + -inf gives NaN in the world matrix of NAME. The
    /// arithmetic gives the same NaN bits each time, so these scenes test that NaN keys are equal, not the
    /// NaN normalisation of `signatures` (JSON cannot hold a NaN with other bits).
    fn nan_world(base: &Scene, x: f64) -> Scene {
        let mut s = base.clone();
        let n = s.find_object(NAME).unwrap();
        let d = s.doc_mut();
        let p = d["nodes"].as_array().unwrap().len();
        let n0 = d["nodes"][n].as_object_mut().unwrap();
        n0.remove("translation");
        n0.insert("matrix".into(), json!([1e308, -1e308, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, x, 0, 0, 1]));
        let parent = json!({"name": "P", "matrix": [1e308, 1e308, 0, 0, 1e308, 1e308, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1], "children": [n]});
        d["nodes"].as_array_mut().unwrap().push(parent);
        for r in d["scenes"][0]["nodes"].as_array_mut().unwrap() {
            if *r == json!(n) {
                *r = json!(p);
            }
        }
        assert!(s.world_matrices()[n].to_cols_array().iter().any(|v| v.is_nan()));
        s
    }

    /// NAME, n1 and n2 use one mesh, and two of its three primitives use material 0 (the cached mesh and
    /// material entries of `signatures`).
    fn shared(base: &Scene, mats: Value) -> Scene {
        let mut s = with_materials(base, 3, mats);
        let m = mesh_of(&s, NAME);
        let (n1, n2) = (s.find_object("n1").unwrap(), s.find_object("n2").unwrap());
        let d = s.doc_mut();
        d["meshes"][m]["primitives"][2]["material"] = json!(0);
        d["nodes"][n1]["mesh"] = json!(m);
        d["nodes"][n2]["mesh"] = json!(m);
        s
    }

    /// The keys of all object pairs of a corpus of scenes.
    #[test]
    fn token_key_equal_iff_parts_equal_old_key_collides_on_numbers() {
        let dir = TempDir(std::env::temp_dir().join(format!("hcsmith-sig-tests-{}", std::process::id())));
        std::fs::create_dir_all(&dir.0).unwrap();
        let bx = |name: &str| json!({"op": "box", "name": name, "size_m": [1, 1, 1]});
        let mut scenes = Vec::new();
        // The scenes of three op sequences: ordinary ops, a failed op that changes the scene, a failed box.
        scenes.extend(run_seq(
            &dir.0,
            &[
                bx(NAME),
                bx("B"),
                json!({"op": "material", "name": "red|雪", "objects": NAME}),
                json!({"op": "transform", "objects": "B", "move_m": [1, 2, 3], "apply": "node"}),
                json!({"op": "duplicate", "object": "B", "name": "copy", "move_m": [1, 1, 0]}),
                json!({"op": "rename", "object": "B", "name": "C"}),
                json!({"op": "delete", "objects": ["C"]}),
                json!({"op": "save", "path": "roundtrip.glb"}),
                json!({"op": "load", "path": "roundtrip.glb"}),
                json!({"op": "new"}),
            ],
            &[],
        ));
        scenes.extend(run_seq(
            &dir.0,
            &[
                bx("A"),
                json!({"op": "material", "name": "m", "objects": "A", "base_color": [0.8, 0.1, 0.1, 1]}),
                json!({"op": "material", "name": "m", "objects": "missing", "base_color": [0.1, 0.8, 0.1, 1]}),
                json!({"op": "material", "name": "m", "base_color": [0.1, 0.8, 0.1, 1]}),
                json!({"op": "material", "name": "m", "base_color": [0.1, 0.1, 0.8, 1]}),
            ],
            &[2],
        ));
        scenes.extend(run_seq(&dir.0, &[bx("A"), bx("A"), bx("B")], &[1]));

        // The base of the JSON cases: four objects.
        let boxes: Vec<Value> = [NAME, "n1", "n2", "n3"]
            .iter()
            .enumerate()
            .map(|(k, n)| json!({"op": "box", "name": n, "size_m": [1, 1, 1], "center_m": [k, 0, 0]}))
            .collect();
        let base = run_seq(&dir.0, &boxes, &[]).pop().unwrap();

        // JSON values, signed zero in the world matrix and in the JSON.
        for (number, signed) in [(json!(1), -0.0), (json!(1.0), 0.0), (json!(1), 0.0), (json!(-0.0), -0.0), (json!(0.0), -0.0)] {
            scenes.push(edge(&base, number, signed));
        }
        // NaN in the world matrix (two times the same scene, then a scene with another translation).
        scenes.extend([nan_world(&base, 0.0), nan_world(&base, 0.0), nan_world(&base, 2.0)]);
        // Many materials: 40 primitives, then one material changed, then two materials in the other order.
        let many: Vec<Value> = (0..40).map(|k| json!({"name": format!("m{k}"), "extras": {"k": k}})).collect();
        scenes.push(with_materials(&base, 40, json!(many)));
        let mut changed = many.clone();
        changed[17]["extras"]["k"] = json!(17.5);
        scenes.push(with_materials(&base, 40, json!(changed)));
        let mut swapped = many.clone();
        swapped.swap(3, 4);
        scenes.push(with_materials(&base, 40, json!(swapped)));
        // A shared mesh and a shared material, then the shared material changed.
        scenes.push(shared(&base, json!([{"name": "a"}, {"name": "b"}, {"name": "c"}])));
        scenes.push(shared(&base, json!([{"name": "a", "extras": 1}, {"name": "b"}, {"name": "c"}])));
        // Scalar material entries: number lists that join to the same old text, and other scalar entries that
        // the old key keeps apart.
        for mats in [
            json!([1, 23]),
            json!([12, 3]),
            json!([1, 23, 0]),
            json!([-1, 23]),
            json!([-12, 3]),
            json!([1.0, 23]),
            json!(["a", "b"]),
            json!(["ab", ""]),
            json!([true, null]),
            json!([[], {}]),
            json!([{}, []]),
        ] {
            scenes.push(with_materials(&base, 2, mats));
        }
        // Odd references: a mesh index out of range, an empty mesh, a material key that is not an index, a
        // material index out of range, and a skin.
        let mut odd = base.clone();
        let (n1, n3) = (odd.find_object("n1").unwrap(), odd.find_object("n3").unwrap());
        let (m0, m2, m3) = (mesh_of(&odd, NAME), mesh_of(&odd, "n2"), mesh_of(&odd, "n3"));
        let d = odd.doc_mut();
        d["nodes"][n1]["mesh"] = json!(99);
        d["meshes"][m2] = json!({});
        d["meshes"][m0]["primitives"][0]["material"] = json!("x");
        scenes.push(odd.clone());
        let d = odd.doc_mut();
        d["meshes"][m3]["primitives"][0]["material"] = json!(99);
        d["nodes"][n3]["skin"] = json!(0);
        scenes.push(odd);

        let all = items(&scenes);
        let mut collisions = std::collections::BTreeSet::new();
        for a in 0..all.len() {
            for b in a + 1..all.len() {
                let (x, y) = (&all[a], &all[b]);
                let new_eq = x.new == y.new;
                // The token key keeps every part of the old key apart, and each material text apart.
                assert_eq!(new_eq, x.parts == y.parts, "{} / {}", x.label, y.label);
                if new_eq == (x.old == y.old) {
                    continue;
                }
                // The only difference: equal old keys and different token keys. The material texts differ as
                // lists but join to the same text (a number text next to another number text).
                assert_eq!((&x.parts.0, &x.parts.1, x.parts.3), (&y.parts.0, &y.parts.1, y.parts.3), "{} / {}", x.label, y.label);
                let mut pair = [x.parts.2.join(","), y.parts.2.join(",")];
                pair.sort();
                collisions.insert(pair);
            }
        }
        // [1, 23, 0] gives the same material texts as [1, 23]: its third material has no user.
        let expected: std::collections::BTreeSet<[String; 2]> =
            [["-1,23", "-12,3"], ["1,23", "12,3"]].iter().map(|p| p.map(String::from)).collect();
        assert_eq!(collisions, expected);
    }
}
