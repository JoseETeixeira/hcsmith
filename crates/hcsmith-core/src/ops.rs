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
    let name = scene.node_name(node);
    let Ok((pos, tris)) = crate::inspect::object_world_tris(scene, node) else { return json!({"name": name}) };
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

/// Signature of every object (to find what an op changed).
fn signatures(scene: &Scene) -> Vec<(String, usize, String)> {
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
    let t0 = std::time::Instant::now();
    let before = signatures(&ctx.scene);
    ctx.warnings.clear();
    let res = reg.validate(opv).and_then(|(spec, args)| (spec.run)(ctx, &args).map(|r| (args.op.clone(), r)));
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    let opname = opv.get("op").and_then(|v| v.as_str()).unwrap_or("?").to_string();
    match res {
        Ok((op, result)) => {
            let after = signatures(&ctx.scene);
            let mut changed = Vec::new();
            let mut added = Vec::new();
            // Hash lookups by name (first entry of a name wins, as a linear find did): one pass over each list,
            // not a scan of `before` for each object (technique of Angelo 2.3.0 `object_delete_exec`).
            let mut before_by_name: std::collections::HashMap<&str, &str> = std::collections::HashMap::with_capacity(before.len());
            for b in &before {
                before_by_name.entry(b.0.as_str()).or_insert(b.2.as_str());
            }
            for (name, node, sig) in &after {
                match before_by_name.get(name.as_str()) {
                    Some(b) if *b == sig.as_str() => {}
                    Some(_) => changed.push(*node),
                    None => added.push(*node),
                }
            }
            let after_names: std::collections::HashSet<&str> = after.iter().map(|a| a.0.as_str()).collect();
            let removed: Vec<String> = before.iter().filter(|b| !after_names.contains(b.0.as_str())).map(|b| b.0.clone()).collect();
            // The cut history stays valid only while boolean is the only op that changes the object.
            for r in &removed {
                ctx.cuts.remove(r);
            }
            if op != "boolean" {
                for &n in &changed {
                    let nm = ctx.scene.node_name(n);
                    ctx.cuts.remove(&nm);
                }
            }
            let summ = |n: usize| {
                let tris = crate::inspect::object_world_tris(&ctx.scene, n).map(|t| t.1.len()).unwrap_or(0);
                object_summary(&ctx.scene, n, tris <= ro.check_max_tris)
            };
            let mut line = Map::new();
            line.insert("i".into(), json!(i));
            line.insert("op".into(), json!(op));
            line.insert("ok".into(), json!(true));
            line.insert("ms".into(), json!((ms * 10.0).round() / 10.0));
            if !result.is_null() {
                line.insert("result".into(), result);
            }
            if !added.is_empty() {
                line.insert("added".into(), Value::Array(added.iter().map(|&n| summ(n)).collect()));
            }
            if !changed.is_empty() {
                line.insert("changed".into(), Value::Array(changed.iter().map(|&n| summ(n)).collect()));
            }
            if !removed.is_empty() {
                line.insert("removed".into(), json!(removed));
            }
            if !ctx.warnings.is_empty() {
                line.insert("warnings".into(), json!(ctx.warnings));
            }
            Value::Object(line)
        }
        Err(e) => json!({"i": i, "op": opname, "ok": false, "ms": (ms * 10.0).round() / 10.0, "error": e.0}),
    }
}

/// Run a list of ops. Returns one JSON line per op that ran.
pub fn run_ops(reg: &Registry, ctx: &mut Ctx, ops: &[Value], ro: &RunOptions, mut emit: impl FnMut(&Value)) -> bool {
    let mut all_ok = true;
    for (i, op) in ops.iter().enumerate() {
        let line = run_one(reg, ctx, i, op, ro);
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
