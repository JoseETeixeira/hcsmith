//! The agent-facing op `cloth_sim`. Z-up world metres in all parameters and reports.

use crate::cloth::{Cloth, ClothInput, Settings, blender_edges};
use crate::collision::{Collider, THREADS};
use crate::sdf::Sdf;
use crate::xpbd::{Xpbd, XpbdSettings};
use glam::{DMat4, DVec3};
use hcsmith_core::builtin::local_to_zup;
use hcsmith_core::ops::{Args, Ctx, OpSpec, PType, Param, Registry, choice, opt, req};
use hcsmith_core::{Error, MeshData, Result, Scene};
use serde_json::{Value, json};
use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::Ordering;

const SOLVERS: &[&str] = &["implicit", "xpbd"];

const OP_DOC: &str = "Cloth simulation of one triangle-mesh object (it gets the final shape; vertex count, triangles and UVs stay). \
solver implicit = port of the Blender 5.2 cloth modifier (implicit mass-spring, same setting names and defaults; Blender time: \
one frame = one time unit, gravity x 0.001, scene fps has no effect; bit-exact with Blender without collision). \
solver xpbd = small-step XPBD (stretch, hinge bending, soft pins, tethers, signed-distance contact, vertex self-collision), \
SI units, one frame = 1/xpbd_fps s. Pins: pin_attribute (vertex attribute, weight 0..1, 1 = fixed), pin_vertices, pin_box_m. \
Sewing: LINES primitives of the object and sew_pairs pull vertex pairs together. Colliders are static: scene objects (colliders) \
or meshes of .glb files (collider_files, not added to the scene). Coincident vertices (UV seams) are welded for the simulation \
(weld_m) and move together. save_frames writes copies of the scene at other frames. The report gives per-frame motion, stretch, \
collider penetration and time. Space: Z-up world metres.";

fn optn(name: &'static str, ty: PType, doc: &'static str) -> Param {
    opt(name, ty, Value::Null, doc)
}

pub fn register(reg: &mut Registry) {
    reg.add(OpSpec {
        name: "cloth_sim",
        group: "cloth",
        doc: OP_DOC,
        params: vec![
            req("object", PType::Str, "cloth object (triangle mesh; its LINES primitives are sewing edges)"),
            opt("colliders", PType::StrList, json!([]), "scene objects that the cloth collides with (static)"),
            opt("collider_files", PType::StrList, json!([]), ".glb/.gltf files whose meshes collide (static; not added to the scene)"),
            choice("solver", Some("implicit"), SOLVERS, "implicit = Blender cloth port; xpbd = XPBD solver"),
            opt("frames", PType::Int, json!(60), "number of frames to simulate"),
            opt("stop_when_settled", PType::Bool, json!(false), "stop early when settle_frames frames in sequence have max step < settle_step_m and p95 step < settle_p95_m"),
            opt("settle_step_m", PType::Num, json!(0.002), "settle rule: max vertex move in one frame, metres"),
            opt("settle_p95_m", PType::Num, json!(0.0005), "settle rule: 95th percentile vertex move in one frame, metres"),
            opt("settle_frames", PType::Int, json!(4), "settle rule: number of quiet frames in sequence"),
            opt("gravity_m_s2", PType::Vec3, json!([0.0, 0.0, -9.81]), "gravity vector, m/s^2, Z-up (Blender scene gravity)"),
            opt("gravity_ramp_frames", PType::Int, json!(0), "gravity grows linearly from 0 to full over this many frames (0 = full at once)"),
            opt("quality", PType::Int, json!(5), "implicit: steps per frame (Blender quality)"),
            opt("vertex_mass_kg", PType::Num, json!(0.3), "implicit: mass of each vertex, kg (Blender mass)"),
            opt("air_damping", PType::Num, json!(1.0), "implicit: air viscosity (Blender air_damping)"),
            opt("tension_stiffness", PType::Num, json!(15.0), "implicit: Blender tension_stiffness"),
            opt("compression_stiffness", PType::Num, json!(15.0), "implicit: Blender compression_stiffness"),
            opt("shear_stiffness", PType::Num, json!(5.0), "implicit: Blender shear_stiffness"),
            opt("bending_stiffness", PType::Num, json!(0.5), "implicit: Blender bending_stiffness (angular model)"),
            opt("tension_damping", PType::Num, json!(5.0), "implicit: Blender tension_damping"),
            opt("compression_damping", PType::Num, json!(5.0), "implicit: Blender compression_damping"),
            opt("shear_damping", PType::Num, json!(5.0), "implicit: Blender shear_damping"),
            opt("bending_damping", PType::Num, json!(0.5), "implicit: Blender bending_damping"),
            opt("pin_stiffness", PType::Num, json!(1.0), "implicit: Blender pin_stiffness (goal spring of partial pins)"),
            opt("shrink_min", PType::Num, json!(0.0), "implicit: Blender shrink_min (0.1 = rest lengths 10% shorter)"),
            opt("sewing_force_max_n", PType::Num, json!(0.0), "implicit: Blender sewing_force_max (0 = no limit)"),
            optn("tension_stiffness_max", PType::Num, "implicit: tension stiffness at tension_weight_attribute weight 1 (Blender tension_stiffness_max; default and minimum = tension_stiffness)"),
            optn("compression_stiffness_max", PType::Num, "implicit: Blender compression_stiffness_max (default and minimum = compression_stiffness)"),
            optn("shear_stiffness_max", PType::Num, "implicit: Blender shear_stiffness_max (default and minimum = shear_stiffness)"),
            optn("bending_stiffness_max", PType::Num, "implicit: Blender bending_stiffness_max (default and minimum = bending_stiffness)"),
            optn("tension_weight_attribute", PType::Str, "implicit: vertex attribute 0..1 = Blender vertex_group_structural_stiffness (tension and compression)"),
            optn("shear_weight_attribute", PType::Str, "implicit: vertex attribute 0..1 = Blender vertex_group_shear_stiffness"),
            optn("bending_weight_attribute", PType::Str, "implicit: vertex attribute 0..1 = Blender vertex_group_bending"),
            opt("blender_threads", PType::Int, json!(4), "implicit: thread count of the Blender run to copy (blender --threads). It sets the Blender edge order, so the spring order and the float sums are the same as in that run"),
            optn("pin_attribute", PType::Str, "vertex attribute with pin weights 0..1 (first component; for example _PIN)"),
            optn("pin_vertices", PType::Any, "list of vertex indices (as stored in the object, primitives joined in order) to fix"),
            optn("pin_box_m", PType::Any, "[[xmin,ymin,zmin],[xmax,ymax,zmax]] world box, metres: vertices inside are fixed"),
            optn("sew_pairs", PType::Any, "list of [vertex, vertex] index pairs (stored indices) to sew"),
            opt("collision", PType::Bool, json!(true), "collide with the colliders"),
            opt("collision_quality", PType::Int, json!(2), "implicit: collision rounds per step (Blender collision_quality)"),
            optn("distance_m", PType::Num, "contact distance from the collider, metres (implicit default 0.015 = Blender distance_min; xpbd default 0.008)"),
            opt("collider_thickness_m", PType::Num, json!(0.02), "implicit: outer thickness of each collider, metres (Blender thickness_outer)"),
            opt("friction", PType::Num, json!(5.0), "implicit: collider friction (Blender cloth_friction)"),
            opt("collider_culling", PType::Bool, json!(true), "implicit: single-sided colliders (Blender use_culling)"),
            opt("collider_use_normal", PType::Bool, json!(false), "implicit: push along the collider normal (Blender use_normal)"),
            opt("impulse_clamp", PType::Num, json!(0.0), "implicit: Blender impulse_clamp (0 = none)"),
            opt("self_collision", PType::Bool, json!(false), "collide the cloth with itself"),
            optn("self_distance_m", PType::Num, "self-collision distance, metres (implicit default 0.015 = Blender self_distance_min; xpbd default 0.004)"),
            opt("self_friction", PType::Num, json!(5.0), "implicit: Blender self_friction"),
            opt("self_impulse_clamp", PType::Num, json!(0.0), "implicit: Blender self_impulse_clamp (0 = none)"),
            optn("self_exclude_attribute", PType::Str, "vertex attribute: weight > 0 excludes the vertex from self-collision (Blender vertex_group_self_collisions; a triangle is skipped when all 3 vertices are excluded)"),
            optn("self_exclude_vertices", PType::Any, "list of vertex indices (stored indices) excluded from self-collision"),
            optn("self_exclude_sewn_radius_m", PType::Num, "exclude every vertex nearer than this to a sewing-pair vertex, metres (the clothing studio drape.py rule: 0.012)"),
            optn("collider_settings", PType::Any, "{\"<collider name, file path or file:node>\": {\"thickness_m\": m, \"friction\": f}}: per-collider Blender thickness_outer and cloth_friction (default: collider_thickness_m, friction)"),
            opt("report_convergence", PType::Bool, json!(false), "report the max and 95th percentile vertex step of every frame (drape.py convergence list)"),
            opt("xpbd_fps", PType::Num, json!(60.0), "xpbd: frames per second (one frame = 1/fps s)"),
            opt("xpbd_substeps", PType::Int, json!(10), "xpbd: substeps per frame"),
            opt("xpbd_iterations", PType::Int, json!(2), "xpbd: stretch iterations per substep"),
            opt("xpbd_stretch_n_per_m", PType::Num, json!(5000.0), "xpbd: stretch stiffness, N/m"),
            opt("xpbd_bending_n_m", PType::Num, json!(1e-5), "xpbd: bending stiffness, N m"),
            opt("xpbd_damping_per_s", PType::Num, json!(1.5), "xpbd: velocity damping rate, 1/s"),
            opt("xpbd_max_speed_m_s", PType::Num, json!(3.0), "xpbd: speed limit, m/s"),
            opt("xpbd_friction", PType::Num, json!(0.5), "xpbd: contact friction factor"),
            opt("xpbd_post_iterations", PType::Int, json!(1), "xpbd: stretch + frictionless contact passes after contact, per substep (0 = worker behaviour)"),
            opt("xpbd_tethers", PType::Bool, json!(true), "xpbd: long-range attachments to pins"),
            opt("areal_density_kg_m2", PType::Num, json!(0.2), "xpbd: cloth mass per area, kg/m^2"),
            opt("sdf_voxel_m", PType::Num, json!(0.01), "xpbd: voxel size of the collider distance field, metres"),
            opt("weld_m", PType::Num, json!(1e-5), "vertices closer than this move as one (UV seams), metres; 0 = only equal positions; negative = no weld (every stored vertex is a cloth vertex; sew seams with sew_pairs)"),
            optn("save_frames", PType::Any, "{\"<frame>\": \"path.glb\"}: save the scene with the cloth at that frame; a negative frame counts back from the last frame (\"-10\" = 10 frames before the end)"),
            opt("max_step_m", PType::Num, json!(0.5), "error when a vertex moves more than this in one frame (unstable), metres"),
            opt("penetration_tolerance_m", PType::Num, json!(0.002), "report: vertices deeper than this inside a collider count as penetrations, metres"),
            optn("threads", PType::Int, "CPU threads for implicit collision (default 4 or env HCSMITH_THREADS)"),
        ],
        run: Arc::new(run_op),
    });
    crate::drape::register(reg);
    crate::mesh_op::register(reg);
}

struct Collect {
    /// Per joined vertex: primitive and vertex index.
    owner: Vec<(usize, usize)>,
    pos: Vec<DVec3>,
    tris: Vec<[u32; 3]>,
    lines: Vec<[u32; 2]>,
}

fn collect(prims: &[MeshData], m: DMat4) -> Collect {
    let mut c = Collect { owner: vec![], pos: vec![], tris: vec![], lines: vec![] };
    for (pi, md) in prims.iter().enumerate() {
        if md.mode != 4 && md.mode != 1 {
            continue;
        }
        let base = c.pos.len() as u32;
        for i in 0..md.vertex_count() {
            c.owner.push((pi, i));
            c.pos.push(m.transform_point3(md.pos(i).as_dvec3()));
        }
        if md.mode == 4 {
            for t in md.indices.chunks_exact(3) {
                c.tris.push([t[0] + base, t[1] + base, t[2] + base]);
            }
        } else {
            for l in md.indices.chunks_exact(2) {
                c.lines.push([l[0] + base, l[1] + base]);
            }
        }
    }
    c
}

/// Write simulated (welded, Z-up world) positions into copies of the primitives.
fn apply_positions(prims: &[MeshData], c: &Collect, map: &[u32], x: &[DVec3], inv: DMat4, weld_m: f64) -> Vec<MeshData> {
    let mut out = prims.to_vec();
    let mut per: Vec<Vec<glam::Vec3>> = out.iter().map(|md| if md.has("POSITION") { md.positions() } else { vec![] }).collect();
    for (k, &(pi, vi)) in c.owner.iter().enumerate() {
        per[pi][vi] = inv.transform_point3(x[map[k] as usize]).as_vec3();
    }
    for (pi, md) in out.iter_mut().enumerate() {
        if per[pi].is_empty() || (md.mode != 4 && md.mode != 1) {
            continue;
        }
        md.set_positions(&per[pi]);
        if md.mode == 4 && md.has("NORMAL") {
            hcsmith_core::repair::recalc_normals(md, weld_m, "smooth", 30.0);
        }
    }
    out
}

fn save_copy(scene: &Scene, node: usize, prims: Vec<MeshData>, path: &std::path::Path) -> Result<()> {
    let mut s = scene.clone();
    let m = s.make_mesh_unique(node)?;
    s.write_mesh(m, &prims)?;
    s.save(path)
}

fn collider_meshes(ctx: &Ctx, a: &Args, node: usize) -> Result<Vec<(String, Vec<DVec3>, Vec<[u32; 3]>)>> {
    let mut out = vec![];
    for pat in a.strs("colliders") {
        for n in ctx.scene.select_objects(&pat)? {
            if n == node {
                continue;
            }
            let (p, t) = hcsmith_core::inspect::object_world_tris(&ctx.scene, n)?;
            if !t.is_empty() {
                out.push((ctx.scene.node_name(n), p, t));
            }
        }
    }
    for f in a.strs("collider_files") {
        let path = ctx.path(&f);
        let s = Scene::load(&path).map_err(|e| Error::msg(format!("cloth_sim: collider_files: cannot load '{}': {e}", path.display())))?;
        for n in 0..s.nodes().len() {
            if s.node_mesh(n).is_none() {
                continue;
            }
            let (p, t) = hcsmith_core::inspect::object_world_tris(&s, n)?;
            if !t.is_empty() {
                out.push((format!("{f}:{}", s.node_name(n)), p, t));
            }
        }
    }
    Ok(out)
}

fn pin_weights(a: &Args, prims: &[MeshData], c: &Collect) -> Result<Vec<f64>> {
    let n = c.pos.len();
    let mut w = vec![0.0f64; n];
    if let Some(name) = a.opt_str("pin_attribute") {
        let cands = [name.clone(), format!("_{}", name.to_uppercase())];
        let mut found = false;
        for (k, &(pi, vi)) in c.owner.iter().enumerate() {
            if let Some(at) = cands.iter().find_map(|s| prims[pi].attr(s)) {
                found = true;
                w[k] = w[k].max(at.row(vi)[0] as f64);
            }
        }
        if !found {
            let mut names: Vec<String> = prims.iter().flat_map(|p| p.attrs.iter().map(|a| a.semantic.clone())).collect();
            names.sort();
            names.dedup();
            return Err(Error::msg(format!("cloth_sim: pin_attribute '{name}' not found. Attributes: {}", names.join(", "))));
        }
    }
    if a.has("pin_vertices") {
        let list = a.raw("pin_vertices").as_array().ok_or_else(|| Error::msg("cloth_sim: pin_vertices must be a list of vertex indices"))?;
        for v in list {
            let i = v.as_u64().ok_or_else(|| Error::msg("cloth_sim: pin_vertices must be a list of vertex indices"))? as usize;
            if i >= n {
                return Err(Error::msg(format!("cloth_sim: pin_vertices: index {i} out of range (object has {n} vertices)")));
            }
            w[i] = 1.0;
        }
    }
    if a.has("pin_box_m") {
        let b = a.raw("pin_box_m");
        let corner = |k: usize| -> Option<DVec3> {
            let p = b.get(k)?.as_array()?;
            Some(DVec3::new(p.first()?.as_f64()?, p.get(1)?.as_f64()?, p.get(2)?.as_f64()?))
        };
        let (lo, hi) = match (corner(0), corner(1)) {
            (Some(l), Some(h)) => (l.min(h), l.max(h)),
            _ => return Err(Error::msg("cloth_sim: pin_box_m must be [[xmin,ymin,zmin],[xmax,ymax,zmax]] (metres, Z-up world)")),
        };
        for (k, p) in c.pos.iter().enumerate() {
            if p.cmpge(lo).all() && p.cmple(hi).all() {
                w[k] = 1.0;
            }
        }
    }
    Ok(w)
}

/// Per joined vertex: the first component of a vertex attribute (or of `_NAME`); None = no such attribute.
fn attr_weights(name: &str, prims: &[MeshData], c: &Collect, param: &str) -> Result<Vec<f64>> {
    let cands = [name.to_string(), format!("_{}", name.to_uppercase())];
    let mut w = vec![0.0f64; c.pos.len()];
    let mut found = false;
    for (k, &(pi, vi)) in c.owner.iter().enumerate() {
        if let Some(at) = cands.iter().find_map(|s| prims[pi].attr(s)) {
            found = true;
            w[k] = at.row(vi)[0] as f64;
        }
    }
    if !found {
        let mut names: Vec<String> = prims.iter().flat_map(|p| p.attrs.iter().map(|a| a.semantic.clone())).collect();
        names.sort();
        names.dedup();
        return Err(Error::msg(format!("cloth_sim: {param} '{name}' not found. Attributes: {}", names.join(", "))));
    }
    Ok(w)
}

/// Welded per-vertex weight: the max over the joined vertices of each cloth vertex.
fn welded(raw: &[f64], map: &[u32], nw: usize) -> Vec<f32> {
    let mut w = vec![0.0f32; nw];
    for (k, &x) in raw.iter().enumerate() {
        let id = map[k] as usize;
        w[id] = w[id].max(x as f32);
    }
    w
}

/// Vertices nearer than `r` to a sewing-pair vertex (`exclude_sewn_neighbours` of the clothing studio).
fn sewn_neighbours(x: &[DVec3], sew: &[[u32; 2]], r: f64) -> Vec<f32> {
    let mut seam: Vec<usize> = sew.iter().flat_map(|p| [p[0] as usize, p[1] as usize]).collect();
    seam.sort();
    seam.dedup();
    let cell = |p: DVec3| [(p.x / r).floor() as i64, (p.y / r).floor() as i64, (p.z / r).floor() as i64];
    let mut grid: std::collections::HashMap<[i64; 3], Vec<usize>> = Default::default();
    for &i in &seam {
        grid.entry(cell(x[i])).or_default().push(i);
    }
    x.iter()
        .map(|p| {
            let c = cell(*p);
            let mut best = f64::INFINITY;
            for dx in -1..=1 {
                for dy in -1..=1 {
                    for dz in -1..=1 {
                        if let Some(v) = grid.get(&[c[0] + dx, c[1] + dy, c[2] + dz]) {
                            for &j in v {
                                best = best.min((x[j] - *p).length());
                            }
                        }
                    }
                }
            }
            if best < r { 1.0 } else { 0.0 }
        })
        .collect()
}

fn sew_list(a: &Args, c: &Collect) -> Result<Vec<[u32; 2]>> {
    let mut sew = c.lines.clone();
    if a.has("sew_pairs") {
        let bad = || Error::msg("cloth_sim: sew_pairs must be a list of [vertex, vertex] index pairs");
        for p in a.raw("sew_pairs").as_array().ok_or_else(bad)? {
            let q = p.as_array().ok_or_else(bad)?;
            if q.len() != 2 {
                return Err(bad());
            }
            let i = q[0].as_u64().ok_or_else(bad)? as usize;
            let j = q[1].as_u64().ok_or_else(bad)? as usize;
            if i >= c.pos.len() || j >= c.pos.len() {
                return Err(Error::msg(format!("cloth_sim: sew_pairs: index out of range (object has {} vertices)", c.pos.len())));
            }
            sew.push([i as u32, j as u32]);
        }
    }
    Ok(sew)
}

/// 95th percentile with linear interpolation (numpy `percentile` default, as drape.py).
fn p95(v: &mut [f64]) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    let pos = 0.95 * (v.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let frac = pos - lo as f64;
    v.select_nth_unstable_by(lo, |a, b| a.total_cmp(b));
    let a = v[lo];
    if frac == 0.0 || lo + 1 >= v.len() {
        return a;
    }
    let b = v[lo + 1..].iter().cloned().fold(f64::INFINITY, f64::min);
    a + (b - a) * frac
}

fn r6(x: f64) -> f64 {
    (x * 1e6).round() / 1e6
}

enum Sim {
    Implicit(Box<Cloth>, Vec<Collider>),
    Xpbd(Box<Xpbd>),
}

fn run_op(ctx: &mut Ctx, a: &Args) -> Result<Value> {
    let t_all = std::time::Instant::now();
    let node = ctx.scene.find_object(&a.str("object"))?;
    let mesh = ctx.scene.node_mesh(node).ok_or_else(|| Error::msg(format!("cloth_sim: object '{}' has no mesh. Objects: {}", a.str("object"), ctx.scene.object_names().join(", "))))?;
    let prims = ctx.scene.read_mesh(mesh)?;
    let to_world = local_to_zup(&ctx.scene, node);
    let c = collect(&prims, to_world);
    if c.tris.is_empty() {
        return Err(Error::msg("cloth_sim: the object has no triangles"));
    }
    let weld_m = a.num("weld_m");
    let (map, nw) = if weld_m < 0.0 { ((0..c.pos.len() as u32).collect(), c.pos.len()) } else { hcsmith_core::topo::weld_map(&c.pos, weld_m) };
    let mut x0 = vec![DVec3::ZERO; nw];
    let mut seen = vec![false; nw];
    for (k, &id) in map.iter().enumerate() {
        if !seen[id as usize] {
            seen[id as usize] = true;
            x0[id as usize] = c.pos[k];
        }
    }
    let tris: Vec<[u32; 3]> = c
        .tris
        .iter()
        .map(|t| [map[t[0] as usize], map[t[1] as usize], map[t[2] as usize]])
        .filter(|t| t[0] != t[1] && t[1] != t[2] && t[0] != t[2])
        .collect();
    let mut sew: Vec<[u32; 2]> = sew_list(a, &c)?.iter().map(|p| [map[p[0] as usize], map[p[1] as usize]]).filter(|p| p[0] != p[1]).collect();
    // Remove repeated pairs, keep the given order (it is the Blender edge order of the sewing edges).
    let mut seen_pairs = std::collections::HashSet::new();
    sew.retain(|p| seen_pairs.insert(if p[0] < p[1] { (p[0], p[1]) } else { (p[1], p[0]) }));
    let pin_raw = pin_weights(a, &prims, &c)?;
    let mut pin = vec![0.0f64; nw];
    for (k, &w) in pin_raw.iter().enumerate() {
        let id = map[k] as usize;
        pin[id] = pin[id].max(w.clamp(0.0, 1.0));
    }
    let pinned = pin.iter().filter(|&&p| p >= 0.999).count();
    let colls = if a.bool("collision") { collider_meshes(ctx, a, node)? } else { vec![] };
    let solver = a.str("solver");
    let xpbd = solver == "xpbd";
    let distance = a.opt_num("distance_m").unwrap_or(if xpbd { 0.008 } else { 0.015 });
    let self_distance = a.opt_num("self_distance_m").unwrap_or(if xpbd { 0.004 } else { 0.015 });
    let g = a.vec3("gravity_m_s2");
    let frames = a.int("frames").max(0) as usize;
    let ramp = a.int("gravity_ramp_frames").max(0) as f64;
    if let Some(t) = a.opt_num("threads") {
        THREADS.store((t as usize).max(1), Ordering::Relaxed);
    } else if let Ok(t) = std::env::var("HCSMITH_THREADS") {
        if let Ok(t) = t.parse::<usize>() {
            THREADS.store(t.max(1), Ordering::Relaxed);
        }
    }
    // Signed distance of all colliders together (xpbd contact; report for both solvers).
    let sdf = if colls.is_empty() {
        None
    } else {
        let mut p = vec![];
        let mut t = vec![];
        for (_, cp, ct) in &colls {
            let base = p.len() as u32;
            p.extend_from_slice(cp);
            t.extend(ct.iter().map(|q| [q[0] + base, q[1] + base, q[2] + base]));
        }
        Some(Sdf::new(p, t, a.num("sdf_voxel_m").max(1e-4)))
    };

    let mut self_excluded = 0usize;
    let mut sim = if xpbd {
        let s = XpbdSettings {
            substeps: a.int("xpbd_substeps").max(1) as u32,
            iterations: a.int("xpbd_iterations").max(1) as u32,
            fps: a.num("xpbd_fps").max(1e-3),
            gravity: g,
            gravity_ramp_s: ramp / a.num("xpbd_fps").max(1e-3),
            damping_per_s: a.num("xpbd_damping_per_s"),
            max_speed_m_s: a.num("xpbd_max_speed_m_s"),
            contact_m: distance,
            deep_m: 0.015,
            stretch_n_per_m: a.num("xpbd_stretch_n_per_m").max(1e-9),
            bending_n_m: a.num("xpbd_bending_n_m"),
            friction: a.num("xpbd_friction"),
            areal_density_kg_m2: a.num("areal_density_kg_m2").max(1e-9),
            self_collision: a.bool("self_collision"),
            self_distance_m: self_distance,
            sew_compliance: 0.0,
            tethers: a.bool("xpbd_tethers"),
            post_iterations: a.int("xpbd_post_iterations").max(0) as u32,
        };
        let mut x = Xpbd::new(x0.clone(), x0.clone(), &tris, pin.clone(), &sew, s);
        if let Some(sdf) = &sdf {
            x.clearance(sdf);
        }
        Sim::Xpbd(Box::new(x))
    } else {
        let s = Settings {
            mass: a.num("vertex_mass_kg") as f32,
            steps_per_frame: a.int("quality").max(1) as u32,
            air_damping: a.num("air_damping") as f32,
            tension: a.num("tension_stiffness") as f32,
            compression: a.num("compression_stiffness") as f32,
            shear: a.num("shear_stiffness") as f32,
            bending: a.num("bending_stiffness") as f32,
            tension_damp: a.num("tension_damping") as f32,
            compression_damp: a.num("compression_damping") as f32,
            shear_damp: a.num("shear_damping") as f32,
            bending_damping: a.num("bending_damping") as f32,
            max_sewing: a.num("sewing_force_max_n") as f32,
            shrink_min: a.num("shrink_min") as f32,
            use_sewing: !sew.is_empty(),
            goalspring: a.num("pin_stiffness") as f32,
            tension_max: a.opt_num("tension_stiffness_max").unwrap_or(0.0) as f32,
            compression_max: a.opt_num("compression_stiffness_max").unwrap_or(0.0) as f32,
            shear_max: a.opt_num("shear_stiffness_max").unwrap_or(0.0) as f32,
            bending_max: a.opt_num("bending_stiffness_max").unwrap_or(0.0) as f32,
            use_pins: pin.iter().any(|&p| p > 0.0),
            gravity: [g.x as f32, g.y as f32, g.z as f32],
            collision: !colls.is_empty(),
            self_collision: a.bool("self_collision"),
            epsilon: distance as f32,
            selfepsilon: self_distance as f32,
            self_friction: a.num("self_friction") as f32,
            loop_count: a.int("collision_quality").max(1) as u32,
            clamp: a.num("impulse_clamp") as f32,
            self_clamp: a.num("self_impulse_clamp") as f32,
            ..Settings::default()
        };
        let group = |param: &str| -> Result<Vec<f32>> {
            match a.opt_str(param) {
                Some(name) => Ok(welded(&attr_weights(&name, &prims, &c, param)?, &map, nw)),
                None => Ok(vec![]),
            }
        };
        let mut excl = match a.opt_str("self_exclude_attribute") {
            Some(name) => welded(&attr_weights(&name, &prims, &c, "self_exclude_attribute")?, &map, nw),
            None => vec![0.0f32; nw],
        };
        if a.has("self_exclude_vertices") {
            let bad = || Error::msg("cloth_sim: self_exclude_vertices must be a list of vertex indices");
            for v in a.raw("self_exclude_vertices").as_array().ok_or_else(bad)? {
                let i = v.as_u64().ok_or_else(bad)? as usize;
                if i >= c.pos.len() {
                    return Err(Error::msg(format!("cloth_sim: self_exclude_vertices: index {i} out of range (object has {} vertices)", c.pos.len())));
                }
                excl[map[i] as usize] = 1.0;
            }
        }
        if let Some(r) = a.opt_num("self_exclude_sewn_radius_m") {
            for (e, s) in excl.iter_mut().zip(sewn_neighbours(&x0, &sew, r)) {
                *e = e.max(s);
            }
        }
        self_excluded = excl.iter().filter(|&&w| w > 0.0).count();
        let input = ClothInput {
            positions: x0.iter().map(|p| [p.x as f32, p.y as f32, p.z as f32]).collect(),
            rest: None,
            tris: tris.clone(),
            edges: Some(blender_edges(&tris, &sew, a.int("blender_threads").max(1) as usize)),
            loose_edges: sew.clone(),
            pin_weight: pin.iter().map(|&p| p as f32).collect(),
            struct_weight: group("tension_weight_attribute")?,
            shear_weight: group("shear_weight_attribute")?,
            bend_weight: group("bending_weight_attribute")?,
            self_exclude_weight: if self_excluded > 0 { excl } else { vec![] },
            ..Default::default()
        };
        let cloth = Cloth::new(&input, s).map_err(|e| Error::msg(format!("cloth_sim: {e}")))?;
        let th = a.num("collider_thickness_m") as f32;
        let fr = a.num("friction") as f32;
        let per = if a.has("collider_settings") { a.raw("collider_settings").as_object().cloned() } else { None };
        let mut colliders = vec![];
        for (n, p, t) in &colls {
            let (mut cth, mut cfr) = (th, fr);
            if let Some(per) = &per {
                // key = collider name, its file path, or the file path of a "file:node" name
                let file = n.rsplit_once(':').map(|x| x.0).unwrap_or(n);
                if let Some(v) = per.get(n).or_else(|| per.get(file)) {
                    cth = v.get("thickness_m").and_then(|x| x.as_f64()).map(|x| x as f32).unwrap_or(th);
                    cfr = v.get("friction").and_then(|x| x.as_f64()).map(|x| x as f32).unwrap_or(fr);
                }
            }
            colliders.push(Collider::new(n, p.iter().map(|v| [v.x as f32, v.y as f32, v.z as f32]).collect(), t.clone(), cth, cfr, a.bool("collider_culling"), a.bool("collider_use_normal")));
        }
        if let Some(per) = &per {
            for k in per.keys() {
                if !colls.iter().any(|(n, _, _)| n == k || n.rsplit_once(':').map(|x| x.0) == Some(k.as_str())) {
                    let names: Vec<&str> = colls.iter().map(|c| c.0.as_str()).collect();
                    return Err(Error::msg(format!("cloth_sim: collider_settings: no collider '{k}'. Colliders: {}", names.join(", "))));
                }
            }
        }
        Sim::Implicit(Box::new(cloth), colliders)
    };
    let positions = |sim: &Sim| -> Vec<DVec3> {
        match sim {
            Sim::Implicit(c, _) => c.verts.iter().map(|v| DVec3::new(v.x[0] as f64, v.x[1] as f64, v.x[2] as f64)).collect(),
            Sim::Xpbd(x) => x.x.clone(),
        }
    };

    // save_frames: positive and negative frame numbers.
    let mut save_pos: Vec<(usize, String)> = vec![];
    let mut save_neg: Vec<(usize, String)> = vec![];
    if a.has("save_frames") {
        let bad = || Error::msg("cloth_sim: save_frames must be an object {\"<frame>\": \"path.glb\"}, frame an integer (negative = before the last frame)");
        for (k, v) in a.raw("save_frames").as_object().ok_or_else(bad)? {
            let f: i64 = k.trim().parse().map_err(|_| bad())?;
            let p = v.as_str().ok_or_else(bad)?.to_string();
            if f >= 0 {
                save_pos.push((f as usize, p));
            } else {
                save_neg.push(((-f) as usize, p));
            }
        }
    }
    let keep = save_neg.iter().map(|s| s.0).max().unwrap_or(0);
    let mut hist: VecDeque<Vec<DVec3>> = VecDeque::new();
    let inv = to_world.inverse();
    let mut saved = vec![];
    let mut cur = positions(&sim);
    if keep > 0 {
        hist.push_back(cur.clone());
    }
    for (f, p) in &save_pos {
        if *f == 0 {
            let path = ctx.path(p);
            save_copy(&ctx.scene, node, apply_positions(&prims, &c, &map, &cur, inv, weld_m), &path)?;
            saved.push(json!({"frame": 0, "path": path.display().to_string()}));
        }
    }
    let settle_step = a.num("settle_step_m");
    let settle_p95 = a.num("settle_p95_m");
    let settle_n = a.int("settle_frames").max(1) as usize;
    let max_step_allowed = a.num("max_step_m");
    let mut quiet = 0usize;
    let mut settled_frame: Option<usize> = None;
    let mut steps: Vec<(f64, f64)> = vec![];
    let t_sim = std::time::Instant::now();
    let mut frames_run = 0;
    let mut self_contacts = 0usize;
    for f in 1..=frames {
        match &mut sim {
            Sim::Implicit(cl, cols) => {
                if ramp > 0.0 {
                    // Like a script that sets scene.gravity = g * min(1, (frame - 1) / ramp) before
                    // each frame: the product in double, stored as float32 (Blender frame = f + 1).
                    let k = (f as f64 / ramp).min(1.0);
                    cl.gravity_frame = Some([(g.x * k) as f32, (g.y * k) as f32, (g.z * k) as f32]);
                }
                cl.step_frame(cols);
            }
            Sim::Xpbd(x) => {
                x.step_frame(sdf.as_ref());
                self_contacts = x.self_contacts;
            }
        }
        frames_run = f;
        let next = positions(&sim);
        if next.iter().any(|p| !p.is_finite()) {
            return Err(Error::msg(format!("cloth_sim: unstable at frame {f}: positions are not finite. Raise quality (implicit) or xpbd_substeps, or lower the stiffness.")));
        }
        let mut d: Vec<f64> = next.iter().zip(&cur).map(|(p, q)| (*p - *q).length()).collect();
        let mx = d.iter().cloned().fold(0.0, f64::max);
        let pp = p95(&mut d);
        steps.push((mx, pp));
        if mx > max_step_allowed {
            return Err(Error::msg(format!("cloth_sim: unstable at frame {f}: a vertex moved {mx:.3} m in one frame (max_step_m {max_step_allowed}). Raise quality or lower the stiffness.")));
        }
        cur = next;
        if keep > 0 {
            hist.push_back(cur.clone());
            if hist.len() > keep + 1 {
                hist.pop_front();
            }
        }
        for (sf, p) in &save_pos {
            if *sf == f {
                let path = ctx.path(p);
                save_copy(&ctx.scene, node, apply_positions(&prims, &c, &map, &cur, inv, weld_m), &path)?;
                saved.push(json!({"frame": f, "path": path.display().to_string()}));
            }
        }
        quiet = if mx < settle_step && pp < settle_p95 { quiet + 1 } else { 0 };
        if quiet >= settle_n && settled_frame.is_none() {
            settled_frame = Some(f);
            if a.bool("stop_when_settled") {
                break;
            }
        }
    }
    let ms_sim = t_sim.elapsed().as_secs_f64() * 1000.0;
    for (back, p) in &save_neg {
        let path = ctx.path(p);
        let idx = hist.len() as i64 - 1 - *back as i64;
        if idx < 0 {
            ctx.warn(format!("cloth_sim: save_frames -{back}: only {frames_run} frames ran; saved the start shape"));
        }
        let pos = if hist.is_empty() { &cur } else { &hist[idx.max(0) as usize] };
        save_copy(&ctx.scene, node, apply_positions(&prims, &c, &map, pos, inv, weld_m), &path)?;
        saved.push(json!({"frame": frames_run as i64 - *back as i64, "path": path.display().to_string()}));
    }
    // Write the final shape.
    let out = apply_positions(&prims, &c, &map, &cur, inv, weld_m);
    let m = ctx.scene.make_mesh_unique(node)?;
    ctx.scene.write_mesh(m, &out)?;

    // Report: stretch over the triangle edges, penetrations, bounds.
    let mut edges: Vec<(u32, u32)> = tris.iter().flat_map(|t| [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])]).map(|(a, b)| if a < b { (a, b) } else { (b, a) }).collect();
    edges.sort();
    edges.dedup();
    let (mut smax, mut smin) = (f64::NEG_INFINITY, f64::INFINITY);
    for &(i, j) in &edges {
        let r = (x0[i as usize] - x0[j as usize]).length();
        if r < 1e-9 {
            continue;
        }
        let q = (cur[i as usize] - cur[j as usize]).length() / r;
        smax = smax.max(q);
        smin = smin.min(q);
    }
    let tol = a.num("penetration_tolerance_m");
    let (mut deep, mut dmin) = (0usize, f64::INFINITY);
    if let Some(sdf) = &sdf {
        for p in &cur {
            let d = sdf.distance(*p);
            dmin = dmin.min(d);
            if d < -tol {
                deep += 1;
            }
        }
    }
    let (mut lo, mut hi) = (DVec3::splat(f64::INFINITY), DVec3::splat(f64::NEG_INFINITY));
    for p in &cur {
        lo = lo.min(*p);
        hi = hi.max(*p);
    }
    let maxdisp = cur.iter().zip(&x0).map(|(p, q)| (*p - *q).length()).fold(0.0, f64::max);
    let last = steps.last().cloned().unwrap_or((0.0, 0.0));
    let tail: Vec<f64> = steps.iter().rev().take(5).rev().map(|s| r6(s.0)).collect();
    let mut rep = json!({
        "object": ctx.scene.node_name(node),
        "solver": solver,
        "sim_vertices": nw,
        "triangles": tris.len(),
        "sewing_pairs": sew.len(),
        "pinned_vertices": pinned,
        "colliders": colls.iter().map(|c| json!({"name": c.0, "triangles": c.2.len()})).collect::<Vec<_>>(),
        "frames_run": frames_run,
        "settled_frame": settled_frame,
        "last_step_max_m": r6(last.0),
        "last_step_p95_m": r6(last.1),
        "step_max_m_last_frames": tail,
        "max_displacement_m": r6(maxdisp),
        "settled_at_end": steps.len() >= settle_n && steps.iter().rev().take(settle_n).all(|s| s.0 < settle_step && s.1 < settle_p95),
        "edge_length_ratio": {"min": r6(smin), "max": r6(smax)},
        "bbox_m": {"min": [r6(lo.x), r6(lo.y), r6(lo.z)], "max": [r6(hi.x), r6(hi.y), r6(hi.z)]},
        "ms_per_frame": r6(ms_sim / frames_run.max(1) as f64),
        "ms_total": r6(t_all.elapsed().as_secs_f64() * 1000.0),
        "saved": saved,
    });
    if sdf.is_some() {
        rep["collider_min_signed_distance_m"] = json!(r6(dmin));
        rep["vertices_inside_collider"] = json!(deep);
    }
    if a.bool("report_convergence") {
        rep["convergence"] = json!(steps.iter().enumerate().map(|(i, s)| json!({"frame": i + 1, "max_step_m": s.0, "p95_step_m": s.1})).collect::<Vec<_>>());
    }
    if let Sim::Implicit(cl, _) = &sim {
        rep["springs"] = json!(cl.springs.len());
        rep["time_s"] = json!({"forces": r6(cl.time_s[0]), "velocity_solve": r6(cl.time_s[1]), "collision": r6(cl.time_s[2]),
            "collision_broad": r6(cl.coll.time_s[0]), "collision_narrow": r6(cl.coll.time_s[1]), "collision_response": r6(cl.coll.time_s[2])});
        rep["self_collision_excluded_vertices"] = json!(self_excluded);
        rep["last_cg"] = json!({"iterations": cl.last_result.iterations, "error": cl.last_result.error, "converged": cl.last_result.success});
    }
    if let Sim::Xpbd(x) = &sim {
        let (s, h, t) = x.counts();
        rep["constraints"] = json!({"stretch_and_sew": s, "bending": h, "tethers": t});
        if a.bool("self_collision") {
            rep["self_contacts_last_frame"] = json!(self_contacts);
        }
    }
    let finite = cur.iter().all(|p| p.is_finite());
    rep["self_check"] = json!({"finite": finite, "vertex_count_kept": true, "settled": settled_frame.is_some()});
    Ok(rep)
}
