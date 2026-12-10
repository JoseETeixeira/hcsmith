//! The op `cloth_mesh` (lane MS-D): the implicit cloth on mesh arrays, for the CLOTH row of the
//! Python modifier stack (`hcsmith py`, `_mod_msd_cloth.py`). It copies the Blender 5.2 CLOTH modifier
//! (`MOD_cloth.cc`, `cloth.cc` `clothModifier_do`): the mesh is in object space and the simulation in
//! world space (`cloth_from_mesh`, `cloth_to_object`); the collider meshes (COLLISION modifier,
//! `collisionModifier_deformVerts`) go to world space with their object matrices. The collision
//! triangles are the corner triangles of each mesh (`Mesh::corner_tris`).

use crate::cloth::{Cloth, ClothInput, Settings};
use crate::collision::Collider;
use hcsmith_core::armature::amath::{invert_m4, mul_m4_v3};
use hcsmith_core::bmath::M4;
use hcsmith_core::ops::{Args, Ctx, OpSpec, PType, Registry, req};
use hcsmith_core::topomesh::TopoMesh;
use hcsmith_core::{Error, Result};
use serde_json::{Value, json};
use std::sync::Arc;

const DOC: &str = "Helper of the Python CLOTH modifier row (`hcsmith py`): the implicit cloth (Blender 5.2 port) on mesh arrays, \
object space in and out. data = {positions, world, face_offsets, corner_verts, edges, settings, colliders, steps, the weights \
pin_weight, struct_weight, shear_weight, bend_weight, self_exclude_weight, obj_exclude_weight}; optional state = {x, v} \
(world space, the start state of a point cache read) and timescales (one step for each item, `sim_parms->timescale`; \
in place of steps). result = {positions, x, v} (x and v in world space). Scripts use the CLOTH and COLLISION modifiers, not this op.";

pub fn register(reg: &mut Registry) {
    reg.add(OpSpec {
        name: "cloth_mesh",
        group: "cloth",
        doc: DOC,
        params: vec![req("data", PType::Any, "the mesh, settings and colliders (see the doc)")],
        run: Arc::new(run_op),
    });
}

fn bad(k: &str) -> Error {
    Error::msg(format!("cloth_mesh: data.{k} is missing or has a bad type"))
}

fn floats(v: &Value, k: &str) -> Result<Vec<f32>> {
    v.get(k).and_then(Value::as_array).ok_or_else(|| bad(k))?.iter().map(|x| x.as_f64().map(|f| f as f32).ok_or_else(|| bad(k))).collect()
}

fn floats_opt(v: &Value, k: &str) -> Result<Vec<f32>> {
    if v.get(k).is_none_or(Value::is_null) { Ok(vec![]) } else { floats(v, k) }
}

fn ints(v: &Value, k: &str) -> Result<Vec<u32>> {
    v.get(k).and_then(Value::as_array).ok_or_else(|| bad(k))?.iter().map(|x| x.as_u64().map(|f| f as u32).ok_or_else(|| bad(k))).collect()
}

fn m4(v: &Value, k: &str) -> Result<M4> {
    let a = v.get(k).and_then(Value::as_array).ok_or_else(|| bad(k))?;
    let mut m = [[0f32; 4]; 4];
    if a.len() != 4 {
        return Err(bad(k));
    }
    for (c, col) in a.iter().enumerate() {
        let col = col.as_array().filter(|x| x.len() == 4).ok_or_else(|| bad(k))?;
        for (r, x) in col.iter().enumerate() {
            m[c][r] = x.as_f64().ok_or_else(|| bad(k))? as f32;
        }
    }
    Ok(m)
}

/// A mesh of the data: object-space positions, the world matrix, faces and corner triangles.
struct MeshIn {
    local: Vec<[f32; 3]>,
    world: M4,
    faces: Vec<Vec<u32>>,
    tris: Vec<[u32; 3]>,
}

fn mesh_in(v: &Value, what: &str) -> Result<MeshIn> {
    let local: Vec<[f32; 3]> = floats(v, "positions")?.as_chunks::<3>().0.to_vec();
    let world = m4(v, "world")?;
    let offs = ints(v, "face_offsets")?;
    let cv = ints(v, "corner_verts")?;
    if offs.first() != Some(&0) || offs.last().copied().unwrap_or(0) as usize != cv.len() || offs.windows(2).any(|w| w[1] < w[0] + 3) || cv.iter().any(|&x| x as usize >= local.len()) {
        return Err(Error::msg(format!("cloth_mesh: the {what} faces do not agree with the positions")));
    }
    let faces: Vec<Vec<u32>> = offs.windows(2).map(|w| cv[w[0] as usize..w[1] as usize].to_vec()).collect();
    // Mesh::corner_tris on the object-space positions (the order of mesh_tessellate.cc).
    let tm = TopoMesh::from_pydata(what, &local, &[], &faces).map_err(|e| Error::msg(format!("cloth_mesh: {what}: {e}")))?;
    let (ct, _) = tm.loop_triangles();
    let tris = ct.iter().map(|t| [cv[t[0] as usize], cv[t[1] as usize], cv[t[2] as usize]]).collect();
    Ok(MeshIn { local, world, faces, tris })
}

/// `Settings` from the data (Rust field names; missing keys keep the defaults).
fn settings(v: &Value) -> Settings {
    let mut s = Settings::default();
    let f = |k: &str, d: f32| v.get(k).and_then(Value::as_f64).map(|x| x as f32).unwrap_or(d);
    let b = |k: &str, d: bool| v.get(k).and_then(Value::as_bool).unwrap_or(d);
    s.mass = f("mass", s.mass);
    s.steps_per_frame = v.get("steps_per_frame").and_then(Value::as_u64).map(|x| x.max(1) as u32).unwrap_or(s.steps_per_frame);
    s.air_damping = f("air_damping", s.air_damping);
    s.tension = f("tension", s.tension);
    s.compression = f("compression", s.compression);
    s.shear = f("shear", s.shear);
    s.bending = f("bending", s.bending);
    s.tension_damp = f("tension_damp", s.tension_damp);
    s.compression_damp = f("compression_damp", s.compression_damp);
    s.shear_damp = f("shear_damp", s.shear_damp);
    s.bending_damping = f("bending_damping", s.bending_damping);
    s.tension_max = f("tension_max", s.tension_max);
    s.compression_max = f("compression_max", s.compression_max);
    s.shear_max = f("shear_max", s.shear_max);
    s.bending_max = f("bending_max", s.bending_max);
    s.max_sewing = f("max_sewing", s.max_sewing);
    s.shrink_min = f("shrink_min", s.shrink_min);
    s.use_sewing = b("use_sewing", s.use_sewing);
    s.goalspring = f("goalspring", s.goalspring);
    s.goalfrict = f("goalfrict", s.goalfrict);
    s.use_pins = b("use_pins", s.use_pins);
    if let Some(g) = v.get("gravity").and_then(Value::as_array)
        && g.len() == 3
    {
        s.gravity = [0, 1, 2].map(|k| g[k].as_f64().unwrap_or(0.0) as f32);
    }
    s.collision = b("collision", s.collision);
    s.self_collision = b("self_collision", s.self_collision);
    s.epsilon = f("epsilon", s.epsilon);
    s.selfepsilon = f("selfepsilon", s.selfepsilon);
    s.self_friction = f("self_friction", s.self_friction);
    s.loop_count = v.get("loop_count").and_then(Value::as_u64).map(|x| x.max(1) as u32).unwrap_or(s.loop_count);
    s.clamp = f("clamp", s.clamp);
    s.self_clamp = f("self_clamp", s.self_clamp);
    s
}

fn run_op(_ctx: &mut Ctx, a: &Args) -> Result<Value> {
    let d = a.raw("data");
    let m = mesh_in(d, "cloth")?;
    let edges: Vec<[u32; 2]> = ints(d, "edges")?.as_chunks::<2>().0.to_vec();
    let n = m.local.len();
    let check = |w: &Vec<f32>, k: &str| -> Result<()> {
        if w.is_empty() || w.len() == n { Ok(()) } else { Err(Error::msg(format!("cloth_mesh: data.{k} has {} items, the mesh has {n} vertices", w.len()))) }
    };
    let mut w = [vec![], vec![], vec![], vec![], vec![], vec![]];
    for (k, key) in ["pin_weight", "struct_weight", "shear_weight", "bend_weight", "self_exclude_weight", "obj_exclude_weight"].iter().enumerate() {
        w[k] = floats_opt(d, key)?;
        check(&w[k], key)?;
    }
    let [pin_weight, struct_weight, shear_weight, bend_weight, self_exclude_weight, obj_exclude_weight] = w;
    let s = settings(d.get("settings").unwrap_or(&Value::Null));
    // cloth_from_mesh: x = object_to_world * position (rest = the same, no rest shape key).
    let positions: Vec<[f32; 3]> = m.local.iter().map(|&p| mul_m4_v3(&m.world, p)).collect();
    let input = ClothInput { positions, tris: m.tris.clone(), faces: Some(m.faces.clone()), edges: Some(edges), pin_weight, struct_weight, shear_weight, bend_weight, self_exclude_weight, obj_exclude_weight, ..Default::default() };
    let mut cloth = Cloth::new(&input, s).map_err(|e| Error::msg(format!("cloth_mesh: {e}")))?;
    let mut colliders = vec![];
    if let Some(cs) = d.get("colliders").and_then(Value::as_array) {
        for (k, c) in cs.iter().enumerate() {
            let name = c.get("name").and_then(Value::as_str).map(str::to_string).unwrap_or(format!("collider{k}"));
            let cm = mesh_in(c, &name)?;
            let x: Vec<[f32; 3]> = cm.local.iter().map(|&p| mul_m4_v3(&cm.world, p)).collect();
            let f = |key: &str, dflt: f32| c.get(key).and_then(Value::as_f64).map(|v| v as f32).unwrap_or(dflt);
            let bl = |key: &str, dflt: bool| c.get(key).and_then(Value::as_bool).unwrap_or(dflt);
            colliders.push(Collider::new(&name, x, cm.tris, f("thickness", 0.02), f("friction", 5.0), bl("culling", true), bl("use_normal", false)));
        }
    }
    // SIM_cloth_solver_set_positions after a point cache read.
    if let Some(st) = d.get("state").filter(|x| !x.is_null()) {
        let x: Vec<[f32; 3]> = floats(st, "x")?.as_chunks::<3>().0.to_vec();
        let v: Vec<[f32; 3]> = floats(st, "v")?.as_chunks::<3>().0.to_vec();
        if x.len() != n || v.len() != n {
            return Err(Error::msg(format!("cloth_mesh: data.state must have {n} positions and velocities")));
        }
        cloth.set_state(&x, &v);
    }
    let timescales: Vec<f32> = match d.get("timescales").filter(|x| !x.is_null()) {
        Some(_) => floats(d, "timescales")?,
        None => vec![1.0; d.get("steps").and_then(Value::as_u64).unwrap_or(0) as usize],
    };
    if timescales.iter().any(|t| !(*t > 0.0)) {
        return Err(Error::msg("cloth_mesh: data.timescales must be positive"));
    }
    for &t in &timescales {
        cloth.step_frame_scaled(&mut colliders, t);
    }
    let steps = timescales.len();
    // cloth_to_object: world_to_object = invert_m4_m4(object_to_world), then mul_m4_v3.
    let inv = invert_m4(&m.world).0;
    let mut out = Vec::with_capacity(3 * n);
    let (mut wx, mut wv) = (Vec::with_capacity(3 * n), Vec::with_capacity(3 * n));
    for v in &cloth.verts {
        let p = mul_m4_v3(&inv, v.x);
        out.extend(p.iter().map(|&x| x as f64));
        wx.extend(v.x.iter().map(|&x| x as f64));
        wv.extend(v.v.iter().map(|&x| x as f64));
    }
    Ok(json!({"positions": out, "x": wx, "v": wv, "steps": steps, "springs": cloth.springs.len(), "collision_tris": m.tris.len()}))
}
