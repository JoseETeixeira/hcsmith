//! Skin weight transfer: nearest surface point on a skinned source mesh, barycentric blend of the
//! three corner influences, top 4 (per JOINTS/WEIGHTS set) renormalized. Joints are matched by
//! node name between the source skin and the target skin.

use crate::bvh::Bvh;
use crate::mesh::{Attribute, MeshData, normalize_influences};
use crate::scene::Scene;
use crate::{Error, Result};
use glam::{DMat4, DVec3};
use serde_json::{Value, json};
use std::collections::HashMap;

/// Source surface: world triangles with per-corner influences (joint NAMES, weight).
pub struct WeightSource {
    pub bvh: Bvh,
    pub corner_inf: Vec<[Vec<(String, f32)>; 3]>,
}

/// Build a weight source from a skinned object of a scene (world space, glTF axes).
pub fn source_from_scene(scene: &Scene, node: usize) -> Result<WeightSource> {
    let skin = scene.node_skin(node).ok_or_else(|| Error::msg(format!("source object '{}' has no skin", scene.node_name(node))))?;
    let (joints, _) = scene.skin_joints(skin)?;
    let jname: Vec<String> = joints.iter().map(|&j| scene.node_name(j)).collect();
    let world = scene.world_matrices()[node];
    let mesh = scene.node_mesh(node).unwrap();
    let mut tris = Vec::new();
    let mut inf = Vec::new();
    for p in 0..scene.prim_count(mesh) {
        let md = scene.read_prim(mesh, p)?;
        if md.mode != 4 || !md.is_skinned() {
            continue;
        }
        let per_v: Vec<Vec<(String, f32)>> = (0..md.vertex_count())
            .map(|v| md.influences(v).into_iter().filter_map(|(j, w)| jname.get(j as usize).map(|n| (n.clone(), w))).collect())
            .collect();
        for f in 0..md.tri_count() {
            let t = md.tri(f);
            tris.push(t.map(|v| world.transform_point3(md.pos(v).as_dvec3())));
            inf.push(t.map(|v| per_v[v].clone()));
        }
    }
    if tris.is_empty() {
        return Err(Error::msg("source object has no skinned triangles (JOINTS_0 and WEIGHTS_0 missing)"));
    }
    Ok(WeightSource { bvh: Bvh::new(tris), corner_inf: inf })
}

/// Transfer to one primitive of the target. `joint_index` maps a joint node name to the target
/// skin's joint index. `only_unweighted`: change only vertices whose weights sum to 0 (or that have
/// no skin attributes yet). Returns stats.
pub fn transfer(
    md: &mut MeshData,
    world: DMat4,
    src: &WeightSource,
    joint_index: &HashMap<String, u32>,
    max_dist: f64,
    only_unweighted: bool,
) -> Value {
    let nv = md.vertex_count();
    // Enough JOINTS_n / WEIGHTS_n sets for the source influences (at most 2 sets = 8 influences).
    let src_max = src.corner_inf.iter().flat_map(|c| c.iter().map(|v| v.len())).max().unwrap_or(4);
    let want_sets = src_max.div_ceil(4).clamp(1, 2);
    let mut sets = md.skin_sets().len();
    while sets < want_sets {
        let jt = md.attr("JOINTS_0").map(|a| a.component_type).unwrap_or(crate::gltf::UNSIGNED_SHORT);
        md.set_attr(Attribute { semantic: format!("JOINTS_{sets}"), comps: 4, data: vec![0.0; nv * 4], component_type: jt, normalized: false });
        md.set_attr(Attribute { semantic: format!("WEIGHTS_{sets}"), comps: 4, data: vec![0.0; nv * 4], component_type: crate::gltf::FLOAT, normalized: false });
        sets += 1;
    }
    let mut changed = 0;
    let mut far = 0;
    let mut missing_joint = 0;
    let mut max_seen: f64 = 0.0;
    let mut unmatched: Vec<String> = Vec::new();
    for v in 0..nv {
        if only_unweighted {
            let s: f32 = md.influences(v).iter().map(|x| x.1).sum();
            if s > 0.0 {
                continue;
            }
        }
        let p: DVec3 = world.transform_point3(md.pos(v).as_dvec3());
        let Some(hit) = src.bvh.closest(p, f64::INFINITY) else { continue };
        max_seen = max_seen.max(hit.t);
        if hit.t > max_dist {
            far += 1;
        }
        let mut acc: Vec<(u32, f32)> = Vec::new();
        for k in 0..3 {
            for (name, w) in &src.corner_inf[hit.tri][k] {
                match joint_index.get(name) {
                    Some(&j) => match acc.iter_mut().find(|x| x.0 == j) {
                        Some(x) => x.1 += w * hit.bary[k] as f32,
                        None => acc.push((j, w * hit.bary[k] as f32)),
                    },
                    None => {
                        missing_joint += 1;
                        if unmatched.len() < 8 && !unmatched.contains(name) {
                            unmatched.push(name.clone());
                        }
                    }
                }
            }
        }
        let sets = md.skin_sets().len();
        let acc = normalize_influences(acc, sets * 4);
        if acc.is_empty() {
            continue;
        }
        md.set_influences(v, acc);
        changed += 1;
    }
    json!({"verts": nv, "changed": changed, "farther_than_max_dist": far, "max_distance_m": max_seen,
           "source_influences_without_target_joint": missing_joint, "unmatched_joint_names": unmatched})
}
