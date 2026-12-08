//! Scene merge and skin binding.
//!
//! - [`append`]: merge a second glTF document into the scene (meshes, skeleton, skins,
//!   materials, images, animations). Every index is offset; names get an optional prefix, and a
//!   node name that is already in use gets a unique suffix.
//! - [`bind_to_skin`]: bind a mesh object to an existing skin (same joints, same inverse bind
//!   matrices). Vertices move into the bind space of the skin, so the rest pose does not change.
//! - [`make_skin`]: a new skin from a root joint (all descendant nodes without a mesh are joints),
//!   with inverse bind matrices from the current pose.

use crate::gltf::{Accessor, FLOAT, UNSIGNED_SHORT};
use crate::mesh::Attribute;
use crate::scene::Scene;
use crate::{Error, Result};
use glam::{DMat3, DMat4, DVec3};
use serde_json::{Map, Value, json};

fn off(v: &mut Value, k: &str, by: usize) {
    if let Some(x) = v.get(k).and_then(|x| x.as_u64()) {
        v[k] = json!(x as usize + by);
    }
}

fn off_map(v: &mut Value, by: usize) {
    if let Some(m) = v.as_object_mut() {
        for x in m.values_mut() {
            if let Some(i) = x.as_u64() {
                *x = json!(i as usize + by);
            }
        }
    }
}

/// Offset texture references in a material: every object under a key that ends in "Texture"
/// (any case) with an "index".
fn off_textures(v: &mut Value, by: usize) {
    match v {
        Value::Object(m) => {
            for (k, x) in m.iter_mut() {
                if k.to_ascii_lowercase().ends_with("texture") && x.get("index").is_some() {
                    off(x, "index", by);
                }
                off_textures(x, by);
            }
        }
        Value::Array(a) => a.iter_mut().for_each(|x| off_textures(x, by)),
        _ => {}
    }
}

fn prefixed(v: &mut Value, prefix: &str) {
    if prefix.is_empty() {
        return;
    }
    if let Some(n) = v.get("name").and_then(|x| x.as_str()) {
        v["name"] = json!(format!("{prefix}{n}"));
    }
}

/// True when a node has no mesh, camera or skin (a joint or an empty).
fn is_plain(n: &Value) -> bool {
    n.get("mesh").is_none() && n.get("camera").is_none() && n.get("skin").is_none()
}

/// Joint nodes of all skins of a document.
fn joint_nodes(s: &Scene) -> Vec<bool> {
    let n = s.nodes().len();
    let mut out = vec![false; n];
    for sk in s.skins() {
        for j in sk.get("joints").and_then(|v| v.as_array()).into_iter().flatten().filter_map(|x| x.as_u64()) {
            if (j as usize) < n {
                out[j as usize] = true;
            }
        }
    }
    out
}

/// Skeleton nodes of a document: skin joints and their plain ancestors (for example the armature root).
fn skeleton_nodes(s: &Scene) -> Vec<bool> {
    let n = s.nodes().len();
    let parents = s.parents();
    let joints = joint_nodes(s);
    let mut out = vec![false; n];
    for j in (0..n).filter(|&j| joints[j]) {
        let mut c = Some(j);
        let mut depth = 0;
        while let Some(i) = c {
            if out[i] || depth > 1000 || !is_plain(&s.nodes()[i]) {
                break;
            }
            out[i] = true;
            c = parents[i];
            depth += 1;
        }
    }
    out
}

/// Distance of two world matrices: (translation distance, largest difference of the 3x3 part).
fn world_diff(a: &DMat4, b: &DMat4) -> (f64, f64) {
    let dt = (a.w_axis - b.w_axis).truncate().length();
    let d = *a - *b;
    let dr = [d.x_axis, d.y_axis, d.z_axis].iter().map(|c| c.truncate().abs().max_element()).fold(0.0, f64::max);
    (dt, dr)
}

/// Largest world difference (metres, and 3x3 part) at which a scene joint is reused for a joint of the same name.
pub const REUSE_TOL: f64 = 1e-4;

/// Merge `other` into `scene` with joint reuse on. See [`append_opts`].
pub fn append(scene: &mut Scene, other: Scene, prefix: &str, objects: Option<&str>) -> Result<Value> {
    append_opts(scene, other, prefix, objects, true)
}

/// Merge `other` into `scene`. Returns a JSON summary (added objects, reused and renamed nodes, warnings).
///
/// `reuse_joints`: an appended skeleton node (skin joint or its plain ancestor, in either document) whose
/// final name (prefix + name) is a plain scene node at the same world place (within [`REUSE_TOL`]) is not
/// added: the scene node takes its place (skins, animations and children point to it). The same name at
/// another place gives an error that names the fix. With `false`, every node is added and a used name gets
/// `.001` (the result and the warnings list the renamed nodes).
pub fn append_opts(scene: &mut Scene, other: Scene, prefix: &str, objects: Option<&str>, reuse_joints: bool) -> Result<Value> {
    let mut other = other;
    // Optional filter: keep only matching nodes. A kept node whose parent goes gets its world
    // matrix as local matrix (or the reused scene node as parent). Skins with a dropped joint and all
    // animations go.
    let keep: Option<Vec<bool>> = match objects {
        Some(pat) => {
            let sel = other.select_objects(pat)?;
            let mut k = vec![false; other.nodes().len()];
            for n in sel {
                k[n] = true;
            }
            Some(k)
        }
        None => None,
    };
    let kept = |i: usize| keep.as_ref().map(|k| k[i]).unwrap_or(true);
    let o_worlds = other.world_matrices();
    let o_parents = other.parents();
    let n_other = other.nodes().len();
    // Joint reuse: map appended skeleton nodes to scene nodes with the same name and place.
    let mut reused: Vec<Option<usize>> = vec![None; n_other];
    let o_skel = skeleton_nodes(&other);
    if reuse_joints {
        let o_joint = joint_nodes(&other);
        let s_skel = skeleton_nodes(scene);
        let s_joint = joint_nodes(scene);
        let s_worlds = scene.world_matrices();
        let mut by_name: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
        for i in 0..scene.nodes().len() {
            if let Some(nm) = scene.nodes()[i].get("name").and_then(|v| v.as_str()) {
                by_name.entry(nm.to_string()).or_insert(i);
            }
        }
        let mut used = std::collections::HashSet::new();
        for i in 0..n_other {
            let node = &other.nodes()[i];
            let Some(nm) = node.get("name").and_then(|v| v.as_str()) else { continue };
            let name = format!("{prefix}{nm}");
            let Some(&s) = by_name.get(&name) else { continue };
            if !is_plain(node) || !is_plain(&scene.nodes()[s]) || !(o_skel[i] || s_skel[s]) || used.contains(&s) {
                continue;
            }
            let (dt, dr) = world_diff(&o_worlds[i], &s_worlds[s]);
            if dt <= REUSE_TOL && dr <= REUSE_TOL {
                reused[i] = Some(s);
                used.insert(s);
            } else if kept(i) && (o_joint[i] || s_joint[s]) {
                return Err(Error::msg(format!(
                    "append: the file has joint '{name}' and the scene has a node '{name}' at another place ({dt:.4} m away, \
                     3x3 difference {dr:.4}). Joints match by name, so the scene keeps one joint per name. Fix: append only the \
                     mesh objects that you need (objects = their names; the joints of the file then stay out), or give prefix \
                     (for example \"src_\") or joints=\"rename\" to keep both skeletons (then bind and transfer_weights see \
                     other joint names)"
                )));
            }
        }
    }
    let appended = |i: usize| kept(i) && reused[i].is_none();
    let count = |s: &Scene, k: &str| s.doc().get(k).and_then(|v| v.as_array()).map(|a| a.len()).unwrap_or(0);
    let (o_nodes, o_meshes, o_mats, o_tex, o_samp, o_skins, o_cams) =
        (count(scene, "nodes"), count(scene, "meshes"), count(scene, "materials"), count(scene, "textures"), count(scene, "samplers"), count(scene, "skins"), count(scene, "cameras"));
    let o_img = scene.data.images.len();
    let o_acc = scene.data.accessors.len();
    let before_objects = scene.object_names();
    let doc = other.data.doc.as_object_mut().ok_or_else(|| Error::msg("appended file has no glTF root object"))?;
    let take = |doc: &mut Map<String, Value>, k: &str| -> Vec<Value> { doc.remove(k).and_then(|v| if let Value::Array(a) = v { Some(a) } else { None }).unwrap_or_default() };
    let mut nodes = take(doc, "nodes");
    let mut meshes = take(doc, "meshes");
    let mut mats = take(doc, "materials");
    let mut texs = take(doc, "textures");
    let samplers = take(doc, "samplers");
    let images = take(doc, "images");
    let mut skins = take(doc, "skins");
    let cams = take(doc, "cameras");
    let mut anims = take(doc, "animations");
    let scenes = take(doc, "scenes");
    let scene_i = doc.get("scene").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
    let mut warnings = Vec::new();
    if doc.get("extensions").map(|e| e.as_object().map(|o| !o.is_empty()).unwrap_or(false)).unwrap_or(false) {
        warnings.push("root extensions of the appended file (for example lights) are not merged".to_string());
    }
    // Node index map (old -> new): reused nodes -> their scene node; added nodes -> new index; dropped -> None.
    let mut c = 0;
    let nmap: Vec<Option<usize>> = (0..nodes.len())
        .map(|i| {
            if let Some(s) = reused[i] {
                Some(s)
            } else if kept(i) {
                c += 1;
                Some(o_nodes + c - 1)
            } else {
                None
            }
        })
        .collect();
    // Added nodes whose parent is a reused scene node become its children (local matrix kept: same place).
    let mut attach: Vec<(usize, usize)> = Vec::new();
    for i in (0..nodes.len()).filter(|&i| appended(i)) {
        if let Some(s) = o_parents[i].and_then(|p| reused[p]) {
            attach.push((s, nmap[i].unwrap()));
        }
    }
    let mut roots: Vec<usize> = scenes.get(scene_i).and_then(|s| s.get("nodes")).and_then(|v| v.as_array()).map(|a| a.iter().filter_map(|x| x.as_u64().map(|x| x as usize)).collect()).unwrap_or_default();
    if roots.is_empty() || keep.is_some() {
        roots = (0..nodes.len()).filter(|&i| o_parents.get(i).map(|p| p.is_none()).unwrap_or(true)).collect();
    }
    roots.retain(|&r| r < nodes.len() && appended(r));
    if let Some(k) = &keep {
        // Kept nodes whose parent is dropped (and not reused) become roots with their world matrix.
        roots = (0..nodes.len()).filter(|&i| appended(i) && o_parents[i].map(|p| !k[p] && reused[p].is_none()).unwrap_or(true)).collect();
        for &r in &roots {
            if let Some(o) = nodes[r].as_object_mut() {
                for key in ["matrix", "translation", "rotation", "scale"] {
                    o.remove(key);
                }
                if o_worlds[r] != glam::DMat4::IDENTITY {
                    o.insert("matrix".into(), json!(o_worlds[r].to_cols_array()));
                }
            }
        }
        let mut dropped_skins = vec![false; skins.len()];
        for (si, sk) in skins.iter().enumerate() {
            let js = sk.get("joints").and_then(|v| v.as_array()).cloned().unwrap_or_default();
            dropped_skins[si] = js.iter().filter_map(|x| x.as_u64()).any(|j| nmap.get(j as usize).copied().flatten().is_none());
        }
        for n in nodes.iter_mut() {
            let sk = n.get("skin").and_then(|v| v.as_u64()).map(|x| x as usize);
            if let (Some(si), Some(o)) = (sk, n.as_object_mut()) {
                if dropped_skins.get(si).copied().unwrap_or(true) {
                    o.remove("skin");
                    warnings.push("a kept object lost its skin because its joints were not kept and are not in the scene".to_string());
                }
            }
        }
        if !anims.is_empty() {
            warnings.push(format!("{} animations of the appended file were not kept (objects filter)", anims.len()));
            anims.clear();
        }
    }
    let map_node = |x: &mut Value| {
        if let Some(i) = x.as_u64() {
            *x = nmap.get(i as usize).copied().flatten().map(|v| json!(v)).unwrap_or(Value::Null);
        }
    };
    // Children of an added node: only added nodes (a reused node keeps its scene parent).
    let map_child = |x: &mut Value| {
        if let Some(i) = x.as_u64() {
            let i = i as usize;
            *x = if i < reused.len() && appended(i) { nmap[i].map(|v| json!(v)).unwrap_or(Value::Null) } else { Value::Null };
        }
    };
    // Re-index.
    let mut renamed = Vec::new();
    let mut renamed_skeleton = 0usize;
    let mut taken: std::collections::HashSet<String> = (0..scene.nodes().len()).map(|i| scene.node_name(i)).collect();
    for (i, n) in nodes.iter_mut().enumerate() {
        if !appended(i) {
            continue;
        }
        off(n, "mesh", o_meshes);
        off(n, "skin", o_skins);
        off(n, "camera", o_cams);
        if let Some(c) = n.get_mut("children").and_then(|v| v.as_array_mut()) {
            c.iter_mut().for_each(map_child);
            c.retain(|x| !x.is_null());
            if c.is_empty() {
                n.as_object_mut().unwrap().remove("children");
            }
        }
        let base = n.get("name").and_then(|v| v.as_str()).map(|s| s.to_string()).unwrap_or_else(|| format!("node{i}"));
        let mut name = format!("{prefix}{base}");
        if taken.contains(&name) {
            let mut k = 1;
            while taken.contains(&format!("{name}.{k:03}")) {
                k += 1;
            }
            let new = format!("{name}.{k:03}");
            renamed.push(json!({"from": name, "to": new}));
            if o_skel[i] {
                renamed_skeleton += 1;
            }
            name = new;
        }
        taken.insert(name.clone());
        n["name"] = json!(name);
    }
    for m in meshes.iter_mut() {
        prefixed(m, prefix);
        if let Some(ps) = m.get_mut("primitives").and_then(|v| v.as_array_mut()) {
            for p in ps.iter_mut() {
                if let Some(a) = p.get_mut("attributes") {
                    off_map(a, o_acc);
                }
                off(p, "indices", o_acc);
                off(p, "material", o_mats);
                if let Some(ts) = p.get_mut("targets").and_then(|v| v.as_array_mut()) {
                    ts.iter_mut().for_each(|t| off_map(t, o_acc));
                }
            }
        }
    }
    for m in mats.iter_mut() {
        prefixed(m, prefix);
        off_textures(m, o_tex);
    }
    for t in texs.iter_mut() {
        off(t, "source", o_img);
        off(t, "sampler", o_samp);
        if let Some(e) = t.get_mut("extensions").and_then(|v| v.as_object_mut()) {
            for x in e.values_mut() {
                off(x, "source", o_img);
            }
        }
    }
    for s in skins.iter_mut() {
        prefixed(s, prefix);
        if let Some(c) = s.get_mut("joints").and_then(|v| v.as_array_mut()) {
            c.iter_mut().for_each(map_node);
        }
        if let Some(x) = s.get_mut("skeleton") {
            map_node(x);
        }
        off(s, "inverseBindMatrices", o_acc);
    }
    for a in anims.iter_mut() {
        prefixed(a, prefix);
        if let Some(ss) = a.get_mut("samplers").and_then(|v| v.as_array_mut()) {
            for s in ss.iter_mut() {
                off(s, "input", o_acc);
                off(s, "output", o_acc);
            }
        }
        if let Some(cs) = a.get_mut("channels").and_then(|v| v.as_array_mut()) {
            for c in cs.iter_mut() {
                if let Some(x) = c.get_mut("target").and_then(|t| t.get_mut("node")) {
                    map_node(x);
                }
            }
        }
    }
    // extensionsUsed / Required.
    for key in ["extensionsUsed", "extensionsRequired"] {
        let add: Vec<Value> = doc.get(key).and_then(|v| v.as_array()).cloned().unwrap_or_default();
        if !add.is_empty() {
            let list = scene.array_mut(key);
            for x in add {
                if !list.contains(&x) {
                    list.push(x);
                }
            }
        }
    }
    let nodes: Vec<Value> = nodes.into_iter().enumerate().filter(|(i, _)| appended(*i)).map(|(_, n)| n).collect();
    let n_nodes = nodes.len();
    scene.array_mut("nodes").extend(nodes);
    for (s, child) in &attach {
        let node = &mut scene.array_mut("nodes")[*s];
        if node.get("children").and_then(|v| v.as_array()).is_none() {
            node["children"] = json!([]);
        }
        node["children"].as_array_mut().unwrap().push(json!(child));
    }
    scene.array_mut("meshes").extend(meshes);
    scene.array_mut("materials").extend(mats);
    scene.array_mut("textures").extend(texs);
    scene.array_mut("samplers").extend(samplers);
    scene.array_mut("images").extend(images);
    scene.array_mut("skins").extend(skins);
    scene.array_mut("cameras").extend(cams);
    scene.array_mut("animations").extend(anims);
    for k in ["meshes", "materials", "textures", "samplers", "images", "skins", "cameras", "animations"] {
        if scene.doc().get(k).and_then(|v| v.as_array()).map(|a| a.is_empty()).unwrap_or(false) {
            scene.doc_mut().as_object_mut().unwrap().remove(k);
        }
    }
    scene.data.accessors.extend(other.data.accessors);
    scene.data.images.extend(other.data.images);
    let si = scene.doc().get("scene").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
    if scene.array_mut("scenes").is_empty() {
        scene.array_mut("scenes").push(json!({"nodes": []}));
    }
    let sc = &mut scene.array_mut("scenes")[si];
    if sc.get("nodes").and_then(|v| v.as_array()).is_none() {
        sc["nodes"] = json!([]);
    }
    let list = sc["nodes"].as_array_mut().unwrap();
    for r in roots {
        if let Some(v) = nmap.get(r).copied().flatten() {
            list.push(json!(v));
        }
    }
    let added: Vec<String> = scene.object_names().into_iter().filter(|n| !before_objects.contains(n)).collect();
    if !renamed.is_empty() {
        let ex: Vec<String> = renamed.iter().take(4).map(|r| format!("{} -> {}", r["from"].as_str().unwrap_or(""), r["to"].as_str().unwrap_or(""))).collect();
        warnings.push(format!("{} appended nodes got a new name because the scene uses the name: {}{} (see renamed_nodes)", renamed.len(), ex.join(", "), if renamed.len() > 4 { ", ..." } else { "" }));
    }
    if renamed_skeleton > 0 {
        warnings.push(format!(
            "{renamed_skeleton} of the renamed nodes are skeleton nodes (joints): bind and transfer_weights match joints by name, so they do not \
             match the scene joints. To share one skeleton, use joints=\"reuse\" (default) with no prefix"
        ));
    }
    let reused_names: Vec<String> = reused.iter().flatten().map(|&s| scene.node_name(s)).collect();
    let o_joint_count = reused.iter().enumerate().filter(|(i, r)| r.is_some() && o_skel[*i]).count();
    Ok(json!({"added_objects": added, "added_nodes": n_nodes, "reused_nodes": reused_names.len(), "reused_skeleton_nodes": o_joint_count,
              "reused_examples": reused_names.iter().take(3).collect::<Vec<_>>(), "renamed_nodes": renamed, "skins": scene.skins().len(), "warnings": warnings}))
}

/// The matrix that maps mesh-local positions to world at the rest pose of a skin:
/// jointWorld * inverseBind (taken from the first joint). Also returns the largest difference
/// between joints (0 when the skeleton is in its bind pose).
pub fn skin_bind_matrix(scene: &Scene, skin: usize) -> Result<(DMat4, f64)> {
    let (joints, ibm) = scene.skin_joints(skin)?;
    if joints.is_empty() {
        return Err(Error::msg(format!("skin {skin} has no joints")));
    }
    let w = scene.world_matrices();
    let m0 = w[joints[0]] * ibm[0];
    let mut dev: f64 = 0.0;
    for (k, &j) in joints.iter().enumerate() {
        let m = w[j] * ibm[k];
        let d = (m - m0).to_cols_array().iter().fold(0.0f64, |a, x| a.max(x.abs()));
        dev = dev.max(d);
    }
    Ok((m0, dev))
}

/// Bind object `node` to `skin`: vertices (and normals, tangents) move from the node's world space
/// into the skin's bind space, the node's own transform is cleared, and vertices without weights
/// get weight 1 on the nearest joint (run `transfer_weights` after this for real weights).
pub fn bind_to_skin(scene: &mut Scene, node: usize, skin: usize) -> Result<Value> {
    let (joints, _) = scene.skin_joints(skin)?;
    let (mbind, dev) = skin_bind_matrix(scene, skin)?;
    let worlds = scene.world_matrices();
    let to_bind = mbind.inverse() * worlds[node];
    let lin = DMat3::from_mat4(to_bind);
    let nlin = lin.inverse().transpose();
    let jpos: Vec<DVec3> = joints.iter().map(|&j| worlds[j].w_axis.truncate()).collect();
    let mesh = scene.make_mesh_unique(node)?;
    let mut prims = scene.read_mesh(mesh)?;
    let mut rigid = 0usize;
    for md in prims.iter_mut() {
        let nv = md.vertex_count();
        let world_pos: Vec<DVec3> = (0..nv).map(|v| worlds[node].transform_point3(md.pos(v).as_dvec3())).collect();
        let newp: Vec<glam::Vec3> = (0..nv).map(|v| to_bind.transform_point3(md.pos(v).as_dvec3()).as_vec3()).collect();
        md.set_positions(&newp);
        if let Some(a) = md.attr_mut("NORMAL") {
            for v in 0..nv {
                let n = (nlin * a.vec3(v).as_dvec3()).normalize_or_zero();
                a.set_vec3(v, n.as_vec3());
            }
        }
        if let Some(a) = md.attr_mut("TANGENT") {
            for v in 0..nv {
                let r = a.row(v);
                let t = (lin * DVec3::new(r[0] as f64, r[1] as f64, r[2] as f64)).normalize_or_zero();
                let row = a.row_mut(v);
                row[0] = t.x as f32;
                row[1] = t.y as f32;
                row[2] = t.z as f32;
            }
        }
        if !md.is_skinned() {
            md.set_attr(Attribute { semantic: "JOINTS_0".into(), comps: 4, data: vec![0.0; nv * 4], component_type: UNSIGNED_SHORT, normalized: false });
            md.set_attr(Attribute { semantic: "WEIGHTS_0".into(), comps: 4, data: vec![0.0; nv * 4], component_type: FLOAT, normalized: false });
        }
        for (v, q) in world_pos.iter().enumerate() {
            let s: f32 = md.influences(v).iter().map(|x| x.1).sum();
            let valid = md.influences(v).iter().all(|x| (x.0 as usize) < joints.len());
            if s > 0.0 && valid {
                continue;
            }
            let j = (0..jpos.len()).min_by(|&a, &b| (jpos[a] - *q).length_squared().total_cmp(&(jpos[b] - *q).length_squared())).unwrap_or(0);
            md.set_influences(v, vec![(j as u32, 1.0)]);
            rigid += 1;
        }
    }
    scene.write_mesh(mesh, &prims)?;
    let n = &mut scene.array_mut("nodes")[node];
    if let Some(o) = n.as_object_mut() {
        for k in ["matrix", "translation", "rotation", "scale"] {
            o.remove(k);
        }
        o.insert("skin".into(), json!(skin));
    }
    let parent_moves = scene.parents()[node].map(|p| scene.world_matrices()[p] != DMat4::IDENTITY).unwrap_or(false);
    let mut warnings = Vec::new();
    if dev > 1e-3 {
        warnings.push(format!("the skeleton is not in its bind pose (largest matrix difference {dev:.4}); the bind uses the first joint"));
    }
    if parent_moves {
        warnings.push("the object has a parent with a transform; glTF ignores it for skinned meshes".to_string());
    }
    Ok(json!({"object": scene.node_name(node), "skin": skin, "joints": joints.len(), "verts_given_nearest_joint": rigid, "warnings": warnings}))
}

/// New skin with `root` and all its descendant nodes that have no mesh as joints. The inverse bind
/// matrices use the current pose and the world matrix of `bind_node`, so the vertices of that
/// object stay where they are.
pub fn make_skin(scene: &mut Scene, root: usize, bind_node: usize) -> Result<usize> {
    let worlds = scene.world_matrices();
    let mut joints = Vec::new();
    let mut stack = vec![root];
    while let Some(n) = stack.pop() {
        let nd = &scene.nodes()[n];
        if nd.get("mesh").is_none() {
            joints.push(n);
        }
        if let Some(c) = nd.get("children").and_then(|v| v.as_array()) {
            for x in c.iter().rev().filter_map(|x| x.as_u64()) {
                stack.push(x as usize);
            }
        }
    }
    if joints.is_empty() {
        return Err(Error::msg(format!("'{}' has no joint nodes", scene.node_name(root))));
    }
    let wb = worlds[bind_node];
    let mut vals = Vec::with_capacity(joints.len() * 16);
    for &j in &joints {
        let m = worlds[j].inverse() * wb;
        vals.extend(m.to_cols_array().iter().map(|x| *x as f32));
    }
    let mut acc = Accessor::from_f32(FLOAT, 16, false, &vals);
    acc.ty = "MAT4".into();
    let ai = scene.add_accessor(acc);
    let name = format!("{}_skin", scene.node_name(root));
    let skins = scene.array_mut("skins");
    skins.push(json!({"name": name, "joints": joints, "skeleton": root, "inverseBindMatrices": ai}));
    Ok(skins.len() - 1)
}
