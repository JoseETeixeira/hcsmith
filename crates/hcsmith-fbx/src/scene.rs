//! The FBX import result (Blender data of `import.rs`) as a glTF scene.
//!
//! - Each Blender object is a node. The node local matrix (Blender space) is
//!   `[T(0, bone length, 0) for a bone parent] @ matrix_parent_inverse @ matrix_basis`.
//! - An armature is a node with `extras.hcsmith_armature`. Each bone is a joint node with
//!   `extras.hcsmith_bone` (head, tail, roll in armature space, Z-up). The joint node TRS is
//!   `offset * channel` (lane M4-C rule B1), so `Armature::from_scene` reads the Blender rest and pose.
//! - A mesh with an armature modifier gets a glTF skin: all bones of the armature as joints, the
//!   inverse bind matrix `C @ arm_mat^-1 @ C^-1` with the vertices in armature space and the identity
//!   node transform (Blender glTF exporter convention; for a node with children:
//!   `C @ arm_mat^-1 @ arm_world^-1 @ mesh_world @ C^-1` and the node transform), and the raw vertex
//!   group weights of the bones in as many JOINTS_n/WEIGHTS_n sets as necessary.
//! - Shape keys are morph targets (`extras.targetNames`, node `weights` = key values).
//! - One glTF animation for each Blender action; time = frame / (fps / fps_base).

use crate::import::{BlMaterial, Imported, ObData};
use crate::pymath::*;
use hcsmith_core::armature::NodeMap;
use hcsmith_core::armature::amath::{QT_IDENT, loc_quat_size_to_mat4, mat4_to_loc_quat_size, mul_m4};
use hcsmith_core::armature::bone::{armature_from_edit, offset_matrix};
use hcsmith_core::armature::gltf_io::set_node_trs_blender;
use hcsmith_core::bmath::{ObRot, eulo_to_quat, object_to_mat4};
use hcsmith_core::gltf::{Accessor, FLOAT, UNSIGNED_SHORT};
use hcsmith_core::mesh::{Attribute, MeshData};
use hcsmith_core::topomesh::{Domain, TopoMesh};
use hcsmith_core::Scene;
use serde_json::{Map, Value, json};
use std::collections::HashMap;

type R<T> = Result<T, String>;

/// glTF primitives of a mesh like `topomesh::to_gltf`, and the source vertex of each glTF vertex.
pub struct Prims {
    pub prims: Vec<MeshData>,
    pub src_vert: Vec<Vec<u32>>,
}

fn fbits(x: f32) -> u32 {
    if x == 0.0 { 0 } else { x.to_bits() }
}

fn round4(x: f32) -> f32 {
    (x * 10000.0).round_ties_even() / 10000.0
}

fn record_cmp(a: &[u32], b: &[u32]) -> std::cmp::Ordering {
    match a.len() {
        1 => a[0].cmp(&b[0]),
        2 => {
            let x = (a[1] as u64) << 32 | a[0] as u64;
            let y = (b[1] as u64) << 32 | b[0] as u64;
            x.cmp(&y)
        }
        _ => a.cmp(b),
    }
}

/// `topomesh::to_gltf` (normals, UVs, first color layer) with the source vertex map.
pub fn to_prims(m: &TopoMesh) -> Prims {
    let (tris, owner) = m.loop_triangles();
    let cn: Vec<[f32; 3]> = m
            .corner_normals()
        .iter()
        .map(|n| {
            let r = [round4(n[0]), round4(n[1]), round4(n[2])];
            let l = ((r[0] * r[0] + r[1] * r[1]) + r[2] * r[2]).sqrt();
            let v = if l != 0.0 { [r[0] / l, r[1] / l, r[2] / l] } else { r };
            if v[0] == 0.0 && v[1] == 0.0 && v[2] == 0.0 { [v[0], v[1], 1.0] } else { v }
        })
        .collect();
    let mut slots: Vec<i32> = owner.iter().map(|&f| *m.material_index.get(f as usize).unwrap_or(&0)).collect();
    if m.materials.is_empty() {
        slots.iter_mut().for_each(|s| *s = -1);
    }
    let mut uniq_slots = slots.clone();
    uniq_slots.sort_unstable();
    uniq_slots.dedup();
    let mut out = Prims { prims: Vec::new(), src_vert: Vec::new() };
    for slot in uniq_slots {
        let corners: Vec<u32> = tris.iter().zip(&slots).filter(|(_, s)| **s == slot).flat_map(|(t, _)| t.iter().copied()).collect();
        let rec = |c: u32| -> Vec<u32> {
            let c = c as usize;
            let mut r = vec![m.corner_verts[c]];
            let v = cn[c];
            r.extend([fbits(v[0]), fbits(v[2]), fbits(-v[1])]);
            for l in &m.uv_layers {
                let uv = l.data[c];
                r.extend([fbits(uv[0]), fbits(-uv[1] + 1.0)]);
            }
            if let Some(l) = m.color_layers.first() {
                let col = if l.domain == Domain::Corner { l.data[c] } else { l.data[m.corner_verts[c] as usize] };
                r.extend(col.iter().map(|&x| fbits(x)));
            }
            r
        };
        let recs: Vec<Vec<u32>> = corners.iter().map(|&c| rec(c)).collect();
        let mut order: Vec<usize> = (0..recs.len()).collect();
        order.sort_by(|&a, &b| record_cmp(&recs[a], &recs[b]));
        let mut uniq: Vec<usize> = Vec::new();
        let mut inv = vec![0u32; recs.len()];
        for &i in &order {
            if let Some(&last) = uniq.last() {
                if recs[last] == recs[i] {
                    inv[i] = (uniq.len() - 1) as u32;
                    continue;
                }
            }
            uniq.push(i);
            inv[i] = (uniq.len() - 1) as u32;
        }
        let mut pos = Vec::with_capacity(uniq.len() * 3);
        let mut nor = Vec::with_capacity(uniq.len() * 3);
        let mut uvd: Vec<Vec<f32>> = vec![Vec::new(); m.uv_layers.len()];
        let mut cold = Vec::new();
        let mut src = Vec::with_capacity(uniq.len());
        for &u in &uniq {
            let c = corners[u] as usize;
            let v = m.corner_verts[c];
            src.push(v);
            let p = m.positions[v as usize];
            pos.extend([p[0], p[2], -p[1]]);
            let r = &recs[u];
            nor.extend([f32::from_bits(r[1]), f32::from_bits(r[2]), f32::from_bits(r[3])]);
            let mut k = 4;
            for l in uvd.iter_mut() {
                l.extend([f32::from_bits(r[k]), f32::from_bits(r[k + 1])]);
                k += 2;
            }
            if !m.color_layers.is_empty() {
                cold.extend((0..4).map(|j| f32::from_bits(r[k + j])));
            }
        }
        let mut attrs = vec![Attribute::new("POSITION", 3, pos), Attribute::new("NORMAL", 3, nor)];
        for (i, l) in uvd.into_iter().enumerate() {
            attrs.push(Attribute::new(&format!("TEXCOORD_{i}"), 2, l));
        }
        if !cold.is_empty() {
            attrs.push(Attribute::new("COLOR_0", 4, cold));
        }
        let material = if slot >= 0 { m.materials.get(slot as usize).copied().flatten() } else { None };
        out.prims.push(MeshData { attrs, targets: vec![], indices: inv, mode: 4, material });
        out.src_vert.push(src);
    }
    out
}

/// Blender (Z-up) to glTF (Y-up) matrix conjugation `C @ m @ C^-1`, with C (x, y, z) -> (x, z, -y):
/// column 0 = C m e_x, column 1 = C m e_z, column 2 = -C m e_y, column 3 = C m e_w.
fn to_gltf_m4(m: &M4) -> M4 {
    let p = |v: [f32; 4]| -> [f32; 4] { [v[0], v[2], -v[1], v[3]] };
    let y = p(m[1]);
    [p(m[0]), p(m[2]), [-y[0], -y[1], -y[2], -y[3]], p(m[3])]
}

fn obj_quat(rot: V3) -> Q4 {
    eulo_to_quat(rot, 1)
}

/// The glTF material of a Blender material (Principled BSDF values of the FBX importer).
fn material_json(m: &BlMaterial, tex: &HashMap<usize, usize>) -> Value {
    let mut pbr = Map::new();
    pbr.insert("baseColorFactor".into(), json!([m.base_color[0], m.base_color[1], m.base_color[2], m.alpha]));
    pbr.insert("metallicFactor".into(), json!(m.metallic));
    pbr.insert("roughnessFactor".into(), json!(m.roughness));
    let mut o = Map::new();
    o.insert("name".into(), json!(m.name));
    for (slot, img) in &m.textures {
        let Some(&t) = tex.get(img) else { continue };
        match slot.as_str() {
            "base_color" => {
                pbr.insert("baseColorTexture".into(), json!({"index": t}));
            }
            "normalmap" => {
                o.insert("normalTexture".into(), json!({"index": t, "scale": m.normalmap_strength}));
            }
            "emission_color" => {
                o.insert("emissiveTexture".into(), json!({"index": t}));
            }
            _ => {}
        }
    }
    o.insert("pbrMetallicRoughness".into(), Value::Object(pbr));
    let e = m.emission_color;
    if e != [0.0; 3] {
        let s = m.emission_strength;
        o.insert("emissiveFactor".into(), json!([(e[0] * s).min(1.0), (e[1] * s).min(1.0), (e[2] * s).min(1.0)]));
    }
    if m.alpha < 1.0 {
        o.insert("alphaMode".into(), json!("BLEND"));
    }
    let texx: Vec<Value> = m.textures.iter().map(|(s, i)| json!([s, i])).collect();
    o.insert(
        "extras".into(),
        json!({"hcsmith_fbx_material": {"specular": m.specular, "emission_strength": m.emission_strength, "emission_color": m.emission_color, "normalmap_strength": m.normalmap_strength, "textures": texx}}),
    );
    Value::Object(o)
}

fn add_f32(scene: &mut Scene, comps: usize, v: &[f32], minmax: bool) -> usize {
    let mut a = Accessor::from_f32(FLOAT, comps, false, v);
    if minmax {
        let (mn, mx) = a.compute_min_max();
        a.min = Some(mn);
        a.max = Some(mx);
    }
    scene.add_accessor(a)
}

/// The rest of an armature: Blender bone order, NodeMap (offset of the hcsmith model) and the
/// armature-space rest matrix of each bone (by edit bone index).
struct ArmRest {
    /// Edit bone index of each bone in Blender order.
    order: Vec<usize>,
    /// NodeMap by edit bone index.
    maps: Vec<NodeMap>,
    /// arm_mat by edit bone index.
    arm_mat: Vec<M4>,
    /// Bone length by edit bone index.
    length: Vec<f32>,
}

fn arm_rest(bones: &[hcsmith_core::armature::bone::EditBone]) -> ArmRest {
    let mut edit = bones.to_vec();
    let rest = armature_from_edit(&mut edit);
    let n = bones.len();
    let mut out = ArmRest {
        order: Vec::new(),
        maps: vec![NodeMap { edit_t: [0.0; 3], edit_r: QT_IDENT, rot_before: QT_IDENT, rot_after: QT_IDENT, rotation_mode: 0 }; n],
        arm_mat: vec![M4_IDENT; n],
        length: vec![0.0; n],
    };
    for rb in &rest {
        let offs = match rb.parent {
            Some(p) => offset_matrix(&rb.bone_mat, rb.head, rest[p].length),
            None => rb.arm_mat,
        };
        let (et, er, _) = mat4_to_loc_quat_size(&offs);
        out.maps[rb.edit] = NodeMap { edit_t: et, edit_r: er, rot_before: QT_IDENT, rot_after: QT_IDENT, rotation_mode: 0 };
        out.arm_mat[rb.edit] = rb.arm_mat;
        out.length[rb.edit] = rb.length;
        out.order.push(rb.edit);
    }
    out
}

/// Build the glTF scene of an FBX import.
pub fn to_scene(imp: &Imported) -> R<(Scene, Vec<String>)> {
    let mut warnings = imp.warnings.clone();
    let mut scene = Scene::new();
    let real_fps = imp.fps as f64 / imp.fps_base as f64;
    // Images and materials.
    let mut tex_of_image: HashMap<usize, usize> = HashMap::new();
    for (ii, img) in imp.images.iter().enumerate() {
        match &img.data {
            Some(b) => {
                let t = scene.add_texture(&img.name, b.clone());
                if let Some(im) = scene.array_mut("images").last_mut() {
                    im["extras"] = json!({"hcsmith_fbx_path": img.filepath});
                }
                tex_of_image.insert(ii, t);
            }
            None => warnings.push(format!("image {:?} not found ({})", img.name, img.filepath)),
        }
    }
    for m in &imp.materials {
        scene.add_material(material_json(m, &tex_of_image));
    }
    // Armature rests.
    let rests: Vec<ArmRest> = imp.armatures.iter().map(|a| arm_rest(&a.bones)).collect();
    // Nodes: objects first (object order), then the joint nodes.
    let nobj = imp.objects.len();
    let mut nodes: Vec<Value> = Vec::new();
    let mut children: Vec<Vec<usize>> = Vec::new();
    // Joint node of (armature, edit bone).
    let mut joint_node: HashMap<(usize, usize), usize> = HashMap::new();
    for ob in &imp.objects {
        nodes.push(json!({"name": ob.name}));
        children.push(Vec::new());
    }
    for (oi, ob) in imp.objects.iter().enumerate() {
        let ObData::Armature(a) = ob.data else { continue };
        let arm = &imp.armatures[a];
        let r = &rests[a];
        for &e in &r.order {
            let eb = &arm.bones[e];
            let ni = nodes.len();
            let mut ex = json!({"head": eb.head, "tail": eb.tail, "roll": eb.roll, "use_connect": eb.use_connect, "use_deform": eb.use_deform, "rotation_mode": "QUATERNION", "length": r.length[e]});
            if let Some(c) = arm.custom.get(e) {
                if !c.is_empty() {
                    ex["custom"] = Value::Object(c.clone());
                }
            }
            let mut node = json!({"name": eb.name, "extras": {"hcsmith_bone": ex}});
            let pose = arm.pose.get(e).copied().unwrap_or_default();
            let (t, q, s) = r.maps[e].pose_to_node_trs(&pose);
            set_node_trs_blender(&mut node, t, q, s);
            nodes.push(node);
            children.push(Vec::new());
            joint_node.insert((a, e), ni);
            match eb.parent {
                Some(p) => {
                    let pn = joint_node[&(a, p)];
                    children[pn].push(ni);
                }
                None => children[oi].push(ni),
            }
        }
    }
    // Object local matrices (Blender space) and parents.
    let mut roots = Vec::new();
    let mut local_pre: Vec<M4> = vec![M4_IDENT; nobj];
    for (oi, ob) in imp.objects.iter().enumerate() {
        let mut pre = ob.matrix_parent_inverse;
        match (ob.parent, &ob.parent_bone) {
            (Some(p), Some(bname)) => {
                let ObData::Armature(a) = imp.objects[p].data else { return Err(format!("object {:?}: the bone parent is not an armature", ob.name)) };
                let e = imp.armatures[a].bones.iter().position(|b| &b.name == bname).ok_or_else(|| format!("object {:?}: no bone {bname:?}", ob.name))?;
                pre = mul(&translation([0.0, rests[a].length[e], 0.0]), &pre);
                children[joint_node[&(a, e)]].push(oi);
            }
            (Some(p), None) => children[p].push(oi),
            (None, _) => roots.push(oi),
        }
        local_pre[oi] = pre;
        let basis = ob.matrix_basis();
        let local = mul(&pre, &basis);
        let node = &mut nodes[oi];
        if pre == M4_IDENT {
            set_node_trs_blender(node, ob.loc, obj_quat(ob.rot), ob.scale);
        } else {
            let (l, q, s) = mat4_to_loc_quat_size(&local);
            set_node_trs_blender(node, l, q, s);
        }
        let mut ex = Map::new();
        if !ob.custom.is_empty() {
            ex.insert("custom".into(), Value::Object(ob.custom.clone()));
        }
        ex.insert("fbx_type".into(), json!(ob.fbx_type));
        if pre != M4_IDENT {
            ex.insert("matrix_parent_inverse".into(), json!(matrix4_to_array(&pre)));
        }
        // The armature modifier (by armature object name). The glTF skin keeps it only for a mesh with
        // vertex groups; Blender also exports the skin of a mesh with no groups (one cluster per bone).
        if let Some(ao) = ob.armature {
            ex.insert("armature_modifier".into(), json!(imp.objects[ao].name));
        }
        let mut extras = json!({"hcsmith_fbx_object": Value::Object(ex)});
        if let ObData::Armature(_) = ob.data {
            extras["hcsmith_armature"] = json!({"fps": imp.fps, "fps_base": imp.fps_base, "source": "fbx"});
        }
        node["extras"] = extras;
        if ob.hide_viewport {
            // KHR_node_visibility is not used; keep the flag in the extras.
            node["extras"]["hcsmith_fbx_object"]["hide_viewport"] = json!(true);
        }
    }
    for (i, c) in children.iter().enumerate() {
        if !c.is_empty() {
            nodes[i]["children"] = json!(c);
        }
    }
    *scene.array_mut("nodes") = nodes;
    scene.array_mut("scenes")[0]["nodes"] = json!(roots);

    // World matrices (Blender space) of the objects at import.
    let parents_of = |oi: usize| -> Option<usize> { imp.objects[oi].parent };
    let mut world: Vec<Option<M4>> = vec![None; nobj];
    fn world_of(oi: usize, imp: &Imported, rests: &[ArmRest], local_pre: &[M4], world: &mut Vec<Option<M4>>, parents_of: &dyn Fn(usize) -> Option<usize>) -> M4 {
        if let Some(w) = world[oi] {
            return w;
        }
        let ob = &imp.objects[oi];
        let local = mul(&local_pre[oi], &ob.matrix_basis());
        let w = match parents_of(oi) {
            None => local,
            Some(p) => {
                let pw = world_of(p, imp, rests, local_pre, world, parents_of);
                match &ob.parent_bone {
                    Some(bname) => {
                        let ObData::Armature(a) = imp.objects[p].data else { unreachable!() };
                        let e = imp.armatures[a].bones.iter().position(|b| &b.name == bname).unwrap();
                        // The posed bone matrix (armature space) at import.
                        let pm = posed_bone_matrix(&imp.armatures[a], &rests[a], e);
                        mul(&mul(&pw, &pm), &local)
                    }
                    None => mul(&pw, &local),
                }
            }
        };
        world[oi] = Some(w);
        w
    }

    // Meshes.
    let mut mesh_of: HashMap<usize, usize> = HashMap::new();
    for (oi, ob) in imp.objects.iter().enumerate() {
        let ObData::Mesh(mi) = ob.data else { continue };
        let m = &imp.meshes[mi];
        let p = to_prims(m);
        let mut prims = p.prims;
        // Morph targets.
        let keys = &m.shape_keys;
        for (k, prim) in prims.iter_mut().enumerate() {
            for key in keys {
                let mut d = Vec::with_capacity(p.src_vert[k].len() * 3);
                for &v in &p.src_vert[k] {
                    let a = m.positions[v as usize];
                    let b = key.co[v as usize];
                    let dl = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
                    d.extend([dl[0], dl[2], -dl[1]]);
                }
                prim.targets.push(vec![Attribute::new("POSITION", 3, d)]);
            }
        }
        // Skin.
        let skin = match ob.armature {
            Some(ao) if !m.vertex_groups.is_empty() => match imp.objects[ao].data {
                ObData::Armature(a) => Some((ao, a)),
                _ => None,
            },
            _ => None,
        };
        // Blender glTF exporter convention (`skins.py`, the skinned mesh as a child of its armature): a skinned
        // mesh node with no children gets its vertices, normals and morph targets in armature space
        // (`arm_world^-1 @ mesh_world`), the identity node transform, and inverse bind matrices relative to the
        // skeleton (`arm_mat^-1`). The Blender glTF importer (`pick_bind_pose`: the inverse bind matrices are
        // relative to the skeleton) and the glTF rule (a skinned mesh ignores its node transform) then give the
        // same world positions. The Blender object values stay in `hcsmith_fbx_object.skin_object` for the
        // export of the unchanged source mesh.
        let bake = match skin {
            Some((ao, _)) if scene.nodes()[oi].get("children").is_none() => {
                let aw = world_of(ao, imp, &rests, &local_pre, &mut world, &parents_of);
                let mw = world_of(oi, imp, &rests, &local_pre, &mut world, &parents_of);
                Some(mul(&inverted_safe(&aw), &mw))
            }
            _ => None,
        };
        if let Some(bm) = &bake {
            let g = to_gltf_m4(bm);
            let lin = |v: &[f32]| -> [f64; 3] {
                let mut o = [0f64; 3];
                for (r, x) in o.iter_mut().enumerate() {
                    *x = (0..3).map(|c| g[c][r] as f64 * v[c] as f64).sum::<f64>();
                }
                o
            };
            // Normal matrix: the inverse transpose of the 3x3 part.
            let a3 = [[g[0][0] as f64, g[1][0] as f64, g[2][0] as f64], [g[0][1] as f64, g[1][1] as f64, g[2][1] as f64], [g[0][2] as f64, g[1][2] as f64, g[2][2] as f64]];
            let det = a3[0][0] * (a3[1][1] * a3[2][2] - a3[1][2] * a3[2][1]) - a3[0][1] * (a3[1][0] * a3[2][2] - a3[1][2] * a3[2][0]) + a3[0][2] * (a3[1][0] * a3[2][1] - a3[1][1] * a3[2][0]);
            // cofactor matrix = det * inverse transpose
            let cof = [
                [a3[1][1] * a3[2][2] - a3[1][2] * a3[2][1], a3[1][2] * a3[2][0] - a3[1][0] * a3[2][2], a3[1][0] * a3[2][1] - a3[1][1] * a3[2][0]],
                [a3[0][2] * a3[2][1] - a3[0][1] * a3[2][2], a3[0][0] * a3[2][2] - a3[0][2] * a3[2][0], a3[0][1] * a3[2][0] - a3[0][0] * a3[2][1]],
                [a3[0][1] * a3[1][2] - a3[0][2] * a3[1][1], a3[0][2] * a3[1][0] - a3[0][0] * a3[1][2], a3[0][0] * a3[1][1] - a3[0][1] * a3[1][0]],
            ];
            let sgn = if det < 0.0 { -1.0 } else { 1.0 };
            for prim in prims.iter_mut() {
                for at in prim.attrs.iter_mut() {
                    match at.semantic.as_str() {
                        "POSITION" => {
                            for v in at.data.chunks_mut(3) {
                                let l = lin(v);
                                for r in 0..3 {
                                    v[r] = (l[r] + g[3][r] as f64) as f32;
                                }
                            }
                        }
                        "NORMAL" => {
                            for v in at.data.chunks_mut(3) {
                                let n: Vec<f64> = (0..3).map(|r| sgn * (0..3).map(|c| cof[r][c] * v[c] as f64).sum::<f64>()).collect();
                                let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
                                if len > 0.0 {
                                    for r in 0..3 {
                                        v[r] = (n[r] / len) as f32;
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                }
                for t in prim.targets.iter_mut() {
                    for at in t.iter_mut().filter(|a| a.semantic == "POSITION") {
                        for v in at.data.chunks_mut(3) {
                            let l = lin(v);
                            for r in 0..3 {
                                v[r] = l[r] as f32;
                            }
                        }
                    }
                }
            }
            let node = &mut scene.array_mut("nodes")[oi];
            set_node_trs_blender(node, [0.0; 3], QT_IDENT, [1.0; 3]);
            node["extras"]["hcsmith_fbx_object"]["skin_object"] = json!({"loc": ob.loc, "rot": ob.rot, "scale": ob.scale});
        }
        if let Some((_, a)) = skin {
            let arm = &imp.armatures[a];
            let r = &rests[a];
            // Joint index (position in the Blender bone order) of each vertex group.
            let gjoint: Vec<Option<usize>> = m.vertex_groups.iter().map(|g| r.order.iter().position(|&e| &arm.bones[e].name == g)).collect();
            for (g, j) in m.vertex_groups.iter().zip(&gjoint) {
                if j.is_none() {
                    warnings.push(format!("mesh {:?}: vertex group {g:?} has no bone; glTF keeps only bone groups", m.name));
                }
            }
            for (k, prim) in prims.iter_mut().enumerate() {
                let infl: Vec<Vec<(u32, f32)>> = p.src_vert[k]
                    .iter()
                    .map(|&v| m.dverts.get(v as usize).map(|dv| dv.iter().filter_map(|&(g, w)| gjoint.get(g as usize).copied().flatten().map(|j| (j as u32, w))).filter(|x| x.1 != 0.0).collect()).unwrap_or_default())
                    .collect();
                let nsets = infl.iter().map(|x| x.len().div_ceil(4)).max().unwrap_or(0).max(1);
                for s in 0..nsets {
                    let mut jd = Vec::with_capacity(infl.len() * 4);
                    let mut wd = Vec::with_capacity(infl.len() * 4);
                    for x in &infl {
                        for c in 0..4 {
                            match x.get(s * 4 + c) {
                                Some(&(j, w)) => {
                                    jd.push(j as f32);
                                    wd.push(w);
                                }
                                None => {
                                    jd.push(0.0);
                                    wd.push(0.0);
                                }
                            }
                        }
                    }
                    let mut ja = Attribute::new(&format!("JOINTS_{s}"), 4, jd);
                    ja.component_type = UNSIGNED_SHORT;
                    prim.attrs.push(ja);
                    prim.attrs.push(Attribute::new(&format!("WEIGHTS_{s}"), 4, wd));
                }
            }
        }
        // Add the mesh to the scene and link it to the object node.
        let tmp = scene.add_object(&m.name, &prims).map_err(|e| e.to_string())?;
        let gm = scene.nodes()[tmp]["mesh"].as_u64().unwrap() as usize;
        // add_object made a root node: remove it from the scene roots and the node list.
        scene.array_mut("scenes")[0]["nodes"].as_array_mut().unwrap().retain(|x| x.as_u64() != Some(tmp as u64));
        scene.array_mut("nodes").pop();
        scene.array_mut("nodes")[oi]["mesh"] = json!(gm);
        if !keys.is_empty() {
            let names: Vec<&str> = keys.iter().map(|k| k.name.as_str()).collect();
            scene.array_mut("meshes")[gm]["extras"] = json!({"targetNames": names});
            let w: Vec<f32> = keys.iter().map(|k| imp.shape_values[mi].iter().find(|x| x.0 == k.name).map(|x| x.1).unwrap_or(0.0)).collect();
            scene.array_mut("nodes")[oi]["weights"] = json!(w);
        }
        mesh_of.insert(oi, gm);
        let key = scene.mesh_key(gm);
        scene.import_cache.meshes.push((key, m.clone()));
        if let Some((ao, a)) = skin {
            let arm = &imp.armatures[a];
            let r = &rests[a];
            let aw = world_of(ao, imp, &rests, &local_pre, &mut world, &parents_of);
            let mw = world_of(oi, imp, &rests, &local_pre, &mut world, &parents_of);
            let awi = inverted_safe(&aw);
            let mut ibm = Vec::with_capacity(r.order.len() * 16);
            let mut joints = Vec::with_capacity(r.order.len());
            for &e in &r.order {
                let b = if bake.is_some() { inverted_safe(&r.arm_mat[e]) } else { chain(&[&inverted_safe(&r.arm_mat[e]), &awi, &mw]) };
                let g = to_gltf_m4(&b);
                for c in g.iter() {
                    ibm.extend(c.iter().copied());
                }
                joints.push(joint_node[&(a, e)]);
            }
            let ia = add_f32(&mut scene, 16, &ibm, false);
            let skins = scene.array_mut("skins");
            skins.push(json!({"name": arm.name, "joints": joints, "inverseBindMatrices": ia, "skeleton": ao}));
            let si = skins.len() - 1;
            scene.array_mut("nodes")[oi]["skin"] = json!(si);
        }
    }
    // Object values cache (an OBJ or FBX export reads them while the node TRS do not change).
    for (oi, ob) in imp.objects.iter().enumerate() {
        let baked = scene.nodes()[oi].get("extras").and_then(|e| e.get("hcsmith_fbx_object")).is_some_and(|e| e.get("skin_object").is_some());
        if local_pre[oi] == M4_IDENT && !baked {
            let k = scene.node_key(oi);
            scene.import_cache.objects.push((k, [ob.loc, ob.rot, ob.scale]));
        }
    }

    // Animations.
    for act in &imp.actions {
        let mut channels = Vec::new();
        let mut samplers = Vec::new();
        let mut input_of: HashMap<Vec<u32>, usize> = HashMap::new();
        let mut input = |scene: &mut Scene, frames: &[f32]| -> usize {
            let times: Vec<f32> = frames.iter().map(|&f| (f as f64 / real_fps) as f32).collect();
            let key: Vec<u32> = times.iter().map(|t| t.to_bits()).collect();
            *input_of.entry(key).or_insert_with(|| add_f32(scene, 1, &times, true))
        };
        for cc in &act.curves {
            if cc.frames.is_empty() {
                continue;
            }
            let Some(oi) = act.object else { continue };
            let (node, trs): (usize, Vec<(V3, Q4, V3)>) = match &cc.bone {
                Some(bname) => {
                    let ObData::Armature(a) = imp.objects[oi].data else { continue };
                    let Some(e) = imp.armatures[a].bones.iter().position(|b| &b.name == bname) else { continue };
                    let map = rests[a].maps[e];
                    let v = (0..cc.frames.len())
                        .map(|k| {
                            let r = cc.rot[k];
                            let p = hcsmith_core::armature::BonePose { location: cc.loc[k], rotation: ObRot::Quat(r), scale: cc.scale[k] };
                            map.pose_to_node_trs(&p)
                        })
                        .collect();
                    (joint_node[&(a, e)], v)
                }
                None => {
                    let pre = local_pre[oi];
                    let v = (0..cc.frames.len())
                        .map(|k| {
                            let e = [cc.rot[k][0], cc.rot[k][1], cc.rot[k][2]];
                            if pre == M4_IDENT {
                                (cc.loc[k], obj_quat(e), cc.scale[k])
                            } else {
                                let basis = object_to_mat4(cc.loc[k], ObRot::Euler(e, 1), cc.scale[k]);
                                mat4_to_loc_quat_size(&mul_m4(&pre, &basis))
                            }
                        })
                        .collect();
                    (oi, v)
                }
            };
            let inp = input(&mut scene, &cc.frames);
            let mut t = Vec::new();
            let mut r = Vec::new();
            let mut s = Vec::new();
            let mut prev: Option<[f32; 4]> = None;
            for (l, q, sc) in &trs {
                t.extend([l[0], l[2], -l[1]]);
                let mut g = [q[1], q[3], -q[2], q[0]];
                if let Some(p) = prev {
                    if p[0] * g[0] + p[1] * g[1] + p[2] * g[2] + p[3] * g[3] < 0.0 {
                        g = [-g[0], -g[1], -g[2], -g[3]];
                    }
                }
                prev = Some(g);
                r.extend(g);
                s.extend([sc[0], sc[2], sc[1]]);
            }
            for (path, comps, vals) in [("translation", 3, t), ("rotation", 4, r), ("scale", 3, s)] {
                let out = add_f32(&mut scene, comps, &vals, false);
                samplers.push(json!({"input": inp, "output": out, "interpolation": "LINEAR"}));
                channels.push(json!({"sampler": samplers.len() - 1, "target": {"node": node, "path": path}}));
            }
        }
        // Shape key curves: one weights channel for each mesh object.
        let mut by_mesh: Vec<(usize, Vec<&crate::import::ShapeCurve>)> = Vec::new();
        for sc in &act.shape_curves {
            match by_mesh.iter_mut().find(|x| x.0 == sc.mesh) {
                Some(x) => x.1.push(sc),
                None => by_mesh.push((sc.mesh, vec![sc])),
            }
        }
        for (mi, curves) in by_mesh {
            let keys = &imp.meshes[mi].shape_keys;
            let mut frames: Vec<f32> = curves.iter().flat_map(|c| c.frames.iter().copied()).collect();
            frames.sort_by(|a, b| a.partial_cmp(b).unwrap());
            frames.dedup();
            let cur: Vec<f32> = keys.iter().map(|k| imp.shape_values[mi].iter().find(|x| x.0 == k.name).map(|x| x.1).unwrap_or(0.0)).collect();
            let mut vals = Vec::with_capacity(frames.len() * keys.len());
            for &f in &frames {
                for (ki, k) in keys.iter().enumerate() {
                    let v = match curves.iter().find(|c| c.key == k.name) {
                        Some(c) => sample_linear(&c.frames, &c.values, f),
                        None => cur[ki],
                    };
                    vals.push(v);
                }
            }
            for (oi, ob) in imp.objects.iter().enumerate() {
                if ob.data != ObData::Mesh(mi) {
                    continue;
                }
                let inp = input(&mut scene, &frames);
                let out = add_f32(&mut scene, 1, &vals, false);
                samplers.push(json!({"input": inp, "output": out, "interpolation": "LINEAR"}));
                channels.push(json!({"sampler": samplers.len() - 1, "target": {"node": oi, "path": "weights"}}));
            }
        }
        if !channels.is_empty() {
            scene.array_mut("animations").push(json!({"name": act.name, "channels": channels, "samplers": samplers, "extras": {"hcsmith_action": {"fps": imp.fps, "fps_base": imp.fps_base}}}));
        }
    }
    let _ = &mesh_of;
    Ok((scene, warnings))
}

/// Linear F-curve value at frame `f` (constant before the first and after the last key).
fn sample_linear(frames: &[f32], values: &[f32], f: f32) -> f32 {
    if frames.is_empty() {
        return 0.0;
    }
    if f <= frames[0] {
        return values[0];
    }
    if f >= frames[frames.len() - 1] {
        return values[values.len() - 1];
    }
    let j = frames.partition_point(|&x| x <= f);
    let (f0, f1, v0, v1) = (frames[j - 1], frames[j], values[j - 1], values[j]);
    v0 + (v1 - v0) * ((f - f0) / (f1 - f0))
}

/// The pose matrix (armature space) of a bone after the import (`pose_mat`).
fn posed_bone_matrix(arm: &crate::import::BlArmature, r: &ArmRest, e: usize) -> M4 {
    let mut chain_e = vec![e];
    let mut c = e;
    while let Some(p) = arm.bones[c].parent {
        chain_e.push(p);
        c = p;
    }
    let mut m = M4_IDENT;
    for &b in chain_e.iter().rev() {
        let pose = arm.pose.get(b).copied().unwrap_or_default();
        let (t, q, s) = r.maps[b].pose_to_final_trs(&pose);
        m = mul_m4(&m, &loc_quat_size_to_mat4(t, q, s));
    }
    m
}
