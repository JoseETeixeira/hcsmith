//! `inspect`: quality report. Counts use a welded copy in world space (Z-up metres), with the same
//! rules as the benchmark script `analyze_glb.py` (Blender bmesh): weld 1e-5 m,
//! collapsed and duplicate faces removed, degenerate = area < 1e-10 m^2, NM>2 = edges with more than
//! two faces (boundary not included), shells = face groups joined by welded vertices (not only
//! edges), self-intersection = intersecting triangle pairs that share no welded vertex, tested with
//! the port of Blender `isect_tri_tri_v3_ex` (f32, strict overlap, coplanar pairs give no hit) on the pairs
//! whose f32 boxes, larger by FLT_EPSILON, touch (Blender `BVHTree.overlap` box rule).
//! Parity on the Tripo scan (bench P1 input): shells 50 = analyze_glb.py 50 (the 62 in the
//! bench table came from another tool, forma); self-intersections 7132 = 7132.

use crate::bvh::{Bvh, tri_tri_intersect};
use crate::scene::{Scene, axes};
use crate::topo::{boundary_loops, edge_map, shells, weld_map};
use crate::Result;
use glam::DVec3;
use serde_json::{Value, json};
use std::collections::HashSet;

pub const DEFAULT_WELD_M: f64 = 1e-5;

#[derive(Clone, Debug, Default, serde::Serialize)]
pub struct MeshStats {
    pub tris: usize,
    pub verts: usize,
    pub verts_welded: usize,
    pub boundary_edges: usize,
    pub boundary_loops: usize,
    pub nonmanifold_edges_gt2: usize,
    pub degenerate_faces: usize,
    pub collapsed_faces: usize,
    pub duplicate_faces: usize,
    pub inconsistent_winding_edges: usize,
    pub shells: usize,
    /// Total genus (number of through holes) of a watertight mesh: shells - (V - E + F) / 2. None when not watertight.
    pub genus: Option<i64>,
    pub self_intersect_pairs: Option<usize>,
    pub signed_volume_m3: f64,
    pub surface_area_m2: f64,
    pub watertight: bool,
    pub bbox_min: [f64; 3],
    pub bbox_max: [f64; 3],
    pub size: [f64; 3],
}

/// Stats for a triangle soup in world Z-up metres.
pub fn analyze_tris(pos: &[DVec3], tris: &[[u32; 3]], weld: f64, self_intersections: bool) -> MeshStats {
    let mut s = MeshStats { tris: tris.len(), verts: pos.len(), ..Default::default() };
    let (map, nw) = weld_map(pos, weld);
    let mut rep = vec![DVec3::ZERO; nw];
    let mut seen = vec![false; nw];
    for (i, &m) in map.iter().enumerate() {
        if !seen[m as usize] {
            rep[m as usize] = pos[i];
            seen[m as usize] = true;
        }
    }
    let mut faces: Vec<[u32; 3]> = Vec::with_capacity(tris.len());
    let mut fset: HashSet<[u32; 3]> = HashSet::with_capacity(tris.len());
    for t in tris {
        let w = [map[t[0] as usize], map[t[1] as usize], map[t[2] as usize]];
        if w[0] == w[1] || w[1] == w[2] || w[0] == w[2] {
            s.collapsed_faces += 1;
            continue;
        }
        let mut k = w;
        k.sort_unstable();
        if !fset.insert(k) {
            s.duplicate_faces += 1;
            continue;
        }
        faces.push(w);
    }
    let mut used = vec![false; nw];
    for f in &faces {
        for &v in f {
            used[v as usize] = true;
        }
    }
    s.verts_welded = used.iter().filter(|&&u| u).count();
    let em = edge_map(&faces);
    for ef in em.values() {
        match ef.faces.len() {
            1 => s.boundary_edges += 1,
            2 => {
                if ef.faces[0].1 == ef.faces[1].1 {
                    s.inconsistent_winding_edges += 1;
                }
            }
            0 => {}
            _ => s.nonmanifold_edges_gt2 += 1,
        }
    }
    s.boundary_loops = if s.boundary_edges > 0 { boundary_loops(&faces).len() } else { 0 };
    let mut vol = 0.0;
    let mut area = 0.0;
    for f in &faces {
        let (a, b, c) = (rep[f[0] as usize], rep[f[1] as usize], rep[f[2] as usize]);
        let ar = 0.5 * (b - a).cross(c - a).length();
        area += ar;
        if ar < 1e-10 {
            s.degenerate_faces += 1;
        }
        vol += a.dot(b.cross(c)) / 6.0;
    }
    s.signed_volume_m3 = vol;
    s.surface_area_m2 = area;
    s.shells = shells(&faces, nw).1;
    s.watertight = s.boundary_edges == 0 && s.nonmanifold_edges_gt2 == 0 && !faces.is_empty();
    if s.watertight {
        let chi = s.verts_welded as i64 - em.len() as i64 + faces.len() as i64;
        s.genus = Some(s.shells as i64 - chi / 2);
    }
    let mut lo = DVec3::splat(f64::INFINITY);
    let mut hi = DVec3::splat(f64::NEG_INFINITY);
    for (i, u) in used.iter().enumerate() {
        if *u {
            lo = lo.min(rep[i]);
            hi = hi.max(rep[i]);
        }
    }
    if faces.is_empty() {
        lo = DVec3::ZERO;
        hi = DVec3::ZERO;
    }
    s.bbox_min = lo.to_array();
    s.bbox_max = hi.to_array();
    s.size = (hi - lo).to_array();
    if self_intersections {
        let tl: Vec<[DVec3; 3]> = faces.iter().map(|f| [rep[f[0] as usize], rep[f[1] as usize], rep[f[2] as usize]]).collect();
        let bvh = Bvh::new(tl);
        let mut pairs = 0usize;
        bvh.self_overlap_pairs(|i, j| {
            let (a, b) = (faces[i], faces[j]);
            if a.iter().any(|v| b.contains(v)) {
                return;
            }
            if tri_tri_intersect(&bvh.tris[i], &bvh.tris[j]) {
                pairs += 1;
            }
        });
        s.self_intersect_pairs = Some(pairs);
    }
    s
}

/// World-space Z-up triangle soup of one object (all triangle primitives joined).
pub fn object_world_tris(scene: &Scene, node: usize) -> Result<(Vec<DVec3>, Vec<[u32; 3]>)> {
    object_world_tris_at(scene, node, scene.world_matrices()[node])
}

/// `object_world_tris` with the world matrix of the node (glTF space) given. A loop over many objects
/// reads `Scene::world_matrices` once and calls this; `object_world_tris` reads all world matrices for
/// each call.
pub fn object_world_tris_at(scene: &Scene, node: usize, world: glam::DMat4) -> Result<(Vec<DVec3>, Vec<[u32; 3]>)> {
    let mut pos = Vec::new();
    let mut tris = Vec::new();
    if let Some(m) = scene.node_mesh(node) {
        for p in 0..scene.prim_count(m) {
            let md = scene.read_prim(m, p)?;
            if md.mode != 4 {
                continue;
            }
            let base = pos.len() as u32;
            for i in 0..md.vertex_count() {
                let w = world.transform_point3(md.pos(i).as_dvec3());
                pos.push(axes::gltf_to_zup(w));
            }
            for t in md.indices.chunks_exact(3) {
                tris.push([t[0] + base, t[1] + base, t[2] + base]);
            }
        }
    }
    Ok((pos, tris))
}

#[derive(Clone, Debug)]
pub struct InspectOptions {
    pub weld_m: f64,
    pub self_intersections: bool,
    pub objects: String,
}

impl Default for InspectOptions {
    fn default() -> Self {
        InspectOptions { weld_m: DEFAULT_WELD_M, self_intersections: true, objects: "*".into() }
    }
}

/// Image size from the header (width, height), when the format is known.
pub fn image_size(bytes: &[u8]) -> Option<(u32, u32)> {
    image::ImageReader::new(std::io::Cursor::new(bytes)).with_guessed_format().ok()?.into_dimensions().ok()
}

/// Full JSON report of a scene.
pub fn inspect(scene: &Scene, opt: &InspectOptions) -> Result<Value> {
    let mut objs = Vec::new();
    let mut lo = DVec3::splat(f64::INFINITY);
    let mut hi = DVec3::splat(f64::NEG_INFINITY);
    let mut tot = MeshStats::default();
    let mut all_wt = true;
    let mut self_total = 0usize;
    let mut attrs_all: Vec<String> = Vec::new();
    let nodes = if scene.instances().is_empty() { vec![] } else { scene.select_objects(&opt.objects)? };
    for node in nodes {
        let (pos, tris) = object_world_tris(scene, node)?;
        let st = analyze_tris(&pos, &tris, opt.weld_m, opt.self_intersections);
        let m = scene.node_mesh(node).unwrap();
        let mut prims = Vec::new();
        for p in 0..scene.prim_count(m) {
            let md = scene.read_prim(m, p)?;
            let mut attrs: Vec<String> = md.attrs.iter().map(|a| a.semantic.clone()).collect();
            attrs.sort();
            for a in &attrs {
                if !attrs_all.contains(a) {
                    attrs_all.push(a.clone());
                }
            }
            prims.push(json!({
                "mode": md.mode,
                "verts": md.vertex_count(),
                "tris": md.tri_count(),
                "attributes": attrs,
                "uv_sets": md.uv_sets(),
                "material": md.material.map(|i| scene.material_name(i)),
                "morph_targets": md.targets.len(),
                "skinned": md.is_skinned(),
            }));
        }
        if !tris.is_empty() {
            lo = lo.min(DVec3::from_array(st.bbox_min));
            hi = hi.max(DVec3::from_array(st.bbox_max));
        }
        tot.tris += st.tris;
        tot.verts += st.verts;
        tot.boundary_edges += st.boundary_edges;
        tot.nonmanifold_edges_gt2 += st.nonmanifold_edges_gt2;
        tot.degenerate_faces += st.degenerate_faces;
        tot.inconsistent_winding_edges += st.inconsistent_winding_edges;
        tot.shells += st.shells;
        self_total += st.self_intersect_pairs.unwrap_or(0);
        all_wt &= st.watertight;
        let mut o = serde_json::to_value(&st).unwrap();
        round_json(&mut o);
        o["name"] = json!(scene.node_name(node));
        o["skin"] = json!(scene.node_skin(node));
        o["primitives"] = Value::Array(prims);
        objs.push(o);
    }
    attrs_all.sort();
    let images: Vec<Value> = scene
        .data
        .images
        .iter()
        .enumerate()
        .map(|(i, im)| {
            let sz = image_size(&im.bytes);
            json!({
                "name": scene.image_json().get(i).and_then(|j| j.get("name")).cloned().unwrap_or(Value::Null),
                "mime": im.mime, "bytes": im.bytes.len(),
                "width": sz.map(|s| s.0), "height": sz.map(|s| s.1)
            })
        })
        .collect();
    let materials: Vec<Value> = scene
        .materials()
        .iter()
        .enumerate()
        .map(|(i, m)| {
            let pbr = m.get("pbrMetallicRoughness");
            let mut slots = Vec::new();
            for s in ["baseColorTexture", "metallicRoughnessTexture", "normalTexture", "occlusionTexture", "emissiveTexture"] {
                if let Some((img, uv)) = scene.material_image(i, s) {
                    slots.push(json!({"slot": s, "image": img, "uv_set": uv}));
                }
            }
            json!({
                "name": scene.material_name(i),
                "base_color": pbr.and_then(|p| p.get("baseColorFactor")).cloned().unwrap_or(json!([1,1,1,1])),
                "metallic": pbr.and_then(|p| p.get("metallicFactor")).cloned().unwrap_or(json!(1.0)),
                "roughness": pbr.and_then(|p| p.get("roughnessFactor")).cloned().unwrap_or(json!(1.0)),
                "double_sided": m.get("doubleSided").cloned().unwrap_or(json!(false)),
                "textures": slots,
            })
        })
        .collect();
    let skins: Vec<Value> = (0..scene.skins().len())
        .map(|i| {
            let s = &scene.skins()[i];
            json!({
                "name": s.get("name").cloned().unwrap_or(Value::Null),
                "joints": s.get("joints").and_then(|v| v.as_array()).map(|a| a.len()).unwrap_or(0),
                "inverse_bind_matrices": s.get("inverseBindMatrices").is_some(),
            })
        })
        .collect();
    let anims: Vec<Value> = scene
        .animations()
        .iter()
        .map(|a| {
            let mut dur = 0.0f64;
            for s in a.get("samplers").and_then(|v| v.as_array()).into_iter().flatten() {
                if let Some(acc) = s.get("input").and_then(|v| v.as_u64()).and_then(|i| scene.data.accessors.get(i as usize)) {
                    if let Some(m) = acc.to_f32().iter().cloned().fold(None, |m: Option<f32>, x| Some(m.map_or(x, |m| m.max(x)))) {
                        dur = dur.max(m as f64);
                    }
                }
            }
            json!({
                "name": a.get("name").cloned().unwrap_or(Value::Null),
                "channels": a.get("channels").and_then(|v| v.as_array()).map(|v| v.len()).unwrap_or(0),
                "duration_s": (dur * 1e4).round() / 1e4,
            })
        })
        .collect();
    if !lo.x.is_finite() {
        lo = DVec3::ZERO;
        hi = DVec3::ZERO;
    }
    let mut r = json!({
        "units": "metres, Z-up (glTF is converted: Z-up (x,y,z) = glTF (x,-z,y))",
        "weld_m": opt.weld_m,
        "objects_count": objs.len(),
        "tris_total": tot.tris,
        "verts_total": tot.verts,
        "all_watertight": all_wt && !objs.is_empty(),
        "boundary_edges_total": tot.boundary_edges,
        "nonmanifold_edges_gt2_total": tot.nonmanifold_edges_gt2,
        "degenerate_faces_total": tot.degenerate_faces,
        "inconsistent_winding_total": tot.inconsistent_winding_edges,
        "shells_total": tot.shells,
        "self_intersect_pairs_total": if opt.self_intersections { json!(self_total) } else { Value::Null },
        "bbox_min": lo.to_array(),
        "bbox_max": hi.to_array(),
        "size": (hi - lo).to_array(),
        "attributes": attrs_all,
        "nodes": scene.nodes().len(),
        "materials": materials,
        "images": images,
        "skins": skins,
        "animations": anims,
        "objects": objs,
    });
    round_json(&mut r);
    Ok(r)
}

/// Round floats in a JSON value to 6 significant decimals (compact output).
pub fn round_json(v: &mut Value) {
    match v {
        Value::Number(n) => {
            if n.is_f64() {
                let f = n.as_f64().unwrap();
                let r = if f.abs() >= 1e-4 { (f * 1e6).round() / 1e6 } else { f };
                *v = json!(r);
            }
        }
        Value::Array(a) => a.iter_mut().for_each(round_json),
        Value::Object(o) => o.values_mut().for_each(round_json),
        _ => {}
    }
}
