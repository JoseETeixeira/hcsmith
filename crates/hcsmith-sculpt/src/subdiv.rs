//! Subdivision like the Blender Subdivision Surface modifier with `use_limit_surface = False` (recursive uniform
//! refinement, blenkernel/intern/subdiv_modifier.cc:33) and OpenSubdiv Catmark rules (triangles: TRI_SUB_CATMARK).
//! - face point: centroid of the face corners.
//! - edge point: smooth edge (2 faces) = (v0 + v1 + f0 + f1) / 4; boundary or non-manifold edge = midpoint.
//! - vertex point by the count of sharp edges (boundary or non-manifold): 0 or 1 (dart) = smooth
//!   ((n - 2) / n) v + (1 / n^2) (sum of neighbours) + (1 / n^2) (sum of face points); 2 = crease (3 v + (e0 + e1) / 2) / 4;
//!   more = corner (no move). `boundary_smooth = "all"` (OpenSubdiv VTX_BOUNDARY_EDGE_ONLY) treats a boundary corner
//!   (2 edges) as a crease; `"keep_corners"` (EDGE_AND_CORNER) keeps it.
//! - simple: edge point = midpoint, face point = centroid, vertices do not move.
//! Vertex colours, the sculpt mask and UVs are interpolated linearly (Blender uv_smooth = "NONE").

use crate::mesh::{MASK_ATTR, calc_vert_normals};
use glam::{DVec2, DVec3, Vec3};
use hcsmith_core::ops::{Args, Ctx, OpSpec, PType, Registry, choice, opt, req};
use hcsmith_core::scene::axes;
use hcsmith_core::{Attribute, Error, MeshData, Result};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

pub const MAX_FACES: usize = 4_000_000;

/// A polygon mesh with per-vertex data and per-corner UVs.
#[derive(Clone, Debug, Default)]
pub struct PolyMesh {
    pub pos: Vec<DVec3>,
    /// per vertex: colour (4) and mask (1), interpolated linearly
    pub vdata: Vec<[f64; 5]>,
    pub faces: Vec<Vec<u32>>,
    /// per face corner (same shape as `faces`), empty if the mesh has no UVs
    pub uvs: Vec<Vec<DVec2>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Boundary {
    /// OpenSubdiv VTX_BOUNDARY_EDGE_ONLY (Blender boundary_smooth = ALL)
    All,
    /// VTX_BOUNDARY_EDGE_AND_CORNER (Blender boundary_smooth = PRESERVE_CORNERS)
    KeepCorners,
}

/// One level of Catmull-Clark (or simple) refinement. New vertex order: old vertices, edge points, face points.
pub fn refine(m: &PolyMesh, simple: bool, boundary: Boundary) -> PolyMesh {
    let nv = m.pos.len();
    let mut edge_id: HashMap<(u32, u32), u32> = HashMap::with_capacity(m.faces.iter().map(|f| f.len()).sum());
    let mut edges: Vec<(u32, u32)> = Vec::new();
    let mut edge_faces: Vec<Vec<u32>> = Vec::new();
    let mut face_edges: Vec<Vec<u32>> = Vec::with_capacity(m.faces.len());
    for (fi, f) in m.faces.iter().enumerate() {
        let mut fe = Vec::with_capacity(f.len());
        for i in 0..f.len() {
            let (a, b) = (f[i], f[(i + 1) % f.len()]);
            let key = (a.min(b), a.max(b));
            let id = *edge_id.entry(key).or_insert_with(|| {
                edges.push(key);
                edge_faces.push(Vec::new());
                (edges.len() - 1) as u32
            });
            edge_faces[id as usize].push(fi as u32);
            fe.push(id);
        }
        face_edges.push(fe);
    }
    let ne = edges.len();
    let nf = m.faces.len();
    let cen = |f: &Vec<u32>| f.iter().map(|&v| m.pos[v as usize]).sum::<DVec3>() / f.len() as f64;
    let face_pts: Vec<DVec3> = m.faces.iter().map(cen).collect();
    // OpenSubdiv Vtr: an edge is non-manifold (and infinitely sharp) if it does not have exactly 2 faces, or if
    // both faces use it in the same direction (inconsistent winding).
    let dir_of = |fi: u32, e: usize| -> bool {
        let f = &m.faces[fi as usize];
        let i = face_edges[fi as usize].iter().position(|&x| x as usize == e).unwrap();
        f[i] < f[(i + 1) % f.len()]
    };
    let nonman_e: Vec<bool> = (0..ne)
        .map(|e| edge_faces[e].len() > 2 || (edge_faces[e].len() == 2 && dir_of(edge_faces[e][0], e) == dir_of(edge_faces[e][1], e)))
        .collect();
    let sharp: Vec<bool> = (0..ne).map(|e| edge_faces[e].len() != 2 || nonman_e[e]).collect();
    let edge_pts: Vec<DVec3> = (0..ne)
        .map(|e| {
            let (a, b) = edges[e];
            let mid = (m.pos[a as usize] + m.pos[b as usize]) * 0.5;
            if simple || sharp[e] {
                mid
            } else {
                (m.pos[a as usize] + m.pos[b as usize] + face_pts[edge_faces[e][0] as usize] + face_pts[edge_faces[e][1] as usize]) * 0.25
            }
        })
        .collect();
    // vertex points
    let mut v_edges: Vec<Vec<u32>> = vec![Vec::new(); nv];
    for (e, &(a, b)) in edges.iter().enumerate() {
        v_edges[a as usize].push(e as u32);
        v_edges[b as usize].push(e as u32);
    }
    let mut v_faces: Vec<Vec<u32>> = vec![Vec::new(); nv];
    for (fi, f) in m.faces.iter().enumerate() {
        for &v in f {
            v_faces[v as usize].push(fi as u32);
        }
    }
    let mut pos = Vec::with_capacity(nv + ne + nf);
    for v in 0..nv {
        let p = m.pos[v];
        if simple || v_edges[v].is_empty() {
            pos.push(p);
            continue;
        }
        let other = |e: u32| {
            let (a, b) = edges[e as usize];
            if a as usize == v { b } else { a }
        };
        let sharp_e: Vec<u32> = v_edges[v].iter().copied().filter(|&e| sharp[e as usize]).collect();
        let corner_kept = boundary == Boundary::KeepCorners && v_faces[v].len() == 1 && v_edges[v].len() == 2;
        // non-manifold vertex: a non-manifold edge, or the faces do not form one fan (joined through manifold
        // edges) (OpenSubdiv Vtr Level::orientIncidentComponents).
        let nonman_v = v_edges[v].iter().any(|&e| nonman_e[e as usize]) || {
            let fs = &v_faces[v];
            let mut comp: Vec<usize> = (0..fs.len()).collect();
            fn root(c: &mut [usize], mut i: usize) -> usize {
                while c[i] != i {
                    i = c[i];
                }
                i
            }
            for &e in &v_edges[v] {
                let ef = &edge_faces[e as usize];
                if ef.len() == 2 {
                    let (a, b) = (fs.iter().position(|&f| f == ef[0]).unwrap(), fs.iter().position(|&f| f == ef[1]).unwrap());
                    let (ra, rb) = (root(&mut comp, a), root(&mut comp, b));
                    comp[ra] = rb;
                }
            }
            (0..fs.len()).filter(|&i| root(&mut comp, i) == i).count() > 1
        };
        // OpenSubdiv TopologyRefinerFactoryBase::prepareComponentTagsAndSharpness: a non-manifold vertex is sharp
        // (corner) unless it is an interior non-manifold crease.
        let n_sharp = if nonman_v {
            let nm_count = v_edges[v].iter().filter(|&&e| nonman_e[e as usize]).count();
            let b_count = v_edges[v].iter().filter(|&&e| edge_faces[e as usize].len() < 2).count();
            let crease = nm_count == 2
                && b_count == 0
                && v_faces[v].len() > v_edges[v].len()
                && test_nonmanifold_crease(v as u32, &m.faces, &face_edges, &edge_faces, &nonman_e, &v_edges[v], v_faces[v].len());
            if crease { sharp_e.len() } else { usize::MAX }
        } else {
            sharp_e.len()
        };
        let np = match n_sharp {
            0 | 1 => {
                let n = v_edges[v].len() as f64;
                let se: DVec3 = v_edges[v].iter().map(|&e| m.pos[other(e) as usize]).sum();
                let sf: DVec3 = v_faces[v].iter().map(|&f| face_pts[f as usize]).sum();
                // OpenSubdiv uses the face count for the face term; for a manifold interior vertex it equals n
                p * ((n - 2.0) / n) + se / (n * n) + sf / (n * n)
            }
            2 if !corner_kept => (p * 6.0 + m.pos[other(sharp_e[0]) as usize] + m.pos[other(sharp_e[1]) as usize]) / 8.0,
            _ => p,
        };
        pos.push(np);
    }
    pos.extend_from_slice(&edge_pts);
    pos.extend_from_slice(&face_pts);
    // linear vertex data
    let mut vdata = Vec::with_capacity(nv + ne + nf);
    if !m.vdata.is_empty() {
        vdata.extend_from_slice(&m.vdata);
        for &(a, b) in &edges {
            vdata.push(std::array::from_fn(|i| (m.vdata[a as usize][i] + m.vdata[b as usize][i]) * 0.5));
        }
        for f in &m.faces {
            vdata.push(std::array::from_fn(|i| f.iter().map(|&v| m.vdata[v as usize][i]).sum::<f64>() / f.len() as f64));
        }
    }
    // faces: one quad per corner (corner vertex, next edge point, face point, previous edge point)
    let mut faces = Vec::with_capacity(m.faces.iter().map(|f| f.len()).sum());
    let mut uvs = Vec::new();
    let has_uv = !m.uvs.is_empty();
    for (fi, f) in m.faces.iter().enumerate() {
        let k = f.len();
        let fp = (nv + ne + fi) as u32;
        let fuv = if has_uv { m.uvs[fi].iter().sum::<DVec2>() / k as f64 } else { DVec2::ZERO };
        for i in 0..k {
            let e_next = nv as u32 + face_edges[fi][i];
            let e_prev = nv as u32 + face_edges[fi][(i + k - 1) % k];
            faces.push(vec![f[i], e_next, fp, e_prev]);
            if has_uv {
                let u = &m.uvs[fi];
                uvs.push(vec![u[i], (u[i] + u[(i + 1) % k]) * 0.5, fuv, (u[i] + u[(i + k - 1) % k]) * 0.5]);
            }
        }
    }
    PolyMesh { pos, vdata, faces, uvs }
}

/// OpenSubdiv Vtr Level::testVertexNonManifoldCrease (vtr/level.cpp): the two non-manifold edges have the same
/// face count, all other edges have 2 faces, and the manifold fans that start at one non-manifold edge end at
/// the other one and together cover all faces of the vertex.
fn test_nonmanifold_crease(
    v: u32,
    faces: &[Vec<u32>],
    face_edges: &[Vec<u32>],
    edge_faces: &[Vec<u32>],
    nonman_e: &[bool],
    v_edges: &[u32],
    n_faces: usize,
) -> bool {
    let mut nm = [u32::MAX; 2];
    for &e in v_edges {
        if nonman_e[e as usize] {
            if nm[1] != u32::MAX {
                return false;
            }
            nm[(nm[0] != u32::MAX) as usize] = e;
        } else if edge_faces[e as usize].len() != 2 {
            return false;
        }
    }
    if nm[1] == u32::MAX || edge_faces[nm[0] as usize].len() != edge_faces[nm[1] as usize].len() {
        return false;
    }
    let mut traversed = 0usize;
    for i in 0..2 {
        let (e_start, e_end) = (nm[i], nm[1 - i]);
        for &f_start in &edge_faces[e_start as usize] {
            let fe = &face_edges[f_start as usize];
            let li = fe.iter().position(|&x| x == e_start).unwrap();
            if faces[f_start as usize][li] != v {
                continue;
            }
            let (mut e_next, mut f_next) = (e_start, f_start);
            while e_next != e_end {
                if e_next != e_start {
                    let pair = &edge_faces[e_next as usize];
                    f_next = if pair[0] == f_next { pair[1] } else { pair[0] };
                }
                traversed += 1;
                let fe = &face_edges[f_next as usize];
                let i_next = fe.iter().position(|&x| x == e_next).unwrap();
                e_next = fe[if i_next > 0 { i_next - 1 } else { fe.len() - 1 }];
                if e_next == e_start {
                    return false;
                }
            }
        }
    }
    traversed == n_faces
}

fn subdivide_op(ctx: &mut Ctx, a: &Args) -> Result<Value> {
    let t0 = Instant::now();
    let name = a.str("object");
    let nodes = ctx.scene.select_objects(&name)?;
    if nodes.is_empty() {
        return Err(Error::msg(format!("subdivide: '{name}' selects no object. Objects: {}", ctx.scene.object_names().join(", "))));
    }
    let levels = a.num("levels") as i64;
    if !(1..=4).contains(&levels) {
        return Err(Error::msg("subdivide: levels must be 1 to 4 (each level makes 4 times more faces)"));
    }
    let simple = a.str("type") == "simple";
    let boundary = if a.str("boundary_smooth") == "keep_corners" { Boundary::KeepCorners } else { Boundary::All };
    let mut out = Vec::new();
    for node in nodes {
        let Some(mesh) = ctx.scene.node_mesh(node) else { continue };
        let prims = ctx.scene.read_mesh(mesh)?;
        if prims.iter().any(|p| p.is_skinned()) {
            return Err(Error::msg("subdivide: the object is skinned. Subdivide drops skin weights: subdivide a copy without the skin, then transfer the weights"));
        }
        let tris_in: usize = prims.iter().filter(|p| p.mode == 4).map(|p| p.tri_count()).sum();
        let est = tris_in * 3 * 4usize.pow(levels as u32 - 1);
        if est > MAX_FACES {
            return Err(Error::msg(format!(
                "subdivide: {tris_in} triangles at levels {levels} make about {est} quads (limit {MAX_FACES}). Use fewer levels or decimate first"
            )));
        }
        // weld by exact position (glTF splits vertices at UV seams and hard edges)
        let mut all = Vec::new();
        let mut vd = Vec::new();
        let mut corner_uv: Vec<DVec2> = Vec::new();
        let mut soup = Vec::new();
        let has_uv = prims.iter().filter(|p| p.mode == 4).all(|p| p.has("TEXCOORD_0"));
        let has_color = prims.iter().any(|p| p.has("COLOR_0"));
        let has_mask = prims.iter().any(|p| p.has(MASK_ATTR));
        for md in prims.iter().filter(|p| p.mode == 4) {
            let base = all.len() as u32;
            for i in 0..md.vertex_count() {
                let p = md.pos(i);
                all.push(axes::gltf_to_zup(DVec3::new(p.x as f64, p.y as f64, p.z as f64)));
                let c = md.attr("COLOR_0").map(|c| {
                    let r = c.row(i);
                    [r[0] as f64, r[1] as f64, r[2] as f64, if r.len() > 3 { r[3] as f64 } else { 1.0 }]
                });
                let c = c.unwrap_or([1.0; 4]);
                vd.push([c[0], c[1], c[2], c[3], md.attr(MASK_ATTR).map(|m| m.row(i)[0] as f64).unwrap_or(0.0)]);
                if has_uv {
                    let r = md.attr("TEXCOORD_0").unwrap().row(i);
                    corner_uv.push(DVec2::new(r[0] as f64, r[1] as f64));
                }
            }
            for t in 0..md.tri_count() {
                let [x, y, z] = md.tri(t);
                soup.push([base + x as u32, base + y as u32, base + z as u32]);
            }
        }
        let (map, count) = crate::mesh::weld_local(&all, &(hcsmith_core::builtin::local_to_zup(&ctx.scene, node) * hcsmith_core::scene::axes::zup_to_gltf_matrix()));
        let mut pm = PolyMesh { pos: vec![DVec3::ZERO; count], vdata: vec![[0.0; 5]; count], ..Default::default() };
        for (i, &c) in map.iter().enumerate() {
            pm.pos[c as usize] = all[i];
            pm.vdata[c as usize] = vd[i];
        }
        for t in &soup {
            let w = [map[t[0] as usize], map[t[1] as usize], map[t[2] as usize]];
            if w[0] == w[1] || w[1] == w[2] || w[0] == w[2] {
                continue;
            }
            pm.faces.push(w.to_vec());
            if has_uv {
                pm.uvs.push(t.iter().map(|&v| corner_uv[v as usize]).collect());
            }
        }
        let faces_in = pm.faces.len();
        let verts_in = pm.pos.len();
        for _ in 0..levels {
            pm = refine(&pm, simple, boundary);
        }
        // output: split vertices by (vertex, uv); quads as two triangles (diagonal 0-2)
        let mut key_to_out: HashMap<(u32, u64, u64), u32> = HashMap::new();
        let mut out_src: Vec<u32> = Vec::new();
        let mut out_uv: Vec<DVec2> = Vec::new();
        let mut idx: Vec<u32> = Vec::with_capacity(pm.faces.len() * 6);
        let mut wtris: Vec<[u32; 3]> = Vec::with_capacity(pm.faces.len() * 2);
        for (fi, f) in pm.faces.iter().enumerate() {
            let corner: Vec<u32> = (0..f.len())
                .map(|i| {
                    let uv = if has_uv { pm.uvs[fi][i] } else { DVec2::ZERO };
                    *key_to_out.entry((f[i], uv.x.to_bits(), uv.y.to_bits())).or_insert_with(|| {
                        out_src.push(f[i]);
                        out_uv.push(uv);
                        (out_src.len() - 1) as u32
                    })
                })
                .collect();
            for i in 1..f.len() - 1 {
                idx.extend_from_slice(&[corner[0], corner[i], corner[i + 1]]);
                wtris.push([f[0], f[i], f[i + 1]]);
            }
        }
        // normals on the welded surface
        let (vf_off, vf) = {
            let mut cnt = vec![0u32; pm.pos.len() + 1];
            for t in &wtris {
                for &v in t {
                    cnt[v as usize + 1] += 1;
                }
            }
            for i in 0..pm.pos.len() {
                cnt[i + 1] += cnt[i];
            }
            let mut fill = cnt.clone();
            let mut vf = vec![0u32; *cnt.last().unwrap() as usize];
            for (f, t) in wtris.iter().enumerate() {
                for &v in t {
                    vf[fill[v as usize] as usize] = f as u32;
                    fill[v as usize] += 1;
                }
            }
            (cnt, vf)
        };
        let nrm = calc_vert_normals(&pm.pos, &wtris, &vf_off, &vf);
        let gp: Vec<Vec3> = out_src
            .iter()
            .map(|&v| {
                let g = axes::zup_to_gltf(pm.pos[v as usize]);
                Vec3::new(g.x as f32, g.y as f32, g.z as f32)
            })
            .collect();
        let mut md = MeshData::from_positions(&gp, idx);
        md.set_attr(Attribute::new(
            "NORMAL",
            3,
            out_src
                .iter()
                .flat_map(|&v| {
                    let g = axes::zup_to_gltf(nrm[v as usize]);
                    [g.x as f32, g.y as f32, g.z as f32]
                })
                .collect(),
        ));
        if has_uv {
            md.set_attr(Attribute::new("TEXCOORD_0", 2, out_uv.iter().flat_map(|u| [u.x as f32, u.y as f32]).collect()));
        }
        if has_color {
            md.set_attr(Attribute::new("COLOR_0", 4, out_src.iter().flat_map(|&v| pm.vdata[v as usize][..4].iter().map(|&x| x as f32).collect::<Vec<_>>()).collect()));
        }
        if has_mask {
            md.set_attr(Attribute::new(MASK_ATTR, 1, out_src.iter().map(|&v| pm.vdata[v as usize][4] as f32).collect()));
        }
        md.material = prims.iter().find(|p| p.mode == 4).and_then(|p| p.material);
        let m = ctx.scene.make_mesh_unique(node)?;
        ctx.scene.write_mesh(m, &[md])?;
        if prims.iter().filter(|p| p.mode == 4).count() > 1 {
            ctx.warn("subdivide: the object had more than one primitive (material slot); the result has one primitive with the first material".to_string());
        }
        out.push(json!({
            "object": ctx.scene.node_name(node),
            "verts_in": verts_in, "faces_in": faces_in,
            "verts_out": pm.pos.len(), "quads_out": pm.faces.len(), "gltf_verts_out": out_src.len(),
        }));
    }
    Ok(json!({ "levels": levels, "type": if simple { "simple" } else { "catmull_clark" }, "objects": out, "ms": t0.elapsed().as_millis() as u64 }))
}

pub fn register(reg: &mut Registry) {
    reg.add(OpSpec {
        name: "subdivide",
        group: "sculpt",
        doc: "Subdivide the object surface like the Blender Subdivision Surface modifier (applied, use_limit_surface off). \
type catmull_clark smooths the shape; simple only adds faces. Each level makes 4 times more faces (triangles become 3 quads first). \
boundary_smooth all = open borders get smooth (Blender ALL); keep_corners = border corners stay. UVs, vertex colours and the \
sculpt mask are interpolated linearly. The result is quads stored as triangle pairs.",
        params: vec![
            req("object", PType::Str, "object name or glob"),
            opt("levels", PType::Num, json!(1), "1 to 4"),
            choice("type", Some("catmull_clark"), &["catmull_clark", "simple"], "catmull_clark = smooth (Blender Catmull-Clark); simple = only more faces"),
            choice("boundary_smooth", Some("all"), &["all", "keep_corners"], "rule for open borders (Blender boundary_smooth ALL / PRESERVE_CORNERS)"),
        ],
        run: Arc::new(subdivide_op),
    });
}
