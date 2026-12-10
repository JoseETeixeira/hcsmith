//! The MANIFOLD solver path of Blender v5.2.0 `geometry/intern/mesh_boolean_manifold.cc`
//! (`mesh_boolean_manifold`) over the vendored Manifold v3.5.2 library (`hcsmith-manifold`, the
//! version that Blender 5.2 links):
//!
//! - `get_manifolds`: each mesh, transformed (`bke::mesh_transform`) when its transform is not the
//!   exact identity, gives one `Manifold` from its corner triangles, `faceID` = the joined face index
//!   and one run with `runOriginalID` = the mesh index;
//! - the status errors and the plane special case (`is_plane`, `mesh_trim_manifold`);
//! - `Manifold::BatchBoolean`, `GetMeshGL`, `clean_meshgl`;
//! - `meshgl_to_mesh`: the triangles of one input face merge back to faces (`merge_out_faces`),
//!   valence-2 vertices on a straight line dissolve (`dissolve_valence2_verts`), then
//!   `mesh_calc_edges` and the output-to-input maps (`OutToInMaps`) for the attributes.
//!
//! Kept attributes: positions, faces, `material_index` (the rule of `set_material_from_map`),
//! `sharp_face` (face map), `sharp_edge` (edge map; no input edge gives `false`), the UV layers
//! (`interpolate_corner_attributes`). Not kept: vertex groups, color layers, custom normals, generic
//! attributes. Blender runs some loops in parallel; each loop writes only its own items, so the
//! result does not depend on the thread count.

use hcsmith_manifold::{Manifold, MeshGl, OpType, Status};

use super::mesh_arr::{Joined, Offsets, interpolate_uv, join};
use super::{
    BoolError, Input, Operation, Params, is_identity, joined_materials, joined_uv_names,
    transform_point,
};
use crate::topomesh::{TopoMesh, UvLayer, normal_tri_math};

/// `OutFace`: the vertices (MeshGL indices) and the joined input face.
#[derive(Clone, Debug)]
struct OutFace {
    verts: Vec<i32>,
    face_id: i32,
}

impl OutFace {
    fn find_vert_index(&self, v: i32) -> i32 {
        self.verts
            .iter()
            .position(|&x| x == v)
            .map_or(-1, |i| i as i32)
    }
}

/// `SharedEdge`: two "group edge" indices (3 * triangle + side) and the vertices of `e1`.
#[derive(Clone, Copy, Debug)]
struct SharedEdge {
    e1: i32,
    e2: i32,
    v1: i32,
    v2: i32,
}

fn canon_shared_edge(e1: i32, e2: i32, v1: i32, v2: i32) -> SharedEdge {
    if v1 < v2 {
        SharedEdge { e1, e2, v1, v2 }
    } else {
        SharedEdge {
            e1: e2,
            e2: e1,
            v1: v2,
            v2: v1,
        }
    }
}

fn get_shared_edge_from_pair(tri1: &OutFace, tri2: &OutFace) -> Option<SharedEdge> {
    for i1 in 0..3 {
        for i2 in 0..3 {
            let v1 = tri1.verts[i1];
            let v2 = tri2.verts[i2];
            if v1 == v2 {
                let v1_next = tri1.verts[(i1 + 1) % 3];
                let v2_prev = tri2.verts[(i2 + 2) % 3];
                if v1_next == v2_prev {
                    return Some(SharedEdge {
                        e1: i1 as i32,
                        e2: 3 + ((i2 + 2) % 3) as i32,
                        v1,
                        v2: v1_next,
                    });
                }
                let v1_prev = tri1.verts[(i1 + 2) % 3];
                let v2_next = tri2.verts[(i2 + 1) % 3];
                if v1_prev == v2_next {
                    return Some(SharedEdge {
                        e1: ((i1 + 2) % 3) as i32,
                        e2: 3 + i2 as i32,
                        v1: v1_prev,
                        v2: v1,
                    });
                }
            }
        }
    }
    None
}

/// `get_shared_edges`. `Map::add_new` of an edge that is already in the map keeps the first value
/// for `lookup_default`, as here.
fn get_shared_edges(faces: &[OutFace]) -> Vec<SharedEdge> {
    let mut ans = Vec::new();
    let mut edge_verts_to_tri: std::collections::HashMap<(i32, i32), i32> =
        std::collections::HashMap::new();
    for (face_index, f) in faces.iter().enumerate() {
        for i in 0..3 {
            let v1 = f.verts[i];
            let v2 = f.verts[(i + 1) % 3];
            let this_e = (face_index * 3 + i) as i32;
            edge_verts_to_tri.entry((v1, v2)).or_insert(this_e);
            if let Some(&other_e) = edge_verts_to_tri.get(&(v2, v1)) {
                ans.push(canon_shared_edge(this_e, other_e, v1, v2));
            }
        }
    }
    ans
}

fn is_legal_merge(f1: &OutFace, f2: &OutFace, v1: i32, v2: i32) -> bool {
    for &v in &f1.verts {
        if v != v1 && v != v2 && f2.find_vert_index(v) != -1 {
            return false;
        }
    }
    for &v in &f2.verts {
        if v != v1 && v != v2 && f1.find_vert_index(v) != -1 {
            return false;
        }
    }
    true
}

/// `try_merge_out_face_pair`: splice `f2` into `f1` at the shared edge.
fn try_merge_out_face_pair(f1: &mut OutFace, f2: &OutFace, se: &SharedEdge) -> bool {
    let f1_len = f1.verts.len() as i32;
    let f2_len = f2.verts.len() as i32;
    let i1 = f1.find_vert_index(se.v1);
    let i1_next = (i1 + 1) % f1_len;
    let i2 = f2.find_vert_index(se.v2);
    let i2_next = (i2 + 1) % f2_len;
    if !is_legal_merge(f1, f2, se.v1, se.v2) {
        return false;
    }
    let i2_prev = (i2 + f2_len - 1) % f2_len;
    let i2_next_next = (i2_next + 1) % f2_len;
    let start = i2_next_next as usize;
    let end = (i2_prev + 1) as usize;
    let at = i1_next as usize;
    if end > start {
        f1.verts
            .splice(at..at, f2.verts[start..end].iter().copied());
    } else {
        let n1 = f2.verts.len() - start;
        if n1 > 0 {
            f1.verts.splice(at..at, f2.verts[start..].iter().copied());
        }
        if (n1 as i32) < f2_len - 2 {
            f1.verts
                .splice(at + n1..at + n1, f2.verts[..end].iter().copied());
        }
    }
    true
}

fn merge_out_face_pair(faces: &mut Vec<OutFace>) {
    let Some(se) = get_shared_edge_from_pair(&faces[0], &faces[1]) else {
        return;
    };
    let (va, vb) = (se.v1, se.v2);
    let vc = faces[0].verts[((se.e1 + 2) % 3) as usize];
    let vd = faces[1].verts[((se.e2 - 3 + 2) % 3) as usize];
    if vc == vd {
        return;
    }
    faces[0].verts = vec![vb, vc, va, vd];
    faces.truncate(1);
}

/// `merge_out_faces`. Blender tests `f2 == -2` (never true), so a pair whose two faces are already
/// one face goes to `try_merge_out_face_pair`, where `is_legal_merge` refuses it.
fn merge_out_faces(faces: &mut Vec<OutFace>) {
    if faces.len() <= 1 {
        return;
    }
    if faces.len() == 2 {
        merge_out_face_pair(faces);
        return;
    }
    let shared_edges = get_shared_edges(faces);
    if shared_edges.is_empty() {
        return;
    }
    let mut merged_to = vec![-1i32; faces.len()];
    let final_merged_to = |merged_to: &[i32], f_orig: i32| {
        let mut f = f_orig;
        loop {
            if merged_to[f as usize] != -1 {
                f = merged_to[f as usize];
            }
            if merged_to[f as usize] == -1 {
                break;
            }
        }
        f
    };
    for se in &shared_edges {
        let f1 = final_merged_to(&merged_to, se.e1 / 3);
        let f2 = final_merged_to(&merged_to, se.e2 / 3);
        let other = faces[f2 as usize].clone();
        if try_merge_out_face_pair(&mut faces[f1 as usize], &other, se) {
            merged_to[f2 as usize] = f1;
        }
    }
    let mut k = 0;
    faces.retain(|_| {
        k += 1;
        merged_to[k - 1] == -1
    });
}

/// `math::normalize(float3)`: zero below a squared length of 1e-35, else each component divided by
/// the length.
fn normalize(v: [f32; 3]) -> [f32; 3] {
    let l2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
    if l2 > 1.0e-35 {
        let l = l2.sqrt();
        [v[0] / l, v[1] / l, v[2] / l]
    } else {
        [0.0; 3]
    }
}

fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn approx_in_line(p0: [f32; 3], p1: [f32; 3], p2: [f32; 3]) -> bool {
    let cos_ang = dot(normalize(sub(p1, p0)), normalize(sub(p2, p1)));
    (cos_ang as f64 - 1.0).abs() < 1e-4
}

/// `MeshAssembly` after `assemble_mesh_from_meshgl`: the output positions and faces.
struct MeshAssembly {
    vertpos: Vec<[f32; 3]>,
    new_faces: Vec<OutFace>,
}

fn dissolve_valence2_verts(ma: &mut MeshAssembly) {
    let vnum = ma.vertpos.len();
    let mut dissolve = vec![false; vnum];
    let mut neighbors = vec![(-1i32, -1i32); vnum];
    for face in &ma.new_faces {
        let fsize = face.verts.len();
        for i in 0..fsize {
            let vprev = face.verts[(i + fsize - 1) % fsize];
            let v = face.verts[i] as usize;
            let vnext = face.verts[(i + 1) % fsize];
            let nb = &mut neighbors[v];
            if nb.0 == -1 {
                *nb = (vprev, vnext);
                dissolve[v] = fsize > 3;
            } else if fsize == 3 || !(vprev == nb.1 && vnext == nb.0) {
                dissolve[v] = false;
            }
        }
    }
    for face in &ma.new_faces {
        let n = face.verts.iter().filter(|&&v| dissolve[v as usize]).count();
        if face.verts.len() - n < 3 {
            for &v in &face.verts {
                dissolve[v as usize] = false;
            }
        }
    }
    let mut any_dissolve = false;
    for v in 0..vnum {
        if dissolve[v] {
            let nb = neighbors[v];
            if !approx_in_line(
                ma.vertpos[nb.0 as usize],
                ma.vertpos[v],
                ma.vertpos[nb.1 as usize],
            ) {
                dissolve[v] = false;
            } else {
                any_dissolve = true;
            }
        }
    }
    if !any_dissolve {
        return;
    }
    let mut old_to_new = vec![-1i32; vnum];
    let mut n = 0usize;
    for v in 0..vnum {
        if !dissolve[v] {
            old_to_new[v] = n as i32;
            ma.vertpos[n] = ma.vertpos[v];
            n += 1;
        }
    }
    ma.vertpos.truncate(n);
    for face in &mut ma.new_faces {
        face.verts = face
            .verts
            .iter()
            .map(|&v| old_to_new[v as usize])
            .filter(|&v| v >= 0)
            .collect();
    }
}

/// `clean_meshgl`: remove the triangles with a vertex index out of range or a repeated vertex.
fn clean_meshgl(mgl: &mut MeshGl) {
    let numvert = mgl.num_vert() as u32;
    let bad = |t: &[u32]| {
        t[0] >= numvert
            || t[1] >= numvert
            || t[2] >= numvert
            || t[0] == t[1]
            || t[0] == t[2]
            || t[1] == t[2]
    };
    if !mgl.tri_verts.chunks(3).any(bad) {
        return;
    }
    let mut tv = Vec::with_capacity(mgl.tri_verts.len());
    let mut fid = Vec::with_capacity(mgl.face_id.len());
    for (t, tri) in mgl.tri_verts.chunks(3).enumerate() {
        if !bad(tri) {
            tv.extend_from_slice(tri);
            fid.push(mgl.face_id[t]);
        }
    }
    mgl.tri_verts = tv;
    mgl.face_id = fid;
}

/// `is_plane`: one quad whose two triangle normals are equal (`almost_equal_relative`, 1e-5).
#[allow(clippy::neg_cmp_op_on_partial_ord)]
fn is_plane(mesh: &TopoMesh, transform: &super::F4) -> Option<([f32; 3], f32)> {
    if mesh.faces_len() != 1 || mesh.positions.len() != 4 {
        return None;
    }
    let r = mesh.face(0);
    if r.len() < 4 {
        return None;
    }
    let vpos: Vec<[f32; 3]> = (0..4)
        .map(|i| {
            transform_point(
                transform,
                mesh.positions[mesh.corner_verts[r.start + i] as usize],
            )
        })
        .collect();
    let n1 = normal_tri_math(vpos[0], vpos[1], vpos[2]);
    let n2 = normal_tri_math(vpos[0], vpos[2], vpos[3]);
    if (0..3).all(|i| !((n1[i] - n2[i]).abs() > 1e-5f32 * n1[i].abs())) {
        Some((n1, dot(n1, vpos[0])))
    } else {
        None
    }
}

fn status_error(s: Status) -> BoolError {
    match s {
        Status::ResultTooLarge => BoolError::ResultTooBig,
        s => BoolError::Unknown(format!("Manifold status {s:?}")),
    }
}

/// `same_dir` of `ensure_edge_map`.
fn same_dir(p1: [f32; 3], p2: [f32; 3], q1: [f32; 3], q2: [f32; 3]) -> bool {
    let p = sub(p1, p2);
    let q = sub(q1, q2);
    let pq = dot(p, p).sqrt() * dot(q, q).sqrt();
    if pq == 0.0 {
        return true;
    }
    let abs_cos_pq = (dot(p, q) / pq).abs();
    (abs_cos_pq - 1.0f32).abs() <= 1e-5f32
}

/// `mesh_boolean_manifold` for the modifier (transforms and material remaps are given).
pub fn mesh_boolean_manifold(
    inputs: &[Input],
    params: &Params,
    materials_transfer: Option<Vec<Option<usize>>>,
) -> Result<TopoMesh, BoolError> {
    // Blender meshes always have edges; make them for a mesh without corner edges.
    let owned: Vec<Option<TopoMesh>> = inputs
        .iter()
        .map(|i| {
            if i.mesh.corner_edges.len() != i.mesh.corner_verts.len() {
                let mut m = i.mesh.clone();
                m.calc_edges(true);
                Some(m)
            } else {
                None
            }
        })
        .collect();
    let meshes: Vec<&TopoMesh> = inputs
        .iter()
        .zip(&owned)
        .map(|(i, o)| o.as_ref().unwrap_or(i.mesh))
        .collect();
    let off = Offsets::new(&meshes);
    let uv_names = joined_uv_names(&meshes);
    let joined = join(&meshes, inputs, &off, &uv_names);

    // get_manifolds
    let mut manifolds = Vec::with_capacity(meshes.len());
    for (mi, m) in meshes.iter().enumerate() {
        let t = &inputs[mi].transform;
        let transformed;
        let mesh: &TopoMesh = if is_identity(t) {
            m
        } else {
            let mut c = (*m).clone();
            for p in c.positions.iter_mut() {
                *p = transform_point(t, *p);
            }
            transformed = c;
            &transformed
        };
        let pos: Vec<f32> = mesh.positions.iter().flatten().copied().collect();
        let (tris, owner) = mesh.loop_triangles();
        let tri: Vec<u32> = tris
            .iter()
            .flat_map(|t| t.map(|c| mesh.corner_verts[c as usize]))
            .collect();
        let face_id: Vec<u32> = owner
            .iter()
            .map(|&f| (off.face[mi] + f as usize) as u32)
            .collect();
        let man = Manifold::from_triangles(&pos, &tri, &face_id, mi as u32)
            .ok_or_else(|| BoolError::Unknown("Manifold constructor exception".into()))?;
        manifolds.push(man);
    }

    let mut mgl = if manifolds.iter().any(|m| m.status() != Status::NoError) {
        let plane = if meshes.len() == 2
            && params.operation == Operation::Difference
            && manifolds[0].status() == Status::NoError
        {
            is_plane(inputs[1].mesh, &inputs[1].transform)
        } else {
            None
        };
        let Some((normal, origin_offset)) = plane else {
            let bad: Vec<usize> = (0..manifolds.len())
                .filter(|&i| manifolds[i].status() == Status::NotManifold)
                .collect();
            if bad.is_empty() {
                return Err(BoolError::Unknown("Manifold input status".into()));
            }
            return Err(BoolError::NonManifold(bad));
        };
        // mesh_trim_manifold
        let r = manifolds[0]
            .trim_by_plane(
                [normal[0] as f64, normal[1] as f64, normal[2] as f64],
                origin_offset as f64,
            )
            .ok_or_else(|| BoolError::Unknown("TrimByPlane exception".into()))?;
        let mut g = r
            .mesh_gl()
            .ok_or_else(|| BoolError::Unknown("GetMeshGL exception".into()))?;
        match r.status() {
            Status::NoError => {}
            Status::NotManifold => return Err(BoolError::NonManifold(Vec::new())),
            s => return Err(status_error(s)),
        }
        if !g.vert_properties.is_empty() && g.run_index.len() >= 3 && g.run_original_id.len() >= 2 {
            g.run_original_id[1] = 1;
            let s = (g.run_index[1] / 3) as usize;
            let e = (g.run_index[2] / 3) as usize;
            for i in s..e.min(g.face_id.len()) {
                g.face_id[i] = off.face[1] as u32;
            }
        }
        g
    } else {
        let op = match params.operation {
            Operation::Intersect => OpType::Intersect,
            Operation::Union => OpType::Add,
            Operation::Difference => OpType::Subtract,
        };
        let r = Manifold::batch_boolean(&manifolds, op)
            .ok_or_else(|| BoolError::Unknown("BatchBoolean exception".into()))?;
        let g = r
            .mesh_gl()
            .ok_or_else(|| BoolError::Unknown("GetMeshGL exception".into()))?;
        if r.status() != Status::NoError {
            return Err(status_error(r.status()));
        }
        g
    };
    clean_meshgl(&mut mgl);
    let materials = materials_transfer.unwrap_or_else(|| joined_materials(&meshes));
    let mut out = meshgl_to_mesh(&mgl, &joined, &meshes, inputs, &off, &uv_names)?;
    out.materials = materials;
    Ok(out)
}

/// `meshgl_to_mesh` (without `r_intersecting_edges`).
fn meshgl_to_mesh(
    mgl: &MeshGl,
    joined: &Joined,
    meshes: &[&TopoMesh],
    inputs: &[Input],
    off: &Offsets,
    uv_names: &[String],
) -> Result<TopoMesh, BoolError> {
    let mut out = TopoMesh::new(&inputs[0].mesh.name);
    if mgl.vert_properties.is_empty() || mgl.tri_verts.is_empty() {
        // `BKE_mesh_new_nomain(0, 0, 0, 0)`: no attributes, so no UV layers.
        return Ok(out);
    }
    if mgl.num_prop != 3 {
        return Err(BoolError::Unknown(format!(
            "MeshGL numProp {}",
            mgl.num_prop
        )));
    }
    // assemble_mesh_from_meshgl
    let input_faces_num = *off.face.last().unwrap();
    let mut groups: Vec<Vec<usize>> = vec![Vec::new(); input_faces_num];
    for (t, &fid) in mgl.face_id.iter().enumerate() {
        let g = groups
            .get_mut(fid as usize)
            .ok_or_else(|| BoolError::Unknown(format!("MeshGL faceID {fid} out of range")))?;
        g.push(t);
    }
    let mut ma = MeshAssembly {
        vertpos: mgl
            .vert_properties
            .chunks(3)
            .map(|p| [p[0], p[1], p[2]])
            .collect(),
        new_faces: Vec::with_capacity(mgl.num_tri()),
    };
    for (gid, group) in groups.iter().enumerate() {
        let mut faces: Vec<OutFace> = group
            .iter()
            .map(|&t| OutFace {
                verts: mgl.tri_verts[3 * t..3 * t + 3]
                    .iter()
                    .map(|&v| v as i32)
                    .collect(),
                face_id: gid as i32,
            })
            .collect();
        merge_out_faces(&mut faces);
        ma.new_faces.extend(faces);
    }
    dissolve_valence2_verts(&mut ma);

    out.positions = ma.vertpos;
    for f in &ma.new_faces {
        out.corner_verts.extend(f.verts.iter().map(|&v| v as u32));
        out.face_offsets.push(out.corner_verts.len() as u32);
    }
    out.calc_edges(false);

    // OutToInMaps
    let face_map: Vec<i32> = ma.new_faces.iter().map(|f| f.face_id).collect();
    let nf = face_map.len();
    let out_face = |f: usize| out.face_offsets[f] as usize..out.face_offsets[f + 1] as usize;
    let in_face = |f: usize| joined.face_offsets[f]..joined.face_offsets[f + 1];
    let mut vert_map = vec![-1i32; out.positions.len()];
    for (of, &inf) in face_map.iter().enumerate() {
        let in_verts = &joined.corner_verts[in_face(inf as usize)];
        for c in out_face(of) {
            let out_v = out.corner_verts[c] as usize;
            if vert_map[out_v] != -1 {
                continue;
            }
            let p = out.positions[out_v];
            if let Some(&in_v) = in_verts.iter().find(|&&iv| joined.positions[iv] == p) {
                vert_map[out_v] = in_v as i32;
            }
        }
    }
    let mut corner_map = vec![-1i32; out.corner_verts.len()];
    for (of, &inf) in face_map.iter().enumerate() {
        let r = in_face(inf as usize);
        for c in out_face(of) {
            let in_v = vert_map[out.corner_verts[c] as usize];
            if in_v == -1 {
                continue;
            }
            if let Some(i) = joined.corner_verts[r.clone()]
                .iter()
                .position(|&v| v as i32 == in_v)
            {
                corner_map[c] = (r.start + i) as i32;
            }
        }
    }

    // Face attributes.
    let mesh_of = |gf: usize| -> (usize, usize) {
        let mi = off.mesh_id_for_face(gf as i32).max(0) as usize;
        (mi, gf - off.face[mi])
    };
    out.sharp_face = face_map
        .iter()
        .map(|&gf| {
            let (mi, fl) = mesh_of(gf as usize);
            *meshes[mi].sharp_face.get(fl).unwrap_or(&false)
        })
        .collect();
    // `joined_mesh->attributes().contains("material_index")`: realize_instances makes the attribute
    // when an input has it (hcsmith: a value that is not 0) or when the joined slots are more than one.
    let has_mat = meshes
        .iter()
        .any(|m| m.material_index.iter().any(|&x| x != 0))
        || joined_materials(meshes).len() > 1;
    out.material_index = face_map
        .iter()
        .map(|&gf| {
            if !has_mat {
                return 0;
            }
            let (mi, fl) = mesh_of(gf as usize);
            let orig = *meshes[mi].material_index.get(fl).unwrap_or(&0);
            let map = &inputs[mi].material_remap;
            if orig >= 0 && (orig as usize) < map.len() {
                map[orig as usize] as i32
            } else {
                orig
            }
        })
        .collect();

    // Edge attributes: `sharp_edge` through `ensure_edge_map`.
    if meshes.iter().any(|m| !m.sharp_edge.is_empty()) {
        let mut joined_sharp = Vec::with_capacity(off.edge[meshes.len()]);
        for m in meshes {
            if m.sharp_edge.is_empty() {
                joined_sharp.extend(std::iter::repeat_n(false, m.edges.len()));
            } else {
                joined_sharp.extend_from_slice(&m.sharp_edge);
            }
        }
        let mut edge_map = vec![-1i32; out.edges.len()];
        let mut done_edge = vec![false; out.edges.len()];
        for (of, &inf) in face_map.iter().enumerate() {
            let r = in_face(inf as usize);
            let mi = off.mesh_id_for_face(inf);
            let vrange = if mi == -1 {
                0..0
            } else {
                off.vert[mi as usize] as i32..off.vert[mi as usize + 1] as i32
            };
            for out_c in out_face(of) {
                let in_c = corner_map[out_c];
                if in_c == -1 {
                    continue;
                }
                let in_c = in_c as usize;
                let out_e = out.corner_edges[out_c] as usize;
                if done_edge[out_e] {
                    continue;
                }
                let out_v = out.corner_verts[out_c] as i32;
                let in_e = joined.corner_edges[in_c];
                let in_v = joined.corner_verts[in_c];
                let mut out_e_v = [out.edges[out_e][0] as i32, out.edges[out_e][1] as i32];
                if out_e_v[0] != out_v {
                    out_e_v = [out_e_v[1], out_e_v[0]];
                }
                let mut in_e_v = joined.edges[in_e];
                if in_e_v[0] != in_v {
                    in_e_v = [in_e_v[1], in_e_v[0]];
                }
                let end_map = vert_map[out_e_v[1] as usize];
                let op = |k: usize| out.positions[out_e_v[k] as usize];
                let mut edge_rep = -1i32;
                if end_map == in_e_v[1] as i32 {
                    edge_rep = in_e as i32;
                } else if !vrange.contains(&end_map)
                    && same_dir(
                        op(0),
                        op(1),
                        joined.positions[in_e_v[0]],
                        joined.positions[in_e_v[1]],
                    )
                {
                    edge_rep = in_e as i32;
                }
                if edge_rep == -1 {
                    let in_c_prev = if in_c == r.start { r.end - 1 } else { in_c - 1 };
                    let in_e_prev = joined.corner_edges[in_c_prev];
                    let in_v_prev = joined.corner_verts[in_c_prev];
                    let mut pv = joined.edges[in_e_prev];
                    if pv[0] != in_v_prev {
                        pv = [pv[1], pv[0]];
                    }
                    if vert_map[out_e_v[0] as usize] == pv[1] as i32 {
                        if end_map == pv[0] as i32 {
                            edge_rep = in_e_prev as i32;
                        } else if end_map == -1
                            && same_dir(
                                op(0),
                                op(1),
                                joined.positions[pv[0]],
                                joined.positions[pv[1]],
                            )
                        {
                            edge_rep = in_e_prev as i32;
                        }
                    }
                }
                if edge_rep != -1 {
                    edge_map[out_e] = edge_rep;
                    done_edge[out_e] = true;
                }
            }
        }
        out.sharp_edge = edge_map
            .iter()
            .map(|&e| e >= 0 && joined_sharp[e as usize])
            .collect();
    }

    // Corner attributes: interpolate_corner_attributes.
    let uv = interpolate_uv(joined, &out, &face_map, &corner_map, uv_names.len());
    out.uv_layers = uv_names
        .iter()
        .zip(uv)
        .map(|(n, data)| UvLayer {
            name: n.clone(),
            data,
        })
        .collect();
    debug_assert_eq!(nf, out.faces_len());
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn of(v: &[i32]) -> OutFace {
        OutFace {
            verts: v.to_vec(),
            face_id: 0,
        }
    }

    #[test]
    fn pair_merges_to_quad() {
        // tri1 (a, b, c) = (0, 1, 2), tri2 (b, a, d) = (1, 0, 3): the quad is b, c, a, d.
        let mut f = vec![of(&[0, 1, 2]), of(&[1, 0, 3])];
        merge_out_faces(&mut f);
        assert_eq!(f.len(), 1);
        assert_eq!(f[0].verts, vec![1, 2, 0, 3]);
    }

    #[test]
    fn fan_merges_to_one_face() {
        // A fan of 4 triangles around vertex 0 on the ring 1..5.
        let mut f = vec![
            of(&[0, 1, 2]),
            of(&[0, 2, 3]),
            of(&[0, 3, 4]),
            of(&[0, 4, 5]),
        ];
        merge_out_faces(&mut f);
        assert_eq!(f.len(), 1);
        let mut s = f[0].verts.clone();
        s.sort();
        assert_eq!(s, vec![0, 1, 2, 3, 4, 5]);
    }

    #[test]
    fn valence2_on_a_line_dissolves() {
        // A box with vertex 1 on the edge 0-2: vertex 1 is in 2 faces (bottom and front) with
        // reversed neighbours and on a straight line, so it dissolves. A vertex that is in one face
        // only does not dissolve (all vertices of that face are candidates, fewer than 3 stay).
        let vertpos = vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [2.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [2.0, 0.0, 1.0],
            [2.0, 1.0, 1.0],
            [0.0, 1.0, 1.0],
        ];
        let faces = [
            &[0, 4, 3, 2, 1][..],
            &[5, 6, 7, 8],
            &[0, 1, 2, 6, 5],
            &[2, 3, 7, 6],
            &[3, 4, 8, 7],
            &[4, 0, 5, 8],
        ];
        let mut ma = MeshAssembly {
            vertpos,
            new_faces: faces.iter().map(|f| of(f)).collect(),
        };
        dissolve_valence2_verts(&mut ma);
        assert_eq!(ma.vertpos.len(), 8);
        assert_eq!(ma.vertpos[1], [2.0, 0.0, 0.0]);
        assert_eq!(ma.new_faces[0].verts, vec![0, 3, 2, 1]);
        assert_eq!(ma.new_faces[2].verts, vec![0, 1, 5, 4]);
        let mut single = MeshAssembly {
            vertpos: ma.vertpos[..5].to_vec(),
            new_faces: vec![of(&[0, 1, 2, 3, 4])],
        };
        dissolve_valence2_verts(&mut single);
        assert_eq!(single.vertpos.len(), 5);
    }
}
