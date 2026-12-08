//! Sculpt mesh: the welded vertex set of one object, in object local Z-up space (Blender object space).
//!
//! glTF splits vertices at UV seams and hard edges. Blender has one vertex there. The sculpt mesh welds
//! the glTF vertices closer than the `inspect` weld distance (`DEFAULT_WELD_M`, world metres) to one sculpt
//! vertex, so a brush moves all copies together and seams do not open. Exact bits are not enough: exporters
//! write the copies at a seam with tiny differences (for example -0.0 and 6e-18). `write_back` scatters the new
//! positions to every copy.
//!
//! Vertex normals follow `normals_calc_verts` (blenkernel/intern/mesh_normals.cc:194): the sum of the
//! face normals weighted by the corner angle. Blender uses `safe_acos_approx`; this port uses `acos`.

use glam::{DMat4, DVec3};
use hcsmith_core::scene::axes;
use hcsmith_core::{MeshData, Result, Scene};
use std::collections::HashSet;

pub const MASK_ATTR: &str = "_SCULPT_MASK";

#[derive(Clone, Debug, Default)]
pub struct SculptMesh {
    /// Sculpt vertex positions, object local Z-up.
    pub pos: Vec<DVec3>,
    pub tris: Vec<[u32; 3]>,
    /// Faces of each vertex (ascending face index), CSR.
    pub vf_off: Vec<u32>,
    pub vf: Vec<u32>,
    /// All neighbours of each vertex (Blender `append_neighbors_to_vector` order), CSR.
    pub nb_off: Vec<u32>,
    pub nb: Vec<u32>,
    pub boundary_vert: Vec<bool>,
    pub boundary_edges: HashSet<(u32, u32)>,
    /// `.sculpt_mask` (0..1).
    pub mask: Vec<f64>,
    pub has_mask: bool,
    normals: Vec<DVec3>,
    normals_dirty: bool,
    /// Per primitive: glTF vertex -> sculpt vertex.
    pub prim_maps: Vec<Vec<u32>>,
}

fn ordered(a: u32, b: u32) -> (u32, u32) {
    if a < b { (a, b) } else { (b, a) }
}

impl SculptMesh {
    /// Build from raw welded positions and triangles (used by tests and the reference dump).
    pub fn from_tris(pos: Vec<DVec3>, tris: Vec<[u32; 3]>) -> SculptMesh {
        let n = pos.len();
        let mut m = SculptMesh { pos, tris, mask: vec![0.0; n], normals_dirty: true, ..Default::default() };
        m.build_topology();
        m
    }

    fn build_topology(&mut self) {
        let n = self.pos.len();
        // vertex -> faces
        let mut cnt = vec![0u32; n + 1];
        for t in &self.tris {
            for &v in t {
                cnt[v as usize + 1] += 1;
            }
        }
        for i in 0..n {
            cnt[i + 1] += cnt[i];
        }
        let mut fill = cnt.clone();
        let mut vf = vec![0u32; *cnt.last().unwrap() as usize];
        for (f, t) in self.tris.iter().enumerate() {
            for &v in t {
                vf[fill[v as usize] as usize] = f as u32;
                fill[v as usize] += 1;
            }
        }
        self.vf_off = cnt;
        self.vf = vf;
        // neighbours: for each face of the vertex, the previous and the next corner, no duplicates.
        let mut nb_off = Vec::with_capacity(n + 1);
        let mut nb = Vec::with_capacity(self.vf.len() * 2);
        for v in 0..n {
            nb_off.push(nb.len() as u32);
            let start = nb.len();
            for &f in self.vfaces(v) {
                let t = self.tris[f as usize];
                let c = t.iter().position(|&x| x == v as u32).unwrap();
                let prev = t[(c + 2) % 3];
                let next = t[(c + 1) % 3];
                for x in [prev, next] {
                    if !nb[start..].contains(&x) {
                        nb.push(x);
                    }
                }
            }
        }
        nb_off.push(nb.len() as u32);
        self.nb_off = nb_off;
        self.nb = nb;
        // boundary: edges with fewer than 2 faces (sculpt.cc:598 create_boundary_info)
        let mut ecount: std::collections::HashMap<(u32, u32), u32> = std::collections::HashMap::new();
        for t in &self.tris {
            for k in 0..3 {
                *ecount.entry(ordered(t[k], t[(k + 1) % 3])).or_insert(0) += 1;
            }
        }
        self.boundary_vert = vec![false; n];
        self.boundary_edges.clear();
        for (e, c) in ecount {
            if c < 2 {
                self.boundary_edges.insert(e);
                self.boundary_vert[e.0 as usize] = true;
                self.boundary_vert[e.1 as usize] = true;
            }
        }
        self.normals_dirty = true;
    }

    pub fn vfaces(&self, v: usize) -> &[u32] {
        &self.vf[self.vf_off[v] as usize..self.vf_off[v + 1] as usize]
    }
    pub fn neighbors(&self, v: usize) -> &[u32] {
        &self.nb[self.nb_off[v] as usize..self.nb_off[v + 1] as usize]
    }

    pub fn tag_positions_changed(&mut self) {
        self.normals_dirty = true;
    }

    /// Current vertex normals (recomputed after a position change).
    pub fn normals(&mut self) -> &[DVec3] {
        if self.normals_dirty || self.normals.len() != self.pos.len() {
            self.normals = calc_vert_normals(&self.pos, &self.tris, &self.vf_off, &self.vf);
            self.normals_dirty = false;
        }
        &self.normals
    }

    /// Normals of the last `normals()` call (call `normals()` first after a position change).
    pub fn normals_cached(&self) -> &[DVec3] {
        &self.normals
    }

    pub fn len(&self) -> usize {
        self.pos.len()
    }
    pub fn is_empty(&self) -> bool {
        self.pos.is_empty()
    }

    /// Neighbours for smoothing (`calc_vert_neighbors_interior_impl`, sculpt.cc:8098): a vertex with
    /// factor 0 gets none; a boundary corner (2 neighbours) gets none; another boundary vertex keeps
    /// only the neighbours along boundary edges.
    pub fn interior_neighbors(&self, v: usize, out: &mut Vec<u32>) {
        out.clear();
        out.extend_from_slice(self.neighbors(v));
        if self.boundary_vert[v] {
            if out.len() == 2 {
                out.clear();
            } else {
                let vv = v as u32;
                out.retain(|&x| self.boundary_edges.contains(&ordered(x, vv)));
            }
        }
    }

    /// Load the triangle primitives of a node. Returns the mesh and the matrix from local Z-up to world Z-up.
    pub fn from_scene(scene: &Scene, node: usize) -> Result<(SculptMesh, DMat4)> {
        let mesh = scene.node_mesh(node).ok_or_else(|| hcsmith_core::Error::msg(format!("object '{}' has no mesh", scene.node_name(node))))?;
        let prims = scene.read_mesh(mesh)?;
        let mut all: Vec<DVec3> = Vec::new();
        let mut owner: Vec<(usize, usize)> = Vec::new();
        let mut mask_vals: Vec<f64> = Vec::new();
        let mut has_mask = false;
        for (pi, md) in prims.iter().enumerate() {
            if md.mode != 4 {
                continue;
            }
            let m = md.attr(MASK_ATTR);
            has_mask |= m.is_some();
            for i in 0..md.vertex_count() {
                let p = md.pos(i);
                all.push(axes::gltf_to_zup(DVec3::new(p.x as f64, p.y as f64, p.z as f64)));
                owner.push((pi, i));
                mask_vals.push(m.map(|a| a.row(i)[0] as f64).unwrap_or(0.0));
            }
        }
        if all.is_empty() {
            return Err(hcsmith_core::Error::msg(format!("object '{}' has no triangle primitives", scene.node_name(node))));
        }
        let to_world = hcsmith_core::builtin::local_to_zup(scene, node) * axes::zup_to_gltf_matrix();
        let (map, count) = weld_local(&all, &to_world);
        let mut pos = vec![DVec3::ZERO; count];
        let mut mask = vec![0.0f64; count];
        for (i, &c) in map.iter().enumerate() {
            pos[c as usize] = all[i];
            mask[c as usize] = mask[c as usize].max(mask_vals[i]);
        }
        let mut prim_maps: Vec<Vec<u32>> = prims.iter().map(|md| vec![0u32; md.vertex_count()]).collect();
        for (i, &(pi, vi)) in owner.iter().enumerate() {
            prim_maps[pi][vi] = map[i];
        }
        let mut tris = Vec::new();
        for (pi, md) in prims.iter().enumerate() {
            if md.mode != 4 {
                continue;
            }
            for t in 0..md.tri_count() {
                let [a, b, c] = md.tri(t);
                let (a, b, c) = (prim_maps[pi][a], prim_maps[pi][b], prim_maps[pi][c]);
                if a == b || b == c || a == c {
                    continue;
                }
                tris.push([a, b, c]);
            }
        }
        let mut m = SculptMesh::from_tris(pos, tris);
        m.mask = mask;
        m.has_mask = has_mask;
        m.prim_maps = prim_maps;
        Ok((m, to_world))
    }

    /// Write positions (and the mask, normals and tangents) back to every glTF copy of each vertex.
    pub fn write_back(&mut self, scene: &mut Scene, node: usize, moved: &[bool]) -> Result<()> {
        let normals = self.normals().to_vec();
        let mesh = scene.make_mesh_unique(node)?;
        let mut prims: Vec<MeshData> = scene.read_mesh(mesh)?;
        for (pi, md) in prims.iter_mut().enumerate() {
            if md.mode != 4 {
                continue;
            }
            let map = &self.prim_maps[pi];
            let mut p = md.positions();
            for (i, v) in p.iter_mut().enumerate() {
                let q = axes::zup_to_gltf(self.pos[map[i] as usize]);
                *v = glam::Vec3::new(q.x as f32, q.y as f32, q.z as f32);
            }
            md.set_positions(&p);
            if let Some(a) = md.attr_mut("NORMAL") {
                for (i, &s) in map.iter().enumerate() {
                    if moved[s as usize] {
                        let n = axes::zup_to_gltf(normals[s as usize]);
                        a.set_vec3(i, glam::Vec3::new(n.x as f32, n.y as f32, n.z as f32));
                    }
                }
            }
            if self.has_mask {
                let d: Vec<f32> = map.iter().map(|&s| self.mask[s as usize] as f32).collect();
                md.set_attr(hcsmith_core::Attribute::new(MASK_ATTR, 1, d));
            }
            if md.has("TANGENT") && md.has("NORMAL") && md.has("TEXCOORD_0") && moved.iter().any(|&m| m) {
                hcsmith_core::repair::compute_tangents(md);
            }
        }
        scene.write_mesh(mesh, &prims)?;
        Ok(())
    }
}

/// `normals_calc_verts` for triangles: sum of face normals weighted by the corner angle.
pub fn calc_vert_normals(pos: &[DVec3], tris: &[[u32; 3]], vf_off: &[u32], vf: &[u32]) -> Vec<DVec3> {
    let fnorm: Vec<DVec3> = tris
        .iter()
        .map(|t| {
            let (a, b, c) = (pos[t[0] as usize], pos[t[1] as usize], pos[t[2] as usize]);
            (b - a).cross(c - a).normalize_or_zero()
        })
        .collect();
    let mut out = vec![DVec3::ZERO; pos.len()];
    for v in 0..pos.len() {
        let faces = &vf[vf_off[v] as usize..vf_off[v + 1] as usize];
        if faces.is_empty() {
            out[v] = pos[v].normalize_or_zero();
            continue;
        }
        let mut s = DVec3::ZERO;
        for &f in faces {
            let t = tris[f as usize];
            let c = t.iter().position(|&x| x as usize == v).unwrap();
            let prev = pos[t[(c + 2) % 3] as usize];
            let next = pos[t[(c + 1) % 3] as usize];
            let dp = (prev - pos[v]).normalize_or_zero();
            let dn = (next - pos[v]).normalize_or_zero();
            let ang = dp.dot(dn).clamp(-1.0, 1.0).acos();
            s += fnorm[f as usize] * ang;
        }
        out[v] = s.normalize_or_zero();
    }
    out
}

/// Weld map of object-local positions with the `inspect` weld distance (`DEFAULT_WELD_M`, world metres) over
/// the object scale. The sculpt ops and `inspect` then see the same vertices, faces and self-intersections.
pub fn weld_local(all: &[DVec3], to_world: &DMat4) -> (Vec<u32>, usize) {
    let s = crate::stroke::uniform_scale(to_world).max(1e-12);
    hcsmith_core::topo::weld_map(all, hcsmith_core::inspect::DEFAULT_WELD_M / s)
}
