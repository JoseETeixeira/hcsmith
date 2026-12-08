//! Triangle data of one bake object, in the form that Blender's bake uses.
//!
//! Port of `mesh_calc_tri_tessface` (Blender `source/blender/render/intern/bake.cc`, commit fbe6228,
//! GPL-2.0-or-later). Blender data after a glTF import: one vertex per glTF vertex, custom corner
//! normals = glTF NORMAL after the Blender custom normal encoding (`custom_normals`), UV with V flipped (`v_blender = 1 - v_gltf`), positions in Z-up object space.
//! This module builds the same data from the hcsmith scene, so that pixel ownership, cage rays and
//! tangent frames match Blender.

use crate::{custom_normals, tangent};
use glam::{DMat3, DMat4, DVec3, Vec2, Vec3, Vec4};
use hcsmith_core::scene::axes;
use hcsmith_core::{Error, Result, Scene};

/// glTF material data for one primitive (used by the colour and data passes).
#[derive(Clone, Debug, Default)]
pub struct PrimInfo {
    pub material: Option<usize>,
}

#[derive(Clone, Debug)]
pub struct BakeMesh {
    pub name: String,
    pub node: usize,
    /// Object to world matrix in Z-up space (Blender `obmat`).
    pub obmat: DMat4,
    /// Vertex positions in Z-up object space (f32, as Blender stores them).
    pub pos: Vec<Vec3>,
    /// Vertex indices per triangle (glTF order; primitives joined in order).
    pub tris: Vec<[u32; 3]>,
    /// Primitive index of each triangle.
    pub tri_prim: Vec<u32>,
    pub prims: Vec<PrimInfo>,
    /// Blender vertex normals (object space): with glTF NORMAL the mix of the decoded corner normals
    /// (`custom_normals::mix_corner_to_vert`), else angle weighted face normals.
    pub vert_n: Vec<Vec3>,
    /// Face normal per triangle (object space).
    pub face_n: Vec<Vec3>,
    /// Corner normal per triangle corner (`tri * 3 + k`), object space.
    pub corner_n: Vec<Vec3>,
    /// Smooth flag per triangle (false = flat: use the face normal).
    pub smooth: Vec<bool>,
    /// UV sets per corner in glTF convention (index = TEXCOORD_n). Empty set = not present.
    pub uvs: Vec<Vec<Vec2>>,
    /// Vertex colour COLOR_0 per corner (linear RGBA), when present.
    pub color0: Option<Vec<Vec4>>,
    /// MikkTSpace tangent per corner (xyz, w = sign), for the UV set in `tangent_uv`.
    pub tangents: Vec<Vec4>,
    pub tangent_uv: Option<usize>,
}

impl BakeMesh {
    /// Read all triangle primitives of an object (node with a mesh).
    pub fn from_scene(scene: &Scene, node: usize) -> Result<BakeMesh> {
        let name = scene.node_name(node);
        let mesh = scene.node_mesh(node).ok_or_else(|| Error::msg(format!("object '{name}' has no mesh")))?;
        let g = axes::zup_to_gltf_matrix();
        let m = scene.world_matrices()[node];
        let obmat = g.inverse() * m * g;
        let mut out = BakeMesh {
            name: name.clone(),
            node,
            obmat,
            pos: vec![],
            tris: vec![],
            tri_prim: vec![],
            prims: vec![],
            vert_n: vec![],
            face_n: vec![],
            corner_n: vec![],
            smooth: vec![],
            uvs: vec![],
            color0: None,
            tangents: vec![],
            tangent_uv: None,
        };
        let mut has_color = false;
        let prims = scene.read_mesh(mesh)?;
        // Number of UV sets: the max over primitives.
        let nuv = prims.iter().map(|p| p.uv_sets().len()).max().unwrap_or(0);
        out.uvs = vec![vec![]; nuv];
        let mut uv_missing = vec![false; nuv];
        let mut colors: Vec<Vec4> = vec![];
        // Per-vertex glTF NORMAL (Z-up). Blender 5.2 vertex normals after a glTF import equal it
        // (measured: p7_low max 0.65 deg, mean 0.007 deg), not the face-angle average.
        let mut vn_gltf: Vec<Option<Vec3>> = vec![];
        let mut vn_raw: Vec<Vec3> = vec![];
        let mut tri_has_normal: Vec<bool> = vec![];
        for (pi, md) in prims.iter().enumerate() {
            out.prims.push(PrimInfo { material: md.material });
            if md.mode != 4 {
                continue;
            }
            let base = out.pos.len() as u32;
            let nv = md.vertex_count();
            for i in 0..nv {
                out.pos.push(axes::gltf_to_zup_f(md.pos(i)));
            }
            let nrm = md.attr("NORMAL");
            for i in 0..nv {
                vn_gltf.push(nrm.and_then(|a| axes::gltf_to_zup_f(a.vec3(i)).try_normalize()));
                vn_raw.push(nrm.map(|a| axes::gltf_to_zup_f(a.vec3(i))).unwrap_or(Vec3::ZERO));
            }
            let col = md.attr("COLOR_0");
            if col.is_some() {
                has_color = true;
            }
            for t in md.indices.chunks_exact(3) {
                let tri = [t[0] + base, t[1] + base, t[2] + base];
                out.tris.push(tri);
                out.tri_prim.push(pi as u32);
                let p = [out.pos[tri[0] as usize], out.pos[tri[1] as usize], out.pos[tri[2] as usize]];
                let fno = normal_tri(p[0], p[1], p[2]);
                out.face_n.push(fno);
                tri_has_normal.push(nrm.is_some());
                match nrm {
                    Some(a) => {
                        for &vi in t {
                            let n = axes::gltf_to_zup_f(a.vec3(vi as usize));
                            out.corner_n.push(n.try_normalize().unwrap_or(fno));
                        }
                        out.smooth.push(true);
                    }
                    None => {
                        for _ in 0..3 {
                            out.corner_n.push(fno);
                        }
                        out.smooth.push(false);
                    }
                }
                for (s, uvset) in out.uvs.iter_mut().enumerate() {
                    let a = md.attr(&format!("TEXCOORD_{s}"));
                    for &vi in t {
                        match a {
                            Some(a) => {
                                let r = a.row(vi as usize);
                                uvset.push(Vec2::new(r[0], r[1]));
                            }
                            None => {
                                uv_missing[s] = true;
                                uvset.push(Vec2::ZERO);
                            }
                        }
                    }
                }
                for &vi in t {
                    let c = match col {
                        Some(a) => {
                            let r = a.row(vi as usize);
                            Vec4::new(r[0], *r.get(1).unwrap_or(&1.0), *r.get(2).unwrap_or(&1.0), if a.comps == 4 { r[3] } else { 1.0 })
                        }
                        None => Vec4::ONE,
                    };
                    colors.push(c);
                }
            }
        }
        if out.tris.is_empty() {
            return Err(Error::msg(format!("object '{name}' has no triangles")));
        }
        for (s, miss) in uv_missing.iter().enumerate() {
            if *miss {
                out.uvs[s].clear();
            }
        }
        if has_color {
            out.color0 = Some(colors);
        }
        let computed = vert_normals(&out.pos, &out.tris, &out.face_n);
        // Blender corner normals: the glTF normals go through the custom normal encoding of the
        // import (`custom_normals`). Flat faces (all three normals = the face normal) are sharp.
        if tri_has_normal.iter().any(|&h| h) {
            let r = custom_normals::import_corner_normals(&out.pos, &out.tris, &vn_raw, &tri_has_normal, &computed);
            out.corner_n = r.corner_n;
            out.smooth = r.sharp.iter().map(|s| !s).collect();
            out.vert_n = r.vert_n;
        } else {
            out.vert_n = vn_gltf.iter().zip(computed).map(|(g, c)| g.unwrap_or(c)).collect();
        }
        Ok(out)
    }

    pub fn tri_count(&self) -> usize {
        self.tris.len()
    }

    /// UV of a corner in Blender convention (V flipped), for the given set.
    pub fn uv_blender(&self, set: usize, corner: usize) -> Vec2 {
        let uv = self.uvs[set][corner];
        Vec2::new(uv.x, 1.0 - uv.y)
    }

    pub fn has_uv(&self, set: usize) -> bool {
        self.uvs.get(set).map(|u| !u.is_empty()).unwrap_or(false)
    }

    /// Compute MikkTSpace tangents for a UV set (Blender: `calc_uv_tangents` with corner normals).
    pub fn ensure_tangents(&mut self, set: usize) {
        if self.tangent_uv == Some(set) {
            return;
        }
        self.tangents = tangent::mikk_tangents(self, set);
        self.tangent_uv = Some(set);
    }

    /// World-space (Z-up, f64) triangle corners.
    pub fn world_tris(&self) -> Vec<[DVec3; 3]> {
        self.tris
            .iter()
            .map(|t| {
                [
                    self.obmat.transform_point3(self.pos[t[0] as usize].as_dvec3()),
                    self.obmat.transform_point3(self.pos[t[1] as usize].as_dvec3()),
                    self.obmat.transform_point3(self.pos[t[2] as usize].as_dvec3()),
                ]
            })
            .collect()
    }

    /// Normal matrix (object to world) for directions that are normals.
    pub fn normal_matrix(&self) -> DMat3 {
        DMat3::from_mat4(self.obmat).inverse().transpose()
    }

    /// Smooth shading normal at a point (Cycles `triangle_smooth_normal`), object space, normalized.
    /// `w` are the weights of corners 0, 1, 2.
    pub fn shading_normal(&self, tri: usize, w: [f32; 3]) -> Vec3 {
        if !self.smooth[tri] {
            return self.face_n[tri];
        }
        let c = tri * 3;
        let n = self.corner_n[c] * w[0] + self.corner_n[c + 1] * w[1] + self.corner_n[c + 2] * w[2];
        n.try_normalize().unwrap_or(self.face_n[tri])
    }
}

/// Blender `normal_tri_v3`: normalize(cross(v1 - v2, v2 - v3)).
pub fn normal_tri(v1: Vec3, v2: Vec3, v3: Vec3) -> Vec3 {
    let n1 = v1 - v2;
    let n2 = v2 - v3;
    n1.cross(n2).try_normalize().unwrap_or(Vec3::ZERO)
}

/// Blender vertex normals: sum of face normals weighted by the corner angle, normalized
/// (`bke::mesh::normals_calc_verts`). A zero result uses the normalized position (Blender rule).
pub fn vert_normals(pos: &[Vec3], tris: &[[u32; 3]], face_n: &[Vec3]) -> Vec<Vec3> {
    let mut acc = vec![Vec3::ZERO; pos.len()];
    for (t, tri) in tris.iter().enumerate() {
        let p = [pos[tri[0] as usize], pos[tri[1] as usize], pos[tri[2] as usize]];
        for k in 0..3 {
            let prev = p[(k + 2) % 3];
            let cur = p[k];
            let next = p[(k + 1) % 3];
            let d1 = (prev - cur).try_normalize();
            let d2 = (next - cur).try_normalize();
            let (Some(d1), Some(d2)) = (d1, d2) else { continue };
            let ang = saacos(d1.dot(d2));
            acc[tri[k] as usize] += face_n[t] * ang;
        }
    }
    acc.iter().zip(pos).map(|(n, p)| n.try_normalize().unwrap_or_else(|| p.try_normalize().unwrap_or(Vec3::Z))).collect()
}

fn saacos(f: f32) -> f32 {
    if f <= -1.0 {
        std::f32::consts::PI
    } else if f >= 1.0 {
        0.0
    } else {
        f.acos()
    }
}
