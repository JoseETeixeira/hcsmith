//! Scene geometry and materials for the PBR raster: world-space (Z-up) triangles with normals and UVs, and the
//! material values of the glTF PBR fields (the shape that the Blender 5.2 glTF importer builds: Principled BSDF
//! with the base colour, metallic-roughness, normal and emissive textures). Copy of the `collect` rules of
//! hcsmith-core render (no shared file), extended with the PBR fields.

use crate::texture::MipTexture;
use glam::{DMat3, DVec3, Vec2, Vec3, Vec4};
use hcsmith_core::render::Texture;
use hcsmith_core::scene::{Scene, axes};
use hcsmith_core::{Error, Result};
use std::collections::HashMap;
use std::sync::Arc;

/// A texture slot: the texture and the UV set.
#[derive(Clone)]
pub struct Slot {
    pub tex: Arc<MipTexture>,
    pub uv: usize,
}

/// Material values (glTF PBR names, linear colours).
#[derive(Clone)]
pub struct Material {
    pub base: Vec4,
    pub base_tex: Option<Slot>,
    pub metallic: f32,
    pub roughness: f32,
    /// glTF metallicRoughnessTexture: G = roughness, B = metallic.
    pub mr_tex: Option<Slot>,
    pub normal_tex: Option<Slot>,
    pub normal_scale: f32,
    pub emissive: Vec3,
    pub emissive_strength: f32,
    pub emissive_tex: Option<Slot>,
    /// OPAQUE, MASK, BLEND.
    pub alpha_mode: String,
    pub alpha_cutoff: f32,
    pub double_sided: bool,
    /// KHR_materials_unlit: the base colour is the emission (the Blender importer makes an emission shader).
    pub unlit: bool,
    pub ior: f32,
}

impl Default for Material {
    /// The material of a mesh with no material (Blender default surface: grey 0.8, roughness 0.5).
    fn default() -> Self {
        Material {
            base: Vec4::new(0.8, 0.8, 0.8, 1.0),
            base_tex: None,
            metallic: 0.0,
            roughness: 0.5,
            mr_tex: None,
            normal_tex: None,
            normal_scale: 1.0,
            emissive: Vec3::ZERO,
            emissive_strength: 1.0,
            emissive_tex: None,
            alpha_mode: "OPAQUE".into(),
            alpha_cutoff: 0.5,
            double_sided: true,
            unlit: false,
            ior: 1.5,
        }
    }
}

/// One world-space triangle.
#[derive(Clone)]
pub struct Tri {
    pub p: [Vec3; 3],
    pub n: [Vec3; 3],
    pub uv: [[Vec2; 3]; 2],
    /// Tangent (xyz) and the bitangent sign (w) for the normal map (bitangent = w * cross(n, t)); zero when the
    /// material has no normal map.
    pub t: [Vec4; 3],
    /// COLOR_0 (linear RGBA, ONE when the mesh has none). The Blender glTF importer multiplies the base colour by
    /// it (`base_color`: baseColorTexture x vertexColor x baseColorFactor).
    pub col: [Vec4; 3],
    pub mat: usize,
}

pub struct Geometry {
    pub tris: Vec<Tri>,
    pub materials: Vec<Material>,
}

fn num(v: Option<&serde_json::Value>, d: f32) -> f32 {
    v.and_then(|x| x.as_f64()).map(|x| x as f32).unwrap_or(d)
}

fn vec_n<const N: usize>(v: Option<&serde_json::Value>, d: [f32; N]) -> [f32; N] {
    let mut o = d;
    if let Some(a) = v.and_then(|x| x.as_array()) {
        for (i, x) in a.iter().take(N).enumerate() {
            o[i] = x.as_f64().unwrap_or(d[i] as f64) as f32;
        }
    }
    o
}

/// Collect the visible mesh objects that match `objects` (a name pattern, "*" = all).
pub fn collect(scene: &Scene, objects: &str) -> Result<Geometry> {
    let mut texcache: HashMap<(usize, bool), Arc<MipTexture>> = HashMap::new();
    let mut slot = |scene: &Scene, mi: usize, name: &str, srgb: bool| -> Option<Slot> {
        let (img, uv) = scene.material_image(mi, name)?;
        if let Some(t) = texcache.get(&(img, srgb)) {
            return Some(Slot { tex: t.clone(), uv });
        }
        let im = scene.data.images.get(img)?;
        let t = Texture::decode(&im.bytes).ok()?;
        let mt = Arc::new(MipTexture::new(&t, srgb));
        texcache.insert((img, srgb), mt.clone());
        Some(Slot { tex: mt, uv })
    };
    let mut materials: Vec<Material> = Vec::new();
    for (mi, m) in scene.materials().iter().enumerate() {
        let pbr = m.get("pbrMetallicRoughness");
        let mut mat = Material {
            base: Vec4::from(vec_n(pbr.and_then(|p| p.get("baseColorFactor")), [1.0; 4])),
            metallic: num(pbr.and_then(|p| p.get("metallicFactor")), 1.0),
            roughness: num(pbr.and_then(|p| p.get("roughnessFactor")), 1.0),
            emissive: Vec3::from(vec_n(m.get("emissiveFactor"), [0.0; 3])),
            emissive_strength: num(m.pointer("/extensions/KHR_materials_emissive_strength/emissiveStrength"), 1.0),
            normal_scale: num(m.pointer("/normalTexture/scale"), 1.0),
            alpha_mode: m.get("alphaMode").and_then(|x| x.as_str()).unwrap_or("OPAQUE").to_string(),
            alpha_cutoff: num(m.get("alphaCutoff"), 0.5),
            double_sided: m.get("doubleSided").and_then(|x| x.as_bool()).unwrap_or(false),
            unlit: m.pointer("/extensions/KHR_materials_unlit").is_some(),
            ior: num(m.pointer("/extensions/KHR_materials_ior/ior"), 1.5),
            ..Default::default()
        };
        mat.base_tex = slot(scene, mi, "baseColorTexture", true);
        mat.mr_tex = slot(scene, mi, "metallicRoughnessTexture", false);
        mat.normal_tex = slot(scene, mi, "normalTexture", false);
        mat.emissive_tex = slot(scene, mi, "emissiveTexture", true);
        materials.push(mat);
    }
    let default_mat = materials.len();
    materials.push(Material::default());

    let mut tris = Vec::new();
    let nodes = if scene.instances().is_empty() { vec![] } else { scene.select_objects(objects)? };
    let worlds = scene.world_matrices();
    let visible = scene.visible_nodes();
    for node in nodes {
        if !visible.get(node).copied().unwrap_or(true) {
            continue;
        }
        let world = worlds[node];
        let nm = DMat3::from_mat4(world).inverse().transpose();
        let Some(mesh) = scene.node_mesh(node) else { continue };
        for pi in 0..scene.prim_count(mesh) {
            let md = scene.read_prim(mesh, pi)?;
            if md.mode != 4 {
                continue;
            }
            let mi = md.material.filter(|&m| m < default_mat).unwrap_or(default_mat);
            let uva = [md.attr("TEXCOORD_0"), md.attr("TEXCOORD_1")];
            let nrm = md.attr("NORMAL");
            // Tangents for the normal map: Blender ignores the glTF TANGENT attribute and computes them from the
            // UV map of the Normal Map node (MikkTSpace). Here: the per-vertex sum of the triangle tangents (in
            // the glTF local space), with the bitangent sign of the Blender UV (v_blender = 1 - v_gltf).
            let tan: Option<Vec<[f32; 4]>> = materials[mi].normal_tex.as_ref().and_then(|s| {
                let uvs = md.attr(if s.uv == 1 { "TEXCOORD_1" } else { "TEXCOORD_0" })?;
                Some(vertex_tangents(&md, uvs, nrm))
            });
            let vcol = md.attr("COLOR_0");
            for f in 0..md.tri_count() {
                let t = md.tri(f);
                let pd: [DVec3; 3] = t.map(|v| axes::gltf_to_zup(world.transform_point3(md.pos(v).as_dvec3())));
                let fnrm = (pd[1] - pd[0]).cross(pd[2] - pd[0]).normalize_or_zero();
                let n = match nrm {
                    Some(a) => t.map(|v| {
                        let n = axes::gltf_to_zup((nm * a.vec3(v).as_dvec3()).normalize_or_zero());
                        if n.length_squared() > 0.0 { n } else { fnrm }
                    }),
                    None => [fnrm; 3],
                };
                let neg = DMat3::from_mat4(world).determinant() < 0.0;
                let tg = match &tan {
                    Some(a) => t.map(|v| {
                        let mut r = a[v];
                        if neg {
                            r[3] = -r[3]; // OBJECT_NEGATIVE_SCALE
                        }
                        let d = axes::gltf_to_zup((DMat3::from_mat4(world) * DVec3::new(r[0] as f64, r[1] as f64, r[2] as f64)).normalize_or_zero());
                        Vec4::new(d.x as f32, d.y as f32, d.z as f32, r[3])
                    }),
                    None => [Vec4::ZERO; 3],
                };
                let uv = uva.map(|a| match a {
                    Some(a) => t.map(|v| Vec2::new(a.row(v)[0], a.row(v)[1])),
                    None => [Vec2::ZERO; 3],
                });
                let col = match vcol {
                    Some(a) => t.map(|v| {
                        let r = a.row(v);
                        Vec4::new(r[0], r[1], r[2], if r.len() > 3 { r[3] } else { 1.0 })
                    }),
                    None => [Vec4::ONE; 3],
                };
                tris.push(Tri { p: pd.map(|p| p.as_vec3()), n: n.map(|n| n.as_vec3()), uv, t: tg, col, mat: mi });
            }
        }
    }
    if tris.len() > 50_000_000 {
        return Err(Error::msg("render: the scene has more than 50 million triangles"));
    }
    Ok(Geometry { tris, materials })
}

/// Per-vertex tangents of one primitive (glTF local space): the sum of dP/du over the triangles of each vertex,
/// made perpendicular to the vertex normal; w = the sign of the Blender bitangent (dP/dv with v = 1 - v_gltf).
fn vertex_tangents(md: &hcsmith_core::mesh::MeshData, uvs: &hcsmith_core::mesh::Attribute, nrm: Option<&hcsmith_core::mesh::Attribute>) -> Vec<[f32; 4]> {
    let nv = md.positions().len();
    let mut tu = vec![Vec3::ZERO; nv];
    let mut tv = vec![Vec3::ZERO; nv];
    let mut fnr = vec![Vec3::ZERO; nv];
    for f in 0..md.tri_count() {
        let t = md.tri(f);
        let p = t.map(|v| md.pos(v));
        let uv = t.map(|v| Vec2::new(uvs.row(v)[0], 1.0 - uvs.row(v)[1]));
        let (e1, e2) = (p[1] - p[0], p[2] - p[0]);
        let (d1, d2) = (uv[1] - uv[0], uv[2] - uv[0]);
        let det = d1.x * d2.y - d2.x * d1.y;
        if det.abs() < 1e-20 {
            continue;
        }
        let r = 1.0 / det;
        let su = (e1 * d2.y - e2 * d1.y) * r;
        let sv = (e2 * d1.x - e1 * d2.x) * r;
        let fnrm = e1.cross(e2);
        for &v in &t {
            tu[v] += su;
            tv[v] += sv;
            fnr[v] += fnrm;
        }
    }
    (0..nv)
        .map(|v| {
            let n = nrm.map(|a| a.vec3(v)).unwrap_or(fnr[v]).normalize_or_zero();
            let t = (tu[v] - n * n.dot(tu[v])).normalize_or_zero();
            if t == Vec3::ZERO {
                return [0.0, 0.0, 0.0, 1.0];
            }
            let w = if n.cross(t).dot(tv[v]) < 0.0 { -1.0 } else { 1.0 };
            [t.x, t.y, t.z, w]
        })
        .collect()
}

impl Geometry {
    /// The base colour alpha of triangle `ti` at the barycentric point `b` (factor x COLOR_0 alpha x texture
    /// alpha, texture level 0). 1 for OPAQUE materials.
    pub fn alpha_at(&self, ti: usize, b: Vec3) -> f32 {
        let t = &self.tris[ti];
        let m = &self.materials[t.mat];
        if m.alpha_mode != "MASK" && m.alpha_mode != "BLEND" {
            return 1.0;
        }
        let mut a = m.base.w * (t.col[0].w * b.x + t.col[1].w * b.y + t.col[2].w * b.z);
        if let Some(s) = &m.base_tex {
            let set = s.uv.min(1);
            let uv = t.uv[set][0] * b.x + t.uv[set][1] * b.y + t.uv[set][2] * b.z;
            a *= s.tex.sample(uv, Vec2::ZERO, Vec2::ZERO, 1).w;
        }
        a
    }

    /// True when the surface of triangle `ti` at `b` lets light through for the random value `u` in [0, 1):
    /// MASK: alpha below the cutoff; BLEND: `u >= alpha` (the dithered transparency of EEVEE).
    pub fn transparent_at(&self, ti: usize, b: Vec3, u: f32) -> bool {
        let m = &self.materials[self.tris[ti].mat];
        match m.alpha_mode.as_str() {
            "MASK" => self.alpha_at(ti, b) < m.alpha_cutoff,
            "BLEND" => u >= self.alpha_at(ti, b),
            _ => false,
        }
    }
}
