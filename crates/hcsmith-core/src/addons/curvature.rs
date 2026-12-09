//! `curvature` op (Tissue port): curvature as a vertex attribute. Lane M4b-C owns this file.
//!
//! Port of Tissue 0.3.76 `object.curvature_to_vertex_groups` (`weight_tools.py`). That operator adds a
//! float corner colour attribute of (1, 1, 1, 1), runs Blender `paint.vertex_color_dirt`
//! (`scripts/startup/bl_operators/vertexpaint_dirt.py`, `applyVertexDirt`) with
//! `clean_angle = pi/2 + angle`, `dirt_angle = pi/2 - angle`, `normalize=False`, then
//! `object.vertex_colors_to_vertex_groups(invert)` (value channel: 0.2126 r + 0.7152 g + 0.0722 b) and,
//! with `absolute`, `|0.5 - w| * 2`. The result is the vertex group weight (0.5 = flat, more = convex).
//!
//! The values are computed on the Blender mesh of the glTF import (`topomesh::from_gltf`: Blender vertex,
//! edge and normal order) with the Blender float rules: mathutils float32 vectors, `dot_vn_vn` in
//! double, Python doubles for the angle and the tones, and float32 storage (`array('f')`, colour, weight).
//! The op writes one float per glTF vertex (custom attribute, default `_CURVATURE`). A glTF vertex that
//! no face corner uses gets 1.0 (`vertex_group_assign` weight); a vertex in no face also keeps 1.0.

use crate::armature::amath::py_normalized;
use crate::mesh::Attribute;
use crate::ops::{OpSpec, PType, Registry, opt};
use crate::topomesh::TopoMesh;
use crate::Error;
use serde_json::json;
use std::f64::consts::FRAC_PI_2;
use std::sync::Arc;

/// Settings of `curvature_to_vertex_groups` (Tissue defaults).
#[derive(Clone, Debug)]
pub struct CurvatureOptions {
    pub blur_strength: f32,
    pub blur_iterations: u32,
    /// Radians (Tissue `angle`, default 5 pi / 90 = 10 degrees).
    pub angle: f32,
    pub invert: bool,
    pub absolute: bool,
}

impl Default for CurvatureOptions {
    fn default() -> Self {
        CurvatureOptions { blur_strength: 1.0, blur_iterations: 1, angle: (5.0 * std::f64::consts::PI / 90.0) as f32, invert: false, absolute: false }
    }
}

/// `dot_vn_vn`: float products, double sum from the last item.
fn dot_d(a: [f32; 3], b: [f32; 3]) -> f64 {
    let mut d = 0f64;
    for i in (0..3).rev() {
        d += (a[i] * b[i]) as f64;
    }
    d
}

/// The Tissue curvature weight of each vertex of `m` (Blender vertex order).
pub fn curvature_weights(m: &TopoMesh, o: &CurvatureOptions) -> Vec<f32> {
    let nv = m.positions.len();
    // RNA clamps of the dirt operator: blur_strength [0.01, 1], blur_iterations [0, 40], angles [0, pi].
    let bs = o.blur_strength.clamp(0.01, 1.0) as f64;
    let iters = o.blur_iterations.min(40);
    let angle = o.angle.clamp(0.0, std::f32::consts::FRAC_PI_2) as f64;
    let pi32 = std::f32::consts::PI;
    let clamp_clean = ((FRAC_PI_2 + angle) as f32).clamp(0.0, pi32) as f64;
    let clamp_dirt = ((FRAC_PI_2 - angle) as f32).clamp(0.0, pi32) as f64;
    // Connected vertices in edge order.
    let mut con: Vec<Vec<u32>> = vec![Vec::new(); nv];
    for e in &m.edges {
        con[e[0] as usize].push(e[1]);
        con[e[1] as usize].push(e[0]);
    }
    let normals = m.vertex_normals_blender();
    let mut tone = vec![0f32; nv];
    for i in 0..nv {
        let co = m.positions[i];
        let mut vec = [0f32; 3];
        for &c in &con[i] {
            let p = m.positions[c as usize];
            let d = py_normalized([p[0] - co[0], p[1] - co[1], p[2] - co[2]]);
            vec = [vec[0] + d[0], vec[1] + d[1], vec[2] + d[2]];
        }
        let mut ang = if con[i].is_empty() {
            FRAC_PI_2
        } else {
            let f = 1.0f32 / (con[i].len() as f32);
            vec = [vec[0] * f, vec[1] * f, vec[2] * f];
            dot_d(normals[i], vec).clamp(-1.0, 1.0).acos()
        };
        ang = clamp_dirt.max(ang);
        ang = clamp_clean.min(ang);
        tone[i] = ang as f32;
    }
    for _ in 0..iters {
        let orig = tone.clone();
        for (j, c) in con.iter().enumerate() {
            for &v in c {
                tone[j] = (tone[j] as f64 + bs * orig[v as usize] as f64) as f32;
            }
            tone[j] = (tone[j] as f64 / (c.len() as f64 * bs + 1.0)) as f32;
        }
    }
    let range = clamp_clean - clamp_dirt;
    let range = if range < 0.0001 { 0.0 } else { 1.0 / range };
    // Vertices of face corners get the colour; the others keep the assigned weight 1.0.
    let mut used = vec![false; nv];
    for &v in &m.corner_verts {
        used[v as usize] = true;
    }
    (0..nv)
        .map(|v| {
            let mut w = 1.0f32;
            if used[v] {
                let c = ((tone[v] as f64 - clamp_dirt) * range) as f32 as f64;
                let val = 0.2126 * c + 0.7152 * c + 0.0722 * c;
                w = if o.invert { (1.0 - val) as f32 } else { val as f32 };
            }
            if o.absolute { ((0.5 - w as f64).abs() * 2.0) as f32 } else { w }
        })
        .collect()
}

/// glTF vertex -> Blender vertex of each primitive (`from_gltf` order: primitives with POSITION in order,
/// the used indices sorted). None for a glTF vertex that no index uses.
pub fn gltf_to_blender_verts(prims: &[crate::mesh::MeshData]) -> Vec<Vec<Option<u32>>> {
    let mut base = 0u32;
    let mut out = Vec::new();
    for p in prims {
        let n = p.vertex_count();
        let mut map = vec![None; n];
        if p.attr("POSITION").is_some() {
            let mut uniq = p.indices.clone();
            uniq.sort_unstable();
            uniq.dedup();
            for (k, &u) in uniq.iter().enumerate() {
                if (u as usize) < n {
                    map[u as usize] = Some(base + k as u32);
                }
            }
            base += uniq.len() as u32;
        }
        out.push(map);
    }
    out
}

pub fn register(reg: &mut Registry) {
    reg.add(OpSpec {
        name: "curvature",
        group: "surface",
        doc: "Tissue Curvature (Dirty Vertex Colors) as a float vertex attribute: 0.5 flat, >0.5 convex, <0.5 concave.",
        params: vec![
            opt("objects", PType::StrList, json!("*"), "objects"),
            opt("blur_strength", PType::Num, json!(1.0), "0.01..1"),
            opt("blur_iterations", PType::Int, json!(1), "0..40"),
            opt("angle_deg", PType::Num, json!(10.0), "tone range 90 +- angle"),
            opt("invert", PType::Bool, json!(false), "1 - w"),
            opt("absolute", PType::Bool, json!(false), "|0.5 - w| * 2"),
            opt("attribute", PType::Str, json!("_CURVATURE"), "glTF attribute"),
        ],
        run: Arc::new(|ctx, a| {
            let o = CurvatureOptions {
                blur_strength: a.num("blur_strength") as f32,
                blur_iterations: a.int("blur_iterations").max(0) as u32,
                angle: a.num("angle_deg").to_radians() as f32,
                invert: a.bool("invert"),
                absolute: a.bool("absolute"),
            };
            let name = a.str("attribute");
            if !name.starts_with('_') {
                return Err(Error::msg("attribute: a glTF custom attribute name starts with '_'"));
            }
            let mut res = Vec::new();
            for node in crate::builtin::sel(ctx, a, "objects")? {
                let Some(_) = ctx.scene.node_mesh(node) else { continue };
                let mi = ctx.scene.make_mesh_unique(node)?;
                let (m, _) = crate::topomesh::from_gltf(&ctx.scene, mi)?;
                let w = curvature_weights(&m, &o);
                let mut prims = ctx.scene.read_mesh(mi)?;
                let maps = gltf_to_blender_verts(&prims);
                for (p, map) in prims.iter_mut().zip(&maps) {
                    let d: Vec<f32> = map.iter().map(|b| b.map(|b| w[b as usize]).unwrap_or(1.0)).collect();
                    p.attrs.retain(|x| x.semantic != name);
                    p.attrs.push(Attribute::new(&name, 1, d));
                }
                ctx.scene.write_mesh(mi, &prims)?;
                let (lo, hi) = w.iter().fold((f32::MAX, f32::MIN), |(l, h), &x| (l.min(x), h.max(x)));
                let mean = w.iter().map(|&x| x as f64).sum::<f64>() / w.len().max(1) as f64;
                res.push(json!({"object": ctx.scene.node_name(node), "vertices": w.len(), "min": lo, "max": hi, "mean": crate::ops::round4(mean)}));
            }
            Ok(json!({"attribute": name, "objects": res}))
        }),
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A flat grid: all inner vertices are flat (0.5); a cube: corners convex (> 0.5).
    #[test]
    fn flat_is_half_and_cube_is_convex() {
        let mut verts = Vec::new();
        for y in 0..4 {
            for x in 0..4 {
                verts.push([x as f32, y as f32, 0.0]);
            }
        }
        let mut faces = Vec::new();
        for y in 0..3u32 {
            for x in 0..3u32 {
                let i = y * 4 + x;
                faces.push(vec![i, i + 1, i + 5, i + 4]);
            }
        }
        let m = TopoMesh::from_pydata("g", &verts, &[], &faces).unwrap();
        let w = curvature_weights(&m, &CurvatureOptions { blur_iterations: 0, ..Default::default() });
        for v in [5, 6, 9, 10] {
            assert!((w[v] - 0.5).abs() < 1e-6, "{v}: {}", w[v]);
        }
        let cv = [[-1.0, -1.0, -1.0], [1.0, -1.0, -1.0], [1.0, 1.0, -1.0], [-1.0, 1.0, -1.0], [-1.0, -1.0, 1.0], [1.0, -1.0, 1.0], [1.0, 1.0, 1.0], [-1.0, 1.0, 1.0]];
        let cf = vec![vec![0, 3, 2, 1], vec![4, 5, 6, 7], vec![0, 1, 5, 4], vec![1, 2, 6, 5], vec![2, 3, 7, 6], vec![3, 0, 4, 7]];
        let c = TopoMesh::from_pydata("c", &cv, &[], &cf).unwrap();
        let w = curvature_weights(&c, &CurvatureOptions::default());
        assert!(w.iter().all(|&x| x == 1.0), "{w:?}");
    }
}
