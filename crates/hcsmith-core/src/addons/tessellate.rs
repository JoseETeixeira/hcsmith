//! `tessellate` op (Tissue port): one copy of a component mesh on each face of a base mesh, in the face
//! (u, v) space. Lane M4b-C owns this file.
//!
//! Port of Tissue 0.3.76 `object.tissue_tessellate` / `tissue_update_tessellate` (`tessellate_numpy.py`
//! `tessellate_patch`, `utils.py` `tessellate_prepare_component`, `get_quads`, `np_lerp2`, `calc_thickness`,
//! `calc_verts_area_bmesh`, `reduce_to_quads`, `merge_components`) for the fill mode QUAD with one component
//! object, no generator modifiers and no vertex groups:
//!
//! - faces with more than 4 corners are cut into quads and triangles (`reduce_to_quads`); a triangle is a
//!   quad with two equal corners (`get_quads`);
//! - the component is mapped into its bounds (`BOUNDS`), kept in local units (`LOCAL`) or in world units
//!   (`GLOBAL`); then a bilinear map of x, y over the face corners and an offset of z along the bilinear
//!   vertex normal (`VERTS`) or the face normal (`FACES`); `ADAPTIVE` scales z by the square root of the
//!   mean face area at the corners (divided by the component area in `BOUNDS`);
//! - the result has the component topology, UVs and materials once for each face (Array modifier order);
//! - `merge` welds the boundary vertices like `bmesh.ops.remove_doubles` (`merge_open_edges_only`).
//!
//! Float rules: the component preparation is float32 (mathutils `Vector`, the doubles of Python math are
//! stored back as float32); the patch math is float64 (numpy / numba on `foreach_get` values); the result is
//! stored as float32 (`foreach_set('co')`).

use crate::ops::{OpSpec, PType, Registry, choice, opt, req};
use crate::topomesh::TopoMesh;
use crate::{Error, Result};
use serde_json::json;
use std::sync::Arc;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Bounds,
    Local,
    Global,
}

/// Settings of `tissue_tessellate` that this port has (Tissue defaults).
#[derive(Clone, Debug)]
pub struct TessOptions {
    pub mode: Mode,
    /// `scale_mode` CONSTANT (else ADAPTIVE).
    pub scale_constant: bool,
    /// `normals_mode` FACES (else VERTS).
    pub normals_faces: bool,
    pub zscale: f32,
    pub offset: f32,
    pub use_origin_offset: bool,
    pub rotation_shift: i64,
    pub normals_xyz: [f32; 3],
    pub merge: bool,
    pub merge_thres: f32,
    pub merge_open_edges_only: bool,
}

impl Default for TessOptions {
    fn default() -> Self {
        TessOptions {
            mode: Mode::Bounds,
            scale_constant: false,
            normals_faces: false,
            zscale: 1.0,
            offset: 1.0,
            use_origin_offset: true,
            rotation_shift: 0,
            normals_xyz: [1.0; 3],
            merge: false,
            merge_thres: 0.0001,
            merge_open_edges_only: true,
        }
    }
}

/// `reduce_to_quads`: faces with more than 4 corners become quads (and a last triangle), added after the
/// kept faces like the bmesh face order. Returns None when no face has more than 4 corners.
fn reduce_to_quads(m: &TopoMesh) -> Option<TopoMesh> {
    if (0..m.faces_len()).all(|f| m.face_verts(f).len() <= 4) {
        return None;
    }
    let mut faces: Vec<Vec<u32>> = Vec::new();
    let mut mats: Vec<i32> = Vec::new();
    let mut new_faces: Vec<Vec<u32>> = Vec::new();
    let mut new_mats: Vec<i32> = Vec::new();
    for f in 0..m.faces_len() {
        let mi = *m.material_index.get(f).unwrap_or(&0);
        let mut v: Vec<u32> = m.face_verts(f).to_vec();
        if v.len() <= 4 {
            faces.push(v);
            mats.push(mi);
            continue;
        }
        loop {
            let n = v.len();
            if n < 3 {
                break;
            }
            let fv = if n == 3 {
                let a = v[n - 2];
                let b = v.pop().unwrap();
                let c = v.remove(0);
                vec![a, b, c]
            } else {
                let a = v[n - 2];
                let b = v.pop().unwrap();
                let c = v.remove(0);
                vec![a, b, c, v[0]]
            };
            new_faces.push(fv);
            new_mats.push(mi);
        }
    }
    faces.extend(new_faces);
    mats.extend(new_mats);
    let mut r = TopoMesh::from_pydata(&m.name, &m.positions, &[], &faces).ok()?;
    r.material_index = mats;
    Some(r)
}

/// mathutils `Matrix @ Vector` (4x4 by 3D): float products summed in double, w = 1.
fn mat4_mul_v3(m: &[[f32; 4]; 4], v: [f32; 3]) -> [f32; 3] {
    let v4 = [v[0], v[1], v[2], 1.0];
    let mut r = [0f32; 3];
    for (row, x) in r.iter_mut().enumerate() {
        let mut d = 0f64;
        for (col, &vc) in v4.iter().enumerate() {
            d += (m[col][row] * vc) as f64;
        }
        *x = d as f32;
    }
    r
}

/// `tessellate_prepare_component`: the component vertices in face (u, v, z) space, and the component area.
fn prepare_component(
    c: &TopoMesh,
    world: Option<&[[f32; 4]; 4]>,
    o: &TessOptions,
) -> (Vec<[f32; 3]>, f64) {
    let mut min_c = [0f32; 3];
    let mut max_c = [0f32; 3];
    for (i, p) in c.positions.iter().enumerate() {
        for k in 0..3 {
            if p[k] < min_c[k] || i == 0 {
                min_c[k] = p[k];
            }
            if p[k] > max_c[k] || i == 0 {
                max_c[k] = p[k];
            }
        }
    }
    let bb = [
        max_c[0] - min_c[0],
        max_c[1] - min_c[1],
        max_c[2] - min_c[2],
    ];
    let (offset, zscale) = (o.offset as f64, o.zscale as f64);
    let out = c
        .positions
        .iter()
        .map(|&co| {
            let mut v;
            match o.mode {
                Mode::Bounds => {
                    v = [co[0] - min_c[0], co[1] - min_c[1], co[2] - min_c[2]];
                    if o.use_origin_offset {
                        v[2] = co[2];
                    }
                    v[0] = if bb[0] != 0.0 {
                        (v[0] as f64 / bb[0] as f64) as f32
                    } else {
                        0.5
                    };
                    v[1] = if bb[1] != 0.0 {
                        (v[1] as f64 / bb[1] as f64) as f32
                    } else {
                        0.5
                    };
                    if o.scale_constant {
                        if !o.use_origin_offset {
                            v[2] = if bb[2] != 0.0 {
                                (v[2] as f64 / bb[2] as f64) as f32
                            } else {
                                0.0
                            };
                            v[2] = ((v[2] as f64 - 0.5) + offset * 0.5) as f32;
                        }
                    } else if !o.use_origin_offset {
                        v[2] = (v[2] as f64 + (-0.5 + offset * 0.5) * bb[2] as f64) as f32;
                    }
                }
                Mode::Local => v = co,
                Mode::Global => v = world.map(|m| mat4_mul_v3(m, co)).unwrap_or(co),
            }
            v[2] = (v[2] as f64 * zscale) as f32;
            v
        })
        .collect();
    (out, bb[0] as f64 * bb[1] as f64)
}

/// The Tissue tessellation of `base` with `comp` (both in their object space; `comp_world` is the component
/// world matrix in Blender axes, for `GLOBAL`). Returns the result in the base object space.
pub fn tessellate(
    base: &TopoMesh,
    comp: &TopoMesh,
    comp_world: Option<&[[f32; 4]; 4]>,
    o: &TessOptions,
) -> Result<TopoMesh> {
    let reduced = reduce_to_quads(base);
    let b = reduced.as_ref().unwrap_or(base);
    if b.faces_len() == 0 {
        return Err(Error::msg("the base mesh has no faces"));
    }
    if comp.positions.is_empty() {
        return Err(Error::msg("the component mesh has no vertices"));
    }
    let nv0 = b.positions.len();
    let co0: Vec<[f64; 3]> = b
        .positions
        .iter()
        .map(|p| [p[0] as f64, p[1] as f64, p[2] as f64])
        .collect();
    // Vertex normals (`Mesh.vertex_normals`), then the axis factors and the float64 normalize.
    let mut n0: Vec<[f64; 3]> = b
        .vertex_normals_blender()
        .iter()
        .map(|n| [n[0] as f64, n[1] as f64, n[2] as f64])
        .collect();
    for n in n0.iter_mut() {
        for k in 0..3 {
            if o.normals_xyz[k] < 1.0 {
                n[k] *= o.normals_xyz[k] as f64;
            }
        }
        let mut d = ((n[0] * n[0] + n[1] * n[1]) + n[2] * n[2]).sqrt();
        if d == 0.0 {
            d = 0.00001;
        }
        *n = [n[0] / d, n[1] / d, n[2] / d];
    }
    // Patches (`get_quads`): [[v00, v01], [v10, v11]].
    let shift = o.rotation_shift.rem_euclid(4);
    let patches: Vec<[[u32; 2]; 2]> = (0..b.faces_len())
        .map(|f| {
            let p = b.face_verts(f);
            let mut q = if p.len() == 3 {
                [[p[0], p[2]], [p[1], p[2]]]
            } else {
                [[p[0], p[3]], [p[1], p[2]]]
            };
            if shift == 2 || shift == 3 {
                q = [q[1], q[0]];
            }
            if shift == 1 || shift == 2 {
                q = [[q[0][1], q[0][0]], [q[1][1], q[1][0]]];
            }
            if shift == 1 || shift == 3 {
                q = [[q[0][0], q[1][0]], [q[0][1], q[1][1]]];
            }
            q
        })
        .collect();
    let (uvz, com_area) = prepare_component(comp, comp_world, o);
    // ADAPTIVE: sqrt(mean area of the faces at each vertex / component area).
    let area = if o.scale_constant {
        None
    } else {
        let com_area = if o.mode != Mode::Bounds || com_area == 0.0 {
            1.0
        } else {
            com_area
        };
        let mut sum = vec![0f64; nv0];
        let mut cnt = vec![0u32; nv0];
        for f in 0..b.faces_len() {
            let a = b.face_area_bmesh(f) as f64;
            for &v in b.face_verts(f) {
                sum[v as usize] += a;
                cnt[v as usize] += 1;
            }
        }
        Some(
            (0..nv0)
                .map(|v| {
                    if sum[v] == 0.0 {
                        0.0
                    } else {
                        (sum[v] / cnt[v] as f64 * 1.0 / com_area).sqrt()
                    }
                })
                .collect::<Vec<f64>>(),
        )
    };
    let lerp = |a: f64, b10: f64, c01: f64, d11: f64, x: f64, y: f64| -> f64 {
        let c0 = a + (b10 - a) * x;
        let c1 = c01 + (d11 - c01) * x;
        c0 + (c1 - c0) * y
    };
    let nc = comp.positions.len();
    let mut out_pos: Vec<[f32; 3]> = Vec::with_capacity(patches.len() * nc);
    for (f, q) in patches.iter().enumerate() {
        let (i00, i01, i10, i11) = (
            q[0][0] as usize,
            q[0][1] as usize,
            q[1][0] as usize,
            q[1][1] as usize,
        );
        let fnorm = if o.normals_faces {
            let n = b.face_normal(f);
            Some([n[0] as f64, n[1] as f64, n[2] as f64])
        } else {
            None
        };
        for v in &uvz {
            let (x, y, z) = (v[0] as f64, v[1] as f64, v[2] as f64);
            let mut p = [0f32; 3];
            let a = area
                .as_ref()
                .map(|a| lerp(a[i00], a[i10], a[i01], a[i11], x, y))
                .unwrap_or(1.0);
            for k in 0..3 {
                let c = lerp(co0[i00][k], co0[i10][k], co0[i01][k], co0[i11][k], x, y);
                let n = match fnorm {
                    Some(fnv) => fnv[k],
                    None => lerp(n0[i00][k], n0[i10][k], n0[i01][k], n0[i11][k], x, y),
                };
                p[k] = (c + n * z * a * 1.0) as f32;
            }
            out_pos.push(p);
        }
    }
    // The component once for each patch (Array modifier, no offset), then the new positions.
    let mut c = comp.clone();
    c.skin.clear();
    c.shape_keys.clear();
    c.vertex_groups.clear();
    c.dverts.clear();
    c.vertex_normals = None;
    let mut r = TopoMesh::new(&format!("{}_{}", base.name, comp.name));
    for _ in 0..patches.len() {
        r.append_raw(&c);
    }
    r.materials = comp.materials.clone();
    r.positions = out_pos;
    if o.merge {
        let ef = r.edge_face_counts();
        let mut is_b = vec![false; r.positions.len()];
        let mut has_face_edge = vec![false; r.positions.len()];
        let mut has_edge = vec![false; r.positions.len()];
        for (e, &cnt) in r.edges.iter().zip(&ef) {
            for &v in e {
                has_edge[v as usize] = true;
                if cnt == 1 {
                    is_b[v as usize] = true;
                }
                if cnt > 0 {
                    has_face_edge[v as usize] = true;
                }
            }
        }
        let verts: Vec<u32> = (0..r.positions.len() as u32)
            .filter(|&v| {
                !o.merge_open_edges_only
                    || is_b[v as usize]
                    || (has_edge[v as usize] && !has_face_edge[v as usize])
            })
            .collect();
        r.remove_doubles_in(&verts, o.merge_thres);
    }
    Ok(r)
}

/// The Blender mesh of a node: the source topology of an import (OBJ, PLY quads) while the glTF mesh did not
/// change, else the glTF import.
fn node_topo(scene: &crate::scene::Scene, node: usize) -> Result<TopoMesh> {
    let mi = scene
        .node_mesh(node)
        .ok_or_else(|| Error::msg(format!("{:?} has no mesh", scene.node_name(node))))?;
    let mut m = match scene.source_mesh(mi) {
        Some(m) => m.clone(),
        None => crate::topomesh::from_gltf(scene, mi)?.0,
    };
    m.name = scene.node_name(node);
    Ok(m)
}

pub fn register(reg: &mut Registry) {
    reg.add(OpSpec {
        name: "tessellate",
        group: "surface",
        doc: "Tissue Tessellate (fill QUAD): a copy of `component` on each face of `object`, in face (u,v) space; z along the normals. \
              New object at the object transform, with the component UVs and materials. Quads from .obj/.ply loads stay quads; glTF faces are triangles.",
        params: vec![
            req("object", PType::Str, "base"),
            req("component", PType::Str, "component"),
            opt("name", PType::Str, json!(""), "default <object>_Tessellation"),
            choice("mode", Some("BOUNDS"), &["BOUNDS", "LOCAL", "GLOBAL"], "component XY: bounds to 0..1, or units"),
            choice("scale_mode", Some("ADAPTIVE"), &["ADAPTIVE", "CONSTANT"], "z by face size, or not"),
            choice("normals_mode", Some("VERTS"), &["VERTS", "FACES"], "z direction"),
            opt("zscale", PType::Num, json!(1.0), "z factor"),
            opt("offset", PType::Num, json!(1.0), "-1..1 (use_origin_offset false)"),
            opt("use_origin_offset", PType::Bool, json!(true), "keep component z"),
            opt("rotation_shift", PType::Int, json!(0), "quarter turns"),
            opt("normals_xyz", PType::Vec3, json!([1.0, 1.0, 1.0]), "normal axis factors"),
            opt("merge", PType::Bool, json!(false), "weld"),
            opt("merge_thres", PType::Num, json!(0.0001), "weld distance"),
            opt("merge_open_edges_only", PType::Bool, json!(true), "weld only open edges"),
        ],
        run: Arc::new(|ctx, a| {
            let bn = ctx.scene.find_object(&a.str("object"))?;
            let cn = ctx.scene.find_object(&a.str("component"))?;
            let mode = match a.str("mode").as_str() {
                "LOCAL" => Mode::Local,
                "GLOBAL" => Mode::Global,
                _ => Mode::Bounds,
            };
            let nx = a.vec3("normals_xyz");
            let o = TessOptions {
                mode,
                scale_constant: a.str("scale_mode") == "CONSTANT",
                normals_faces: a.str("normals_mode") == "FACES",
                zscale: a.num("zscale") as f32,
                offset: a.num("offset") as f32,
                use_origin_offset: a.bool("use_origin_offset"),
                rotation_shift: a.int("rotation_shift"),
                normals_xyz: [nx.x as f32, nx.y as f32, nx.z as f32],
                merge: a.bool("merge"),
                merge_thres: a.num("merge_thres") as f32,
                merge_open_edges_only: a.bool("merge_open_edges_only"),
            };
            let base = node_topo(&ctx.scene, bn)?;
            let comp = node_topo(&ctx.scene, cn)?;
            let worlds = ctx.scene.world_matrices();
            // Component world matrix in Blender axes: G2Z * W * Z2G.
            let z2g = crate::scene::axes::zup_to_gltf_matrix();
            let wb = z2g.inverse() * worlds[cn] * z2g;
            let wcols = wb.to_cols_array_2d();
            let world: [[f32; 4]; 4] = std::array::from_fn(|c| std::array::from_fn(|r| wcols[c][r] as f32));
            let r = tessellate(&base, &comp, Some(&world), &o)?;
            let name = a.opt_str("name").filter(|s| !s.is_empty()).unwrap_or_else(|| format!("{}_Tessellation", ctx.scene.node_name(bn)));
            let name = ctx.scene.unique_node_name(&name);
            let prims = crate::topomesh::to_gltf(&r, &crate::topomesh::ExportOptions { colors: true, ..Default::default() });
            let ni = ctx.scene.add_object(&name, &prims)?;
            // Same world transform as the base object.
            let m = worlds[bn].to_cols_array();
            ctx.scene.array_mut("nodes")[ni]["matrix"] = json!(m.to_vec());
            let mi = ctx.scene.node_mesh(ni).unwrap_or(0);
            let k = ctx.scene.mesh_key(mi);
            ctx.scene.import_cache.meshes.push((k, r.clone()));
            Ok(json!({"object": name, "patches": base_faces(&base), "vertices": r.positions.len(), "faces": r.faces_len()}))
        }),
    });
}

/// Number of patches (faces after `reduce_to_quads`).
fn base_faces(m: &TopoMesh) -> usize {
    reduce_to_quads(m)
        .map(|r| r.faces_len())
        .unwrap_or(m.faces_len())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A flat 2x1 quad base and a unit-cube component: each copy fills its face, z = component z.
    #[test]
    fn cube_on_flat_quads() {
        let base = TopoMesh::from_pydata(
            "b",
            &[
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [2.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [1.0, 1.0, 0.0],
                [2.0, 1.0, 0.0],
            ],
            &[],
            &[vec![0, 1, 4, 3], vec![1, 2, 5, 4]],
        )
        .unwrap();
        let cv = [
            [-1.0, -1.0, 0.0],
            [1.0, -1.0, 0.0],
            [1.0, 1.0, 0.0],
            [-1.0, 1.0, 0.0],
            [-1.0, -1.0, 0.5],
            [1.0, -1.0, 0.5],
            [1.0, 1.0, 0.5],
            [-1.0, 1.0, 0.5],
        ];
        let cf = vec![
            vec![0, 3, 2, 1],
            vec![4, 5, 6, 7],
            vec![0, 1, 5, 4],
            vec![1, 2, 6, 5],
            vec![2, 3, 7, 6],
            vec![3, 0, 4, 7],
        ];
        let comp = TopoMesh::from_pydata("c", &cv, &[], &cf).unwrap();
        let r = tessellate(&base, &comp, None, &TessOptions::default()).unwrap();
        assert_eq!(r.positions.len(), 16);
        assert_eq!(r.faces_len(), 12);
        // Copy 1 (second face): x in 1..2; z = 0.5 * sqrt(area 1 / component area 4) = 0.25.
        assert_eq!(r.positions[8 + 6], [2.0, 1.0, 0.25]);
        assert_eq!(r.positions[0], [0.0, 0.0, 0.0]);
    }

    /// Tissue keeps the shading of the component (`bool_smooth` off): each copy gets the component
    /// `sharp_face` flags, whatever the base shading; flat faces get one normal on all corners.
    #[test]
    fn shading_from_component() {
        let mut base = TopoMesh::from_pydata(
            "b",
            &[
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [2.0, 0.0, 0.3],
                [0.0, 1.0, 0.0],
                [1.0, 1.0, 0.2],
                [2.0, 1.0, 0.0],
            ],
            &[],
            &[vec![0, 1, 4, 3], vec![1, 2, 5, 4]],
        )
        .unwrap();
        base.sharp_face = vec![false, false];
        let cv = [
            [-1.0, -1.0, 0.0],
            [1.0, -1.0, 0.0],
            [1.0, 1.0, 0.0],
            [-1.0, 1.0, 0.0],
            [-1.0, -1.0, 0.5],
            [1.0, -1.0, 0.5],
            [1.0, 1.0, 0.5],
            [-1.0, 1.0, 0.5],
        ];
        let cf = vec![
            vec![0, 3, 2, 1],
            vec![4, 5, 6, 7],
            vec![0, 1, 5, 4],
            vec![1, 2, 6, 5],
            vec![2, 3, 7, 6],
            vec![3, 0, 4, 7],
        ];
        let mut comp = TopoMesh::from_pydata("c", &cv, &[], &cf).unwrap();
        comp.sharp_face = vec![true, true, false, true, false, true];
        let r = tessellate(&base, &comp, None, &TessOptions::default()).unwrap();
        let want: Vec<bool> = comp
            .sharp_face
            .iter()
            .chain(comp.sharp_face.iter())
            .copied()
            .collect();
        assert_eq!(r.sharp_face, want);
        assert!(r.custom_normals.is_none());
        let cn = r.corner_normals();
        for f in 0..r.faces_len() {
            if !r.sharp_face[f] {
                continue;
            }
            let (s, e) = (r.face_offsets[f] as usize, r.face_offsets[f + 1] as usize);
            for c in s + 1..e {
                assert_eq!(cn[c], cn[s], "flat face {f}: corner {c}");
            }
        }
    }
}
