//! DATA_TRANSFER modifier (lane MS-D): the custom normals and the UV maps of the face corners, with
//! the corner mappings `POLYINTERP_NEAREST` and `NEAREST_POLYNOR`, and `use_max_distance`.
//!
//! Port of Blender 5.2.0 (GPL-2.0-or-later):
//! - `MOD_datatransfer.cc` `modify_mesh` (the space transform of the two objects),
//! - `data_transfer.cc` `BKE_object_data_transfer_ex` (the corner part) and
//!   `data_transfer_dtdata_type_postprocess` (`DT_TYPE_LNOR`),
//! - `mesh_remap.cc` `BKE_mesh_remap_calc_loops_from_mesh` (mode
//!   `MREMAP_MODE_LOOP_POLYINTERP_NEAREST` and `MREMAP_MODE_LOOP_NEAREST_POLYNOR`, UV islands from
//!   seams, `islands_precision` 0 as the modifier gives) and `mesh_remap_interp_face_data_get`,
//! - `mesh_mapping.cc` `mesh_calc_islands_loop_face_uv` (the UV islands),
//! - `customdata.cc` `CustomData_data_transfer`, `customdata_data_transfer_interp_normal_normals`,
//!   `layerInterp_normal`, `layerCopyValue_normal`, `layerInterp_propfloat2` and
//!   `layerCopyValue_propfloat2` (mix mode `REPLACE`),
//! - `math_geom.cc` `interp_weights_poly_v3`, `BLI_space_transform_*`,
//! - `mesh_normals.cc` `Mesh::face_normals` and `mix_normals_corner_to_face`: NEAREST_POLYNOR
//!   compares face normals, and a mesh with a `custom_normal` attribute gives
//!   `normalize(sum of its corner normals)` as the face normal, not the true face normal.
//!
//! The nearest search uses the port of `BLI_kdopbvh.cc` with the tree of
//! `Mesh::bvh_corner_tris` or `Mesh::bvh_verts` (tree type 2, axis 6, epsilon 0), so ties give the
//! Blender element.

use crate::armature::amath::{cross3, dot3, invert_m4, len3, mul_m4, mul_m4_v3, mul_mat3_m4_v3, normalize3, sub3, V3};
use crate::bmath::M4;
use crate::kdopbvh::{closest_on_tri_to_point_v3, len_squared_v3v3, KdopBvh, Nearest};
use crate::topomesh::TopoMesh;

/// `SpaceTransform` (`BLI_space_transform_from_matrices(local, target)`).
#[derive(Clone, Copy, Debug)]
pub struct SpaceTransform {
    pub local2target: M4,
    pub target2local: M4,
}

impl SpaceTransform {
    /// `BLI_SPACE_TRANSFORM_SETUP(data, local, target)` with the world matrices (column major).
    pub fn from_matrices(local: &M4, target: &M4) -> SpaceTransform {
        let itarget = invert_m4(target).0;
        let local2target = mul_m4(&itarget, local);
        let target2local = invert_m4(&local2target).0;
        SpaceTransform { local2target, target2local }
    }
}

/// The source mesh: positions, face offsets (faces + 1 items), corner vertices, the corner
/// normals (`Mesh::corner_normals`, custom normals included) for CUSTOM_NORMAL, the UV maps for UV.
pub struct Source<'a> {
    pub positions: &'a [V3],
    pub face_offsets: &'a [u32],
    pub corner_verts: &'a [u32],
    pub corner_normals: Option<&'a [V3]>,
    /// The source has a `custom_normal` attribute: then `Mesh::face_normals` (Blender 5.2) mixes
    /// `corner_normals` to the faces (`mix_normals_corner_to_face`). NEAREST_POLYNOR uses these
    /// face normals, so `corner_normals` must then be given.
    pub custom_normals: bool,
    /// (name, one UV per corner) in the attribute order of the source.
    pub uv_layers: &'a [(String, Vec<[f32; 2]>)],
    /// The source edges with `uv_seam` (vertex pairs). Some (also empty): the corner map uses UV
    /// islands (`BKE_mesh_calc_islands_loop_face_edgeseam`), as for the type UV alone.
    pub seams: Option<&'a [[u32; 2]]>,
}

/// `loop_mapping` of the modifier.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum LoopMapping {
    /// `MREMAP_MODE_LOOP_POLYINTERP_NEAREST`: the nearest face, mean value weights of its corners.
    PolyinterpNearest,
    /// `MREMAP_MODE_LOOP_NEAREST_POLYNOR`: the nearest vertex, the corner of its face with the best normal.
    NearestPolynor,
}

/// The settings of the modifier that the corner transfer reads.
pub struct Settings {
    /// `map_max_distance` when `use_max_distance`, else `FLT_MAX`.
    pub max_distance: f32,
    /// `use_object_transform`: the transform from the destination object to the source object.
    pub space_transform: Option<SpaceTransform>,
    pub loop_mapping: LoopMapping,
}

/// `interp_weights_poly_v3` (mean value weights, float32).
pub fn interp_weights_poly_v3(v: &[V3], co: V3) -> Vec<f32> {
    let n = v.len();
    let mut w = vec![0f32; n];
    let mut max_value = 0f32;
    for p in v {
        for k in 0..3 {
            let d = (p[k] - co[k]).abs();
            // max_ff(a, b) = (a > b) ? a : b
            max_value = if max_value > d { max_value } else { d };
        }
    }
    let eps = 16.0f32 * f32::EPSILON * max_value;
    let eps_sq = eps * eps;
    // DIR_V3_SET: sub_v3_v3v3, len_v3.
    let dir = |a: V3| {
        let d = sub3(a, co);
        (d, len3(d))
    };
    // mean_value_half_tan_v3
    let half_tan = |c: &(V3, f32), nx: &(V3, f32)| -> f32 {
        let area = len3(cross3(c.0, nx.0));
        if area != 0.0 {
            let dot = dot3(c.0, nx.0);
            let len = c.1 * nx.1;
            let r = (len - dot) / area;
            if r.is_finite() {
                return r;
            }
        }
        0.0
    };
    // dist_squared_to_line_segment_v3 (closest_to_line_segment_v3 -> closest_to_ray_v3).
    let dist_sq_seg = |p: V3, l1: V3, l2: V3| -> f32 {
        let u = sub3(l2, l1);
        let closest = if u == [0.0; 3] {
            l1
        } else {
            let h = sub3(p, l1);
            let lambda = dot3(u, h) / dot3(u, u);
            if lambda <= 0.0 {
                l1
            } else if lambda >= 1.0 {
                l2
            } else {
                [l1[0] + u[0] * lambda, l1[1] + u[1] * lambda, l1[2] + u[2] * lambda]
            }
        };
        let d = sub3(closest, p);
        dot3(d, d)
    };
    let mut i_curr = n - 1;
    let mut i_next = 0usize;
    let mut d_curr = dir(v[(n + n - 2) % n]);
    let mut d_next = dir(v[i_curr]);
    let mut ht_prev = half_tan(&d_curr, &d_next);
    let mut totweight = 0f32;
    let mut ix_flag = 0;
    while i_next < n {
        if d_next.1 < eps {
            ix_flag = 1; // IS_POINT_IX
            break;
        }
        if dist_sq_seg(co, v[i_curr], v[i_next]) < eps_sq {
            ix_flag = 2; // IS_SEGMENT_IX
            break;
        }
        d_curr = d_next;
        d_next = dir(v[i_next]);
        let ht = half_tan(&d_curr, &d_next);
        w[i_curr] = (ht_prev + ht) / d_curr.1;
        totweight += w[i_curr];
        i_curr = i_next;
        i_next += 1;
        ht_prev = ht;
    }
    if ix_flag != 0 {
        w.iter_mut().for_each(|x| *x = 0.0);
        if ix_flag == 1 {
            w[i_curr] = 1.0;
        } else {
            // line_point_factor_v3 (epsilon 0, fallback 0), CLAMP 0..1.
            let (l1, l2) = (v[i_curr], v[i_next]);
            let u = sub3(l2, l1);
            let h = sub3(co, l1);
            let dot = dot3(u, u);
            let fac = if dot > 0.0 { dot3(u, h) / dot } else { 0.0 };
            let fac = fac.clamp(0.0, 1.0);
            w[i_curr] = 1.0 - fac;
            w[i_next] = fac;
        }
    } else if totweight != 0.0 {
        for x in w.iter_mut() {
            *x /= totweight;
        }
    }
    w
}

/// `interp_v3_v3v3_slerp_safe(target, a, b, t)` (`interp_dot_slerp`, `ortho_v3_v3`).
fn slerp_safe(a: V3, b: V3, t: f32) -> V3 {
    fn slerp(a: V3, b: V3, t: f32) -> Option<V3> {
        let cosom = dot3(a, b);
        if cosom < -1.0 + f32::EPSILON {
            return None;
        }
        let (w0, w1) = if cosom.abs() < 1.0 - 1e-4 {
            let omega = cosom.acos();
            let sinom = omega.sin();
            (((1.0 - t) * omega).sin() / sinom, (t * omega).sin() / sinom)
        } else {
            (1.0 - t, t)
        };
        Some([w0 * a[0] + w1 * b[0], w0 * a[1] + w1 * b[1], w0 * a[2] + w1 * b[2]])
    }
    if let Some(r) = slerp(a, b, t) {
        return r;
    }
    // ortho_v3_v3 (axis_dominant_v3_single), then normalize_v3.
    let axis = crate::kdopbvh::axis_dominant_v3_single(&a);
    let o = match axis {
        0 => [-a[1] - a[2], a[0], a[0]],
        1 => [a[1], -a[0] - a[2], a[1]],
        _ => [a[2], a[2], -a[0] - a[1]],
    };
    let o = normalize3(o).0;
    if t < 0.5 {
        slerp(a, o, t * 2.0).unwrap_or(a)
    } else {
        slerp(o, b, (t - 0.5) * 2.0).unwrap_or(b)
    }
}

/// One item of `MeshPairRemap`: the source corners and their weights (empty: no source).
struct RemapItem {
    indices: Vec<u32>,
    weights: Vec<f32>,
}

/// The UV islands of the source (`BKE_mesh_calc_islands_loop_face_edgeseam`,
/// `face_edge_loop_islands_calc`): the faces that share an edge without a seam are in one island.
/// Islands are in the order of their first face; the faces of an island are in index order.
fn source_islands(sm: &TopoMesh, seam_edges: &[[u32; 2]]) -> Vec<Vec<u32>> {
    let nf = sm.faces_len();
    let ne = sm.edges.len();
    let key = |e: [u32; 2]| if e[0] < e[1] { e } else { [e[1], e[0]] };
    let seam_set: std::collections::HashSet<[u32; 2]> = seam_edges.iter().map(|&e| key(e)).collect();
    let seams: Vec<bool> = sm.edges.iter().map(|&e| seam_set.contains(&key(e))).collect();
    let mut edge_faces: Vec<Vec<u32>> = vec![Vec::new(); ne];
    for f in 0..nf {
        for c in sm.face(f) {
            edge_faces[sm.corner_edges[c] as usize].push(f as u32);
        }
    }
    let mut group = vec![0usize; nf];
    let mut islands: Vec<Vec<u32>> = Vec::new();
    for seed in 0..nf {
        if group[seed] != 0 {
            continue;
        }
        islands.push(Vec::new());
        let id = islands.len();
        group[seed] = id;
        let mut stack = vec![seed];
        let mut k = 0;
        while k < stack.len() {
            let f = stack[k];
            k += 1;
            for c in sm.face(f) {
                let e = sm.corner_edges[c] as usize;
                if seams[e] {
                    continue;
                }
                for &g in &edge_faces[e] {
                    if group[g as usize] == 0 {
                        group[g as usize] = id;
                        stack.push(g as usize);
                    }
                }
            }
        }
    }
    for (f, &g) in group.iter().enumerate() {
        islands[g - 1].push(f as u32);
    }
    islands
}

/// `mix_normals_corner_to_face` (`mesh_normals.cc`): per face, `math::normalize` of the sum of
/// its corner normals (summed in corner order from zero; a zero vector for a tiny sum).
fn mix_normals_corner_to_face(face_offsets: &[u32], corner_normals: &[V3]) -> Vec<V3> {
    face_offsets
        .windows(2)
        .map(|w| {
            let mut sum = [0f32; 3];
            for n in &corner_normals[w[0] as usize..w[1] as usize] {
                sum = [sum[0] + n[0], sum[1] + n[1], sum[2] + n[2]];
            }
            let len_sq = sum[0] * sum[0] + sum[1] * sum[1] + sum[2] * sum[2];
            if len_sq > 1.0e-35 {
                let len = len_sq.sqrt();
                [sum[0] / len, sum[1] / len, sum[2] / len]
            } else {
                [0.0; 3]
            }
        })
        .collect()
}

/// One result of `IslandResult`: (factor, source index, hit distance, hit point).
type IslandResult = (f32, i32, f32, V3);

/// `BKE_mesh_remap_calc_loops_from_mesh` (islands precision 0, so no A* step) for the modes
/// `MREMAP_MODE_LOOP_POLYINTERP_NEAREST` and `MREMAP_MODE_LOOP_NEAREST_POLYNOR`.
fn remap_loops(dst: &TopoMesh, src: &Source, sm: &TopoMesh, src_tris: &[[u32; 3]], src_tri_faces: &[u32], st: &Settings) -> Vec<RemapItem> {
    let max_dist_sq = st.max_distance * st.max_distance;
    let from_vert = st.loop_mapping == LoopMapping::NearestPolynor;
    let nf_src = src.face_offsets.len() - 1;
    // Islands (one tree each) or one tree of all elements.
    let islands: Option<Vec<Vec<u32>>> = src.seams.map(|seams| source_islands(sm, seams));
    let mut loop_island = vec![0usize; src.corner_verts.len()];
    if let Some(isl) = &islands {
        for (t, fs) in isl.iter().enumerate() {
            for &f in fs {
                for c in src.face_offsets[f as usize]..src.face_offsets[f as usize + 1] {
                    loop_island[c as usize] = t;
                }
            }
        }
    }
    let tri_co = |t: usize| -> [V3; 3] { std::array::from_fn(|k| src.positions[src.corner_verts[src_tris[t][k] as usize] as usize]) };
    let mut tri_range = vec![(0usize, 0usize); nf_src];
    for (t, &f) in src_tri_faces.iter().enumerate() {
        let r = &mut tri_range[f as usize];
        if r.1 == 0 {
            r.0 = t;
        }
        r.1 = t + 1;
    }
    let tree_faces: Vec<Vec<u32>> = match &islands {
        Some(isl) => isl.clone(),
        None => vec![(0..nf_src as u32).collect()],
    };
    // bvhtree_new_common: no tree for 0 elements.
    let trees: Vec<Option<KdopBvh>> = tree_faces
        .iter()
        .map(|fs| {
            if from_vert {
                // Mesh::bvh_verts or bvhtree_from_mesh_verts_ex (the vertices of the island faces).
                let mut active = vec![islands.is_none(); src.positions.len()];
                if islands.is_some() {
                    for &f in fs {
                        for c in src.face_offsets[f as usize]..src.face_offsets[f as usize + 1] {
                            active[src.corner_verts[c as usize] as usize] = true;
                        }
                    }
                }
                let n = active.iter().filter(|&&x| x).count();
                (n > 0).then(|| {
                    let mut tree = KdopBvh::new(n, 0.0, 2, 6);
                    for (v, _) in active.iter().enumerate().filter(|x| *x.1) {
                        tree.insert(v as i32, &[src.positions[v]]);
                    }
                    tree.balance();
                    tree
                })
            } else {
                // Mesh::bvh_corner_tris or bvhtree_from_mesh_corner_tris_ex (the triangles of the faces).
                let n: usize = fs.iter().map(|&f| tri_range[f as usize].1 - tri_range[f as usize].0).sum();
                (n > 0).then(|| {
                    let mut tree = KdopBvh::new(n, 0.0, 2, 6);
                    for &f in fs {
                        let (a, b) = tri_range[f as usize];
                        for t in a..b {
                            tree.insert(t as i32, &tri_co(t));
                        }
                    }
                    tree.balance();
                    tree
                })
            }
        })
        .collect();
    let (face_normals_src, face_cents_src): (Vec<V3>, Vec<V3>) = if from_vert {
        let fnor = match (src.custom_normals, src.corner_normals) {
            (true, Some(cn)) => mix_normals_corner_to_face(src.face_offsets, cn),
            _ => (0..nf_src).map(|f| sm.face_normal_true(f)).collect(),
        };
        (fnor, (0..nf_src).map(|f| sm.face_center_calc(f)).collect())
    } else {
        (Vec::new(), Vec::new())
    };
    let mut vert_faces_src: Vec<Vec<u32>> = Vec::new();
    if from_vert {
        // build_vert_to_face_map: the faces of each vertex in index order.
        vert_faces_src = vec![Vec::new(); src.positions.len()];
        for f in 0..nf_src {
            for c in src.face_offsets[f]..src.face_offsets[f + 1] {
                vert_faces_src[src.corner_verts[c as usize] as usize].push(f as u32);
            }
        }
    }
    let to_tree = |co: V3| -> V3 {
        match &st.space_transform {
            Some(sp) => mul_m4_v3(&sp.local2target, co),
            None => co,
        }
    };
    // mesh_remap_bvhtree_query_nearest with nearest.index = -1: (index, dist_sq, co) of a hit.
    let query = |tree: &Option<KdopBvh>, co: V3| -> Option<(i32, f32, V3)> {
        let tree = tree.as_ref()?;
        let mut nearest = Nearest { index: -1, co: [0.0; 3], no: [0.0; 3], dist_sq: max_dist_sq };
        if from_vert {
            // No leaf callback: the nearest point of the leaf box (the vertex inflated by FLT_EPSILON).
            tree.find_nearest_bv(co, &mut nearest);
        } else {
            tree.find_nearest(co, &mut nearest, |index, co, nearest| {
                // mesh_corner_tris_nearest_point
                let v = tri_co(index as usize);
                let tmp = closest_on_tri_to_point_v3(co, &v[0], &v[1], &v[2]);
                let dist_sq = len_squared_v3v3(co, &tmp);
                if dist_sq < nearest.dist_sq {
                    nearest.index = index;
                    nearest.dist_sq = dist_sq;
                    nearest.co = tmp;
                }
            });
        }
        (nearest.index != -1 && nearest.dist_sq <= max_dist_sq).then_some((nearest.index, nearest.dist_sq, nearest.co))
    };
    // Mesh::face_normals of the destination: the mixed corner normals with custom normals.
    let face_normals_dst: Vec<V3> = if from_vert && dst.custom_normals.is_some() {
        mix_normals_corner_to_face(&dst.face_offsets, &dst.corner_normals())
    } else {
        Vec::new()
    };
    let mut out: Vec<RemapItem> = Vec::with_capacity(dst.corner_verts.len());
    let mut res: Vec<Vec<IslandResult>> = vec![Vec::new(); trees.len()];
    for f in 0..dst.faces_len() {
        let face = dst.face(f);
        let mut pnor_dst = [0f32; 3];
        let mut pcent_dst: Option<V3> = None;
        if from_vert {
            pnor_dst = if face_normals_dst.is_empty() { dst.face_normal_true(f) } else { face_normals_dst[f] };
            if let Some(sp) = &st.space_transform {
                // BLI_space_transform_apply_normal
                pnor_dst = normalize3(mul_mat3_m4_v3(&sp.local2target, pnor_dst)).0;
            }
        }
        for (t, tree) in trees.iter().enumerate() {
            res[t].clear();
            for c in face.clone() {
                let co = to_tree(dst.positions[dst.corner_verts[c] as usize]);
                let Some((index, dist_sq, hit_co)) = query(tree, co) else {
                    res[t].push((0.0, -1, f32::MAX, [0.0; 3]));
                    continue;
                };
                let mut hit_dist = dist_sq.sqrt();
                if !from_vert {
                    let factor = if hit_dist != 0.0 { 1.0 / hit_dist } else { 1e18 };
                    res[t].push((factor, src_tri_faces[index as usize] as i32, hit_dist, hit_co));
                    continue;
                }
                // MREMAP_MODE_LOOP_NEAREST_POLYNOR: the face of the nearest vertex with the best normal.
                let mut best_nor_dot = -2.0f32;
                let mut best_sqdist_fallback = f32::MAX;
                let mut best_index_src: i32 = -1;
                for &p in &vert_faces_src[index as usize] {
                    let dot = dot3(face_normals_src[p as usize], pnor_dst);
                    let lidx = src.face_offsets[p as usize] as usize;
                    if islands.is_some() && loop_island[lidx] != t {
                        continue;
                    }
                    if dot > best_nor_dot - 1e-6 {
                        let pc = *pcent_dst.get_or_insert_with(|| dst.face_center_calc(f));
                        let sqdist = len_squared_v3v3(&pc, &face_cents_src[p as usize]);
                        if dot > best_nor_dot + 1e-6 || sqdist < best_sqdist_fallback {
                            best_nor_dot = dot;
                            best_sqdist_fallback = sqdist;
                            best_index_src = p as i32;
                        }
                    }
                }
                if best_index_src == -1 {
                    best_nor_dot = -1.0;
                    hit_dist = f32::MAX;
                } else {
                    // The corner of the face at the nearest vertex.
                    let p = best_index_src as usize;
                    for c in src.face_offsets[p]..src.face_offsets[p + 1] {
                        if src.corner_verts[c as usize] as i32 == index {
                            best_index_src = c as i32;
                            break;
                        }
                    }
                }
                best_nor_dot = (best_nor_dot + 1.0) * 0.5;
                let factor = if hit_dist != 0.0 { best_nor_dot / hit_dist } else { 1e18 };
                res[t].push((factor, best_index_src, hit_dist, [0.0; 3]));
            }
        }
        // The best island: the largest mean factor (above 0).
        let mut best_island_fac = 0f32;
        let mut best_island: i32 = -1;
        for (t, r) in res.iter().enumerate() {
            let mut island_fac = 0f32;
            for x in r {
                island_fac += x.0;
            }
            island_fac /= face.len() as f32;
            if island_fac > best_island_fac {
                best_island_fac = island_fac;
                best_island = t as i32;
            }
        }
        for k in 0..face.len() {
            let none = || RemapItem { indices: Vec::new(), weights: Vec::new() };
            if best_island < 0 {
                out.push(none());
                continue;
            }
            let r = res[best_island as usize][k];
            if r.1 < 0 {
                out.push(none());
            } else if from_vert {
                out.push(RemapItem { indices: vec![r.1 as u32], weights: vec![1.0] });
            } else {
                // mesh_remap_interp_face_data_get(use_loops, do_weights)
                let p = r.1 as usize;
                let (s, e) = (src.face_offsets[p] as usize, src.face_offsets[p + 1] as usize);
                let vcos: Vec<V3> = (s..e).map(|c| src.positions[src.corner_verts[c] as usize]).collect();
                out.push(RemapItem { indices: (s as u32..e as u32).collect(), weights: interp_weights_poly_v3(&vcos, r.3) });
            }
        }
    }
    out
}

/// The corner data transfer of the modifier (`BKE_object_data_transfer_ex`, corner part):
/// custom normals and UV maps. `(false, _)`: no change (Blender reports the error text in the
/// second value, on the modifier).
pub fn transfer_loops(dst: &mut TopoMesh, src: &Source, st: &Settings) -> (bool, Option<String>) {
    let nc_src = src.corner_verts.len();
    if dst.corner_verts.is_empty() || nc_src == 0 {
        return (false, Some("Source or destination meshes do not have any faces, cannot transfer corner data".into()));
    }
    // Source corner_tris (the same tessellation as Mesh::corner_tris).
    let faces: Vec<Vec<u32>> = src.face_offsets.windows(2).map(|w| src.corner_verts[w[0] as usize..w[1] as usize].to_vec()).collect();
    let sm = match TopoMesh::from_pydata("src", src.positions, &[], &faces) {
        Ok(m) => m,
        Err(e) => return (false, Some(e.to_string())),
    };
    let (tris, tri_faces) = sm.loop_triangles();
    // One corner map for all types: the first type (DT_TYPE_LNOR before DT_TYPE_UV) gives the
    // island callback (`seams` is Some for UV alone).
    let map = remap_loops(dst, src, &sm, &tris, &tri_faces, st);
    let mut changed = false;
    // DT_TYPE_UV: all source float2 corner layers to the destination layers of the same name
    // (DT_LAYERS_ALL_SRC, DT_LAYERS_NAME_DST; the modifier calls BKE_object_data_transfer_ex with
    // use_create false, so a missing destination layer is skipped), layerInterp_propfloat2, then
    // layerCopyValue_propfloat2 with mix factor 1.
    for (name, data) in src.uv_layers {
        let Some(li) = dst.uv_layers.iter().position(|l| &l.name == name) else { continue };
        changed = true;
        let layer = &mut dst.uv_layers[li].data;
        for (i, it) in map.iter().enumerate() {
            if it.indices.is_empty() {
                continue;
            }
            let mut r = [0f32; 2];
            for (k, &s) in it.indices.iter().enumerate() {
                let u = data[s as usize];
                let w = it.weights[k];
                r = [r[0] + u[0] * w, r[1] + u[1] * w];
            }
            layer[i] = r;
        }
    }
    if let Some(corner_normals) = src.corner_normals {
        // CD_NORMAL layer (CD_SET_DEFAULT: zeros), then CustomData_data_transfer.
        let mut lnors = vec![[0f32; 3]; dst.corner_verts.len()];
        for (i, it) in map.iter().enumerate() {
            if it.indices.is_empty() {
                continue;
            }
            // layerInterp_normal: madd_v3_v3fl in source order, normalize_v3_v3.
            let mut no = [0f32; 3];
            for (k, &s) in it.indices.iter().enumerate() {
                let n = corner_normals[s as usize];
                let w = it.weights[k];
                no = [no[0] + n[0] * w, no[1] + n[1] * w, no[2] + n[2] * w];
            }
            let mut tmp = normalize3(no).0;
            if let Some(sp) = &st.space_transform {
                // BLI_space_transform_invert_normal
                tmp = normalize3(mul_mat3_m4_v3(&sp.target2local, tmp)).0;
            }
            // layerCopyValue_normal, CDT_MIX_TRANSFER, mix factor 1.
            lnors[i] = slerp_safe(lnors[i], tmp, 1.0);
        }
        // data_transfer_dtdata_type_postprocess (DT_TYPE_LNOR).
        dst.normals_corner_custom_set(lnors, false);
        changed = true;
    }
    (changed, None)
}

/// Native op `_mod_datatransfer` (bm = destination). Arguments: the source as `src_positions`
/// (flat), `src_face_offsets`, `src_corner_verts`; `src_corner_normals` (flat) for CUSTOM_NORMAL
/// and for NEAREST_POLYNOR with `src_custom_normals` (the source has a `custom_normal` attribute);
/// `src_uv` (a list of `[name, flat uv]`) for UV; `src_seams` (flat vertex pairs of the seam
/// edges) when only UV is transferred (the UV islands); then
/// `loop_mapping` (POLYINTERP_NEAREST or NEAREST_POLYNOR), `max_distance` and `local2target` /
/// `target2local` (column-major 4x4, both or none) or `local` / `target`.
pub fn op_mod_datatransfer(bm: &mut crate::bm::BMesh, args: &serde_json::Value) -> Result<serde_json::Value, String> {
    use serde_json::Value;
    let floats_of = |v: &Value, k: &str| -> Result<Vec<f32>, String> {
        v.as_array().ok_or(format!("_mod_datatransfer: {k} is missing"))?.iter().map(|x| x.as_f64().map(|v| v as f32).ok_or(format!("_mod_datatransfer: {k} must be numbers"))).collect()
    };
    let floats = |k: &str| -> Result<Vec<f32>, String> { floats_of(args.get(k).unwrap_or(&Value::Null), k) };
    let ints = |k: &str| -> Result<Vec<u32>, String> {
        args.get(k).and_then(Value::as_array).ok_or(format!("_mod_datatransfer: {k} is missing"))?.iter().map(|x| x.as_u64().map(|v| v as u32).ok_or(format!("_mod_datatransfer: {k} must be integers"))).collect()
    };
    let v3s = |f: Vec<f32>| -> Vec<V3> { f.as_chunks::<3>().0.to_vec() };
    let m4 = |k: &str| -> Option<M4> {
        let a = args.get(k)?.as_array()?;
        let mut m = [[0f32; 4]; 4];
        for (c, col) in a.iter().enumerate().take(4) {
            for (r, x) in col.as_array()?.iter().enumerate().take(4) {
                m[c][r] = x.as_f64()? as f32;
            }
        }
        Some(m)
    };
    let positions = v3s(floats("src_positions")?);
    let face_offsets = ints("src_face_offsets")?;
    let corner_verts = ints("src_corner_verts")?;
    let custom_normals = args.get("src_custom_normals").and_then(Value::as_bool).unwrap_or(false);
    let corner_normals = match args.get("src_corner_normals") {
        Some(v) if !v.is_null() => Some(v3s(floats_of(v, "src_corner_normals")?)),
        _ => None,
    };
    let mut uv_layers: Vec<(String, Vec<[f32; 2]>)> = Vec::new();
    if let Some(list) = args.get("src_uv").and_then(Value::as_array) {
        for item in list {
            let name = item.get(0).and_then(Value::as_str).ok_or("_mod_datatransfer: src_uv items are [name, uv]")?;
            let data = floats_of(item.get(1).unwrap_or(&Value::Null), "src_uv")?;
            uv_layers.push((name.to_string(), data.as_chunks::<2>().0.to_vec()));
        }
    }
    let seams: Option<Vec<[u32; 2]>> = match args.get("src_seams") {
        Some(v) if !v.is_null() => {
            let f = ints("src_seams")?;
            Some(f.as_chunks::<2>().0.to_vec())
        }
        _ => None,
    };
    let nc = corner_verts.len();
    if face_offsets.last().copied().unwrap_or(0) as usize != nc
        || corner_normals.as_ref().is_some_and(|n| n.len() != nc)
        || uv_layers.iter().any(|l| l.1.len() != nc)
        || corner_verts.iter().any(|&v| v as usize >= positions.len())
    {
        return Err("_mod_datatransfer: the source arrays do not agree".into());
    }
    let space_transform = match (m4("local2target"), m4("target2local")) {
        (Some(l), Some(t)) => Some(SpaceTransform { local2target: l, target2local: t }),
        _ => match (m4("local"), m4("target")) {
            (Some(l), Some(t)) => Some(SpaceTransform::from_matrices(&l, &t)),
            _ => None,
        },
    };
    let loop_mapping = match args.get("loop_mapping").and_then(Value::as_str).unwrap_or("POLYINTERP_NEAREST") {
        "POLYINTERP_NEAREST" => LoopMapping::PolyinterpNearest,
        "NEAREST_POLYNOR" => LoopMapping::NearestPolynor,
        other => return Err(format!("_mod_datatransfer: loop_mapping {other:?} is not ported")),
    };
    if custom_normals && corner_normals.is_none() && loop_mapping == LoopMapping::NearestPolynor {
        return Err("_mod_datatransfer: src_custom_normals needs src_corner_normals for NEAREST_POLYNOR".into());
    }
    let st = Settings { max_distance: args.get("max_distance").and_then(Value::as_f64).map(|v| v as f32).unwrap_or(f32::MAX), space_transform, loop_mapping };
    let src = Source {
        positions: &positions,
        face_offsets: &face_offsets,
        corner_verts: &corner_verts,
        corner_normals: corner_normals.as_deref(),
        custom_normals,
        uv_layers: &uv_layers,
        seams: seams.as_deref(),
    };
    let mut m = bm.to_topo();
    let (changed, err) = transfer_loops(&mut m, &src, &st);
    if changed {
        let mut nb = crate::bm::BMesh::new(bm.use_toolflags);
        nb.from_topo(&m);
        *bm = nb;
    }
    Ok(serde_json::json!({"changed": changed, "error": err}))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grid(n: u32, z: f32) -> TopoMesh {
        let mut v = Vec::new();
        for j in 0..=n {
            for i in 0..=n {
                v.push([i as f32 / n as f32, j as f32 / n as f32, z]);
            }
        }
        let mut f = Vec::new();
        for j in 0..n {
            for i in 0..n {
                let a = j * (n + 1) + i;
                f.push(vec![a, a + 1, a + n + 2, a + n + 1]);
            }
        }
        TopoMesh::from_pydata("grid", &v, &[], &f).unwrap()
    }

    #[test]
    fn weights_of_a_quad() {
        let q = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]];
        let w = interp_weights_poly_v3(&q, [0.5, 0.5, 0.0]);
        assert!(w.iter().all(|x| (x - 0.25).abs() < 1e-6), "{w:?}");
        assert_eq!(interp_weights_poly_v3(&q, [1.0, 0.0, 0.0]), vec![0.0, 1.0, 0.0, 0.0]);
        let e = interp_weights_poly_v3(&q, [0.25, 0.0, 0.0]);
        assert_eq!(e, vec![0.75, 0.25, 0.0, 0.0]);
    }

    #[test]
    fn uv_islands_split_at_seams() {
        let m = grid(2, 0.0);
        assert_eq!(source_islands(&m, &[]), vec![vec![0, 1, 2, 3]]);
        // A seam on the line x = 0.5 (vertices 1, 4, 7).
        assert_eq!(source_islands(&m, &[[1, 4], [7, 4]]), vec![vec![0, 2], vec![1, 3]]);
    }

    #[test]
    fn polynor_takes_the_corner_at_the_nearest_vertex() {
        let src_mesh = grid(1, 0.0);
        let uv: Vec<[f32; 2]> = src_mesh.corner_verts.iter().map(|&v| [src_mesh.positions[v as usize][0], src_mesh.positions[v as usize][1]]).collect();
        let layers = vec![("UVMap".to_string(), uv)];
        let src = Source { positions: &src_mesh.positions, face_offsets: &src_mesh.face_offsets, corner_verts: &src_mesh.corner_verts, corner_normals: None, custom_normals: false, uv_layers: &layers, seams: Some(&[]) };
        // The modifier makes no destination layer (use_create false): the destination has "UVMap".
        let mut dst = grid(1, 0.1);
        dst.uv_add("UVMap", false);
        let st = Settings { max_distance: f32::MAX, space_transform: None, loop_mapping: LoopMapping::NearestPolynor };
        let (changed, err) = transfer_loops(&mut dst, &src, &st);
        assert!(changed && err.is_none());
        assert_eq!(dst.uv_layers.len(), 1);
        for (c, &v) in dst.corner_verts.iter().enumerate() {
            let p = dst.positions[v as usize];
            assert_eq!(dst.uv_layers[0].data[c], [p[0], p[1]]);
        }
        // A max distance below the gap of 0.1: no source, the layer keeps zeros.
        let mut dst = grid(1, 0.1);
        dst.uv_add("UVMap", false);
        let st = Settings { max_distance: 0.05, space_transform: None, loop_mapping: LoopMapping::NearestPolynor };
        transfer_loops(&mut dst, &src, &st);
        assert!(dst.uv_layers[0].data.iter().all(|u| *u == [0.0, 0.0]));
    }

    #[test]
    fn custom_normals_mix_to_the_face_normals() {
        // Mesh::face_normals with custom normals: normalize(sum of the corner normals); a zero sum gives zero.
        let offs = [0u32, 2, 4];
        let cn = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, -1.0]];
        let f = mix_normals_corner_to_face(&offs, &cn);
        let h = 1.0 / 2f32.sqrt();
        assert_eq!(f[0], [h, h, 0.0]);
        assert_eq!(f[1], [0.0; 3]);
        // The op refuses the flag without the corner normals for NEAREST_POLYNOR.
        let mut bm = crate::bm::BMesh::new(false);
        let a = serde_json::json!({"src_positions": [], "src_face_offsets": [0], "src_corner_verts": [],
            "src_custom_normals": true, "loop_mapping": "NEAREST_POLYNOR"});
        assert!(op_mod_datatransfer(&mut bm, &a).unwrap_err().contains("src_custom_normals"));
    }

    #[test]
    fn slerp_from_zero_gives_the_target() {
        let b = normalize3([0.3, -0.2, 0.9]).0;
        assert_eq!(slerp_safe([0.0; 3], b, 1.0), b);
    }

    #[test]
    fn transfer_of_a_tilted_normal() {
        let src_mesh = grid(2, 0.0);
        let n = normalize3([0.2, 0.0, 1.0]).0;
        let cn = vec![n; src_mesh.corner_verts.len()];
        let src = Source { positions: &src_mesh.positions, face_offsets: &src_mesh.face_offsets, corner_verts: &src_mesh.corner_verts, corner_normals: Some(&cn), custom_normals: false, uv_layers: &[], seams: None };
        let mut dst = grid(3, 0.1);
        let ident = crate::armature::amath::M4_IDENT;
        let st = Settings { max_distance: f32::MAX, space_transform: Some(SpaceTransform::from_matrices(&ident, &ident)), loop_mapping: LoopMapping::PolyinterpNearest };
        let (changed, err) = transfer_loops(&mut dst, &src, &st);
        assert!(changed && err.is_none());
        assert!(dst.custom_normals.is_some());
        for c in dst.corner_normals() {
            assert!((c[0] - n[0]).abs() < 1e-3 && (c[2] - n[2]).abs() < 1e-3, "{c:?}");
        }
        let empty = Source { positions: &[], face_offsets: &[0], corner_verts: &[], corner_normals: Some(&[]), custom_normals: false, uv_layers: &[], seams: None };
        let (changed, err) = transfer_loops(&mut dst, &empty, &st);
        assert!(!changed && err.unwrap().contains("cannot transfer corner data"));
    }
}
