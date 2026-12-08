//! Repair that keeps UVs, textures and skin weights: seam-aware weld, loose part removal, hole
//! fill (ear clipping, fan fallback), winding fix, normal recalculation. All functions work on one
//! primitive (`MeshData`, glTF local space) and keep every attribute.

use crate::mesh::MeshData;
use crate::topo::{boundary_loops, edge_map, shells, weld_map};
use glam::{DVec2, DVec3};
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet};

/// Position-only weld ids (topology ids) for the render vertices.
pub fn topo_ids(md: &MeshData, dist: f64) -> (Vec<u32>, usize) {
    let p: Vec<DVec3> = md.positions().iter().map(|v| v.as_dvec3()).collect();
    weld_map(&p, dist)
}

fn tris_of(md: &MeshData, ids: &[u32]) -> Vec<[u32; 3]> {
    md.indices.chunks_exact(3).map(|t| [ids[t[0] as usize], ids[t[1] as usize], ids[t[2] as usize]]).collect()
}

/// Drop triangles that collapse (two equal topology ids) and exact duplicates. Returns the count.
pub fn remove_collapsed(md: &mut MeshData, ids: &[u32]) -> usize {
    let mut seen = HashSet::new();
    let mut out = Vec::with_capacity(md.indices.len());
    let mut removed = 0;
    for t in md.indices.chunks_exact(3) {
        let w = [ids[t[0] as usize], ids[t[1] as usize], ids[t[2] as usize]];
        if w[0] == w[1] || w[1] == w[2] || w[0] == w[2] {
            removed += 1;
            continue;
        }
        let mut k = w;
        k.sort_unstable();
        // Same three vertices with the same winding = duplicate. Opposite winding is kept
        // (two-sided sheets); it shows as non-manifold in inspect.
        let rot = rotate_min_first(w);
        if !seen.insert((k, rot)) {
            removed += 1;
            continue;
        }
        out.extend_from_slice(t);
    }
    md.indices = out;
    removed
}

fn rotate_min_first(w: [u32; 3]) -> [u32; 3] {
    let m = if w[0] <= w[1] && w[0] <= w[2] { 0 } else if w[1] <= w[2] { 1 } else { 2 };
    [w[m], w[(m + 1) % 3], w[(m + 2) % 3]]
}

/// Weld by distance. `seam_aware`: vertices merge only when all other attributes are equal (within
/// `attr_eps`), so UV and normal seams stay split; positions of a seam are snapped together.
/// Without `seam_aware` the first vertex of each position cluster wins (UV seams are lost).
pub fn weld(md: &mut MeshData, dist: f64, seam_aware: bool, attr_eps: f32) -> Value {
    let before_v = md.vertex_count();
    let before_t = md.tri_count();
    let (ids, nclusters) = topo_ids(md, dist);
    // Snap every vertex of a cluster to the cluster's first position (closes cracks at seams).
    let mut rep = vec![None; nclusters];
    let pos = md.positions();
    let mut newpos = pos.clone();
    for (i, &c) in ids.iter().enumerate() {
        match rep[c as usize] {
            None => rep[c as usize] = Some(pos[i]),
            Some(p) => newpos[i] = p,
        }
    }
    md.set_positions(&newpos);
    let mut old_to_new = vec![0u32; before_v];
    let mut count = 0usize;
    if seam_aware {
        let q = |x: f32| -> i64 { (x / attr_eps.max(1e-12)).round() as i64 };
        let mut key_map: HashMap<(u32, Vec<i64>), u32> = HashMap::with_capacity(before_v);
        for i in 0..before_v {
            let mut key = Vec::new();
            for a in &md.attrs {
                if a.semantic == "POSITION" {
                    continue;
                }
                for &x in a.row(i) {
                    key.push(q(x));
                }
            }
            for t in &md.targets {
                for a in t {
                    for &x in a.row(i) {
                        key.push(q(x));
                    }
                }
            }
            let n = *key_map.entry((ids[i], key)).or_insert_with(|| {
                count += 1;
                (count - 1) as u32
            });
            old_to_new[i] = n;
        }
    } else {
        for i in 0..before_v {
            old_to_new[i] = ids[i];
        }
        count = nclusters;
    }
    md.apply_remap(&old_to_new, count);
    let ids2: Vec<u32> = {
        // Topology ids after the remap (same clusters).
        let mut t = vec![0u32; count];
        for (o, &n) in old_to_new.iter().enumerate() {
            t[n as usize] = ids[o];
        }
        t
    };
    let removed = remove_collapsed(md, &ids2);
    let unused = md.compact();
    json!({"verts_before": before_v, "verts_after": md.vertex_count(), "tris_before": before_t,
           "tris_after": md.tri_count(), "collapsed_or_duplicate_tris_removed": removed, "unused_verts_removed": unused})
}

/// Remove connected parts (shells, by position) whose bounding box diagonal is below `min_size_m`
/// or that have fewer than `min_tris` triangles. The largest shell always stays.
pub fn remove_loose(md: &mut MeshData, dist: f64, min_size_m: f64, min_tris: usize) -> Value {
    let (ids, n) = topo_ids(md, dist);
    let tris = tris_of(md, &ids);
    let (sid, ns) = shells(&tris, n);
    let mut lo = vec![DVec3::splat(f64::INFINITY); ns];
    let mut hi = vec![DVec3::splat(f64::NEG_INFINITY); ns];
    let mut cnt = vec![0usize; ns];
    for (f, t) in md.indices.chunks_exact(3).enumerate() {
        let s = sid[f] as usize;
        cnt[s] += 1;
        for &v in t {
            let p = md.pos(v as usize).as_dvec3();
            lo[s] = lo[s].min(p);
            hi[s] = hi[s].max(p);
        }
    }
    let largest = (0..ns).max_by_key(|&s| cnt[s]).unwrap_or(0);
    let remove: Vec<bool> = (0..ns).map(|s| s != largest && ((hi[s] - lo[s]).length() < min_size_m || cnt[s] < min_tris)).collect();
    let removed_shells = remove.iter().filter(|&&r| r).count();
    let mut out = Vec::with_capacity(md.indices.len());
    let mut removed_tris = 0;
    for (f, t) in md.indices.chunks_exact(3).enumerate() {
        if remove[sid[f] as usize] {
            removed_tris += 1;
        } else {
            out.extend_from_slice(t);
        }
    }
    md.indices = out;
    md.compact();
    json!({"shells_before": ns, "shells_removed": removed_shells, "tris_removed": removed_tris})
}

/// Newell normal of a polygon.
fn newell(p: &[DVec3]) -> DVec3 {
    let mut n = DVec3::ZERO;
    for i in 0..p.len() {
        let (a, b) = (p[i], p[(i + 1) % p.len()]);
        n.x += (a.y - b.y) * (a.z + b.z);
        n.y += (a.z - b.z) * (a.x + b.x);
        n.z += (a.x - b.x) * (a.y + b.y);
    }
    n
}

/// Ear clipping of a simple polygon in 2D (counter-clockwise or clockwise). Returns triangles as
/// polygon corner indices, in the polygon's own orientation; None when it fails.
pub fn ear_clip(pts: &[DVec2]) -> Option<Vec<[usize; 3]>> {
    let n = pts.len();
    if n < 3 {
        return None;
    }
    let area: f64 = (0..n).map(|i| pts[i].perp_dot(pts[(i + 1) % n])).sum::<f64>() * 0.5;
    let sign = if area >= 0.0 { 1.0 } else { -1.0 };
    let mut idx: Vec<usize> = (0..n).collect();
    let mut out = Vec::with_capacity(n - 2);
    let mut guard = 0;
    while idx.len() > 3 {
        guard += 1;
        if guard > n * n + 10 {
            return None;
        }
        let m = idx.len();
        let mut clipped = false;
        // Prefer the ear with the best (largest minimum) angle quality: take the first valid ear.
        for k in 0..m {
            let (ia, ib, ic) = (idx[(k + m - 1) % m], idx[k], idx[(k + 1) % m]);
            let (a, b, c) = (pts[ia], pts[ib], pts[ic]);
            let cr = (b - a).perp_dot(c - b) * sign;
            if cr <= 1e-18 {
                continue;
            }
            let mut inside = false;
            for &j in &idx {
                if j == ia || j == ib || j == ic {
                    continue;
                }
                if point_in_tri(pts[j], a, b, c) {
                    inside = true;
                    break;
                }
            }
            if inside {
                continue;
            }
            out.push([ia, ib, ic]);
            idx.remove(k);
            clipped = true;
            break;
        }
        if !clipped {
            return None;
        }
    }
    out.push([idx[0], idx[1], idx[2]]);
    Some(out)
}

fn point_in_tri(p: DVec2, a: DVec2, b: DVec2, c: DVec2) -> bool {
    let d1 = (b - a).perp_dot(p - a);
    let d2 = (c - b).perp_dot(p - b);
    let d3 = (a - c).perp_dot(p - c);
    let neg = d1 < 0.0 || d2 < 0.0 || d3 < 0.0;
    let pos = d1 > 0.0 || d2 > 0.0 || d3 > 0.0;
    !(neg && pos)
}

/// Fill boundary loops with at most `max_edges` edges with the default options of
/// [`crate::holefill::fill_holes_ex`] (undirected loops, chains closed through existing
/// non-manifold edges, minimum-weight triangulation, refinement with interpolated attributes).
pub fn fill_holes(md: &mut MeshData, dist: f64, max_edges: usize) -> Value {
    let o = crate::holefill::FillOptions { max_edges, ..Default::default() };
    crate::holefill::fill_holes_ex(md, dist, &o)
}

/// v1 fill (kept for comparison): directed loops only, ear clipping in the loop plane, fan with a
/// blended centre vertex when that fails. Corners reuse the render vertex of the rim face.
pub fn fill_holes_earclip(md: &mut MeshData, dist: f64, max_edges: usize) -> Value {
    let (ids, _n) = topo_ids(md, dist);
    let tris = tris_of(md, &ids);
    let loops = boundary_loops(&tris);
    // Render vertex for (topology id) on a boundary edge (a->b as stored in the loop direction).
    // The face edge is b->a; take the render vertex of `a` in that face.
    let em = edge_map(&tris);
    let mut filled = 0;
    let mut skipped_large = 0;
    let mut fan = 0;
    let mut new_tris = 0;
    let mut largest_skipped = 0;
    for lp in &loops {
        if lp.len() > max_edges {
            skipped_large += 1;
            largest_skipped = largest_skipped.max(lp.len());
            continue;
        }
        // Corner render vertices.
        let m = lp.len();
        let mut corner = Vec::with_capacity(m);
        for k in 0..m {
            let (a, b) = (lp[k], lp[(k + 1) % m]);
            let key = (a.min(b), a.max(b));
            let Some(ef) = em.get(&key) else {
                corner.clear();
                break;
            };
            let f = ef.faces[0].0 as usize;
            let t = &md.indices[f * 3..f * 3 + 3];
            let rv = t.iter().copied().find(|&v| ids[v as usize] == a).unwrap_or(t[0]);
            corner.push(rv);
        }
        if corner.len() != m {
            continue;
        }
        let p3: Vec<DVec3> = corner.iter().map(|&v| md.pos(v as usize).as_dvec3()).collect();
        let nrm = newell(&p3);
        let len = nrm.length();
        let tri_list = if len > 1e-20 {
            let n = nrm / len;
            let u = n.any_orthonormal_vector();
            let v = n.cross(u);
            let p2: Vec<DVec2> = p3.iter().map(|p| DVec2::new(p.dot(u), p.dot(v))).collect();
            ear_clip(&p2)
        } else {
            None
        };
        match tri_list {
            Some(tl) => {
                for t in tl {
                    md.indices.extend_from_slice(&[corner[t[0]], corner[t[1]], corner[t[2]]]);
                    new_tris += 1;
                }
            }
            None => {
                let w = 1.0 / m as f32;
                let parts: Vec<(usize, f32)> = corner.iter().map(|&v| (v as usize, w)).collect();
                let c = md.add_blended_vertex(&parts);
                for k in 0..m {
                    md.indices.extend_from_slice(&[corner[k], corner[(k + 1) % m], c]);
                    new_tris += 1;
                }
                fan += 1;
            }
        }
        filled += 1;
    }
    json!({"loops": loops.len(), "filled": filled, "fan_fills": fan, "new_tris": new_tris,
           "skipped_larger_than_max_edges": skipped_large, "largest_skipped_edges": largest_skipped})
}

/// Make the winding consistent in each shell (flood over manifold edges). Then for each closed
/// shell with negative volume, flip it; for each open shell, keep the orientation that agrees
/// with the stored NORMAL (when present) for most faces.
pub fn fix_winding(md: &mut MeshData, dist: f64) -> Value {
    let (ids, n) = topo_ids(md, dist);
    let tris = tris_of(md, &ids);
    let nf = tris.len();
    let em = edge_map(&tris);
    // Adjacency through edges with exactly two faces.
    let mut adj: Vec<Vec<(u32, bool)>> = vec![Vec::new(); nf];
    for ef in em.values() {
        if ef.faces.len() == 2 {
            let ((f0, d0), (f1, d1)) = (ef.faces[0], ef.faces[1]);
            // Consistent when the two faces use the edge in opposite directions.
            let same = d0 == d1;
            adj[f0 as usize].push((f1, same));
            adj[f1 as usize].push((f0, same));
        }
    }
    let mut flip = vec![false; nf];
    let mut done = vec![false; nf];
    let mut comps: Vec<Vec<usize>> = Vec::new();
    for s in 0..nf {
        if done[s] {
            continue;
        }
        let mut comp = vec![s];
        done[s] = true;
        let mut stack = vec![s];
        while let Some(f) = stack.pop() {
            for &(g, same) in &adj[f] {
                let g = g as usize;
                if !done[g] {
                    done[g] = true;
                    flip[g] = flip[f] ^ same;
                    stack.push(g);
                    comp.push(g);
                }
            }
        }
        comps.push(comp);
    }
    let _ = n;
    let normals = md.attr("NORMAL").cloned();
    let mut flipped_faces = 0;
    let mut shells_flipped = 0;
    let mut final_flip = vec![false; nf];
    for comp in &comps {
        // Volume and normal agreement after the local fix.
        let mut vol = 0.0;
        let mut agree = 0i64;
        let mut boundary = false;
        for &f in comp {
            let t = &md.indices[f * 3..f * 3 + 3];
            let (mut a, mut b, c) = (md.pos(t[0] as usize).as_dvec3(), md.pos(t[1] as usize).as_dvec3(), md.pos(t[2] as usize).as_dvec3());
            if flip[f] {
                std::mem::swap(&mut a, &mut b);
            }
            vol += a.dot(b.cross(c));
            if let Some(nr) = &normals {
                let fnrm = (b - a).cross(c - a);
                let vn = nr.vec3(t[0] as usize).as_dvec3() + nr.vec3(t[1] as usize).as_dvec3() + nr.vec3(t[2] as usize).as_dvec3();
                agree += if fnrm.dot(vn) >= 0.0 { 1 } else { -1 };
            }
            for k in 0..3 {
                let (x, y) = (tris[f][k], tris[f][(k + 1) % 3]);
                if em.get(&(x.min(y), x.max(y))).map(|e| e.faces.len() == 1).unwrap_or(false) {
                    boundary = true;
                }
            }
        }
        let invert = if normals.is_some() && (boundary || agree.abs() as usize * 2 > comp.len()) { agree < 0 } else { !boundary && vol < 0.0 };
        if invert {
            shells_flipped += 1;
        }
        for &f in comp {
            final_flip[f] = flip[f] ^ invert;
        }
    }
    for f in 0..nf {
        if final_flip[f] {
            md.indices.swap(f * 3 + 1, f * 3 + 2);
            flipped_faces += 1;
        }
    }
    json!({"face_groups": comps.len(), "faces_flipped": flipped_faces, "groups_inverted": shells_flipped})
}

/// Recalculate NORMAL. `mode`: "smooth" (angle-weighted over the welded position), "auto" (smooth
/// only between faces within `angle_deg`), "flat" (one normal per face; vertices are split).
/// TANGENT, when present, is recomputed from UV0 (per-triangle accumulation).
pub fn recalc_normals(md: &mut MeshData, dist: f64, mode: &str, angle_deg: f64) -> Value {
    if mode == "flat" {
        // Split every corner into its own vertex.
        let order: Vec<u32> = md.indices.clone();
        let (a, t) = md.gather_vertices(&order);
        md.attrs = a;
        md.targets = t;
        md.indices = (0..order.len() as u32).collect();
    }
    let (ids, nc) = topo_ids(md, dist);
    let nv = md.vertex_count();
    let nf = md.tri_count();
    let mut fnorm = Vec::with_capacity(nf);
    let mut corner_w = Vec::with_capacity(nf * 3);
    for f in 0..nf {
        let t = md.tri(f);
        let p = [md.pos(t[0]).as_dvec3(), md.pos(t[1]).as_dvec3(), md.pos(t[2]).as_dvec3()];
        let n = (p[1] - p[0]).cross(p[2] - p[0]);
        fnorm.push(n.normalize_or_zero());
        for k in 0..3 {
            let e1 = (p[(k + 1) % 3] - p[k]).normalize_or_zero();
            let e2 = (p[(k + 2) % 3] - p[k]).normalize_or_zero();
            corner_w.push(e1.dot(e2).clamp(-1.0, 1.0).acos());
        }
    }
    // Faces of each cluster.
    let mut cl_faces: Vec<Vec<(usize, usize)>> = vec![Vec::new(); nc];
    for f in 0..nf {
        let t = md.tri(f);
        for k in 0..3 {
            cl_faces[ids[t[k]] as usize].push((f, k));
        }
    }
    let mut vfaces: Vec<Vec<usize>> = vec![Vec::new(); nv];
    for f in 0..nf {
        for v in md.tri(f) {
            vfaces[v].push(f);
        }
    }
    let cos_lim = angle_deg.to_radians().cos();
    let mut out = vec![0.0f32; nv * 3];
    for v in 0..nv {
        let mut refn = DVec3::ZERO;
        for &f in &vfaces[v] {
            refn += fnorm[f];
        }
        let refn = refn.normalize_or_zero();
        let mut acc = DVec3::ZERO;
        for &(f, k) in &cl_faces[ids[v] as usize] {
            let use_it = match mode {
                "auto" => vfaces[v].contains(&f) || vfaces[v].iter().any(|&g| fnorm[g].dot(fnorm[f]) >= cos_lim) && fnorm[f].dot(refn) >= cos_lim,
                "flat" => vfaces[v].contains(&f),
                _ => true,
            };
            if use_it {
                acc += fnorm[f] * corner_w[f * 3 + k];
            }
        }
        let n = if acc.length_squared() > 0.0 { acc.normalize() } else if refn.length_squared() > 0.0 { refn } else { DVec3::Z };
        out[v * 3] = n.x as f32;
        out[v * 3 + 1] = n.y as f32;
        out[v * 3 + 2] = n.z as f32;
    }
    let mut a = crate::mesh::Attribute::new("NORMAL", 3, out);
    if let Some(old) = md.attr("NORMAL") {
        if old.component_type == crate::gltf::FLOAT {
            a.component_type = old.component_type;
            a.normalized = old.normalized;
        }
    }
    md.set_attr(a);
    let tangents = if md.has("TANGENT") && md.has("TEXCOORD_0") {
        compute_tangents(md);
        true
    } else {
        false
    };
    json!({"mode": mode, "angle_deg": angle_deg, "verts": md.vertex_count(), "tangents_recomputed": tangents})
}

/// Per-vertex tangents from UV0 (Lengyel accumulation, Gram-Schmidt, handedness in w).
pub fn compute_tangents(md: &mut MeshData) {
    let nv = md.vertex_count();
    let (Some(uv), Some(nr)) = (md.attr("TEXCOORD_0").cloned(), md.attr("NORMAL").cloned()) else { return };
    let mut tan = vec![DVec3::ZERO; nv];
    let mut bit = vec![DVec3::ZERO; nv];
    for f in 0..md.tri_count() {
        let t = md.tri(f);
        let p: Vec<DVec3> = t.iter().map(|&v| md.pos(v).as_dvec3()).collect();
        let w: Vec<DVec2> = t.iter().map(|&v| DVec2::new(uv.row(v)[0] as f64, uv.row(v)[1] as f64)).collect();
        let (e1, e2) = (p[1] - p[0], p[2] - p[0]);
        let (d1, d2) = (w[1] - w[0], w[2] - w[0]);
        let r = d1.x * d2.y - d2.x * d1.y;
        if r.abs() < 1e-20 {
            continue;
        }
        let s = (e1 * d2.y - e2 * d1.y) / r;
        let tt = (e2 * d1.x - e1 * d2.x) / r;
        for &v in &t {
            tan[v] += s;
            bit[v] += tt;
        }
    }
    let mut out = vec![0.0f32; nv * 4];
    for v in 0..nv {
        let n = nr.vec3(v).as_dvec3();
        let mut t = tan[v] - n * n.dot(tan[v]);
        if t.length_squared() < 1e-24 {
            t = n.any_orthonormal_vector();
        }
        let t = t.normalize();
        let w = if n.cross(t).dot(bit[v]) < 0.0 { -1.0 } else { 1.0 };
        out[v * 4] = t.x as f32;
        out[v * 4 + 1] = t.y as f32;
        out[v * 4 + 2] = t.z as f32;
        out[v * 4 + 3] = w;
    }
    let mut a = crate::mesh::Attribute::new("TANGENT", 4, out);
    if let Some(old) = md.attr("TANGENT") {
        a.component_type = old.component_type;
        a.normalized = old.normalized;
    }
    md.set_attr(a);
}

/// Count of non-manifold vertices etc. is in `inspect`; this helper returns boundary loop sizes.
pub fn hole_sizes(md: &MeshData, dist: f64) -> Vec<usize> {
    let (ids, _) = topo_ids(md, dist);
    let tris = tris_of(md, &ids);
    let mut v: Vec<usize> = boundary_loops(&tris).iter().map(|l| l.len()).collect();
    v.sort_unstable();
    v
}

/// Replace zero-length or non-finite normals with the angle-weighted normal of the faces around
/// the vertex position (other normals stay). Returns the count of fixed normals.
pub fn fix_bad_normals(md: &mut MeshData, dist: f64) -> usize {
    let Some(n) = md.attr("NORMAL") else { return 0 };
    let bad: Vec<usize> = (0..n.len()).filter(|&i| {
        let l = n.vec3(i).length();
        !l.is_finite() || l < 0.5
    }).collect();
    if bad.is_empty() {
        return 0;
    }
    let (ids, nc) = topo_ids(md, dist);
    let mut acc = vec![DVec3::ZERO; nc];
    for f in 0..md.tri_count() {
        let t = md.tri(f);
        let p = [md.pos(t[0]).as_dvec3(), md.pos(t[1]).as_dvec3(), md.pos(t[2]).as_dvec3()];
        let fnrm = (p[1] - p[0]).cross(p[2] - p[0]).normalize_or_zero();
        for k in 0..3 {
            let e1 = (p[(k + 1) % 3] - p[k]).normalize_or_zero();
            let e2 = (p[(k + 2) % 3] - p[k]).normalize_or_zero();
            acc[ids[t[k]] as usize] += fnrm * e1.dot(e2).clamp(-1.0, 1.0).acos();
        }
    }
    let a = md.attr_mut("NORMAL").unwrap();
    for &i in &bad {
        let v = acc[ids[i] as usize];
        let v = if v.length_squared() > 1e-30 { v.normalize() } else { DVec3::Z };
        a.set_vec3(i, v.as_vec3());
    }
    bad.len()
}
