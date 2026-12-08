//! Hole fill for real (scanned / generated) meshes.
//!
//! 1. Boundary edges (one face on the welded copy) are traced as UNDIRECTED cycles, so loops with
//!    an inconsistent winding still close. A cycle that meets itself is split into simple cycles.
//! 2. Open chains end on non-manifold edges (Tripo fins and flaps). With `through_nonmanifold`,
//!    each chain end is paired with the nearest other chain end along existing non-manifold edges
//!    (Dijkstra, hop limit); these existing edges close the loop. They already have more than two
//!    faces, so the count of non-manifold edges does not go up.
//! 3. Each loop is triangulated by a minimum-weight dynamic program (area, plus a penalty for a
//!    normal that turns away from the loop normal; after Liepa 2003 / Barequet-Sharir). A chord
//!    that is already an edge of the mesh is forbidden (no new non-manifold edge). Loops above
//!    `DP_MAX` corners are first split by short bridge chords.
//! 4. With `refine`, large fill triangles are split at their centroid and the patch is relaxed by
//!    edge flips (Liepa). New vertices get attributes, morph targets and skin weights interpolated
//!    from the rim (`MeshData::add_blended_vertex`), so UV0 and weights continue.
//!
//! Fill corners reuse the render vertex of a rim face, so UV0, normals and weights of the rim are
//! kept as they are.

use crate::bvh::{Aabb, Bvh, tri_tri_intersect};
use crate::mesh::MeshData;
use crate::repair::topo_ids;
use crate::topo::edge_map;
use glam::DVec3;
use serde_json::{Value, json};
use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap, HashSet};

/// Largest loop that the O(n^3) dynamic program triangulates directly.
const DP_MAX: usize = 240;
/// Loops with more edges than this get inner vertices when `refine` is on. Smaller fills use
/// only rim vertices, so no vertex leaves the input surface.
pub const REFINE_MIN: usize = 32;

/// Options of [`fill_holes_ex`].
#[derive(Clone, Debug)]
pub struct FillOptions {
    /// Largest loop to fill (edges in the loop, closing edges included).
    pub max_edges: usize,
    /// Close open chains through existing non-manifold edges.
    pub through_nonmanifold: bool,
    /// Largest count of non-manifold edges in one closing path.
    pub max_nm_hops: usize,
    /// Add inner vertices in large fills (attributes interpolated).
    pub refine: bool,
    /// Skip a loop when its fill crosses more faces of the existing surface than this many per
    /// loop edge (face pairs that intersect). 0 = never cross; f64::INFINITY = fill every loop.
    pub max_crossings_per_edge: f64,
}

impl Default for FillOptions {
    fn default() -> Self {
        FillOptions {
            max_edges: 32,
            through_nonmanifold: true,
            max_nm_hops: 24,
            refine: true,
            max_crossings_per_edge: 2.0,
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct GEdge {
    a: u32,
    b: u32,
    /// Preferred loop direction start (against the face winding); for closers = a.
    from: u32,
    /// A face that uses the edge.
    face: u32,
    closer: bool,
}

#[derive(PartialEq)]
struct HeapItem(f64, u32);
impl Eq for HeapItem {}
impl PartialOrd for HeapItem {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for HeapItem {
    fn cmp(&self, o: &Self) -> Ordering {
        o.0.partial_cmp(&self.0).unwrap_or(Ordering::Equal).then(o.1.cmp(&self.1))
    }
}

/// Fill holes. See the module doc. Returns a JSON summary.
pub fn fill_holes_ex(md: &mut MeshData, dist: f64, opt: &FillOptions) -> Value {
    let (ids, nclusters) = topo_ids(md, dist);
    let tris: Vec<[u32; 3]> = md
        .indices
        .chunks_exact(3)
        .map(|t| [ids[t[0] as usize], ids[t[1] as usize], ids[t[2] as usize]])
        .collect();
    let em = edge_map(&tris);
    // Topology position of each cluster.
    let mut cpos = vec![DVec3::ZERO; nclusters];
    for (i, &c) in ids.iter().enumerate() {
        cpos[c as usize] = md.pos(i).as_dvec3();
    }

    // Boundary edges.
    let mut edges: Vec<GEdge> = Vec::new();
    let mut keys: Vec<(u32, u32)> = em.iter().filter(|(_, ef)| ef.faces.len() == 1).map(|(k, _)| *k).collect();
    keys.sort_unstable();
    let mut bdeg: HashMap<u32, u32> = HashMap::new();
    for &(a, b) in &keys {
        let (f, fwd) = em[&(a, b)].faces[0];
        let from = if fwd { b } else { a };
        edges.push(GEdge {
            a,
            b,
            from,
            face: f,
            closer: false,
        });
        *bdeg.entry(a).or_default() += 1;
        *bdeg.entry(b).or_default() += 1;
    }
    let boundary_before = edges.len();

    // Pair chain ends through non-manifold edges.
    let mut paired = 0usize;
    let mut closer_edges = 0usize;
    if opt.through_nonmanifold {
        let mut nm_adj: HashMap<u32, Vec<(u32, u32)>> = HashMap::new(); // v -> (w, face)
        for (&(a, b), ef) in &em {
            if ef.faces.len() > 2 {
                let f = ef.faces[0].0;
                nm_adj.entry(a).or_default().push((b, f));
                nm_adj.entry(b).or_default().push((a, f));
            }
        }
        let mut odd: Vec<u32> = bdeg.iter().filter(|(v, d)| *d % 2 == 1 && nm_adj.contains_key(v)).map(|(v, _)| *v).collect();
        odd.sort_unstable();
        let odd_set: HashSet<u32> = odd.iter().copied().collect();
        // Candidates: (length, u, v, path as (x, y, face)).
        let mut cands: Vec<(f64, u32, u32, Vec<(u32, u32, u32)>)> = Vec::new();
        for &u in &odd {
            let mut dist_m: HashMap<u32, (f64, usize, u32, u32)> = HashMap::new(); // v -> (d, hops, prev, face)
            let mut heap = BinaryHeap::new();
            dist_m.insert(u, (0.0, 0, u, 0));
            heap.push(HeapItem(0.0, u));
            let mut found = 0;
            let mut pops = 0;
            while let Some(HeapItem(d, x)) = heap.pop() {
                pops += 1;
                if pops > 4000 {
                    break;
                }
                let (dx, hx, _, _) = dist_m[&x];
                if d > dx {
                    continue;
                }
                if x != u && odd_set.contains(&x) {
                    if u < x {
                        let mut path = Vec::new();
                        let mut y = x;
                        while y != u {
                            let (_, _, p, f) = dist_m[&y];
                            path.push((p, y, f));
                            y = p;
                        }
                        cands.push((d, u, x, path));
                    }
                    found += 1;
                    if found >= 3 {
                        break;
                    }
                    continue; // do not walk through another chain end
                }
                if hx >= opt.max_nm_hops {
                    continue;
                }
                if let Some(list) = nm_adj.get(&x) {
                    for &(w, f) in list {
                        let nd = d + (cpos[w as usize] - cpos[x as usize]).length();
                        if dist_m.get(&w).map(|e| nd < e.0).unwrap_or(true) {
                            dist_m.insert(w, (nd, hx + 1, x, f));
                            heap.push(HeapItem(nd, w));
                        }
                    }
                }
            }
        }
        cands.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(Ordering::Equal).then((a.1, a.2).cmp(&(b.1, b.2))));
        let mut used_end: HashSet<u32> = HashSet::new();
        for (_, u, v, path) in cands {
            if used_end.contains(&u) || used_end.contains(&v) {
                continue;
            }
            used_end.insert(u);
            used_end.insert(v);
            paired += 1;
            for (x, y, f) in path {
                edges.push(GEdge {
                    a: x,
                    b: y,
                    from: x,
                    face: f,
                    closer: true,
                });
                closer_edges += 1;
            }
        }
    }

    // Undirected walk with cycle splitting.
    let mut inc: HashMap<u32, Vec<usize>> = HashMap::new();
    for (i, e) in edges.iter().enumerate() {
        inc.entry(e.a).or_default().push(i);
        inc.entry(e.b).or_default().push(i);
    }
    let other = |e: &GEdge, v: u32| if e.a == v { e.b } else { e.a };
    let mut used = vec![false; edges.len()];
    let mut cycles: Vec<(Vec<u32>, Vec<usize>)> = Vec::new();
    let mut dead_edges = 0usize;
    for s in 0..boundary_before {
        if used[s] {
            continue;
        }
        used[s] = true;
        let e0 = edges[s];
        let (a, b) = (e0.from, other(&e0, e0.from));
        let mut pv = vec![a];
        let mut pe: Vec<usize> = Vec::new();
        let mut pos: HashMap<u32, usize> = HashMap::from([(a, 0)]);
        let (mut cur, mut e) = (b, s);
        loop {
            if let Some(&k) = pos.get(&cur) {
                let cv = pv.split_off(k);
                let mut ce = pe.split_off(k);
                ce.push(e);
                for v in &cv {
                    pos.remove(v);
                }
                cycles.push((cv, ce));
                pos.insert(cur, pv.len());
                pv.push(cur);
            } else {
                pos.insert(cur, pv.len());
                pv.push(cur);
                pe.push(e);
            }
            // Next edge: boundary in the preferred direction, then any boundary, then a closer.
            let Some(list) = inc.get(&cur) else { break };
            let mut best: Option<(u8, usize)> = None;
            for &i in list {
                if used[i] {
                    continue;
                }
                let g = &edges[i];
                let rank = if g.closer {
                    2
                } else if g.from == cur {
                    0
                } else {
                    1
                };
                if best.map(|(r, _)| rank < r).unwrap_or(true) {
                    best = Some((rank, i));
                }
            }
            let Some((_, i)) = best else { break };
            used[i] = true;
            e = i;
            cur = other(&edges[i], cur);
        }
        dead_edges += pe.iter().filter(|&&i| !edges[i].closer).count();
    }

    // Surface of the mesh before the fill, for the crossing test.
    let bvh = Bvh::new(tris.iter().map(|t| [cpos[t[0] as usize], cpos[t[1] as usize], cpos[t[2] as usize]]).collect());
    let crossings = |tri: [DVec3; 3], topo: [Option<u32>; 3]| -> usize {
        let mut bb = Aabb::empty();
        for p in tri {
            bb.grow(p);
        }
        let mut c = 0;
        bvh.query_box(&bb, |j| {
            let t = tris[j];
            if topo.iter().any(|v| v.map(|v| t.contains(&v)).unwrap_or(false)) {
                return;
            }
            if tri_tri_intersect(&tri, &bvh.tris[j]) {
                c += 1;
            }
        });
        c
    };
    let mut crossing_pairs = 0usize;
    let mut skipped_crossing = 0usize;
    // Fill.
    let mut added_edges: HashSet<(u32, u32)> = HashSet::new();
    let (mut filled, mut skipped_large, mut largest_skipped, mut fan, mut new_tris, mut new_verts, mut nm_loops) = (0, 0, 0, 0, 0, 0, 0);
    let mut tiny = 0;
    for (cv, ce) in cycles {
        let n = cv.len();
        if n < 3 {
            tiny += 1;
            continue;
        }
        if n > opt.max_edges {
            skipped_large += 1;
            largest_skipped = largest_skipped.max(n);
            continue;
        }
        // Corner render vertices.
        let mut corner = Vec::with_capacity(n);
        for i in 0..n {
            let eo = &edges[ce[i]];
            let ei = &edges[ce[(i + n - 1) % n]];
            let f = if !eo.closer {
                eo.face
            } else if !ei.closer {
                ei.face
            } else {
                eo.face
            } as usize;
            let t = &md.indices[f * 3..f * 3 + 3];
            let rv = t.iter().copied().find(|&v| ids[v as usize] == cv[i]).unwrap_or_else(|| {
                // The closer face may not hold this vertex: use the other edge's face.
                let g = ei.face as usize;
                let t2 = &md.indices[g * 3..g * 3 + 3];
                t2.iter().copied().find(|&v| ids[v as usize] == cv[i]).unwrap_or(t2[0])
            });
            corner.push(rv);
        }
        // Orientation vote of the boundary edges.
        let mut vote = 0i64;
        for i in 0..n {
            let g = &edges[ce[i]];
            if !g.closer {
                vote += if g.from == cv[i] { 1 } else { -1 };
            }
        }
        let (mut cv, mut corner) = (cv, corner);
        if vote < 0 {
            cv.reverse();
            corner.reverse();
        }
        let is_nm_loop = ce.iter().any(|&i| edges[i].closer);
        let pts: Vec<DVec3> = corner.iter().map(|&v| md.pos(v as usize).as_dvec3()).collect();
        let forbidden = |i: usize, k: usize| -> bool {
            let (x, y) = (cv[i], cv[k]);
            let key = (x.min(y), x.max(y));
            x == y || em.contains_key(&key) || added_edges.contains(&key)
        };
        let idx: Vec<usize> = (0..n).collect();
        // Crossing count of a patch (positions of new vertices = blend of rim corners).
        let count_cross = |tl: &[[usize; 3]], extra: &[Vec<(usize, f64)>]| -> usize {
            let pos_of = |i: usize| -> DVec3 { if i < n { pts[i] } else { extra[i - n].iter().map(|&(c, w)| pts[c] * w).sum() } };
            tl.iter()
                .map(|t| {
                    let topo = [t[0], t[1], t[2]].map(|i| if i < n { Some(cv[i]) } else { None });
                    crossings([pos_of(t[0]), pos_of(t[1]), pos_of(t[2])], topo)
                })
                .sum()
        };
        // Try three weights of the normal penalty; keep the patch with the fewest crossings.
        let mut best: Option<(usize, Vec<[usize; 3]>)> = None;
        for k in [3.0, 0.0, 12.0] {
            let Some(tl) = triangulate(&pts, &idx, &forbidden, k) else { break };
            let c = count_cross(&tl, &[]);
            if best.as_ref().map(|b| c < b.0).unwrap_or(true) {
                best = Some((c, tl));
            }
            if c == 0 {
                break;
            }
        }
        match best.map(|b| b.1) {
            Some(tl) => {
                let rim_sigma = |i: usize| ((pts[i] - pts[(i + 1) % n]).length() + (pts[i] - pts[(i + n - 1) % n]).length()) * 0.5;
                let (tris_l, extra) = if opt.refine && n > REFINE_MIN {
                    refine_patch(&pts, tl, &rim_sigma, &forbidden)
                } else {
                    (tl, Vec::new())
                };
                let cross = count_cross(&tris_l, &extra);
                if cross as f64 > opt.max_crossings_per_edge * n as f64 {
                    skipped_crossing += 1;
                    continue;
                }
                if is_nm_loop {
                    nm_loops += 1;
                }
                crossing_pairs += cross;
                // Materialize new vertices.
                let mut local: Vec<u32> = corner.clone();
                for parts in &extra {
                    let p: Vec<(usize, f32)> = parts.iter().map(|&(c, w)| (corner[c] as usize, w as f32)).collect();
                    local.push(md.add_blended_vertex(&p));
                    new_verts += 1;
                }
                for t in &tris_l {
                    md.indices.extend_from_slice(&[local[t[0]], local[t[1]], local[t[2]]]);
                    new_tris += 1;
                    for k in 0..3 {
                        let (x, y) = (t[k], t[(k + 1) % 3]);
                        if x < n && y < n {
                            let (p, q) = (cv[x], cv[y]);
                            added_edges.insert((p.min(q), p.max(q)));
                        }
                    }
                }
            }
            None => {
                let w = 1.0 / n as f32;
                let parts: Vec<(usize, f32)> = corner.iter().map(|&v| (v as usize, w)).collect();
                let c = md.add_blended_vertex(&parts);
                new_verts += 1;
                for k in 0..n {
                    md.indices.extend_from_slice(&[corner[k], corner[(k + 1) % n], c]);
                    new_tris += 1;
                }
                fan += 1;
            }
        }
        filled += 1;
    }
    json!({"boundary_edges_before": boundary_before, "loops": filled + skipped_large, "filled": filled,
           "filled_through_nonmanifold": nm_loops, "chain_ends_paired": paired * 2, "closing_nm_edges": closer_edges,
           "fan_fills": fan, "new_tris": new_tris, "new_verts": new_verts,
           "skipped_larger_than_max_edges": skipped_large, "largest_skipped_edges": largest_skipped,
           "open_chain_edges_left": dead_edges, "two_edge_cycles_left": tiny,
           "fill_crossing_pairs": crossing_pairs, "skipped_crossing": skipped_crossing})
}

fn tri_normal(a: DVec3, b: DVec3, c: DVec3) -> DVec3 {
    (b - a).cross(c - a)
}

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

/// Triangulate the polygon `idx` (indices into `pts`, in loop order). Triangles keep the polygon
/// orientation. None when every triangulation needs a forbidden chord.
pub(crate) fn triangulate(pts: &[DVec3], idx: &[usize], forbidden: &dyn Fn(usize, usize) -> bool, k_normal: f64) -> Option<Vec<[usize; 3]>> {
    let n = idx.len();
    if n < 3 {
        return None;
    }
    if n == 3 {
        return Some(vec![[idx[0], idx[1], idx[2]]]);
    }
    if n <= DP_MAX {
        return dp_triangulate(pts, idx, forbidden, k_normal);
    }
    // Bridge split: the shortest allowed chord between corners that are far apart along the loop.
    let (lo, hi) = (n / 3, n - n / 3);
    let mut best: Option<(f64, usize, usize)> = None;
    for i in 0..n {
        for gap in lo..=hi.min(n - 2) {
            let k = (i + gap) % n;
            if i >= k {
                continue;
            }
            let d = (pts[idx[i]] - pts[idx[k]]).length_squared();
            if best.map(|b| d < b.0).unwrap_or(true) && !forbidden(idx[i], idx[k]) {
                best = Some((d, i, k));
            }
        }
    }
    let (_, i, k) = best?;
    let a: Vec<usize> = idx[i..=k].to_vec();
    let mut b: Vec<usize> = idx[k..].to_vec();
    b.extend_from_slice(&idx[..=i]);
    let mut out = triangulate(pts, &a, forbidden, k_normal)?;
    out.extend(triangulate(pts, &b, forbidden, k_normal)?);
    Some(out)
}

fn dp_triangulate(pts: &[DVec3], idx: &[usize], forbidden: &dyn Fn(usize, usize) -> bool, k_normal: f64) -> Option<Vec<[usize; 3]>> {
    let n = idx.len();
    let p: Vec<DVec3> = idx.iter().map(|&i| pts[i]).collect();
    let pn = newell(&p);
    let pn = if pn.length() > 1e-30 { pn.normalize() } else { DVec3::ZERO };
    const INF: f64 = f64::INFINITY;
    let mut w = vec![INF; n * n];
    let mut o = vec![u32::MAX; n * n];
    for i in 0..n - 1 {
        w[i * n + i + 1] = 0.0;
    }
    let tri_w = |i: usize, m: usize, k: usize| -> f64 {
        let nr = tri_normal(p[i], p[m], p[k]);
        let a = nr.length() * 0.5;
        let c = if a > 0.0 && pn != DVec3::ZERO { nr.dot(pn) / (2.0 * a) } else { 1.0 };
        // Area, plus a penalty for a normal that turns away from the loop normal, plus a small
        // term for long edges (keeps slivers out of flat fills).
        let per = (p[i] - p[m]).length() + (p[m] - p[k]).length() + (p[k] - p[i]).length();
        a * (1.0 + k_normal * (1.0 - c)) + 1e-3 * per * per
    };
    for gap in 2..n {
        for i in 0..n - gap {
            let k = i + gap;
            let is_edge = i == 0 && k == n - 1;
            if !is_edge && forbidden(idx[i], idx[k]) {
                continue;
            }
            let mut best = INF;
            let mut bm = u32::MAX;
            for m in i + 1..k {
                let a = w[i * n + m];
                let b = w[m * n + k];
                if a == INF || b == INF {
                    continue;
                }
                let v = a + b + tri_w(i, m, k);
                if v < best {
                    best = v;
                    bm = m as u32;
                }
            }
            w[i * n + k] = best;
            o[i * n + k] = bm;
        }
    }
    if w[n - 1] == INF {
        return None;
    }
    let mut out = Vec::with_capacity(n - 2);
    let mut stack = vec![(0usize, n - 1)];
    while let Some((i, k)) = stack.pop() {
        if k < i + 2 {
            continue;
        }
        let m = o[i * n + k] as usize;
        out.push([idx[i], idx[m], idx[k]]);
        stack.push((i, m));
        stack.push((m, k));
    }
    Some(out)
}

/// Liepa refinement. Corners `0..n` of `pts` are the rim. Returns the new triangle list (indices:
/// rim corners `0..n`, then new vertices `n..`) and, for each new vertex, its blend weights over
/// rim corners.
fn refine_patch(
    pts: &[DVec3],
    mut tris: Vec<[usize; 3]>,
    rim_sigma: &dyn Fn(usize) -> f64,
    forbidden: &dyn Fn(usize, usize) -> bool,
) -> (Vec<[usize; 3]>, Vec<Vec<(usize, f64)>>) {
    let n = pts.len();
    let mut p: Vec<DVec3> = pts.to_vec();
    let mut sigma: Vec<f64> = (0..n).map(rim_sigma).collect();
    let mut parts: Vec<Vec<(usize, f64)>> = (0..n).map(|i| vec![(i, 1.0)]).collect();
    let is_rim_edge = |a: usize, b: usize| a < n && b < n && (a + 1 == b || b + 1 == a || (a.min(b) == 0 && a.max(b) == n - 1));
    let max_verts = 4 * n + 64;
    for _pass in 0..8 {
        let mut split = false;
        let mut next = Vec::with_capacity(tris.len());
        for &t in &tris {
            let c = (p[t[0]] + p[t[1]] + p[t[2]]) / 3.0;
            let sc = (sigma[t[0]] + sigma[t[1]] + sigma[t[2]]) / 3.0;
            let ok = p.len() < max_verts
                && t.iter().all(|&m| {
                    let d = (c - p[m]).length() * std::f64::consts::SQRT_2;
                    d > sc && d > sigma[m]
                });
            if !ok {
                next.push(t);
                continue;
            }
            let v = p.len();
            p.push(c);
            sigma.push(sc);
            let mut acc: HashMap<usize, f64> = HashMap::new();
            for &m in &t {
                for &(r, w) in &parts[m] {
                    *acc.entry(r).or_default() += w / 3.0;
                }
            }
            let mut pv: Vec<(usize, f64)> = acc.into_iter().collect();
            pv.sort_by_key(|x| x.0);
            parts.push(pv);
            next.push([t[0], t[1], v]);
            next.push([t[1], t[2], v]);
            next.push([t[2], t[0], v]);
            split = true;
        }
        tris = next;
        // Relax by edge flips (opposite angle sum > pi).
        for _ in 0..16 {
            let mut emap: HashMap<(usize, usize), Vec<usize>> = HashMap::new();
            for (f, t) in tris.iter().enumerate() {
                for k in 0..3 {
                    let (a, b) = (t[k], t[(k + 1) % 3]);
                    emap.entry((a.min(b), a.max(b))).or_default().push(f);
                }
            }
            let mut flipped = 0;
            let mut touched = vec![false; tris.len()];
            let mut keys: Vec<(usize, usize)> = emap.keys().copied().collect();
            keys.sort_unstable();
            for (a, b) in keys {
                let fs = &emap[&(a, b)];
                if fs.len() != 2 || is_rim_edge(a, b) {
                    continue;
                }
                let (f0, f1) = (fs[0], fs[1]);
                if touched[f0] || touched[f1] {
                    continue;
                }
                let c0 = third(tris[f0], a, b);
                let c1 = third(tris[f1], a, b);
                if c0 == c1 || emap.contains_key(&(c0.min(c1), c0.max(c1))) {
                    continue;
                }
                if c0 < n && c1 < n && forbidden(c0, c1) {
                    continue;
                }
                let ang = |x: usize, y: usize, z: usize| {
                    let (u, v) = ((p[y] - p[x]).normalize_or_zero(), (p[z] - p[x]).normalize_or_zero());
                    u.dot(v).clamp(-1.0, 1.0).acos()
                };
                if ang(c0, a, b) + ang(c1, a, b) <= std::f64::consts::PI + 1e-9 {
                    continue;
                }
                // Keep the orientation: in f0 the edge runs x->y; new faces (c0, x, c1) and (c1, y, c0).
                let t0 = tris[f0];
                let k = (0..3).find(|&k| t0[k] != c0 && t0[(k + 1) % 3] != c0).unwrap();
                let (x, y) = (t0[k], t0[(k + 1) % 3]);
                tris[f0] = [c0, x, c1];
                tris[f1] = [c1, y, c0];
                touched[f0] = true;
                touched[f1] = true;
                flipped += 1;
            }
            if flipped == 0 {
                break;
            }
        }
        if !split {
            break;
        }
    }
    let extra = parts.split_off(n);
    (tris, extra)
}

fn third(t: [usize; 3], a: usize, b: usize) -> usize {
    *t.iter().find(|&&v| v != a && v != b).unwrap()
}
