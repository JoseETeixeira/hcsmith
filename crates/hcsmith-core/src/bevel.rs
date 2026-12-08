//! General edge bevel on a triangle mesh (written from scratch, not ported).
//!
//! Edges are selected by angle: a manifold edge whose two face normals differ by more than
//! `angle_deg`. Around each vertex the fan of face corners is cut into sectors at the selected
//! edges. Each sector gets one new vertex: the vertex moves into the sector along its angle
//! bisector, `width / sin(A/2)` far (A = sector angle), so the new edge is `width` from the old
//! edge on both faces (Blender "Offset" width). Each selected edge gets a strip of `segments`
//! rows with a circular (rational quadratic Bezier) profile. Where 3 or more selected edges meet,
//! a fan patch closes the corner. UVs move with the corners through the affine UV map of each face.
//!
//! Not done: a selected edge that ends at a vertex with no other selected edge (Blender builds a
//! terminal edge there) is dropped from the selection, and so are edges at mesh boundaries.

use crate::model::{CornerVal, CsgMesh};
use crate::{Error, Result};
use glam::{DMat3, DVec2, DVec3};
use serde_json::{Value, json};
use std::collections::HashMap;

#[derive(Clone, Debug)]
pub struct BevelOptions {
    /// Distance of the new edges from the old edge, along the faces (metres).
    pub width: f64,
    /// Rows across each bevelled edge (1 = flat chamfer).
    pub segments: usize,
    /// Edges whose faces meet at more than this angle are bevelled.
    pub angle_deg: f64,
}

impl Default for BevelOptions {
    fn default() -> Self {
        BevelOptions { width: 0.01, segments: 1, angle_deg: 30.0 }
    }
}

/// One corner of the fan at a vertex: face `f`, corner `k` (0..3).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Corner {
    f: usize,
    k: usize,
}

/// Bevel the mesh. Positions in any metric space (the width is in its units). Returns the new
/// mesh and stats. Fails when the width is too large (faces flip).
pub fn bevel(m: &CsgMesh, opt: &BevelOptions) -> Result<(CsgMesh, Value)> {
    if !(opt.width > 0.0) {
        return Err(Error::msg("bevel: width_m must be > 0"));
    }
    let segs = opt.segments.clamp(1, 64);
    let (ids, nw) = crate::topo::weld_map(&m.pos, 0.0);
    let mut wpos = vec![DVec3::ZERO; nw];
    for (i, &c) in ids.iter().enumerate() {
        wpos[c as usize] = m.pos[i];
    }
    // Faces on welded vertices (degenerate faces are kept but take no part in selection).
    let tris: Vec<[u32; 3]> = m.tris.iter().map(|t| [ids[t[0] as usize], ids[t[1] as usize], ids[t[2] as usize]]).collect();
    let nf = tris.len();
    let corner_uv = |f: usize, k: usize| -> CornerVal { m.corner.get(f * 3 + k).cloned().unwrap_or_default() };
    let fnorm: Vec<DVec3> = tris
        .iter()
        .map(|t| (wpos[t[1] as usize] - wpos[t[0] as usize]).cross(wpos[t[2] as usize] - wpos[t[0] as usize]).normalize_or_zero())
        .collect();
    // Directed edges -> corner whose outgoing edge it is.
    let mut out_edge: HashMap<(u32, u32), Vec<Corner>> = HashMap::new();
    for (f, t) in tris.iter().enumerate() {
        for k in 0..3 {
            out_edge.entry((t[k], t[(k + 1) % 3])).or_default().push(Corner { f, k });
        }
    }
    let manifold = |a: u32, b: u32| -> bool {
        out_edge.get(&(a, b)).map(|v| v.len()) == Some(1) && out_edge.get(&(b, a)).map(|v| v.len()) == Some(1)
    };
    let cos_lim = opt.angle_deg.clamp(0.0, 180.0).to_radians().cos();
    let key = |a: u32, b: u32| if a < b { (a, b) } else { (b, a) };
    let mut selected: HashMap<(u32, u32), bool> = HashMap::new();
    for (&(a, b), cs) in &out_edge {
        if a >= b || a == b {
            continue;
        }
        if !manifold(a, b) {
            continue;
        }
        let f1 = cs[0].f;
        let f2 = out_edge[&(b, a)][0].f;
        if fnorm[f1] == DVec3::ZERO || fnorm[f2] == DVec3::ZERO {
            continue;
        }
        if fnorm[f1].dot(fnorm[f2]) < cos_lim {
            selected.insert(key(a, b), true);
        }
    }
    // Vertices on a boundary or a non-manifold edge: no selected edge may touch them.
    let mut bad_vert = vec![false; nw];
    for &(a, b) in out_edge.keys() {
        if !manifold(a, b) {
            bad_vert[a as usize] = true;
            bad_vert[b as usize] = true;
        }
    }
    let selected_before = selected.len();
    loop {
        let mut cnt = vec![0usize; nw];
        for &(a, b) in selected.keys() {
            cnt[a as usize] += 1;
            cnt[b as usize] += 1;
        }
        let drop: Vec<(u32, u32)> = selected
            .keys()
            .copied()
            .filter(|&(a, b)| cnt[a as usize] == 1 || cnt[b as usize] == 1 || bad_vert[a as usize] || bad_vert[b as usize])
            .collect();
        if drop.is_empty() {
            break;
        }
        for e in drop {
            selected.remove(&e);
        }
    }
    let dropped = selected_before - selected.len();
    let is_sel = |a: u32, b: u32| selected.contains_key(&key(a, b));
    if selected.is_empty() {
        return Ok((m.clone(), json!({"bevelled_edges": 0, "dropped_edges": dropped, "faces_before": nf, "faces_after": nf})));
    }
    // Corners per vertex.
    let mut vcorners: Vec<Vec<Corner>> = vec![Vec::new(); nw];
    for (f, t) in tris.iter().enumerate() {
        for k in 0..3 {
            vcorners[t[k] as usize].push(Corner { f, k });
        }
    }
    let corner_angle = |c: Corner| -> f64 {
        let t = tris[c.f];
        let v = wpos[t[c.k] as usize];
        let a = (wpos[t[(c.k + 1) % 3] as usize] - v).normalize_or_zero();
        let b = (wpos[t[(c.k + 2) % 3] as usize] - v).normalize_or_zero();
        a.dot(b).clamp(-1.0, 1.0).acos()
    };
    // Sectors: walk counter-clockwise from a corner whose outgoing edge is selected, across
    // unselected edges, until the incoming edge of a corner is selected.
    let mut sector_of: HashMap<Corner, usize> = HashMap::new();
    struct Sector {
        v: u32,
        corners: Vec<Corner>,
        pos: DVec3,
        /// Selected edge at the start (outgoing of the first corner) and at the end.
        start_to: u32,
        end_to: u32,
    }
    let mut sectors: Vec<Sector> = Vec::new();
    let mut new_pos: Vec<DVec3> = wpos.clone();
    let mut flat_err: Vec<String> = Vec::new();
    for v in 0..nw as u32 {
        for &c0 in &vcorners[v as usize] {
            let t = tris[c0.f];
            if !is_sel(v, t[(c0.k + 1) % 3]) {
                continue;
            }
            let mut chain = vec![c0];
            let mut c = c0;
            let end_to;
            loop {
                let tc = tris[c.f];
                let b = tc[(c.k + 2) % 3];
                if is_sel(v, b) {
                    end_to = b;
                    break;
                }
                // Next corner: the face with outgoing edge v -> b.
                let Some(nx) = out_edge.get(&(v, b)).and_then(|l| l.first()).copied() else {
                    return Err(Error::msg("bevel: internal error (open fan at a selected vertex)"));
                };
                if nx == c0 || chain.len() > vcorners[v as usize].len() {
                    return Err(Error::msg("bevel: internal error (fan does not close)"));
                }
                chain.push(nx);
                c = nx;
            }
            // Bisector: walk half the sector angle along the fan.
            let angs: Vec<f64> = chain.iter().map(|&c| corner_angle(c)).collect();
            let total: f64 = angs.iter().sum();
            let half = total * 0.5;
            let mut acc = 0.0;
            let mut dir = DVec3::ZERO;
            for (i, &c) in chain.iter().enumerate() {
                if acc + angs[i] >= half - 1e-12 || i + 1 == chain.len() {
                    let tc = tris[c.f];
                    let p = wpos[v as usize];
                    let u = (wpos[tc[(c.k + 1) % 3] as usize] - p).normalize_or_zero();
                    let w = wpos[tc[(c.k + 2) % 3] as usize] - p;
                    let w = (w - u * w.dot(u)).normalize_or_zero();
                    let th = (half - acc).clamp(0.0, angs[i]);
                    dir = u * th.cos() + w * th.sin();
                    break;
                }
                acc += angs[i];
            }
            let s = (half).sin();
            if s < 0.05 || dir == DVec3::ZERO {
                flat_err.push(format!("vertex at {:?}: sector angle {:.1} deg", wpos[v as usize].to_array(), total.to_degrees()));
                continue;
            }
            let id = sectors.len();
            for &c in &chain {
                sector_of.insert(c, id);
            }
            let pos = wpos[v as usize] + dir * (opt.width / s);
            sectors.push(Sector { v, corners: chain, pos, start_to: t[(c0.k + 1) % 3], end_to });
        }
    }
    if !flat_err.is_empty() {
        return Err(Error::msg(format!("bevel: a sector is too narrow to offset ({}). Use a larger angle_deg or fix the mesh", flat_err[0])));
    }
    // Output vertices: welded vertices (unchanged where no sector) + one per sector.
    let base_sector = nw;
    for s in &sectors {
        new_pos.push(s.pos);
    }
    let vid_of = |f: usize, k: usize| -> u32 {
        match sector_of.get(&Corner { f, k }) {
            Some(&s) => (base_sector + s) as u32,
            None => tris[f][k],
        }
    };
    // UV of a moved corner: affine UV map of the face (3D plane -> UV).
    let moved_uv = |f: usize, k: usize, to: DVec3| -> CornerVal {
        let t = tris[f];
        let p0 = wpos[t[0] as usize];
        let (e1, e2) = (wpos[t[1] as usize] - p0, wpos[t[2] as usize] - p0);
        let (u0, u1, u2) = (corner_uv(f, 0), corner_uv(f, 1), corner_uv(f, 2));
        let mut cv = corner_uv(f, k);
        // Barycentric of `to` in the face plane.
        let (d00, d01, d11) = (e1.dot(e1), e1.dot(e2), e2.dot(e2));
        let den = d00 * d11 - d01 * d01;
        if den.abs() < 1e-30 {
            return cv;
        }
        let d = to - p0;
        let (d20, d21) = (d.dot(e1), d.dot(e2));
        let b1 = (d11 * d20 - d01 * d21) / den;
        let b2 = (d00 * d21 - d01 * d20) / den;
        let b0 = 1.0 - b1 - b2;
        let uv = DVec2::from(u0.uv) * b0 + DVec2::from(u1.uv) * b1 + DVec2::from(u2.uv) * b2;
        cv.uv = uv.to_array();
        cv
    };
    let mut out = CsgMesh::default();
    let mut new_corner: Vec<CornerVal> = vec![CornerVal::default(); nf * 3];
    for f in 0..nf {
        let t: [u32; 3] = [vid_of(f, 0), vid_of(f, 1), vid_of(f, 2)];
        for k in 0..3 {
            new_corner[f * 3 + k] = if t[k] as usize >= base_sector { moved_uv(f, k, new_pos[t[k] as usize]) } else { corner_uv(f, k) };
        }
        out.tris.push(t);
        out.corner.extend_from_slice(&new_corner[f * 3..f * 3 + 3]);
    }
    // Flip test on the moved faces.
    let mut flipped = 0usize;
    for (f, t) in out.tris.iter().enumerate() {
        if fnorm[f] == DVec3::ZERO {
            continue;
        }
        let n = (new_pos[t[1] as usize] - new_pos[t[0] as usize]).cross(new_pos[t[2] as usize] - new_pos[t[0] as usize]);
        // A face can also turn half a turn in its plane (normal unchanged): its edges reverse.
        let o = tris[f];
        let rev = (0..3).any(|k| {
            let (a, b) = (k, (k + 1) % 3);
            (new_pos[t[b] as usize] - new_pos[t[a] as usize]).dot(wpos[o[b] as usize] - wpos[o[a] as usize]) <= 0.0
        });
        if n.dot(fnorm[f]) <= 0.0 || rev {
            flipped += 1;
        }
    }
    if flipped > 0 {
        let mut min_sel = f64::INFINITY;
        for &(a, b) in selected.keys() {
            min_sel = min_sel.min((wpos[a as usize] - wpos[b as usize]).length());
        }
        return Err(Error::msg(format!(
            "bevel: width_m {} is too large: {flipped} faces flip. Use a smaller width_m (the shortest bevelled edge is {:.4} m; faces next to the edges must be wider than width_m)",
            opt.width, min_sel
        )));
    }
    // Profiles: points from sector a to sector b at vertex v (both ends included).
    let mut profiles: HashMap<(usize, usize), Vec<u32>> = HashMap::new();
    let mut profile = |sa: usize, sb: usize, new_pos: &mut Vec<DVec3>| -> Vec<u32> {
        let (lo, hi) = if sa < sb { (sa, sb) } else { (sb, sa) };
        let pts = profiles
            .entry((lo, hi))
            .or_insert_with(|| {
                let v = wpos[sectors[lo].v as usize];
                let (p0, p2) = (sectors[lo].pos, sectors[hi].pos);
                // Control point: on the bevelled edge line, level with the two profile ends, so the
                // arc lies in the cross-section of the edge. At a vertex with 2 sectors both edges
                // are between them: use their mean direction.
                let (sl, sh) = (&sectors[lo], &sectors[hi]);
                let mut dirs = Vec::new();
                if sl.end_to == sh.start_to {
                    dirs.push((wpos[sl.end_to as usize] - v).normalize_or_zero());
                }
                if sh.end_to == sl.start_to {
                    dirs.push((wpos[sh.end_to as usize] - v).normalize_or_zero());
                }
                let e = match dirs.len() {
                    1 => dirs[0],
                    2 => (dirs[0] - dirs[1]).normalize_or_zero(),
                    _ => DVec3::ZERO,
                };
                let c = v + e * (0.5 * ((p0 - v).dot(e) + (p2 - v).dot(e)));
                let mut l = vec![(base_sector + lo) as u32];
                let (a, b) = ((p0 - c).normalize_or_zero(), (p2 - c).normalize_or_zero());
                let phi = a.dot(b).clamp(-1.0, 1.0).acos();
                let wgt = (phi * 0.5).sin().max(1e-3);
                for i in 1..segs {
                    let t = i as f64 / segs as f64;
                    let (b0, b1, b2) = ((1.0 - t) * (1.0 - t), 2.0 * t * (1.0 - t) * wgt, t * t);
                    let p = (p0 * b0 + c * b1 + p2 * b2) / (b0 + b1 + b2);
                    new_pos.push(p);
                    l.push((new_pos.len() - 1) as u32);
                }
                l.push((base_sector + hi) as u32);
                l
            })
            .clone();
        if sa < sb { pts } else { pts.into_iter().rev().collect() }
    };
    let lerp = |a: &CornerVal, b: &CornerVal, t: f64| -> CornerVal { a.clone() * (1.0 - t) + b.clone() * t };
    // Strips.
    let mut strip_faces = 0usize;
    let mut sel_edges: Vec<(u32, u32)> = selected.keys().copied().collect();
    sel_edges.sort_unstable();
    for &(a0, b0) in &sel_edges {
        // f1 has a -> b.
        let c1 = out_edge[&(a0, b0)][0];
        let c2 = out_edge[&(b0, a0)][0];
        let c1u = c1; // corner of f1 at a0
        let c1v = Corner { f: c1.f, k: (c1.k + 1) % 3 };
        let c2v = c2; // corner of f2 at v (f2 has v -> u)
        let c2u = Corner { f: c2.f, k: (c2.k + 1) % 3 };
        let (s1u, s2u, s1v, s2v) = (sector_of[&c1u], sector_of[&c2u], sector_of[&c1v], sector_of[&c2v]);
        let pu = profile(s1u, s2u, &mut new_pos);
        let pv = profile(s1v, s2v, &mut new_pos);
        let (uv1u, uv2u) = (&new_corner[c1u.f * 3 + c1u.k], &new_corner[c2u.f * 3 + c2u.k]);
        let (uv1v, uv2v) = (&new_corner[c1v.f * 3 + c1v.k], &new_corner[c2v.f * 3 + c2v.k]);
        for k in 0..segs {
            let (t0, t1) = (k as f64 / segs as f64, (k + 1) as f64 / segs as f64);
            let (uk, uk1, vk, vk1) = (pu[k], pu[k + 1], pv[k], pv[k + 1]);
            let (cu0, cu1) = (lerp(uv1u, uv2u, t0), lerp(uv1u, uv2u, t1));
            let (cv0, cv1) = (lerp(uv1v, uv2v, t0), lerp(uv1v, uv2v, t1));
            let mut mat = corner_uv(c1.f, 0).mat;
            if t0 >= 0.5 {
                mat = corner_uv(c2.f, 0).mat;
            }
            let fix = |mut c: CornerVal| {
                c.mat = mat;
                c
            };
            out.tris.push([vk, uk, uk1]);
            out.corner.extend([fix(cv0.clone()), fix(cu0.clone()), fix(cu1.clone())]);
            out.tris.push([vk, uk1, vk1]);
            out.corner.extend([fix(cv0), fix(cu1), fix(cv1)]);
            strip_faces += 2;
        }
    }
    // Corner patches where 3 or more sectors meet.
    let mut by_vert: HashMap<u32, Vec<usize>> = HashMap::new();
    for (i, s) in sectors.iter().enumerate() {
        by_vert.entry(s.v).or_default().push(i);
    }
    let mut verts: Vec<u32> = by_vert.keys().copied().collect();
    verts.sort_unstable();
    let mut patches = 0usize;
    for v in verts {
        let ss = &by_vert[&v];
        if ss.len() < 3 {
            continue;
        }
        // Order the sectors: the next sector starts at the edge where this one ends.
        let mut order = vec![ss[0]];
        while order.len() < ss.len() {
            let cur = &sectors[*order.last().unwrap()];
            let Some(&nx) = ss.iter().find(|&&j| sectors[j].start_to == cur.end_to) else { break };
            if nx == order[0] {
                break;
            }
            order.push(nx);
        }
        if order.len() != ss.len() {
            return Err(Error::msg("bevel: internal error (sector ring at a corner does not close)"));
        }
        let mut ring: Vec<u32> = Vec::new();
        let mut ring_uv: Vec<CornerVal> = Vec::new();
        for (i, &s) in order.iter().enumerate() {
            let nx = order[(i + 1) % order.len()];
            let p = profile(s, nx, &mut new_pos);
            let c0 = sectors[s].corners[sectors[s].corners.len() - 1];
            let c1 = sectors[nx].corners[0];
            let (ua, ub) = (new_corner[c0.f * 3 + c0.k].clone(), new_corner[c1.f * 3 + c1.k].clone());
            for (j, &pid) in p[..p.len() - 1].iter().enumerate() {
                ring.push(pid);
                ring_uv.push(lerp(&ua, &ub, j as f64 / segs as f64));
            }
        }
        // Mean normal of the sectors (the patch faces outward like them).
        let mut nsum = DVec3::ZERO;
        let mut mat = 0.0;
        for &s in &order {
            for &c in &sectors[s].corners {
                nsum += fnorm[c.f];
            }
            mat = corner_uv(sectors[s].corners[0].f, 0).mat;
        }
        let c = wpos[v as usize];
        let center = if ring.len() == 3 {
            None
        } else {
            // Sphere centre: width inside every sector plane; patch centre on that sphere.
            let mut mm = DMat3::ZERO;
            let mut rhs = DVec3::ZERO;
            for &s in &order {
                let n = sectors[s].corners.iter().fold(DVec3::ZERO, |a, &c| a + fnorm[c.f]).normalize_or_zero();
                mm += DMat3::from_cols(n * n.x, n * n.y, n * n.z);
                rhs += n * (-opt.width);
            }
            let cen: DVec3 = ring.iter().map(|&i| new_pos[i as usize]).sum::<DVec3>() / ring.len() as f64;
            let sphere = if mm.determinant().abs() > 1e-6 && segs > 1 { Some(c + mm.inverse() * rhs) } else { None };
            let p = match sphere {
                Some(o) => {
                    let d = (cen - o).normalize_or_zero();
                    if d == DVec3::ZERO { cen } else { o + d * opt.width }
                }
                None => cen,
            };
            new_pos.push(p);
            Some(((new_pos.len() - 1) as u32, sphere))
        };
        let mut uvc = ring_uv.iter().fold(CornerVal::default(), |a, b| a + b.clone()) * (1.0 / ring_uv.len() as f64);
        uvc.mat = mat;
        let n = ring.len();
        let mut tri_list: Vec<([u32; 3], [CornerVal; 3])> = Vec::new();
        match center {
            None => tri_list.push(([ring[0], ring[1], ring[2]], [ring_uv[0].clone(), ring_uv[1].clone(), ring_uv[2].clone()])),
            Some((ci, sphere)) => {
                // Inner rings toward the centre (round corners): each point between the outer ring
                // and the centre, at the interpolated distance from the sphere centre.
                let levels = if sphere.is_some() { segs / 2 } else { 0 };
                let mut cur = ring.clone();
                let mut cur_uv = ring_uv.clone();
                let cp = new_pos[ci as usize];
                for l in 1..=levels {
                    let t = l as f64 / (levels + 1) as f64;
                    let mut nxt = Vec::with_capacity(n);
                    let mut nxt_uv = Vec::with_capacity(n);
                    for i in 0..n {
                        let q = new_pos[ring[i] as usize];
                        let mut p = q.lerp(cp, t);
                        if let Some(o) = sphere {
                            let r = (q - o).length() * (1.0 - t) + (cp - o).length() * t;
                            let d = (p - o).normalize_or_zero();
                            if d != DVec3::ZERO {
                                p = o + d * r;
                            }
                        }
                        new_pos.push(p);
                        nxt.push((new_pos.len() - 1) as u32);
                        nxt_uv.push(lerp(&ring_uv[i], &uvc, t));
                    }
                    for i in 0..n {
                        let j = (i + 1) % n;
                        tri_list.push(([nxt[i], cur[i], cur[j]], [nxt_uv[i].clone(), cur_uv[i].clone(), cur_uv[j].clone()]));
                        tri_list.push(([nxt[i], cur[j], nxt[j]], [nxt_uv[i].clone(), cur_uv[j].clone(), nxt_uv[j].clone()]));
                    }
                    cur = nxt;
                    cur_uv = nxt_uv;
                }
                for i in 0..n {
                    let j = (i + 1) % n;
                    tri_list.push(([ci, cur[i], cur[j]], [uvc.clone(), cur_uv[i].clone(), cur_uv[j].clone()]));
                }
            }
        }
        let pn: DVec3 = tri_list
            .iter()
            .map(|(t, _)| (new_pos[t[1] as usize] - new_pos[t[0] as usize]).cross(new_pos[t[2] as usize] - new_pos[t[0] as usize]))
            .sum();
        let flip = pn.dot(nsum) < 0.0;
        for (mut t, mut cv) in tri_list {
            if flip {
                t.swap(1, 2);
                cv.swap(1, 2);
            }
            for x in cv.iter_mut() {
                x.mat = mat;
            }
            out.tris.push(t);
            out.corner.extend(cv);
        }
        patches += 1;
    }
    out.pos = new_pos;
    let st = json!({"bevelled_edges": selected.len(), "dropped_edges": dropped, "sectors": sectors.len(), "corner_patches": patches,
                    "strip_faces": strip_faces, "faces_before": nf, "faces_after": out.tris.len()});
    Ok((out, st))
}
