//! CSG helpers for agents: shells and contacts between parts (`check`), a part that grows until it
//! goes into another part (`extend`), the near-tangent contact fix of `boolean`, and the cut history
//! that finds a union that fills an earlier cut. All positions are Z-up world metres unless named.

use crate::builtin::{edit_prims, local_to_zup, op, sel};
use crate::bvh::{Aabb, Bvh, closest_point_triangle, tri_tri_intersect};
use crate::model::CsgMesh;
use crate::ops::{Args, Ctx, PType, Param, Registry, opt, req, round4, round6};
use crate::{Error, Result};
use glam::DVec3;
use serde_json::{Value, json};
use std::f64::consts::PI;

/// Generalized winding number of a closed triangle surface at `p` (1 inside, 0 outside).
pub fn winding_number(p: DVec3, tris: &[[DVec3; 3]]) -> f64 {
    let mut w = 0.0;
    for t in tris {
        let (a, b, c) = (t[0] - p, t[1] - p, t[2] - p);
        let (la, lb, lc) = (a.length(), b.length(), c.length());
        let num = a.dot(b.cross(c));
        let den = la * lb * lc + a.dot(b) * lc + b.dot(c) * la + c.dot(a) * lb;
        w += 2.0 * num.atan2(den);
    }
    w / (4.0 * PI)
}

pub fn inside(p: DVec3, tris: &[[DVec3; 3]]) -> bool {
    winding_number(p, tris) > 0.5
}

pub fn tri_list(pos: &[DVec3], tris: &[[u32; 3]]) -> Vec<[DVec3; 3]> {
    tris.iter().map(|t| [pos[t[0] as usize], pos[t[1] as usize], pos[t[2] as usize]]).collect()
}

fn tri_normal(t: &[DVec3; 3]) -> DVec3 {
    (t[1] - t[0]).cross(t[2] - t[0]).normalize_or_zero()
}

fn ball(p: DVec3, r: f64) -> Aabb {
    let mut b = Aabb::empty();
    b.grow(p - DVec3::splat(r));
    b.grow(p + DVec3::splat(r));
    b
}

/// Closest surface point to `p` within `max_d`, and the mean unit normal of the triangles that are
/// (within a small tolerance) as near as the closest one (a pseudo-normal at edges and corners).
fn nearest_with_normal(bvh: &Bvh, p: DVec3, max_d: f64) -> Option<(DVec3, f64, DVec3)> {
    let h = bvh.closest(p, max_d)?;
    let d = h.t;
    let eps = 1e-9 + 1e-6 * d;
    let mut n = DVec3::ZERO;
    bvh.query_box(&ball(p, d + eps), |i| {
        let t = &bvh.tris[i];
        let (q, _) = closest_point_triangle(p, t[0], t[1], t[2]);
        if (q - p).length() <= d + eps {
            n += tri_normal(t);
        }
    });
    let n = if n.length_squared() > 0.0 { n.normalize() } else { tri_normal(&bvh.tris[h.tri]) };
    Some((h.point, d, n))
}

/// Move every vertex of `m` that lies within `tol` of the surface of `other` to `overlap` from that
/// surface: inside `other` when `into`, else outside. Returns (moved vertices, largest move).
pub fn nudge_near_surface(m: &mut CsgMesh, other: &Bvh, tol: f64, overlap: f64, into: bool) -> (usize, f64) {
    let (mut n, mut mx) = (0usize, 0.0f64);
    for p in m.pos.iter_mut() {
        if let Some((q, d, nrm)) = nearest_with_normal(other, *p, tol) {
            if d <= tol {
                let np = if into { q - nrm * overlap } else { q + nrm * overlap };
                mx = mx.max((np - *p).length());
                *p = np;
                n += 1;
            }
        }
    }
    (n, mx)
}

/// Count the vertices of `m` within `tol` of the surface of `other` (no change).
pub fn count_near_surface(m: &CsgMesh, other: &Bvh, tol: f64) -> usize {
    m.pos.iter().filter(|p| other.closest(**p, tol).is_some()).count()
}

pub fn csg_bvh(m: &CsgMesh) -> Bvh {
    Bvh::new(tri_list(&m.pos, &m.tris))
}

pub fn csg_volume(m: &CsgMesh) -> f64 {
    m.tris.iter().map(|t| m.pos[t[0] as usize].dot(m.pos[t[1] as usize].cross(m.pos[t[2] as usize])) / 6.0).sum()
}

/// One shell (connected part) of an object, in world space.
pub struct Shell {
    pub label: String,
    pub object: String,
    pub tris: Vec<[DVec3; 3]>,
    pub bb: Aabb,
    pub stats: crate::inspect::MeshStats,
}

/// Split the world triangles of a node into shells (faces joined by welded vertices), in the order
/// of their first triangle.
pub fn node_shells(scene: &crate::scene::Scene, node: usize) -> Result<Vec<Shell>> {
    let name = scene.node_name(node);
    let (pos, tris) = crate::inspect::object_world_tris(scene, node)?;
    let (map, nw) = crate::topo::weld_map(&pos, crate::inspect::DEFAULT_WELD_M);
    let wt: Vec<[u32; 3]> = tris.iter().map(|t| [map[t[0] as usize], map[t[1] as usize], map[t[2] as usize]]).collect();
    let (lab, _) = crate::topo::shells(&wt, nw);
    let mut order: Vec<u32> = Vec::new();
    let mut groups: Vec<Vec<[u32; 3]>> = Vec::new();
    for (k, t) in tris.iter().enumerate() {
        let l = lab[k];
        let g = match order.iter().position(|&x| x == l) {
            Some(g) => g,
            None => {
                order.push(l);
                groups.push(vec![]);
                groups.len() - 1
            }
        };
        groups[g].push(*t);
    }
    let many = groups.len() > 1;
    let mut out = Vec::new();
    for (g, ts) in groups.iter().enumerate() {
        let tl = tri_list(&pos, ts);
        let mut bb = Aabb::empty();
        for t in &tl {
            for p in t {
                bb.grow(*p);
            }
        }
        let stats = crate::inspect::analyze_tris(&pos, ts, crate::inspect::DEFAULT_WELD_M, false);
        out.push(Shell { label: if many { format!("{name}#{g}") } else { name.clone() }, object: name.clone(), tris: tl, bb, stats });
    }
    Ok(out)
}

fn intersects(a: &Shell, b: &Shell, bvh_b: &Bvh) -> bool {
    for t in &a.tris {
        let mut bb = Aabb::empty();
        for p in t {
            bb.grow(*p);
        }
        if !bb.overlaps(&b.bb) {
            continue;
        }
        let mut hit = false;
        bvh_b.query_box(&bb, |j| {
            if !hit && tri_tri_intersect(t, &bvh_b.tris[j]) {
                hit = true;
            }
        });
        if hit {
            return true;
        }
    }
    false
}

fn shell_csg(s: &Shell) -> CsgMesh {
    let raw: Vec<DVec3> = s.tris.iter().flat_map(|t| t.iter().copied()).collect();
    let (map, nw) = crate::topo::weld_map(&raw, crate::inspect::DEFAULT_WELD_M);
    let mut pos = vec![DVec3::ZERO; nw];
    for (i, &m) in map.iter().enumerate() {
        pos[m as usize] = raw[i];
    }
    let tris: Vec<[u32; 3]> = (0..s.tris.len()).map(|k| [map[3 * k], map[3 * k + 1], map[3 * k + 2]]).collect();
    CsgMesh { pos, tris, corner: vec![Default::default(); 3 * s.tris.len()] }
}

/// Volume of the intersection of two closed shells, or None when the boolean cannot run.
fn overlap_volume(a: &Shell, b: &Shell) -> Option<f64> {
    if !a.stats.watertight || !b.stats.watertight {
        return None;
    }
    // An empty intersection makes boolmesh return an error ("empty pos matrix"): volume 0.
    Some(crate::model::csg(&shell_csg(a), &shell_csg(b), crate::model::BoolOp::Intersect).map(|x| csg_volume(&x)).unwrap_or(0.0))
}

/// Smallest vertex-to-surface distance between two shells (both ways), up to `max_d`.
fn min_distance(a: &Shell, b: &Shell, bvh_a: &Bvh, bvh_b: &Bvh, max_d: f64) -> Option<f64> {
    let mut best: Option<f64> = None;
    let mut probe = |pts: &[[DVec3; 3]], bvh: &Bvh| {
        for t in pts {
            for p in t {
                let lim = best.unwrap_or(max_d);
                if let Some(h) = bvh.closest(*p, lim) {
                    best = Some(best.map_or(h.t, |x: f64| x.min(h.t)));
                }
            }
        }
    };
    probe(&a.tris, bvh_b);
    probe(&b.tris, bvh_a);
    best
}

struct Dsu(Vec<usize>);
impl Dsu {
    fn find(&mut self, x: usize) -> usize {
        let mut r = x;
        while self.0[r] != r {
            r = self.0[r];
        }
        let mut y = x;
        while self.0[y] != r {
            let n = self.0[y];
            self.0[y] = r;
            y = n;
        }
        r
    }
    fn union(&mut self, a: usize, b: usize) {
        let (ra, rb) = (self.find(a), self.find(b));
        if ra != rb {
            self.0[ra.max(rb)] = ra.min(rb);
        }
    }
}

fn r3(v: DVec3) -> Value {
    json!([round4(v.x), round4(v.y), round4(v.z)])
}

/// The `check` op: shells of the selected objects and the contacts between them.
fn check_op(ctx: &mut Ctx, a: &Args) -> Result<Value> {
    let nodes = sel(ctx, a, "objects")?;
    let gap = a.num("gap_m").max(0.0);
    let touch = a.num("touch_m").max(0.0);
    let mut shells: Vec<Shell> = Vec::new();
    for n in nodes {
        if ctx.scene.node_mesh(n).is_none() {
            continue;
        }
        shells.extend(node_shells(&ctx.scene, n)?);
    }
    if shells.is_empty() {
        return Err(Error::msg("op 'check': the selected objects have no triangles"));
    }
    let bvhs: Vec<Bvh> = shells.iter().map(|s| Bvh::new(s.tris.clone())).collect();
    let mut contacts = Vec::new();
    let mut dsu = Dsu((0..shells.len()).collect());
    for i in 0..shells.len() {
        for j in i + 1..shells.len() {
            let (a_, b_) = (&shells[i], &shells[j]);
            let mut ea = a_.bb;
            ea.lo -= DVec3::splat(gap);
            ea.hi += DVec3::splat(gap);
            if !ea.overlaps(&b_.bb) {
                continue;
            }
            let state;
            let mut dist = 0.0;
            if intersects(a_, b_, &bvhs[j]) && overlap_volume(a_, b_).is_none_or(|v| v > 1e-9) {
                state = "overlap".to_string();
            } else if intersects(a_, b_, &bvhs[j]) {
                state = "touch".to_string();
            } else if b_.stats.watertight && inside(a_.tris[0][0], &b_.tris) {
                state = format!("{} inside {}", a_.label, b_.label);
            } else if a_.stats.watertight && inside(b_.tris[0][0], &a_.tris) {
                state = format!("{} inside {}", b_.label, a_.label);
            } else {
                match min_distance(a_, b_, &bvhs[i], &bvhs[j], gap.max(touch)) {
                    Some(d) if d <= touch => {
                        state = "touch".to_string();
                        dist = d;
                    }
                    Some(d) => {
                        state = "gap".to_string();
                        dist = d;
                    }
                    None => continue,
                }
            }
            if state != "gap" {
                dsu.union(i, j);
            }
            let mut c = json!({"a": a_.label, "b": b_.label, "state": state});
            if state == "gap" || state == "touch" {
                c["distance_m"] = json!(round6(dist));
            }
            contacts.push(c);
        }
    }
    let mut groups: Vec<Vec<String>> = Vec::new();
    let mut gid: Vec<usize> = Vec::new();
    for i in 0..shells.len() {
        let r = dsu.find(i);
        match gid.iter().position(|&x| x == r) {
            Some(g) => groups[g].push(shells[i].label.clone()),
            None => {
                gid.push(r);
                groups.push(vec![shells[i].label.clone()]);
            }
        }
    }
    let list: Vec<Value> = shells
        .iter()
        .map(|s| {
            let mut o = json!({"shell": s.label, "tris": s.stats.tris, "bbox_min_m": r3(s.bb.lo), "bbox_max_m": r3(s.bb.hi),
                               "watertight": s.stats.watertight, "volume_m3": round6(s.stats.signed_volume_m3)});
            if let Some(g) = s.stats.genus {
                o["genus"] = json!(g);
            }
            o
        })
        .collect();
    // Nearest distance between each pair of groups (shows how far a part must move or grow).
    let mut group_gaps = Vec::new();
    let gi: Vec<usize> = (0..shells.len()).map(|i| dsu.find(i)).collect();
    for x in 0..gid.len() {
        for y in x + 1..gid.len() {
            let mut best: Option<(f64, usize, usize)> = None;
            for i in (0..shells.len()).filter(|&i| gi[i] == gid[x]) {
                for j in (0..shells.len()).filter(|&j| gi[j] == gid[y]) {
                    if let Some(d) = min_distance(&shells[i], &shells[j], &bvhs[i], &bvhs[j], f64::INFINITY) {
                        if best.is_none_or(|b| d < b.0) {
                            best = Some((d, i, j));
                        }
                    }
                }
            }
            if let Some((d, i, j)) = best {
                group_gaps.push(json!({"a": shells[i].label, "b": shells[j].label, "distance_m": round6(d)}));
            }
        }
    }
    let touching = contacts.iter().filter(|c| c["state"] == "touch").count();
    let gaps = contacts.iter().filter(|c| c["state"] == "gap").count();
    if groups.len() > 1 {
        ctx.warn(format!("check: {} groups of parts do not overlap each other (a union gives {} shells): {}", groups.len(), groups.len(), groups.iter().map(|g| format!("[{}]", g.join(", "))).collect::<Vec<_>>().join(" ")));
    }
    if touching > 0 {
        ctx.warn(format!("check: {touching} pairs only touch (distance <= touch_m). A union of parts that only touch is often not watertight: make them overlap (extend, or move one part a little into the other)"));
    }
    Ok(json!({"shells": list, "contacts": contacts, "groups": groups, "group_gaps": group_gaps, "summary": {"shells": shells.len(), "groups": groups.len(), "touch_pairs": touching, "gap_pairs": gaps}}))
}

/// Direction of `extend` for one shell.
enum Dir {
    Fixed(DVec3),
    Outward(DVec3),
}

fn parse_dir(a: &Args) -> Result<Dir> {
    let v = a.raw("direction");
    if let Some(s) = v.as_str() {
        if s == "outward" {
            let c = a.opt_vec3("center_m").ok_or_else(|| Error::msg("op 'extend': direction \"outward\" needs center_m (the point that the parts point away from)"))?;
            return Ok(Dir::Outward(c));
        }
        return Ok(Dir::Fixed(crate::model::axis_vec(s).map_err(|_| Error::msg(format!("op 'extend': bad direction '{s}'. Valid: +X, -X, +Y, -Y, +Z, -Z, outward, or [x,y,z]")))?));
    }
    if let Some(arr) = v.as_array() {
        if arr.len() == 3 && arr.iter().all(|x| x.is_number()) {
            let d = DVec3::new(arr[0].as_f64().unwrap(), arr[1].as_f64().unwrap(), arr[2].as_f64().unwrap());
            if d.length() < 1e-12 {
                return Err(Error::msg("op 'extend': direction must not be [0,0,0]"));
            }
            return Ok(Dir::Fixed(d.normalize()));
        }
    }
    Err(Error::msg("op 'extend': direction must be +X, -X, +Y, -Y, +Z, -Z, outward, or [x,y,z]"))
}

/// The `extend` op: move the far end of each shell of an object along a direction, so that it goes
/// `overlap_m` into the target object.
fn extend_op(ctx: &mut Ctx, a: &Args) -> Result<Value> {
    let n = ctx.scene.find_object(&a.str("object"))?;
    let t = ctx.scene.find_object(&a.str("to"))?;
    if n == t {
        return Err(Error::msg("op 'extend': object and to must be different objects"));
    }
    if ctx.scene.node_skin(n).is_some() {
        return Err(Error::msg("op 'extend': the object is skinned; extend works on static meshes"));
    }
    let overlap = a.num("overlap_m");
    if overlap <= 0.0 {
        return Err(Error::msg("op 'extend': overlap_m must be > 0"));
    }
    let dir = parse_dir(a)?;
    let (tp, tt) = crate::inspect::object_world_tris(&ctx.scene, t)?;
    let target = tri_list(&tp, &tt);
    if target.is_empty() {
        return Err(Error::msg("op 'extend': the target has no triangles"));
    }
    let tbvh = Bvh::new(target.clone());
    let (pos, tris) = crate::inspect::object_world_tris(&ctx.scene, n)?;
    let (map, nw) = crate::topo::weld_map(&pos, crate::inspect::DEFAULT_WELD_M);
    let wt: Vec<[u32; 3]> = tris.iter().map(|q| [map[q[0] as usize], map[q[1] as usize], map[q[2] as usize]]).collect();
    let (lab, _) = crate::topo::shells(&wt, nw);
    // Shell label of each raw vertex (from its triangles; `shells` gives one label per triangle),
    // and the shells in order of first use.
    let mut vlab: Vec<Option<u32>> = vec![None; pos.len()];
    let mut order: Vec<u32> = Vec::new();
    for (k, q) in tris.iter().enumerate() {
        for &v in q {
            vlab[v as usize] = Some(lab[k]);
        }
        if !order.contains(&lab[k]) {
            order.push(lab[k]);
        }
    }
    let tname = ctx.scene.node_name(t);
    let oname = ctx.scene.node_name(n);
    let mut delta = vec![DVec3::ZERO; pos.len()];
    let mut report = Vec::new();
    for (si, &l) in order.iter().enumerate() {
        let vs: Vec<usize> = (0..pos.len()).filter(|&i| vlab[i] == Some(l)).collect();
        let d = match &dir {
            Dir::Fixed(d) => *d,
            Dir::Outward(c) => {
                let cen = vs.iter().map(|&i| pos[i]).sum::<DVec3>() / vs.len() as f64;
                let v = cen - *c;
                let mut bb = Aabb::empty();
                for &i in &vs {
                    bb.grow(pos[i]);
                }
                if v.length() < 1e-9 || v.length() < 0.05 * (bb.hi - bb.lo).length() {
                    return Err(Error::msg(format!(
                        "op 'extend': shell {si} of '{oname}' is centred on center_m, so \"outward\" has no direction (parts joined at the centre are one shell). Extend one part first (direction +X ... -Z or [x,y,z]), then make the copies with array"
                    )));
                }
                v.normalize()
            }
        };
        let proj: Vec<f64> = vs.iter().map(|&i| pos[i].dot(d)).collect();
        let pmax = proj.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let pmin = proj.iter().cloned().fold(f64::INFINITY, f64::min);
        let ends: Vec<usize> = vs.iter().zip(&proj).filter(|(_, p)| **p >= pmax - 1e-5).map(|(i, _)| *i).collect();
        // Shift for each end vertex: case 1 = before the target (enter), 2 = inside, 3 = past the target.
        let (mut s12, mut s3): (Option<f64>, Option<f64>) = (None, None);
        let mut thin = false;
        for &i in &ends {
            let p = pos[i];
            if inside(p, &target) {
                let depth = tbvh.raycast(p, -d, 0.0, f64::INFINITY).map(|h| h.t).unwrap_or(0.0);
                let s = overlap - depth;
                s12 = Some(s12.map_or(s, |x: f64| x.max(s)));
            } else if let Some(h) = tbvh.raycast(p, d, 0.0, f64::INFINITY) {
                let mut s = h.t + overlap;
                if let Some(e) = tbvh.raycast(p, d, h.t + 1e-9, f64::INFINITY) {
                    if s >= e.t {
                        s = 0.5 * (h.t + e.t);
                        thin = true;
                    }
                }
                s12 = Some(s12.map_or(s, |x: f64| x.max(s)));
            } else if let Some(h) = tbvh.raycast(p, -d, 0.0, f64::INFINITY).filter(|h| h.t < pmax - pmin - 1e-9) {
                let s = -h.t - overlap;
                s3 = Some(s3.map_or(s, |x: f64| x.min(s)));
            } else {
                return Err(Error::msg(format!(
                    "op 'extend': the line from the end of '{oname}' (shell {si}) along [{:.3}, {:.3}, {:.3}] does not meet '{tname}' (when '{tname}' is behind the part, use the opposite direction). Give another direction, or move the part first",
                    d.x, d.y, d.z
                )));
            }
        }
        let shift = s12.or(s3).unwrap_or(0.0);
        if shift < 0.0 && -shift >= pmax - pmin - 1e-9 {
            return Err(Error::msg(format!("op 'extend': '{oname}' (shell {si}) would get shorter than zero ({:.4} m back, its length along the direction is {:.4} m). Its far end is already deep in or past '{tname}'", -shift, pmax - pmin)));
        }
        if thin {
            ctx.warn(format!("extend: '{tname}' is thinner than overlap_m along the direction; the end of '{oname}' (shell {si}) stops in the middle of it"));
        }
        for &i in &ends {
            delta[i] = d * shift;
        }
        let end_c = ends.iter().map(|&i| pos[i]).sum::<DVec3>() / ends.len() as f64 + d * shift;
        report.push(json!({"shell": si, "direction": r3(d), "moved_vertices": ends.len(), "shift_m": round6(shift), "end_center_m": r3(end_c), "into_target_m": round6(if thin { 0.0 } else { overlap })}));
    }
    // Write back (same primitive order as object_world_tris).
    let m = local_to_zup(&ctx.scene, n);
    let minv = m.inverse();
    let mut off = 0usize;
    edit_prims(&mut ctx.scene, n, |md| {
        for i in 0..md.vertex_count() {
            let dl = delta[off + i];
            if dl != DVec3::ZERO {
                let w = m.transform_point3(md.pos(i).as_dvec3()) + dl;
                md.attr_mut("POSITION").unwrap().set_vec3(i, minv.transform_point3(w).as_vec3());
            }
        }
        off += md.vertex_count();
        Ok(Value::Null)
    })?;
    Ok(json!({"object": oname, "to": tname, "shells": report}))
}

pub fn register_extend(reg: &mut Registry) {
    reg.add(op(
        "extend",
        "model",
        "Make a part longer or shorter until its far end (along direction) goes overlap_m into the object to: a strut to a ring, a leg to a floor. Only the end vertices move (flat ends: cylinder, box, extrude). Each shell moves on its own; outward = from center_m to each shell. Extend one part, then array it. result: shift_m, end_center_m.",
        vec![
            req("object", PType::Str, "the part"),
            req("to", PType::Str, "object to reach"),
            Param { name: "direction", ty: PType::Any, default: None, choices: &[], doc: "+X ... -Z, [x,y,z] or outward" },
            opt("center_m", PType::Vec3, Value::Null, "outward: centre point"),
            opt("overlap_m", PType::Num, json!(0.005), "depth into to, metres"),
        ],
        extend_op,
    ));
}

pub fn register_check(reg: &mut Registry) {
    reg.add(op(
        "check",
        "check",
        "Shells (connected parts) of objects and their contacts; use it before a union. Pairs nearer than gap_m: overlap (a union joins them), A inside B, touch (no overlap: a union is not watertight there) or gap (distance_m). groups = shells that overlap or touch (a union of 2 groups gives 2 shells); group_gaps = distance between groups. Each shell: tris, bbox, watertight, volume_m3, genus (through holes).",
        vec![
            opt("objects", PType::StrList, json!("*"), "object name, glob with * or ? , or \"*\" for all objects"),
            opt("gap_m", PType::Num, json!(0.05), "metres"),
            opt("touch_m", PType::Num, json!(0.0001), "metres"),
        ],
        check_op,
    ));
}

/// Earlier cuts of an object (boolean difference), in the local space of its mesh.
#[derive(Clone, Default)]
pub struct CutHistory {
    pub cuts: Vec<(String, CsgMesh)>,
}
