//! `sculpt_displace` (hcsmith, not a Blender port): an exact displacement for scripted work, so that an agent does
//! not need many brush strokes. Each vertex moves once, by factor f = falloff(distance from its start position to
//! the path on the surface, radius) x (1 - mask), 0 outside the region and on the back side (vertex normal against
//! the surface normal at the nearest path point):
//! - `displacement_m`: along the start vertex normal by displacement x f (a groove or a ridge along a path, a dent
//!   or a bump at one point). The depth on the path is exact (f = 1 there).
//! - `to_surface`: toward a reference surface by amount x f: "fit" = the least-squares surface that the start
//!   positions around the path give (the noise measure of `sculpt_stroke` smooth), or the name of an object (the
//!   nearest point of its surface).

use crate::brush::{CURVE_NAMES, Curve, apply_hardness};
use crate::control::{NoiseMeter, Nbrs, Region, inside_any};
use crate::mesh::SculptMesh;
use crate::stroke::uniform_scale;
use crate::{named_object, one_object, parse_path, parse_regions, r6, v6, world_stats};
use glam::DVec3;
use hcsmith_core::bvh::Bvh;
use hcsmith_core::ops::{Args, Ctx, OpSpec, PType, Registry, opt, req};
use hcsmith_core::{Error, Result};
use serde_json::{Value, json};
use std::sync::Arc;

fn bvh_of(pos: &[DVec3], tris: &[[u32; 3]]) -> Bvh {
    Bvh::new(tris.iter().map(|t| [pos[t[0] as usize], pos[t[1] as usize], pos[t[2] as usize]]).collect())
}

/// The path on the surface: the points go to the nearest surface point, one more point every `step` between
/// them (also on the surface). Each point keeps its surface normal, the triangle and the barycentric weights.
struct SurfPath {
    pts: Vec<DVec3>,
    nrm: Vec<DVec3>,
    tri: Vec<[u32; 3]>,
    bary: Vec<[f64; 3]>,
}

fn surface_path(m: &SculptMesh, normals: &[DVec3], path: &[DVec3], step: f64) -> SurfPath {
    let bvh = bvh_of(&m.pos, &m.tris);
    let mut sp = SurfPath { pts: Vec::new(), nrm: Vec::new(), tri: Vec::new(), bary: Vec::new() };
    let mut add = |p: DVec3| {
        if let Some(h) = bvh.closest(p, f64::INFINITY) {
            let t = m.tris[h.tri];
            let n = (0..3).map(|i| normals[t[i] as usize] * h.bary[i]).sum::<DVec3>().normalize_or_zero();
            sp.pts.push(h.point);
            sp.nrm.push(n);
            sp.tri.push(t);
            sp.bary.push(h.bary);
        }
    };
    add(path[0]);
    for w in path.windows(2) {
        let n = ((w[1] - w[0]).length() / step.max(1e-12)).ceil().max(1.0) as usize;
        for k in 1..=n {
            add(w[0] + (w[1] - w[0]) * (k as f64 / n as f64));
        }
    }
    sp
}

/// Distance from `p` to the polyline and the normal there (lerp of the normals of the nearest segment).
fn nearest_on(p: DVec3, sp: &SurfPath) -> (f64, DVec3) {
    if sp.pts.len() == 1 {
        return ((p - sp.pts[0]).length(), sp.nrm[0]);
    }
    let mut best = (f64::INFINITY, DVec3::Z);
    for i in 0..sp.pts.len() - 1 {
        let (a, b) = (sp.pts[i], sp.pts[i + 1]);
        let ab = b - a;
        let l2 = ab.length_squared();
        let t = if l2 > 0.0 { ((p - a).dot(ab) / l2).clamp(0.0, 1.0) } else { 0.0 };
        let d = (a + ab * t - p).length();
        if d < best.0 {
            best = (d, (sp.nrm[i] * (1.0 - t) + sp.nrm[i + 1] * t).normalize_or_zero());
        }
    }
    best
}

fn sculpt_displace(ctx: &mut Ctx, a: &Args) -> Result<Value> {
    let node = one_object(ctx, a)?;
    let (mut m, to_world) = SculptMesh::from_scene(&ctx.scene, node)?;
    let inv = to_world.inverse();
    let s = uniform_scale(&to_world);
    let path: Vec<DVec3> = parse_path(a, "path_m")?.iter().map(|p| inv.transform_point3(*p)).collect();
    let radius_m = a.num("radius_m");
    if radius_m <= 0.0 {
        return Err(Error::msg("radius_m must be > 0 (metres from the path where the effect goes to 0)"));
    }
    let r = radius_m / s;
    let disp = a.opt_num("displacement_m");
    let to_surface = a.opt_str("to_surface");
    if disp.is_some() == to_surface.is_some() {
        return Err(Error::msg("give displacement_m (along the vertex normal: + = out, - = in) or to_surface (\"fit\" or an object name), one of them"));
    }
    let amount = a.num("amount");
    if !(0.0..=1.0).contains(&amount) {
        return Err(Error::msg("amount must be in 0..1 (1 = onto the reference surface)"));
    }
    let curve = Curve::parse(&a.str("falloff")).ok_or_else(|| Error::msg(format!("unknown falloff '{}'. Valid: {}", a.str("falloff"), CURVE_NAMES.join(", "))))?;
    let hardness = a.num("hardness").clamp(0.0, 1.0);
    let regions: Option<Vec<Region>> = parse_regions(a)?.map(|rs| {
        rs.iter()
            .map(|(pts, rr, sphere)| {
                let local: Vec<DVec3> = pts.iter().map(|p| inv.transform_point3(*p)).collect();
                if *sphere { Region::Sphere { center: local[0], radius: rr / s } } else { Region::Tube { path: local, radius: rr / s } }
            })
            .collect()
    });
    let check_si = a.bool("check_self_intersections");
    let st0 = world_stats(&m, &to_world, check_si);
    let start = m.pos.clone();
    let normals = m.normals().to_vec();
    let sp = surface_path(&m, &normals, &path, r / 8.0);
    let max_proj = path.iter().map(|p| sp.pts.iter().map(|q| (*q - *p).length()).fold(f64::INFINITY, f64::min)).fold(0.0, f64::max) * s;
    // factor per vertex
    let fac: Vec<f64> = (0..m.len())
        .map(|v| {
            let (d, n) = nearest_on(start[v], &sp);
            if d >= r || normals[v].dot(n) <= 0.0 || regions.as_ref().is_some_and(|rs| !inside_any(rs, start[v])) {
                return 0.0;
            }
            curve.strength(apply_hardness(r, hardness, d), r) * (1.0 - m.mask[v])
        })
        .collect();
    let affected: Vec<u32> = (0..m.len() as u32).filter(|&v| fac[v as usize] > 0.0).collect();
    let mut out = json!({"verts_affected": affected.len(), "max_path_projection_m": r6(max_proj)});
    let mut failed: Vec<String> = Vec::new();
    if let Some(dv) = disp {
        let dl = dv / s;
        for &v in &affected {
            m.pos[v as usize] += normals[v as usize] * (dl * fac[v as usize]);
        }
        // the displaced surface at each path point (every radius_m / 8)
        let at: Vec<f64> = (0..sp.pts.len()).map(|k| (0..3).map(|i| sp.bary[k][i] * (m.pos[sp.tri[k][i] as usize] - start[sp.tri[k][i] as usize]).dot(normals[sp.tri[k][i] as usize])).sum::<f64>() * s).collect();
        let stats = |x: &[f64]| {
            let (mn, mx) = x.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &v| (a.min(v), b.max(v)));
            (mn, x.iter().sum::<f64>() / x.len().max(1) as f64, mx)
        };
        let (mn, mean, mx) = stats(&at);
        // the vertex nearest to each path point (as sculpt_stroke): the vertices are the shape that a user or a
        // judge measures; the surface between them depends on the falloff and the vertex spacing
        let at_v: Vec<f64> = sp
            .pts
            .iter()
            .map(|p| {
                let v = (0..start.len()).min_by(|&a, &b| (start[a] - *p).length_squared().total_cmp(&(start[b] - *p).length_squared())).unwrap_or(0);
                (m.pos[v] - start[v]).dot(normals[v]) * s
            })
            .collect();
        let (vmn, vmean, vmx) = stats(&at_v);
        let tol = (dv.abs() * a.num("tolerance_pct") / 100.0).max(1e-6);
        let within = |mn: f64, mx: f64| {
            let (lo, hi) = if dv >= 0.0 { (mn, mx) } else { (-mx, -mn) };
            lo >= dv.abs() - tol && hi <= dv.abs() + tol
        };
        let ok = within(vmn, vmx);
        out["path_displacement"] = json!({"asked_m": dv, "min_m": r6(mn), "mean_m": r6(mean), "max_m": r6(mx), "samples": at.len(), "tolerance_m": r6(tol), "ok": ok,
            "surface_ok": within(mn, mx),
            "nearest_vertex": {"min_m": r6(vmn), "mean_m": r6(vmean), "max_m": r6(vmx)},
            "measure": "ok: the vertex nearest to each path point (nearest_vertex); min/mean/max and surface_ok: the displaced surface on the path line (information; between vertices it depends on falloff and vertex spacing); a path point every radius_m / 8"});
        if affected.is_empty() {
            failed.push("no vertex is within radius_m of the path (or all are masked, outside the region or on the back side)".into());
        } else if !ok {
            failed.push(format!("displacement_m: asked {dv} m, at the vertex nearest to each path point min {vmn:.6} mean {vmean:.6} max {vmx:.6} m (the vertices are far apart for this radius_m: use hardness 0.4 or falloff constant for a flat bottom)"));
        }
    } else {
        let name = to_surface.unwrap();
        // residual before / after: distance to the reference surface of the affected vertices
        let rms = |x: &[f64]| (x.iter().map(|v| v * v).sum::<f64>() / x.len().max(1) as f64).sqrt();
        let mut fit_corr = None;
        let (before, after) = if name == "fit" {
            // the patches of the region when there is one (as sculpt_stroke): the ring is then around the region,
            // not around radius_m (a larger radius_m puts far surface into the ring)
            let patches: Vec<(DVec3, f64)> = match &regions {
                Some(rs) => rs.iter().flat_map(|g| g.patches()).collect(),
                None => crate::control::path_samples(&sp.pts, r).into_iter().map(|c| (c, r)).collect(),
            };
            let meter = NoiseMeter::new(&start, &normals, &Nbrs { off: &m.nb_off, nb: &m.nb }, &affected, &patches).ok_or_else(|| {
                Error::msg("to_surface \"fit\": the area is not one height field (use a shorter path or a smaller radius_m on one side of the object, or give a reference object)")
            })?;
            let b = meter.rms(&start);
            meter.relax(&mut m.pos, |v| amount * fac[v as usize]);
            fit_corr = Some(meter.mean_correction() * s);
            (b, meter.rms(&m.pos))
        } else {
            let rn = named_object(ctx, &a.op, &name)?;
            if rn == node {
                return Err(Error::msg("to_surface: give another object (the reference surface), not the sculpted object"));
            }
            let (rm, rw) = SculptMesh::from_scene(&ctx.scene, rn)?;
            let to_local = inv * rw;
            let rp: Vec<DVec3> = rm.pos.iter().map(|p| to_local.transform_point3(*p)).collect();
            let bvh = bvh_of(&rp, &rm.tris);
            let mut b = Vec::new();
            let mut af = Vec::new();
            for &v in &affected {
                let p = m.pos[v as usize];
                let Some(h) = bvh.closest(p, f64::INFINITY) else { continue };
                b.push((h.point - p).length());
                m.pos[v as usize] = p + (h.point - p) * (amount * fac[v as usize]);
                af.push((h.point - m.pos[v as usize]).length());
            }
            (rms(&b), rms(&af))
        };
        let red = if before > 0.0 { 1.0 - after / before } else { 0.0 };
        out["to_surface"] = json!({"reference": name, "rms_before_m": r6(before * s), "rms_after_m": r6(after * s), "reduction": (red * 1e4).round() / 1e4, "amount": amount,
            "measure": "RMS distance of the affected vertices from the reference surface (the falloff and the mask keep a part)"});
        if let Some(c) = fit_corr {
            out["to_surface"]["fit_correction_m"] = json!(r6(c));
        }
        if affected.is_empty() {
            failed.push("no vertex is within radius_m of the path (or all are masked, outside the region or on the back side)".into());
        } else if before > 1e-9 / s && red < 0.8 * amount {
            // the op asks to move the vertices `amount` of the way to the surface: a removal clearly below that
            // comes from a falloff (or a mask) that keeps a part of the noise
            failed.push(format!(
                "to_surface: reduction {red:.3} is below 0.8 x amount ({:.3}); the falloff \"{}\" moves the vertices only a part of the way (use falloff \"constant\" to remove the noise)",
                0.8 * amount,
                a.str("falloff")
            ));
        }
    }
    m.tag_positions_changed();
    let moved: Vec<bool> = m.pos.iter().zip(&start).map(|(x, y)| x != y).collect();
    let n_moved = moved.iter().filter(|&&x| x).count();
    let max_d = m.pos.iter().zip(&start).map(|(x, y)| (*x - *y).length()).fold(0.0, f64::max) * s;
    if n_moved > 0 {
        m.write_back(&mut ctx.scene, node, &moved)?;
    }
    let st1 = world_stats(&m, &to_world, check_si);
    out["verts_moved"] = json!(n_moved);
    out["mean_signed_offset_m"] = json!(r6(crate::control::inner_mean_offset(&start, &normals, &m.pos, regions.as_deref(), &path, r).unwrap_or(0.0) * s));
    out["max_displacement_m"] = json!(r6(max_d));
    out["bbox_after_m"] = json!([v6(DVec3::from(st1.bbox_min)), v6(DVec3::from(st1.bbox_max))]);
    if check_si {
        out["self_intersections_before"] = json!(st0.self_intersect_pairs);
        out["self_intersections_after"] = json!(st1.self_intersect_pairs);
        if st1.self_intersect_pairs.unwrap_or(0) > st0.self_intersect_pairs.unwrap_or(0) {
            failed.push(format!("self_intersections: {} before, {} after", st0.self_intersect_pairs.unwrap_or(0), st1.self_intersect_pairs.unwrap_or(0)));
        }
    }
    if max_proj > radius_m {
        ctx.warn(format!("sculpt_displace: a path_m point is {max_proj:.4} m from the surface (more than radius_m). The tool used the nearest surface point. Check the path."));
    }
    for f in &failed {
        ctx.warn(format!("sculpt_displace self-check: {f}"));
    }
    out["self_check"] = json!({"ok": failed.is_empty(), "failed": failed});
    Ok(out)
}

const DOC: &str = "Exact scripted change (hcsmith, not a Blender brush): each vertex moves once by f = falloff(distance from the path on the surface, radius_m) x (1 - mask), \
0 outside region and on the back side. displacement_m: along the vertex normal (+ out, - in), exact at the vertices with f = 1 (groove, ridge, dent, bump); path_displacement.ok measures the vertex nearest to each path point. \
to_surface: toward \"fit\" (the surface fitted around the path; removes noise) or toward the surface of another object, by amount x f. \
The result has path_displacement or to_surface (RMS before/after), mean_signed_offset_m and self_check.";

pub fn register(reg: &mut Registry) {
    reg.add(OpSpec {
        name: "sculpt_displace",
        group: "sculpt",
        doc: DOC,
        params: vec![
            req("object", PType::Str, "one object name"),
            req("path_m", PType::Any, "list of [x, y, z] points, metres, world; one point = a dot"),
            req("radius_m", PType::Num, "distance from the path where f goes to 0 (metres)"),
            opt("displacement_m", PType::Num, Value::Null, "signed displacement on the path (metres)"),
            opt("to_surface", PType::Str, Value::Null, "\"fit\" or a reference object name"),
            opt("amount", PType::Num, json!(1.0), "to_surface: 0..1 of the way (1 = onto the surface where f = 1)"),
            opt("falloff", PType::Str, json!("smooth"), "falloff curve (names of sculpt_stroke)"),
            opt("hardness", PType::Num, json!(0.0), "0..1: part of radius_m with f = 1 (flat bottom)"),
            opt("region", PType::Any, Value::Null, "as sculpt_stroke: vertices outside do not change"),
            opt("tolerance_pct", PType::Num, json!(2.0), "displacement_m: tolerance of the path check"),
            opt("check_self_intersections", PType::Bool, json!(true), "count self-intersecting triangle pairs before and after"),
        ],
        run: Arc::new(sculpt_displace),
    });
}
