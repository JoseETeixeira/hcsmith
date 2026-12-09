//! hcsmith-sculpt: Blender 5.2 sculpt brushes for headless agents, plus an SDF voxel remesh.
//!
//! GPL-2.0-or-later: the brush code is a port of Blender 5.2 (fbe6228). See `sculpt/PORTED.md`.

pub mod brush;
pub mod control;
pub mod displace;
pub mod mesh;
pub mod remesh;
pub mod sculpt;
pub mod stroke;
pub mod subdiv;

use brush::{BRUSH_NAMES, Brush, BrushType, CURVE_NAMES, Curve};
use glam::DVec3;
use hcsmith_core::ops::{Args, Ctx, OpSpec, PType, Registry, choice, opt, req};
use hcsmith_core::{Error, Result};
use mesh::SculptMesh;
use serde_json::{Value, json};
use std::sync::Arc;
use std::time::Instant;
use control::{Control, Region};
use stroke::{StrokeInput, uniform_scale};

fn r6(x: f64) -> f64 {
    (x * 1e6).round() / 1e6
}
fn v6(v: DVec3) -> [f64; 3] {
    [r6(v.x), r6(v.y), r6(v.z)]
}

/// One node from the `object` parameter (exactly one object).
fn one_object(ctx: &Ctx, a: &Args) -> Result<usize> {
    named_object(ctx, &a.op, &a.str("object"))
}

fn named_object(ctx: &Ctx, op: &str, name: &str) -> Result<usize> {
    let nodes = ctx.scene.select_objects(name)?;
    match nodes.len() {
        1 => Ok(nodes[0]),
        0 => Err(Error::msg(format!("op '{op}': no object '{name}'. Objects: {}", ctx.scene.object_names().join(", ")))),
        n => Err(Error::msg(format!("op '{op}': '{name}' selects {n} objects; give one object name. Objects: {}", ctx.scene.object_names().join(", ")))),
    }
}

fn num_or_list(a: &Args, key: &str, n: usize) -> Result<Vec<f64>> {
    match a.raw(key) {
        Value::Number(x) => Ok(vec![x.as_f64().unwrap_or(0.0)]),
        Value::Array(v) => {
            let out: Option<Vec<f64>> = v.iter().map(|x| x.as_f64()).collect();
            match out {
                Some(o) if o.len() == n => Ok(o),
                _ => Err(Error::msg(format!("op '{}': '{key}' must be one number or a list of {n} numbers (one per path_m point)", a.op))),
            }
        }
        _ => Err(Error::msg(format!("op '{}': '{key}' must be one number or a list of {n} numbers", a.op))),
    }
}

fn parse_path(a: &Args, key: &str) -> Result<Vec<DVec3>> {
    let err = || Error::msg(format!("op '{}': '{key}' must be a list of [x, y, z] points in metres (world, Z-up), for example [[0.1, -0.4, 0.5], [0.2, -0.4, 0.6]]", a.op));
    let arr = a.raw(key).as_array().ok_or_else(err)?;
    if arr.is_empty() {
        return Err(err());
    }
    let mut out = Vec::new();
    for p in arr {
        let v = p.as_array().ok_or_else(err)?;
        if v.len() != 3 {
            return Err(err());
        }
        let c: Option<Vec<f64>> = v.iter().map(|x| x.as_f64()).collect();
        let c = c.ok_or_else(err)?;
        out.push(DVec3::new(c[0], c[1], c[2]));
    }
    Ok(out)
}

const REGION_HELP: &str = "'region' must be {\"center_m\": [x, y, z], \"radius_m\": r} (a sphere) or {\"path_m\": [[x, y, z], ...], \"radius_m\": r} (a tube around a path), or a list of these; world space, metres";

/// One region part in world space: (points, radius, is a sphere).
type RegionW = (Vec<DVec3>, f64, bool);

/// `region`: one sphere / tube object or a list of them (world space).
fn parse_regions(a: &Args) -> Result<Option<Vec<RegionW>>> {
    let raw = a.raw("region");
    let items: Vec<&Value> = match raw {
        Value::Null => return Ok(None),
        Value::Array(v) if !v.is_empty() && v.iter().all(|x| x.is_object()) => v.iter().collect(),
        Value::Object(_) => vec![raw],
        _ => return Err(Error::msg(format!("op '{}': {REGION_HELP}", a.op))),
    };
    let err = || Error::msg(format!("op '{}': {REGION_HELP}", a.op));
    let pt = |v: &Value| -> Option<DVec3> {
        let c = v.as_array()?;
        if c.len() != 3 {
            return None;
        }
        Some(DVec3::new(c[0].as_f64()?, c[1].as_f64()?, c[2].as_f64()?))
    };
    let mut out = Vec::new();
    for it in items {
        let r = it.get("radius_m").and_then(|x| x.as_f64()).filter(|r| *r > 0.0).ok_or_else(err)?;
        if let Some(c) = it.get("center_m") {
            out.push((vec![pt(c).ok_or_else(err)?], r, true));
        } else if let Some(p) = it.get("path_m").and_then(|x| x.as_array()) {
            let pts: Option<Vec<DVec3>> = p.iter().map(pt).collect();
            let pts = pts.filter(|v| !v.is_empty()).ok_or_else(err)?;
            out.push((pts, r, false));
        } else {
            return Err(err());
        }
    }
    Ok(Some(out))
}

/// Brushes that accept `target_displacement_m` (the peak moves along the vertex normal).
const TARGET_BRUSHES: &[&str] = &["draw", "inflate", "crease", "crease_sharp", "blob", "clay_strips"];

fn axes_bits(a: &Args, key: &str) -> Result<(u8, [bool; 3])> {
    let mut bits = 0u8;
    let mut lock = [false; 3];
    for s in a.strs(key) {
        let i = match s.as_str() {
            "X" | "x" => 0,
            "Y" | "y" => 1,
            "Z" | "z" => 2,
            _ => return Err(Error::msg(format!("op '{}': '{key}' value '{s}' is not valid. Valid: \"X\", \"Y\", \"Z\" (object local axes)", a.op))),
        };
        bits |= 1 << i;
        lock[i] = true;
    }
    Ok((bits, lock))
}

fn brush_from_args(a: &Args, scale: f64) -> Result<Brush> {
    let name = a.str("brush");
    let mut b = Brush::preset(&name).ok_or_else(|| Error::msg(format!("unknown brush '{name}'. Valid: {}", BRUSH_NAMES.join(", "))))?;
    if let Some(s) = a.opt_num("strength") {
        if !(0.0..=10.0).contains(&s) {
            return Err(Error::msg("strength must be in 0..10 (Blender brush Strength; 0..1 is the normal range)"));
        }
        b.strength = s;
    }
    if let Some(d) = a.opt_str("direction") {
        b.dir_in = d == "subtract";
    }
    if let Some(f) = a.opt_str("falloff") {
        b.curve = Curve::parse(&f).ok_or_else(|| Error::msg(format!("unknown falloff '{f}'. Valid: {}", CURVE_NAMES.join(", "))))?;
    }
    if let Some(h) = a.opt_num("hardness") {
        b.hardness = h.clamp(0.0, 1.0);
    }
    if let Some(s) = a.opt_num("spacing_pct") {
        if s <= 0.0 {
            return Err(Error::msg("spacing_pct must be > 0 (percent of the brush diameter between dabs)"));
        }
        b.spacing_pct = s;
    }
    if let Some(v) = a.opt_num("plane_offset") {
        b.plane_offset = v;
    }
    if let Some(v) = a.opt_num("crease_pinch_factor") {
        b.crease_pinch_factor = v;
    }
    if let Some(v) = a.opt_num("plane_trim") {
        b.plane_trim = Some(v);
    }
    if let Some(v) = a.opt_num("layer_height_m") {
        b.layer_height = v / scale;
    } else {
        b.layer_height /= scale;
    }
    match a.opt_str("smooth_mode") {
        Some(mode) => {
            b.smooth_surface = mode == "surface";
            b.smooth_fit = mode == "fit";
        }
        // a noise target with the Laplacian smooth stops early: convex parts sink (see the sculpt notes)
        None => b.smooth_fit = a.has("target_noise_reduction"),
    }
    if let Some(v) = a.opt_num("shape_preservation") {
        if !(0.0..=1.0).contains(&v) {
            return Err(Error::msg("shape_preservation must be in 0..1 (Blender Surface Smooth 'Shape Preservation')"));
        }
        b.surface_alpha = v;
    }
    if b.smooth_fit && b.dir_in {
        return Err(Error::msg("smooth_mode 'fit' works only with direction 'add'"));
    }
    if (a.given("smooth_mode") || a.given("shape_preservation")) && b.ty != BrushType::Smooth {
        return Err(Error::msg("smooth_mode and shape_preservation work only with brush 'smooth'"));
    }
    b.front_face = a.bool("front_faces_only");
    b.auto_smooth = a.num("auto_smooth").clamp(0.0, 1.0);
    if b.ty == BrushType::Smooth && b.dir_in {
        return Err(Error::msg("brush 'smooth' with direction 'subtract' is Blender 'Enhance Details', which is not ported. Use direction 'add'"));
    }
    Ok(b)
}

fn signed_volume(pos: &[DVec3], tris: &[[u32; 3]]) -> f64 {
    tris.iter().map(|t| pos[t[0] as usize].dot(pos[t[1] as usize].cross(pos[t[2] as usize]))).sum::<f64>() / 6.0
}

fn world_stats(m: &SculptMesh, to_world: &glam::DMat4, check_si: bool) -> hcsmith_core::inspect::MeshStats {
    let wp: Vec<DVec3> = m.pos.iter().map(|p| to_world.transform_point3(*p)).collect();
    hcsmith_core::inspect::analyze_tris(&wp, &m.tris, 0.0, check_si)
}

fn sculpt_stroke(ctx: &mut Ctx, a: &Args) -> Result<Value> {
    let t0 = Instant::now();
    let node = one_object(ctx, a)?;
    let (mut m, to_world) = SculptMesh::from_scene(&ctx.scene, node)?;
    let inv = to_world.inverse();
    let s = uniform_scale(&to_world);
    let path_w = parse_path(a, "path_m")?;
    let brush = brush_from_args(a, s)?;
    if brush.ty == BrushType::Grab && path_w.len() < 2 {
        return Err(Error::msg("brush 'grab' needs at least 2 path_m points: the grab start on the surface, then the target point(s)"));
    }
    let pressure = num_or_list(a, "pressure", path_w.len())?;
    let radius_m = num_or_list(a, "radius_m", path_w.len())?;
    if radius_m.iter().any(|&r| r <= 0.0) {
        return Err(Error::msg("radius_m must be > 0 (brush radius in metres)"));
    }
    let (symm, _) = axes_bits(a, "symmetry")?;
    let (_, lock) = axes_bits(a, "lock_axes")?;
    let view_dir = a.opt_vec3("view_dir").map(|d| inv.transform_vector3(d));
    let input = StrokeInput {
        path: path_w.iter().map(|p| inv.transform_point3(*p)).collect(),
        pressure,
        radius: radius_m.iter().map(|r| r / s).collect(),
        view_dir,
        symm,
        lock,
        ..Default::default()
    };
    let repeat = a.int("repeat").max(1) as usize;
    let brush_name = a.str("brush");
    let target_disp = a.opt_num("target_displacement_m");
    let target_noise = a.opt_num("target_noise_reduction");
    if let Some(t) = target_disp {
        if !TARGET_BRUSHES.contains(&brush_name.as_str()) {
            return Err(Error::msg(format!("target_displacement_m works with the brushes {} (not '{brush_name}')", TARGET_BRUSHES.join(", "))));
        }
        if t <= 0.0 {
            return Err(Error::msg("target_displacement_m must be > 0: the peak displacement in metres in the brush direction (add = out, subtract = in)"));
        }
    }
    if let Some(t) = target_noise {
        if brush.ty != BrushType::Smooth {
            return Err(Error::msg("target_noise_reduction works only with brush 'smooth'"));
        }
        if !(t > 0.0 && t < 1.0) {
            return Err(Error::msg("target_noise_reduction must be in 0..1 (0.5 = the noise RMS goes down by half)"));
        }
    }
    if target_disp.is_some() && target_noise.is_some() {
        return Err(Error::msg("give target_displacement_m or target_noise_reduction, not both"));
    }
    if (target_disp.is_some() || target_noise.is_some()) && a.given("repeat") {
        return Err(Error::msg("give repeat or a target (target_displacement_m / target_noise_reduction), not both: with a target the op sets the number of passes itself (max_repeat is the limit)"));
    }
    let max_repeat = a.int("max_repeat").max(1) as usize;
    let tol_pct = a.num("tolerance_pct");
    if !(tol_pct > 0.0 && tol_pct <= 50.0) {
        return Err(Error::msg("tolerance_pct must be in 0..50 (percent of target_displacement_m)"));
    }
    let regions_w = parse_regions(a)?;
    let regions = regions_w.as_ref().map(|rs| {
        rs.iter()
            .map(|(pts, r, sphere)| {
                let local: Vec<DVec3> = pts.iter().map(|p| inv.transform_point3(*p)).collect();
                if *sphere { Region::Sphere { center: local[0], radius: r / s } } else { Region::Tube { path: local, radius: r / s } }
            })
            .collect::<Vec<_>>()
    });
    let one_sided = a.bool("one_sided");
    if one_sided && !TARGET_BRUSHES.contains(&brush_name.as_str()) {
        return Err(Error::msg(format!("one_sided works with the brushes {}", TARGET_BRUSHES.join(", "))));
    }
    let ctl = Control {
        repeat,
        target_displacement: target_disp.map(|t| t / s),
        target_noise_reduction: target_noise,
        max_repeat,
        tolerance: tol_pct / 100.0,
        tolerance_abs: 1e-6 / s,
        regions,
        one_sided,
        measure_noise: brush.ty == BrushType::Smooth,
        path_stats: TARGET_BRUSHES.contains(&brush_name.as_str()),
    };
    let rmax = radius_m.iter().cloned().fold(0.0, f64::max);
    if brush.ty == BrushType::Smooth && regions_w.as_ref().is_some_and(|rs| rs.iter().any(|(_, r, _)| rmax < 1.2 * r)) {
        ctx.warn("sculpt_stroke: smooth with a region: radius_m is less than 1.2 x the region radius_m, so the falloff is near 0 at the region border and the noise there stays. Use radius_m = 1.3 x the region radius_m (the region keeps the vertices outside).".to_string());
    }
    let check_si = a.bool("check_self_intersections");
    let before = m.pos.clone();
    let before_n = m.normals().to_vec();
    let mask_before = m.mask.clone();
    let st0 = world_stats(&m, &to_world, check_si);
    let cr = control::run_controlled(&mut m, &brush, &input, &ctl);
    let dabs = cr.dabs;
    let max_proj = cr.max_projection * s;
    let overlap = cr.overlap;
    let moved: Vec<bool> = m.pos.iter().zip(&before).map(|(a, b)| (*a - *b).length_squared() > 0.0).collect();
    let mut n_moved = 0;
    let (mut out_moved, mut out_max): (usize, f64) = (0, 0.0);
    if let Some(rs) = &ctl.regions {
        for v in 0..m.len() {
            if !control::inside_any(rs, before[v]) {
                let d = (m.pos[v] - before[v]).length() * s;
                if d > 0.0 || m.mask[v] != mask_before[v] {
                    out_moved += 1;
                    out_max = out_max.max(d);
                }
            }
        }
    }
    let (mut max_d, mut sum_d, mut max_out, mut max_in): (f64, f64, f64, f64) = (0.0, 0.0, 0.0, 0.0);
    for v in 0..m.len() {
        if !moved[v] {
            continue;
        }
        let d = m.pos[v] - before[v];
        n_moved += 1;
        let l = d.length() * s;
        max_d = max_d.max(l);
        sum_d += l;
        let along = d.dot(before_n[v]) * s;
        max_out = max_out.max(along);
        max_in = max_in.max(-along);
    }
    let mask_changed = m.mask.iter().zip(&mask_before).filter(|(a, b)| a != b).count();
    if n_moved > 0 || mask_changed > 0 {
        m.write_back(&mut ctx.scene, node, &moved)?;
    }
    let st1 = world_stats(&m, &to_world, check_si);
    if max_proj > input.radius.iter().cloned().fold(0.0, f64::max) * s {
        ctx.warn(format!("sculpt_stroke: a path_m point is {max_proj:.4} m from the surface (more than radius_m). The tool used the nearest surface point. Check the path."));
    }
    if dabs > 0 && n_moved == 0 && brush.ty != BrushType::Mask {
        ctx.warn("sculpt_stroke: no vertex moved. Clay strips, flatten, fill, scrape and pinch skip the first dab (they need the stroke direction): give at least 2 path_m points. Also check the mask and radius_m.".to_string());
    }
    let mut out = json!({
        "brush": a.str("brush"),
        "blender_preset": brush.preset,
        "strength": brush.strength,
        "direction": if brush.dir_in { "subtract" } else { "add" },
        "falloff": brush.curve.name(),
        "spacing_pct": brush.spacing_pct,
        "dabs": dabs,
        "overlap_factor": r6(overlap),
        "max_path_projection_m": r6(max_proj),
        "verts_moved": n_moved,
        "max_displacement_m": r6(max_d),
        "mean_displacement_m": r6(if n_moved > 0 { sum_d / n_moved as f64 } else { 0.0 }),
        "max_outward_m": r6(max_out),
        "max_inward_m": r6(max_in),
        "mean_signed_offset_m": r6(control::inner_mean_offset(&before, &before_n, &m.pos, ctl.regions.as_deref(), &input.path, input.radius.iter().cloned().fold(0.0, f64::max)).unwrap_or(0.0) * s),
        "bbox_before_m": [v6(DVec3::from(st0.bbox_min)), v6(DVec3::from(st0.bbox_max))],
        "bbox_after_m": [v6(DVec3::from(st1.bbox_min)), v6(DVec3::from(st1.bbox_max))],
        "ms": t0.elapsed().as_millis() as u64,
    });
    if brush.ty == BrushType::Mask {
        out["mask_verts_changed"] = json!(mask_changed);
    }
    // agent-level controls and the self-check (asked against reached)
    let mut failed: Vec<String> = Vec::new();
    out["passes"] = json!(cr.passes);
    out["last_pass_strength"] = json!(r6(cr.last_strength));
    let dir_word = if brush.dir_in { "inward" } else { "outward" };
    out["peak_displacement_m"] = json!(r6(cr.peak * s));
    // the displacement at the vertex nearest to each path sample (every radius_m / 8 along the path on the surface)
    let along = cr.path.as_ref().filter(|p| p.samples >= 2);
    if let Some(p) = along {
        out["path_displacement"] = json!({"min_m": r6(p.min * s), "mean_m": r6(p.mean * s), "max_m": r6(p.max * s), "samples": p.samples,
            "min_at_m": v6(to_world.transform_point3(p.min_at)), "gain_rounds": p.rounds,
            "nearest_vertex": {"min_m": r6(p.vert_min * s), "mean_m": r6(p.vert_mean * s), "max_m": r6(p.vert_max * s)},
            "measure": "the displaced surface at a path point every radius_m / 8 (nearest_vertex: at the vertex nearest to each point)"});
    }
    if let Some(t) = target_disp {
        let tol_m = (t * tol_pct / 100.0).max(1e-6);
        let note = cr.note.as_ref().map(|n| format!(" ({n})")).unwrap_or_default();
        let ok = cr.target_ok == Some(true);
        if let Some(p) = along {
            // reached only when the whole path is in the tolerance
            out["target_displacement"] = json!({"asked_m": t, "measure": "path min..max", "min_m": r6(p.min * s), "mean_m": r6(p.mean * s), "max_m": r6(p.max * s), "direction": dir_word, "tolerance_m": r6(tol_m), "ok": ok});
            if !ok {
                let word = if p.min * s < t - tol_m { "not reached" } else { "too deep" };
                failed.push(format!("target_displacement_m {word}: asked {t} m, along the path min {:.6} mean {:.6} max {:.6} m{note}", p.min * s, p.mean * s, p.max * s));
            }
        } else {
            let reached = cr.peak * s;
            out["target_displacement"] = json!({"asked_m": t, "measure": "peak", "reached_m": r6(reached), "direction": dir_word, "tolerance_m": r6(tol_m), "ok": ok});
            if !ok {
                failed.push(format!("target_displacement_m: asked {t} m, reached {reached:.6} m{note}"));
            }
        }
    }
    if let (Some(b0), Some(b1)) = (cr.noise_before, cr.noise_after) {
        let red = if b0 > 0.0 { 1.0 - b1 / b0 } else { 0.0 };
        let mut nj = json!({"rms_before_m": r6(b0 * s), "rms_after_m": r6(b1 * s), "reduction": (red * 1e4).round() / 1e4, "verts_measured": cr.noise_verts,
            "measure": "RMS distance from a polynomial surface fitted to the start positions around the measured vertices (offset to their mean)"});
        if let Some(c) = cr.fit_correction {
            nj["fit_correction_m"] = json!(r6(c * s));
        }
        if let Some(t) = target_noise {
            let ok = cr.noise_ok == Some(true);
            nj["asked_reduction"] = json!(t);
            nj["asked_rms_m"] = json!(r6(cr.noise_asked.unwrap_or(b0 * (1.0 - t)) * s));
            nj["ok"] = json!(ok);
            if !ok {
                failed.push(format!("target_noise_reduction: asked {t}, reached {:.4}{}", red, cr.note.as_ref().map(|n| format!(" ({n})")).unwrap_or_default()));
            }
        }
        out["noise"] = nj;
    } else if target_noise.is_some() {
        failed.push("target_noise_reduction: the noise could not be measured, so nothing moved (the region is not one height field: use a smaller region on one side of the object, or smooth_mode laplacian / surface with repeat)".to_string());
    }
    if let Some(rs) = &ctl.regions {
        out["region"] = json!({"verts_inside": cr.verts_inside, "verts_changed_outside": out_moved, "max_displacement_outside_m": r6(out_max)});
        if out_moved > 0 {
            failed.push(format!("region: {out_moved} vertices outside changed"));
        }
        if cr.dabs_checked > 0 {
            out["region"]["path_dabs"] = json!(cr.dabs_checked);
            out["region"]["path_dabs_outside"] = json!(cr.dabs_outside_region);
        }
        if control::region_cuts_off_path(&cr) {
            let note = control::region_cut_note(&cr);
            ctx.warn(format!("sculpt_stroke: {note}."));
            if target_disp.is_none() && target_noise.is_none() {
                failed.push(format!("region: {note}"));
            }
        }
        let _ = rs;
    }
    if TARGET_BRUSHES.contains(&brush_name.as_str()) {
        let wrong = if brush.dir_in { max_out } else { max_in };
        out["against_direction_max_m"] = json!(r6(wrong));
        if one_sided && wrong > 1e-9 {
            failed.push(format!("one_sided: a vertex moved {wrong:.6} m against the brush direction"));
        }
    }
    if st0.watertight {
        let wp0: Vec<DVec3> = before.iter().map(|p| to_world.transform_point3(*p)).collect();
        let wp1: Vec<DVec3> = m.pos.iter().map(|p| to_world.transform_point3(*p)).collect();
        out["volume_change_m3"] = json!(signed_volume(&wp1, &m.tris) - signed_volume(&wp0, &m.tris));
    }
    if check_si {
        out["self_intersections_before"] = json!(st0.self_intersect_pairs);
        out["self_intersections_after"] = json!(st1.self_intersect_pairs);
        if st1.self_intersect_pairs.unwrap_or(0) > st0.self_intersect_pairs.unwrap_or(0) {
            failed.push(format!("self_intersections: {} before, {} after", st0.self_intersect_pairs.unwrap_or(0), st1.self_intersect_pairs.unwrap_or(0)));
            ctx.warn("sculpt_stroke: the stroke made new self-intersections. Use a lower strength, a larger radius_m, or a smooth stroke.".to_string());
        }
    }
    for f in &failed {
        ctx.warn(format!("sculpt_stroke self-check: {f}"));
    }
    out["self_check"] = json!({"ok": failed.is_empty(), "failed": failed});
    Ok(out)
}

fn sculpt_mask(ctx: &mut Ctx, a: &Args) -> Result<Value> {
    let node = one_object(ctx, a)?;
    let (mut m, _) = SculptMesh::from_scene(&ctx.scene, node)?;
    let action = a.str("action");
    let value = a.num("value").clamp(0.0, 1.0);
    for x in m.mask.iter_mut() {
        *x = match action.as_str() {
            "fill" => value,
            "clear" => 0.0,
            _ => 1.0 - *x,
        };
    }
    m.has_mask = action != "clear" || m.has_mask;
    let moved = vec![false; m.len()];
    m.write_back(&mut ctx.scene, node, &moved)?;
    let masked = m.mask.iter().filter(|&&x| x > 0.0).count();
    Ok(json!({"action": action, "verts": m.len(), "verts_masked": masked, "attribute": mesh::MASK_ATTR}))
}

const STROKE_DOC: &str = "Sculpt one stroke with a Blender 5.2 brush (port of the brush kernels). path_m is a world-space Z-up path in metres; \
each point goes to the nearest surface point, and the tool puts a dab every spacing_pct/100 x 2 x radius_m along the path (Blender space stroke). \
Give a target and the op finds the passes and the strength: target_displacement_m (peak, metres) or target_noise_reduction (smooth). \
region guarantees that the vertices outside do not change. The result has self_check (ok, failed: asked against reached). \
Brushes: draw, clay_strips, smooth, inflate, crease (Crease Polish), crease_sharp, blob, flatten, fill, scrape, grab, pinch, layer, mask. \
clay_strips, flatten, fill, scrape and pinch need 2 or more path points (the first dab only sets the direction). \
grab: path_m[0] = grab start on the surface, the next points = targets in space. Vertices with mask 1 do not move. \
symmetry mirrors through the object origin on object local axes. The result reports moved vertices, displacement (m), volume change and self-intersections.";

pub fn register(reg: &mut Registry) {
    reg.add(OpSpec {
        name: "sculpt_stroke",
        group: "sculpt",
        doc: STROKE_DOC,
        params: vec![
            req("object", PType::Str, "one object name"),
            choice("brush", None, BRUSH_NAMES, "brush type (Blender 5.2 preset)"),
            req("path_m", PType::Any, "stroke path: list of [x, y, z] points, metres, world space, Z-up"),
            req("radius_m", PType::Any, "brush radius in metres: one number, or one per path_m point"),
            opt("pressure", PType::Any, json!(1.0), "pen pressure 0..1: one number, or one per path_m point"),
            opt("strength", PType::Num, Value::Null, "Blender brush Strength (0..1); default = the preset value"),
            Param2::choice_opt("direction", &["add", "subtract"], "add = out / pinch / inflate; subtract = in / magnify / deflate / remove mask; default = preset (crease: subtract)"),
            Param2::choice_opt("falloff", CURVE_NAMES, "falloff curve; default = preset"),
            opt("hardness", PType::Num, Value::Null, "0..1: part of the radius with full strength; default = preset"),
            opt("spacing_pct", PType::Num, Value::Null, "dab spacing in percent of the brush diameter; default = preset"),
            opt("symmetry", PType::StrList, json!([]), "mirror axes: [\"X\"], [\"X\",\"Y\"], ... object local axes, plane through the object origin"),
            opt("lock_axes", PType::StrList, json!([]), "object local axes that do not move: [\"Z\"], ..."),
            opt("front_faces_only", PType::Bool, json!(false), "only vertices that face the viewer (view_dir) move"),
            opt("view_dir", PType::Vec3, Value::Null, "viewing direction (eye toward the surface), world Z-up; default = look along the surface normal at each dab"),
            Param2::choice_opt("smooth_mode", &["laplacian", "surface", "fit"], "smooth: laplacian = Blender Smooth preset (convex parts become smaller); surface = Blender Surface Smooth (keeps the shape better); fit = hcsmith: toward the surface fitted around the region. Default laplacian; fit with target_noise_reduction"),
            opt("shape_preservation", PType::Num, Value::Null, "smooth_mode surface: 0..1, how much the start shape pulls back (Blender default 0.5)"),
            opt("auto_smooth", PType::Num, json!(0.0), "0..1 smooth after each dab (Blender Auto-Smooth)"),
            opt("layer_height_m", PType::Num, Value::Null, "layer brush: height in metres (default 0.05 m)"),
            opt("plane_offset", PType::Num, Value::Null, "clay_strips / plane brushes: plane offset in brush radii; default = preset"),
            opt("crease_pinch_factor", PType::Num, Value::Null, "crease / blob: pinch amount 0..1; default = preset"),
            opt("plane_trim", PType::Num, Value::Null, "clay_strips: skip vertices farther than plane_trim (0..1 of radius) from the plane"),
            opt("repeat", PType::Int, json!(1), "run the same stroke this many times (not with a target)"),
            opt("target_displacement_m", PType::Num, Value::Null, "draw, inflate, crease, crease_sharp, blob, clay_strips: peak displacement (m) along the vertex normal in the brush direction (add = out, subtract = in). The op runs passes, then a weaker last pass; result: target_displacement"),
            opt("target_noise_reduction", PType::Num, Value::Null, "smooth: 0..1 of the noise RMS to remove (0.5 = half). The op runs passes until the measured noise (result: noise) is low enough"),
            opt("max_repeat", PType::Int, json!(100), "with a target: the largest number of passes"),
            opt("tolerance_pct", PType::Num, json!(2.0), "target_displacement_m tolerance in percent"),
            opt("region", PType::Any, Value::Null, "vertices outside do not change (guaranteed): {\"center_m\": [x,y,z], \"radius_m\": r} = sphere, {\"path_m\": [[x,y,z], ...], \"radius_m\": r} = tube around a path, or a list (world)"),
            opt("one_sided", PType::Bool, json!(false), "draw, inflate, crease, crease_sharp, blob, clay_strips: no vertex moves against the brush direction (along its start normal)"),
            opt("check_self_intersections", PType::Bool, json!(true), "count self-intersecting triangle pairs before and after"),
        ],
        run: Arc::new(sculpt_stroke),
    });
    reg.add(OpSpec {
        name: "sculpt_mask",
        group: "sculpt",
        doc: "Fill, clear or invert the sculpt mask (attribute _SCULPT_MASK, 0..1; 1 = the vertex does not move). Paint the mask with sculpt_stroke brush=mask.",
        params: vec![
            req("object", PType::Str, "one object name"),
            choice("action", None, &["fill", "clear", "invert"], "fill = set all to value; clear = set all to 0; invert = 1 - mask"),
            opt("value", PType::Num, json!(1.0), "fill value 0..1"),
        ],
        run: Arc::new(sculpt_mask),
    });
    displace::register(reg);
    remesh::register(reg);
    subdiv::register(reg);
}

/// Optional choice parameter without a default.
struct Param2;
impl Param2 {
    fn choice_opt(name: &'static str, choices: &'static [&'static str], doc: &'static str) -> hcsmith_core::ops::Param {
        hcsmith_core::ops::Param { name, ty: PType::Str, default: Some(Value::Null), choices, doc }
    }
}
