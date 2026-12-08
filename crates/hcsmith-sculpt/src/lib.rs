//! hcsmith-sculpt: Blender 5.2 sculpt brushes for headless agents, plus an SDF voxel remesh.
//!
//! GPL-2.0-or-later: the brush code is a port of Blender 5.2 (fbe6228). See `docs/ported/sculpt.md`.

pub mod brush;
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
use stroke::{StrokeInput, run_stroke, uniform_scale};

fn r6(x: f64) -> f64 {
    (x * 1e6).round() / 1e6
}
fn v6(v: DVec3) -> [f64; 3] {
    [r6(v.x), r6(v.y), r6(v.z)]
}

/// One node from the `object` parameter (exactly one object).
fn one_object(ctx: &Ctx, a: &Args) -> Result<usize> {
    let name = a.str("object");
    let nodes = ctx.scene.select_objects(&name)?;
    match nodes.len() {
        1 => Ok(nodes[0]),
        0 => Err(Error::msg(format!("op '{}': no object '{name}'. Objects: {}", a.op, ctx.scene.object_names().join(", ")))),
        n => Err(Error::msg(format!("op '{}': '{name}' selects {n} objects; give one object name. Objects: {}", a.op, ctx.scene.object_names().join(", ")))),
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
    };
    let repeat = a.int("repeat").max(1) as usize;
    let check_si = a.bool("check_self_intersections");
    let before = m.pos.clone();
    let before_n = m.normals().to_vec();
    let mask_before = m.mask.clone();
    let st0 = world_stats(&m, &to_world, check_si);
    let mut dabs = 0;
    let mut max_proj: f64 = 0.0;
    let mut overlap = 1.0;
    for _ in 0..repeat {
        let r = run_stroke(&mut m, &brush, &input);
        dabs += r.dabs.len();
        max_proj = max_proj.max(r.max_projection * s);
        overlap = r.overlap;
    }
    let moved: Vec<bool> = m.pos.iter().zip(&before).map(|(a, b)| (*a - *b).length_squared() > 0.0).collect();
    let mut n_moved = 0;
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
        "bbox_before_m": [v6(DVec3::from(st0.bbox_min)), v6(DVec3::from(st0.bbox_max))],
        "bbox_after_m": [v6(DVec3::from(st1.bbox_min)), v6(DVec3::from(st1.bbox_max))],
        "ms": t0.elapsed().as_millis() as u64,
    });
    if brush.ty == BrushType::Mask {
        out["mask_verts_changed"] = json!(mask_changed);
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
            ctx.warn("sculpt_stroke: the stroke made new self-intersections. Use a lower strength, a larger radius_m, or a smooth stroke.".to_string());
        }
    }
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
strength is the Blender brush Strength: Blender squares it, then uses a per-brush factor (draw 1, inflate 0.25, clay_strips 0.3 x pressure^1.5, \
crease 1, smooth = iterations). One dab moves a vertex at most about radius_m x strength^2 x factor x overlap_factor x falloff; overlap_factor (in the result) is 0.2 at the default 10 % spacing, \
so one inflate dab at radius 0.25 m, strength 0.6 moves 0.25 x 0.36 x 0.25 x 0.2 = 4.5 mm. More dabs along the path and repeat add up (see the sculpt notes). Defaults = the Blender 5.2 brush preset. \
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
            opt("auto_smooth", PType::Num, json!(0.0), "0..1 smooth after each dab (Blender Auto-Smooth)"),
            opt("layer_height_m", PType::Num, Value::Null, "layer brush: height in metres (default 0.05 m)"),
            opt("plane_offset", PType::Num, Value::Null, "clay_strips / plane brushes: plane offset in brush radii; default = preset"),
            opt("crease_pinch_factor", PType::Num, Value::Null, "crease / blob: pinch amount 0..1; default = preset"),
            opt("plane_trim", PType::Num, Value::Null, "clay_strips: skip vertices farther than plane_trim (0..1 of radius) from the plane"),
            opt("repeat", PType::Int, json!(1), "run the same stroke this many times"),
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
