//! Parity dump for the numpy reference (sculpt/ref/sculpt_ref.py).
//! `ref_dump CONFIG.json OUT.json`: CONFIG = {"glb", "object", "brush", "strength"?, "direction"?, "falloff"?,
//! "hardness"?, "auto_smooth"?, "path_m", "radius_m", "pressure", "symmetry": bits}. The object must have an
//! identity transform (local Z-up = world Z-up). OUT has the welded mesh, the brush values, the dabs that ran,
//! and the positions after the stroke.
use glam::DVec3;
use hcsmith_sculpt::brush::{Brush, Curve};
use hcsmith_sculpt::mesh::SculptMesh;
use hcsmith_sculpt::stroke::{StrokeInput, run_stroke};
use serde_json::{Value, json};

fn v3(v: &Value) -> DVec3 {
    DVec3::new(v[0].as_f64().unwrap(), v[1].as_f64().unwrap(), v[2].as_f64().unwrap())
}
fn arr(v: &[DVec3]) -> Value {
    Value::Array(v.iter().map(|p| json!([p.x, p.y, p.z])).collect())
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let cfg: Value = serde_json::from_str(&std::fs::read_to_string(&a[1]).unwrap()).unwrap();
    let scene = hcsmith_core::Scene::load(std::path::Path::new(cfg["glb"].as_str().unwrap())).unwrap();
    let node = scene.select_objects(cfg["object"].as_str().unwrap_or("*")).unwrap()[0];
    let (mut m, _) = SculptMesh::from_scene(&scene, node).unwrap();
    let mut b = Brush::preset(cfg["brush"].as_str().unwrap()).unwrap();
    if let Some(s) = cfg["strength"].as_f64() {
        b.strength = s;
    }
    if let Some(d) = cfg["direction"].as_str() {
        b.dir_in = d == "subtract";
    }
    if let Some(f) = cfg["falloff"].as_str() {
        b.curve = Curve::parse(f).unwrap();
    }
    if let Some(h) = cfg["hardness"].as_f64() {
        b.hardness = h;
    }
    if let Some(s) = cfg["auto_smooth"].as_f64() {
        b.auto_smooth = s;
    }
    if let Some(mode) = cfg["smooth_mode"].as_str() {
        b.smooth_surface = mode == "surface";
    }
    if let Some(v) = cfg["shape_preservation"].as_f64() {
        b.surface_alpha = v;
    }
    if let Some(s) = cfg["spacing_pct"].as_f64() {
        b.spacing_pct = s;
    }
    if let Some(mask) = cfg["mask_sphere"].as_array() {
        // [cx, cy, cz, r, value]: set the mask in a sphere before the stroke
        let c = DVec3::new(mask[0].as_f64().unwrap(), mask[1].as_f64().unwrap(), mask[2].as_f64().unwrap());
        for v in 0..m.len() {
            if (m.pos[v] - c).length() < mask[3].as_f64().unwrap() {
                m.mask[v] = mask[4].as_f64().unwrap();
            }
        }
        m.has_mask = true;
    }
    let mut path: Vec<DVec3> = cfg["path_m"].as_array().map(|a| a.iter().map(v3).collect()).unwrap_or_default();
    if let Some(fr) = cfg["path_frac"].as_array() {
        // points as fractions of the local bounding box
        let (mut lo, mut hi) = (DVec3::splat(f64::INFINITY), DVec3::splat(f64::NEG_INFINITY));
        for p in &m.pos {
            lo = lo.min(*p);
            hi = hi.max(*p);
        }
        path = fr.iter().map(|f| lo + (hi - lo) * v3(f)).collect();
    }
    let input = StrokeInput {
        pressure: vec![cfg["pressure"].as_f64().unwrap_or(1.0)],
        radius: vec![cfg["radius_m"].as_f64().unwrap()],
        view_dir: None,
        symm: cfg["symmetry"].as_u64().unwrap_or(0) as u8,
        lock: [false; 3],
        path,
        ..Default::default()
    };
    let pos0 = m.pos.clone();
    let mask0 = m.mask.clone();
    let t = std::time::Instant::now();
    let r = run_stroke(&mut m, &b, &input);
    let ms = t.elapsed().as_secs_f64() * 1000.0;
    let out = json!({
        "pos0": arr(&pos0),
        "tris": m.tris.iter().map(|t| json!(t)).collect::<Vec<_>>(),
        "mask0": mask0,
        "has_mask": m.has_mask,
        "brush": {
            "type": format!("{:?}", b.ty), "strength": b.strength, "curve": b.curve.name(), "hardness": b.hardness,
            "normal_radius_factor": b.normal_radius_factor, "area_radius_factor": b.area_radius_factor,
            "area_radius_pressure": b.area_radius_pressure, "accum": b.accum(), "dir_in": b.dir_in,
            "plane_offset": b.plane_offset, "crease_pinch_factor": b.crease_pinch_factor, "tip_roundness": b.tip_roundness,
            "tip_scale_x": b.tip_scale_x, "plane_height": b.plane_height, "plane_depth": b.plane_depth, "plane_swap": b.plane_swap,
            "layer_height": b.layer_height, "auto_smooth": b.auto_smooth, "spacing_pct": b.spacing_pct, "space_atten": b.space_atten,
            "smooth_surface": b.smooth_surface, "surface_alpha": b.surface_alpha, "surface_beta": b.surface_beta, "surface_iterations": b.surface_iterations
        },
        "dabs": r.dabs.iter().map(|d| json!({"loc": [d.location.x, d.location.y, d.location.z], "pressure": d.pressure, "radius": d.radius,
            "view": [d.view_normal.x, d.view_normal.y, d.view_normal.z]})).collect::<Vec<_>>(),
        "grab_targets": arr(&r.grab_targets),
        "overlap": r.overlap,
        "symm": input.symm,
        "pos1": arr(&m.pos),
        "mask1": m.mask,
        "ms": ms,
    });
    std::fs::write(&a[2], serde_json::to_string(&out).unwrap()).unwrap();
    println!("dabs {} ms {:.1}", r.dabs.len(), ms);
}
