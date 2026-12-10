//! M6-A tests: the Workbench engine (`render::workbench`) and the camera gate.
//!
//! Gate 2 (camera), path A: `render::camera::Camera::project` (the pixels of the render) and
//! `Camera::world_to_camera_view` against Blender 5.2 `bpy_extras.object_utils.world_to_camera_view` for 2000
//! random points of 24 cameras (`testdata/render/workbench/camera_gate_oracle.json`, made by
//! `camera_gate_oracle.py` under `blender -b`). Limits: 0.01 px in x and y, depth 1e-5 relative.

use glam::{DMat4, DVec3};
use hcsmith_core::render::camera::{Camera, CameraType, SensorFit};

fn data(name: &str) -> String {
    format!("{}/../../testdata/render/workbench/{name}", env!("CARGO_MANIFEST_DIR"))
}

fn f(v: &serde_json::Value) -> f64 {
    v.as_f64().unwrap()
}

/// Blender matrices in the JSON are rows (`list(row) for row in matrix`).
fn mat_rows(v: &serde_json::Value) -> DMat4 {
    let r: Vec<Vec<f64>> = v.as_array().unwrap().iter().map(|row| row.as_array().unwrap().iter().map(f).collect()).collect();
    DMat4::from_cols_array_2d(&std::array::from_fn(|c| std::array::from_fn(|i| r[i][c])))
}

pub fn camera_of_case(c: &serde_json::Value) -> Camera {
    Camera {
        kind: if c["type"] == "ORTHO" { CameraType::Ortho } else { CameraType::Persp },
        world: mat_rows(&c["matrix_world"]),
        lens_mm: f(&c["lens"]),
        sensor_width_mm: f(&c["sensor_width"]),
        sensor_height_mm: f(&c["sensor_height"]),
        sensor_fit: match c["sensor_fit"].as_str().unwrap() {
            "AUTO" => SensorFit::Auto,
            "HORIZONTAL" => SensorFit::Horizontal,
            _ => SensorFit::Vertical,
        },
        ortho_scale_m: f(&c["ortho_scale"]),
        shift_x: f(&c["shift_x"]),
        shift_y: f(&c["shift_y"]),
        clip_start: f(&c["clip_start"]),
        clip_end: f(&c["clip_end"]),
    }
}

#[test]
fn gate2_camera_matches_blender_world_to_camera_view() {
    let o: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(data("camera_gate_oracle.json")).unwrap()).unwrap();
    let cases = o["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 24);
    let (mut n, mut worst_render, mut worst_wtcv, mut worst_mat) = ([0usize; 2], [0.0f64; 2], [0.0f64; 2], 0.0f64);
    let mut fails = Vec::new();
    for (ci, c) in cases.iter().enumerate() {
        let cam = camera_of_case(c);
        let t = (cam.kind == CameraType::Ortho) as usize;
        let (w, h) = (c["res"][0].as_u64().unwrap() as usize, c["res"][1].as_u64().unwrap() as usize);
        let (ax, ay) = (f(&c["asp"][0]), f(&c["asp"][1]));
        let wm = cam.winmat(w, h, ax, ay);
        for (a, b) in wm.to_cols_array().iter().zip(mat_rows(&c["winmat"]).to_cols_array()) {
            worst_mat = worst_mat.max((a - b).abs() / b.abs().max(1.0));
        }
        for (p, e) in c["points"].as_array().unwrap().iter().zip(c["proj"].as_array().unwrap()) {
            let p = DVec3::new(f(&p[0]), f(&p[1]), f(&p[2]));
            let (ex, ey, ez) = (f(&e[0]) * w as f64, (1.0 - f(&e[1])) * h as f64, f(&e[2]));
            let q = cam.project(p, w, h, ax, ay).expect("point in front of the camera");
            let dr = (q.px.x - ex).abs().max((q.px.y - ey).abs());
            let v = cam.world_to_camera_view(p, Some((w as f64 * ax, h as f64 * ay)));
            let dv = (v.x * w as f64 - ex).abs().max(((1.0 - v.y) * h as f64 - ey).abs());
            worst_render[t] = worst_render[t].max(dr);
            worst_wtcv[t] = worst_wtcv[t].max(dv);
            let dz = (q.depth - ez).abs().max((v.z - ez).abs());
            if dr > 0.01 || dv > 0.01 || dz > 1e-5 * ez.abs().max(1.0) {
                fails.push(format!("case {ci} {p}: render {dr:.5} px, wtcv {dv:.5} px, depth {dz:.2e}"));
            }
            n[t] += 1;
        }
    }
    eprintln!(
        "GATE2 path A: PERSP {} points worst render {:.5} px wtcv {:.5} px; ORTHO {} points worst render {:.5} px wtcv {:.5} px; winmat worst {:.2e}",
        n[0], worst_render[0], worst_wtcv[0], n[1], worst_render[1], worst_wtcv[1], worst_mat
    );
    assert_eq!(n, [1000, 1000]);
    assert!(worst_mat <= 1e-5, "winmat {worst_mat}");
    assert!(fails.is_empty(), "{} points out of limits:\n{}", fails.len(), fails.join("\n"));
}

// ------------------------------------------------------------------------------------------------
// The op `render_workbench`
// ------------------------------------------------------------------------------------------------

use hcsmith_core::ops::{Ctx, RunOptions, run_ops};
use serde_json::{Value, json};

fn op_dir() -> std::path::PathBuf {
    let d = std::path::PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("hcsmith-workbench");
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn run_ops_json(ops: Value) -> (bool, Vec<Value>) {
    let reg = hcsmith_core::registry();
    let mut ctx = Ctx::new(&op_dir());
    let mut lines = Vec::new();
    let ok = run_ops(&reg, &mut ctx, ops.as_array().unwrap(), &RunOptions::default(), |l| lines.push(l.clone()));
    (ok, lines)
}

fn rgba(name: &str) -> image::RgbaImage {
    image::open(op_dir().join(name)).unwrap().to_rgba8()
}

#[test]
fn render_workbench_flat_single_colour_and_fitted_camera() {
    let (ok, l) = run_ops_json(json!([
        {"op": "box", "name": "b", "size_m": [1, 1, 1]},
        {"op": "render_workbench", "out": "wb_flat.png", "view": "front", "size_px": [96, 64], "render_aa": "OFF",
         "shading": {"light": "FLAT", "color_type": "SINGLE", "single_color": [1, 0, 0]}}
    ]));
    assert!(ok, "{}", l.last().unwrap());
    let r = &l[1]["result"];
    assert_eq!(r["engine"], "workbench");
    assert_eq!(r["camera"]["type"], "ORTHO");
    let img = rgba("wb_flat.png");
    assert_eq!(img.dimensions(), (96, 64));
    assert_eq!(img.get_pixel(48, 32).0, [255, 0, 0, 255]);
    assert_eq!(img.get_pixel(1, 1).0[3], 0, "transparent background");
    // The fitted camera keeps 90 % of the frame height for the 1 m box: about 58 px of 64 rows.
    let rows = (0..64).filter(|&y| img.get_pixel(48, y).0[3] == 255).count();
    assert!((56..=59).contains(&rows), "{rows} rows");
}

#[test]
fn render_workbench_camera_options_and_studio_cavity() {
    let cam = json!({"type": "PERSP", "location": [3, -4, 2.5], "look_at": [0, 0, 0], "lens_mm": 50});
    let cavity = json!({"show_cavity": true, "cavity_type": "BOTH", "curvature_ridge_factor": 1.0, "curvature_valley_factor": 1.0});
    let (ok, l) = run_ops_json(json!([
        {"op": "box", "name": "b", "size_m": [1, 1, 1]},
        {"op": "render_workbench", "out": "wb_studio.png", "size_px": 64, "background": [0.25, 0.25, 0.25], "camera": cam, "render_aa": "5"},
        {"op": "render_workbench", "out": "wb_cavity.png", "size_px": 64, "background": [0.25, 0.25, 0.25], "camera": cam, "render_aa": "5",
         "shading": cavity}
    ]));
    assert!(ok, "{}", l.last().unwrap());
    assert_eq!(l[1]["result"]["camera"]["type"], "PERSP");
    let a = rgba("wb_studio.png");
    let b = rgba("wb_cavity.png");
    // The box is in the centre; the background is the given display colour (64 = 0.25 x 255).
    assert_eq!(a.get_pixel(0, 0).0, [64, 64, 64, 255]);
    assert_ne!(a.get_pixel(32, 32).0, a.get_pixel(0, 0).0);
    // The cavity and the curvature change some surface pixels, not the background.
    assert_eq!(b.get_pixel(0, 0).0, [64, 64, 64, 255]);
    let changed = a.pixels().zip(b.pixels()).filter(|(p, q)| p != q).count();
    assert!(changed > 0, "the cavity changed no pixel");
    // The same op gives the same bytes again (no random values).
    let (ok, _) = run_ops_json(json!([
        {"op": "box", "name": "b", "size_m": [1, 1, 1]},
        {"op": "render_workbench", "out": "wb_cavity2.png", "size_px": 64, "background": [0.25, 0.25, 0.25], "camera": cam, "render_aa": "5",
         "shading": cavity}
    ]));
    assert!(ok);
    assert_eq!(b.as_raw(), rgba("wb_cavity2.png").as_raw());
}

#[test]
fn render_workbench_errors_name_the_gap() {
    let bad = |op: Value| -> String {
        let mut o = json!({"op": "render_workbench", "out": "wb_bad.png", "size_px": 32});
        for (k, v) in op.as_object().unwrap() {
            o[k] = v.clone();
        }
        let (ok, l) = run_ops_json(json!([{"op": "box", "name": "b", "size_m": [1, 1, 1]}, o]));
        assert!(!ok);
        l.last().unwrap()["error"].as_str().unwrap().to_string()
    };
    let e = bad(json!({"shading": {"light": "MATCAP"}}));
    assert!(e.contains("NotImplementedError") && e.contains("MATCAP"), "{e}");
    let e = bad(json!({"shading": {"show_shadows": true}}));
    assert!(e.contains("NotImplementedError") && e.contains("show_shadows"), "{e}");
    let e = bad(json!({"shading": {"colour": "x"}}));
    assert!(e.contains("unknown shading key 'colour'"), "{e}");
    let e = bad(json!({"shading": {"render_aa": "5"}}));
    assert!(e.contains("op parameter"), "{e}");
    let e = bad(json!({"render_aa": "FXAA"}));
    assert!(e.contains("FXAA"), "{e}");
    let e = bad(json!({"camera": {"location": [0, -5, 0]}}));
    assert!(e.contains("look_at") && e.contains("rotation_deg"), "{e}");
    let e = bad(json!({"camera": {"location": [0, -5, 0], "look_at": [0, 0, 0], "lens": 50}}));
    assert!(e.contains("unknown camera key 'lens'"), "{e}");
    let e = bad(json!({"background": "plain"}));
    assert!(e.contains("transparent"), "{e}");
}

#[test]
fn render_op_has_no_workbench_params() {
    // P5 rule: the `render` op does not change; the Workbench engine is the op `render_workbench`.
    let reg = hcsmith_core::registry();
    let r = reg.ops.iter().find(|o| o.name == "render").unwrap();
    assert!(r.params.iter().all(|p| p.name != "engine" && p.name != "workbench"));
    let w = reg.ops.iter().find(|o| o.name == "render_workbench").unwrap();
    assert_eq!((w.group, hcsmith_core::spec::doc_group(w)), ("render", "workbench"));
    assert!(hcsmith_core::spec::EXTENDED_GROUPS.contains(&"workbench"));
}
