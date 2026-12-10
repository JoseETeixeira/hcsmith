//! M6 step 0 gate: `render::Camera` against Blender 5.2 (`testdata/render/camera_oracle.json`, made by
//! `testdata/render/camera_oracle.py` under `blender -b`). Projection matrix = `Object.calc_matrix_camera`,
//! projected points = `bpy_extras.object_utils.world_to_camera_view` (x, y from the lower left in 0..1, z = depth).
//! Limits: 1e-5 (Blender computes in float32).

use glam::{DMat4, DVec3};
use hcsmith_core::render::camera::{Camera, CameraType, SensorFit};

fn oracle() -> serde_json::Value {
    let p = concat!(env!("CARGO_MANIFEST_DIR"), "/../../testdata/render/camera_oracle.json");
    serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap()
}

fn f(v: &serde_json::Value) -> f64 {
    v.as_f64().unwrap()
}

/// Blender matrices in the JSON are rows (`list(row) for row in matrix`).
fn mat_rows(v: &serde_json::Value) -> DMat4 {
    let r: Vec<Vec<f64>> = v.as_array().unwrap().iter().map(|row| row.as_array().unwrap().iter().map(f).collect()).collect();
    DMat4::from_cols_array_2d(&std::array::from_fn(|c| std::array::from_fn(|i| r[i][c])))
}

#[test]
fn camera_matches_blender() {
    let o = oracle();
    let d = &o["defaults"];
    let def = Camera::default();
    assert_eq!((f(&d["lens"]), f(&d["sensor_width"]), f(&d["sensor_height"]), f(&d["ortho_scale"])), (def.lens_mm, def.sensor_width_mm, def.sensor_height_mm, def.ortho_scale_m));
    assert!((f(&d["clip_start"]) - def.clip_start).abs() < 1e-7 && f(&d["clip_end"]) == def.clip_end);
    let mut n = 0;
    for c in o["cases"].as_array().unwrap() {
        let name = c["name"].as_str().unwrap();
        let shift = c.get("shift").and_then(|s| s.as_array()).map(|s| (f(&s[0]), f(&s[1]))).unwrap_or((0.0, 0.0));
        let cam = Camera {
            kind: if c["type"] == "ORTHO" { CameraType::Ortho } else { CameraType::Persp },
            world: mat_rows(&c["world"]),
            lens_mm: c.get("lens").map(f).unwrap_or(50.0),
            sensor_fit: if c.get("fit").and_then(|v| v.as_str()) == Some("VERTICAL") { SensorFit::Vertical } else { SensorFit::Auto },
            ortho_scale_m: c.get("ortho").map(f).unwrap_or(6.0),
            shift_x: shift.0,
            shift_y: shift.1,
            ..Default::default()
        };
        let (rx, ry) = (c["res"][0].as_u64().unwrap() as usize, c["res"][1].as_u64().unwrap() as usize);
        let (ax, ay) = (f(&c["asp"][0]), f(&c["asp"][1]));
        let wm = cam.winmat(rx, ry, ax, ay);
        let bm = mat_rows(&c["winmat"]);
        for (a, b) in wm.to_cols_array().iter().zip(bm.to_cols_array()) {
            assert!((a - b).abs() <= 1e-5 * b.abs().max(1.0), "{name}: winmat {wm:?} vs {bm:?}");
        }
        for (p, e) in c["points"].as_array().unwrap().iter().zip(c["proj"].as_array().unwrap()) {
            let p = DVec3::new(f(&p[0]), f(&p[1]), f(&p[2]));
            let q = cam.project(p, rx, ry, ax, ay).unwrap();
            let (x01, y01) = (q.px.x / rx as f64, 1.0 - q.px.y / ry as f64);
            assert!((x01 - f(&e[0])).abs() < 1e-5 && (y01 - f(&e[1])).abs() < 1e-5, "{name}: {p} -> ({x01}, {y01}) vs {e}");
            assert!((q.depth - f(&e[2])).abs() < 1e-5 * f(&e[2]).abs().max(1.0), "{name}: depth {} vs {}", q.depth, e[2]);
            n += 1;
        }
    }
    assert_eq!(n, 20);
}
