//! The op `render_pbr` through the op registry (as the CLI and the MCP server run it).
use hcsmith_core::ops::{Ctx, RunOptions, run_ops};
use serde_json::{Value, json};
use std::path::PathBuf;

fn out_dir(name: &str) -> PathBuf {
    let d = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("render_pbr").join(name);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn run(ops: Value, dir: &PathBuf) -> (bool, Vec<Value>) {
    let mut reg = hcsmith_core::registry();
    hcsmith_render::register(&mut reg);
    let mut ctx = Ctx::new(dir);
    let mut lines = Vec::new();
    let ok = run_ops(&reg, &mut ctx, ops.as_array().unwrap(), &RunOptions::default(), |l| lines.push(l.clone()));
    (ok, lines)
}

fn scene_ops() -> Vec<Value> {
    vec![
        json!({"op": "material", "name": "grey", "base_color": [0.8, 0.8, 0.8], "roughness": 0.5}),
        json!({"op": "sphere", "name": "ball", "radius_m": 0.5, "center_m": [0, 0, 0.5], "material": "grey"}),
    ]
}

fn result(lines: &[Value]) -> Value {
    lines.last().unwrap()["result"].clone()
}

#[test]
fn three_point_render_is_lit_and_reports_its_lights() {
    let d = out_dir("three_point");
    let mut ops = scene_ops();
    ops.push(json!({"op": "render_pbr", "out": "a.png", "size_px": 64, "samples": 8, "light_preset": "three_point"}));
    let (ok, lines) = run(json!(ops), &d);
    assert!(ok, "{lines:?}");
    let r = result(&lines);
    assert_eq!(r["engine"], "BLENDER_EEVEE");
    assert_eq!(r["light_preset"], "three_point");
    assert_eq!(r["lights"].as_array().unwrap().len(), 3);
    assert_eq!(r["view_transform"], "AgX");
    let im = image::open(d.join("a.png")).unwrap().to_rgb8();
    assert_eq!(im.dimensions(), (64, 64));
    // The centre of the ball is lit (AgX, 0.8 albedo): a mid grey, not black and not clipped.
    let c = im.get_pixel(32, 32)[1];
    assert!((90..=235).contains(&c), "centre {c}");
    // The corner is the world colour 0.05 through AgX.
    assert!(im.get_pixel(0, 0)[1] < 90, "corner {:?}", im.get_pixel(0, 0));
}

#[test]
fn auto_uses_three_point_without_scene_lights_and_sheets_have_cells() {
    let d = out_dir("sheet");
    let mut ops = scene_ops();
    ops.push(json!({"op": "render_pbr", "out": "s.png", "views": ["front", "top"], "cell_px": 48, "samples": 4, "background": "transparent"}));
    let (ok, lines) = run(json!(ops), &d);
    assert!(ok, "{lines:?}");
    let r = result(&lines);
    assert_eq!(r["light_preset"], "three_point");
    assert_eq!(r["size"], json!([96, 48]));
    let im = image::open(d.join("s.png")).unwrap().to_rgba8();
    assert_eq!(im.get_pixel(0, 0)[3], 0, "transparent corner");
    assert_eq!(im.get_pixel(24, 24)[3], 255);
    assert_eq!(im.get_pixel(72, 24)[3], 255);
}

#[test]
fn background_colour_camera_and_standard_view() {
    let d = out_dir("bg");
    let mut ops = scene_ops();
    ops.push(json!({"op": "render_pbr", "out": "b.png", "size_px": [40, 30], "samples": 2, "light_preset": "rim", "background": [1, 0, 0],
                    "view_transform": "Standard", "camera": {"type": "PERSP", "location": [0, -4, 0.5], "look_at": [0, 0, 0.5], "fov_deg": 40}}));
    let (ok, lines) = run(json!(ops), &d);
    assert!(ok, "{lines:?}");
    let r = result(&lines);
    assert_eq!(r["camera"]["type"], "PERSP");
    assert_eq!(r["lut_source"], "none");
    let im = image::open(d.join("b.png")).unwrap().to_rgb8();
    assert_eq!(im.dimensions(), (40, 30));
    assert_eq!(im.get_pixel(0, 0).0, [255, 0, 0]);
}

#[test]
fn bad_values_give_clear_errors() {
    let d = out_dir("errors");
    for (op, must) in [
        (json!({"op": "render_pbr", "out": "e.png", "light_preset": "hdr_env"}), "needs 'hdr'"),
        (json!({"op": "render_pbr", "out": "e.png", "light_preset": "studio"}), "three_point"),
        (json!({"op": "render_pbr", "out": "e.png", "views": ["iso"], "camera": {"location": [0, -3, 0], "look_at": [0, 0, 0]}}), "not both"),
        (json!({"op": "render_pbr", "out": "e.png", "camera": {"location": [0, -3, 0], "aim": [0, 0, 0]}}), "unknown camera key 'aim'"),
        (json!({"op": "render_pbr", "out": "e.png", "look": "Ultra"}), "AgX - Punchy"),
        (json!({"op": "render_pbr", "out": "e.png", "view_transform": "Filmic", "ocio_dir": "/nonexistent/ocio"}), "/nonexistent/ocio"),
    ] {
        let mut ops = scene_ops();
        ops.push(op.clone());
        let (ok, lines) = run(json!(ops), &d);
        assert!(!ok, "{op}");
        let text = serde_json::to_string(&lines).unwrap();
        assert!(text.contains(must), "{op}: {text}");
    }
}
