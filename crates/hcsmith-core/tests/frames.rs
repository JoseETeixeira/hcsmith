//! M6-C tests: the op `render_frames` (`render::frames`) on a small skinned glTF with one action.
//!
//! `testdata/render/frames/frames_oracle.py` (blender -b) makes `skin_anim.glb` and the BLENDER_WORKBENCH frames
//! `blender/frame_####.png` (64 x 64, frames 1 to 10 step 3). The op must write the same file names, and the
//! silhouettes (alpha >= 128) must agree (IoU >= 0.95 on this small frame; gate 1 of the lane uses 720 x 720).

use hcsmith_core::ops::Ctx;
use hcsmith_core::scene::Scene;
use serde_json::json;
use std::path::{Path, PathBuf};

fn data(name: &str) -> PathBuf {
    PathBuf::from(format!("{}/../../testdata/render/frames/{name}", env!("CARGO_MANIFEST_DIR")))
}

fn mask(p: &Path) -> Vec<bool> {
    let img = image::open(p).unwrap_or_else(|e| panic!("{}: {e}", p.display())).to_rgba8();
    img.pixels().map(|px| px.0[3] >= 128).collect()
}

fn run(ctx: &mut Ctx, op: serde_json::Value) -> hcsmith_core::Result<serde_json::Value> {
    let reg = hcsmith_core::registry();
    let (spec, args) = reg.validate(&op)?;
    (spec.run)(ctx, &args)
}

/// View transform Standard: the core test build has no AgX processor (hcsmith-render registers it).
fn standard() -> serde_json::Value {
    json!({"view_transform": "Standard", "look": "None", "exposure": 0.0, "gamma": 1.0})
}

fn camera() -> serde_json::Value {
    json!({"type": "PERSP", "lens": 50.0, "location": [0.0, -6.0, 1.0], "rotation_euler_deg": [90.0, 0.0, 0.0]})
}

#[test]
fn render_frames_matches_blender_names_and_silhouettes() {
    let out = std::env::temp_dir().join(format!("hcsmith_frames_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&out);
    let mut ctx = Ctx::new(&out);
    ctx.scene = Scene::load(&data("skin_anim.glb")).unwrap();
    let r = run(
        &mut ctx,
        json!({"op": "render_frames", "out": out.join("frame_####").to_string_lossy(), "camera": camera(), "frame_start": 1,
               "frame_end": 10, "frame_step": 3, "size_px": [64, 64], "film_transparent": true, "engine": "HCSMITH_SOLID",
               "view_settings": standard()}),
    )
    .unwrap();
    assert_eq!(r["frames"], 4, "{r}");
    let mut names: Vec<String> = std::fs::read_dir(&out).unwrap().map(|e| e.unwrap().file_name().to_string_lossy().to_string()).collect();
    names.sort();
    let mut want: Vec<String> = std::fs::read_dir(data("blender")).unwrap().map(|e| e.unwrap().file_name().to_string_lossy().to_string()).collect();
    want.sort();
    assert_eq!(names, want);
    let mut first_last = Vec::new();
    for n in &want {
        let (a, b) = (mask(&data(&format!("blender/{n}"))), mask(&out.join(n)));
        let inter = a.iter().zip(&b).filter(|(x, y)| **x && **y).count();
        let union = a.iter().zip(&b).filter(|(x, y)| **x || **y).count();
        let iou = inter as f64 / union.max(1) as f64;
        assert!(iou >= 0.95, "{n}: IoU {iou:.4} (blender {} px, hcsmith {} px)", a.iter().filter(|x| **x).count(), b.iter().filter(|x| **x).count());
        first_last.push(b);
    }
    // The bone bends: the first and the last frame differ.
    assert_ne!(first_last[0], first_last[3]);
    let _ = std::fs::remove_dir_all(&out);
}

#[test]
fn render_frames_errors_are_clear() {
    let out = std::env::temp_dir().join(format!("hcsmith_frames_err_{}", std::process::id()));
    let mut ctx = Ctx::new(&out);
    ctx.scene = Scene::load(&data("skin_anim.glb")).unwrap();
    let base = json!({"op": "render_frames", "out": out.join("f_####").to_string_lossy(), "camera": camera(), "size_px": 32,
                      "view_settings": standard()});
    // The core alone has no AgX processor (hcsmith-render registers it): AgX, the Blender default, is a clear error.
    let mut o = base.clone();
    o["view_settings"] = json!({"view_transform": "AgX"});
    let e = run(&mut ctx, o).unwrap_err().to_string();
    assert!(e.contains("hcsmith-render"), "{e}");
    let mut o = base.clone();
    o["frame_step"] = json!(0);
    assert!(run(&mut ctx, o).unwrap_err().to_string().contains("frame_step"));
    let mut o = base.clone();
    o["engine"] = json!("NO_SUCH_ENGINE");
    let e = run(&mut ctx, o).unwrap_err().to_string();
    assert!(e.contains("HCSMITH_SOLID"), "{e}");
    let mut o = base.clone();
    o["animation"] = json!("missing");
    assert!(run(&mut ctx, o).unwrap_err().to_string().contains("does not exist"));
    let o = json!({"op": "render_frames", "out": "x_####", "size_px": 32});
    assert!(run(&mut ctx, o).unwrap_err().to_string().contains("camera"));
    let _ = std::fs::remove_dir_all(&out);
}

#[test]
fn render_frames_default_engine_is_workbench() {
    // No `engine` value and no scene engine: the op uses BLENDER_WORKBENCH (lane M6-A), the engine of the oracle frames.
    let out = std::env::temp_dir().join(format!("hcsmith_frames_wb_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&out);
    let mut ctx = Ctx::new(&out);
    ctx.scene = Scene::load(&data("skin_anim.glb")).unwrap();
    let r = run(
        &mut ctx,
        json!({"op": "render_frames", "out": out.join("frame_####").to_string_lossy(), "camera": camera(), "frame_start": 1,
               "frame_end": 10, "frame_step": 3, "size_px": [64, 64], "film_transparent": true, "view_settings": standard()}),
    )
    .unwrap();
    assert_eq!(r["engine"], "BLENDER_WORKBENCH", "{r}");
    assert_eq!(r["frames"], 4, "{r}");
    for e in std::fs::read_dir(data("blender")).unwrap() {
        let n = e.unwrap().file_name();
        let (a, b) = (mask(&data("blender").join(&n)), mask(&out.join(&n)));
        let inter = a.iter().zip(&b).filter(|(x, y)| **x && **y).count();
        let union = a.iter().zip(&b).filter(|(x, y)| **x || **y).count();
        let iou = inter as f64 / union.max(1) as f64;
        assert!(iou >= 0.95, "{n:?}: IoU {iou:.4}");
    }
    let _ = std::fs::remove_dir_all(&out);
}
