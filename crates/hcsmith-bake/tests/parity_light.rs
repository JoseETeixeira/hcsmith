//! Parity of the light bake passes `diffuse` and `combined` (lane M6-D) with Blender 5.2 Cycles.
//!
//! Fixture: `testdata/bake/fixtures/lit/lit_lights.glb` (scene `lit`: Ground with a checker texture, smooth Ball
//! with metallic 0.25, flat emissive Box; a sun, a point, a spot and an area light; world colour). Oracle: Cycles
//! CPU bakes of the same scene, 256 px, each object onto itself, seed 0, in a data folder (`oracle/out_lit`, see
//! `common`). The test skips when no data folder has the oracle files.
//! Metric (lane gate): PSNR = 10 log10(1 / MSE) over linear R, G, B of the texels that both sides bake.
//! Limits: COLOR 45 dB at 1 sample; DIRECT, DIRECT+COLOR, COMBINED (all flags and no indirect) 35 dB at 1024 samples.
mod common;
use common::*;
use serde_json::json;
use std::path::PathBuf;

const N: usize = 256;

fn fixture() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../testdata/bake/fixtures/lit/lit_lights.glb")
}

fn psnr(bl: &(Vec<[f32; 4]>, Vec<bool>), ou: &(Vec<[f32; 4]>, Vec<bool>)) -> (f64, f64) {
    let (mut se, mut n, mut same) = (0.0f64, 0usize, 0usize);
    for i in 0..bl.0.len() {
        if bl.1[i] == ou.1[i] {
            same += 1;
        }
        if bl.1[i] && ou.1[i] {
            for c in 0..3 {
                let d = (bl.0[i][c] - ou.0[i][c]) as f64;
                se += d * d;
            }
            n += 3;
        }
    }
    (10.0 * (1.0 / (se / n as f64)).log10(), same as f64 / bl.0.len() as f64)
}

#[test]
#[ignore = "about 4 minutes with 4 threads (1024 samples); run with --ignored and HCSMITH_BAKE_DATA"]
fn lit_scene_meets_the_gate() {
    let jobs: [(&str, &str, &[&str], u32, f64); 5] = [
        ("color", "diffuse", &["color"], 1, 45.0),
        ("direct", "diffuse", &["direct"], 1024, 35.0),
        ("direct_color", "diffuse", &["direct", "color"], 1024, 35.0),
        ("comb_all", "combined", &["emit", "direct", "indirect", "diffuse", "glossy", "transmission"], 1024, 35.0),
        ("comb_noind", "combined", &["emit", "direct", "diffuse", "glossy"], 1024, 35.0),
    ];
    let Some(d) = need(&["oracle/out_lit/Ground__color.f32", "oracle/out_lit/Ball__comb_all.f32"]) else { return };
    let o = out_dir("lit");
    for target in ["Ground", "Ball", "Box"] {
        for (name, pass, filter, samples, limit) in jobs {
            let file = format!("{target}__{name}.f32");
            run(
                json!([{"op": "load", "path": fixture()},
                       {"op": "bake", "pass": pass, "low": target, "size_px": N, "margin_px": 0, "samples": samples, "seed": 0,
                        "pass_filter": filter, "color_space": "linear", "out_raw": file, "threads": 4}]),
                &o,
            );
            let (p, mask) = psnr(&blender_f32(&d.join(format!("oracle/out_lit/{file}")), N), &ours_f32(&o.join(&file), N));
            eprintln!("lit {target} {name}: PSNR {p:.2} dB, mask {mask:.6}");
            assert!(mask >= 0.999, "{target} {name}: mask {mask}");
            assert!(p >= limit, "{target} {name}: PSNR {p:.2} dB < {limit}");
        }
    }
}
