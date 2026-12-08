//! BAKE.md 7.1 (b), the real case: Tripo high (`bench/inputs/chapel_reredos_tripo_raw.glb`, with a
//! normal map) onto `bench/inputs/p7_low.glb`. 1024 px, extrusion 0.02 m, max ray 0.04 m. Oracle:
//! `bake/oracle/job_p7.json`. Slow (about 10 s): `cargo test -p hcsmith-bake -- --ignored`.
//! The Cycles GGX energy tables (`src/ggx.rs`), the exact Blender vertex normals and the f32 cage ray
//! give 99.93 % <= 0.5 deg (BAKE.md gate 99.5 %). The last 0.5 % before R2 item 7 came from coincident
//! duplicate faces in the Tripo mesh: Blender keeps the face with the smaller f32 watertight t
//! (`cage.rs`). The rest (0.07 %) are exact f32 ties, where the Blender BVH visit order decides.
mod common;
use common::*;
use serde_json::json;

const N: usize = 1024;

fn ops(extra: serde_json::Value) -> serde_json::Value {
    let d = need(&["../bench/inputs/p7_low.glb"]).unwrap();
    let mut v = load_low_high(&d.join("../bench/inputs/p7_low.glb"), &[d.join("../bench/inputs/chapel_reredos_tripo_raw.glb")]);
    let mut b = json!({"op": "bake", "low": "low", "high": "*tripo*", "size_px": N, "margin_px": 0,
        "cage_extrusion_m": 0.02, "max_ray_distance_m": 0.04});
    for (k, x) in extra.as_object().unwrap() {
        b[k] = x.clone();
    }
    v.push(b);
    serde_json::Value::Array(v)
}

#[test]
#[ignore]
fn p7_normal_tangent_space() {
    let Some(d) = need(&["../bench/inputs/p7_low.glb", "oracle/out_p7/normal_f.f32"]) else { return };
    let o = out_dir("p7_normal");
    run(ops(json!({"pass": "normal", "out_raw": "normal_f.f32"})), &o);
    let s = compare(&blender_f32(&d.join("oracle/out_p7/normal_f.f32"), N), &ours_f32(&o.join("normal_f.f32"), N), normal_angle);
    report("p7 normal tangent", &s);
    assert!(s.mask_equal_share >= 0.9999 && s.share_le(0.5) >= 0.995 && s.share_le(0.01) >= 0.99);
}

#[test]
#[ignore]
fn p7_normal_without_high_normal_map() {
    let Some(d) = need(&["../bench/inputs/p7_low.glb", "oracle/out_p7nm/normal_nomap.f32"]) else { return };
    let o = out_dir("p7_nomap");
    run(ops(json!({"pass": "normal", "normal_space": "world", "high_normal_map": false, "out_raw": "normal_nomap.f32"})), &o);
    let s = compare(&blender_f32(&d.join("oracle/out_p7nm/normal_nomap.f32"), N), &ours_f32(&o.join("normal_nomap.f32"), N), normal_angle);
    report("p7 normal no map", &s);
    assert!(s.mask_equal_share >= 0.9999 && s.share_le(0.5) >= 0.999);
}

#[test]
#[ignore]
fn p7_ao_64_samples() {
    let Some(d) = need(&["../bench/inputs/p7_low.glb", "oracle/out_p7/ao_f.f32"]) else { return };
    let o = out_dir("p7_ao");
    run(ops(json!({"pass": "ao", "samples": 64, "ao_distance_m": 10.0, "out_raw": "ao_f.f32"})), &o);
    let s = compare(&blender_f32(&d.join("oracle/out_p7/ao_f.f32"), N), &ours_f32(&o.join("ao_f.f32"), N), |a, b| (a[0] - b[0]).abs() as f64);
    report("p7 ao", &s);
    assert!(s.mean() <= 0.02);
}

#[test]
#[ignore]
fn p7_base_color() {
    let Some(d) = need(&["../bench/inputs/p7_low.glb", "oracle/out_p7/base_f.f32"]) else { return };
    let o = out_dir("p7_base");
    run(ops(json!({"pass": "base_color", "color_space": "linear", "out_raw": "base_f.f32"})), &o);
    let s = compare(&blender_f32(&d.join("oracle/out_p7/base_f.f32"), N), &ours_f32(&o.join("base_f.f32"), N), |a, b| {
        (0..3).map(|c| (srgb(a[c] as f64) - srgb(b[c] as f64)).abs() * 255.0).fold(0.0, f64::max)
    });
    report("p7 base_color (/255)", &s);
    // JPEG decoder differences (image crate against Blender's libjpeg) give a few large texels.
    assert!(s.mean() <= 1.0 && s.share_le(3.0) >= 0.999);
}

/// Roughness and metallic (glTF metallicRoughness texture, G and B). Oracle: the value that feeds the
/// Principled input, through an Emission shader (`INPUT_EMIT`, `job_p7rough.json`, `job_p7metal.json`).
#[test]
#[ignore]
fn p7_roughness_and_metallic() {
    let Some(d) = need(&["../bench/inputs/p7_low.glb", "oracle/out_p7mr/rough.f32", "oracle/out_p7mr/metal.f32"]) else { return };
    let o = out_dir("p7_mr");
    for (pass, name) in [("roughness", "rough"), ("metallic", "metal")] {
        run(ops(json!({"pass": pass, "out_raw": format!("{name}.f32")})), &o);
        let s = compare(&blender_f32(&d.join(format!("oracle/out_p7mr/{name}.f32")), N), &ours_f32(&o.join(format!("{name}.f32")), N), |a, b| (a[0] - b[0]).abs() as f64 * 255.0);
        report(&format!("p7 {pass} (/255)"), &s);
        // JPEG texture: decoder differences (image crate against Blender) give 1-3 steps.
        assert!(s.mask_equal_share >= 0.999 && s.mean() <= 1.0 && s.share_le(3.0) >= 0.999);
    }
}

/// Pearson correlation and mean difference (ours - Blender) of channel 0 on the texels that both bake.
fn corr_mean(bl: &(Vec<[f32; 4]>, Vec<bool>), ou: &(Vec<[f32; 4]>, Vec<bool>)) -> (f64, f64) {
    let pairs: Vec<(f64, f64)> = (0..bl.0.len()).filter(|&i| bl.1[i] && ou.1[i]).map(|i| (bl.0[i][0] as f64, ou.0[i][0] as f64)).collect();
    let n = pairs.len() as f64;
    let (mb, mo) = (pairs.iter().map(|p| p.0).sum::<f64>() / n, pairs.iter().map(|p| p.1).sum::<f64>() / n);
    let (mut sbo, mut sbb, mut soo) = (0.0, 0.0, 0.0);
    for (b, o) in &pairs {
        sbo += (b - mb) * (o - mo);
        sbb += (b - mb) * (b - mb);
        soo += (o - mo) * (o - mo);
    }
    (sbo / (sbb * soo).sqrt(), mo - mb)
}

/// R2 item 6: short AO distance (0.02 / 0.05 m) with max ray = cage extrusion (the bench case) and
/// with max ray 0.04 m. Oracle: `bake/oracle/job_p7ao_short1024.json` (64 samples, seed 0).
/// The hit mask must be equal (f32 `cast_ray_highpoly` port), and AO must agree within the
/// sampling noise: Blender against Blender with another seed gives corr 0.9934-0.9957 (512 px).
#[test]
#[ignore]
fn p7_ao_short_distance() {
    let Some(d) = need(&["../bench/inputs/p7_low.glb", "oracle/out_p7ao_short/ao02_m02_1024.f32"]) else { return };
    let o = out_dir("p7_ao_short");
    for (name, dist, max) in [("ao02_m02_1024", 0.02, 0.02), ("ao02_m04_1024", 0.02, 0.04), ("ao05_m02_1024", 0.05, 0.02)] {
        let raw = format!("{name}.f32");
        run(ops(json!({"pass": "ao", "samples": 64, "ao_distance_m": dist, "max_ray_distance_m": max, "out_raw": raw})), &o);
        let bl = blender_f32(&d.join(format!("oracle/out_p7ao_short/{name}.f32")), N);
        let ou = ours_f32(&o.join(&raw), N);
        let s = compare(&bl, &ou, |a, b| (a[0] - b[0]).abs() as f64);
        report(&format!("p7 ao short {name}"), &s);
        let (c, dm) = corr_mean(&bl, &ou);
        println!("PARITY p7 ao short {name}: corr {c:.4}, mean ours - Blender {dm:+.4}");
        assert!(s.mask_equal_share >= 0.9999, "{name} mask {}", s.mask_equal_share);
        assert!(c >= 0.99 && dm.abs() <= 0.004 && s.mean() <= 0.025, "{name}: corr {c}, mean diff {dm}, MAE {}", s.mean());
    }
}
