//! BAKE.md phase B3: projection retexture on a real Tripo mesh copy (`bake/fixtures/b3_bear`: the
//! game-project `wildlife-thicket_bear` set; the production maps in `production/` came from
//! `build_mesh_projection.py` with the same views and registration). geometry = npz must be
//! byte-exact; geometry = scene uses the GLB with the ported Blender custom normal decode
//! (`custom_normals.rs`): albedo 99.9964 % byte-exact, ORM and normal 100 %.
//! Slow (a few seconds): `cargo test -p hcsmith-bake -- --ignored`.
mod common;
use common::*;
use serde_json::json;

const ROOT: &str = "fixtures/b3_bear/root";
const SET: &str = "fixtures/b3_bear/root/docs/art/mesh-projection/wildlife-thicket_bear";
const VIEWS: [&str; 6] = ["front", "back", "right", "top", "front-right", "back-left"];

fn png(path: &std::path::Path) -> (usize, Vec<u8>) {
    let d = image::open(path).unwrap();
    let c = d.color().channel_count() as usize;
    (c, d.into_bytes())
}

/// (texels, byte-exact texels, max difference) between two PNGs of the same size.
fn diff(a: &std::path::Path, b: &std::path::Path) -> (usize, usize, u8) {
    let (ca, pa) = png(a);
    let (cb, pb) = png(b);
    assert_eq!((ca, pa.len()), (cb, pb.len()), "{} / {}", a.display(), b.display());
    let n = pa.len() / ca;
    let mut exact = 0;
    let mut mx = 0u8;
    for i in 0..n {
        let d = (0..ca).map(|k| pa[i * ca + k].abs_diff(pb[i * ca + k])).max().unwrap();
        if d == 0 {
            exact += 1;
        }
        mx = mx.max(d);
    }
    (n, exact, mx)
}

fn bake(geometry: &str, name: &str) -> std::path::PathBuf {
    let d = need(&[SET]).unwrap();
    let o = out_dir(name);
    let set = d.join(SET);
    run(
        json!([
            {"op": "load", "path": d.join(ROOT).join(".batman/wildlife/thicket_bear-repacked.glb")},
            {"op": "projection_bake", "dir": set, "views": VIEWS, "registration": set.join("registration.json"),
             "size_px": 2048, "uv_overlap_tolerance_m": 0.01, "geometry": geometry, "out_dir": o, "apply": true},
            {"op": "save", "path": o.join("out.glb")}
        ]),
        &o,
    );
    o
}

#[test]
#[ignore]
fn b3_projection_bake_npz_geometry_is_byte_exact() {
    let Some(d) = need(&[SET, "fixtures/b3_bear/production/baked-00-albedo.png"]) else { return };
    let o = bake("npz", "b3_npz");
    for ch in ["albedo", "orm", "normal"] {
        let (n, exact, mx) = diff(&d.join(format!("fixtures/b3_bear/production/baked-00-{ch}.png")), &o.join(format!("baked-00-{ch}.png")));
        println!("PARITY b3 npz {ch}: {:.4} % byte-exact, max {mx}", 100.0 * exact as f64 / n as f64);
        assert_eq!(exact, n, "{ch}");
    }
}

#[test]
#[ignore]
fn b3_projection_bake_scene_geometry() {
    let Some(d) = need(&[SET, "fixtures/b3_bear/production/baked-00-albedo.png"]) else { return };
    let o = bake("scene", "b3_scene");
    for ch in ["albedo", "orm", "normal"] {
        let (n, exact, mx) = diff(&d.join(format!("fixtures/b3_bear/production/baked-00-{ch}.png")), &o.join(format!("baked-00-{ch}.png")));
        let share = exact as f64 / n as f64;
        println!("PARITY b3 scene {ch}: {:.4} % byte-exact, max {mx}", 100.0 * share);
        assert!(share >= 0.9999, "{ch}: {share}");
    }
    // The saved GLB has the new textures in the material.
    let s = hcsmith_core::Scene::load(&o.join("out.glb")).unwrap();
    let m = &s.materials()[0];
    assert!(m["pbrMetallicRoughness"]["baseColorTexture"]["index"].as_u64().unwrap() >= 6);
}

#[test]
#[ignore]
fn b3_projection_views_cover_and_match_cameras() {
    let Some(d) = need(&[SET]) else { return };
    let o = out_dir("b3_views");
    let set = d.join(SET);
    let lines = run(
        json!([
            {"op": "load", "path": d.join(ROOT).join(".batman/wildlife/thicket_bear-repacked.glb")},
            {"op": "projection_views", "out_dir": o, "cameras_from": set.join("source.json"), "views": ["front", "top"], "size_px": 512,
             "passes": ["albedo", "depth", "normal", "id"]}
        ]),
        &o,
    );
    let r = &lines[1]["result"];
    assert_eq!(r["self_check"]["views_cover_object"], json!(true));
    let ours: serde_json::Value = serde_json::from_slice(&std::fs::read(o.join("source.json")).unwrap()).unwrap();
    let theirs: serde_json::Value = serde_json::from_slice(&std::fs::read(set.join("source.json")).unwrap()).unwrap();
    for v in ["front", "top"] {
        assert_eq!(ours["views"][v]["basis"], theirs["views"][v]["basis"]);
        assert_eq!(ours["views"][v]["size"], theirs["views"][v]["size"]);
    }
    // Duplicate faces are removed as the Blender import does: same triangle count as Blender.
    assert_eq!(r["triangles"], theirs["surfaces"][0]["triangles"]);
    for f in ["albedo-front.png", "depth-top.png", "normal-front.png", "id-top.png", "surface-000.npz"] {
        assert!(o.join(f).exists(), "{f}");
    }
}
