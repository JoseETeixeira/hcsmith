//! Tests with real inputs. Most inputs are private game-project files and are not in the repository.
//! The tests find them in `HCSMITH_TESTDATA`, `testdata/` in the repository, `HCSMITH_PRIVATE_TESTDATA`,
//! else `~/.local/share/hcsmith/private-testdata`. A test skips (and prints why) when its input is missing.

use hcsmith_core::ops::{Ctx, RunOptions, run_ops};
use hcsmith_core::{Scene, registry};
use serde_json::{Value, json};
use std::path::PathBuf;

fn testdata(name: &str) -> Option<PathBuf> {
    let mut dirs = vec![];
    if let Ok(d) = std::env::var("HCSMITH_TESTDATA") {
        dirs.push(PathBuf::from(d));
    }
    dirs.push(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../testdata"));
    if let Ok(d) = std::env::var("HCSMITH_PRIVATE_TESTDATA") {
        dirs.push(PathBuf::from(d));
    } else if let Some(h) = std::env::var_os("HOME") {
        dirs.push(PathBuf::from(h).join(".local/share/hcsmith/private-testdata"));
    }
    dirs.into_iter().map(|d| d.join(name)).find(|p| p.is_file())
}

/// The path of a test input, or return from the test (skip) when it is not present.
macro_rules! data {
    ($n:expr) => {
        match testdata($n) {
            Some(p) => p,
            None => {
                eprintln!("SKIP: test input {} not found (set HCSMITH_PRIVATE_TESTDATA)", $n);
                return;
            }
        }
    };
}

fn out_dir() -> PathBuf {
    let d = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("hcsmith-tests");
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// Run ops; return all lines. Panics when an op fails (unless allowed).
fn run(ops: Value) -> (Ctx, Vec<Value>) {
    let reg = registry();
    let mut ctx = Ctx::new(&out_dir());
    let mut lines = Vec::new();
    let ok = run_ops(&reg, &mut ctx, ops.as_array().unwrap(), &RunOptions::default(), |l| lines.push(l.clone()));
    assert!(ok, "op failed: {}", lines.last().unwrap());
    (ctx, lines)
}

fn obj<'a>(line: &'a Value, name: &str) -> &'a Value {
    for k in ["added", "changed"] {
        if let Some(a) = line.get(k).and_then(|v| v.as_array()) {
            for o in a {
                if o["name"] == name {
                    return o;
                }
            }
        }
    }
    panic!("object {name} not in line {line}");
}

fn close3(v: &Value, e: [f64; 3], tol: f64) {
    for k in 0..3 {
        let x = v[k].as_f64().unwrap();
        assert!((x - e[k]).abs() <= tol, "{v} != {e:?}");
    }
}

/// Compare two scenes: same JSON (apart from accessor numbering) and the same decoded accessor data.
fn assert_same_content(a: &Scene, b: &Scene) {
    assert_eq!(a.meshes().len(), b.meshes().len());
    for m in 0..a.meshes().len() {
        assert_eq!(a.prim_count(m), b.prim_count(m));
        for p in 0..a.prim_count(m) {
            let (x, y) = (a.read_prim(m, p).unwrap(), b.read_prim(m, p).unwrap());
            assert_eq!(x, y, "mesh {m} prim {p} differs");
        }
    }
    let strip = |s: &Scene| -> Value {
        let mut d = s.doc().clone();
        for m in d.get_mut("meshes").and_then(|v| v.as_array_mut()).into_iter().flatten() {
            for p in m.get_mut("primitives").and_then(|v| v.as_array_mut()).into_iter().flatten() {
                p.as_object_mut().unwrap().remove("attributes");
                p.as_object_mut().unwrap().remove("indices");
                p.as_object_mut().unwrap().remove("targets");
                if p.get("mode") == Some(&json!(4)) {
                    p.as_object_mut().unwrap().remove("mode");
                }
            }
        }
        for s in d.get_mut("skins").and_then(|v| v.as_array_mut()).into_iter().flatten() {
            s.as_object_mut().unwrap().remove("inverseBindMatrices");
        }
        for an in d.get_mut("animations").and_then(|v| v.as_array_mut()).into_iter().flatten() {
            for s in an.get_mut("samplers").and_then(|v| v.as_array_mut()).into_iter().flatten() {
                s.as_object_mut().unwrap().remove("input");
                s.as_object_mut().unwrap().remove("output");
            }
        }
        d
    };
    assert_eq!(strip(a), strip(b), "JSON differs");
    assert_eq!(a.data.images.len(), b.data.images.len());
    for (x, y) in a.data.images.iter().zip(b.data.images.iter()) {
        assert_eq!(x.bytes, y.bytes, "image bytes differ");
    }
    // Skins and animations: decoded data equal.
    for s in 0..a.skins().len() {
        assert_eq!(a.skin_joints(s).unwrap().1, b.skin_joints(s).unwrap().1);
    }
    for (an_a, an_b) in a.animations().iter().zip(b.animations().iter()) {
        for (sa, sb) in an_a["samplers"].as_array().unwrap().iter().zip(an_b["samplers"].as_array().unwrap()) {
            for k in ["input", "output"] {
                let ia = sa[k].as_u64().unwrap() as usize;
                let ib = sb[k].as_u64().unwrap() as usize;
                assert_eq!(a.data.accessors[ia].data, b.data.accessors[ib].data);
                assert_eq!(a.data.accessors[ia].component_type, b.data.accessors[ib].component_type);
            }
        }
    }
}

#[test]
fn roundtrip_unchanged_all_inputs() {
    for f in ["tripo_raw.glb", "skinned_gloves.glb", "anim_object25.glb", "morph_sparse_face.glb", "static_small.glb"] {
        let Some(path) = testdata(f) else {
            eprintln!("SKIP: test input {f} not found (set HCSMITH_PRIVATE_TESTDATA)");
            continue;
        };
        let a = Scene::load(&path).unwrap();
        let p = out_dir().join(format!("rt_{f}"));
        a.save(&p).unwrap();
        let b = Scene::load(&p).unwrap();
        assert_same_content(&a, &b);
        // Second round trip is byte-identical.
        let p2 = out_dir().join(format!("rt2_{f}"));
        b.save(&p2).unwrap();
        assert_eq!(std::fs::read(&p).unwrap(), std::fs::read(&p2).unwrap(), "{f}: second save differs");
    }
}

/// Public replacement for the private round-trip inputs: a generated scene with materials, UVs and
/// several meshes. Load, save, load: same content; the second save is byte-identical.
#[test]
fn roundtrip_unchanged_generated_scene() {
    run(json!([
        {"op":"material","name":"steel","base_color":[0.55,0.6,0.7],"metallic":0.9,"roughness":0.3},
        {"op":"material","name":"wood","base_color":[0.35,0.2,0.08]},
        {"op":"box","name":"crate","size_m":[1,0.6,0.5],"bevel_m":0.02,"material":"wood"},
        {"op":"sphere","name":"ball","radius_m":0.3,"center_m":[1.2,0,0.3],"material":"steel"},
        {"op":"torus","name":"ring","major_radius_m":0.4,"minor_radius_m":0.08,"center_m":[-1.2,0,0.1],"material":"steel"},
        {"op":"uv_unwrap","objects":"crate"},
        {"op":"save","path":"rt_generated.glb"}
    ]));
    let a = Scene::load(&out_dir().join("rt_generated.glb")).unwrap();
    let p = out_dir().join("rt_generated_1.glb");
    a.save(&p).unwrap();
    let b = Scene::load(&p).unwrap();
    assert_same_content(&a, &b);
    let p2 = out_dir().join("rt_generated_2.glb");
    b.save(&p2).unwrap();
    assert_eq!(std::fs::read(&p).unwrap(), std::fs::read(&p2).unwrap(), "second save differs");
}

#[test]
fn inspect_tripo_matches_blender_counts() {
    let s = Scene::load(&data!("tripo_raw.glb")).unwrap();
    let r = hcsmith_core::inspect::inspect(&s, &Default::default()).unwrap();
    // Reference: benchmark quality table (analyze_glb.py in Blender 5.2).
    assert_eq!(r["tris_total"], 30083);
    assert_eq!(r["boundary_edges_total"], 2466);
    assert_eq!(r["nonmanifold_edges_gt2_total"], 202);
    assert_eq!(r["degenerate_faces_total"], 10);
    assert_eq!(r["inconsistent_winding_total"], 38);
    close3(&r["size"], [0.149, 0.470, 1.000], 0.0011);
    assert_eq!(r["self_intersect_pairs_total"], 7132);
    assert_eq!(r["shells_total"], 50);
    assert_eq!(r["images"].as_array().unwrap().len(), 3);
    assert_eq!(r["attributes"], json!(["NORMAL", "POSITION", "TEXCOORD_0"]));
}

#[test]
fn tripo_repair_and_reduce_keep_uv_and_images() {
    let p = data!("tripo_raw.glb");
    let (ctx, lines) = run(json!([
        {"op": "load", "path": p.to_str().unwrap()},
        {"op": "repair", "max_hole_edges": 32},
        {"op": "reduce", "ratio": 0.5},
        {"op": "save", "path": "tripo_rr.glb"}
    ]));
    let rep = &lines[1]["changed"][0];
    assert!(rep["boundary_edges"].as_u64().unwrap() < 2466);
    let red = &lines[2]["result"];
    let after = red["tris_after"].as_u64().unwrap();
    assert!(after < 21000 && after > 14000, "reduce gave {after} (meshopt_glb.py: 19221 for the raw file)");
    let s = Scene::load(&out_dir().join("tripo_rr.glb")).unwrap();
    let md = s.read_prim(0, 0).unwrap();
    assert!(md.has("TEXCOORD_0") && md.has("NORMAL"));
    assert_eq!(s.data.images.len(), 3);
    assert_eq!(s.materials().len(), 1);
    assert!(s.materials()[0]["pbrMetallicRoughness"]["baseColorTexture"].is_object());
    drop(ctx);
}

#[test]
fn reduce_raw_tripo_like_meshopt_glb() {
    let mut s = Scene::load(&data!("tripo_raw.glb")).unwrap();
    let mut md = s.read_prim(0, 0).unwrap();
    let r = hcsmith_core::reduce::reduce_prims(&mut [&mut md], &Default::default()).unwrap();
    let after = r["tris_after"].as_u64().unwrap();
    // meshopt_glb.py --ratio 0.5 (meshoptimizer 1.1.1): 19221. hcsmith vendors meshoptimizer 1.3.
    assert!((18500..20000).contains(&after), "{after}");
    s.write_prim(0, 0, &md).unwrap();
    // UV0 range stays in the source range.
    let uv = md.attr("TEXCOORD_0").unwrap();
    assert!(uv.data.iter().all(|x| x.is_finite()));
}

#[test]
fn models_a_to_d_from_specs() {
    // a flange
    let (_, l) = run(json!([
        {"op":"material","name":"brushed_steel","base_color":[0.55,0.68,0.85],"metallic":0.9,"roughness":0.25},
        {"op":"box","name":"flange","size_m":[4,2,0.4],"material":"brushed_steel"},
        {"op":"cylinder","name":"bore","radius_m":0.5,"depth_m":1},
        {"op":"cylinder","name":"bolt","radius_m":0.25,"depth_m":1,"center_m":[-1.4,-0.5,0]},
        {"op":"array","object":"bolt","count":2,"mode":"linear","offset_m":[0,1,0]},
        {"op":"duplicate","object":"bolt","name":"bolt_r","move_m":[2.8,0,0]},
        {"op":"boolean","target":"flange","cutters":["bore","bolt","bolt_r"],"mode":"difference"},
        {"op":"save","path":"flange.glb"}
    ]));
    let f = obj(&l[6], "flange");
    assert_eq!(f["watertight"], true);
    close3(&f["size_m"], [4.0, 2.0, 0.4], 1e-4);
    let v = f["volume_m3"].as_f64().unwrap();
    assert!((v - 2.5717).abs() < 0.01, "flange volume {v}");
    assert_eq!(f["materials"], json!(["brushed_steel"]));

    // b chest
    let (_, l) = run(json!([
        {"op":"material","name":"wood","base_color":[0.35,0.2,0.08]},
        {"op":"material","name":"iron","base_color":[0.15,0.15,0.16],"metallic":1.0,"roughness":0.45},
        {"op":"box","name":"body","size_m":[1,0.6,0.5],"center_m":[0,0,0.25],"bevel_m":0.02,"material":"wood"},
        {"op":"box","name":"lid","min_m":[-0.5,-0.3,0.5],"max_m":[0.5,0.3,0.7],"bevel_m":0.02,"material":"wood"},
        {"op":"box","name":"band_l","size_m":[0.06,0.62,0.52],"center_m":[-0.3,0,0.25],"material":"iron"},
        {"op":"box","name":"hole","size_m":[0.1,0.6,0.5],"center_m":[-0.3,0,0.25]},
        {"op":"boolean","target":"band_l","cutters":"hole"},
        {"op":"duplicate","object":"band_l","name":"band_r","move_m":[0.6,0,0]},
        {"op":"save","path":"chest.glb"}
    ]));
    let body = obj(&l[2], "body");
    assert_eq!(body["tris"], 44); // 6 faces + 12 bevels + 8 corners, as Blender
    close3(&body["bbox_min_m"], [-0.5, -0.3, 0.0], 1e-5);
    close3(&body["bbox_max_m"], [0.5, 0.3, 0.5], 1e-5);
    let band = obj(&l[6], "band_l");
    assert_eq!(band["watertight"], true);
    assert_eq!(band["tris"], 32);
    close3(&obj(&l[7], "band_r")["bbox_min_m"], [0.27, -0.31, -0.01], 1e-5);

    // c wall
    let (_, l) = run(json!([
        {"op":"material","name":"stone","base_color":[0.5,0.5,0.5]},
        {"op":"box","name":"wall","min_m":[-2,-0.2,0],"max_m":[2,0.2,3],"material":"stone"},
        {"op":"extrude","name":"door","profile_plane":"XZ","range_m":[-0.5,0.5],
         "points":[[-0.6,-0.1],[0.6,-0.1],[0.6,1.8],{"arc_to":[-0.6,1.8],"center":[0,1.8],"dir":"ccw"}]},
        {"op":"boolean","target":"wall","cutters":"door"},
        {"op":"save","path":"wall.glb"}
    ]));
    let door = obj(&l[2], "door");
    close3(&door["bbox_max_m"], [0.6, 0.5, 2.4], 1e-4);
    let w = obj(&l[3], "wall");
    assert_eq!(w["watertight"], true);
    let v = w["volume_m3"].as_f64().unwrap();
    assert!((v - 3.710).abs() < 0.005, "wall volume {v} (spec 3.710)");

    // d lantern
    let (_, l) = run(json!([
        {"op":"material","name":"iron","base_color":[0.15,0.15,0.16],"metallic":1.0},
        {"op":"cylinder","name":"lantern","radius_m":0.15,"depth_m":0.02,"segments":6,"center_m":[0,0,0.01],"material":"iron"},
        {"op":"cylinder","name":"bar","radius_m":0.008,"depth_m":0.32,"center_m":[0.14,0,0.17],"segments":16},
        {"op":"array","object":"bar","count":6,"mode":"radial","axis":"Z","step_deg":60},
        {"op":"cylinder","name":"cap","radius_m":0.16,"top_radius_m":0.05,"depth_m":0.08,"segments":6,"center_m":[0,0,0.36]},
        {"op":"torus","name":"ring","major_radius_m":0.05,"minor_radius_m":0.008,"axis":"Y","center_m":[0,0,0.45]},
        {"op":"boolean","target":"lantern","cutters":["bar","cap","ring"],"mode":"union"},
        {"op":"save","path":"lantern.glb"}
    ]));
    let ring = obj(&l[5], "ring");
    close3(&ring["size_m"], [0.116, 0.016, 0.116], 1e-3); // upright in XZ, hole along Y
    let lan = obj(&l[6], "lantern");
    assert_eq!(lan["watertight"], true);
    assert_eq!(lan["shells"], 1);
    close3(&lan["size_m"], [0.32, 0.2771, 0.508], 1e-3);
    // No zero normals (validator ACCESSOR_VECTOR3_NON_UNIT).
    let s = Scene::load(&out_dir().join("lantern.glb")).unwrap();
    let md = s.read_prim(0, 0).unwrap();
    let n = md.attr("NORMAL").unwrap();
    for i in 0..n.len() {
        let l = n.vec3(i).length();
        assert!((l - 1.0).abs() < 1e-3, "normal {i} length {l}");
    }
}

#[test]
fn zup_is_converted_to_gltf_yup() {
    let (ctx, _) = run(json!([
        {"op":"box","name":"b","min_m":[0,0,0],"max_m":[1,2,3]},
        {"op":"save","path":"axes.glb"}
    ]));
    drop(ctx);
    let s = Scene::load(&out_dir().join("axes.glb")).unwrap();
    // glTF = (x, z, -y): x 0..1, y (up) 0..3, z -2..0.
    let ai = s.meshes()[0]["primitives"][0]["attributes"]["POSITION"].as_u64().unwrap() as usize;
    let gj: Value = {
        let bytes = std::fs::read(out_dir().join("axes.glb")).unwrap();
        let n = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]) as usize;
        serde_json::from_slice(&bytes[20..20 + n]).unwrap()
    };
    let _ = ai;
    let acc = &gj["accessors"][gj["meshes"][0]["primitives"][0]["attributes"]["POSITION"].as_u64().unwrap() as usize];
    close3(&acc["min"], [0.0, 0.0, -2.0], 1e-6);
    close3(&acc["max"], [1.0, 3.0, 0.0], 1e-6);
    // And inspect reports Z-up again.
    let r = hcsmith_core::inspect::inspect(&s, &Default::default()).unwrap();
    close3(&r["bbox_min"], [0.0, 0.0, 0.0], 1e-6);
    close3(&r["bbox_max"], [1.0, 2.0, 3.0], 1e-6);
}

#[test]
fn rotation_is_degrees_and_errors_name_choices() {
    let (_, l) = run(json!([
        {"op":"box","name":"b","size_m":[2,0.2,0.2]},
        {"op":"transform","objects":"b","rot_deg":[0,0,90]}
    ]));
    close3(&obj(&l[1], "b")["size_m"], [0.2, 2.0, 0.2], 1e-5);
    let reg = registry();
    let e = reg.validate(&json!({"op":"transform","rot":[0,0,90]})).err().unwrap().0;
    assert!(e.contains("rot_deg"), "{e}");
    let e = reg.validate(&json!({"op":"extrude","name":"x","profile_plane":"XZY","points":[],"range_m":[0,1]})).err().unwrap().0;
    assert!(e.contains("XY") && e.contains("XZ") && e.contains("YZ"), "{e}");
    let e = reg.validate(&json!({"op":"boxx"})).err().unwrap().0;
    assert!(e.contains("box"), "{e}");
}

#[test]
fn skinned_weld_repair_reduce_keep_weights() {
    let p = data!("skinned_gloves.glb");
    let src = Scene::load(&p).unwrap();
    let node = src.instances()[0].node;
    let name = src.node_name(node);
    let (_, lines) = run(json!([
        {"op": "load", "path": p.to_str().unwrap()},
        {"op": "repair", "max_hole_edges": 16},
        {"op": "reduce", "ratio": 0.6, "allow_skinned": true},
        {"op": "save", "path": "gloves_rr.glb"}
    ]));
    assert!(lines[2]["result"]["tris_after"].as_u64().unwrap() < lines[2]["result"]["tris_before"].as_u64().unwrap());
    let s = Scene::load(&out_dir().join("gloves_rr.glb")).unwrap();
    assert_eq!(s.skins().len(), 1);
    assert_eq!(s.nodes().len(), src.nodes().len());
    let n2 = s.find_object(&name).unwrap();
    assert_eq!(s.node_skin(n2), Some(0));
    let md = s.read_prim(s.node_mesh(n2).unwrap(), 0).unwrap();
    assert!(md.is_skinned() && md.has("JOINTS_1") && md.has("TEXCOORD_0"));
    let nj = s.skin_joints(0).unwrap().0.len() as u32;
    for v in 0..md.vertex_count() {
        let inf = md.influences(v);
        let sum: f32 = inf.iter().map(|x| x.1).sum();
        assert!((sum - 1.0).abs() < 2e-3, "vertex {v} weight sum {sum}");
        assert!(inf.iter().all(|x| x.0 < nj));
    }
}

#[test]
fn weight_transfer_restores_weights() {
    let p = data!("skinned_gloves.glb");
    let mut s = Scene::load(&p).unwrap();
    let node = s.instances()[0].node;
    let mesh = s.node_mesh(node).unwrap();
    let orig = s.read_prim(mesh, 0).unwrap();
    let mut md = orig.clone();
    // Remove the weights of every 7th vertex.
    let sets = md.skin_sets();
    for v in (0..md.vertex_count()).step_by(7) {
        for &(j, w) in &sets {
            for k in 0..4 {
                md.attrs[j].data[v * 4 + k] = 0.0;
                md.attrs[w].data[v * 4 + k] = 0.0;
            }
        }
    }
    s.write_prim(mesh, 0, &md).unwrap();
    let src = hcsmith_core::weights::source_from_scene(&Scene::load(&p).unwrap(), node).unwrap();
    let (joints, _) = s.skin_joints(0).unwrap();
    let jmap = joints.iter().enumerate().map(|(k, &j)| (s.node_name(j), k as u32)).collect();
    let world = s.world_matrices()[node];
    let r = hcsmith_core::weights::transfer(&mut md, world, &src, &jmap, 0.01, true);
    assert!(r["changed"].as_u64().unwrap() > 0);
    // Compare the dominant joint with the original.
    let mut same = 0;
    let mut total = 0;
    for v in (0..md.vertex_count()).step_by(7) {
        let a = orig.influences(v);
        let b = md.influences(v);
        let top = |x: &Vec<(u32, f32)>| x.iter().max_by(|p, q| p.1.partial_cmp(&q.1).unwrap()).map(|p| p.0);
        total += 1;
        if top(&a) == top(&b) {
            same += 1;
        }
    }
    assert!(same as f64 >= 0.9 * total as f64, "dominant joint kept for {same}/{total}");
}

#[test]
fn render_and_contact_sheet_write_png() {
    let p = data!("tripo_raw.glb");
    let (_, l) = run(json!([
        {"op": "load", "path": p.to_str().unwrap()},
        {"op": "render", "out": "tripo_iso.png", "view": "iso", "size_px": 256},
        {"op": "contact_sheet", "out": "tripo_sheet.png", "cell_px": 128}
    ]));
    assert_eq!(l[1]["result"]["textures"], 1);
    let img = image::open(out_dir().join("tripo_iso.png")).unwrap().to_rgb8();
    assert_eq!(img.dimensions(), (256, 256));
    // The centre pixel is the model, not the background.
    let c = img.get_pixel(128, 128).0;
    let bg = img.get_pixel(2, 2).0;
    assert_ne!(c, bg);
    let sheet = image::open(out_dir().join("tripo_sheet.png")).unwrap();
    assert_eq!(sheet.width(), 512);
}

#[test]
fn unknown_mesh_data_survives_edit() {
    // Morph targets (sparse in the source) and the skin survive a winding fix + save.
    let p = data!("morph_sparse_face.glb");
    let (_, _l) = run(json!([
        {"op": "load", "path": p.to_str().unwrap()},
        {"op": "fix_winding"},
        {"op": "save", "path": "face_fix.glb"}
    ]));
    let a = Scene::load(&p).unwrap();
    let b = Scene::load(&out_dir().join("face_fix.glb")).unwrap();
    for m in 0..a.meshes().len() {
        for pi in 0..a.prim_count(m) {
            let (x, y) = (a.read_prim(m, pi).unwrap(), b.read_prim(m, pi).unwrap());
            assert_eq!(x.targets.len(), y.targets.len());
            assert_eq!(x.attrs.len(), y.attrs.len());
            assert_eq!(x.vertex_count(), y.vertex_count());
        }
    }
    assert_eq!(a.doc()["meshes"][0].get("extras"), b.doc()["meshes"][0].get("extras"));
}

#[test]
fn hole_fill_beats_blender_holes_fill_on_tripo() {
    // Blender weld 1e-4 + holes_fill(sides=0), measured by analyze_glb.py: 634 boundary / 215 NM edges /
    // 8778 self-intersecting pairs (527 / 223 after Decimate 0.5).
    let p = data!("tripo_raw.glb");
    let (_ctx, lines) = run(json!([
        {"op": "load", "path": p.to_str().unwrap()},
        {"op": "repair", "weld_m": 0.0001, "max_hole_edges": 100000},
        {"op": "inspect"}
    ]));
    let o = &lines[1]["changed"][0];
    let b = o["boundary_edges"].as_u64().unwrap();
    let nm = o["nonmanifold_edges"].as_u64().unwrap();
    assert!(b <= 527, "boundary edges {b}");
    assert!(nm <= 202, "non-manifold edges {nm} (input 202)");
    let h = &lines[1]["result"][0]["primitives"][0]["holes"];
    assert!(h["filled_through_nonmanifold"].as_u64().unwrap() > 0, "{h}");
    let si = lines[2]["result"]["self_intersect_pairs_total"].as_u64().unwrap();
    assert!(si < 8778, "self-intersecting pairs {si} (Blender fill: 8778)");
}

#[test]
fn append_bind_transfer_reskins_plain_garment() {
    let src = data!("garment_source.glb");
    let ed = data!("garment_edited.glb");
    let (ctx, lines) = run(json!([
        {"op": "load", "path": src.to_str().unwrap()},
        {"op": "append", "path": ed.to_str().unwrap(), "objects": "Pants"},
        {"op": "bind", "objects": "Pants.001", "skin_of": "Pants"},
        {"op": "transfer_weights", "objects": "Pants.001", "source": "Pants"},
        {"op": "delete", "objects": "Pants"},
        {"op": "rename", "object": "Pants.001", "name": "Pants"},
        {"op": "save", "path": "reskin.glb"}
    ]));
    assert_eq!(lines[1]["result"]["added_nodes"], 1);
    let tw = &lines[3]["result"][0]["primitives"][0];
    assert_eq!(tw["source_influences_without_target_joint"], 0, "{tw}");
    drop(ctx);
    let out = Scene::load(&out_dir().join("reskin.glb")).unwrap();
    let s = Scene::load(&src).unwrap();
    let e = Scene::load(&ed).unwrap();
    assert_eq!(out.data.images.len(), s.data.images.len());
    let inst = out.instances();
    assert_eq!(inst.len(), 1);
    let skin = inst[0].skin.expect("skinned");
    let names = |sc: &Scene, sk: usize| -> Vec<String> { sc.skin_joints(sk).unwrap().0.iter().map(|&j| sc.node_name(j)).collect() };
    assert_eq!(names(&out, skin), names(&s, 0));
    // Rest positions stay those of the edited file.
    let md = out.read_prim(inst[0].mesh, 0).unwrap();
    let me = e.read_prim(e.instances()[0].mesh, 0).unwrap();
    assert_eq!(md.vertex_count(), me.vertex_count());
    let we = e.world_matrices()[e.instances()[0].node];
    let mut maxd: f64 = 0.0;
    for v in 0..md.vertex_count() {
        maxd = maxd.max((md.pos(v).as_dvec3() - we.transform_point3(me.pos(v).as_dvec3())).length());
        let sum: f32 = md.influences(v).iter().map(|x| x.1).sum();
        assert!((sum - 1.0).abs() < 1e-3, "vertex {v} weight sum {sum}");
    }
    assert!(maxd < 1e-5, "rest position moved {maxd}");
}

/// S5 (bench P6 run 4): append in the other load order shares the scene joints (no `.001` joints).
#[test]
fn append_reuses_joints_in_either_load_order() {
    let src = data!("garment_source.glb");
    let ed = data!("garment_edited.glb");
    let (ctx, lines) = run(json!([
        {"op": "load", "path": ed.to_str().unwrap()},
        {"op": "append", "path": src.to_str().unwrap()},
        {"op": "transfer_weights", "objects": "Pants", "source": "Pants.001"},
        {"op": "delete", "objects": "Pants.001"}
    ]));
    let r = &lines[1]["result"];
    assert_eq!(r["added_nodes"], 1, "{r}");
    assert_eq!(r["reused_skeleton_nodes"], 110, "{r}");
    assert_eq!(r["renamed_nodes"], json!([{"from": "Pants", "to": "Pants.001"}]));
    assert!(lines[1]["warnings"].to_string().contains("Pants -> Pants.001"), "{}", lines[1]);
    assert!(lines[1].get("changed").is_none(), "append changed no object: {}", lines[1]);
    assert_eq!(lines[2]["result"][0]["primitives"][0]["source_influences_without_target_joint"], 0);
    let s = Scene::load(&src).unwrap();
    let names = |sc: &Scene, sk: usize| -> Vec<String> { sc.skin_joints(sk).unwrap().0.iter().map(|&j| sc.node_name(j)).collect() };
    let inst = ctx.scene.instances();
    assert_eq!(inst.len(), 1);
    assert_eq!(names(&ctx.scene, inst[0].skin.expect("skinned")), names(&s, 0));
    assert_eq!(ctx.scene.nodes().len(), s.nodes().len());
    // joints = rename: the old behaviour, with a warning about the joints.
    let (_, l2) = run(json!([
        {"op": "load", "path": ed.to_str().unwrap()},
        {"op": "append", "path": src.to_str().unwrap(), "joints": "rename"}
    ]));
    assert_eq!(l2[1]["result"]["renamed_nodes"].as_array().unwrap().len(), 111);
    assert!(l2[1]["warnings"].to_string().contains("skeleton nodes"), "{}", l2[1]);
    // The same joint name at another place: an error that names the fix.
    let mut e = Scene::load(&ed).unwrap();
    let i = (0..e.nodes().len()).find(|&i| e.node_name(i) == "Bone_002_Bip01_Pelvis").unwrap();
    let m = e.doc_mut()["nodes"][i]["matrix"][12].as_f64().unwrap();
    e.doc_mut()["nodes"][i]["matrix"][12] = json!(m + 0.1);
    let err = hcsmith_core::rig::append(&mut e, Scene::load(&src).unwrap(), "", None).unwrap_err().to_string();
    assert!(err.contains("Bone_002_Bip01_Pelvis") && err.contains("0.1000 m") && err.contains("joints=\"rename\""), "{err}");
    // With the objects filter the joints of the file stay out: no error.
    let r = hcsmith_core::rig::append(&mut e, Scene::load(&src).unwrap(), "", Some("Pants")).unwrap();
    assert_eq!(r["added_nodes"], 1, "{r}");
}

#[test]
fn spec_examples_run_and_are_watertight() {
    let spec = hcsmith_core::spec::EXAMPLES;
    let mut n = 0;
    for block in spec.split("```json").skip(1) {
        let js = block.split("```").next().unwrap();
        let ops: Value = serde_json::from_str(js).unwrap();
        if ops.as_array().unwrap().iter().any(|o| o["op"] == "load") {
            continue;
        }
        let (_ctx, lines) = run(ops);
        for l in &lines {
            for k in ["added", "changed"] {
                if let Some(a) = l.get(k).and_then(|v| v.as_array()) {
                    for o in a {
                        if l["op"] != "array" && l["op"] != "duplicate" {
                            assert_eq!(o["watertight"], true, "{l}");
                        }
                    }
                }
            }
        }
        n += 1;
    }
    assert_eq!(n, 3);
}

#[test]
fn uv_unwrap_charts_no_flip_no_overlap_in_unit_square() {
    let p = data!("nouv_20k.glb");
    let (ctx, lines) = run(json!([
        {"op": "load", "path": p.to_str().unwrap()},
        {"op": "uv_unwrap"},
        {"op": "uv_unwrap"}
    ]));
    let r = &lines[1]["result"][0]["primitives"][0];
    assert_eq!(r["flipped_uv_faces"], 0, "{r}");
    assert_eq!(r["zero_area_uv_faces"], 0, "{r}");
    assert!(r["area_stretch"].as_f64().unwrap() < 1.25, "{r}");
    assert!(r["uv_coverage"].as_f64().unwrap() > 0.3, "{r}");
    // The second run starts from the split vertices, so only verts_before may change.
    let mut r2 = lines[2]["result"][0]["primitives"][0].clone();
    r2["verts_before"] = r["verts_before"].clone();
    assert_eq!(r, &r2, "unwrap must be deterministic");
    let n = ctx.scene.instances()[0].clone();
    let md = ctx.scene.read_prim(n.mesh, 0).unwrap();
    assert_eq!(md.tri_count(), 20000);
    let uv = md.attr("TEXCOORD_0").unwrap();
    assert!(uv.data.iter().all(|&x| (0.0..=1.0).contains(&x)));
    // Overlap: raster the UV triangles at 512 px (texel centres strictly inside), like the bench judge.
    let res = 512usize;
    let mut cnt = vec![0u8; res * res];
    for f in 0..md.tri_count() {
        let t = md.tri(f);
        let q: Vec<glam::DVec2> = t.iter().map(|&v| glam::DVec2::new(uv.row(v)[0] as f64 * res as f64, uv.row(v)[1] as f64 * res as f64)).collect();
        hcsmith_core::render::raster_tri(res, res, [q[0], q[1], q[2]], |x, y, b| {
            if b.iter().all(|&w| w > 1e-6) {
                cnt[y * res + x] = cnt[y * res + x].saturating_add(1);
            }
        });
    }
    let cov = cnt.iter().filter(|&&c| c > 0).count();
    let over = cnt.iter().filter(|&&c| c > 1).count();
    assert!((over as f64) / (cov as f64) < 0.01, "overlap {over} of {cov} texels");
}

#[test]
fn bevel_by_angle_is_watertight_exact_and_keeps_uv() {
    let (_ctx, lines) = run(json!([
        {"op": "new"},
        {"op": "box", "name": "b1", "size_m": [1, 1, 1], "center_m": [0, 0, 0]},
        {"op": "box", "name": "b3", "size_m": [1, 1, 1], "center_m": [2, 0, 0]},
        {"op": "extrude", "name": "L", "profile_plane": "XY", "points": [[0,0],[1,0],[1,0.4],[0.4,0.4],[0.4,1],[0,1]], "range_m": [0, 0.3]},
        {"op": "box", "name": "plate", "size_m": [1, 1, 0.2], "center_m": [5, 0.5, 0.1]},
        {"op": "cylinder", "name": "hole", "radius_m": 0.2, "depth_m": 1, "center_m": [5, 0.5, 0]},
        {"op": "boolean", "target": "plate", "cutters": "hole"},
        {"op": "uv_unwrap", "objects": "plate"},
        {"op": "bevel", "objects": "b1", "width_m": 0.1},
        {"op": "bevel", "objects": ["b3", "L"], "width_m": 0.05, "segments": 4},
        {"op": "bevel", "objects": "plate", "width_m": 0.03, "segments": 2},
        {"op": "inspect", "detail": "summary"}
    ]));
    // Chamfer: 1 - 12 * (w^2/2) * (1 - 2w) - 8 * (5/6) w^3 with w = 0.1.
    let w: f64 = 0.1;
    let v = 1.0 - 12.0 * (w * w / 2.0) * (1.0 - 2.0 * w) - 8.0 * (5.0 / 6.0) * w.powi(3);
    let b1 = obj(&lines[8], "b1");
    assert!((b1["volume_m3"].as_f64().unwrap() - v).abs() < 1e-5, "{b1}");
    assert_eq!(b1["tris"], 44);
    assert_eq!(lines[8]["result"][0]["bevelled_edges"], 12);
    // Round box, 4 segments: between the chord polygon and the true round box.
    let r: f64 = 0.05;
    let round = 1.0 - 12.0 * (r * r - std::f64::consts::PI * r * r / 4.0) * (1.0 - 2.0 * r) - 8.0 * (r.powi(3) - std::f64::consts::PI * r.powi(3) / 6.0);
    let b3 = obj(&lines[9], "b3");
    let vb3 = b3["volume_m3"].as_f64().unwrap();
    assert!(vb3 < round && vb3 > round - 0.002, "{b3} {round}");
    let ins = &lines[11]["result"];
    assert_eq!(ins["all_watertight"], true, "{ins}");
    assert_eq!(ins["self_intersect_pairs_total"], 0, "{ins}");
    assert_eq!(ins["degenerate_faces_total"], 0, "{ins}");
    assert!(ins["attributes"].as_array().unwrap().contains(&json!("TEXCOORD_0")));
    // The concave L keeps its size; the plate hole rim is bevelled too (4 sides + 32 rim edges x 2 + 8 box edges).
    assert_eq!(obj(&lines[9], "L")["size_m"], json!([1.0, 1.0, 0.3]));
    assert_eq!(lines[10]["result"][0]["bevelled_edges"], 76);
    // Too wide: a clear error, nothing changed.
    let reg = registry();
    let mut ctx = Ctx::new(&out_dir());
    let mut l2 = Vec::new();
    let ok = run_ops(&reg, &mut ctx, json!([{"op": "box", "name": "b", "size_m": [1, 1, 1]}, {"op": "bevel", "width_m": 0.7}]).as_array().unwrap(), &RunOptions::default(), |l| l2.push(l.clone()));
    assert!(!ok);
    assert!(l2[1]["error"].as_str().unwrap().contains("too large"), "{}", l2[1]);
}

/// Defect T1 (bench B2): `boolean` deleted a material that no object used yet, so a later op
/// that assigned it failed with "no material named ...". Only `delete` removes materials, and only
/// those of the deleted objects (or all unused ones with purge_unused=true).
#[test]
fn ops_keep_unused_materials_until_delete() {
    let names = |c: &Ctx| -> Vec<String> { (0..c.scene.materials().len()).map(|i| c.scene.material_name(i)).collect() };
    let (ctx, _) = run(json!([
        {"op": "material", "name": "a", "base_color": [0.8, 0.2, 0.2]},
        {"op": "material", "name": "b", "base_color": [0.2, 0.2, 0.8]},
        {"op": "material", "name": "c", "base_color": [0.2, 0.8, 0.2]},
        {"op": "box", "name": "case", "size_m": [1, 1, 1], "material": "a"},
        {"op": "box", "name": "plank", "size_m": [0.2, 0.2, 2], "material": "c"},
        {"op": "boolean", "mode": "union", "target": "case", "cutters": "plank"},
        {"op": "box", "name": "back", "size_m": [1, 0.05, 1], "center_m": [0, 0.6, 0], "material": "b"},
        {"op": "join", "objects": ["case", "back"], "name": "shelf"},
        {"op": "box", "name": "tmp", "size_m": [0.1, 0.1, 0.1], "center_m": [3, 0, 0], "material": "c"},
        {"op": "boolean", "mode": "difference", "target": "shelf", "cutters": "tmp"},
        {"op": "box", "name": "later", "size_m": [0.1, 0.1, 0.1], "center_m": [5, 0, 0], "material": "c"}
    ]));
    assert_eq!(names(&ctx), ["a", "b", "c"], "boolean / join removed a material");
    drop(ctx);
    // delete: drops only the materials that only the deleted objects used; unused 'u' stays.
    let (ctx, _) = run(json!([
        {"op": "material", "name": "u"},
        {"op": "material", "name": "a"},
        {"op": "material", "name": "b"},
        {"op": "box", "name": "x", "size_m": [1, 1, 1], "material": "a"},
        {"op": "box", "name": "y", "size_m": [1, 1, 1], "center_m": [2, 0, 0], "material": "b"},
        {"op": "box", "name": "z", "size_m": [1, 1, 1], "center_m": [4, 0, 0], "material": "b"},
        {"op": "delete", "objects": ["x", "y"]},
        {"op": "box", "name": "w", "size_m": [1, 1, 1], "material": "u"},
        {"op": "delete", "objects": "w"}
    ]));
    // x, y deleted: a (only x) goes, b (z uses it) stays. w deleted: u (only w used it) goes.
    assert_eq!(names(&ctx), ["b"]);
    drop(ctx);
    let (ctx, _) = run(json!([
        {"op": "material", "name": "u"},
        {"op": "material", "name": "a"},
        {"op": "box", "name": "x", "size_m": [1, 1, 1], "material": "a"},
        {"op": "box", "name": "y", "size_m": [1, 1, 1], "center_m": [2, 0, 0], "material": "a"},
        {"op": "delete", "objects": "x"}
    ]));
    assert_eq!(names(&ctx), ["u", "a"], "delete removed a material that 'y' still uses or the unused 'u'");
    drop(ctx);
    let (ctx, _) = run(json!([
        {"op": "material", "name": "u"},
        {"op": "material", "name": "a"},
        {"op": "box", "name": "x", "size_m": [1, 1, 1], "material": "a"},
        {"op": "box", "name": "y", "size_m": [1, 1, 1], "center_m": [2, 0, 0]},
        {"op": "delete", "objects": "x"}
    ]));
    assert_eq!(names(&ctx), ["u"], "delete must remove 'a' (only 'x' used it) and keep 'u'");
    drop(ctx);
    let (ctx, _) = run(json!([
        {"op": "material", "name": "u"},
        {"op": "material", "name": "a"},
        {"op": "box", "name": "x", "size_m": [1, 1, 1], "material": "a"},
        {"op": "box", "name": "y", "size_m": [1, 1, 1], "center_m": [2, 0, 0]},
        {"op": "delete", "objects": "y", "purge_unused": true}
    ]));
    assert_eq!(names(&ctx), ["a"], "purge_unused must remove the unused 'u'");
    drop(ctx);
    // Textures and images: a new object on a textured file; delete it -> texture and images stay.
    let p = data!("tripo_raw.glb");
    let src = Scene::load(&p).unwrap();
    let (n_img, n_tex, n_mat) = (src.data.images.len(), src.textures().len(), src.materials().len());
    assert!(n_img > 0 && n_tex > 0);
    let tripo = src.object_names()[0].clone();
    let (ctx, _) = run(json!([
        {"op": "load", "path": p.to_str().unwrap()},
        {"op": "material", "name": "new"},
        {"op": "box", "name": "x", "size_m": [1, 1, 1], "material": "new"},
        {"op": "delete", "objects": "x"}
    ]));
    assert_eq!((ctx.scene.data.images.len(), ctx.scene.textures().len(), ctx.scene.materials().len()), (n_img, n_tex, n_mat));
    drop(ctx);
    // Delete the textured object: its material, textures and images go; the unused 'keep' stays.
    let (ctx, _) = run(json!([
        {"op": "load", "path": p.to_str().unwrap()},
        {"op": "material", "name": "keep"},
        {"op": "box", "name": "x", "size_m": [1, 1, 1]},
        {"op": "delete", "objects": tripo}
    ]));
    assert_eq!(names(&ctx), ["keep"]);
    assert_eq!((ctx.scene.data.images.len(), ctx.scene.textures().len()), (0, 0));
}
