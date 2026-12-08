//! CLI tests: spec text, run exit codes, MCP protocol.

use std::io::{BufRead, BufReader, Write};
use std::process::{Command, Stdio};

fn bin() -> Command {
    Command::new(env!("CARGO_BIN_EXE_hcsmith"))
}

#[test]
fn spec_states_units_axes_and_all_ops() {
    let out = bin().arg("spec").output().unwrap();
    assert!(out.status.success());
    let s = String::from_utf8(out.stdout).unwrap();
    for must in ["DEGREES", "Z-up", "profile_plane", "LINEAR", "rot_deg", "**box**", "**boolean**", "**reduce**", "**render**", "**transfer_weights**", "**blender**"] {
        assert!(s.contains(must), "spec lacks {must}");
    }
    // Plugin groups (default features) with their notes blocks (crates/hcsmith-cli/guides/*.md).
    for must in ["**cloth_sim**", "Notes (cloth)", "**bake**", "Notes (bake)", "**sculpt_stroke**", "**sculpt_mask**", "**voxel_remesh**", "**subdivide**", "Notes (sculpt)"] {
        assert!(s.contains(must), "spec lacks {must}");
    }
    // Core ops: < 30k chars. Plugin sections (### cloth, ...) come after the core groups.
    let core = ["\n### bake", "\n### cloth", "\n### sculpt", "\n## Examples"].iter().fold(s.as_str(), |c, k| c.split(k).next().unwrap());
    assert!(core.len() < 30_000, "core spec is {} chars", core.len());
    // 2026-12-08 R4: core 24.7k + cloth 10.6k + bake 10.1k + sculpt 6.5k + examples 2.3k = 54.2k.
    // R5: 61.3k (sculpt and bake notes with worked numbers, size line); `hcsmith spec <group>` reads less.
    // R9: tube, extend, check, boolean contact/cut history, array plane: 65.8k.
    // R9 + sculpt R2 merge: manager limit total <= 72,000, core <= 30,000.
    assert!(s.len() <= 72_000, "spec is {} chars", s.len());
    // The top of the full doc tells how to read one group.
    let top: String = s.lines().take(4).collect::<Vec<_>>().join("\n");
    assert!(top.contains("hcsmith spec core") && top.contains("hcsmith spec <group>"), "{top}");
}

fn spec_of(args: &[&str]) -> (Option<i32>, String, String) {
    let out = bin().arg("spec").args(args).output().unwrap();
    (out.status.code(), String::from_utf8(out.stdout).unwrap(), String::from_utf8(out.stderr).unwrap())
}

#[test]
fn spec_groups_select_core_plus_named_groups() {
    let (_, all, _) = spec_of(&[]);
    let (c, core, _) = spec_of(&["core"]);
    assert_eq!(c, Some(0));
    for must in ["DEGREES", "**box**", "**append**", "**transfer_weights**", "**blender**", "## Examples"] {
        assert!(core.contains(must), "core spec lacks {must}");
    }
    for not in ["**cloth_sim**", "**bake**", "**sculpt_stroke**", "Notes (bake)"] {
        assert!(!core.contains(not), "core spec has {not}");
    }
    let (_, bake, _) = spec_of(&["bake"]);
    assert!(bake.contains("**bake**") && bake.contains("Notes (bake)") && bake.contains("**box**"));
    assert!(!bake.contains("**cloth_sim**") && !bake.contains("**sculpt_stroke**"));
    let (_, two, _) = spec_of(&["cloth", "sculpt"]);
    assert!(two.contains("**cloth_sim**") && two.contains("**sculpt_stroke**") && !two.contains("**bake**"));
    assert!(core.len() < bake.len() && bake.len() < all.len());
    let (_, all2, _) = spec_of(&["all"]);
    assert_eq!(all, all2);
    let (c, _, err) = spec_of(&["clothes"]);
    assert_eq!(c, Some(2));
    assert!(err.contains("Valid: all, core, cloth, bake, sculpt"), "{err}");
}

#[test]
fn spec_names_no_task_folder_path() {
    let (_, s, _) = spec_of(&[]);
    for bad in ["/home/", "agentscope", "agent3d", "SPEC_SECTION", "TASK/", "\"frames\":249", "\"quality\":20"] {
        assert!(!s.contains(bad), "spec contains {bad}");
    }
    // R6: the worked numbers must not repeat the values of a benchmark task. The check looks only at the plugin
    // section (op docs + notes) of the group, from "\n### <group>\n" to the next "\n### " or "\n## ".
    let section = |g: &str| -> String {
        let head = format!("\n### {g}\n");
        let rest = s.split(head.as_str()).nth(1).unwrap_or_else(|| panic!("spec has no section {g}"));
        let end = [rest.find("\n### "), rest.find("\n## ")].into_iter().flatten().min().unwrap_or(rest.len());
        rest[..end].to_string()
    };
    // R9: the CSG docs must not name or repeat the held-out CSG bench tasks (wheel, well).
    for bad in ["spoke", "wheel", "well ", "shaft", "plinth", "0.44", "1.60", "\"radius_m\":0.09", "\"radius_m\":0.02", "\"outer_radius_m\":0.5", "\"inner_radius_m\":0.44", "315"] {
        assert!(!s.contains(bad), "spec contains held-out task word or value {bad:?}");
    }
    let sculpt = section("sculpt");
    assert!(sculpt.contains("Notes (sculpt)") && sculpt.contains("**sculpt_stroke**"));
    for bad in ["radius 0.5", "0.10", "0.03", "0.12", "20.0 mm", "20 mm", "\"radius_m\":0.1,", "\"radius_m\":0.03", "\"radius_m\":0.12", "\"repeat\":4"] {
        assert!(!sculpt.contains(bad), "sculpt section contains task value {bad:?}");
    }
    // sculpt R2: the targets and regions must not repeat the task values either (displacement, depth, noise
    // reduction, region radii, points).
    for bad in [
        "0.008", "8 mm", "0.02 m", "0.4583", "60 %", "0.6 =", "\"radius_m\":0.1}", "\"radius_m\":0.1]",
        "\"target_displacement_m\":0.02", "\"target_displacement_m\":0.008", "\"target_noise_reduction\":0.6",
        "[0.5,0.0,0.0]", "[0.5, 0, 0]", "[0.0,-0.5,0.0]", "[0, -0.5, 0]", "[0.0,-0.5,", "[0,-0.5,",
    ] {
        assert!(!sculpt.contains(bad), "sculpt section contains task value {bad:?}");
    }
    // P8 freeze: the measured sculpt case must not copy the P8 scenario (a noisy region on a UV sphere, then inflate,
    // then crease).
    assert!(!(sculpt.contains("UV sphere") && sculpt.contains("noise")), "sculpt section has a UV sphere with noise");
    for bad in ["0.195", "2.5 mm", "96 x 48", "0.6 m"] {
        assert!(!sculpt.contains(bad), "sculpt section contains the old P8-like case value {bad:?}");
    }
    for must in ["target_displacement_m", "target_noise_reduction", "**region**", "self_check"] {
        let must = must.trim_matches('*');
        assert!(sculpt.contains(must), "sculpt section lacks {must}");
    }
    let bake = section("bake");
    assert!(bake.contains("Notes (bake)") && bake.contains("**bake**"));
    for bad in ["0.02 m", "\"ao_distance_m\":0.02", "\"cage_extrusion_m\":0.02", "\"max_ray_distance_m\":0.04"] {
        assert!(!bake.contains(bad), "bake section contains task value {bad:?}");
    }
}

/// Every op and parameter in a guide example is in the spec section of that op.
#[test]
fn guide_examples_use_real_ops_and_params() {
    let (_, s, _) = spec_of(&[]);
    let mut n = 0;
    for g in ["cloth", "bake", "sculpt"] {
        let notes = s.split(&format!("Notes ({g})")).nth(1).unwrap();
        for block in notes.split("```json").skip(1).take(1) {
            let js = block.split("```").next().unwrap();
            let ops: serde_json::Value = serde_json::from_str(js).unwrap_or_else(|e| panic!("{g} example: {e}"));
            for o in ops.as_array().unwrap() {
                let name = o["op"].as_str().unwrap();
                let sec = s.split(&format!("\n**{name}** — ")).nth(1).unwrap_or_else(|| panic!("{g} example: no op {name}"));
                let sec = sec.split("\n**").next().unwrap();
                for k in o.as_object().unwrap().keys().filter(|k| *k != "op") {
                    assert!(sec.contains(&format!("- `{k}` (")), "{g} example: op {name} has no parameter {k}");
                    n += 1;
                }
            }
        }
    }
    assert!(n > 20, "{n} parameters checked");
}

/// The cloth guide example runs on a flat grid (made here) and the cloth comes to rest on the table.
#[test]
fn cloth_guide_example_runs() {
    let dir = std::path::PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("hcsmith-cli-cloth");
    std::fs::create_dir_all(&dir).unwrap();
    let n = 29;
    let mut pos = Vec::new();
    for j in 0..n {
        for i in 0..n {
            // Z-up (x, y, 0.85) = glTF (x, 0.85, -y).
            let (x, y) = (-0.7 + 1.4 * i as f32 / (n - 1) as f32, -0.7 + 1.4 * j as f32 / (n - 1) as f32);
            pos.push(glam_vec(x, 0.85, -y));
        }
    }
    let mut idx = Vec::new();
    for j in 0..n - 1 {
        for i in 0..n - 1 {
            let a = (j * n + i) as u32;
            idx.extend_from_slice(&[a, a + 1, a + n as u32 + 1, a, a + n as u32 + 1, a + n as u32]);
        }
    }
    let mut sc = hcsmith_core::Scene::new();
    sc.add_object("tablecloth", &[hcsmith_core::MeshData::from_positions(&pos, idx)]).unwrap();
    sc.save(&dir.join("tablecloth.glb")).unwrap();
    let (_, s, _) = spec_of(&["cloth"]);
    let js = s.split("Notes (cloth)").nth(1).unwrap().split("```json").nth(1).unwrap().split("```").next().unwrap();
    std::fs::write(dir.join("example.json"), js).unwrap();
    let out = bin().args(["run", dir.join("example.json").to_str().unwrap()]).output().unwrap();
    let text = String::from_utf8(out.stdout).unwrap();
    assert!(out.status.success(), "{text}");
    let lines: Vec<serde_json::Value> = text.lines().map(|l| serde_json::from_str(l).unwrap()).collect();
    let r = &lines[2]["result"];
    assert_eq!(r["self_check"]["finite"], true, "{r}");
    assert_eq!(r["self_check"]["settled"], true, "{r}");
    assert!(dir.join("tablecloth_draped.glb").exists());
}

fn glam_vec(x: f32, y: f32, z: f32) -> glam::Vec3 {
    glam::Vec3::new(x, y, z)
}

#[test]
fn run_reports_json_lines_and_exit_codes() {
    let out = bin().args(["run", "-e", r#"[{"op":"box","name":"a","size_m":[1,1,1]},{"op":"inspect"}]"#]).output().unwrap();
    assert!(out.status.success());
    let lines: Vec<serde_json::Value> = String::from_utf8(out.stdout).unwrap().lines().map(|l| serde_json::from_str(l).unwrap()).collect();
    assert_eq!(lines.len(), 2);
    assert_eq!(lines[0]["added"][0]["watertight"], true);
    let bad = bin().args(["run", "-e", r#"[{"op":"cylinder","name":"c","radius_m":1,"depth_m":1,"axis":"W"}]"#]).output().unwrap();
    assert_eq!(bad.status.code(), Some(1));
    let l: serde_json::Value = serde_json::from_slice(&bad.stdout).unwrap();
    assert!(l["error"].as_str().unwrap().contains("Valid: X, Y, Z"), "{l}");
}

#[test]
fn mcp_initialize_list_call() {
    let mut child = bin().arg("mcp").stdin(Stdio::piped()).stdout(Stdio::piped()).spawn().unwrap();
    let mut stdin = child.stdin.take().unwrap();
    let mut out = BufReader::new(child.stdout.take().unwrap());
    let mut send = |s: &str| {
        writeln!(stdin, "{s}").unwrap();
        stdin.flush().unwrap();
    };
    let mut recv = || {
        let mut l = String::new();
        out.read_line(&mut l).unwrap();
        serde_json::from_str::<serde_json::Value>(&l).unwrap()
    };
    send(r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{}}}"#);
    assert_eq!(recv()["result"]["serverInfo"]["name"], "hcsmith");
    send(r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#);
    send(r#"{"jsonrpc":"2.0","id":2,"method":"tools/list"}"#);
    let tools = recv()["result"]["tools"].as_array().unwrap().len();
    assert!(tools > 25, "{tools} tools");
    send(r#"{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"torus","arguments":{"name":"t","major_radius_m":1,"minor_radius_m":0.1,"axis":"Y"}}}"#);
    let r = recv();
    assert_eq!(r["result"]["isError"], false);
    let line: serde_json::Value = serde_json::from_str(r["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    let size = &line["added"][0]["size_m"];
    assert!((size[1].as_f64().unwrap() - 0.2).abs() < 1e-3, "{size}");
    drop(stdin);
    assert!(child.wait().unwrap().success());
}

/// sculpt R2: the sculpt guide example runs on a sphere named Rock, and each stroke reaches its target with the
/// region kept (self_check ok).
#[test]
fn sculpt_guide_example_runs() {
    let (_, s, _) = spec_of(&["sculpt"]);
    let js = s.split("Notes (sculpt)").nth(1).unwrap().split("```json").nth(1).unwrap().split("```").next().unwrap();
    let mut ops: Vec<serde_json::Value> = serde_json::from_str(js).unwrap();
    ops.insert(0, serde_json::json!({"op": "sphere", "name": "Rock", "radius_m": 0.53, "segments": 128, "rings": 64}));
    let out = bin().args(["run", "-e", &serde_json::to_string(&ops).unwrap()]).output().unwrap();
    let text = String::from_utf8(out.stdout).unwrap();
    assert!(out.status.success(), "{text}");
    let lines: Vec<serde_json::Value> = text.lines().map(|l| serde_json::from_str(l).unwrap()).collect();
    for l in &lines[1..] {
        let r = &l["result"];
        assert_eq!(r["self_check"]["ok"], true, "{r}");
        assert_eq!(r["region"]["verts_changed_outside"], 0, "{r}");
    }
    let r = &lines[1]["result"];
    assert!((r["target_displacement"]["reached_m"].as_f64().unwrap() - 0.006).abs() <= 0.006 * 0.02, "{r}");
}

/// A surface-mode smooth that cannot reach its noise target must not tell the agent to use smooth_mode "surface".
#[test]
fn surface_smooth_stall_hint_names_other_modes() {
    let path = serde_json::json!([[-0.23, 0, 0.13], [0.23, 0, 0.13]]);
    let ops = serde_json::json!([
        {"op": "box", "name": "Bar", "size_m": [0.86, 0.36, 0.26], "bevel_m": 0.045, "bevel_segments": 4},
        {"op": "voxel_remesh", "object": "Bar", "voxel_size_m": 0.006},
        {"op": "sculpt_stroke", "object": "Bar", "brush": "draw", "path_m": path, "radius_m": 0.045,
         "target_displacement_m": 0.012, "region": {"path_m": path, "radius_m": 0.045}, "one_sided": true},
        {"op": "sculpt_stroke", "object": "Bar", "brush": "smooth", "smooth_mode": "surface", "path_m": path,
         "radius_m": 0.062, "target_noise_reduction": 0.5, "region": {"path_m": path, "radius_m": 0.048}}
    ]);
    let out = bin().args(["run", "-e", &ops.to_string()]).output().unwrap();
    let text = String::from_utf8(out.stdout).unwrap();
    let last: serde_json::Value = serde_json::from_str(text.lines().last().unwrap()).unwrap();
    let failed = last["result"]["self_check"]["failed"].to_string();
    assert!(failed.contains("more passes do not lower the noise"), "{last}");
    assert!(!failed.contains("smooth_mode \\\"surface\\\""), "{failed}");
    assert!(failed.contains("\\\"fit\\\""), "{failed}");
}

/// Bench finding (round 5a): a region tube around a straight 2-point chord 41.7 mm under the surface cuts off most
/// of the stroke. sculpt_stroke warns, reports the dabs outside, and does not report the target as reached.
#[test]
fn sculpt_region_chord_under_surface_warns_and_fails_target() {
    let (r, depth) = (0.53_f64, 0.0417_f64);
    let half = (1.0 - depth / r).acos();
    let a = [r * half.cos(), -r * half.sin(), 0.0];
    let b = [r * half.cos(), r * half.sin(), 0.0];
    let ops = serde_json::json!([
        {"op": "sphere", "name": "Rock", "radius_m": r, "segments": 128, "rings": 64},
        {"op": "sculpt_stroke", "object": "Rock", "brush": "crease", "path_m": [a, b], "radius_m": 0.032,
         "target_displacement_m": 0.006, "region": {"path_m": [a, b], "radius_m": 0.032}}
    ]);
    let out = bin().args(["run", "-e", &ops.to_string()]).output().unwrap();
    let text = String::from_utf8(out.stdout).unwrap();
    let last: serde_json::Value = serde_json::from_str(text.lines().last().unwrap()).unwrap();
    let res = &last["result"];
    assert_eq!(res["target_displacement"]["ok"], false, "{last}");
    assert_eq!(res["self_check"]["ok"], false, "{last}");
    let (n, outside) = (res["region"]["path_dabs"].as_u64().unwrap(), res["region"]["path_dabs_outside"].as_u64().unwrap());
    assert!(2 * outside > n, "{last}");
    assert!(last.to_string().contains("cuts off the stroke"), "{last}");
}

/// UV sphere as a binary glTF (Y-up) with the seam split like an exporter writes it: the seam column is computed
/// at 2 pi, so its copies differ from the first column by tiny values (sin(2 pi) is not 0). Poles are one vertex.
/// `amp`: deterministic radial noise (the same on both copies of a seam vertex).
fn seam_sphere_glb(path: &std::path::Path, r: f32, rings: usize, segs: usize, amp: f64) {
    let mut pos: Vec<[f32; 3]> = vec![[0.0, r, 0.0]];
    let mut uv: Vec<[f32; 2]> = vec![[0.5, 0.0]];
    for i in 1..rings {
        let th = std::f64::consts::PI * i as f64 / rings as f64;
        for j in 0..=segs {
            let ph = 2.0 * std::f64::consts::PI * j as f64 / segs as f64;
            let k = (j % segs) as f64;
            let rr = r as f64 + amp * (12.9898 * i as f64 + 78.233 * k).sin() * (4.1 * i as f64 * k + 1.3).cos();
            let (x, z) = (rr * th.sin() * ph.cos(), rr * th.sin() * ph.sin());
            pos.push([x as f32, (rr * th.cos()) as f32, -z as f32]);
            uv.push([j as f32 / segs as f32, i as f32 / rings as f32]);
        }
    }
    pos.push([0.0, -r, 0.0]);
    uv.push([0.5, 1.0]);
    let w = (segs + 1) as u32;
    let ring = |i: usize, j: usize| 1 + (i as u32 - 1) * w + j as u32;
    let bottom = pos.len() as u32 - 1;
    let mut idx: Vec<u32> = Vec::new();
    for j in 0..segs {
        idx.extend([0, ring(1, j), ring(1, j + 1)]);
        idx.extend([bottom, ring(rings - 1, j + 1), ring(rings - 1, j)]);
    }
    for i in 1..rings - 1 {
        for j in 0..segs {
            let (a, b, c, d) = (ring(i, j), ring(i, j + 1), ring(i + 1, j), ring(i + 1, j + 1));
            idx.extend([a, c, b, b, c, d]);
        }
    }
    let mut bin: Vec<u8> = Vec::new();
    for p in &pos {
        for c in p {
            bin.extend(c.to_le_bytes());
        }
    }
    let uv_off = bin.len();
    for t in &uv {
        for c in t {
            bin.extend(c.to_le_bytes());
        }
    }
    let idx_off = bin.len();
    for i in &idx {
        bin.extend(i.to_le_bytes());
    }
    let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
    for p in &pos {
        for k in 0..3 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }
    let json = serde_json::json!({
        "asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0, "name": "Ball"}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "TEXCOORD_0": 1}, "indices": 2}]}],
        "buffers": [{"byteLength": bin.len()}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": uv_off},
            {"buffer": 0, "byteOffset": uv_off, "byteLength": idx_off - uv_off},
            {"buffer": 0, "byteOffset": idx_off, "byteLength": bin.len() - idx_off}],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": pos.len(), "type": "VEC3", "min": lo, "max": hi},
            {"bufferView": 1, "componentType": 5126, "count": uv.len(), "type": "VEC2"},
            {"bufferView": 2, "componentType": 5125, "count": idx.len(), "type": "SCALAR"}]
    });
    let mut js = serde_json::to_vec(&json).unwrap();
    while js.len() % 4 != 0 {
        js.push(b' ');
    }
    let total = 12 + 8 + js.len() + 8 + bin.len();
    let mut out: Vec<u8> = Vec::new();
    out.extend(b"glTF");
    out.extend(2u32.to_le_bytes());
    out.extend((total as u32).to_le_bytes());
    out.extend((js.len() as u32).to_le_bytes());
    out.extend(b"JSON");
    out.extend(&js);
    out.extend((bin.len() as u32).to_le_bytes());
    out.extend(b"BIN\0");
    out.extend(&bin);
    std::fs::write(path, out).unwrap();
}

/// Bench finding (round 5b): on a mesh whose seam copies differ by tiny values, inspect and the sculpt self_check
/// must count the same self-intersecting pairs, and a smooth stroke across the seam must not open the seam or make
/// new self-intersections (the sculpt mesh welds the seam like inspect).
#[test]
fn sculpt_welds_seam_copies_like_inspect() {
    let dir = std::env::temp_dir().join(format!("hcsmith-seam-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let glb = dir.join("seam_ball.glb");
    seam_sphere_glb(&glb, 0.4, 48, 96, 0.003);
    // the seam column is on +X (ph = 0 and 2 pi); smooth the noise on it. Before the fix, the sculpt mesh kept the
    // two copies apart: the self_check counted more pairs than inspect, and Surface Smooth opened the seam.
    let ops = serde_json::json!([
        {"op": "load", "path": glb.to_str().unwrap()},
        {"op": "inspect", "objects": "Ball"},
        {"op": "sculpt_stroke", "object": "Ball", "brush": "smooth", "smooth_mode": "surface", "path_m": [[0.4, 0.0, 0.0]],
         "radius_m": 0.12, "target_noise_reduction": 0.9, "region": {"center_m": [0.4, 0.0, 0.0], "radius_m": 0.09}},
        {"op": "inspect", "objects": "Ball"}
    ]);
    let out = bin().args(["run", "-e", &ops.to_string()]).output().unwrap();
    std::fs::remove_dir_all(&dir).ok();
    let text = String::from_utf8(out.stdout).unwrap();
    let lines: Vec<serde_json::Value> = text.lines().map(|l| serde_json::from_str(l).unwrap()).collect();
    let before = &lines[1]["result"]["objects"][0];
    let stroke = &lines[2]["result"];
    let after = &lines[3]["result"]["objects"][0];
    assert_eq!(before["watertight"], true, "{before}");
    assert_eq!(stroke["self_intersections_before"], before["self_intersect_pairs"], "{stroke}");
    assert!(stroke["verts_moved"].as_u64().unwrap() > 0, "{stroke}");
    assert_eq!(after["watertight"], true, "the smooth opened the seam: {after}");
    assert_eq!(stroke["self_intersections_after"], after["self_intersect_pairs"], "{stroke}");
    assert_eq!(after["self_intersect_pairs"], before["self_intersect_pairs"], "{after}");
    assert!(!stroke["self_check"]["failed"].to_string().contains("self_intersections"), "{stroke}");
}
