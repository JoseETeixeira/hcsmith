//! Light bake passes `diffuse` and `combined` (lane M6-D): exact cases that need no oracle data.
//!
//! Scene: a 1 m quad that faces up (Z-up), material base 0.5 grey, metallic 0, roughness 0.5, no world. A sun of
//! 2 W/m2 with angle 0 shines straight down. With a delta sun and no world, every path gives the same value, so the
//! values are exact for any sample count:
//! - DIFFUSE {color} = the diffuse closure weight of the Principled BSDF at mu = 1.
//! - DIFFUSE {direct} = E / pi (light divided by the diffuse colour), {direct, color} = weight * E / pi.
//! - COMBINED {emit, direct, diffuse} = {direct, color} (no glossy, no indirect light).
mod common;
use common::*;
use serde_json::json;
use std::path::Path;

const N: usize = 8;

/// Write the quad scene with a sun as a .gltf + .bin pair.
fn write_scene(dir: &Path, sun_w_m2: f64) -> std::path::PathBuf {
    // glTF Y-up: the quad in the XZ plane, normal +Y (Blender +Z).
    let pos: [[f32; 3]; 4] = [[-0.5, 0.0, 0.5], [0.5, 0.0, 0.5], [0.5, 0.0, -0.5], [-0.5, 0.0, -0.5]];
    let nor: [[f32; 3]; 4] = [[0.0, 1.0, 0.0]; 4];
    let uv: [[f32; 2]; 4] = [[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]];
    let idx: [u16; 6] = [0, 1, 2, 0, 2, 3];
    let mut bin: Vec<u8> = vec![];
    for p in pos.iter().chain(nor.iter()) {
        for c in p {
            bin.extend_from_slice(&c.to_le_bytes());
        }
    }
    for t in &uv {
        for c in t {
            bin.extend_from_slice(&c.to_le_bytes());
        }
    }
    for i in &idx {
        bin.extend_from_slice(&i.to_le_bytes());
    }
    std::fs::write(dir.join("quad.bin"), &bin).unwrap();
    // The sun node: rotation -90 degrees about X, so the light -Z axis points down (glTF -Y).
    let h = std::f64::consts::FRAC_1_SQRT_2;
    let doc = json!({
        "asset": {"version": "2.0"},
        "extensionsUsed": ["KHR_lights_punctual"],
        "extensions": {"KHR_lights_punctual": {"lights": [{"name": "Sun", "type": "directional", "color": [1.0, 1.0, 1.0],
            "intensity": sun_w_m2 * 683.0, "extras": {"hcsmith_light": {"type": "SUN", "energy": sun_w_m2, "color": [1.0, 1.0, 1.0], "angle": 0.0}}}]}},
        "scene": 0,
        "scenes": [{"nodes": [0, 1]}],
        "nodes": [{"name": "Quad", "mesh": 0}, {"name": "Sun", "rotation": [-h, 0.0, 0.0, h], "translation": [0.0, 3.0, 0.0],
            "extensions": {"KHR_lights_punctual": {"light": 0}}}],
        "materials": [{"name": "Grey", "pbrMetallicRoughness": {"baseColorFactor": [0.5, 0.5, 0.5, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.5}}],
        "meshes": [{"name": "Quad", "primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2}, "indices": 3, "material": 0}]}],
        "buffers": [{"uri": "quad.bin", "byteLength": bin.len()}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": 48},
            {"buffer": 0, "byteOffset": 48, "byteLength": 48},
            {"buffer": 0, "byteOffset": 96, "byteLength": 32},
            {"buffer": 0, "byteOffset": 128, "byteLength": 12}
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3", "min": [-0.5, 0.0, -0.5], "max": [0.5, 0.0, 0.5]},
            {"bufferView": 1, "componentType": 5126, "count": 4, "type": "VEC3"},
            {"bufferView": 2, "componentType": 5126, "count": 4, "type": "VEC2"},
            {"bufferView": 3, "componentType": 5123, "count": 6, "type": "SCALAR"}
        ]
    });
    let p = dir.join("quad.gltf");
    std::fs::write(&p, serde_json::to_string(&doc).unwrap()).unwrap();
    p
}

fn bake(dir: &Path, scene: &Path, name: &str, pass: &str, filter: &[&str], samples: u32) -> Vec<[f32; 4]> {
    run(
        json!([{"op": "load", "path": scene},
               {"op": "bake", "pass": pass, "low": "Quad", "size_px": N, "margin_px": 0, "samples": samples,
                "pass_filter": filter, "color_space": "linear", "out_raw": format!("{name}.f32"), "threads": 2}]),
        dir,
    );
    let (v, m) = ours_f32(&dir.join(format!("{name}.f32")), N);
    assert!(m.iter().all(|&x| x), "every texel of the quad is baked");
    v
}

fn all_near(v: &[[f32; 4]], want: f32, tol: f32, what: &str) {
    for p in v {
        for c in 0..3 {
            assert!((p[c] - want).abs() <= tol, "{what}: {} != {want}", p[c]);
        }
    }
}

#[test]
fn diffuse_and_combined_under_a_sun_are_exact() {
    let d = out_dir("light_quad");
    let scene = write_scene(&d, 2.0);
    let e_over_pi = 2.0 / std::f32::consts::PI;
    let w = hcsmith_bake::ggx::principled_weights([0.5; 3], 0.0, 0.5, 1.0).2;
    let color = bake(&d, &scene, "color", "diffuse", &["color"], 1);
    all_near(&color, w, 1e-5, "diffuse color");
    assert!(w > 0.45 && w < 0.5, "layered diffuse weight {w}");
    let direct = bake(&d, &scene, "direct", "diffuse", &["direct"], 4);
    all_near(&direct, e_over_pi, 1e-4, "diffuse direct / colour");
    let direct_color = bake(&d, &scene, "direct_color", "diffuse", &["direct", "color"], 4);
    all_near(&direct_color, w * e_over_pi, 1e-4, "diffuse direct * colour");
    let comb = bake(&d, &scene, "comb", "combined", &["emit", "direct", "diffuse"], 4);
    all_near(&comb, w * e_over_pi, 1e-4, "combined diffuse direct");
    // Indirect only: no other surface and no world, so nothing.
    let ind = bake(&d, &scene, "ind", "diffuse", &["indirect", "color"], 4);
    all_near(&ind, 0.0, 0.0, "diffuse indirect");
}

#[test]
fn bad_pass_filter_flag_names_the_valid_flags() {
    let d = out_dir("light_quad_err");
    let scene = write_scene(&d, 1.0);
    let (ok, lines) = run_any(
        json!([{"op": "load", "path": scene}, {"op": "bake", "pass": "diffuse", "low": "Quad", "size_px": N, "pass_filter": ["dirct"], "out_raw": "x.f32"}]),
        &d,
    );
    assert!(!ok);
    let msg = serde_json::to_string(&lines).unwrap();
    assert!(msg.contains("dirct") && msg.contains("indirect"), "{msg}");
}
