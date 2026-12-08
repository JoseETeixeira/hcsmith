//! Unit tests that need no oracle data.
mod common;
use common::*;
use glam::{DMat4, Vec2, Vec3, Vec4};
use hcsmith_bake::margin::{MASK_MARGIN, MASK_NULL, MASK_USED, extend};
use hcsmith_bake::passes::{compress, parse_axis, valid_specular_reflection};
use hcsmith_bake::tess::{BakeMesh, PrimInfo};
use serde_json::json;

/// A unit quad (two triangles) in the XY plane with UVs that cover [0, 1]^2.
fn quad() -> BakeMesh {
    let pos = vec![Vec3::new(0.0, 0.0, 0.0), Vec3::new(1.0, 0.0, 0.0), Vec3::new(1.0, 1.0, 0.0), Vec3::new(0.0, 1.0, 0.0)];
    let tris = vec![[0u32, 1, 2], [0, 2, 3]];
    // glTF UV convention (v down): v_gltf = 1 - y.
    let uv_of = |i: u32| Vec2::new(pos[i as usize].x, 1.0 - pos[i as usize].y);
    let uvs = vec![tris.iter().flat_map(|t| t.iter().map(|&i| uv_of(i))).collect::<Vec<_>>()];
    BakeMesh {
        name: "quad".into(),
        node: 0,
        obmat: DMat4::IDENTITY,
        pos: pos.clone(),
        tris: tris.clone(),
        tri_prim: vec![0, 0],
        prims: vec![PrimInfo { material: None }],
        vert_n: vec![Vec3::Z; 4],
        face_n: vec![Vec3::Z; 2],
        corner_n: vec![Vec3::Z; 6],
        smooth: vec![true, true],
        uvs,
        color0: None,
        tangents: vec![],
        tangent_uv: None,
    }
}

#[test]
fn raster_covers_full_uv_square() {
    let m = quad();
    let px = hcsmith_bake::raster::populate(&m, 0, 16, 16);
    let covered = px.iter().filter(|p| p.prim >= 0).count();
    assert_eq!(covered, 256, "a quad that fills the UV square covers every texel centre");
}

#[test]
fn tangents_of_flat_quad_follow_u() {
    let mut m = quad();
    m.ensure_tangents(0);
    for t in &m.tangents {
        assert!((t.truncate() - Vec3::X).length() < 1e-5, "{t:?}");
        assert_eq!(t.w, 1.0);
    }
}

#[test]
fn margin_extend_fills_ring_per_pass() {
    let (w, h) = (5, 5);
    let mut buf = vec![[0.0f32; 4]; w * h];
    let mut mask = vec![MASK_NULL; w * h];
    buf[12] = [200.0, 100.0, 50.0, 255.0];
    mask[12] = MASK_USED;
    let n = extend(&mut buf, &mut mask, w, h, 1, true);
    assert_eq!(n, 4, "one pass fills the 4-neighbours only");
    for i in [7, 11, 13, 17] {
        assert_eq!(mask[i], MASK_MARGIN);
        assert_eq!(buf[i], [200.0, 100.0, 50.0, 255.0]);
    }
    let n2 = extend(&mut buf, &mut mask, w, h, 2, true);
    assert_eq!(n2, 16, "two more passes fill Manhattan distance 2 and 3 (8 + 8 texels)");
    let n3 = extend(&mut buf, &mut mask, w, h, 1, true);
    assert_eq!(n3, 4, "the last pass fills the 4 corners");
}

#[test]
fn normal_compress_matches_blender() {
    let sw = [parse_axis("+X").unwrap(), parse_axis("+Y").unwrap(), parse_axis("+Z").unwrap()];
    let c = compress(Vec3::Z, &sw);
    assert!((c[0] - (0.5 + 1e-5)).abs() < 1e-7 && (c[2] - (1.0 + 1e-5)).abs() < 1e-7);
    let dx = [parse_axis("+X").unwrap(), parse_axis("-Y").unwrap(), parse_axis("+Z").unwrap()];
    assert!(compress(Vec3::Y, &dx)[1] < 0.01, "-Y flips green (DirectX)");
    assert!(parse_axis("Y").is_none() && parse_axis("+W").is_none());
}

#[test]
fn specular_correction_only_below_threshold() {
    let ng = Vec3::Z;
    let n = Vec3::new(0.2, 0.0, 1.0).normalize();
    assert_eq!(valid_specular_reflection(ng, Vec3::Z, n), n, "small tilt: no change");
    let steep = Vec3::new(1.0, 0.0, 0.3).normalize();
    let v = valid_specular_reflection(ng, Vec3::Z, steep);
    let r = v * (2.0 * v.dot(Vec3::Z)) - Vec3::Z;
    assert!(r.dot(ng) >= 0.0099, "corrected reflection stays above the surface: {r:?}");
}

#[test]
fn byte_quantize_is_blender_unit_float_to_uchar() {
    assert_eq!(hcsmith_bake::to_u8(0.0), 0);
    assert_eq!(hcsmith_bake::to_u8(1.0), 255);
    assert_eq!(hcsmith_bake::to_u8(0.5), 128);
    assert_eq!(hcsmith_bake::to_u8(-1.0), 0);
    assert_eq!(hcsmith_bake::to_u8(0.998), 254, "below 1 - 0.5/255");
    assert_eq!(hcsmith_bake::to_u8(0.99805), 255);
}

#[test]
fn flip_rows_reverses_rows() {
    let v = vec![1, 2, 3, 4, 5, 6];
    assert_eq!(hcsmith_bake::flip_rows(&v, 2, 3), vec![5, 6, 3, 4, 1, 2]);
}

#[test]
fn srgb_round_trip() {
    for i in 0..=20 {
        let c = i as f32 / 20.0;
        let r = hcsmith_bake::material::linear_to_srgb(hcsmith_bake::material::srgb_to_linear(c));
        assert!((r - c).abs() < 1e-5);
    }
    let _ = Vec4::ZERO;
}

/// Errors name the parameter and list the valid choices.
#[test]
fn bad_values_list_valid_choices() {
    let o = out_dir("errors");
    let mut reg = hcsmith_core::registry();
    hcsmith_bake::register(&mut reg);
    for (k, v, must) in [("pass", "normals", "normal, ao"), ("normal_space", "tangnet", "tangent"), ("margin_type", "adjacent", "extend")] {
        let mut op = json!({"op": "bake", "pass": "normal", "low": "x", "size_px": 8});
        op[k] = json!(v);
        let (ok, lines) = run_any(json!([op]), &o);
        assert!(!ok);
        let text = serde_json::to_string(&lines).unwrap();
        assert!(text.contains("Valid") && text.contains(must), "{k}: {text}");
    }
    let (ok, lines) = run_any(json!([{"op": "bake", "pass": "normal", "low": "x", "size_px": 8, "swizzle": ["+X", "+Y"]}]), &o);
    assert!(!ok, "{lines:?}");
}
