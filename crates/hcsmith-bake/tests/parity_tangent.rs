//! BAKE.md 7.2: MikkTSpace per corner against Blender `Mesh.calc_tangents()` (`bake/oracle/dump_tan.py`,
//! Blender 5.2 `mikktspace.hh`). hcsmith uses `bevy_mikktspace` (port of the 2011 reference).
//! The corner normals come from the port of the Blender custom normal encoding (`custom_normals.rs`):
//! bit-exact against Blender `Mesh.corner_normals` on all three meshes.
//! Measured: ico 100 %, Tripo high 100.000 %, p7_low 99.983 % of corners <= 0.01 deg; sign equal
//! 100 % / 99.967 % (Tripo). The rest is in MikkTSpace itself (bevy port of the 2011 reference against
//! the Blender 2022 rewrite): the same numbers come with the Blender corner normals as input.
mod common;
use common::*;
use hcsmith_bake::tess::BakeMesh;
use hcsmith_core::Scene;

fn check(glb: &str, dump: &str, min_share: f64) {
    check_with(glb, dump, None, min_share)
}

/// `blender_cn`: Blender corner normals per loop (`oracle/dump_cn_raw.py`) replace the glTF normals.
fn check_with(glb: &str, dump: &str, blender_cn: Option<&str>, min_share: f64) {
    let Some(d) = need(&[glb, dump]) else { return };
    let scene = Scene::load(&d.join(glb)).unwrap();
    let node = (0..scene.nodes().len()).find(|&i| scene.node_mesh(i).is_some()).unwrap();
    let mut m = BakeMesh::from_scene(&scene, node).unwrap();
    if let Some(cn) = blender_cn {
        let Some(_) = need(&[cn]) else { return };
        let b = std::fs::read(d.join(cn)).unwrap();
        let v: Vec<f32> = b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        assert_eq!(v.len(), m.corner_n.len() * 3);
        for (i, n) in m.corner_n.iter_mut().enumerate() {
            *n = glam::Vec3::new(v[3 * i], v[3 * i + 1], v[3 * i + 2]);
        }
    }
    m.ensure_tangents(0);
    let b = std::fs::read(d.join(dump)).unwrap();
    let bl: Vec<[f32; 4]> = b.chunks_exact(16).map(|c| std::array::from_fn(|i| f32::from_le_bytes([c[4 * i], c[4 * i + 1], c[4 * i + 2], c[4 * i + 3]]))).collect();
    assert_eq!(bl.len(), m.tangents.len(), "corner count");
    let (mut ok, mut sign) = (0usize, 0usize);
    for (a, t) in bl.iter().zip(&m.tangents) {
        // f64: an f32 acos cannot resolve 0.01 deg.
        let x = glam::DVec3::new(a[0] as f64, a[1] as f64, a[2] as f64).normalize_or_zero();
        let y = t.truncate().as_dvec3().normalize_or_zero();
        let ang = x.dot(y).clamp(-1.0, 1.0).acos().to_degrees();
        ok += (ang <= 0.01) as usize;
        sign += ((a[3] > 0.0) == (t.w > 0.0)) as usize;
    }
    let n = bl.len() as f64;
    eprintln!("PARITY tangents {glb} blender_cn={}: corners {} share<=0.01deg {:.5} sign_equal {:.5}", blender_cn.is_some(), bl.len(), ok as f64 / n, sign as f64 / n);
    assert!(ok as f64 / n >= min_share && sign as f64 / n >= 0.999);
}

#[test]
fn tangents_ico_low() {
    check("fixtures/ico/low.glb", "oracle/tangents/ico_low.f32", 0.9999);
}

#[test]
fn tangents_p7_low() {
    check("../bench/inputs/p7_low.glb", "oracle/tangents/p7_low.f32", 0.9998);
}

#[test]
fn tangents_tripo_high() {
    check("../bench/inputs/chapel_reredos_tripo_raw.glb", "oracle/tangents/chapel_reredos_tripo_raw.f32", 0.9999);
}

#[test]
fn tangents_with_blender_corner_normals() {
    check_with("fixtures/ico/low.glb", "oracle/tangents/ico_low.f32", Some("oracle/tangents/ico_low_cn.f32"), 0.0);
    check_with("../bench/inputs/p7_low.glb", "oracle/tangents/p7_low.f32", Some("oracle/tangents/p7_low_cn.f32"), 0.0);
    check_with("../bench/inputs/chapel_reredos_tripo_raw.glb", "oracle/tangents/chapel_reredos_tripo_raw.f32", Some("oracle/tangents/chapel_reredos_tripo_raw_cn.f32"), 0.0);
}

/// Port of the Blender custom normal encoding (`custom_normals.rs`): BakeMesh corner normals
/// against Blender `Mesh.corner_normals` after the glTF import.
fn corner_normals(glb: &str, cn: &str) -> (f64, f64, f64) {
    let Some(d) = need(&[glb, cn]) else { return (1.0, 1.0, 0.0) };
    let scene = Scene::load(&d.join(glb)).unwrap();
    let node = (0..scene.nodes().len()).find(|&i| scene.node_mesh(i).is_some()).unwrap();
    let m = BakeMesh::from_scene(&scene, node).unwrap();
    let b = std::fs::read(d.join(cn)).unwrap();
    let v: Vec<f32> = b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    assert_eq!(v.len(), m.corner_n.len() * 3);
    let (mut exact, mut close, mut mx) = (0usize, 0usize, 0.0f64);
    for (i, n) in m.corner_n.iter().enumerate() {
        let b = glam::Vec3::new(v[3 * i], v[3 * i + 1], v[3 * i + 2]);
        exact += (b == *n) as usize;
        let ang = if b == *n { 0.0 } else { b.as_dvec3().normalize_or_zero().dot(n.as_dvec3().normalize_or_zero()).clamp(-1.0, 1.0).acos().to_degrees() };
        close += (ang <= 0.01) as usize;
        mx = mx.max(ang);
    }
    let n = m.corner_n.len() as f64;
    eprintln!("PARITY corner normals {glb}: corners {} bit-exact {:.5} <=0.01deg {:.5} max {mx:.4} deg", m.corner_n.len(), exact as f64 / n, close as f64 / n);
    (exact as f64 / n, close as f64 / n, mx)
}

#[test]
fn corner_normals_match_blender() {
    for (glb, cn) in [
        ("fixtures/ico/low.glb", "oracle/tangents/ico_low_cn.f32"),
        ("../bench/inputs/p7_low.glb", "oracle/tangents/p7_low_cn.f32"),
        ("../bench/inputs/chapel_reredos_tripo_raw.glb", "oracle/tangents/chapel_reredos_tripo_raw_cn.f32"),
    ] {
        let (exact, _close, _mx) = corner_normals(glb, cn);
        assert_eq!(exact, 1.0, "{glb}");
    }
}

/// Blender `Mesh.vertex_normals` after the import (mix of the corner normals; `oracle/dump_vn_raw.py`)
/// against BakeMesh.vert_n (the cage ray direction).
#[test]
fn vertex_normals_match_blender() {
    for (glb, vn) in [
        ("fixtures/ico/low.glb", "oracle/tangents/ico_low_vn.f32"),
        ("../bench/inputs/p7_low.glb", "oracle/tangents/p7_low_vn.f32"),
        ("../bench/inputs/chapel_reredos_tripo_raw.glb", "oracle/tangents/chapel_reredos_tripo_raw_vn.f32"),
    ] {
        let Some(d) = need(&[glb, vn]) else { continue };
        let scene = Scene::load(&d.join(glb)).unwrap();
        let node = (0..scene.nodes().len()).find(|&i| scene.node_mesh(i).is_some()).unwrap();
        let m = BakeMesh::from_scene(&scene, node).unwrap();
        let b = std::fs::read(d.join(vn)).unwrap();
        let v: Vec<f32> = b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        assert_eq!(v.len(), m.vert_n.len() * 3, "{glb}: vertex count");
        let exact = m.vert_n.iter().enumerate().filter(|(i, n)| **n == glam::Vec3::new(v[3 * i], v[3 * i + 1], v[3 * i + 2])).count();
        let share = exact as f64 / m.vert_n.len() as f64;
        eprintln!("PARITY vertex normals {glb}: {} vertices, bit-exact {share:.5}", m.vert_n.len());
        assert_eq!(share, 1.0, "{glb}");
    }
}
