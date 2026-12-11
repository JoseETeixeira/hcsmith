//! `hcsmith py`: the Python API tests (crates/hcsmith-py/tests/python/test_api.py) and the runner.
#![cfg(feature = "py")]

use std::process::Command;

fn bin() -> Command {
    Command::new(env!("CARGO_BIN_EXE_hcsmith"))
}

#[test]
fn python_api_tests_pass() {
    let script = concat!(env!("CARGO_MANIFEST_DIR"), "/../hcsmith-py/tests/python/test_api.py");
    // No venv: the tests use only the standard library and hcsmith.
    let out = bin().args(["py", "--venv", "/nonexistent-hcsmith-venv", script, "--", "x"]).env_remove("HCSMITH_VENV").output().unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{stdout}\n{stderr}");
    assert!(stdout.contains(" 0 failed"), "{stdout}");
}

#[test]
fn python_image_material_tests_pass() {
    // Lane M4-A: hcsmith.image and the material model (node trees, recipe round trip, glTF export).
    let script = concat!(env!("CARGO_MANIFEST_DIR"), "/../hcsmith-py/tests/python/test_image_material.py");
    let out = bin().args(["py", "--venv", "/nonexistent-hcsmith-venv", script, "--", "x"]).env_remove("HCSMITH_VENV").output().unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{stdout}\n{stderr}");
    assert!(stdout.contains(" 0 failed"), "{stdout}");
}

#[test]
fn python_shape_key_tests_pass() {
    // Lane M5-A: shape keys (key_blocks, relative mix, from_mix, glTF morph targets, op shape_key_from_mesh).
    let script = concat!(env!("CARGO_MANIFEST_DIR"), "/../hcsmith-py/tests/python/test_shapekeys.py");
    let out = bin().args(["py", "--venv", "/nonexistent-hcsmith-venv", script, "--", "x"]).env_remove("HCSMITH_VENV").output().unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{stdout}\n{stderr}");
    assert!(stdout.contains(" 0 failed"), "{stdout}");
}

#[test]
fn python_render_api_tests_pass() {
    // M6 step 0: cameras, lights, worlds, scene render values, Python render engines, ops.render.render.
    let script = concat!(env!("CARGO_MANIFEST_DIR"), "/../hcsmith-py/tests/python/test_render.py");
    let dir = tempfile_dir("hcsmith_py_render");
    let out = bin().args(["py", "--venv", "/nonexistent-hcsmith-venv", script, "--", dir.to_str().unwrap()]).env_remove("HCSMITH_VENV").output().unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    let _ = std::fs::remove_dir_all(&dir);
    assert!(out.status.success(), "{stdout}\n{stderr}");
    assert!(stdout.contains(" 0 failed"), "{stdout}");
}

#[test]
fn python_modifier_stack_tests_pass() {
    // MODSTACK MS-0: Object.modifiers, the stack in the node extras, to_mesh, ops.object.modifier_*.
    let script = concat!(env!("CARGO_MANIFEST_DIR"), "/../hcsmith-py/tests/python/test_modstack.py");
    let dir = tempfile_dir("hcsmith_py_modstack");
    let out = bin().args(["py", "--venv", "/nonexistent-hcsmith-venv", script, "--", dir.to_str().unwrap()]).env_remove("HCSMITH_VENV").output().unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    let _ = std::fs::remove_dir_all(&dir);
    assert!(out.status.success(), "{stdout}\n{stderr}");
    assert!(stdout.contains(" 0 failed"), "{stdout}");
}

#[test]
fn python_collections_tests_pass() {
    // bpy.data.collections: new, link, unlink, objects, children, all_objects, the BOOLEAN collection pointer.
    let script = concat!(env!("CARGO_MANIFEST_DIR"), "/../hcsmith-py/tests/python/test_collections.py");
    let dir = tempfile_dir("hcsmith_py_collections");
    let out = bin().args(["py", "--venv", "/nonexistent-hcsmith-venv", script, "--", dir.to_str().unwrap()]).env_remove("HCSMITH_VENV").output().unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    let _ = std::fs::remove_dir_all(&dir);
    assert!(out.status.success(), "{stdout}\n{stderr}");
    assert!(stdout.contains(" 0 failed"), "{stdout}");
}

#[test]
fn python_msd_modifier_tests_pass() {
    // MODSTACK MS-D: the REMESH, SUBSURF, DATA_TRANSFER, CLOTH and COLLISION rows.
    let script = concat!(env!("CARGO_MANIFEST_DIR"), "/../hcsmith-py/tests/python/test_mod_msd.py");
    let dir = tempfile_dir("hcsmith_py_mod_msd");
    let out = bin().args(["py", "--venv", "/nonexistent-hcsmith-venv", script, "--", dir.to_str().unwrap()]).env_remove("HCSMITH_VENV").output().unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    let _ = std::fs::remove_dir_all(&dir);
    assert!(out.status.success(), "{stdout}\n{stderr}");
    assert!(stdout.contains(" 0 failed"), "{stdout}");
}

#[test]
fn python_decimate_modifier_tests_pass() {
    // MODSTACK MS-A: the DECIMATE modifier (COLLAPSE, symmetry, vertex group, UNSUBDIV, DISSOLVE, apply).
    let script = concat!(env!("CARGO_MANIFEST_DIR"), "/../hcsmith-py/tests/python/test_mod_msa.py");
    let dir = tempfile_dir("hcsmith_py_mod_msa");
    let out = bin().args(["py", "--venv", "/nonexistent-hcsmith-venv", script, "--", dir.to_str().unwrap()]).env_remove("HCSMITH_VENV").output().unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    let _ = std::fs::remove_dir_all(&dir);
    assert!(out.status.success(), "{stdout}\n{stderr}");
    assert!(stdout.contains(" 0 failed"), "{stdout}");
}

#[test]
fn python_boolean_modifier_tests_pass() {
    // MODSTACK MS-B: the BOOLEAN row (_mod_msb.py, hcsmith_core::modstack::boolean).
    let script = concat!(env!("CARGO_MANIFEST_DIR"), "/../hcsmith-py/tests/python/test_mod_msb.py");
    let out = bin().args(["py", "--venv", "/nonexistent-hcsmith-venv", script]).env_remove("HCSMITH_VENV").output().unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{stdout}\n{stderr}");
    assert!(stdout.contains(" 0 failed"), "{stdout}");
}

fn tempfile_dir(tag: &str) -> std::path::PathBuf {
    let d = std::env::temp_dir().join(format!("{tag}_{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

#[test]
fn py_runner_exit_code_and_argv() {
    let out = bin().args(["py", "--venv", "/nonexistent-hcsmith-venv", "-c", "import sys, hcsmith; print(sys.argv, hcsmith.argv); raise SystemExit(3)", "--", "a", "b"]).output().unwrap();
    assert_eq!(out.status.code(), Some(3));
    let s = String::from_utf8_lossy(&out.stdout);
    assert!(s.contains("['-c', '--', 'a', 'b'] ['a', 'b']"), "{s}");
    // System site-packages are not on sys.path.
    let out = bin().args(["py", "--venv", "/nonexistent-hcsmith-venv", "-c", "import sys; print(any('site-packages' in p for p in sys.path))"]).output().unwrap();
    assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "False");
}

#[test]
fn spec_py_lists_the_api() {
    let out = bin().args(["spec", "py"]).output().unwrap();
    assert!(out.status.success());
    let s = String::from_utf8(out.stdout).unwrap();
    for must in ["hcsmith.math", "Vector", "Matrix", "Quaternion", "BVHTree", "KDTree", "Scene", "Object", "Mesh", "hcsmith.mesh", "hcsmith.ops", "id_sorted"] {
        assert!(s.contains(must), "spec py lacks {must}");
    }
}

#[test]
fn python_render_eevee_tests_pass() {
    // M6-B: scene.eevee, render.filter_size, the BLENDER_EEVEE engine, Image.save_render with the view transform.
    let script = concat!(env!("CARGO_MANIFEST_DIR"), "/../hcsmith-py/tests/python/test_render_eevee.py");
    let dir = tempfile_dir("hcsmith_py_render_eevee");
    let out = bin().args(["py", "--venv", "/nonexistent-hcsmith-venv", script, "--", dir.to_str().unwrap()]).env_remove("HCSMITH_VENV").output().unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    let _ = std::fs::remove_dir_all(&dir);
    assert!(out.status.success(), "{stdout}\n{stderr}");
    assert!(stdout.contains(" 0 failed"), "{stdout}");
}

#[test]
fn python_bmesh_native_tests_pass() {
    // Native element handles of hcsmith.mesh and the packed op transport (packed lists and maps, GC, threaded normals).
    let script = concat!(env!("CARGO_MANIFEST_DIR"), "/../hcsmith-py/tests/python/test_bmesh_native.py");
    let dir = tempfile_dir("hcsmith_py_bmesh_native");
    let out = bin().args(["py", "--venv", "/nonexistent-hcsmith-venv", script, "--", dir.to_str().unwrap()]).env_remove("HCSMITH_VENV").output().unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    let _ = std::fs::remove_dir_all(&dir);
    assert!(out.status.success(), "{stdout}\n{stderr}");
    assert!(stdout.contains(" 0 failed"), "{stdout}");
}

#[test]
fn python_primitive_unit_buffer_tests_pass() {
    // M7.2: hcsmith.ops.mesh.primitive_*_add, Scene.unit_settings, the mathutils buffer protocol.
    let script = concat!(env!("CARGO_MANIFEST_DIR"), "/../hcsmith-py/tests/python/test_primitives_units.py");
    let out = bin().args(["py", "--venv", "/nonexistent-hcsmith-venv", script]).env_remove("HCSMITH_VENV").output().unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{stdout}\n{stderr}");
    assert!(stdout.contains(" 0 failed"), "{stdout}");
}
