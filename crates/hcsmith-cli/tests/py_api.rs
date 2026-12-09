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
