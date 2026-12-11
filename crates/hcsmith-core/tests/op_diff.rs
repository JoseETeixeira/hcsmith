//! The diff of each op line (added, changed, removed): `run_ops` uses the signatures after one op as the
//! signatures before the next op. Its lines must be equal to the lines of one `run_one` call for each op.

use hcsmith_core::ops::{Ctx, RunOptions, run_one, run_ops};
use serde_json::{Value, json};

fn script() -> Vec<Value> {
    vec![
        json!({"op": "box", "name": "A", "size_m": [1, 1, 1]}),
        json!({"op": "box", "name": "B", "size_m": [1, 2, 1], "center_m": [3, 0, 0]}),
        json!({"op": "material", "name": "m", "base_color": [0.8, 0.1, 0.1, 1], "objects": "A"}),
        json!({"op": "material", "name": "m", "base_color": [0.1, 0.8, 0.1, 1]}),
        json!({"op": "material", "name": "unused", "base_color": [0.1, 0.1, 0.8, 1]}),
        json!({"op": "transform", "objects": "B", "move_m": [0, 1, 0]}),
        json!({"op": "box", "name": "A", "size_m": [1, 1, 1]}),
        json!({"op": "box", "name": "D", "size_m": [0.5, 0.5, 0.5], "material": "m"}),
        json!({"op": "rename", "object": "B", "name": "C"}),
        json!({"op": "delete", "objects": ["A"]}),
        json!({"op": "list"}),
    ]
}

fn strip_ms(mut l: Value) -> Value {
    l.as_object_mut().unwrap().remove("ms");
    l
}

fn names(l: &Value, key: &str) -> Vec<String> {
    l.get(key)
        .and_then(|v| v.as_array())
        .map(|a| a.iter().map(|x| x.get("name").and_then(|n| n.as_str()).unwrap_or_else(|| x.as_str().unwrap()).to_string()).collect())
        .unwrap_or_default()
}

#[test]
fn run_ops_lines_equal_run_one_lines() {
    let reg = hcsmith_core::registry();
    let ro = RunOptions { stop_on_error: false, ..Default::default() };
    let dir = std::env::temp_dir();
    let mut ctx = Ctx::new(&dir);
    let mut batch = Vec::new();
    run_ops(&reg, &mut ctx, &script(), &ro, |l| batch.push(strip_ms(l.clone())));
    let mut ctx = Ctx::new(&dir);
    let single: Vec<Value> = script().iter().enumerate().map(|(i, op)| strip_ms(run_one(&reg, &mut ctx, i, op, &ro))).collect();
    assert_eq!(batch, single);

    let l = &batch;
    assert_eq!(names(&l[0], "added"), ["A"]);
    assert_eq!(names(&l[1], "added"), ["B"]);
    // Material assignment changes the mesh of A; a change of the material JSON changes A (its user) only.
    assert_eq!(names(&l[2], "changed"), ["A"]);
    assert_eq!(names(&l[3], "changed"), ["A"]);
    assert!(l[4].get("changed").is_none() && l[4].get("added").is_none(), "{}", l[4]);
    assert_eq!(names(&l[5], "changed"), ["B"]);
    // A failed op (name in use), then the next op: the diff starts from the scene again.
    assert_eq!(l[6]["ok"], json!(false));
    assert_eq!(names(&l[7], "added"), ["D"]);
    assert!(l[7].get("changed").is_none(), "{}", l[7]);
    assert_eq!(names(&l[8], "removed"), ["B"]);
    assert_eq!(names(&l[8], "added"), ["C"]);
    assert_eq!(names(&l[9], "removed"), ["A"]);
    assert!(l[10].get("changed").is_none() && l[10].get("added").is_none(), "{}", l[10]);
    let listed: Vec<&str> = l[10]["result"]["objects"].as_array().unwrap().iter().map(|o| o["name"].as_str().unwrap()).collect();
    assert_eq!(listed, ["C", "D"]);
}

/// Reproducer: two files with the same object, mesh, world matrix and material indices, and the
/// material lists `[1, 23]` and `[12, 3]`. The old signature joined the material JSON texts with no separator
/// ("123" for both), so the second `load` reported no change. Now the second `load` reports the object as changed.
/// Number materials are not valid glTF materials: the test needs `save` and `load` to keep them as they are.
#[test]
fn load_reports_changed_number_materials() {
    let reg = hcsmith_core::registry();
    let ro = RunOptions { stop_on_error: false, ..Default::default() };
    let dir = &std::path::PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("hcsmith-op-diff-{}", std::process::id()));
    std::fs::create_dir_all(dir).unwrap();
    let name = "Boîte|\"雪\"\\";
    let mut ctx = Ctx::new(dir);
    assert_eq!(run_one(&reg, &mut ctx, 0, &json!({"op": "box", "name": name, "size_m": [1, 1, 1]}), &ro)["ok"], json!(true));
    let mesh = ctx.scene.node_mesh(ctx.scene.find_object(name).unwrap()).unwrap();
    let prims = ctx.scene.doc_mut()["meshes"][mesh]["primitives"].as_array_mut().unwrap();
    prims[0]["material"] = json!(0);
    let mut second = prims[0].clone();
    second["material"] = json!(1);
    prims.push(second);
    for (file, mats) in [("numbers-a.glb", json!([1, 23])), ("numbers-b.glb", json!([12, 3]))] {
        ctx.scene.doc_mut()["materials"] = mats;
        ctx.scene.save(&dir.join(file)).unwrap();
    }
    let ops = [json!({"op": "load", "path": "numbers-a.glb"}), json!({"op": "load", "path": "numbers-b.glb"})];
    let mut ctx = Ctx::new(dir);
    let mut l = Vec::new();
    run_ops(&reg, &mut ctx, &ops, &ro, |x| l.push(strip_ms(x.clone())));
    assert!(l.iter().all(|x| x["ok"] == json!(true)), "{l:?}");
    assert_eq!(ctx.scene.materials(), [json!(12), json!(3)]);
    assert_eq!(names(&l[1], "changed"), [name]);
    assert!(l[1].get("added").is_none() && l[1].get("removed").is_none(), "{}", l[1]);
}

/// A failed op can change the scene before it fails: `material` updates the material, then fails on the object
/// selection. The next op compares with the changed scene, in `run_ops` and in `run_one`.
#[test]
fn diff_after_a_failed_op_that_changed_the_scene() {
    let reg = hcsmith_core::registry();
    let ro = RunOptions { stop_on_error: false, ..Default::default() };
    let ops = [
        json!({"op": "box", "name": "A", "size_m": [1, 1, 1]}),
        json!({"op": "material", "name": "m", "objects": "A", "base_color": [0.8, 0.1, 0.1, 1]}),
        json!({"op": "material", "name": "m", "objects": "missing", "base_color": [0.1, 0.8, 0.1, 1]}),
        json!({"op": "list"}),
        json!({"op": "material", "name": "m", "base_color": [0.1, 0.8, 0.1, 1]}),
        json!({"op": "material", "name": "m", "base_color": [0.1, 0.1, 0.8, 1]}),
        json!({"op": "list"}),
    ];
    let dir = std::env::temp_dir();
    let mut ctx = Ctx::new(&dir);
    let mut batch = Vec::new();
    run_ops(&reg, &mut ctx, &ops, &ro, |x| batch.push(strip_ms(x.clone())));
    let mut ctx = Ctx::new(&dir);
    let mut single = Vec::new();
    let mut mats = Vec::new();
    for (i, op) in ops.iter().enumerate() {
        single.push(strip_ms(run_one(&reg, &mut ctx, i, op, &ro)));
        mats.push(ctx.scene.materials().to_vec());
    }
    assert_eq!(batch, single);

    let ok: Vec<Value> = batch.iter().map(|x| x["ok"].clone()).collect();
    assert_eq!(ok, [true, true, false, true, true, true, true].map(Value::Bool), "{batch:?}");
    // The failed op changed the material.
    assert_ne!(mats[2], mats[1]);
    assert!(batch[3].get("changed").is_none(), "{}", batch[3]);
    // The same colour again: the scene before this op already has it.
    assert!(batch[4].get("changed").is_none(), "{}", batch[4]);
    assert_eq!(names(&batch[5], "changed"), ["A"]);
    assert!(batch[6].get("changed").is_none(), "{}", batch[6]);
}
