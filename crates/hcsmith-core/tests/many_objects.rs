//! Ops on many objects read the world matrices and the mesh user counts once for all objects. The
//! result must be byte-identical to one op for each object in selection order (each such op reads the
//! scene fresh), also with shared meshes and with a parent and its child in the same selection.

use glam::Vec3;
use hcsmith_core::mesh::{Attribute, MeshData, default_format, default_row};
use hcsmith_core::ops::{Ctx, RunOptions, run_one};
use serde_json::{Value, json};

fn setup(ctx: &mut Ctx) {
    let reg = hcsmith_core::registry();
    let ro = RunOptions::default();
    let ops = [
        json!({"op": "material", "name": "m0", "base_color": [0.8, 0.1, 0.1, 1]}),
        json!({"op": "box", "name": "A", "size_m": [1, 1, 1], "center_m": [0.5, -0.25, 1]}),
        json!({"op": "box", "name": "B", "size_m": [1, 2, 1], "center_m": [3, 0, 0], "material": "m0"}),
        json!({"op": "box", "name": "C", "size_m": [0.5, 0.5, 2], "center_m": [-2, 1, 0]}),
        json!({"op": "sphere", "name": "D", "radius_m": 0.4, "center_m": [0, 3, 0.5]}),
    ];
    for (i, op) in ops.iter().enumerate() {
        let l = run_one(&reg, ctx, i, op, &ro);
        assert_eq!(l["ok"], json!(true), "{l}");
    }
    // C shares the mesh of A; B is a child of A (moved and turned), so a change of A moves B. D has a
    // glTF `matrix` (no TRS).
    let s = &mut ctx.scene;
    let (a, b, c, d) = (s.find_object("A").unwrap(), s.find_object("B").unwrap(), s.find_object("C").unwrap(), s.find_object("D").unwrap());
    let am = s.node_mesh(a).unwrap();
    let nodes = s.array_mut("nodes");
    nodes[d]["matrix"] = json!([1.5, 0, 0, 0, 0, 1.5, 0, 0, 0, 0, 1.5, 0, 0.1, 0.2, 0.3, 1]);
    nodes[c]["mesh"] = json!(am);
    nodes[a]["children"] = json!([b]);
    nodes[a]["translation"] = json!([0.25, 0.5, -1.0]);
    nodes[a]["rotation"] = json!([0.0, 0.38268343236508984, 0.0, 0.9238795325112867]);
    let scenes = s.array_mut("scenes");
    let roots: Vec<Value> = scenes[0]["nodes"].as_array().unwrap().iter().filter(|v| v.as_u64() != Some(b as u64)).cloned().collect();
    scenes[0]["nodes"] = Value::Array(roots);
    s.drop_unused_meshes();
}

/// The bytes that `save` writes to a .glb file.
fn glb(ctx: &Ctx) -> Vec<u8> {
    hcsmith_core::gltf::write_glb_bytes(&ctx.scene.data).unwrap()
}

/// The objects of `setup`, in selection order.
const ALL: [&str; 4] = ["A", "B", "C", "D"];

/// `op` with `objects` = all objects, against one op for each object in selection order.
fn same_as_one_by_one(op: Value) {
    same_as_one_by_one_in(op, &ALL);
}

/// `op` with `objects` = `names` (in this order), against one op for each name. The saved GLB bytes must
/// be equal, and a list result must be the list of the single results.
fn same_as_one_by_one_in(op: Value, names: &[&str]) {
    let reg = hcsmith_core::registry();
    let ro = RunOptions::default();
    let dir = std::env::temp_dir();
    let mut all = Ctx::new(&dir);
    setup(&mut all);
    let order: Vec<String> = all.scene.select_objects("*").unwrap().iter().map(|&n| all.scene.node_name(n)).collect();
    assert_eq!(order, ALL);
    let mut o = op.clone();
    o["objects"] = if names == ALL { json!("*") } else { json!(names) };
    let l = run_one(&reg, &mut all, 0, &o, &ro);
    assert_eq!(l["ok"], json!(true), "{l}");
    let all_result = l["result"].clone();
    let mut one = Ctx::new(&dir);
    setup(&mut one);
    let mut one_results = Vec::new();
    for name in names {
        let mut o = op.clone();
        o["objects"] = json!(name);
        let l = run_one(&reg, &mut one, 0, &o, &ro);
        assert_eq!(l["ok"], json!(true), "{l}");
        one_results.push(l["result"].clone());
    }
    assert!(glb(&all) == glb(&one), "op {op}: the result on all objects differs from one op for each object");
    if let Value::Array(a) = &all_result {
        let joined: Vec<Value> = one_results.iter().flat_map(|r| r.as_array().cloned().unwrap_or_default()).collect();
        assert_eq!(*a, joined, "op {op}: result list");
    }
}

#[test]
fn transform_geometry_center_pivot() {
    same_as_one_by_one(json!({"op": "transform", "move_m": [0.1, -0.2, 0.3], "rot_deg": [10, 20, 30], "scale": [1.1, 0.9, 1.2]}));
}

#[test]
fn transform_node_with_parent_and_child() {
    let op = json!({"op": "transform", "apply": "node", "move_m": [0.1, -0.2, 0.3], "rot_deg": [10, 20, 30], "scale": [1.1, 0.9, 1.2]});
    same_as_one_by_one(op.clone());
    // The child B before its parent A, then a leaf after A; a leaf whose parent is not selected.
    same_as_one_by_one_in(op.clone(), &["B", "A", "C"]);
    same_as_one_by_one_in(op.clone(), &["B", "D"]);
    let mut origin = op;
    origin["pivot"] = json!("origin");
    same_as_one_by_one(origin);
}

#[test]
fn material_assign() {
    same_as_one_by_one(json!({"op": "material", "name": "m0", "base_color": [0.8, 0.1, 0.1, 1]}));
}

#[test]
fn uv_unwrap_box() {
    same_as_one_by_one(json!({"op": "uv_unwrap", "method": "box", "scale_m": 0.5}));
}

#[test]
fn uv_unwrap_charts() {
    same_as_one_by_one(json!({"op": "uv_unwrap"}));
}

#[test]
fn repair_ops() {
    same_as_one_by_one(json!({"op": "weld", "dist_m": 0.001}));
    same_as_one_by_one(json!({"op": "recalc_normals", "mode": "flat"}));
    same_as_one_by_one(json!({"op": "recalc_normals"}));
    same_as_one_by_one(json!({"op": "remove_loose", "min_size_m": 0.1}));
    same_as_one_by_one(json!({"op": "fill_holes"}));
    same_as_one_by_one(json!({"op": "fix_winding"}));
    same_as_one_by_one(json!({"op": "repair", "recalc_normals": true}));
}

/// `reduce` works on all objects together: compare with the private copies of `make_mesh_unique`, made
/// one object at a time in selection order before the op (the order of the loop before the change).
#[test]
fn reduce_with_shared_mesh() {
    let reg = hcsmith_core::registry();
    let ro = RunOptions::default();
    let dir = std::env::temp_dir();
    let op = json!({"op": "reduce", "objects": "*", "ratio": 0.5});
    let mut all = Ctx::new(&dir);
    setup(&mut all);
    let l = run_one(&reg, &mut all, 0, &op, &ro);
    assert_eq!(l["ok"], json!(true), "{l}");
    let mut one = Ctx::new(&dir);
    setup(&mut one);
    for n in one.scene.select_objects("*").unwrap() {
        one.scene.make_mesh_unique(n).unwrap();
    }
    let l = run_one(&reg, &mut one, 0, &op, &ro);
    assert_eq!(l["ok"], json!(true), "{l}");
    assert!(glb(&all) == glb(&one));
}

#[test]
fn join_with_parent_and_shared_mesh() {
    // `join` reads the world matrices once; the result must use the world matrix of each object
    // (B is the child of A, C shares the mesh of A): the joined bbox is the bbox of the four objects.
    let reg = hcsmith_core::registry();
    let ro = RunOptions::default();
    let mut ctx = Ctx::new(&std::env::temp_dir());
    setup(&mut ctx);
    let bbox = |ctx: &Ctx, nodes: &[usize]| {
        let (mut lo, mut hi) = (glam::DVec3::INFINITY, glam::DVec3::NEG_INFINITY);
        for &n in nodes {
            for p in hcsmith_core::inspect::object_world_tris(&ctx.scene, n).unwrap().0 {
                (lo, hi) = (lo.min(p), hi.max(p));
            }
        }
        (lo, hi)
    };
    let before = bbox(&ctx, &ctx.scene.select_objects("*").unwrap());
    let l = run_one(&reg, &mut ctx, 0, &json!({"op": "join", "objects": "*", "name": "J"}), &ro);
    assert_eq!(l["ok"], json!(true), "{l}");
    let after = bbox(&ctx, &[ctx.scene.find_object("J").unwrap()]);
    assert!((before.0 - after.0).abs().max_element() < 1e-5 && (before.1 - after.1).abs().max_element() < 1e-5, "{before:?} {after:?}");
}

#[test]
fn bevel() {
    same_as_one_by_one(json!({"op": "bevel", "width_m": 0.05, "segments": 2}));
}

#[test]
fn mesh_user_counts_track_copies() {
    let dir = std::env::temp_dir();
    let mut ctx = Ctx::new(&dir);
    setup(&mut ctx);
    let s = &mut ctx.scene;
    let mut users = s.mesh_user_counts();
    assert_eq!(users, (0..s.meshes().len()).map(|m| s.mesh_users(m)).collect::<Vec<_>>());
    let a = s.find_object("A").unwrap();
    let m = s.make_mesh_unique_counted(a, &mut users).unwrap();
    assert_eq!(users, s.mesh_user_counts());
    assert_eq!(users[m], 1);
}

/// The attribute merge of `MeshData::append` before the change: a copy of all the data of `a` (the
/// default rows with `repeat`, which gives the same values as the old loop).
fn append_copy_reference(a: &MeshData, b: &MeshData) -> Vec<Attribute> {
    let (n_a, n_b) = (a.vertex_count(), b.vertex_count());
    let mut names: Vec<(String, usize)> = a.attrs.iter().map(|x| (x.semantic.clone(), x.comps)).collect();
    for x in &b.attrs {
        if !names.iter().any(|(s, _)| *s == x.semantic) {
            names.push((x.semantic.clone(), x.comps));
        }
    }
    let mut out = Vec::new();
    for (s, c) in names {
        let mut m = a.attr(&s).cloned().unwrap_or_else(|| {
            let (ct, norm) = b.attr(&s).map(|x| (x.component_type, x.normalized)).unwrap_or(default_format(&s));
            Attribute { semantic: s.clone(), comps: c, data: default_row(&s, c).repeat(n_a), component_type: ct, normalized: norm }
        });
        match b.attr(&s) {
            Some(o) if o.comps == m.comps => m.data.extend_from_slice(&o.data),
            _ => m.data.extend(default_row(&s, m.comps).repeat(n_b)),
        }
        out.push(m);
    }
    out
}

#[test]
fn append_moves_data_like_the_copy() {
    let tri = |z: f32| MeshData::from_positions(&[Vec3::ZERO, Vec3::X, Vec3::new(0.0, 1.0, z)], vec![0, 1, 2]);
    let mut a = tri(0.0);
    a.attrs.push(Attribute::new("TEXCOORD_0", 2, vec![0.0, 0.0, 1.0, 0.0, 0.0, 1.0]));
    // Two attributes with one semantic: both merge from the first one, as before.
    a.attrs.push(Attribute::new("TEXCOORD_0", 2, vec![9.0; 6]));
    a.attrs.push(Attribute::new("_CUSTOM", 1, vec![1.0, 2.0, 3.0]));
    let mut b = tri(1.0);
    b.attrs.push(Attribute::new("COLOR_0", 4, vec![0.5; 12]));
    b.attrs.push(Attribute::new("_CUSTOM", 2, vec![7.0; 6]));
    for (x, y) in [(a.clone(), b.clone()), (b.clone(), a.clone()), (a.clone(), a.clone())] {
        let want = append_copy_reference(&x, &y);
        let mut got = x.clone();
        got.append(&y);
        assert_eq!(got.attrs, want);
        assert_eq!(got.indices, [x.indices.clone(), y.indices.iter().map(|i| i + x.vertex_count() as u32).collect()].concat());
    }
}

/// The public `apply_zup_to_geometry(scene, node, t)` of the API before the change: same result as the
/// `transform` op with `apply` = geometry, also on a mesh that nodes share.
#[test]
fn public_apply_zup_to_geometry_keeps_its_signature_and_result() {
    let reg = hcsmith_core::registry();
    let ro = RunOptions::default();
    let dir = std::env::temp_dir();
    let (mut wrapped, mut op) = (Ctx::new(&dir), Ctx::new(&dir));
    setup(&mut wrapped);
    setup(&mut op);
    let t = hcsmith_core::builtin::zup_transform(glam::DVec3::new(0.5, -0.25, 1.0), glam::DVec3::new(10.0, 20.0, 30.0), glam::DVec3::new(1.1, 0.9, 1.2), glam::DVec3::ZERO);
    for name in ["C", "B"] {
        let n = wrapped.scene.find_object(name).unwrap();
        hcsmith_core::builtin::apply_zup_to_geometry(&mut wrapped.scene, n, t).unwrap();
        let o = json!({"op": "transform", "objects": name, "apply": "geometry", "move_m": [0.5, -0.25, 1.0], "rot_deg": [10, 20, 30], "scale": [1.1, 0.9, 1.2], "pivot": "origin"});
        let l = run_one(&reg, &mut op, 0, &o, &ro);
        assert_eq!(l["ok"], json!(true), "{l}");
    }
    assert!(glb(&wrapped) == glb(&op), "the public function differs from the transform op");
}

/// Invalid input: A and B use mesh 0 and C refers to the missing mesh 3, the next free index (the new
/// meshes of the three objects are 0, 1 and 2). A batch transform of [A, C] must give what the transforms
/// of A and then C give: A takes the new mesh 3 and C, which also refers to index 3, takes a copy of it
/// (mesh 4). The batch edit did C on mesh 3 again, in the copy of A.
#[test]
fn batch_transform_with_a_missing_mesh_matches_separate_transforms() {
    let reg = hcsmith_core::registry();
    let ro = RunOptions::default();
    let dir = std::env::temp_dir();
    let malformed = || {
        let mut ctx = Ctx::new(&dir);
        let s = &mut ctx.scene;
        for (i, name) in ["A", "B", "C"].iter().enumerate() {
            s.add_object(name, &[MeshData::from_positions(&[Vec3::new(i as f32, 0.0, 0.0), Vec3::X, Vec3::Y], vec![0, 1, 2])]).unwrap();
        }
        let (a, b, c) = (s.find_object("A").unwrap(), s.find_object("B").unwrap(), s.find_object("C").unwrap());
        let m0 = s.node_mesh(a).unwrap();
        let missing = s.meshes().len();
        assert_eq!(missing, 3);
        let nodes = s.array_mut("nodes");
        nodes[b]["mesh"] = json!(m0);
        nodes[c]["mesh"] = json!(missing);
        ctx
    };
    let run = |ctx: &mut Ctx, objects: Value| {
        let op = json!({"op": "transform", "objects": objects, "apply": "geometry", "move_m": [1, 0, 0], "pivot": "origin"});
        let l = run_one(&reg, ctx, 0, &op, &ro);
        assert_eq!(l["ok"], json!(true), "{l}");
    };
    let (mut batch, mut serial) = (malformed(), malformed());
    run(&mut batch, json!(["A", "C"]));
    run(&mut serial, json!("A"));
    run(&mut serial, json!("C"));
    let (a, c) = (batch.scene.find_object("A").unwrap(), batch.scene.find_object("C").unwrap());
    assert_eq!((batch.scene.node_mesh(a), batch.scene.node_mesh(c)), (Some(3), Some(4)));
    assert_eq!((serial.scene.node_mesh(a), serial.scene.node_mesh(c)), (Some(3), Some(4)));
    // C moves once (from the copy of mesh 3), A moves once.
    let x = |ctx: &Ctx, n: usize| ctx.scene.read_mesh(ctx.scene.node_mesh(n).unwrap()).unwrap()[0].pos(0).x;
    assert_eq!((x(&batch, a), x(&batch, c)), (x(&serial, a), x(&serial, c)));
    assert!(glb(&batch) == glb(&serial), "the batch result differs from the separate transforms");
}

/// Invalid input: a node far from any index that a copy can take (a huge mesh index) must not break
/// the edit of the valid objects, and must not set a vector size.
#[test]
fn a_huge_mesh_index_does_not_break_other_edits() {
    let reg = hcsmith_core::registry();
    let ro = RunOptions::default();
    for huge in [json!(u64::MAX), json!(1_000_000_000_000u64)] {
        let mut ctx = Ctx::new(&std::env::temp_dir());
        setup(&mut ctx);
        let s = &mut ctx.scene;
        let d = s.find_object("D").unwrap();
        s.array_mut("nodes")[d]["mesh"] = huge;
        let op = json!({"op": "transform", "objects": ["A", "C"], "apply": "geometry", "move_m": [1, 0, 0], "pivot": "origin"});
        let l = run_one(&reg, &mut ctx, 0, &op, &ro);
        assert_eq!(l["ok"], json!(true), "{l}");
        let op = json!({"op": "transform", "objects": "D", "apply": "geometry", "move_m": [1, 0, 0], "pivot": "origin"});
        let l = run_one(&reg, &mut ctx, 1, &op, &ro);
        assert_eq!(l["ok"], json!(false), "{l}");
    }
}

/// Invalid input: two nodes refer to the same missing mesh. The op returns an error and does not panic.
#[test]
fn transform_of_a_missing_mesh_is_an_error() {
    let reg = hcsmith_core::registry();
    let ro = RunOptions::default();
    let mut ctx = Ctx::new(&std::env::temp_dir());
    setup(&mut ctx);
    let s = &mut ctx.scene;
    let (a, c) = (s.find_object("A").unwrap(), s.find_object("C").unwrap());
    let missing = s.meshes().len() + 3;
    let nodes = s.array_mut("nodes");
    nodes[a]["mesh"] = json!(missing);
    nodes[c]["mesh"] = json!(missing);
    let op = json!({"op": "transform", "objects": ["A", "C"], "apply": "geometry", "move_m": [1, 0, 0], "pivot": "origin"});
    let l = run_one(&reg, &mut ctx, 0, &op, &ro);
    assert_eq!(l["ok"], json!(false), "{l}");
    assert!(l.to_string().contains("does not exist"), "{l}");
}
