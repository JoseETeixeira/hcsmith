//! Assemblies of parts that must become one solid: tube, cylinder from_m/to_m, radial array with a
//! plane, extend, check, boolean contact fix and cut history. Values are neutral (no bench task values).

use hcsmith_core::ops::{Ctx, RunOptions, run_ops};
use hcsmith_core::registry;
use serde_json::{Value, json};
use std::path::PathBuf;

fn out_dir() -> PathBuf {
    let d = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("hcsmith-csg-parts");
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// Run ops; return (all ok, lines).
fn run_any(ops: Value) -> (bool, Vec<Value>) {
    let reg = registry();
    let mut ctx = Ctx::new(&out_dir());
    let mut lines = Vec::new();
    let ok = run_ops(&reg, &mut ctx, ops.as_array().unwrap(), &RunOptions::default(), |l| lines.push(l.clone()));
    (ok, lines)
}

fn run(ops: Value) -> Vec<Value> {
    let (ok, lines) = run_any(ops);
    assert!(ok, "op failed: {}", lines.last().unwrap());
    lines
}

fn obj<'a>(line: &'a Value, name: &str) -> &'a Value {
    for k in ["added", "changed"] {
        if let Some(a) = line.get(k).and_then(|v| v.as_array()) {
            if let Some(o) = a.iter().find(|o| o["name"] == name) {
                return o;
            }
        }
    }
    panic!("object {name} not in line {line}");
}

fn warnings(line: &Value) -> String {
    line.get("warnings").map(|w| w.to_string()).unwrap_or_default()
}

fn f(v: &Value) -> f64 {
    v.as_f64().unwrap_or_else(|| panic!("not a number: {v}"))
}

/// A ring standing in the XZ plane (axis Y), a hub and one short strut along +X.
fn ring_hub_strut() -> Vec<Value> {
    vec![
        json!({"op":"tube","name":"ring","outer_radius_m":0.3,"inner_radius_m":0.26,"depth_m":0.05,"axis":"Y","center_m":[0,0,0.3]}),
        json!({"op":"cylinder","name":"hub","radius_m":0.05,"depth_m":0.1,"axis":"Y","center_m":[0,0,0.3]}),
        json!({"op":"cylinder","name":"strut","radius_m":0.012,"from_m":[0,0,0.3],"to_m":[0.15,0,0.3]}),
    ]
}

#[test]
fn tube_is_a_watertight_ring_with_one_hole() {
    let l = run(json!([{"op":"tube","name":"t","outer_radius_m":0.3,"inner_radius_m":0.2,"depth_m":0.1,"axis":"X","segments":64}]));
    let t = obj(&l[0], "t");
    assert_eq!(t["watertight"], true);
    assert_eq!(t["genus"], 1);
    assert_eq!(t["shells"], 1);
    let s = &t["size_m"];
    assert!((f(&s[0]) - 0.1).abs() < 1e-4 && (f(&s[1]) - 0.6).abs() < 1e-4 && (f(&s[2]) - 0.6).abs() < 1e-4, "{s}");
    // 64-gon annulus area = 0.5 * 64 * sin(2 pi / 64) * (R^2 - r^2).
    let area = 0.5 * 64.0 * (2.0 * std::f64::consts::PI / 64.0).sin() * (0.09 - 0.04);
    assert!((f(&t["volume_m3"]) - area * 0.1).abs() < 1e-5, "{}", t["volume_m3"]);
    let (ok, l) = run_any(json!([{"op":"tube","name":"t","outer_radius_m":0.2,"inner_radius_m":0.3,"depth_m":0.1}]));
    assert!(!ok && l[0]["error"].as_str().unwrap().contains("smaller than outer_radius_m"));
}

#[test]
fn cylinder_from_to_any_direction() {
    let l = run(json!([{"op":"cylinder","name":"c","radius_m":0.01,"from_m":[0.1,0.2,0.3],"to_m":[0.1,0.5,0.7],"segments":16}]));
    let c = obj(&l[0], "c");
    assert_eq!(c["watertight"], true);
    let v = f(&c["volume_m3"]);
    let area = 0.5 * 16.0 * (2.0 * std::f64::consts::PI / 16.0).sin() * 1e-4;
    assert!((v - area * 0.5).abs() < 1e-7, "volume {v}");
    // The end centres are the given points: the bbox along Y spans 0.2 .. 0.5 plus the end disc.
    assert!(f(&c["bbox_min_m"][1]) < 0.2 && f(&c["bbox_min_m"][1]) > 0.19);
    let (ok, l) = run_any(json!([{"op":"cylinder","name":"c","radius_m":0.01,"from_m":[0,0,0],"to_m":[0,0,1],"depth_m":1}]));
    assert!(!ok && l[0]["error"].as_str().unwrap().contains("not both"));
    let (ok, l) = run_any(json!([{"op":"cylinder","name":"c","radius_m":0.01,"from_m":[0,0,0]}]));
    assert!(!ok && l[0]["error"].as_str().unwrap().contains("go together"));
    let (ok, _) = run_any(json!([{"op":"cylinder","name":"c","radius_m":0.01}]));
    assert!(!ok);
}

#[test]
fn radial_array_plane_reports_reach_and_unites_copies() {
    let mut ops = ring_hub_strut();
    ops.push(json!({"op":"array","object":"strut","count":6,"mode":"radial","plane":"XZ","center_m":[0,0,0.3]}));
    let l = run(json!(ops));
    let r = &l[3]["result"];
    assert_eq!(r["axis"], "Y");
    assert!((f(&r["radius_m"][1]) - 0.15).abs() < 0.001, "{r}");
    let s = obj(&l[3], "strut");
    assert_eq!(r["united"], true);
    assert_eq!(s["watertight"], true, "copies through the centre must be one clean solid: {s}");
    assert_eq!(s["shells"], 1);
    // plane and a different axis: error.
    let (ok, l) = run_any(json!([ops[2].clone(), {"op":"array","object":"strut","count":3,"mode":"radial","plane":"XZ","axis":"Z"}]));
    assert!(!ok && l[1]["error"].as_str().unwrap().contains("Give one of them"));
    // A part along the rotation axis gets a warning.
    let l = run(json!([{"op":"cylinder","name":"p","radius_m":0.01,"from_m":[0,-0.2,0],"to_m":[0,0.2,0]},
                       {"op":"array","object":"p","count":4,"mode":"radial","plane":"XZ"}]));
    assert!(warnings(&l[1]).contains("stay parallel"), "{}", l[1]);
}

#[test]
fn extend_reaches_the_ring_then_array_and_union_give_one_solid() {
    let mut ops = ring_hub_strut();
    ops.push(json!({"op":"check"}));
    ops.push(json!({"op":"extend","object":"strut","to":"ring","direction":"+X","overlap_m":0.02}));
    ops.push(json!({"op":"array","object":"strut","count":6,"mode":"radial","plane":"XZ","center_m":[0,0,0.3]}));
    ops.push(json!({"op":"check"}));
    ops.push(json!({"op":"boolean","target":"ring","cutters":["hub","strut"],"mode":"union"}));
    ops.push(json!({"op":"save","path":"ring_struts.glb"}));
    let l = run(json!(ops));
    // Before: the ring is a separate group, 0.26 - 0.15 = 0.11 m away.
    let c = &l[3]["result"];
    assert_eq!(c["summary"]["groups"], 2, "{c}");
    let gap = f(&c["group_gaps"][0]["distance_m"]);
    assert!((gap - 0.11).abs() < 0.003, "gap {gap}");
    assert!(warnings(&l[3]).contains("2 groups"));
    // Extend: the end goes 0.02 m past the inner surface of the 64-gon... (32-gon: r = 0.26 on a corner).
    let e = &l[4]["result"]["shells"][0];
    let end_x = f(&e["end_center_m"][0]);
    assert!((end_x - 0.28).abs() < 1e-3, "{e}");
    assert!((f(&e["shift_m"]) - 0.13).abs() < 1e-3, "{e}");
    // After: one group, the union is one watertight shell with 6 through holes plus the ring hole... minus 1.
    assert_eq!(l[6]["result"]["summary"]["groups"], 1, "{}", l[6]);
    let b = &l[7]["result"];
    assert_eq!(b["shells"], json!([1, 1]));
    assert_eq!(b["genus"], json!([1, 6]), "{b}");
    assert_eq!(obj(&l[7], "ring")["watertight"], true);
}

#[test]
fn extend_outward_needs_separate_shells_and_moves_back_a_long_part() {
    // A part already through the ring: extend moves its end back to overlap_m inside the ring.
    let l = run(json!([
        {"op":"tube","name":"ring","outer_radius_m":0.3,"inner_radius_m":0.26,"depth_m":0.05,"axis":"Y"},
        {"op":"cylinder","name":"s","radius_m":0.01,"from_m":[0,0,0],"to_m":[0.4,0,0]},
        {"op":"extend","object":"s","to":"ring","direction":"+X","overlap_m":0.01}
    ]));
    let e = &l[2]["result"]["shells"][0];
    assert!(f(&e["shift_m"]) < 0.0 && (f(&e["end_center_m"][0]) - 0.29).abs() < 2e-3, "{e}");
    // Two separate parts, outward from the centre: each moves along its own direction.
    let l = run(json!([
        {"op":"tube","name":"ring","outer_radius_m":0.3,"inner_radius_m":0.26,"depth_m":0.05,"axis":"Y"},
        {"op":"cylinder","name":"a","radius_m":0.01,"from_m":[0.05,0,0],"to_m":[0.1,0,0]},
        {"op":"cylinder","name":"b","radius_m":0.01,"from_m":[0,0,0.05],"to_m":[0,0,0.12]},
        {"op":"join","objects":["a","b"],"name":"ab"},
        {"op":"extend","object":"ab","to":"ring","direction":"outward","center_m":[0,0,0],"overlap_m":0.01}
    ]));
    let sh = l[4]["result"]["shells"].as_array().unwrap();
    assert_eq!(sh.len(), 2);
    for s in sh {
        let c = &s["end_center_m"];
        let r = (f(&c[0]).powi(2) + f(&c[2]).powi(2)).sqrt();
        assert!((r - 0.27).abs() < 2e-3, "{s}");
    }
    // A star joined at the centre is one shell: outward names the fix.
    let (ok, l) = run_any(json!([
        {"op":"tube","name":"ring","outer_radius_m":0.3,"inner_radius_m":0.26,"depth_m":0.05,"axis":"Y"},
        {"op":"cylinder","name":"s","radius_m":0.01,"from_m":[0,0,0],"to_m":[0.1,0,0]},
        {"op":"array","object":"s","count":4,"mode":"radial","plane":"XZ"},
        {"op":"extend","object":"s","to":"ring","direction":"outward","center_m":[0,0,0]}
    ]));
    assert!(!ok && l[3]["error"].as_str().unwrap().contains("Extend one part first"), "{}", l[3]);
    // No target on the line: error.
    let (ok, l) = run_any(json!([
        {"op":"box","name":"floor","min_m":[-1,-1,-0.1],"max_m":[1,1,0]},
        {"op":"cylinder","name":"leg","radius_m":0.02,"from_m":[0,0,0.5],"to_m":[0,0,0.2]},
        {"op":"extend","object":"leg","to":"floor","direction":"+Z"}
    ]));
    assert!(!ok && l[2]["error"].as_str().unwrap().contains("does not meet"), "{}", l[2]);
}

#[test]
fn boolean_fixes_near_tangent_contact() {
    // Struts that end exactly on the outer surface of the ring (corner vertices of the 32-gon).
    let ops = |contact: &str| {
        json!([
            {"op":"tube","name":"ring","outer_radius_m":0.3,"inner_radius_m":0.26,"depth_m":0.05,"axis":"Y"},
            {"op":"cylinder","name":"s","radius_m":0.012,"from_m":[0,0,0],"to_m":[0.3,0,0]},
            {"op":"array","object":"s","count":4,"mode":"radial","plane":"XZ"},
            {"op":"boolean","target":"ring","cutters":"s","mode":"union","contact":contact}
        ])
    };
    let l = run(ops("fix"));
    let b = &l[3];
    assert_eq!(obj(b, "ring")["watertight"], true, "{b}");
    assert!(b["result"]["contacts"][0]["cutter_vertices"].as_u64().unwrap() > 0, "{b}");
    assert_eq!(b["result"]["genus"], json!([1, 4]));
    let l = run(ops("warn"));
    assert!(warnings(&l[3]).contains("near-tangent contact"), "{}", l[3]);
}

#[test]
fn union_after_cut_warns_and_reapply_cuts_restores_the_cut() {
    let base = |reapply: bool| {
        json!([
            {"op":"cylinder","name":"post","radius_m":0.2,"depth_m":0.6,"center_m":[0,0,0.5]},
            {"op":"cylinder","name":"bore","radius_m":0.1,"depth_m":0.7,"center_m":[0,0,0.45]},
            {"op":"boolean","target":"post","cutters":"bore"},
            {"op":"box","name":"base","min_m":[-0.3,-0.3,0],"max_m":[0.3,0.3,0.25]},
            {"op":"boolean","target":"post","cutters":"base","mode":"union","reapply_cuts":reapply}
        ])
    };
    let l = run(base(false));
    let b = &l[4];
    assert!(warnings(b).contains("fills") && warnings(b).contains("'bore'"), "{b}");
    assert!(f(&b["result"]["filled_cuts"][0]["volume_m3"]) > 0.001);
    let filled = f(&b["result"]["volume_m3"][1]);
    let l = run(base(true));
    let again = f(&l[4]["result"]["volume_m3"][1]);
    // Unions first, then the cut: the same solid.
    let l = run(json!([
        {"op":"cylinder","name":"post","radius_m":0.2,"depth_m":0.6,"center_m":[0,0,0.5]},
        {"op":"box","name":"base","min_m":[-0.3,-0.3,0],"max_m":[0.3,0.3,0.25]},
        {"op":"boolean","target":"post","cutters":"base","mode":"union"},
        {"op":"cylinder","name":"bore","radius_m":0.1,"depth_m":0.7,"center_m":[0,0,0.45]},
        {"op":"boolean","target":"post","cutters":"bore"}
    ]));
    let right = f(&l[4]["result"]["volume_m3"][1]);
    assert!((again - right).abs() < 2e-4, "reapply {again} vs unions-first {right}");
    assert!(filled > right + 0.001, "filled {filled} right {right}");
    // An op other than boolean on the object clears the history (no stale warning).
    let l = run(json!([
        {"op":"cylinder","name":"post","radius_m":0.2,"depth_m":0.6,"center_m":[0,0,0.5]},
        {"op":"cylinder","name":"bore","radius_m":0.1,"depth_m":0.7,"center_m":[0,0,0.45]},
        {"op":"boolean","target":"post","cutters":"bore"},
        {"op":"transform","objects":"post","move_m":[2,0,0]},
        {"op":"box","name":"base","min_m":[1.7,-0.3,0],"max_m":[2.3,0.3,0.25]},
        {"op":"boolean","target":"post","cutters":"base","mode":"union"}
    ]));
    assert!(!warnings(&l[5]).contains("fills"), "{}", l[5]);
}

#[test]
fn check_reports_touch_gap_and_inside() {
    let l = run(json!([
        {"op":"box","name":"a","min_m":[0,0,0],"max_m":[1,1,1]},
        {"op":"box","name":"b","min_m":[1,0,0],"max_m":[2,1,1]},
        {"op":"box","name":"c","min_m":[2.03,0,0],"max_m":[3,1,1]},
        {"op":"box","name":"d","min_m":[0.4,0.4,0.4],"max_m":[0.6,0.6,0.6]},
        {"op":"check"}
    ]));
    let r = &l[4]["result"];
    let state = |x: &str, y: &str| -> String {
        r["contacts"].as_array().unwrap().iter().find(|c| (c["a"] == x && c["b"] == y) || (c["a"] == y && c["b"] == x)).map(|c| c["state"].as_str().unwrap().to_string()).unwrap_or_default()
    };
    assert_eq!(state("a", "b"), "touch");
    assert_eq!(state("b", "c"), "gap");
    assert_eq!(state("a", "d"), "d inside a");
    assert_eq!(r["summary"]["groups"], 2, "{r}");
    assert!(warnings(&l[4]).contains("only touch"));
}
