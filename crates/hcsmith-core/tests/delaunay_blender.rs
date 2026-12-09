//! Differential test of `hcsmith_core::delaunay::delaunay_2d_cdt` against Blender 5.2
//! `mathutils.geometry.delaunay_2d_cdt` (`blender -b`).
//!
//! - `fixture`: runs the cases in `tests/data/delaunay_blender.json` (inputs and the Blender
//!   outputs, made with the M1 lane D scripts `gen_cases.py`, `blender_cdt.py`).
//! - `gate` (ignored): reads `HCSMITH_CDT_CASES` (cases JSON) and `HCSMITH_CDT_BLENDER` (JSON lines
//!   from `blender_cdt.py`) and compares all cases. `HCSMITH_CDT_REPORT` names a report file.
//!
//! Equal output means: the same vertices (f32, |difference| <= 1e-9), and the same edges, faces,
//! orig verts, orig edges and orig faces in the same order.

use hcsmith_core::delaunay::{Delaunay2dCdtOutput, delaunay_2d_cdt};
use serde_json::Value;
use std::collections::BTreeMap;

fn ints(v: &Value) -> Vec<i64> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_i64().unwrap())
        .collect()
}

fn run_case(c: &Value) -> Delaunay2dCdtOutput {
    let verts: Vec<[f32; 2]> = c["verts"]
        .as_array()
        .unwrap()
        .iter()
        .map(|p| [p[0].as_f64().unwrap() as f32, p[1].as_f64().unwrap() as f32])
        .collect();
    let edges: Vec<(i32, i32)> = c["edges"]
        .as_array()
        .unwrap()
        .iter()
        .map(|e| (e[0].as_i64().unwrap() as i32, e[1].as_i64().unwrap() as i32))
        .collect();
    let faces: Vec<Vec<i32>> = c["faces"]
        .as_array()
        .unwrap()
        .iter()
        .map(|f| ints(f).iter().map(|&x| x as i32).collect())
        .collect();
    delaunay_2d_cdt(
        &verts,
        &edges,
        &faces,
        c["output_type"].as_i64().unwrap() as i32,
        c["epsilon"].as_f64().unwrap() as f32,
        c["need_ids"].as_bool().unwrap(),
    )
}

/// Compare one case. Returns None if equal, else a short description of the first difference.
fn compare(ours: &Delaunay2dCdtOutput, res: &Value) -> Option<String> {
    let r = res.as_array().unwrap();
    let bv = r[0].as_array().unwrap();
    if bv.len() != ours.vert_coords.len() {
        return Some(format!(
            "vert count {} != blender {}",
            ours.vert_coords.len(),
            bv.len()
        ));
    }
    for (i, p) in bv.iter().enumerate() {
        for k in 0..2 {
            let b = p[k].as_f64().unwrap();
            let o = ours.vert_coords[i][k] as f64;
            if !((o - b).abs() <= 1e-9 || (o.is_nan() && b.is_nan())) {
                return Some(format!("vert {i}[{k}] {o} != blender {b}"));
            }
        }
    }
    let be: Vec<(i32, i32)> = r[1]
        .as_array()
        .unwrap()
        .iter()
        .map(|e| (e[0].as_i64().unwrap() as i32, e[1].as_i64().unwrap() as i32))
        .collect();
    if be != ours.edges {
        return Some(format!(
            "edges differ ({} vs blender {})",
            ours.edges.len(),
            be.len()
        ));
    }
    let lists = |v: &Value| -> Vec<Vec<i64>> { v.as_array().unwrap().iter().map(ints).collect() };
    let to64 = |v: &Vec<Vec<i32>>| -> Vec<Vec<i64>> {
        v.iter()
            .map(|l| l.iter().map(|&x| x as i64).collect())
            .collect()
    };
    let to64u = |v: &Vec<Vec<u32>>| -> Vec<Vec<i64>> {
        v.iter()
            .map(|l| l.iter().map(|&x| x as i64).collect())
            .collect()
    };
    if lists(&r[2]) != to64(&ours.faces) {
        return Some(format!(
            "faces differ ({} vs blender {})",
            ours.faces.len(),
            r[2].as_array().unwrap().len()
        ));
    }
    if lists(&r[3]) != to64u(&ours.orig_verts) {
        return Some("orig verts differ".into());
    }
    if lists(&r[4]) != to64u(&ours.orig_edges) {
        return Some("orig edges differ".into());
    }
    if lists(&r[5]) != to64u(&ours.orig_faces) {
        return Some("orig faces differ".into());
    }
    None
}

struct Summary {
    total: usize,
    equal: usize,
    blender_error: usize,
    blender_crash: usize,
    by_type: BTreeMap<i64, (usize, usize)>,
    by_ids: BTreeMap<bool, (usize, usize)>,
    failures: Vec<String>,
}

fn run_all(cases: &[Value], blender: &BTreeMap<i64, Value>) -> Summary {
    let mut s = Summary {
        total: 0,
        equal: 0,
        blender_error: 0,
        blender_crash: 0,
        by_type: BTreeMap::new(),
        by_ids: BTreeMap::new(),
        failures: Vec::new(),
    };
    for c in cases {
        let id = c["id"].as_i64().unwrap();
        let Some(b) = blender.get(&id) else {
            s.blender_crash += 1;
            continue;
        };
        if b.get("error").is_some() {
            s.blender_error += 1;
            continue;
        }
        s.total += 1;
        let ot = c["output_type"].as_i64().unwrap();
        let ni = c["need_ids"].as_bool().unwrap();
        let ours = std::panic::catch_unwind(|| run_case(c));
        let diff = match ours {
            Ok(o) => compare(&o, &b["res"]),
            Err(_) => Some("hcsmith panic".into()),
        };
        let t = s.by_type.entry(ot).or_insert((0, 0));
        t.0 += 1;
        let n = s.by_ids.entry(ni).or_insert((0, 0));
        n.0 += 1;
        match diff {
            None => {
                s.equal += 1;
                t.1 += 1;
                n.1 += 1;
            }
            Some(d) => s.failures.push(format!(
                "case {id} ({}, type {ot}, need_ids {ni}): {d}",
                c["fam"]
            )),
        }
    }
    s
}

fn report(s: &Summary) -> String {
    let mut out = String::new();
    out += &format!(
        "cases compared: {}\nequal: {}\ndifferent: {}\nblender python errors (skipped): {}\nblender crashes (skipped): {}\n",
        s.total,
        s.equal,
        s.total - s.equal,
        s.blender_error,
        s.blender_crash
    );
    out += "by output_type (equal/total):\n";
    for (t, (n, e)) in &s.by_type {
        out += &format!("  {t}: {e}/{n}\n");
    }
    out += "by need_ids (equal/total):\n";
    for (t, (n, e)) in &s.by_ids {
        out += &format!("  {t}: {e}/{n}\n");
    }
    for f in s.failures.iter().take(50) {
        out += &format!("FAIL {f}\n");
    }
    out
}

fn load_blender_lines(text: &str) -> BTreeMap<i64, Value> {
    let mut m = BTreeMap::new();
    for line in text.lines() {
        let v: Value = serde_json::from_str(line).unwrap();
        if v.get("start").is_some() {
            continue;
        }
        m.insert(v["id"].as_i64().unwrap(), v);
    }
    m
}

#[test]
fn fixture() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/delaunay_blender.json"
    );
    let data: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let cases = data["cases"].as_array().unwrap();
    let mut blender = BTreeMap::new();
    for b in data["blender"].as_array().unwrap() {
        blender.insert(b["id"].as_i64().unwrap(), b.clone());
    }
    let s = run_all(cases, &blender);
    let r = report(&s);
    println!("{r}");
    assert!(s.total >= 100, "{r}");
    assert_eq!(s.equal, s.total, "{r}");
}

#[test]
#[ignore]
fn gate() {
    let cases_path = std::env::var("HCSMITH_CDT_CASES").expect("HCSMITH_CDT_CASES");
    let blender_path = std::env::var("HCSMITH_CDT_BLENDER").expect("HCSMITH_CDT_BLENDER");
    let cases: Vec<Value> =
        serde_json::from_str(&std::fs::read_to_string(cases_path).unwrap()).unwrap();
    let blender = load_blender_lines(&std::fs::read_to_string(blender_path).unwrap());
    let t0 = std::time::Instant::now();
    let s = run_all(&cases, &blender);
    let r = format!(
        "{}hcsmith time (all cases, debug-opt build): {:.3} s\n",
        report(&s),
        t0.elapsed().as_secs_f64()
    );
    println!("{r}");
    if let Ok(p) = std::env::var("HCSMITH_CDT_REPORT") {
        std::fs::write(p, &r).unwrap();
    }
    assert_eq!(s.equal, s.total, "{r}");
}
