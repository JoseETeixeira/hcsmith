//! Lane MS-B, B2 step 1: the gate of the generic `delaunay_2d` port
//! (`hcsmith_core::modstack::boolean::cdt`), see the lane MS-B gate (D1 to D3).
//!
//! - `d1_f64_against_mathutils`: the `f64` instance against Blender
//!   `mathutils.geometry.delaunay_2d_cdt` (fixture `tests/data/delaunay_blender.json`).
//! - `d2_d3_oracle_fixture`: the `Mpq` and `f64` instances against the GMP build of Blender
//!   `delaunay_2d.cc` (fixture `tests/data/msb_cdt_oracle.json`, a part of the D2/D3 cases).
//! - `d2_d3_oracle_gate` (ignored): all D2/D3 cases. `HCSMITH_MSB_CDT_CASES` names the case text
//!   file (`gen_cdt_cases.py`), `HCSMITH_MSB_CDT_ORACLE` the oracle JSON lines (`cdt_oracle`),
//!   `HCSMITH_MSB_CDT_REPORT` an optional report file.

use hcsmith_core::modstack::boolean::cdt::{CdtInput, CdtResult, delaunay_2d_calc};
use hcsmith_core::modstack::boolean::exact::{Mpq, mpq_from_f64, mpq_get_d};
use serde_json::Value;
use std::collections::BTreeMap;

struct Case {
    id: i64,
    output_type: i32,
    need_ids: bool,
    vert: Vec<[f64; 2]>,
    edge: Vec<(i32, i32)>,
    face: Vec<Vec<i32>>,
}

fn parse_cases(text: &str) -> Vec<Case> {
    let mut it = text.split_ascii_whitespace();
    let mut cases = Vec::new();
    while let Some(tag) = it.next() {
        assert_eq!(tag, "C");
        let mut num = || it.next().unwrap().parse::<i64>().unwrap();
        let (id, ot, ni, nv, ne, nf) = (num(), num(), num(), num(), num(), num());
        let mut vert = Vec::new();
        for _ in 0..nv {
            let x: f64 = it.next().unwrap().parse().unwrap();
            let y: f64 = it.next().unwrap().parse().unwrap();
            vert.push([x, y]);
        }
        let mut edge = Vec::new();
        for _ in 0..ne {
            let a: i32 = it.next().unwrap().parse().unwrap();
            let b: i32 = it.next().unwrap().parse().unwrap();
            edge.push((a, b));
        }
        let mut face = Vec::new();
        for _ in 0..nf {
            let k: usize = it.next().unwrap().parse().unwrap();
            face.push(
                (0..k)
                    .map(|_| it.next().unwrap().parse::<i32>().unwrap())
                    .collect(),
            );
        }
        cases.push(Case {
            id,
            output_type: ot as i32,
            need_ids: ni != 0,
            vert,
            edge,
            face,
        });
    }
    cases
}

fn run<T: hcsmith_core::modstack::boolean::exact::CdtNum>(
    c: &Case,
    conv: impl Fn(f64) -> T,
    zero: T,
) -> CdtResult<T> {
    let input = CdtInput {
        vert: c.vert.iter().map(|p| [conv(p[0]), conv(p[1])]).collect(),
        edge: c.edge.clone(),
        face: c.face.clone(),
        epsilon: zero,
        need_ids: c.need_ids,
    };
    delaunay_2d_calc(&input, c.output_type)
}

fn ints(v: &Value) -> Vec<i64> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_i64().unwrap())
        .collect()
}

fn lists(v: &Value) -> Vec<Vec<i64>> {
    v.as_array().unwrap().iter().map(ints).collect()
}

/// Compare the lists of one result with the oracle line. `vert_eq(i, k, oracle_string)`.
fn compare_lists<T: hcsmith_core::modstack::boolean::exact::CdtNum>(
    r: &CdtResult<T>,
    o: &Value,
    vert_eq: impl Fn(usize, usize, &str) -> bool,
) -> Option<String> {
    let ov = o["vert"].as_array().unwrap();
    if ov.len() != r.vert.len() {
        return Some(format!(
            "vert count {} != oracle {}",
            r.vert.len(),
            ov.len()
        ));
    }
    for (i, p) in ov.iter().enumerate() {
        for k in 0..2 {
            if !vert_eq(i, k, p[k].as_str().unwrap()) {
                return Some(format!("vert {i}[{k}] differs (oracle {})", p[k]));
            }
        }
    }
    let oe: Vec<(i32, i32)> = o["edge"]
        .as_array()
        .unwrap()
        .iter()
        .map(|e| (e[0].as_i64().unwrap() as i32, e[1].as_i64().unwrap() as i32))
        .collect();
    if oe != r.edge {
        return Some(format!(
            "edges differ ({} vs oracle {})",
            r.edge.len(),
            oe.len()
        ));
    }
    let f64l = |v: &Vec<Vec<i32>>| -> Vec<Vec<i64>> {
        v.iter()
            .map(|l| l.iter().map(|&x| x as i64).collect())
            .collect()
    };
    let u64l = |v: &Vec<Vec<u32>>| -> Vec<Vec<i64>> {
        v.iter()
            .map(|l| l.iter().map(|&x| x as i64).collect())
            .collect()
    };
    if lists(&o["face"]) != f64l(&r.face) {
        return Some(format!(
            "faces differ ({} vs oracle {})",
            r.face.len(),
            o["face"].as_array().unwrap().len()
        ));
    }
    if lists(&o["vert_orig"]) != u64l(&r.vert_orig) {
        return Some("vert_orig differs".into());
    }
    if lists(&o["edge_orig"]) != u64l(&r.edge_orig) {
        return Some("edge_orig differs".into());
    }
    if lists(&o["face_orig"]) != u64l(&r.face_orig) {
        return Some("face_orig differs".into());
    }
    if o["face_edge_offset"].as_u64().unwrap() != r.face_edge_offset as u64 {
        return Some("face_edge_offset differs".into());
    }
    None
}

#[derive(Default)]
struct Tally {
    total: usize,
    equal: usize,
    missing: usize,
    new_verts: usize,
    max_digits: usize,
    slowest: Vec<(f64, i64)>,
    failures: Vec<String>,
}

fn gate(cases: &[Case], oracle: &BTreeMap<(i64, String), Value>) -> (Tally, Tally, f64, f64) {
    let mut tq = Tally::default();
    let mut td = Tally::default();
    let mut sq = 0.0;
    let mut sd = 0.0;
    for c in cases {
        // Mpq instance (D2).
        match oracle.get(&(c.id, "mpq".to_string())) {
            None => tq.missing += 1,
            Some(o) => {
                tq.total += 1;
                let t0 = std::time::Instant::now();
                let r = std::panic::catch_unwind(|| run(c, mpq_from_f64, mpq_from_f64(0.0)));
                let dt = t0.elapsed().as_secs_f64();
                sq += dt;
                tq.slowest.push((dt, c.id));
                let diff = match &r {
                    Ok(r) => {
                        if r.vert.len() > c.vert.len() {
                            tq.new_verts += 1;
                        }
                        for v in &r.vert {
                            for x in v {
                                tq.max_digits = tq.max_digits.max(x.to_string().len());
                            }
                        }
                        let d = compare_lists(r, o, |i, k, s| {
                            s.parse::<Mpq>().unwrap() == r.vert[i][k]
                        });
                        // `mpq_get_d` (truncation) of each output vertex, bit-equal.
                        d.or_else(|| {
                            let va = o.get("vapprox")?.as_array()?;
                            for (i, p) in va.iter().enumerate() {
                                for k in 0..2 {
                                    let g: f64 = p[k].as_str().unwrap().parse().unwrap();
                                    if g.to_bits() != mpq_get_d(&r.vert[i][k]).to_bits() {
                                        return Some(format!("mpq_get_d of vert {i}[{k}] differs"));
                                    }
                                }
                            }
                            None
                        })
                    }
                    Err(_) => Some("hcsmith panic".into()),
                };
                match diff {
                    None => tq.equal += 1,
                    Some(d) => tq.failures.push(format!("case {} mpq: {d}", c.id)),
                }
            }
        }
        // f64 instance (D3).
        match oracle.get(&(c.id, "double".to_string())) {
            None => td.missing += 1,
            Some(o) => {
                td.total += 1;
                let t0 = std::time::Instant::now();
                let r = std::panic::catch_unwind(|| run(c, |x| x, 0.0f64));
                sd += t0.elapsed().as_secs_f64();
                let diff = match &r {
                    Ok(r) => compare_lists(r, o, |i, k, s| {
                        s.parse::<f64>().unwrap().to_bits() == r.vert[i][k].to_bits()
                    }),
                    Err(_) => Some("hcsmith panic".into()),
                };
                match diff {
                    None => td.equal += 1,
                    Some(d) => td.failures.push(format!("case {} double: {d}", c.id)),
                }
            }
        }
    }
    (tq, td, sq, sd)
}

fn report(tq: &Tally, td: &Tally, sq: f64, sd: f64) -> String {
    let mut s = String::new();
    s += &format!(
        "D2 mpq: compared {} equal {} different {} (oracle missing {}); cases with new vertices {}; longest rational {} chars; hcsmith time {:.3} s\n",
        tq.total,
        tq.equal,
        tq.total - tq.equal,
        tq.missing,
        tq.new_verts,
        tq.max_digits,
        sq
    );
    s += &format!(
        "D3 double: compared {} equal {} different {} (oracle missing {}); hcsmith time {:.3} s\n",
        td.total,
        td.equal,
        td.total - td.equal,
        td.missing,
        sd
    );
    let mut slow = tq.slowest.clone();
    slow.sort_by(|a, b| b.0.total_cmp(&a.0));
    s += "slowest mpq cases (s, id):";
    for (t, id) in slow.iter().take(8) {
        s += &format!(" ({t:.3}, {id})");
    }
    s += "\n";
    for f in tq.failures.iter().chain(td.failures.iter()).take(40) {
        s += &format!("FAIL {f}\n");
    }
    s
}

fn load_oracle(text: &str) -> BTreeMap<(i64, String), Value> {
    let mut m = BTreeMap::new();
    for line in text.lines() {
        let v: Value = serde_json::from_str(line).unwrap();
        m.insert(
            (
                v["id"].as_i64().unwrap(),
                v["ar"].as_str().unwrap().to_string(),
            ),
            v,
        );
    }
    m
}

#[test]
fn d2_d3_oracle_fixture() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/msb_cdt_oracle.json"
    );
    let data: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let cases = parse_cases(data["cases"].as_str().unwrap());
    let oracle = load_oracle(data["oracle"].as_str().unwrap());
    let (tq, td, sq, sd) = gate(&cases, &oracle);
    let r = report(&tq, &td, sq, sd);
    println!("{r}");
    assert!(tq.total >= 100 && td.total >= 100, "{r}");
    assert_eq!(tq.equal, tq.total, "{r}");
    assert_eq!(td.equal, td.total, "{r}");
}

#[test]
#[ignore]
fn d2_d3_oracle_gate() {
    let cases = parse_cases(
        &std::fs::read_to_string(std::env::var("HCSMITH_MSB_CDT_CASES").unwrap()).unwrap(),
    );
    let oracle = load_oracle(
        &std::fs::read_to_string(std::env::var("HCSMITH_MSB_CDT_ORACLE").unwrap()).unwrap(),
    );
    let (tq, td, sq, sd) = gate(&cases, &oracle);
    let r = report(&tq, &td, sq, sd);
    println!("{r}");
    if let Ok(p) = std::env::var("HCSMITH_MSB_CDT_REPORT") {
        std::fs::write(p, &r).unwrap();
    }
    assert_eq!(tq.equal, tq.total, "{r}");
    assert_eq!(td.equal, td.total, "{r}");
}

/// D1: the `f64` instance through the mathutils conversions (f32 in, f32 out).
#[test]
fn d1_f64_against_mathutils() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/delaunay_blender.json"
    );
    let data: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let mut blender = BTreeMap::new();
    for b in data["blender"].as_array().unwrap() {
        blender.insert(b["id"].as_i64().unwrap(), b.clone());
    }
    let (mut total, mut equal) = (0, 0);
    let mut fails = Vec::new();
    for c in data["cases"].as_array().unwrap() {
        let id = c["id"].as_i64().unwrap();
        let Some(b) = blender.get(&id) else { continue };
        if b.get("error").is_some() {
            continue;
        }
        total += 1;
        let input = CdtInput {
            vert: c["verts"]
                .as_array()
                .unwrap()
                .iter()
                .map(|p| {
                    [
                        p[0].as_f64().unwrap() as f32 as f64,
                        p[1].as_f64().unwrap() as f32 as f64,
                    ]
                })
                .collect(),
            edge: c["edges"]
                .as_array()
                .unwrap()
                .iter()
                .map(|e| (e[0].as_i64().unwrap() as i32, e[1].as_i64().unwrap() as i32))
                .collect(),
            face: c["faces"]
                .as_array()
                .unwrap()
                .iter()
                .map(|f| ints(f).iter().map(|&x| x as i32).collect())
                .collect(),
            epsilon: c["epsilon"].as_f64().unwrap() as f32 as f64,
            need_ids: c["need_ids"].as_bool().unwrap(),
        };
        let r = delaunay_2d_calc(&input, c["output_type"].as_i64().unwrap() as i32);
        let res = b["res"].as_array().unwrap();
        let bv = res[0].as_array().unwrap();
        let mut ok = bv.len() == r.vert.len();
        if ok {
            for (i, p) in bv.iter().enumerate() {
                for k in 0..2 {
                    let o = r.vert[i][k] as f32 as f64;
                    let bb = p[k].as_f64().unwrap();
                    if !((o - bb).abs() <= 1e-9 || (o.is_nan() && bb.is_nan())) {
                        ok = false;
                    }
                }
            }
        }
        let be: Vec<(i32, i32)> = res[1]
            .as_array()
            .unwrap()
            .iter()
            .map(|e| (e[0].as_i64().unwrap() as i32, e[1].as_i64().unwrap() as i32))
            .collect();
        let i32l = |v: &Vec<Vec<i32>>| -> Vec<Vec<i64>> {
            v.iter()
                .map(|l| l.iter().map(|&x| x as i64).collect())
                .collect()
        };
        let u32l = |v: &Vec<Vec<u32>>| -> Vec<Vec<i64>> {
            v.iter()
                .map(|l| l.iter().map(|&x| x as i64).collect())
                .collect()
        };
        ok = ok
            && be == r.edge
            && lists(&res[2]) == i32l(&r.face)
            && lists(&res[3]) == u32l(&r.vert_orig)
            && lists(&res[4]) == u32l(&r.edge_orig)
            && lists(&res[5]) == u32l(&r.face_orig);
        if ok {
            equal += 1;
        } else {
            fails.push(id);
        }
    }
    println!("D1: compared {total} equal {equal} failures {fails:?}");
    assert!(total >= 100);
    assert_eq!(equal, total, "failures {fails:?}");
}
