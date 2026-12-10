//! Lane MS-B, B2 steps 2 and 3: the gates of the `mesh_intersect` and `mesh_boolean` ports
//! (`hcsmith_core::modstack::boolean::{mesh_intersect, mesh_boolean}`), see the lane MS-B gate (I1, I2, M1).
//! Case mode 0 = `trimesh_nary_intersect`, 1 = `trimesh_self_intersect`, 2 = `boolean_mesh`.
//!
//! - `mi_oracle_fixture`: a part of the I2 cases against the GMP build of Blender
//!   `mesh_intersect.cc` (fixtures `tests/data/msb_mi_cases.txt`, `tests/data/msb_mi_oracle.jsonl`).
//! - `mb_oracle_fixture`: 30 census and 98 B3 `boolean_mesh` cases (35 hole tolerant) against the GMP
//!   build of Blender `mesh_boolean.cc` (`tests/data/msb_mb_cases.txt`, `tests/data/msb_mb_oracle.jsonl`).
//! - `mi_oracle_gate` (ignored): all cases. `HCSMITH_MSB_MI_CASES` names the case text files
//!   (`gen_mi_cases.py`, separated by `:`), `HCSMITH_MSB_MI_ORACLE` the oracle JSON line files
//!   (`mi_oracle`, same order), `HCSMITH_MSB_MI_REPORT` an optional report file,
//!   `HCSMITH_MSB_MI_DUMP` an optional file for the port lines.
//!
//! The port output is written in the oracle format (faces in order with id, orig, vertex ids,
//! edge_orig and is_intersect; the vertices in `populate_vert` order with id, orig and the exact
//! rational coordinates) and the two lines must be equal.

use hcsmith_core::modstack::boolean::mesh_boolean::{BoolOpType, boolean_mesh};
use hcsmith_core::modstack::boolean::mesh_intersect::{
    IMesh, IMeshArena, SortMode, triangulate_polymesh, trimesh_nary_intersect,
    trimesh_self_intersect,
};
use std::fmt::Write as _;
use std::time::Instant;

struct Case {
    name: String,
    mode: i32,
    nshapes: i32,
    use_self: bool,
    tri: bool,
    /// Mode 2: `BoolOpType` as -1 (None), 0 (Intersect), 1 (Union), 2 (Difference).
    op: i32,
    hole_tolerant: bool,
    verts: Vec<([f64; 3], i32)>,
    faces: Vec<(i32, Vec<usize>, Vec<i32>)>,
}

/// C `%la` hex float (the `float.hex()` format).
fn parse_hex_f64(s: &str) -> f64 {
    let (neg, s) = match s.strip_prefix('-') {
        Some(r) => (true, r),
        None => (false, s.strip_prefix('+').unwrap_or(s)),
    };
    if s == "inf" {
        return if neg {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        };
    }
    let s = s.strip_prefix("0x").expect("hex float");
    let (mant, exp) = s.split_once('p').expect("hex float exponent");
    let mut e: i32 = exp.parse().unwrap();
    let (ip, fp) = mant.split_once('.').unwrap_or((mant, ""));
    let mut m: u64 = 0;
    for ch in ip.chars().chain(fp.chars()) {
        m = (m << 4) | ch.to_digit(16).unwrap() as u64;
    }
    e -= 4 * fp.len() as i32;
    // m * 2^e: m has at most 53 significant bits here, so the result is exact.
    let mut v = m as f64;
    while e > 0 {
        let k = e.min(1000);
        v *= 2f64.powi(k);
        e -= k;
    }
    while e < 0 {
        let k = (-e).min(1000);
        v *= 2f64.powi(-k);
        e += k;
    }
    if neg { -v } else { v }
}

fn parse_cases(text: &str) -> Vec<Case> {
    let mut it = text.split_ascii_whitespace();
    let mut cases = Vec::new();
    while let Some(tag) = it.next() {
        assert_eq!(tag, "C");
        let name = it.next().unwrap().to_string();
        let mut num = || it.next().unwrap().parse::<i64>().unwrap();
        let (mode, nshapes, use_self, tri) = (num(), num(), num(), num());
        let (op, hole) = if mode == 2 { (num(), num()) } else { (-1, 0) };
        assert_eq!(it.next(), Some("V"));
        let nv: usize = it.next().unwrap().parse().unwrap();
        let mut verts = Vec::with_capacity(nv);
        for _ in 0..nv {
            let x = parse_hex_f64(it.next().unwrap());
            let y = parse_hex_f64(it.next().unwrap());
            let z = parse_hex_f64(it.next().unwrap());
            let o: i32 = it.next().unwrap().parse().unwrap();
            verts.push(([x, y, z], o));
        }
        assert_eq!(it.next(), Some("F"));
        let nf: usize = it.next().unwrap().parse().unwrap();
        let mut faces = Vec::with_capacity(nf);
        for _ in 0..nf {
            let k: usize = it.next().unwrap().parse().unwrap();
            let s: i32 = it.next().unwrap().parse().unwrap();
            let fv: Vec<usize> = (0..k)
                .map(|_| it.next().unwrap().parse().unwrap())
                .collect();
            let fe: Vec<i32> = (0..k)
                .map(|_| it.next().unwrap().parse().unwrap())
                .collect();
            faces.push((s, fv, fe));
        }
        cases.push(Case {
            name,
            mode: mode as i32,
            nshapes: nshapes as i32,
            use_self: use_self != 0,
            tri: tri != 0,
            op: op as i32,
            hole_tolerant: hole != 0,
            verts,
            faces,
        });
    }
    cases
}

/// Run the port on one case and write the result line in the oracle format.
fn run(c: &Case) -> (String, usize) {
    let mut arena = IMeshArena::new();
    // The GMP oracle is a serial build. `HCSMITH_MSB_MI_SORT=tbb` compares with a TBB oracle.
    arena.sort_mode = match std::env::var("HCSMITH_MSB_MI_SORT").as_deref() {
        Ok("tbb") => SortMode::Tbb,
        _ => SortMode::Serial,
    };
    let vids: Vec<usize> = c
        .verts
        .iter()
        .map(|(co, o)| arena.add_or_find_vert_double(*co, *o))
        .collect();
    let mut fids = Vec::with_capacity(c.faces.len());
    for (i, (_, fv, fe)) in c.faces.iter().enumerate() {
        let v = fv.iter().map(|&k| vids[k]).collect();
        fids.push(arena.add_face_eo(v, i as i32, fe.clone()));
    }
    let shapes: Vec<i32> = c.faces.iter().map(|f| f.0).collect();
    let input = IMesh::from_faces(fids);
    let tm = if c.tri && c.mode != 2 {
        triangulate_polymesh(&input, &mut arena)
    } else {
        input
    };
    let mut out = if c.mode == 2 {
        let op = match c.op {
            0 => BoolOpType::Intersect,
            1 => BoolOpType::Union,
            2 => BoolOpType::Difference,
            _ => BoolOpType::None,
        };
        let shape_fn = |o: i32| shapes[o as usize];
        boolean_mesh(
            &tm,
            op,
            c.nshapes as usize,
            &shape_fn,
            c.use_self,
            c.hole_tolerant,
            None,
            &mut arena,
        )
    } else if c.mode == 1 {
        trimesh_self_intersect(&tm, &mut arena)
    } else {
        let shape_fn = |o: i32| shapes[o as usize];
        trimesh_nary_intersect(&tm, c.nshapes, &shape_fn, c.use_self, &mut arena)
    };
    out.populate_vert(&arena);
    let mut s = String::new();
    write!(
        s,
        "{{\"name\":\"{}\",\"ntri\":{},\"faces\":[",
        c.name,
        tm.face_size()
    )
    .unwrap();
    for i in 0..out.face_size() {
        let f = arena.face(out.face(i));
        if i > 0 {
            s.push(',');
        }
        write!(s, "[{},{},[", f.id, f.orig).unwrap();
        for (k, &v) in f.vert.iter().enumerate() {
            write!(s, "{}{}", if k > 0 { "," } else { "" }, arena.vert(v).id).unwrap();
        }
        s.push_str("],[");
        for (k, e) in f.edge_orig.iter().enumerate() {
            write!(s, "{}{}", if k > 0 { "," } else { "" }, e).unwrap();
        }
        s.push_str("],[");
        for (k, b) in f.is_intersect.iter().enumerate() {
            write!(s, "{}{}", if k > 0 { "," } else { "" }, *b as i32).unwrap();
        }
        s.push_str("]]");
    }
    s.push_str("],\"verts\":[");
    for (i, &v) in out.verts.iter().enumerate() {
        let vv = arena.vert(v);
        if i > 0 {
            s.push(',');
        }
        write!(
            s,
            "[{},{},\"{}\",\"{}\",\"{}\"]",
            vv.id, vv.orig, vv.co_exact[0], vv.co_exact[1], vv.co_exact[2]
        )
        .unwrap();
    }
    s.push_str("]}");
    (s, out.face_size())
}

/// The first difference of two result lines, as a short text.
fn first_diff(a: &str, b: &str) -> String {
    let p = a
        .bytes()
        .zip(b.bytes())
        .position(|(x, y)| x != y)
        .unwrap_or(a.len().min(b.len()));
    let lo = p.saturating_sub(80);
    let cut = |s: &str| s.get(lo..(p + 80).min(s.len())).unwrap_or("").to_string();
    format!("at byte {p}: port …{}… oracle …{}…", cut(a), cut(b))
}

struct Tally {
    total: usize,
    equal: usize,
    fails: Vec<String>,
    faces: usize,
    slowest: (f64, String),
}

fn gate(cases: &[Case], oracle: &[&str]) -> Tally {
    assert_eq!(cases.len(), oracle.len(), "case and oracle line count");
    let mut t = Tally {
        total: 0,
        equal: 0,
        fails: Vec::new(),
        faces: 0,
        slowest: (0.0, String::new()),
    };
    for (c, o) in cases.iter().zip(oracle) {
        let t0 = Instant::now();
        let (line, nf) = run(c);
        let dt = t0.elapsed().as_secs_f64();
        if dt > t.slowest.0 {
            t.slowest = (dt, c.name.clone());
        }
        t.total += 1;
        t.faces += nf;
        if let Ok(d) = std::env::var("HCSMITH_MSB_MI_DUMP") {
            use std::io::Write as _;
            let mut f = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(d)
                .unwrap();
            writeln!(f, "{line}").unwrap();
        }
        if line == o.trim_end() {
            t.equal += 1;
        } else {
            t.fails
                .push(format!("{}: {}", c.name, first_diff(&line, o.trim_end())));
        }
    }
    t
}

fn data(name: &str) -> String {
    std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/").to_string() + name)
        .unwrap()
}

#[test]
fn hex_float_parse() {
    for v in [
        0.0,
        -0.0,
        1.0,
        -1.5,
        0.1,
        1e-300,
        3.75e12,
        -2.0f64.powi(-1060),
    ] {
        let s = hex(v);
        assert_eq!(parse_hex_f64(&s).to_bits(), v.to_bits(), "{s}");
    }
}

/// Python `float.hex()` for the test above.
fn hex(v: f64) -> String {
    if v == 0.0 {
        return if v.is_sign_negative() {
            "-0x0.0p+0".into()
        } else {
            "0x0.0p+0".into()
        };
    }
    let b = v.to_bits();
    let sign = if b >> 63 == 1 { "-" } else { "" };
    let e = ((b >> 52) & 0x7ff) as i32;
    let m = b & ((1u64 << 52) - 1);
    if e == 0 {
        format!("{sign}0x0.{m:013x}p-1022")
    } else {
        format!("{sign}0x1.{m:013x}p{:+}", e - 1023)
    }
}

#[test]
fn mi_oracle_fixture() {
    let cases = parse_cases(&data("msb_mi_cases.txt"));
    let oracle = data("msb_mi_oracle.jsonl");
    let lines: Vec<&str> = oracle.lines().collect();
    let t = gate(&cases, &lines);
    assert!(
        t.fails.is_empty(),
        "{} of {} differ: {:#?}",
        t.fails.len(),
        t.total,
        t.fails
    );
    assert!(t.total >= 100);
}

#[test]
fn mb_oracle_fixture() {
    let cases = parse_cases(&data("msb_mb_cases.txt"));
    let oracle = data("msb_mb_oracle.jsonl");
    let lines: Vec<&str> = oracle.lines().collect();
    let t = gate(&cases, &lines);
    assert!(
        t.fails.is_empty(),
        "{} of {} differ: {:#?}",
        t.fails.len(),
        t.total,
        t.fails
    );
    assert!(t.total >= 100);
}

#[test]
#[ignore]
fn mi_oracle_gate() {
    let cases_env = std::env::var("HCSMITH_MSB_MI_CASES").expect("HCSMITH_MSB_MI_CASES");
    let oracle_env = std::env::var("HCSMITH_MSB_MI_ORACLE").expect("HCSMITH_MSB_MI_ORACLE");
    let mut report = String::new();
    let mut all_ok = true;
    for (cp, op) in cases_env.split(':').zip(oracle_env.split(':')) {
        let cases = parse_cases(&std::fs::read_to_string(cp).unwrap());
        let oracle = std::fs::read_to_string(op).unwrap();
        let lines: Vec<&str> = oracle.lines().collect();
        let t0 = Instant::now();
        let t = gate(&cases, &lines);
        let dt = t0.elapsed().as_secs_f64();
        writeln!(
            report,
            "{cp}: {} cases, {} equal, {} different, output faces {}, time {:.2} s, slowest {:.2} s ({})",
            t.total,
            t.equal,
            t.fails.len(),
            t.faces,
            dt,
            t.slowest.0,
            t.slowest.1
        )
        .unwrap();
        for f in t.fails.iter().take(20) {
            writeln!(report, "  DIFF {f}").unwrap();
        }
        all_ok &= t.fails.is_empty();
    }
    print!("{report}");
    if let Ok(p) = std::env::var("HCSMITH_MSB_MI_REPORT") {
        std::fs::write(p, &report).unwrap();
    }
    assert!(all_ok, "differences, see the report");
}
