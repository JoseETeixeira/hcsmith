//! Shared helpers for the parity tests. The Blender oracle data (made with `blender -b --factory-startup`)
//! is in these folders, in this order:
//! 1. `HCSMITH_BAKE_DATA` (a `bake` folder).
//! 2. `testdata/bake` in the repository (public synthetic fixtures: the ico set).
//! 3. `HCSMITH_PRIVATE_TESTDATA/bake`, else `~/.local/share/hcsmith/private-testdata/bake` (private fixtures,
//!    not in the repository).
//! A test skips (and prints why) when no folder has all of its files.
#![allow(dead_code)]

use hcsmith_core::ops::{Ctx, RunOptions, run_ops};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};

/// The candidate data folders, in search order.
pub fn data_dirs() -> Vec<PathBuf> {
    let mut v = vec![];
    if let Ok(d) = std::env::var("HCSMITH_BAKE_DATA") {
        v.push(PathBuf::from(d));
    }
    let m = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    v.push(m.join("../../testdata/bake"));
    if let Ok(d) = std::env::var("HCSMITH_PRIVATE_TESTDATA") {
        v.push(PathBuf::from(d).join("bake"));
    } else if let Some(h) = std::env::var_os("HOME") {
        v.push(PathBuf::from(h).join(".local/share/hcsmith/private-testdata/bake"));
    }
    v
}

/// The first data folder with all the given relative files, or None (the caller skips the test).
pub fn need(files: &[&str]) -> Option<PathBuf> {
    for d in data_dirs() {
        if files.iter().all(|f| d.join(f).exists()) {
            return Some(d);
        }
    }
    eprintln!("SKIP: no bake data folder has {files:?} (set HCSMITH_BAKE_DATA or HCSMITH_PRIVATE_TESTDATA)");
    None
}

pub fn out_dir(name: &str) -> PathBuf {
    let d = Path::new(env!("CARGO_TARGET_TMPDIR")).join("bake-parity").join(name);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// Run ops with the core registry plus the bake ops. Panics on an op error. Returns the result lines.
pub fn run(ops: Value, dir: &Path) -> Vec<Value> {
    let mut reg = hcsmith_core::registry();
    hcsmith_bake::register(&mut reg);
    let mut ctx = Ctx::new(dir);
    let ops = ops.as_array().unwrap().clone();
    let mut lines = vec![];
    let ok = run_ops(&reg, &mut ctx, &ops, &RunOptions::default(), |l| lines.push(l.clone()));
    assert!(ok, "ops failed: {lines:?}");
    lines
}

/// Run ops and return the result lines; no panic on an error.
pub fn run_any(ops: Value, dir: &Path) -> (bool, Vec<Value>) {
    let mut reg = hcsmith_core::registry();
    hcsmith_bake::register(&mut reg);
    let mut ctx = Ctx::new(dir);
    let ops = ops.as_array().unwrap().clone();
    let mut lines = vec![];
    let ok = run_ops(&reg, &mut ctx, &ops, &RunOptions::default(), |l| lines.push(l.clone()));
    (ok, lines)
}

pub fn load_low_high(low: &Path, high: &[PathBuf]) -> Vec<Value> {
    let mut v = vec![json!({"op": "load", "path": low})];
    for h in high {
        v.push(json!({"op": "append", "path": h}));
    }
    v
}

fn read_f32(p: &Path) -> Vec<[f32; 4]> {
    let b = std::fs::read(p).unwrap_or_else(|e| panic!("{}: {e}", p.display()));
    b.chunks_exact(16)
        .map(|c| {
            let f = |i: usize| f32::from_le_bytes([c[i], c[i + 1], c[i + 2], c[i + 3]]);
            [f(0), f(4), f(8), f(12)]
        })
        .collect()
}

/// Blender float bake (row 0 = bottom, -1 = not baked) -> (top-first RGBA, mask).
pub fn blender_f32(p: &Path, n: usize) -> (Vec<[f32; 4]>, Vec<bool>) {
    let a = read_f32(p);
    assert_eq!(a.len(), n * n, "{}", p.display());
    let a = hcsmith_bake::flip_rows(&a, n, n);
    let m = a.iter().map(|v| v[0] != -1.0).collect();
    (a, m)
}

/// hcsmith raw output (row 0 = top) and its `.mask` file.
pub fn ours_f32(p: &Path, n: usize) -> (Vec<[f32; 4]>, Vec<bool>) {
    let a = read_f32(p);
    assert_eq!(a.len(), n * n, "{}", p.display());
    let mut mp = p.as_os_str().to_owned();
    mp.push(".mask");
    let m = std::fs::read(PathBuf::from(mp)).unwrap().iter().map(|&b| b == 1).collect();
    (a, m)
}

#[derive(Debug)]
pub struct Stats {
    pub mask_equal_share: f64,
    pub both: usize,
    /// Sorted per-texel error values on texels baked by both.
    pub err: Vec<f64>,
}

impl Stats {
    pub fn share_le(&self, x: f64) -> f64 {
        self.err.iter().filter(|&&e| e <= x).count() as f64 / self.err.len().max(1) as f64
    }
    pub fn pct(&self, p: f64) -> f64 {
        if self.err.is_empty() {
            return 0.0;
        }
        self.err[((self.err.len() - 1) as f64 * p).round() as usize]
    }
    pub fn mean(&self) -> f64 {
        self.err.iter().sum::<f64>() / self.err.len().max(1) as f64
    }
    pub fn max(&self) -> f64 {
        self.err.last().copied().unwrap_or(0.0)
    }
}

pub fn compare(bl: &(Vec<[f32; 4]>, Vec<bool>), ou: &(Vec<[f32; 4]>, Vec<bool>), f: impl Fn(&[f32; 4], &[f32; 4]) -> f64) -> Stats {
    let eq = bl.1.iter().zip(&ou.1).filter(|(a, b)| a == b).count();
    let mut err = vec![];
    for i in 0..bl.0.len() {
        if bl.1[i] && ou.1[i] {
            err.push(f(&bl.0[i], &ou.0[i]));
        }
    }
    err.sort_by(|a, b| a.partial_cmp(b).unwrap());
    Stats { mask_equal_share: eq as f64 / bl.1.len() as f64, both: err.len(), err }
}

/// Angle in degrees between two compressed normals (`normal_compress`, decode 2 * (c - 0.5 - 1e-5)).
pub fn normal_angle(a: &[f32; 4], b: &[f32; 4]) -> f64 {
    let dec = |c: &[f32; 4]| {
        let v = [2.0 * (c[0] as f64 - 0.5 - 1e-5), 2.0 * (c[1] as f64 - 0.5 - 1e-5), 2.0 * (c[2] as f64 - 0.5 - 1e-5)];
        let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt().max(1e-12);
        [v[0] / l, v[1] / l, v[2] / l]
    };
    let (x, y) = (dec(a), dec(b));
    (x[0] * y[0] + x[1] * y[1] + x[2] * y[2]).clamp(-1.0, 1.0).acos().to_degrees()
}

pub fn srgb(c: f64) -> f64 {
    let c = c.max(0.0);
    if c < 0.0031308 { c * 12.92 } else { 1.055 * c.powf(1.0 / 2.4) - 0.055 }
}

pub fn report(name: &str, s: &Stats) {
    eprintln!(
        "PARITY {name}: mask_equal {:.6} both {} mean {:.5} p99 {:.4} max {:.4} share<=0.01 {:.4} share<=0.5 {:.4}",
        s.mask_equal_share,
        s.both,
        s.mean(),
        s.pct(0.99),
        s.max(),
        s.share_le(0.01),
        s.share_le(0.5)
    );
}
