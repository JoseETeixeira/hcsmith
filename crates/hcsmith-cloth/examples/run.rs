//! Run an op script (JSON list of ops) with the core ops plus `cloth_sim`, until the CLI registers
//! plugin crates. Usage: run <script.json>. Relative paths are relative to the script folder.
use hcsmith_core::ops::{Ctx, RunOptions, run_ops};

fn main() {
    let path = std::path::PathBuf::from(std::env::args().nth(1).expect("usage: run <script.json>"));
    let ops: Vec<serde_json::Value> = serde_json::from_str(&std::fs::read_to_string(&path).expect("read script")).expect("script is a JSON list of ops");
    let mut reg = hcsmith_core::registry();
    hcsmith_cloth::register(&mut reg);
    let base = path.parent().map(|p| p.to_path_buf()).unwrap_or_default();
    let mut ctx = Ctx::new(&base);
    let ok = run_ops(&reg, &mut ctx, &ops, &RunOptions::default(), |l| println!("{l}"));
    std::process::exit(if ok { 0 } else { 1 });
}
