//! Private runner until the CLI registers the sculpt ops (CORE_REQUESTS.md):
//! `cargo run --release -p hcsmith-sculpt --example run -- SCRIPT.json`. Same JSON lines as `hcsmith run`.
use hcsmith_core::ops::{Ctx, RunOptions, run_ops};
use serde_json::Value;

fn main() {
    let path = std::env::args().nth(1).expect("usage: run SCRIPT.json");
    let text = std::fs::read_to_string(&path).expect("read script");
    let v: Value = serde_json::from_str(&text).expect("JSON");
    let ops = match v {
        Value::Array(a) => a,
        o => vec![o],
    };
    let mut reg = hcsmith_core::registry();
    hcsmith_sculpt::register(&mut reg);
    let base = std::path::Path::new(&path).parent().map(|p| p.to_path_buf()).unwrap_or_default();
    let mut ctx = Ctx::new(&base);
    let ok = run_ops(&reg, &mut ctx, &ops, &RunOptions::default(), |l| println!("{l}"));
    std::process::exit(if ok { 0 } else { 1 });
}
