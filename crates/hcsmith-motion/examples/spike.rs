//! Spike: load the SOMA ONNX model with ONNX Runtime (CPU), run the requests of a reference JSON
//! (parity/ref_soma.py output), and report time, peak RSS, output shapes and the difference to Python.
//! usage: ORT_DYLIB_PATH=... cargo run --release --example spike -- REF.json [fp32|fp16] [threads]

use hcsmith_motion::runtime::{Feeds, Model, Precision, model_dir};
use serde_json::Value;
use std::time::Instant;

fn rss_kb(key: &str) -> u64 {
    let s = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    s.lines().find(|l| l.starts_with(key)).and_then(|l| l.split_whitespace().nth(1)).and_then(|v| v.parse().ok()).unwrap_or(0)
}
fn f32s(v: &Value) -> Vec<f32> {
    v.as_array().unwrap().iter().map(|x| x.as_f64().unwrap() as f32).collect()
}
fn i32s(v: &Value) -> Vec<i32> {
    v.as_array().unwrap().iter().map(|x| x.as_f64().unwrap() as i32).collect()
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let r: Value = serde_json::from_str(&std::fs::read_to_string(&args[0]).unwrap()).unwrap();
    let prec = Precision::parse(args.get(1).map(|s| s.as_str()).unwrap_or("fp32")).unwrap();
    let threads: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(0);
    let t0 = Instant::now();
    let model = Model::load(&model_dir(), prec, threads, None).unwrap();
    let load_total = t0.elapsed().as_secs_f64();
    println!("load: session {:.3} s, total with sha/ort init {:.3} s, rss after load {} MB", model.load_s, load_total, rss_kb("VmRSS:") / 1024);
    for (name, c) in r["cases"].as_object().unwrap() {
        let f = &c["feeds"];
        let feeds = Feeds {
            global_root_values: f32s(&f["global_root_values"]),
            local_root_values: f32s(&f["local_root_values"]),
            local_poses: f32s(&f["local_poses"]),
            has_global_root_values: i32s(&f["has_global_root_values"]),
            has_local_root_values: i32s(&f["has_local_root_values"]),
            has_local_poses: i32s(&f["has_local_poses"]),
            allowed_pred_num_tokens: i32s(&f["allowed_pred_num_tokens"]),
        };
        let mut times = vec![];
        let mut last = None;
        for _ in 0..4 {
            let t = Instant::now();
            let p = model.run(&feeds).unwrap();
            times.push(t.elapsed().as_secs_f64());
            last = Some(p);
        }
        let p = last.unwrap();
        let want = f32s(&c["pred_global_motions"]);
        let n = 4 * p.num_tokens as usize * 366;
        let maxd = p.motions[..n].iter().zip(&want[..n]).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        println!(
            "{name}: tokens rust {} python {}, shapes {:?}, run s first {:.3} warm {:?}, max |rust-python| over valid frames {:.3e}",
            p.num_tokens,
            c["pred_num_tokens"],
            p.shapes,
            times[0],
            times[1..].iter().map(|t| (t * 1000.0).round() / 1000.0).collect::<Vec<_>>(),
            maxd
        );
    }
    println!("peak rss {} MB, ort {}", rss_kb("VmHWM:") / 1024, hcsmith_motion::runtime::ort_path().unwrap_or_default());
}
