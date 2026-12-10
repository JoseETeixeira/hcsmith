//! Parity: Rust SOMA encode/decode/endpoint correction against the official Python kernels
//! (parity/ref_soma.py JSON). Stage-wise (Python model output fed to the Rust decode) and end to end
//! (Rust ONNX Runtime run). usage: ORT_DYLIB_PATH=... parity REF.json [fp32|fp16]

use hcsmith_motion::runtime::{Model, Precision, model_dir};
use hcsmith_motion::soma::{self, Config, Skeleton};
use hcsmith_motion::xf::Tf;
use serde_json::Value;

fn f32s(v: &Value) -> Vec<f32> {
    v.as_array().unwrap().iter().map(|x| x.as_f64().unwrap() as f32).collect()
}
fn poses(v: &Value, nj: usize) -> Vec<Vec<Tf>> {
    let f = f32s(v);
    f.chunks(7 * nj).map(|p| p.chunks(7).map(Tf::from7).collect()).collect()
}
fn maxdiff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max)
}
fn flat(m: &[Vec<Tf>]) -> Vec<f32> {
    m.iter().flat_map(|p| p.iter().flat_map(|t| t.to7())).collect()
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let r: Value = serde_json::from_str(&std::fs::read_to_string(&args[0]).unwrap()).unwrap();
    let prec = Precision::parse(args.get(1).map(|s| s.as_str()).unwrap_or("fp32")).unwrap();
    let s = &r["skeleton"];
    let sk = Skeleton {
        names: s["names"].as_array().unwrap().iter().map(|x| x.as_str().unwrap().to_string()).collect(),
        parents: s["parents"].as_array().unwrap().iter().map(|x| x.as_i64().unwrap() as i32).collect(),
        reference: f32s(&s["reference"]).chunks(7).map(Tf::from7).collect(),
    };
    let nj = sk.len();
    let m2r = Tf::from7(&f32s(&r["model_to_runtime"]));
    let model = Model::load(&model_dir(), prec, 4, None).unwrap();
    let mut worst = 0f32;
    let mut ok = true;
    println!("skeleton {nj} joints; tolerance 1e-5");
    for (name, c) in r["cases"].as_object().unwrap() {
        let cfg = Config {
            allowed_token_counts: c["allowed"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect(),
            correct_generated_diff: c["correct"].as_bool().unwrap(),
            heading_alignment: { let h = f32s(&c["heading"]); [h[0], h[1]] },
        };
        let ctx = poses(&c["context"], nj);
        let tgt = poses(&c["target"], nj);
        let py_pred = hcsmith_motion::runtime::Prediction {
            motions: f32s(&c["pred_global_motions"]),
            num_tokens: c["pred_num_tokens"].as_i64().unwrap() as i32,
            shapes: vec![],
        };
        // Stage-wise: Python model output into the Rust decode.
        let g = soma::generate_with(&sk, &ctx, &tgt, &cfg, m2r, &mut |_| Ok(py_pred.clone())).unwrap();
        let f = &c["feeds"];
        let d_align = maxdiff(&g.alignment.to7(), &f32s(&c["alignment"]));
        let d_feeds = [
            maxdiff(&g.feeds.global_root_values, &f32s(&f["global_root_values"])),
            maxdiff(&g.feeds.local_root_values, &f32s(&f["local_root_values"])),
            maxdiff(&g.feeds.local_poses, &f32s(&f["local_poses"])),
        ];
        let ints_eq = [
            (&g.feeds.has_global_root_values, "has_global_root_values"),
            (&g.feeds.has_local_root_values, "has_local_root_values"),
            (&g.feeds.has_local_poses, "has_local_poses"),
            (&g.feeds.allowed_pred_num_tokens, "allowed_pred_num_tokens"),
        ]
        .iter()
        .all(|(v, k)| v.iter().map(|&x| x as f32).collect::<Vec<_>>() == f32s(&f[*k]));
        let d_dec = maxdiff(&flat(&g.decoded.poses), &f32s(&c["decoded"]));
        let d_fin = maxdiff(&flat(&g.motion.poses), &f32s(&c["final"]));
        let d_con = maxdiff(&g.motion.contacts.concat(), &f32s(&c["contacts"]));
        let frames_eq = g.motion.frames == c["frames"].as_u64().unwrap() as usize;
        // End to end: Rust ONNX Runtime run.
        let e = soma::generate(&model, &sk, &ctx, &tgt, &cfg, m2r).unwrap();
        let e_tok = e.prediction.num_tokens == py_pred.num_tokens;
        let d_e2e = if e_tok { maxdiff(&flat(&e.motion.poses), &f32s(&c["final"])) } else { f32::INFINITY };
        let case_worst = [d_align, d_feeds[0], d_feeds[1], d_feeds[2], d_dec, d_fin, d_con, d_e2e].into_iter().fold(0f32, f32::max);
        let pass = case_worst <= 1e-5 && ints_eq && frames_eq && e_tok;
        ok &= pass;
        worst = worst.max(case_worst);
        println!(
            "{name}: {} tokens {} frames {} | alignment {d_align:.2e} | feeds g {:.2e} l {:.2e} p {:.2e} masks_equal {ints_eq} | decoded {d_dec:.2e} final {d_fin:.2e} contacts {d_con:.2e} | end-to-end tokens_equal {e_tok} final {d_e2e:.2e}",
            if pass { "PASS" } else { "FAIL" },
            g.motion.tokens,
            g.motion.frames,
            d_feeds[0],
            d_feeds[1],
            d_feeds[2]
        );
    }
    println!("{} worst {worst:.3e}", if ok { "ALL PASS" } else { "FAIL" });
    std::process::exit(if ok { 0 } else { 1 });
}
