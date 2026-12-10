//! ONNX Runtime session for the MotionBricks SOMA model (CPU only).
//!
//! ONNX Runtime is loaded at run time (`ort` feature `load-dynamic`): the `ort_lib` argument, else
//! `ORT_DYLIB_PATH`, else the newest `libonnxruntime.so.1.*` in `<data>/hcsmith/lib`. hcsmith ships neither the
//! library nor the weights.

use sha2::{Digest, Sha256};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

/// Model files, as released by NVIDIA (NVlabs/motionbricks v0.2.0, Git LFS), with their SHA-256 values.
pub const FP32_FILE: &str = "mmm_v6_soma_fp32.onnx";
pub const FP16_FILE: &str = "mmm_v6_soma_fp16.onnx";
pub const FP32_SHA256: &str = "856419dc72aeb14e591eebf4dd0ea05734a2506ddb00bcd39dd6dac2ad60f4fb";
pub const FP16_SHA256: &str = "6c9f78e23decbda8e1cfd1b0cc96980ea4b24b3ca2c808d03b058f48f82fc9ef";

/// Tensor sizes of one request (batch 1), from `soma_n1.json`.
pub const SLOTS: usize = 8;
pub const LOCAL_POSE_DIM: usize = 267;
pub const TOKEN_COUNTS: usize = 11;
pub const OUT_FRAMES: usize = 64;
pub const OUT_DIM: usize = 366;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Precision {
    Fp32,
    Fp16,
}

impl Precision {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "fp32" => Ok(Precision::Fp32),
            "fp16" => Ok(Precision::Fp16),
            _ => Err(format!("precision '{s}' is not valid. Valid: fp32, fp16")),
        }
    }
    pub fn file(self) -> &'static str {
        match self {
            Precision::Fp32 => FP32_FILE,
            Precision::Fp16 => FP16_FILE,
        }
    }
    pub fn sha256(self) -> &'static str {
        match self {
            Precision::Fp32 => FP32_SHA256,
            Precision::Fp16 => FP16_SHA256,
        }
    }
}

/// The 7 model inputs of one request.
#[derive(Clone, Debug, Default)]
pub struct Feeds {
    pub global_root_values: Vec<f32>,   // [8, 5]
    pub local_root_values: Vec<f32>,    // [8, 4]
    pub local_poses: Vec<f32>,          // [8, 267]
    pub has_global_root_values: Vec<i32>, // [8]
    pub has_local_root_values: Vec<i32>,  // [8]
    pub has_local_poses: Vec<i32>,        // [8]
    pub allowed_pred_num_tokens: Vec<i32>, // [11]
}

impl Feeds {
    pub fn zeros() -> Self {
        Feeds {
            global_root_values: vec![0.0; SLOTS * 5],
            local_root_values: vec![0.0; SLOTS * 4],
            local_poses: vec![0.0; SLOTS * LOCAL_POSE_DIM],
            has_global_root_values: vec![0; SLOTS],
            has_local_root_values: vec![0; SLOTS],
            has_local_poses: vec![0; SLOTS],
            allowed_pred_num_tokens: vec![0; TOKEN_COUNTS],
        }
    }
}

/// The raw model output of one request.
#[derive(Clone, Debug)]
pub struct Prediction {
    /// [64, 366]: global root [5], child positions [87], global 6D rotations [180], velocities [90], contacts [4].
    pub motions: Vec<f32>,
    pub num_tokens: i32,
    pub shapes: Vec<(String, Vec<i64>)>,
}

/// Default model folder: `$HCSMITH_MODELS/motionbricks`, else `$XDG_DATA_HOME/hcsmith/models/motionbricks`,
/// else `~/.local/share/hcsmith/models/motionbricks`.
pub fn model_dir() -> PathBuf {
    if let Ok(p) = std::env::var("HCSMITH_MODELS")
        && !p.is_empty()
    {
        return PathBuf::from(p).join("motionbricks");
    }
    let data = match std::env::var("XDG_DATA_HOME") {
        Ok(p) if !p.is_empty() => PathBuf::from(p),
        _ => PathBuf::from(std::env::var("HOME").unwrap_or_default()).join(".local/share"),
    };
    data.join("hcsmith/models/motionbricks")
}

/// Folder of the ONNX Runtime library: `<data>/hcsmith/lib` (next to `models/`).
pub fn lib_dir() -> PathBuf {
    model_dir().parent().and_then(|p| p.parent()).map(|p| p.join("lib")).unwrap_or_default()
}

/// The newest `libonnxruntime.so.1.*` in `lib_dir()`.
fn default_ort_lib() -> Option<String> {
    // Only `libonnxruntime.so.1.<minor>[.<patch>]`: not the `.sha256` file or other files beside it.
    let mut v: Vec<(Vec<u32>, String)> = std::fs::read_dir(lib_dir())
        .ok()?
        .filter_map(|e| e.ok())
        .filter_map(|e| {
            let n = e.file_name().to_string_lossy().to_string();
            let ver: Vec<u32> = n.strip_prefix("libonnxruntime.so.1.")?.split('.').map(|x| x.parse().ok()).collect::<Option<_>>()?;
            Some((ver, e.path().display().to_string()))
        })
        .collect();
    v.sort();
    v.pop().map(|(_, p)| p)
}

fn sha256_file(path: &Path) -> Result<String, String> {
    let mut f = std::fs::File::open(path).map_err(|e| format!("cannot open {}: {e}", path.display()))?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = f.read(&mut buf).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(h.finalize().iter().map(|b| format!("{b:02x}")).collect())
}

/// Check the SHA-256 of a model file. A stamp file `<file>.sha256-ok` (size and mtime) skips the hash
/// on later loads of the same unchanged file.
pub fn check_model(path: &Path, want: &str) -> Result<(), String> {
    let meta = std::fs::metadata(path).map_err(|_| {
        format!(
            "model file {} is missing. Get the SOMA ONNX files of NVlabs/motionbricks v0.2.0 (Git LFS, motionbricks/assets/onnx/soma/) into {} (SHA-256 {FP32_SHA256} fp32, {FP16_SHA256} fp16)",
            path.display(),
            path.parent().map(|p| p.display().to_string()).unwrap_or_default()
        )
    })?;
    let mtime = meta.modified().ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map(|d| d.as_nanos()).unwrap_or(0);
    let stamp_text = format!("{want} {} {mtime}\n", meta.len());
    let stamp = PathBuf::from(format!("{}.sha256-ok", path.display()));
    if std::fs::read_to_string(&stamp).map(|s| s == stamp_text).unwrap_or(false) {
        return Ok(());
    }
    let got = sha256_file(path)?;
    if got != want {
        return Err(format!("model file {} has SHA-256 {got}; the release value is {want}. Download it again", path.display()));
    }
    let _ = std::fs::write(&stamp, stamp_text);
    Ok(())
}

static ORT_INIT: OnceLock<Result<(String, ort::environment::Environment), String>> = OnceLock::new();

/// Load ONNX Runtime once per process. `lib` wins over `ORT_DYLIB_PATH`.
pub fn init_ort(lib: Option<&str>) -> Result<&'static ort::environment::Environment, String> {
    let r = ORT_INIT
        .get_or_init(|| {
            let path = match lib {
                Some(p) if !p.is_empty() => p.to_string(),
                _ => match std::env::var("ORT_DYLIB_PATH") {
                    Ok(p) if !p.is_empty() => p,
                    _ => match default_ort_lib() {
                        Some(p) => p,
                        None => {
                            return Err(format!(
                                "ONNX Runtime is not found. Put libonnxruntime.so.1.* (CPU build, 1.24 or newer; for example from the `onnxruntime` pip wheel, onnxruntime/capi/) into {}, or set ORT_DYLIB_PATH (or the `ort_lib` param)",
                                lib_dir().display()
                            ));
                        }
                    },
                },
            };
            if !Path::new(&path).is_file() {
                return Err(format!("ONNX Runtime library {path} does not exist"));
            }
            let env = ort::init_from(&path)
                .map_err(|e| format!("cannot load ONNX Runtime {path}: {e}"))?
                .with_name("hcsmith-motion")
                .build()
                .map_err(ort_err)?;
            Ok((path, env))
        });
    match r {
        Ok((_, env)) => Ok(env),
        Err(e) => Err(e.clone()),
    }
}

/// Path of the loaded ONNX Runtime library, if it is loaded.
pub fn ort_path() -> Option<String> {
    ORT_INIT.get().and_then(|r| r.as_ref().ok()).map(|(p, _)| p.clone())
}

/// One loaded model. `run` is serialized: ORT `Session::run` takes `&mut self`.
pub struct Model {
    pub precision: Precision,
    pub path: PathBuf,
    pub load_s: f64,
    session: Mutex<ort::session::Session>,
}

fn ort_err<E: std::fmt::Display>(e: E) -> String {
    format!("ONNX Runtime: {e}")
}

impl Model {
    /// Load `dir/<precision file>` on the CPU provider with `threads` intra-op threads (0 = ORT default).
    pub fn load(dir: &Path, precision: Precision, threads: usize, ort_lib: Option<&str>) -> Result<Model, String> {
        let env = init_ort(ort_lib)?;
        let path = dir.join(precision.file());
        check_model(&path, precision.sha256())?;
        let t0 = Instant::now();
        let mut b = ort::session::Session::builder(env).map_err(ort_err)?;
        if threads > 0 {
            b = b.with_intra_threads(threads).map_err(ort_err)?;
        }
        let session = b.commit_from_file(&path).map_err(ort_err)?;
        Ok(Model { precision, path, load_s: t0.elapsed().as_secs_f64(), session: Mutex::new(session) })
    }

    pub fn run(&self, f: &Feeds) -> Result<Prediction, String> {
        use ort::value::Tensor;
        let t = |shape: Vec<i64>, v: &Vec<f32>| Tensor::from_array((shape, v.clone())).map_err(ort_err);
        let ti = |shape: Vec<i64>, v: &Vec<i32>| Tensor::from_array((shape, v.clone())).map_err(ort_err);
        let inputs = ort::inputs! {
            "global_root_values" => t(vec![1, 8, 5], &f.global_root_values)?,
            "local_root_values" => t(vec![1, 8, 4], &f.local_root_values)?,
            "local_poses" => t(vec![1, 8, LOCAL_POSE_DIM as i64], &f.local_poses)?,
            "has_global_root_values" => ti(vec![1, 8], &f.has_global_root_values)?,
            "has_local_root_values" => ti(vec![1, 8], &f.has_local_root_values)?,
            "has_local_poses" => ti(vec![1, 8], &f.has_local_poses)?,
            "allowed_pred_num_tokens" => ti(vec![1, TOKEN_COUNTS as i64], &f.allowed_pred_num_tokens)?,
        };
        let mut s = self.session.lock().map_err(|_| "model lock poisoned".to_string())?;
        let out = s.run(inputs).map_err(ort_err)?;
        let (ms, motions) = out["pred_global_motions"].try_extract_tensor::<f32>().map_err(ort_err)?;
        let (ns, tokens) = out["pred_num_tokens"].try_extract_tensor::<i32>().map_err(ort_err)?;
        let shapes = vec![("pred_global_motions".to_string(), ms.to_vec()), ("pred_num_tokens".to_string(), ns.to_vec())];
        if motions.len() != OUT_FRAMES * OUT_DIM || tokens.len() != 1 {
            return Err(format!("unexpected model output shapes {shapes:?}"));
        }
        Ok(Prediction { motions: motions.to_vec(), num_tokens: tokens[0], shapes })
    }
}
