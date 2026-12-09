//! `hcsmith py`: run a Python script with the `hcsmith` module in an embedded CPython.
//!
//! The interpreter does not use system site-packages. Third-party packages (numpy) come from the
//! hcsmith venv: `$HCSMITH_VENV`, else `--venv DIR`, else `$XDG_DATA_HOME/hcsmith/venv`
//! (`~/.local/share/hcsmith/venv`). `hcsmith py --setup` makes it (python3 -m venv + pip install
//! numpy).
//!
//! `sys.argv` is `[SCRIPT, ...]` with the arguments as typed, "--" included, so Blender scripts that
//! read `sys.argv[sys.argv.index("--") + 1:]` work. `hcsmith.argv` is the list after "--" (or all
//! arguments when there is no "--").

use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::path::PathBuf;

pub const USAGE: &str = "  hcsmith py SCRIPT.py [-- ARGS...]   run a Python script with `import hcsmith` (bpy-like API)
  hcsmith py -c 'CODE' [-- ARGS...]    run Python code
      --venv DIR                       use this venv for packages (default $HCSMITH_VENV or ~/.local/share/hcsmith/venv)
  hcsmith py --setup [--venv DIR]      make the venv (python3 -m venv, pip install numpy)
  hcsmith spec py                      print the Python API reference
";

fn default_venv() -> PathBuf {
    if let Ok(v) = std::env::var("HCSMITH_VENV") {
        return PathBuf::from(v);
    }
    let base = std::env::var("XDG_DATA_HOME").map(PathBuf::from).unwrap_or_else(|_| PathBuf::from(std::env::var("HOME").unwrap_or_default()).join(".local/share"));
    base.join("hcsmith/venv")
}

fn setup(venv: &PathBuf) -> i32 {
    let py = std::env::var("HCSMITH_PYTHON").unwrap_or_else(|_| "python3".into());
    eprintln!("hcsmith py --setup: {py} -m venv {}", venv.display());
    let ok = std::process::Command::new(&py).args(["-m", "venv", "--without-scm-ignore-files"]).arg(venv).status().map(|s| s.success()).unwrap_or(false)
        || std::process::Command::new(&py).args(["-m", "venv"]).arg(venv).status().map(|s| s.success()).unwrap_or(false);
    if !ok {
        eprintln!("hcsmith py --setup: venv creation failed");
        return 1;
    }
    let pip = venv.join("bin/pip");
    let ok = std::process::Command::new(pip).args(["install", "--quiet", "numpy"]).status().map(|s| s.success()).unwrap_or(false);
    if !ok {
        eprintln!("hcsmith py --setup: pip install numpy failed");
        return 1;
    }
    println!("{}", venv.display());
    0
}

/// Python code that runs before the script: remove system site-packages, add the venv.
const PRELUDE: &str = r#"
import sys, os, site
_venv = os.environ.get("__HCSMITH_VENV", "")
sys.path[:] = [p for p in sys.path if "site-packages" not in p and "dist-packages" not in p]
if _venv and os.path.isdir(_venv):
    import glob
    for _sp in glob.glob(os.path.join(_venv, "lib", "python%d.%d" % sys.version_info[:2], "site-packages")):
        site.addsitedir(_sp)
    sys.prefix = sys.exec_prefix = _venv
del _venv
"#;

pub fn cmd_py(args: &[String]) -> i32 {
    let mut venv = default_venv();
    let mut code: Option<String> = None;
    let mut script: Option<String> = None;
    let mut rest: Vec<String> = Vec::new();
    let mut do_setup = false;
    let mut i = 0;
    while i < args.len() {
        let a = &args[i];
        if script.is_some() || code.is_some() {
            // Keep the arguments as typed (with "--"): Blender scripts look for "--" in sys.argv.
            rest.push(a.clone());
        } else if a == "--venv" && i + 1 < args.len() {
            venv = PathBuf::from(&args[i + 1]);
            i += 1;
        } else if a == "--setup" {
            do_setup = true;
        } else if a == "-c" && i + 1 < args.len() {
            code = Some(args[i + 1].clone());
            i += 1;
        } else if a == "--" {
            rest.extend(args[i..].iter().cloned());
            break;
        } else {
            script = Some(a.clone());
        }
        i += 1;
    }
    if do_setup {
        return setup(&venv);
    }
    if script.is_none() && code.is_none() {
        eprint!("usage:\n{USAGE}");
        return 2;
    }
    // SAFETY: single-threaded at this point (before the interpreter starts).
    unsafe { std::env::set_var("__HCSMITH_VENV", &venv) };
    hcsmith_py::append_to_inittab();
    Python::initialize();
    Python::attach(|py| -> i32 {
        let r = (|| -> PyResult<()> {
            let sys = py.import("sys")?;
            let argv0 = script.clone().unwrap_or_else(|| "-c".into());
            let mut argv = vec![argv0];
            argv.extend(rest.iter().cloned());
            sys.setattr("argv", argv)?;
            py.run(&std::ffi::CString::new(PRELUDE).unwrap(), None, None)?;
            hcsmith_py::install_package(py)?;
            match (&script, &code) {
                (Some(s), _) => {
                    let runpy = py.import("runpy")?;
                    let kw = PyDict::new(py);
                    kw.set_item("run_name", "__main__")?;
                    runpy.call_method("run_path", (s.as_str(),), Some(&kw))?;
                }
                (None, Some(c)) => {
                    let g = PyDict::new(py);
                    g.set_item("__name__", "__main__")?;
                    g.set_item("__builtins__", py.import("builtins")?)?;
                    py.run(&std::ffi::CString::new(c.as_str()).map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?, Some(&g), None)?;
                }
                _ => {}
            }
            Ok(())
        })();
        let code = match r {
            Ok(()) => 0,
            Err(e) => {
                if e.is_instance_of::<pyo3::exceptions::PySystemExit>(py) {
                    let v = e.value(py);
                    let c = v.getattr("code").ok();
                    match c {
                        Some(c) if c.is_none() => 0,
                        Some(c) => match c.extract::<i32>() {
                            Ok(n) => n,
                            Err(_) => {
                                eprintln!("{}", c.str().map(|s| s.to_string()).unwrap_or_default());
                                1
                            }
                        },
                        None => 1,
                    }
                } else {
                    e.print(py);
                    1
                }
            }
        };
        // Flush Python stdout and stderr before the process exits.
        if let Ok(sys) = py.import("sys") {
            for s in ["stdout", "stderr"] {
                if let Ok(f) = sys.getattr(s) {
                    let _ = f.call_method0("flush");
                }
            }
        }
        code
    })
}

/// `hcsmith spec py`: the generated Python API reference.
pub fn spec_py() -> Result<String, String> {
    hcsmith_py::append_to_inittab();
    Python::initialize();
    Python::attach(|py| -> PyResult<String> {
        py.run(&std::ffi::CString::new(PRELUDE).unwrap(), None, None)?;
        hcsmith_py::install_package(py)?;
        py.import("hcsmith")?.call_method0("spec")?.extract()
    })
    .map_err(|e| e.to_string())
}
