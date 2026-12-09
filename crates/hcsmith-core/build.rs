//! Builds the vendored xatlas C++ source (src/addons/xatlas/vendor, MIT) for `uv_unwrap method=xatlas`.

fn main() {
    println!("cargo:rerun-if-changed=src/addons/xatlas/vendor/xatlas.cpp");
    println!("cargo:rerun-if-changed=src/addons/xatlas/vendor/xatlas.h");
    println!("cargo:rerun-if-changed=src/addons/xatlas/shim.cpp");
    let mut b = cc::Build::new();
    b.cpp(true)
        .file("src/addons/xatlas/vendor/xatlas.cpp")
        .file("src/addons/xatlas/shim.cpp")
        .define("XA_MULTITHREADED", "0")
        .flag_if_supported("-std=c++17")
        .opt_level(2)
        .warnings(false);
    let compiler = match b.try_get_compiler() {
        Ok(c) => c,
        Err(e) => panic!("hcsmith-core: no C++ compiler found for the vendored xatlas ({e}). Install g++ or clang++, or set CXX."),
    };
    let ok = std::process::Command::new(compiler.path()).arg("--version").output().map(|o| o.status.success()).unwrap_or(false);
    if !ok {
        panic!("hcsmith-core: the C++ compiler {:?} does not run. Install g++ or clang++, or set CXX.", compiler.path());
    }
    if let Err(e) = b.try_compile("hcs_xatlas") {
        panic!("hcsmith-core: the vendored xatlas did not compile: {e}");
    }
}
