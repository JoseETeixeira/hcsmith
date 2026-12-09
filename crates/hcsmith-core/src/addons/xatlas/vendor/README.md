# xatlas (vendored)

- Upstream: https://github.com/jpcy/xatlas
- Commit: f700c7790aaa030e794b52ba7791a05c085faf0c (2022), the copy in Godot 4.7.2 `thirdparty/xatlas`
  (upstream HEAD on 2026-12-08)
- License: MIT (see LICENSE). The files are not changed.
- Build: `crates/hcsmith-core/build.rs` compiles `xatlas.cpp` and `../shim.cpp` with the `cc` crate
  (`XA_MULTITHREADED=0`: the result does not depend on thread timing).
- Used by `uv_unwrap method=xatlas` (addons/xatlas.rs). The UVgami engine binary is a changed (private)
  xatlas build: on the same OBJ it makes other charts (bomb mesh: 78 charts, this copy: 79).
