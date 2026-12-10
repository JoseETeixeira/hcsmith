# Vendored Manifold

- Library: Manifold, https://github.com/elalish/manifold
- Version: v3.5.2, the version that Blender 5.2.0 links (`build_files/build_environment/cmake/versions.cmake`:
  `MANIFOLD_VERSION v3.5.2`, `MANIFOLD_HASH 4fc28c8318bd052f54e66b86b5947601`, `MANIFOLD_HASH_TYPE MD5`, `MANIFOLD_LICENSE SPDX:Apache-2.0`).
  Blender applies no patches to it.
- Archive: https://github.com/elalish/manifold/archive/refs/tags/v3.5.2.tar.gz
  - MD5 `4fc28c8318bd052f54e66b86b5947601` (equal to the Blender value)
  - SHA-256 `35cb5e0d78882f461ec39b17d8f09c2aceca761356f3ce948e3f3908289b8f2e`
- Copied without change: `LICENSE`, `AUTHORS`, `src/` (all files), `include/manifold/` (the headers that
  `src/` uses). Not copied: tests, bindings, samples, the CMake files, `src/cross_section` (Blender builds
  with `MANIFOLD_CROSS_SECTION=OFF`, so Clipper2 is not necessary).
- Licences: Apache-2.0 (`LICENSE`); `src/svd.h` MIT (wi-re); `src/disjoint_sets.h` zlib-style
  (Wenzel Jakob, dset); `src/utils.h` Apache-2.0 (with NVIDIA Research authors). All are compatible with
  GPL-3.0-or-later.
- Build (`build.rs`, the `cc` crate with the `parallel` feature, no CMake): C++17, `-O3`, `-ffp-contract=off`,
  `-fexcess-precision=standard` (the flags of the Manifold CMake files), `MANIFOLD_PAR=-1`. Blender builds
  with `MANIFOLD_PAR=ON` (TBB); hcsmith builds without TBB, so all Manifold loops run on one thread.
- Shim: `shim/hcsmith_manifold.cpp` (hcsmith code, GPL-3.0-or-later) gives a C API for the calls of
  Blender's `mesh_boolean_manifold.cc`.
