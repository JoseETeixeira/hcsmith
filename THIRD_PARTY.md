# Third-party code and licences

hcsmith is licensed under the GNU General Public License, version 3 or (at your option) any later version
(SPDX: `GPL-3.0-or-later`, full text in `LICENSE`). The list below gives every source of ported code and
every dependency, with its licence. All of these licences are compatible with GPL-3.0-or-later.

Why GPL-3.0 and not GPL-2.0: the ported Blender code is GPL-2.0-or-later, and the ported Cycles code is
Apache-2.0. Apache-2.0 code can be combined with GPL-3.0 code, but not with GPL-2.0-only code. Thus the
combined work is GPL-3.0-or-later. Blender itself uses the same rule for its binaries.

## Ported source code

| Source | Licence | Where in hcsmith | Details |
|---|---|---|---|
| Blender 5.2.0 (commit `fbe6228`), https://www.blender.org | GPL-2.0-or-later | `crates/hcsmith-core` (BVH overlap, triangle test, `modstack/decimate.rs`, `modstack/decimate_unsubdivide.rs`, `modstack/boolean.rs`, `modstack/boolean/cdt.rs`, `modstack/boolean/exact.rs`, `modstack/boolean/mesh_intersect.rs`, `modstack/boolean/mesh_boolean.rs`, `modstack/boolean/mesh_arr.rs`, `modstack/boolean/manifold.rs`, `modstack/boolean/bli_map.rs`, `modstack/mesh_merge_customdata.rs`, `render/workbench.rs`, `render/studiolight.rs`, `render/camera.rs`; data copied from Blender: `render/studiolights/*.sl`, `render/workbench_data/blue_noise_64x64_rg.f32` from `eevee_lut.cc`), `crates/hcsmith-py/python/hcsmith/_render_workbench.py`, `crates/hcsmith-py/python/hcsmith/_mod_msa.py`, `crates/hcsmith-py/python/hcsmith/_mod_msb.py` (MOD_boolean.cc), `crates/hcsmith-bake`, `crates/hcsmith-cloth`, `crates/hcsmith-sculpt` | One row for each ported function in `docs/ported/core.md`, `bake.md`, `cloth.md`, `sculpt.md`, `render_workbench.md`. Each ported Rust function names its Blender source in its doc comment. |
| Cycles (part of Blender 5.2.0, `intern/cycles`) | Apache-2.0 | `crates/hcsmith-bake/src/ggx.rs`, `passes.rs`, `light.rs`, `combined.rs` | GGX energy tables (copied values, notice kept), Principled BSDF closure weights, AO integration, the light bake passes `diffuse` and `combined` (lights, Principled closures, GGX, pass rules). See `docs/ported/bake.md`. |
| OpenVDB 13 (`tools/MeshToVolume.h`, `math/FiniteDifference.h`, `tools/VolumeToMesh.h` by behaviour; for the REMESH modifier also `math/Proximity.cc`, `tools/SignedFloodFill.h`, `tools/Prune.h` and the `VolumeToMesh.h` tables, line by line), https://www.openvdb.org | Apache-2.0 (releases before 11.0: MPL-2.0) | `crates/hcsmith-sculpt/src/remesh.rs`, `crates/hcsmith-core/src/modstack/remesh.rs`, `remesh_tables.rs` | Mesh to level set and level set to mesh steps of the voxel remesh. See `docs/ported/sculpt.md` and `docs/ported/modstack_msd.md`. |
| OpenSubdiv (`far/topologyRefinerFactory.cpp`, `vtr/level.cpp`, Catmark masks by rule; 3.7 refinement, limit masks and face-varying rules), https://graphics.pixar.com/opensubdiv | Modified Apache 2.0 (Pixar) | `crates/hcsmith-sculpt/src/subdiv.rs`, `crates/hcsmith-core/src/modstack/subsurf.rs` | Edge sharpness and non-manifold rules of the uniform Catmull-Clark refinement. The SUBSURF modifier row: see `docs/ported/modstack_msd.md`. |
| SciPy (`ndimage/src/ni_morphology.c`), https://scipy.org | BSD-3-Clause | `crates/hcsmith-bake/src/edt.rs` | Exact Euclidean distance transform with feature indices (same tie rule). |
| The owner's game tools (projection retexture; clothing studio drape, `metric_relax`, cloth constraints, body GLB read; clothing studio live solver `live-worker.js`) | GPL-3.0-or-later: ported from the owner's game tools; relicensed GPL-3.0-or-later by the copyright owner, 2026-12-08 | `crates/hcsmith-bake/src/project.rs`, `project_op.rs`, `edt.rs`; `crates/hcsmith-cloth/src/drape.rs`, `xpbd.rs`, `sdf.rs`, `npz.rs` | See `docs/ported/bake.md` and `docs/ported/cloth.md`. |
| Blender 5.2.0 add-ons and I/O code: `io_scene_fbx`, `io_anim_bvh`, `io_curve_svg`, `io_mesh_uv_layout`; `io/wavefront_obj`, `io/ply` (C++); `geometry/intern/uv_pack.cc`, `blenlib` `boxpack_2d.cc`, `convexhull_2d.cc`, `scanfill.cc`, `delaunay_2d.cc`; the armature, action and F-curve code | GPL-2.0-or-later | `crates/hcsmith-fbx`, `crates/hcsmith-formats`, `crates/hcsmith-image/src/uv_layout.rs`, `crates/hcsmith-core/src/addons/` (`svg`, `uv_pack`), `delaunay.rs`, `armature/`, `action/`, `render/frames.rs` (`BLI_path_frame`, `ffmpeg_filepath_get`, `RE_RenderAnim`), `crates/hcsmith-py` | Each ported Rust or Python file names its Blender source in its head comment. |
| Blender 5.2.0 modifiers (MODSTACK lane MS-C): `MOD_smooth.cc`, `MOD_solidify_extrude.cc`, `MOD_solidify_nonmanifold.cc`, `MOD_weighted_normal.cc`, `MOD_wireframe.cc` with `bmesh_wireframe.cc`, `MOD_weld.cc` with `mesh_merge_verts.cc`, `kdtree_calc_duplicates_fast` | GPL-2.0-or-later | `crates/hcsmith-core/src/modstack/` (`smooth`, `solidify`, `solidify_nm`, `weighted_normal`, `wireframe`, `weld`, `msc_common`), `kdtree.rs` | See `docs/ported/modstack-msc.md`. |
| glTF-Blender-IO (the glTF add-on of Blender 5.2.0, `io_scene_gltf2`) | Apache-2.0 | `crates/hcsmith-core/src/armature/gltf_io.rs`, `action/`, `crates/hcsmith-py/python/hcsmith/_material.py` | Importer node and skin rules, animation import and export, material export. |
| Tissue 0.3.76 (Alessandro Zomparelli) | GPL-3.0-or-later | `crates/hcsmith-core/src/addons/curvature.rs`, `tessellate.rs` | See `docs/ported/surface.md`. |
| Ucupaint 3.0.2 | GPL-3.0-or-later | `crates/hcsmith-bake/src/texlayers/` | Layer stack model. See `docs/ported/surface.md`. |
| Blender 5.2.0 modifiers of lane MS-D (`MOD_subsurf.cc`, `subdiv_foreach.cc`, `subdiv_mesh.cc`, `mesh_mapping.cc`, `MOD_remesh.cc`, `mesh_remesh_voxel.cc`, `MOD_datatransfer.cc`, `data_transfer.cc`, `mesh_remap.cc`, `MOD_cloth.cc`, `MOD_collision.cc`, `cloth.cc` `clothModifier_do`, `pointcache.cc`, `math_vector_inline.cc` `interp_cubic_v3`, `SIM_mass_spring.cc` (timescale), `collision.cc`, `rna_cloth.cc`, `rna_object_force.cc`) | GPL-2.0-or-later | `crates/hcsmith-core/src/modstack/subsurf.rs`, `remesh.rs`, `datatransfer.rs`, `crates/hcsmith-py/python/hcsmith/_mod_msd.py`, `_mod_msd_cloth.py`, `crates/hcsmith-cloth/src/mesh_op.rs` | See `docs/ported/modstack_msd.md`. |
| UVgami 2.5.0 (pack options and pack steps; the UVgami engine binary is not ported) | GPL-3.0-or-later | `crates/hcsmith-core/src/addons/uv_pack.rs`, `uv_pack/` | |
| AnimAide 1.2.0 (`curve_tools`) | GPL-3.0-or-later | `crates/hcsmith-core/src/action/edit.rs` | |
| Material Combiner 2.1.3 (Shotariya) | MIT | `crates/hcsmith-image/src/atlas.rs`, `atlas_pack.rs` | |
| Manifold v3.5.2 (The Manifold Authors), vendored C++, the version that Blender 5.2.0 links | Apache-2.0 (`src/svd.h`: MIT; `src/disjoint_sets.h`: zlib-style) | `crates/hcsmith-manifold/manifold-3.5.2/` (licence text in `LICENSE` there) | The MANIFOLD solver of the BOOLEAN modifier. Built with the `cc` crate, static, without TBB. Version, URL, MD5 and SHA-256 in `crates/hcsmith-manifold/VENDOR.md`. |
| xatlas (Jonathan Young), vendored C++ | MIT | `crates/hcsmith-core/src/addons/xatlas/vendor/` (licence text in `LICENSE` there) | Built with the `cc` crate. |
| NumPy `.npy`/`.npz` file format, RFC 1951 (deflate) | format specifications | `crates/hcsmith-cloth/src/npz.rs` | New code that reads and writes the formats. No code copied. |

Methods from published papers (no code copied): Liepa 2003 hole filling (`holefill.rs`), LSCM, Levy et al. 2002
(`uvunwrap.rs`), MikkTSpace through the `bevy_mikktspace` crate (`crates/hcsmith-bake/src/tangent.rs`).

Not included: a port of the Spring Bones add-on (Artell, `spring_bones.py` 1.10.10, op `spring_bake`). The upstream
repository https://github.com/artellblender/springbones has no LICENSE file and states no licence (checked 2026-12-08;
no licence text in the add-on file either). Without a licence grant the port cannot be published under GPL-3.0-or-later,
so it is not in this repository.

## Rust crates (from `Cargo.lock`)

Made with `cargo metadata --locked`. The `license` field of each crate:

| Crate | Version | Licence | Repository |
|---|---|---|---|
| `adler2` | 2.0.1 | 0BSD OR MIT OR Apache-2.0 | https://github.com/oyvindln/adler2 |
| `autocfg` | 1.5.1 | Apache-2.0 OR MIT | https://github.com/cuviper/autocfg |
| `base64` | 0.22.1 | MIT OR Apache-2.0 | https://github.com/marshallpierce/rust-base64 |
| `bevy_mikktspace` | 1.0.0 | Zlib AND (MIT OR Apache-2.0) | https://github.com/bevyengine/bevy_mikktspace |
| `bitflags` | 2.13.2 | MIT OR Apache-2.0 | https://github.com/bitflags/bitflags |
| `boolmesh` | 0.2.3 | MPL-2.0 | https://github.com/komietty/boolmesh |
| `bytemuck` | 1.25.2 | Zlib OR Apache-2.0 OR MIT | https://github.com/Lokathor/bytemuck |
| `byteorder-lite` | 0.1.0 | Unlicense OR MIT | https://github.com/image-rs/byteorder-lite |
| `cc` | 1.13.0 | MIT OR Apache-2.0 | https://github.com/rust-lang/cc-rs |
| `cfg-if` | 1.0.5 | MIT OR Apache-2.0 | https://github.com/rust-lang/cfg-if |
| `crc32fast` | 1.5.6 | MIT OR Apache-2.0 | https://github.com/srijs/rust-crc32fast |
| `crossbeam-deque` | 0.8.8 | MIT OR Apache-2.0 | https://github.com/crossbeam-rs/crossbeam |
| `crossbeam-epoch` | 0.9.21 | MIT OR Apache-2.0 | https://github.com/crossbeam-rs/crossbeam |
| `crossbeam-utils` | 0.8.23 | MIT OR Apache-2.0 | https://github.com/crossbeam-rs/crossbeam |
| `either` | 1.19.0 | MIT OR Apache-2.0 | https://github.com/rayon-rs/either |
| `equivalent` | 1.0.3 | Apache-2.0 OR MIT | https://github.com/indexmap-rs/equivalent |
| `fdeflate` | 0.3.7 | MIT OR Apache-2.0 | https://github.com/image-rs/fdeflate |
| `find-msvc-tools` | 0.1.17 | MIT OR Apache-2.0 | https://github.com/rust-lang/cc-rs |
| `flate2` | 1.1.11 | MIT OR Apache-2.0 | https://github.com/rust-lang/flate2-rs |
| `float-cmp` | 0.10.0 | MIT | https://github.com/mikedilger/float-cmp |
| `foldhash` | 0.2.0 | Zlib | https://github.com/orlp/foldhash |
| `getrandom` | 0.4.4 | MIT OR Apache-2.0 | https://github.com/rust-random/getrandom |
| `glam` | 0.32.1 | MIT OR Apache-2.0 | https://github.com/bitshifter/glam-rs |
| `hashbrown` | 0.17.2 | MIT OR Apache-2.0 | https://github.com/rust-lang/hashbrown |
| `heck` | 0.5.0 | MIT OR Apache-2.0 | https://github.com/withoutboats/heck |
| `image` | 0.25.10 | MIT OR Apache-2.0 | https://github.com/image-rs/image |
| `image-webp` | 0.2.5 | MIT OR Apache-2.0 | https://github.com/image-rs/image-webp |
| `indexmap` | 2.14.2 | Apache-2.0 OR MIT | https://github.com/indexmap-rs/indexmap |
| `itoa` | 1.0.19 | MIT OR Apache-2.0 | https://github.com/dtolnay/itoa |
| `jobserver` | 0.1.35 | MIT OR Apache-2.0 | https://github.com/rust-lang/jobserver-rs |
| `libc` | 0.2.191 | MIT OR Apache-2.0 | https://github.com/rust-lang/libc |
| `memchr` | 2.8.4 | Unlicense OR MIT | https://github.com/BurntSushi/memchr |
| `meshopt` | 0.7.0 | MIT OR Apache-2.0 | https://github.com/gwihlidal/meshopt-rs |
| `miniz_oxide` | 0.8.9 | MIT OR Zlib OR Apache-2.0 | https://github.com/Frommi/miniz_oxide/tree/master/miniz_oxide |
| `miniz_oxide` | 0.9.1 | MIT OR Zlib OR Apache-2.0 | https://github.com/Frommi/miniz_oxide/tree/master/miniz_oxide |
| `moxcms` | 0.8.1 | BSD-3-Clause OR Apache-2.0 | https://github.com/awxkee/moxcms.git |
| `num-bigint` | 0.4.8 | MIT OR Apache-2.0 | https://github.com/rust-num/num-bigint |
| `num-integer` | 0.1.47 | MIT OR Apache-2.0 | https://github.com/rust-num/num-integer |
| `num-rational` | 0.4.2 | MIT OR Apache-2.0 | https://github.com/rust-num/num-rational |
| `num-traits` | 0.2.19 | MIT OR Apache-2.0 | https://github.com/rust-num/num-traits |
| `once_cell` | 1.21.4 | MIT OR Apache-2.0 | https://github.com/matklad/once_cell |
| `png` | 0.18.1 | MIT OR Apache-2.0 | https://github.com/image-rs/image-png |
| `portable-atomic` | 1.15.0 | Apache-2.0 OR MIT | https://github.com/taiki-e/portable-atomic |
| `proc-macro2` | 1.0.107 | MIT OR Apache-2.0 | https://github.com/dtolnay/proc-macro2 |
| `pxfm` | 0.1.30 | BSD-3-Clause OR Apache-2.0 | https://github.com/awxkee/pxfm |
| `pyo3` | 0.30.1 | MIT OR Apache-2.0 | https://github.com/pyo3/pyo3 |
| `pyo3-build-config` | 0.30.1 | MIT OR Apache-2.0 | https://github.com/pyo3/pyo3 |
| `pyo3-ffi` | 0.30.1 | MIT OR Apache-2.0 | https://github.com/pyo3/pyo3 |
| `pyo3-macros` | 0.30.1 | MIT OR Apache-2.0 | https://github.com/pyo3/pyo3 |
| `pyo3-macros-backend` | 0.30.1 | MIT OR Apache-2.0 | https://github.com/pyo3/pyo3 |
| `quick-error` | 2.0.1 | MIT/Apache-2.0 | http://github.com/tailhook/quick-error |
| `quote` | 1.0.47 | MIT OR Apache-2.0 | https://github.com/dtolnay/quote |
| `r-efi` | 7.2.0 | MIT OR Apache-2.0 OR LGPL-2.1-or-later | https://github.com/r-efi/r-efi |
| `rayon` | 1.12.0 | MIT OR Apache-2.0 | https://github.com/rayon-rs/rayon |
| `rayon-core` | 1.13.0 | MIT OR Apache-2.0 | https://github.com/rayon-rs/rayon |
| `serde` | 1.0.229 | MIT OR Apache-2.0 | https://github.com/serde-rs/serde |
| `serde_core` | 1.0.229 | MIT OR Apache-2.0 | https://github.com/serde-rs/serde |
| `serde_derive` | 1.0.229 | MIT OR Apache-2.0 | https://github.com/serde-rs/serde |
| `serde_json` | 1.0.157 | MIT OR Apache-2.0 | https://github.com/serde-rs/json |
| `shlex` | 2.0.1 | MIT OR Apache-2.0 | https://github.com/comex/rust-shlex |
| `simd-adler32` | 0.3.10 | MIT | https://github.com/mcountryman/simd-adler32 |
| `syn` | 3.0.10 | MIT OR Apache-2.0 | https://github.com/dtolnay/syn |
| `target-lexicon` | 0.13.6 | Apache-2.0 WITH LLVM-exception | https://github.com/bytecodealliance/target-lexicon |
| `thiserror` | 2.0.21 | MIT OR Apache-2.0 | https://github.com/dtolnay/thiserror |
| `thiserror-impl` | 2.0.21 | MIT OR Apache-2.0 | https://github.com/dtolnay/thiserror |
| `unicode-ident` | 1.0.27 | (MIT OR Apache-2.0) AND Unicode-3.0 | https://github.com/dtolnay/unicode-ident |
| `zlib-rs` | 0.6.9 | Zlib | https://github.com/trifectatechfoundation/zlib-rs |
| `zmij` | 1.0.23 | MIT | https://github.com/dtolnay/zmij |
| `zune-core` | 0.5.4 | MIT OR Apache-2.0 OR Zlib | https://github.com/etemesi254/zune-image |
| `zune-jpeg` | 0.5.15 | MIT OR Apache-2.0 OR Zlib | https://github.com/etemesi254/zune-image/tree/dev/crates/zune-jpeg |

Notes:

- `boolmesh` (MPL-2.0) is used as a library without changes. MPL-2.0 section 3.3 lets it be combined with GPL code. It is used by the CSG op (`model.rs`, `csgtools.rs`); the BOOLEAN modifier uses Manifold.
- `meshopt` includes the meshoptimizer C++ library (MIT).
- `bevy_mikktspace` is a Rust port of the MikkTSpace reference (Zlib) with MIT OR Apache-2.0 changes.

## Tools that are not part of the binary

| Tool | Licence | Use |
|---|---|---|
| `tools/validator` uses the Khronos `gltf-validator` npm package | Apache-2.0 | Optional glTF validation of test outputs. `npm install` gets it; it is not in this repository. |
| Blender (`blender -b`) | GPL-3.0-or-later (binary) | Optional: the `blender` op and the parity oracles call an installed Blender. No Blender binary is in this repository. |
