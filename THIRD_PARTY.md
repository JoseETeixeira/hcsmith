# Third-party code and licences

hcsmith is licensed under the GNU General Public License, version 3 or (at your option) any later version
(SPDX: `GPL-3.0-or-later`, full text in `LICENSE`). The list below gives every source of ported code and
every dependency, with its licence. All of these licences are compatible with GPL-3.0-or-later.

Why GPL-3.0 and not GPL-2.0: the ported Blender code is GPL-2.0-or-later, and the ported Cycles code is
Apache-2.0 (one source, `kernel/svm/noise.h`, is BSD-3-Clause). Apache-2.0 code can be combined with GPL-3.0 code, but not with GPL-2.0-only code. Thus the
combined work is GPL-3.0-or-later. Blender itself uses the same rule for its binaries.

## Ported source code

| Source | Licence | Where in hcsmith | Details |
|---|---|---|---|
| Blender 5.2.0 (commit `fbe6228`), https://www.blender.org | GPL-2.0-or-later | `crates/hcsmith-core` (BVH overlap, triangle test, `modstack/decimate.rs`, `modstack/decimate_unsubdivide.rs`, `modstack/boolean.rs`, `modstack/boolean/cdt.rs`, `modstack/boolean/exact.rs`, `modstack/boolean/mesh_intersect.rs`, `modstack/boolean/mesh_boolean.rs`, `modstack/boolean/mesh_arr.rs`, `modstack/boolean/manifold.rs`, `modstack/boolean/bli_map.rs`, `modstack/mesh_merge_customdata.rs`, `render/workbench.rs`, `render/studiolight.rs`, `render/camera.rs`; data copied from Blender: `render/studiolights/*.sl`, `render/workbench_data/blue_noise_64x64_rg.f32` from `eevee_lut.cc`), `crates/hcsmith-image/src/save.rs` (image save, `save_as_render`), `crates/hcsmith-core/src/render/engines.rs` (8-bit write of a render, dither), `crates/hcsmith-py/python/hcsmith/_render_workbench.py`, `crates/hcsmith-py/python/hcsmith/_mod_msa.py`, `crates/hcsmith-py/python/hcsmith/_mod_msb.py` (MOD_boolean.cc), `crates/hcsmith-bake`, `crates/hcsmith-cloth`, `crates/hcsmith-sculpt` | One row for each ported function in `docs/ported/core.md`, `bake.md`, `cloth.md`, `sculpt.md`, `render_workbench.md`. Each ported Rust function names its Blender source in its doc comment. |
| Cycles (part of Blender 5.2.0, `intern/cycles`) | Apache-2.0 | `crates/hcsmith-bake/src/ggx.rs`, `passes.rs`, `light.rs`, `combined.rs`, `nodes.rs`, `texlayers/image.rs`, `texlayers/noise.rs` (hash, fBM and Noise Texture node; not the `noise.h` part, see the next row) | GGX energy tables (copied values, notice kept), Principled BSDF closure weights, AO integration, the light bake passes `diffuse` and `combined` (lights, Principled closures, GGX, pass rules), SVM shader nodes and image lookup for the node-tree emission bake. See `docs/ported/bake.md`. |
| Cycles `kernel/svm/noise.h` (part of Blender 5.2.0; adapted code from Open Shading Language) | BSD-3-Clause; Copyright 2009-2010 Sony Pictures Imageworks Inc., et al. All Rights Reserved; Copyright 2011-2022 Blender Foundation | `crates/hcsmith-bake/src/texlayers/noise.rs` (`fade`, `negate_if`, `grad3`, `tri_mix`, `perlin_3d`, `snoise_3d`) | Scalar Perlin noise. The file keeps the copyright notice, the conditions and the disclaimer of the source. |
| OpenVDB 13 (`tools/MeshToVolume.h`, `math/FiniteDifference.h`, `tools/VolumeToMesh.h` by behaviour; for the REMESH modifier also `math/Proximity.cc`, `tools/SignedFloodFill.h`, `tools/Prune.h` and the `VolumeToMesh.h` tables, line by line), https://www.openvdb.org | Apache-2.0 (releases before 11.0: MPL-2.0) | `crates/hcsmith-sculpt/src/remesh.rs`, `crates/hcsmith-core/src/modstack/remesh.rs`, `remesh_tables.rs` | Mesh to level set and level set to mesh steps of the voxel remesh. See `docs/ported/sculpt.md` and `docs/ported/modstack_msd.md`. |
| OpenSubdiv (`far/topologyRefinerFactory.cpp`, `vtr/level.cpp`, Catmark masks by rule; 3.7 refinement, limit masks and face-varying rules), https://graphics.pixar.com/opensubdiv | Modified Apache 2.0 (Pixar) | `crates/hcsmith-sculpt/src/subdiv.rs`, `crates/hcsmith-core/src/modstack/subsurf.rs` | Edge sharpness and non-manifold rules of the uniform Catmull-Clark refinement. The SUBSURF modifier row: see `docs/ported/modstack_msd.md`. |
| SciPy (`ndimage/src/ni_morphology.c`), https://scipy.org | BSD-3-Clause | `crates/hcsmith-bake/src/edt.rs` | Exact Euclidean distance transform with feature indices (same tie rule). |
| The owner's game tools (projection retexture; clothing studio drape, `metric_relax`, cloth constraints, body GLB read; clothing studio live solver `live-worker.js`) | GPL-3.0-or-later: ported from the owner's game tools; relicensed GPL-3.0-or-later by the copyright owner, 2026-12-08 | `crates/hcsmith-bake/src/project.rs`, `project_op.rs`, `edt.rs`; `crates/hcsmith-cloth/src/drape.rs`, `xpbd.rs`, `sdf.rs`, `npz.rs` | See `docs/ported/bake.md` and `docs/ported/cloth.md`. |
| Blender 5.2.0 add-ons and I/O code: `io_scene_fbx`, `io_anim_bvh`, `io_curve_svg`, `io_mesh_uv_layout`; `io/wavefront_obj`, `io/ply` (C++); `geometry/intern/uv_pack.cc`, `blenlib` `boxpack_2d.cc`, `convexhull_2d.cc`, `scanfill.cc`, `delaunay_2d.cc`; the armature, action and F-curve code | GPL-2.0-or-later | `crates/hcsmith-fbx`, `crates/hcsmith-formats`, `crates/hcsmith-image/src/uv_layout.rs`, `crates/hcsmith-core/src/addons/` (`svg`, `uv_pack`), `delaunay.rs`, `armature/`, `action/`, `render/frames.rs` (`BLI_path_frame`, `ffmpeg_filepath_get`, `RE_RenderAnim`), `crates/hcsmith-py` | Each ported Rust or Python file names its Blender source in its head comment. |
| Blender 5.2.0 modifiers (MODSTACK lane MS-C): `MOD_smooth.cc`, `MOD_solidify_extrude.cc`, `MOD_solidify_nonmanifold.cc`, `MOD_weighted_normal.cc`, `MOD_wireframe.cc` with `bmesh_wireframe.cc`, `MOD_weld.cc` with `mesh_merge_verts.cc`, `kdtree_calc_duplicates_fast` | GPL-2.0-or-later | `crates/hcsmith-core/src/modstack/` (`smooth`, `solidify`, `solidify_nm`, `weighted_normal`, `wireframe`, `weld`, `msc_common`), `kdtree.rs` | See `docs/ported/modstack-msc.md`. |
| glTF-Blender-IO (the glTF add-on of Blender 5.2.0, `io_scene_gltf2`) | Apache-2.0 | `crates/hcsmith-core/src/armature/gltf_io.rs`, `action/`, `crates/hcsmith-py/python/hcsmith/_material.py` | Importer node and skin rules, animation import and export, material export. |
| Tissue 0.3.76 (Alessandro Zomparelli) | GPL-3.0-or-later | `crates/hcsmith-core/src/addons/curvature.rs`, `tessellate.rs` | See `docs/ported/surface.md`. |
| Ucupaint 3.0.2 | GPL-3.0-or-later | `crates/hcsmith-bake/src/texlayers/` | Layer stack model. See `docs/ported/surface.md`. |
| Angelo 2.3.0 (a Blender fork, commit `5df0ba60`), https://github.com/call-me-sensei-app/angelo | GPL-2.0-or-later (`editors/object/object_add.cc`), BSD-3-Clause (`intern/cycles/kernel/svm/noise.h`) | `crates/hcsmith-core/src/scene.rs` (`select_objects_many`), `ops.rs` (`run_one` change matching), `crates/hcsmith-bake/src/texlayers/noise.rs` (`snoise_3d`) | Techniques only, no copied code: one scene pass with hash lookups for many selected objects (`object_delete_exec`), and the `snoise` wrap fast path for \|p\| < 100000. The results are bit-identical to the code before. |
| Blender 5.2.0 modifiers of lane MS-D (`MOD_subsurf.cc`, `subdiv_foreach.cc`, `subdiv_mesh.cc`, `mesh_mapping.cc`, `MOD_remesh.cc`, `mesh_remesh_voxel.cc`, `MOD_datatransfer.cc`, `data_transfer.cc`, `mesh_remap.cc`, `MOD_cloth.cc`, `MOD_collision.cc`, `cloth.cc` `clothModifier_do`, `pointcache.cc`, `math_vector_inline.cc` `interp_cubic_v3`, `SIM_mass_spring.cc` (timescale), `collision.cc`, `rna_cloth.cc`, `rna_object_force.cc`) | GPL-2.0-or-later | `crates/hcsmith-core/src/modstack/subsurf.rs`, `remesh.rs`, `datatransfer.rs`, `crates/hcsmith-py/python/hcsmith/_mod_msd.py`, `_mod_msd_cloth.py`, `crates/hcsmith-cloth/src/mesh_op.rs` | See `docs/ported/modstack_msd.md`. |
| UVgami 2.5.0 (pack options and pack steps; the UVgami engine binary is not ported) | GPL-3.0-or-later | `crates/hcsmith-core/src/addons/uv_pack.rs`, `uv_pack/` | |
| AnimAide 1.2.0 (`curve_tools`) | GPL-3.0-or-later | `crates/hcsmith-core/src/action/edit.rs` | |
| Material Combiner 2.1.3 (Shotariya) | MIT | `crates/hcsmith-image/src/atlas.rs`, `atlas_pack.rs` | |
| Manifold v3.5.2 (The Manifold Authors), vendored C++, the version that Blender 5.2.0 links | Apache-2.0 (`src/svd.h`: MIT; `src/disjoint_sets.h`: zlib-style) | `crates/hcsmith-manifold/manifold-3.5.2/` (licence text in `LICENSE` there) | The MANIFOLD solver of the BOOLEAN modifier. Built with the `cc` crate, static, without TBB. Version, URL, MD5 and SHA-256 in `crates/hcsmith-manifold/VENDOR.md`. |
| xatlas (Jonathan Young), vendored C++ | MIT | `crates/hcsmith-core/src/addons/xatlas/vendor/` (licence text in `LICENSE` there) | Built with the `cc` crate. |
| NVIDIA MotionBricks v0.2.0 (commit `54fc563`), https://github.com/NVlabs/motionbricks. SPDX notice: "Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved." | Apache-2.0 | `crates/hcsmith-motion/src/soma.rs`, `xf.rs` | SOMA pose encode, output decode, endpoint correction, conditions and engine flow (`motionbricks/model/soma/kernels.py`, `soma/engine.py`, `model/engine.py`, `model/generation.py`, `model/kernels.py`, `model/config.py`, `model/contract.py`, `utils/pose_utils.py`); Warp float32 quaternion order (`warp/native/quat.h`, Apache-2.0); two-bone IK (`motionbricks/animation/ik.py`) in `crates/hcsmith-motion/src/footlock.rs`. See `docs/ported/motion.md`. |
| Daniel Holden, Motion-Matching `ik_two_bone` (via MotionBricks `ik.py`), https://github.com/orangeduck/Motion-Matching. "Copyright (c) 2021 Daniel Holden" | MIT | `crates/hcsmith-motion/src/footlock.rs` (`solve_two_bone_ik`) | Two-joint IK method; MotionBricks keeps this notice in `licenses/Daniel-Holden-MIT-LICENSE.txt`. |
| NumPy `.npy`/`.npz` file format, RFC 1951 (deflate) | format specifications | `crates/hcsmith-cloth/src/npz.rs` | New code that reads and writes the formats. No code copied. |
| Blender 5.2.0 EEVEE (`draw/engines/eevee/eevee_light.cc`, `shaders/eevee_light_lib.bsl.hh`, `eevee_light_eval.bsl.hh`, `eevee_ltc_lib.bsl.hh`, `eevee_film.cc`, `eevee_sampling.cc`), `blenlib` `BLI_math_base.h` (`unit_float_to_uchar_clamp`), `imbuf/opencolorio/intern/ocio_impl.cc` (`createDisplayProcessor` order) | GPL-2.0-or-later | `crates/hcsmith-render/src/lights.rs`, `pbr.rs`, `agx.rs` | Light units, influence radius, LTC quad and disk integrals, film filter and TAA jitter, display processor order. See `docs/ported/render.md`. |
| OpenColorIO 2.5.0 (`src/OpenColorIO/SSE.h`, `ops/log/LogOpCPU.cpp`, `ops/lut3d/Lut3DOpCPU.cpp`, `ops/lut1d/Lut1DOpCPU.cpp`, `ops/gamma/GammaOpCPU.cpp`, `ops/cdl/CDLOpCPU.cpp`, `ops/gradingtone/GradingTone.cpp`, `GradingToneOpCPU.cpp`, `ops/gradingprimary/GradingPrimaryOpCPU.cpp`, `ops/gamma/GammaOpUtils.cpp`), https://opencolorio.org | BSD-3-Clause; Copyright Contributors to the OpenColorIO Project | `crates/hcsmith-render/src/agx.rs`, `crates/hcsmith-image/src/color.rs` | CPU math of the ops that the Blender 5.2 config uses for the AgX, Filmic and Standard views (log, tetrahedral and 1D LUT, MonCurve, CDL, GradingTone shadows, GradingPrimary), with the SSE fast log2, exp2 and power of OPTIMIZATION_DEFAULT (in `color.rs`). See `docs/ported/render.md`. Both files keep the copyright notice, the conditions and the disclaimer of the source; the full text is in "Licence notices" below. |
| Blender 5.2.0 (commit `fbe6228`) colour management data: `release/datafiles/colormanagement/config.ocio` (matrices and constants) and 10 LUT files (list in "Embedded colour management data" below). Upstream authors: AgX by Troy Sobotka (https://github.com/sobotka/AgX) and Zijun Eary Zhou, Mark Faderbauer, Sakari Kapanen (https://github.com/EaryChow/AgX); Filmic by Troy James Sobotka (https://github.com/sobotka/filmic-blender) | GPL-2.0-or-later (the licence of the Blender source tree; the files have no SPDX line of their own) | `crates/hcsmith-render/data/*.lut` (embedded in the default build), `crates/hcsmith-render/src/agx.rs` (config constants) | Owner decision A (2026-12-10): shipped embedded under the licence of the Blender source tree. See below. |

Methods from published papers (no code copied): Liepa 2003 hole filling (`holefill.rs`), LSCM, Levy et al. 2002
(`uvunwrap.rs`), MikkTSpace through the `bevy_mikktspace` crate (`crates/hcsmith-bake/src/tangent.rs`).

Not included: a port of the Spring Bones add-on (Artell, `spring_bones.py` 1.10.10, op `spring_bake`). The upstream
repository https://github.com/artellblender/springbones has no LICENSE file and states no licence (checked 2026-12-08;
no licence text in the add-on file either). Without a licence grant the port cannot be published under GPL-3.0-or-later,
so it is not in this repository.

## Licence notices

The BSD-3-Clause licence of OpenColorIO 2.5.0 (https://github.com/AcademySoftwareFoundation/OpenColorIO/blob/v2.5.0/LICENSE).
It applies to the ported OpenColorIO code in `crates/hcsmith-render/src/agx.rs` and `crates/hcsmith-image/src/color.rs`.

```text
Copyright Contributors to the OpenColorIO Project.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are
met:

* Redistributions of source code must retain the above copyright
  notice, this list of conditions and the following disclaimer.
* Redistributions in binary form must reproduce the above copyright
  notice, this list of conditions and the following disclaimer in the
  documentation and/or other materials provided with the distribution.
* Neither the name of the copyright holder nor the names of its
  contributors may be used to endorse or promote products derived from
  this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
"AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

## Embedded colour management data

The default build of `hcsmith-render` (Cargo feature `embedded-luts`, on by default) embeds the LUT values of
10 files of the Blender 5.2.0 source tree (commit `fbe6228`). The files have no `SPDX-License-Identifier` line,
and the Blender `license.md` has no row for them. Thus the licence of the Blender source tree applies to them:
GPL-2.0-or-later (Blender `copyright.txt`: "either version 2 of the License, or (at your option) any later
version"). GPL-2.0-or-later is compatible with GPL-3.0-or-later. hcsmith uses the "or later" option, so the
GPL-3.0 text in `LICENSE` is the licence text that ships. No other licence text is necessary.

Notes on the source: the header of `config.ocio` names `ocio-license.txt`, but that file is not in the v5.2.0
tree. The two upstream AgX and Filmic repositories state no licence (examined 2026-12-10). The project owner
decided on 2026-12-10 to ship the data under the licence of the Blender source tree (decision A).

Each `.lut` file is zlib data of the float32 values of one source file, made by `crates/hcsmith-render/data/make_luts.py`
(format in that file). The option `ocio_dir` and the environment variable `HCSMITH_OCIO_DIR` can replace the
embedded copy with the files of a Blender install. SHA-256 (first 16 hex digits) of the Blender 5.2.0 file and of the
`.lut` file:

| hcsmith file (`crates/hcsmith-render/data/`) | Blender source path | Blender version | Licence | SPDX | SHA-256 source | SHA-256 `.lut` |
|---|---|---|---|---|---|---|
| `agx_base_srgb.lut` | `release/datafiles/colormanagement/luts/AgX_Base_sRGB.cube` | 5.2.0 (`fbe6228`) | GNU GPL v2 or later | `GPL-2.0-or-later` | `e707a36f3e90ee79` | `27cb3d85ac95ff5d` |
| `luminance_compensation_bt2020.lut` | `release/datafiles/colormanagement/luts/luminance_compensation_bt2020.cube` | 5.2.0 (`fbe6228`) | GNU GPL v2 or later | `GPL-2.0-or-later` | `e3f5adcd8c08f77a` | `f91f1db0a5806709` |
| `filmic_desat_33.lut` | `release/datafiles/colormanagement/filmic/filmic_desat_33.cube` | 5.2.0 (`fbe6228`) | GNU GPL v2 or later | `GPL-2.0-or-later` | `77776b30ffc12d3d` | `425d66f471461838` |
| `filmic_to_0-35_1-30.lut` | `release/datafiles/colormanagement/filmic/filmic_to_0-35_1-30.spi1d` | 5.2.0 (`fbe6228`) | GNU GPL v2 or later | `GPL-2.0-or-later` | `0ea26b926904d395` | `393af4f5c3f65fd9` |
| `filmic_to_0-48_1-09.lut` | `release/datafiles/colormanagement/filmic/filmic_to_0-48_1-09.spi1d` | 5.2.0 (`fbe6228`) | GNU GPL v2 or later | `GPL-2.0-or-later` | `c165ededf8613a4b` | `79d09715fc49b142` |
| `filmic_to_0-60_1-04.lut` | `release/datafiles/colormanagement/filmic/filmic_to_0-60_1-04.spi1d` | 5.2.0 (`fbe6228`) | GNU GPL v2 or later | `GPL-2.0-or-later` | `d6eb719914486271` | `0a82befcbe43f911` |
| `filmic_to_0-70_1-03.lut` | `release/datafiles/colormanagement/filmic/filmic_to_0-70_1-03.spi1d` | 5.2.0 (`fbe6228`) | GNU GPL v2 or later | `GPL-2.0-or-later` | `ff0e4cd3745c3d68` | `b0971a13ac7d92b4` |
| `filmic_to_0-85_1-011.lut` | `release/datafiles/colormanagement/filmic/filmic_to_0-85_1-011.spi1d` | 5.2.0 (`fbe6228`) | GNU GPL v2 or later | `GPL-2.0-or-later` | `49611d68ea8d7fb4` | `5e4b667b93213fda` |
| `filmic_to_0.99_1-0075.lut` | `release/datafiles/colormanagement/filmic/filmic_to_0.99_1-0075.spi1d` | 5.2.0 (`fbe6228`) | GNU GPL v2 or later | `GPL-2.0-or-later` | `b75f1de373e704c7` | `e5f51ea52f781869` |
| `filmic_to_1.20_1-00.lut` | `release/datafiles/colormanagement/filmic/filmic_to_1.20_1-00.spi1d` | 5.2.0 (`fbe6228`) | GNU GPL v2 or later | `GPL-2.0-or-later` | `9bdef6f44239b090` | `22a1c8b219a04fcb` |

## Rust crates (from `Cargo.lock`)

Made with `cargo metadata --locked`. The `license` field of each crate:

| Crate | Version | Licence | Repository |
|---|---|---|---|
| `adler2` | 2.0.1 | 0BSD OR MIT OR Apache-2.0 | https://github.com/oyvindln/adler2 |
| `autocfg` | 1.5.1 | Apache-2.0 OR MIT | https://github.com/cuviper/autocfg |
| `base64` | 0.22.1 | MIT OR Apache-2.0 | https://github.com/marshallpierce/rust-base64 |
| `bevy_mikktspace` | 1.0.0 | Zlib AND (MIT OR Apache-2.0) | https://github.com/bevyengine/bevy_mikktspace |
| `bit_field` | 0.10.4 | MIT OR Apache-2.0 | https://github.com/phil-opp/rust-bit-field |
| `bitflags` | 2.13.2 | MIT OR Apache-2.0 | https://github.com/bitflags/bitflags |
| `block-buffer` | 0.10.4 | MIT OR Apache-2.0 | https://github.com/RustCrypto/utils |
| `boolmesh` | 0.2.3 | MPL-2.0 | https://github.com/komietty/boolmesh |
| `bytemuck` | 1.25.2 | Zlib OR Apache-2.0 OR MIT | https://github.com/Lokathor/bytemuck |
| `byteorder-lite` | 0.1.0 | Unlicense OR MIT | https://github.com/image-rs/byteorder-lite |
| `cc` | 1.13.0 | MIT OR Apache-2.0 | https://github.com/rust-lang/cc-rs |
| `cfg-if` | 1.0.5 | MIT OR Apache-2.0 | https://github.com/rust-lang/cfg-if |
| `cpufeatures` | 0.2.17 | MIT OR Apache-2.0 | https://github.com/RustCrypto/utils |
| `crc32fast` | 1.5.6 | MIT OR Apache-2.0 | https://github.com/srijs/rust-crc32fast |
| `crossbeam-deque` | 0.8.8 | MIT OR Apache-2.0 | https://github.com/crossbeam-rs/crossbeam |
| `crossbeam-epoch` | 0.9.21 | MIT OR Apache-2.0 | https://github.com/crossbeam-rs/crossbeam |
| `crossbeam-utils` | 0.8.23 | MIT OR Apache-2.0 | https://github.com/crossbeam-rs/crossbeam |
| `crunchy` | 0.2.4 | MIT | https://github.com/eira-fransham/crunchy |
| `crypto-common` | 0.1.7 | MIT OR Apache-2.0 | https://github.com/RustCrypto/traits |
| `digest` | 0.10.7 | MIT OR Apache-2.0 | https://github.com/RustCrypto/traits |
| `either` | 1.19.0 | MIT OR Apache-2.0 | https://github.com/rayon-rs/either |
| `equivalent` | 1.0.3 | Apache-2.0 OR MIT | https://github.com/indexmap-rs/equivalent |
| `exr` | 1.74.3 | BSD-3-Clause | https://github.com/johannesvollmer/exrs |
| `fdeflate` | 0.3.7 | MIT OR Apache-2.0 | https://github.com/image-rs/fdeflate |
| `find-msvc-tools` | 0.1.17 | MIT OR Apache-2.0 | https://github.com/rust-lang/cc-rs |
| `flate2` | 1.1.11 | MIT OR Apache-2.0 | https://github.com/rust-lang/flate2-rs |
| `float-cmp` | 0.10.0 | MIT | https://github.com/mikedilger/float-cmp |
| `foldhash` | 0.2.0 | Zlib | https://github.com/orlp/foldhash |
| `generic-array` | 0.14.7 | MIT | https://github.com/fizyk20/generic-array.git |
| `getrandom` | 0.4.4 | MIT OR Apache-2.0 | https://github.com/rust-random/getrandom |
| `glam` | 0.32.1 | MIT OR Apache-2.0 | https://github.com/bitshifter/glam-rs |
| `half` | 2.7.1 | MIT OR Apache-2.0 | https://github.com/VoidStarKat/half-rs |
| `hashbrown` | 0.17.2 | MIT OR Apache-2.0 | https://github.com/rust-lang/hashbrown |
| `heck` | 0.5.0 | MIT OR Apache-2.0 | https://github.com/withoutboats/heck |
| `image` | 0.25.10 | MIT OR Apache-2.0 | https://github.com/image-rs/image |
| `image-webp` | 0.2.5 | MIT OR Apache-2.0 | https://github.com/image-rs/image-webp |
| `indexmap` | 2.14.2 | Apache-2.0 OR MIT | https://github.com/indexmap-rs/indexmap |
| `itoa` | 1.0.19 | MIT OR Apache-2.0 | https://github.com/dtolnay/itoa |
| `jobserver` | 0.1.35 | MIT OR Apache-2.0 | https://github.com/rust-lang/jobserver-rs |
| `lebe` | 0.5.3 | BSD-3-Clause | https://github.com/johannesvollmer/lebe |
| `libc` | 0.2.191 | MIT OR Apache-2.0 | https://github.com/rust-lang/libc |
| `libloading` | 0.9.1 | ISC | https://github.com/nagisa/rust_libloading/ |
| `matrixmultiply` | 0.3.11 | MIT/Apache-2.0 | https://github.com/bluss/matrixmultiply/ |
| `memchr` | 2.8.4 | Unlicense OR MIT | https://github.com/BurntSushi/memchr |
| `meshopt` | 0.7.0 | MIT OR Apache-2.0 | https://github.com/gwihlidal/meshopt-rs |
| `miniz_oxide` | 0.8.9 | MIT OR Zlib OR Apache-2.0 | https://github.com/Frommi/miniz_oxide/tree/master/miniz_oxide |
| `miniz_oxide` | 0.9.1 | MIT OR Zlib OR Apache-2.0 | https://github.com/Frommi/miniz_oxide/tree/master/miniz_oxide |
| `moxcms` | 0.8.1 | BSD-3-Clause OR Apache-2.0 | https://github.com/awxkee/moxcms.git |
| `multiversion` | 0.8.1 | MIT OR Apache-2.0 | https://github.com/calebzulawski/multiversion |
| `multiversion-macros` | 0.8.1 | MIT OR Apache-2.0 | https://github.com/calebzulawski/multiversion |
| `ndarray` | 0.17.2 | MIT OR Apache-2.0 | https://github.com/rust-ndarray/ndarray |
| `num-bigint` | 0.4.8 | MIT OR Apache-2.0 | https://github.com/rust-num/num-bigint |
| `num-complex` | 0.4.6 | MIT OR Apache-2.0 | https://github.com/rust-num/num-complex |
| `num-integer` | 0.1.47 | MIT OR Apache-2.0 | https://github.com/rust-num/num-integer |
| `num-rational` | 0.4.2 | MIT OR Apache-2.0 | https://github.com/rust-num/num-rational |
| `num-traits` | 0.2.19 | MIT OR Apache-2.0 | https://github.com/rust-num/num-traits |
| `once_cell` | 1.21.4 | MIT OR Apache-2.0 | https://github.com/matklad/once_cell |
| `ort` | 2.0.0-rc.15 | MIT OR Apache-2.0 | https://github.com/pykeio/ort |
| `ort-sys` | 2.0.0-rc.15 | MIT OR Apache-2.0 | https://github.com/pykeio/ort |
| `pin-project-lite` | 0.2.19 | Apache-2.0 OR MIT | https://github.com/taiki-e/pin-project-lite |
| `png` | 0.18.1 | MIT OR Apache-2.0 | https://github.com/image-rs/image-png |
| `portable-atomic` | 1.15.0 | Apache-2.0 OR MIT | https://github.com/taiki-e/portable-atomic |
| `portable-atomic-util` | 0.2.8 | Apache-2.0 OR MIT | https://github.com/taiki-e/portable-atomic-util |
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
| `rawpointer` | 0.2.1 | MIT/Apache-2.0 | https://github.com/bluss/rawpointer/ |
| `rayon` | 1.12.0 | MIT OR Apache-2.0 | https://github.com/rayon-rs/rayon |
| `rayon-core` | 1.13.0 | MIT OR Apache-2.0 | https://github.com/rayon-rs/rayon |
| `serde` | 1.0.229 | MIT OR Apache-2.0 | https://github.com/serde-rs/serde |
| `serde_core` | 1.0.229 | MIT OR Apache-2.0 | https://github.com/serde-rs/serde |
| `serde_derive` | 1.0.229 | MIT OR Apache-2.0 | https://github.com/serde-rs/serde |
| `serde_json` | 1.0.157 | MIT OR Apache-2.0 | https://github.com/serde-rs/json |
| `sha2` | 0.10.9 | MIT OR Apache-2.0 | https://github.com/RustCrypto/hashes |
| `shlex` | 2.0.1 | MIT OR Apache-2.0 | https://github.com/comex/rust-shlex |
| `simd-adler32` | 0.3.10 | MIT | https://github.com/mcountryman/simd-adler32 |
| `smallvec` | 1.16.6 | MIT OR Apache-2.0 | https://github.com/smallvec/smallvec |
| `syn` | 2.0.119 | MIT OR Apache-2.0 | https://github.com/dtolnay/syn |
| `syn` | 3.0.10 | MIT OR Apache-2.0 | https://github.com/dtolnay/syn |
| `target-features` | 0.1.6 | MIT OR Apache-2.0 | https://github.com/calebzulawski/target-features |
| `target-lexicon` | 0.13.6 | Apache-2.0 WITH LLVM-exception | https://github.com/bytecodealliance/target-lexicon |
| `thiserror` | 2.0.21 | MIT OR Apache-2.0 | https://github.com/dtolnay/thiserror |
| `thiserror-impl` | 2.0.21 | MIT OR Apache-2.0 | https://github.com/dtolnay/thiserror |
| `tracing` | 0.1.44 | MIT | https://github.com/tokio-rs/tracing |
| `tracing-core` | 0.1.36 | MIT | https://github.com/tokio-rs/tracing |
| `typenum` | 1.20.1 | MIT OR Apache-2.0 | https://github.com/paholg/typenum |
| `unicode-ident` | 1.0.27 | (MIT OR Apache-2.0) AND Unicode-3.0 | https://github.com/dtolnay/unicode-ident |
| `version_check` | 0.9.5 | MIT/Apache-2.0 | https://github.com/SergioBenitez/version_check |
| `windows-link` | 0.2.1 | MIT OR Apache-2.0 | https://github.com/microsoft/windows-rs |
| `zerocopy` | 0.8.66 | BSD-2-Clause OR Apache-2.0 OR MIT | https://github.com/google/zerocopy |
| `zerocopy-derive` | 0.8.66 | BSD-2-Clause OR Apache-2.0 OR MIT | https://github.com/google/zerocopy |
| `zlib-rs` | 0.6.9 | Zlib | https://github.com/trifectatechfoundation/zlib-rs |
| `zmij` | 1.0.23 | MIT | https://github.com/dtolnay/zmij |
| `zune-core` | 0.5.4 | MIT OR Apache-2.0 OR Zlib | https://github.com/etemesi254/zune-image |
| `zune-inflate` | 0.2.54 | MIT OR Apache-2.0 OR Zlib | https://github.com/etemesi254/zune-image |
| `zune-jpeg` | 0.5.15 | MIT OR Apache-2.0 OR Zlib | https://github.com/etemesi254/zune-image/tree/dev/crates/zune-jpeg |

Notes:

- `ort` (feature `load-dynamic`) loads ONNX Runtime (MIT) at run time. hcsmith does not ship or link ONNX Runtime.
- `boolmesh` (MPL-2.0) is used as a library without changes. MPL-2.0 section 3.3 lets it be combined with GPL code. It is used by the CSG op (`model.rs`, `csgtools.rs`); the BOOLEAN modifier uses Manifold.
- `meshopt` includes the meshoptimizer C++ library (MIT).
- `bevy_mikktspace` is a Rust port of the MikkTSpace reference (Zlib) with MIT OR Apache-2.0 changes.

## Tools that are not part of the binary

| Tool | Licence | Use |
|---|---|---|
| `tools/validator` uses the Khronos `gltf-validator` npm package | Apache-2.0 | Optional glTF validation of test outputs. `npm install` gets it; it is not in this repository. |
| ONNX Runtime (`libonnxruntime.so`, CPU build), https://onnxruntime.ai | MIT | Optional: the `motion` feature loads it at run time (`ORT_DYLIB_PATH`, else `~/.local/share/hcsmith/lib/libonnxruntime.so.1.*`). Local copy: `libonnxruntime.so.1.32.0` from the PyPI wheel `onnxruntime-1.32.0-cp314-cp314-manylinux_2_28_x86_64.whl`, with its MIT `LICENSE` and `ThirdPartyNotices.txt`. It is not in this repository. |
| MotionBricks SOMA ONNX model (`mmm_v6_soma_fp32.onnx`, `_fp16.onnx`) | NVIDIA Open Model Agreement | Optional: the `motion` ops read it from `~/.local/share/hcsmith/models/motionbricks/` (SHA-256 checked). The weights are not in this repository. NVIDIA claims no ownership of outputs. |
| NVIDIA MotionBricks Python package, onnxruntime, warp-lang (parity reference only) | Apache-2.0, MIT, Apache-2.0 | `docs/ported/motion.md` parity test: the official kernels on the Warp CPU device with onnxruntime CPU. Not in this repository. |
| Blender (`blender -b`) | GPL-3.0-or-later (binary) | Optional: the `blender` op and the parity oracles call an installed Blender. No Blender binary is in this repository. |
