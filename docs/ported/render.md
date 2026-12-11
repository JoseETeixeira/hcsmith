# Ported code in hcsmith-render

Blender source: v5.2.0, commit `fbe6228`. Blender code is GPL-2.0-or-later. OpenColorIO 2.5.0 code is BSD-3-Clause.
Both are ported into GPL-3.0-or-later hcsmith. Rust crate: `crates/hcsmith-render` (below: `CRATE`).

## Blender (GPL-2.0-or-later)

| Blender file | Function | Rust path | Note |
|---|---|---|---|
| `draw/engines/eevee/eevee_light.cc` | `Light::sync`, `shape_parameters_set`, `shape_radiance_get`, `attenuation_radius_get`, `to_light_type` | `CRATE/src/lights.rs` `Light::new` | Light units, shape radiance, influence radius, `use_soft_falloff` types |
| `draw/engines/eevee/shaders/eevee_light_lib.bsl.hh` | `light_attenuation_*`, `light_spot_attenuation`, `light_influence_*`, shape corners | `CRATE/src/lights.rs` `Light::attenuation`, `Light::corners` | Facing fade, spot mask, Frostbite window |
| `draw/engines/eevee/shaders/eevee_light_eval.bsl.hh` | `eval_single_closure` (diffuse part) | `CRATE/src/lights.rs` `Light::eval_diffuse` | |
| `draw/engines/eevee/shaders/eevee_ltc_lib.bsl.hh` | `ltc_evaluate_quad`, `ltc_evaluate_disk`, `ltc_diffuse_sphere_integral`, `ltc_edge_integral_vec`, `solve_cubic` | `CRATE/src/lights.rs` `evaluate_quad`, `evaluate_disk`, `diffuse_sphere_integral`, `edge_integral_vec`, `solve_cubic` | The sphere integral uses the exact clipped-sphere formula (Snyder), not the table fit |
| `gpu/shaders/common/gpu_shader_math_vector_lib.glsl` | `make_orthonormal_basis` | `CRATE/src/lights.rs` `make_orthonormal_basis` | |
| `draw/engines/eevee/eevee_film.cc`, `eevee_sampling.cc` | `Film::sync` filter, `film_filter_weight`, the Halton (2, 3) jitter | `CRATE/src/pbr.rs` `pixel_jitter`, `film_filter_weight` | TAA samples |
| `draw/engines/eevee/shaders/eevee_bxdf_microfacet.bsl.hh` | `bxdf_ggx_D`, `bxdf_ggx_smith_G1`, `bxdf_ggx_eval_reflection` | `CRATE/src/bsdf.rs` `ggx_d`, `smith_g1`, `ggx_throughput` | Separable Smith GGX |
| `draw/engines/eevee/shaders/eevee_bxdf_lut.bsl.hh` | `GGXBrdfClosure` (split-sum table) | `CRATE/src/bsdf.rs` `brdf_table`, `brdf_lut` | The table is made at first use by the same integral (no copied values) |
| `draw/engines/eevee/shaders/eevee_nodetree_lib.bsl.hh` | `F_brdf_multi_scatter`, `brdf_f82_tint_lut`, `bsdf_lut` (reflection part) | `CRATE/src/bsdf.rs` `principled` | |
| `gpu/shaders/material/gpu_shader_material_principled.glsl` | `node_bsdf_principled` (metallic, specular, diffuse layers) | `CRATE/src/bsdf.rs` `principled` | No sheen, coat, transmission, subsurface |
| `gpu/shaders/material/gpu_shader_material_normal_map.glsl` | `node_normal_map` (tangent space) | `CRATE/src/pbr.rs` `shade` | |
| `gpu/shaders/material/gpu_shader_material_tex_environment.glsl` | `node_tex_environment_equirectangular` | `CRATE/src/world.rs` `equirect_uv` | |
| `draw/engines/eevee/shaders/eevee_spherical_harmonics.bsl.hh` | `spherical_harmonics_evaluate_lambert` (L1) | `CRATE/src/world.rs` `World::diffuse` | |
| `imbuf/opencolorio/intern/ocio_impl.cc` | `createDisplayProcessor` | `CRATE/src/agx.rs` `Display::new` | Exposure matrix, look, view, gamma exponent |
| `blenlib/BLI_math_base.h` | `unit_float_to_uchar_clamp` | `CRATE/src/agx.rs` `Display::to_u8` | |

## OpenColorIO 2.5.0 (BSD-3-Clause)

| OCIO file | Function | Rust path |
|---|---|---|
| `ops/log/LogOpCPU.cpp` | `LogRendererSSE` (log2 with the FLT_MIN floor), `AntiLogRendererSSE` | `CRATE/src/agx.rs` `log2_fit`, `unfit_exp2` |
| `ops/lut3d/Lut3DOpCPU.cpp` | `Lut3DTetrahedralRenderer::apply` | `CRATE/src/agx.rs` `Lut::tetrahedral` |
| `ops/lut1d/Lut1DOpCPU.cpp` | `Lut1DRenderer::apply` (linear) and the inverse | `CRATE/src/agx.rs` `Lut::linear`, `Lut::linear_inverse` |
| `ops/gamma/GammaOpCPU.cpp` | `GammaMoncurveOpCPUFwdSSE`, `GammaMoncurveOpCPURevSSE`, `GammaBasicOpCPUSSE` (clamp) | `crates/hcsmith-image/src/color.rs` `srgb_to_linear`, `linear_to_srgb`, `sse_power` (used by `CRATE/src/agx.rs` `Display`) |
| `ops/cdl/CDLOpCPU.cpp` | `CDLRendererFwdSSE` (power, no clamp; saturation) | `CRATE/src/agx.rs` `punchy` |
| `SSE.h` | `sseLog2`, `sseExp2`, `ssePower` (OPTIMIZATION_FAST_LOG_EXP_POW, part of OPTIMIZATION_DEFAULT) | `crates/hcsmith-image/src/color.rs` `sse_log2`, `sse_exp2`, `sse_power` |
| `ops/gradingtone/GradingTone.cpp`, `GradingToneOpCPU.cpp` | `ComputeHSFwd` (shadows, log style) | `CRATE/src/agx.rs` `shadow_zone`, `hs_fwd` |
| `ops/gradingprimary/GradingPrimaryOpCPU.cpp` | `GradingPrimaryLogFwdOpCPU` (contrast, saturation) | `CRATE/src/agx.rs` `grading_primary_log` |
| `ops/gamma/GammaOpUtils.cpp` | MonCurve renderer parameters (`ExponentWithLinearTransform`) | `crates/hcsmith-image/src/color.rs` `params_fwd`, `params_rev`, `mon_fwd`, `mon_rev`; `CRATE/src/agx.rs` `moncurve` (break-point constants only) |

## Data

The LUT values in `CRATE/data/*.lut` are from the Blender 5.2.0 `release/datafiles/colormanagement` files.
`CRATE/data/make_luts.py` makes them. The default build embeds them under GPL-2.0-or-later, the licence of the
Blender source tree (owner decision A, 2026-12-10): see `THIRD_PARTY.md`.
