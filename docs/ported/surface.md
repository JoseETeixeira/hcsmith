# PORTED.md and guide — surface ops (lane M4b-C)

Doc group: `surface` (`hcsmith spec surface`). The core doc does not list these ops.

| Op | Source | Rust path | Licence of the source |
|---|---|---|---|
| `curvature` | Tissue 0.3.76 `weight_tools.py` `curvature_to_vertex_groups`; Blender 5.2 `vertexpaint_dirt.py` `applyVertexDirt` | `crates/hcsmith-core/src/addons/curvature.rs` | GPL-3.0 (Tissue), GPL-2.0-or-later (Blender) |
| `tessellate` | Tissue 0.3.76 `tessellate_numpy.py` (`tessellate_patch`, fill mode QUAD) | `crates/hcsmith-core/src/addons/tessellate.rs` | GPL-3.0 |
| `texture_layers` | Ucupaint 3.0.2 layer model; Cycles v5.2.0 SVM nodes (`kernel/svm/*.h`, `kernel/device/cpu/image.h`, `util/hash.h`) | `crates/hcsmith-bake/src/texlayers/` | GPL-3.0 (Ucupaint); Apache-2.0 (Cycles, all files except `kernel/svm/noise.h`); BSD-3-Clause (Cycles `kernel/svm/noise.h`: Copyright 2009-2010 Sony Pictures Imageworks Inc., et al., Copyright 2011-2022 Blender Foundation; the full notice is in `texlayers/noise.rs`) |

## curvature

The op writes the Tissue curvature weight of each vertex as a float glTF attribute (default `_CURVATURE`).
The value 0.5 is flat. A value above 0.5 is convex. A value below 0.5 is concave.
The Blender importer reads the attribute back as a POINT float attribute.

## tessellate

The op puts a copy of a component object on each face of a base object, in the UV space of the face.
The result is a new object (default name `<object>_Tessellation`) with the world matrix of the base.
Quads and n-gons come from the source topology (OBJ/PLY import) when the mesh did not change after the import.
Shading: each copy keeps the `sharp_face` flags and the sharp edges of the component, as Tissue does when `bool_smooth` is off (the default). The base shading has no effect.
A non-planar flat polygon gets one polygon normal on all its corners in OBJ (`vn`) and GLB export, as in the Blender exporters. To compare renders, use the same file format and the same export options on both sides.

## texture_layers

The op bakes a material to PNG maps of the object UV set. The material is a JSON object (`stack`) or a path to a JSON file.
Image paths in a stack file are relative to the folder of that file.

Passes: `base_color` (sRGB), `orm` (R = ao, G = roughness, B = metallic), `normal` (tangent space, OpenGL), `roughness`, `metallic`, `ao`, `height`, `emission`, `alpha`.
Output files: `<out_dir>/<name>_<pass>.png`.

### Layer stack (Ucupaint model)

```json
{
  "images": {"stone": {"path": "stone.png", "colorspace": "sRGB"}},
  "channels": {"base_color": {"default": [0.8, 0.8, 0.8, 1]}, "roughness": {"default": 0.5}, "height": {"default": 0.0},
               "normal": {"source": {"type": "normal_map", "strength": 0.4, "color": {"type": "image", "image": "nrm"}}}},
  "layers": [
    {"name": "base", "source": {"type": "image", "image": "stone"}, "channels": {"base_color": {"blend": "MIX"}}},
    {"name": "moss", "source": [0.1, 0.2, 0.05, 1],
     "masks": [{"source": {"type": "geometry", "output": "normal"}, "modifiers": [{"type": "math", "op": "SUBTRACT", "value": 0.4}]},
               {"source": {"type": "noise", "scale": 4}, "blend": "MULTIPLY"}],
     "channels": {"base_color": {"blend": "MIX"}, "roughness": {"source": 0.9}, "height": {"blend": "ADD", "intensity": 0.2}}}
  ],
  "bump": {"distance": 0.01, "strength": 1.0}
}
```

- The layers are in order from bottom to top.
- A layer factor is the layer `intensity` (default 1) multiplied by the masks.
- The masks combine in sequence with their `blend` (default `MULTIPLY`) and `intensity`. The first mask blends onto 1.
- Each layer channel mixes its value onto the channel below with `blend` (Cycles Mix node, factor clamped).
- The `height` channel goes through a Bump node (`bump`) into the `normal` output. The normal channel source is the Bump normal input.
- Modifiers: `invert`, `rgb_to_bw`, `ramp` (`stops`), `math` (`op`, `value`, `clamp`), `multiplier` (`value`), `clamp`.
- Blend modes: MIX, ADD, MULTIPLY, SCREEN, OVERLAY, SUBTRACT, DIVIDE, DIFFERENCE, EXCLUSION, DARKEN, LIGHTEN, DODGE, BURN, HUE, SATURATION, VALUE, COLOR, SOFT_LIGHT, LINEAR_LIGHT.

### Node graph

A stack can also give named nodes (`"nodes": {"name": {...}}`) and direct `"outputs"` per channel.
An input is a number, a colour `[r, g, b, a]`, a reference `"@name"` or `"@name:socket"`, or an inline node object.

| Node `type` | Inputs | Outputs |
|---|---|---|
| `value`, `rgb` | `value`, `color` | value / color |
| `texcoord` | `output`: uv (`uv_set`), object, generated, normal | vector |
| `geometry` | `output`: position, normal, true_normal (world) | vector |
| `attribute` | `name` (glTF `_name` or `COLOR_0`) | color, vector, fac, alpha |
| `vertex_color` | | color, alpha |
| `mapping` | `vector`, `vector_type`, `location`, `rotation` (rad), `scale` | vector |
| `image` | `image`, `vector` (default UV 0), `projection` FLAT/BOX, `blend`, `interpolation` Linear/Closest/Cubic, `extension` | color, alpha |
| `noise` | `vector` (default generated), `scale`, `detail`, `roughness`, `lacunarity`, `distortion`, `normalize` (3D fBM) | fac, color |
| `math` | `op`, `a`, `b`, `c`, `clamp` | value |
| `mix` | `blend`, `fac`, `a`, `b`, `clamp_factor`, `clamp_result`, `data_type` | color |
| `ramp` | `fac`, `stops`, `interpolation` LINEAR/CONSTANT | color, alpha |
| `rgb_to_bw`, `invert`, `separate_xyz`, `combine_xyz`, `map_range`, `clamp` | as in Blender | |
| `ao` | `distance`, `samples`, `normal`, `inside`, `color` | color, ao |
| `curvature` | (Tissue weight of the vertices) | value |
| `bump` | `height`, `distance`, `strength`, `normal`, `invert`, `filter_width` | normal |
| `bevel` | `radius`, `samples` (Cycles `svm_bevel`) | normal |
| `edge_detect` | `radius`, `samples`, `method` CROSS/DOT (Ucupaint edge detect mask) | value |
| `normal_map` | `color`, `strength`, `uv_set` (tangent space) | normal |

### Bake model

- Texels: the Blender bake raster. Sample 0 is the texel centre. The other samples spread over the texel footprint (Cycles `bake_jitter_barycentric`). The texel value is the mean.
- The node formulas are the Cycles SVM formulas: noise (Perlin, fBM, Jenkins hash), image interpolation (8-bit sRGB images interpolate the bytes, then convert to linear), box projection, mix blends, ramp table (256 entries), bump with the compact ray differential.
- Backfacing: the bake ray comes along the smooth normal. Where the face normal and the smooth normal point to opposite sides, Cycles flips N and Ng. It also reverses the attribute (UV) offset of the bump samples. hcsmith does the same.
- The AO node casts cosine rays from the surface point against the object itself. The rays are random, so AO has noise like Cycles.
- The 8-bit output uses the Blender quantization, the tangent normal bias and the margin `extend`.

### Limits

- Noise: only 3D fBM. Image: no UDIM, no texture cache mip levels (`.tx` files). Without `.tx` files, Blender 5.2 reads the full image, and the result is the same.
- The normal output is the shader normal (Bump or Normal Map). The Cycles normal pass of a Principled BSDF also mixes the specular-corrected normal; bake such materials with a Diffuse BSDF for the same result.
- `bevel` and `edge_detect` use random probe rays (like Cycles), so they have noise. More than 4 hits on one probe ray: hcsmith keeps the 4 nearest, Cycles keeps a random subset.
