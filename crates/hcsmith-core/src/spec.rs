//! `hcsmith spec`: the complete agent doc, generated from the registry.

use crate::ops::Registry;
use serde_json::Value;

pub const HEADER: &str = r#"# hcsmith — headless 3D tool for agents (never opens a window)

## Conventions (read first)
- Units: metres. Every length parameter ends in `_m`, every angle in `_deg` (DEGREES, never radians).
- Axes: Z-up, like Blender. +X right, +Y back, +Z up, front view looks from -Y. Files are glTF (Y-up):
  hcsmith converts on save and load, so give and read all numbers in Z-up. (Z-up (x,y,z) = glTF (x,z,-y).)
- Planes and axes are always explicit: `profile_plane: "XZ"` means points are [x, z] and the solid
  goes along Y. `axis: "Y"` on a torus means its hole faces along Y (it stands in the XZ plane).
- Rotation `rot_deg: [x,y,z]`: about the world X, then Y, then Z axis, around `pivot` (default: bbox centre).
- Colours: `base_color` is LINEAR [r,g,b(,a)] 0..1 (= glTF baseColorFactor = Blender Base Color).
  Use `base_color_srgb` for picker / hex values.
- Objects are named. Ops that take `objects` accept a name, a glob (`leg_*`) or a list.
- Every new solid is closed and watertight. `boolean` needs closed solids.
- Real meshes are never refused: problems come back as `warnings`, not errors.

## How to run
- Script = JSON list of ops (or {"ops": [...]}), each `{"op": "<name>", ...params}`:
  `hcsmith run script.json` (relative paths resolve from the script folder), or `hcsmith run -` (stdin).
- After each op hcsmith prints ONE JSON line: ok, ms, result, and `added` / `changed` objects with
  tris, size_m, bbox_min_m / bbox_max_m (Z-up), watertight, boundary_edges, materials. Read it: it is your self-check.
- An error line names the valid choices. The run stops at the first error (exit code 1).
- `hcsmith inspect file.glb` = quick report. `hcsmith mcp` = MCP stdio server with the same ops (one tool per op
  plus `run` for a list; the scene stays in memory between calls).

## Self-check rules
1. After each op, compare size_m and bbox with the spec. Fix before you continue.
2. Before save: `inspect` (watertight, boundary_edges 0 for solids) and `render` or `contact_sheet`, then look at the PNG.
3. Red faces in a render = back faces (flipped normals) of single-sided materials: run `fix_winding`.
4. Parts of one solid must overlap, not only touch: put rod ends inside both parts (`cylinder` from_m/to_m) or use `extend`.
   Before a union, run `check`: groups must be 1. Do all unions first, then all cuts. After it: shells 1, genus = holes.

## Ops
"#;

pub const EXAMPLES: &str = r#"
## Examples

Table 1.2 x 0.7 m, top at 0.77 m, 4 round legs, one solid (sRGB colour from a picker):
```json
[{"op":"material","name":"oak","base_color_srgb":[0.62,0.45,0.28],"roughness":0.6},
 {"op":"box","name":"top","size_m":[1.2,0.7,0.04],"center_m":[0,0,0.75],"bevel_m":0.005,"material":"oak"},
 {"op":"cylinder","name":"leg","radius_m":0.03,"depth_m":0.74,"center_m":[-0.55,-0.3,0.37],"material":"oak"},
 {"op":"array","object":"leg","count":2,"mode":"linear","offset_m":[1.1,0,0]},
 {"op":"duplicate","object":"leg","name":"leg_back","move_m":[0,0.6,0]},
 {"op":"boolean","target":"top","cutters":["leg","leg_back"],"mode":"union"},
 {"op":"save","path":"table.glb"}]
```

Window frame 1.0 x 0.12 x 1.4 m with an arched opening (profile in XZ, cut through Y), a sill,
then turned 90 degrees about Z (the opening then faces X). Keep a cut away from the outer faces:
a cutter that only touches a face leaves non-manifold edges.
```json
[{"op":"box","name":"frame","min_m":[-0.5,-0.06,0],"max_m":[0.5,0.06,1.4]},
 {"op":"extrude","name":"opening","profile_plane":"XZ","range_m":[-0.1,0.1],
  "points":[[-0.4,0.1],[0.4,0.1],[0.4,0.9],{"arc_to":[-0.4,0.9],"center":[0,0.9],"dir":"ccw"}]},
 {"op":"boolean","target":"frame","cutters":"opening"},
 {"op":"box","name":"sill","min_m":[-0.55,-0.1,0],"max_m":[0.55,0.1,0.04]},
 {"op":"boolean","target":"frame","cutters":"sill","mode":"union"},
 {"op":"transform","objects":"frame","rot_deg":[0,0,90]},
 {"op":"save","path":"window.glb"}]
```

Barrel (revolve: points are [radius, z]; radius 0 = on the axis) with two hoops, box UVs:
```json
[{"op":"revolve","name":"barrel","points":[[0,0],[0.25,0],[0.3,0.35],[0.25,0.7],[0,0.7]],"segments":24},
 {"op":"torus","name":"hoop","major_radius_m":0.27,"minor_radius_m":0.012,"axis":"Z","center_m":[0,0,0.12]},
 {"op":"duplicate","object":"hoop","name":"hoop_top","move_m":[0,0,0.46]},
 {"op":"boolean","target":"barrel","cutters":["hoop","hoop_top"],"mode":"union"},
 {"op":"uv_unwrap","objects":"barrel","scale_m":0.5},
 {"op":"save","path":"barrel.glb"}]
```

Tripo mesh: repair and reduce, keep UV0 and textures:
```json
[{"op":"load","path":"in.glb"},
 {"op":"inspect"},
 {"op":"repair","max_hole_edges":32},
 {"op":"reduce","target_tris":15000},
 {"op":"contact_sheet","out":"check.png"},
 {"op":"save","path":"out.glb"}]
```
"#;

/// Render the op reference.
pub fn spec_text(reg: &Registry) -> String {
    spec_text_with(reg, &[])
}

/// Render the op reference plus one notes block per group (`(group, text)`), after the ops of that group.
/// Plugin front ends use it for the facts that the parameter list does not give (rules, self-check, example).
pub fn spec_text_with(reg: &Registry, notes: &[(&str, &str)]) -> String {
    spec_text_select(reg, notes, &|_| true, "")
}

/// Ops that the doc lists in another group than their registry group (the op files stay as they are).
pub const DOC_GROUP: &[(&str, &str)] = &[("uv_pack", "uv"), ("uv_layout", "uv"), ("atlas", "uv"), ("tube", "parts"), ("extend", "parts"), ("check", "parts"), ("render_workbench", "workbench")];

/// Groups of the core registry that are not in `hcsmith spec core`: the doc prints them after all other
/// groups, and front ends treat them like plugin groups (`hcsmith spec rig`). This keeps the core doc short.
/// `motion` is the plugin group of the `motion` feature (crate hcsmith-motion): it is not in the default doc either.
pub const EXTENDED_GROUPS: &[&str] = &["rig", "uv", "surface", "parts", "workbench", "render_ext", "render_pbr", "motion"];

/// The doc group of an op: `DOC_GROUP`, else its registry group.
pub fn doc_group(o: &crate::ops::OpSpec) -> &'static str {
    DOC_GROUP.iter().find(|(n, _)| *n == o.name).map(|(_, g)| *g).unwrap_or(o.group)
}

/// Doc groups of a registry in registration order, with `EXTENDED_GROUPS` at the end.
pub fn groups(reg: &Registry) -> Vec<&'static str> {
    let mut groups: Vec<&'static str> = Vec::new();
    for o in &reg.ops {
        let g = doc_group(o);
        if !groups.contains(&g) {
            groups.push(g);
        }
    }
    let (mut main, ext): (Vec<_>, Vec<_>) = groups.into_iter().partition(|g| !EXTENDED_GROUPS.contains(g));
    main.extend(ext);
    main
}

/// The op names of one doc group, in registration order.
pub fn group_ops(reg: &Registry, group: &str) -> Vec<&'static str> {
    reg.ops.iter().filter(|o| doc_group(o) == group).map(|o| o.name).collect()
}

/// As [`spec_text_with`], but only the groups for which `include(group)` is true. `preface` (if not empty)
/// goes after the title line (front ends use it to tell how to read one group).
pub fn spec_text_select(reg: &Registry, notes: &[(&str, &str)], include: &dyn Fn(&str) -> bool, preface: &str) -> String {
    let mut s = String::from(HEADER);
    if !preface.is_empty() {
        let at = s.find('\n').map(|i| i + 1).unwrap_or(s.len());
        s.insert_str(at, &format!("\n{}\n", preface.trim_end()));
    }
    for g in groups(reg).into_iter().filter(|g| include(g)) {
        s.push_str(&format!("\n### {g}\n"));
        for o in reg.ops.iter().filter(|o| doc_group(o) == g) {
            s.push_str(&format!("\n**{}** — {}\n", o.name, o.doc));
            for p in &o.params {
                let d = match &p.default {
                    None => "REQUIRED".to_string(),
                    Some(Value::Null) => "optional".to_string(),
                    Some(v) => format!("default {}", v),
                };
                let ch = if p.choices.is_empty() { String::new() } else { format!(" one of {}", p.choices.join("|")) };
                s.push_str(&format!("- `{}` ({}{}, {}): {}\n", p.name, p.ty.name(), ch, d, p.doc));
            }
        }
        for (_, n) in notes.iter().filter(|(k, _)| *k == g) {
            s.push('\n');
            s.push_str(n.trim_end());
            s.push('\n');
        }
    }
    s.push_str(EXAMPLES);
    s
}

/// JSON schema of one op (for MCP tools/list).
pub fn op_schema(o: &crate::ops::OpSpec) -> Value {
    use crate::ops::PType;
    let mut props = serde_json::Map::new();
    let mut required = Vec::new();
    for p in &o.params {
        let num = serde_json::json!({"type": "number"});
        let mut t = match p.ty {
            PType::Str => serde_json::json!({"type": "string"}),
            PType::Num => num.clone(),
            PType::Int => serde_json::json!({"type": "integer"}),
            PType::Bool => serde_json::json!({"type": "boolean"}),
            PType::Vec2 => serde_json::json!({"type": "array", "items": num, "minItems": 2, "maxItems": 2}),
            PType::Vec3 => serde_json::json!({"type": "array", "items": num, "minItems": 3, "maxItems": 3}),
            PType::Vec4 => serde_json::json!({"type": "array", "items": num, "minItems": 3, "maxItems": 4}),
            PType::StrList => serde_json::json!({"anyOf": [{"type": "string"}, {"type": "array", "items": {"type": "string"}}]}),
            PType::NumOrVec2 => serde_json::json!({"anyOf": [num, {"type": "array", "items": num, "minItems": 2, "maxItems": 2}]}),
            PType::Points => serde_json::json!({"type": "array"}),
            PType::Any => serde_json::json!({}),
        };
        if !p.choices.is_empty() {
            t["enum"] = serde_json::json!(p.choices);
        }
        let d = match &p.default {
            Some(v) if !v.is_null() => format!(" (default {v})"),
            _ => String::new(),
        };
        t["description"] = serde_json::json!(format!("{}{}", p.doc, d));
        props.insert(p.name.into(), t);
        if p.default.is_none() {
            required.push(p.name);
        }
    }
    serde_json::json!({"type": "object", "properties": props, "required": required, "additionalProperties": false})
}
