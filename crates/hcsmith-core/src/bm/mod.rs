//! Native bmesh: the BMesh model (`mesh.rs`, `mempool.rs`) and the op table (`hcsmith.mesh.ops`).
//! Lane M2-A owns this file, `mesh.rs`, `mempool.rs` and `ops_a.rs`; lane M2-B owns `ops_b.rs` (and
//! `ops_b_*.rs` files that it declares in `ops_b.rs`).
//!
//! # The BMesh model (rule R-BMESH-POOL)
//!
//! `BMesh` is a port of the Blender 5.2 BMesh core. Elements live in 4 pools (`bm.v`, `bm.e`,
//! `bm.l`, `bm.f`) with the slot order of `BLI_mempool`:
//!
//! - An element is a slot id (`u32`). `NIL` is the null element. A slot id does not change while
//!   the element lives (like a `BMVert *`).
//! - A killed element frees its slot. The slot goes on the top of the pool's LIFO free list.
//! - A new element takes the top free slot. When no slot is free, a new chunk is added at the end.
//! - Iteration, `to_topo` (`bm.to_mesh`) and `index_update` go in slot order.
//! - Nothing compacts the pools. Only `BMesh::clear` (and `bm.free()`) starts again.
//!
//! # How an op makes elements (API for lane M2-B)
//!
//! Use only these functions. They are ports of the Blender functions with the same name, and
//! they take freed slots in the Blender order:
//!
//! - `bm.vert_create(co, example, skip_cd)`: `BM_vert_create`. `example = Some(v)` copies the
//!   attributes of `v` (`BM_elem_attrs_copy`), `None` sets the defaults.
//! - `bm.edge_create(v1, v2, example, no_double)`: `BM_edge_create`. `no_double = true` returns an
//!   edge that exists (`BM_CREATE_NO_DOUBLE`). A new edge is smooth (`SMOOTH` flag) like Blender.
//! - `bm.face_create(verts, edges, example, no_double)`: `BM_face_create`. Loop i uses `verts[i]`
//!   and `edges[i]`; the loops are made in this order. `example = Some(f)` copies the face
//!   attributes, normal, material and flags; loop custom data is set to the defaults (copy it with
//!   `bm.loop_attrs_copy(src_loop, dst_loop)`).
//! - `bm.face_create_verts(verts, example, no_double, create_edges)`: `BM_face_create_verts`. With
//!   `create_edges` the edges come from `bm.edges_from_verts_ensure` (made in the order
//!   (last, 0), (0, 1), (1, 2), ...).
//! - `bm.face_split(f, l_a, l_b, example_edge, no_double)`: `BM_face_split`.
//! - `bm.face_swap_data(f_a, f_b)`: `bmesh_face_swap_data` (Blender ops use it to keep the old
//!   face slot, for example `BM_face_triangulate`).
//! - Kill: `bm.vert_kill`, `bm.edge_kill`, `bm.face_kill`, `bm.face_kill_loose`,
//!   `bm.face_edges_kill`, `bm.face_verts_kill` (the free order of `BM_*_kill`).
//! - Custom data: `bm.vdata`/`edata`/`ldata`/`pdata` (`CustomData`): `copy`, `interp`,
//!   `set_default`; the `*_attrs_copy` functions also copy the header flags like Blender.
//! - Iterate with a snapshot (`bm.verts()`, `bm.faces()`, ...) only when the op does not make
//!   elements in the loop. When it does, use the live iterator like `BM_ITER_MESH` in Blender, so
//!   that new elements after the iterator position are visited:
//!   `let mut it = bm.iter_f(); while let Some(f) = bm.step_f(&mut it) { ... }`.
//! - Tool flags (`BMO_*_flag_*`): `bm.vo_enable`/`vo_test`/..., `eo_*`, `fo_*`. Run each op in
//!   `exec(bm, flags, |bm| ...)` (in `ops_a.rs`): it pushes a new flag layer (`BMO_push`) and,
//!   for a top-level op with `NORMALS_CALC`, updates the normals at the end like `bmesh_edit_end`.
//! - Header flags: `bm.v[v].hflag` with `SELECT`, `HIDDEN`, `SEAM`, `SMOOTH`, `TAG`, ...
//!
//! Example: `ops_a.rs`, `triangulate` (`BM_face_triangulate`): edges, then the face, for each new
//! triangle; the last triangle takes the slot of the old face (`face_swap_data` + `face_kill`).
//!
//! # The op table
//!
//! An op is `fn(&mut BMesh, &Value) -> Result<Value, String>`. Arguments and results are JSON. A
//! mesh element is `{"v": slot}`, `{"e": slot}`, `{"l": slot}` or `{"f": slot}` (the slot id, not
//! the index). A map (Python dict, for example `targetmap`) is `{"__map__": [[key, value], ...]}`.
//! Python (`_bmesh.py`) encodes and decodes the elements and the maps.

use serde_json::{json, Value};

pub mod heap;
pub mod mempool;
pub mod mesh;
pub mod mods;
pub mod walkers;
pub mod ops_a;
pub mod ops_b;

pub use mesh::{BMesh, NIL};

/// One native bmesh op.
pub type BmOpFn = fn(&mut BMesh, &Value) -> Result<Value, String>;

pub struct BmOp {
    pub name: &'static str,
    pub run: BmOpFn,
}

/// The op table: ops_a first, then ops_b. A name must be in one file only.
pub fn table() -> Vec<BmOp> {
    let mut t = Vec::new();
    ops_a::register(&mut t);
    ops_b::register(&mut t);
    crate::modstack::register(&mut t);
    t
}

pub fn names() -> Vec<&'static str> {
    table().iter().map(|o| o.name).collect()
}

pub fn run(m: &mut BMesh, name: &str, args: &Value) -> Result<Value, String> {
    let t = table();
    let op = t.iter().find(|o| o.name == name).ok_or_else(|| format!("no bmesh op '{name}'"))?;
    (op.run)(m, args)
}

/// Element slots of one kind (`"v"`, `"e"`, `"l"` or `"f"`) in an argument list.
pub fn elems(v: &Value, kind: &str) -> Vec<u32> {
    v.as_array().map(|a| a.iter().filter_map(|x| x.get(kind).and_then(Value::as_u64).map(|i| i as u32)).collect()).unwrap_or_default()
}

/// Elements of the argument `key` (all kinds, in list order): `(kind, slot)`.
pub fn geom(args: &Value, key: &str) -> Vec<(char, u32)> {
    let mut out = Vec::new();
    if let Some(a) = args.get(key).and_then(Value::as_array) {
        for x in a {
            for k in ['v', 'e', 'l', 'f'] {
                if let Some(i) = x.get(k.to_string().as_str()).and_then(Value::as_u64) {
                    out.push((k, i as u32));
                }
            }
        }
    }
    out
}

/// JSON list of elements of one kind.
pub fn out_elems(kind: &str, slots: &[u32]) -> Value {
    Value::Array(slots.iter().map(|&s| json!({ kind: s })).collect())
}

/// JSON map (a Python dict in `_bmesh.py`): `{"__map__": [[key, value], ...]}`.
pub fn out_map(kk: &str, vk: &str, pairs: &[(u32, u32)]) -> Value {
    json!({ "__map__": pairs.iter().map(|&(a, b)| json!([{ kk: a }, { vk: b }])).collect::<Vec<_>>() })
}

/// Argument helpers.
pub fn arg_f32(args: &Value, key: &str, default: f32) -> f32 {
    args.get(key).and_then(Value::as_f64).map(|x| x as f32).unwrap_or(default)
}
pub fn arg_bool(args: &Value, key: &str, default: bool) -> bool {
    match args.get(key) {
        Some(Value::Bool(b)) => *b,
        Some(Value::Number(n)) => n.as_f64().map(|x| x != 0.0).unwrap_or(default),
        _ => default,
    }
}
pub fn arg_str<'a>(args: &'a Value, key: &str, default: &'a str) -> &'a str {
    args.get(key).and_then(Value::as_str).unwrap_or(default)
}
pub fn arg_vec3(args: &Value, key: &str) -> Option<[f32; 3]> {
    let a = args.get(key)?.as_array()?;
    if a.len() < 3 {
        return None;
    }
    Some([a[0].as_f64()? as f32, a[1].as_f64()? as f32, a[2].as_f64()? as f32])
}
