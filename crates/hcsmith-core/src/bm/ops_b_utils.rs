//! `bmesh.utils` functions of lane M2-B that make elements (bmesh_py_utils.cc). The native op
//! table has them under names with a `_utils_` prefix; the Python glue
//! (`_bmesh_ops_b.UTILS`) gives the `bmesh.utils` signature.

use crate::bm::mesh::*;
use crate::bm::arg_bool;
use serde_json::{json, Value};

fn elem(args: &Value, key: &str, kind: &str) -> Option<u32> {
    args.get(key).and_then(|v| v.get(kind)).and_then(Value::as_u64).map(|x| x as u32)
}

/// `bmesh.utils.face_split(face, vert_a, vert_b, coords=(), use_exist=True, source=None)`
/// (`bpy_bm_utils_face_split`): returns `{"face": f_new, "loop": l_new}`. `coords`
/// (`BM_face_split_n`) is not ported.
pub fn op_utils_face_split(bm: &mut BMesh, args: &Value) -> Result<Value, String> {
    let f = elem(args, "face", "f").filter(|&s| bm.f.is_used(s)).ok_or("face_split(...): the face is not valid")?;
    let va = elem(args, "vert_a", "v").filter(|&s| bm.v.is_used(s)).ok_or("face_split(...): vert_a is not valid")?;
    let vb = elem(args, "vert_b", "v").filter(|&s| bm.v.is_used(s)).ok_or("face_split(...): vert_b is not valid")?;
    let source = elem(args, "source", "e").filter(|&s| bm.e.is_used(s));
    let use_exist = arg_bool(args, "use_exist", true);
    let l_a = bm.face_vert_share_loop(f, va);
    let l_b = if l_a != NIL { bm.face_vert_share_loop(f, vb) } else { NIL };
    if l_a == NIL || l_b == NIL {
        return Err("face_split(...): one of the verts passed is not found in the face".into());
    }
    if va == vb {
        return Err("face_split(...): vert arguments must differ".into());
    }
    if args.get("coords").map(|c| !c.is_null()).unwrap_or(false) {
        return Err("face_split(...): coords (BM_face_split_n) is not ported to hcsmith yet".into());
    }
    if bm.loop_is_adjacent(l_a, l_b) {
        return Err("face_split(...): verts are adjacent in the face".into());
    }
    let (f_new, l_new) = bm.face_split(f, l_a, l_b, source, use_exist);
    if f_new == NIL || l_new == NIL {
        return Err("face_split(...): couldn't split the face, internal error".into());
    }
    Ok(json!({ "face": { "f": f_new }, "loop": { "l": l_new } }))
}
