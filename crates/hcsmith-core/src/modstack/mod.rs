//! MODSTACK: the Rust part of the modifier types (lead file; one row for each ported type).
//!
//! The Python stack (`hcsmith/_modstack.py`) reaches the native code in two ways:
//! - `MeshData.modifier_eval(type, args_json)` runs `eval` on the mesh and replaces it with the result.
//!   `args` has the RNA properties of the modifier (RNA names) and the object values that the type
//!   needs (`totcol`).
//! - helper bmesh ops that `register` adds to the op table (`bm::table`).

use crate::bm::BmOp;
use crate::topomesh::TopoMesh;
use crate::{Error, Result};
use serde_json::Value;

// Lane MS-A (DECIMATE).
pub mod decimate;
pub mod decimate_unsubdivide;

// Lane MS-C (SOLIDIFY, SMOOTH, WEIGHTED_NORMAL, WIREFRAME, WELD).
pub mod msc_common;
pub mod smooth;
#[allow(clippy::needless_range_loop, clippy::collapsible_if, clippy::explicit_counter_loop)] // keep the Blender loops
pub mod solidify;
#[allow(clippy::needless_range_loop, clippy::collapsible_if, clippy::explicit_counter_loop, clippy::manual_clamp, clippy::manual_div_ceil, clippy::needless_late_init)] // keep the Blender loops and arithmetic
pub mod solidify_nm;
#[allow(clippy::needless_range_loop, clippy::collapsible_if, clippy::explicit_counter_loop)] // keep the Blender loops
pub mod weighted_normal;
#[allow(clippy::needless_range_loop, clippy::collapsible_if, clippy::explicit_counter_loop)] // keep the Blender loops
pub mod weld;
pub mod wireframe;

// Lane MS-B (BOOLEAN, EXACT solver port; the Merge UVs step of modifier_apply).
pub mod boolean;

// Lane MS-D (SUBSURF, REMESH, DATA_TRANSFER; CLOTH is in hcsmith-cloth).
pub mod datatransfer;
pub mod dualcon;
pub mod remesh;
mod remesh_tables;
pub mod subsurf;

// Lane MS-B (Merge UVs of modifier_apply).
pub mod mesh_merge_customdata;
#[cfg(test)]
mod tests_msc;

/// Helper bmesh ops of the modifier lanes.
pub fn register(t: &mut Vec<BmOp>) {
    t.push(BmOp { name: "_mod_decimate", run: decimate::op_mod_decimate });
    t.push(BmOp { name: "_mod_datatransfer", run: datatransfer::op_mod_datatransfer });
    t.push(BmOp { name: "_mod_remesh", run: remesh::op_mod_remesh });
    t.push(BmOp { name: "_mod_subsurf", run: subsurf::op_mod_subsurf });
}

/// Run modifier type `kind` on `m`: the new mesh (Blender `modify_mesh` / `deform_verts`).
pub fn eval(kind: &str, m: &TopoMesh, args: &Value) -> Result<TopoMesh> {
    match kind {
        "SMOOTH" => smooth::eval(m, args),
        "SOLIDIFY" => solidify::eval(m, args),
        "WEIGHTED_NORMAL" => weighted_normal::eval(m, args),
        "WIREFRAME" => wireframe::eval(m, args),
        "WELD" => weld::eval(m, args),
        _ => Err(Error::msg(format!("modifier type {kind}: no native eval"))),
    }
}
