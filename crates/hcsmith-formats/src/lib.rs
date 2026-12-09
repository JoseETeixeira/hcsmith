//! hcsmith-formats: OBJ, PLY and BVH motion read and write.
//!
//! Lane M4-C wrote this crate (merged into m1; the M1 lead owns it now). Ops go into `register` (the CLI and `hcsmith py` call it); the
//! Python binding is `crates/hcsmith-py/src/native_formats.rs`.
//!
//! The readers and writers are ports of the Blender 5.2 C++ importers and exporters
//! (`source/blender/io/wavefront_obj`, `source/blender/io/ply`) and of the bundled
//! `io_anim_bvh` add-on.

use hcsmith_core::ops::Registry;

pub mod axis;
pub mod bmath;
pub mod bvh;
pub mod color;
pub mod fmtf;
pub mod mtl;
pub mod obj_export;
pub mod obj_import;
pub mod ply_export;
pub mod ply_import;
pub mod scene_io;
pub mod textparse;
pub mod validate;

pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Register .obj .ply .bvh in the format table of the `load`, `append` and `save` ops.
pub fn register(_reg: &mut Registry) {
    scene_io::register();
}
