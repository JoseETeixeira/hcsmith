//! `uv_layout` op (io_mesh_uv_layout port): write the UV layout as PNG/SVG.
//! Lane M4b-A owns this file. The op needs hcsmith-image (image decode, PNG), so it is in
//! crates/hcsmith-image/src/uv_layout.rs
//! and `hcsmith_image::register` adds it. This stub stays empty.

use crate::ops::Registry;

pub fn register(_reg: &mut Registry) {}
