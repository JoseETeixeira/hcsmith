//! `atlas` op (Material Combiner port): pack the materials of an object into one texture atlas.
//! Lane M4b-A owns this file. The op needs hcsmith-image (image decode, PNG), so it is in
//! crates/hcsmith-image/src/atlas.rs (+ atlas_pack.rs)
//! and `hcsmith_image::register` adds it. This stub stays empty.

use crate::ops::Registry;

pub fn register(_reg: &mut Registry) {}
