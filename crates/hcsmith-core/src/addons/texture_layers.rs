//! `texture_layers` op (Ucupaint port). Lane M4b-C owns this file.
//!
//! The op needs the bake raster, the MikkTSpace tangents and the margin code of hcsmith-bake, so it is
//! registered by that crate: `crates/hcsmith-bake/src/texlayers/` (`hcsmith_bake::register`). The guide is
//! `docs/ported/surface.md`. This core file registers nothing.

use crate::ops::Registry;

pub fn register(_reg: &mut Registry) {}
