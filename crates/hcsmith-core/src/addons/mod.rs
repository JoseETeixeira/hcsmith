//! Add-on ports (DESIGN.md section 5, milestone M4b). One file for each port; the lane that
//! owns a file is named in the file. Lead file: do not add ops here.

use crate::ops::Registry;

pub mod atlas;
pub mod uv_layout;
pub mod xatlas;
pub mod uv_pack;
pub mod svg;
pub mod tessellate;
pub mod curvature;
pub mod texture_layers;

/// Register the ops of all add-on ports.
pub fn register(reg: &mut Registry) {
    atlas::register(reg);
    uv_layout::register(reg);
    xatlas::register(reg);
    uv_pack::register(reg);
    svg::register(reg);
    tessellate::register(reg);
    curvature::register(reg);
    texture_layers::register(reg);
}
