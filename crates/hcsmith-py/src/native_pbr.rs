//! Native part of `_render_eevee.py` (lane M6-B): the engines of hcsmith-render (`BLENDER_EEVEE`,
//! `BLENDER_EEVEE_NEXT`) and its display processor (AgX, Filmic, looks, exposure, gamma: the Blender 5.2 colour
//! management port) for the common 8-bit write (`Image.save_render`, animation frames).

use pyo3::prelude::*;

pub fn register(_py: Python<'_>, _m: &Bound<'_, PyModule>) -> PyResult<()> {
    hcsmith_render::register_engines();
    Ok(())
}
