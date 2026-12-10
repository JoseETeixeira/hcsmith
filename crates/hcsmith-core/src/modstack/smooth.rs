//! SMOOTH modifier: port of Blender 5.2 `MOD_smooth.cc` (`smoothModifier_do`, `is_disabled`).
//! GPL-2.0-or-later (Blender Foundation); see THIRD_PARTY.md.

use super::msc_common::*;
use crate::topomesh::TopoMesh;
use crate::Result;
use serde_json::Value;

/// `is_disabled`: factor 0 or no axis.
pub fn is_disabled(args: &Value) -> bool {
    let fac = f32_arg(args, "factor", 0.5);
    let any_axis = bool_arg(args, "use_x", true) || bool_arg(args, "use_y", true) || bool_arg(args, "use_z", true);
    fac == 0.0 || !any_axis
}

/// `deform_verts` on a copy of `m`. A disabled modifier gives the mesh unchanged.
pub fn eval(m: &TopoMesh, args: &Value) -> Result<TopoMesh> {
    let mut r = m.clone();
    if is_disabled(args) {
        return Ok(r);
    }
    let fac_new = f32_arg(args, "factor", 0.5);
    let fac_orig = 1.0 - fac_new;
    let repeat = i32_arg(args, "iterations", 1);
    let invert_vgroup = bool_arg(args, "invert_vertex_group", false);
    let (ux, uy, uz) = (bool_arg(args, "use_x", true), bool_arg(args, "use_y", true), bool_arg(args, "use_z", true));
    let (dvert, defgrp_index) = get_vgroup(m, str_arg(args, "vertex_group", ""));
    let n = r.positions.len();
    let mut acc = vec![[0f32; 3]; n];
    let mut cnt = vec![0u32; n];
    let cos = &mut r.positions;
    for j in 0..repeat {
        if j != 0 {
            acc.iter_mut().for_each(|a| *a = [0.0; 3]);
            cnt.iter_mut().for_each(|c| *c = 0);
        }
        for e in &m.edges {
            let (i1, i2) = (e[0] as usize, e[1] as usize);
            // mid_v3_v3v3: (a + b) * 0.5
            let a = cos[i1];
            let b = cos[i2];
            let fvec = [(a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5, (a[2] + b[2]) * 0.5];
            cnt[i1] += 1;
            acc[i1] = add3(acc[i1], fvec);
            cnt[i2] += 1;
            acc[i2] = add3(acc[i2], fvec);
        }
        for i in 0..n {
            if cnt[i] > 0 {
                acc[i] = mul3(acc[i], 1.0 / cnt[i] as f32);
            }
            let vco_new = acc[i];
            let (f_new, f_orig) = match dvert {
                Some(dv) => {
                    let w = defvert_find_weight(&dv[i], defgrp_index);
                    let f_vgroup = if invert_vgroup { 1.0 - w } else { w };
                    if f_vgroup <= 0.0 {
                        continue;
                    }
                    let f_new = f_vgroup * fac_new;
                    (f_new, 1.0 - f_new)
                }
                None => (fac_new, fac_orig),
            };
            let o = &mut cos[i];
            if ux {
                o[0] = f_orig * o[0] + f_new * vco_new[0];
            }
            if uy {
                o[1] = f_orig * o[1] + f_new * vco_new[1];
            }
            if uz {
                o[2] = f_orig * o[2] + f_new * vco_new[2];
            }
        }
    }
    Ok(r)
}
