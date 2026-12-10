//! Lane MS-B native call: the geometry of the BOOLEAN modifier (`hcsmith_core::modstack::boolean`).
//! The Python side (`_mod_msb.py`, port of `MOD_boolean.cc`) collects the operands, transforms and
//! material remaps.

use crate::native_mesh::MeshData;
use hcsmith_core::modstack::boolean::{mesh_boolean, BoolError, Input, Operation, Params, Solver, F4};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// The result mesh, or the error kind and the input mesh indices.
type BoolResult = (Option<MeshData>, Option<(String, Vec<usize>)>);

/// `mod_boolean(meshes, transforms, remaps, operation, solver, use_self, hole_tolerant, transfer)`:
/// `transforms[i]` is 16 floats, column major (`m[col][row]`). Returns `(mesh, error)`: on a solver
/// error the mesh is None and `error` is `("NON_MANIFOLD", [mesh indices])` or `("UNKNOWN", [])`.
#[pyfunction]
#[pyo3(signature = (meshes, transforms, remaps, operation, solver, use_self, hole_tolerant, transfer=None))]
#[allow(clippy::too_many_arguments)]
fn mod_boolean(
    meshes: Vec<PyRef<'_, MeshData>>,
    transforms: Vec<Vec<f32>>,
    remaps: Vec<Vec<i16>>,
    operation: &str,
    solver: &str,
    use_self: bool,
    hole_tolerant: bool,
    transfer: Option<Vec<Option<usize>>>,
) -> PyResult<BoolResult> {
    if meshes.len() != transforms.len() || meshes.len() != remaps.len() || meshes.is_empty() {
        return Err(PyValueError::new_err("mod_boolean: meshes, transforms and remaps need the same length (1 or more)"));
    }
    let operation = match operation {
        "INTERSECT" => Operation::Intersect,
        "UNION" => Operation::Union,
        "DIFFERENCE" => Operation::Difference,
        o => return Err(PyValueError::new_err(format!("mod_boolean: operation {o:?} not in ('INTERSECT', 'UNION', 'DIFFERENCE')"))),
    };
    let solver = match solver {
        "FLOAT" => Solver::Float,
        "EXACT" => Solver::MeshArr,
        "MANIFOLD" => Solver::Manifold,
        s => return Err(PyValueError::new_err(format!("mod_boolean: solver {s:?} not in ('FLOAT', 'EXACT', 'MANIFOLD')"))),
    };
    let mut mats: Vec<F4> = Vec::with_capacity(transforms.len());
    for t in &transforms {
        if t.len() != 16 {
            return Err(PyValueError::new_err("mod_boolean: a transform needs 16 floats"));
        }
        let mut m = [[0f32; 4]; 4];
        for c in 0..4 {
            for r in 0..4 {
                m[c][r] = t[c * 4 + r];
            }
        }
        mats.push(m);
    }
    let guards: Vec<_> = meshes.iter().map(|m| m.slot.borrow()).collect();
    let inputs: Vec<Input> = guards
        .iter()
        .zip(mats)
        .zip(remaps)
        .map(|((g, transform), material_remap)| Input { mesh: &g.mesh, transform, material_remap })
        .collect();
    let params = Params { operation, solver, no_self_intersections: !use_self, watertight: !hole_tolerant };
    match mesh_boolean(&inputs, &params, transfer) {
        Ok(m) => Ok((Some(MeshData::new(m)), None)),
        Err(BoolError::NonManifold(ids)) => Ok((None, Some(("NON_MANIFOLD".into(), ids)))),
        Err(BoolError::ResultTooBig) => Ok((None, Some(("RESULT_TOO_BIG".into(), Vec::new())))),
        Err(BoolError::Unknown(_)) => Ok((None, Some(("UNKNOWN".into(), Vec::new())))),
    }
}

pub fn register(_py: Python<'_>, m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(mod_boolean, m)?)?;
    Ok(())
}
