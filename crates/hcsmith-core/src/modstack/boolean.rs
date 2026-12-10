//! BOOLEAN modifier geometry (lane MS-B): the `geometry::boolean::mesh_boolean` entry of Blender
//! v5.2.0 (`source/blender/geometry/intern/mesh_boolean.cc`) as `MOD_boolean.cc`
//! (`non_float_boolean_mesh`) calls it.
//!
//! Stage B2: the EXACT solver (`Solver::MeshArr`) is an exact port of Blender (`mesh_arr.rs`,
//! `mesh_boolean.rs`, `mesh_intersect.rs`, `cdt.rs`, `exact.rs`). See `mesh_arr.rs` for the kept
//! attributes. The text below is for the MANIFOLD solver.
//!
//! Stage B3 (manager decision (b), 2026-12-09): the MANIFOLD solver (`Solver::Manifold`) is a port
//! of `mesh_boolean_manifold.cc` over the Manifold library v3.5.2 that Blender 5.2 links
//! (`manifold.rs`, crate `hcsmith-manifold`). See `manifold.rs` for the kept attributes.
//!
//! The FLOAT solver (`BM_mesh_intersect`) is not ported.

pub mod bli_map;
pub mod cdt;
pub mod exact;
pub mod manifold;
pub mod mesh_arr;
pub mod mesh_boolean;
pub mod mesh_intersect;

use crate::topomesh::TopoMesh;

/// Blender `float4x4` storage: `m[col][row]`; `m[3]` is the translation.
pub type F4 = [[f32; 4]; 4];

/// `geometry::boolean::Operation` (= `eBooleanModifierOp`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Operation {
    Intersect,
    Union,
    Difference,
}

/// `geometry::boolean::Solver`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Solver {
    Float,
    MeshArr,
    Manifold,
}

/// `geometry::boolean::BooleanOpParameters`.
#[derive(Clone, Copy, Debug)]
pub struct Params {
    pub operation: Operation,
    pub solver: Solver,
    pub no_self_intersections: bool,
    pub watertight: bool,
}

/// `geometry::boolean::BooleanError`.
#[derive(Clone, Debug, PartialEq)]
pub enum BoolError {
    /// The indices of the input meshes that are not closed manifolds (empty: not known).
    NonManifold(Vec<usize>),
    /// `BooleanErrorType::ResultTooBig` (Manifold `ResultTooLarge`).
    ResultTooBig,
    Unknown(String),
}

/// One input: the mesh, its transform to the target space and its material remap
/// (`material_remaps[i]`; empty for the target).
pub struct Input<'a> {
    pub mesh: &'a TopoMesh,
    pub transform: F4,
    pub material_remap: Vec<i16>,
}

/// `clean_transform`: entries within 1e-6 of 0, 1 or -1 snap to that value.
pub fn clean_transform(m: &F4) -> F4 {
    let fuzz = 1e-6f32;
    let mut c = [[0f32; 4]; 4];
    for i in 0..4 {
        for j in 0..4 {
            let f = m[i][j];
            c[i][j] = if f.abs() <= fuzz {
                0.0
            } else if (f - 1.0).abs() <= fuzz {
                1.0
            } else if (f + 1.0).abs() <= fuzz {
                -1.0
            } else {
                f
            };
        }
    }
    c
}

/// `clean_float3`: a coordinate that is not finite becomes 0.
pub fn clean_float3(co: [f32; 3]) -> [f32; 3] {
    co.map(|x| if x.is_finite() { x } else { 0.0 })
}

/// `math::is_negative(float4x4)`: the determinant of the 3x3 part is negative.
pub fn is_negative(m: &F4) -> bool {
    let a = m;
    let det = a[0][0] * (a[1][1] * a[2][2] - a[2][1] * a[1][2]) - a[1][0] * (a[0][1] * a[2][2] - a[2][1] * a[0][2])
        + a[2][0] * (a[0][1] * a[1][2] - a[1][1] * a[0][2]);
    det < 0.0
}

/// `math::transform_point(float4x4, float3)`: `mat.view<3, 3>() * p + mat.location()`.
pub fn transform_point(m: &F4, p: [f32; 3]) -> [f32; 3] {
    let mut r = [0f32; 3];
    for (i, ri) in r.iter_mut().enumerate() {
        *ri = m[0][i] * p[0] + m[1][i] * p[1] + m[2][i] * p[2] + m[3][i];
    }
    r
}

fn is_identity(m: &F4) -> bool {
    (0..4).all(|i| (0..4).all(|j| m[i][j] == if i == j { 1.0 } else { 0.0 }))
}

/// The joined mesh material slots (`realize_instances` of the inputs): each mesh adds its slots,
/// or one empty slot when it has none; a slot that is already in the list is not added again.
pub fn joined_materials(meshes: &[&TopoMesh]) -> Vec<Option<usize>> {
    let mut out: Vec<Option<usize>> = Vec::new();
    for m in meshes {
        let slots: Vec<Option<usize>> = if m.materials.is_empty() { vec![None] } else { m.materials.clone() };
        for s in slots {
            if !out.contains(&s) {
                out.push(s);
            }
        }
    }
    out
}

/// The names of the joined UV layers: the target layers, then the new names of the operands.
fn joined_uv_names(meshes: &[&TopoMesh]) -> Vec<String> {
    let mut names: Vec<String> = Vec::new();
    for m in meshes {
        for l in &m.uv_layers {
            if !names.contains(&l.name) {
                names.push(l.name.clone());
            }
        }
    }
    names
}

/// `geometry::boolean::mesh_boolean` for the modifier. `transforms[i]` maps mesh i to the target
/// space (identity for the target). `materials_transfer`: the slots of the TRANSFER mode, else the
/// joined slots are used. On error the modifier keeps its input mesh and sets the error text.
pub fn mesh_boolean(inputs: &[Input], params: &Params, materials_transfer: Option<Vec<Option<usize>>>) -> Result<TopoMesh, BoolError> {
    match params.solver {
        // Stage B2: the exact port of the EXACT solver.
        Solver::MeshArr => mesh_arr::mesh_boolean_mesh_arr(inputs, params, materials_transfer),
        // Stage B3: the port of the MANIFOLD solver over the Manifold library.
        Solver::Manifold => manifold::mesh_boolean_manifold(inputs, params, materials_transfer),
        Solver::Float => Err(BoolError::Unknown("the FLOAT solver is not ported".into())),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cube(c: [f32; 3], h: f32) -> TopoMesh {
        let mut v = Vec::new();
        for i in 0..8 {
            v.push([c[0] + if i & 1 == 0 { -h } else { h }, c[1] + if i & 2 == 0 { -h } else { h }, c[2] + if i & 4 == 0 { -h } else { h }]);
        }
        let f = vec![vec![0, 2, 3, 1], vec![4, 5, 7, 6], vec![0, 1, 5, 4], vec![2, 6, 7, 3], vec![0, 4, 6, 2], vec![1, 3, 7, 5]];
        TopoMesh::from_pydata("cube", &v, &[], &f).unwrap()
    }

    fn ident() -> F4 {
        [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]
    }

    fn volume(m: &TopoMesh) -> f64 {
        let (tris, _) = m.loop_triangles();
        tris.iter()
            .map(|t| {
                let p = |c: u32| m.positions[m.corner_verts[c as usize] as usize].map(|x| x as f64);
                let (a, b, c) = (p(t[0]), p(t[1]), p(t[2]));
                (a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0]) + a[2] * (b[0] * c[1] - b[1] * c[0])) / 6.0
            })
            .sum()
    }

    #[test]
    fn difference_union_intersect_volumes() {
        let a = cube([0.0; 3], 1.0);
        let b = cube([1.0, 1.0, 1.0], 1.0);
        for (op, vol) in [(Operation::Difference, 7.0), (Operation::Union, 15.0), (Operation::Intersect, 1.0)] {
            let ins = [Input { mesh: &a, transform: ident(), material_remap: vec![] }, Input { mesh: &b, transform: ident(), material_remap: vec![0] }];
            let p = Params { operation: op, solver: Solver::Manifold, no_self_intersections: true, watertight: true };
            let r = mesh_boolean(&ins, &p, None).unwrap();
            assert!((volume(&r) - vol).abs() < 1e-9, "{op:?} {}", volume(&r));
        }
    }

    #[test]
    fn empty_intersection_and_transform() {
        let a = cube([0.0; 3], 1.0);
        let b = cube([5.0, 0.0, 0.0], 1.0);
        let ins = [Input { mesh: &a, transform: ident(), material_remap: vec![] }, Input { mesh: &b, transform: ident(), material_remap: vec![] }];
        let p = Params { operation: Operation::Intersect, solver: Solver::Manifold, no_self_intersections: true, watertight: true };
        assert_eq!(mesh_boolean(&ins, &p, None).unwrap().faces_len(), 0);
        // A moved operand (a transform that is not the identity).
        let mut m = ident();
        m[3][0] = 1.0;
        m[3][1] = 1.0;
        m[3][2] = 1.0;
        let ins = [Input { mesh: &a, transform: ident(), material_remap: vec![] }, Input { mesh: &a, transform: m, material_remap: vec![] }];
        let p = Params { operation: Operation::Difference, solver: Solver::Manifold, no_self_intersections: true, watertight: true };
        assert!((volume(&mesh_boolean(&ins, &p, None).unwrap()) - 7.0).abs() < 1e-9);
    }

    #[test]
    fn non_manifold_operand() {
        let a = cube([0.0; 3], 1.0);
        let mut b = cube([1.0; 3], 1.0);
        b.keep_faces(&[true, true, true, true, true, false]);
        let ins = [Input { mesh: &a, transform: ident(), material_remap: vec![] }, Input { mesh: &b, transform: ident(), material_remap: vec![] }];
        let p = Params { operation: Operation::Difference, solver: Solver::Manifold, no_self_intersections: true, watertight: true };
        assert_eq!(mesh_boolean(&ins, &p, None).unwrap_err(), BoolError::NonManifold(vec![1]));
    }

    #[test]
    fn joined_slots() {
        let mut a = cube([0.0; 3], 1.0);
        let mut b = cube([1.0; 3], 1.0);
        assert_eq!(joined_materials(&[&a, &b]), vec![None]);
        a.materials = vec![Some(3)];
        b.materials = vec![Some(5), Some(3)];
        assert_eq!(joined_materials(&[&a, &b]), vec![Some(3), Some(5)]);
    }
}
