//! MS-C tests: counts from Blender 5.2 (`blender -b`, the 4 x 4 grid fixture of the MS-C gate).

use super::eval;
use crate::topomesh::TopoMesh;
use serde_json::json;

fn grid4() -> TopoMesh {
    let mut v = Vec::new();
    for y in 0..5 {
        for x in 0..5 {
            v.push([x as f32 * 0.25, y as f32 * 0.25, 0.0]);
        }
    }
    let mut f = Vec::new();
    for y in 0..4u32 {
        for x in 0..4u32 {
            let a = y * 5 + x;
            f.push(vec![a, a + 1, a + 6, a + 5]);
        }
    }
    TopoMesh::from_pydata("grid", &v, &[], &f).unwrap()
}

fn counts(kind: &str, args: serde_json::Value) -> (usize, usize) {
    let r = eval(kind, &grid4(), &args).unwrap();
    (r.verts_len(), r.faces_len())
}

#[test]
fn solidify_counts() {
    assert_eq!(counts("SOLIDIFY", json!({})), (50, 48));
    assert_eq!(counts("SOLIDIFY", json!({"thickness": -0.03, "use_flip_normals": true, "use_rim_only": true})), (41, 32));
    assert_eq!(counts("SOLIDIFY", json!({"thickness": 0.05, "offset": 0.3, "use_rim": false})), (50, 32));
    assert_eq!(counts("SOLIDIFY", json!({"solidify_mode": "NON_MANIFOLD"})), (50, 48));
}

#[test]
fn wireframe_counts() {
    assert_eq!(counts("WIREFRAME", json!({})), (114, 128));
    assert_eq!(counts("WIREFRAME", json!({"thickness": 0.006, "use_replace": false, "use_even_offset": false})), (139, 144));
    assert_eq!(counts("WIREFRAME", json!({"thickness": 0.03, "use_boundary": true, "use_relative_offset": true, "use_crease": true, "crease_weight": 0.5})), (130, 160));
}

#[test]
fn smooth_disabled_keeps_positions() {
    let m = grid4();
    let r = eval("SMOOTH", &m, &json!({"factor": 0.0})).unwrap();
    assert_eq!(r.positions, m.positions);
}

#[test]
fn weld_merges_close_vertices() {
    // Two quads with a doubled shared edge: the weld joins the 2 doubled vertices.
    let v = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [2.0, 1.0, 0.0], [1.0, 1.0, 0.0]];
    let m = TopoMesh::from_pydata("two", &v, &[], &[vec![0, 1, 2, 3], vec![4, 5, 6, 7]]).unwrap();
    let r = eval("WELD", &m, &json!({})).unwrap();
    assert_eq!((r.verts_len(), r.edges.len(), r.faces_len()), (6, 7, 2));
}

#[test]
fn weighted_normal_sets_custom_normals() {
    let r = eval("WEIGHTED_NORMAL", &grid4(), &json!({"keep_sharp": true, "weight": 100})).unwrap();
    assert_eq!(r.custom_normals.as_ref().map(|c| c.len()), Some(64));
}

#[test]
fn empty_edge_domain_keeps_sharp_edge() {
    // WELD with a large distance merges the grid into 1 vertex (0 edges, 0 faces). Blender keeps
    // the `sharp_edge` layer on the empty edge domain (`TopoMesh::builtin_present`).
    let mut m = grid4();
    let ne = m.edges.len();
    m.set_sharp_edge(vec![false; ne]);
    let r = eval("WELD", &m, &json!({"merge_threshold": 10.0})).unwrap();
    assert_eq!((r.verts_len(), r.edges.len(), r.faces_len()), (1, 0, 0));
    assert!(r.has_sharp_edge());
    // Without the layer, the result has no layer.
    let r = eval("WELD", &grid4(), &json!({"merge_threshold": 10.0})).unwrap();
    assert!(!r.has_sharp_edge());
}
