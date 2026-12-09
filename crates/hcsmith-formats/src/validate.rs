//! Blender 5.2 `bke::mesh_validate(mesh, verbose, allow_missing_edges)` on a `TopoMesh`
//! (`blenkernel/intern/mesh_validate.cc`, `mesh_validate_impl`).
//!
//! The parts that importer meshes can need: bad and duplicate edges, bad face offsets and
//! vertices, faces with a repeated vertex, duplicate faces, missing edges, bad corner edges,
//! negative material indices and non-finite float attributes.

use hcsmith_core::topomesh::TopoMesh;
use std::collections::HashSet;

fn ordered(a: u32, b: u32) -> (u32, u32) {
    if a < b { (a, b) } else { (b, a) }
}

/// Returns true when the mesh was valid.
pub fn mesh_validate(m: &mut TopoMesh, allow_missing_edges: bool) -> bool {
    let nv = m.positions.len() as u32;
    let ne = m.edges.len();
    // find_edges_bad_verts
    let mut valid_edge: Vec<bool> = m.edges.iter().map(|e| !(e[0] == e[1] || e[0] >= nv || e[1] >= nv)).collect();
    // find_edges_duplicates (on the valid edges, in index order); unique_edges keeps them.
    let mut unique_edges: HashSet<(u32, u32)> = HashSet::with_capacity(ne);
    for (i, e) in m.edges.iter().enumerate() {
        if valid_edge[i] && !unique_edges.insert(ordered(e[0], e[1])) {
            valid_edge[i] = false;
        }
    }
    let nf = m.faces_len();
    let mut valid_face = vec![true; nf];
    // find_faces_bad_offsets
    let offsets_ok = nf == 0
        || (m.face_offsets.last().copied() == Some(m.corner_verts.len() as u32)
            && m.face_offsets[0] == 0
            && m.face_offsets.windows(2).all(|w| w[1] >= w[0]));
    if !offsets_ok {
        valid_face.iter_mut().for_each(|v| *v = false);
    } else {
        for f in 0..nf {
            if m.face_offsets[f + 1] - m.face_offsets[f] < 3 {
                valid_face[f] = false;
            }
        }
    }
    // find_faces_bad_verts
    for f in 0..nf {
        if valid_face[f] && m.face_verts(f).iter().any(|&v| v >= nv) {
            valid_face[f] = false;
        }
    }
    // find_faces_duplicate_verts
    for f in 0..nf {
        if !valid_face[f] {
            continue;
        }
        let mut set = HashSet::new();
        if m.face_verts(f).iter().any(|&v| !set.insert(v)) {
            valid_face[f] = false;
        }
    }
    // find_duplicate_faces: order from the smallest index toward the smaller neighbour.
    {
        let mut seen: HashSet<Vec<u32>> = HashSet::new();
        for f in 0..nf {
            if !valid_face[f] {
                continue;
            }
            let vs = m.face_verts(f);
            let n = vs.len();
            let mut i_min = 0;
            for i in 1..n {
                if vs[i] < vs[i_min] {
                    i_min = i;
                }
            }
            let prev = vs[(i_min + n - 1) % n];
            let next = vs[(i_min + 1) % n];
            let key: Vec<u32> = if next < prev {
                (0..n).map(|i| vs[(i_min + i) % n]).collect()
            } else {
                (0..n).map(|i| vs[(i_min + n - i) % n]).collect()
            };
            if !seen.insert(key) {
                valid_face[f] = false;
            }
        }
    }
    // find_faces_missing_edges
    let valid_and_missing = valid_face.clone();
    let mut any_missing = false;
    for f in 0..nf {
        if !valid_face[f] {
            continue;
        }
        let vs = m.face_verts(f);
        let n = vs.len();
        if (0..n).any(|k| !unique_edges.contains(&ordered(vs[k], vs[(k + 1) % n]))) {
            valid_face[f] = false;
            any_missing = true;
        }
    }
    // find_faces_bad_edges (on the faces with all their edges)
    let mut any_corner_edges_bad = false;
    if m.corner_edges.len() != m.corner_verts.len() {
        any_corner_edges_bad = valid_face.iter().any(|&v| v);
    } else {
        'outer: for f in 0..nf {
            if !valid_face[f] {
                continue;
            }
            let r = m.face(f);
            let n = r.len();
            for k in 0..n {
                let c = r.start + k;
                let e = m.corner_edges[c] as usize;
                if e >= ne {
                    any_corner_edges_bad = true;
                    break 'outer;
                }
                let next = r.start + (k + 1) % n;
                let ed = m.edges[e];
                if ordered(ed[0], ed[1]) != ordered(m.corner_verts[c], m.corner_verts[next]) {
                    any_corner_edges_bad = true;
                    break 'outer;
                }
            }
        }
    }
    let valid_faces_count = if allow_missing_edges { valid_and_missing.iter().filter(|&&v| v).count() } else { valid_face.iter().filter(|&&v| v).count() };
    let edges_kept = valid_edge.iter().filter(|&&v| v).count();
    let mut valid = edges_kept == ne && valid_faces_count == nf && !any_corner_edges_bad;

    if valid_and_missing.iter().filter(|&&v| v).count() < nf {
        m.keep_faces(&valid_and_missing);
    }
    let any_edges_removed = edges_kept < ne;
    if any_edges_removed {
        let src: Vec<Option<usize>> = (0..ne).filter(|&i| valid_edge[i]).map(Some).collect();
        m.gather_edge_attrs(&src);
        if m.sharp_edge.len() == ne {
            m.sharp_edge = (0..ne).filter(|&i| valid_edge[i]).map(|i| m.sharp_edge[i]).collect();
        }
        m.edges = (0..ne).filter(|&i| valid_edge[i]).map(|i| m.edges[i]).collect();
    }
    if any_corner_edges_bad || any_edges_removed || any_missing {
        m.calc_edges(true);
    }
    // validate_material_indices(mesh, only_check_negative = true)
    if m.material_index.iter().any(|&x| x < 0) {
        valid = false;
        for x in m.material_index.iter_mut() {
            if *x < 0 {
                *x = 0;
            }
        }
    }
    // validate_generic_attributes: non-finite floats take the default value (zero).
    let bad = |v: &[f32]| v.iter().any(|x| !x.is_finite());
    let fix3 = |v: &mut Vec<[f32; 3]>| {
        let mut any = false;
        for p in v.iter_mut() {
            if bad(p) {
                *p = [0.0; 3];
                any = true;
            }
        }
        any
    };
    if fix3(&mut m.positions) {
        valid = false;
    }
    for l in m.uv_layers.iter_mut() {
        for p in l.data.iter_mut() {
            if bad(p) {
                *p = [0.0; 2];
                valid = false;
            }
        }
    }
    for l in m.color_layers.iter_mut() {
        for p in l.data.iter_mut() {
            if bad(p) {
                *p = [0.0; 4];
                valid = false;
            }
        }
    }
    for a in m.attrs.iter_mut() {
        if !a.data_type.is_float() {
            continue;
        }
        let k = a.comps();
        let n = a.len();
        let mut vals = a.get_f64();
        let mut changed = false;
        for i in 0..n {
            if vals[i * k..(i + 1) * k].iter().any(|x| !(*x as f32).is_finite()) {
                for x in vals[i * k..(i + 1) * k].iter_mut() {
                    *x = 0.0;
                }
                changed = true;
            }
        }
        if changed {
            let _ = a.set_f64(&vals);
            valid = false;
        }
    }
    valid
}
