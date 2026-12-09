//! Behaviour tests for the sculpt brushes, voxel remesh and subdivide. Blender parity is in tests/ref
//! (numpy reference) and sculpt/scripts/oracle_*_blender.py; these tests check the direction of each effect.
use glam::DVec3;
use hcsmith_sculpt::brush::Brush;
use hcsmith_sculpt::mesh::SculptMesh;
use hcsmith_sculpt::remesh::voxel_remesh;
use hcsmith_sculpt::stroke::{StrokeInput, run_stroke};
use hcsmith_sculpt::subdiv::{Boundary, PolyMesh, refine};

/// UV sphere, Z-up, centre 0, closed (poles are single vertices), outward winding.
fn uv_sphere(r: f64, rings: usize, segs: usize) -> (Vec<DVec3>, Vec<[u32; 3]>) {
    let mut pos = vec![DVec3::new(0.0, 0.0, r)];
    for i in 1..rings {
        let th = std::f64::consts::PI * i as f64 / rings as f64;
        for j in 0..segs {
            let ph = 2.0 * std::f64::consts::PI * j as f64 / segs as f64;
            pos.push(DVec3::new(r * th.sin() * ph.cos(), r * th.sin() * ph.sin(), r * th.cos()));
        }
    }
    pos.push(DVec3::new(0.0, 0.0, -r));
    let s = segs as u32;
    let ring = |i: usize, j: usize| 1 + (i as u32 - 1) * s + (j as u32 % s);
    let bottom = pos.len() as u32 - 1;
    let mut tris = Vec::new();
    for j in 0..segs {
        tris.push([0, ring(1, j), ring(1, j + 1)]);
        tris.push([bottom, ring(rings - 1, j + 1), ring(rings - 1, j)]);
    }
    for i in 1..rings - 1 {
        for j in 0..segs {
            let (a, b, c, d) = (ring(i, j), ring(i, j + 1), ring(i + 1, j), ring(i + 1, j + 1));
            tris.push([a, c, b]);
            tris.push([b, c, d]);
        }
    }
    (pos, tris)
}

fn volume(pos: &[DVec3], tris: &[[u32; 3]]) -> f64 {
    tris.iter().map(|t| pos[t[0] as usize].dot(pos[t[1] as usize].cross(pos[t[2] as usize])) / 6.0).sum()
}

fn sphere_mesh() -> SculptMesh {
    let (p, t) = uv_sphere(0.5, 48, 96);
    SculptMesh::from_tris(p, t)
}

fn stroke(path: &[DVec3], radius: f64, symm: u8) -> StrokeInput {
    StrokeInput { path: path.to_vec(), pressure: vec![1.0], radius: vec![radius], view_dir: None, symm, lock: [false; 3], ..Default::default() }
}

fn brush(name: &str, strength: f64, subtract: bool) -> Brush {
    let mut b = Brush::preset(name).unwrap();
    b.strength = strength;
    b.dir_in = subtract;
    b
}

#[test]
fn draw_and_clay_strips_add_and_remove_volume() {
    let path = [DVec3::new(0.5, -0.15, 0.0), DVec3::new(0.5, 0.15, 0.0)];
    for name in ["draw", "clay_strips", "inflate", "blob", "layer"] {
        for subtract in [false, true] {
            let mut m = sphere_mesh();
            let v0 = volume(&m.pos, &m.tris);
            let r = run_stroke(&mut m, &brush(name, 0.5, subtract), &stroke(&path, 0.1, 0));
            assert!(!r.dabs.is_empty(), "{name}: no dabs");
            let dv = volume(&m.pos, &m.tris) - v0;
            if subtract {
                assert!(dv < -1e-6, "{name} subtract: volume change {dv}");
            } else {
                assert!(dv > 1e-6, "{name} add: volume change {dv}");
            }
        }
    }
}

#[test]
fn smooth_lowers_roughness() {
    let mut m = sphere_mesh();
    // noise on the radius near +X
    for (i, p) in m.pos.iter_mut().enumerate() {
        if p.x > 0.3 {
            let n = ((i * 7919) % 13) as f64 / 13.0 - 0.5;
            *p *= 1.0 + 0.02 * n;
        }
    }
    m.tag_positions_changed();
    let rough = |m: &SculptMesh| -> f64 {
        // mean distance of each vertex to the mean of its neighbours, inside the brush
        let mut s = 0.0;
        let mut c = 0;
        for v in 0..m.len() {
            if (m.pos[v] - DVec3::new(0.5, 0.0, 0.0)).length() < 0.12 {
                let nb = m.neighbors(v);
                let avg = nb.iter().map(|&j| m.pos[j as usize]).sum::<DVec3>() / nb.len() as f64;
                s += (m.pos[v] - avg).length();
                c += 1;
            }
        }
        s / c as f64
    };
    let before = rough(&m);
    run_stroke(&mut m, &brush("smooth", 1.0, false), &stroke(&[DVec3::new(0.5, 0.0, 0.0)], 0.2, 0));
    let after = rough(&m);
    assert!(after < before * 0.8, "roughness {before} -> {after}");
}

#[test]
fn grab_moves_the_centre_by_the_delta() {
    let mut m = sphere_mesh();
    let start = DVec3::new(0.5, 0.0, 0.0);
    let delta = DVec3::new(0.05, 0.0, 0.02);
    let near = (0..m.len()).min_by(|&a, &b| (m.pos[a] - start).length().total_cmp(&(m.pos[b] - start).length())).unwrap();
    let p0 = m.pos[near];
    let far = (0..m.len()).find(|&v| m.pos[v].x < -0.4).unwrap();
    let pf = m.pos[far];
    let mut b = brush("grab", 1.0, false);
    b.curve = hcsmith_sculpt::brush::Curve::parse("constant").unwrap();
    run_stroke(&mut m, &b, &stroke(&[start, start + delta], 0.1, 0));
    let moved = m.pos[near] - p0;
    assert!((moved - delta).length() < 1e-9, "moved {moved:?}, delta {delta:?}");
    assert_eq!(m.pos[far], pf, "a vertex outside the radius moved");
}

#[test]
fn full_mask_stops_every_brush() {
    let path = [DVec3::new(0.5, -0.1, 0.0), DVec3::new(0.5, 0.1, 0.0)];
    for name in ["draw", "clay_strips", "smooth", "inflate", "crease", "blob", "flatten", "grab", "pinch", "layer"] {
        let mut m = sphere_mesh();
        m.mask.iter_mut().for_each(|x| *x = 1.0);
        m.has_mask = true;
        let p0 = m.pos.clone();
        run_stroke(&mut m, &brush(name, 1.0, false), &stroke(&path, 0.1, 0));
        let max = m.pos.iter().zip(&p0).map(|(a, b)| (*a - *b).length()).fold(0.0, f64::max);
        assert_eq!(max, 0.0, "{name} moved a masked vertex by {max}");
    }
}

#[test]
fn mask_brush_paints_and_subtract_clears() {
    let mut m = sphere_mesh();
    run_stroke(&mut m, &brush("mask", 1.0, false), &stroke(&[DVec3::new(0.5, 0.0, 0.0)], 0.1, 0));
    let max = m.mask.iter().cloned().fold(0.0, f64::max);
    assert!(max > 0.5 && m.mask.iter().all(|&x| (0.0..=1.0).contains(&x)), "mask max {max}");
    run_stroke(&mut m, &brush("mask", 1.0, true), &stroke(&[DVec3::new(0.5, 0.0, 0.0)], 0.1, 0));
    let max2 = m.mask.iter().cloned().fold(0.0, f64::max);
    assert!(max2 < max, "subtract did not lower the mask: {max} -> {max2}");
}

#[test]
fn x_symmetry_mirrors_the_stroke() {
    let mut m = sphere_mesh();
    let p0 = m.pos.clone();
    run_stroke(&mut m, &brush("draw", 0.5, false), &stroke(&[DVec3::new(0.3, 0.3, 0.2828)], 0.1, 1));
    // the sphere vertices are mirror-symmetric in X: compare each displacement with its mirror vertex
    let mut checked = 0;
    for v in 0..m.len() {
        let d = m.pos[v] - p0[v];
        if d.length() < 1e-6 {
            continue;
        }
        let mirror = p0[v] * DVec3::new(-1.0, 1.0, 1.0);
        let w = (0..m.len()).min_by(|&a, &b| (p0[a] - mirror).length().total_cmp(&(p0[b] - mirror).length())).unwrap();
        if (p0[w] - mirror).length() > 1e-9 {
            continue;
        }
        let dw = m.pos[w] - p0[w];
        assert!((dw - d * DVec3::new(-1.0, 1.0, 1.0)).length() < 1e-6, "vertex {v}: {d:?} vs mirror {dw:?}");
        checked += 1;
    }
    assert!(checked > 10, "only {checked} mirror pairs checked");
}

#[test]
fn voxel_remesh_sphere_is_closed_and_keeps_volume() {
    let (p, t) = uv_sphere(0.5, 32, 64);
    let v_in = volume(&p, &t);
    let r = voxel_remesh(&p, &t, 0.02, 0.0).unwrap();
    // closed: every directed edge has its reverse exactly once
    let mut e: Vec<(u32, u32)> = r.tris.iter().flat_map(|t| [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])]).collect();
    e.sort_unstable();
    assert!(e.windows(2).all(|w| w[0] != w[1]));
    assert!(e.iter().all(|&(a, b)| e.binary_search(&(b, a)).is_ok()), "not watertight");
    let v_out = volume(&r.pos, &r.tris);
    assert!((v_out / v_in - 1.0).abs() < 0.01, "volume {v_in} -> {v_out}");
    // new edges are about one voxel long
    let mean_edge = r.tris.iter().map(|t| (r.pos[t[0] as usize] - r.pos[t[1] as usize]).length()).sum::<f64>() / r.tris.len() as f64;
    assert!(mean_edge > 0.01 && mean_edge < 0.03, "mean edge {mean_edge}");
    // positive iso makes it larger
    let r2 = voxel_remesh(&p, &t, 0.02, 0.01).unwrap();
    assert!(volume(&r2.pos, &r2.tris) > v_out);
}

#[test]
fn voxel_remesh_closes_a_small_hole() {
    let (p, mut t) = uv_sphere(0.5, 32, 64);
    t.remove(0); // one triangle at the pole: a hole much smaller than 2 voxels
    let r = voxel_remesh(&p, &t, 0.05, 0.0).unwrap();
    let v_out = volume(&r.pos, &r.tris);
    assert!(v_out > 0.45, "the hole let the inside out: volume {v_out}");
}

#[test]
fn subdivide_counts_and_shapes() {
    let (p, t) = uv_sphere(0.5, 8, 16);
    let pm = PolyMesh { pos: p.clone(), faces: t.iter().map(|x| x.to_vec()).collect(), ..Default::default() };
    let l1 = refine(&pm, false, Boundary::All);
    assert_eq!(l1.faces.len(), 3 * t.len());
    // closed triangle mesh: V' = V + E + F with E = 3F/2
    assert_eq!(l1.pos.len(), p.len() + 3 * t.len() / 2 + t.len());
    let l2 = refine(&l1, false, Boundary::All);
    assert_eq!(l2.faces.len(), 4 * l1.faces.len());
    let vol = |m: &PolyMesh| -> f64 {
        m.faces.iter().map(|f| (1..f.len() - 1).map(|i| m.pos[f[0] as usize].dot(m.pos[f[i] as usize].cross(m.pos[f[i + 1] as usize])) / 6.0).sum::<f64>()).sum()
    };
    // Catmull-Clark shrinks a convex closed mesh; simple keeps the old vertices and the volume
    assert!(vol(&l1) < vol(&pm));
    let s1 = refine(&pm, true, Boundary::All);
    assert_eq!(&s1.pos[..p.len()], &p[..]);
    assert!((vol(&s1) - vol(&pm)).abs() < 1e-12);
}

#[test]
fn subdivide_boundary_rules() {
    // one quad (open): with "all" the corners move (crease rule), with keep_corners they stay
    let pm = PolyMesh {
        pos: vec![DVec3::new(0.0, 0.0, 0.0), DVec3::new(1.0, 0.0, 0.0), DVec3::new(1.0, 1.0, 0.0), DVec3::new(0.0, 1.0, 0.0)],
        faces: vec![vec![0, 1, 2, 3]],
        ..Default::default()
    };
    let all = refine(&pm, false, Boundary::All);
    assert!((all.pos[0] - DVec3::new(0.125, 0.125, 0.0)).length() < 1e-12, "{:?}", all.pos[0]);
    let keep = refine(&pm, false, Boundary::KeepCorners);
    assert_eq!(keep.pos[0], DVec3::ZERO);
}
