//! Agent-level controls: target displacement, target noise reduction, region guarantee, one_sided.
//! Values are neutral (not from a benchmark task).
use glam::DVec3;
use hcsmith_sculpt::brush::Brush;
use hcsmith_sculpt::control::{Control, Region, run_controlled};
use hcsmith_sculpt::mesh::SculptMesh;
use hcsmith_sculpt::stroke::StrokeInput;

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

const R: f64 = 0.8;

fn sphere() -> SculptMesh {
    let (p, t) = uv_sphere(R, 72, 144);
    SculptMesh::from_tris(p, t)
}

/// Sphere with deterministic radial noise (amplitude `amp`) on every vertex.
fn noisy_sphere(amp: f64) -> SculptMesh {
    let (mut p, t) = uv_sphere(R, 72, 144);
    let mut x: u64 = 0x9E3779B97F4A7C15;
    for q in p.iter_mut() {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        let u = (x >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0;
        *q *= 1.0 + amp * u / R;
    }
    SculptMesh::from_tris(p, t)
}

fn input(path: &[DVec3], radius: f64) -> StrokeInput {
    StrokeInput { path: path.to_vec(), pressure: vec![1.0], radius: vec![radius], view_dir: None, symm: 0, lock: [false; 3] }
}

fn ctl() -> Control {
    Control { repeat: 1, target_displacement: None, target_noise_reduction: None, max_repeat: 100, tolerance: 0.02, tolerance_abs: 1e-6, regions: None, one_sided: false, measure_noise: false }
}

fn brush(name: &str, strength: f64) -> Brush {
    let mut b = Brush::preset(name).unwrap();
    b.strength = strength;
    b
}

/// Radial displacement of the vertex nearest to `p`.
fn radial_at(m: &SculptMesh, start: &[DVec3], p: DVec3) -> f64 {
    let v = (0..start.len()).min_by(|&a, &b| (start[a] - p).length_squared().total_cmp(&(start[b] - p).length_squared())).unwrap();
    m.pos[v].length() - start[v].length()
}

#[test]
fn inflate_reaches_target_displacement() {
    let mut m = sphere();
    let start = m.pos.clone();
    let p = DVec3::new(0.0, R, 0.0);
    for target in [0.003, 0.017, 0.031] {
        let mut mm = SculptMesh::from_tris(start.clone(), m.tris.clone());
        let c = Control { target_displacement: Some(target), ..ctl() };
        let r = run_controlled(&mut mm, &brush("inflate", 0.5), &input(&[p], 0.15), &c);
        assert_eq!(r.target_ok, Some(true), "target {target}: {r:?}");
        assert!((r.peak - target).abs() <= 0.02 * target, "target {target}: peak {}", r.peak);
        let at = radial_at(&mm, &start, p);
        assert!((at - target).abs() <= 0.03 * target, "target {target}: radial at the dab centre {at}");
        assert!(r.passes > 1 || target < 0.004, "target {target}: passes {}", r.passes);
    }
    m.tag_positions_changed();
}

#[test]
fn crease_target_along_path_with_tube_region() {
    let mut m = sphere();
    let start = m.pos.clone();
    let a = DVec3::new(0.3, -0.2, 0.0).normalize() * R;
    let b = DVec3::new(0.3, 0.2, 0.0).normalize() * R;
    let target = 0.006;
    let tube = 0.05;
    // the region path follows the surface (a straight line from a to b goes far under the sphere)
    let arc = arc_on_sphere(a, b, tube);
    let c = Control { target_displacement: Some(target), regions: Some(vec![Region::Tube { path: arc.clone(), radius: tube }]), ..ctl() };
    let mut br = brush("crease", 0.5);
    br.dir_in = true;
    // brush radius larger than the region: the region still holds
    let r = run_controlled(&mut m, &br, &input(&[a, b], 0.07), &c);
    assert_eq!(r.target_ok, Some(true), "{r:?}");
    let mut deepest: f64 = 0.0;
    for v in 0..m.len() {
        let inside = hcsmith_sculpt::control::polyline_dist(start[v], &arc) <= tube;
        if !inside {
            assert_eq!(m.pos[v], start[v], "vertex {v} outside the region moved");
        } else {
            deepest = deepest.max(start[v].length() - m.pos[v].length());
        }
    }
    assert!((deepest - target).abs() < 0.1 * target, "deepest radial {deepest}");
}

/// Points on the sphere (radius R) along the great arc from `a` to `b`, at most `step` apart.
fn arc_on_sphere(a: DVec3, b: DVec3, step: f64) -> Vec<DVec3> {
    let ang = a.normalize().angle_between(b.normalize());
    let n = ((ang * R / step).ceil() as usize).max(1);
    (0..=n)
        .map(|k| {
            let t = k as f64 / n as f64;
            let p = a.normalize() * ((1.0 - t) * ang).sin() + b.normalize() * (t * ang).sin();
            p.normalize() * R
        })
        .collect()
}

/// Bench finding (round 5a): a 2-point region tube around the straight chord between two surface points. The
/// chord goes 41.7 mm under the surface, so the region cuts off most of the stroke. The op must not report the
/// target as reached, and it must say why.
#[test]
fn region_chord_under_the_surface_does_not_count_as_reached() {
    let depth = 0.0417;
    let half = (1.0 - depth / R).acos();
    let a = DVec3::new(half.cos(), -half.sin(), 0.0) * R;
    let b = DVec3::new(half.cos(), half.sin(), 0.0) * R;
    assert!((R - ((a + b) * 0.5).length() - depth).abs() < 1e-9);
    let (radius, target) = (0.032, 0.006);
    let mut br = brush("crease", 0.5);
    br.dir_in = true;
    let mut m = sphere();
    let c = Control { target_displacement: Some(target), regions: Some(vec![Region::Tube { path: vec![a, b], radius }]), ..ctl() };
    let r = run_controlled(&mut m, &br, &input(&[a, b], radius), &c);
    assert!(r.dabs_checked > 10, "{r:?}");
    assert!(hcsmith_sculpt::control::region_cuts_off_path(&r), "{r:?}");
    assert_eq!(r.target_ok, Some(false), "{r:?}");
    assert!(r.note.as_deref().unwrap_or("").contains("cuts off the stroke"), "{r:?}");
    // the same stroke with the region path on the surface reaches the target
    let mut m2 = sphere();
    let arc = arc_on_sphere(a, b, radius);
    let c2 = Control { target_displacement: Some(target), regions: Some(vec![Region::Tube { path: arc, radius }]), ..ctl() };
    let r2 = run_controlled(&mut m2, &br, &input(&[a, b], radius), &c2);
    assert_eq!(r2.dabs_outside_region, 0, "{r2:?}");
    assert_eq!(r2.target_ok, Some(true), "{r2:?}");
}

#[test]
fn smooth_reaches_target_noise_reduction_in_region() {
    let amp = 0.003;
    let mut m = noisy_sphere(amp);
    let start = m.pos.clone();
    let centre = DVec3::new(0.0, 0.0, -1.0).normalize() * R;
    let centre = (centre + DVec3::new(0.3, 0.0, 0.0)).normalize() * R;
    let reg = 0.15;
    let c = Control { target_noise_reduction: Some(0.5), measure_noise: true, regions: Some(vec![Region::Sphere { center: centre, radius: reg }]), ..ctl() };
    let mut br = brush("smooth", 0.5);
    br.curve = hcsmith_sculpt::brush::Curve::Constant;
    br.smooth_surface = true;
    let r = run_controlled(&mut m, &br, &input(&[centre], reg * 1.2), &c);
    assert_eq!(r.noise_ok, Some(true), "{r:?}");
    let (n0, n1) = (r.noise_before.unwrap(), r.noise_after.unwrap());
    assert!(n1 <= 0.5 * n0, "noise {n0} -> {n1}");
    // independent measure: RMS of (|p| - R) inside the region drops by the same order
    let (mut s0, mut s1, mut k) = (0.0, 0.0, 0);
    for v in 0..m.len() {
        if (start[v] - centre).length() <= reg {
            s0 += (start[v].length() - R).powi(2);
            s1 += (m.pos[v].length() - R).powi(2);
            k += 1;
        } else {
            assert_eq!(m.pos[v], start[v], "vertex {v} outside the region moved");
        }
    }
    let (s0, s1) = ((s0 / k as f64).sqrt(), (s1 / k as f64).sqrt());
    assert!(s1 <= 0.6 * s0, "radial RMS {s0} -> {s1} (the tool reports {n0} -> {n1})");
}

#[test]
fn smooth_stops_when_more_passes_do_not_help() {
    // a target that cannot be met (99.9 %): the op stops early with a note, not at max_repeat
    let mut m = noisy_sphere(0.002);
    let centre = DVec3::new(R, 0.0, 0.0);
    // laplacian smooth: the cap sinks, so the noise against the start surface stops going down
    let c = Control { target_noise_reduction: Some(0.999), measure_noise: true, max_repeat: 400, regions: Some(vec![Region::Sphere { center: centre, radius: 0.15 }]), ..ctl() };
    let r = run_controlled(&mut m, &brush("smooth", 1.0), &input(&[centre], 0.2), &c);
    assert_eq!(r.noise_ok, Some(false));
    assert!(r.note.is_some() && r.passes < 400, "{r:?}");
    assert!(r.noise_after.unwrap() <= r.noise_before.unwrap());
}

#[test]
fn draw_target_and_one_sided() {
    let mut m = noisy_sphere(0.001);
    let start = m.pos.clone();
    let p = DVec3::new(-R, 0.0, 0.0);
    let c = Control { target_displacement: Some(0.012), one_sided: true, regions: Some(vec![Region::Sphere { center: p, radius: 0.12 }]), ..ctl() };
    let r = run_controlled(&mut m, &brush("draw", 0.3), &input(&[p], 0.1), &c);
    assert_eq!(r.target_ok, Some(true), "{r:?}");
    let n: Vec<DVec3> = {
        let mut s = SculptMesh::from_tris(start.clone(), m.tris.clone());
        s.normals().to_vec()
    };
    for v in 0..m.len() {
        assert!((m.pos[v] - start[v]).dot(n[v]) >= -1e-12, "vertex {v} moved inward");
    }
}

#[test]
fn plain_repeat_is_unchanged_by_the_controls() {
    // without targets and region, run_controlled = repeat x run_stroke (the parity path)
    let mut a = sphere();
    let mut b = sphere();
    let br = brush("inflate", 0.4);
    let inp = input(&[DVec3::new(0.0, 0.0, R)], 0.2);
    let r = run_controlled(&mut a, &br, &inp, &Control { repeat: 3, ..ctl() });
    for _ in 0..3 {
        hcsmith_sculpt::stroke::run_stroke(&mut b, &br, &inp);
    }
    assert_eq!(r.passes, 3);
    assert_eq!(a.pos, b.pos);
}

#[test]
fn surface_smooth_keeps_the_shape_better_than_laplacian() {
    // clean sphere: Laplacian smooth makes the cap smaller; Surface smooth (shape preservation) much less
    let p = DVec3::new(0.0, -R, 0.0);
    let sink = |surface: bool| {
        let mut m = sphere();
        let start = m.pos.clone();
        let mut b = brush("smooth", 1.0);
        b.smooth_surface = surface;
        run_controlled(&mut m, &b, &input(&[p], 0.2), &Control { repeat: 5, ..ctl() });
        -radial_at(&m, &start, p)
    };
    let (lap, surf) = (sink(false), sink(true));
    assert!(lap > 0.0 && surf < 0.5 * lap, "sink laplacian {lap}, surface {surf}");
}

/// Radial RMS reduction and mean radial shift inside the region; asserts that nothing outside moved.
fn judge(m: &SculptMesh, start: &[DVec3], centre: DVec3, reg: f64) -> (f64, f64) {
    let (mut s0, mut s1, mut mean, mut k) = (0.0, 0.0, 0.0, 0);
    for v in 0..m.len() {
        if (start[v] - centre).length() <= reg {
            s0 += (start[v].length() - R).powi(2);
            s1 += (m.pos[v].length() - R).powi(2);
            mean += m.pos[v].length() - R;
            k += 1;
        } else {
            assert_eq!(m.pos[v], start[v]);
        }
    }
    (1.0 - (s1 / s0).sqrt(), mean / k as f64)
}

#[test]
fn fit_smooth_reaches_high_targets_without_sinking() {
    let centre = DVec3::new(0.0, -1.0, 0.4).normalize() * R;
    let reg = 0.15;
    let c = Control { target_noise_reduction: Some(0.8), measure_noise: true, regions: Some(vec![Region::Sphere { center: centre, radius: reg }]), ..ctl() };
    let mut br = brush("smooth", 0.7);
    br.smooth_fit = true;
    // noise only in the region (clean surroundings): the report is the true value
    let mut m = noisy_sphere(0.003);
    let (p, _) = uv_sphere(R, 72, 144);
    for v in 0..m.len() {
        if (p[v] - centre).length() > reg {
            m.pos[v] = p[v];
        }
    }
    let start = m.pos.clone();
    let r = run_controlled(&mut m, &br, &input(&[centre], reg * 1.3), &c);
    assert_eq!(r.noise_ok, Some(true), "{r:?}");
    let tool = 1.0 - r.noise_after.unwrap() / r.noise_before.unwrap();
    let (red, shift) = judge(&m, &start, centre, reg);
    assert!(red >= 0.78 && (red - tool).abs() < 0.03, "radial RMS reduction {red}, tool {tool}");
    assert!(shift.abs() < 2e-4, "mean radial shift {shift}");
    // noise everywhere: the surroundings are noisy too, so the reference carries some noise and the true
    // reduction is lower than the report (documented limit)
    let mut m = noisy_sphere(0.003);
    let start = m.pos.clone();
    let r = run_controlled(&mut m, &br, &input(&[centre], reg * 1.3), &c);
    let (red, _) = judge(&m, &start, centre, reg);
    assert_eq!(r.noise_ok, Some(true));
    assert!(red >= 0.6, "radial RMS reduction with noisy surroundings {red}");
}
