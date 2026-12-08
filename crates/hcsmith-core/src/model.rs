//! Modelling: closed solids built in Z-up metres (primitives, convex hull, extrude, revolve), CSG
//! booleans (boolmesh, MPL-2.0), box UV projection and auto-smooth shading. Builders return a
//! `Solid` (welded triangle mesh, Z-up). `solid_to_mesh` converts it to glTF axes with normals.

use crate::mesh::{Attribute, MeshData};
use crate::scene::axes;
use crate::{Error, Result};
use glam::{DMat4, DVec2, DVec3};
use std::f64::consts::PI;

/// Welded, outward-wound triangle mesh (Z-up metres while building).
#[derive(Clone, Debug, Default)]
pub struct Solid {
    pub pos: Vec<DVec3>,
    pub tris: Vec<[u32; 3]>,
}

impl Solid {
    pub fn transform(&mut self, m: DMat4) {
        for p in self.pos.iter_mut() {
            *p = m.transform_point3(*p);
        }
        if m.determinant() < 0.0 {
            for t in self.tris.iter_mut() {
                t.swap(1, 2);
            }
        }
    }
    pub fn translate(mut self, d: DVec3) -> Solid {
        for p in self.pos.iter_mut() {
            *p += d;
        }
        self
    }
    pub fn append(&mut self, o: &Solid) {
        let b = self.pos.len() as u32;
        self.pos.extend_from_slice(&o.pos);
        self.tris.extend(o.tris.iter().map(|t| [t[0] + b, t[1] + b, t[2] + b]));
    }
    pub fn signed_volume(&self) -> f64 {
        self.tris.iter().map(|t| self.pos[t[0] as usize].dot(self.pos[t[1] as usize].cross(self.pos[t[2] as usize])) / 6.0).sum()
    }
    /// Flip all faces when the volume is negative (makes the winding outward for closed solids).
    pub fn orient_outward(&mut self) {
        if self.signed_volume() < 0.0 {
            for t in self.tris.iter_mut() {
                t.swap(1, 2);
            }
        }
    }
}

/// Unit vector of an axis name. Valid: X, Y, Z (also -X, -Y, -Z).
pub fn axis_vec(axis: &str) -> Result<DVec3> {
    Ok(match axis {
        "X" | "+X" => DVec3::X,
        "Y" | "+Y" => DVec3::Y,
        "Z" | "+Z" => DVec3::Z,
        "-X" => -DVec3::X,
        "-Y" => -DVec3::Y,
        "-Z" => -DVec3::Z,
        _ => return Err(Error::msg(format!("bad axis '{axis}'. Valid: X, Y, Z, -X, -Y, -Z"))),
    })
}

/// Rotation that maps +Z to the axis, and +X to a fixed reference (documented per axis):
/// axis Z: identity; axis X: +Z->+X, +X->+Y; axis Y: +Z->+Y, +X->+X (hole of a torus faces Y).
pub fn axis_frame(axis: &str) -> Result<DMat4> {
    Ok(match axis {
        "Z" | "+Z" => DMat4::IDENTITY,
        "-Z" => DMat4::from_rotation_x(PI),
        // columns: images of x, y, z
        "X" | "+X" => DMat4::from_cols(DVec3::Y.extend(0.0), DVec3::Z.extend(0.0), DVec3::X.extend(0.0), glam::DVec4::W),
        "-X" => DMat4::from_cols(DVec3::Y.extend(0.0), -DVec3::Z.extend(0.0), -DVec3::X.extend(0.0), glam::DVec4::W),
        "Y" | "+Y" => DMat4::from_cols(DVec3::X.extend(0.0), -DVec3::Z.extend(0.0), DVec3::Y.extend(0.0), glam::DVec4::W),
        "-Y" => DMat4::from_cols(DVec3::X.extend(0.0), DVec3::Z.extend(0.0), -DVec3::Y.extend(0.0), glam::DVec4::W),
        _ => return Err(Error::msg(format!("bad axis '{axis}'. Valid: X, Y, Z, -X, -Y, -Z"))),
    })
}

/// Axis-aligned box from its size and centre.
pub fn box_solid(size: DVec3, center: DVec3) -> Solid {
    let h = size * 0.5;
    let mut pos = Vec::new();
    for i in 0..8 {
        let s = DVec3::new(if i & 1 == 1 { 1.0 } else { -1.0 }, if i & 2 == 2 { 1.0 } else { -1.0 }, if i & 4 == 4 { 1.0 } else { -1.0 });
        pos.push(center + h * s);
    }
    // Faces (outward): -X, +X, -Y, +Y, -Z, +Z as quads.
    let quads = [[0, 4, 6, 2], [1, 3, 7, 5], [0, 1, 5, 4], [2, 6, 7, 3], [0, 2, 3, 1], [4, 5, 7, 6]];
    let mut tris = Vec::new();
    for q in quads {
        tris.push([q[0], q[1], q[2]]);
        tris.push([q[0], q[2], q[3]]);
    }
    Solid { pos, tris }
}

/// Box with all 12 edges bevelled (width `bevel` metres, `segments` >= 1; 1 = flat chamfer with
/// triangle corners, like Blender's Bevel modifier with 1 segment).
pub fn bevel_box_solid(size: DVec3, center: DVec3, bevel: f64, segments: usize) -> Result<Solid> {
    let h = size * 0.5;
    if bevel <= 0.0 {
        return Ok(box_solid(size, center));
    }
    if bevel * 2.0 >= size.min_element() {
        return Err(Error::msg(format!("bevel_m {bevel} is too large for size_m {:?} (it must be < half of the smallest side)", size.to_array())));
    }
    let s = segments.max(1);
    let mut pts = Vec::new();
    for i in 0..8 {
        let sg = DVec3::new(if i & 1 == 1 { 1.0 } else { -1.0 }, if i & 2 == 2 { 1.0 } else { -1.0 }, if i & 4 == 4 { 1.0 } else { -1.0 });
        let c = center + (h - DVec3::splat(bevel)) * sg;
        // Points on the octant: s segments along the arcs. For s = 1 only the three axis points.
        for a in 0..=s {
            for b in 0..=(s - a) {
                let k = s - a - b;
                let d = if s == 1 {
                    DVec3::new(a as f64, b as f64, k as f64)
                } else {
                    // Spherical-ish direction from barycentric grid (normalized).
                    DVec3::new(a as f64, b as f64, k as f64).normalize()
                };
                let d = if s == 1 { d } else { d };
                pts.push(c + d * sg * bevel);
            }
        }
    }
    convex_hull(&pts)
}

/// Cylinder / cone / frustum / prism around `axis` through `center`, height `depth` along the axis.
/// `r1` bottom radius, `r2` top radius (0 = cone tip). The first corner is at angle 0, which is
/// +X for axis Z, +Y for axis X and +X for axis Y; corners go counter-clockwise seen from the
/// axis tip.
pub fn cylinder_solid(r1: f64, r2: f64, depth: f64, segments: usize, axis: &str, center: DVec3) -> Result<Solid> {
    let n = segments.max(3);
    let hz = depth * 0.5;
    let mut pos = Vec::new();
    let mut tris = Vec::new();
    let ring = |r: f64, z: f64, pos: &mut Vec<DVec3>| {
        for i in 0..n {
            let a = 2.0 * PI * i as f64 / n as f64;
            pos.push(DVec3::new(r * a.cos(), r * a.sin(), z));
        }
    };
    ring(r1, -hz, &mut pos);
    let top_tip = r2 <= 0.0;
    if top_tip {
        pos.push(DVec3::new(0.0, 0.0, hz));
    } else {
        ring(r2, hz, &mut pos);
    }
    let nu = n as u32;
    // Bottom cap (fan, facing -Z).
    let bc = pos.len() as u32;
    pos.push(DVec3::new(0.0, 0.0, -hz));
    for i in 0..nu {
        tris.push([bc, (i + 1) % nu, i]);
    }
    if top_tip {
        let tip = nu;
        for i in 0..nu {
            tris.push([i, (i + 1) % nu, tip]);
        }
    } else {
        let tc = pos.len() as u32;
        pos.push(DVec3::new(0.0, 0.0, hz));
        for i in 0..nu {
            let (a, b) = (i, (i + 1) % nu);
            tris.push([a, b, nu + b]);
            tris.push([a, nu + b, nu + a]);
            tris.push([tc, nu + a, nu + b]);
        }
    }
    let mut s = Solid { pos, tris };
    s.transform(DMat4::from_translation(center) * axis_frame(axis)?);
    Ok(s)
}

/// Tube (ring, annulus, hollow cylinder) along an axis: outer and inner radius, length `depth`,
/// centred on `center`. `inner = 0` gives a full cylinder. Corner 0 is at angle 0, as `cylinder_solid`.
pub fn tube_solid(outer: f64, inner: f64, depth: f64, segments: usize, axis: &str, center: DVec3) -> Result<Solid> {
    if outer <= 0.0 || depth <= 0.0 || inner < 0.0 {
        return Err(Error::msg("tube: outer_radius_m and depth_m must be > 0, inner_radius_m >= 0"));
    }
    if inner >= outer {
        return Err(Error::msg(format!("tube: inner_radius_m ({inner}) must be smaller than outer_radius_m ({outer})")));
    }
    if inner == 0.0 {
        return cylinder_solid(outer, outer, depth, segments, axis, center);
    }
    let n = segments.max(3);
    let hz = depth * 0.5;
    // Profile rings in (r, z), in order: outer bottom, outer top, inner top, inner bottom (closed loop).
    let prof = [(outer, -hz), (outer, hz), (inner, hz), (inner, -hz)];
    let mut pos = Vec::with_capacity(4 * n);
    for (r, z) in prof {
        for i in 0..n {
            let a = 2.0 * PI * i as f64 / n as f64;
            pos.push(DVec3::new(r * a.cos(), r * a.sin(), z));
        }
    }
    let mut tris = Vec::with_capacity(8 * n);
    let nu = n as u32;
    for k in 0..4u32 {
        let k1 = (k + 1) % 4;
        for i in 0..nu {
            let j = (i + 1) % nu;
            let (a, b, c, d) = (k * nu + i, k * nu + j, k1 * nu + j, k1 * nu + i);
            tris.push([a, b, c]);
            tris.push([a, c, d]);
        }
    }
    let mut s = Solid { pos, tris };
    s.transform(DMat4::from_translation(center) * axis_frame(axis)?);
    Ok(s)
}

/// Cylinder (or frustum) from point `a` (radius r1) to point `b` (radius r2), any direction.
/// Corner 0 lies in the direction of the world axis that is most perpendicular to a-b.
pub fn cylinder_between(r1: f64, r2: f64, a: DVec3, b: DVec3, segments: usize) -> Result<Solid> {
    let d = b - a;
    let len = d.length();
    if len < 1e-9 {
        return Err(Error::msg("cylinder: from_m and to_m must be different points"));
    }
    let mut s = cylinder_solid(r1, r2, len, segments, "Z", DVec3::ZERO)?;
    let dir = d / len;
    let rot = glam::DQuat::from_rotation_arc(DVec3::Z, dir);
    s.transform(DMat4::from_translation((a + b) * 0.5) * DMat4::from_quat(rot));
    Ok(s)
}

/// UV sphere (poles on Z).
pub fn sphere_solid(r: f64, segments: usize, rings: usize, center: DVec3) -> Solid {
    let n = segments.max(3);
    let m = rings.max(2);
    let mut pos = vec![DVec3::new(0.0, 0.0, -r)];
    for j in 1..m {
        let th = -PI / 2.0 + PI * j as f64 / m as f64;
        for i in 0..n {
            let a = 2.0 * PI * i as f64 / n as f64;
            pos.push(DVec3::new(r * th.cos() * a.cos(), r * th.cos() * a.sin(), r * th.sin()));
        }
    }
    pos.push(DVec3::new(0.0, 0.0, r));
    let top = (pos.len() - 1) as u32;
    let nu = n as u32;
    let ring = |j: u32, i: u32| 1 + j * nu + (i % nu);
    let mut tris = Vec::new();
    for i in 0..nu {
        tris.push([0, ring(0, i + 1), ring(0, i)]);
    }
    for j in 0..(m as u32 - 2) {
        for i in 0..nu {
            tris.push([ring(j, i), ring(j, i + 1), ring(j + 1, i + 1)]);
            tris.push([ring(j, i), ring(j + 1, i + 1), ring(j + 1, i)]);
        }
    }
    let last = m as u32 - 2;
    for i in 0..nu {
        tris.push([ring(last, i), ring(last, i + 1), top]);
    }
    Solid { pos, tris }.translate(center)
}

/// Torus. `axis` goes through the hole (Z: the ring lies flat in XY; Y: the ring stands in XZ).
pub fn torus_solid(major: f64, minor: f64, seg_major: usize, seg_minor: usize, axis: &str, center: DVec3) -> Result<Solid> {
    let (n, m) = (seg_major.max(3), seg_minor.max(3));
    let mut pos = Vec::new();
    for i in 0..n {
        let a = 2.0 * PI * i as f64 / n as f64;
        for j in 0..m {
            let b = 2.0 * PI * j as f64 / m as f64;
            let r = major + minor * b.cos();
            pos.push(DVec3::new(r * a.cos(), r * a.sin(), minor * b.sin()));
        }
    }
    let (nu, mu) = (n as u32, m as u32);
    let id = |i: u32, j: u32| (i % nu) * mu + (j % mu);
    let mut tris = Vec::new();
    for i in 0..nu {
        for j in 0..mu {
            tris.push([id(i, j), id(i + 1, j), id(i + 1, j + 1)]);
            tris.push([id(i, j), id(i + 1, j + 1), id(i, j + 1)]);
        }
    }
    let mut s = Solid { pos, tris };
    s.orient_outward();
    s.transform(DMat4::from_translation(center) * axis_frame(axis)?);
    Ok(s)
}

/// A 2D profile point or arc in the plane's (u, v) coordinates.
#[derive(Clone, Debug)]
pub enum ProfileItem {
    Point(DVec2),
    /// Arc from the previous point to `to`, around `center`, counter-clockwise when `ccw`.
    Arc { to: DVec2, center: DVec2, ccw: bool },
}

/// Expand arcs into points (`arc_segments` per half turn, at least 2 per arc).
pub fn expand_profile(items: &[ProfileItem], arc_segments: usize) -> Result<Vec<DVec2>> {
    let mut out: Vec<DVec2> = Vec::new();
    for it in items {
        match it {
            ProfileItem::Point(p) => out.push(*p),
            ProfileItem::Arc { to, center, ccw } => {
                let from = *out.last().ok_or_else(|| Error::msg("a profile cannot start with an arc; give a point first"))?;
                let r0 = (from - *center).length();
                let r1 = (*to - *center).length();
                if (r0 - r1).abs() > 1e-6 * r0.max(1.0) + 1e-9 {
                    return Err(Error::msg(format!("arc: the start {:?} and end {:?} are not at the same distance from center {:?} ({r0} vs {r1})", from.to_array(), to.to_array(), center.to_array())));
                }
                let a0 = (from.y - center.y).atan2(from.x - center.x);
                let mut a1 = (to.y - center.y).atan2(to.x - center.x);
                if *ccw {
                    while a1 <= a0 + 1e-12 {
                        a1 += 2.0 * PI;
                    }
                } else {
                    while a1 >= a0 - 1e-12 {
                        a1 -= 2.0 * PI;
                    }
                }
                let steps = (((a1 - a0).abs() / PI) * arc_segments as f64).ceil().max(2.0) as usize;
                for k in 1..=steps {
                    let a = a0 + (a1 - a0) * k as f64 / steps as f64;
                    if k == steps {
                        out.push(*to);
                    } else {
                        out.push(*center + DVec2::new(a.cos(), a.sin()) * r0);
                    }
                }
            }
        }
    }
    // Drop a closing duplicate and consecutive duplicates.
    out.dedup_by(|a, b| (*a - *b).length() < 1e-12);
    if out.len() > 1 && (out[0] - *out.last().unwrap()).length() < 1e-12 {
        out.pop();
    }
    if out.len() < 3 {
        return Err(Error::msg("a profile needs at least 3 distinct points"));
    }
    Ok(out)
}

/// The plane axes: (u axis, v axis, normal axis) for "XY", "XZ", "YZ" (also "YX", "ZX", "ZY").
pub fn plane_axes(plane: &str) -> Result<(usize, usize, usize)> {
    Ok(match plane {
        "XY" => (0, 1, 2),
        "YX" => (1, 0, 2),
        "XZ" => (0, 2, 1),
        "ZX" => (2, 0, 1),
        "YZ" => (1, 2, 0),
        "ZY" => (2, 1, 0),
        _ => return Err(Error::msg(format!("bad profile_plane '{plane}'. Valid: XY (extrude along Z), XZ (extrude along Y), YZ (extrude along X)"))),
    })
}

/// True if two edges of the closed profile that are not neighbours cross or touch. Ear clipping
/// alone accepts such an outline (for example an outer and an inner outline in one list) and
/// gives overlapping faces.
fn profile_crosses_itself(p: &[DVec2]) -> bool {
    let n = p.len();
    let orient = |a: DVec2, b: DVec2, c: DVec2| (b - a).perp_dot(c - a);
    let on_seg = |a: DVec2, b: DVec2, c: DVec2| c.x >= a.x.min(b.x) && c.x <= a.x.max(b.x) && c.y >= a.y.min(b.y) && c.y <= a.y.max(b.y);
    let hit = |a: DVec2, b: DVec2, c: DVec2, d: DVec2| {
        let (o1, o2, o3, o4) = (orient(a, b, c), orient(a, b, d), orient(c, d, a), orient(c, d, b));
        if ((o1 > 0.0 && o2 < 0.0) || (o1 < 0.0 && o2 > 0.0)) && ((o3 > 0.0 && o4 < 0.0) || (o3 < 0.0 && o4 > 0.0)) {
            return true;
        }
        (o1 == 0.0 && on_seg(a, b, c)) || (o2 == 0.0 && on_seg(a, b, d)) || (o3 == 0.0 && on_seg(c, d, a)) || (o4 == 0.0 && on_seg(c, d, b))
    };
    for i in 0..n {
        for j in i + 2..n {
            if i == 0 && j == n - 1 {
                continue;
            }
            if hit(p[i], p[(i + 1) % n], p[j], p[(j + 1) % n]) {
                return true;
            }
        }
    }
    false
}

/// Extrude a closed profile in `plane` along the plane normal axis from `range.0` to `range.1`.
pub fn extrude_solid(profile: &[DVec2], plane: &str, range: (f64, f64)) -> Result<Solid> {
    let (ua, va, na) = plane_axes(plane)?;
    let tri2 = (!profile_crosses_itself(profile)).then(|| crate::repair::ear_clip(profile)).flatten().ok_or_else(|| Error::msg("profile is not a simple polygon (it crosses itself, has collinear spikes, or has a hole). A profile has no holes: for a frame or a ring, extrude the outer outline and the hole outline as two objects (hole range_m 1 cm longer at each end), then boolean target=outer cutters=hole mode=difference"))?;
    let n = profile.len();
    let mk = |p: DVec2, w: f64| {
        let mut v = [0.0; 3];
        v[ua] = p.x;
        v[va] = p.y;
        v[na] = w;
        DVec3::from_array(v)
    };
    let (w0, w1) = (range.0.min(range.1), range.0.max(range.1));
    if (w1 - w0).abs() < 1e-12 {
        return Err(Error::msg("range_m has zero length"));
    }
    let mut pos = Vec::new();
    for p in profile {
        pos.push(mk(*p, w0));
    }
    for p in profile {
        pos.push(mk(*p, w1));
    }
    let nu = n as u32;
    let mut tris = Vec::new();
    for t in &tri2 {
        tris.push([t[0] as u32, t[2] as u32, t[1] as u32]);
        tris.push([nu + t[0] as u32, nu + t[1] as u32, nu + t[2] as u32]);
    }
    for i in 0..nu {
        let j = (i + 1) % nu;
        tris.push([i, j, nu + j]);
        tris.push([i, nu + j, nu + i]);
    }
    let mut s = Solid { pos, tris };
    s.orient_outward();
    Ok(s)
}

/// Revolve a profile of (radius, z) points around the Z axis by `angle_deg` (360 = closed).
/// Points with radius 0 are on the axis. Open ends of a full turn are capped.
pub fn revolve_solid(profile: &[DVec2], segments: usize, center: DVec3) -> Result<Solid> {
    let n = segments.max(3);
    if profile.iter().any(|p| p.x < -1e-12) {
        return Err(Error::msg("revolve: every radius (first number of a point) must be >= 0"));
    }
    let mut pos = Vec::new();
    let mut tris = Vec::new();
    // Vertex ids per profile point: one id on the axis, else n ring ids.
    let mut ids: Vec<Vec<u32>> = Vec::new();
    for p in profile {
        if p.x.abs() < 1e-12 {
            pos.push(DVec3::new(0.0, 0.0, p.y));
            ids.push(vec![(pos.len() - 1) as u32; n]);
        } else {
            let base = pos.len() as u32;
            for i in 0..n {
                let a = 2.0 * PI * i as f64 / n as f64;
                pos.push(DVec3::new(p.x * a.cos(), p.x * a.sin(), p.y));
            }
            ids.push((0..n as u32).map(|i| base + i).collect());
        }
    }
    let m = profile.len();
    for k in 0..m - 1 {
        for i in 0..n {
            let j = (i + 1) % n;
            let (a, b, c, d) = (ids[k][i], ids[k][j], ids[k + 1][j], ids[k + 1][i]);
            if a != b {
                tris.push([a, b, c]);
            }
            if c != d {
                tris.push([a, c, d]);
            }
        }
    }
    // Caps for ends that are not on the axis.
    for &(k, z) in &[(0usize, profile[0].y), (m - 1, profile[m - 1].y)] {
        if profile[k].x.abs() >= 1e-12 {
            pos.push(DVec3::new(0.0, 0.0, z));
            let c = (pos.len() - 1) as u32;
            for i in 0..n {
                let j = (i + 1) % n;
                tris.push([c, ids[k][j], ids[k][i]]);
            }
        }
    }
    tris.retain(|t| t[0] != t[1] && t[1] != t[2] && t[0] != t[2]);
    let mut s = Solid { pos, tris };
    // Make the cap windings consistent, then outward.
    let mut md = MeshData::from_positions(&s.pos.iter().map(|p| p.as_vec3()).collect::<Vec<_>>(), s.tris.iter().flat_map(|t| t.iter().copied()).collect());
    crate::repair::fix_winding(&mut md, 0.0);
    s.tris = md.indices.chunks_exact(3).map(|t| [t[0], t[1], t[2]]).collect();
    s.orient_outward();
    Ok(s.translate(center))
}

/// Convex hull (incremental). Returns a closed outward solid.
pub fn convex_hull(pts: &[DVec3]) -> Result<Solid> {
    if pts.len() < 4 {
        return Err(Error::msg("convex hull needs at least 4 points"));
    }
    let mut lo = pts[0];
    let mut hi = pts[0];
    for p in pts {
        lo = lo.min(*p);
        hi = hi.max(*p);
    }
    let eps = (hi - lo).length() * 1e-10;
    // Initial tetrahedron.
    let i0 = 0;
    let i1 = (0..pts.len()).max_by(|&a, &b| (pts[a] - pts[i0]).length_squared().partial_cmp(&(pts[b] - pts[i0]).length_squared()).unwrap()).unwrap();
    let line = pts[i1] - pts[i0];
    let i2 = (0..pts.len()).max_by(|&a, &b| line.cross(pts[a] - pts[i0]).length_squared().partial_cmp(&line.cross(pts[b] - pts[i0]).length_squared()).unwrap()).unwrap();
    let nrm = line.cross(pts[i2] - pts[i0]);
    let i3 = (0..pts.len()).max_by(|&a, &b| nrm.dot(pts[a] - pts[i0]).abs().partial_cmp(&nrm.dot(pts[b] - pts[i0]).abs()).unwrap()).unwrap();
    if nrm.length() < eps || nrm.dot(pts[i3] - pts[i0]).abs() < eps * nrm.length() {
        return Err(Error::msg("convex hull: the points are flat (coplanar)"));
    }
    let mut faces: Vec<[usize; 3]> = if nrm.dot(pts[i3] - pts[i0]) > 0.0 {
        vec![[i0, i2, i1], [i0, i1, i3], [i1, i2, i3], [i2, i0, i3]]
    } else {
        vec![[i0, i1, i2], [i0, i3, i1], [i1, i3, i2], [i2, i3, i0]]
    };
    let plane = |f: &[usize; 3]| -> (DVec3, f64) {
        let n = (pts[f[1]] - pts[f[0]]).cross(pts[f[2]] - pts[f[0]]).normalize_or_zero();
        (n, n.dot(pts[f[0]]))
    };
    for (pi, p) in pts.iter().enumerate() {
        if [i0, i1, i2, i3].contains(&pi) {
            continue;
        }
        let vis: Vec<bool> = faces
            .iter()
            .map(|f| {
                let (n, d) = plane(f);
                n.dot(*p) - d > eps
            })
            .collect();
        if !vis.iter().any(|&v| v) {
            continue;
        }
        // Horizon: directed edges of visible faces whose reverse is on a non-visible face.
        let mut edges = std::collections::HashMap::new();
        for (fi, f) in faces.iter().enumerate() {
            if vis[fi] {
                for k in 0..3 {
                    edges.insert((f[k], f[(k + 1) % 3]), ());
                }
            }
        }
        let mut horizon = Vec::new();
        for (fi, f) in faces.iter().enumerate() {
            if vis[fi] {
                for k in 0..3 {
                    let (a, b) = (f[k], f[(k + 1) % 3]);
                    if !edges.contains_key(&(b, a)) {
                        horizon.push((a, b));
                    }
                }
            }
        }
        let mut nf: Vec<[usize; 3]> = faces.iter().enumerate().filter(|(i, _)| !vis[*i]).map(|(_, f)| *f).collect();
        for (a, b) in horizon {
            nf.push([a, b, pi]);
        }
        faces = nf;
    }
    // Compact vertices.
    let mut map = vec![u32::MAX; pts.len()];
    let mut pos = Vec::new();
    let mut tris = Vec::new();
    for f in &faces {
        let mut t = [0u32; 3];
        for k in 0..3 {
            if map[f[k]] == u32::MAX {
                map[f[k]] = pos.len() as u32;
                pos.push(pts[f[k]]);
            }
            t[k] = map[f[k]];
        }
        tris.push(t);
    }
    let mut s = Solid { pos, tris };
    s.orient_outward();
    Ok(s)
}

/// Per-corner value carried through booleans: UV0 and a material slot id.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CornerVal {
    pub uv: [f64; 2],
    pub mat: f64,
}
impl std::ops::Add for CornerVal {
    type Output = CornerVal;
    fn add(self, o: CornerVal) -> CornerVal {
        CornerVal { uv: [self.uv[0] + o.uv[0], self.uv[1] + o.uv[1]], mat: self.mat + o.mat }
    }
}
impl std::ops::Mul<f64> for CornerVal {
    type Output = CornerVal;
    fn mul(self, s: f64) -> CornerVal {
        CornerVal { uv: [self.uv[0] * s, self.uv[1] * s], mat: self.mat * s }
    }
}

/// Triangle soup with per-corner values (for booleans), in any consistent space.
#[derive(Clone, Debug, Default)]
pub struct CsgMesh {
    pub pos: Vec<DVec3>,
    pub tris: Vec<[u32; 3]>,
    pub corner: Vec<CornerVal>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BoolOp {
    Union,
    Difference,
    Intersect,
}

impl BoolOp {
    pub fn parse(s: &str) -> Result<BoolOp> {
        Ok(match s {
            "union" => BoolOp::Union,
            "difference" => BoolOp::Difference,
            "intersect" => BoolOp::Intersect,
            _ => return Err(Error::msg(format!("bad mode '{s}'. Valid: difference, union, intersect"))),
        })
    }
}

/// CSG boolean (robust, boolmesh). Both inputs must be closed manifold solids (welded).
pub fn csg(a: &CsgMesh, b: &CsgMesh, op: BoolOp) -> Result<CsgMesh> {
    use boolmesh::prelude::*;
    let mk = |m: &CsgMesh, which: &str| -> Result<Manifold<CornerVal>> {
        let pos: Vec<f64> = m.pos.iter().flat_map(|p| [p.x, p.y, p.z]).collect();
        let idx: Vec<usize> = m.tris.iter().flat_map(|t| t.iter().map(|&i| i as usize)).collect();
        Manifold::new_with_values(&pos, &idx, &m.corner).map_err(|e| Error::msg(format!("boolean: the {which} is not a closed manifold solid ({e}). Run `repair` on it or check it with `inspect` (watertight must be true).")))
    };
    let (ma, mb) = (mk(a, "target")?, mk(b, "cutter")?);
    let o = match op {
        BoolOp::Union => OpType::Add,
        BoolOp::Difference => OpType::Subtract,
        BoolOp::Intersect => OpType::Intersect,
    };
    let r = compute_boolean(&ma, &mb, o).map_err(|e| Error::msg(format!("boolean failed: {e}")))?;
    let pos: Vec<DVec3> = r.ps.iter().map(|p| DVec3::new(p.x, p.y, p.z)).collect();
    let mut tris = Vec::new();
    let mut corner = Vec::new();
    for (f, h) in r.hs.chunks_exact(3).enumerate() {
        tris.push([h[0].tail as u32, h[1].tail as u32, h[2].tail as u32]);
        for k in 0..3 {
            corner.push(r.vals.get(f * 3 + k).cloned().unwrap_or_default());
        }
    }
    Ok(CsgMesh { pos, tris, corner })
}

/// Build a mesh (glTF axes) from a Z-up solid: per-corner UV/material values optional; normals by
/// auto smooth (`smooth_angle_deg`; 0 = flat).
pub fn solid_to_mesh(s: &Solid, smooth_angle_deg: f64) -> MeshData {
    let pos: Vec<glam::Vec3> = s.pos.iter().map(|p| axes::zup_to_gltf(*p).as_vec3()).collect();
    let mut md = MeshData::from_positions(&pos, s.tris.iter().flat_map(|t| t.iter().copied()).collect());
    shade_auto(&mut md, smooth_angle_deg);
    md
}

/// Auto smooth: split vertices where faces meet at more than `angle_deg` and set NORMAL
/// (angle-weighted). Other attributes are kept (corners copy their vertex).
pub fn shade_auto(md: &mut MeshData, angle_deg: f64) {
    if md.mode != 4 || md.tri_count() == 0 {
        return;
    }
    let pos: Vec<DVec3> = md.positions().iter().map(|p| p.as_dvec3()).collect();
    let (ids, nc) = crate::topo::weld_map(&pos, 0.0);
    let nf = md.tri_count();
    let mut fnorm = Vec::with_capacity(nf);
    let mut cw = Vec::with_capacity(nf * 3);
    for f in 0..nf {
        let t = md.tri(f);
        let p = [pos[t[0]], pos[t[1]], pos[t[2]]];
        fnorm.push((p[1] - p[0]).cross(p[2] - p[0]).normalize_or_zero());
        for k in 0..3 {
            let e1 = (p[(k + 1) % 3] - p[k]).normalize_or_zero();
            let e2 = (p[(k + 2) % 3] - p[k]).normalize_or_zero();
            cw.push(e1.dot(e2).clamp(-1.0, 1.0).acos());
        }
    }
    let mut cl: Vec<Vec<(usize, usize)>> = vec![Vec::new(); nc];
    for f in 0..nf {
        let t = md.tri(f);
        for k in 0..3 {
            cl[ids[t[k]] as usize].push((f, k));
        }
    }
    let cos_lim = if angle_deg <= 0.0 { 1.0 - 1e-9 } else { angle_deg.to_radians().cos() };
    // Corner normals.
    let mut corner_n = vec![DVec3::ZERO; nf * 3];
    for f in 0..nf {
        let t = md.tri(f);
        for k in 0..3 {
            let mut acc = DVec3::ZERO;
            for &(g, kg) in &cl[ids[t[k]] as usize] {
                if fnorm[g].dot(fnorm[f]) >= cos_lim {
                    acc += fnorm[g] * cw[g * 3 + kg];
                }
            }
            corner_n[f * 3 + k] = if acc.length_squared() > 1e-30 {
                acc.normalize()
            } else {
                // Degenerate face: use the mean of the non-degenerate faces around the vertex.
                let mut s = DVec3::ZERO;
                for &(g, kg) in &cl[ids[t[k]] as usize] {
                    s += fnorm[g] * cw[g * 3 + kg].max(1e-6);
                }
                if s.length_squared() > 1e-30 { s.normalize() } else { DVec3::Z }
            };
        }
    }
    // New vertices: (old vertex, quantized normal).
    let mut key_map: std::collections::HashMap<(u32, [i64; 3]), u32> = std::collections::HashMap::new();
    let mut new_to_old = Vec::new();
    let mut normals = Vec::new();
    let mut new_idx = Vec::with_capacity(nf * 3);
    for c in 0..nf * 3 {
        let v = md.indices[c];
        let n = corner_n[c];
        let q = [(n.x * 1e5).round() as i64, (n.y * 1e5).round() as i64, (n.z * 1e5).round() as i64];
        let id = *key_map.entry((v, q)).or_insert_with(|| {
            new_to_old.push(v);
            normals.extend_from_slice(&[n.x as f32, n.y as f32, n.z as f32]);
            (new_to_old.len() - 1) as u32
        });
        new_idx.push(id);
    }
    let (a, t) = md.gather_vertices(&new_to_old);
    md.attrs = a;
    md.targets = t;
    md.indices = new_idx;
    md.set_attr(Attribute::new("NORMAL", 3, normals));
}

/// Box (cube) UV projection in Z-up world axes: each face uses the two axes other than its
/// dominant normal axis; UV = coordinate / `scale_m` (metres per UV unit). Vertices split per face
/// direction. TEXCOORD_0 is replaced.
pub fn uv_box(md: &mut MeshData, world_zup: DMat4, scale_m: f64) {
    let nf = md.tri_count();
    let pos: Vec<DVec3> = md.positions().iter().map(|p| world_zup.transform_point3(p.as_dvec3())).collect();
    let mut key_map: std::collections::HashMap<(u32, u8), u32> = std::collections::HashMap::new();
    let mut new_to_old = Vec::new();
    let mut uvs = Vec::new();
    let mut new_idx = Vec::with_capacity(nf * 3);
    for f in 0..nf {
        let t = md.tri(f);
        let n = (pos[t[1]] - pos[t[0]]).cross(pos[t[2]] - pos[t[0]]);
        let a = n.abs();
        let (axis, sign) = if a.x >= a.y && a.x >= a.z { (0u8, n.x >= 0.0) } else if a.y >= a.z { (1, n.y >= 0.0) } else { (2, n.z >= 0.0) };
        let dir = axis * 2 + sign as u8;
        for &v in &t {
            let id = *key_map.entry((v as u32, dir)).or_insert_with(|| {
                let p = pos[v] / scale_m;
                // Right-handed views: +X face uses (Y, Z), -X (-Y, Z), +Y (-X, Z), -Y (X, Z), +Z (X, Y), -Z (X, -Y).
                let uv = match dir {
                    1 => [p.y, p.z],
                    0 => [-p.y, p.z],
                    3 => [-p.x, p.z],
                    2 => [p.x, p.z],
                    5 => [p.x, p.y],
                    _ => [p.x, -p.y],
                };
                new_to_old.push(v as u32);
                // glTF V goes down.
                uvs.extend_from_slice(&[uv[0] as f32, (1.0 - uv[1]) as f32]);
                (new_to_old.len() - 1) as u32
            });
            new_idx.push(id);
        }
    }
    let (a, t) = md.gather_vertices(&new_to_old);
    md.attrs = a;
    md.targets = t;
    md.indices = new_idx;
    md.set_attr(Attribute::new("TEXCOORD_0", 2, uvs));
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Bench note S2: an agent gave the outer outline and the hole outline in one `points` list.
    /// The error must name the fix (two extrudes + boolean difference).
    #[test]
    fn extrude_profile_with_hole_names_the_fix() {
        let sq = |h: f64| [DVec2::new(-h, -h), DVec2::new(h, -h), DVec2::new(h, h), DVec2::new(-h, h)];
        let pts: Vec<DVec2> = sq(0.5).into_iter().chain(sq(0.3)).collect();
        let e = match extrude_solid(&pts, "XZ", (-0.1, 0.1)) {
            Err(e) => e.to_string(),
            Ok(_) => panic!("a profile with a hole must fail"),
        };
        assert!(e.contains("has a hole") && e.contains("boolean") && e.contains("mode=difference"), "{e}");
        assert!(extrude_solid(&sq(0.5), "XZ", (-0.1, 0.1)).is_ok());
    }
}
