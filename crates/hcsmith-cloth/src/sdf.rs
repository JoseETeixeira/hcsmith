//! Collider signed distance field, a port of `buildCollider`, `winding`, `distance`, `voxel` and
//! `sample` in our clothing studio `live-worker.js` (our code). Magnitude: distance to the nearest
//! triangle (core BVH). Sign: generalized winding number (Jacobson et al. 2013) with the far-field
//! dipole approximation (Barill et al. 2018) on a cluster grid. The field is built lazily on voxels.
//! Works on open and self-intersecting body proxies. Z-up world metres, f64.

use glam::DVec3;
use hcsmith_core::bvh::Bvh;
use std::sync::Mutex;

const CLUSTER: f64 = 0.08;
const FAR: f64 = 2.5;
const PAD: f64 = 0.2;
/// Beyond this distance the magnitude saturates (the sign stays right).
const SEARCH: f64 = 0.06;

struct Cluster {
    tris: Vec<u32>,
    c: DVec3,
    area: DVec3,
    r: f64,
}

pub struct Sdf {
    pos: Vec<DVec3>,
    tris: Vec<[u32; 3]>,
    bvh: Bvh,
    clusters: Vec<Cluster>,
    origin: DVec3,
    voxel: f64,
    dims: [usize; 3],
    field: Mutex<Vec<f32>>,
}

impl Sdf {
    pub fn new(pos: Vec<DVec3>, tris: Vec<[u32; 3]>, voxel: f64) -> Sdf {
        let mut lo = DVec3::splat(f64::INFINITY);
        let mut hi = DVec3::splat(f64::NEG_INFINITY);
        for p in &pos {
            lo = lo.min(*p);
            hi = hi.max(*p);
        }
        if pos.is_empty() {
            lo = DVec3::ZERO;
            hi = DVec3::ZERO;
        }
        let origin = lo - DVec3::splat(PAD);
        let mut groups: std::collections::HashMap<[i64; 3], Vec<u32>> = Default::default();
        for (t, tri) in tris.iter().enumerate() {
            let c = (pos[tri[0] as usize] + pos[tri[1] as usize] + pos[tri[2] as usize]) / 3.0;
            let k = ((c - origin) / CLUSTER).floor();
            groups.entry([k.x as i64, k.y as i64, k.z as i64]).or_default().push(t as u32);
        }
        let mut keys: Vec<_> = groups.keys().copied().collect();
        keys.sort();
        let mut clusters = Vec::new();
        for k in keys {
            let ts = groups.remove(&k).unwrap();
            let mut a = DVec3::ZERO;
            let mut c = DVec3::ZERO;
            let mut area = 0.0;
            for &t in &ts {
                let tr = tris[t as usize];
                let (p0, p1, p2) = (pos[tr[0] as usize], pos[tr[1] as usize], pos[tr[2] as usize]);
                let n = (p1 - p0).cross(p2 - p0) / 2.0;
                let s = n.length();
                a += n;
                area += s;
                c += s * (p0 + p1 + p2) / 3.0;
            }
            c /= if area > 0.0 { area } else { 1.0 };
            let mut r = 0.0f64;
            for &t in &ts {
                for &v in &tris[t as usize] {
                    r = r.max((pos[v as usize] - c).length());
                }
            }
            clusters.push(Cluster { tris: ts, c, area: a, r });
        }
        let ext = hi + DVec3::splat(PAD) - origin;
        let dims = [(ext.x / voxel).ceil() as usize + 1, (ext.y / voxel).ceil() as usize + 1, (ext.z / voxel).ceil() as usize + 1];
        let bvh = Bvh::new(tris.iter().map(|t| [pos[t[0] as usize], pos[t[1] as usize], pos[t[2] as usize]]).collect());
        let field = Mutex::new(vec![f32::NAN; dims[0] * dims[1] * dims[2]]);
        Sdf { pos, tris, bvh, clusters, origin, voxel, dims, field }
    }

    /// Generalized winding number at p (about 1 inside a closed surface, 0 outside).
    pub fn winding(&self, p: DVec3) -> f64 {
        let mut w = 0.0;
        for g in &self.clusters {
            let d = g.c - p;
            let d2 = d.length_squared();
            if d2 > (g.r * FAR) * (g.r * FAR) {
                w += d.dot(g.area) / (d2 * d2.sqrt());
                continue;
            }
            for &t in &g.tris {
                let tr = self.tris[t as usize];
                let a = self.pos[tr[0] as usize] - p;
                let b = self.pos[tr[1] as usize] - p;
                let c = self.pos[tr[2] as usize] - p;
                let (la, lb, lc) = (a.length(), b.length(), c.length());
                let det = a.dot(b.cross(c));
                w += 2.0 * det.atan2(la * lb * lc + a.dot(b) * lc + b.dot(c) * la + c.dot(a) * lb);
            }
        }
        w / (4.0 * std::f64::consts::PI)
    }

    /// Exact signed distance (no field): negative inside.
    pub fn distance(&self, p: DVec3) -> f64 {
        let d = self.bvh.closest(p, SEARCH).map(|h| (h.point - p).length()).unwrap_or(SEARCH);
        if self.winding(p).abs() > 0.5 { -d } else { d }
    }

    fn voxel_value(&self, f: &mut [f32], x: usize, y: usize, z: usize) -> f64 {
        let i = x + self.dims[0] * (y + self.dims[1] * z);
        let v = f[i];
        if v.is_nan() {
            let p = self.origin + DVec3::new(x as f64, y as f64, z as f64) * self.voxel;
            let d = self.distance(p) as f32;
            f[i] = d;
            d as f64
        } else {
            v as f64
        }
    }

    /// Trilinear distance and gradient. None outside the field box.
    pub fn sample(&self, p: DVec3) -> Option<(f64, DVec3)> {
        let fp = (p - self.origin) / self.voxel;
        let (x, y, z) = (fp.x.floor(), fp.y.floor(), fp.z.floor());
        if x < 0.0 || y < 0.0 || z < 0.0 {
            return None;
        }
        let (x, y, z) = (x as usize, y as usize, z as usize);
        if x + 1 >= self.dims[0] || y + 1 >= self.dims[1] || z + 1 >= self.dims[2] {
            return None;
        }
        let (u, v, w) = (fp.x - x as f64, fp.y - y as f64, fp.z - z as f64);
        let mut f = self.field.lock().unwrap();
        let c000 = self.voxel_value(&mut f, x, y, z);
        let c100 = self.voxel_value(&mut f, x + 1, y, z);
        let c010 = self.voxel_value(&mut f, x, y + 1, z);
        let c110 = self.voxel_value(&mut f, x + 1, y + 1, z);
        let c001 = self.voxel_value(&mut f, x, y, z + 1);
        let c101 = self.voxel_value(&mut f, x + 1, y, z + 1);
        let c011 = self.voxel_value(&mut f, x, y + 1, z + 1);
        let c111 = self.voxel_value(&mut f, x + 1, y + 1, z + 1);
        drop(f);
        let x00 = c000 + (c100 - c000) * u;
        let x10 = c010 + (c110 - c010) * u;
        let x01 = c001 + (c101 - c001) * u;
        let x11 = c011 + (c111 - c011) * u;
        let y0 = x00 + (x10 - x00) * v;
        let y1 = x01 + (x11 - x01) * v;
        let d = y0 + (y1 - y0) * w;
        let gx = ((c100 - c000) * (1.0 - v) * (1.0 - w) + (c110 - c010) * v * (1.0 - w) + (c101 - c001) * (1.0 - v) * w + (c111 - c011) * v * w) / self.voxel;
        let gy = ((x10 - x00) * (1.0 - w) + (x11 - x01) * w) / self.voxel;
        let gz = (y1 - y0) / self.voxel;
        Some((d, DVec3::new(gx, gy, gz)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn cube(h: f64) -> (Vec<DVec3>, Vec<[u32; 3]>) {
        let mut p = vec![];
        for i in 0..8 {
            p.push(DVec3::new(if i & 1 != 0 { h } else { -h }, if i & 2 != 0 { h } else { -h }, if i & 4 != 0 { h } else { -h }));
        }
        let q = [[0, 2, 3, 1], [4, 5, 7, 6], [0, 1, 5, 4], [2, 6, 7, 3], [0, 4, 6, 2], [1, 3, 7, 5]];
        let mut t = vec![];
        for f in q {
            t.push([f[0], f[1], f[2]]);
            t.push([f[0], f[2], f[3]]);
        }
        (p, t)
    }
    #[test]
    fn cube_sign_and_distance() {
        let (p, t) = cube(0.2);
        let s = Sdf::new(p, t, 0.01);
        assert!((s.winding(DVec3::ZERO).abs() - 1.0).abs() < 1e-6);
        assert!(s.winding(DVec3::new(1.0, 0.0, 0.0)).abs() < 0.05);
        let d = s.distance(DVec3::new(0.0, 0.0, 0.19));
        assert!((d + 0.01).abs() < 1e-9, "{d}");
        let (d, g) = s.sample(DVec3::new(0.0, 0.0, 0.23)).unwrap();
        assert!((d - 0.03).abs() < 2e-3, "{d}");
        assert!(g.z > 0.5, "{g}");
    }
}
