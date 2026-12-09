//! `texture_layers` op: Ucupaint port (layer stack, masks, blend modes, bake to base colour / ORM /
//! normal). Lane M4b-C owns this module.
//!
//! Ucupaint 3.0.2 (`~/.config/blender/5.2/extensions/user_default/ucupaint`) builds a Blender node tree
//! from a layer stack and bakes it with Cycles. This port compiles the same stack into a node graph
//! (`graph.rs`) and evaluates the nodes with the Cycles SVM formulas on the bake texels of the object:
//!
//! - Texels: the Blender bake raster (`raster::populate`) and the Cycles bake sub-pixel jitter
//!   (`integrator/init_from_bake.h`, `bake_jitter_barycentric`): sample 0 at the texel centre, the
//!   other samples spread over the texel footprint (`du_dx`, `dv_dy`, ...). The pixel value is the mean.
//! - Shading point: Cycles self bake (ray along the normal onto the triangle): `sd->P`, smooth `sd->N`,
//!   geometric `sd->Ng`, compact ray differential `dP = 0.5 (|dPdx| + |dPdy|)`.
//! - Bump: the height input is evaluated again at `P + filter_width * dP.dx` and `.dy`, with
//!   `dP = differential_from_compact(Ng, dP)` (`svm_node_set_bump`). UV, attributes and positions move
//!   with the offset point; the normals stay (as in Cycles).
//! - AO node: `svm_ao` (cosine rays from `sd->P`, the shaded triangle is skipped, only this object).
//! - Output: the EMIT bake of a channel (scene linear) to an 8-bit image: sRGB for base colour and
//!   emission, Non-Color for the data channels; the normal pass in tangent space (`world_to_tangent`,
//!   8-bit bias), margin "extend".

pub mod graph;
pub mod image;
pub mod noise;

use crate::raster::{self, BakePixel};
use crate::tess::BakeMesh;
use crate::{margin, material, passes, tangent};
use glam::{DMat3, DVec3, Vec3, Vec4};
use graph::{Graph, Input, Kind, Node, Ref, V4};
use hcsmith_core::bvh::Bvh;
use hcsmith_core::ops::{OpSpec, PType, Registry, opt, req};
use hcsmith_core::{Error, Result, Scene};
use rayon::prelude::*;
use serde_json::{Value, json};
use std::collections::HashMap;
use std::sync::Arc;

pub const PASSES: &[&str] = &[
    "base_color",
    "orm",
    "normal",
    "roughness",
    "metallic",
    "ao",
    "height",
    "emission",
    "alpha",
];

/// Mesh data for the evaluation.
pub struct MeshCtx<'a> {
    pub bm: &'a BakeMesh,
    /// Custom attributes per BakeMesh vertex: name -> (comps, values).
    pub attrs: HashMap<String, (usize, Vec<[f32; 4]>)>,
    pub curv: Vec<f32>,
    pub bvh: Option<Bvh>,
    pub tangents: HashMap<usize, Vec<Vec4>>,
    pub tex_min: [f32; 3],
    pub tex_size: [f32; 3],
    pub nm: DMat3,
    pub inv3: DMat3,
}

/// One shading point.
#[derive(Clone, Debug)]
pub struct Shade {
    pub tri: usize,
    /// Weights of the corners 0, 1, 2 (Blender barycentric u, v, 1 - u - v).
    pub w: [f32; 3],
    pub p_obj: [f32; 3],
    pub p_world: DVec3,
    pub n_world: Vec3,
    pub n_obj: Vec3,
    pub ng_world: Vec3,
    pub dpdx: Vec3,
    pub dpdy: Vec3,
    pub seed: u32,
    pub backfacing: bool,
}

type Cache = Vec<[Option<V4>; 4]>;

fn hash(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^= x >> 16;
    x
}

fn rand2(seed: u32, i: u32, n: u32) -> (f32, f32) {
    let h = hash(seed ^ 0x9e37_79b9);
    let r1 = (h & 0xffff) as f32 / 65536.0;
    let r2 = (h >> 16) as f32 / 65536.0;
    let a = (i as f32 + 0.5) / n.max(1) as f32 + r1;
    let b = (i.reverse_bits() as f64 / 4_294_967_296.0) as f32 + r2;
    (a.fract(), b.fract())
}

/// Cycles `make_orthonormals`.
pub fn make_orthonormals(n: Vec3) -> (Vec3, Vec3) {
    let a = if n.x != n.y || n.x != n.z {
        Vec3::new(n.z - n.y, n.x - n.z, n.y - n.x)
    } else {
        Vec3::new(n.z - n.y, n.x + n.z, -n.y - n.x)
    };
    let a = a.normalize();
    let b = n.cross(a);
    (a, b)
}

/// Concentric disk mapping (`sample_uniform_disk`).
fn sample_uniform_disk(u: f32, v: f32) -> (f32, f32) {
    let a = 2.0 * u - 1.0;
    let b = 2.0 * v - 1.0;
    if a == 0.0 && b == 0.0 {
        return (0.0, 0.0);
    }
    let (r, phi) = if a * a > b * b {
        (a, std::f32::consts::FRAC_PI_4 * (b / a))
    } else {
        (
            b,
            std::f32::consts::FRAC_PI_2 - std::f32::consts::FRAC_PI_4 * (a / b),
        )
    };
    (r * phi.cos(), r * phi.sin())
}

impl<'a> MeshCtx<'a> {
    pub fn new(scene: &Scene, bm: &'a BakeMesh, g: &Graph) -> Result<MeshCtx<'a>> {
        let mesh = scene
            .node_mesh(bm.node)
            .ok_or_else(|| Error::msg("texture_layers: object has no mesh"))?;
        let prims = scene.read_mesh(mesh)?;
        let nv = bm.pos.len();
        let mut attrs: HashMap<String, (usize, Vec<[f32; 4]>)> = HashMap::new();
        let mut base = 0usize;
        for p in &prims {
            if p.mode != 4 {
                continue;
            }
            let n = p.vertex_count();
            for a in &p.attrs {
                let custom = a.semantic.starts_with('_') || a.semantic.starts_with("COLOR_");
                if !custom {
                    continue;
                }
                let e = attrs
                    .entry(a.semantic.clone())
                    .or_insert_with(|| (a.comps, vec![[0.0, 0.0, 0.0, 1.0]; nv]));
                for i in 0..n {
                    let r = a.row(i);
                    let mut v = [0.0, 0.0, 0.0, 1.0];
                    for k in 0..r.len().min(4) {
                        v[k] = r[k];
                    }
                    if r.len() == 1 {
                        v = [r[0], r[0], r[0], 1.0];
                    }
                    e.1[base + i] = v;
                }
            }
            base += n;
        }
        let mut curv = vec![];
        if g.uses_curvature {
            let (tm, _) = hcsmith_core::topomesh::from_gltf(scene, mesh)?;
            let w = hcsmith_core::addons::curvature::curvature_weights(&tm, &Default::default());
            let maps = hcsmith_core::addons::curvature::gltf_to_blender_verts(&prims);
            for (p, map) in prims.iter().zip(&maps) {
                if p.mode != 4 {
                    continue;
                }
                for b in map {
                    curv.push(b.map(|b| w[b as usize]).unwrap_or(1.0));
                }
            }
        }
        let uses_ao = g.nodes.iter().any(|n| {
            matches!(
                n,
                Node::Ao { .. } | Node::Bevel { .. } | Node::EdgeDetect { .. }
            )
        });
        let bvh = if uses_ao {
            Some(Bvh::new(bm.world_tris()))
        } else {
            None
        };
        let mut tangents = HashMap::new();
        for &s in &g.tangent_sets {
            if !bm.has_uv(s) {
                return Err(Error::msg(format!(
                    "texture_layers: normal_map uses UV set {s}, but object '{}' has no TEXCOORD_{s}",
                    bm.name
                )));
            }
            tangents.insert(s, tangent::mikk_tangents(bm, s));
        }
        let mut lo = [f32::MAX; 3];
        let mut hi = [f32::MIN; 3];
        for p in &bm.pos {
            for k in 0..3 {
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
            }
        }
        // Blender texture space: a zero size axis gets size 1 (`BKE_mesh_texspace_calc`: size 0 -> 1).
        let size = [0, 1, 2].map(|k| {
            let s = hi[k] - lo[k];
            if s == 0.0 { 1.0 } else { s }
        });
        Ok(MeshCtx {
            bm,
            attrs,
            curv,
            bvh,
            tangents,
            tex_min: lo,
            tex_size: size,
            nm: bm.normal_matrix(),
            inv3: DMat3::from_mat4(bm.obmat).inverse(),
        })
    }

    /// Shading point at Blender barycentric (u, v) of triangle `tri`, with the texel differentials.
    pub fn shade(&self, tri: usize, u: f32, v: f32, px: &BakePixel, seed: u32) -> Shade {
        let bm = self.bm;
        let t = bm.tris[tri];
        let w = [u, v, 1.0 - u - v];
        let mut q = DVec3::ZERO;
        for k in 0..3 {
            q += bm.pos[t[k] as usize].as_dvec3() * w[k] as f64;
        }
        let p_obj = q.as_vec3().to_array();
        let p_world = bm.obmat.transform_point3(q);
        // The bake ray comes along the smooth normal: where Ng and N point to opposite sides, the hit is
        // backfacing and Cycles flips N and Ng (`shader_setup_from_ray`), as `passes::shade_normals`.
        let n_smooth = bm.shading_normal(tri, w);
        let backfacing = bm.face_n[tri].dot(n_smooth) < 0.0;
        let flip = if backfacing { -1.0 } else { 1.0 };
        let n_obj = n_smooth * flip;
        let n_world = (self.nm * n_obj.as_dvec3()).normalize_or_zero().as_vec3();
        let ng_world = (self.nm * (bm.face_n[tri] * flip).as_dvec3())
            .normalize_or_zero()
            .as_vec3();
        // Compact ray differential of the bake ray (`init_from_bake.h`).
        let p = [
            bm.pos[t[0] as usize],
            bm.pos[t[1] as usize],
            bm.pos[t[2] as usize],
        ];
        let m3 = DMat3::from_mat4(bm.obmat).as_mat3();
        let dpdu = m3 * (p[0] - p[2]);
        let dpdv = m3 * (p[1] - p[2]);
        let dx = dpdu * px.du_dx + dpdv * px.dv_dx;
        let dy = dpdu * px.du_dy + dpdv * px.dv_dy;
        let dd = 0.5 * (dx.length() + dy.length());
        let (a, b) = make_orthonormals(ng_world);
        Shade {
            tri,
            w,
            p_obj,
            p_world,
            n_world,
            n_obj,
            ng_world,
            dpdx: a * dd,
            dpdy: b * dd,
            seed,
            backfacing,
        }
    }

    /// The same shading point moved by `d` (world) in the triangle plane: positions, UV and attributes
    /// move, the normals stay.
    pub fn offset(&self, s: &Shade, d: Vec3) -> Shade {
        let bm = self.bm;
        let t = bm.tris[s.tri];
        let d_obj = (self.inv3 * d.as_dvec3()).as_vec3();
        let p = [
            bm.pos[t[0] as usize],
            bm.pos[t[1] as usize],
            bm.pos[t[2] as usize],
        ];
        let e1 = (p[1] - p[0]).as_dvec3();
        let e2 = (p[2] - p[0]).as_dvec3();
        let dd = d_obj.as_dvec3();
        let (a11, a12, a22) = (e1.dot(e1), e1.dot(e2), e2.dot(e2));
        let (r1, r2) = (dd.dot(e1), dd.dot(e2));
        let det = a11 * a22 - a12 * a12;
        let (x, y) = if det.abs() > 0.0 {
            ((r1 * a22 - r2 * a12) / det, (a11 * r2 - a12 * r1) / det)
        } else {
            (0.0, 0.0)
        };
        // Backfacing: Cycles negates dPdu and dPdv before `differential_dudv_compact`, so the attribute
        // (barycentric) offset goes the other way; the position offset does not change.
        let (x, y) = if s.backfacing { (-x, -y) } else { (x, y) };
        let mut o = s.clone();
        o.w = [
            s.w[0] - (x + y) as f32,
            s.w[1] + x as f32,
            s.w[2] + y as f32,
        ];
        o.p_obj = [
            s.p_obj[0] + d_obj.x,
            s.p_obj[1] + d_obj.y,
            s.p_obj[2] + d_obj.z,
        ];
        o.p_world = s.p_world + d.as_dvec3();
        o
    }

    fn interp_vert(&self, s: &Shade, vals: &[[f32; 4]]) -> V4 {
        let t = self.bm.tris[s.tri];
        let mut o = [0f32; 4];
        for k in 0..3 {
            let v = vals[t[k] as usize];
            for j in 0..4 {
                o[j] += v[j] * s.w[k];
            }
        }
        o
    }
}

pub struct Ev<'a> {
    pub g: &'a Graph,
    pub m: &'a MeshCtx<'a>,
}

fn convert(v: V4, from: Kind, to: Kind) -> V4 {
    match to {
        Kind::Float => {
            let x = graph::to_float(v, from);
            [x, x, x, 1.0]
        }
        _ => match from {
            Kind::Float => [v[0], v[0], v[0], 1.0],
            _ => v,
        },
    }
}

fn sat(x: f32) -> f32 {
    x.clamp(0.0, 1.0)
}

impl<'a> Ev<'a> {
    pub fn new_cache(&self) -> Cache {
        vec![[None; 4]; self.g.nodes.len()]
    }

    pub fn input(&self, i: &Input, want: Kind, s: &Shade, c: &mut Cache) -> V4 {
        match i {
            Input::Const(v, k) => convert(*v, *k, want),
            Input::Link(r) => {
                let v = self.eval(*r, s, c);
                convert(v, graph::node_kind(&self.g.nodes[r.node], r.socket), want)
            }
        }
    }

    fn fl(&self, i: &Input, s: &Shade, c: &mut Cache) -> f32 {
        self.input(i, Kind::Float, s, c)[0]
    }

    fn v3(&self, i: &Input, s: &Shade, c: &mut Cache) -> [f32; 3] {
        let v = self.input(i, Kind::Vector, s, c);
        [v[0], v[1], v[2]]
    }

    fn col(&self, i: &Input, s: &Shade, c: &mut Cache) -> [f32; 3] {
        let v = self.input(i, Kind::Color, s, c);
        [v[0], v[1], v[2]]
    }

    pub fn eval(&self, r: Ref, s: &Shade, c: &mut Cache) -> V4 {
        if let Some(v) = c[r.node][r.socket as usize] {
            return v;
        }
        let v = self.eval_node(r, s, c);
        c[r.node][r.socket as usize] = Some(v);
        v
    }

    fn uv(&self, set: usize, s: &Shade) -> [f32; 3] {
        let bm = self.m.bm;
        if !bm.has_uv(set) {
            return [0.0; 3];
        }
        let c = s.tri * 3;
        let mut u = 0f32;
        let mut v = 0f32;
        for k in 0..3 {
            let q = bm.uv_blender(set, c + k);
            u += q.x * s.w[k];
            v += q.y * s.w[k];
        }
        [u, v, 0.0]
    }

    fn eval_node(&self, r: Ref, s: &Shade, c: &mut Cache) -> V4 {
        let n = &self.g.nodes[r.node];
        let v3 = |x: [f32; 3]| [x[0], x[1], x[2], 1.0];
        let f1 = |x: f32| [x, x, x, 1.0];
        match n {
            Node::Const(v, _) => *v,
            Node::TexCoord(t) => v3(match t {
                graph::TexCo::Uv(set) => self.uv(*set, s),
                graph::TexCo::Object => s.p_obj,
                graph::TexCo::Generated => {
                    [0, 1, 2].map(|k| (s.p_obj[k] - self.m.tex_min[k]) / self.m.tex_size[k])
                }
                graph::TexCo::Normal => s.n_obj.to_array(),
            }),
            Node::Geometry(o) => v3(match o {
                graph::GeoOut::Position => s.p_world.as_vec3().to_array(),
                graph::GeoOut::Normal => s.n_world.to_array(),
                graph::GeoOut::TrueNormal => s.ng_world.to_array(),
            }),
            Node::Attribute(name) => {
                let found = self
                    .m
                    .attrs
                    .get(name)
                    .or_else(|| self.m.attrs.get(&format!("_{name}")));
                let (comps, val) = match found {
                    Some((comps, vals)) => (*comps, self.m.interp_vert(s, vals)),
                    None => {
                        // A colour attribute name (Blender "Color"/"Col") maps to COLOR_0.
                        match (&self.m.bm.color0, name.as_str()) {
                            (Some(cols), "Color" | "Col" | "COLOR_0") => {
                                let cc = s.tri * 3;
                                let mut o = [0f32; 4];
                                for k in 0..3 {
                                    let q = cols[cc + k];
                                    for j in 0..4 {
                                        o[j] += q[j] * s.w[k];
                                    }
                                }
                                (4, o)
                            }
                            _ => (1, [0.0, 0.0, 0.0, 1.0]),
                        }
                    }
                };
                match r.socket {
                    0 | 1 => [val[0], val[1], val[2], 1.0],
                    2 => {
                        let x = if comps == 1 {
                            val[0]
                        } else {
                            (val[0] + val[1] + val[2]) * (1.0 / 3.0)
                        };
                        f1(x)
                    }
                    _ => f1(if comps == 4 { val[3] } else { 1.0 }),
                }
            }
            Node::VertexColor => {
                let Some(cols) = &self.m.bm.color0 else {
                    return [0.0, 0.0, 0.0, 1.0];
                };
                let cc = s.tri * 3;
                let mut o = [0f32; 4];
                for k in 0..3 {
                    let q = cols[cc + k];
                    for j in 0..4 {
                        o[j] += q[j] * s.w[k];
                    }
                }
                if r.socket == 0 {
                    [o[0], o[1], o[2], 1.0]
                } else {
                    f1(o[3])
                }
            }
            Node::Mapping {
                vector,
                kind,
                location,
                rotation,
                scale,
            } => {
                let v = self.v3(vector, s, c);
                let l = self.v3(location, s, c);
                let ro = self.v3(rotation, s, c);
                let sc = self.v3(scale, s, c);
                v3(graph::svm_mapping(*kind, v, l, ro, sc))
            }
            Node::Image {
                image,
                vector,
                box_blend,
                interp,
                ext,
            } => {
                let img = &self.g.images[*image];
                let co = match vector {
                    Some(v) => self.v3(v, s, c),
                    None => self.uv(0, s),
                };
                let out = match box_blend {
                    None => img.sample(co[0], co[1], *interp, *ext),
                    Some(b) => img.sample_box(co, s.n_obj.to_array(), *b, *interp, *ext),
                };
                if r.socket == 0 {
                    [out[0], out[1], out[2], 1.0]
                } else {
                    f1(out[3])
                }
            }
            Node::Noise {
                vector,
                scale,
                detail,
                roughness,
                lacunarity,
                distortion,
                normalize,
            } => {
                let co = match vector {
                    Some(v) => self.v3(v, s, c),
                    None => {
                        [0, 1, 2].map(|k| (s.p_obj[k] - self.m.tex_min[k]) / self.m.tex_size[k])
                    }
                };
                let np = graph::noise_params(
                    self.fl(scale, s, c),
                    self.fl(detail, s, c),
                    self.fl(roughness, s, c),
                    self.fl(lacunarity, s, c),
                    self.fl(distortion, s, c),
                    *normalize,
                );
                let (fac, col) = graph::noise_eval(co, &np, r.socket == 1);
                if r.socket == 0 { f1(fac) } else { v3(col) }
            }
            Node::Math {
                op,
                a,
                b,
                c: cc,
                clamp,
            } => {
                let x = self.fl(a, s, c);
                let y = self.fl(b, s, c);
                let z = self.fl(cc, s, c);
                let mut o = graph::svm_math(*op, x, y, z);
                if *clamp {
                    o = sat(o);
                }
                f1(o)
            }
            Node::Mix {
                blend,
                fac,
                a,
                b,
                clamp_factor,
                clamp_result,
                float,
            } => {
                let mut t = self.fl(fac, s, c);
                if *clamp_factor {
                    t = sat(t);
                }
                if *float {
                    let x = self.fl(a, s, c);
                    let y = self.fl(b, s, c);
                    return f1(x * (1.0 - t) + y * t);
                }
                let c1 = self.col(a, s, c);
                let c2 = self.col(b, s, c);
                let mut o = graph::svm_mix(*blend, t, c1, c2);
                if *clamp_result {
                    o = o.map(sat);
                }
                v3(o)
            }
            Node::Ramp {
                fac,
                table,
                interpolate,
            } => {
                let f = self.fl(fac, s, c);
                let o = graph::ramp_lookup(table, f, *interpolate);
                if r.socket == 0 {
                    [o[0], o[1], o[2], 1.0]
                } else {
                    f1(o[3])
                }
            }
            Node::RgbToBw(i) => {
                let v = self.col(i, s, c);
                f1(graph::RGB_TO_Y[0] * v[0]
                    + graph::RGB_TO_Y[1] * v[1]
                    + graph::RGB_TO_Y[2] * v[2])
            }
            Node::Invert { fac, color } => {
                let t = self.fl(fac, s, c);
                let v = self.col(color, s, c);
                v3(v.map(|x| t * (1.0 - x) + (1.0 - t) * x))
            }
            Node::SeparateXyz(i) => {
                let v = self.v3(i, s, c);
                f1(v[r.socket.min(2) as usize])
            }
            Node::CombineXyz(x, y, z) => v3([self.fl(x, s, c), self.fl(y, s, c), self.fl(z, s, c)]),
            Node::MapRange {
                value,
                from_min,
                from_max,
                to_min,
                to_max,
                clamp,
            } => {
                let v = self.fl(value, s, c);
                let (fm, fx, tm, tx) = (
                    self.fl(from_min, s, c),
                    self.fl(from_max, s, c),
                    self.fl(to_min, s, c),
                    self.fl(to_max, s, c),
                );
                let factor = if fx != fm { (v - fm) / (fx - fm) } else { 0.0 };
                let mut o = tm + factor * (tx - tm);
                if *clamp {
                    o = if tx > tm {
                        o.clamp(tm, tx)
                    } else {
                        o.clamp(tx, tm)
                    };
                }
                f1(o)
            }
            Node::Clamp { value, min, max } => {
                let v = self.fl(value, s, c);
                let (lo, hi) = (self.fl(min, s, c), self.fl(max, s, c));
                f1(v.max(lo).min(hi))
            }
            Node::Ao {
                color,
                distance,
                normal,
                samples,
                only_local: _,
                inside,
            } => {
                let ao = self.ao(s, c, distance, normal.as_ref(), *samples, *inside);
                if r.socket == 1 {
                    f1(ao)
                } else {
                    let col = self.col(color, s, c);
                    v3(col.map(|x| x * ao))
                }
            }
            Node::Curvature => {
                if self.m.curv.is_empty() {
                    return f1(0.5);
                }
                let t = self.m.bm.tris[s.tri];
                let mut o = 0f32;
                for k in 0..3 {
                    o += self.m.curv[t[k] as usize] * s.w[k];
                }
                f1(o)
            }
            Node::Bump {
                strength,
                distance,
                height,
                normal,
                invert,
                filter_width,
            } => v3(self
                .bump(
                    s,
                    c,
                    strength,
                    distance,
                    height,
                    normal.as_ref(),
                    *invert,
                    *filter_width,
                )
                .to_array()),
            Node::NormalMap {
                color,
                strength,
                uv_set,
            } => v3(self.normal_map(s, c, color, strength, *uv_set).to_array()),
            Node::Bevel {
                radius,
                samples,
                normal: _,
            } => {
                let rad = self.fl(radius, s, c);
                v3(self.bevel(s, rad, *samples).to_array())
            }
            Node::EdgeDetect {
                radius,
                samples,
                dot,
            } => {
                let rad = self.fl(radius, s, c);
                let b = self.bevel(s, rad, *samples);
                let n = s.n_world;
                f1(if *dot {
                    1.0 - n.dot(b).clamp(-1.0, 1.0)
                } else {
                    n.cross(b).length()
                })
            }
        }
    }

    fn ao(
        &self,
        s: &Shade,
        c: &mut Cache,
        distance: &Input,
        normal: Option<&Input>,
        samples: u32,
        inside: bool,
    ) -> f32 {
        let dist = self.fl(distance, s, c);
        let Some(bvh) = &self.m.bvh else { return 1.0 };
        if dist <= 0.0 || samples < 1 {
            return 1.0;
        }
        let mut n = match normal {
            Some(i) => Vec3::from(self.v3(i, s, c)).normalize_or_zero(),
            None => s.n_world,
        };
        if inside {
            n = -n;
        }
        if n == Vec3::ZERO {
            return 1.0;
        }
        let (t, b) = make_orthonormals(n);
        let mut open = 0u32;
        for i in 0..samples {
            let (u, v) = rand2(s.seed.wrapping_mul(31).wrapping_add(0x51ed), i, samples);
            let (x, y) = sample_uniform_disk(u, v);
            let z = (1.0 - x * x - y * y).max(0.0).sqrt();
            let d = (t * x + b * y + n * z).as_dvec3();
            if !bvh.occluded(s.p_world, d, -f64::MIN_POSITIVE, dist as f64, Some(s.tri)) {
                open += 1;
            }
        }
        open as f32 / samples as f32
    }

    /// `svm_bevel`: normals of the surface hit by `samples` probe rays around P, weighted by the cubic
    /// falloff and the multiple importance weights of the 3 axes (Cycles `bevel.h`).
    fn bevel(&self, s: &Shade, radius: f32, samples: u32) -> Vec3 {
        let Some(bvh) = &self.m.bvh else {
            return s.n_world;
        };
        if radius <= 0.0 || samples < 1 {
            return s.n_world;
        }
        const LOCAL_MAX_HITS: usize = 4;
        let cubic = |r: f32| -> f32 {
            if r >= radius {
                return 0.0;
            }
            let rm5 = (radius * radius) * (radius * radius) * radius;
            let f = radius - r;
            (10.0 * f * f * f) / (rm5 * std::f32::consts::PI)
        };
        let root = |xi: f32| -> f32 {
            let mut x = 0.25f32;
            for _ in 0..10 {
                let x2 = x * x;
                let x3 = x2 * x;
                let nx = 1.0 - x;
                let f = 10.0 * x2 - 20.0 * x3 + 15.0 * x2 * x2 - 4.0 * x2 * x3 - xi;
                let fd = 20.0 * (x * nx) * (nx * nx);
                if f.abs() < 1e-6 || fd == 0.0 {
                    break;
                }
                x = (x - f / fd).clamp(0.0, 1.0);
            }
            x
        };
        let (t0, b0) = make_orthonormals(s.ng_world);
        let mut sum = Vec3::ZERO;
        for i in 0..samples {
            let (mut rx, ry) = rand2(s.seed.wrapping_mul(17).wrapping_add(0x0be7), i, samples);
            let (mut dn, mut dt, mut db) = (s.ng_world, t0, b0);
            let (pn, pt, pb);
            if rx < 0.5 {
                (pn, pt, pb) = (0.5, 0.25, 0.25);
                rx *= 2.0;
            } else if rx < 0.75 {
                std::mem::swap(&mut dn, &mut dt);
                (pn, pt, pb) = (0.25, 0.5, 0.25);
                rx = (rx - 0.5) * 4.0;
            } else {
                std::mem::swap(&mut dn, &mut db);
                (pn, pt, pb) = (0.25, 0.25, 0.5);
                rx = (rx - 0.75) * 4.0;
            }
            let phi = std::f32::consts::TAU * rx;
            let disk_r = root(ry) * radius;
            let disk_h = (radius * radius - disk_r * disk_r).max(0.0).sqrt();
            let disk_p = dt * (disk_r * phi.cos()) + db * (disk_r * phi.sin());
            let o = s.p_world + (dn * disk_h + disk_p).as_dvec3();
            let d = (-dn).as_dvec3();
            let tmax = 2.0 * disk_h as f64;
            // All hits on [0, tmax] (Cycles keeps at most LOCAL_MAX_HITS of them).
            let mut hits = Vec::new();
            let mut tmin = 0.0f64;
            while hits.len() < 16 {
                match bvh.raycast(o, d, tmin, tmax) {
                    Some(h) => {
                        tmin = h.t + 1e-9;
                        hits.push(h);
                    }
                    None => break,
                }
            }
            let n_hits = hits.len();
            for h in hits.iter().take(LOCAL_MAX_HITS) {
                let tri = h.tri;
                let ngo = self.m.bm.face_n[tri];
                let hit_ng = (self.m.nm * ngo.as_dvec3()).normalize_or_zero().as_vec3();
                let wts = [h.bary[0] as f32, h.bary[1] as f32, h.bary[2] as f32];
                let n = (self.m.nm * self.m.bm.shading_normal(tri, wts).as_dvec3())
                    .normalize_or_zero()
                    .as_vec3();
                let qn = pn * dn.dot(hit_ng).abs();
                let qt = pt * dt.dot(hit_ng).abs();
                let qb = pb * db.dot(hit_ng).abs();
                let mut w = qn / (qn * qn + qt * qt + qb * qb);
                if n_hits > LOCAL_MAX_HITS {
                    w *= n_hits as f32 / LOCAL_MAX_HITS as f32;
                }
                let r = (h.point - s.p_world).length() as f32;
                let dpdf = cubic(disk_r);
                if dpdf > 0.0 && w.is_finite() {
                    w *= cubic(r) / dpdf;
                    sum += n * w;
                }
            }
        }
        let n = sum.normalize_or_zero();
        if n == Vec3::ZERO { s.n_world } else { n }
    }

    #[allow(clippy::too_many_arguments)]
    fn bump(
        &self,
        s: &Shade,
        c: &mut Cache,
        strength: &Input,
        distance: &Input,
        height: &Input,
        normal: Option<&Input>,
        invert: bool,
        fw: f32,
    ) -> Vec3 {
        let normal_in = match normal {
            Some(i) => Vec3::from(self.v3(i, s, c)),
            None => s.n_world,
        };
        let h_c = self.fl(height, s, c);
        let sx = self.m.offset(s, s.dpdx * fw);
        let sy = self.m.offset(s, s.dpdy * fw);
        let mut cx = self.new_cache();
        let h_x = self.fl(height, &sx, &mut cx);
        let mut cy = self.new_cache();
        let h_y = self.fl(height, &sy, &mut cy);
        let rx = s.dpdy.cross(normal_in);
        let ry = normal_in.cross(s.dpdx);
        let det = s.dpdx.dot(rx);
        let surfgrad = rx * (h_x - h_c) + ry * (h_y - h_c);
        let absdet = det.abs();
        let strength = self.fl(strength, s, c).max(0.0);
        let mut scale = self.fl(distance, s, c);
        if invert {
            scale = -scale;
        }
        let sign = if det < 0.0 { -1.0 } else { 1.0 };
        let raw = normal_in * (fw * absdet) - surfgrad * (scale * sign);
        let out = raw.normalize_or_zero();
        if out == Vec3::ZERO {
            normal_in
        } else {
            (out * strength + normal_in * (1.0 - strength)).normalize()
        }
    }

    /// `svm_node_normal_map` (tangent space), the same math as `passes::shade_normals`.
    fn normal_map(
        &self,
        s: &Shade,
        c: &mut Cache,
        color: &Input,
        strength: &Input,
        set: usize,
    ) -> Vec3 {
        let col = self.col(color, s, c);
        let strength = self.fl(strength, s, c);
        let bm = self.m.bm;
        let t = s.tri;
        let Some(tans) = self.m.tangents.get(&set) else {
            return s.n_world;
        };
        let mut cv = Vec3::new(
            2.0 * (col[0] - 0.5),
            2.0 * (col[1] - 0.5),
            2.0 * (col[2] - 0.5),
        );
        let n_smooth = bm.shading_normal(t, s.w);
        let normal = if bm.smooth[t] { n_smooth } else { bm.face_n[t] };
        cv.x *= strength;
        cv.y *= strength;
        cv.z = 1.0 + (cv.z - 1.0) * strength.clamp(0.0, 1.0);
        let cc = t * 3;
        let ts = [tans[cc], tans[cc + 1], tans[cc + 2]];
        let tangent =
            ts[0].truncate() * s.w[0] + ts[1].truncate() * s.w[1] + ts[2].truncate() * s.w[2];
        let sign = ts[0].w * s.w[0] + ts[1].w * s.w[1] + ts[2].w * s.w[2];
        let b = normal.cross(tangent) * sign;
        let mut n = (tangent * cv.x + b * cv.y + normal * cv.z).normalize_or_zero();
        if n == Vec3::ZERO || !n.is_finite() {
            return s.n_world;
        }
        if s.backfacing {
            n = -n;
        }
        (self.m.nm * n.as_dvec3()).normalize_or_zero().as_vec3()
    }
}

/// Settings of one `texture_layers` bake.
#[derive(Clone, Debug)]
pub struct LayerBakeParams {
    pub width_px: usize,
    pub height_px: usize,
    pub uv_set: usize,
    pub samples: u32,
    pub margin_px: usize,
    pub passes: Vec<String>,
    pub seed: u32,
}

/// One baked pass: RGB bytes, row 0 = bottom (Blender order).
pub struct PassImage {
    pub pass: String,
    pub rgb: Vec<[u8; 3]>,
}

pub struct LayerBake {
    pub images: Vec<PassImage>,
    pub covered: usize,
    pub seconds: f64,
}

fn output<'g>(g: &'g Graph, ch: &str) -> Option<&'g Input> {
    g.outputs.iter().find(|o| o.0 == ch).map(|o| &o.1)
}

/// Bake the outputs of graph `g` on object `node` (its UV set `p.uv_set`).
pub fn bake_layers(
    scene: &Scene,
    node: usize,
    g: &Graph,
    p: &LayerBakeParams,
) -> Result<LayerBake> {
    let t0 = std::time::Instant::now();
    let (w, h) = (p.width_px, p.height_px);
    let mut bm = BakeMesh::from_scene(scene, node)?;
    if !bm.has_uv(p.uv_set) {
        return Err(Error::msg(format!(
            "texture_layers: object '{}' has no UV set {} (TEXCOORD_{}). Make UVs first (uv_unwrap)",
            bm.name, p.uv_set, p.uv_set
        )));
    }
    for ps in &p.passes {
        let need: &[&str] = match ps.as_str() {
            "orm" => &[],
            "normal" => &[],
            x => std::slice::from_ref(match PASSES.iter().find(|q| **q == x) {
                Some(q) => q,
                None => {
                    return Err(Error::msg(format!(
                        "texture_layers: unknown pass '{x}'. Valid: {}",
                        PASSES.join(", ")
                    )));
                }
            }),
        };
        for ch in need {
            if output(g, ch).is_none() {
                let have: Vec<&str> = g.outputs.iter().map(|o| o.0.as_str()).collect();
                return Err(Error::msg(format!(
                    "texture_layers: pass '{ps}' needs channel '{ch}'. The stack has: {}",
                    have.join(", ")
                )));
            }
        }
    }
    let want_normal = p.passes.iter().any(|x| x == "normal");
    if want_normal {
        bm.ensure_tangents(p.uv_set);
    }
    let mctx = MeshCtx::new(scene, &bm, g)?;
    let ev = Ev { g, m: &mctx };
    let px = raster::populate(&bm, p.uv_set, w, h);
    let covered = px.iter().filter(|q| q.prim >= 0).count();
    // Channels to evaluate: (name, kind).
    let mut chans: Vec<(&str, Kind)> = vec![];
    let mut add = |n: &'static str, k: Kind| {
        if !chans.iter().any(|c| c.0 == n) {
            chans.push((n, k));
        }
    };
    for ps in &p.passes {
        match ps.as_str() {
            "base_color" => add("base_color", Kind::Color),
            "emission" => add("emission", Kind::Color),
            "orm" => {
                add("ao", Kind::Float);
                add("roughness", Kind::Float);
                add("metallic", Kind::Float);
            }
            "normal" => add("normal", Kind::Vector),
            "roughness" => add("roughness", Kind::Float),
            "metallic" => add("metallic", Kind::Float),
            "ao" => add("ao", Kind::Float),
            "height" => add("height", Kind::Float),
            "alpha" => add("alpha", Kind::Float),
            _ => {}
        }
    }
    let outs: Vec<Option<Input>> = chans.iter().map(|(n, _)| output(g, n).cloned()).collect();
    let ns = p.samples.max(1);
    // Per texel: mean of each channel (xyz).
    let vals: Vec<Option<Vec<[f32; 3]>>> = px
        .par_iter()
        .enumerate()
        .map(|(i, q)| {
            if q.prim < 0 {
                return None;
            }
            let mut acc = vec![[0f32; 3]; chans.len()];
            for sidx in 0..ns {
                let seed = hash(p.seed ^ hash(i as u32 ^ hash(sidx.wrapping_add(0x1234))));
                let (mut u, mut v) = (q.u, q.v);
                if sidx > 0 {
                    // `bake_jitter_barycentric`.
                    let (mut rx, mut ry) = rand2(hash(p.seed ^ i as u32), sidx, ns);
                    for k in 0..10 {
                        let ju = q.u + (rx - 0.5) * q.du_dx + (ry - 0.5) * q.du_dy;
                        let jv = q.v + (rx - 0.5) * q.dv_dx + (ry - 0.5) * q.dv_dy;
                        if ju > 0.0 && jv > 0.0 && ju + jv < 1.0 {
                            u = ju;
                            v = jv;
                            break;
                        }
                        let h = hash(seed.wrapping_add(k));
                        rx = (h & 0xffff) as f32 / 65536.0;
                        ry = (h >> 16) as f32 / 65536.0;
                    }
                } else if (u == 0.0 || u == 1.0) && (v == 0.0 || v == 1.0) {
                    // Exactly at a vertex: nudge inwards (`bake_offset_towards_center`, simplified).
                    u = u * 0.999 + 0.000_333;
                    v = v * 0.999 + 0.000_333;
                }
                let s = mctx.shade(q.prim as usize, u, v, q, seed);
                let mut cache = ev.new_cache();
                for (k, (_, kind)) in chans.iter().enumerate() {
                    let val = match &outs[k] {
                        Some(inp) => ev.input(inp, *kind, &s, &mut cache),
                        None => match chans[k].0 {
                            "ao" | "alpha" => [1.0; 4],
                            "roughness" => [0.5; 4],
                            "normal" => {
                                let n = s.n_world;
                                [n.x, n.y, n.z, 1.0]
                            }
                            _ => [0.0; 4],
                        },
                    };
                    for j in 0..3 {
                        acc[k][j] += val[j];
                    }
                }
            }
            let inv = 1.0 / ns as f32;
            for a in acc.iter_mut() {
                for j in 0..3 {
                    a[j] *= inv;
                }
            }
            Some(acc)
        })
        .collect();
    let ch = |n: &str| chans.iter().position(|c| c.0 == n);
    let mut images = Vec::new();
    for ps in &p.passes {
        let tangent_normal = ps == "normal";
        let mut buf = vec![[0f32; 4]; w * h];
        let mut mask = vec![margin::MASK_NULL; w * h];
        for i in 0..w * h {
            let Some(v) = &vals[i] else {
                buf[i] = if tangent_normal {
                    [0.5, 0.5, 1.0, 1.0]
                } else {
                    [0.0, 0.0, 0.0, 1.0]
                };
                continue;
            };
            mask[i] = margin::MASK_USED;
            let srgb = |c: [f32; 3]| {
                [
                    material::linear_to_srgb(c[0]),
                    material::linear_to_srgb(c[1]),
                    material::linear_to_srgb(c[2]),
                    1.0,
                ]
            };
            buf[i] = match ps.as_str() {
                "base_color" | "emission" => srgb(v[ch(ps).unwrap()]),
                "orm" => [
                    v[ch("ao").unwrap()][0],
                    v[ch("roughness").unwrap()][0],
                    v[ch("metallic").unwrap()][0],
                    1.0,
                ],
                "normal" => {
                    let n = Vec3::from(v[ch("normal").unwrap()]);
                    let t = passes::world_to_tangent(&bm, &px[i], n);
                    let cpr = passes::compress(
                        t,
                        &[
                            passes::Axis {
                                index: 0,
                                sign: 1.0,
                            },
                            passes::Axis {
                                index: 1,
                                sign: 1.0,
                            },
                            passes::Axis {
                                index: 2,
                                sign: 1.0,
                            },
                        ],
                    );
                    [cpr[0], cpr[1], cpr[2], 1.0]
                }
                _ => {
                    let x = v[ch(ps).unwrap()][0];
                    [x, x, x, 1.0]
                }
            };
        }
        if tangent_normal {
            // bias_tangent_normal_pixels
            for b in buf.iter_mut() {
                for c in 0..2 {
                    if (b[c] - 0.5).abs() < 1.0 / 255.0 {
                        b[c] = 0.5 + 1e-5;
                    }
                }
            }
        }
        for b in buf.iter_mut() {
            for c in 0..4 {
                b[c] = crate::to_u8(b[c]) as f32;
            }
        }
        margin::extend(&mut buf, &mut mask, w, h, p.margin_px, true);
        images.push(PassImage {
            pass: ps.clone(),
            rgb: buf
                .iter()
                .map(|b| [b[0] as u8, b[1] as u8, b[2] as u8])
                .collect(),
        });
    }
    Ok(LayerBake {
        images,
        covered,
        seconds: t0.elapsed().as_secs_f64(),
    })
}

fn png_rgb(rgb_bottom_first: &[[u8; 3]], w: usize, h: usize) -> Result<Vec<u8>> {
    let top = crate::flip_rows(rgb_bottom_first, w, h);
    let raw: Vec<u8> = top.iter().flat_map(|p| p.iter().copied()).collect();
    let mut out = Vec::new();
    let enc = ::image::codecs::png::PngEncoder::new(&mut out);
    ::image::ImageEncoder::write_image(
        enc,
        &raw,
        w as u32,
        h as u32,
        ::image::ExtendedColorType::Rgb8,
    )
    .map_err(|e| Error::msg(format!("texture_layers: PNG encode: {e}")))?;
    Ok(out)
}

pub fn register(reg: &mut Registry) {
    reg.add(OpSpec {
        name: "texture_layers",
        group: "surface",
        doc: "Ucupaint layer stack (fill, image, noise, masks, blend modes) or a node graph, baked with the Cycles node formulas to PNG maps (base colour, ORM, normal, ...). See the surface guide for the stack JSON.",
        params: vec![
            req("object", PType::Str, "object with UVs"),
            req("stack", PType::Any, "stack JSON object or .json path"),
            req("out_dir", PType::Str, "folder for <name>_<pass>.png"),
            opt("name", PType::Str, json!(""), "file prefix (default: object)"),
            opt("passes", PType::StrList, json!(["base_color", "orm", "normal"]), "base_color, orm, normal, roughness, metallic, ao, height, emission, alpha"),
            opt("size_px", PType::NumOrVec2, json!(1024), "image size"),
            opt("uv_set", PType::Int, json!(0), "TEXCOORD_n"),
            opt("samples", PType::Int, json!(16), "sub-texel samples 1..1024"),
            opt("margin_px", PType::Int, json!(16), "extend margin"),
            opt("seed", PType::Int, json!(0), "random seed"),
        ],
        run: Arc::new(|ctx, a| {
            let obj = a.str("object");
            // A name or a glob; the pattern must select exactly one mesh object.
            let sel: Vec<usize> = ctx.scene.select_objects(&obj)?.into_iter().filter(|&n| ctx.scene.node_mesh(n).is_some()).collect();
            if sel.len() != 1 {
                let names: Vec<String> = sel.iter().map(|&n| ctx.scene.node_name(n)).collect();
                return Err(Error::msg(format!("texture_layers: 'object' must select one mesh object, '{obj}' selects {}: {names:?}. Join them first (join op) or give one name", sel.len())));
            }
            let node = sel[0];
            let obj = ctx.scene.node_name(node);
            let (stack, base) = match a.raw("stack") {
                Value::String(p) => {
                    let path = ctx.path(p);
                    let txt = std::fs::read_to_string(&path).map_err(|e| Error::msg(format!("texture_layers: cannot read stack '{}': {e}", path.display())))?;
                    let v: Value = serde_json::from_str(&txt).map_err(|e| Error::msg(format!("texture_layers: stack '{}' is not JSON: {e}", path.display())))?;
                    (v, path.parent().map(|d| d.to_path_buf()).unwrap_or_else(|| ctx.base.clone()))
                }
                v @ Value::Object(_) => (v.clone(), ctx.base.clone()),
                _ => return Err(Error::msg("texture_layers: 'stack' is a JSON object or a path to a .json file")),
            };
            let loader = |p: &str, srgb: bool| -> Result<image::Image> {
                let pb = std::path::PathBuf::from(p);
                let path = if pb.is_absolute() { pb } else { base.join(pb) };
                let bytes = std::fs::read(&path).map_err(|e| Error::msg(format!("texture_layers: cannot read image '{}': {e}", path.display())))?;
                image::Image::load(&bytes, srgb).map_err(|e| Error::msg(format!("{e} ({})", path.display())))
            };
            let g = graph::build(&stack, &loader)?;
            let sz = a.vec("size_px");
            let (w, h) = match sz.len() {
                1 => (sz[0] as usize, sz[0] as usize),
                2 => (sz[0] as usize, sz[1] as usize),
                _ => (1024, 1024),
            };
            if w == 0 || h == 0 || w > 16384 || h > 16384 {
                return Err(Error::msg(format!("texture_layers: size_px must be 1..16384, got {w} x {h}")));
            }
            let samples = a.int("samples");
            if !(1..=1024).contains(&samples) {
                return Err(Error::msg(format!("texture_layers: samples must be 1..1024, got {samples}")));
            }
            let p = LayerBakeParams {
                width_px: w,
                height_px: h,
                uv_set: a.int("uv_set").max(0) as usize,
                samples: samples as u32,
                margin_px: a.int("margin_px").max(0) as usize,
                passes: a.strs("passes"),
                seed: a.int("seed") as u32,
            };
            let r = bake_layers(&ctx.scene, node, &g, &p)?;
            let dir = ctx.path(&a.str("out_dir"));
            std::fs::create_dir_all(&dir)?;
            let prefix = match a.str("name") {
                n if n.is_empty() => obj.clone(),
                n => n,
            };
            let mut files = serde_json::Map::new();
            for im in &r.images {
                let path = dir.join(format!("{prefix}_{}.png", im.pass));
                std::fs::write(&path, png_rgb(&im.rgb, w, h)?)?;
                files.insert(im.pass.clone(), json!(path.display().to_string()));
            }
            Ok(json!({
                "object": obj,
                "size_px": [w, h],
                "files": files,
                "channels": g.outputs.iter().map(|o| o.0.clone()).collect::<Vec<_>>(),
                "nodes": g.nodes.len(),
                "texels": r.covered,
                "seconds": (r.seconds * 1000.0).round() / 1000.0,
            }))
        }),
    });
}
