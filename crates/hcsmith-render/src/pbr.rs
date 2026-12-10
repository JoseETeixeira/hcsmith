//! The PBR raster engine (`BLENDER_EEVEE`, `BLENDER_EEVEE_NEXT`): CPU triangle raster with a depth buffer,
//! the EEVEE film (TAA samples with the Halton (2, 3) pixel jitter and the Gaussian fit of the Blackman-Harris
//! filter, `eevee_film.cc`, `eevee_sampling.cc`, `film_filter_weight`), the scene lights (`lights.rs`) and the
//! world colour. The output is linear scene-referred RGBA (premultiplied), rows from the top.
//!
//! Shading (R3): the Principled subset of `bsdf.rs` (diffuse, dielectric specular, metallic; base colour x
//! COLOR_0, metallic-roughness texture, normal map, emission, alpha MASK and BLEND as EEVEE dithered
//! transparency). Lights: diffuse by the exact LTC form factor (`lights.rs`), specular by the GGX lobe
//! integrated over the light shape (one light sample and one BRDF sample with multiple importance sampling for
//! each TAA sample), shadows by BVH ray casts to a random light point (`shadow.rs`). World (`world.rs`): colour
//! or environment image. `hcsmith.bsdf = "diffuse"` gives the R2 model (Lambert of the base colour, as a
//! Diffuse BSDF).

use crate::bsdf;
use crate::geom::{self, Geometry, Material, Tri};
use crate::lights::{self, Light};
use crate::shadow::ShadowBvh;
use crate::world::World;
use glam::{DVec4, Vec2, Vec3, Vec4};
use hcsmith_core::render::camera::{Camera, CameraType};
use hcsmith_core::render::engines::{ImageF32, RenderSettings};
use hcsmith_core::render::raster_tri_rows;
use hcsmith_core::scene::Scene;
use hcsmith_core::{Error, Result};

/// Engine values (Blender names where they exist). From `RenderSettings.extra`:
/// `eevee.taa_render_samples`, `eevee.light_threshold`, `filter_size` (`scene.render.filter_size`),
/// `world.color`, `hcsmith.bsdf` ("principled" or "diffuse": every material as a Diffuse BSDF of its base
/// colour), `hcsmith.objects` (object name pattern), `hcsmith.anisotropic_filter` (texture taps, default 2),
/// `eevee.use_shadows` (default true; a light casts shadows when this and `light.use_shadow` are true),
/// `world.env` (see `World::from_json`).
pub struct EngineSettings {
    pub samples: u32,
    pub light_threshold: f32,
    pub filter_size: f32,
    /// No world: Blender renders black (scene.world None).
    pub world: World,
    pub diffuse_only: bool,
    pub objects: String,
    pub aniso: u32,
    pub use_shadows: bool,
}

impl EngineSettings {
    pub fn from_extra(extra: &serde_json::Value) -> Result<EngineSettings> {
        let g = |p: &str| extra.pointer(p);
        let f = |p: &str, d: f64| g(p).and_then(|x| x.as_f64()).unwrap_or(d);
        let bsdf = g("/hcsmith/bsdf").and_then(|x| x.as_str()).unwrap_or("principled");
        if bsdf != "principled" && bsdf != "diffuse" {
            return Err(Error::msg(format!("render: hcsmith.bsdf '{bsdf}' is not valid (principled, diffuse)")));
        }
        let world = World::from_json(g("/world"))?;
        Ok(EngineSettings {
            world,
            use_shadows: g("/eevee/use_shadows").and_then(|x| x.as_bool()).unwrap_or(true),
            samples: f("/eevee/taa_render_samples", 64.0).max(1.0) as u32,
            light_threshold: f("/eevee/light_threshold", 0.01) as f32,
            filter_size: f("/filter_size", 1.5) as f32,
            diffuse_only: bsdf == "diffuse",
            objects: g("/hcsmith/objects").and_then(|x| x.as_str()).unwrap_or("*").to_string(),
            aniso: f("/hcsmith/anisotropic_filter", 2.0).clamp(1.0, 16.0) as u32,
        })
    }
}

/// `BLI_halton_2d` value of index `n` for base `b` (radical inverse).
fn radical_inverse(mut n: u64, b: u64) -> f64 {
    let (mut inv, mut f) = (0.0, 1.0 / b as f64);
    while n > 0 {
        inv += (n % b) as f64 * f;
        n /= b;
        f /= b as f64;
    }
    inv
}

/// The pixel jitter of TAA sample `s` (`Sampling::step`, `Film::pixel_jitter_get`), in [-0.5, 0.5], y up.
pub fn pixel_jitter(s: u32, filter_radius: f32) -> Vec2 {
    let n = s as u64 + 1;
    let r = [radical_inverse(n, 2), radical_inverse(n, 3)];
    let u = ((r[0] + 0.5).fract()) as f32;
    let v = ((r[1] + 2.0 / 3.0).fract()) as f32;
    if filter_radius < std::f32::consts::FRAC_1_SQRT_2 {
        // Uniform disk (Sampling::sample_disk) x 0.5 x radius.
        let rr = u.sqrt();
        let th = v * std::f32::consts::TAU;
        Vec2::new(rr * th.cos(), rr * th.sin()) * 0.5 * filter_radius
    } else {
        Vec2::new(u - 0.5, v - 0.5)
    }
}

/// `film_filter_weight` (Gaussian fitted to Blackman-Harris).
pub fn film_filter_weight(radius: f32, dist_sqr: f32) -> f32 {
    let r = dist_sqr / (radius * radius);
    let sigma = 0.284f32;
    (-0.5 / (sigma * sigma) * r).exp()
}

/// A hash of the pixel and a stream id to [0, 1)^2 (the Cranley-Patterson rotation of the sample sequences).
fn hash2(x: u32, y: u32, k: u32) -> Vec2 {
    let mut h = x.wrapping_mul(0x8da6_b343) ^ y.wrapping_mul(0xd816_3841) ^ k.wrapping_mul(0xcb1a_b31f);
    let mut next = || {
        h ^= h >> 16;
        h = h.wrapping_mul(0x7feb_352d);
        h ^= h >> 15;
        h = h.wrapping_mul(0x846c_a68b);
        h ^= h >> 16;
        (h >> 8) as f32 / 16_777_216.0
    };
    Vec2::new(next(), next())
}

/// The 2D sample `s` of the stream `k` at a pixel: Halton points (bases from `PRIMES`) rotated by the pixel hash.
fn rand2(s: u32, k: u32, x: u32, y: u32) -> Vec2 {
    const PRIMES: [u64; 12] = [5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43];
    let i = (k as usize * 2) % PRIMES.len();
    let h = Vec2::new(radical_inverse(s as u64 + 1, PRIMES[i]) as f32, radical_inverse(s as u64 + 1, PRIMES[i + 1]) as f32);
    let r = h + hash2(x, y, k);
    Vec2::new(r.x.fract(), r.y.fract())
}

/// A triangle in screen space (after the near-plane clip): pixel position, NDC depth, 1/w, and the
/// barycentric coordinates of each vertex in the source triangle.
#[derive(Clone, Copy)]
struct SVert {
    xy: Vec2,
    z: f32,
    inv_w: f32,
    b: Vec3,
}

#[derive(Clone)]
struct STri {
    v: [SVert; 3],
    src: usize,
    front: bool,
    lo: Vec2,
    hi: Vec2,
}

impl STri {
    /// Affine screen barycentrics at `q` (valid outside the triangle too).
    fn lambda(&self, q: Vec2) -> Option<Vec3> {
        let p = self.v.map(|v| v.xy);
        let area = (p[1] - p[0]).perp_dot(p[2] - p[0]);
        if area.abs() < 1e-20 {
            return None;
        }
        let w0 = (p[2] - p[1]).perp_dot(q - p[1]) / area;
        let w1 = (p[0] - p[2]).perp_dot(q - p[2]) / area;
        Some(Vec3::new(w0, w1, 1.0 - w0 - w1))
    }
    /// Perspective-correct barycentrics of the source triangle at `q`.
    fn bary(&self, q: Vec2) -> Option<Vec3> {
        let l = self.lambda(q)?;
        let lw = Vec3::new(l.x * self.v[0].inv_w, l.y * self.v[1].inv_w, l.z * self.v[2].inv_w);
        let s = lw.x + lw.y + lw.z;
        if s.abs() < 1e-30 {
            return None;
        }
        Some((self.v[0].b * lw.x + self.v[1].b * lw.y + self.v[2].b * lw.z) / s)
    }
}

struct Prepared {
    geo: Geometry,
    lights: Vec<Light>,
    shadow: Option<ShadowBvh>,
    stris: Vec<STri>,
    cam_pos: Vec3,
    cam_dir: Vec3,
    ortho: bool,
    es: EngineSettings,
    w: usize,
}

/// Project and clip the triangles (near plane; the far plane by depth > 1 per sample).
fn project(geo: &Geometry, cam: &Camera, w: usize, h: usize, aspx: f64, aspy: f64) -> Vec<STri> {
    let view = cam.view_matrix();
    let winmat = cam.winmat(w, h, aspx, aspy);
    let pm = winmat * view;
    let mut out = Vec::with_capacity(geo.tris.len());
    for (ti, t) in geo.tris.iter().enumerate() {
        let clip: [DVec4; 3] = t.p.map(|p| pm * p.as_dvec3().extend(1.0));
        let bs = [Vec3::X, Vec3::Y, Vec3::Z];
        // Clip against the near plane: z > -w.
        let inside = |c: &DVec4| c.z + c.w >= 0.0;
        let mut poly: Vec<(DVec4, Vec3)> = Vec::with_capacity(4);
        for i in 0..3 {
            let (a, b) = ((clip[i], bs[i]), (clip[(i + 1) % 3], bs[(i + 1) % 3]));
            let (ia, ib) = (inside(&a.0), inside(&b.0));
            if ia {
                poly.push(a);
            }
            if ia != ib {
                let da = a.0.z + a.0.w;
                let db = b.0.z + b.0.w;
                let s = da / (da - db);
                poly.push((a.0 + (b.0 - a.0) * s, a.1 + (b.1 - a.1) * s as f32));
            }
        }
        if poly.len() < 3 {
            continue;
        }
        let sv: Vec<SVert> = poly
            .iter()
            .map(|(c, b)| {
                let iw = 1.0 / c.w;
                let ndc = c.truncate() * iw;
                SVert { xy: Vec2::new(((ndc.x + 1.0) * 0.5 * w as f64) as f32, ((1.0 - ndc.y) * 0.5 * h as f64) as f32), z: ndc.z as f32, inv_w: iw as f32, b: *b }
            })
            .collect();
        for k in 1..sv.len() - 1 {
            let v = [sv[0], sv[k], sv[k + 1]];
            // Front face: counter-clockwise in NDC (y up) = clockwise in the top-down pixel space.
            let area = (v[1].xy - v[0].xy).perp_dot(v[2].xy - v[0].xy);
            if area == 0.0 {
                continue;
            }
            let front = area < 0.0;
            let lo = v[0].xy.min(v[1].xy).min(v[2].xy);
            let hi = v[0].xy.max(v[1].xy).max(v[2].xy);
            if hi.x < -2.0 || hi.y < -2.0 || lo.x > w as f32 + 2.0 || lo.y > h as f32 + 2.0 {
                continue;
            }
            out.push(STri { v, src: ti, front, lo, hi });
        }
    }
    out
}

/// G-buffer entry of one render texel for one TAA sample.
#[derive(Clone, Copy)]
struct GTexel {
    z: f32,
    tri: u32,
}

const NONE: u32 = u32::MAX;

/// The surface coverage of a raster sample: alpha MASK (cutoff) and BLEND (dithered with the TAA samples, as
/// the EEVEE default `surface_render_method` DITHERED).
fn covered(pr: &Prepared, st: &STri, q: Vec2, s: u32, x: u32, y: u32) -> bool {
    let m = &pr.geo.materials[pr.geo.tris[st.src].mat];
    if m.alpha_mode != "MASK" && m.alpha_mode != "BLEND" {
        return true;
    }
    let Some(b) = st.bary(q) else { return true };
    !pr.geo.transparent_at(st.src, b, rand2(s, 0, x, y).x)
}

/// The shading result of one visible surface sample `s` at pixel (x, y): premultiplied RGBA.
fn shade(pr: &Prepared, st: &STri, q: Vec2, s: u32, x: u32, y: u32) -> Vec4 {
    let Some(b) = st.bary(q) else { return Vec4::ZERO };
    let t: &Tri = &pr.geo.tris[st.src];
    let m: &Material = &pr.geo.materials[t.mat];
    let p = t.p[0] * b.x + t.p[1] * b.y + t.p[2] * b.z;
    let mut n = (t.n[0] * b.x + t.n[1] * b.y + t.n[2] * b.z).normalize_or_zero();
    let mut ng = (t.p[1] - t.p[0]).cross(t.p[2] - t.p[0]).normalize_or_zero();
    if !st.front {
        n = -n;
        ng = -ng;
    }
    let v = if pr.ortho { -pr.cam_dir } else { (pr.cam_pos - p).normalize_or_zero() };
    // The geometric normal on the side of the eye.
    if ng.dot(v) < 0.0 {
        ng = -ng;
    }
    let uv_at = |bb: Vec3, set: usize| t.uv[set][0] * bb.x + t.uv[set][1] * bb.y + t.uv[set][2] * bb.z;
    let bx = st.bary(q + Vec2::X).unwrap_or(b);
    let by = st.bary(q + Vec2::Y).unwrap_or(b);
    let sample = |sl: &geom::Slot| -> Vec4 {
        let uv = uv_at(b, sl.uv.min(1));
        let dx = uv_at(bx, sl.uv.min(1)) - uv;
        let dy = uv_at(by, sl.uv.min(1)) - uv;
        sl.tex.sample(uv, dx, dy, pr.es.aniso)
    };
    let mut base = m.base * (t.col[0] * b.x + t.col[1] * b.y + t.col[2] * b.z);
    if let Some(sl) = &m.base_tex {
        base *= sample(sl);
    }
    let albedo = base.truncate();
    let mut emission = m.emissive * m.emissive_strength;
    if let Some(sl) = &m.emissive_tex {
        emission *= sample(sl).truncate();
    }
    if m.unlit {
        // KHR_materials_unlit: the importer makes an emission shader of the base colour.
        return albedo.extend(1.0);
    }
    let (closures, n) = if pr.es.diffuse_only {
        (bsdf::Closures { diffuse: albedo, reflection: Vec3::ZERO, roughness: 1.0 }, n)
    } else {
        let (mut metallic, mut roughness) = (m.metallic, m.roughness);
        if let Some(sl) = &m.mr_tex {
            let c = sample(sl);
            roughness *= c.y;
            metallic *= c.z;
        }
        let mut n = n;
        if let Some(sl) = &m.normal_tex {
            // node_normal_map (tangent space, strength = glTF normalTexture.scale).
            let tw = t.t[0] * b.x + t.t[1] * b.y + t.t[2] * b.z;
            let w = if t.t[0].w < 0.0 { -1.0 } else { 1.0 };
            if tw.truncate() != Vec3::ZERO {
                let mut tg = tw.truncate();
                let mut ws = w;
                if !st.front {
                    tg = -tg;
                    ws = -ws;
                }
                let bt = ws * n.cross(tg);
                let c = sample(sl);
                let mut tn = Vec3::new(c.x, c.y, c.z) * 2.0 - Vec3::ONE;
                let k = m.normal_scale;
                tn.x *= k;
                tn.y *= k;
                tn.z = 1.0 + (tn.z - 1.0) * k.clamp(0.0, 1.0);
                let nn = (tg * tn.x + bt * tn.y + n * tn.z).normalize_or_zero();
                if nn != Vec3::ZERO {
                    n = nn;
                }
            }
        }
        (bsdf::principled(albedo, metallic, roughness, m.ior, n.dot(v)), n)
    };
    let spec_on = closures.reflection.max_element() > 0.0;
    let a = bsdf::alpha(closures.roughness);
    let nv = n.dot(v);
    let lobe_norm = if spec_on { 1.0 / bsdf::lobe_albedo(nv, closures.roughness) } else { 0.0 };
    let mut diff = pr.es.world.diffuse(n);
    let mut spec = Vec3::ZERO;
    for (li, l) in pr.lights.iter().enumerate() {
        let (lv, dist) = l.vector(p);
        let att = l.attenuation(lv, dist, n);
        if att < 1e-6 {
            continue;
        }
        let k = 1 + li as u32 * 2;
        let ls = l.sample(p, rand2(s, k, x, y));
        let mut vis = 1.0;
        if let (Some(sh), true) = (&pr.shadow, l.use_shadow) {
            vis = match ls {
                Some(ls) => {
                    let o = if ng.dot(ls.dir) >= 0.0 { ng } else { -ng };
                    let side = if st.front { 1.0 } else { -1.0 };
                    let ps = p + crate::shadow::terminator_offset(t, b, side, n, ng, ls.dir);
                    if sh.visible(&pr.geo, ps, o, st.src, ls.dir, ls.dist, rand2(s, k, x, y + 7919).x) { 1.0 } else { 0.0 }
                }
                None => 1.0,
            };
            if vis == 0.0 {
                continue;
            }
        }
        diff += l.eval_diffuse(p, n, v, vis);
        if spec_on && nv > 0.0 {
            // The GGX lobe over the light shape (Fresnel 1), normalized by its albedo as the EEVEE LTC is:
            // light sample and BRDF sample, power heuristic.
            let mut lobe = 0.0;
            if let Some(ls) = ls {
                let f = bsdf::ggx_throughput(n, ls.dir, v, a);
                if f > 0.0 {
                    let pb = bsdf::vndf_pdf(n, ls.dir, v, a);
                    lobe += f / ls.pdf * (ls.pdf * ls.pdf / (ls.pdf * ls.pdf + pb * pb));
                }
            }
            let (tt, bb) = bsdf::frame(n);
            let vl = Vec3::new(v.dot(tt), v.dot(bb), nv);
            let ll = bsdf::sample_vndf_local(vl, a, rand2(s, k + 1, x, y));
            if ll.z > 0.0 {
                let dir = tt * ll.x + bb * ll.y + n * ll.z;
                if let Some((_, pl)) = l.hit(p, dir) {
                    let f = bsdf::ggx_throughput(n, dir, v, a);
                    let pb = bsdf::vndf_pdf(n, dir, v, a);
                    if pb > 0.0 {
                        lobe += f / pb * (pb * pb / (pl * pl + pb * pb));
                    }
                }
            }
            spec += l.radiance_specular() * (lobe * lobe_norm * att * vis);
        }
    }
    let mut col = closures.diffuse * diff + emission;
    if spec_on {
        let r = (2.0 * nv * n - v).normalize_or_zero();
        spec += pr.es.world.specular(r, closures.roughness);
        col += closures.reflection * spec;
    }
    col.extend(1.0)
}

/// Render: the engine function of the engine table.
pub fn render(scene: &Scene, cam: &Camera, st: &RenderSettings) -> Result<ImageF32> {
    let es = EngineSettings::from_extra(&st.extra)?;
    let (w, h) = st.size();
    let geo = geom::collect(scene, &es.objects)?;
    let mut geo = geo;
    if es.diffuse_only {
        for m in &mut geo.materials {
            m.unlit = false;
        }
    }
    let lv = lights::scene_lights(scene).map_err(Error::msg)?;
    let mut lights: Vec<Light> = lv.iter().map(|l| Light::new(l, es.light_threshold)).collect();
    if !es.use_shadows {
        for l in &mut lights {
            l.use_shadow = false;
        }
    }
    render_prepared(geo, lights, cam, st, es, w, h)
}

/// Render with geometry and lights that the caller prepared (tests, the light preset op).
pub fn render_prepared(geo: Geometry, lights: Vec<Light>, cam: &Camera, st: &RenderSettings, es: EngineSettings, w: usize, h: usize) -> Result<ImageF32> {
    let stris = project(&geo, cam, w, h, st.pixel_aspect_x, st.pixel_aspect_y);
    let cw = cam.world;
    let cam_pos = cw.col(3).truncate().as_vec3();
    let cam_dir = (-cw.col(2).truncate()).normalize_or_zero().as_vec3();
    let shadow = lights.iter().any(|l| l.use_shadow).then(|| ShadowBvh::new(&geo));
    let pr = Prepared { geo, lights, shadow, stris, cam_pos, cam_dir, ortho: cam.kind == CameraType::Ortho, es, w };
    // Camera rays for the background pixels: the inverse of the projection.
    let inv = (cam.winmat(w, h, st.pixel_aspect_x, st.pixel_aspect_y) * cam.view_matrix()).inverse();
    let ray_dir = |qx: f32, qy: f32| -> Vec3 {
        let ndc = glam::DVec2::new(qx as f64 / w as f64 * 2.0 - 1.0, 1.0 - qy as f64 / h as f64 * 2.0);
        let a = inv * DVec4::new(ndc.x, ndc.y, -1.0, 1.0);
        let b = inv * DVec4::new(ndc.x, ndc.y, 1.0, 1.0);
        ((b.truncate() / b.w) - (a.truncate() / a.w)).as_vec3().normalize_or_zero()
    };
    let world_const = match &pr.es.world {
        World::Color(c) => Some(*c),
        World::Env(_) => None,
    };
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1).clamp(1, 8);
    let band = h.div_ceil(threads).max(1);
    let bands: Vec<(usize, usize)> = (0..h).step_by(band).map(|y0| (y0, (y0 + band).min(h))).collect();
    // Triangles of each band (bounding box grown by 1 px for the jitter).
    let bins: Vec<Vec<u32>> = bands
        .iter()
        .map(|&(y0, y1)| {
            pr.stris.iter().enumerate().filter(|(_, t)| t.hi.y + 1.0 >= y0 as f32 && t.lo.y - 1.0 <= y1 as f32).map(|(i, _)| i as u32).collect()
        })
        .collect();
    let radius = pr.es.filter_size.clamp(0.0, 100.0);
    let radius = if pr.es.samples == 1 { 0.0001 } else { radius.max(0.0001) };
    let film_transparent = st.film_transparent;
    let mut acc = vec![Vec4::ZERO; w * h];
    let mut wsum = vec![0f32; w * h];
    let mut color = vec![Vec4::ZERO; w * h];
    for s in 0..pr.es.samples {
        let jgl = pixel_jitter(s, radius);
        let j = Vec2::new(jgl.x, -jgl.y); // top-down pixel rows
        // Raster and shade each band.
        std::thread::scope(|sc| {
            let mut rest: &mut [Vec4] = &mut color;
            let mut jobs = Vec::new();
            for (bi, &(y0, y1)) in bands.iter().enumerate() {
                let (mine, r) = rest.split_at_mut((y1 - y0) * w);
                rest = r;
                let (pr, bins, ray_dir) = (&pr, &bins, &ray_dir);
                jobs.push(sc.spawn(move || {
                    let mut g = vec![GTexel { z: f32::INFINITY, tri: NONE }; (y1 - y0) * w];
                    for &ti in &bins[bi] {
                        let t = &pr.stris[ti as usize];
                        if !t.front && !pr.geo.materials[pr.geo.tris[t.src].mat].double_sided {
                            continue; // use_backface_culling (glTF single-sided)
                        }
                        let pts = t.v.map(|v| (v.xy + j).as_dvec2());
                        let zs = t.v.map(|v| v.z);
                        raster_tri_rows(pr.w, y0, y1, pts, |x, y, bc| {
                            let z = zs[0] * bc[0] as f32 + zs[1] * bc[1] as f32 + zs[2] * bc[2] as f32;
                            if z > 1.0 {
                                return; // beyond clip_end
                            }
                            let e = &mut g[(y - y0) * pr.w + x];
                            if z < e.z {
                                let q = Vec2::new(x as f32 + 0.5, y as f32 + 0.5) - j;
                                if covered(pr, t, q, s, x as u32, y as u32) {
                                    *e = GTexel { z, tri: ti };
                                }
                            }
                        });
                    }
                    for (k, e) in g.iter().enumerate() {
                        let (x, y) = (k % pr.w, y0 + k / pr.w);
                        // The sample position in the un-jittered frame.
                        let q = Vec2::new(x as f32 + 0.5, y as f32 + 0.5) - j;
                        mine[k] = if e.tri == NONE {
                            if film_transparent {
                                Vec4::ZERO
                            } else if let Some(c) = world_const {
                                c.extend(1.0)
                            } else {
                                pr.es.world.background(ray_dir(q.x, q.y)).extend(1.0)
                            }
                        } else {
                            shade(pr, &pr.stris[e.tri as usize], q, s, x as u32, y as u32)
                        };
                    }
                }));
            }
            for jb in jobs {
                jb.join().expect("render thread");
            }
        });
        // Film: gather the render texels within the filter radius (Film::update_sample_table).
        let rc = radius.ceil() as i32;
        let mut taps = Vec::new();
        for oy in -rc..=rc {
            for ox in -rc..=rc {
                let d = Vec2::new(ox as f32, oy as f32) - j;
                let d2 = d.length_squared();
                if d2 < radius * radius {
                    taps.push((ox, oy, film_filter_weight(radius, d2)));
                }
            }
        }
        if taps.is_empty() {
            taps.push((0, 0, 1.0));
        }
        std::thread::scope(|sc| {
            let (mut ra, mut rw): (&mut [Vec4], &mut [f32]) = (&mut acc, &mut wsum);
            let color = &color;
            let taps = &taps;
            for &(y0, y1) in &bands {
                let (ma, a2) = ra.split_at_mut((y1 - y0) * w);
                let (mw, w2) = rw.split_at_mut((y1 - y0) * w);
                ra = a2;
                rw = w2;
                sc.spawn(move || {
                    for y in y0..y1 {
                        for x in 0..w {
                            let mut c = Vec4::ZERO;
                            let mut ws = 0.0;
                            for &(ox, oy, wt) in taps {
                                let tx = (x as i32 + ox).clamp(0, w as i32 - 1) as usize;
                                let ty = (y as i32 + oy).clamp(0, h as i32 - 1) as usize;
                                c += color[ty * w + tx] * wt;
                                ws += wt;
                            }
                            ma[(y - y0) * w + x] += c;
                            mw[(y - y0) * w + x] += ws;
                        }
                    }
                });
            }
        });
    }
    let px = acc.iter().zip(&wsum).map(|(c, &ws)| (*c / ws.max(1e-30)).to_array()).collect();
    Ok(ImageF32 { w, h, px })
}

/// Display-encode a linear premultiplied RGBA image into 8-bit straight RGBA (Blender: un-premultiply, view
/// transform, `unit_float_to_uchar_clamp`; the alpha is not view-transformed).
pub fn to_display_rgba8(img: &ImageF32, d: &crate::agx::Display) -> Vec<[u8; 4]> {
    use crate::agx::Display;
    img.px
        .iter()
        .map(|p| {
            let a = p[3];
            let c = if a > 0.0 && a < 1.0 { [p[0] / a, p[1] / a, p[2] / a] } else { [p[0], p[1], p[2]] };
            let o = d.apply(c);
            [Display::to_u8(o[0]), Display::to_u8(o[1]), Display::to_u8(o[2]), Display::to_u8(a)]
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn jitter_is_in_the_pixel_and_filter_peaks_at_zero() {
        for s in 0..64 {
            let j = pixel_jitter(s, 1.5);
            assert!(j.x.abs() <= 0.5 && j.y.abs() <= 0.5);
        }
        assert_eq!(film_filter_weight(1.5, 0.0), 1.0);
        assert!(film_filter_weight(1.5, 1.0) < 0.5);
    }
}
