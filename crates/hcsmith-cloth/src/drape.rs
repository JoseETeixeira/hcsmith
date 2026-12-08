//! The agent-facing op `drape`: one op for the whole clothing studio drape job
//! (`game-project tools/clothing_studio/blender/drape.py`, with `metric_relax.py` and
//! `cloth_constraints.py`): weld of the panel copies, start clearance push, pin selection per garment
//! family, the Blender cloth simulation with the drape.py settings, the metric finish (240 iterations),
//! the end clearance push and the unweld into the panel arrays of the output `.npz`.
//!
//! `exact: true` copies the float order of drape.py run by `blender -b --threads 4` (Blender 5.2,
//! numpy 2.3): the output arrays are bit-exact. `exact: false` (default) uses the fast collision path
//! (same model, different float order) and gives the same drape metrics within tolerance.
//!
//! Space: the job arrays are Y-up metres (studio and glTF space). Blender gets (x, -z, y).

use crate::cloth::{Cloth, ClothInput, Settings, blender_edges};
use crate::collision::{Collider, KdopBvh, Nearest, THREADS};
use crate::geom::*;
use crate::npz::{self, Npy};
use hcsmith_core::ops::{Args, Ctx, OpSpec, PType, Registry, opt, req};
use hcsmith_core::{Error, MeshData, Result};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::Ordering;

type D3 = [f64; 3];

/// Joint finish: stop when the largest clearance push of a round is below this (metres). The same
/// value is in the clothing studio metric_relax.py.
pub const JOINT_TOLERANCE_M: f64 = 0.0002;


const OP_DOC: &str = "Drape the garments of a clothing studio drape job (the stages/drape.py job JSON) as blender/drape.py does: weld, \
clearance push, pins, Blender cloth simulation, metric finish, unweld; garments in layer order. Defaults: rest = edited pattern, settle \
phase until the drape.py settle rule holds, joint finish. blender52=true = the old Blender 5.2 drape.py (bit-exact with exact=true). \
Read garments[].settled, settled_frame, strain_after. Writes the output .npz and report .json. Space: Y-up metres.";

pub fn register(reg: &mut Registry) {
    reg.add(OpSpec {
        name: "drape",
        group: "cloth",
        doc: OP_DOC,
        params: vec![
            req("job", PType::Str, "path of the drape job JSON (keys: source, meta, pattern, body, output, report, frames)"),
            opt("exact", PType::Bool, json!(false), "true = bit-exact float order of Blender (slow); false = fast, same model"),
            opt("output_npz", PType::Str, Value::Null, "write the draped arrays here (default: the job 'output' path)"),
            opt("report_json", PType::Str, Value::Null, "write the report here (default: the job 'report' path)"),
            opt("frames", PType::Int, Value::Null, "Blender frames with the start frame (default: the job 'frames')"),
            opt("add_objects", PType::Bool, json!(true), "add one mesh object per garment (_MOBILITY attribute)"),
            opt("threads", PType::Int, Value::Null, "CPU threads (default: env HCSMITH_THREADS, else 4..16); the result does not change"),
            opt("blender_threads", PType::Int, json!(4), "exact: the blender --threads of the run to copy (edge order)"),
            opt("blender52", PType::Bool, json!(false), "old Blender 5.2 drape.py for parity: rest 'arranged', no settle, finish 'drape.py'. A given parameter wins"),
            opt("rest", PType::Str, Value::Null, "'pattern' (default; the drape.py rest_shape_key) or 'arranged' (3D arrangement, as Blender 5.2)"),
            opt("settle", PType::Bool, Value::Null, "true (default) = run until the drape.py settle rule holds, up to max_frames"),
            opt("max_frames", PType::Int, json!(240), "settle: largest frame count"),
            opt("settle_tuning", PType::Any, Value::Null, "object; from frame contact_frame (32; 0 = off): mean impulse per vertex, friction mu (0.5), push-out x repulse_scale (0.5), air damping to air_damping (40) over ramp_frames (8)"),
            opt("finish", PType::Str, Value::Null, "'joint' (default: rounds of projection and push until the push < 0.2 mm) or 'drape.py' (ends on a push)"),
            opt("finish_rounds", PType::Int, json!(50), "joint finish: largest round count"),
            opt("max_displacement_m", PType::Num, Value::Null, "error above this vertex move (default 0.5)"),
        ],
        run: Arc::new(run_op),
    });
}

// ------------------------------------------------------------------ numpy float order

/// numpy `add.reduce` of a contiguous float64 array (pairwise summation, start -0.0).
pub fn np_sum(a: &[f64]) -> f64 {
    let n = a.len();
    if n < 8 {
        let mut r = -0.0f64;
        for &x in a {
            r += x;
        }
        r
    } else if n <= 128 {
        let mut r = [0f64; 8];
        r.copy_from_slice(&a[..8]);
        let mut i = 8;
        while i < n - (n % 8) {
            for j in 0..8 {
                r[j] += a[i + j];
            }
            i += 8;
        }
        let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        while i < n {
            res += a[i];
            i += 1;
        }
        res
    } else {
        let mut n2 = n / 2;
        n2 -= n2 % 8;
        np_sum(&a[..n2]) + np_sum(&a[n2..])
    }
}

/// numpy `percentile(a, q)` (method linear).
pub fn np_percentile(a: &[f64], q: f64) -> f64 {
    if a.is_empty() {
        return f64::NAN;
    }
    let mut s = a.to_vec();
    s.sort_by(|x, y| x.total_cmp(y));
    let n = s.len() as f64;
    let qq = q / 100.0;
    let virt = (n - 1.0) * qq;
    let prev = virt.floor().clamp(0.0, n - 1.0);
    let next = (prev + 1.0).min(n - 1.0);
    let g = virt - virt.floor();
    let (x, y) = (s[prev as usize], s[next as usize]);
    let d = y - x;
    if g >= 0.5 { y - d * (1.0 - g) } else { x + d * g }
}

fn np_max(a: &[f64]) -> f64 {
    a.iter().cloned().fold(f64::NEG_INFINITY, f64::max)
}

/// `np.linalg.norm(x, axis=1)` of a 3-vector.
#[inline]
fn norm3(d: D3) -> f64 {
    ((d[0] * d[0] + d[1] * d[1]) + d[2] * d[2]).sqrt()
}

fn sub3(a: D3, b: D3) -> D3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn clip01(x: f64) -> f64 {
    // np.clip(x, 0, 1) = minimum(maximum(x, 0), 1)
    let y = if x > 0.0 { x } else { 0.0 };
    if y < 1.0 { y } else { 1.0 }
}

/// Run `f(i)` for i in 0..n on `threads` threads; each item is independent (same result for every
/// thread count).
fn par_for<T: Send>(items: &mut [T], threads: usize, f: impl Fn(usize, &mut T) + Sync) {
    crate::pool::par_chunks_mut(items, threads, 512, |s, part| {
        for (k, x) in part.iter_mut().enumerate() {
            f(s + k, x);
        }
    });
}

// ------------------------------------------------------------------ GLB (body/glb.py + fit/body_data.py)

struct Glb {
    json: Value,
    bin: Vec<u8>,
}

type M4 = [[f64; 4]; 4];

fn m4_mul(a: &M4, b: &M4) -> M4 {
    let mut c = [[0.0; 4]; 4];
    for i in 0..4 {
        for j in 0..4 {
            c[i][j] = ((a[i][0] * b[0][j] + a[i][1] * b[1][j]) + a[i][2] * b[2][j]) + a[i][3] * b[3][j];
        }
    }
    c
}

impl Glb {
    fn load(path: &Path) -> std::result::Result<Glb, String> {
        let d = std::fs::read(path).map_err(|e| format!("drape: cannot read '{}': {e}", path.display()))?;
        let bad = |m: &str| format!("drape: '{}': {m}", path.display());
        if d.len() < 20 || u32::from_le_bytes(d[0..4].try_into().unwrap()) != 0x4654_6C67 {
            return Err(bad("not a glTF binary (.glb)"));
        }
        let mut off = 12;
        let (mut json, mut bin) = (None, vec![]);
        while off + 8 <= d.len() {
            let size = u32::from_le_bytes(d[off..off + 4].try_into().unwrap()) as usize;
            let kind = u32::from_le_bytes(d[off + 4..off + 8].try_into().unwrap());
            let chunk = d.get(off + 8..off + 8 + size).ok_or_else(|| bad("truncated chunk"))?;
            if kind == 0x4E4F_534A && json.is_none() {
                json = Some(serde_json::from_slice::<Value>(chunk).map_err(|e| bad(&format!("bad JSON: {e}")))?);
            } else if kind == 0x004E_4942 && bin.is_empty() {
                bin = chunk.to_vec();
            }
            off += 8 + size;
        }
        Ok(Glb { json: json.ok_or_else(|| bad("no JSON chunk"))?, bin })
    }

    /// Accessor values as f64 (normalized integers / max) and the row width.
    fn accessor(&self, index: usize) -> std::result::Result<(Vec<f64>, usize), String> {
        let acc = &self.json["accessors"][index];
        let width = match acc["type"].as_str().unwrap_or("") {
            "SCALAR" => 1,
            "VEC2" => 2,
            "VEC3" => 3,
            "VEC4" => 4,
            "MAT4" => 16,
            t => return Err(format!("drape: accessor {index}: type '{t}' is not supported")),
        };
        let comp = acc["componentType"].as_u64().unwrap_or(0);
        let (size, max): (usize, f64) = match comp {
            5120 => (1, 127.0),
            5121 => (1, 255.0),
            5122 => (2, 32767.0),
            5123 => (2, 65535.0),
            5125 => (4, 4294967295.0),
            5126 => (4, 0.0),
            c => return Err(format!("drape: accessor {index}: component type {c} is not supported")),
        };
        let count = acc["count"].as_u64().unwrap_or(0) as usize;
        let Some(view_i) = acc["bufferView"].as_u64() else {
            return Ok((vec![0.0; count * width], width));
        };
        let view = &self.json["bufferViews"][view_i as usize];
        let item = size * width;
        let stride = view["byteStride"].as_u64().map(|s| s as usize).filter(|&s| s > 0).unwrap_or(item);
        let start = view["byteOffset"].as_u64().unwrap_or(0) as usize + acc["byteOffset"].as_u64().unwrap_or(0) as usize;
        let normalized = acc["normalized"].as_bool().unwrap_or(false);
        let b = &self.bin;
        let mut out = Vec::with_capacity(count * width);
        for r in 0..count {
            for c in 0..width {
                let p = start + r * stride + c * size;
                let raw: f64 = match comp {
                    5120 => b[p] as i8 as f64,
                    5121 => b[p] as f64,
                    5122 => i16::from_le_bytes([b[p], b[p + 1]]) as f64,
                    5123 => u16::from_le_bytes([b[p], b[p + 1]]) as f64,
                    5125 => u32::from_le_bytes(b[p..p + 4].try_into().unwrap()) as f64,
                    _ => f32::from_le_bytes(b[p..p + 4].try_into().unwrap()) as f64,
                };
                out.push(if normalized && comp != 5126 { raw / max } else { raw });
            }
        }
        Ok((out, width))
    }

    fn local_matrix(&self, i: usize) -> M4 {
        let node = &self.json["nodes"][i];
        let f = |v: &Value, k: usize, d: f64| v.get(k).and_then(|x| x.as_f64()).unwrap_or(d);
        if let Some(m) = node.get("matrix") {
            let mut out = [[0.0; 4]; 4];
            for (r, row) in out.iter_mut().enumerate() {
                for (c, x) in row.iter_mut().enumerate() {
                    *x = f(m, c * 4 + r, 0.0);
                }
            }
            return out;
        }
        let nul = Value::Null;
        let t = node.get("translation").unwrap_or(&nul);
        let q = node.get("rotation").unwrap_or(&nul);
        let s = node.get("scale").unwrap_or(&nul);
        let (x, y, z, w) = (f(q, 0, 0.0), f(q, 1, 0.0), f(q, 2, 0.0), f(q, 3, 1.0));
        let r = [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ];
        let sv = [f(s, 0, 1.0), f(s, 1, 1.0), f(s, 2, 1.0)];
        let mut m = [[0.0; 4]; 4];
        for a in 0..3 {
            for b in 0..3 {
                m[a][b] = r[a][b] * sv[b];
            }
            m[a][3] = f(t, a, 0.0);
        }
        m[3][3] = 1.0;
        m
    }

    fn global_matrices(&self) -> Vec<M4> {
        let nodes = self.json["nodes"].as_array().cloned().unwrap_or_default();
        let mut parent = vec![None; nodes.len()];
        for (i, n) in nodes.iter().enumerate() {
            for c in n["children"].as_array().into_iter().flatten() {
                if let Some(c) = c.as_u64() {
                    parent[c as usize] = Some(i);
                }
            }
        }
        let mut out: Vec<Option<M4>> = vec![None; nodes.len()];
        fn visit(g: &Glb, i: usize, parent: &[Option<usize>], out: &mut Vec<Option<M4>>) -> M4 {
            if let Some(m) = out[i] {
                return m;
            }
            let local = g.local_matrix(i);
            let m = match parent[i] {
                Some(p) => m4_mul(&visit(g, p, parent, out), &local),
                None => local,
            };
            out[i] = Some(m);
            m
        }
        for i in 0..nodes.len() {
            visit(self, i, &parent, &mut out);
        }
        out.into_iter().map(|m| m.unwrap()).collect()
    }

    /// (node, mesh, skin) of the nodes with a mesh.
    fn mesh_nodes(&self) -> Vec<(usize, usize, Option<usize>)> {
        let mut out = vec![];
        for (i, n) in self.json["nodes"].as_array().into_iter().flatten().enumerate() {
            if let Some(m) = n["mesh"].as_u64() {
                out.push((i, m as usize, n["skin"].as_u64().map(|s| s as usize)));
            }
        }
        out
    }

    fn primitives(&self, mesh: usize) -> Vec<Value> {
        self.json["meshes"][mesh]["primitives"].as_array().cloned().unwrap_or_default()
    }

    fn indices(&self, p: &Value, offset: usize) -> std::result::Result<Vec<[u32; 3]>, String> {
        let i = p["indices"].as_u64().ok_or("drape: a body primitive has no indices")? as usize;
        let (v, _) = self.accessor(i)?;
        Ok(v.chunks_exact(3).map(|t| [(t[0] as usize + offset) as u32, (t[1] as usize + offset) as u32, (t[2] as usize + offset) as u32]).collect())
    }
}

/// `fit/body_data.py load`: skinned body points (float64, Y-up) and triangles.
fn load_body(path: &Path) -> std::result::Result<(Vec<D3>, Vec<[u32; 3]>), String> {
    let g = Glb::load(path)?;
    let globals = g.global_matrices();
    let mut skins = vec![];
    for skin in g.json["skins"].as_array().into_iter().flatten() {
        let joints: Vec<usize> = skin["joints"].as_array().into_iter().flatten().filter_map(|j| j.as_u64()).map(|j| j as usize).collect();
        let ibm: Vec<M4> = match skin["inverseBindMatrices"].as_u64() {
            Some(a) => {
                let (v, _) = g.accessor(a as usize)?;
                v.chunks_exact(16)
                    .map(|m| {
                        let mut o = [[0.0; 4]; 4];
                        for (r, row) in o.iter_mut().enumerate() {
                            for (c, x) in row.iter_mut().enumerate() {
                                *x = m[c * 4 + r];
                            }
                        }
                        o
                    })
                    .collect()
            }
            None => vec![[[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]; joints.len()],
        };
        let mats: Vec<M4> = joints.iter().zip(&ibm).map(|(&j, b)| m4_mul(&globals[j], b)).collect();
        skins.push(mats);
    }
    let mut pts = vec![];
    let mut tris = vec![];
    for (_, mesh, skin) in g.mesh_nodes() {
        let s = skin.ok_or_else(|| format!("drape: '{}': a body mesh node has no skin", path.display()))?;
        let mats = &skins[s];
        for p in g.primitives(mesh) {
            let attrs = &p["attributes"];
            let (pos, _) = g.accessor(attrs["POSITION"].as_u64().ok_or("drape: body primitive without POSITION")? as usize)?;
            let n = pos.len() / 3;
            let mut out = vec![[0.0f64; 3]; n];
            let mut set = 0;
            while let (Some(j), Some(w)) = (attrs.get(format!("JOINTS_{set}")).and_then(|x| x.as_u64()), attrs.get(format!("WEIGHTS_{set}")).and_then(|x| x.as_u64())) {
                let (jv, jw) = g.accessor(j as usize)?;
                let (wv, ww) = g.accessor(w as usize)?;
                for k in 0..jw.min(ww) {
                    for r in 0..n {
                        let m = &mats[jv[r * jw + k] as usize];
                        let h = [pos[r * 3], pos[r * 3 + 1], pos[r * 3 + 2], 1.0];
                        let wt = wv[r * ww + k];
                        for i in 0..3 {
                            // np.einsum('nij,nj->ni'): (p0 + p2) + (p1 + p3)
                            let e = (m[i][0] * h[0] + m[i][2] * h[2]) + (m[i][1] * h[1] + m[i][3] * h[3]);
                            out[r][i] += wt * e;
                        }
                    }
                }
                set += 1;
            }
            tris.extend(g.indices(&p, pts.len())?);
            pts.extend(out);
        }
    }
    Ok((pts, tris))
}

/// Raw (not skinned, no node transform) mesh positions and triangles of a .glb (the collider proxy).
fn load_raw(path: &Path) -> std::result::Result<(Vec<D3>, Vec<[u32; 3]>), String> {
    let g = Glb::load(path)?;
    let mut pts: Vec<D3> = vec![];
    let mut tris = vec![];
    for (_, mesh, _) in g.mesh_nodes() {
        for p in g.primitives(mesh) {
            let (pos, _) = g.accessor(p["attributes"]["POSITION"].as_u64().ok_or("drape: collider primitive without POSITION")? as usize)?;
            tris.extend(g.indices(&p, pts.len())?);
            pts.extend(pos.chunks_exact(3).map(|c| [c[0], c[1], c[2]]));
        }
    }
    Ok((pts, tris))
}

// ------------------------------------------------------------------ mathutils BVHTree (FromPolygons + find_nearest)

/// `mathutils.bvhtree.BVHTree.FromPolygons(points, tris, all_triangles=True)`: float32 points,
/// `BLI_bvhtree_new(n, 0, 4, 6)`.
struct Surface {
    pts: Vec<V3>,
    tris: Vec<[u32; 3]>,
    bvh: KdopBvh,
}

impl Surface {
    fn new(points: &[D3], tris: Vec<[u32; 3]>) -> Surface {
        let pts: Vec<V3> = points.iter().map(|p| [p[0] as f32, p[1] as f32, p[2] as f32]).collect();
        let tt: Vec<[V3; 3]> = tris.iter().map(|t| [pts[t[0] as usize], pts[t[1] as usize], pts[t[2] as usize]]).collect();
        let bvh = KdopBvh::build(&tt, 0.0);
        Surface { pts, tris, bvh }
    }

    /// `find_nearest(co)`: (nearest point, triangle normal, distance as sqrtf).
    fn nearest(&self, co: V3) -> Option<(V3, V3, f32)> {
        let mut n = Nearest { index: -1, dist_sq: f32::INFINITY, co: ZERO3, no: ZERO3 };
        self.bvh.find_nearest(co, &mut n, &mut |i, co, n| {
            let t = self.tris[i];
            let (a, b, c) = (self.pts[t[0] as usize], self.pts[t[1] as usize], self.pts[t[2] as usize]);
            let q = closest_on_tri_to_point(co, a, b, c);
            let d = len_sq_v3v3(co, q);
            if d < n.dist_sq {
                n.index = i as i32;
                n.dist_sq = d;
                n.co = q;
                n.no = normal_tri(a, b, c).0;
            }
        });
        if n.index < 0 { None } else { Some((n.co, n.no, n.dist_sq.sqrt())) }
    }

    /// The clearance push of drape.py and metric_relax.py: if the signed distance (along the
    /// triangle normal) is below `margin` and the nearest point is nearer than 0.12 m, move the point
    /// out to `margin`. Returns the push distance. The float order is the one of the Python code
    /// (mathutils float32 vectors, `Vector.dot` in double, numpy float32 product).
    fn push(&self, pt: &mut D3, margin: f64) -> Option<f64> {
        let co = [pt[0] as f32, pt[1] as f32, pt[2] as f32];
        let (q, n, dist) = self.nearest(co)?;
        let d = sub(co, q);
        // dot_vn_vn: double sum from the last component
        let mut signed = 0.0f64;
        signed += (d[2] * n[2]) as f64;
        signed += (d[1] * n[1]) as f64;
        signed += (d[0] * n[0]) as f64;
        if signed < margin && (dist as f64) < 0.12 {
            let delta = margin - signed;
            let df = delta as f32;
            for k in 0..3 {
                pt[k] += (n[k] * df) as f64;
            }
            return Some(delta);
        }
        None
    }

    /// drape.py `clearance(v, margin)`: (moved vertices, max push).
    fn clearance(&self, v: &mut [D3], margin: f64, threads: usize) -> (usize, f64) {
        let mut res: Vec<(D3, Option<f64>)> = v.iter().map(|p| (*p, None)).collect();
        par_for(&mut res, threads, |_, r| {
            r.1 = self.push(&mut r.0, margin);
        });
        let (mut moved, mut maxmove) = (0usize, 0.0f64);
        for (i, (p, d)) in res.into_iter().enumerate() {
            v[i] = p;
            if let Some(d) = d {
                moved += 1;
                if d > maxmove {
                    maxmove = d;
                }
            }
        }
        (moved, maxmove)
    }

    /// Signed distance along the nearest triangle normal (for the self-check), metres.
    fn signed(&self, p: D3) -> f64 {
        let co = [p[0] as f32, p[1] as f32, p[2] as f32];
        match self.nearest(co) {
            Some((q, n, _)) => dot(sub(co, q), n) as f64,
            None => f64::INFINITY,
        }
    }
}

// ------------------------------------------------------------------ metric_relax.finish

#[allow(clippy::too_many_arguments)]
fn metric_finish(
    positions: &[D3],
    inverse: &[usize],
    chart_uv: &[[f64; 2]],
    chart_faces: &[[usize; 3]],
    pins: &[f64],
    surface: &Surface,
    margin: f64,
    iterations: usize,
    threads: usize,
    joint: Option<(usize, f64)>,
) -> (Vec<D3>, Value) {
    let n = positions.len();
    let mut v = positions.to_vec();
    let original = v.clone();
    let mut ce: Vec<[usize; 2]> = Vec::with_capacity(chart_faces.len() * 3);
    for f in chart_faces {
        for (a, b) in [(f[0], f[1]), (f[1], f[2]), (f[2], f[0])] {
            ce.push(if a <= b { [a, b] } else { [b, a] });
        }
    }
    ce.sort();
    ce.dedup();
    let mut ea = vec![];
    let mut eb = vec![];
    let mut lengths = vec![];
    for e in &ce {
        let d = [chart_uv[e[0]][0] - chart_uv[e[1]][0], chart_uv[e[0]][1] - chart_uv[e[1]][1]];
        let l = (d[0] * d[0] + d[1] * d[1]).sqrt();
        let (a, b) = (inverse[e[0]], inverse[e[1]]);
        if a != b && l > 1e-8 {
            ea.push(a);
            eb.push(b);
            lengths.push(l);
        }
    }
    let mut unique: Vec<[usize; 2]> = ea.iter().zip(&eb).map(|(&a, &b)| if a <= b { [a, b] } else { [b, a] }).collect();
    unique.sort();
    unique.dedup();
    let mobility: Vec<f64> = pins.iter().map(|&p| 1.0 - clip01(p)).collect();
    let mut degree = vec![0usize; n];
    for &a in ea.iter().chain(&eb) {
        degree[a] += 1;
    }
    let mut ucount = vec![0usize; n];
    for u in &unique {
        ucount[u[0]] += 1;
        ucount[u[1]] += 1;
    }
    let strain = |v: &[D3]| -> Value {
        let r: Vec<f64> = (0..ea.len()).map(|e| norm3(sub3(v[ea[e]], v[eb[e]])) / lengths[e]).collect();
        json!({"p01": np_percentile(&r, 1.0), "p50": np_percentile(&r, 50.0), "p99": np_percentile(&r, 99.0), "max": np_max(&r)})
    };
    let before = strain(&v);
    let mut history = vec![];
    let ne = ea.len();
    let mut corr = vec![[0.0f64; 3]; ne];
    let mut total = vec![0.0f64; n];
    for it in 0..iterations {
        let old = v.clone();
        for e in 0..ne {
            let delta = sub3(v[eb[e]], v[ea[e]]);
            let distance = norm3(delta);
            let s = (distance - lengths[e]) / distance.max(1e-12);
            corr[e] = [delta[0] * s, delta[1] * s, delta[2] * s];
        }
        for k in 0..3 {
            total.iter_mut().for_each(|t| *t = 0.0);
            for e in 0..ne {
                let (a, b) = (ea[e], eb[e]);
                let denom = (mobility[a] + mobility[b]).max(1e-12);
                total[a] += corr[e][k] * mobility[a] / denom;
            }
            for e in 0..ne {
                let (a, b) = (ea[e], eb[e]);
                let denom = (mobility[a] + mobility[b]).max(1e-12);
                total[b] += -corr[e][k] * mobility[b] / denom;
            }
            for i in 0..n {
                v[i][k] += 0.8 * total[i] / degree[i].max(1) as f64;
            }
        }
        if it % 4 == 0 {
            let mut sum = vec![[0.0f64; 3]; n];
            for k in 0..3 {
                for u in &unique {
                    sum[u[0]][k] += v[u[1]][k];
                }
                for u in &unique {
                    sum[u[1]][k] += v[u[0]][k];
                }
            }
            for i in 0..n {
                let c = ucount[i].max(1) as f64;
                let f = 0.12 * mobility[i];
                for k in 0..3 {
                    let mean = sum[i][k] / c;
                    v[i][k] += f * (mean - v[i][k]);
                }
            }
        }
        // joint: the tail below does the last push
        if it % 8 == 0 || (joint.is_none() && it == iterations - 1) {
            par_for(&mut v, threads, |_, p| {
                surface.push(p, margin);
            });
        }
        if it % 20 == 0 || it == iterations - 1 {
            let step: Vec<f64> = v.iter().zip(&old).map(|(a, b)| norm3(sub3(*a, *b))).collect();
            history.push(json!({"iteration": it + 1, "p95StepM": np_percentile(&step, 95.0), "maxStepM": np_max(&step), "strain": strain(&v)}));
        }
    }
    // joint finish: rounds of 8 projection iterations (no fairing) and one clearance push, until the
    // largest push of a round is below the tolerance. The push is then too small to undo the projection.
    let mut joint_rep = Value::Null;
    if let Some((max_rounds, tol)) = joint {
        let mut rounds = 0usize;
        let mut last_push = f64::INFINITY;
        let mut pushed_n = 0usize;
        while rounds < max_rounds {
            let old = v.clone();
            for _ in 0..8 {
                for e in 0..ne {
                    let delta = sub3(v[eb[e]], v[ea[e]]);
                    let distance = norm3(delta);
                    let s = (distance - lengths[e]) / distance.max(1e-12);
                    corr[e] = [delta[0] * s, delta[1] * s, delta[2] * s];
                }
                for k in 0..3 {
                    total.iter_mut().for_each(|t| *t = 0.0);
                    for e in 0..ne {
                        let (a, b) = (ea[e], eb[e]);
                        let denom = (mobility[a] + mobility[b]).max(1e-12);
                        total[a] += corr[e][k] * mobility[a] / denom;
                    }
                    for e in 0..ne {
                        let (a, b) = (ea[e], eb[e]);
                        let denom = (mobility[a] + mobility[b]).max(1e-12);
                        total[b] += -corr[e][k] * mobility[b] / denom;
                    }
                    for i in 0..n {
                        v[i][k] += 0.8 * total[i] / degree[i].max(1) as f64;
                    }
                }
            }
            let mut pushed: Vec<(D3, Option<f64>)> = v.iter().map(|p| (*p, None)).collect();
            par_for(&mut pushed, threads, |_, r| {
                r.1 = surface.push(&mut r.0, margin);
            });
            last_push = pushed.iter().filter_map(|r| r.1).fold(0.0, f64::max);
            pushed_n = pushed.iter().filter(|r| r.1.is_some()).count();
            for (i, r) in pushed.into_iter().enumerate() {
                v[i] = r.0;
            }
            rounds += 1;
            let step: Vec<f64> = v.iter().zip(&old).map(|(a, b)| norm3(sub3(*a, *b))).collect();
            if rounds.is_multiple_of(5) || last_push < tol {
                history.push(json!({"iteration": iterations + 8 * rounds, "p95StepM": np_percentile(&step, 95.0), "maxStepM": np_max(&step), "strain": strain(&v), "maxPushM": last_push, "pushed": pushed_n}));
            }
            if last_push < tol {
                break;
            }
        }
        joint_rep = json!({"rounds": rounds, "maxRounds": max_rounds, "toleranceM": tol, "converged": last_push < tol, "lastMaxPushM": last_push, "lastPushed": pushed_n});
    }
    let maxcorr = np_max(&v.iter().zip(&original).map(|(a, b)| norm3(sub3(*a, *b))).collect::<Vec<_>>());
    let rep = json!({"method": if joint.is_some() { "sewn edited-rest-edge projection and local curvature fairing, then rounds of 8 projection iterations and one clearance push to a joint tolerance" } else { "sewn edited-rest-edge projection and local curvature fairing" }, "iterations": iterations, "joint": joint_rep,
        "strainBefore": before, "strainAfter": strain(&v), "history": history, "maxCorrectionM": maxcorr,
        "restLengthsChanged": false, "topologyChanged": false});
    (v, rep)
}

// ------------------------------------------------------------------ the job

struct Panel {
    pid: String,
    prefix: String,
    n: usize,
}

fn read_json(p: &str) -> std::result::Result<Value, String> {
    let s = std::fs::read_to_string(p).map_err(|e| format!("drape: cannot read '{p}': {e}"))?;
    serde_json::from_str(&s).map_err(|e| format!("drape: '{p}' is not JSON: {e}"))
}

fn get<'a>(arrays: &'a [(String, Npy)], k: &str) -> std::result::Result<&'a Npy, String> {
    arrays.iter().find(|(n, _)| n == k).map(|(_, a)| a).ok_or_else(|| format!("drape: the source .npz has no array '{k}'"))
}

/// Result of one drape job (also used by the parity example).
pub struct DrapeResult {
    pub arrays: Vec<(String, Npy)>,
    pub report: Value,
    /// Per garment: name, Y-up welded positions, welded triangles, panel positions, panel triangles, mobility per panel vertex.
    pub garments: Vec<(String, Vec<D3>, Vec<[usize; 3]>, Vec<D3>, Vec<[usize; 3]>, Vec<f64>)>,
    pub check: Value,
}

pub struct DrapeOptions {
    pub exact: bool,
    pub frames: Option<usize>,
    pub threads: usize,
    pub blender_threads: usize,
    /// Rest shape = the edited pattern (UV metres, the drape.py `rest_shape_key`). false = the 3D
    /// arrangement (what Blender 5.2 does: it ignores `rest_shape_key`).
    pub rest_pattern: bool,
    /// Run more frames after `frames` until the drape.py settle rule holds, up to `max_frames`.
    pub settle: bool,
    pub max_frames: usize,
    /// Air damping (Blender `air_damping`) after the gravity ramp; it goes linearly from 2 (drape.py)
    /// to this value over `damping_ramp_frames` frames. 2 = no change.
    pub settle_air_damping: f32,
    pub damping_ramp_frames: usize,
    /// metric finish: largest count of joint rounds (8 projection iterations and one push); 0 = drape.py finish.
    pub finish_tail: usize,
    /// Experimental overrides (None = drape.py value).
    pub quality: Option<u32>,
    pub self_collision: Option<bool>,
    pub friction: Option<f32>,
    /// Cloth collision distance (`distance_min`, drape.py 0.008) and collider outer thickness
    /// (body proxy, drape.py 0.004).
    pub collision_distance: Option<f32>,
    pub collider_thickness: Option<f32>,
    /// Settle: end velocity scale per solver step after the collision step (1 = Blender), reached
    /// linearly over `damping_ramp_frames` from frame 9.
    pub settle_velocity_scale: f32,
    /// Settle contact from frame `settle_contact_frame` (0 = never): full cancel of the approaching
    /// normal velocity at body contacts and this scale of the push-out velocity.
    pub settle_contact_frame: usize,
    pub settle_repulse_scale: f32,
    pub settle_mu: f32,
    /// Settle contact keeps the Blender part of the approaching-normal cancel (false = full cancel).
    pub settle_blender_cancel: bool,
    /// Error when a vertex moves more than this from the start (drape.py: 0.5 m).
    pub max_displacement: f64,
}

impl DrapeOptions {
    /// The fixed drape (the op defaults): pattern rest, settle phase from frame 32, joint finish.
    pub fn fixed(exact: bool, threads: usize) -> DrapeOptions {
        DrapeOptions { exact, frames: None, threads, blender_threads: 4, rest_pattern: true, settle: true, max_frames: 240,
            settle_air_damping: 40.0, damping_ramp_frames: 8, finish_tail: 50, quality: None, self_collision: None, friction: None,
            collision_distance: None, collider_thickness: None, settle_velocity_scale: 1.0, settle_contact_frame: 32, settle_repulse_scale: 0.5,
            settle_mu: 0.5, settle_blender_cancel: true, max_displacement: 0.5 }
    }

    /// The old drape.py behaviour of Blender 5.2 (bit-exact with `exact`).
    pub fn blender52(exact: bool, frames: Option<usize>, threads: usize, blender_threads: usize) -> DrapeOptions {
        DrapeOptions { exact, frames, threads, blender_threads, rest_pattern: false, settle: false, max_frames: 0, settle_air_damping: 2.0,
            damping_ramp_frames: 1, finish_tail: 0, quality: None, self_collision: None, friction: None,
            collision_distance: None, collider_thickness: None, settle_velocity_scale: 1.0, settle_contact_frame: 0, settle_repulse_scale: 1.0, settle_mu: 0.0, settle_blender_cancel: false,
            max_displacement: 0.5 }
    }
}

pub fn run_job(job: &Value, o: &DrapeOptions) -> std::result::Result<DrapeResult, String> {
    let t0 = std::time::Instant::now();
    let js = |k: &str| job[k].as_str().map(|s| s.to_string()).ok_or_else(|| format!("drape: the job has no '{k}' (keys: source, meta, pattern, body, output, report, frames)"));
    let meta = read_json(&js("meta")?)?;
    let pattern = read_json(&js("pattern")?)?;
    let folder = PathBuf::from(js("body")?);
    let frames = o.frames.or(job["frames"].as_u64().map(|f| f as usize)).ok_or("drape: the job has no 'frames'")?;
    let mut data = npz::read(Path::new(&js("source")?))?;
    let threads = o.threads.max(1);
    let (bp, bt) = load_body(&folder.join("body.glb"))?;
    let full = Surface::new(&bp, bt);
    let (cp, ct) = load_raw(&folder.join("collider.glb"))?;
    // obj(): Blender coordinates (x, -z, y), float32
    let to_b = |p: &D3| -> V3 { [p[0] as f32, (-p[2]) as f32, p[1] as f32] };
    let mut colliders = vec![Collider::new("ProviderCollisionProxy", cp.iter().map(to_b).collect(), ct, 0.004f32, 5.0, true, false)];
    let t_setup = t0.elapsed().as_secs_f64();

    let mut garments: Vec<(&String, &Value)> = pattern["garments"].as_object().ok_or("drape: the pattern has no 'garments'")?.iter().collect();
    garments.sort_by_key(|(_, g)| g["layer"].as_i64().unwrap_or(0)); // stable, as Python sorted()
    let mut reports = serde_json::Map::new();
    let mut out_g = vec![];
    let mut t_sim = 0.0;
    let mut t_metric = 0.0;
    for (gid, g) in garments {
        let pids: Vec<String> = g["panels"].as_array().into_iter().flatten().filter_map(|p| p.as_str().map(|s| s.to_string())).collect();
        if pids.is_empty() {
            continue;
        }
        let mut panels = vec![];
        for pid in &pids {
            let prefix = meta["panels"][pid]["prefix"].as_str().ok_or_else(|| format!("drape: meta has no panel '{pid}'"))?.to_string();
            let n = get(&data, &format!("{prefix}_pos"))?.shape[0];
            panels.push(Panel { pid: pid.clone(), prefix, n });
        }
        // weld
        let mut positions: Vec<D3> = vec![];
        let mut weld: Vec<i64> = vec![];
        let mut uv: Vec<[f64; 2]> = vec![];
        let mut panel_faces: Vec<[usize; 3]> = vec![];
        for p in &panels {
            let off = positions.len();
            let pos = get(&data, &format!("{}_pos", p.prefix))?.f64s()?;
            positions.extend(pos.chunks_exact(3).map(|c| [c[0], c[1], c[2]]));
            weld.extend(get(&data, &format!("{}_weld", p.prefix))?.i64s()?);
            let u = get(&data, &format!("{}_uv", p.prefix))?.f64s()?;
            uv.extend(u.chunks_exact(2).map(|c| [c[0], c[1]]));
            let t = get(&data, &format!("{}_tri", p.prefix))?.i64s()?;
            panel_faces.extend(t.chunks_exact(3).map(|c| [c[0] as usize + off, c[1] as usize + off, c[2] as usize + off]));
        }
        let mut keys = weld.clone();
        keys.sort();
        keys.dedup();
        let inverse: Vec<usize> = weld.iter().map(|w| keys.binary_search(w).unwrap()).collect();
        let nk = keys.len();
        let mut count = vec![0usize; nk];
        let mut v = vec![[0.0f64; 3]; nk];
        for (r, &k) in inverse.iter().enumerate() {
            count[k] += 1;
            for c in 0..3 {
                v[k][c] += positions[r][c];
            }
        }
        for k in 0..nk {
            for c in 0..3 {
                v[k][c] /= count[k] as f64;
            }
        }
        let faces: Vec<[usize; 3]> = panel_faces.iter().map(|f| [inverse[f[0]], inverse[f[1]], inverse[f[2]]]).filter(|f| f[0] != f[1] && f[1] != f[2] && f[2] != f[0]).collect();
        let layer = g["layer"].as_i64().unwrap_or(0);
        let mut margin = f64::NEG_INFINITY;
        for pid in &pids {
            let c = pattern["panels"][pid]["placement"]["clearanceM"].as_f64().ok_or_else(|| format!("drape: pattern panel '{pid}' has no placement.clearanceM"))?;
            if c > margin {
                margin = c;
            }
        }
        margin += layer as f64 * 0.004;
        let before = full.clearance(&mut v, margin, threads);
        let mut classes: Vec<String> = pids.iter().map(|p| {
            let m = pattern["panels"][p]["material"].as_str().unwrap_or("");
            pattern["materials"][m]["class"].as_str().unwrap_or("").to_string()
        }).collect();
        classes.sort();
        classes.dedup();
        let rid = g["recipe"]["id"].as_str().unwrap_or("").to_string();
        let simulated = classes == ["cloth"] && rid != "leg-wrap/1";
        let mut pin = vec![0.0f64; nk];
        let mut mobility = vec![0.0f64; nk];
        let solver;
        let mut metric = Value::Null;
        if simulated {
            let top = v.iter().map(|p| p[1]).fold(f64::NEG_INFINITY, f64::max);
            let family = g["family"].as_str().unwrap_or("");
            let params = &g["recipe"]["params"];
            match family {
                "tunic" | "dress" | "overdress" | "mail_shirt" => {
                    let mut start = 0;
                    for p in &panels {
                        let leaf = p.pid.rsplit('.').next().unwrap_or("");
                        if leaf == "front" || leaf == "back" {
                            let u = &uv[start..start + p.n];
                            let umax = u.iter().map(|x| x[1]).fold(f64::NEG_INFINITY, f64::max);
                            let nw = params.get("neck_width").and_then(|x| x.as_f64()).unwrap_or(180.0) / 2000.0;
                            for (r, x) in u.iter().enumerate() {
                                let mut value = clip01((x[1] - (umax - 0.025)) / 0.015);
                                value *= clip01(((x[0].abs() - nw) - 0.015) / 0.025);
                                let k = inverse[start + r];
                                if value > pin[k] || pin[k].is_nan() {
                                    pin[k] = value; // np.maximum.at
                                }
                            }
                        }
                        start += p.n;
                    }
                }
                "legwear" => {
                    let mut leg_max = f64::NEG_INFINITY;
                    for p in &panels {
                        if p.pid.contains(".leg-") {
                            for c in get(&data, &format!("{}_pos", p.prefix))?.f64s()?.chunks_exact(3) {
                                leg_max = leg_max.max(c[1]);
                            }
                        }
                    }
                    let mut retention = leg_max - 0.10;
                    if rid == "shaped-hose/1" {
                        retention = leg_max - params["top_rise"].as_f64().unwrap_or(0.0) / 1000.0 - 0.06;
                    }
                    for (k, p) in v.iter().enumerate() {
                        pin[k] = clip01((p[1] - retention) / 0.05);
                    }
                }
                "hood" => {
                    let sh = meta["shoulderM"].as_f64().unwrap_or(0.0);
                    for (k, p) in v.iter().enumerate() {
                        pin[k] = clip01((p[1] - (sh + 0.02)) / 0.09);
                    }
                }
                _ => {
                    for (k, p) in v.iter().enumerate() {
                        pin[k] = clip01((p[1] - (top - 0.09)) / 0.06);
                    }
                }
            }
            let meta_pins = meta["pins"].as_object().cloned().unwrap_or_default();
            if rid == "rect-cloak/1" && !meta_pins.is_empty() {
                pin.iter_mut().for_each(|p| *p = 0.0);
            }
            for (wid, point) in &meta_pins {
                let w: i64 = wid.parse().map_err(|_| format!("drape: meta pin id '{wid}' is not an integer"))?;
                if let Ok(i) = keys.binary_search(&w) {
                    for c in 0..3 {
                        v[i][c] = point[c].as_f64().unwrap_or(0.0);
                    }
                    pin[i] = 1.0;
                }
            }
            let mut start = 0;
            for p in &panels {
                let leaf = p.pid.split_once('.').map(|x| x.1).unwrap_or(&p.pid);
                if ["strap", "loop", "girdle"].iter().any(|s| leaf.contains(s)) {
                    for r in start..start + p.n {
                        pin[inverse[r]] = 1.0;
                    }
                }
                start += p.n;
            }
            for k in 0..nk {
                mobility[k] = (1.0 - pin[k]) * 0.7;
            }
            // simulation input (unwelded, Blender coordinates)
            let sim_v: Vec<D3> = inverse.iter().map(|&k| v[k]).collect();
            let sim_pin: Vec<f64> = inverse.iter().map(|&k| pin[k]).collect();
            let mut members: Vec<Vec<usize>> = vec![vec![]; nk];
            for (r, &k) in inverse.iter().enumerate() {
                members[k].push(r);
            }
            let mut seam_edges: Vec<[u32; 2]> = vec![];
            for m in &members {
                for &i in &m[1..] {
                    seam_edges.push([m[0] as u32, i as u32]);
                }
            }
            let tris: Vec<[u32; 3]> = panel_faces.iter().map(|f| [f[0] as u32, f[1] as u32, f[2] as u32]).collect();
            // cloth_mass
            let (mut area_total, mut mass_total) = (0.0f64, 0.0f64);
            let mut start = 0;
            for (p, pid) in panels.iter().zip(&pids) {
                let m = pattern["panels"][pid]["material"].as_str().unwrap_or("");
                let density = pattern["materials"][m]["physical"]["arealDensityKgPerM2"].as_f64().ok_or_else(|| format!("drape: material '{m}' has no physical.arealDensityKgPerM2"))?;
                let t = get(&data, &format!("{}_tri", p.prefix))?.i64s()?;
                let u = &uv[start..start + p.n];
                let cr: Vec<f64> = t
                    .chunks_exact(3)
                    .map(|f| {
                        let a = [u[f[1] as usize][0] - u[f[0] as usize][0], u[f[1] as usize][1] - u[f[0] as usize][1]];
                        let b = [u[f[2] as usize][0] - u[f[0] as usize][0], u[f[2] as usize][1] - u[f[0] as usize][1]];
                        (a[0] * b[1] - a[1] * b[0]).abs()
                    })
                    .collect();
                let area = np_sum(&cr) * 0.5;
                area_total += area;
                mass_total += area * density;
                start += p.n;
            }
            let vertex_mass = mass_total / sim_v.len() as f64;
            // exclude_sewn_neighbours (KDTree in float32)
            let excluded = sewn_exclusion(&sim_v, &inverse, &count, 0.012);
            let n_excl = excluded.iter().filter(|&&x| x).count();
            let n_seam = inverse.iter().filter(|&&k| count[k] > 1).count();
            // drape.py: rest_coords = np.c_[uv, 0] @ R.T (Blender (u, 0, v)), float32 shape-key coordinates
            let rest: Option<Vec<V3>> = if o.rest_pattern { Some(uv.iter().map(|q| [q[0] as f32, 0.0f32, q[1] as f32]).collect()) } else { None };
            let input = ClothInput {
                positions: sim_v.iter().map(to_b).collect(),
                rest,
                tris: tris.clone(),
                edges: Some(blender_edges(&tris, &seam_edges, o.blender_threads.max(1))),
                loose_edges: seam_edges.clone(),
                pin_weight: sim_pin.iter().map(|&w| if w > 0.0 { w as f32 } else { 0.0 }).collect(),
                self_exclude_weight: excluded.iter().map(|&x| if x { 1.0 } else { 0.0 }).collect(),
                ..Default::default()
            };
            let s = Settings {
                mass: vertex_mass as f32,
                steps_per_frame: 8,
                air_damping: 2.0,
                tension: 30.0,
                compression: 30.0,
                shear: 15.0,
                bending: 1.0,
                tension_damp: 8.0,
                compression_damp: 8.0,
                shear_damp: 6.0,
                bending_damping: 1.0,
                goalspring: 1.0,
                max_sewing: 0.0,
                use_sewing: true,
                use_pins: true,
                gravity: [0.0, 0.0, -9.81],
                collision: true,
                self_collision: true,
                epsilon: 0.008f32,
                selfepsilon: 0.003f32,
                self_friction: 5.0,
                loop_count: 4,
                fast: !o.exact,
                ..Settings::default()
            };
            let mut s = s;
            if let Some(q) = o.quality {
                s.steps_per_frame = q.max(1);
            }
            if let Some(sc) = o.self_collision {
                s.self_collision = sc;
            }
            if let Some(e) = o.collision_distance {
                s.epsilon = e;
            }
            let mut cloth = Cloth::new(&input, s)?;
            let ts = std::time::Instant::now();
            let from_b = |x: V3| -> D3 { [x[0] as f64, x[2] as f64, -(x[1] as f64)] };
            let mut last: Vec<D3> = cloth.verts.iter().map(|q| from_b(q.x)).collect();
            let mut convergence = vec![];
            let quiet = |r: &Value| r["p95StepM"].as_f64().unwrap_or(1.0) < 0.0005 && r["maxStepM"].as_f64().unwrap_or(1.0) < 0.002;
            let last_frame = if o.settle { o.max_frames.max(frames) } else { frames };
            let mut settled_frame: Option<usize> = None;
            if let Some(f) = o.friction {
                for c in colliders.iter_mut() {
                    c.friction = f;
                }
            }
            if let Some(t) = o.collider_thickness {
                let c0 = &colliders[0];
                colliders[0] = Collider::new(&c0.name.clone(), c0.x.clone(), c0.tris.clone(), t, c0.friction, c0.culling, c0.use_normal);
            }
            for frame in 2..=last_frame {
                let k = ((frame - 1) as f64 / 8.0).min(1.0);
                cloth.gravity_frame = Some([0.0, 0.0, (-9.81 * k) as f32]);
                // settle damping: from 2 (drape.py) to settle_air_damping after the gravity ramp
                let start = if o.settle_contact_frame > 0 { o.settle_contact_frame } else { 9 };
                let ramp = (((frame as f64) - start as f64) / o.damping_ramp_frames.max(1) as f64).clamp(0.0, 1.0);
                cloth.s.air_damping = (2.0 + (o.settle_air_damping as f64 - 2.0) * ramp) as f32;
                cloth.velocity_scale = (1.0 + (o.settle_velocity_scale as f64 - 1.0) * ramp) as f32;
                let settle_contact = o.settle_contact_frame > 0 && frame >= o.settle_contact_frame;
                if settle_contact {
                    cloth.s.full_contact_cancel = !o.settle_blender_cancel;
                    cloth.s.repulse_scale = o.settle_repulse_scale;
                    cloth.s.contact_mu = o.settle_mu;
                    cloth.s.mean_impulse = true;
                }
                cloth.step_frame(&mut colliders);
                let current: Vec<D3> = cloth.verts.iter().map(|q| from_b(q.x)).collect();
                let step: Vec<f64> = current.iter().zip(&last).map(|(a, b)| norm3(sub3(*a, *b))).collect();
                let (smax, sarg) = step.iter().enumerate().fold((0.0f64, 0usize), |m, (i, &d)| if d > m.0 { (d, i) } else { m });
                convergence.push(json!({"frame": frame, "p95StepM": np_percentile(&step, 95.0), "maxStepM": smax, "maxStepVertex": sarg,
                    "airDamping": cloth.s.air_damping, "velocityScale": cloth.velocity_scale, "settleContact": cloth.s.full_contact_cancel, "cgIterations": cloth.last_result.iterations}));
                last = current;
                if let Ok(dir) = std::env::var("HCSMITH_DRAPE_TRACE") {
                    // debug: raw float32 positions (Y-up) of each frame, and the per-frame report
                    let bytes: Vec<u8> = last.iter().flat_map(|p| p.iter().flat_map(|&x| (x as f32).to_le_bytes())).collect();
                    let _ = std::fs::write(format!("{dir}/{gid}_f{frame:04}.f32"), bytes);
                }
                if !last.iter().all(|p| p.iter().all(|x| x.is_finite())) {
                    break;
                }
                if convergence.len() >= 4 && convergence[convergence.len() - 4..].iter().all(quiet) {
                    settled_frame.get_or_insert(frame);
                    if o.settle && frame >= frames {
                        break;
                    }
                }
            }
            t_sim += ts.elapsed().as_secs_f64();
            if last.iter().any(|p| !p.iter().all(|x| x.is_finite())) {
                return Err(format!("drape: {gid}: nonfinite solver output"));
            }
            let disp: Vec<f64> = last.iter().zip(&sim_v).map(|(a, b)| norm3(sub3(*a, *b))).collect();
            let (mut dmax, mut darg) = (f64::NEG_INFINITY, 0);
            for (i, &d) in disp.iter().enumerate() {
                if d > dmax {
                    dmax = d;
                    darg = i;
                }
            }
            if dmax > o.max_displacement {
                return Err(format!("drape: {gid}: unstable drape (>{} m displacement): ({dmax}, {darg}, {}, {:?}, {:?})", o.max_displacement, sim_pin[darg], sim_v[darg], last[darg]));
            }
            let seam_residual = seam_edges.iter().map(|e| norm3(sub3(last[e[0] as usize], last[e[1] as usize]))).fold(0.0, f64::max);
            v = vec![[0.0f64; 3]; nk];
            for (r, &k) in inverse.iter().enumerate() {
                for c in 0..3 {
                    v[k][c] += last[r][c];
                }
            }
            for k in 0..nk {
                for c in 0..3 {
                    v[k][c] /= count[k] as f64;
                }
            }
            let tail = &convergence[convergence.len().saturating_sub(4)..];
            let settled = convergence.len() >= 4 && tail.iter().all(quiet);
            let frames_run = convergence.len() + 1;
            solver = json!({"name": "hcsmith cloth (Blender Cloth port)", "exact": o.exact, "frames": frames_run, "framesAsked": frames, "fps": 30,
                "settleRun": o.settle, "maxFrames": last_frame, "settledFrame": settled_frame, "settleAirDamping": o.settle_air_damping,
                "restShape": if o.rest_pattern { "edited pattern (rest_shape_key)" } else { "3D arrangement (Blender 5.2)" },
                "settings": {"quality": 8, "mass": vertex_mass, "air_damping": 2.0, "tension_stiffness": 30.0, "compression_stiffness": 30.0,
                    "shear_stiffness": 15.0, "bending_stiffness": 1.0, "tension_damping": 8.0, "compression_damping": 8.0,
                    "shear_damping": 6.0, "bending_damping": 1.0, "pin_stiffness": 1.0},
                "simulated": true, "maxDisplacementM": dmax, "freeVertices": pin.iter().filter(|&&p| p < 0.999).count(),
                "calibration": "authored_unvalidated; Blender stiffness is not a conversion of the PIE material constants",
                "initialCondition": if o.rest_pattern { "3D arrangement; native loose-edge sewing springs; 2D edited-pattern rest lengths" } else { "3D arrangement; native loose-edge sewing springs; rest lengths of the 3D arrangement (Blender 5.2 ignores rest_shape_key)" },
                "sewingSprings": seam_edges.len(), "sewingForceMaxN": 0.0, "preClosureSeamGapM": seam_residual, "restMetric": if o.rest_pattern { "edited pattern metres" } else { "3D arrangement" },
                "restAreaM2": area_total, "totalMassKg": mass_total, "vertexMassKg": vertex_mass,
                "massDistribution": "equal per-vertex share of edited area times authored areal density",
                "selfCollisionExclusion": {"meaning": "positive weights exclude faces from Blender self-collision", "radiusM": 0.012,
                    "excludedVertices": n_excl, "seamVertices": n_seam, "totalVertices": sim_v.len()},
                "convergence": convergence, "settled": settled,
                "timeS": {"sim": ts.elapsed().as_secs_f64(), "forces": cloth.time_s[0], "velocitySolve": cloth.time_s[1], "collision": cloth.time_s[2],
                    "collisionBroad": cloth.coll.time_s[0], "collisionNarrow": cloth.coll.time_s[1], "collisionResponse": cloth.coll.time_s[2], "collisionNarrowSelf": cloth.coll.time_s[3], "collisionResponseMerge": cloth.coll.time_s[4],
                    "pairTests": {"computed": cloth.coll.tests[0], "cached": cloth.coll.tests[1], "planeEarlyOut": cloth.coll.tests[2], "active": cloth.coll.tests[3]}}});
            let tm = std::time::Instant::now();
            let (vm, rep) = metric_finish(&v, &inverse, &uv, &panel_faces, &pin, &full, margin, 240, threads, if o.finish_tail > 0 { Some((o.finish_tail, JOINT_TOLERANCE_M)) } else { None });
            t_metric += tm.elapsed().as_secs_f64();
            v = vm;
            metric = rep;
        } else {
            solver = json!({"name": if rid == "leg-wrap/1" { "static tensioned wrap" } else { "static surface wrap" }, "simulated": false, "frames": 0,
                "reason": if rid == "leg-wrap/1" { "wound cloth retention" } else { "mail/leather shell" }});
        }
        let after = full.clearance(&mut v, margin, threads);
        // freeze this layer as a collider for the next layers
        colliders.push(Collider::new(gid, v.iter().map(to_b).collect(), faces.iter().map(|f| [f[0] as u32, f[1] as u32, f[2] as u32]).collect(), 0.003f32, 5.0, true, false));
        let mut start = 0;
        let mut panel_pos = vec![];
        let mut panel_mob = vec![];
        for p in &panels {
            let pos: Vec<f64> = (start..start + p.n).flat_map(|r| v[inverse[r]]).collect();
            let mob: Vec<f64> = (start..start + p.n).map(|r| mobility[inverse[r]]).collect();
            panel_pos.extend(pos.chunks_exact(3).map(|c| [c[0], c[1], c[2]]));
            panel_mob.extend(mob.iter().cloned());
            let kp = format!("{}_pos", p.prefix);
            let km = format!("{}_mobility", p.prefix);
            let a = Npy::from_f64(vec![p.n, 3], &pos);
            match data.iter_mut().find(|(n, _)| *n == kp) {
                Some(x) => x.1 = a,
                None => data.push((kp, a)),
            }
            let m = Npy::from_f64(vec![p.n], &mob);
            match data.iter_mut().find(|(n, _)| *n == km) {
                Some(x) => x.1 = m,
                None => data.push((km, m)),
            }
            start += p.n;
        }
        let mut rep = solver;
        rep["vertices"] = json!(nk);
        rep["triangles"] = json!(faces.len());
        rep["preClearance"] = json!([before.0, before.1]);
        rep["postClearance"] = json!([after.0, after.1]);
        rep["layer"] = json!(layer);
        rep["seamGapM"] = json!(0.0);
        rep["uvChartsPreserved"] = json!(pids.len());
        rep["metricFinish"] = metric;
        reports.insert(gid.clone(), rep);
        out_g.push((gid.clone(), v.clone(), faces.clone(), panel_pos, panel_faces.clone(), panel_mob));
    }
    // self-check: finite, body clearance, stretch against the pattern (UV) lengths
    let mut check = serde_json::Map::new();
    for (gid, v, faces, _, _, _) in &out_g {
        let finite = v.iter().all(|p| p.iter().all(|x| x.is_finite()));
        let mut sd: Vec<f64> = v.iter().map(|p| full.signed(*p)).collect();
        sd.retain(|x| x.is_finite());
        let deep = sd.iter().filter(|&&d| d < -0.002).count();
        let min_sd = sd.iter().cloned().fold(f64::INFINITY, f64::min);
        check.insert(gid.clone(), json!({"finite": finite, "vertices": v.len(), "triangles": faces.len(), "body_min_signed_distance_m": min_sd, "vertices_deeper_than_2mm": deep}));
    }
    let report = json!({"solver": "hcsmith cloth (Blender Cloth port) / static wrap", "hcsmith": env!("CARGO_PKG_VERSION"), "exact": o.exact,
        "garments": reports, "seconds": t0.elapsed().as_secs_f64(),
        "timeS": {"setup": t_setup, "sim": t_sim, "metricFinish": t_metric, "total": t0.elapsed().as_secs_f64(), "processCpu": process_cpu_s()}});
    Ok(DrapeResult { arrays: data, report, garments: out_g, check: Value::Object(check) })
}

/// `cloth_constraints.exclude_sewn_neighbours`: vertices nearer than `radius` to a seam vertex
/// (a vertex whose weld group has more than one member). mathutils KDTree: float32 points.
fn sewn_exclusion(pos: &[D3], inverse: &[usize], count: &[usize], radius: f64) -> Vec<bool> {
    let f = |p: &D3| -> V3 { [p[0] as f32, p[1] as f32, p[2] as f32] };
    let seam: Vec<V3> = (0..pos.len()).filter(|&r| count[inverse[r]] > 1).map(|r| f(&pos[r])).collect();
    if seam.is_empty() {
        return vec![false; pos.len()];
    }
    let cell = radius as f32 * 1.5;
    let key = |p: V3| -> (i32, i32, i32) { ((p[0] / cell).floor() as i32, (p[1] / cell).floor() as i32, (p[2] / cell).floor() as i32) };
    let mut grid: std::collections::HashMap<(i32, i32, i32), Vec<usize>> = Default::default();
    for (i, p) in seam.iter().enumerate() {
        grid.entry(key(*p)).or_default().push(i);
    }
    pos.iter()
        .map(|p| {
            let q = f(p);
            let c = key(q);
            let mut best = f32::INFINITY;
            for dx in -1..=1 {
                for dy in -1..=1 {
                    for dz in -1..=1 {
                        if let Some(l) = grid.get(&(c.0 + dx, c.1 + dy, c.2 + dz)) {
                            for &j in l {
                                let s = seam[j];
                                // len_squared_vnvn: float sum from the last component
                                let mut d = 0.0f32;
                                for k in (0..3).rev() {
                                    let e = s[k] - q[k];
                                    d += e * e;
                                }
                                best = best.min(d);
                            }
                        }
                    }
                }
            }
            // cells of 1.5 radius: every point nearer than the radius is in the 27 cells
            (best.sqrt() as f64) < radius
        })
        .collect()
}

fn run_op(ctx: &mut Ctx, a: &Args) -> Result<Value> {
    let t0 = std::time::Instant::now();
    let job_path = ctx.path(&a.str("job"));
    let job = read_json(&job_path.display().to_string()).map_err(Error::msg)?;
    let exact = a.bool("exact");
    let threads = a
        .opt_num("threads")
        .map(|t| t as usize)
        .or_else(|| std::env::var("HCSMITH_THREADS").ok().and_then(|t| t.parse().ok()))
        .unwrap_or(if exact { 4 } else { std::thread::available_parallelism().map(|n| n.get() / 2).unwrap_or(8).clamp(4, 16) })
        .max(1);
    THREADS.store(threads, Ordering::Relaxed);
    let b52 = a.bool("blender52");
    let mut o = if b52 {
        DrapeOptions::blender52(exact, None, threads, 4)
    } else {
        DrapeOptions::fixed(exact, threads)
    };
    o.frames = a.opt_num("frames").map(|f| f.max(1.0) as usize);
    o.blender_threads = a.int("blender_threads").max(1) as usize;
    if let Some(r) = a.opt_str("rest") {
        o.rest_pattern = match r.as_str() {
            "pattern" => true,
            "arranged" => false,
            x => return Err(Error::msg(format!("drape: rest '{x}' is not 'pattern' or 'arranged'"))),
        };
    }
    if let Some(v) = a.raw("settle").as_bool() {
        o.settle = v;
    }
    o.max_frames = a.int("max_frames").max(1) as usize;
    if let Some(v) = a.opt_num("max_displacement_m") {
        o.max_displacement = v;
    }
    if let Some(f) = a.opt_str("finish") {
        o.finish_tail = match f.as_str() {
            "joint" => a.int("finish_rounds").max(1) as usize,
            "drape.py" => 0,
            x => return Err(Error::msg(format!("drape: finish '{x}' is not 'joint' or 'drape.py'"))),
        };
    } else if !b52 {
        o.finish_tail = a.int("finish_rounds").max(1) as usize;
    }
    let tuning = a.raw("settle_tuning");
    if !tuning.is_null() {
        let t = tuning.as_object().ok_or_else(|| Error::msg("drape: settle_tuning must be an object"))?;
        for (k, v) in t {
            let x = v.as_f64().ok_or_else(|| Error::msg(format!("drape: settle_tuning.{k} must be a number")))?.max(0.0);
            match k.as_str() {
                "contact_frame" => o.settle_contact_frame = x as usize,
                "air_damping" => o.settle_air_damping = x as f32,
                "ramp_frames" => o.damping_ramp_frames = (x as usize).max(1),
                "mu" => o.settle_mu = x as f32,
                "repulse_scale" => o.settle_repulse_scale = x as f32,
                _ => return Err(Error::msg(format!("drape: settle_tuning has no key '{k}' (contact_frame, air_damping, ramp_frames, mu, repulse_scale)"))),
            }
        }
    }
    let r = run_job(&job, &o).map_err(Error::msg)?;
    let out = match a.opt_str("output_npz") {
        Some(p) => ctx.path(&p),
        None => PathBuf::from(job["output"].as_str().ok_or_else(|| Error::msg("drape: the job has no 'output' and output_npz is not set"))?),
    };
    let rep_path = match a.opt_str("report_json") {
        Some(p) => ctx.path(&p),
        None => PathBuf::from(job["report"].as_str().ok_or_else(|| Error::msg("drape: the job has no 'report' and report_json is not set"))?),
    };
    let bytes = npz::write(&out, &r.arrays).map_err(Error::msg)?;
    std::fs::write(&rep_path, serde_json::to_string_pretty(&r.report).unwrap_or_default()).map_err(|e| Error::msg(format!("drape: cannot write '{}': {e}", rep_path.display())))?;
    let mut added = vec![];
    if a.bool("add_objects") {
        for (gid, _, _, pos, tris, mob) in &r.garments {
            let p: Vec<glam::Vec3> = pos.iter().map(|q| glam::Vec3::new(q[0] as f32, q[1] as f32, q[2] as f32)).collect();
            let idx: Vec<u32> = tris.iter().flat_map(|t| [t[0] as u32, t[1] as u32, t[2] as u32]).collect();
            let mut md = MeshData::from_positions(&p, idx);
            md.set_attr(hcsmith_core::mesh::Attribute::new("_MOBILITY", 1, mob.iter().map(|&m| m as f32).collect()));
            ctx.scene.add_object(gid, &[md])?;
            added.push(gid.clone());
        }
    }
    let garments: Vec<Value> = r
        .report["garments"]
        .as_object()
        .map(|m| {
            m.iter()
                .map(|(k, g)| {
                    let conv = g["convergence"].as_array();
                    let last = conv.and_then(|c| c.last()).cloned().unwrap_or(Value::Null);
                    json!({"garment": k, "simulated": g["simulated"], "vertices": g["vertices"], "settled": g["settled"], "settled_frame": g["settledFrame"], "frames": g["frames"], "rest": g["restShape"],
                        "last_step_max_m": last["maxStepM"], "last_step_p95_m": last["p95StepM"], "max_displacement_m": g["maxDisplacementM"],
                        "strain_after": g["metricFinish"]["strainAfter"], "pre_clearance": g["preClearance"], "post_clearance": g["postClearance"],
                        "check": r.check[k]})
                })
                .collect()
        })
        .unwrap_or_default();
    Ok(json!({"job": job_path.display().to_string(), "exact": exact, "threads": threads, "output_npz": out.display().to_string(), "npz_bytes": bytes,
        "report_json": rep_path.display().to_string(), "garments": garments, "objects_added": added, "time_s": r.report["timeS"],
        "ms_total": t0.elapsed().as_secs_f64() * 1000.0,
        "self_check": {"finite": r.check.as_object().map(|m| m.values().all(|c| c["finite"].as_bool() == Some(true))).unwrap_or(true), "arrays_written": r.arrays.len()}}))
}

/// User + system CPU time of this process in seconds (Linux `/proc/self/stat`, 100 ticks per
/// second); `null` on other systems.
fn process_cpu_s() -> Option<f64> {
    let st = std::fs::read_to_string("/proc/self/stat").ok()?;
    let rest = &st[st.rfind(')')? + 2..];
    let f: Vec<&str> = rest.split_whitespace().collect();
    let ut: f64 = f.get(11)?.parse().ok()?;
    let stt: f64 = f.get(12)?.parse().ok()?;
    Some((ut + stt) / 100.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    type Case = (Surface, Vec<D3>, Vec<[f64; 2]>, Vec<[usize; 3]>);

    /// A flat body plane (y = 0, normal +Y) and a 7x7 cloth grid 2 mm above it, stretched 10% along X.
    fn plane_and_grid() -> Case {
        let body = Surface::new(&[[-1.0, 0.0, -1.0], [-1.0, 0.0, 1.0], [1.0, 0.0, 1.0], [1.0, 0.0, -1.0]], vec![[0, 1, 2], [0, 2, 3]]);
        let (n, h) = (7usize, 0.02f64);
        let mut pos = vec![];
        let mut uv = vec![];
        for j in 0..n {
            for i in 0..n {
                let (u, w) = (i as f64 * h, j as f64 * h);
                uv.push([u, w]);
                pos.push([u * 1.1, 0.002 + 0.001 * ((i + j) % 2) as f64, w]);
            }
        }
        let mut faces = vec![];
        for j in 0..n - 1 {
            for i in 0..n - 1 {
                let a = j * n + i;
                faces.push([a, a + 1, a + n + 1]);
                faces.push([a, a + n + 1, a + n]);
            }
        }
        (body, pos, uv, faces)
    }

    #[test]
    fn joint_finish_ends_on_projection_inside_the_tolerance() {
        let (body, pos, uv, faces) = plane_and_grid();
        let inverse: Vec<usize> = (0..pos.len()).collect();
        let pins = vec![0.0; pos.len()];
        let margin = 0.004;
        let (v, rep) = metric_finish(&pos, &inverse, &uv, &faces, &pins, &body, margin, 240, 2, Some((50, 0.0002)));
        let joint = &rep["joint"];
        assert_eq!(joint["converged"], json!(true), "{joint}");
        assert!(joint["lastMaxPushM"].as_f64().unwrap() < 0.0002);
        // the last push is smaller than the tolerance: no vertex is more than the tolerance inside the margin
        for p in &v {
            assert!(p[1] > margin - 0.0002 - 1e-9, "{p:?}");
        }
        let (b, a) = (rep["strainBefore"]["max"].as_f64().unwrap(), rep["strainAfter"]["max"].as_f64().unwrap());
        assert!(b > 1.09 && a < 1.01, "strain max before {b} after {a}");
    }

    #[test]
    fn drape_py_finish_ends_with_a_push() {
        let (body, pos, uv, faces) = plane_and_grid();
        let inverse: Vec<usize> = (0..pos.len()).collect();
        let pins = vec![0.0; pos.len()];
        let (v, rep) = metric_finish(&pos, &inverse, &uv, &faces, &pins, &body, 0.004, 240, 2, None);
        assert!(rep["joint"].is_null());
        for p in &v {
            assert!(p[1] >= 0.004 - 1e-6, "{p:?}");
        }
    }

    #[test]
    fn option_sets() {
        let old = DrapeOptions::blender52(true, Some(32), 4, 4);
        assert!(!old.rest_pattern && !old.settle && old.finish_tail == 0 && old.settle_contact_frame == 0);
        assert_eq!(old.settle_air_damping, 2.0);
        let new = DrapeOptions::fixed(false, 4);
        assert!(new.rest_pattern && new.settle && new.finish_tail > 0);
        assert!(new.settle_contact_frame >= 9 && new.max_frames >= 120);
    }
}
