//! Port of the Blender 5.2 PLY exporter (`io/ply/exporter`): `load_plydata`, the header and
//! the ASCII and binary little endian writers.

use crate::axis::mat3_from_axis_conversion;
use crate::fmtf::shortest;
use crate::obj_export::{kill_double_tris, BLENDER_VERSION_STRING};
use hcsmith_core::topomesh::{linearrgb_to_srgb_simd, srgb_to_linearrgb, AttrDomain, AttrType, Domain, NgonMethod, QuadMethod, TopoMesh};
use std::collections::HashMap;
use std::path::Path;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ColorMode {
    None,
    Srgb,
    Linear,
}

#[derive(Clone, Debug)]
pub struct PlyExportOptions {
    pub forward_axis: i32,
    pub up_axis: i32,
    pub global_scale: f32,
    pub export_uv: bool,
    pub export_normals: bool,
    pub export_colors: ColorMode,
    pub export_attributes: bool,
    pub export_triangulated_mesh: bool,
    pub ascii_format: bool,
}

impl Default for PlyExportOptions {
    fn default() -> Self {
        PlyExportOptions { forward_axis: 1, up_axis: 2, global_scale: 1.0, export_uv: true, export_normals: false, export_colors: ColorMode::Srgb, export_attributes: true, export_triangulated_mesh: false, ascii_format: false }
    }
}

pub struct PlyExportObject {
    pub mesh: TopoMesh,
    /// `object_to_world` as `m[col][row]`.
    pub matrix: [[f32; 4]; 4],
}

#[derive(Default)]
struct PlyOut {
    vertices: Vec<[f32; 3]>,
    vertex_normals: Vec<[f32; 3]>,
    vertex_colors: Vec<[f32; 4]>,
    custom: Vec<(String, Vec<f32>)>,
    edges: Vec<(i32, i32)>,
    face_vertices: Vec<u32>,
    face_sizes: Vec<u32>,
    uvs: Vec<[f32; 2]>,
}

type M3 = [[f32; 3]; 3];

fn invert_m3(m: &M3) -> M3 {
    let (m00, m01, m02) = (m[0][0], m[0][1], m[0][2]);
    let (m10, m11, m12) = (m[1][0], m[1][1], m[1][2]);
    let (m20, m21, m22) = (m[2][0], m[2][1], m[2][2]);
    let mut r = [
        [m11 * m22 - m12 * m21, -m01 * m22 + m02 * m21, m01 * m12 - m02 * m11],
        [-m10 * m22 + m12 * m20, m00 * m22 - m02 * m20, -m00 * m12 + m02 * m10],
        [m10 * m21 - m11 * m20, -m00 * m21 + m01 * m20, m00 * m11 - m01 * m10],
    ];
    let det = crate::bmath::determinant_m3(m);
    if det != 0.0 {
        let d = 1.0 / det;
        for a in 0..3 {
            for b in 0..3 {
                r[a][b] *= d;
            }
        }
    }
    r
}

fn find_or_add<'a>(name: &str, size: usize, offset: usize, attrs: &'a mut Vec<(String, Vec<f32>)>) -> &'a mut [f32] {
    let i = match attrs.iter().position(|(n, _)| n == name) {
        Some(i) => {
            // Blender asserts `data.size() == vertex_offset`; here a short array gets zero fill.
            let d = &mut attrs[i].1;
            d.resize(offset + size, 0.0);
            i
        }
        None => {
            attrs.push((name.to_string(), vec![0.0; offset + size]));
            attrs.len() - 1
        }
    };
    &mut attrs[i].1[offset..offset + size]
}

/// `color::decode(ColorGeometry4b)`: the sRGB byte table for RGB, a / 255 for alpha.
fn decode_byte_color(c: [u32; 4]) -> [f32; 4] {
    let t = |b: u32| srgb_to_linearrgb(b as f32 * (1.0 / 255.0));
    [t(c[0]), t(c[1]), t(c[2]), c[3] as f32 * (1.0 / 255.0)]
}

fn load_custom_attributes(me: &TopoMesh, ply_to_vertex: &[usize], offset: usize, attrs: &mut Vec<(String, Vec<f32>)>, warnings: &mut Vec<String>) {
    let color_name = me.color_layers.first().map(|l| l.name.as_str()).unwrap_or("");
    let uv_name = me.uv_layers.first().map(|l| l.name.as_str()).unwrap_or("");
    let size = ply_to_vertex.len();
    let skip = |n: &str| n.starts_with('.') || n == "position" || n == color_name || n == uv_name;
    for a in &me.attrs {
        if a.domain != AttrDomain::Point || skip(&a.name) || a.data.is_empty() {
            continue;
        }
        let k = a.data_type.comps();
        let get = |v: usize, c: usize| a.data[v * k + c];
        let fl = |x: u32| f32::from_bits(x);
        let mut put = |suffix: &str, f: &dyn Fn(usize) -> f32| {
            let name = format!("{}{}", a.name, suffix);
            let dst = find_or_add(&name, size, offset, attrs);
            for (i, &v) in ply_to_vertex.iter().enumerate() {
                dst[i] = f(v);
            }
        };
        match a.data_type {
            AttrType::Float => put("", &|v| fl(get(v, 0))),
            AttrType::Int8 => put("", &|v| get(v, 0) as i8 as f32),
            AttrType::Int => put("", &|v| get(v, 0) as i32 as f32),
            AttrType::Bool => put("", &|v| if get(v, 0) != 0 { 1.0 } else { 0.0 }),
            AttrType::Int2 => {
                put("_x", &|v| get(v, 0) as i32 as f32);
                put("_y", &|v| get(v, 1) as i32 as f32);
            }
            AttrType::Float2 => {
                put("_x", &|v| fl(get(v, 0)));
                put("_y", &|v| fl(get(v, 1)));
            }
            AttrType::FloatVector => {
                put("_x", &|v| fl(get(v, 0)));
                put("_y", &|v| fl(get(v, 1)));
                put("_z", &|v| fl(get(v, 2)));
            }
            AttrType::ByteColor => {
                for (c, s) in ["_r", "_g", "_b", "_a"].iter().enumerate() {
                    put(s, &|v| decode_byte_color([get(v, 0), get(v, 1), get(v, 2), get(v, 3)])[c]);
                }
            }
            AttrType::FloatColor => {
                for (c, s) in ["_r", "_g", "_b", "_a"].iter().enumerate() {
                    put(s, &|v| fl(get(v, c)));
                }
            }
            AttrType::Quaternion => {
                // math::Quaternion is (w, x, y, z); the PLY names are _x, _y, _z, _w.
                put("_x", &|v| fl(get(v, 1)));
                put("_y", &|v| fl(get(v, 2)));
                put("_z", &|v| fl(get(v, 3)));
                put("_w", &|v| fl(get(v, 0)));
            }
            AttrType::Float4x4 => warnings.push(format!("PLY export: attribute {:?} (FLOAT4X4) is not supported", a.name)),
        }
    }
    // Point color attributes that are not the active one.
    for l in me.color_layers.iter().skip(1) {
        if l.domain != Domain::Point || skip(&l.name) {
            continue;
        }
        for (c, s) in ["_r", "_g", "_b", "_a"].iter().enumerate() {
            let name = format!("{}{}", l.name, s);
            let dst = find_or_add(&name, size, offset, attrs);
            for (i, &v) in ply_to_vertex.iter().enumerate() {
                dst[i] = l.data[v][c];
            }
        }
    }
}

/// Point colors of the active color attribute (`lookup_or_default<ColorGeometry4f>(name, Point)`).
fn point_colors(me: &TopoMesh) -> Option<Vec<[f32; 4]>> {
    let l = me.color_layers.first()?;
    match l.domain {
        Domain::Point => Some(l.data.clone()),
        Domain::Corner => {
            let nv = me.verts_len();
            let mut sum = vec![[0f32; 4]; nv];
            let mut w = vec![0f32; nv];
            for (c, &v) in me.corner_verts.iter().enumerate() {
                for k in 0..4 {
                    sum[v as usize][k] += l.data[c][k] * 1.0;
                }
                w[v as usize] += 1.0;
            }
            for v in 0..nv {
                if w[v] > 0.0 {
                    let inv = 1.0 / w[v];
                    for k in 0..4 {
                        sum[v][k] *= inv;
                    }
                }
            }
            Some(sum)
        }
    }
}

fn load_plydata(objs: &[PlyExportObject], opt: &PlyExportOptions, warnings: &mut Vec<String>) -> PlyOut {
    let mut d = PlyOut::default();
    let mut voff = 0usize;
    for ob in objs {
        let mut me = ob.mesh.clone();
        let force = (0..me.faces_len()).any(|f| me.face(f).len() > 255);
        if opt.export_triangulated_mesh || force {
            // do_triangulation: BM_mesh_triangulate(bm, 0 (quad BEAUTY), 3 (ngon: ear clip),
            // 4 or 255, ...).
            let min = if opt.export_triangulated_mesh { 4 } else { 255 };
            let sizes: Vec<usize> = (0..me.faces_len()).map(|f| me.face(f).len()).collect();
            let sel: Vec<bool> = sizes.iter().map(|&s| s >= min).collect();
            me.triangulate_bmesh(Some(&sel), QuadMethod::Beauty, NgonMethod::EarClip);
            // Faces that stay as they are do not take part in the double triangle test, but
            // old triangles do.
            let sizes_eff: Vec<usize> = sizes.iter().map(|&s| if s >= min || s == 3 { s } else { 0 }).collect();
            kill_double_tris(&mut me, &sizes_eff);
        }
        // generate_vertex_map
        let nv = me.verts_len();
        let nc = me.corners_len();
        let uv_layer = if opt.export_uv { me.uv_layers.first().filter(|l| !l.data.is_empty()) } else { None };
        let mut vertex_to_ply = vec![-1i64; nv];
        let mut loop_to_ply = vec![-1i64; nc];
        let mut ply_to_vertex: Vec<usize> = Vec::new();
        let mut uvs: Vec<[f32; 2]> = Vec::new();
        match uv_layer {
            None => {
                ply_to_vertex = (0..nv).collect();
                for v in 0..nv {
                    vertex_to_ply[v] = v as i64;
                }
                for c in 0..nc {
                    loop_to_ply[c] = me.corner_verts[c] as i64;
                }
            }
            Some(l) => {
                let mut map: HashMap<(u32, u32, u32), i64> = HashMap::new();
                for c in 0..nc {
                    let v = me.corner_verts[c];
                    let uv = l.data[c];
                    let n = map.len() as i64;
                    let pi = *map.entry((uv[0].to_bits(), uv[1].to_bits(), v)).or_insert(n);
                    vertex_to_ply[v as usize] = pi;
                    loop_to_ply[c] = pi;
                    while uvs.len() as i64 <= pi {
                        uvs.push(uv);
                        ply_to_vertex.push(v as usize);
                    }
                }
                for v in 0..nv {
                    if vertex_to_ply[v] != -1 {
                        continue;
                    }
                    vertex_to_ply[v] = uvs.len() as i64;
                    uvs.push([0.0, 0.0]);
                    ply_to_vertex.push(v);
                }
            }
        }
        // set_world_axes_transform
        let axes = mat3_from_axis_conversion(opt.forward_axis, opt.up_axis, 1, 2);
        let b = ob.matrix;
        let mut w = [[0f32; 4]; 4];
        for c in 0..3 {
            for r in 0..3 {
                w[c][r] = b[c][0] * axes[0][r] + b[c][1] * axes[1][r] + b[c][2] * axes[2][r];
            }
        }
        for r in 0..3 {
            w[3][r] = axes[0][r] * b[3][0] + axes[1][r] * b[3][1] + axes[2][r] * b[3][2];
        }
        w[3][3] = b[3][3];
        let nm3: M3 = [[w[0][0], w[0][1], w[0][2]], [w[1][0], w[1][1], w[1][2]], [w[2][0], w[2][1], w[2][2]]];
        let inv = invert_m3(&nm3);
        let nt: M3 = [[inv[0][0], inv[1][0], inv[2][0]], [inv[0][1], inv[1][1], inv[2][1]], [inv[0][2], inv[1][2], inv[2][2]]];
        // faces
        for c in 0..nc {
            d.face_vertices.push((loop_to_ply[c] + voff as i64) as u32);
        }
        for f in 0..me.faces_len() {
            d.face_sizes.push(me.face(f).len() as u32);
        }
        // vertices
        let s = opt.global_scale;
        for &v in &ply_to_vertex {
            let p = me.positions[v];
            let x = p[0] * w[0][0] + p[1] * w[1][0] + w[2][0] * p[2] + w[3][0];
            let y = p[0] * w[0][1] + p[1] * w[1][1] + w[2][1] * p[2] + w[3][1];
            let z = p[0] * w[0][2] + p[1] * w[1][2] + w[2][2] * p[2] + w[3][2];
            d.vertices.push([x * s, y * s, z * s]);
        }
        if uv_layer.is_some() {
            d.uvs.extend(uvs.iter().copied());
        }
        if opt.export_normals {
            let vn = me.vertex_normals_blender();
            for &v in &ply_to_vertex {
                let n = vn[v];
                let r = [
                    nt[0][0] * n[0] + nt[1][0] * n[1] + nt[2][0] * n[2],
                    nt[0][1] * n[0] + nt[1][1] * n[1] + nt[2][1] * n[2],
                    nt[0][2] * n[0] + nt[1][2] * n[1] + nt[2][2] * n[2],
                ];
                let dd = r[0] * r[0] + r[1] * r[1] + r[2] * r[2];
                let out = if dd > 1.0e-35 {
                    let l = dd.sqrt();
                    let f = 1.0 / l;
                    [r[0] * f, r[1] * f, r[2] * f]
                } else {
                    [0.0; 3]
                };
                d.vertex_normals.push(out);
            }
        }
        if opt.export_colors != ColorMode::None {
            if let Some(cols) = point_colors(&me) {
                if d.vertex_colors.len() != voff {
                    d.vertex_colors.resize(voff, [0.0; 4]);
                }
                for &v in &ply_to_vertex {
                    let mut c = cols[v];
                    if opt.export_colors == ColorMode::Srgb {
                        c = [linearrgb_to_srgb_simd(c[0]), linearrgb_to_srgb_simd(c[1]), linearrgb_to_srgb_simd(c[2]), c[3]];
                    }
                    d.vertex_colors.push(c);
                }
            }
        }
        if opt.export_attributes {
            load_custom_attributes(&me, &ply_to_vertex, voff, &mut d.custom, warnings);
        }
        // loose edges
        let mut used = vec![false; me.edges.len()];
        for &e in &me.corner_edges {
            if (e as usize) < used.len() {
                used[e as usize] = true;
            }
        }
        for (i, e) in me.edges.iter().enumerate() {
            if !used[i] {
                d.edges.push((vertex_to_ply[e[0] as usize] as i32, vertex_to_ply[e[1] as usize] as i32));
            }
        }
        voff = d.vertices.len();
    }
    if !d.vertex_colors.is_empty() {
        d.vertex_colors.resize(voff, [0.0; 4]);
    }
    for (_, a) in d.custom.iter_mut() {
        a.resize(voff, 0.0);
    }
    d
}

/// `exporter_main`: write the PLY file.
pub fn export_ply(path: &Path, objs: &[PlyExportObject], opt: &PlyExportOptions) -> Result<Vec<String>, String> {
    let mut warnings = Vec::new();
    let d = load_plydata(objs, opt, &mut warnings);
    let mut o: Vec<u8> = Vec::new();
    let s = |o: &mut Vec<u8>, t: &str| o.extend_from_slice(t.as_bytes());
    s(&mut o, "ply\n");
    s(&mut o, &format!("format {} 1.0\n", if opt.ascii_format { "ascii" } else { "binary_little_endian" }));
    s(&mut o, &format!("comment Created in Blender version {BLENDER_VERSION_STRING}\n"));
    s(&mut o, &format!("element vertex {}\n", d.vertices.len() as i32));
    for n in ["x", "y", "z"] {
        s(&mut o, &format!("property float {n}\n"));
    }
    if !d.vertex_normals.is_empty() {
        for n in ["nx", "ny", "nz"] {
            s(&mut o, &format!("property float {n}\n"));
        }
    }
    if !d.vertex_colors.is_empty() {
        for n in ["red", "green", "blue", "alpha"] {
            s(&mut o, &format!("property uchar {n}\n"));
        }
    }
    if !d.uvs.is_empty() {
        s(&mut o, "property float s\nproperty float t\n");
    }
    for (n, _) in &d.custom {
        s(&mut o, &format!("property float {n}\n"));
    }
    if !d.face_sizes.is_empty() {
        s(&mut o, &format!("element face {}\n", d.face_sizes.len() as i32));
        s(&mut o, "property list uchar uint vertex_indices\n");
    }
    if !d.edges.is_empty() {
        s(&mut o, &format!("element edge {}\n", d.edges.len() as i32));
        s(&mut o, "property int vertex1\nproperty int vertex2\n");
    }
    s(&mut o, "end_header\n");
    let ascii = opt.ascii_format;
    let f32b = |o: &mut Vec<u8>, v: f32| o.extend_from_slice(&v.to_le_bytes());
    for i in 0..d.vertices.len() {
        let p = d.vertices[i];
        if ascii {
            s(&mut o, &format!("{} {} {}", shortest(p[0]), shortest(p[1]), shortest(p[2])));
        } else {
            p.iter().for_each(|&x| f32b(&mut o, x));
        }
        if !d.vertex_normals.is_empty() {
            let n = d.vertex_normals[i];
            if ascii {
                s(&mut o, &format!(" {} {} {}", shortest(n[0]), shortest(n[1]), shortest(n[2])));
            } else {
                n.iter().for_each(|&x| f32b(&mut o, x));
            }
        }
        if !d.vertex_colors.is_empty() {
            let c = d.vertex_colors[i];
            // math::clamp(color, 0, 1) * 255, then uchar() (truncation).
            let b: Vec<u8> = c.iter().map(|&x| (x.clamp(0.0, 1.0) * 255.0) as u8).collect();
            if ascii {
                s(&mut o, &format!(" {} {} {} {}", b[0], b[1], b[2], b[3]));
            } else {
                o.extend_from_slice(&b);
            }
        }
        if !d.uvs.is_empty() {
            // Blender adds UVs only for objects with a UV map; the other rows read past them.
            let uv = d.uvs.get(i).copied().unwrap_or([0.0, 0.0]);
            if ascii {
                s(&mut o, &format!(" {} {}", shortest(uv[0]), shortest(uv[1])));
            } else {
                uv.iter().for_each(|&x| f32b(&mut o, x));
            }
        }
        for (_, a) in &d.custom {
            if ascii {
                s(&mut o, &format!(" {}", shortest(a[i])));
            } else {
                f32b(&mut o, a[i]);
            }
        }
        if ascii {
            s(&mut o, "\n");
        }
    }
    let mut k = 0usize;
    for &n in &d.face_sizes {
        let idx = &d.face_vertices[k..k + n as usize];
        k += n as usize;
        if ascii {
            s(&mut o, &format!("{}", n as u8 as i8 as i32));
            for v in idx {
                s(&mut o, &format!(" {v}"));
            }
            s(&mut o, "\n");
        } else {
            o.push(n as u8);
            for v in idx {
                o.extend_from_slice(&v.to_le_bytes());
            }
        }
    }
    for &(a, b) in &d.edges {
        if ascii {
            s(&mut o, &format!("{a} {b}\n"));
        } else {
            o.extend_from_slice(&a.to_le_bytes());
            o.extend_from_slice(&b.to_le_bytes());
        }
    }
    std::fs::write(path, &o).map_err(|e| format!("PLY Export: Cannot open file '{}': {e}", path.display()))?;
    Ok(warnings)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ply_import::{import_ply, PlyImportOptions};

    #[test]
    fn ascii_and_binary_round_trip() {
        let verts = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.25], [0.0, 1.0, 0.0], [2.0, 0.5, 0.0]];
        let me = TopoMesh::from_pydata("quad", &verts, &[], &[vec![0, 1, 2, 3], vec![1, 4, 2]]).unwrap();
        let ident = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]];
        let objs = [PlyExportObject { mesh: me, matrix: ident }];
        let dir = std::env::temp_dir().join(format!("hcsmith_ply_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for ascii in [true, false] {
            let p = dir.join(if ascii { "a.ply" } else { "b.ply" });
            let opt = PlyExportOptions { ascii_format: ascii, export_normals: true, ..Default::default() };
            export_ply(&p, &objs, &opt).unwrap();
            let text = std::fs::read(&p).unwrap();
            let head = String::from_utf8_lossy(&text[..text.windows(10).position(|w| w == b"end_header").unwrap()]).to_string();
            assert!(head.starts_with(&format!("ply\nformat {} 1.0\ncomment Created in Blender version {BLENDER_VERSION_STRING}\nelement vertex 5\n", if ascii { "ascii" } else { "binary_little_endian" })));
            assert!(head.contains("property float nx\n") && head.contains("element face 2\nproperty list uchar uint vertex_indices\n"));
            let r = import_ply(&p, &PlyImportOptions::default()).unwrap();
            assert_eq!(r.mesh.positions.len(), 5);
            assert_eq!(r.mesh.faces_len(), 2);
            assert_eq!(r.mesh.face_verts(0), vec![0, 1, 2, 3]);
            for (a, b) in r.mesh.positions.iter().zip(verts.iter()) {
                assert_eq!(a, b);
            }
        }
        std::fs::remove_dir_all(&dir).ok();
    }
}
