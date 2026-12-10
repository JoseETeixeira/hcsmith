//! OBJ import: port of Blender 5.2 `source/blender/io/wavefront_obj/importer`
//! (`obj_import_file_reader.cc`, `obj_import_mesh.cc`, `importer_mesh_utils.cc`,
//! `obj_importer.cc`) and the MTL reader.
//!
//! The result has the vertex, edge, face and corner order of the Blender importer. NURBS curves
//! (`cstype`, `curv`) are read but not made into objects (hcsmith has no curve objects).

use crate::axis;
use crate::mtl::{MtlMaterial, parse_mtl_file};
use crate::textparse::*;
use crate::validate::mesh_validate;
use hcsmith_core::delaunay::{CDT_CONSTRAINTS_VALID_BMESH_WITH_HOLES, CdtInput, delaunay_2d_calc};
use hcsmith_core::polyfill::ortho_basis_v3v3_v3;
use crate::color::srgb_to_linearrgb_simd;
use hcsmith_core::topomesh::{ColorLayer, Domain, TopoMesh, UvLayer, normal_poly, normal_quad, normal_tri_math, srgb_to_linearrgb};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

/// `OBJImportParams` (the options of `bpy.ops.wm.obj_import`).
#[derive(Clone, Debug)]
pub struct ObjImportOptions {
    pub clamp_size: f32,
    pub global_scale: f32,
    pub forward_axis: i32,
    pub up_axis: i32,
    pub collection_separator: Option<u8>,
    pub use_split_objects: bool,
    pub use_split_groups: bool,
    pub import_vertex_groups: bool,
    pub validate_meshes: bool,
}

impl Default for ObjImportOptions {
    fn default() -> Self {
        ObjImportOptions {
            clamp_size: 0.0,
            global_scale: 1.0,
            forward_axis: 5,
            up_axis: 1,
            collection_separator: None,
            use_split_objects: true,
            use_split_groups: false,
            import_vertex_groups: false,
            validate_meshes: true,
        }
    }
}

#[derive(Default)]
struct GlobalVertices {
    vertices: Vec<[f32; 3]>,
    uv_vertices: Vec<[f32; 2]>,
    vert_normals: Vec<[f32; 3]>,
    vertex_colors: Vec<[f32; 3]>,
    vertex_weights: Vec<f32>,
    mrgb_block: Vec<[f32; 3]>,
}

impl GlobalVertices {
    fn set_vertex_color(&mut self, index: usize, color: [f32; 3]) {
        if index >= self.vertex_colors.len() {
            self.vertex_colors.resize(index + 1, [-1.0; 3]);
        }
        self.vertex_colors[index] = color;
    }
    fn set_vertex_weight(&mut self, index: usize, w: f32) {
        if index >= self.vertex_weights.len() {
            self.vertex_weights.resize(index + 1, 1.0);
        }
        self.vertex_weights[index] = w;
    }
    fn has_vertex_color(&self, index: usize) -> bool {
        index < self.vertex_colors.len() && self.vertex_colors[index][0] >= 0.0
    }
    fn flush_mrgb_block(&mut self) {
        if self.mrgb_block.is_empty() {
            return;
        }
        let mut start = 0;
        if self.mrgb_block.len() <= self.vertices.len() {
            start = self.vertices.len() - self.mrgb_block.len();
        }
        if start == 0 {
            self.vertex_colors = std::mem::take(&mut self.mrgb_block);
        } else {
            self.vertex_colors.resize(start, [-1.0; 3]);
            self.vertex_colors.extend_from_slice(&self.mrgb_block);
        }
        self.mrgb_block.clear();
    }
}

#[derive(Clone, Copy, Default)]
struct FaceCorner {
    vert_index: i32,
    uv_vert_index: i32,
    vertex_normal_index: i32,
}

#[derive(Clone, Copy)]
struct FaceElem {
    vertex_group_index: i32,
    material_index: i32,
    shaded_smooth: bool,
    start_index: usize,
    corner_count: usize,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum GeomType {
    Mesh,
    Curve,
}

/// Insertion-ordered set of global vertex indices with min and max (Blender `Set<int>` is only
/// used for `contains` and the count).
struct Geometry {
    geom_type: GeomType,
    name: String,
    group_indices: HashMap<String, i32>,
    group_order: Vec<String>,
    material_indices: HashMap<String, i32>,
    material_order: Vec<String>,
    vertex_index_min: i32,
    vertex_index_max: i32,
    vertices: HashSet<i32>,
    edges: Vec<[i32; 2]>,
    face_corners: Vec<FaceCorner>,
    face_elements: Vec<FaceElem>,
    has_invalid_faces: bool,
    has_vertex_groups: bool,
    total_corner: usize,
}

impl Geometry {
    fn new(geom_type: GeomType, name: &str) -> Geometry {
        Geometry {
            geom_type,
            name: if name.is_empty() { "New object".to_string() } else { name.to_string() },
            group_indices: HashMap::new(),
            group_order: Vec::new(),
            material_indices: HashMap::new(),
            material_order: Vec::new(),
            vertex_index_min: i32::MAX,
            vertex_index_max: -1,
            vertices: HashSet::new(),
            edges: Vec::new(),
            face_corners: Vec::new(),
            face_elements: Vec::new(),
            has_invalid_faces: false,
            has_vertex_groups: false,
            total_corner: 0,
        }
    }
    fn track_vertex_index(&mut self, index: i32) {
        self.vertices.insert(index);
        self.vertex_index_min = self.vertex_index_min.min(index);
        self.vertex_index_max = self.vertex_index_max.max(index);
    }
    fn track_all_vertices(&mut self, count: i32) {
        for i in 0..count {
            self.vertices.insert(i);
        }
        self.vertex_index_min = 0;
        self.vertex_index_max = count - 1;
    }
}

/// `create_geometry`: a new geometry, or the previous one (renamed or turned into a curve).
fn create_geometry(all: &mut Vec<Geometry>, cur: Option<usize>, new_type: GeomType, name: &str) -> usize {
    if let Some(ci) = cur {
        let prev = &mut all[ci];
        if prev.geom_type == GeomType::Mesh {
            if !prev.face_elements.is_empty() || !prev.edges.is_empty() {
                all.push(Geometry::new(new_type, name));
                return all.len() - 1;
            }
            if new_type == GeomType::Mesh {
                prev.name = name.to_string();
                return ci;
            }
            prev.geom_type = GeomType::Curve;
            return ci;
        }
    }
    all.push(Geometry::new(new_type, name));
    all.len() - 1
}

fn srgb3_to_linear(c: [f32; 3]) -> [f32; 3] {
    [srgb_to_linearrgb_simd(c[0]), srgb_to_linearrgb_simd(c[1]), srgb_to_linearrgb_simd(c[2])]
}

/// `srgb_to_linearrgb_uchar4`: the byte table of Blender (`BLI_color_from_srgb_table`).
fn srgb_uchar_to_linear(v: u8) -> f32 {
    srgb_to_linearrgb(v as f32 * (1.0 / 255.0))
}

fn geom_add_vertex(s: &[u8], p: usize, end: usize, gv: &mut GlobalVertices) {
    gv.flush_mrgb_block();
    let mut vert = [0f32; 3];
    let p = parse_floats(s, p, end, 0.0, &mut vert, false);
    gv.vertices.push(vert);
    if p < end {
        let mut srgb = [0f32; 3];
        parse_floats(s, p, end, -1.0, &mut srgb, false);
        if srgb[0] >= 0.0 && srgb[1] >= 0.0 && srgb[2] >= 0.0 {
            let lin = srgb3_to_linear(srgb);
            let n = gv.vertices.len() - 1;
            gv.set_vertex_color(n, lin);
        } else if srgb[0] > 0.0 {
            let n = gv.vertices.len() - 1;
            gv.set_vertex_weight(n, srgb[0]);
        }
    }
}

fn geom_add_mrgb_colors(s: &[u8], p: usize, end: usize, gv: &mut GlobalVertices) {
    let mut p = drop_whitespace(s, p, end);
    while p + 8 <= end {
        let txt = &s[p..p + 8];
        // std::from_chars(p, p + 8, value, 16): parses a hex prefix; no digits is an error.
        let mut value: u32 = 0;
        let mut nd = 0;
        for &c in txt {
            let d = match c {
                b'0'..=b'9' => c - b'0',
                b'a'..=b'f' => c - b'a' + 10,
                b'A'..=b'F' => c - b'A' + 10,
                _ => break,
            };
            value = value * 16 + d as u32;
            nd += 1;
        }
        if nd == 0 {
            return;
        }
        let r = ((value >> 16) & 0xFF) as u8;
        let g = ((value >> 8) & 0xFF) as u8;
        let b = (value & 0xFF) as u8;
        gv.mrgb_block.push([srgb_uchar_to_linear(r), srgb_uchar_to_linear(g), srgb_uchar_to_linear(b)]);
        p += 8;
    }
}

/// `normalize_v3` (float, length check in double like Blender).
fn normalize_v3(v: [f32; 3]) -> [f32; 3] {
    hcsmith_core::topomesh::normalize3(v)
}

fn geom_add_vertex_normal(s: &[u8], p: usize, end: usize, gv: &mut GlobalVertices) {
    let mut n = [0f32; 3];
    parse_floats(s, p, end, 0.0, &mut n, false);
    gv.vert_normals.push(normalize_v3(n));
}

fn geom_add_uv_vertex(s: &[u8], p: usize, end: usize, gv: &mut GlobalVertices) {
    let mut uv = [0f32; 2];
    parse_floats(s, p, end, 0.0, &mut uv, false);
    gv.uv_vertices.push(uv);
}

/// `parse_vertex_index`: index made non-negative and zero-based, or `i32::MAX`.
fn parse_vertex_index(s: &[u8], p: usize, end: usize, n_elems: usize) -> (usize, i32) {
    let (p, mut r) = parse_int(s, p, end, i32::MAX, false);
    if r != i32::MAX {
        let ri = r as i64 + if r < 0 { n_elems as i64 } else { -1 };
        if ri < 0 || ri >= n_elems as i64 {
            r = i32::MAX;
        } else {
            r = ri as i32;
        }
    }
    (p, r)
}

fn geom_add_polyline(g: &mut Geometry, s: &[u8], p: usize, end: usize, gv: &GlobalVertices) {
    let mut p = drop_whitespace(s, p, end);
    let (q, mut last) = parse_vertex_index(s, p, end, gv.vertices.len());
    p = q;
    if last == i32::MAX {
        return;
    }
    g.track_vertex_index(last);
    while p < end {
        p = drop_non_whitespace(s, p, end);
        p = drop_whitespace(s, p, end);
        let (q, vi) = parse_vertex_index(s, p, end, gv.vertices.len());
        p = q;
        if vi == i32::MAX {
            break;
        }
        g.edges.push([last, vi]);
        g.track_vertex_index(vi);
        last = vi;
    }
}

fn geom_add_polygon(g: &mut Geometry, s: &[u8], p: usize, end: usize, gv: &GlobalVertices, material_index: i32, group_index: i32, shaded_smooth: bool) {
    let mut face = FaceElem { vertex_group_index: -1, material_index, shaded_smooth, start_index: g.face_corners.len(), corner_count: 0 };
    if group_index >= 0 {
        face.vertex_group_index = group_index;
        g.has_vertex_groups = true;
    }
    let orig = g.face_corners.len();
    let mut valid = true;
    let mut p = drop_whitespace(s, p, end);
    while p < end && valid {
        let mut corner = FaceCorner { vert_index: 0, uv_vert_index: -1, vertex_normal_index: -1 };
        let mut got_uv = false;
        let mut got_normal = false;
        let (q, v) = parse_int(s, p, end, i32::MAX, false);
        p = q;
        corner.vert_index = v;
        // `*p == '#'`: p can be at `end` (the byte after the line, never '#' in Blender's buffer
        // unless the next line starts with it).
        if p < end && s[p] == b'#' {
            break;
        }
        valid &= corner.vert_index != i32::MAX;
        if p < end && s[p] == b'/' {
            p += 1;
            if p < end && s[p] != b'/' {
                let (q, v) = parse_int(s, p, end, i32::MAX, false);
                p = q;
                corner.uv_vert_index = v;
                got_uv = v != i32::MAX;
            }
            if p < end && s[p] == b'/' {
                p += 1;
                let (q, v) = parse_int(s, p, end, i32::MAX, false);
                p = q;
                corner.vertex_normal_index = v;
                got_normal = v != i32::MAX;
            }
        }
        let nv = gv.vertices.len() as i64;
        let vi = corner.vert_index as i64 + if corner.vert_index < 0 { nv } else { -1 };
        corner.vert_index = vi as i32;
        if vi < 0 || vi >= nv {
            valid = false;
        } else {
            g.track_vertex_index(corner.vert_index);
        }
        if got_uv && !gv.uv_vertices.is_empty() {
            let n = gv.uv_vertices.len() as i64;
            let u = corner.uv_vert_index as i64 + if corner.uv_vert_index < 0 { n } else { -1 };
            corner.uv_vert_index = u as i32;
            if u < 0 || u >= n {
                valid = false;
            }
        }
        if got_normal && !gv.vert_normals.is_empty() {
            let n = gv.vert_normals.len() as i64;
            let u = corner.vertex_normal_index as i64 + if corner.vertex_normal_index < 0 { n } else { -1 };
            corner.vertex_normal_index = u as i32;
            if u < 0 || u >= n {
                valid = false;
            }
        }
        g.face_corners.push(corner);
        face.corner_count += 1;
        p = drop_non_whitespace(s, p, end);
        p = drop_whitespace(s, p, end);
    }
    if valid {
        g.total_corner += face.corner_count;
        g.face_elements.push(face);
    } else {
        g.face_corners.truncate(orig);
        g.has_invalid_faces = true;
    }
}

fn geom_update_group(rest: &[u8], group: &mut String) {
    let r = String::from_utf8_lossy(rest).to_string();
    if r.contains("off") || r.contains("null") || r.contains("default") {
        group.clear();
        return;
    }
    *group = r;
}

fn geom_update_smooth_group(s: &[u8], p: usize, end: usize, smooth: &mut bool) {
    let p = drop_whitespace(s, p, end);
    let line = &s[p..end];
    if line == b"0" || line.starts_with(b"off") || line.starts_with(b"null") {
        *smooth = false;
        return;
    }
    let (_, v) = parse_int(s, p, end, 0, true);
    *smooth = v != 0;
}

/// `parse_keyword`: keyword followed by a control character or space.
fn parse_keyword(s: &[u8], p: &mut usize, end: usize, kw: &[u8]) -> bool {
    let n = kw.len();
    if end - *p < n + 1 {
        return false;
    }
    if &s[*p..*p + n] != kw {
        return false;
    }
    if s[*p + n] > b' ' {
        return false;
    }
    *p += n + 1;
    true
}

/// `read_next_obj_line`: one line, with backslash line continuations joined by a space.
fn read_next_obj_line<'a>(buf: &'a [u8], pos: &mut usize, line_buffer: &'a mut Vec<u8>) -> (&'a [u8], bool) {
    let start = *pos;
    let end = buf.len();
    let mut ptr = start;
    while ptr < end && buf[ptr] != b'\n' && buf[ptr] != b'\\' {
        ptr += 1;
    }
    if ptr >= end || buf[ptr] == b'\n' {
        *pos = if ptr < end { ptr + 1 } else { ptr };
        return (&buf[start..ptr], false);
    }
    line_buffer.clear();
    line_buffer.extend_from_slice(&buf[start..ptr]);
    while ptr < end {
        let c = buf[ptr];
        ptr += 1;
        if c == b'\\' {
            let mut ahead = ptr;
            while ahead < end && buf[ahead] <= b' ' && buf[ahead] != b'\n' {
                ahead += 1;
            }
            if ahead < end && buf[ahead] == b'\n' {
                line_buffer.push(b' ');
                ptr = ahead + 1;
            } else {
                line_buffer.push(c);
            }
        } else if c == b'\n' {
            break;
        } else {
            line_buffer.push(c);
        }
    }
    *pos = ptr;
    (&line_buffer[..], true)
}

/// Parsed OBJ file (`OBJParser::parse`).
struct Parsed {
    geometries: Vec<Geometry>,
    gv: GlobalVertices,
    mtl_libraries: Vec<String>,
}

fn add_mtl_library(libs: &mut Vec<String>, path: &[u8]) {
    let mut p = path;
    if p.len() > 2 && p.starts_with(b"\"") && p.ends_with(b"\"") {
        p = &p[1..p.len() - 1];
    }
    let s = String::from_utf8_lossy(p).to_string();
    if !libs.contains(&s) {
        libs.push(s);
    }
}

fn parse_obj(buf: &[u8], file_stem: &str, opt: &ObjImportOptions, obj_path: &Path) -> Parsed {
    let mut all: Vec<Geometry> = Vec::new();
    let mut gv = GlobalVertices::default();
    let mut libs: Vec<String> = Vec::new();
    let mut cur = create_geometry(&mut all, None, GeomType::Mesh, file_stem);
    let mut smooth = false;
    let mut group_name = String::new();
    let mut group_index: i32 = -1;
    let mut material_name = String::new();
    let mut material_index: i32 = -1;
    let mut pos = 0usize;
    let mut line_buffer: Vec<u8> = Vec::new();
    while pos < buf.len() {
        let mut lb = std::mem::take(&mut line_buffer);
        let (line_ref, copied) = read_next_obj_line(buf, &mut pos, &mut lb);
        // Copy the line so that the line buffer can be reused (lines are short).
        let line: Vec<u8> = line_ref.to_vec();
        let _ = copied;
        line_buffer = lb;
        let s = &line[..];
        let end = s.len();
        let mut p = drop_whitespace(s, 0, end);
        if p == end {
            continue;
        }
        if s[p] == b'v' {
            if parse_keyword(s, &mut p, end, b"v") {
                geom_add_vertex(s, p, end, &mut gv);
            } else if parse_keyword(s, &mut p, end, b"vn") {
                geom_add_vertex_normal(s, p, end, &mut gv);
            } else if parse_keyword(s, &mut p, end, b"vt") {
                geom_add_uv_vertex(s, p, end, &mut gv);
            }
        } else if parse_keyword(s, &mut p, end, b"f") {
            let g = &mut all[cur];
            if material_index == -1 && !material_name.is_empty() && g.material_indices.is_empty() {
                g.material_indices.insert(material_name.clone(), 0);
                g.material_order.push(material_name.clone());
                material_index = 0;
            }
            geom_add_polygon(g, s, p, end, &gv, material_index, group_index, smooth);
        } else if parse_keyword(s, &mut p, end, b"l") {
            geom_add_polyline(&mut all[cur], s, p, end, &gv);
        } else if parse_keyword(s, &mut p, end, b"o") {
            if opt.use_split_objects {
                smooth = false;
                group_name.clear();
                material_index = -1;
                let name = String::from_utf8_lossy(trim(&s[p..end])).to_string();
                cur = create_geometry(&mut all, Some(cur), GeomType::Mesh, &name);
            }
        } else if parse_keyword(s, &mut p, end, b"g") {
            if opt.use_split_groups {
                smooth = false;
                group_name.clear();
                material_index = -1;
                let name = String::from_utf8_lossy(trim(&s[p..end])).to_string();
                cur = create_geometry(&mut all, Some(cur), GeomType::Mesh, &name);
            } else {
                geom_update_group(trim(&s[p..end]), &mut group_name);
                let g = &mut all[cur];
                let new_index = g.group_indices.len() as i32;
                let gi = *g.group_indices.entry(group_name.clone()).or_insert(new_index);
                group_index = gi;
                if new_index == gi {
                    g.group_order.push(group_name.clone());
                }
            }
        } else if parse_keyword(s, &mut p, end, b"s") {
            geom_update_smooth_group(s, p, end, &mut smooth);
        } else if parse_keyword(s, &mut p, end, b"usemtl") {
            material_name = String::from_utf8_lossy(trim(&s[p..end])).to_string();
            let g = &mut all[cur];
            let new_index = g.material_indices.len() as i32;
            let mi = *g.material_indices.entry(material_name.clone()).or_insert(new_index);
            material_index = mi;
            if new_index == mi {
                g.material_order.push(material_name.clone());
            }
        } else if parse_keyword(s, &mut p, end, b"mtllib") {
            add_mtl_library(&mut libs, trim(&s[p..end]));
        } else if parse_keyword(s, &mut p, end, b"#MRGB") {
            geom_add_mrgb_colors(s, p, end, &mut gv);
        } else if s[p] == b'#' {
        } else if parse_keyword(s, &mut p, end, b"cstype") {
            let q = drop_whitespace(s, p, end);
            let rest = &s[q..end];
            if rest.starts_with(b"bspline") || rest.starts_with(b"rat bspline") {
                let gn = group_name.clone();
                cur = create_geometry(&mut all, Some(cur), GeomType::Curve, &gn);
            }
        } else if parse_keyword(s, &mut p, end, b"deg") || parse_keyword(s, &mut p, end, b"curv") || parse_keyword(s, &mut p, end, b"parm") {
            // Curve data: hcsmith has no curve objects.
        }
    }
    gv.flush_mrgb_block();
    // use_all_vertices_if_no_faces
    if !gv.vertices.is_empty() && all[cur].geom_type == GeomType::Mesh && all.iter().all(|g| g.vertices.is_empty()) {
        let n = gv.vertices.len() as i32;
        all[cur].track_all_vertices(n);
    }
    // add_default_mtl_library
    let mtl = obj_path.with_extension("mtl");
    if mtl.exists() {
        if let Some(f) = mtl.file_name() {
            add_mtl_library(&mut libs, f.to_string_lossy().as_bytes());
        }
    }
    Parsed { geometries: all, gv, mtl_libraries: libs }
}

/// `axis_dominant_v3_to_m3` (`m[col][row]`).
fn axis_dominant_v3_to_m3(normal: [f32; 3]) -> [[f32; 3]; 3] {
    let (r0, r1) = ortho_basis_v3v3_v3(normal);
    let r2 = normal;
    [[r0[0], r1[0], r2[0]], [r0[1], r1[1], r2[1]], [r0[2], r1[2], r2[2]]]
}

/// `bke::mesh::face_normal_calc`.
fn face_normal_calc(pos: &[[f32; 3]], verts: &[i32]) -> [f32; 3] {
    let p = |k: usize| pos[verts[k] as usize];
    let mut n = match verts.len() {
        3 => normal_tri_math(p(0), p(1), p(2)),
        4 => normal_quad(p(0), p(1), p(2), p(3)),
        _ => normal_poly(&verts.iter().map(|&v| pos[v as usize]).collect::<Vec<_>>()),
    };
    if n == [0.0, 0.0, 0.0] {
        n[2] = 1.0;
    }
    n
}

/// `fixup_invalid_face`: split a face with repeated vertices with the constrained Delaunay
/// triangulation (`CDT_CONSTRAINTS_VALID_BMESH_WITH_HOLES`). Returns faces of local indices.
fn fixup_invalid_face(pos: &[[f32; 3]], face_verts: &[i32]) -> Vec<Vec<i32>> {
    if face_verts.len() < 3 {
        return vec![];
    }
    let normal = face_normal_calc(pos, face_verts);
    let m = axis_dominant_v3_to_m3(normal);
    let verts: Vec<[f64; 2]> = face_verts
        .iter()
        .map(|&v| {
            let a = pos[v as usize];
            let c = hcsmith_core::polyfill::mul_v2_m3v3(&m, a);
            [c[0] as f64, c[1] as f64]
        })
        .collect();
    let input = CdtInput {
        vert: verts,
        edge: vec![],
        face: vec![(0..face_verts.len() as i32).collect()],
        epsilon: 1.0e-6f32 as f64,
        need_ids: true,
    };
    let res = delaunay_2d_calc(&input, CDT_CONSTRAINTS_VALID_BMESH_WITH_HOLES);
    let mut faces = Vec::with_capacity(res.face.len());
    for f in &res.face {
        let mut out = Vec::with_capacity(f.len());
        for &idx in f {
            let orig = &res.vert_orig[idx as usize];
            if !orig.is_empty() {
                out.push(orig[0] as i32);
            }
        }
        faces.push(out);
    }
    faces
}

/// `MeshFromGeometry::fixup_invalid_faces` (with `Vector::remove_and_reorder`).
fn fixup_invalid_faces(g: &mut Geometry, pos: &[[f32; 3]]) {
    let mut face_idx: i64 = 0;
    while (face_idx as usize) < g.face_elements.len() {
        let fi = face_idx as usize;
        let cf = g.face_elements[fi];
        if cf.corner_count < 3 {
            g.total_corner -= cf.corner_count;
            remove_and_reorder(&mut g.face_elements, fi);
            face_idx -= 1;
            face_idx += 1;
            continue;
        }
        let mut valid = true;
        let mut used = HashSet::new();
        for i in 0..cf.corner_count {
            let v = g.face_corners[cf.start_index + i].vert_index;
            if !used.insert(v) {
                valid = false;
                break;
            }
        }
        if valid {
            face_idx += 1;
            continue;
        }
        let mut fv = Vec::with_capacity(cf.corner_count);
        let mut fuv = Vec::with_capacity(cf.corner_count);
        let mut fn_ = Vec::with_capacity(cf.corner_count);
        for i in 0..cf.corner_count {
            let c = g.face_corners[cf.start_index + i];
            fv.push(c.vert_index);
            fn_.push(c.vertex_normal_index);
            fuv.push(c.uv_vert_index);
        }
        g.total_corner -= cf.corner_count;
        remove_and_reorder(&mut g.face_elements, fi);
        let new_faces = fixup_invalid_face(pos, &fv);
        for face in new_faces {
            if face.len() < 3 {
                continue;
            }
            let nf = FaceElem {
                vertex_group_index: cf.vertex_group_index,
                material_index: cf.material_index,
                shaded_smooth: cf.shaded_smooth,
                start_index: g.face_corners.len(),
                corner_count: face.len(),
            };
            for &idx in &face {
                let i = idx as usize;
                g.face_corners.push(FaceCorner { vert_index: fv[i], uv_vert_index: fuv[i], vertex_normal_index: fn_[i] });
            }
            g.face_elements.push(nf);
            g.total_corner += face.len();
        }
        // --face_idx then ++face_idx: the same index is examined again.
    }
}

/// `Vector::remove_and_reorder`: move the last item into the hole.
fn remove_and_reorder<T: Copy>(v: &mut Vec<T>, i: usize) {
    let last = v.len() - 1;
    if i < last {
        v[i] = v[last];
    }
    v.pop();
}

/// An object made by the importer.
pub struct ObjObject {
    pub name: String,
    pub mesh: TopoMesh,
    /// Material slot names (`material_order_`), in slot order.
    pub materials: Vec<String>,
    /// Object scale override from `clamp_size` (None: the import scale).
    pub clamp_scale: Option<f32>,
}

/// The import result: objects in Blender creation order, materials in creation order.
pub struct ObjImport {
    pub objects: Vec<ObjObject>,
    pub materials: Vec<(String, MtlMaterial)>,
    /// Object matrix (`transform_object`): axis conversion and `global_scale`, `m[col][row]`.
    pub matrix: [[f32; 4]; 4],
    pub warnings: Vec<String>,
}

fn create_mesh(g: &mut Geometry, gv: &GlobalVertices, opt: &ObjImportOptions) -> Option<(TopoMesh, Vec<String>)> {
    if g.vertices.is_empty() {
        return None;
    }
    fixup_invalid_faces(g, &gv.vertices);
    let mut m = TopoMesh::new("");
    // create_vertices
    let mut g2l: HashMap<i32, u32> = HashMap::with_capacity(g.vertices.len());
    let mut vi = g.vertex_index_min;
    while vi <= g.vertex_index_max {
        if g.vertices.contains(&vi) {
            let l = g2l.len() as u32;
            m.positions.push(gv.vertices[vi as usize]);
            g2l.insert(vi, l);
        }
        vi += 1;
    }
    let has_normals = !gv.vert_normals.is_empty() && g.total_corner != 0;
    // create_faces
    let use_vgroups = opt.import_vertex_groups && !opt.use_split_groups && g.has_vertex_groups;
    let nverts = m.positions.len();
    if use_vgroups {
        m.dverts = vec![Vec::new(); nverts];
    }
    let nf = g.face_elements.len();
    m.face_offsets = Vec::with_capacity(nf + 1);
    m.face_offsets.push(0);
    m.material_index = vec![0; nf];
    m.sharp_face = vec![false; nf];
    let mut corner_index = 0u32;
    for fi in 0..nf {
        let cf = g.face_elements[fi];
        if cf.corner_count < 3 {
            continue;
        }
        if !has_normals {
            m.sharp_face[fi] = !cf.shaded_smooth;
        }
        m.material_index[fi] = cf.material_index.max(0);
        for idx in 0..cf.corner_count {
            let c = g.face_corners[cf.start_index + idx];
            let lv = *g2l.get(&c.vert_index).unwrap_or(&0);
            m.corner_verts.push(lv);
            if use_vgroups && cf.vertex_group_index >= 0 {
                let dv = &mut m.dverts[lv as usize];
                let gi = cf.vertex_group_index as u32;
                match dv.iter_mut().find(|(gg, _)| *gg == gi) {
                    Some(w) => w.1 = 1.0,
                    None => dv.push((gi, 1.0)),
                }
            }
            corner_index += 1;
        }
        m.face_offsets.push(corner_index);
        if has_normals {
            let r = m.face_offsets[fi] as usize..corner_index as usize;
            let area = face_area_calc(&m.positions, &m.corner_verts[r]);
            if area < 1.0e-12f32 {
                m.sharp_face[fi] = true;
            }
        }
    }
    // create_edges
    m.edges = g
        .edges
        .iter()
        .map(|e| [*g2l.get(&e[0]).unwrap_or(&0), *g2l.get(&e[1]).unwrap_or(&0)])
        .collect();
    m.calc_edges(true);
    // create_uv_verts
    if !gv.uv_vertices.is_empty() {
        let mut uv = Vec::with_capacity(g.total_corner);
        let mut added = false;
        for cf in &g.face_elements {
            for idx in 0..cf.corner_count {
                let c = g.face_corners[cf.start_index + idx];
                if c.uv_vert_index >= 0 && (c.uv_vert_index as usize) < gv.uv_vertices.len() {
                    uv.push(gv.uv_vertices[c.uv_vert_index as usize]);
                    added = true;
                } else {
                    uv.push([0.0, 0.0]);
                }
            }
        }
        if added {
            m.uv_layers.push(UvLayer { name: "UVMap".to_string(), data: uv });
        }
    }
    // create_normals
    if has_normals {
        let mut cn = Vec::with_capacity(g.total_corner);
        for cf in &g.face_elements {
            for idx in 0..cf.corner_count {
                let c = g.face_corners[cf.start_index + idx];
                let n = c.vertex_normal_index;
                cn.push(if n >= 0 && (n as usize) < gv.vert_normals.len() { gv.vert_normals[n as usize] } else { [0.0; 3] });
            }
        }
        m.set_custom_normals(&cn, false);
    }
    // create_colors
    if !gv.vertex_colors.is_empty() && g.vertices.iter().all(|&v| gv.has_vertex_color(v as usize)) {
        let mut data = vec![[0f32; 4]; nverts];
        for (&v, &l) in &g2l {
            let c = gv.vertex_colors[v as usize];
            data[l as usize] = [c[0], c[1], c[2], 1.0];
        }
        m.color_layers.push(ColorLayer { name: "Color".to_string(), domain: Domain::Point, data, byte: false });
    }
    if opt.validate_meshes || g.has_invalid_faces {
        mesh_validate(&mut m, false);
    }
    let vgroups = if use_vgroups { g.group_order.clone() } else { vec![] };
    if use_vgroups {
        m.vertex_groups = vgroups.clone();
    }
    m.mark_builtin_present_from_values();
    Some((m, vgroups))
}

/// `bke::mesh::face_area_calc`.
fn face_area_calc(pos: &[[f32; 3]], verts: &[u32]) -> f32 {
    let p = |k: usize| pos[verts[k] as usize];
    if verts.len() == 3 {
        return hcsmith_core::topomesh::area_tri(p(0), p(1), p(2));
    }
    // area_poly_v3: cross_poly_v3 (Newell from the last corner), len * 0.5
    let mut n = [0f32; 3];
    let mut prev = p(verts.len() - 1);
    for k in 0..verts.len() {
        let cur = p(k);
        hcsmith_core::topomesh::add_newell(&mut n, prev, cur);
        prev = cur;
    }
    (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt() * 0.5
}

/// `BLI_strcasecmp`.
pub fn strcasecmp(a: &str, b: &str) -> std::cmp::Ordering {
    let (a, b) = (a.as_bytes(), b.as_bytes());
    let mut i = 0;
    loop {
        let c1 = a.get(i).map(|c| c.to_ascii_lowercase()).unwrap_or(0);
        let c2 = b.get(i).map(|c| c.to_ascii_lowercase()).unwrap_or(0);
        if c1 != c2 {
            return c1.cmp(&c2);
        }
        if c1 == 0 {
            return std::cmp::Ordering::Equal;
        }
        i += 1;
    }
}

/// `get_geometry_name`.
fn get_geometry_name(full: &str, sep: Option<u8>) -> String {
    match sep {
        None => full.to_string(),
        Some(c) => match full.as_bytes().iter().rposition(|&x| x == c) {
            None => full.to_string(),
            Some(pos) => full[pos + 1..].to_string(),
        },
    }
}

/// Read an OBJ file like `bpy.ops.wm.obj_import`.
pub fn import_obj(path: &Path, opt: &ObjImportOptions) -> Result<ObjImport, String> {
    let buf = std::fs::read(path).map_err(|e| format!("OBJ Import: Cannot open file '{}': {e}", path.display()))?;
    let stem = path.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
    let mut parsed = parse_obj(&buf, &stem, opt, path);
    let mut warnings = Vec::new();
    // MTL libraries.
    let mut mtl_map: Vec<(String, MtlMaterial)> = Vec::new();
    let dir = path.parent().map(|p| p.to_path_buf()).unwrap_or_else(|| PathBuf::from("."));
    for lib in &parsed.mtl_libraries {
        let mp = dir.join(lib);
        match std::fs::read(&mp) {
            Ok(bytes) => parse_mtl_file(&bytes, mp.parent().unwrap_or(&dir), &mut mtl_map),
            Err(_) => warnings.push(format!("OBJ import: cannot read from MTL file: '{}'", mp.display())),
        }
    }
    // Sort the geometries by name (`BLI_strcasecmp`; Blender's parallel_sort is not stable, the
    // port keeps the file order of equal names).
    parsed.geometries.sort_by(|a, b| strcasecmp(&a.name, &b.name));
    let mut objects = Vec::new();
    let mut created: Vec<(String, MtlMaterial)> = Vec::new();
    for g in parsed.geometries.iter_mut() {
        if g.geom_type != GeomType::Mesh {
            if !g.vertices.is_empty() || g.geom_type == GeomType::Curve {
                warnings.push(format!("OBJ import: curve '{}' skipped (hcsmith has no curve objects)", g.name));
            }
            continue;
        }
        let Some((mesh, _vg)) = create_mesh(g, &parsed.gv, opt) else { continue };
        let mut name = get_geometry_name(&g.name, opt.collection_separator);
        if name.is_empty() {
            name = "Untitled".to_string();
        }
        for mname in &g.material_order {
            if !created.iter().any(|(n, _)| n == mname) {
                let mat = mtl_map.iter().find(|(n, _)| n == mname).map(|(_, m)| m.clone()).unwrap_or_default();
                created.push((mname.clone(), mat));
            }
        }
        objects.push(ObjObject { name, mesh, materials: g.material_order.clone(), clamp_scale: None });
    }
    // clamp_size: bounds of the objects (local mesh bounds), then one scale for all.
    if opt.clamp_size > 0.0 && !objects.is_empty() {
        let mut lo = [f32::MAX; 3];
        let mut hi = [f32::MIN; 3];
        let mut any = false;
        for o in &objects {
            for p in &o.mesh.positions {
                any = true;
                for k in 0..3 {
                    lo[k] = lo[k].min(p[k]);
                    hi[k] = hi[k].max(p[k]);
                }
            }
        }
        if any {
            let max_diff = (hi[0] - lo[0]).max(hi[1] - lo[1]).max(hi[2] - lo[2]);
            if opt.clamp_size < max_diff * opt.global_scale {
                let s = opt.clamp_size / max_diff;
                for o in objects.iter_mut() {
                    o.clamp_scale = Some(s);
                }
            }
        }
    }
    let matrix = axis::import_object_matrix(opt.forward_axis, opt.up_axis, opt.global_scale);
    Ok(ObjImport { objects, materials: created, matrix, warnings })
}
