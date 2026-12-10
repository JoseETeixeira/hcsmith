//! `blen_read_geom` of `import_fbx.py`: an FBX `Geometry` (Mesh) to a Blender mesh (`TopoMesh`),
//! with the layer mapping rules of `blen_read_geom_array_mapped_*`.

use crate::parse::{Elem, Prop};
use crate::props::{elem_name, validate_blend_names};
use crate::pymath::{M4, mul_v3};
use hcsmith_core::topomesh::{ColorLayer, Domain, TopoMesh, UvLayer, srgb_to_linearrgb, unit_float_to_uchar_clamp};

/// The Blender domain that a layer fills.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Target {
    Vert,
    Edge,
    Poly,
    Loop,
}

/// Mesh topology that the mapping needs.
pub struct Topo<'a> {
    pub n_vert: usize,
    pub n_edge: usize,
    pub n_poly: usize,
    pub corner_verts: &'a [u32],
}

/// `blen_read_geom_parse_fbx_data` (stride == item_size): whole items only.
fn items(data: &[f64], item_size: usize) -> Vec<&[f64]> {
    data.chunks_exact(item_size).collect()
}

/// The result of one layer: one value for each Blender item, None = left at the default.
type Mapped = Vec<Option<Vec<f64>>>;

fn set_direct(n: usize, data: &[f64], item_size: usize) -> Mapped {
    let it = items(data, item_size);
    (0..n).map(|i| it.get(i).map(|x| x.to_vec())).collect()
}

fn set_indexed(n: usize, data: &[f64], index: &[i64], item_size: usize) -> Mapped {
    let it = items(data, item_size);
    let len = it.len() as i64;
    (0..n)
        .map(|i| {
            let k = *index.get(i)?;
            if k < -len || k > len - 1 {
                return None;
            }
            let k = if k < 0 { k + len } else { k };
            Some(it[k as usize].to_vec())
        })
        .collect()
}

fn set_allsame(n: usize, data: &[f64], item_size: usize) -> Option<Mapped> {
    let it = items(data, item_size);
    let first = it.first()?.to_vec();
    Some(vec![Some(first); n])
}

/// `blen_read_geom_array_mapped_vert/edge/polygon/polyloop`. None when the mapping or the
/// reference type is not supported for this target (the add-on prints a warning).
pub fn mapped(target: Target, topo: &Topo, data: &[f64], index: Option<&[i64]>, mapping: &[u8], reference: &[u8], item_size: usize) -> Option<Mapped> {
    let n = match target {
        Target::Vert => topo.n_vert,
        Target::Edge => topo.n_edge,
        Target::Poly => topo.n_poly,
        Target::Loop => topo.corner_verts.len(),
    };
    let direct_or_indexed = || match index {
        None => set_direct(n, data, item_size),
        Some(ix) => set_indexed(n, data, ix, item_size),
    };
    match (target, mapping, reference) {
        (Target::Vert, b"ByVertice", b"IndexToDirect") => Some(direct_or_indexed()),
        (Target::Vert, b"ByVertice", b"Direct") => Some(set_direct(n, data, item_size)),
        (Target::Edge, b"ByEdge", b"Direct") => Some(set_direct(n, data, item_size)),
        (Target::Poly, b"ByPolygon", b"IndexToDirect") => Some(direct_or_indexed()),
        (Target::Poly, b"ByPolygon", b"Direct") => Some(set_direct(n, data, item_size)),
        (Target::Loop, b"ByPolygonVertex", b"IndexToDirect") => Some(direct_or_indexed()),
        (Target::Loop, b"ByPolygonVertex", b"Direct") => Some(set_direct(n, data, item_size)),
        (Target::Loop, b"ByVertice", b"Direct") => {
            let cv: Vec<i64> = topo.corner_verts.iter().map(|&v| v as i64).collect();
            Some(set_indexed(n, data, &cv, item_size))
        }
        (_, b"AllSame", b"IndexToDirect") => Some(set_allsame(n, data, item_size).unwrap_or_else(|| vec![None; n])),
        _ => None,
    }
}

/// `blen_read_geom_layerinfo`: (name, mapping, reference).
fn layer_info(l: &Elem) -> (String, Vec<u8>, Vec<u8>) {
    (
        validate_blend_names(l.child_str(b"Name").unwrap_or(b"")),
        l.child_str(b"MappingInformationType").unwrap_or(b"").to_vec(),
        l.child_str(b"ReferenceInformationType").unwrap_or(b"").to_vec(),
    )
}

fn f64_of(e: &Elem, id: &[u8]) -> Option<Vec<f64>> {
    e.child_prop0(id).and_then(Prop::f64_array)
}

fn i64_of(e: &Elem, id: &[u8]) -> Option<Vec<i64>> {
    e.child_prop0(id).and_then(Prop::i64_array)
}

/// Options of `blen_read_geom`.
pub struct GeomSettings {
    /// `settings.global_matrix` when `bake_space_transform`.
    pub geom_mat_co: Option<M4>,
    /// The normalized inverse transposed global matrix when `bake_space_transform`.
    pub geom_mat_no: Option<M4>,
    pub use_custom_normals: bool,
    /// "NONE", "SRGB" or "LINEAR".
    pub colors_type: String,
}

/// `blen_read_geom`. The mesh name is the element name (the caller makes it unique).
pub fn read_geom(obj: &Elem, s: &GeomSettings, warnings: &mut Vec<String>) -> TopoMesh {
    let name = elem_name(obj);
    let mut verts = f64_of(obj, b"Vertices").unwrap_or_default();
    let mut polys = i64_of(obj, b"PolygonVertexIndex").unwrap_or_default();
    let edges_fbx = i64_of(obj, b"Edges").unwrap_or_default();
    let tot_verts = verts.len() / 3;
    if tot_verts * 3 != verts.len() {
        warnings.push(format!("{name}: not a whole number of vertices, the partial vertex is ignored"));
        verts.truncate(tot_verts * 3);
    }
    let mut m = TopoMesh::new(&name);
    // vcos_transformed: double math, then float32.
    m.positions = verts
        .chunks_exact(3)
        .map(|v| match &s.geom_mat_co {
            Some(gm) => mat_vec_double(gm, [v[0], v[1], v[2]]),
            None => [v[0] as f32, v[1] as f32, v[2] as f32],
        })
        .collect();
    let tot_loops = polys.len();
    let mut loop_end: Vec<usize> = Vec::new();
    if tot_loops > 0 {
        for (i, p) in polys.iter_mut().enumerate() {
            if *p < 0 {
                loop_end.push(i);
                *p ^= -1;
            }
        }
        m.corner_verts = polys.iter().map(|&p| p as u32).collect();
        // poly_loop_starts[0] = 0, then the loop after each end; the add-on assumes the last loop
        // ends a polygon.
        m.face_offsets = vec![0];
        for &e in &loop_end {
            m.face_offsets.push((e + 1) as u32);
        }
        if loop_end.last().map(|&e| e + 1) != Some(tot_loops) {
            // A last polygon without the end flag: Blender gives the last polygon the remaining
            // loops (loop_total from the next start or the loop count).
            if let Some(l) = m.face_offsets.last_mut() {
                *l = tot_loops as u32;
            }
        }
    }
    let n_poly = m.faces_len();
    m.material_index = vec![0; n_poly];
    m.sharp_face = vec![false; n_poly];
    let topo_cv = m.corner_verts.clone();
    if tot_loops > 0 {
        // Material layer (ByPolygon / AllSame).
        if let Some(l) = obj.find(b"LayerElementMaterial") {
            let (_, mapping, reference) = layer_info(l);
            if let Some(d) = f64_of(l, b"Materials") {
                let topo = Topo { n_vert: tot_verts, n_edge: 0, n_poly, corner_verts: &topo_cv };
                match mapped(Target::Poly, &topo, &d, None, &mapping, &reference, 1) {
                    Some(v) => {
                        for (f, x) in v.into_iter().enumerate() {
                            if let Some(x) = x {
                                m.material_index[f] = x[0] as i32;
                            }
                        }
                    }
                    None => warnings.push(format!("{name}: material layer mapping {:?} {:?} unsupported", String::from_utf8_lossy(&mapping), String::from_utf8_lossy(&reference))),
                }
            }
        }
        // UV layers.
        for l in obj.find_all(b"LayerElementUV") {
            let (lname, mapping, reference) = layer_info(l);
            let mut uv = UvLayer { name: lname, data: vec![[0.0, 0.0]; tot_loops] };
            if let Some(d) = f64_of(l, b"UV") {
                let index = i64_of(l, b"UVIndex");
                let topo = Topo { n_vert: tot_verts, n_edge: 0, n_poly, corner_verts: &topo_cv };
                if let Some(v) = mapped(Target::Loop, &topo, &d, index.as_deref(), &mapping, &reference, 2) {
                    for (c, x) in v.into_iter().enumerate() {
                        if let Some(x) = x {
                            uv.data[c] = [x[0] as f32, x[1] as f32];
                        }
                    }
                } else {
                    warnings.push(format!("{name}: UV layer mapping unsupported"));
                }
            } else {
                warnings.push(format!("{name}: UV layer {:?} missing data", uv.name));
            }
            // mesh.uv_layers.new: unique names (".001").
            uv.name = unique_in(&m.uv_layers.iter().map(|u| u.name.clone()).collect::<Vec<_>>(), &uv.name);
            m.uv_layers.push(uv);
        }
        // Color layers (corner domain).
        if s.colors_type != "NONE" {
            let srgb = s.colors_type == "SRGB";
            for l in obj.find_all(b"LayerElementColor") {
                let (lname, mapping, reference) = layer_info(l);
                // Blender default color attribute value: (0, 0, 0, 0)? A new attribute is zero.
                let mut col = ColorLayer { name: lname, domain: Domain::Corner, data: vec![[0.0, 0.0, 0.0, 0.0]; tot_loops], byte: true };
                if let Some(d) = f64_of(l, b"Colors") {
                    let index = i64_of(l, b"ColorIndex");
                    let topo = Topo { n_vert: tot_verts, n_edge: 0, n_poly, corner_verts: &topo_cv };
                    if let Some(v) = mapped(Target::Loop, &topo, &d, index.as_deref(), &mapping, &reference, 4) {
                        for (c, x) in v.into_iter().enumerate() {
                            if let Some(x) = x {
                                let f = [x[0] as f32, x[1] as f32, x[2] as f32, x[3] as f32];
                                col.data[c] = if srgb {
                                    // BYTE_COLOR "color_srgb": float sRGB to bytes, read back linear.
                                    let b = f.map(unit_float_to_uchar_clamp);
                                    [srgb_to_linearrgb(b[0] as f32 / 255.0), srgb_to_linearrgb(b[1] as f32 / 255.0), srgb_to_linearrgb(b[2] as f32 / 255.0), b[3] as f32 / 255.0]
                                } else {
                                    f
                                };
                            }
                        }
                    }
                }
                m.color_layers.push(col);
            }
        }
        // Edges: (polys[e], next loop vertex of the same polygon).
        if !edges_fbx.is_empty() {
            let mut next = vec![0u32; tot_loops];
            for f in 0..n_poly {
                let r = m.face(f);
                for c in r.clone() {
                    next[c] = if c + 1 < r.end { m.corner_verts[c + 1] } else { m.corner_verts[r.start] };
                }
            }
            m.edges = edges_fbx
                .iter()
                .map(|&e| {
                    let e = e.rem_euclid(tot_loops.max(1) as i64) as usize;
                    [m.corner_verts[e], next[e]]
                })
                .collect();
        }
    } else if !edges_fbx.is_empty() {
        warnings.push(format!("{name}: no polygons, but edges exist; the edges are ignored"));
    }
    // Smoothing.
    if let Some(l) = obj.find(b"LayerElementSmoothing") {
        let (_, mapping, reference) = layer_info(l);
        if let Some(d) = f64_of(l, b"Smoothing") {
            let topo = Topo { n_vert: tot_verts, n_edge: m.edges.len(), n_poly, corner_verts: &topo_cv };
            if mapping == b"ByEdge" {
                if m.edges.is_empty() {
                    warnings.push(format!("{name}: sharp edges data skipped, no valid edges"));
                } else if let Some(v) = mapped(Target::Edge, &topo, &d, None, &mapping, &reference, 1) {
                    m.sharp_edge = v.into_iter().map(|x| x.map(|x| x[0] == 0.0).unwrap_or(false)).collect();
                }
            } else if mapping == b"ByPolygon" {
                if let Some(v) = mapped(Target::Poly, &topo, &d, None, &mapping, &reference, 1) {
                    for (f, x) in v.into_iter().enumerate() {
                        if let Some(x) = x {
                            m.sharp_face[f] = x[0] == 0.0;
                        }
                    }
                }
            } else {
                warnings.push(format!("{name}: smoothing layer mapping {:?} unsupported", String::from_utf8_lossy(&mapping)));
            }
        }
    }
    // Custom normals (corner normals in temp_custom_normals).
    let mut custom: Option<Vec<[f32; 3]>> = None;
    if s.use_custom_normals {
        if let Some(l) = obj.find(b"LayerElementNormal") {
            let (_, mapping, reference) = layer_info(l);
            match f64_of(l, b"Normals") {
                None => warnings.push(format!("{name}: normals missing data")),
                Some(mut d) => {
                    if let Some(gm) = &s.geom_mat_no {
                        d = d.chunks_exact(3).flat_map(|v| mat_vec_double(gm, [v[0], v[1], v[2]]).map(|x| x as f64)).collect();
                    }
                    let index = i64_of(l, b"NormalsIndex");
                    let topo = Topo { n_vert: tot_verts, n_edge: m.edges.len(), n_poly, corner_verts: &topo_cv };
                    let f3 = |x: &Option<Vec<f64>>| x.as_ref().map(|x| [x[0] as f32, x[1] as f32, x[2] as f32]).unwrap_or([0.0; 3]);
                    if let Some(v) = mapped(Target::Loop, &topo, &d, index.as_deref(), &mapping, &reference, 3) {
                        custom = Some(v.iter().map(f3).collect());
                    } else if let Some(v) = mapped(Target::Poly, &topo, &d, index.as_deref(), &mapping, &reference, 3) {
                        let pn: Vec<[f32; 3]> = v.iter().map(f3).collect();
                        let mut c = Vec::with_capacity(tot_loops);
                        for f in 0..n_poly {
                            for _ in m.face(f) {
                                c.push(pn[f]);
                            }
                        }
                        custom = Some(c);
                    } else if let Some(v) = mapped(Target::Vert, &topo, &d, index.as_deref(), &mapping, &reference, 3) {
                        let vn: Vec<[f32; 3]> = v.iter().map(f3).collect();
                        custom = Some(m.corner_verts.iter().map(|&v| vn[v as usize]).collect());
                    } else {
                        warnings.push(format!("{name}: normal layer mapping {:?} {:?} unsupported", String::from_utf8_lossy(&mapping), String::from_utf8_lossy(&reference)));
                    }
                }
            }
        }
    }
    // mesh.validate(clean_customdata=False): edges from the faces (existing edges kept), then the
    // checks.
    if n_poly > 0 || !m.edges.is_empty() {
        m.calc_edges(true);
    }
    m.validate();
    if let Some(c) = custom {
        if c.len() == m.corner_verts.len() {
            m.set_custom_normals(&c, false);
        }
    }
    m.mark_builtin_present_from_values();
    m
}

/// `_mat4_vec3_array_multiply`: the vectors times the 3x4 part of the matrix in double, then float.
fn mat_vec_double(m: &M4, v: [f64; 3]) -> [f32; 3] {
    let mut r = [0f64; 3];
    for k in 0..3 {
        r[k] = m[0][k] as f64 * v[0] + m[1][k] as f64 * v[1] + m[2][k] as f64 * v[2] + m[3][k] as f64;
    }
    let _ = mul_v3;
    [r[0] as f32, r[1] as f32, r[2] as f32]
}

/// The name of a new ID: an empty name becomes the default name of the ID type ("Mesh", "Object",
/// ...; `BKE_id_new_name_validate`), then `unique_in`.
pub fn unique_id(used: &[String], want: &str, default: &str) -> String {
    unique_in(used, if want.is_empty() { default } else { want })
}

/// `BLI_uniquename` with the "." separator and 3 digits.
pub fn unique_in(used: &[String], want: &str) -> String {
    if !used.iter().any(|u| u == want) {
        return want.to_string();
    }
    // Strip an existing numeric suffix like Blender (`BLI_split_name_num`).
    let (base, _) = split_name_num(want);
    let mut n = 1;
    loop {
        let cand = format!("{base}.{n:03}");
        if !used.iter().any(|u| u == &cand) {
            return cand;
        }
        n += 1;
    }
}

/// `BLI_split_name_num`: "Name.012" -> ("Name", 12).
pub fn split_name_num(name: &str) -> (&str, i32) {
    if let Some(p) = name.rfind('.') {
        let tail = &name[p + 1..];
        if !tail.is_empty() && tail.bytes().all(|b| b.is_ascii_digit()) {
            if let Ok(n) = tail.parse::<i32>() {
                return (&name[..p], n);
            }
        }
    }
    (name, 0)
}
