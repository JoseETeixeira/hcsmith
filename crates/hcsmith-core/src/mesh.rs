//! Editable mesh data for one glTF primitive (render vertices: seams stay split).
//!
//! All vertex attributes are kept generically as f32 rows (`Attribute`), so weld, compaction and
//! interpolation keep every attribute (UV sets, colours, tangents, joints, weights, custom `_X`).
//! Positions are in the local space of the mesh, in glTF axes (Y-up). Use `crate::axes` to convert.

use glam::{DMat3, DMat4, DVec3, Vec3};

#[derive(Clone, Debug, PartialEq)]
pub struct Attribute {
    /// glTF semantic: POSITION, NORMAL, TANGENT, TEXCOORD_0, COLOR_0, JOINTS_0, WEIGHTS_0, _CUSTOM, ...
    pub semantic: String,
    pub comps: usize,
    pub data: Vec<f32>,
    /// glTF component type and normalized flag used on save (taken from the source).
    pub component_type: u32,
    pub normalized: bool,
}

impl Attribute {
    pub fn new(semantic: &str, comps: usize, data: Vec<f32>) -> Attribute {
        let (ct, norm) = default_format(semantic);
        Attribute { semantic: semantic.to_string(), comps, data, component_type: ct, normalized: norm }
    }
    pub fn len(&self) -> usize {
        if self.comps == 0 { 0 } else { self.data.len() / self.comps }
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    pub fn row(&self, i: usize) -> &[f32] {
        &self.data[i * self.comps..(i + 1) * self.comps]
    }
    pub fn row_mut(&mut self, i: usize) -> &mut [f32] {
        &mut self.data[i * self.comps..(i + 1) * self.comps]
    }
    pub fn vec3(&self, i: usize) -> Vec3 {
        let r = self.row(i);
        Vec3::new(r[0], r[1], r[2])
    }
    pub fn set_vec3(&mut self, i: usize, v: Vec3) {
        let r = self.row_mut(i);
        r[0] = v.x;
        r[1] = v.y;
        r[2] = v.z;
    }
    pub fn is_joints(&self) -> bool {
        self.semantic.starts_with("JOINTS_")
    }
    pub fn is_weights(&self) -> bool {
        self.semantic.starts_with("WEIGHTS_")
    }
}

/// Default glTF component type for a semantic (used for new attributes).
pub fn default_format(semantic: &str) -> (u32, bool) {
    if semantic.starts_with("JOINTS_") {
        (crate::gltf::UNSIGNED_SHORT, false)
    } else {
        (crate::gltf::FLOAT, false)
    }
}

/// The default value of an attribute row (for vertices that did not have it).
pub fn default_row(semantic: &str, comps: usize) -> Vec<f32> {
    let mut r = vec![0.0; comps];
    if semantic.starts_with("COLOR_") {
        r.iter_mut().for_each(|x| *x = 1.0);
    } else if semantic == "WEIGHTS_0" && comps > 0 {
        r[0] = 1.0;
    } else if semantic == "TANGENT" && comps == 4 {
        r[0] = 1.0;
        r[3] = 1.0;
    } else if semantic == "NORMAL" && comps == 3 {
        r[1] = 1.0;
    }
    r
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct MeshData {
    pub attrs: Vec<Attribute>,
    /// Morph targets: each a list of delta attributes (POSITION, NORMAL, TANGENT).
    pub targets: Vec<Vec<Attribute>>,
    /// Triangle list (mode 4) unless `mode` says otherwise.
    pub indices: Vec<u32>,
    /// glTF primitive mode. Ops that edit triangles need 4.
    pub mode: u32,
    pub material: Option<usize>,
}

impl MeshData {
    /// A triangle mesh from positions (glTF axes) and indices.
    pub fn from_positions(positions: &[Vec3], indices: Vec<u32>) -> MeshData {
        let mut d = Vec::with_capacity(positions.len() * 3);
        for p in positions {
            d.extend_from_slice(&[p.x, p.y, p.z]);
        }
        MeshData { attrs: vec![Attribute::new("POSITION", 3, d)], targets: vec![], indices, mode: 4, material: None }
    }

    pub fn vertex_count(&self) -> usize {
        self.attr("POSITION").map(|a| a.len()).unwrap_or(0)
    }
    pub fn tri_count(&self) -> usize {
        if self.mode == 4 { self.indices.len() / 3 } else { 0 }
    }
    pub fn attr(&self, semantic: &str) -> Option<&Attribute> {
        self.attrs.iter().find(|a| a.semantic == semantic)
    }
    pub fn attr_mut(&mut self, semantic: &str) -> Option<&mut Attribute> {
        self.attrs.iter_mut().find(|a| a.semantic == semantic)
    }
    pub fn has(&self, semantic: &str) -> bool {
        self.attr(semantic).is_some()
    }
    pub fn pos(&self, i: usize) -> Vec3 {
        self.attr("POSITION").expect("mesh has POSITION").vec3(i)
    }
    pub fn positions(&self) -> Vec<Vec3> {
        let a = self.attr("POSITION").expect("mesh has POSITION");
        (0..a.len()).map(|i| a.vec3(i)).collect()
    }
    pub fn set_positions(&mut self, p: &[Vec3]) {
        let mut d = Vec::with_capacity(p.len() * 3);
        for v in p {
            d.extend_from_slice(&[v.x, v.y, v.z]);
        }
        match self.attr_mut("POSITION") {
            Some(a) => a.data = d,
            None => self.attrs.insert(0, Attribute::new("POSITION", 3, d)),
        }
    }
    pub fn tri(&self, t: usize) -> [usize; 3] {
        [self.indices[t * 3] as usize, self.indices[t * 3 + 1] as usize, self.indices[t * 3 + 2] as usize]
    }
    /// Names of the UV sets (TEXCOORD_n) in order.
    pub fn uv_sets(&self) -> Vec<String> {
        let mut v: Vec<String> = self.attrs.iter().filter(|a| a.semantic.starts_with("TEXCOORD_")).map(|a| a.semantic.clone()).collect();
        v.sort();
        v
    }
    pub fn is_skinned(&self) -> bool {
        self.has("JOINTS_0") && self.has("WEIGHTS_0")
    }

    /// Set or add an attribute.
    pub fn set_attr(&mut self, a: Attribute) {
        match self.attrs.iter_mut().find(|x| x.semantic == a.semantic) {
            Some(x) => *x = a,
            None => self.attrs.push(a),
        }
    }
    pub fn remove_attr(&mut self, semantic: &str) {
        self.attrs.retain(|a| a.semantic != semantic);
    }

    /// New mesh with the vertices `new_to_old` (in that order). Indices are not changed: remap them yourself.
    pub fn gather_vertices(&self, new_to_old: &[u32]) -> (Vec<Attribute>, Vec<Vec<Attribute>>) {
        let g = |a: &Attribute| {
            let mut d = Vec::with_capacity(new_to_old.len() * a.comps);
            for &o in new_to_old {
                d.extend_from_slice(a.row(o as usize));
            }
            Attribute { data: d, ..a.clone() }
        };
        (self.attrs.iter().map(g).collect(), self.targets.iter().map(|t| t.iter().map(g).collect()).collect())
    }

    /// Keep only vertices used by indices (order of first use is not changed: old order kept).
    pub fn compact(&mut self) -> usize {
        let n = self.vertex_count();
        let mut used = vec![false; n];
        for &i in &self.indices {
            if (i as usize) < n {
                used[i as usize] = true;
            }
        }
        let mut old_to_new = vec![u32::MAX; n];
        let mut new_to_old = Vec::new();
        for i in 0..n {
            if used[i] {
                old_to_new[i] = new_to_old.len() as u32;
                new_to_old.push(i as u32);
            }
        }
        let removed = n - new_to_old.len();
        if removed > 0 {
            let (a, t) = self.gather_vertices(&new_to_old);
            self.attrs = a;
            self.targets = t;
            for i in self.indices.iter_mut() {
                *i = old_to_new[*i as usize];
            }
        }
        removed
    }

    /// Apply a vertex remap (old -> new, `new_count` vertices). For vertices that merge, the first one wins.
    pub fn apply_remap(&mut self, old_to_new: &[u32], new_count: usize) {
        let mut new_to_old = vec![u32::MAX; new_count];
        for (o, &n) in old_to_new.iter().enumerate() {
            if n != u32::MAX && new_to_old[n as usize] == u32::MAX {
                new_to_old[n as usize] = o as u32;
            }
        }
        for v in new_to_old.iter_mut() {
            if *v == u32::MAX {
                *v = 0;
            }
        }
        let (a, t) = self.gather_vertices(&new_to_old);
        self.attrs = a;
        self.targets = t;
        for i in self.indices.iter_mut() {
            *i = old_to_new[*i as usize];
        }
    }

    /// Add a vertex that blends existing vertices with weights (sum 1). Every attribute is blended;
    /// skin influences are merged (top 4 per JOINTS/WEIGHTS pair set, renormalized). Returns the new index.
    pub fn add_blended_vertex(&mut self, parts: &[(usize, f32)]) -> u32 {
        let idx = self.vertex_count() as u32;
        let skin = self.blend_skin(parts);
        for a in self.attrs.iter_mut() {
            if a.is_joints() || a.is_weights() {
                continue;
            }
            let mut row = vec![0.0f32; a.comps];
            for &(v, w) in parts {
                for (k, r) in row.iter_mut().enumerate() {
                    *r += a.data[v * a.comps + k] * w;
                }
            }
            if a.semantic == "NORMAL" {
                let l = (row[0] * row[0] + row[1] * row[1] + row[2] * row[2]).sqrt();
                if l > 1e-12 {
                    row.iter_mut().for_each(|x| *x /= l);
                }
            }
            if a.semantic == "TANGENT" && a.comps == 4 {
                let l = (row[0] * row[0] + row[1] * row[1] + row[2] * row[2]).sqrt();
                if l > 1e-12 {
                    for x in row.iter_mut().take(3) {
                        *x /= l;
                    }
                }
                row[3] = if row[3] < 0.0 { -1.0 } else { 1.0 };
            }
            a.data.extend_from_slice(&row);
        }
        for t in self.targets.iter_mut() {
            for a in t.iter_mut() {
                let mut row = vec![0.0f32; a.comps];
                for &(v, w) in parts {
                    for (k, r) in row.iter_mut().enumerate() {
                        *r += a.data[v * a.comps + k] * w;
                    }
                }
                a.data.extend_from_slice(&row);
            }
        }
        // Skin rows.
        if let Some(rows) = skin {
            let sets = self.skin_sets();
            for (si, (ji, wi)) in sets.iter().enumerate() {
                for k in 0..4 {
                    let (j, w) = rows.get(si * 4 + k).copied().unwrap_or((0, 0.0));
                    self.attrs[*ji].data.push(j as f32);
                    self.attrs[*wi].data.push(w);
                }
            }
        }
        idx
    }

    /// (JOINTS_n index, WEIGHTS_n index) pairs in set order.
    pub fn skin_sets(&self) -> Vec<(usize, usize)> {
        let mut out = Vec::new();
        for n in 0..8 {
            let j = self.attrs.iter().position(|a| a.semantic == format!("JOINTS_{n}"));
            let w = self.attrs.iter().position(|a| a.semantic == format!("WEIGHTS_{n}"));
            match (j, w) {
                (Some(j), Some(w)) => out.push((j, w)),
                _ => break,
            }
        }
        out
    }

    /// All influences (joint, weight) of a vertex, over all sets.
    pub fn influences(&self, v: usize) -> Vec<(u32, f32)> {
        let mut out = Vec::new();
        for (ji, wi) in self.skin_sets() {
            let j = self.attrs[ji].row(v);
            let w = self.attrs[wi].row(v);
            for k in 0..j.len().min(w.len()) {
                if w[k] > 0.0 {
                    out.push((j[k] as u32, w[k]));
                }
            }
        }
        out
    }

    /// Blend influences of vertices, keep the strongest 4 * sets, renormalize.
    fn blend_skin(&self, parts: &[(usize, f32)]) -> Option<Vec<(u32, f32)>> {
        let sets = self.skin_sets();
        if sets.is_empty() {
            return None;
        }
        let mut acc: Vec<(u32, f32)> = Vec::new();
        for &(v, w) in parts {
            for (j, wj) in self.influences(v) {
                match acc.iter_mut().find(|x| x.0 == j) {
                    Some(x) => x.1 += wj * w,
                    None => acc.push((j, wj * w)),
                }
            }
        }
        Some(normalize_influences(acc, sets.len() * 4))
    }

    /// Write influences for a vertex (sorted, top `4 * sets`, renormalized).
    pub fn set_influences(&mut self, v: usize, inf: Vec<(u32, f32)>) {
        let sets = self.skin_sets();
        let rows = normalize_influences(inf, sets.len() * 4);
        for (si, (ji, wi)) in sets.iter().enumerate() {
            for k in 0..4 {
                let (j, w) = rows.get(si * 4 + k).copied().unwrap_or((0, 0.0));
                self.attrs[*ji].data[v * 4 + k] = j as f32;
                self.attrs[*wi].data[v * 4 + k] = w;
            }
        }
    }

    /// Append another mesh (attributes missing on one side get default rows).
    pub fn append(&mut self, other: &MeshData) {
        let base = self.vertex_count() as u32;
        let n_self = self.vertex_count();
        let n_other = other.vertex_count();
        let mut names: Vec<(String, usize)> = self.attrs.iter().map(|a| (a.semantic.clone(), a.comps)).collect();
        for a in &other.attrs {
            if !names.iter().any(|(s, _)| *s == a.semantic) {
                names.push((a.semantic.clone(), a.comps));
            }
        }
        // Move the attributes of `self` out (no copy of all the data for each append: a join of many
        // objects was quadratic). A semantic that comes again later in `names` gets a copy, as before.
        let mut own = std::mem::take(&mut self.attrs);
        let mut out = Vec::new();
        for (k, (s, c)) in names.iter().enumerate() {
            let (s, c) = (s.as_str(), *c);
            let mut merged = match own.iter().position(|a| a.semantic == s) {
                Some(i) if names[k + 1..].iter().any(|(t, _)| *t == s) => own[i].clone(),
                Some(i) => own.remove(i),
                None => {
                    let (ct, norm) = other.attr(s).map(|a| (a.component_type, a.normalized)).unwrap_or(default_format(s));
                    Attribute { semantic: s.to_string(), comps: c, data: default_row(s, c).repeat(n_self), component_type: ct, normalized: norm }
                }
            };
            match other.attr(s) {
                Some(o) if o.comps == merged.comps => merged.data.extend_from_slice(&o.data),
                _ => merged.data.extend(default_row(s, merged.comps).repeat(n_other)),
            }
            out.push(merged);
        }
        self.attrs = out;
        // Morph targets only survive when both sides have the same count.
        if self.targets.len() != other.targets.len() {
            self.targets.clear();
        } else {
            for (t, o) in self.targets.iter_mut().zip(other.targets.iter()) {
                for a in t.iter_mut() {
                    match o.iter().find(|x| x.semantic == a.semantic) {
                        Some(x) => a.data.extend_from_slice(&x.data),
                        None => a.data.extend(std::iter::repeat_n(0.0, n_other * a.comps)),
                    }
                }
            }
        }
        self.indices.extend(other.indices.iter().map(|i| i + base));
    }

    /// Transform positions, normals and tangents by a matrix (double precision).
    pub fn transform(&mut self, m: DMat4) {
        let nm = DMat3::from_mat4(m).inverse().transpose();
        let flip = DMat3::from_mat4(m).determinant() < 0.0;
        for a in self.attrs.iter_mut() {
            match a.semantic.as_str() {
                "POSITION" => {
                    for i in 0..a.len() {
                        let p = a.vec3(i).as_dvec3();
                        a.set_vec3(i, m.transform_point3(p).as_vec3());
                    }
                }
                "NORMAL" => {
                    for i in 0..a.len() {
                        let n = (nm * a.vec3(i).as_dvec3()).normalize_or_zero();
                        a.set_vec3(i, n.as_vec3());
                    }
                }
                "TANGENT" => {
                    for i in 0..a.len() {
                        let r = a.row(i);
                        let t = DVec3::new(r[0] as f64, r[1] as f64, r[2] as f64);
                        let t = m.transform_vector3(t).normalize_or_zero();
                        let row = a.row_mut(i);
                        row[0] = t.x as f32;
                        row[1] = t.y as f32;
                        row[2] = t.z as f32;
                    }
                }
                _ => {}
            }
        }
        for t in self.targets.iter_mut() {
            for a in t.iter_mut() {
                for i in 0..a.len() {
                    let v = a.vec3(i).as_dvec3();
                    let r = match a.semantic.as_str() {
                        "POSITION" | "TANGENT" => m.transform_vector3(v),
                        _ => nm * v,
                    };
                    a.set_vec3(i, r.as_vec3());
                }
            }
        }
        if flip {
            self.flip_winding();
        }
    }

    pub fn flip_winding(&mut self) {
        if self.mode != 4 {
            return;
        }
        for t in self.indices.chunks_exact_mut(3) {
            t.swap(1, 2);
        }
    }

    /// Axis-aligned bounds of the positions (glTF axes, local space).
    pub fn bounds(&self) -> Option<(Vec3, Vec3)> {
        let a = self.attr("POSITION")?;
        if a.is_empty() {
            return None;
        }
        let mut lo = Vec3::splat(f32::INFINITY);
        let mut hi = Vec3::splat(f32::NEG_INFINITY);
        for i in 0..a.len() {
            let p = a.vec3(i);
            lo = lo.min(p);
            hi = hi.max(p);
        }
        Some((lo, hi))
    }
}

/// Sort by weight, keep `max` entries, renormalize to sum 1 (zero weights get joint 0).
pub fn normalize_influences(mut inf: Vec<(u32, f32)>, max: usize) -> Vec<(u32, f32)> {
    inf.retain(|x| x.1 > 0.0 && x.1.is_finite());
    inf.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal).then(a.0.cmp(&b.0)));
    inf.truncate(max);
    let s: f32 = inf.iter().map(|x| x.1).sum();
    if s > 0.0 {
        inf.iter_mut().for_each(|x| x.1 /= s);
    }
    inf
}
