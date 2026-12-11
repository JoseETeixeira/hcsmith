//! Scene: the glTF document plus helpers for objects (nodes with a mesh), primitives, materials,
//! images and skins. Storage is glTF (Y-up). Op parameters and reports are Z-up: see `axes`.

use crate::gltf::{self, Accessor, GltfData, Image};
use crate::mesh::{Attribute, MeshData};
use crate::{Error, Result};
use glam::{DMat4, DQuat, DVec3};
use serde_json::{Map, Value, json};
use std::path::{Path, PathBuf};

/// Z-up (op API, Blender) <-> Y-up (glTF storage) axis conversion. A Z-up point (x, y, z) is the
/// glTF point (x, z, -y).
pub mod axes {
    use glam::{DMat4, DVec3, Vec3};
    pub fn zup_to_gltf(p: DVec3) -> DVec3 {
        DVec3::new(p.x, p.z, -p.y)
    }
    pub fn gltf_to_zup(p: DVec3) -> DVec3 {
        DVec3::new(p.x, -p.z, p.y)
    }
    pub fn gltf_to_zup_f(p: Vec3) -> Vec3 {
        Vec3::new(p.x, -p.z, p.y)
    }
    pub fn zup_to_gltf_f(p: Vec3) -> Vec3 {
        Vec3::new(p.x, p.z, -p.y)
    }
    /// Matrix that maps Z-up coordinates to glTF coordinates.
    pub fn zup_to_gltf_matrix() -> DMat4 {
        DMat4::from_cols_array(&[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
    }
    /// Conjugate a Z-up transform into glTF space: G * M * G^-1.
    pub fn zup_matrix_to_gltf(m: DMat4) -> DMat4 {
        let g = zup_to_gltf_matrix();
        g * m * g.inverse()
    }
}

/// One drawn mesh: a node with a mesh and its world matrix (glTF space).
#[derive(Clone, Debug)]
pub struct Instance {
    pub node: usize,
    pub mesh: usize,
    pub skin: Option<usize>,
    pub world: DMat4,
}

#[derive(Clone, Debug, Default)]
pub struct Scene {
    pub data: GltfData,
    pub source: Option<PathBuf>,
    /// Source data of a non-glTF import (OBJ, PLY): see `ImportCache`.
    pub import_cache: ImportCache,
}

/// Data of a non-glTF import that glTF cannot hold: the source mesh topology (glTF splits vertices at
/// UV and normal seams) and the Blender object values (location, Euler rotation, scale). The format
/// exporters use an entry only while its key is equal: a key is a hash of the glTF mesh data or of the
/// node transform, so an op that changes the mesh or the transform makes the exporter read glTF again.
#[derive(Clone, Debug, Default)]
pub struct ImportCache {
    pub meshes: Vec<(u64, crate::topomesh::TopoMesh)>,
    /// (node transform key, Blender object values: location, XYZ Euler, scale).
    pub objects: Vec<(u64, [[f32; 3]; 3])>,
}

/// Local matrix of a node JSON object (glTF space). One pass over the keys of the node, not one map lookup
/// for each of matrix, translation, rotation and scale.
fn node_local_of(n: &Value) -> DMat4 {
    let (mut mat, mut tr, mut rot, mut sc) = (None, None, None, None);
    for (k, v) in n.as_object().into_iter().flatten() {
        match k.as_str() {
            "matrix" => mat = Some(v),
            "translation" => tr = Some(v),
            "rotation" => rot = Some(v),
            "scale" => sc = Some(v),
            _ => {}
        }
    }
    if let Some(m) = mat.and_then(|v| v.as_array()) {
        let mut a = [0.0f64; 16];
        for (k, x) in m.iter().enumerate().take(16) {
            a[k] = x.as_f64().unwrap_or(0.0);
        }
        return DMat4::from_cols_array(&a);
    }
    let v3 = |x: Option<&Value>, d: DVec3| -> DVec3 {
        x.and_then(|v| v.as_array()).map(|a| DVec3::new(a[0].as_f64().unwrap_or(0.0), a[1].as_f64().unwrap_or(0.0), a[2].as_f64().unwrap_or(0.0))).unwrap_or(d)
    };
    let t = v3(tr, DVec3::ZERO);
    let s = v3(sc, DVec3::ONE);
    let r = rot
        .and_then(|v| v.as_array())
        .map(|a| DQuat::from_xyzw(a[0].as_f64().unwrap_or(0.0), a[1].as_f64().unwrap_or(0.0), a[2].as_f64().unwrap_or(0.0), a[3].as_f64().unwrap_or(1.0)))
        .unwrap_or(DQuat::IDENTITY);
    DMat4::from_scale_rotation_translation(s, r, t)
}

fn arr<'a>(doc: &'a Value, key: &str) -> &'a [Value] {
    doc.get(key).and_then(|v| v.as_array()).map(|v| v.as_slice()).unwrap_or(&[])
}

impl Scene {
    pub fn new() -> Scene {
        let doc = json!({
            "asset": {"version": "2.0", "generator": "hcsmith"},
            "scene": 0,
            "scenes": [{"name": "Scene", "nodes": []}],
        });
        Scene { data: GltfData { doc, accessors: vec![], images: vec![], warnings: vec![] }, source: None, import_cache: ImportCache::default() }
    }

    pub fn load(path: &Path) -> Result<Scene> {
        let mut data = gltf::read_path(path)?;
        let doc = data.doc.as_object_mut().unwrap();
        if !doc.contains_key("scenes") {
            doc.insert("scenes".into(), json!([{"nodes": []}]));
        }
        Ok(Scene { data, source: Some(path.to_path_buf()), import_cache: ImportCache::default() })
    }

    /// Hash of the glTF data of a mesh: the primitives JSON and the bytes of each accessor that they use.
    pub fn mesh_key(&self, mesh: usize) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        let prims = self.meshes().get(mesh).and_then(|m| m.get("primitives")).cloned().unwrap_or(Value::Null);
        prims.to_string().hash(&mut h);
        let mut acc = Vec::new();
        for p in prims.as_array().into_iter().flatten() {
            acc.extend(p.get("attributes").and_then(|a| a.as_object()).into_iter().flat_map(|a| a.values()).filter_map(|v| v.as_u64()));
            acc.extend(p.get("indices").and_then(|v| v.as_u64()));
            for t in p.get("targets").and_then(|v| v.as_array()).into_iter().flatten() {
                acc.extend(t.as_object().into_iter().flat_map(|a| a.values()).filter_map(|v| v.as_u64()));
            }
        }
        for a in acc {
            if let Some(x) = self.data.accessors.get(a as usize) {
                (x.component_type, &x.ty, x.count, &x.data).hash(&mut h);
            }
        }
        h.finish()
    }

    /// Hash of the local transform JSON of a node.
    pub fn node_key(&self, node: usize) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        if let Some(n) = self.nodes().get(node) {
            for k in ["translation", "rotation", "scale", "matrix"] {
                n.get(k).map(|v| v.to_string()).hash(&mut h);
            }
        }
        h.finish()
    }

    /// The source mesh of an import, if the glTF mesh did not change since the import.
    pub fn source_mesh(&self, mesh: usize) -> Option<&crate::topomesh::TopoMesh> {
        let k = self.mesh_key(mesh);
        self.import_cache.meshes.iter().find(|(key, _)| *key == k).map(|(_, m)| m)
    }

    /// The Blender object values of an import, if the node transform did not change since the import.
    pub fn source_object(&self, node: usize) -> Option<[[f32; 3]; 3]> {
        let k = self.node_key(node);
        self.import_cache.objects.iter().find(|(key, _)| *key == k).map(|(_, v)| *v)
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        gltf::write_path(&self.data, path)
    }

    pub fn doc(&self) -> &Value {
        &self.data.doc
    }
    pub fn doc_mut(&mut self) -> &mut Value {
        &mut self.data.doc
    }

    /// Mutable JSON array at `key`, created when missing.
    pub fn array_mut(&mut self, key: &str) -> &mut Vec<Value> {
        let o = self.data.doc.as_object_mut().expect("root object");
        if !o.get(key).map(|v| v.is_array()).unwrap_or(false) {
            o.insert(key.into(), json!([]));
        }
        o.get_mut(key).unwrap().as_array_mut().unwrap()
    }

    pub fn nodes(&self) -> &[Value] {
        arr(&self.data.doc, "nodes")
    }
    pub fn meshes(&self) -> &[Value] {
        arr(&self.data.doc, "meshes")
    }
    pub fn materials(&self) -> &[Value] {
        arr(&self.data.doc, "materials")
    }
    pub fn skins(&self) -> &[Value] {
        arr(&self.data.doc, "skins")
    }
    pub fn animations(&self) -> &[Value] {
        arr(&self.data.doc, "animations")
    }
    pub fn textures(&self) -> &[Value] {
        arr(&self.data.doc, "textures")
    }
    pub fn image_json(&self) -> &[Value] {
        arr(&self.data.doc, "images")
    }

    pub fn node_name(&self, i: usize) -> String {
        self.nodes().get(i).and_then(|n| n.get("name")).and_then(|v| v.as_str()).map(|s| s.to_string()).unwrap_or_else(|| format!("node{i}"))
    }
    pub fn material_name(&self, i: usize) -> String {
        self.materials().get(i).and_then(|n| n.get("name")).and_then(|v| v.as_str()).map(|s| s.to_string()).unwrap_or_else(|| format!("material{i}"))
    }

    /// Local matrix of a node (glTF space).
    pub fn node_local(&self, i: usize) -> DMat4 {
        node_local_of(&self.nodes()[i])
    }

    /// Parent of each node (None for roots).
    pub fn parents(&self) -> Vec<Option<usize>> {
        let n = self.nodes().len();
        let mut p = vec![None; n];
        for (i, node) in self.nodes().iter().enumerate() {
            for c in node.get("children").and_then(|v| v.as_array()).into_iter().flatten() {
                if let Some(c) = c.as_u64() {
                    if (c as usize) < n {
                        p[c as usize] = Some(i);
                    }
                }
            }
        }
        p
    }

    /// World matrices of all nodes (glTF space).
    pub fn world_matrices(&self) -> Vec<DMat4> {
        let nodes = self.nodes();
        let n = nodes.len();
        let parents = self.parents();
        let mut w: Vec<Option<DMat4>> = vec![None; n];
        fn get(i: usize, nodes: &[Value], parents: &[Option<usize>], w: &mut Vec<Option<DMat4>>, depth: usize) -> DMat4 {
            if let Some(m) = w[i] {
                return m;
            }
            let local = node_local_of(&nodes[i]);
            let m = match parents[i] {
                Some(p) if depth < 1000 => get(p, nodes, parents, w, depth + 1) * local,
                _ => local,
            };
            w[i] = Some(m);
            m
        }
        (0..n).map(|i| get(i, nodes, &parents, &mut w, 0)).collect()
    }

    /// Nodes that the active scene shows (all descendants of its root nodes). When the file has no
    /// scene, all nodes count.
    pub fn visible_nodes(&self) -> Vec<bool> {
        let n = self.nodes().len();
        let si = self.data.doc.get("scene").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
        let roots: Vec<usize> = arr(&self.data.doc, "scenes")
            .get(si)
            .and_then(|s| s.get("nodes"))
            .and_then(|v| v.as_array())
            .map(|a| a.iter().filter_map(|x| x.as_u64().map(|x| x as usize)).collect())
            .unwrap_or_default();
        if arr(&self.data.doc, "scenes").is_empty() {
            return vec![true; n];
        }
        let mut vis = vec![false; n];
        let mut stack = roots;
        let nodes = self.nodes();
        while let Some(i) = stack.pop() {
            if i >= n || vis[i] {
                continue;
            }
            vis[i] = true;
            for c in nodes[i].get("children").and_then(|v| v.as_array()).into_iter().flatten() {
                if let Some(c) = c.as_u64() {
                    stack.push(c as usize);
                }
            }
        }
        vis
    }

    /// All nodes with a mesh in the active scene, with world matrices.
    pub fn instances(&self) -> Vec<Instance> {
        let w = self.world_matrices();
        let vis = self.visible_nodes();
        let mut out = Vec::new();
        for (i, n) in self.nodes().iter().enumerate() {
            if !vis[i] {
                continue;
            }
            if let Some(m) = n.get("mesh").and_then(|v| v.as_u64()) {
                out.push(Instance {
                    node: i,
                    mesh: m as usize,
                    skin: n.get("skin").and_then(|v| v.as_u64()).map(|s| s as usize),
                    world: w[i],
                });
            }
        }
        out
    }

    /// Object names (nodes with a mesh), in node order.
    pub fn object_names(&self) -> Vec<String> {
        self.instances().iter().map(|i| self.node_name(i.node)).collect()
    }

    /// Find an object (node with a mesh) by name. The error lists the valid names.
    pub fn find_object(&self, name: &str) -> Result<usize> {
        for inst in self.instances() {
            if self.node_name(inst.node) == name {
                return Ok(inst.node);
            }
        }
        let names = self.object_names();
        Err(Error::msg(format!("no object named '{name}'. Objects: {}", if names.is_empty() { "(none)".into() } else { names.join(", ") })))
    }

    /// Objects selected by a name, a glob with '*', or "*" / "" for all.
    pub fn select_objects(&self, pattern: &str) -> Result<Vec<usize>> {
        let insts = self.instances();
        if pattern.is_empty() || pattern == "*" {
            return Ok(insts.iter().map(|i| i.node).collect());
        }
        let out: Vec<usize> = insts.iter().filter(|i| glob_match(pattern, &self.node_name(i.node))).map(|i| i.node).collect();
        if out.is_empty() {
            let names = self.object_names();
            return Err(Error::msg(format!("no object matches '{pattern}'. Objects: {}", if names.is_empty() { "(none)".into() } else { names.join(", ") })));
        }
        Ok(out)
    }

    /// `select_objects` for each pattern in order, each node once (first match wins). Same result and the
    /// same error as a loop over `select_objects`, but with one scene walk: the instances and the names are
    /// read once, and a name with no '*' or '?' is a hash lookup. Technique from Angelo 2.3.0
    /// (`editors/object/object_add.cc`, `object_delete_exec`, GPL-2.0-or-later): one pass over the scene
    /// for all the selected objects, not one scan for each object.
    pub fn select_objects_many(&self, patterns: &[String]) -> Result<Vec<usize>> {
        let insts = self.instances();
        let names: Vec<String> = insts.iter().map(|i| self.node_name(i.node)).collect();
        let mut by_name: std::collections::HashMap<&str, Vec<usize>> = std::collections::HashMap::new();
        for (inst, name) in insts.iter().zip(&names) {
            by_name.entry(name.as_str()).or_default().push(inst.node);
        }
        let mut out = Vec::new();
        let mut seen = std::collections::HashSet::new();
        for pattern in patterns {
            let found: Vec<usize> = if pattern.is_empty() || pattern == "*" {
                insts.iter().map(|i| i.node).collect()
            } else if !pattern.contains(['*', '?']) {
                by_name.get(pattern.as_str()).cloned().unwrap_or_default()
            } else {
                insts.iter().zip(&names).filter(|(_, n)| glob_match(pattern, n)).map(|(i, _)| i.node).collect()
            };
            if found.is_empty() && !(pattern.is_empty() || pattern == "*") {
                return Err(Error::msg(format!("no object matches '{pattern}'. Objects: {}", if names.is_empty() { "(none)".into() } else { names.join(", ") })));
            }
            for n in found {
                if seen.insert(n) {
                    out.push(n);
                }
            }
        }
        Ok(out)
    }

    pub fn node_mesh(&self, node: usize) -> Option<usize> {
        self.nodes().get(node)?.get("mesh")?.as_u64().map(|m| m as usize)
    }
    pub fn node_skin(&self, node: usize) -> Option<usize> {
        self.nodes().get(node)?.get("skin")?.as_u64().map(|m| m as usize)
    }
    pub fn prim_count(&self, mesh: usize) -> usize {
        self.meshes().get(mesh).and_then(|m| m.get("primitives")).and_then(|p| p.as_array()).map(|p| p.len()).unwrap_or(0)
    }

    /// Number of nodes that use a mesh.
    pub fn mesh_users(&self, mesh: usize) -> usize {
        self.nodes().iter().filter(|n| n.get("mesh").and_then(|v| v.as_u64()) == Some(mesh as u64)).count()
    }

    /// `mesh_users` of each mesh (index = mesh), from one pass over the nodes. For a loop over many
    /// objects with `make_mesh_unique_counted`. A node mesh index out of range (invalid file) is counted
    /// too, up to the largest index that a copy can take (one new mesh for each node at most): the vector
    /// is then longer than the mesh list, so a copy that takes that index is shared with the node, as
    /// `mesh_users` gives it. A larger index is not counted (it must not set the size of the vector).
    pub fn mesh_user_counts(&self) -> Vec<usize> {
        let mut users = vec![0; self.meshes().len()];
        let limit = self.meshes().len() + self.nodes().len();
        for m in self.nodes().iter().filter_map(|n| n.get("mesh").and_then(|v| v.as_u64())) {
            let Ok(m) = usize::try_from(m) else { continue };
            if m >= limit {
                continue;
            }
            if m >= users.len() {
                users.resize(m + 1, 0);
            }
            users[m] += 1;
        }
        users
    }

    /// Make the mesh of a node private (copy it when other nodes share it). Returns the mesh index.
    /// Error if the node refers to a mesh that does not exist.
    pub fn make_mesh_unique(&mut self, node: usize) -> Result<usize> {
        let mut users = self.mesh_user_counts();
        self.make_mesh_unique_counted(node, &mut users)
    }

    /// `make_mesh_unique` with the counts of `mesh_user_counts`, which this call keeps current. A loop
    /// over many objects reads the counts once, not one node walk for each object (quadratic). The
    /// counts must be current: between the calls, no other change may add, remove or reassign a mesh.
    /// Error if the node refers to a mesh that does not exist.
    pub fn make_mesh_unique_counted(&mut self, node: usize, users: &mut Vec<usize>) -> Result<usize> {
        debug_assert!(users.len() >= self.meshes().len(), "mesh user counts are not current");
        let m = self.node_mesh(node).ok_or_else(|| Error::msg(format!("node '{}' has no mesh", self.node_name(node))))?;
        if m >= self.meshes().len() {
            return Err(Error::msg(format!("node '{}' refers to mesh {m}, which does not exist", self.node_name(node))));
        }
        if users[m] <= 1 {
            return Ok(m);
        }
        let copy = self.meshes()[m].clone();
        let meshes = self.array_mut("meshes");
        meshes.push(copy);
        let nm = meshes.len() - 1;
        self.array_mut("nodes")[node]["mesh"] = json!(nm);
        users[m] -= 1;
        // A node that already refers to the index `nm` (invalid file) shares the new mesh with this node.
        match users.get_mut(nm) {
            Some(u) => *u += 1,
            None => users.push(1),
        }
        Ok(nm)
    }

    pub fn add_accessor(&mut self, a: Accessor) -> usize {
        self.data.accessors.push(a);
        self.data.accessors.len() - 1
    }

    /// Decode one primitive. Strips and fans become triangle lists.
    pub fn read_prim(&self, mesh: usize, prim: usize) -> Result<MeshData> {
        let p = self
            .meshes()
            .get(mesh)
            .and_then(|m| m.get("primitives"))
            .and_then(|v| v.as_array())
            .and_then(|v| v.get(prim))
            .ok_or_else(|| Error::msg(format!("mesh {mesh} has no primitive {prim}")))?;
        let accs = &self.data.accessors;
        let get = |i: &Value| -> Result<&Accessor> {
            let i = i.as_u64().ok_or_else(|| Error::msg("accessor reference is not a number"))? as usize;
            accs.get(i).ok_or_else(|| Error::msg(format!("accessor {i} does not exist")))
        };
        let mut attrs = Vec::new();
        if let Some(o) = p.get("attributes").and_then(|v| v.as_object()) {
            for (k, v) in o {
                let a = get(v)?;
                attrs.push(Attribute { semantic: k.clone(), comps: a.comps(), data: a.to_f32(), component_type: a.component_type, normalized: a.normalized });
            }
        }
        // POSITION first (helps readers).
        attrs.sort_by_key(|a| if a.semantic == "POSITION" { 0 } else { 1 });
        let mut targets = Vec::new();
        for t in p.get("targets").and_then(|v| v.as_array()).into_iter().flatten() {
            let mut ta = Vec::new();
            if let Some(o) = t.as_object() {
                for (k, v) in o {
                    let a = get(v)?;
                    ta.push(Attribute { semantic: k.clone(), comps: a.comps(), data: a.to_f32(), component_type: a.component_type, normalized: a.normalized });
                }
            }
            targets.push(ta);
        }
        let nv = attrs.iter().find(|a| a.semantic == "POSITION").map(|a| a.len()).unwrap_or(0);
        let mut indices: Vec<u32> = match p.get("indices") {
            Some(i) => get(i)?.to_u32(),
            None => (0..nv as u32).collect(),
        };
        let mut mode = p.get("mode").and_then(|v| v.as_u64()).unwrap_or(4) as u32;
        if mode == 5 {
            // Triangle strip.
            let mut t = Vec::new();
            for k in 2..indices.len() {
                let (a, b, c) = (indices[k - 2], indices[k - 1], indices[k]);
                if k % 2 == 0 { t.extend_from_slice(&[a, b, c]) } else { t.extend_from_slice(&[b, a, c]) }
            }
            indices = t;
            mode = 4;
        } else if mode == 6 {
            let mut t = Vec::new();
            for k in 2..indices.len() {
                t.extend_from_slice(&[indices[0], indices[k - 1], indices[k]]);
            }
            indices = t;
            mode = 4;
        }
        if indices.iter().any(|&i| i as usize >= nv) {
            return Err(Error::msg(format!("mesh {mesh} primitive {prim}: an index is out of range ({nv} vertices)")));
        }
        Ok(MeshData { attrs, targets, indices, mode, material: p.get("material").and_then(|v| v.as_u64()).map(|m| m as usize) })
    }

    fn encode_attr(a: &Attribute) -> Accessor {
        Accessor::from_f32(a.component_type, a.comps, a.normalized, &a.data)
    }

    /// Build the JSON of a primitive from mesh data (new accessors). `keep` gives the old primitive
    /// JSON, whose other fields (extras, extensions) stay.
    fn prim_json(&mut self, md: &MeshData, keep: Option<&Value>) -> Value {
        let mut p = Map::new();
        let mut attrs = Map::new();
        for a in &md.attrs {
            let mut acc = Self::encode_attr(a);
            if a.semantic == "POSITION" {
                let (l, h) = acc.compute_min_max();
                acc.min = Some(l);
                acc.max = Some(h);
            }
            let i = self.add_accessor(acc);
            attrs.insert(a.semantic.clone(), json!(i));
        }
        p.insert("attributes".into(), Value::Object(attrs));
        let nv = md.vertex_count();
        let ii = self.add_accessor(Accessor::from_u32_indices(&md.indices, nv));
        p.insert("indices".into(), json!(ii));
        if let Some(m) = md.material {
            p.insert("material".into(), json!(m));
        }
        p.insert("mode".into(), json!(md.mode));
        if !md.targets.is_empty() {
            let mut ts = Vec::new();
            for t in &md.targets {
                let mut o = Map::new();
                for a in t {
                    let mut acc = Self::encode_attr(a);
                    if a.semantic == "POSITION" {
                        let (l, h) = acc.compute_min_max();
                        acc.min = Some(l);
                        acc.max = Some(h);
                    }
                    let i = self.add_accessor(acc);
                    o.insert(a.semantic.clone(), json!(i));
                }
                ts.push(Value::Object(o));
            }
            p.insert("targets".into(), Value::Array(ts));
        }
        if let Some(old) = keep.and_then(|v| v.as_object()) {
            for (k, v) in old {
                if !matches!(k.as_str(), "attributes" | "indices" | "material" | "mode" | "targets") {
                    p.insert(k.clone(), v.clone());
                }
            }
            // The n-gon flag is no longer true after a triangle edit.
            if let Some(ext) = p.get_mut("extensions").and_then(|e| e.as_object_mut()) {
                ext.remove("FB_ngon_encoding");
            }
            if p.get("extensions").and_then(|e| e.as_object()).map(|e| e.is_empty()).unwrap_or(false) {
                p.remove("extensions");
            }
        }
        Value::Object(p)
    }

    /// Replace one primitive with new data (new accessors; the old ones drop on save when unused).
    pub fn write_prim(&mut self, mesh: usize, prim: usize, md: &MeshData) -> Result<()> {
        let old = self
            .meshes()
            .get(mesh)
            .and_then(|m| m.get("primitives"))
            .and_then(|v| v.as_array())
            .and_then(|v| v.get(prim))
            .cloned()
            .ok_or_else(|| Error::msg(format!("mesh {mesh} has no primitive {prim}")))?;
        let pj = self.prim_json(md, Some(&old));
        self.array_mut("meshes")[mesh]["primitives"][prim] = pj;
        Ok(())
    }

    /// Replace all primitives of a mesh.
    pub fn write_mesh(&mut self, mesh: usize, prims: &[MeshData]) -> Result<()> {
        let olds: Vec<Value> = self.meshes()[mesh].get("primitives").and_then(|v| v.as_array()).cloned().unwrap_or_default();
        let mut out = Vec::new();
        for (k, md) in prims.iter().enumerate() {
            out.push(self.prim_json(md, olds.get(k)));
        }
        self.array_mut("meshes")[mesh]["primitives"] = Value::Array(out);
        Ok(())
    }

    /// Read all primitives of a mesh.
    pub fn read_mesh(&self, mesh: usize) -> Result<Vec<MeshData>> {
        (0..self.prim_count(mesh)).map(|p| self.read_prim(mesh, p)).collect()
    }

    /// Add an object (node + mesh) at the scene root. Returns the node index.
    pub fn add_object(&mut self, name: &str, prims: &[MeshData]) -> Result<usize> {
        let mut pj = Vec::new();
        for md in prims {
            pj.push(self.prim_json(md, None));
        }
        let meshes = self.array_mut("meshes");
        meshes.push(json!({"name": name, "primitives": pj}));
        let mi = meshes.len() - 1;
        let nodes = self.array_mut("nodes");
        nodes.push(json!({"name": name, "mesh": mi}));
        let ni = nodes.len() - 1;
        let si = self.data.doc.get("scene").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
        let scenes = self.array_mut("scenes");
        if scenes.is_empty() {
            scenes.push(json!({"nodes": []}));
        }
        let si = si.min(scenes.len() - 1);
        if !scenes[si].get("nodes").map(|v| v.is_array()).unwrap_or(false) {
            scenes[si]["nodes"] = json!([]);
        }
        scenes[si]["nodes"].as_array_mut().unwrap().push(json!(ni));
        if self.data.doc.get("scene").is_none() {
            self.data.doc["scene"] = json!(si);
        }
        Ok(ni)
    }

    /// Unique name: `base`, else `base.001`, ...
    pub fn unique_node_name(&self, base: &str) -> String {
        let names: std::collections::HashSet<String> = (0..self.nodes().len()).map(|i| self.node_name(i)).collect();
        if !names.contains(base) {
            return base.to_string();
        }
        for k in 1.. {
            let n = format!("{base}.{k:03}");
            if !names.contains(&n) {
                return n;
            }
        }
        unreachable!()
    }

    /// Material indices that the meshes of these nodes use (sorted, unique).
    pub fn materials_of_nodes(&self, nodes: &[usize]) -> Vec<usize> {
        let mut out = std::collections::BTreeSet::new();
        for &n in nodes {
            if let Some(m) = self.node_mesh(n) {
                if let Some(prims) = self.meshes().get(m).and_then(|v| v.get("primitives")).and_then(|v| v.as_array()) {
                    for p in prims {
                        if let Some(i) = p.get("material").and_then(|v| v.as_u64()) {
                            out.insert(i as usize);
                        }
                    }
                }
            }
        }
        out.into_iter().collect()
    }

    /// Remove nodes and fix every node reference (children, scenes, skins, animations).
    /// Children of a removed node move to its parent (or the scene root).
    /// Meshes that no node uses are removed. Materials, textures and images are KEPT: an op must
    /// not delete data that a later op can use (see `drop_unused_materials_of`).
    pub fn remove_nodes(&mut self, remove: &[usize]) -> Result<()> {
        let n = self.nodes().len();
        let rm: std::collections::HashSet<usize> = remove.iter().copied().filter(|&i| i < n).collect();
        if rm.is_empty() {
            return Ok(());
        }
        let parents = self.parents();
        // Re-parent children of removed nodes.
        let mut new_children: Vec<Vec<usize>> = self
            .nodes()
            .iter()
            .map(|nd| nd.get("children").and_then(|v| v.as_array()).map(|a| a.iter().filter_map(|x| x.as_u64().map(|x| x as usize)).collect()).unwrap_or_default())
            .collect();
        let mut extra_roots = Vec::new();
        for &r in &rm {
            let kids = new_children[r].clone();
            let mut p = parents[r];
            while let Some(pp) = p {
                if !rm.contains(&pp) {
                    break;
                }
                p = parents[pp];
            }
            for k in kids {
                if rm.contains(&k) {
                    continue;
                }
                match p {
                    Some(pp) => new_children[pp].push(k),
                    None => extra_roots.push((r, k)),
                }
            }
        }
        let mut map = vec![usize::MAX; n];
        let mut k = 0;
        for (i, m) in map.iter_mut().enumerate() {
            if !rm.contains(&i) {
                *m = k;
                k += 1;
            }
        }
        let remap_list = |list: &[usize]| -> Vec<Value> { list.iter().filter(|&&c| c < n && map[c] != usize::MAX).map(|&c| json!(map[c])).collect() };
        let old_nodes: Vec<Value> = self.nodes().to_vec();
        let mut nodes_out = Vec::new();
        for (i, mut nd) in old_nodes.into_iter().enumerate() {
            if rm.contains(&i) {
                continue;
            }
            let kids = remap_list(&new_children[i]);
            if let Some(o) = nd.as_object_mut() {
                if kids.is_empty() {
                    o.remove("children");
                } else {
                    o.insert("children".into(), Value::Array(kids));
                }
            }
            nodes_out.push(nd);
        }
        *self.array_mut("nodes") = nodes_out;
        // Scenes.
        let scenes = self.array_mut("scenes");
        for s in scenes.iter_mut() {
            let mut roots: Vec<usize> = s.get("nodes").and_then(|v| v.as_array()).map(|a| a.iter().filter_map(|x| x.as_u64().map(|x| x as usize)).collect()).unwrap_or_default();
            let mut add = Vec::new();
            for &(r, kid) in &extra_roots {
                if roots.contains(&r) {
                    add.push(kid);
                }
            }
            roots.extend(add);
            s["nodes"] = Value::Array(roots.iter().filter(|&&c| c < n && map[c] != usize::MAX).map(|&c| json!(map[c])).collect());
        }
        // Skins.
        for s in self.array_mut("skins").iter_mut() {
            if let Some(j) = s.get_mut("joints").and_then(|v| v.as_array_mut()) {
                for x in j.iter_mut() {
                    if let Some(c) = x.as_u64() {
                        let c = c as usize;
                        if c < n && map[c] != usize::MAX {
                            *x = json!(map[c]);
                        }
                    }
                }
            }
            if let Some(sk) = s.get("skeleton").and_then(|v| v.as_u64()) {
                let sk = sk as usize;
                if sk < n && map[sk] != usize::MAX {
                    s["skeleton"] = json!(map[sk]);
                } else if let Some(o) = s.as_object_mut() {
                    o.remove("skeleton");
                }
            }
        }
        // Animations: drop channels that target removed nodes.
        for a in self.array_mut("animations").iter_mut() {
            if let Some(ch) = a.get_mut("channels").and_then(|v| v.as_array_mut()) {
                ch.retain(|c| c.get("target").and_then(|t| t.get("node")).and_then(|v| v.as_u64()).map(|x| !rm.contains(&(x as usize))).unwrap_or(true));
                for c in ch.iter_mut() {
                    if let Some(x) = c.get("target").and_then(|t| t.get("node")).and_then(|v| v.as_u64()) {
                        c["target"]["node"] = json!(map[x as usize]);
                    }
                }
            }
        }
        self.drop_unused_meshes();
        Ok(())
    }

    /// Purge: drop ALL materials that no primitive uses, then textures, samplers and images that
    /// nothing uses. Index references are remapped. Only for an explicit purge request.
    pub fn drop_unused_materials(&mut self) {
        self.drop_unused_materials_in(None);
    }

    /// Drop only the given materials when no primitive uses them any more, then only the textures,
    /// samplers and images that only those dropped materials used. Use after `remove_nodes` with
    /// `materials_of_nodes` of the removed nodes (read before the removal).
    pub fn drop_unused_materials_of(&mut self, candidates: &[usize]) {
        if candidates.is_empty() {
            return;
        }
        self.drop_unused_materials_in(Some(candidates));
    }

    /// `None`: every unused item is a candidate. `Some(c)`: only materials in `c`, and only the
    /// textures / samplers / images that a dropped material (or dropped texture) referenced.
    fn drop_unused_materials_in(&mut self, candidates: Option<&[usize]>) {
        fn walk_key(v: &mut Value, key: &str, f: &mut dyn FnMut(&mut Value)) {
            match v {
                Value::Object(m) => {
                    for (k, x) in m.iter_mut() {
                        if k == key && x.is_u64() {
                            f(x);
                        } else {
                            walk_key(x, key, f);
                        }
                    }
                }
                Value::Array(a) => a.iter_mut().for_each(|x| walk_key(x, key, f)),
                _ => {}
            }
        }
        fn tex_refs(v: &mut Value, f: &mut dyn FnMut(&mut Value)) {
            match v {
                Value::Object(m) => {
                    for (k, x) in m.iter_mut() {
                        if k.to_ascii_lowercase().ends_with("texture") {
                            if let Some(i) = x.get_mut("index") {
                                f(i);
                            }
                        }
                        tex_refs(x, f);
                    }
                }
                Value::Array(a) => a.iter_mut().for_each(|x| tex_refs(x, f)),
                _ => {}
            }
        }
        // Compact `key` given a used mask; returns the old -> new map.
        fn compact(s: &mut Scene, key: &str, used: &[bool]) -> Option<Vec<usize>> {
            if used.iter().all(|&u| u) {
                return None;
            }
            let mut map = vec![usize::MAX; used.len()];
            let mut k = 0;
            for (i, &u) in used.iter().enumerate() {
                if u {
                    map[i] = k;
                    k += 1;
                }
            }
            let old: Vec<Value> = s.array_mut(key).drain(..).collect();
            *s.array_mut(key) = old.into_iter().enumerate().filter(|(i, _)| used[*i]).map(|(_, v)| v).collect();
            Some(map)
        }
        fn remap(map: Vec<usize>) -> impl FnMut(&mut Value) {
            move |x: &mut Value| {
                if let Some(i) = x.as_u64() {
                    if let Some(&n) = map.get(i as usize) {
                        if n != usize::MAX {
                            *x = json!(n);
                        }
                    }
                }
            }
        }
        // Materials.
        let nmat = self.materials().len();
        // Textures that a dropped material referenced (the only texture candidates when targeted).
        let mut tex_of_dropped: std::collections::HashSet<usize> = Default::default();
        if nmat > 0 {
            let mut used = vec![false; nmat];
            if let Some(c) = candidates {
                for (i, u) in used.iter_mut().enumerate() {
                    *u = !c.contains(&i);
                }
            }
            let mut meshes = self.meshes().to_vec();
            for m in meshes.iter_mut() {
                walk_key(m, "material", &mut |x| {
                    if let Some(i) = x.as_u64() {
                        if let Some(u) = used.get_mut(i as usize) {
                            *u = true;
                        }
                    }
                });
            }
            let mut mats = self.materials().to_vec();
            for (i, m) in mats.iter_mut().enumerate() {
                if !used[i] {
                    tex_refs(m, &mut |x| {
                        if let Some(t) = x.as_u64() {
                            tex_of_dropped.insert(t as usize);
                        }
                    });
                }
            }
            if let Some(map) = compact(self, "materials", &used) {
                let mut f = remap(map);
                for m in self.array_mut("meshes").iter_mut() {
                    walk_key(m, "material", &mut f);
                }
            }
        }
        // Textures.
        let ntex = self.textures().len();
        // Images and samplers that a dropped texture referenced.
        let mut img_of_dropped: std::collections::HashSet<usize> = Default::default();
        let mut samp_of_dropped: std::collections::HashSet<usize> = Default::default();
        if ntex > 0 {
            let mut used = vec![false; ntex];
            if candidates.is_some() {
                for (i, u) in used.iter_mut().enumerate() {
                    *u = !tex_of_dropped.contains(&i);
                }
            }
            let mut mats = self.materials().to_vec();
            for m in mats.iter_mut() {
                tex_refs(m, &mut |x| {
                    if let Some(i) = x.as_u64() {
                        if let Some(u) = used.get_mut(i as usize) {
                            *u = true;
                        }
                    }
                });
            }
            // Keep everything when other parts of the file may use textures.
            if self.doc().get("extensions").is_none() {
                let mut texs = self.textures().to_vec();
                for (i, t) in texs.iter_mut().enumerate() {
                    if !used[i] {
                        walk_key(t, "source", &mut |x| {
                            if let Some(k) = x.as_u64() {
                                img_of_dropped.insert(k as usize);
                            }
                        });
                        if let Some(k) = t.get("sampler").and_then(|v| v.as_u64()) {
                            samp_of_dropped.insert(k as usize);
                        }
                    }
                }
                if let Some(map) = compact(self, "textures", &used) {
                    let mut f = remap(map);
                    for m in self.array_mut("materials").iter_mut() {
                        tex_refs(m, &mut f);
                    }
                }
            }
        }
        // Images and samplers.
        let nimg = self.data.images.len();
        let nsamp = self.doc().get("samplers").and_then(|v| v.as_array()).map(|a| a.len()).unwrap_or(0);
        let mut used_i = vec![false; nimg];
        let mut used_s = vec![false; nsamp];
        if candidates.is_some() {
            for (i, u) in used_i.iter_mut().enumerate() {
                *u = !img_of_dropped.contains(&i);
            }
            for (i, u) in used_s.iter_mut().enumerate() {
                *u = !samp_of_dropped.contains(&i);
            }
        }
        let mut texs = self.textures().to_vec();
        for t in texs.iter_mut() {
            walk_key(t, "source", &mut |x| {
                if let Some(u) = x.as_u64().and_then(|i| used_i.get_mut(i as usize)) {
                    *u = true;
                }
            });
            if let Some(u) = t.get("sampler").and_then(|v| v.as_u64()).and_then(|i| used_s.get_mut(i as usize)) {
                *u = true;
            }
        }
        if self.doc().get("extensions").is_none() && nimg > 0 && !used_i.iter().all(|&u| u) {
            let old = std::mem::take(&mut self.data.images);
            self.data.images = old.into_iter().enumerate().filter(|(i, _)| used_i[*i]).map(|(_, v)| v).collect();
            if let Some(map) = compact(self, "images", &used_i) {
                let mut f = remap(map);
                for t in self.array_mut("textures").iter_mut() {
                    walk_key(t, "source", &mut f);
                }
            }
        }
        if nsamp > 0 {
            if let Some(map) = compact(self, "samplers", &used_s) {
                let mut f = remap(map);
                for t in self.array_mut("textures").iter_mut() {
                    if let Some(x) = t.get_mut("sampler") {
                        f(x);
                    }
                }
            }
        }
        for k in ["materials", "textures", "images", "samplers"] {
            if self.doc().get(k).and_then(|v| v.as_array()).map(|a| a.is_empty()).unwrap_or(false) {
                self.doc_mut().as_object_mut().unwrap().remove(k);
            }
        }
    }

    pub fn drop_unused_meshes(&mut self) {
        let nm = self.meshes().len();
        let mut used = vec![false; nm];
        for nd in self.nodes() {
            if let Some(m) = nd.get("mesh").and_then(|v| v.as_u64()) {
                if (m as usize) < nm {
                    used[m as usize] = true;
                }
            }
        }
        if used.iter().all(|&u| u) {
            return;
        }
        let mut map = vec![usize::MAX; nm];
        let mut k = 0;
        for i in 0..nm {
            if used[i] {
                map[i] = k;
                k += 1;
            }
        }
        let old: Vec<Value> = self.meshes().to_vec();
        *self.array_mut("meshes") = old.into_iter().enumerate().filter(|(i, _)| used[*i]).map(|(_, m)| m).collect();
        for nd in self.array_mut("nodes").iter_mut() {
            if let Some(m) = nd.get("mesh").and_then(|v| v.as_u64()) {
                nd["mesh"] = json!(map[m as usize]);
            }
        }
    }

    /// Find a material by name. The error lists the valid names.
    pub fn find_material(&self, name: &str) -> Result<usize> {
        for i in 0..self.materials().len() {
            if self.material_name(i) == name {
                return Ok(i);
            }
        }
        let names: Vec<String> = (0..self.materials().len()).map(|i| self.material_name(i)).collect();
        Err(Error::msg(format!("no material named '{name}'. Materials: {}", if names.is_empty() { "(none)".into() } else { names.join(", ") })))
    }

    /// Add a material JSON. Returns its index.
    pub fn add_material(&mut self, m: Value) -> usize {
        let mats = self.array_mut("materials");
        mats.push(m);
        mats.len() - 1
    }

    /// Add an image (encoded bytes) and a texture that uses it. Returns the texture index.
    pub fn add_texture(&mut self, name: &str, bytes: Vec<u8>) -> usize {
        let mime = gltf::sniff_mime(&bytes).to_string();
        self.data.images.push(Image { mime, bytes, missing_uri: None });
        let imgs = self.array_mut("images");
        imgs.push(json!({"name": name}));
        let ii = imgs.len() - 1;
        let tex = self.array_mut("textures");
        tex.push(json!({"source": ii}));
        tex.len() - 1
    }

    /// The image index that a material slot uses (for example "baseColorTexture").
    pub fn material_image(&self, material: usize, slot: &str) -> Option<(usize, usize)> {
        let m = self.materials().get(material)?;
        let t = if slot == "baseColorTexture" || slot == "metallicRoughnessTexture" { m.get("pbrMetallicRoughness")?.get(slot)? } else { m.get(slot)? };
        let ti = t.get("index")?.as_u64()? as usize;
        let uv = t.get("texCoord").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
        let tex = self.textures().get(ti)?;
        let src = tex
            .get("source")
            .and_then(|v| v.as_u64())
            .or_else(|| tex.get("extensions").and_then(|e| e.as_object()).and_then(|e| e.values().find_map(|x| x.get("source").and_then(|v| v.as_u64()))))?;
        Some((src as usize, uv))
    }

    /// Skin joints (node indices) and inverse bind matrices (glTF space).
    pub fn skin_joints(&self, skin: usize) -> Result<(Vec<usize>, Vec<DMat4>)> {
        let s = self.skins().get(skin).ok_or_else(|| Error::msg(format!("skin {skin} does not exist")))?;
        let joints: Vec<usize> = s.get("joints").and_then(|v| v.as_array()).map(|a| a.iter().filter_map(|x| x.as_u64().map(|x| x as usize)).collect()).unwrap_or_default();
        let ibm = match s.get("inverseBindMatrices").and_then(|v| v.as_u64()) {
            Some(ai) => {
                let a = self.data.accessors.get(ai as usize).ok_or_else(|| Error::msg("bad inverseBindMatrices accessor"))?;
                let f = a.to_f32();
                (0..a.count)
                    .map(|k| {
                        let mut c = [0.0f64; 16];
                        for (j, x) in c.iter_mut().enumerate() {
                            *x = f[k * 16 + j] as f64;
                        }
                        DMat4::from_cols_array(&c)
                    })
                    .collect()
            }
            None => vec![DMat4::IDENTITY; joints.len()],
        };
        Ok((joints, ibm))
    }
}

/// Simple glob: '*' matches any run of characters, '?' one character.
pub fn glob_match(pat: &str, s: &str) -> bool {
    let p: Vec<char> = pat.chars().collect();
    let t: Vec<char> = s.chars().collect();
    let (mut pi, mut ti, mut star, mut mark) = (0usize, 0usize, None::<usize>, 0usize);
    while ti < t.len() {
        if pi < p.len() && (p[pi] == '?' || p[pi] == t[ti]) {
            pi += 1;
            ti += 1;
        } else if pi < p.len() && p[pi] == '*' {
            star = Some(pi);
            mark = ti;
            pi += 1;
        } else if let Some(s) = star {
            pi = s + 1;
            mark += 1;
            ti = mark;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == '*' {
        pi += 1;
    }
    pi == p.len()
}

#[cfg(test)]
mod select_many_tests {
    use super::*;

    /// The loop that `select_objects_many` replaces (the old `sel` in builtin.rs).
    fn reference(s: &Scene, pats: &[String]) -> Result<Vec<usize>> {
        let mut out = Vec::new();
        for p in pats {
            for n in s.select_objects(p)? {
                if !out.contains(&n) {
                    out.push(n);
                }
            }
        }
        Ok(out)
    }

    #[test]
    fn select_objects_many_matches_the_loop() {
        let mut s = Scene::new();
        let tri = MeshData::from_positions(&[glam::Vec3::ZERO, glam::Vec3::X, glam::Vec3::Y], vec![0, 1, 2]);
        for name in ["Obj1", "Obj2", "Obj10", "Lamp", "obj1", "A?B", "A*B"] {
            s.add_object(name, std::slice::from_ref(&tri)).unwrap();
        }
        let cases: Vec<Vec<&str>> = vec![
            vec!["Obj1"],
            vec!["Obj2", "Obj1", "Obj2"],
            vec!["Obj*", "Obj1", "Lamp"],
            vec!["Obj?", "*"],
            vec![""],
            vec!["*", "Obj10"],
            vec!["A?B"],
            vec!["A*B", "Lamp"],
            vec!["Obj1", "Missing"],
            vec!["Nope*"],
            vec![],
        ];
        for c in cases {
            let pats: Vec<String> = c.iter().map(|x| x.to_string()).collect();
            let a = s.select_objects_many(&pats).map_err(|e| e.to_string());
            let b = reference(&s, &pats).map_err(|e| e.to_string());
            assert_eq!(a, b, "patterns {c:?}");
        }
    }
}
