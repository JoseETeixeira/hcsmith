//! Native mesh handle (`hcsmith._native.MeshData`): the Rust `TopoMesh` behind the Python
//! `hcsmith.types.Mesh`. All arrays go in and out as flat Python lists (or bytes for speed);
//! the Python layer gives them the bpy shape.

use hcsmith_core::topomesh::{AttrDomain, AttrType, ColorLayer, Domain, GenericAttr, NgonMethod, QuadMethod, TopoMesh};
use pyo3::buffer::{Element, PyBuffer};
use pyo3::exceptions::{PyIndexError, PyKeyError, PyValueError};
use pyo3::prelude::*;
use std::cell::RefCell;
use std::rc::Rc;

#[derive(Debug, Default)]
pub struct Slot {
    pub mesh: TopoMesh,
    /// The mesh changed after the load (a save must write it again).
    pub dirty: bool,
    /// Stable id inside one Scene (0 = not linked to a glTF mesh yet).
    pub uid: u64,
}

pub type SlotRef = Rc<RefCell<Slot>>;

#[pyclass(name = "MeshData", module = "hcsmith._native", unsendable)]
#[derive(Clone)]
pub struct MeshData {
    pub slot: SlotRef,
}

impl MeshData {
    pub fn new(mesh: TopoMesh) -> MeshData {
        MeshData { slot: Rc::new(RefCell::new(Slot { mesh, dirty: true, uid: 0 })) }
    }
    fn edit<R>(&self, f: impl FnOnce(&mut TopoMesh) -> R) -> R {
        let mut s = self.slot.borrow_mut();
        s.dirty = true;
        f(&mut s.mesh)
    }
    fn view<R>(&self, f: impl FnOnce(&TopoMesh) -> R) -> R {
        f(&self.slot.borrow().mesh)
    }
    /// The data of `t` in this mesh; the name and the material slots stay (`from_pydata([], [], [])`,
    /// then `append_raw` of `t`). On an error the mesh does not change.
    pub fn replace_keep_slots(&self, t: &TopoMesh) -> hcsmith_core::Result<()> {
        self.edit(|m| {
            let mut new = TopoMesh::from_pydata(&m.name, &[], &[], &[])?;
            new.materials = std::mem::take(&mut m.materials);
            new.append_raw(t);
            *m = new;
            Ok(())
        })
    }
}

fn flat3(v: &[[f32; 3]]) -> Vec<f32> {
    v.iter().flat_map(|x| x.iter().copied()).collect()
}
fn check_mask(n: usize, mask: &[bool], what: &str) -> PyResult<()> {
    if mask.len() != n {
        return Err(PyValueError::new_err(format!("{what}: mask has {} items, expected {n}", mask.len())));
    }
    Ok(())
}

/// Blender vertex normals (`Mesh::vert_normals()`: true normals, or the mix of the corner normals
/// when the mesh has custom normals).
pub fn vertex_normals(m: &TopoMesh) -> Vec<[f32; 3]> {
    m.vertex_normals_blender()
}

#[pymethods]
impl MeshData {
    #[new]
    #[pyo3(signature = (name="Mesh"))]
    fn py_new(name: &str) -> MeshData {
        MeshData::new(TopoMesh::new(name))
    }
    #[getter]
    fn name(&self) -> String {
        self.view(|m| m.name.clone())
    }
    #[setter]
    fn set_name(&self, v: String) {
        self.edit(|m| m.name = v)
    }
    #[getter]
    fn dirty(&self) -> bool {
        self.slot.borrow().dirty
    }
    #[getter]
    fn uid(&self) -> u64 {
        self.slot.borrow().uid
    }
    /// Python identity of the slot (two handles of one mesh compare equal).
    fn same(&self, other: PyRef<'_, MeshData>) -> bool {
        Rc::ptr_eq(&self.slot, &other.slot)
    }
    fn copy(&self) -> MeshData {
        MeshData::new(self.view(|m| m.clone()))
    }
    /// Replace all data of this mesh with the data of `other`; the name stays (Blender
    /// `BKE_mesh_nomain_to_mesh` in `modifier_apply`).
    fn assign(&self, other: PyRef<'_, MeshData>) {
        let t = other.view(|m| m.clone());
        self.edit(|m| {
            let name = std::mem::take(&mut m.name);
            *m = t;
            m.name = name;
        })
    }
    fn counts(&self) -> (usize, usize, usize, usize) {
        self.view(|m| (m.verts_len(), m.edges.len(), m.faces_len(), m.corners_len()))
    }
    // ---- vertices
    fn get_co(&self, i: usize) -> PyResult<[f32; 3]> {
        self.view(|m| m.positions.get(i).copied()).ok_or_else(|| PyIndexError::new_err("vertex index out of range"))
    }
    fn set_co(&self, i: usize, v: [f32; 3]) -> PyResult<()> {
        self.edit(|m| match m.positions.get_mut(i) {
            Some(p) => {
                *p = v;
                Ok(())
            }
            None => Err(PyIndexError::new_err("vertex index out of range")),
        })
    }
    fn positions(&self) -> Vec<f32> {
        self.view(|m| flat3(&m.positions))
    }
    fn set_positions(&self, flat: Vec<f32>) -> PyResult<()> {
        self.edit(|m| {
            if flat.len() != m.positions.len() * 3 {
                return Err(PyValueError::new_err(format!("positions: {} values, expected {}", flat.len(), m.positions.len() * 3)));
            }
            for (i, p) in m.positions.iter_mut().enumerate() {
                *p = [flat[i * 3], flat[i * 3 + 1], flat[i * 3 + 2]];
            }
            Ok(())
        })
    }
    fn vertex_normals(&self) -> Vec<f32> {
        self.view(|m| flat3(&vertex_normals(m)))
    }
    fn add_vertices(&self, count: usize) {
        self.edit(|m| {
            m.positions.extend(std::iter::repeat_n([0.0; 3], count));
            for a in m.attrs.iter_mut().filter(|a| a.domain == AttrDomain::Point) {
                a.extend_default(count);
            }
            if !m.dverts.is_empty() {
                m.dverts.extend(std::iter::repeat_n(Vec::new(), count));
            }
            for k in m.shape_keys.iter_mut() {
                k.co.extend(std::iter::repeat_n([0.0; 3], count));
            }
            for c in &mut m.color_layers {
                if c.domain == Domain::Point {
                    c.data.extend(std::iter::repeat_n([0.0, 0.0, 0.0, 1.0], count));
                }
            }
        })
    }
    // ---- edges
    fn edges(&self) -> Vec<u32> {
        self.view(|m| m.edges.iter().flat_map(|e| e.iter().copied()).collect())
    }
    fn edge_face_counts(&self) -> Vec<u32> {
        self.view(|m| m.edge_face_counts())
    }
    fn vert_face_counts(&self) -> Vec<u32> {
        self.view(|m| m.vert_face_counts())
    }
    // ---- faces and corners
    fn face_offsets(&self) -> Vec<u32> {
        self.view(|m| m.face_offsets.clone())
    }
    fn corner_verts(&self) -> Vec<u32> {
        self.view(|m| m.corner_verts.clone())
    }
    fn corner_edges(&self) -> Vec<u32> {
        self.view(|m| m.corner_edges.clone())
    }
    /// (loop_start, loop_total) of one face.
    fn face_range(&self, f: usize) -> PyResult<(u32, u32)> {
        self.view(|m| {
            if f >= m.faces_len() {
                return Err(PyIndexError::new_err("polygon index out of range"));
            }
            Ok((m.face_offsets[f], m.face_offsets[f + 1] - m.face_offsets[f]))
        })
    }
    fn face_verts(&self, f: usize) -> PyResult<Vec<u32>> {
        self.view(|m| if f < m.faces_len() { Ok(m.face_verts(f).to_vec()) } else { Err(PyIndexError::new_err("polygon index out of range")) })
    }
    fn corner_vert(&self, c: usize) -> PyResult<u32> {
        self.view(|m| m.corner_verts.get(c).copied()).ok_or_else(|| PyIndexError::new_err("loop index out of range"))
    }
    fn corner_edge(&self, c: usize) -> PyResult<u32> {
        self.view(|m| m.corner_edges.get(c).copied()).ok_or_else(|| PyIndexError::new_err("loop index out of range"))
    }
    fn edge(&self, e: usize) -> PyResult<[u32; 2]> {
        self.view(|m| m.edges.get(e).copied()).ok_or_else(|| PyIndexError::new_err("edge index out of range"))
    }
    fn material_index_at(&self, f: usize) -> PyResult<i32> {
        self.view(|m| m.material_index.get(f).copied().or(if f < m.faces_len() { Some(0) } else { None })).ok_or_else(|| PyIndexError::new_err("polygon index out of range"))
    }
    fn sharp_face_at(&self, f: usize) -> PyResult<bool> {
        self.view(|m| m.sharp_face.get(f).copied().or(if f < m.faces_len() { Some(false) } else { None })).ok_or_else(|| PyIndexError::new_err("polygon index out of range"))
    }
    fn material_index(&self) -> Vec<i32> {
        self.view(|m| m.material_index.clone())
    }
    fn set_material_index(&self, f: usize, v: i32) -> PyResult<()> {
        self.edit(|m| match m.material_index.get_mut(f) {
            Some(x) => {
                *x = v;
                Ok(())
            }
            None => Err(PyIndexError::new_err("polygon index out of range")),
        })
    }
    /// `MeshEdge.use_edge_sharp`: False when the mesh has no `sharp_edge` attribute.
    fn sharp_edge_at(&self, e: usize) -> PyResult<bool> {
        self.view(|m| (e < m.edges.len()).then(|| m.has_sharp_edge() && m.sharp_edge[e])).ok_or_else(|| PyIndexError::new_err("edge index out of range"))
    }
    /// Set `use_edge_sharp`: Blender 5.2 adds the `sharp_edge` attribute (all False) first, also
    /// for the value False (measured).
    fn set_sharp_edge(&self, e: usize, v: bool) -> PyResult<()> {
        self.edit(|m| {
            if e >= m.edges.len() {
                return Err(PyIndexError::new_err("edge index out of range"));
            }
            // the msc layer rule: the layer and its builtin_present flag together
            if !m.has_sharp_edge() {
                m.set_sharp_edge(vec![false; m.edges.len()]);
            }
            m.sharp_edge[e] = v;
            Ok(())
        })
    }
    fn sharp_face(&self) -> Vec<bool> {
        self.view(|m| m.sharp_face.clone())
    }
    fn set_sharp_face(&self, f: usize, v: bool) -> PyResult<()> {
        self.edit(|m| match m.sharp_face.get_mut(f) {
            Some(x) => {
                *x = v;
                Ok(())
            }
            None => Err(PyIndexError::new_err("polygon index out of range")),
        })
    }
    fn face_normal(&self, f: usize) -> PyResult<[f32; 3]> {
        self.view(|m| if f < m.faces_len() { Ok(m.face_normal(f)) } else { Err(PyIndexError::new_err("polygon index out of range")) })
    }
    fn face_normals(&self) -> Vec<f32> {
        self.view(|m| (0..m.faces_len()).flat_map(|f| m.face_normal(f)).collect())
    }
    fn face_area(&self, f: usize) -> PyResult<f32> {
        self.view(|m| if f < m.faces_len() { Ok(m.face_area(f)) } else { Err(PyIndexError::new_err("polygon index out of range")) })
    }
    /// BMesh `BMFace.calc_area()` (Newell sum from the first corner).
    fn face_area_bmesh(&self, f: usize) -> PyResult<f32> {
        self.view(|m| if f < m.faces_len() { Ok(m.face_area_bmesh(f)) } else { Err(PyIndexError::new_err("face index out of range")) })
    }
    fn face_areas(&self) -> Vec<f32> {
        self.view(|m| (0..m.faces_len()).map(|f| m.face_area(f)).collect())
    }
    /// Blender `MeshPolygon.center` (`bke::mesh::face_center_calc`).
    fn face_center(&self, f: usize) -> PyResult<[f32; 3]> {
        self.view(|m| {
            if f >= m.faces_len() {
                return Err(PyIndexError::new_err("polygon index out of range"));
            }
            Ok(m.face_center_calc(f))
        })
    }
    /// `BMFace.calc_center_median` (Blender `BM_face_calc_center_median`).
    fn face_center_bmesh(&self, f: usize) -> PyResult<[f32; 3]> {
        self.view(|m| {
            if f >= m.faces_len() {
                return Err(PyIndexError::new_err("face index out of range"));
            }
            Ok(m.face_center_median_bmesh(f))
        })
    }
    /// Corner normals (split normals) as Blender computes them for the export.
    fn corner_normals(&self) -> Vec<f32> {
        self.view(|m| flat3(&m.corner_normals()))
    }
    /// Loop triangles: (corner index triples flat, polygon of each triangle).
    fn loop_triangles(&self) -> (Vec<u32>, Vec<u32>) {
        self.view(|m| {
            let (t, f) = m.loop_triangles();
            (t.iter().flat_map(|x| x.iter().copied()).collect(), f)
        })
    }
    // ---- material slots (scene material index or None)
    fn materials(&self) -> Vec<Option<usize>> {
        self.view(|m| m.materials.clone())
    }
    fn set_materials(&self, v: Vec<Option<usize>>) {
        self.edit(|m| m.materials = v)
    }
    // ---- UV layers
    fn uv_names(&self) -> Vec<String> {
        self.view(|m| m.uv_layers.iter().map(|u| u.name.clone()).collect())
    }
    fn uv_data(&self, layer: usize) -> PyResult<Vec<f32>> {
        self.view(|m| m.uv_layers.get(layer).map(|u| u.data.iter().flat_map(|x| x.iter().copied()).collect()))
            .ok_or_else(|| PyKeyError::new_err("uv layer index out of range"))
    }
    fn set_uv(&self, layer: usize, corner: usize, uv: [f32; 2]) -> PyResult<()> {
        self.edit(|m| match m.uv_layers.get_mut(layer).and_then(|u| u.data.get_mut(corner)) {
            Some(x) => {
                *x = uv;
                Ok(())
            }
            None => Err(PyIndexError::new_err("uv layer or corner index out of range")),
        })
    }
    fn set_uv_data(&self, layer: usize, flat: Vec<f32>) -> PyResult<()> {
        self.edit(|m| {
            let n = m.corners_len();
            let u = m.uv_layers.get_mut(layer).ok_or_else(|| PyKeyError::new_err("uv layer index out of range"))?;
            if flat.len() != n * 2 {
                return Err(PyValueError::new_err("uv data size does not agree with the corner count"));
            }
            u.data = flat.chunks(2).map(|c| [c[0], c[1]]).collect();
            Ok(())
        })
    }
    /// `uv_layers.new(name, do_init)` (`ED_mesh_uv_add`): `init` copies the active map.
    #[pyo3(signature = (name, init=true))]
    fn uv_new(&self, name: &str, init: bool) -> usize {
        self.edit(|m| m.uv_add(name, init))
    }
    fn uv_remove(&self, layer: usize) -> PyResult<()> {
        self.edit(|m| {
            if layer >= m.uv_layers.len() {
                return Err(PyKeyError::new_err("uv layer index out of range"));
            }
            m.uv_remove(layer);
            Ok(())
        })
    }
    /// Index of the active UV map, or -1.
    fn uv_active_index(&self) -> i64 {
        self.view(|m| m.uv_active_index().map_or(-1, |i| i as i64))
    }
    /// Index of the render UV map, or -1.
    fn uv_default_index(&self) -> i64 {
        self.view(|m| m.uv_default_index().map_or(-1, |i| i as i64))
    }
    /// Set the active UV map by index; -1 sets "no active map".
    fn set_uv_active(&self, layer: i64) -> PyResult<()> {
        self.edit(|m| {
            m.uv_active = Some(if layer < 0 { String::new() } else { m.uv_layers.get(layer as usize).ok_or_else(|| PyKeyError::new_err("uv layer index out of range"))?.name.clone() });
            Ok(())
        })
    }
    /// Set the render UV map by index; -1 sets "no render map".
    fn set_uv_default(&self, layer: i64) -> PyResult<()> {
        self.edit(|m| {
            m.uv_default = Some(if layer < 0 { String::new() } else { m.uv_layers.get(layer as usize).ok_or_else(|| PyKeyError::new_err("uv layer index out of range"))?.name.clone() });
            Ok(())
        })
    }
    /// `BKE_mesh_merge_customdata_for_apply_modifier` ("Merge UVs" of `modifier_apply`).
    fn merge_customdata_for_apply_modifier(&self) {
        self.edit(hcsmith_core::modstack::mesh_merge_customdata::mesh_merge_customdata_for_apply_modifier)
    }
    /// P3: `(active, default)` UV map names (None: no such map). One store: `TopoMesh.uv_active` and
    /// `uv_default` (lane MS-D).
    fn uv_map_names(&self) -> (Option<String>, Option<String>) {
        self.view(|m| {
            let name = |i: Option<usize>| i.map(|i| m.uv_layers[i].name.clone());
            (name(m.uv_active_index()), name(m.uv_default_index()))
        })
    }
    /// P3: store the active and default UV map names (None: no map).
    #[pyo3(signature = (active, default))]
    fn uv_map_names_set(&self, active: Option<String>, default: Option<String>) {
        self.edit(|m| {
            m.uv_active = Some(active.unwrap_or_default());
            m.uv_default = Some(default.unwrap_or_default());
        })
    }
    // ---- color attributes
    fn color_names(&self) -> Vec<(String, bool)> {
        self.view(|m| m.color_layers.iter().map(|c| (c.name.clone(), c.domain == Domain::Corner)).collect())
    }
    fn color_data(&self, layer: usize) -> PyResult<Vec<f32>> {
        self.view(|m| m.color_layers.get(layer).map(|c| c.data.iter().flat_map(|x| x.iter().copied()).collect()))
            .ok_or_else(|| PyKeyError::new_err("color layer index out of range"))
    }
    /// `color_attributes.new(name, type, domain)`: `byte` is BYTE_COLOR (default: CORNER is
    /// BYTE_COLOR, POINT is FLOAT_COLOR). The new layer is white, like Blender 5.2.
    #[pyo3(signature = (name, corner, byte = None))]
    fn color_new(&self, name: &str, corner: bool, byte: Option<bool>) -> usize {
        self.edit(|m| {
            let n = if corner { m.corners_len() } else { m.verts_len() };
            let domain = if corner { Domain::Corner } else { Domain::Point };
            m.color_layers.push(ColorLayer { name: name.to_string(), domain, data: vec![[1.0; 4]; n], byte: byte.unwrap_or(corner) });
            m.color_layers.len() - 1
        })
    }
    /// Set RNA `color` or `color_srgb` of item `index` of color layer `name` (one item, like
    /// `data[i].color = v`: the other items do not change).
    fn color_item_set(&self, name: &str, index: usize, prop: &str, values: Vec<f64>) -> PyResult<()> {
        self.edit(|m| {
            let c = m.color_layers.iter_mut().find(|c| c.name == name).ok_or_else(|| PyKeyError::new_err(format!("color attribute '{name}' not found")))?;
            if index >= c.data.len() || values.len() != 4 {
                return Err(PyIndexError::new_err(format!("color attribute '{name}': item {index}, {} values", values.len())));
            }
            let mut one = ColorLayer { name: String::new(), domain: c.domain, data: vec![c.data[index]], byte: c.byte };
            if !color_layer_set(&mut one, prop, &values) {
                return Err(no_prop(&format!("color:{name}"), prop));
            }
            c.data[index] = one.data[0];
            Ok(())
        })
    }
    fn color_remove(&self, layer: usize) -> PyResult<()> {
        self.edit(|m| {
            if layer >= m.color_layers.len() {
                return Err(PyKeyError::new_err("color layer index out of range"));
            }
            m.color_layers.remove(layer);
            Ok(())
        })
    }
    /// Remove the custom normals (`custom_normal`) that the glTF import made. Generic attributes
    /// stay (use `attribute_remove`).
    fn clear_extra_attributes(&self) {
        self.edit(|m| {
            m.custom_normals = None;
            m.vertex_normals = None;
        })
    }
    fn has_skin(&self) -> bool {
        self.view(|m| !m.skin.is_empty())
    }
    fn shape_key_names(&self) -> Vec<String> {
        self.view(|m| m.shape_keys.iter().map(|k| k.name.clone()).collect())
    }
    // ---- edits
    /// Mesh.from_pydata(vertices, edges, faces).
    fn from_pydata(&self, verts: Vec<[f32; 3]>, edges: Vec<[u32; 2]>, faces: Vec<Vec<u32>>) -> PyResult<()> {
        let nv = verts.len() as u32;
        if edges.iter().flatten().chain(faces.iter().flatten()).any(|&i| i >= nv) {
            return Err(PyValueError::new_err("from_pydata(): a vertex index is out of range"));
        }
        self.edit(|m| {
            let name = m.name.clone();
            let mats = m.materials.clone();
            match TopoMesh::from_pydata(&name, &verts, &edges, &faces) {
                Ok(t) => *m = t,
                Err(e) => return Err(PyValueError::new_err(e.to_string())),
            }
            m.materials = mats;
            Ok(())
        })
    }
    /// Mesh.transform(matrix, shape_keys): `m` is 16 floats, column major (mathutils storage).
    #[pyo3(signature = (m, shape_keys=true))]
    fn transform(&self, m: Vec<f32>, shape_keys: bool) -> PyResult<()> {
        if m.len() != 16 {
            return Err(PyValueError::new_err("transform(): expects a 4x4 matrix"));
        }
        let mm: [[f32; 4]; 4] = [[m[0], m[1], m[2], m[3]], [m[4], m[5], m[6], m[7]], [m[8], m[9], m[10], m[11]], [m[12], m[13], m[14], m[15]]];
        self.edit(|t| t.transform_keys(&mm, shape_keys));
        Ok(())
    }
    fn flip_normals(&self) {
        self.edit(|m| m.flip_normals())
    }
    /// Append the geometry of `other`; layers merge by name. `join=True`: material slots merge
    /// and indices are mapped (object join); else indices are copied (bmesh `from_mesh`).
    #[pyo3(signature = (other, join=false))]
    fn append(&self, other: PyRef<'_, MeshData>, join: bool) {
        let o = if Rc::ptr_eq(&self.slot, &other.slot) { self.view(|m| m.clone()) } else { other.slot.borrow().mesh.clone() };
        self.edit(|m| if join { m.append(&o) } else { m.append_raw(&o) });
    }
    /// bmesh.ops.remove_doubles on all vertices: returns the number of removed vertices.
    fn remove_doubles(&self, dist: f32) -> usize {
        self.edit(|m| m.remove_doubles(dist))
    }
    /// Target of each vertex (or -1) for remove_doubles, without a change.
    fn find_doubles(&self, dist: f32) -> Vec<i64> {
        self.view(|m| m.find_doubles(dist).into_iter().map(|t| t.map(|x| x as i64).unwrap_or(-1)).collect())
    }
    /// bmesh.ops.delete(context='VERTS').
    fn delete_verts(&self, mask: Vec<bool>) -> PyResult<()> {
        check_mask(self.view(|m| m.verts_len()), &mask, "delete_verts")?;
        self.edit(|m| m.delete_verts(&mask));
        Ok(())
    }
    /// bmesh.ops.delete(context='FACES') (faces, then edges and vertices that only they used).
    fn delete_faces(&self, mask: Vec<bool>) -> PyResult<()> {
        check_mask(self.view(|m| m.faces_len()), &mask, "delete_faces")?;
        self.edit(|m| m.delete_faces(&mask));
        Ok(())
    }
    /// bmesh.ops.delete(context='FACES_ONLY').
    fn delete_faces_only(&self, mask: Vec<bool>) -> PyResult<()> {
        check_mask(self.view(|m| m.faces_len()), &mask, "delete_faces_only")?;
        self.edit(|m| m.delete_faces_only(&mask));
        Ok(())
    }
    /// Run an op of the native bmesh op table (`hcsmith_core::bm`) on this mesh: the mesh goes into a
    /// new `BMesh` (slot = index), the op runs, and the mesh is written back in slot order.
    /// `args_json` and the result use the element encoding of `hcsmith_core::bm` ({"v"|"e"|"l"|"f": slot};
    /// element lists and maps of the result are packed: `out_elems`, `out_map`).
    fn bmesh_op(&self, name: &str, args_json: &str) -> PyResult<String> {
        let args: serde_json::Value = serde_json::from_str(args_json).map_err(|e| PyValueError::new_err(format!("bmesh_op({name}): {e}")))?;
        if !hcsmith_core::bm::names().contains(&name) {
            return Err(PyValueError::new_err(format!("bmesh.ops has no op '{name}'")));
        }
        // A new BMesh from this mesh (slot = mesh index), the op, then `to_mesh`.
        let r = self
            .edit(|m| {
                let mut bm = hcsmith_core::bm::BMesh::new(true);
                bm.from_topo(m);
                let r = hcsmith_core::bm::run(&mut bm, name, &args)?;
                let mut t = bm.to_topo();
                t.name = m.name.clone();
                *m = t;
                Ok::<_, String>(r)
            })
            .map_err(|e| PyValueError::new_err(format!("bmesh.ops.{name}(): {e}")))?;
        Ok(r.to_string())
    }
    /// MODSTACK: run the native modifier type `kind` (`hcsmith_core::modstack::eval`) on this mesh
    /// and replace the mesh with the result. `args_json` has the RNA values of the modifier.
    fn modifier_eval(&self, kind: &str, args_json: &str) -> PyResult<()> {
        let args: serde_json::Value = serde_json::from_str(args_json).map_err(|e| PyValueError::new_err(format!("modifier_eval({kind}): {e}")))?;
        self.edit(|m| {
            let mut t = hcsmith_core::modstack::eval(kind, m, &args)?;
            t.name = m.name.clone();
            *m = t;
            Ok::<_, hcsmith_core::Error>(())
        })
        .map_err(|e| PyValueError::new_err(e.to_string()))
    }
    /// Names in the native bmesh op table.
    #[staticmethod]
    fn bmesh_op_names() -> Vec<&'static str> {
        hcsmith_core::bm::names()
    }
    /// `bmesh.ops.triangulate(bm, faces, quad_method, ngon_method)`: `mask` selects the faces
    /// (None = all faces).
    #[pyo3(signature = (mask=None, quad_method="BEAUTY", ngon_method="BEAUTY"))]
    fn triangulate(&self, mask: Option<Vec<bool>>, quad_method: &str, ngon_method: &str) -> PyResult<()> {
        let q = QuadMethod::from_name(quad_method).ok_or_else(|| PyValueError::new_err(format!("triangulate(): quad_method '{quad_method}' not in ('BEAUTY', 'FIXED', 'ALTERNATE', 'SHORT_EDGE', 'LONG_EDGE')")))?;
        let n = NgonMethod::from_name(ngon_method).ok_or_else(|| PyValueError::new_err(format!("triangulate(): ngon_method '{ngon_method}' not in ('BEAUTY', 'EAR_CLIP')")))?;
        if let Some(mk) = &mask {
            check_mask(self.view(|m| m.faces_len()), mk, "triangulate")?;
        }
        self.edit(|m| m.triangulate_bmesh(mask.as_deref(), q, n));
        Ok(())
    }
    /// `bmesh.ops.remove_doubles(bm, verts=verts, dist)` on a vertex subset (slot order = list
    /// order). Returns the number of removed vertices.
    fn remove_doubles_in(&self, verts: Vec<u32>, dist: f32) -> PyResult<usize> {
        let nv = self.view(|m| m.verts_len()) as u32;
        if verts.iter().any(|&v| v >= nv) {
            return Err(PyIndexError::new_err("remove_doubles(): vertex index out of range"));
        }
        Ok(self.edit(|m| m.remove_doubles_in(&verts, dist)))
    }
    /// `bmesh.ops.find_doubles(bm, verts=verts, dist)`: target of each vertex (or -1).
    fn find_doubles_in(&self, verts: Vec<u32>, dist: f32) -> PyResult<Vec<i64>> {
        let nv = self.view(|m| m.verts_len()) as u32;
        if verts.iter().any(|&v| v >= nv) {
            return Err(PyIndexError::new_err("find_doubles(): vertex index out of range"));
        }
        Ok(self.view(|m| m.find_doubles_in(&verts, dist).into_iter().map(|t| t.map(|x| x as i64).unwrap_or(-1)).collect()))
    }
    /// Mesh.validate(): (faces removed, edges removed).
    fn validate(&self) -> (usize, usize) {
        self.edit(|m| m.validate())
    }
    /// Mesh.update(calc_edges=True).
    fn calc_edges(&self) {
        self.edit(|m| m.calc_edges(true))
    }
    // ---- generic attributes (Mesh.attributes)
    /// All attributes as (name, domain, data_type): the built-in ones that exist, UV maps, color
    /// layers, then the generic attributes. The order is not the Blender CustomData order.
    fn attribute_list(&self) -> Vec<(String, String, String)> {
        self.view(|m| {
            let s = |a: &str, d: &str, t: &str| (a.to_string(), d.to_string(), t.to_string());
            let mut out = vec![
                s("position", "POINT", "FLOAT_VECTOR"),
                s(".edge_verts", "EDGE", "INT32_2D"),
                s(".corner_vert", "CORNER", "INT"),
                s(".corner_edge", "CORNER", "INT"),
            ];
            // On an empty domain, the builtin layer flags tell if the layer is present.
            if m.sharp_face.iter().any(|&x| x) || (m.faces_len() == 0 && m.has_sharp_face()) {
                out.push(s("sharp_face", "FACE", "BOOLEAN"));
            }
            if m.material_index.iter().any(|&x| x != 0) || (m.faces_len() == 0 && m.has_material_index()) {
                out.push(s("material_index", "FACE", "INT"));
            }
            if !m.sharp_edge.is_empty() || m.has_sharp_edge() {
                out.push(s("sharp_edge", "EDGE", "BOOLEAN"));
            }
            if m.custom_normals.is_some() {
                out.push(s("custom_normal", "CORNER", "INT16_2D"));
            }
            for l in &m.uv_layers {
                out.push(s(&l.name, "CORNER", "FLOAT2"));
            }
            for c in &m.color_layers {
                let corner = c.domain == Domain::Corner;
                out.push(s(&c.name, if corner { "CORNER" } else { "POINT" }, if c.byte { "BYTE_COLOR" } else { "FLOAT_COLOR" }));
            }
            for a in &m.attrs {
                out.push(s(&a.name, a.domain.name(), a.data_type.name()));
            }
            out
        })
    }
    /// `Mesh.attributes.new(name, type, domain)`: returns the name that the attribute got (a
    /// name that is in use gets the `.001` suffix rule). FLOAT2 on CORNER makes a UV map.
    fn attribute_new(&self, name: &str, data_type: &str, domain: &str) -> PyResult<String> {
        let t = AttrType::from_name(data_type).ok_or_else(|| PyValueError::new_err(format!("attributes.new(): unknown type '{data_type}'")))?;
        let d = AttrDomain::from_name(domain).ok_or_else(|| PyValueError::new_err(format!("attributes.new(): unknown domain '{domain}'")))?;
        let used: Vec<String> = self.attribute_list().into_iter().map(|a| a.0).collect();
        let name = unique_attr_name(name, &used);
        self.edit(|m| {
            if t == AttrType::Float2 && d == AttrDomain::Corner {
                m.uv_add(&name, false);
            } else {
                let n = m.domain_len(d);
                m.attrs.push(GenericAttr::new(&name, d, t, n));
            }
        });
        Ok(name)
    }
    /// Remove a generic attribute, `sharp_edge` or `custom_normal`. Returns False when the name is
    /// not one of these (the caller handles UV maps, colors and the face flags).
    fn attribute_remove(&self, name: &str) -> bool {
        self.edit(|m| {
            if let Some(i) = m.attrs.iter().position(|a| a.name == name) {
                m.attrs.remove(i);
                return true;
            }
            match name {
                "sharp_edge" if !m.sharp_edge.is_empty() || m.has_sharp_edge() => {
                    m.remove_sharp_edge();
                    true
                }
                "custom_normal" if m.custom_normals.is_some() => {
                    m.custom_normals = None;
                    m.vertex_normals = None;
                    true
                }
                _ => false,
            }
        })
    }
    // ---- vertex groups (Object.vertex_groups, MDeformVert)
    fn vertex_group_names(&self) -> Vec<String> {
        self.view(|m| m.vertex_groups.clone())
    }
    /// `vertex_groups.new(name)`: returns (index, unique name).
    #[pyo3(signature = (name="Group"))]
    fn vertex_group_new(&self, name: &str) -> (usize, String) {
        self.edit(|m| {
            let name = unique_attr_name(name, &m.vertex_groups);
            m.vertex_groups.push(name.clone());
            if m.dverts.len() != m.positions.len() {
                m.dverts = vec![Vec::new(); m.positions.len()];
            }
            (m.vertex_groups.len() - 1, name)
        })
    }
    fn vertex_group_rename(&self, group: usize, name: &str) -> PyResult<String> {
        self.edit(|m| {
            if group >= m.vertex_groups.len() {
                return Err(PyIndexError::new_err("vertex group index out of range"));
            }
            let others: Vec<String> = m.vertex_groups.iter().enumerate().filter(|(i, _)| *i != group).map(|(_, n)| n.clone()).collect();
            let n = unique_attr_name(name, &others);
            m.vertex_groups[group] = n.clone();
            Ok(n)
        })
    }
    /// `vertex_groups.remove(group)`: the weights of the group go (`BKE_defvert_remove_group`:
    /// the last weight of the vertex takes the free place); higher group indices go down by one.
    fn vertex_group_remove(&self, group: usize) -> PyResult<()> {
        self.edit(|m| {
            if group >= m.vertex_groups.len() {
                return Err(PyIndexError::new_err("vertex group index out of range"));
            }
            m.vertex_groups.remove(group);
            for dv in m.dverts.iter_mut() {
                if let Some(i) = dv.iter().position(|w| w.0 as usize == group) {
                    defvert_remove_at(dv, i);
                }
                for w in dv.iter_mut() {
                    if w.0 as usize > group {
                        w.0 -= 1;
                    }
                }
            }
            Ok(())
        })
    }
    /// `VertexGroup.add(index, weight, type)` (`ED_vgroup_nr_vert_add`): REPLACE sets the weight,
    /// ADD adds it (clamp to 1.0), SUBTRACT subtracts it (the weight goes at 0.0 or less). A vertex
    /// that is not in the group gets the weight (REPLACE, ADD) or stays out (SUBTRACT).
    fn vertex_group_add(&self, group: usize, verts: Vec<usize>, weight: f32, mode: &str) -> PyResult<()> {
        if !matches!(mode, "REPLACE" | "ADD" | "SUBTRACT") {
            return Err(PyValueError::new_err(format!("VertexGroup.add(): type '{mode}' not in ('REPLACE', 'ADD', 'SUBTRACT')")));
        }
        let weight = weight.clamp(0.0, 1.0);
        self.edit(|m| {
            if group >= m.vertex_groups.len() {
                return Err(PyIndexError::new_err("vertex group index out of range"));
            }
            let nv = m.positions.len();
            if let Some(&v) = verts.iter().find(|&&v| v >= nv) {
                return Err(PyIndexError::new_err(format!("VertexGroup.add(): vertex index {v} out of range")));
            }
            if m.dverts.len() != nv {
                m.dverts = vec![Vec::new(); nv];
            }
            for &v in &verts {
                let dv = &mut m.dverts[v];
                match dv.iter().position(|w| w.0 as usize == group) {
                    Some(i) => match mode {
                        "REPLACE" => dv[i].1 = weight,
                        "ADD" => {
                            dv[i].1 += weight;
                            if dv[i].1 >= 1.0 {
                                dv[i].1 = 1.0;
                            }
                        }
                        _ => {
                            dv[i].1 -= weight;
                            if dv[i].1 <= 0.0 {
                                defvert_remove_at(dv, i);
                            }
                        }
                    },
                    None => {
                        if mode != "SUBTRACT" {
                            dv.push((group as u32, weight));
                        }
                    }
                }
            }
            Ok(())
        })
    }
    /// `VertexGroup.remove(index)`: take the vertices out of the group.
    fn vertex_group_remove_verts(&self, group: usize, verts: Vec<usize>) -> PyResult<()> {
        self.edit(|m| {
            if group >= m.vertex_groups.len() {
                return Err(PyIndexError::new_err("vertex group index out of range"));
            }
            for &v in &verts {
                if let Some(dv) = m.dverts.get_mut(v) {
                    if let Some(i) = dv.iter().position(|w| w.0 as usize == group) {
                        defvert_remove_at(dv, i);
                    }
                }
            }
            Ok(())
        })
    }
    /// `VertexGroup.weight(index)`; RuntimeError when the vertex is not in the group.
    fn vertex_group_weight(&self, group: usize, v: usize) -> PyResult<f32> {
        self.view(|m| {
            m.dverts
                .get(v)
                .and_then(|dv| dv.iter().find(|w| w.0 as usize == group))
                .map(|w| w.1)
                .ok_or_else(|| pyo3::exceptions::PyRuntimeError::new_err("Error: Vertex not in group"))
        })
    }
    /// `MeshVertex.groups`: (group, weight) of a vertex, in storage order.
    fn vertex_weights(&self, v: usize) -> PyResult<Vec<(u32, f32)>> {
        self.view(|m| {
            if v >= m.positions.len() {
                return Err(PyIndexError::new_err("vertex index out of range"));
            }
            Ok(m.dverts.get(v).cloned().unwrap_or_default())
        })
    }
    // ---- shape keys (read; Key.key_blocks)
    /// Absolute positions of a shape key (`ShapeKey.data[i].co`), flat.
    fn shape_key_co(&self, name: &str) -> PyResult<Vec<f32>> {
        self.view(|m| m.shape_keys.iter().find(|k| k.name == name).map(|k| flat3(&k.co)).ok_or_else(|| PyKeyError::new_err(format!("shape key '{name}' not found"))))
    }
    // ---- foreach_get / foreach_set with the buffer protocol
    /// `foreach_get` on a collection: `target` is "vertices", "edges", "polygons", "loops",
    /// "loop_triangles", "uv:NAME", "attr:NAME", "color:NAME" or "shape_key:NAME". When `seq` has the buffer
    /// protocol (numpy array, array.array, memoryview), the values go into it directly and the
    /// return value is None. Else the return value is the flat list (the caller assigns it).
    fn foreach_get(&self, py: Python<'_>, target: &str, prop: &str, seq: &Bound<'_, PyAny>) -> PyResult<Option<Py<PyAny>>> {
        let data = self.view(|m| flat_get(m, target, prop))?;
        let what = format!("{target}.foreach_get('{prop}')");
        write_flat(py, seq, data, &what)
    }
    /// `foreach_set` on a collection (see `foreach_get` for `target`). A buffer source is read
    /// without a Python list; other sequences must be flat.
    fn foreach_set(&self, py: Python<'_>, target: &str, prop: &str, seq: &Bound<'_, PyAny>) -> PyResult<()> {
        let n = self.view(|m| flat_get(m, target, prop))?.len();
        let what = format!("{target}.foreach_set('{prop}')");
        let v = read_flat(py, seq, &what)?;
        if v.len() != n {
            return Err(pyo3::exceptions::PyRuntimeError::new_err(format!("{what}: array length mismatch (got {}, expected {n})", v.len())));
        }
        self.edit(|m| flat_set(m, target, prop, &v))
    }
    fn mark_dirty(&self) {
        self.slot.borrow_mut().dirty = true;
    }
}

/// `BLI_uniquename` rule for attribute and vertex group names: a used name gets `.001`, `.002`, ...
fn unique_attr_name(name: &str, used: &[String]) -> String {
    let name = if name.is_empty() { "Attribute" } else { name };
    if !used.iter().any(|u| u == name) {
        return name.to_string();
    }
    let base = match name.rsplit_once('.') {
        Some((b, d)) if !d.is_empty() && d.chars().all(|c| c.is_ascii_digit()) => b,
        _ => name,
    };
    for i in 1.. {
        let n = format!("{base}.{i:03}");
        if !used.iter().any(|u| *u == n) {
            return n;
        }
    }
    unreachable!()
}

/// `BKE_defvert_remove_group`: the last weight takes the place of the removed one.
fn defvert_remove_at(dv: &mut Vec<(u32, f32)>, i: usize) {
    let last = dv.len() - 1;
    if i != last {
        dv[i] = dv[last];
    }
    dv.pop();
}

/// Flat values of one `foreach_get` property.
pub enum Flat {
    F32(Vec<f32>),
    I32(Vec<i32>),
    Bool(Vec<bool>),
    F64(Vec<f64>),
}

impl Flat {
    fn len(&self) -> usize {
        match self {
            Flat::F32(v) => v.len(),
            Flat::I32(v) => v.len(),
            Flat::Bool(v) => v.len(),
            Flat::F64(v) => v.len(),
        }
    }
    fn to_f64(&self) -> Vec<f64> {
        match self {
            Flat::F32(v) => v.iter().map(|&x| x as f64).collect(),
            Flat::I32(v) => v.iter().map(|&x| x as f64).collect(),
            Flat::Bool(v) => v.iter().map(|&x| x as u8 as f64).collect(),
            Flat::F64(v) => v.clone(),
        }
    }
}

fn no_prop(target: &str, prop: &str) -> PyErr {
    pyo3::exceptions::PyAttributeError::new_err(format!("foreach: '{prop}' is not supported on '{target}'"))
}

fn named<'a, T>(items: &'a [T], name: &str, f: impl Fn(&T) -> &str, what: &str) -> PyResult<&'a T> {
    items.iter().find(|x| f(x) == name).ok_or_else(|| PyKeyError::new_err(format!("{what} '{name}' not found")))
}

fn flat_get(m: &TopoMesh, target: &str, prop: &str) -> PyResult<Flat> {
    let idx = |n: usize| Flat::I32((0..n as i32).collect());
    let u2i = |v: &[u32]| Flat::I32(v.iter().map(|&x| x as i32).collect());
    Ok(match (target, prop) {
        ("vertices", "co") => Flat::F32(flat3(&m.positions)),
        ("vertices", "normal") => Flat::F32(flat3(&vertex_normals(m))),
        ("vertices", "index") => idx(m.positions.len()),
        ("edges", "vertices") => Flat::I32(m.edges.iter().flat_map(|e| [e[0] as i32, e[1] as i32]).collect()),
        ("edges", "use_edge_sharp") => Flat::Bool(if m.sharp_edge.len() == m.edges.len() { m.sharp_edge.clone() } else { vec![false; m.edges.len()] }),
        ("edges", "index") => idx(m.edges.len()),
        ("polygons", "loop_start") => Flat::I32(m.face_offsets[..m.faces_len()].iter().map(|&x| x as i32).collect()),
        ("polygons", "loop_total") => Flat::I32(m.face_offsets.windows(2).map(|w| (w[1] - w[0]) as i32).collect()),
        ("polygons", "material_index") => Flat::I32((0..m.faces_len()).map(|f| *m.material_index.get(f).unwrap_or(&0)).collect()),
        ("polygons", "use_smooth") => Flat::Bool((0..m.faces_len()).map(|f| !*m.sharp_face.get(f).unwrap_or(&false)).collect()),
        // RNA `MeshPolygon.normal` computes the face normal (not the custom-normal mix).
        ("polygons", "normal") => Flat::F32((0..m.faces_len()).flat_map(|f| m.face_normal(f)).collect()),
        ("polygons", "area") => Flat::F32((0..m.faces_len()).map(|f| m.face_area(f)).collect()),
        ("polygons", "center") => Flat::F32((0..m.faces_len()).flat_map(|f| face_center(m, f)).collect()),
        ("polygons", "index") => idx(m.faces_len()),
        ("loops", "vertex_index") => u2i(&m.corner_verts),
        ("loops", "edge_index") => u2i(&m.corner_edges),
        ("loops", "normal") => Flat::F32(flat3(&m.corner_normals())),
        ("loops", "index") => idx(m.corner_verts.len()),
        ("loop_triangles", "loops") => Flat::I32(m.loop_triangles().0.iter().flat_map(|t| t.map(|c| c as i32)).collect()),
        ("loop_triangles", "vertices") => Flat::I32(m.loop_triangles().0.iter().flat_map(|t| t.map(|c| m.corner_verts[c as usize] as i32)).collect()),
        ("loop_triangles", "polygon_index") => u2i(&m.loop_triangles().1),
        ("loop_triangles", "material_index") => {
            let (_, own) = m.loop_triangles();
            Flat::I32(own.iter().map(|&f| *m.material_index.get(f as usize).unwrap_or(&0)).collect())
        }
        ("loop_triangles", "index") => idx(m.loop_triangles().1.len()),
        _ => {
            if let Some(n) = target.strip_prefix("uv:") {
                let l = named(&m.uv_layers, n, |l| &l.name, "UV map")?;
                match prop {
                    "uv" | "vector" => Flat::F32(l.data.iter().flat_map(|x| x.iter().copied()).collect()),
                    _ => return Err(no_prop(target, prop)),
                }
            } else if let Some(n) = target.strip_prefix("attr:") {
                let a = named(&m.attrs, n, |a| &a.name, "attribute")?;
                let ok = prop == a.data_type.rna_prop() || (a.data_type == AttrType::ByteColor && prop == "color_srgb") || (a.data_type == AttrType::FloatColor && prop == "color_srgb");
                if !ok {
                    return Err(no_prop(target, prop));
                }
                if prop == "color_srgb" {
                    Flat::F64(attr_color_srgb(a))
                } else if a.data_type.is_float() {
                    Flat::F32(a.data.iter().map(|&b| f32::from_bits(b)).collect())
                } else if a.data_type == AttrType::Bool {
                    Flat::Bool(a.data.iter().map(|&b| b != 0).collect())
                } else if a.data_type == AttrType::ByteColor {
                    Flat::F32(a.get_f64().iter().map(|&x| x as f32).collect())
                } else {
                    Flat::I32(a.data.iter().map(|&b| b as i32).collect())
                }
            } else if let Some(n) = target.strip_prefix("color:") {
                let c = named(&m.color_layers, n, |c| &c.name, "color attribute")?;
                Flat::F32(color_layer_get(c, prop).ok_or_else(|| no_prop(target, prop))?)
            } else if let Some(n) = target.strip_prefix("shape_key:") {
                let k = named(&m.shape_keys, n, |k| &k.name, "shape key")?;
                match prop {
                    "co" => Flat::F32(flat3(&k.co)),
                    _ => return Err(no_prop(target, prop)),
                }
            } else {
                return Err(no_prop(target, prop));
            }
        }
    })
}

/// The sRGB bytes of a BYTE_COLOR layer: `linearrgb_to_srgb_uchar4` of the linear values that the
/// layer keeps (the glTF importer of Blender stores COLOR_n like this).
fn color_layer_bytes(c: &ColorLayer) -> Vec<u8> {
    use hcsmith_core::topomesh::{linearrgb_to_srgb_simd, unit_float_to_uchar_clamp};
    c.data.iter().flat_map(|x| [0, 1, 2, 3].map(|i| unit_float_to_uchar_clamp(if i == 3 { x[3] } else { linearrgb_to_srgb_simd(x[i]) }))).collect()
}

/// RNA `color` / `color_srgb` of a color layer (rna_attribute.cc): BYTE_COLOR
/// `srgb_to_linearrgb_uchar4` and `byte / 255`; FLOAT_COLOR the value and `linearrgb_to_srgb_v4`.
/// None for another property.
fn color_layer_get(c: &ColorLayer, prop: &str) -> Option<Vec<f32>> {
    use hcsmith_core::topomesh::{linearrgb_to_srgb_simd, srgb_to_linearrgb};
    let flat = c.data.iter().flat_map(|x| x.iter().copied());
    Some(match (c.byte, prop) {
        (true, "color") => color_layer_bytes(c).iter().enumerate().map(|(i, &b)| if i % 4 == 3 { b as f32 * (1.0 / 255.0) } else { srgb_to_linearrgb(b as f32 * (1.0 / 255.0)) }).collect(),
        (true, "color_srgb") => color_layer_bytes(c).iter().map(|&b| b as f32 / 255.0).collect(),
        (false, "color") => flat.collect(),
        (false, "color_srgb") => flat.enumerate().map(|(i, x)| if i % 4 == 3 { x } else { linearrgb_to_srgb_simd(x) }).collect(),
        _ => return None,
    })
}

/// Set RNA `color` / `color_srgb` of a color layer (the inverse of `color_layer_get`): BYTE_COLOR
/// `linearrgb_to_srgb_uchar4` and `round_fl_to_uchar_clamp(v * 255)`, then the layer keeps the
/// linear value of the byte; FLOAT_COLOR the value and `srgb_to_linearrgb_v4`. False for another property.
fn color_layer_set(c: &mut ColorLayer, prop: &str, v: &[f64]) -> bool {
    use hcsmith_core::bm::mesh::round_fl_to_uchar_clamp;
    use hcsmith_core::topomesh::{linearrgb_to_srgb_simd, srgb_to_linearrgb, unit_float_to_uchar_clamp};
    use hcsmith_formats::color::srgb_to_linearrgb_simd;
    let f: Vec<f32> = match (c.byte, prop) {
        (true, "color" | "color_srgb") => v
            .iter()
            .enumerate()
            .map(|(i, &x)| {
                let x = x as f32;
                let b = if prop == "color_srgb" {
                    round_fl_to_uchar_clamp(x * 255.0)
                } else {
                    unit_float_to_uchar_clamp(if i % 4 == 3 { x } else { linearrgb_to_srgb_simd(x) })
                };
                if i % 4 == 3 { b as f32 * (1.0 / 255.0) } else { srgb_to_linearrgb(b as f32 * (1.0 / 255.0)) }
            })
            .collect(),
        (false, "color") => v.iter().map(|&x| x as f32).collect(),
        (false, "color_srgb") => v.iter().enumerate().map(|(i, &x)| if i % 4 == 3 { x as f32 } else { srgb_to_linearrgb_simd(x as f32) }).collect(),
        _ => return false,
    };
    for (d, s) in c.data.iter_mut().zip(f.chunks(4)) {
        *d = [s[0], s[1], s[2], s[3]];
    }
    true
}

/// `color_srgb` of a color attribute: bytes / 255 (BYTE_COLOR) or `linearrgb_to_srgb` (FLOAT_COLOR).
fn attr_color_srgb(a: &GenericAttr) -> Vec<f64> {
    a.data
        .iter()
        .enumerate()
        .map(|(i, &b)| {
            let f = if a.data_type == AttrType::ByteColor {
                b as f32 * (1.0 / 255.0)
            } else {
                let x = f32::from_bits(b);
                if i % 4 == 3 { x } else { hcsmith_core::topomesh::linearrgb_to_srgb_simd(x) }
            };
            f as f64
        })
        .collect()
}

/// RNA `MeshPolygon.center`: the float sum of the corner positions divided by n (a probe on
/// Blender 5.2 matched this rule on all faces; `* (1 / n)` does not match).
fn face_center(m: &TopoMesh, f: usize) -> [f32; 3] {
    m.face_center_calc(f)
}

fn read_only(target: &str, prop: &str) -> PyErr {
    pyo3::exceptions::PyAttributeError::new_err(format!("foreach_set: '{prop}' on '{target}' is read-only"))
}

fn flat_set(m: &mut TopoMesh, target: &str, prop: &str, v: &[f64]) -> PyResult<()> {
    let f32s = |v: &[f64]| -> Vec<f32> { v.iter().map(|&x| x as f32).collect() };
    match (target, prop) {
        ("vertices", "co") => {
            let f = f32s(v);
            for (i, p) in m.positions.iter_mut().enumerate() {
                *p = [f[i * 3], f[i * 3 + 1], f[i * 3 + 2]];
            }
        }
        ("edges", "use_edge_sharp") => m.sharp_edge = v.iter().map(|&x| x != 0.0).collect(),
        ("polygons", "material_index") => m.material_index = v.iter().map(|&x| x as i64 as i32).collect(),
        ("polygons", "use_smooth") => m.sharp_face = v.iter().map(|&x| x == 0.0).collect(),
        _ => {
            if let Some(n) = target.strip_prefix("uv:") {
                let l = m.uv_layers.iter_mut().find(|l| l.name == n).ok_or_else(|| PyKeyError::new_err(format!("UV map '{n}' not found")))?;
                if prop != "uv" && prop != "vector" {
                    return Err(no_prop(target, prop));
                }
                let f = f32s(v);
                for (i, x) in l.data.iter_mut().enumerate() {
                    *x = [f[i * 2], f[i * 2 + 1]];
                }
            } else if let Some(n) = target.strip_prefix("attr:") {
                let a = m.attrs.iter_mut().find(|a| a.name == n).ok_or_else(|| PyKeyError::new_err(format!("attribute '{n}' not found")))?;
                if prop != a.data_type.rna_prop() {
                    return Err(no_prop(target, prop));
                }
                a.set_f64(v).map_err(|e| PyValueError::new_err(e.to_string()))?;
            } else if let Some(n) = target.strip_prefix("color:") {
                let c = m.color_layers.iter_mut().find(|c| c.name == n).ok_or_else(|| PyKeyError::new_err(format!("color attribute '{n}' not found")))?;
                if !color_layer_set(c, prop, v) {
                    return Err(no_prop(target, prop));
                }
            } else if let Some(n) = target.strip_prefix("shape_key:") {
                let k = m.shape_keys.iter_mut().find(|k| k.name == n).ok_or_else(|| PyKeyError::new_err(format!("shape key '{n}' not found")))?;
                if prop != "co" {
                    return Err(no_prop(target, prop));
                }
                let f = f32s(v);
                for (i, p) in k.co.iter_mut().enumerate() {
                    *p = [f[i * 3], f[i * 3 + 1], f[i * 3 + 2]];
                }
            } else {
                return Err(read_only(target, prop));
            }
        }
    }
    Ok(())
}

/// numpy `bool` buffer element (format `?`).
#[derive(Clone, Copy)]
#[repr(transparent)]
struct NpBool(u8);

unsafe impl Element for NpBool {
    fn is_compatible_format(format: &std::ffi::CStr) -> bool {
        format.to_bytes() == b"?"
    }
}

/// Write `data` into a buffer object (any numeric dtype or bool, C order, total size must match).
/// Returns None after a buffer write, else the values as a Python list.
fn write_flat(py: Python<'_>, seq: &Bound<'_, PyAny>, data: Flat, what: &str) -> PyResult<Option<Py<PyAny>>> {
    let n = data.len();
    let check = |count: usize| -> PyResult<()> {
        if count != n {
            return Err(pyo3::exceptions::PyRuntimeError::new_err(format!("{what}: array length mismatch (got {count}, expected {n})")));
        }
        Ok(())
    };
    macro_rules! try_buf {
        ($t:ty, $conv:expr) => {
            if let Ok(b) = PyBuffer::<$t>::get(seq) {
                check(b.item_count())?;
                let v: Vec<$t> = $conv;
                b.copy_from_slice(py, &v)?;
                return Ok(None);
            }
        };
    }
    let fv = data.to_f64();
    match &data {
        Flat::F32(v) => try_buf!(f32, v.clone()),
        Flat::I32(v) => try_buf!(i32, v.clone()),
        Flat::Bool(v) => try_buf!(NpBool, v.iter().map(|&x| NpBool(x as u8)).collect()),
        Flat::F64(v) => try_buf!(f64, v.clone()),
    }
    try_buf!(f32, fv.iter().map(|&x| x as f32).collect());
    try_buf!(f64, fv.clone());
    try_buf!(i32, fv.iter().map(|&x| x as i32).collect());
    try_buf!(i64, fv.iter().map(|&x| x as i64).collect());
    try_buf!(i16, fv.iter().map(|&x| x as i16).collect());
    try_buf!(i8, fv.iter().map(|&x| x as i8).collect());
    try_buf!(u8, fv.iter().map(|&x| x as u8).collect());
    try_buf!(u16, fv.iter().map(|&x| x as u16).collect());
    try_buf!(u32, fv.iter().map(|&x| x as u32).collect());
    try_buf!(u64, fv.iter().map(|&x| x as u64).collect());
    try_buf!(NpBool, fv.iter().map(|&x| NpBool((x != 0.0) as u8)).collect());
    let list = match data {
        Flat::F32(v) => v.into_pyobject(py)?.into_any().unbind(),
        Flat::I32(v) => v.into_pyobject(py)?.into_any().unbind(),
        Flat::Bool(v) => v.into_pyobject(py)?.into_any().unbind(),
        Flat::F64(v) => v.into_pyobject(py)?.into_any().unbind(),
    };
    Ok(Some(list))
}

/// Read a flat sequence: a buffer (any numeric dtype or bool) is read in Rust; another sequence
/// must have numbers (or bools) only.
fn read_flat(py: Python<'_>, seq: &Bound<'_, PyAny>, what: &str) -> PyResult<Vec<f64>> {
    macro_rules! try_buf {
        ($t:ty, $conv:expr) => {
            if let Ok(b) = PyBuffer::<$t>::get(seq) {
                return Ok(b.to_vec(py)?.into_iter().map($conv).collect());
            }
        };
    }
    try_buf!(f32, |x| x as f64);
    try_buf!(f64, |x| x);
    try_buf!(i32, |x| x as f64);
    try_buf!(i64, |x| x as f64);
    try_buf!(i16, |x| x as f64);
    try_buf!(i8, |x| x as f64);
    try_buf!(u8, |x| x as f64);
    try_buf!(u16, |x| x as f64);
    try_buf!(u32, |x| x as f64);
    try_buf!(u64, |x| x as f64);
    try_buf!(NpBool, |x: NpBool| (x.0 != 0) as u8 as f64);
    seq.extract::<Vec<f64>>().map_err(|_| pyo3::exceptions::PyTypeError::new_err(format!("{what}: expected a flat sequence of numbers")))
}
