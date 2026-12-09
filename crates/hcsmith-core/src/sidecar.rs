//! M3 sidecar reader (format `hcs-1`). Lead file.
//!
//! A converted `.blend` is `<name>.glb` + `<name>.hcs.json` + `<name>.hcs.bin`. The JSON holds the data that the
//! GLB cannot carry: all `bpy.data` datablocks with their RNA properties, keyed `data[<collection>][<name_full>]`.
//! - `{"$bin": [offset, nbytes], "dtype", "shape"}` is a little-endian array in `<name>.hcs.bin`.
//! - `{"$id": "<collection>/<name_full>"}` is a reference to a datablock.
//! - `"_store/..."` is a shared, content-addressed file under the mirror root (the first parent folder with `_store`).
//! - An action has `action.channels` = a zlib blob in the store: u32 header length, JSON header, then the key arrays.

use crate::ops::{OpSpec, PType, Registry, opt, req};
use crate::{Error, Result};
use serde_json::{Map, Value, json};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// The sidecar JSON next to a GLB (`x.glb` -> `x.hcs.json`). A `.hcs.json` path is returned as it is.
pub fn path_for(p: &Path) -> PathBuf {
    let s = p.to_string_lossy();
    if s.ends_with(".hcs.json") {
        return p.to_path_buf();
    }
    let stem = s.strip_suffix(".hcs.bin").or_else(|| s.strip_suffix(".glb")).or_else(|| s.strip_suffix(".gltf")).unwrap_or(&s);
    PathBuf::from(format!("{stem}.hcs.json"))
}

/// A raw array of the `.hcs.bin` file.
#[derive(Debug, Clone)]
pub struct BinArray {
    /// numpy dtype string, for example `<f4`, `<i4`, `|b1`.
    pub dtype: String,
    pub shape: Vec<usize>,
    pub bytes: Vec<u8>,
}

impl BinArray {
    /// Number of rows (the first dimension), or 1 for a scalar.
    pub fn rows(&self) -> usize {
        self.shape.first().copied().unwrap_or(1)
    }
    pub fn item_size(&self) -> usize {
        self.dtype.get(2..).and_then(|n| n.parse().ok()).unwrap_or(1)
    }
    pub fn to_f32(&self) -> Result<Vec<f32>> {
        match self.dtype.as_str() {
            "<f4" => Ok(self.bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()),
            d => Err(Error::msg(format!("sidecar array dtype {d} is not <f4"))),
        }
    }
    pub fn to_i32(&self) -> Result<Vec<i32>> {
        match self.dtype.as_str() {
            "<i4" => Ok(self.bytes.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()),
            "<i2" => Ok(self.bytes.chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]]) as i32).collect()),
            "|i1" | "i1" => Ok(self.bytes.iter().map(|&b| b as i8 as i32).collect()),
            "|b1" | "?" => Ok(self.bytes.iter().map(|&b| (b != 0) as i32).collect()),
            d => Err(Error::msg(format!("sidecar array dtype {d} is not an integer type"))),
        }
    }
}

/// One action blob of the store, decoded.
#[derive(Debug, Clone)]
pub struct ActionBlob {
    /// `{"fcurve_record": [...], "layers": [{"name", "strips": [{"type", "channelbags": [{"slot_handle", "fcurves", "groups"}]}]}], "arrays": [...]}`.
    /// Each F-curve is `[data_path, array_index, keys, extrapolation, group, mute, auto_smoothing, color_mode, extra...]`.
    pub header: Value,
    /// The key arrays (`co`, `handle_left`, ... `period`), each with all keys of all F-curves in header order.
    pub arrays: Vec<(String, BinArray)>,
}

impl ActionBlob {
    /// All F-curve records in header order.
    pub fn fcurves(&self) -> Vec<&Value> {
        let mut out = Vec::new();
        for layer in self.header["layers"].as_array().into_iter().flatten() {
            for strip in layer["strips"].as_array().into_iter().flatten() {
                for bag in strip["channelbags"].as_array().into_iter().flatten() {
                    out.extend(bag["fcurves"].as_array().into_iter().flatten());
                }
            }
        }
        out
    }
    pub fn key_count(&self) -> usize {
        self.fcurves().iter().map(|f| f[2].as_u64().unwrap_or(0) as usize).sum()
    }
}

/// A sidecar file, opened.
pub struct Sidecar {
    pub json_path: PathBuf,
    pub doc: Value,
    bin_path: PathBuf,
    store_root: Option<PathBuf>,
}

impl Sidecar {
    /// Open the sidecar of `p` (a `.glb`, `.hcs.json` or `.hcs.bin` path).
    pub fn open(p: &Path) -> Result<Sidecar> {
        let json_path = path_for(p);
        let text = std::fs::read(&json_path).map_err(|e| Error::msg(format!("sidecar {}: {e}", json_path.display())))?;
        let doc: Value = serde_json::from_slice(&text).map_err(|e| Error::msg(format!("sidecar {}: {e}", json_path.display())))?;
        let format = doc["format"].as_str().unwrap_or("");
        if format != "hcs-1" {
            return Err(Error::msg(format!("sidecar {}: format {format:?} is not \"hcs-1\"", json_path.display())));
        }
        let dir = json_path.parent().unwrap_or(Path::new(".")).to_path_buf();
        let bin_name = doc["bin"].as_str().map(str::to_string).unwrap_or_else(|| {
            json_path.file_name().unwrap_or_default().to_string_lossy().replace(".hcs.json", ".hcs.bin")
        });
        let store_root = dir.ancestors().find(|a| a.join("_store").is_dir()).map(Path::to_path_buf);
        Ok(Sidecar { bin_path: dir.join(bin_name), json_path, doc, store_root })
    }

    pub fn data(&self) -> &Map<String, Value> {
        static EMPTY: std::sync::OnceLock<Map<String, Value>> = std::sync::OnceLock::new();
        self.doc["data"].as_object().unwrap_or_else(|| EMPTY.get_or_init(Map::new))
    }

    /// The `bpy.data` collections that the file has (for example `objects`, `meshes`, `actions`), in file order.
    pub fn collections(&self) -> Vec<String> {
        self.data().keys().cloned().collect()
    }

    /// The datablock names (`name_full`) of one collection, in `bpy.data` order.
    pub fn names(&self, coll: &str) -> Vec<String> {
        self.data().get(coll).and_then(Value::as_object).map(|m| m.keys().cloned().collect()).unwrap_or_default()
    }

    pub fn get(&self, coll: &str, name: &str) -> Option<&Value> {
        self.data().get(coll)?.get(name)
    }

    /// The datablock that an `{"$id": "coll/name"}` reference points to.
    pub fn resolve(&self, r: &Value) -> Option<&Value> {
        let (c, n) = id_ref(r)?;
        self.get(c, n)
    }

    /// Read a `{"$bin": [offset, nbytes], "dtype", "shape"}` array.
    pub fn array(&self, r: &Value) -> Result<BinArray> {
        let b = r["$bin"].as_array().ok_or_else(|| Error::msg("sidecar: value is not a $bin array"))?;
        let off = b.first().and_then(Value::as_u64).unwrap_or(0);
        let n = b.get(1).and_then(Value::as_u64).unwrap_or(0) as usize;
        let mut f = File::open(&self.bin_path).map_err(|e| Error::msg(format!("sidecar {}: {e}", self.bin_path.display())))?;
        f.seek(SeekFrom::Start(off))?;
        let mut bytes = vec![0u8; n];
        f.read_exact(&mut bytes).map_err(|e| Error::msg(format!("sidecar {} [{off}, {n}]: {e}", self.bin_path.display())))?;
        let dtype = r["dtype"].as_str().unwrap_or("|u1").to_string();
        let shape: Vec<usize> = r["shape"].as_array().into_iter().flatten().filter_map(Value::as_u64).map(|x| x as usize).collect();
        let arr = BinArray { dtype, shape, bytes };
        let want = arr.shape.iter().product::<usize>() * arr.item_size();
        if want != n {
            return Err(Error::msg(format!("sidecar {}: array [{off}, {n}] has shape {:?} of {} ({want} bytes)", self.bin_path.display(), arr.shape, arr.dtype)));
        }
        Ok(arr)
    }

    /// Absolute path of a `_store/...` file.
    pub fn store_path(&self, rel: &str) -> Result<PathBuf> {
        let root = self.store_root.as_ref().ok_or_else(|| Error::msg(format!("sidecar {}: no parent folder has _store/", self.json_path.display())))?;
        Ok(root.join(rel))
    }

    /// Decode the F-curve blob of one action.
    pub fn action(&self, name: &str) -> Result<ActionBlob> {
        let act = self.get("actions", name).ok_or_else(|| Error::msg(format!("sidecar: no action {name:?}. Actions: {}", self.names("actions").join(", "))))?;
        let rel = act["action"]["channels"].as_str().ok_or_else(|| Error::msg(format!("sidecar: action {name:?} has no channels blob")))?;
        let path = self.store_path(rel)?;
        let z = std::fs::read(&path).map_err(|e| Error::msg(format!("sidecar store {}: {e}", path.display())))?;
        let mut raw = Vec::new();
        flate2::read::ZlibDecoder::new(&z[..]).read_to_end(&mut raw).map_err(|e| Error::msg(format!("sidecar store {}: {e}", path.display())))?;
        if raw.len() < 4 {
            return Err(Error::msg(format!("sidecar store {}: blob is too short", path.display())));
        }
        let hl = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]) as usize;
        let header: Value = serde_json::from_slice(raw.get(4..4 + hl).unwrap_or(&[])).map_err(|e| Error::msg(format!("sidecar store {}: {e}", path.display())))?;
        let mut blob = ActionBlob { header, arrays: Vec::new() };
        let keys = blob.key_count();
        let mut at = 4 + hl;
        for a in blob.header["arrays"].as_array().cloned().unwrap_or_default() {
            let n = a["nbytes"].as_u64().unwrap_or(0) as usize;
            let width = a["width"].as_u64().unwrap_or(1) as usize;
            let dtype = a["dtype"].as_str().unwrap_or("<f4").to_string();
            let bytes = raw.get(at..at + n).ok_or_else(|| Error::msg(format!("sidecar store {}: blob ends before array {}", path.display(), a["name"])))?.to_vec();
            at += n;
            let shape = if width > 1 { vec![keys, width] } else { vec![keys] };
            let arr = BinArray { dtype, shape, bytes };
            if keys * width * arr.item_size() != n {
                return Err(Error::msg(format!("sidecar store {}: array {} has {n} bytes for {keys} keys", path.display(), a["name"])));
            }
            blob.arrays.push((a["name"].as_str().unwrap_or("").to_string(), arr));
        }
        if at != raw.len() {
            return Err(Error::msg(format!("sidecar store {}: {} bytes after the last array", path.display(), raw.len() - at)));
        }
        Ok(blob)
    }

    /// Names and counts, computed from the sidecar data and arrays (the form of the sidecar oracle script).
    pub fn summary(&self) -> Result<Value> {
        let mut names = Map::new();
        for c in self.collections() {
            names.insert(c.clone(), json!(self.names(&c)));
        }
        let mut meshes = Map::new();
        for (name, me) in self.data().get("meshes").and_then(Value::as_object).into_iter().flatten() {
            meshes.insert(name.clone(), self.mesh_summary(name, &me["mesh"])?);
        }
        let mut objects = Map::new();
        for (name, ob) in self.data().get("objects").and_then(Value::as_object).into_iter().flatten() {
            objects.insert(name.clone(), json!({
                "type": ob["type"],
                "data": ref_name(&ob["data"]),
                "parent": ref_name(&ob["parent"]),
                "vertex_groups": field_list(&ob["vertex_groups"], "name"),
                "modifiers": ob["modifiers"].as_array().into_iter().flatten().map(|m| json!([m["name"], m["type"]])).collect::<Vec<_>>(),
                "constraints": field_list(&ob["constraints"], "name"),
            }));
        }
        let mut armatures = Map::new();
        for (name, a) in self.data().get("armatures").and_then(Value::as_object).into_iter().flatten() {
            armatures.insert(name.clone(), json!(field_list(&a["bones"], "name")));
        }
        let mut shape_keys = Map::new();
        for (name, k) in self.data().get("shape_keys").and_then(Value::as_object).into_iter().flatten() {
            shape_keys.insert(name.clone(), json!(field_list(&k["keys"]["key_blocks"], "name")));
        }
        let mut actions = Map::new();
        for (name, a) in self.data().get("actions").and_then(Value::as_object).into_iter().flatten() {
            let blob = self.action(name)?;
            actions.insert(name.clone(), json!({
                "fcurves": blob.fcurves().len(),
                "keys": blob.key_count(),
                "slots": field_list(&a["action"]["slots"], "identifier"),
            }));
        }
        let mut collections = Map::new();
        for (name, c) in self.data().get("collections").and_then(Value::as_object).into_iter().flatten() {
            collections.insert(name.clone(), json!({
                "objects": c["objects"].as_array().into_iter().flatten().map(ref_name).collect::<Vec<_>>(),
                "children": c["children"].as_array().into_iter().flatten().map(ref_name).collect::<Vec<_>>(),
            }));
        }
        let sum = |m: &Map<String, Value>, k: &str| m.values().map(|v| v[k].as_u64().unwrap_or(0)).sum::<u64>();
        let totals = json!({
            "objects": objects.len(),
            "meshes": meshes.len(),
            "verts": sum(&meshes, "verts"),
            "faces": sum(&meshes, "faces"),
            "bones": armatures.values().map(|b| b.as_array().map_or(0, Vec::len)).sum::<usize>(),
            "shape_keys": shape_keys.values().map(|b| b.as_array().map_or(0, Vec::len)).sum::<usize>(),
            "actions": actions.len(),
            "fcurves": sum(&actions, "fcurves"),
            "keys": sum(&actions, "keys"),
        });
        Ok(json!({"names": names, "meshes": meshes, "objects": objects, "armatures": armatures, "shape_keys": shape_keys,
                  "actions": actions, "collections": collections, "totals": totals}))
    }

    /// Mesh counts from the arrays: verts = rows of `position`, edges = rows of `.edge_verts`,
    /// faces = rows of `face_offsets`, corners = rows of `.corner_vert`, weights = rows of `weights.groups`.
    /// A mesh with no element of a domain has no array for it; then the recorded count must be 0.
    fn mesh_summary(&self, name: &str, m: &Value) -> Result<Value> {
        let attrs = m["attributes"].as_array().cloned().unwrap_or_default();
        let rows = |attr: &str| -> Result<Option<usize>> {
            match attrs.iter().find(|a| a["name"] == attr) {
                Some(a) => Ok(Some(self.array(&a["data"])?.rows())),
                None => Ok(None),
            }
        };
        let counted = |k: &str, got: Option<usize>| -> Result<usize> {
            let rec = m["counts"][k].as_u64().unwrap_or(0) as usize;
            match got {
                Some(n) if n != rec => Err(Error::msg(format!("sidecar mesh {name:?}: {k} array has {n} rows, counts.{k} = {rec}"))),
                Some(n) => Ok(n),
                None if rec == 0 => Ok(0),
                None => Err(Error::msg(format!("sidecar mesh {name:?}: no array for {k}, counts.{k} = {rec}"))),
            }
        };
        let faces = if m["face_offsets"].is_object() { Some(self.array(&m["face_offsets"])?.rows()) } else { None };
        let weights = if m["weights"].is_object() { self.array(&m["weights"]["groups"])?.rows() } else { 0 };
        Ok(json!({
            "verts": counted("verts", rows("position")?)?,
            "edges": counted("edges", rows(".edge_verts")?)?,
            "faces": counted("faces", faces)?,
            "corners": counted("corners", rows(".corner_vert")?)?,
            "attributes": field_list(&m["attributes"], "name"),
            "uv_layers": field_list(&m["uv_layers"], "name"),
            "weights": weights,
        }))
    }
}

/// `{"$id": "coll/name"}` -> `("coll", "name")`. Collection identifiers have no `/`; names can have one.
pub fn id_ref(r: &Value) -> Option<(&str, &str)> {
    r["$id"].as_str()?.split_once('/')
}

fn ref_name(r: &Value) -> Value {
    id_ref(r).map_or(Value::Null, |(_, n)| json!(n))
}

fn field_list(v: &Value, key: &str) -> Vec<Value> {
    v.as_array().into_iter().flatten().map(|x| x[key].clone()).collect()
}

pub fn register(reg: &mut Registry) {
    reg.add(OpSpec {
        name: "sidecar",
        group: "scene",
        doc: "Read the M3 sidecar (.hcs.json + .hcs.bin, format hcs-1) of a converted .blend. Without collection: names and counts of all data. \
              With collection: the datablock names. With collection and name: the datablock (actions also give the decoded F-curve header).",
        params: vec![
            req("path", PType::Str, "the converted .glb, or its .hcs.json"),
            opt("collection", PType::Str, json!(""), "bpy.data collection, for example objects, meshes, actions, node_groups"),
            opt("name", PType::Str, json!(""), "datablock name (name_full)"),
        ],
        run: Arc::new(|ctx, a| {
            let sc = Sidecar::open(&ctx.path(&a.str("path")))?;
            let coll = a.str("collection");
            let name = a.str("name");
            if coll.is_empty() {
                let mut s = sc.summary()?;
                s["format"] = sc.doc["format"].clone();
                s["source"] = sc.doc["source"].clone();
                s["glb"] = sc.doc["glb"].clone();
                s["not_recorded"] = sc.doc["not_recorded"].clone();
                return Ok(s);
            }
            if !sc.data().contains_key(&coll) {
                return Err(Error::msg(format!("sidecar has no collection {coll:?}. Collections: {}", sc.collections().join(", "))));
            }
            if name.is_empty() {
                return Ok(json!(sc.names(&coll)));
            }
            let d = sc.get(&coll, &name).ok_or_else(|| Error::msg(format!("sidecar: no {coll} datablock {name:?}. Names: {}", sc.names(&coll).join(", "))))?;
            let mut d = d.clone();
            if coll == "actions" {
                d["channels_header"] = sc.action(&name)?.header;
            }
            Ok(d)
        }),
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn path_for_glb_and_json() {
        assert_eq!(path_for(Path::new("/a/b.glb")), PathBuf::from("/a/b.hcs.json"));
        assert_eq!(path_for(Path::new("/a/b.hcs.json")), PathBuf::from("/a/b.hcs.json"));
        assert_eq!(path_for(Path::new("/a/b.hcs.bin")), PathBuf::from("/a/b.hcs.json"));
    }

    #[test]
    fn id_ref_keeps_slash_in_name() {
        let r = json!({"$id": "objects/a/b"});
        assert_eq!(id_ref(&r), Some(("objects", "a/b")));
    }

    #[test]
    fn reads_written_sidecar() {
        let dir = std::env::temp_dir().join(format!("hcsmith_sidecar_test_{}", std::process::id()));
        std::fs::create_dir_all(dir.join("_store/actions")).unwrap();
        let pos: Vec<u8> = [0f32, 1., 2., 3., 4., 5.].iter().flat_map(|x| x.to_le_bytes()).collect();
        let fo: Vec<u8> = [0i32].iter().flat_map(|x| x.to_le_bytes()).collect();
        let mut bin = pos.clone();
        bin.extend(&fo);
        std::fs::write(dir.join("m.hcs.bin"), &bin).unwrap();
        // action blob: 1 F-curve with 2 keys, one array "co" (width 2, f4)
        let head = json!({"layers": [{"name": "L", "strips": [{"type": "KEYFRAME", "channelbags": [{"slot_handle": 1, "groups": [],
            "fcurves": [["location", 0, 2, "CONSTANT", null, 0, "NONE", "AUTO_RAINBOW"]]}]}]}],
            "arrays": [{"name": "co", "dtype": "<f4", "width": 2, "nbytes": 16}]});
        let hb = serde_json::to_vec(&head).unwrap();
        let mut raw = (hb.len() as u32).to_le_bytes().to_vec();
        raw.extend(&hb);
        raw.extend([1f32, 0., 2., 1.].iter().flat_map(|x| x.to_le_bytes()));
        let mut z = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::fast());
        std::io::Write::write_all(&mut z, &raw).unwrap();
        std::fs::write(dir.join("_store/actions/x.z"), z.finish().unwrap()).unwrap();
        let doc = json!({"format": "hcs-1", "bin": "m.hcs.bin", "data": {
            "objects": {"Tri": {"type": "MESH", "data": {"$id": "meshes/Tri"}, "parent": null, "vertex_groups": [], "modifiers": [], "constraints": []}},
            "meshes": {"Tri": {"mesh": {"counts": {"verts": 2, "edges": 0, "faces": 1, "corners": 0},
                "attributes": [{"name": "position", "data": {"$bin": [0, 24], "dtype": "<f4", "shape": [2, 3]}}],
                "face_offsets": {"$bin": [24, 4], "dtype": "<i4", "shape": [1]}, "uv_layers": []}}},
            "actions": {"Act": {"action": {"channels": "_store/actions/x.z", "slots": [{"identifier": "OBTri"}]}}}}});
        std::fs::write(dir.join("m.hcs.json"), serde_json::to_vec(&doc).unwrap()).unwrap();
        let sc = Sidecar::open(&dir.join("m.glb")).unwrap();
        let s = sc.summary().unwrap();
        assert_eq!(s["meshes"]["Tri"]["verts"], 2);
        assert_eq!(s["objects"]["Tri"]["data"], "Tri");
        assert_eq!(s["actions"]["Act"], json!({"fcurves": 1, "keys": 2, "slots": ["OBTri"]}));
        assert_eq!(s["totals"]["faces"], 1);
        let pos = sc.array(&doc["data"]["meshes"]["Tri"]["mesh"]["attributes"][0]["data"]).unwrap().to_f32().unwrap();
        assert_eq!(pos[5], 5.0);
        let blob = sc.action("Act").unwrap();
        assert_eq!(blob.arrays[0].1.to_f32().unwrap(), vec![1., 0., 2., 1.]);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
