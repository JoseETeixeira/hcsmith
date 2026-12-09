//! File format table of the `load`, `append` and `save` ops (lead file).
//!
//! glTF (.glb, .gltf) is built in. Format crates (hcsmith-formats: .obj .ply .bvh) add an importer and a
//! saver for each file extension in their `register`. The Python format table (`hcsmith.register_format`)
//! is separate: it keeps the Blender object values of a `hcsmith py` session.

use crate::{Error, Result, Scene};
use serde_json::Value;
use std::path::Path;
use std::sync::Mutex;

/// Read a file into a new scene. Returns the scene and the warnings.
pub type ImportFn = fn(&Path, &Value) -> std::result::Result<(Scene, Vec<String>), String>;
/// Write the scene to a file. Returns the warnings.
pub type SaveFn = fn(&Scene, &Path, &Value) -> std::result::Result<Vec<String>, String>;

#[derive(Clone, Copy)]
pub struct Format {
    /// Lower case, with the dot (".obj").
    pub ext: &'static str,
    pub doc: &'static str,
    pub import: Option<ImportFn>,
    pub save: Option<SaveFn>,
}

static TABLE: Mutex<Vec<Format>> = Mutex::new(Vec::new());

/// Add a format, or replace the format with the same extension.
pub fn register(f: Format) {
    let mut t = TABLE.lock().unwrap_or_else(|e| e.into_inner());
    t.retain(|x| x.ext != f.ext);
    t.push(f);
}

/// The extension of a path, lower case, with the dot ("" if none).
pub fn ext_of(p: &Path) -> String {
    p.extension().map(|e| format!(".{}", e.to_string_lossy().to_lowercase())).unwrap_or_default()
}

pub fn is_gltf(p: &Path) -> bool {
    matches!(ext_of(p).as_str(), ".glb" | ".gltf")
}

/// All extensions: glTF first, then the registered formats.
pub fn extensions() -> Vec<String> {
    let mut out = vec![".glb".to_string(), ".gltf".to_string()];
    out.extend(TABLE.lock().unwrap_or_else(|e| e.into_inner()).iter().map(|f| f.ext.to_string()));
    out
}

pub fn find(p: &Path) -> Option<Format> {
    let e = ext_of(p);
    TABLE.lock().unwrap_or_else(|e| e.into_inner()).iter().find(|f| f.ext == e).copied()
}

fn unknown(p: &Path, what: &str) -> Error {
    Error::msg(format!("{what} {}: no format for extension {:?}. Formats: {}", p.display(), ext_of(p), extensions().join(" ")))
}

/// Import a non-glTF file into a new scene.
pub fn import(p: &Path, options: &Value) -> Result<(Scene, Vec<String>)> {
    let f = find(p).filter(|f| f.import.is_some()).ok_or_else(|| unknown(p, "import"))?;
    (f.import.unwrap())(p, options).map_err(Error::msg)
}

/// Save the scene in a non-glTF format.
pub fn save(scene: &Scene, p: &Path, options: &Value) -> Result<Vec<String>> {
    let f = find(p).filter(|f| f.save.is_some()).ok_or_else(|| unknown(p, "save"))?;
    (f.save.unwrap())(scene, p, options).map_err(Error::msg)
}

/// glTF load and save have no options: an error for a non-empty `options` object.
pub fn no_options(p: &Path, options: &Value) -> Result<()> {
    match options {
        Value::Null => Ok(()),
        Value::Object(m) if m.is_empty() => Ok(()),
        _ => Err(Error::msg(format!("{}: glTF has no options; options are for {}", p.display(), extensions()[2..].join(" ")))),
    }
}
