//! hcsmith Python API.
//!
//! - `_hcsmith_native`: the Rust module (math, spatial trees, native mesh and scene handles).
//! - `hcsmith`: the Python package (`python/hcsmith/*.py`) with the bpy-like layer.
//!
//! Two ways to run it:
//! - `hcsmith py script.py -- args`: the CLI embeds CPython, registers `_hcsmith_native` with
//!   `append_to_inittab` and installs the `hcsmith` package from the source in this crate
//!   (`install_package`);
//! - a wheel (`--features extension-module,abi3`): `_hcsmith_native.abi3.so` plus the
//!   `hcsmith/` package folder.

use pyo3::prelude::*;

pub mod math;
pub mod native_bmelem;
pub mod native_bmesh;
pub mod native_fbx;
pub mod native_formats;
pub mod native_shapekeys;
pub mod native_armature;
pub mod native_action;
pub mod native_image;
pub mod native_mesh;
pub mod native_mod_msb;
pub mod native_pbr;
pub mod native_render;
pub mod native_workbench;
pub mod native_frames;
pub mod native_scene;
pub mod spatial;

/// Python source of the `hcsmith` package `__init__.py`.
pub const PACKAGE_SOURCE: &str = include_str!("../python/hcsmith/__init__.py");

/// All files of the `hcsmith` package: (module name, file name, source). Lanes own one file each:
/// `_bmesh.py` M2-A, `_bmesh_ops_b.py` M2-B, `_material.py` and `image.py` M4-A, `_fbx.py` M4-B,
/// `_formats.py` M4-C. A new file needs a line here (lead file).
pub const PACKAGE_FILES: &[(&str, &str, &str)] = &[
    ("hcsmith", "__init__.py", PACKAGE_SOURCE),
    ("hcsmith._material", "_material.py", include_str!("../python/hcsmith/_material.py")),
    ("hcsmith._bmesh", "_bmesh.py", include_str!("../python/hcsmith/_bmesh.py")),
    ("hcsmith._bmesh_ops_b", "_bmesh_ops_b.py", include_str!("../python/hcsmith/_bmesh_ops_b.py")),
    ("hcsmith.image", "image.py", include_str!("../python/hcsmith/image.py")),
    ("hcsmith._fbx", "_fbx.py", include_str!("../python/hcsmith/_fbx.py")),
    ("hcsmith._mod_msa", "_mod_msa.py", include_str!("../python/hcsmith/_mod_msa.py")),
    ("hcsmith._formats", "_formats.py", include_str!("../python/hcsmith/_formats.py")),
    ("hcsmith._shapekeys", "_shapekeys.py", include_str!("../python/hcsmith/_shapekeys.py")),
    ("hcsmith._armature", "_armature.py", include_str!("../python/hcsmith/_armature.py")),
    ("hcsmith._action", "_action.py", include_str!("../python/hcsmith/_action.py")),
    ("hcsmith._render", "_render.py", include_str!("../python/hcsmith/_render.py")),
    ("hcsmith._render_workbench", "_render_workbench.py", include_str!("../python/hcsmith/_render_workbench.py")),
    ("hcsmith._render_anim", "_render_anim.py", include_str!("../python/hcsmith/_render_anim.py")),
    ("hcsmith._render_eevee", "_render_eevee.py", include_str!("../python/hcsmith/_render_eevee.py")),
    ("hcsmith._mod_msd", "_mod_msd.py", include_str!("../python/hcsmith/_mod_msd.py")),
    ("hcsmith._mod_msd_cloth", "_mod_msd_cloth.py", include_str!("../python/hcsmith/_mod_msd_cloth.py")),
    ("hcsmith._modstack_defaults", "_modstack_defaults.py", include_str!("../python/hcsmith/_modstack_defaults.py")),
    ("hcsmith._mod_msc", "_mod_msc.py", include_str!("../python/hcsmith/_mod_msc.py")),
    ("hcsmith._collection", "_collection.py", include_str!("../python/hcsmith/_collection.py")),
    ("hcsmith._modstack", "_modstack.py", include_str!("../python/hcsmith/_modstack.py")),
    ("hcsmith._mod_msb", "_mod_msb.py", include_str!("../python/hcsmith/_mod_msb.py")),
    ("hcsmith._primitives", "_primitives.py", include_str!("../python/hcsmith/_primitives.py")),
    ("hcsmith._units", "_units.py", include_str!("../python/hcsmith/_units.py")),
];

/// Import hook for the embedded package: a meta path finder that serves `PACKAGE_FILES`.
const BOOTSTRAP: &str = r#"
import sys, importlib.abc, importlib.util

class _HcsmithFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def __init__(self, files):
        self.files = files
    def find_spec(self, name, path=None, target=None):
        if name not in self.files:
            return None
        return importlib.util.spec_from_loader(name, self, origin="<hcsmith>/hcsmith/" + self.files[name][0],
                                               is_package=(name == "hcsmith"))
    def create_module(self, spec):
        return None
    def exec_module(self, module):
        fname, src = self.files[module.__name__]
        module.__file__ = "<hcsmith>/hcsmith/" + fname
        exec(compile(src, module.__file__, "exec"), module.__dict__)

sys.meta_path.insert(0, _HcsmithFinder(_hcsmith_files))
"#;

#[pymodule]
fn _hcsmith_native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = m.py();
    m.add("__doc__", "hcsmith native module (Rust): math, spatial trees, mesh and scene handles.")?;
    m.add("VERSION", env!("CARGO_PKG_VERSION"))?;
    m.add_class::<native_mesh::MeshData>()?;
    m.add_class::<native_scene::SceneData>()?;
    math::register(py, m)?;
    native_bmesh::register(py, m)?;
    native_bmelem::register(py, m)?;
    native_image::register(py, m)?;
    native_fbx::register(py, m)?;
    native_formats::register(py, m)?;
    native_shapekeys::register(py, m)?;
    native_armature::register(py, m)?;
    native_action::register(py, m)?;
    native_render::register(py, m)?;
    native_workbench::register(py, m)?;
    native_frames::register(py, m)?;
    native_mod_msb::register(py, m)?;
    native_pbr::register(py, m)?;
    Ok(())
}

/// Register `_hcsmith_native` as a built-in module. Call before the interpreter starts.
pub fn append_to_inittab() {
    pyo3::append_to_inittab!(_hcsmith_native);
}

/// Make `import hcsmith` work in an embedded interpreter: install a meta path finder that serves
/// the package files (`PACKAGE_FILES`), then import `hcsmith`.
pub fn install_package(py: Python<'_>) -> PyResult<()> {
    use pyo3::types::{PyDict, PyTuple};
    let files = PyDict::new(py);
    for (module, file, src) in PACKAGE_FILES {
        files.set_item(*module, PyTuple::new(py, [*file, *src])?)?;
    }
    let g = PyDict::new(py);
    g.set_item("__builtins__", py.import("builtins")?)?;
    g.set_item("_hcsmith_files", files)?;
    py.run(&std::ffi::CString::new(BOOTSTRAP).expect("no NUL"), Some(&g), None)?;
    py.import("hcsmith")?;
    Ok(())
}
