//! hcsmith core: a headless 3D toolkit for AI agents.
//!
//! Storage is glTF 2.0 (Y-up). Op parameters and reports are Z-up metres (see `scene::axes`).
//! The stable API for plugin crates is documented in `tool-notes/CORE_API.md`.

pub mod action;
pub mod addons;
pub mod armature;
pub mod bevel;
pub mod bm;
pub mod bmath;
pub mod builtin;
pub mod bvh;
pub mod csgtools;
pub mod delaunay;
pub mod formats;
pub mod gltf;
pub mod holefill;
pub mod inspect;
pub mod kdopbvh;
pub mod kdtree;
pub mod mesh;
pub mod modstack;
pub mod polyfill;
pub mod predicates;
pub mod model;
pub mod ops;
pub mod reduce;
pub mod render;
pub mod repair;
pub mod rig;
pub mod scene;
pub mod shapekeys;
pub mod sidecar;
pub mod topomesh;
pub mod spec;
pub mod topo;
pub mod uvunwrap;
pub mod weights;

pub use mesh::{Attribute, MeshData};
pub use scene::{Instance, Scene, axes};

/// hcsmith error: one message for the agent (it names the valid choices when it can).
#[derive(Debug, Clone)]
pub struct Error(pub String);

impl Error {
    pub fn msg(s: impl Into<String>) -> Error {
        Error(s.into())
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Error {}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error(e.to_string())
    }
}

pub type Result<T> = std::result::Result<T, Error>;

pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Registry with all built-in ops. Plugin crates call `Registry::add` on it.
pub fn registry() -> ops::Registry {
    let mut r = ops::Registry::default();
    builtin::register(&mut r);
    addons::register(&mut r);
    sidecar::register(&mut r);
    // M5 lanes: shape keys (M5-A), armatures (M5-B), actions (M5-C).
    shapekeys::register(&mut r);
    armature::register(&mut r);
    action::register(&mut r);
    render::frames::register(&mut r);
    r
}
