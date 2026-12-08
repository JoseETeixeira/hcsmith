//! hcsmith core: a headless 3D toolkit for AI agents.
//!
//! Storage is glTF 2.0 (Y-up). Op parameters and reports are Z-up metres (see `scene::axes`).
//! The stable API for plugin crates is documented in `tool-notes/CORE_API.md`.

pub mod bevel;
pub mod builtin;
pub mod bvh;
pub mod csgtools;
pub mod gltf;
pub mod holefill;
pub mod inspect;
pub mod mesh;
pub mod model;
pub mod ops;
pub mod reduce;
pub mod render;
pub mod repair;
pub mod rig;
pub mod scene;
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
    r
}
