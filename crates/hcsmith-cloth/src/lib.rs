#![recursion_limit = "256"]
//! hcsmith-cloth: cloth simulation for hcsmith.
//!
//! - `solver: "implicit"`: a port of the Blender cloth modifier solver (Blender 5.2, commit fbe6228,
//!   GPL-2.0-or-later): mass-spring model with angular bending, implicit Euler with a filtered
//!   conjugate gradient, pins, sewing springs, object collision and self collision.
//! - `solver: "xpbd"`: a port of our clothing studio live solver (`live-worker.js`) with
//!   self collision added.
//!
//! Op parameters and reports are Z-up metres (like Blender).

pub mod cloth;
pub mod collision;
pub mod drape;
pub mod geom;
pub mod implicit;
pub mod mesh_op;
pub mod npz;
pub mod sdf;
pub mod op;
pub mod pool;
pub mod xpbd;

pub use op::register;
