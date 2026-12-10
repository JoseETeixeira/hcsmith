//! hcsmith-motion: keyframe in-betweening with NVIDIA MotionBricks (SOMA model), ONNX Runtime on the CPU.
//!
//! Parts of this crate are ports of NVlabs/motionbricks v0.2.0 (Apache-2.0,
//! Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES). See THIRD_PARTY.md. The model weights are under the
//! NVIDIA Open Model Agreement and are not part of hcsmith.

pub mod rig;
pub mod runtime;
pub mod soma;
pub mod footlock;
pub mod contact;
pub mod ops;
pub mod xf;

pub use ops::register;
