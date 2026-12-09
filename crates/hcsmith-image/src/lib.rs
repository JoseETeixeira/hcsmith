//! hcsmith-image: images: load, save and pixels (8-bit and 16-bit, byte-equal to Blender).
//!
//! Lane M4-A owns this crate. The Python binding is `crates/hcsmith-py/src/native_image.rs`
//! (`hcsmith.image`). Ports of Blender 5.2 (source/blender/imbuf) and of the OCIO 2.5 CPU path
//! that Blender uses for the sRGB colour space:
//!
//! - `imbuf`: the ImBuf model (bottom-up rows, byte RGBA or float buffer), load, pixels, generated
//!   images (`BKE_image_add_generated`).
//! - `codec`: PNG (png crate, like the OIIO reader) and JPEG (libjpeg-turbo with the
//!   format_jpeg.cc settings).
//! - `color`: sRGB <-> scene linear (OCIO `GammaMoncurveOpCPU*SSE` + `ssePower`).
//! - `scale`: `IMB_scale` box and nearest filters.
//! - `save`: `Image.save()` and `pack()` encoders.
//!
//! Ops (lane M4b-A): `atlas` (Material Combiner port, `atlas.rs` + `atlas_pack.rs`) and `uv_layout`
//! (io_mesh_uv_layout port, `uv_layout.rs`).

use hcsmith_core::ops::Registry;

pub mod atlas;
pub mod atlas_pack;
pub mod codec;
pub mod color;
pub mod imbuf;
pub mod save;
pub mod scale;
pub mod uv_layout;

pub use color::Space;
pub use imbuf::{AlphaMode, ColorMode, FileType, ImBuf, LoadOptions};

pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Register the ops of this crate: `atlas` and `uv_layout` (images are also used from `hcsmith py`).
pub fn register(reg: &mut Registry) {
    atlas::register(reg);
    uv_layout::register(reg);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn png_round_trip_8bit() {
        let mut ib = ImBuf::generated(5, 3, true, false, [0.0, 0.0, 0.0, 1.0], Space::Srgb);
        let px: Vec<f32> = (0..ib.pixels_len()).map(|i| (i % 256) as f32 / 255.0).collect();
        ib.pixels_set(&px).unwrap();
        let o = save::SaveOptions::from_imbuf(&ib, Space::Srgb, true);
        let bytes = save::encode(&ib, &o).unwrap();
        let back = ImBuf::load(&bytes, &LoadOptions::default()).unwrap();
        assert_eq!(back.byte, ib.byte);
        assert_eq!((back.x, back.y), (5, 3));
    }

    #[test]
    fn jpeg_round_trip_size() {
        let ib = ImBuf::generated(17, 9, false, false, [0.5, 0.25, 1.0, 1.0], Space::Srgb);
        let mut o = save::SaveOptions::from_imbuf(&ib, Space::Srgb, true);
        o.ftype = FileType::Jpeg;
        let bytes = save::encode(&ib, &o).unwrap();
        let back = ImBuf::load(&bytes, &LoadOptions::default()).unwrap();
        assert_eq!((back.x, back.y, back.color_mode), (17, 9, ColorMode::Rgb));
        assert_eq!(back.quality, 90);
        let p = back.byte.unwrap();
        assert!((p[0] as i32 - 128).abs() <= 2 && (p[2] as i32 - 255).abs() <= 2);
    }

    #[test]
    fn png16_loads_as_linear_float() {
        let samples = codec::Samples::U16(vec![0, 32768, 65535]);
        let bytes = codec::encode_png(3, 1, 1, &samples).unwrap();
        let ib = ImBuf::load(&bytes, &LoadOptions::default()).unwrap();
        let f = ib.float.unwrap();
        assert_eq!(f[0], 0.0);
        assert!((f[4] - 0.2140).abs() < 1e-3);
        assert_eq!(f[3], 1.0);
        assert!(ib.png16);
    }
}
