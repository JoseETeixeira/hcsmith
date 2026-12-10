//! Image save like Blender 5.2 `Image.save()` / `save_render()` (image_save.cc) and `pack()` of a
//! changed image (`image_memorypack_imbuf`).
//!
//! Save: `IMB_colormanagement_imbuf_for_write` (alpha under black for non-RGBA output, then a
//! colour space conversion from the buffer space to the image space), then the format writer:
//! - PNG through OIIO (format_png.cc + openimageio_support.cc): `oiio_write_prepare` makes the
//!   file channels (BW = Rec.709 luma sum, BW_A = {0, 3}, RGB = trim); a 16-bit save of a managed
//!   float buffer de-associates alpha in float (OIIO PNGOutput::deassociateAlpha); float to
//!   integer is `round(v * max)` clamped (OIIO convert_type).
//! - JPEG through libjpeg (format_jpeg.cc): RGB, or gray (BW takes the R channel).

use hcsmith_core::render::engines;
use crate::codec::{self, Samples};
use crate::color::{self, Space};
use crate::imbuf::{ColorMode, FileType, ImBuf};

/// Rec.709 luma of the Blender OCIO config (`luma: [0.2126, 0.7152, 0.0722]`).
const LUMA: [f32; 3] = [0.2126, 0.7152, 0.0722];

/// Settings of one save (ImageFormatData subset).
#[derive(Clone, Debug)]
pub struct SaveOptions {
    pub ftype: FileType,
    /// 8 or 16 (PNG).
    pub depth: u8,
    pub color_mode: ColorMode,
    pub quality: u8,
    /// The colour space of the file (`linear_colorspace_settings`).
    pub space: Space,
    /// `save_as_render` (`Image.save_render`): the display transform of the scene (`view`, display sRGB) goes on a
    /// float buffer, and an 8-bit file gets straight bytes (see `imbuf_for_write`).
    pub render: bool,
    /// `save_as_render`: `scene.view_settings` (JSON, the Blender names). None or the plain Standard view: the
    /// sRGB display transform of this crate. Other views use `hcsmith_core::render::engines::display_processor`.
    pub view: Option<serde_json::Value>,
    /// The LUT folder override of the display processor (`ocio_dir`).
    pub ocio_dir: Option<String>,
    /// `save_as_render`: `ibuf->dither` (a render result: `scene.render.dither_intensity`; another image: 0).
    pub dither: f32,
}

impl SaveOptions {
    /// `BKE_image_format_from_imbuf` + `BKE_image_save_options_init` for `Image.save()`.
    /// `image_space`: the image colour space; `generated`: `source == 'GENERATED'` (a generated
    /// image that is not data saves as sRGB).
    pub fn from_imbuf(ib: &ImBuf, image_space: Space, generated: bool) -> SaveOptions {
        let depth = match ib.ftype {
            FileType::Png => {
                if ib.png16 || ib.float.is_some() {
                    16
                } else {
                    8
                }
            }
            _ => 8,
        };
        let space = if generated && !image_space.is_data() { Space::Srgb } else { image_space };
        // image_save.cc BKE_image_save_options_init: only BW, RGB and RGBA are kept (BW_A -> RGBA);
        // BKE_imbuf_write_as then writes with that colour mode.
        let color_mode = match ib.color_mode {
            ColorMode::BwA => ColorMode::Rgba,
            m => m,
        };
        SaveOptions { ftype: ib.ftype, depth, color_mode, quality: if ib.quality == 0 { 90 } else { ib.quality }, space, render: false, view: None, ocio_dir: None, dither: 0.0 }
    }
}

/// Float -> integer like OIIO convert_type (SIMD path: simd::round, then clamp). The Blender 5.2
/// build rounds halves away from zero (measured: 16-bit ties x.5 go up).
#[inline]
fn f_to_u8(v: f32) -> u8 {
    let s = (v * 255.0f32).round();
    s.clamp(0.0, 255.0) as u8
}
#[inline]
fn f_to_u16(v: f32) -> u16 {
    let s = (v * 65535.0f32).round();
    s.clamp(0.0, 65535.0) as u16
}

/// `unit_float_to_uchar_clamp` (BLI_math_base.h, float arithmetic).
#[inline]
fn unit_float_to_uchar_clamp(v: f32) -> u8 {
    if v <= 0.0 {
        0
    } else if v > 1.0f32 - 0.5f32 / 255.0f32 {
        255
    } else {
        (255.0f32 * v + 0.5f32) as u8
    }
}

/// `premul_float_to_straight_uchar` (BLI_math_color_inline.cc): premultiplied float RGBA to straight bytes.
#[inline]
fn premul_float_to_straight_uchar(c: [f32; 4]) -> [u8; 4] {
    if c[3] == 0.0 || c[3] == 1.0 {
        return c.map(unit_float_to_uchar_clamp);
    }
    let inv = 1.0f32 / c[3];
    [unit_float_to_uchar_clamp(c[0] * inv), unit_float_to_uchar_clamp(c[1] * inv), unit_float_to_uchar_clamp(c[2] * inv), unit_float_to_uchar_clamp(c[3])]
}

/// The display processor on a float buffer with predivide (OCIO `apply_predivide`: divide by an alpha that is not
/// 0 or 1, convert, multiply). One or two channels: the grey value goes through the processor as RGB.
fn apply_display(f: &mut [f32], ch: usize, p: &engines::DisplayProcessor) {
    // A one-entry cache (large areas of one value); the key is the bit pattern, so the values do not change.
    let mut last: Option<([u32; 3], [f32; 3])> = None;
    let mut p = |c: [f32; 3]| -> [f32; 3] {
        let k = c.map(f32::to_bits);
        match last {
            Some((lk, v)) if lk == k => v,
            _ => {
                let v = p(c);
                last = Some((k, v));
                v
            }
        }
    };
    for px in f.chunks_exact_mut(ch) {
        match ch {
            1 | 2 => px[0] = p([px[0]; 3])[0],
            3 => {
                let o = p([px[0], px[1], px[2]]);
                px[..3].copy_from_slice(&o);
            }
            _ => {
                let a = px[3];
                let o = if a == 0.0 || a == 1.0 {
                    p([px[0], px[1], px[2]])
                } else {
                    let inv = 1.0f32 / a;
                    p([px[0] * inv, px[1] * inv, px[2] * inv]).map(|v| v * a)
                };
                px[..3].copy_from_slice(&o);
            }
        }
    }
}

/// The buffer that the format writer gets (after `IMB_colormanagement_imbuf_for_write`).
struct WriteBuf {
    x: usize,
    y: usize,
    byte: Option<Vec<u8>>,
    float: Option<Vec<f32>>,
    channels: usize,
    /// The float buffer is "managed" (it has a colour space or is data): OIIO de-associates alpha.
    float_managed: bool,
}

fn imbuf_for_write(ib: &ImBuf, o: &SaveOptions) -> Result<WriteBuf, String> {
    let byte_output = o.depth == 8 || o.ftype == FileType::Jpeg;
    let mut wb = WriteBuf { x: ib.x, y: ib.y, byte: ib.byte.clone(), float: ib.float.clone(), channels: ib.channels, float_managed: ib.colorspace.is_data() };
    if wb.float.is_some() {
        // A float buffer is the master copy; a byte copy is made again from it on demand.
        wb.byte = None;
    }
    if o.color_mode != ColorMode::Rgba {
        if let Some(f) = wb.float.as_mut() {
            if wb.channels == 4 {
                for p in f.chunks_exact_mut(4) {
                    // madd_v3_v3fl(pix, backcol = 0, 1 - a): pix += 0 * mul.
                    let mul = 1.0f32 - p[3];
                    p[0] += 0.0 * mul;
                    p[1] += 0.0 * mul;
                    p[2] += 0.0 * mul;
                    p[3] = 1.0;
                }
            }
        }
        if let Some(b) = wb.byte.as_mut() {
            for p in b.chunks_exact_mut(4) {
                if p[3] == 255 {
                } else if p[3] == 0 {
                    p[0] = 0;
                    p[1] = 0;
                    p[2] = 0;
                } else {
                    let alpha = (p[3] as f64 / 255.0) as f32;
                    let mul = 1.0f32 - alpha;
                    for c in 0..3 {
                        p[c] = (p[c] as f32 * alpha + mul * 0.0f32) as u8;
                    }
                }
                p[3] = 255;
            }
        }
    }
    // save_as_render with a float buffer (`Image.save_render`, view transform "Standard", display sRGB):
    // `colormanagement_imbuf_make_display_space` = the display processor with predivide (divide by alpha when it
    // is not 0 or 1, convert, multiply), then for an 8-bit file `IMB_buffer_byte_from_float` with predivide
    // (`premul_float_to_straight_uchar`). A data buffer gets no colour conversion. Measured against Blender 5.2:
    // 8-bit RGBA, RGB and BW of a float image are equal for each pixel. `o.dither` adds the Blender dither noise.
    if o.render && wb.float.is_some() {
        let ch = wb.channels;
        let data = ib.colorspace.is_data();
        let f = wb.float.as_mut().unwrap();
        if !data {
            match o.view.as_ref().filter(|v| !engines::is_plain_standard(v)) {
                None => color::transform_float(f, ch, Space::Linear, Space::Srgb, true),
                Some(v) => {
                    let p = engines::display_processor(v, o.ocio_dir.as_deref()).map_err(|e| e.to_string())?;
                    apply_display(f, ch, &p);
                }
            }
        }
        wb.float_managed = true;
        if byte_output {
            let mut b = Vec::with_capacity(wb.x * wb.y * 4);
            for (i, p) in f.chunks_exact(ch).enumerate() {
                let px = match ch {
                    1 => [p[0], p[0], p[0], 1.0],
                    2 => [p[0], p[0], p[0], p[1]],
                    3 => [p[0], p[1], p[2], 1.0],
                    _ => [p[0], p[1], p[2], p[3]],
                };
                if o.dither != 0.0 && ch == 4 {
                    // `IMB_buffer_byte_from_float` with dither and predivide: premul_to_straight_v4_v4, then
                    // `float_to_byte_dither_v4` (rows bottom-up as in Blender; the alpha gets no dither).
                    let s = if px[3] == 0.0 || px[3] == 1.0 { px } else { let inv = 1.0f32 / px[3]; [px[0] * inv, px[1] * inv, px[2] * inv, px[3]] };
                    let d = engines::dither_random_value((i % wb.x) as i32, (i / wb.x) as i32) * 0.0033f32 * o.dither;
                    b.extend_from_slice(&[unit_float_to_uchar_clamp(d + s[0]), unit_float_to_uchar_clamp(d + s[1]), unit_float_to_uchar_clamp(d + s[2]), unit_float_to_uchar_clamp(s[3])]);
                    continue;
                }
                b.extend_from_slice(&premul_float_to_straight_uchar(px));
            }
            wb.byte = Some(b);
            wb.float = None;
        }
        return Ok(wb);
    }
    // Colour space conversion (non-render save).
    let from = if byte_output && wb.byte.is_some() {
        ib.colorspace
    } else if ib.colorspace.is_data() {
        Space::Data
    } else {
        Space::Linear
    };
    let to = o.space;
    if from == to || from.is_data() || to.is_data() {
        if byte_output && wb.byte.is_none() {
            return Err("save: an 8-bit save of a float image in the same colour space is not supported".into());
        }
        if !byte_output && to.is_data() {
            wb.float_managed = true;
        }
    } else if byte_output {
        if wb.byte.is_some() {
            return Err(format!("save: byte conversion {} -> {} is not supported", from.name(), to.name()));
        }
        return Err("save: an 8-bit save of a float image is not supported (use depth 16)".into());
    } else if let Some(f) = wb.float.as_mut() {
        color::transform_float(f, wb.channels, from, to, false);
        wb.float_managed = true;
    }
    Ok(wb)
}

/// File channels of `oiio_write_prepare` from 4 x u8 or 4 x f32 values (as f32 in 0..1 for the
/// float path, or raw u8 for the byte path).
fn file_channels_u8(b: &[u8], mode: ColorMode) -> Vec<u8> {
    match mode {
        ColorMode::Rgba => b.to_vec(),
        ColorMode::Rgb => b.chunks_exact(4).flat_map(|p| [p[0], p[1], p[2]]).collect(),
        ColorMode::BwA => b.chunks_exact(4).flat_map(|p| [p[0], p[3]]).collect(),
        ColorMode::Bw => b
            .chunks_exact(4)
            .map(|p| {
                let k = 1.0f32 / 255.0f32;
                let l = p[0] as f32 * k * LUMA[0] + p[1] as f32 * k * LUMA[1] + p[2] as f32 * k * LUMA[2];
                f_to_u8(l)
            })
            .collect(),
    }
}

fn file_channels_f32(f: &[f32], ch: usize, mode: ColorMode) -> Vec<f32> {
    let px = |p: &[f32]| -> [f32; 4] {
        match ch {
            1 => [p[0], 0.0, 0.0, 1.0],
            2 => [p[0], p[1], 0.0, 1.0],
            3 => [p[0], p[1], p[2], 1.0],
            _ => [p[0], p[1], p[2], p[3]],
        }
    };
    f.chunks_exact(ch)
        .flat_map(|p| {
            let p = px(p);
            match mode {
                ColorMode::Rgba => p.to_vec(),
                ColorMode::Rgb => p[..3].to_vec(),
                ColorMode::BwA => vec![p[0], p[3]],
                ColorMode::Bw => vec![p[0] * LUMA[0] + p[1] * LUMA[1] + p[2] * LUMA[2]],
            }
        })
        .collect()
}

/// Flip bottom-up rows to top-down (`n` values per pixel).
fn flip<T: Copy>(v: &[T], w: usize, h: usize, n: usize) -> Vec<T> {
    let mut out = Vec::with_capacity(v.len());
    for y in (0..h).rev() {
        out.extend_from_slice(&v[y * w * n..(y + 1) * w * n]);
    }
    out
}

/// Encode a PNG from a write buffer (`imb_save_png`).
fn write_png(wb: &WriteBuf, depth16: bool, mode: ColorMode, float_unassociated: bool) -> Result<Vec<u8>, String> {
    let n = mode.channels();
    let (w, h) = (wb.x, wb.y);
    let use_float = depth16 && wb.float.is_some();
    let samples = if use_float {
        let mut f = file_channels_f32(wb.float.as_ref().unwrap(), wb.channels, mode);
        let alpha = match mode {
            ColorMode::Rgba => Some(3),
            ColorMode::BwA => Some(1),
            _ => None,
        };
        if let (Some(ai), false) = (alpha, float_unassociated) {
            for p in f.chunks_exact_mut(n) {
                let a = p[ai];
                if a != 0.0 && a != 1.0 {
                    for c in 0..n {
                        if c != ai {
                            p[c] /= a;
                        }
                    }
                }
            }
        }
        let f = flip(&f, w, h, n);
        Samples::U16(f.iter().map(|&v| f_to_u16(v)).collect())
    } else {
        let b = wb.byte.as_ref().ok_or("save: no byte buffer")?;
        let c = flip(&file_channels_u8(b, mode), w, h, n);
        if depth16 {
            Samples::U16(c.iter().map(|&v| v as u16 * 257).collect())
        } else {
            Samples::U8(c)
        }
    };
    codec::encode_png(w as u32, h as u32, n as u32, &samples)
}

fn write_jpeg(wb: &WriteBuf, mode: ColorMode, quality: u8) -> Result<Vec<u8>, String> {
    let b = wb.byte.as_ref().ok_or("save: JPEG needs a byte buffer")?;
    let (w, h) = (wb.x, wb.y);
    let gray = mode == ColorMode::Bw;
    let n = if gray { 1 } else { 3 };
    let mut rows = Vec::with_capacity(w * h * n);
    for y in (0..h).rev() {
        for p in b[y * w * 4..(y + 1) * w * 4].chunks_exact(4) {
            if gray {
                rows.push(p[0]);
            } else {
                rows.extend_from_slice(&p[..3]);
            }
        }
    }
    codec::encode_jpeg(w as u32, h as u32, n as u32, &rows, quality)
}

/// Encode `ib` for `Image.save()` with the options `o`. Returns the file bytes.
pub fn encode(ib: &ImBuf, o: &SaveOptions) -> Result<Vec<u8>, String> {
    let wb = imbuf_for_write(ib, o)?;
    match o.ftype {
        FileType::Png => {
            let depth16 = o.depth == 16;
            // format_png.cc: UnassociatedAlpha = 0 only for a 16-bit save of a managed float buffer.
            let unassoc = !(depth16 && wb.float.is_some() && wb.float_managed);
            write_png(&wb, depth16, o.color_mode, unassoc)
        }
        FileType::Jpeg => write_jpeg(&wb, o.color_mode, o.quality),
        f => Err(format!("save: file format {} is not supported (PNG, JPEG)", f.name())),
    }
}

/// `image_memorypack_imbuf`: the bytes of `pack()` for a changed image. A byte buffer gives a PNG
/// (no colour management, `ibuf->color_mode` channels). Returns (bytes, "PNG" | "OPEN_EXR").
pub fn memorypack(ib: &ImBuf) -> Result<(Vec<u8>, &'static str), String> {
    if ib.float.is_some() {
        return Err("pack: a changed float image packs as OpenEXR in Blender; EXR is not supported".into());
    }
    let wb = WriteBuf { x: ib.x, y: ib.y, byte: ib.byte.clone(), float: None, channels: 4, float_managed: false };
    Ok((write_png(&wb, ib.png16, ib.color_mode, true)?, "PNG"))
}
