//! File decoders and encoders: PNG (the `png` crate) and JPEG (libjpeg-turbo through
//! csrc/jpeg_shim.c, with the settings of Blender format_jpeg.cc).
//!
//! Decoded pixels are top-down rows with 1..4 channels, as the file stores them. The ImBuf layer
//! (`imbuf.rs`) flips them to the Blender bottom-up layout.

use std::ffi::{c_char, c_int, c_uchar, c_ulong, c_void};

/// Pixel samples of a decoded file.
#[derive(Clone, Debug)]
pub enum Samples {
    U8(Vec<u8>),
    U16(Vec<u16>),
}

/// A decoded file: top-down rows, `channels` interleaved samples.
#[derive(Clone, Debug)]
pub struct Decoded {
    pub width: u32,
    pub height: u32,
    pub channels: u32,
    pub samples: Samples,
    /// True when the file has an alpha channel (OIIO `spec.alpha_channel != -1`).
    pub has_alpha: bool,
    /// The file format: "png", "jpeg" or "webp".
    pub format: &'static str,
    /// JPEG: CMYK samples (4 channels, Blender multiplies by K).
    pub cmyk: bool,
    /// JPEG: the "NeoGeo" quality marker of Blender, or 75.
    pub quality: u8,
}

pub fn sniff(bytes: &[u8]) -> Option<&'static str> {
    if bytes.starts_with(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]) {
        Some("png")
    } else if bytes.len() > 2 && bytes[0] == 0xFF && bytes[1] == 0xD8 {
        Some("jpeg")
    } else if bytes.starts_with(b"RIFF") && bytes.len() > 12 && &bytes[8..12] == b"WEBP" {
        Some("webp")
    } else if bytes.starts_with(&[0x76, 0x2F, 0x31, 0x01]) {
        Some("exr")
    } else {
        None
    }
}

pub fn decode(bytes: &[u8]) -> Result<Decoded, String> {
    match sniff(bytes) {
        Some("png") => decode_png(bytes),
        Some("jpeg") => decode_jpeg(bytes),
        Some("webp") => decode_webp(bytes),
        Some(f) => Err(format!("image format {f:?} is not supported (supported: PNG, JPEG, WebP)")),
        None => Err("unknown image format (supported: PNG, JPEG, WebP)".into()),
    }
}

// ------------------------------------------------------------------------------------------------
// PNG
// ------------------------------------------------------------------------------------------------

/// Decode a PNG like the OIIO 3.1 PNG reader that Blender uses: palette to RGB(A), tRNS to an
/// alpha channel, gray 1/2/4-bit to 8-bit; 16-bit samples stay 16-bit.
pub fn decode_png(bytes: &[u8]) -> Result<Decoded, String> {
    let limits = png::Limits { bytes: usize::MAX };
    let mut dec = png::Decoder::new_with_limits(std::io::Cursor::new(bytes), limits);
    dec.set_transformations(png::Transformations::EXPAND);
    let mut reader = dec.read_info().map_err(|e| format!("PNG: {e}"))?;
    let size = reader.output_buffer_size().ok_or("PNG: image too large")?;
    let mut buf = vec![0u8; size];
    let info = reader.next_frame(&mut buf).map_err(|e| format!("PNG: {e}"))?;
    let channels = match info.color_type {
        png::ColorType::Grayscale => 1,
        png::ColorType::GrayscaleAlpha => 2,
        png::ColorType::Rgb => 3,
        png::ColorType::Rgba => 4,
        png::ColorType::Indexed => return Err("PNG: indexed output after EXPAND".into()),
    };
    let (w, h) = (info.width, info.height);
    let n = w as usize * h as usize * channels as usize;
    let samples = match info.bit_depth {
        png::BitDepth::Sixteen => {
            let mut v = Vec::with_capacity(n);
            for y in 0..h as usize {
                let row = &buf[y * info.line_size..y * info.line_size + w as usize * channels as usize * 2];
                v.extend(row.chunks_exact(2).map(|c| u16::from_be_bytes([c[0], c[1]])));
            }
            Samples::U16(v)
        }
        png::BitDepth::Eight => {
            let mut v = Vec::with_capacity(n);
            for y in 0..h as usize {
                v.extend_from_slice(&buf[y * info.line_size..y * info.line_size + w as usize * channels as usize]);
            }
            Samples::U8(v)
        }
        d => return Err(format!("PNG: bit depth {d:?} after EXPAND")),
    };
    Ok(Decoded { width: w, height: h, channels, samples, has_alpha: channels == 2 || channels == 4, format: "png", cmyk: false, quality: 0 })
}

/// Encode top-down rows (`channels` 1..4, 8 or 16 bits) as PNG.
pub fn encode_png(width: u32, height: u32, channels: u32, samples: &Samples) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    {
        let mut enc = png::Encoder::new(&mut out, width, height);
        enc.set_color(match channels {
            1 => png::ColorType::Grayscale,
            2 => png::ColorType::GrayscaleAlpha,
            3 => png::ColorType::Rgb,
            _ => png::ColorType::Rgba,
        });
        enc.set_compression(png::Compression::Fast);
        let data: Vec<u8> = match samples {
            Samples::U8(v) => {
                enc.set_depth(png::BitDepth::Eight);
                v.clone()
            }
            Samples::U16(v) => {
                enc.set_depth(png::BitDepth::Sixteen);
                v.iter().flat_map(|s| s.to_be_bytes()).collect()
            }
        };
        let mut wr = enc.write_header().map_err(|e| format!("PNG: {e}"))?;
        wr.write_image_data(&data).map_err(|e| format!("PNG: {e}"))?;
        wr.finish().map_err(|e| format!("PNG: {e}"))?;
    }
    Ok(out)
}

// ------------------------------------------------------------------------------------------------
// JPEG
// ------------------------------------------------------------------------------------------------

unsafe extern "C" {
    fn hcs_jpeg_decode(
        data: *const c_uchar,
        size: c_ulong,
        out: *mut *mut c_uchar,
        out_w: *mut c_int,
        out_h: *mut c_int,
        out_comps: *mut c_int,
        errbuf: *mut c_char,
        errlen: c_int,
    ) -> c_int;
    fn hcs_jpeg_encode(
        rows: *const c_uchar,
        w: c_int,
        h: c_int,
        comps: c_int,
        quality: c_int,
        out: *mut *mut c_uchar,
        out_size: *mut c_ulong,
        errbuf: *mut c_char,
        errlen: c_int,
    ) -> c_int;
    fn hcs_jpeg_free(p: *mut c_void);
    fn hcs_webp_decode(data: *const c_uchar, size: c_ulong, out: *mut *mut c_uchar, out_w: *mut c_int, out_h: *mut c_int, out_comps: *mut c_int) -> c_int;
}

/// Decode a WebP like the OIIO WebP reader of Blender (libwebp; RGB, or RGBA with straight alpha).
pub fn decode_webp(bytes: &[u8]) -> Result<Decoded, String> {
    let mut out: *mut c_uchar = std::ptr::null_mut();
    let (mut w, mut h, mut comps) = (0 as c_int, 0 as c_int, 0 as c_int);
    let rc = unsafe { hcs_webp_decode(bytes.as_ptr(), bytes.len() as c_ulong, &mut out, &mut w, &mut h, &mut comps) };
    if rc != 0 || out.is_null() {
        return Err(format!("WebP: decode failed (code {rc}; animated WebP is not supported)"));
    }
    let n = w as usize * h as usize * comps as usize;
    let v = unsafe { std::slice::from_raw_parts(out, n).to_vec() };
    unsafe { hcs_jpeg_free(out as *mut c_void) };
    Ok(Decoded { width: w as u32, height: h as u32, channels: comps as u32, samples: Samples::U8(v), has_alpha: comps == 4, format: "webp", cmyk: false, quality: 0 })
}

fn c_err(buf: &[c_char]) -> String {
    let b: Vec<u8> = buf.iter().take_while(|&&c| c != 0).map(|&c| c as u8).collect();
    String::from_utf8_lossy(&b).into_owned()
}

/// The quality of Blender's "NeoGeo" APP1 marker (format_jpeg.cc handle_app1), or 75.
fn neogeo_quality(bytes: &[u8]) -> u8 {
    let mut q = 75u8;
    let mut p = 2usize;
    while p + 4 <= bytes.len() {
        if bytes[p] != 0xFF {
            break;
        }
        let m = bytes[p + 1];
        if m == 0xD8 || m == 0x01 || (0xD0..=0xD7).contains(&m) {
            p += 2;
            continue;
        }
        if m == 0xDA || m == 0xD9 {
            break;
        }
        let len = u16::from_be_bytes([bytes[p + 2], bytes[p + 3]]) as usize;
        if m == 0xE1 && len >= 2 {
            let l = len - 2;
            if l < 16 && p + 4 + l <= bytes.len() {
                let d = &bytes[p + 4..p + 4 + l];
                if d.starts_with(b"NeoGeo") && d.len() >= 10 {
                    q = d[9];
                }
            }
        }
        p += 2 + len;
    }
    q.min(100)
}

/// Decode a JPEG like Blender (libjpeg-turbo, JDCT_FLOAT, YCCK to CMYK).
pub fn decode_jpeg(bytes: &[u8]) -> Result<Decoded, String> {
    let mut out: *mut c_uchar = std::ptr::null_mut();
    let (mut w, mut h, mut comps) = (0 as c_int, 0 as c_int, 0 as c_int);
    let mut err = [0 as c_char; 256];
    let rc = unsafe {
        hcs_jpeg_decode(bytes.as_ptr(), bytes.len() as c_ulong, &mut out, &mut w, &mut h, &mut comps, err.as_mut_ptr(), err.len() as c_int)
    };
    if rc != 0 || out.is_null() {
        return Err(format!("JPEG: {}", c_err(&err)));
    }
    let n = w as usize * h as usize * comps as usize;
    let v = unsafe { std::slice::from_raw_parts(out, n).to_vec() };
    unsafe { hcs_jpeg_free(out as *mut c_void) };
    Ok(Decoded {
        width: w as u32,
        height: h as u32,
        channels: comps as u32,
        samples: Samples::U8(v),
        has_alpha: false,
        format: "jpeg",
        cmyk: comps == 4,
        quality: neogeo_quality(bytes),
    })
}

/// Encode top-down rows (1 = gray, 3 = RGB) as JPEG like Blender (init_jpeg + write_jpeg).
pub fn encode_jpeg(width: u32, height: u32, channels: u32, rows: &[u8], quality: u8) -> Result<Vec<u8>, String> {
    let mut out: *mut c_uchar = std::ptr::null_mut();
    let mut size: c_ulong = 0;
    let mut err = [0 as c_char; 256];
    let q = if quality == 0 { 75 } else { quality.min(100) };
    let rc = unsafe {
        hcs_jpeg_encode(rows.as_ptr(), width as c_int, height as c_int, channels as c_int, q as c_int, &mut out, &mut size, err.as_mut_ptr(), err.len() as c_int)
    };
    if rc != 0 || out.is_null() {
        return Err(format!("JPEG: {}", c_err(&err)));
    }
    let v = unsafe { std::slice::from_raw_parts(out, size as usize).to_vec() };
    unsafe { hcs_jpeg_free(out as *mut c_void) };
    Ok(v)
}
