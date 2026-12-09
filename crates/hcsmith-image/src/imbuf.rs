//! `ImBuf`: the image buffer of Blender (source/blender/imbuf), the subset that `bpy.types.Image`
//! uses.
//!
//! - Rows are bottom-up (row 0 is the bottom of the picture), like Blender.
//! - A byte buffer has 4 channels (RGBA u8, straight alpha) and keeps the bytes of the file
//!   colour space. A float buffer has `channels` f32 values in scene linear (premultiplied alpha
//!   unless the alpha is channel packed).
//! - `color_mode` is the number of channels of the file (BW, BW_A, RGB, RGBA).
//!
//! Load: `IMB_load_image_from_memory` -> `imb_load_png` / `imb_load_jpeg` -> OIIO / libjpeg ->
//! `imb_handle_colorspace_and_alpha`. 8-bit files give a byte buffer; 16-bit PNG gives a float
//! buffer (u16 * (1/65535), premultiplied, then the colour space to scene linear).

use crate::codec::{self, Decoded, Samples};
use crate::color::{self, Space};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ColorMode {
    Bw,
    BwA,
    Rgb,
    Rgba,
}

impl ColorMode {
    pub fn channels(self) -> usize {
        match self {
            ColorMode::Bw => 1,
            ColorMode::BwA => 2,
            ColorMode::Rgb => 3,
            ColorMode::Rgba => 4,
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            ColorMode::Bw => "BW",
            ColorMode::BwA => "BW_A",
            ColorMode::Rgb => "RGB",
            ColorMode::Rgba => "RGBA",
        }
    }
    pub fn from_name(s: &str) -> Option<ColorMode> {
        match s {
            "BW" => Some(ColorMode::Bw),
            "BW_A" => Some(ColorMode::BwA),
            "RGB" => Some(ColorMode::Rgb),
            "RGBA" => Some(ColorMode::Rgba),
            _ => None,
        }
    }
}

/// `Image.alpha_mode`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AlphaMode {
    Straight,
    Premul,
    ChannelPacked,
    None,
}

impl AlphaMode {
    pub fn from_name(s: &str) -> Option<AlphaMode> {
        match s {
            "STRAIGHT" => Some(AlphaMode::Straight),
            "PREMUL" => Some(AlphaMode::Premul),
            "CHANNEL_PACKED" => Some(AlphaMode::ChannelPacked),
            "NONE" => Some(AlphaMode::None),
            _ => None,
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            AlphaMode::Straight => "STRAIGHT",
            AlphaMode::Premul => "PREMUL",
            AlphaMode::ChannelPacked => "CHANNEL_PACKED",
            AlphaMode::None => "NONE",
        }
    }
}

/// `Image.file_format` values that hcsmith reads or writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FileType {
    Png,
    Jpeg,
    OpenExr,
    Targa,
    TargaRaw,
    Webp,
}

impl FileType {
    pub fn from_name(s: &str) -> Option<FileType> {
        match s {
            "PNG" => Some(FileType::Png),
            "JPEG" => Some(FileType::Jpeg),
            "OPEN_EXR" => Some(FileType::OpenExr),
            "TARGA" => Some(FileType::Targa),
            "TARGA_RAW" => Some(FileType::TargaRaw),
            "WEBP" => Some(FileType::Webp),
            _ => None,
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            FileType::Png => "PNG",
            FileType::Jpeg => "JPEG",
            FileType::OpenExr => "OPEN_EXR",
            FileType::Targa => "TARGA",
            FileType::TargaRaw => "TARGA_RAW",
            FileType::Webp => "WEBP",
        }
    }
}

/// `unit_float_to_uchar_clamp` (BLI math_base_inline.cc).
#[inline]
pub fn unit_float_to_uchar_clamp(v: f32) -> u8 {
    if v <= 0.0 {
        0
    } else if v > (1.0f32 - 0.5f32 / 255.0f32) {
        255
    } else {
        let f = 255.0f32 * v + 0.5f32;
        if f.is_nan() { 0 } else { f as u8 }
    }
}

/// `unit_float_to_ushort_clamp` (BLI math_base_inline.cc).
#[inline]
pub fn unit_float_to_ushort_clamp(v: f32) -> u16 {
    if v >= 1.0f32 - 0.5f32 / 65535.0f32 {
        65535
    } else if v <= 0.0 {
        0
    } else {
        let f = v * 65535.0f32 + 0.5f32;
        if f.is_nan() { 0 } else { f as u16 }
    }
}

#[derive(Clone, Debug)]
pub struct ImBuf {
    pub x: usize,
    pub y: usize,
    /// RGBA u8, bottom-up.
    pub byte: Option<Vec<u8>>,
    /// `channels` x f32, bottom-up.
    pub float: Option<Vec<f32>>,
    /// Channels of the float buffer (4 for byte-only buffers, like Blender).
    pub channels: usize,
    pub color_mode: ColorMode,
    pub ftype: FileType,
    /// PNG_16BIT flag (a 16-bit PNG was read, or the user asked for 16-bit).
    pub png16: bool,
    pub quality: u8,
    pub compress: u8,
    /// The colour space of the byte buffer, or of the file of the float buffer.
    pub colorspace: Space,
    /// AlphaChannelPacked flag (data colour space or alpha_mode CHANNEL_PACKED).
    pub channel_packed: bool,
}

/// Options of a load (the Image settings at the time of the read).
#[derive(Clone, Copy, Debug)]
pub struct LoadOptions {
    /// `colorspace_settings.name` of the image, or None (file default: "sRGB" for 8 and 16 bits).
    pub colorspace: Option<Space>,
    pub alpha_mode: AlphaMode,
}

impl Default for LoadOptions {
    fn default() -> Self {
        LoadOptions { colorspace: None, alpha_mode: AlphaMode::Straight }
    }
}

impl ImBuf {
    /// Number of pixels.
    pub fn pixel_count(&self) -> usize {
        self.x * self.y
    }

    /// `ImBuf::color_mode_channels_get`.
    pub fn planes_channels(&self) -> usize {
        self.color_mode.channels()
    }

    /// `Image.depth`.
    pub fn depth(&self) -> usize {
        if self.float.is_some() { self.planes_channels() * 32 } else { self.planes_channels() * 8 }
    }

    pub fn is_float(&self) -> bool {
        self.float.is_some()
    }

    /// Decode file bytes like `IMB_load_image_from_memory` with the image settings `opt`.
    /// Returns the buffer; `colorspace` is the resolved colour space name of the image.
    pub fn load(bytes: &[u8], opt: &LoadOptions) -> Result<ImBuf, String> {
        let d = codec::decode(bytes)?;
        let mut ib = from_decoded(&d);
        // imb_handle_colorspace_and_alpha. PNG, JPEG, WebP: is_hdr_float = false -> default_byte.
        let space = opt.colorspace.unwrap_or(Space::Srgb);
        ib.colorspace = space;
        let is_data = space.is_data();
        if is_data || opt.alpha_mode == AlphaMode::ChannelPacked {
            ib.channel_packed = true;
        } else if opt.alpha_mode == AlphaMode::None {
            ib.rectfill_alpha(1.0);
        } else if opt.alpha_mode == AlphaMode::Premul {
            if let Some(b) = ib.byte.as_mut() {
                unpremultiply_rect(b, ib.color_mode);
            }
        } else if let Some(f) = ib.float.as_mut() {
            premultiply_rect_float(f, ib.channels);
        }
        // colormanage_imbuf_make_linear
        if !is_data && ib.float.is_some() {
            let predivide = !ib.channel_packed;
            let ch = ib.channels;
            color::transform_float(ib.float.as_mut().unwrap(), ch, space, Space::Linear, predivide);
        }
        Ok(ib)
    }

    /// `IMB_rectfill_alpha`.
    pub fn rectfill_alpha(&mut self, value: f32) {
        if self.channels == 4 {
            if let Some(f) = self.float.as_mut() {
                for p in f.chunks_exact_mut(4) {
                    p[3] = value;
                }
            }
        }
        if let Some(b) = self.byte.as_mut() {
            let cv = (value * 255.0) as u8;
            for p in b.chunks_exact_mut(4) {
                p[3] = cv;
            }
        }
    }

    /// A generated (blank) image like `BKE_image_add_generated` with `IMA_GENTYPE_BLANK`.
    /// `color` is `generated_color` (sRGB values: a float buffer converts them to linear unless the
    /// colour space is data).
    pub fn generated(w: usize, h: usize, alpha: bool, float: bool, color: [f32; 4], space: Space) -> ImBuf {
        let color_mode = if alpha { ColorMode::Rgba } else { ColorMode::Rgb };
        let n = w * h;
        let (byte, fl) = if float {
            let c = if space.is_data() {
                color
            } else {
                [srgb_to_linearrgb(color[0]), srgb_to_linearrgb(color[1]), srgb_to_linearrgb(color[2]), color[3]]
            };
            (None, Some(c.iter().copied().cycle().take(n * 4).collect::<Vec<f32>>()))
        } else {
            let c = [
                unit_float_to_uchar_clamp(color[0]),
                unit_float_to_uchar_clamp(color[1]),
                unit_float_to_uchar_clamp(color[2]),
                unit_float_to_uchar_clamp(color[3]),
            ];
            (Some(c.iter().copied().cycle().take(n * 4).collect::<Vec<u8>>()), None)
        };
        ImBuf {
            x: w,
            y: h,
            byte,
            float: fl,
            channels: 4,
            color_mode,
            ftype: FileType::Png,
            png16: false,
            quality: 90,
            compress: 15,
            colorspace: space,
            channel_packed: space.is_data(),
        }
    }

    /// `Image.pixels` getter (rna_Image_pixels_get).
    pub fn pixels_get(&self) -> Vec<f32> {
        if let Some(f) = &self.float {
            return f.clone();
        }
        match &self.byte {
            Some(b) => b.iter().map(|&v| v as f32 * (1.0f32 / 255.0f32)).collect(),
            None => Vec::new(),
        }
    }

    /// Number of values of `Image.pixels`.
    pub fn pixels_len(&self) -> usize {
        self.pixel_count() * self.channels
    }

    /// `Image.pixels` setter (rna_Image_pixels_set). `v.len()` must be `pixels_len()`.
    pub fn pixels_set(&mut self, v: &[f32]) -> Result<(), String> {
        if v.len() != self.pixels_len() {
            return Err(format!("pixels: expected {} values, got {}", self.pixels_len(), v.len()));
        }
        if let Some(f) = self.float.as_mut() {
            f.copy_from_slice(v);
            // A float buffer change makes the byte buffer invalid (it is made again on demand).
            self.byte = None;
        } else if let Some(b) = self.byte.as_mut() {
            for (d, &s) in b.iter_mut().zip(v) {
                *d = unit_float_to_uchar_clamp(s);
            }
        }
        Ok(())
    }

    /// `Image.scale(w, h)`: `IMB_scale(ibuf, w, h, IMBScaleFilter::Box)`. Returns false when the
    /// size does not change.
    pub fn scale(&mut self, w: usize, h: usize) -> Result<bool, String> {
        if w == 0 || h == 0 {
            return Err("scale: the size must be at least 1 x 1".into());
        }
        if (w, h) == (self.x, self.y) {
            return Ok(false);
        }
        if let Some(f) = &self.float {
            self.float = Some(crate::scale::box_f32(f, self.x, self.y, self.channels, w, h));
        }
        if let Some(b) = &self.byte {
            self.byte = Some(crate::scale::box_u8(b, self.x, self.y, w, h));
        }
        self.x = w;
        self.y = h;
        Ok(true)
    }
}

/// `srgb_to_linearrgb` (BLI math_color_inline / math_color.cc).
pub fn srgb_to_linearrgb(c: f32) -> f32 {
    if c < 0.04045f32 {
        if c < 0.0 { 0.0 } else { c * (1.0f32 / 12.92f32) }
    } else {
        ((c + 0.055f32) * (1.0f32 / 1.055f32)).powf(2.4f32)
    }
}

/// Build an ImBuf from decoded samples (OIIO `load_pixels` + `fill_all_channels`, or the libjpeg
/// loop of `ibJpegImageFromCinfo`). Rows are flipped to bottom-up.
fn from_decoded(d: &Decoded) -> ImBuf {
    let (w, h, ch) = (d.width as usize, d.height as usize, d.channels as usize);
    let color_mode = if ch == 2 {
        ColorMode::BwA
    } else if d.has_alpha {
        ColorMode::Rgba
    } else if ch == 1 {
        ColorMode::Bw
    } else if ch == 3 {
        ColorMode::Rgb
    } else {
        ColorMode::Rgba
    };
    let mut ib = ImBuf {
        x: w,
        y: h,
        byte: None,
        float: None,
        channels: 4,
        color_mode,
        ftype: match d.format {
            "jpeg" => FileType::Jpeg,
            "webp" => FileType::Webp,
            _ => FileType::Png,
        },
        png16: false,
        quality: d.quality,
        compress: 15,
        colorspace: Space::Srgb,
        channel_packed: false,
    };
    match &d.samples {
        Samples::U8(s) => {
            let mut b = vec![0u8; w * h * 4];
            for y in 0..h {
                let src = &s[y * w * ch..(y + 1) * w * ch];
                let dst = &mut b[(h - 1 - y) * w * 4..(h - y) * w * 4];
                for x in 0..w {
                    let p = &src[x * ch..x * ch + ch];
                    let q = &mut dst[x * 4..x * 4 + 4];
                    match ch {
                        1 => q.copy_from_slice(&[p[0], p[0], p[0], 255]),
                        2 => q.copy_from_slice(&[p[0], p[0], p[0], p[1]]),
                        3 => q.copy_from_slice(&[p[0], p[1], p[2], 255]),
                        _ if d.cmyk => {
                            // format_jpeg.cc: r = (r * k) / 255 (int).
                            let k = p[3] as i32;
                            q.copy_from_slice(&[((p[0] as i32 * k) / 255) as u8, ((p[1] as i32 * k) / 255) as u8, ((p[2] as i32 * k) / 255) as u8, 255]);
                        }
                        _ => q.copy_from_slice(&p[..4]),
                    }
                }
            }
            ib.byte = Some(b);
        }
        Samples::U16(s) => {
            // OIIO convert_type<uint16_t, float>: v * (1.0f / 65535).
            let k = 1.0f32 / 65535.0f32;
            let mut f = vec![0f32; w * h * 4];
            for y in 0..h {
                let src = &s[y * w * ch..(y + 1) * w * ch];
                let dst = &mut f[(h - 1 - y) * w * 4..(h - y) * w * 4];
                for x in 0..w {
                    let p = &src[x * ch..x * ch + ch];
                    let q = &mut dst[x * 4..x * 4 + 4];
                    let v = |i: usize| p[i] as f32 * k;
                    match ch {
                        1 => q.copy_from_slice(&[v(0), v(0), v(0), 1.0]),
                        2 => q.copy_from_slice(&[v(0), v(0), v(0), v(1)]),
                        3 => q.copy_from_slice(&[v(0), v(1), v(2), 1.0]),
                        _ => q.copy_from_slice(&[v(0), v(1), v(2), v(3)]),
                    }
                }
            }
            ib.float = Some(f);
            ib.png16 = true;
        }
    }
    ib
}

/// `IMB_premultiply_rect_float`.
pub fn premultiply_rect_float(f: &mut [f32], channels: usize) {
    if channels == 4 {
        for p in f.chunks_exact_mut(4) {
            let a = p[3];
            p[0] *= a;
            p[1] *= a;
            p[2] *= a;
        }
    }
}

/// `IMB_unpremultiply_rect` (byte).
pub fn unpremultiply_rect(b: &mut [u8], mode: ColorMode) {
    if mode == ColorMode::Rgb {
        for p in b.chunks_exact_mut(4) {
            p[3] = 255;
        }
    } else {
        for p in b.chunks_exact_mut(4) {
            let val = if p[3] != 0 { 1.0f32 / p[3] as f32 } else { 1.0f32 };
            p[0] = unit_float_to_uchar_clamp(p[0] as f32 * val);
            p[1] = unit_float_to_uchar_clamp(p[1] as f32 * val);
            p[2] = unit_float_to_uchar_clamp(p[2] as f32 * val);
        }
    }
}
