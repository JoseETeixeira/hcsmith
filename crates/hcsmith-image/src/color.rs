// The OCIO CPU code in this file (the SSE.h constants and polynomials `sse_log2`, `sse_exp2`, `sse_power`, and
// the MonCurve forward and reverse ops) is ported from OpenColorIO v2.5.0 (`src/OpenColorIO/SSE.h`,
// `ops/gamma/GammaOpCPU.cpp`, `ops/gamma/GammaOpUtils.cpp`).
// The notice of that source (the OpenColorIO v2.5.0 `LICENSE`, BSD-3-Clause):
//
// Copyright Contributors to the OpenColorIO Project.
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are
// met:
//
// * Redistributions of source code must retain the above copyright
//   notice, this list of conditions and the following disclaimer.
// * Redistributions in binary form must reproduce the above copyright
//   notice, this list of conditions and the following disclaimer in the
//   documentation and/or other materials provided with the distribution.
// * Neither the name of the copyright holder nor the names of its
//   contributors may be used to endorse or promote products derived from
//   this software without specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
// "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
// LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
// A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
// HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
// SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
// LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
// DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
// THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
// (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
// OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

//! Colour spaces of the Blender 5.2 OCIO configuration that images use: "sRGB", "Linear Rec.709"
//! (scene linear) and "Non-Color" (data).
//!
//! Blender converts with an OCIO 2.5 CPU processor made with `getDefaultCPUProcessor()`
//! (OPTIMIZATION_DEFAULT includes FAST_LOG_EXP_POW). For "sRGB" <-> "Linear Rec.709" the optimized
//! processor is one ExponentWithLinear op (gamma 2.4, offset 0.055): the matrices cancel. With the
//! fast power flag OCIO uses `GammaMoncurveOpCPUFwdSSE` / `GammaMoncurveOpCPURevSSE` with
//! `ssePower` (SSE.h: a degree-5 log2 and a degree-4 exp2 polynomial). This file is a port of
//! that code (OpenColorIO v2.5.0: src/OpenColorIO/SSE.h, ops/gamma/GammaOpCPU.cpp,
//! ops/gamma/GammaOpUtils.cpp). All operations are f32 in the same order (no FMA), so the results
//! are bit-equal to Blender (65,536 of 65,536 16-bit values).

/// A colour space name, resolved like Blender (names and aliases of the 5.2 config).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Space {
    /// "sRGB" (piece-wise sRGB encoding, Rec.709 primaries).
    Srgb,
    /// "Linear Rec.709" (scene linear role).
    Linear,
    /// "Non-Color" (data: no conversion).
    Data,
}

impl Space {
    /// Resolve a colour space name. Returns None for a name that hcsmith does not support.
    pub fn from_name(name: &str) -> Option<Space> {
        let n = name.trim();
        let l = n.to_ascii_lowercase();
        match l.as_str() {
            "srgb" | "srgb_rec709_display" | "srgb_rec709_scene" | "srgb i-d65" | "srgb_display" | "srgb - display"
            | "utility - srgb - texture" | "srgb - texture" | "srgb_tx" | "srgb_texture" | "input - generic - srgb - texture"
            | "srgb display: 2.2 gamma - rec.709" => Some(Space::Srgb),
            "linear rec.709" | "linear" | "lin_rec709_scene" | "lin_rec709" | "linear rec.709 (srgb)" | "lin_srgb" | "linear srgb"
            | "utility - linear - srgb" | "utility - linear - rec.709" | "scene_linear" | "rendering" | "default_float" => {
                Some(Space::Linear)
            }
            "non-color" | "data" | "raw" | "utility - raw" | "non-colour data" => Some(Space::Data),
            _ => None,
        }
    }

    /// The canonical Blender name.
    pub fn name(self) -> &'static str {
        match self {
            Space::Srgb => "sRGB",
            Space::Linear => "Linear Rec.709",
            Space::Data => "Non-Color",
        }
    }

    pub fn is_data(self) -> bool {
        self == Space::Data
    }
}

// --- OCIO SSE.h constants (f32 casts of the double literals, as `(float)` in the C++ source).
const PNLOG5: f32 = 4.487361286440374006195e-2_f64 as f32;
const PNLOG4: f32 = -4.165637071209677112635e-1_f64 as f32;
const PNLOG3: f32 = 1.631148826119436277100_f64 as f32;
const PNLOG2: f32 = -3.550793018041176193407_f64 as f32;
const PNLOG1: f32 = 5.091710879305474367557_f64 as f32;
const PNLOG0: f32 = -2.800364054395965731506_f64 as f32;
const PNEXP4: f32 = 1.353416792833547468620e-2_f64 as f32;
const PNEXP3: f32 = 5.201146058412685018921e-2_f64 as f32;
const PNEXP2: f32 = 2.414427569091865207710e-1_f64 as f32;
const PNEXP1: f32 = 6.930038344665415134202e-1_f64 as f32;
const PNEXP0: f32 = 1.000002593370603213644_f64 as f32;

/// `sseLog2` for one lane.
#[inline]
pub fn sse_log2(x: f32) -> f32 {
    let b = x.to_bits();
    let mantissa = f32::from_bits((b & !0x7F80_0000) | 1.0f32.to_bits());
    let mut l = PNLOG5 * mantissa;
    l += PNLOG4;
    l *= mantissa;
    l += PNLOG3;
    l *= mantissa;
    l += PNLOG2;
    l *= mantissa;
    l += PNLOG1;
    l *= mantissa;
    l += PNLOG0;
    let exponent = (((b & 0x7F80_0000) >> 23) as i32) - 127;
    l + exponent as f32
}

/// `_mm_cvttps_epi32` for one lane: truncation; out of range or NaN gives i32::MIN.
#[inline]
fn cvtt(x: f32) -> i32 {
    if x.is_nan() || x >= 2147483648.0 || x < -2147483648.0 {
        i32::MIN
    } else {
        x as i32
    }
}

/// `sseExp2` for one lane.
#[inline]
pub fn sse_exp2(x: f32) -> f32 {
    // floor_x = cvtt(x) + (NOT(0 <= x) ? -1 : 0)
    let adj: i32 = if !(0.0 <= x) { -1 } else { 0 };
    let floor_x = cvtt(x).wrapping_add(adj);
    let zf = f32::from_bits((floor_x.wrapping_add(127) as u32).wrapping_shl(23));
    let iexp = floor_x as f32;
    let fraction = x - iexp;
    let mut m = PNEXP4 * fraction;
    m += PNEXP3;
    m *= fraction;
    m += PNEXP2;
    m *= fraction;
    m += PNEXP1;
    m *= fraction;
    m += PNEXP0;
    let mut e = zf * m;
    if x < -126.0 {
        e = 0.0;
    }
    if x >= 128.0 {
        e = f32::INFINITY;
    }
    e
}

/// `ssePower(x, exp)` for one lane: exp2(exp * log2(x)), and 0 where x <= 0 (or NaN).
#[inline]
pub fn sse_power(x: f32, exp: f32) -> f32 {
    let v = sse_exp2(exp * sse_log2(x));
    if x > 0.0 { v } else { 0.0 }
}

/// Renderer parameters of a moncurve (GammaOpUtils.cpp RendererParams).
#[derive(Clone, Copy, Debug)]
struct Params {
    gamma: f32,
    offset: f32,
    brk: f32,
    slope: f32,
    scale: f32,
}

const EPS: f64 = 1e-6;

fn params_fwd(g: f64, o: f64) -> Params {
    let gamma = g.max(1.0 + EPS);
    let offset = o.max(EPS);
    let a = (gamma - 1.0) / offset;
    let b = offset * gamma / ((gamma - 1.0) * (1.0 + offset));
    Params {
        gamma: gamma as f32,
        offset: (offset / (1.0 + offset)) as f32,
        brk: (offset / (gamma - 1.0)) as f32,
        slope: (a * b.powf(gamma)) as f32,
        scale: (1.0 / (1.0 + offset)) as f32,
    }
}

fn params_rev(g: f64, o: f64) -> Params {
    let gamma = g.max(1.0 + EPS);
    let offset = o.max(EPS);
    let a = offset * gamma;
    let b = (gamma - 1.0) * (1.0 + offset);
    let sa = (gamma - 1.0) / offset;
    let sb = (1.0 + offset) / gamma;
    Params {
        gamma: (1.0 / gamma) as f32,
        offset: offset as f32,
        brk: (a / b).powf(gamma) as f32,
        slope: (sa.powf(gamma - 1.0) * sb.powf(gamma)) as f32,
        scale: (1.0 + offset) as f32,
    }
}

fn srgb_fwd() -> Params {
    params_fwd(2.4, 0.055)
}
fn srgb_rev() -> Params {
    params_rev(2.4, 0.055)
}

/// `GammaMoncurveOpCPUFwdSSE` for one lane (sRGB encoded -> linear).
#[inline]
fn mon_fwd(p: &Params, x: f32) -> f32 {
    let data = sse_power(x * p.scale + p.offset, p.gamma);
    if x > p.brk { data } else { x * p.slope }
}

/// `GammaMoncurveOpCPURevSSE` for one lane (linear -> sRGB encoded).
#[inline]
fn mon_rev(p: &Params, x: f32) -> f32 {
    let data = sse_power(x, p.gamma) * p.scale - p.offset;
    if x > p.brk { data } else { x * p.slope }
}

/// sRGB encoded value to linear (one channel), like the Blender OCIO CPU processor.
pub fn srgb_to_linear(x: f32) -> f32 {
    mon_fwd(&srgb_fwd(), x)
}

/// Linear value to sRGB encoded (one channel), like the Blender OCIO CPU processor.
pub fn linear_to_srgb(x: f32) -> f32 {
    static P: std::sync::OnceLock<Params> = std::sync::OnceLock::new();
    mon_rev(P.get_or_init(srgb_rev), x)
}

/// Apply a colour space conversion to float pixels in place (`channels` 1..4; alpha is not
/// changed). `predivide`: like `processor_transform_apply_threaded(..., predivide)` for 4
/// channels (divide by alpha when alpha is not 0 or 1, convert, multiply).
pub fn transform_float(px: &mut [f32], channels: usize, from: Space, to: Space, predivide: bool) {
    if from == to || from.is_data() || to.is_data() {
        return;
    }
    let fwd = from == Space::Srgb && to == Space::Linear;
    let p = if fwd { srgb_fwd() } else { srgb_rev() };
    let f = |x: f32| if fwd { mon_fwd(&p, x) } else { mon_rev(&p, x) };
    let ncol = channels.min(3);
    for pix in px.chunks_exact_mut(channels) {
        if channels == 4 && predivide {
            let a = pix[3];
            if a != 0.0 && a != 1.0 {
                let inv = 1.0f32 / a;
                for c in pix.iter_mut().take(3) {
                    *c *= inv;
                }
                for c in pix.iter_mut().take(3) {
                    *c = f(*c);
                }
                for c in pix.iter_mut().take(3) {
                    *c *= a;
                }
                continue;
            }
        }
        for c in pix.iter_mut().take(ncol) {
            *c = f(*c);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn known_values() {
        assert_eq!(srgb_to_linear(0.0), 0.0);
        assert!((srgb_to_linear(1.0) - 1.0).abs() < 1e-4);
        assert!((srgb_to_linear(0.5) - 0.2140).abs() < 1e-3);
        assert!((linear_to_srgb(0.2140) - 0.5).abs() < 1e-3);
        assert_eq!(Space::from_name("Non-Color"), Some(Space::Data));
        assert_eq!(Space::from_name("sRGB"), Some(Space::Srgb));
    }
}
