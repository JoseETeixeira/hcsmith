// The OCIO CPU op code in this file (log, tetrahedral 3D LUT, 1D LUT, GradingTone, GradingPrimary and CDL power
// ops, and the MonCurve break-point constants) is ported from OpenColorIO v2.5.0 (`src/OpenColorIO/ops/`; list in
// THIRD_PARTY.md).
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

//! Colour management: the Blender 5.2 view transforms (Standard, AgX, Filmic), looks, exposure and gamma for the
//! sRGB display. Port of the OpenColorIO 2.5 processors of the Blender config
//! (`datafiles/colormanagement/config.ocio`), as Blender builds them (`ocio_impl.cc` `createDisplayProcessor`:
//! exposure matrix, look transform, display view transform, gamma exponent) and as OCIO optimizes them
//! (OPTIMIZATION_DEFAULT; the op lists and the composed matrices are from PyOpenColorIO of the install).
//!
//! The OCIO CPU ops are ported in float32: `LogOpCPU` (log2 with the FLT_MIN floor), `Lut3DOpCPU` (tetrahedral),
//! `Lut1DOpCPU` (linear), `GradingToneOpCPU` (forward, log style), `GradingPrimaryOpCPU` (log style),
//! `CDLOpCPU` (power, no clamp),
//! `ExponentTransform` (clamp style) and `ExponentWithLinearTransform` (inverse: the sRGB encoding).
//! Blender uses `getDefaultCPUProcessor` (OPTIMIZATION_DEFAULT includes FAST_LOG_EXP_POW): the log, antilog,
//! exponent, MonCurve and CDL power ops use the SSE.h polynomials (`hcsmith_image::color::sse_*`). Standard and
//! AgX with no look are bit-equal to that processor.
//! The LUT files of the install are in `data/*.lut` (see `data/make_luts.py`).

use hcsmith_image::color::{linear_to_srgb, sse_exp2, sse_log2, sse_power};
use std::sync::{Arc, Mutex, OnceLock};

/// `scene.view_settings` values (Blender names).
#[derive(Clone, Debug, PartialEq)]
pub struct ViewSettings {
    pub view_transform: String,
    pub look: String,
    pub exposure: f32,
    pub gamma: f32,
}

impl Default for ViewSettings {
    /// The Blender 5.2 factory scene values.
    fn default() -> Self {
        ViewSettings { view_transform: "AgX".into(), look: "None".into(), exposure: 0.0, gamma: 1.0 }
    }
}

/// The view transforms of the sRGB display.
pub const VIEW_TRANSFORMS: &[&str] = &["Standard", "AgX", "Filmic", "Filmic Log", "Raw"];
/// The looks of the AgX view (Blender shows them without the "AgX - " prefix).
pub const AGX_LOOKS: &[&str] = &[
    "None",
    "AgX - Punchy",
    "AgX - Greyscale",
    "AgX - Very High Contrast",
    "AgX - High Contrast",
    "AgX - Medium High Contrast",
    "AgX - Base Contrast",
    "AgX - Medium Low Contrast",
    "AgX - Low Contrast",
    "AgX - Very Low Contrast",
];
/// The looks of the Filmic view.
pub const FILMIC_LOOKS: &[&str] =
    &["None", "Very High Contrast", "High Contrast", "Medium High Contrast", "Medium Contrast", "Medium Low Contrast", "Low Contrast", "Very Low Contrast"];

impl ViewSettings {
    /// Read the values from JSON (`{"view_transform": .., "look": .., "exposure": .., "gamma": ..}`); missing
    /// keys keep the defaults. Unknown view transforms and looks are an error that names the valid values.
    pub fn from_json(v: &serde_json::Value) -> Result<ViewSettings, String> {
        let d = ViewSettings::default();
        let s = |k: &str, d: &str| v.get(k).and_then(|x| x.as_str()).unwrap_or(d).to_string();
        let f = |k: &str, d: f32| v.get(k).and_then(|x| x.as_f64()).map(|x| x as f32).unwrap_or(d);
        let mut out = ViewSettings { view_transform: s("view_transform", &d.view_transform), look: s("look", &d.look), exposure: f("exposure", 0.0), gamma: f("gamma", 1.0) };
        // Blender accepts the short look names in the UI; the RNA value has the prefix.
        if out.view_transform == "AgX" && out.look != "None" && !out.look.starts_with("AgX - ") && AGX_LOOKS.contains(&format!("AgX - {}", out.look).as_str()) {
            out.look = format!("AgX - {}", out.look);
        }
        out.check()?;
        Ok(out)
    }

    pub fn check(&self) -> Result<(), String> {
        if !VIEW_TRANSFORMS.contains(&self.view_transform.as_str()) {
            return Err(format!("view_transform '{}' is not supported. Valid: {}", self.view_transform, VIEW_TRANSFORMS.join(", ")));
        }
        let looks: &[&str] = match self.view_transform.as_str() {
            "AgX" => AGX_LOOKS,
            "Filmic" => FILMIC_LOOKS,
            _ => &["None"],
        };
        if !looks.contains(&self.look.as_str()) {
            return Err(format!("look '{}' is not supported for view_transform '{}'. Valid: {}", self.look, self.view_transform, looks.join(", ")));
        }
        Ok(())
    }
}

// ------------------------------------------------------------------------------------------------
// LUT data
// ------------------------------------------------------------------------------------------------

/// A LUT: 1D (one channel) or 3D (RGB, red changes fastest as in the .cube file).
pub struct Lut {
    pub dims: u8,
    pub size: usize,
    pub v: Vec<f32>,
}

/// The LUT files of the Blender 5.2 config that the AgX and Filmic views use: (key, file in the
/// `colormanagement` folder). The key is also the name of the embedded `data/<key>.lut` file.
pub const LUT_FILES: [(&str, &str); 10] = [
    ("agx_base_srgb", "luts/AgX_Base_sRGB.cube"),
    ("luminance_compensation_bt2020", "luts/luminance_compensation_bt2020.cube"),
    ("filmic_desat_33", "filmic/filmic_desat_33.cube"),
    ("filmic_to_0-35_1-30", "filmic/filmic_to_0-35_1-30.spi1d"),
    ("filmic_to_0-48_1-09", "filmic/filmic_to_0-48_1-09.spi1d"),
    ("filmic_to_0-60_1-04", "filmic/filmic_to_0-60_1-04.spi1d"),
    ("filmic_to_0-70_1-03", "filmic/filmic_to_0-70_1-03.spi1d"),
    ("filmic_to_0-85_1-011", "filmic/filmic_to_0-85_1-011.spi1d"),
    ("filmic_to_0.99_1-0075", "filmic/filmic_to_0.99_1-0075.spi1d"),
    ("filmic_to_1.20_1-00", "filmic/filmic_to_1.20_1-00.spi1d"),
];

/// The environment variable with the path of a Blender `datafiles/colormanagement` folder.
pub const OCIO_DIR_ENV: &str = "HCSMITH_OCIO_DIR";

/// The ten LUTs, in the order of `LUT_FILES`.
pub struct LutSet {
    pub luts: Vec<Lut>,
    /// "embedded" or the folder path.
    pub source: String,
}

impl LutSet {
    fn get(&self, key: &str) -> &Lut {
        let i = LUT_FILES.iter().position(|(k, _)| *k == key).expect("LUT key");
        &self.luts[i]
    }
}

/// Where the LUTs come from (in this order): the `ocio_dir` option, the `HCSMITH_OCIO_DIR` environment
/// variable, the embedded copy (Cargo feature `embedded-luts`, on by default).
pub fn lut_set(ocio_dir: Option<&str>) -> Result<Arc<LutSet>, String> {
    let env = std::env::var(OCIO_DIR_ENV).ok().filter(|s| !s.is_empty());
    match ocio_dir.filter(|s| !s.is_empty()).map(str::to_string).or(env) {
        Some(dir) => {
            static DIRS: Mutex<Vec<Arc<LutSet>>> = Mutex::new(Vec::new());
            let mut cache = DIRS.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(s) = cache.iter().find(|s| s.source == dir) {
                return Ok(s.clone());
            }
            let s = Arc::new(read_lut_dir(&dir)?);
            cache.push(s.clone());
            Ok(s)
        }
        None => embedded_lut_set().ok_or_else(|| {
            format!(
                "not implemented: this build has no embedded colour management LUTs. Set {OCIO_DIR_ENV} (or the ocio_dir option) to the \
                 datafiles/colormanagement folder of a Blender 5.2 install"
            )
        }),
    }
}

#[cfg(feature = "embedded-luts")]
fn embedded_lut_set() -> Option<Arc<LutSet>> {
    macro_rules! emb {
        ($($k:literal),*) => { [$(include_bytes!(concat!("../data/", $k, ".lut")).as_slice()),*] };
    }
    static E: OnceLock<Arc<LutSet>> = OnceLock::new();
    Some(
        E.get_or_init(|| {
            let files = emb!(
                "agx_base_srgb", "luminance_compensation_bt2020", "filmic_desat_33", "filmic_to_0-35_1-30", "filmic_to_0-48_1-09",
                "filmic_to_0-60_1-04", "filmic_to_0-70_1-03", "filmic_to_0-85_1-011", "filmic_to_0.99_1-0075", "filmic_to_1.20_1-00"
            );
            Arc::new(LutSet { luts: files.iter().map(|b| unpack(b)).collect(), source: "embedded".into() })
        })
        .clone(),
    )
}

#[cfg(not(feature = "embedded-luts"))]
fn embedded_lut_set() -> Option<Arc<LutSet>> {
    None
}

#[cfg(feature = "embedded-luts")]
fn unpack(bytes: &[u8]) -> Lut {
    use std::io::Read;
    let mut z = flate2::read::ZlibDecoder::new(bytes);
    let mut d = Vec::new();
    z.read_to_end(&mut d).expect("hcsmith-render: bad embedded LUT");
    assert_eq!(&d[..6], b"HCLUT1");
    let (dims, ch, size) = (d[6], d[7] as usize, u16::from_le_bytes([d[8], d[9]]) as usize);
    let n = if dims == 3 { size * size * size * ch } else { size * ch };
    let planes = &d[10..];
    assert_eq!(planes.len(), n * 4);
    let v = (0..n).map(|i| f32::from_le_bytes([planes[i], planes[n + i], planes[2 * n + i], planes[3 * n + i]])).collect();
    Lut { dims, size, v }
}

/// Read the ten LUT files from a Blender `datafiles/colormanagement` folder (the same parse as
/// `data/make_luts.py`: each value as a double, then rounded to float32).
pub fn read_lut_dir(dir: &str) -> Result<LutSet, String> {
    let mut luts = Vec::new();
    for (_, rel) in LUT_FILES {
        let p = std::path::Path::new(dir).join(rel);
        let text = std::fs::read_to_string(&p).map_err(|e| {
            format!("not implemented: the colour management LUT file {} cannot be read ({e}). {OCIO_DIR_ENV} must name the datafiles/colormanagement folder of a Blender 5.2 install", p.display())
        })?;
        let bad = |what: &str| format!("colour management LUT file {}: {what}", p.display());
        let num = |t: &str| t.parse::<f64>().map(|x| x as f32).map_err(|_| bad(&format!("bad number '{t}'")));
        let lut = if rel.ends_with(".cube") {
            let (mut size, mut v) = (0usize, Vec::new());
            for line in text.lines() {
                let t: Vec<&str> = line.split_whitespace().collect();
                match t.first() {
                    None => {}
                    Some(x) if x.starts_with('#') => {}
                    Some(&"LUT_3D_SIZE") => size = t.get(1).and_then(|x| x.parse().ok()).ok_or_else(|| bad("bad LUT_3D_SIZE"))?,
                    Some(&"TITLE") => {}
                    Some(&"DOMAIN_MIN") | Some(&"DOMAIN_MAX") => {
                        let want = if t[0] == "DOMAIN_MIN" { 0.0 } else { 1.0 };
                        if t[1..].iter().any(|x| x.parse::<f64>().ok() != Some(want)) {
                            return Err(bad("domain is not [0, 1]"));
                        }
                    }
                    Some(_) => {
                        for x in &t {
                            v.push(num(x)?);
                        }
                    }
                }
            }
            if size == 0 || v.len() != size * size * size * 3 {
                return Err(bad("wrong value count"));
            }
            Lut { dims: 3, size, v }
        } else {
            let (mut size, mut comps, mut body, mut v) = (0usize, 0usize, false, Vec::new());
            for line in text.lines() {
                let t: Vec<&str> = line.split_whitespace().collect();
                match t.first() {
                    None => {}
                    Some(&"From") => {
                        if t.get(1).and_then(|x| x.parse::<f64>().ok()) != Some(0.0) || t.get(2).and_then(|x| x.parse::<f64>().ok()) != Some(1.0) {
                            return Err(bad("domain is not [0, 1]"));
                        }
                    }
                    Some(&"Length") => size = t.get(1).and_then(|x| x.parse().ok()).ok_or_else(|| bad("bad Length"))?,
                    Some(&"Components") => comps = t.get(1).and_then(|x| x.parse().ok()).ok_or_else(|| bad("bad Components"))?,
                    Some(&"{") => body = true,
                    Some(&"}") => body = false,
                    Some(_) if body => {
                        for x in &t {
                            v.push(num(x)?);
                        }
                    }
                    Some(_) => {}
                }
            }
            if comps != 1 || size == 0 || v.len() != size {
                return Err(bad("wrong value count or components"));
            }
            Lut { dims: 1, size, v }
        };
        luts.push(lut);
    }
    Ok(LutSet { luts, source: dir.to_string() })
}

impl Lut {
    /// `Lut3DOpCPU` tetrahedral interpolation. Input clamped to [0, 1]; NaN gives 0.
    pub fn tetrahedral(&self, rgb: [f32; 3]) -> [f32; 3] {
        debug_assert_eq!(self.dims, 3);
        let n = self.size;
        let dimm1 = (n - 1) as f32;
        let idx = |c: f32| -> f32 {
            let c = if c.is_nan() { 0.0 } else { c };
            (c * dimm1).clamp(0.0, dimm1)
        };
        let (r, g, b) = (idx(rgb[0]), idx(rgb[1]), idx(rgb[2]));
        let (r0, g0, b0) = (r.floor() as usize, g.floor() as usize, b.floor() as usize);
        let (r1, g1, b1) = ((r0 + 1).min(n - 1), (g0 + 1).min(n - 1), (b0 + 1).min(n - 1));
        let (fr, fg, fb) = (r - r0 as f32, g - g0 as f32, b - b0 as f32);
        let at = |ri: usize, gi: usize, bi: usize| -> [f32; 3] {
            let o = 3 * (ri + n * (gi + n * bi));
            [self.v[o], self.v[o + 1], self.v[o + 2]]
        };
        let n000 = at(r0, g0, b0);
        let n111 = at(r1, g1, b1);
        let mut out = [0f32; 3];
        // The six tetrahedra of `Lut3DOpCPU` (InterpolationAlgo tetrahedral).
        if fr > fg {
            if fg > fb {
                let (n100, n110) = (at(r1, g0, b0), at(r1, g1, b0));
                for c in 0..3 {
                    out[c] = (1.0 - fr) * n000[c] + (fr - fg) * n100[c] + (fg - fb) * n110[c] + fb * n111[c];
                }
            } else if fr > fb {
                let (n100, n101) = (at(r1, g0, b0), at(r1, g0, b1));
                for c in 0..3 {
                    out[c] = (1.0 - fr) * n000[c] + (fr - fb) * n100[c] + (fb - fg) * n101[c] + fg * n111[c];
                }
            } else {
                let (n001, n101) = (at(r0, g0, b1), at(r1, g0, b1));
                for c in 0..3 {
                    out[c] = (1.0 - fb) * n000[c] + (fb - fr) * n001[c] + (fr - fg) * n101[c] + fg * n111[c];
                }
            }
        } else if fg > fb {
            if fb > fr {
                let (n010, n011) = (at(r0, g1, b0), at(r0, g1, b1));
                for c in 0..3 {
                    out[c] = (1.0 - fg) * n000[c] + (fg - fb) * n010[c] + (fb - fr) * n011[c] + fr * n111[c];
                }
            } else {
                let (n010, n110) = (at(r0, g1, b0), at(r1, g1, b0));
                for c in 0..3 {
                    out[c] = (1.0 - fg) * n000[c] + (fg - fr) * n010[c] + (fr - fb) * n110[c] + fb * n111[c];
                }
            }
        } else {
            let (n001, n011) = (at(r0, g0, b1), at(r0, g1, b1));
            for c in 0..3 {
                out[c] = (1.0 - fb) * n000[c] + (fb - fg) * n001[c] + (fg - fr) * n011[c] + fr * n111[c];
            }
        }
        out
    }

    /// `Lut1DOpCPU` linear interpolation of one channel (domain [0, 1], input clamped; NaN gives 0).
    pub fn linear(&self, x: f32) -> f32 {
        debug_assert_eq!(self.dims, 1);
        let dimm1 = (self.size - 1) as f32;
        let x = if x.is_nan() { 0.0 } else { x };
        let i = (x * dimm1).clamp(0.0, dimm1);
        let i0 = i.floor() as usize;
        let i1 = (i0 + 1).min(self.size - 1);
        let f = i - i0 as f32;
        self.v[i0] + f * (self.v[i1] - self.v[i0])
    }

    /// The inverse of a monotonic 1D LUT (`Lut1DOpCPU` inverse, exact mode): the input that gives `y`.
    pub fn linear_inverse(&self, y: f32) -> f32 {
        let v = &self.v;
        let n = v.len();
        if y <= v[0] {
            return 0.0;
        }
        if y >= v[n - 1] {
            return 1.0;
        }
        // The last index with v[i] <= y (the LUT does not decrease).
        let (mut lo, mut hi) = (0usize, n - 1);
        while hi - lo > 1 {
            let mid = (lo + hi) / 2;
            if v[mid] <= y { lo = mid } else { hi = mid }
        }
        let d = v[hi] - v[lo];
        let f = if d > 0.0 { (y - v[lo]) / d } else { 0.0 };
        (lo as f32 + f) / (n - 1) as f32
    }
}

// ------------------------------------------------------------------------------------------------
// OCIO ops (float32)
// ------------------------------------------------------------------------------------------------

/// Row-major 3x3 matrix (OCIO `MatrixTransform`, offset 0), composed in double by OCIO and applied in float.
type M3 = [[f32; 3]; 3];

fn mat(m: &M3, c: [f32; 3]) -> [f32; 3] {
    [
        m[0][0] * c[0] + m[0][1] * c[1] + m[0][2] * c[2],
        m[1][0] * c[0] + m[1][1] * c[1] + m[1][2] * c[2],
        m[2][0] * c[0] + m[2][1] * c[1] + m[2][2] * c[2],
    ]
}

/// Linear Rec.709 -> Linear FilmLight E-Gamut (the OCIO composed matrix of the AgX view).
const REC709_TO_EGAMUT: M3 = [
    [0.5593711333100774, 0.3047833466230092, 0.1358455604804771],
    [0.07622070548350621, 0.7879717701028462, 0.1358074661747215],
    [0.06552671177877019, 0.1645467546037241, 0.7699265016503745],
];
/// E-Gamut -> the AgX Log primaries (look process space "AgX Log", after the luminance compensation).
const PUNCHY_M2: M3 = [
    [0.9679715035369568, 0.1178900854157369, -0.08586162568910859],
    [0.1318100919867601, 0.9160783765112857, -0.04788856416567137],
    [0.04687865295063365, 0.01243280178206363, 0.9406886085162663],
];
/// The AgX Log primaries -> E-Gamut (after the look).
const PUNCHY_M3: M3 = [
    [1.047310784712009, -0.1359818007649098, 0.08867103590993763],
    [-0.1533149367932695, 1.110762230065388, 0.04255280466820432],
    [-0.05016578723433512, -0.007904042762326036, 1.058069760475773],
];

/// `AllocationTransform` lg2 vars [-12.47393, 12.5260688117] (as OCIO optimizes it: a scale and an offset).
const LG2_SCALE: f32 = 0.04000000152587897;
const LG2_OFFSET: f32 = 0.4989572333891767;
const LG2_INV_SCALE: f32 = 24.99999904632568;
const LG2_INV_OFFSET: f32 = -12.47393035888672;

/// `LogRendererSSE` base 2 (input floor FLT_MIN, `sseLog2`), then the lg2 allocation fit.
fn log2_fit(c: [f32; 3]) -> [f32; 3] {
    c.map(|x| sse_log2(x.max(f32::MIN_POSITIVE)) * LG2_SCALE + LG2_OFFSET)
}

/// The inverse fit, then `AntiLogRendererSSE` base 2 (`sseExp2`).
fn unfit_exp2(c: [f32; 3]) -> [f32; 3] {
    c.map(|x| sse_exp2(x * LG2_INV_SCALE + LG2_INV_OFFSET))
}

/// The constants of `ExponentWithLinearTransform` gamma 2.4, offset 0.055 (OCIO MonCurve): the encoded-side
/// break point `O / (G - 1)`, the linear-side break point and the slope of the linear segment.
fn moncurve() -> (f32, f32, f32) {
    const G: f64 = 2.4;
    const O: f64 = 0.055;
    let brk_enc = O / (G - 1.0);
    let brk_lin = ((O * G) / ((G - 1.0) * (1.0 + O))).powf(G);
    (brk_enc as f32, brk_lin as f32, (brk_enc / brk_lin) as f32)
}

/// `ExponentWithLinearTransform` inverse, gamma 2.4, offset 0.055 (the sRGB piecewise encoding).
pub fn srgb_encode(x: f32) -> f32 {
    let (_, brk_lin, slope) = moncurve();
    if x <= brk_lin { x * slope } else { 1.055 * x.powf(1.0 / 2.4) - 0.055 }
}

/// The sRGB decoding (`ExponentWithLinearTransform` forward), the inverse of [`srgb_encode`].
pub fn srgb_decode(y: f32) -> f32 {
    let (brk_enc, _, slope) = moncurve();
    if y <= brk_enc { y / slope } else { ((y + 0.055) / 1.055).powf(2.4) }
}

// GradingTone (log style) of the look "AgX - Punchy": shadows rgb 0.2, master 0.35, start 0.4, pivot 0.1.
// All other zones are identity (midtones, highlights, whites, blacks 1; s_contrast 1).
struct HsZone {
    x0: f32,
    x1: f32,
    x2: f32,
    y0: f32,
    y1: f32,
    y2: f32,
    m0: f32,
    m2: f32,
}

/// `GradingTonePreRender::highlightShadow_precompute` for a shadow zone with `val` < 1.
fn shadow_zone(val: f32, start: f64, pivot: f64) -> HsZone {
    // update(): m_shadowsStart = max(start, pivot + 0.01), m_shadowsWidth = pivot.
    let s = if start < pivot + 0.01 { pivot + 0.01 } else { start };
    let (start, pivot) = (s as f32, pivot as f32);
    let (x0, x2) = (pivot, start);
    let (y0, y2) = (x0, x2);
    let x1 = x0 + (x2 - x0) * 0.5;
    let (m0, m2) = (val.max(0.01), 1.0f32);
    let y1 = (0.5 / (x2 - x0)) * ((2.0 * y0 + m0 * (x1 - x0)) * (x2 - x1) + (2.0 * y2 - m2 * (x2 - x1)) * (x1 - x0));
    HsZone { x0, x1, x2, y0, y1, y2, m0, m2 }
}

/// `ComputeHSFwd` (one value).
fn hs_fwd(z: &HsZone, t: f32) -> f32 {
    let tl = (t - z.x0) / (z.x1 - z.x0);
    let tr = (t - z.x1) / (z.x2 - z.x1);
    let fl = z.y0 * (1.0 - tl * tl) + z.y1 * tl * tl + z.m0 * (1.0 - tl) * tl * (z.x1 - z.x0);
    let fr = z.y1 * (1.0 - tr) * (1.0 - tr) + z.y2 * (2.0 - tr) * tr + z.m2 * (tr - 1.0) * tr * (z.x2 - z.x1);
    let mut res = if t < z.x1 { fl } else { fr };
    if t < z.x0 {
        res = (t - z.x0) * z.m0 + z.y0;
    }
    if t >= z.x2 {
        res = (t - z.x2) * z.m2 + z.y2;
    }
    res
}

fn punchy_zones() -> &'static (HsZone, HsZone) {
    static Z: OnceLock<(HsZone, HsZone)> = OnceLock::new();
    Z.get_or_init(|| (shadow_zone(0.2, 0.4, 0.1), shadow_zone(0.35, 0.4, 0.1)))
}

/// `GradingPrimaryLogFwdOpCPU` with contrast `c` (rgb x master), saturation `sat`, pivot contrast -0.2
/// (pivot = 0.5 + v * 0.5 = 0.4), brightness 0, gamma 1, no clamp.
fn grading_primary_log(x: [f32; 3], c: f32, sat: f32) -> [f32; 3] {
    let pivot = 0.4f32;
    let o = x.map(|v| (v - pivot) * c + pivot);
    if sat == 1.0 {
        return o;
    }
    let luma = o[0] * 0.2126 + o[1] * 0.7152 + o[2] * 0.0722;
    o.map(|v| luma + sat * (v - luma))
}

/// The AgX looks of the Blender 5.2 config, in their process space (AgX Log).
fn agx_look(look: &str, x: [f32; 3]) -> [f32; 3] {
    match look {
        "AgX - Punchy" => punchy(x),
        "AgX - Greyscale" => {
            const W: [f32; 3] = [0.258_923_54, 0.610_498_5, 0.130_577_93];
            let l = unfit_exp2(x);
            let g = W[0] * l[0] + W[1] * l[1] + W[2] * l[2];
            log2_fit([g; 3])
        }
        "AgX - Very High Contrast" => grading_primary_log(x, 1.57, 0.9),
        "AgX - High Contrast" => grading_primary_log(x, 1.4, 0.95),
        "AgX - Medium High Contrast" => grading_primary_log(x, 1.2, 1.0),
        "AgX - Base Contrast" => grading_primary_log(x, 1.0, 1.0),
        "AgX - Medium Low Contrast" => grading_primary_log(x, 0.9, 1.05),
        "AgX - Low Contrast" => grading_primary_log(x, 0.8, 1.1),
        "AgX - Very Low Contrast" => grading_primary_log(x, 0.7, 1.15),
        _ => x,
    }
}

/// The look "AgX - Punchy" in its process space (AgX Log): GradingTone (shadows), then CDL power 1.0912.
fn punchy(c: [f32; 3]) -> [f32; 3] {
    let (rgb, master) = punchy_zones();
    // R, G, B with the channel value, then the master value on all three (GradingToneFwdOpCPU::apply order).
    let mut o = c.map(|t| hs_fwd(rgb, t));
    o = o.map(|t| hs_fwd(master, t));
    o = o.map(|t| t.min(65504.0)); // ClampMaxRGB
    // CDLRendererFwdSSE<false> (style noClamp): slope 1, offset 0; power: negative values pass, `ssePower` (0 for
    // 0 and NaN); then saturation 1 with the SSE luma sum (r w0 + g w1) + (b w2 + a 0).
    let o = o.map(|t| if t < 0.0 { t } else { sse_power(t, 1.0912) });
    let luma = (o[0] * 0.2126f32 + o[1] * 0.7152f32) + (o[2] * 0.0722f32 + 0.0);
    o.map(|t| luma + 1.0f32 * (t - luma))
}

/// The Filmic look LUT key (process space Filmic Log), or None for "None" / "Medium Contrast" (identity).
fn filmic_look_key(look: &str) -> Option<&'static str> {
    Some(match look {
        "Very High Contrast" => "filmic_to_1.20_1-00",
        "High Contrast" => "filmic_to_0.99_1-0075",
        "Medium High Contrast" => "filmic_to_0-85_1-011",
        "Medium Low Contrast" => "filmic_to_0-60_1-04",
        "Low Contrast" => "filmic_to_0-48_1-09",
        "Very Low Contrast" => "filmic_to_0-35_1-30",
        _ => return None,
    })
}

// ------------------------------------------------------------------------------------------------
// Display processor
// ------------------------------------------------------------------------------------------------

/// The display processor of `ViewSettings` for the sRGB display: scene linear Rec.709 RGB -> display RGB
/// (not clamped; the 8-bit write clamps). Alpha is not changed.
pub struct Display {
    vs: ViewSettings,
    exposure_scale: f32,
    /// The LUTs (AgX and Filmic only).
    luts: Option<Arc<LutSet>>,
}

impl Display {
    /// The display processor with the LUTs of `lut_set(None)` (environment variable, else embedded copy).
    pub fn new(vs: &ViewSettings) -> Result<Display, String> {
        Display::with_ocio_dir(vs, None)
    }

    /// The display processor; `ocio_dir` (a Blender `datafiles/colormanagement` folder) comes before the
    /// environment variable and the embedded copy. Standard, Raw and Filmic Log need no LUT.
    pub fn with_ocio_dir(vs: &ViewSettings, ocio_dir: Option<&str>) -> Result<Display, String> {
        vs.check()?;
        let luts = match vs.view_transform.as_str() {
            "AgX" | "Filmic" => Some(lut_set(ocio_dir).map_err(|e| format!("view_transform '{}': {e}", vs.view_transform))?),
            _ => None,
        };
        Ok(Display { vs: vs.clone(), exposure_scale: 2f32.powf(vs.exposure), luts })
    }

    /// "embedded", the LUT folder, or "none" (a view with no LUT).
    pub fn lut_source(&self) -> &str {
        self.luts.as_ref().map(|l| l.source.as_str()).unwrap_or("none")
    }

    fn lut(&self, key: &str) -> &Lut {
        self.luts.as_ref().expect("AgX and Filmic have LUTs").get(key)
    }

    pub fn apply(&self, c: [f32; 3]) -> [f32; 3] {
        let c = if self.exposure_scale != 1.0 { c.map(|x| x * self.exposure_scale) } else { c };
        let mut o = match self.vs.view_transform.as_str() {
            "Standard" => c.map(linear_to_srgb),
            "Raw" => c,
            "AgX" => self.agx(c),
            "Filmic" => self.filmic(c),
            "Filmic Log" => log2_fit(c),
            _ => unreachable!(),
        };
        if self.vs.gamma != 1.0 {
            // ExponentTransform 1/gamma, clamp style (`GammaBasicOpCPUSSE`: `ssePower`, 0 for x <= 0).
            let e = 1.0 / self.vs.gamma.max(f32::EPSILON);
            o = o.map(|x| sse_power(x, e));
        }
        o
    }

    fn agx(&self, c: [f32; 3]) -> [f32; 3] {
        let mut e = mat(&REC709_TO_EGAMUT, c);
        if self.vs.look != "None" {
            // Look transform Linear Rec.709 -> AgX Log (the process space of all AgX looks), the look, then the
            // view from AgX Log (OCIO optimized op list).
            let l = self.lut("luminance_compensation_bt2020").tetrahedral(log2_fit(e));
            let a = mat(&PUNCHY_M2, unfit_exp2(l));
            let p = agx_look(&self.vs.look, log2_fit(a));
            e = mat(&PUNCHY_M3, unfit_exp2(p));
        }
        let x = self.lut("agx_base_srgb").tetrahedral(log2_fit(e));
        // ExponentTransform 2.4 (clamp style, `GammaBasicOpCPUSSE`), then the sRGB encoding
        // (`GammaMoncurveOpCPURevSSE`).
        x.map(|v| linear_to_srgb(sse_power(v, 2.4)))
    }

    fn filmic(&self, c: [f32; 3]) -> [f32; 3] {
        let mut l = log2_fit(c);
        if let Some(key) = filmic_look_key(&self.vs.look) {
            // Look: the look curve, then the inverse of the base curve (in Filmic Log).
            let lut = self.lut(key);
            let base = self.lut("filmic_to_0-70_1-03");
            l = l.map(|x| base.linear_inverse(lut.linear(x)));
        }
        let d = self.lut("filmic_desat_33").tetrahedral(l);
        let base = self.lut("filmic_to_0-70_1-03");
        d.map(|x| base.linear(x * 1.515151454944806))
    }

    /// Display RGB to 8 bit (Blender `unit_float_to_uchar_clamp`: clamp, then round half up).
    pub fn to_u8(x: f32) -> u8 {
        if x <= 0.0 || x.is_nan() {
            0
        } else if x > 1.0 - 0.5 / 255.0 {
            255
        } else {
            (255.0 * x + 0.5) as u8
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Inputs and the OCIO 2.5.0 default CPU processor outputs (f32 bits) of the Blender 5.2 config (PyOpenColorIO of
    /// the Blender install, `getDefaultCPUProcessor`: OPTIMIZATION_DEFAULT with FAST_LOG_EXP_POW).
    const OCIO_IN: [[f32; 3]; 6] = [
        [0.17772618, 0.44725516, 0.7887783],
        [12.078177, 12.25303, 4.266611],
        [7.678273e-6, 10.868178, 0.019411374],
        [-0.0099288355, -0.09741353, 0.04919855],
        [0.17993164, 0.29980469, 0.5],
        [0.17993164, 0.29931641, 0.49975586],
    ];

    fn assert_ocio_default(vs: ViewSettings, bits: [[u32; 3]; 6]) {
        let d = Display::new(&vs).unwrap();
        for (c, b) in OCIO_IN.iter().zip(bits) {
            assert_eq!(d.apply(*c).map(f32::to_bits), b, "{vs:?} input {c:?}");
        }
    }

    #[test]
    fn standard_is_bit_equal_to_the_ocio_default_processor() {
        let vs = ViewSettings { view_transform: "Standard".into(), ..Default::default() };
        assert_ocio_default(vs, [
            [0x3eead12e, 0x3f331186, 0x3f6693af],
            [0x403b2467, 0x403c499b, 0x3ff02167],
            [0x38d01897, 0x4032f050, 0x3e18b9fe],
            [0xbe036455, 0xbfa1237d, 0x3e7baab2],
            [0x3eec2bf4, 0x3f156adc, 0x3f3c406d],
            [0x3eec2bf4, 0x3f154e6f, 0x3f3c35df],
        ]);
    }

    #[cfg(feature = "embedded-luts")]
    #[test]
    fn agx_is_bit_equal_to_the_ocio_default_processor() {
        assert_ocio_default(ViewSettings::default(), [
            [0x3f04fd5c, 0x3f2672cd, 0x3f3f7109],
            [0x3f7c900f, 0x3f7b71d5, 0x3f6edec3],
            [0x3f58dc3b, 0x3f7bd59b, 0x3f4f7473],
            [0x00000000, 0x3c54d290, 0x3dcc0dfb],
            [0x3ef6be06, 0x3f13db4a, 0x3f2bee35],
            [0x3ef6b042, 0x3f13c954, 0x3f2be945],
        ]);
        // Exposure 0.7, gamma 1.2.
        assert_ocio_default(ViewSettings { exposure: 0.7, gamma: 1.2, ..Default::default() }, [
            [0x3f2c7a46, 0x3f44bd56, 0x3f572e08],
            [0x3f7ff818, 0x3f8000ce, 0x3f786eb6],
            [0x3f68fb32, 0x3f8000ce, 0x3f6263fe],
            [0x00000000, 0x3d30f1c4, 0x3e47f0bb],
            [0x3f2465ae, 0x3f36aefa, 0x3f492dac],
            [0x3f246158, 0x3f36a064, 0x3f4929ea],
        ]);
    }

    /// The `5.2/datafiles/colormanagement` folder of a Blender 5.2 install, from the test environment variable
    /// HCSMITH_TEST_OCIO_DIR (None: the tests that need the install files skip that part).
    fn blender_cm() -> Option<String> {
        std::env::var("HCSMITH_TEST_OCIO_DIR").ok().filter(|d| std::path::Path::new(d).is_dir())
    }

    fn check_sizes(l: &LutSet) {
        assert_eq!((l.get("agx_base_srgb").dims, l.get("agx_base_srgb").size), (3, 57));
        assert_eq!(l.get("luminance_compensation_bt2020").size, 37);
        assert_eq!(l.get("filmic_desat_33").size, 33);
        assert_eq!(l.get("filmic_to_0-70_1-03").size, 4096);
        // First .cube rows: 0.0000002 0 0.0000018.
        assert_eq!(&l.get("agx_base_srgb").v[..3], &[0.0000002f32, 0.0, 0.0000018]);
    }

    /// Path A: the embedded copy.
    #[cfg(feature = "embedded-luts")]
    #[test]
    fn embedded_luts_unpack_with_their_sizes() {
        let l = embedded_lut_set().unwrap();
        assert_eq!(l.source, "embedded");
        check_sizes(&l);
    }

    /// Path B: the files of a Blender install (skipped when the install is not on this machine). With the
    /// embedded copy too, the two sources must give the same float32 values.
    #[test]
    fn install_luts_read_from_a_blender_folder() {
        let Some(cm) = blender_cm() else {
            eprintln!("skip: HCSMITH_TEST_OCIO_DIR names no Blender 5.2 colormanagement folder");
            return;
        };
        let l = read_lut_dir(&cm).unwrap();
        check_sizes(&l);
        let d = Display::with_ocio_dir(&ViewSettings::default(), Some(&cm)).unwrap();
        assert_eq!(d.lut_source(), cm);
        #[cfg(feature = "embedded-luts")]
        {
            let e = embedded_lut_set().unwrap();
            for (a, b) in l.luts.iter().zip(&e.luts) {
                assert_eq!((a.dims, a.size), (b.dims, b.size));
                assert!(a.v.iter().zip(&b.v).all(|(x, y)| x.to_bits() == y.to_bits()));
            }
        }
    }

    /// A folder with no LUT files: AgX and Filmic give a clear "not implemented" error; Standard works.
    #[test]
    fn missing_lut_folder_is_a_clear_error_and_standard_works() {
        let dir = std::env::temp_dir().join("hcsmith-render-no-luts");
        let ds = dir.to_str().unwrap();
        for vt in ["AgX", "Filmic"] {
            let e = Display::with_ocio_dir(&ViewSettings { view_transform: vt.into(), ..Default::default() }, Some(ds)).err().unwrap();
            assert!(e.contains("not implemented") && e.contains(OCIO_DIR_ENV) && e.contains(vt), "{e}");
        }
        let d = Display::with_ocio_dir(&ViewSettings { view_transform: "Standard".into(), ..Default::default() }, Some(ds)).unwrap();
        assert_eq!(d.lut_source(), "none");
    }

    /// A build without the embedded copy and with no folder: AgX gives the clear error.
    #[cfg(not(feature = "embedded-luts"))]
    #[test]
    fn no_embedded_luts_without_a_folder() {
        if std::env::var(OCIO_DIR_ENV).is_ok() {
            return;
        }
        let e = Display::new(&ViewSettings::default()).err().unwrap();
        assert!(e.contains("not implemented") && e.contains("no embedded"), "{e}");
        assert!(Display::new(&ViewSettings { view_transform: "Standard".into(), ..Default::default() }).is_ok());
    }

    #[test]
    fn standard_is_srgb_encoding() {
        let d = Display::new(&ViewSettings { view_transform: "Standard".into(), ..Default::default() }).unwrap();
        assert!((d.apply([0.18; 3])[0] - 0.46135613).abs() < 1e-5);
        assert!((srgb_decode(srgb_encode(0.3)) - 0.3).abs() < 1e-6);
        assert_eq!(Display::to_u8(0.5), 128);
    }

    #[test]
    fn agx_grey_and_ends() {
        // The embedded copy, else the install folder.
        let dir = if cfg!(feature = "embedded-luts") { None } else { blender_cm() };
        if !cfg!(feature = "embedded-luts") && dir.is_none() {
            return;
        }
        let d = Display::with_ocio_dir(&ViewSettings::default(), dir.as_deref()).unwrap();
        let g = d.apply([0.18; 3]);
        // Mid grey stays grey and near the middle of the display range.
        assert!((g[0] - g[1]).abs() < 2e-3 && (g[1] - g[2]).abs() < 2e-3 && g[0] > 0.4 && g[0] < 0.65, "{g:?}");
        assert!(d.apply([0.0; 3])[0] < 0.01);
        assert!(d.apply([1000.0; 3])[0] > 0.98);
    }

    #[test]
    fn bad_names_list_the_valid_values() {
        let e = ViewSettings::from_json(&serde_json::json!({"view_transform": "ACES"})).unwrap_err();
        assert!(e.contains("Standard, AgX"), "{e}");
        let e = ViewSettings::from_json(&serde_json::json!({"look": "Ultra Contrast"})).unwrap_err();
        assert!(e.contains("AgX - Punchy"), "{e}");
        assert_eq!(ViewSettings::from_json(&serde_json::json!({"look": "Punchy"})).unwrap().look, "AgX - Punchy");
        assert_eq!(ViewSettings::from_json(&serde_json::json!({"look": "High Contrast"})).unwrap().look, "AgX - High Contrast");
    }
}
