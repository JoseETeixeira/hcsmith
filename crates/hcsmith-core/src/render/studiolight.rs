//! Studio lights of the Workbench SOLID mode (lane M6-A). Port of Blender v5.2.0
//! `blenkernel/intern/studiolight.cc`: `studiolight_load_solid_light` (the `.sl` text format, `READ_VAL` rules),
//! `BKE_studiolight_find` (a missing name gives the default light), and the internal light "Default"
//! (`BKE_studiolight_default`, values read from `bpy.context.preferences.studio_lights["Default"]` of
//! `blender -b --factory-startup` 5.2). The five system `.sl` files of the Blender 5.2 install
//! (`datafiles/studiolights/studio`) are embedded.

use crate::{Error, Result};

/// One of the 4 lights of a studio light (`SolidLight`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SolidLight {
    pub flag: i32,
    pub smooth: f32,
    pub col: [f32; 3],
    pub spec: [f32; 3],
    pub vec: [f32; 3],
}

/// A studio light of type STUDIO.
#[derive(Clone, Debug, PartialEq)]
pub struct StudioLight {
    pub name: String,
    pub light_ambient: [f32; 3],
    pub light: [SolidLight; 4],
    /// `STUDIOLIGHT_SPECULAR_HIGHLIGHT_PASS` (set for all STUDIO lights).
    pub specular_highlight_pass: bool,
}

const SYSTEM: &[(&str, &str)] = &[
    ("basic.sl", include_str!("studiolights/basic.sl")),
    ("outdoor.sl", include_str!("studiolights/outdoor.sl")),
    ("paint.sl", include_str!("studiolights/paint.sl")),
    ("rim.sl", include_str!("studiolights/rim.sl")),
    ("studio.sl", include_str!("studiolights/studio.sl")),
];

/// C `atof`: the longest numeric prefix after leading white space; 0 when there is none.
fn atof(s: &str) -> f64 {
    let s = s.trim_start();
    let b = s.as_bytes();
    let mut end = 0;
    let mut best = 0;
    if end < b.len() && (b[end] == b'+' || b[end] == b'-') {
        end += 1;
    }
    let mut digits = false;
    while end < b.len() && b[end].is_ascii_digit() {
        end += 1;
        digits = true;
    }
    if end < b.len() && b[end] == b'.' {
        end += 1;
        while end < b.len() && b[end].is_ascii_digit() {
            end += 1;
            digits = true;
        }
    }
    if digits {
        best = end;
        if end < b.len() && (b[end] == b'e' || b[end] == b'E') {
            let mut e = end + 1;
            if e < b.len() && (b[e] == b'+' || b[e] == b'-') {
                e += 1;
            }
            let s0 = e;
            while e < b.len() && b[e].is_ascii_digit() {
                e += 1;
            }
            if e > s0 {
                best = e;
            }
        }
    }
    s[..best].parse::<f64>().unwrap_or(0.0)
}

/// `READ_VAL`: for each line that contains `id + " "`, the value after it (the last such line wins).
fn read_val(lines: &[&str], id: &str) -> Option<f64> {
    let key = format!("{id} ");
    let mut out = None;
    for l in lines {
        if let Some(i) = l.find(&key) {
            out = Some(atof(&l[i + key.len()..]));
        }
    }
    out
}

impl StudioLight {
    /// Parse the text of a `.sl` file (`studiolight_load_solid_light`). Values that are not in the file stay 0.
    pub fn parse(name: &str, text: &str) -> StudioLight {
        let lines: Vec<&str> = text.lines().collect();
        let f = |id: &str, dst: &mut f32| {
            if let Some(v) = read_val(&lines, id) {
                *dst = v as f32;
            }
        };
        let mut sl = StudioLight { name: name.to_string(), light_ambient: [0.0; 3], light: [SolidLight::default(); 4], specular_highlight_pass: true };
        for (k, c) in ["x", "y", "z"].iter().enumerate() {
            f(&format!("light_ambient.{c}"), &mut sl.light_ambient[k]);
        }
        for i in 0..4 {
            let l = &mut sl.light[i];
            if let Some(v) = read_val(&lines, &format!("light[{i}].flag")) {
                l.flag = v as i32; // atoi of an integer text
            }
            f(&format!("light[{i}].smooth"), &mut l.smooth);
            for (k, c) in ["x", "y", "z"].iter().enumerate() {
                f(&format!("light[{i}].col.{c}"), &mut l.col[k]);
                f(&format!("light[{i}].spec.{c}"), &mut l.spec[k]);
                f(&format!("light[{i}].vec.{c}"), &mut l.vec[k]);
            }
        }
        sl
    }

    /// The internal light "Default" (`BKE_studiolight_default`).
    pub fn default_light() -> StudioLight {
        let l = |smooth: f32, col: [f32; 3], spec: [f32; 3], vec: [f32; 3]| SolidLight { flag: 1, smooth, col, spec, vec };
        StudioLight {
            name: "Default".into(),
            light_ambient: [0.0; 3],
            light: [
                l(0.526620, [0.033103; 3], [0.266761; 3], [-0.352546, 0.170931, -0.920051]),
                l(0.000000, [0.521083, 0.538226, 0.538226], [0.599030; 3], [-0.408163, 0.346939, 0.844415]),
                l(0.478261, [0.038403, 0.034357, 0.049530], [0.106102, 0.125981, 0.158523], [0.521739, 0.826087, 0.212999]),
                l(0.200000, [0.090838, 0.082080, 0.072255], [0.106535, 0.084771, 0.066080], [0.624519, -0.562067, -0.542269]),
            ],
            specular_highlight_pass: true,
        }
    }

    /// The names of the STUDIO lights, in the Blender order (sorted by file name, "Default" first).
    pub fn names() -> Vec<String> {
        std::iter::once("Default".to_string()).chain(SYSTEM.iter().map(|(n, _)| n.to_string())).collect()
    }

    /// `BKE_studiolight_find(name, STUDIOLIGHT_TYPE_STUDIO)`: a system light by name; an unknown name gives
    /// "Default" (as Blender). A path to a `.sl` file loads that file (a user light).
    pub fn find(name: &str) -> Result<StudioLight> {
        if let Some((n, t)) = SYSTEM.iter().find(|(n, _)| *n == name) {
            return Ok(StudioLight::parse(n, t));
        }
        if name.ends_with(".sl") && std::path::Path::new(name).is_file() {
            let t = std::fs::read_to_string(name).map_err(|e| Error::msg(format!("cannot read studio light {name}: {e}")))?;
            let n = std::path::Path::new(name).file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
            return Ok(StudioLight::parse(&n, &t));
        }
        Ok(StudioLight::default_light())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Values of `bpy.context.preferences.studio_lights["studio.sl"]` (blender -b --factory-startup 5.2).
    #[test]
    fn studio_sl_matches_blender() {
        let s = StudioLight::find("studio.sl").unwrap();
        assert_eq!(s.light[0].flag, 1);
        assert_eq!(s.light[0].smooth, 0.200000f32);
        assert_eq!(s.light[0].col, [0.723042f32; 3]);
        assert_eq!(s.light[2].vec, [0.972202f32, 0.075846, -0.221518]);
        assert_eq!(s.light[3].flag, 0);
        assert_eq!(s.light_ambient, [0.0; 3]);
        let o = StudioLight::find("outdoor.sl").unwrap();
        assert_eq!(o.light_ambient, [0.016682f32, 0.022491, 0.025394]);
        assert_eq!(StudioLight::find("no-such").unwrap().name, "Default");
        assert_eq!(StudioLight::default_light().light[1].col[1], 0.5382260084152222f64 as f32);
    }

    #[test]
    fn atof_rules() {
        assert_eq!(atof(" -0.854701\n"), -0.854701);
        assert_eq!(atof("1e-3x"), 1e-3);
        assert_eq!(atof("abc"), 0.0);
    }
}
