//! F-curves and key frames: `evaluate_fcurve` (blenkernel `fcurve.cc`) in float32, the easing
//! functions (blenlib `easing.cc`), the handle calculation (`BKE_fcurve_handles_recalc_ex`,
//! blenkernel `curve.cc` `calchandleNurb_intern` and `BKE_nurb_handle_smooth_fcurve`) and the key
//! insert of animrig `fcurve.cc` (`insert_vert_fcurve`). Lane M5-C owns this file.
//!
//! All arithmetic is float32 in the C statement order, so that the values are bit-equal to Blender.
//! F-curve modifiers are not ported: no M3 file and no census script uses them.

use crate::ops::Registry;

/// `eBezTriple_Interpolation`.
pub mod ipo {
    pub const CONST: u8 = 0;
    pub const LIN: u8 = 1;
    pub const BEZ: u8 = 2;
    pub const BACK: u8 = 3;
    pub const BOUNCE: u8 = 4;
    pub const CIRC: u8 = 5;
    pub const CUBIC: u8 = 6;
    pub const ELASTIC: u8 = 7;
    pub const EXPO: u8 = 8;
    pub const QUAD: u8 = 9;
    pub const QUART: u8 = 10;
    pub const QUINT: u8 = 11;
    pub const SINE: u8 = 12;
    /// RNA enum names in value order.
    pub const NAMES: [&str; 13] =
        ["CONSTANT", "LINEAR", "BEZIER", "BACK", "BOUNCE", "CIRC", "CUBIC", "ELASTIC", "EXPO", "QUAD", "QUART", "QUINT", "SINE"];
}

/// `eBezTriple_Easing`.
pub mod easing {
    pub const AUTO: u8 = 0;
    pub const IN: u8 = 1;
    pub const OUT: u8 = 2;
    pub const IN_OUT: u8 = 3;
    pub const NAMES: [&str; 4] = ["AUTO", "EASE_IN", "EASE_OUT", "EASE_IN_OUT"];
}

/// `eBezTriple_Handle`.
pub mod hd {
    pub const FREE: u8 = 0;
    pub const AUTO: u8 = 1;
    pub const VECT: u8 = 2;
    pub const ALIGN: u8 = 3;
    pub const AUTO_ANIM: u8 = 4;
    pub const ALIGN_DOUBLESIDE: u8 = 5;
    pub const NAMES: [&str; 6] = ["FREE", "AUTO", "VECTOR", "ALIGNED", "AUTO_CLAMPED", "ALIGN_DOUBLESIDE"];
}

/// `eBezTriple_KeyframeType`.
pub const KEYTYPE_NAMES: [&str; 6] = ["KEYFRAME", "EXTREME", "BREAKDOWN", "JITTER", "MOVING_HOLD", "GENERATED"];

/// `eFCurve_Flags` bits that change the evaluation or the key insert.
pub mod flag {
    pub const VISIBLE: u32 = 1 << 0;
    pub const SELECTED: u32 = 1 << 1;
    pub const MUTED: u32 = 1 << 4;
    pub const INT_VALUES: u32 = 1 << 11;
    pub const DISCRETE_VALUES: u32 = 1 << 12;
}

pub const EXTRAPOLATE_CONSTANT: u8 = 0;
pub const EXTRAPOLATE_LINEAR: u8 = 1;
pub const SMOOTH_NONE: u8 = 0;
pub const SMOOTH_CONT_ACCEL: u8 = 1;
const HD_AUTOTYPE_NORMAL: u8 = 0;
const HD_AUTOTYPE_LOCKED_FINAL: u8 = 1;

/// `BezTriple`: one key with its two handles. `vec[0]` left handle, `vec[1]` key, `vec[2]` right
/// handle; each is (frame, value, 0).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BezTriple {
    pub vec: [[f32; 3]; 3],
    pub ipo: u8,
    pub easing: u8,
    pub h1: u8,
    pub h2: u8,
    pub keyframe_type: u8,
    pub auto_handle_type: u8,
    /// Selection of the left handle, the key and the right handle (`f1`, `f2`, `f3`).
    pub select: [bool; 3],
    pub back: f32,
    pub amplitude: f32,
    pub period: f32,
}

impl Default for BezTriple {
    fn default() -> Self {
        BezTriple {
            vec: [[0.0; 3]; 3],
            ipo: ipo::CONST,
            easing: easing::AUTO,
            h1: hd::FREE,
            h2: hd::FREE,
            keyframe_type: 0,
            auto_handle_type: HD_AUTOTYPE_NORMAL,
            select: [false; 3],
            back: 0.0,
            amplitude: 0.0,
            period: 0.0,
        }
    }
}

impl BezTriple {
    /// `initialize_bezt`: a new key at (frame, value) with the key settings.
    pub fn new_key(frame: f32, value: f32, interpolation: u8, handle: u8, keyframe_type: u8, fcu_flag: u32) -> BezTriple {
        let mut b = BezTriple {
            vec: [[frame - 1.0, value, 0.0], [frame, value, 0.0], [frame + 1.0, value, 0.0]],
            select: [true; 3],
            h1: handle,
            h2: handle,
            ipo: interpolation,
            keyframe_type,
            back: 1.70158,
            amplitude: 0.8,
            period: 4.1,
            ..Default::default()
        };
        if fcu_flag & flag::DISCRETE_VALUES != 0 {
            b.ipo = ipo::CONST;
        } else if b.ipo == ipo::BEZ && fcu_flag & flag::INT_VALUES != 0 {
            b.ipo = ipo::LIN;
        }
        b
    }

    fn is_autoh(&self) -> bool {
        matches!(self.h1, hd::AUTO | hd::AUTO_ANIM) && matches!(self.h2, hd::AUTO | hd::AUTO_ANIM)
    }
}

/// `FCurve` without driver and modifiers.
#[derive(Clone, Debug, PartialEq)]
pub struct FCurve {
    pub data_path: String,
    pub array_index: i32,
    pub bezt: Vec<BezTriple>,
    /// Baked samples (`FPoint`, frame and value). Used only when `bezt` is empty.
    pub fpt: Vec<[f32; 2]>,
    /// `FCURVE_EXTRAPOLATE_*`.
    pub extend: u8,
    /// `eFCurve_Flags`.
    pub flag: u32,
    /// `FCURVE_SMOOTH_*`.
    pub auto_smoothing: u8,
    /// `FCURVE_COLOR_*` (AUTO_RAINBOW 0, AUTO_RGB 1, CUSTOM 2, AUTO_YRGB 3).
    pub color_mode: u8,
    /// The name of the action group, if any.
    pub group: Option<String>,
}

impl FCurve {
    /// `create_fcurve_for_channel` with the factory user preferences (`auto_smoothing_new` =
    /// CONT_ACCEL).
    pub fn new(data_path: &str, array_index: i32) -> FCurve {
        FCurve {
            data_path: data_path.to_string(),
            array_index,
            bezt: Vec::new(),
            fpt: Vec::new(),
            extend: EXTRAPOLATE_CONSTANT,
            flag: flag::VISIBLE | flag::SELECTED,
            auto_smoothing: SMOOTH_CONT_ACCEL,
            color_mode: 0,
            group: None,
        }
    }

    pub fn is_muted(&self) -> bool {
        self.flag & flag::MUTED != 0
    }

    /// `BKE_fcurve_is_empty` without drivers and modifiers.
    pub fn is_empty(&self) -> bool {
        self.bezt.is_empty() && self.fpt.is_empty()
    }

    /// `evaluate_fcurve`: the value at `evaltime` (no modifiers).
    pub fn evaluate(&self, evaltime: f32) -> f32 {
        let mut cvalue = 0.0f32;
        if !self.bezt.is_empty() {
            cvalue = eval_keyframes(self, &self.bezt, evaltime);
        } else if !self.fpt.is_empty() {
            cvalue = eval_samples(&self.fpt, evaltime);
        }
        if self.flag & flag::INT_VALUES != 0 {
            cvalue = (cvalue + 0.5).floor();
        }
        cvalue
    }

    /// `BKE_fcurve_calc_range` (all keys, no handles): None when the curve has no keys.
    pub fn calc_range(&self) -> Option<(f32, f32)> {
        if let (Some(a), Some(b)) = (self.bezt.first(), self.bezt.last()) {
            return Some((a.vec[1][0], b.vec[1][0]));
        }
        if let (Some(a), Some(b)) = (self.fpt.first(), self.fpt.last()) {
            return Some((a[0], b[0]));
        }
        None
    }

    /// `BKE_fcurve_handles_recalc` (no cycle modifier).
    pub fn handles_recalc(&mut self) {
        handles_recalc(self, true);
    }

    /// `sort_time_fcurve`: bubble sort of the keys by frame, then the handle clamp.
    pub fn sort_time(&mut self) {
        let n = self.bezt.len();
        let mut ok = true;
        while ok {
            ok = false;
            for a in 0..n {
                if a + 1 < n && self.bezt[a].vec[1][0] > self.bezt[a + 1].vec[1][0] {
                    self.bezt.swap(a, a + 1);
                    ok = true;
                }
            }
        }
        for b in &mut self.bezt {
            if b.vec[0][0] > b.vec[1][0] && b.vec[2][0] < b.vec[1][0] {
                let t = b.vec[0];
                b.vec[0][0] = b.vec[2][0];
                b.vec[0][1] = b.vec[2][1];
                b.vec[2][0] = t[0];
                b.vec[2][1] = t[1];
            } else {
                if b.vec[0][0] > b.vec[1][0] {
                    b.vec[0][0] = b.vec[1][0];
                }
                if b.vec[2][0] < b.vec[1][0] {
                    b.vec[2][0] = b.vec[1][0];
                }
            }
        }
    }

    /// `BKE_fcurve_deduplicate_keys`: keys closer than `BEZT_BINARYSEARCH_THRESH` merge; the last
    /// one wins.
    pub fn deduplicate_keys(&mut self) {
        let n = self.bezt.len();
        if n < 2 {
            return;
        }
        let mut prev = 0usize;
        for i in 1..n {
            let bezt = self.bezt[i];
            let bezt_x = bezt.vec[1][0];
            let prev_x = self.bezt[prev].vec[1][0];
            if bezt_x - prev_x <= BEZT_BINARYSEARCH_THRESH {
                self.bezt[prev] = bezt;
                if (bezt_x as f64).floor() != bezt_x as f64 {
                    // BKE_fcurve_keyframe_move_time_with_handles(prev_bezt, prev_x)
                    let p = &mut self.bezt[prev];
                    let d = prev_x - p.vec[1][0];
                    p.vec[0][0] += d;
                    p.vec[1][0] = prev_x;
                    p.vec[2][0] += d;
                }
                continue;
            }
            prev += 1;
            if prev != i {
                self.bezt[prev] = bezt;
            }
        }
        self.bezt.truncate(prev + 1);
    }

    /// `FCurve.update()` (`rna_FCurve_update_data_ex`): sort, merge duplicate keys, recalculate the
    /// handles.
    pub fn update(&mut self) {
        self.sort_time();
        self.deduplicate_keys();
        self.handles_recalc();
    }

    /// `insert_vert_fcurve` (no cycle-aware insert): insert or replace a key. `replace_only` is
    /// INSERTKEY_REPLACE, `needed` is INSERTKEY_NEEDED, `fast` is INSERTKEY_FAST. Returns the key index.
    pub fn insert_vert(&mut self, frame: f32, value: f32, settings: KeySettings, ins: InsertFlags) -> Option<usize> {
        if ins.needed && !self.new_key_needed(frame, value) {
            return None;
        }
        let beztr = BezTriple::new_key(frame, value, settings.interpolation, settings.handle, settings.keyframe_type, self.flag);
        let old_tot = self.bezt.len();
        let a = self.insert_bezt(&beztr, ins)?;
        if self.bezt.len() > 2 && !ins.replace_only && self.bezt.len() > old_tot {
            let n = self.bezt.len();
            if a > 0 {
                self.bezt[a].ipo = self.bezt[a - 1].ipo;
            } else if a < n - 1 {
                self.bezt[a].ipo = self.bezt[a + 1].ipo;
            }
            if 0 < a && a < n - 1 && !ins.overwrite_full {
                let (mut prev, mut bez, mut next) = (self.bezt[a - 1], self.bezt[a], self.bezt[a + 1]);
                subdivide_nonauto_handles(self.auto_smoothing, &mut bez, &mut prev, &mut next);
                self.bezt[a - 1] = prev;
                self.bezt[a] = bez;
                self.bezt[a + 1] = next;
            }
        }
        if !ins.fast {
            self.handles_recalc();
        }
        Some(a)
    }

    /// `insert_bezt_fcurve`.
    pub fn insert_bezt(&mut self, bezt: &BezTriple, ins: InsertFlags) -> Option<usize> {
        if !self.bezt.is_empty() {
            let (i, replace) = binarysearch_index(&self.bezt, bezt.vec[1][0], BEZT_BINARYSEARCH_THRESH);
            if replace {
                if i < self.bezt.len() {
                    if ins.overwrite_full {
                        self.bezt[i] = *bezt;
                    } else {
                        let dst = &mut self.bezt[i];
                        let dy = bezt.vec[1][1] - dst.vec[1][1];
                        dst.vec[0][1] += dy;
                        dst.vec[1][1] += dy;
                        dst.vec[2][1] += dy;
                        dst.select = bezt.select;
                    }
                }
                Some(i)
            } else if !ins.replace_only {
                self.bezt.insert(i, *bezt);
                Some(i)
            } else {
                None
            }
        } else if !ins.replace_only && self.fpt.is_empty() {
            self.bezt.push(*bezt);
            Some(0)
        } else {
            None
        }
    }

    fn new_key_needed(&self, frame: f32, value: f32) -> bool {
        if self.bezt.is_empty() {
            return true;
        }
        let (i, replace) = binarysearch_index(&self.bezt, frame, BEZT_BINARYSEARCH_THRESH);
        if replace {
            return self.bezt[i].vec[1][1] != value;
        }
        let e = self.evaluate(frame);
        !compare_ff_relative(e, value, f32::EPSILON, 32)
    }

    /// `BKE_fcurve_delete_key` then `BKE_fcurve_handles_recalc` (`fcurve_delete_keyframe_at_time`).
    pub fn delete_key_at(&mut self, frame: f32) -> bool {
        if self.bezt.is_empty() {
            return false;
        }
        let (i, found) = binarysearch_index(&self.bezt, frame, BEZT_BINARYSEARCH_THRESH);
        if !found {
            return false;
        }
        self.bezt.remove(i);
        self.handles_recalc();
        true
    }
}

/// `KeyframeSettings` (`get_keyframe_settings(false)`: BEZIER, AUTO_CLAMPED, KEYFRAME).
#[derive(Clone, Copy, Debug)]
pub struct KeySettings {
    pub interpolation: u8,
    pub handle: u8,
    pub keyframe_type: u8,
}

impl Default for KeySettings {
    fn default() -> Self {
        KeySettings { interpolation: ipo::BEZ, handle: hd::AUTO_ANIM, keyframe_type: 0 }
    }
}

/// The `eInsertKeyFlags` that `insert_vert_fcurve` reads.
#[derive(Clone, Copy, Debug, Default)]
pub struct InsertFlags {
    pub needed: bool,
    pub replace_only: bool,
    pub overwrite_full: bool,
    pub fast: bool,
}

/// `BEZT_BINARYSEARCH_THRESH`.
pub const BEZT_BINARYSEARCH_THRESH: f32 = 0.01;

/// `IS_EQT`.
#[inline]
fn is_eqt(a: f32, b: f32, c: f32) -> bool {
    if a > b { (a - b) <= c } else { (b - a) <= c }
}

/// `BKE_fcurve_bezt_binarysearch_index_ex`: (index, replace).
pub fn binarysearch_index(array: &[BezTriple], frame: f32, threshold: f32) -> (usize, bool) {
    let arraylen = array.len() as i32;
    if arraylen <= 0 {
        return (0, false);
    }
    let framenum = array[0].vec[1][0];
    if is_eqt(frame, framenum, threshold) {
        return (0, true);
    }
    if frame < framenum {
        return (0, false);
    }
    let framenum = array[(arraylen - 1) as usize].vec[1][0];
    if is_eqt(frame, framenum, threshold) {
        return ((arraylen - 1) as usize, true);
    }
    if frame > framenum {
        return (arraylen as usize, false);
    }
    let (mut start, mut end) = (0i32, arraylen);
    while start <= end {
        let mid = start + ((end - start) / 2);
        let midfra = array[mid as usize].vec[1][0];
        if is_eqt(frame, midfra, threshold) {
            return (mid as usize, true);
        }
        if frame > midfra {
            start = mid + 1;
        } else {
            end = mid - 1;
        }
    }
    (start as usize, false)
}

/// `compare_ff_relative`.
fn compare_ff_relative(a: f32, b: f32, max_diff: f32, max_ulps: i32) -> bool {
    if (a - b).abs() <= max_diff {
        return true;
    }
    let (ia, ib) = (a.to_bits() as i32, b.to_bits() as i32);
    if (ia < 0) != (ib < 0) {
        return false;
    }
    (ia.wrapping_sub(ib)).unsigned_abs() <= max_ulps as u32
}

// ------------------------------------------------------------------------------------------------
// Evaluation (fcurve.cc)
// ------------------------------------------------------------------------------------------------

fn eval_keyframes(fcu: &FCurve, bezts: &[BezTriple], evaltime: f32) -> f32 {
    if evaltime <= bezts[0].vec[1][0] {
        return eval_extrapolate(fcu, bezts, evaltime, 0, 1);
    }
    let last = bezts.len() - 1;
    if bezts[last].vec[1][0] <= evaltime {
        return eval_extrapolate(fcu, bezts, evaltime, last, -1);
    }
    eval_interpolate(fcu, bezts, evaltime)
}

fn eval_extrapolate(fcu: &FCurve, bezts: &[BezTriple], evaltime: f32, endpoint: usize, dir: isize) -> f32 {
    let e = &bezts[endpoint];
    if e.ipo == ipo::CONST || fcu.extend == EXTRAPOLATE_CONSTANT || fcu.flag & flag::DISCRETE_VALUES != 0 {
        return e.vec[1][1];
    }
    if e.ipo == ipo::LIN {
        if bezts.len() == 1 {
            return e.vec[1][1];
        }
        let n = &bezts[(endpoint as isize + dir) as usize];
        let dx = e.vec[1][0] - evaltime;
        let mut fac = n.vec[1][0] - e.vec[1][0];
        if fac == 0.0 {
            return e.vec[1][1];
        }
        fac = (n.vec[1][1] - e.vec[1][1]) / fac;
        return e.vec[1][1] - (fac * dx);
    }
    let handle = if dir > 0 { 0 } else { 2 };
    let dx = e.vec[1][0] - evaltime;
    let mut fac = e.vec[1][0] - e.vec[handle][0];
    if fac == 0.0 {
        return e.vec[1][1];
    }
    fac = (e.vec[1][1] - e.vec[handle][1]) / fac;
    e.vec[1][1] - (fac * dx)
}

fn eval_interpolate(fcu: &FCurve, bezts: &[BezTriple], evaltime: f32) -> f32 {
    let eps = 1.0e-8f32;
    let (a, exact) = binarysearch_index(bezts, evaltime, 0.0001);
    let bezt = &bezts[a];
    if exact {
        return bezt.vec[1][1];
    }
    let prevbezt = if a > 0 { &bezts[a - 1] } else { bezt };
    if (bezt.vec[1][0] - evaltime).abs() < eps {
        return bezt.vec[1][1];
    }
    if evaltime < prevbezt.vec[1][0] || bezt.vec[1][0] < evaltime {
        return 0.0;
    }
    let begin = prevbezt.vec[1][1];
    let change = bezt.vec[1][1] - prevbezt.vec[1][1];
    let duration = bezt.vec[1][0] - prevbezt.vec[1][0];
    let time = evaltime - prevbezt.vec[1][0];
    let amplitude = prevbezt.amplitude;
    let period = prevbezt.period;

    if prevbezt.ipo == ipo::CONST || fcu.flag & flag::DISCRETE_VALUES != 0 || duration == 0.0 {
        return prevbezt.vec[1][1];
    }
    let ez = prevbezt.easing;
    match prevbezt.ipo {
        ipo::BEZ => {
            let v1 = [prevbezt.vec[1][0], prevbezt.vec[1][1]];
            let mut v2 = [prevbezt.vec[2][0], prevbezt.vec[2][1]];
            let mut v3 = [bezt.vec[0][0], bezt.vec[0][1]];
            let v4 = [bezt.vec[1][0], bezt.vec[1][1]];
            if (v1[1] - v4[1]).abs() < f32::EPSILON && (v2[1] - v3[1]).abs() < f32::EPSILON && (v3[1] - v4[1]).abs() < f32::EPSILON {
                return v1[1];
            }
            correct_bezpart(v1, &mut v2, &mut v3, v4);
            let mut opl = [0.0f32; 32];
            if findzero(evaltime, v1[0], v2[0], v3[0], v4[0], &mut opl) == 0 {
                return 0.0;
            }
            berekeny(v1[1], v2[1], v3[1], v4[1], &mut opl, 1);
            opl[0]
        }
        ipo::LIN => linear_ease(time, begin, change, duration),
        ipo::BACK => {
            let b = prevbezt.back;
            match ez {
                easing::IN => back_ease_in(time, begin, change, duration, b),
                easing::IN_OUT => back_ease_in_out(time, begin, change, duration, b),
                _ => back_ease_out(time, begin, change, duration, b),
            }
        }
        ipo::BOUNCE => match ez {
            easing::IN => bounce_ease_in(time, begin, change, duration),
            easing::IN_OUT => bounce_ease_in_out(time, begin, change, duration),
            _ => bounce_ease_out(time, begin, change, duration),
        },
        ipo::CIRC => match ez {
            easing::OUT => circ_ease_out(time, begin, change, duration),
            easing::IN_OUT => circ_ease_in_out(time, begin, change, duration),
            _ => circ_ease_in(time, begin, change, duration),
        },
        ipo::CUBIC => match ez {
            easing::OUT => cubic_ease_out(time, begin, change, duration),
            easing::IN_OUT => cubic_ease_in_out(time, begin, change, duration),
            _ => cubic_ease_in(time, begin, change, duration),
        },
        ipo::ELASTIC => match ez {
            easing::IN => elastic_ease_in(time, begin, change, duration, amplitude, period),
            easing::IN_OUT => elastic_ease_in_out(time, begin, change, duration, amplitude, period),
            _ => elastic_ease_out(time, begin, change, duration, amplitude, period),
        },
        ipo::EXPO => match ez {
            easing::OUT => expo_ease_out(time, begin, change, duration),
            easing::IN_OUT => expo_ease_in_out(time, begin, change, duration),
            _ => expo_ease_in(time, begin, change, duration),
        },
        ipo::QUAD => match ez {
            easing::OUT => quad_ease_out(time, begin, change, duration),
            easing::IN_OUT => quad_ease_in_out(time, begin, change, duration),
            _ => quad_ease_in(time, begin, change, duration),
        },
        ipo::QUART => match ez {
            easing::OUT => quart_ease_out(time, begin, change, duration),
            easing::IN_OUT => quart_ease_in_out(time, begin, change, duration),
            _ => quart_ease_in(time, begin, change, duration),
        },
        ipo::QUINT => match ez {
            easing::OUT => quint_ease_out(time, begin, change, duration),
            easing::IN_OUT => quint_ease_in_out(time, begin, change, duration),
            _ => quint_ease_in(time, begin, change, duration),
        },
        ipo::SINE => match ez {
            easing::OUT => sine_ease_out(time, begin, change, duration),
            easing::IN_OUT => sine_ease_in_out(time, begin, change, duration),
            _ => sine_ease_in(time, begin, change, duration),
        },
        _ => prevbezt.vec[1][1],
    }
}

fn eval_samples(fpts: &[[f32; 2]], evaltime: f32) -> f32 {
    let prev = fpts[0];
    let last = fpts[fpts.len() - 1];
    if prev[0] >= evaltime {
        prev[1]
    } else if last[0] <= evaltime {
        last[1]
    } else {
        let t = (evaltime - evaltime.floor()).abs();
        let idx = (evaltime as i32 - prev[0] as i32) as usize;
        let fpt = fpts[idx];
        if t != 0.0 && t < 1.0 {
            // interpf(target, origin, t) = (t * target) + ((1 - t) * origin)
            let tt = 1.0 - t;
            tt * fpt[1] + (1.0 - tt) * fpts[idx + 1][1]
        } else {
            fpt[1]
        }
    }
}

/// `BKE_fcurve_correct_bezpart`.
pub fn correct_bezpart(v1: [f32; 2], v2: &mut [f32; 2], v3: &mut [f32; 2], v4: [f32; 2]) {
    let h1 = [v1[0] - v2[0], v1[1] - v2[1]];
    let h2 = [v4[0] - v3[0], v4[1] - v3[1]];
    let len = v4[0] - v1[0];
    let len1 = h1[0].abs();
    let len2 = h2[0].abs();
    if (len1 + len2) == 0.0 {
        return;
    }
    if len1 > len {
        let fac = len / len1;
        v2[0] = v1[0] - fac * h1[0];
        v2[1] = v1[1] - fac * h1[1];
    }
    if len2 > len {
        let fac = len / len2;
        v3[0] = v4[0] - fac * h2[0];
        v3[1] = v4[1] - fac * h2[1];
    }
}

const SMALL: f64 = -1.0e-10;

fn sqrt3d(d: f64) -> f64 {
    if d == 0.0 {
        0.0
    } else if d < 0.0 {
        -((-d).ln() / 3.0).exp()
    } else {
        (d.ln() / 3.0).exp()
    }
}

#[inline]
fn in01(x: f32) -> bool {
    x >= SMALL as f32 && x <= 1.000001f32
}

/// `solve_cubic`: roots of c0 + c1 x + c2 x^2 + c3 x^3 in [SMALL, 1.000001].
fn solve_cubic(c0: f64, c1: f64, c2: f64, c3: f64, o: &mut [f32]) -> usize {
    let mut nr = 0usize;
    if c3 != 0.0 {
        let mut a = c2 / c3;
        let b = c1 / c3;
        let c = c0 / c3;
        a /= 3.0;
        let mut p = b / 3.0 - a * a;
        let mut q = (2.0 * a * a * a - a * b + c) / 2.0;
        let d = q * q + p * p * p;
        if d > 0.0 {
            let t = d.sqrt();
            o[0] = (sqrt3d(-q + t) + sqrt3d(-q - t) - a) as f32;
            return if in01(o[0]) { 1 } else { 0 };
        }
        if d == 0.0 {
            let t = sqrt3d(-q);
            o[0] = (2.0 * t - a) as f32;
            if in01(o[0]) {
                nr += 1;
            }
            o[nr] = (-t - a) as f32;
            return if in01(o[nr]) { nr + 1 } else { nr };
        }
        let phi = (-q / (-(p * p * p)).sqrt()).acos();
        let t = (-p).sqrt();
        p = (phi / 3.0).cos();
        q = (3.0 - 3.0 * p * p).sqrt();
        o[0] = (2.0 * t * p - a) as f32;
        if in01(o[0]) {
            nr += 1;
        }
        o[nr] = (-t * (p + q) - a) as f32;
        if in01(o[nr]) {
            nr += 1;
        }
        o[nr] = (-t * (p - q) - a) as f32;
        return if in01(o[nr]) { nr + 1 } else { nr };
    }
    let a = c2;
    let b = c1;
    let c = c0;
    if a != 0.0 {
        let mut p = b * b - 4.0 * a * c;
        if p > 0.0 {
            p = p.sqrt();
            o[0] = ((-b - p) / (2.0 * a)) as f32;
            if in01(o[0]) {
                nr += 1;
            }
            o[nr] = ((-b + p) / (2.0 * a)) as f32;
            return if in01(o[nr]) { nr + 1 } else { nr };
        }
        if p == 0.0 {
            o[0] = (-b / (2.0 * a)) as f32;
            if in01(o[0]) {
                return 1;
            }
        }
        return 0;
    }
    if b != 0.0 {
        o[0] = (-c / b) as f32;
        return if in01(o[0]) { 1 } else { 0 };
    }
    if c == 0.0 {
        o[0] = 0.0;
        return 1;
    }
    0
}

/// `findzero`.
fn findzero(x: f32, q0: f32, q1: f32, q2: f32, q3: f32, o: &mut [f32]) -> usize {
    let c0 = (q0 - x) as f64;
    let c1 = (3.0f32 * (q1 - q0)) as f64;
    let c2 = (3.0f32 * (q0 - 2.0f32 * q1 + q2)) as f64;
    let c3 = (q3 - q0 + 3.0f32 * (q1 - q2)) as f64;
    solve_cubic(c0, c1, c2, c3, o)
}

/// `berekeny`.
fn berekeny(f1: f32, f2: f32, f3: f32, f4: f32, o: &mut [f32], b: usize) {
    let c0 = f1;
    let c1 = 3.0f32 * (f2 - f1);
    let c2 = 3.0f32 * (f1 - 2.0f32 * f2 + f3);
    let c3 = f4 - f1 + 3.0f32 * (f2 - f3);
    for v in o.iter_mut().take(b) {
        let t = *v;
        *v = c0 + t * c1 + t * t * c2 + t * t * t * c3;
    }
}

// ------------------------------------------------------------------------------------------------
// Easing (blenlib easing.cc, USE_ELASTIC_BLEND)
// ------------------------------------------------------------------------------------------------

const PI_F: f32 = std::f32::consts::PI;
const PI_2_F: f32 = std::f32::consts::FRAC_PI_2;

pub fn back_ease_in(mut time: f32, begin: f32, change: f32, duration: f32, overshoot: f32) -> f32 {
    time /= duration;
    change * time * time * ((overshoot + 1.0) * time - overshoot) + begin
}
pub fn back_ease_out(mut time: f32, begin: f32, change: f32, duration: f32, overshoot: f32) -> f32 {
    time = time / duration - 1.0;
    change * (time * time * ((overshoot + 1.0) * time + overshoot) + 1.0) + begin
}
pub fn back_ease_in_out(mut time: f32, begin: f32, change: f32, duration: f32, mut overshoot: f32) -> f32 {
    overshoot *= 1.525f32;
    time /= duration / 2.0;
    if time < 1.0 {
        return change / 2.0 * (time * time * ((overshoot + 1.0) * time - overshoot)) + begin;
    }
    time -= 2.0;
    change / 2.0 * (time * time * ((overshoot + 1.0) * time + overshoot) + 2.0) + begin
}
pub fn bounce_ease_out(mut time: f32, begin: f32, change: f32, duration: f32) -> f32 {
    time /= duration;
    if time < (1.0f32 / 2.75f32) {
        return change * (7.5625f32 * time * time) + begin;
    }
    if time < (2.0f32 / 2.75f32) {
        time -= 1.5f32 / 2.75f32;
        return change * ((7.5625f32 * time) * time + 0.75f32) + begin;
    }
    if time < (2.5f32 / 2.75f32) {
        time -= 2.25f32 / 2.75f32;
        return change * ((7.5625f32 * time) * time + 0.9375f32) + begin;
    }
    time -= 2.625f32 / 2.75f32;
    change * ((7.5625f32 * time) * time + 0.984375f32) + begin
}
pub fn bounce_ease_in(time: f32, begin: f32, change: f32, duration: f32) -> f32 {
    change - bounce_ease_out(duration - time, 0.0, change, duration) + begin
}
pub fn bounce_ease_in_out(time: f32, begin: f32, change: f32, duration: f32) -> f32 {
    if time < duration / 2.0 {
        return bounce_ease_in(time * 2.0, 0.0, change, duration) * 0.5 + begin;
    }
    bounce_ease_out(time * 2.0 - duration, 0.0, change, duration) * 0.5 + change * 0.5 + begin
}
pub fn circ_ease_in(mut time: f32, begin: f32, change: f32, duration: f32) -> f32 {
    time /= duration;
    -change * ((1.0 - time * time).sqrt() - 1.0) + begin
}
pub fn circ_ease_out(mut time: f32, begin: f32, change: f32, duration: f32) -> f32 {
    time = time / duration - 1.0;
    change * (1.0 - time * time).sqrt() + begin
}
pub fn circ_ease_in_out(mut time: f32, begin: f32, change: f32, duration: f32) -> f32 {
    time /= duration / 2.0;
    if time < 1.0 {
        return -change / 2.0 * ((1.0 - time * time).sqrt() - 1.0) + begin;
    }
    time -= 2.0;
    change / 2.0 * ((1.0 - time * time).sqrt() + 1.0) + begin
}
pub fn cubic_ease_in(mut time: f32, begin: f32, change: f32, duration: f32) -> f32 {
    time /= duration;
    change * time * time * time + begin
}
pub fn cubic_ease_out(mut time: f32, begin: f32, change: f32, duration: f32) -> f32 {
    time = time / duration - 1.0;
    change * (time * time * time + 1.0) + begin
}
pub fn cubic_ease_in_out(mut time: f32, begin: f32, change: f32, duration: f32) -> f32 {
    time /= duration / 2.0;
    if time < 1.0 {
        return change / 2.0 * time * time * time + begin;
    }
    time -= 2.0;
    change / 2.0 * (time * time * time + 2.0) + begin
}

fn elastic_blend(time: f32, change: f32, duration: f32, amplitude: f32, s: f32, mut f: f32) -> f32 {
    if change != 0.0 {
        let t = s.abs();
        if amplitude != 0.0 {
            f *= amplitude / change.abs();
        } else {
            f = 0.0;
        }
        if (time * duration).abs() < t {
            let l = (time * duration).abs() / t;
            f = (f * l) + (1.0 - l);
        }
    }
    f
}

const TWO_PI_F: f32 = 2.0 * PI_F;

pub fn elastic_ease_in(mut time: f32, begin: f32, change: f32, duration: f32, mut amplitude: f32, mut period: f32) -> f32 {
    let s;
    let mut f = 1.0f32;
    if time == 0.0 {
        return begin;
    }
    time /= duration;
    if time == 1.0 {
        return begin + change;
    }
    time -= 1.0;
    if period == 0.0 {
        period = duration * 0.3;
    }
    if amplitude == 0.0 || amplitude < change.abs() {
        s = period / 4.0;
        f = elastic_blend(time, change, duration, amplitude, s, f);
        amplitude = change;
    } else {
        s = period / TWO_PI_F * (change / amplitude).asin();
    }
    (-f * (amplitude * 2.0f32.powf(10.0 * time) * ((time * duration - s) * TWO_PI_F / period).sin())) + begin
}
pub fn elastic_ease_out(mut time: f32, begin: f32, change: f32, duration: f32, mut amplitude: f32, mut period: f32) -> f32 {
    let s;
    let mut f = 1.0f32;
    if time == 0.0 {
        return begin;
    }
    time /= duration;
    if time == 1.0 {
        return begin + change;
    }
    time = -time;
    if period == 0.0 {
        period = duration * 0.3;
    }
    if amplitude == 0.0 || amplitude < change.abs() {
        s = period / 4.0;
        f = elastic_blend(time, change, duration, amplitude, s, f);
        amplitude = change;
    } else {
        s = period / TWO_PI_F * (change / amplitude).asin();
    }
    (f * (amplitude * 2.0f32.powf(10.0 * time) * ((time * duration - s) * TWO_PI_F / period).sin())) + change + begin
}
pub fn elastic_ease_in_out(mut time: f32, begin: f32, change: f32, duration: f32, mut amplitude: f32, mut period: f32) -> f32 {
    let s;
    let mut f = 1.0f32;
    if time == 0.0 {
        return begin;
    }
    time /= duration / 2.0;
    if time == 2.0 {
        return begin + change;
    }
    time -= 1.0;
    if period == 0.0 {
        period = duration * (0.3f32 * 1.5f32);
    }
    if amplitude == 0.0 || amplitude < change.abs() {
        s = period / 4.0;
        f = elastic_blend(time, change, duration, amplitude, s, f);
        amplitude = change;
    } else {
        s = period / TWO_PI_F * (change / amplitude).asin();
    }
    if time < 0.0 {
        f *= -0.5;
        return (f * (amplitude * 2.0f32.powf(10.0 * time) * ((time * duration - s) * TWO_PI_F / period).sin())) + begin;
    }
    time = -time;
    f *= 0.5;
    (f * (amplitude * 2.0f32.powf(10.0 * time) * ((time * duration - s) * TWO_PI_F / period).sin())) + change + begin
}

const POW_MIN: f32 = 0.0009765625;
const POW_SCALE: f32 = 1.0 / (1.0 - 0.0009765625);

pub fn expo_ease_in(time: f32, begin: f32, change: f32, duration: f32) -> f32 {
    if time == 0.0 {
        return begin;
    }
    change * (2.0f32.powf(10.0 * (time / duration - 1.0)) - POW_MIN) * POW_SCALE + begin
}
pub fn expo_ease_out(time: f32, begin: f32, change: f32, duration: f32) -> f32 {
    if time == 0.0 {
        return begin;
    }
    change * (1.0 - (2.0f32.powf(-10.0 * time / duration) - POW_MIN) * POW_SCALE) + begin
}
pub fn expo_ease_in_out(time: f32, begin: f32, change: f32, duration: f32) -> f32 {
    let duration_half = duration / 2.0;
    let change_half = change / 2.0;
    if time <= duration_half {
        return expo_ease_in(time, begin, change_half, duration_half);
    }
    expo_ease_out(time - duration_half, begin + change_half, change_half, duration_half)
}
pub fn linear_ease(time: f32, begin: f32, change: f32, duration: f32) -> f32 {
    change * time / duration + begin
}
pub fn quad_ease_in(mut time: f32, begin: f32, change: f32, duration: f32) -> f32 {
    time /= duration;
    change * time * time + begin
}
pub fn quad_ease_out(mut time: f32, begin: f32, change: f32, duration: f32) -> f32 {
    time /= duration;
    -change * time * (time - 2.0) + begin
}
pub fn quad_ease_in_out(mut time: f32, begin: f32, change: f32, duration: f32) -> f32 {
    time /= duration / 2.0;
    if time < 1.0 {
        return change / 2.0 * time * time + begin;
    }
    time -= 1.0;
    -change / 2.0 * (time * (time - 2.0) - 1.0) + begin
}
pub fn quart_ease_in(mut time: f32, begin: f32, change: f32, duration: f32) -> f32 {
    time /= duration;
    change * time * time * time * time + begin
}
pub fn quart_ease_out(mut time: f32, begin: f32, change: f32, duration: f32) -> f32 {
    time = time / duration - 1.0;
    -change * (time * time * time * time - 1.0) + begin
}
pub fn quart_ease_in_out(mut time: f32, begin: f32, change: f32, duration: f32) -> f32 {
    time /= duration / 2.0;
    if time < 1.0 {
        return change / 2.0 * time * time * time * time + begin;
    }
    time -= 2.0;
    -change / 2.0 * (time * time * time * time - 2.0) + begin
}
pub fn quint_ease_in(mut time: f32, begin: f32, change: f32, duration: f32) -> f32 {
    time /= duration;
    change * time * time * time * time * time + begin
}
pub fn quint_ease_out(mut time: f32, begin: f32, change: f32, duration: f32) -> f32 {
    time = time / duration - 1.0;
    change * (time * time * time * time * time + 1.0) + begin
}
pub fn quint_ease_in_out(mut time: f32, begin: f32, change: f32, duration: f32) -> f32 {
    time /= duration / 2.0;
    if time < 1.0 {
        return change / 2.0 * time * time * time * time * time + begin;
    }
    time -= 2.0;
    change / 2.0 * (time * time * time * time * time + 2.0) + begin
}
pub fn sine_ease_in(time: f32, begin: f32, change: f32, duration: f32) -> f32 {
    -change * (time / duration * PI_2_F).cos() + change + begin
}
pub fn sine_ease_out(time: f32, begin: f32, change: f32, duration: f32) -> f32 {
    change * (time / duration * PI_2_F).sin() + begin
}
pub fn sine_ease_in_out(time: f32, begin: f32, change: f32, duration: f32) -> f32 {
    -change / 2.0 * ((PI_F * time / duration).cos() - 1.0) + begin
}

// ------------------------------------------------------------------------------------------------
// Handles (fcurve.cc BKE_fcurve_handles_recalc_ex, curve.cc calchandleNurb_intern and the smooth
// solver)
// ------------------------------------------------------------------------------------------------

fn increment_ulp(v: f32) -> f32 {
    if !v.is_finite() {
        return v;
    }
    if v > 0.0 {
        f32::from_bits(v.to_bits() + 1)
    } else if v < -0.0 {
        f32::from_bits(v.to_bits() - 1)
    } else {
        f32::from_bits(0x0000_0001)
    }
}

fn decrement_ulp(v: f32) -> f32 {
    if !v.is_finite() {
        return v;
    }
    if v > 0.0 {
        f32::from_bits(v.to_bits() - 1)
    } else if v < -0.0 {
        f32::from_bits(v.to_bits() + 1)
    } else {
        f32::from_bits(0x8000_0001)
    }
}

#[inline]
fn len_v3(v: [f32; 3]) -> f32 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}
#[inline]
fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
#[inline]
fn madd3(a: [f32; 3], b: [f32; 3], f: f32) -> [f32; 3] {
    [a[0] + b[0] * f, a[1] + b[1] * f, a[2] + b[2] * f]
}

fn handles_recalc(fcu: &mut FCurve, sel_left: bool) {
    let n = fcu.bezt.len();
    if n < 2 {
        return;
    }
    // No cycles modifier: `cycle` is false.
    for i in 0..n {
        let prev = if i > 0 { Some(fcu.bezt[i - 1]) } else { None };
        let next = if i + 1 < n { Some(fcu.bezt[i + 1]) } else { None };
        let b = &mut fcu.bezt[i];
        let threshold = 0.001f32;
        let lim = decrement_ulp(b.vec[1][0] - threshold);
        if b.vec[0][0] > lim {
            b.vec[0][0] = lim;
        }
        let lim = increment_ulp(b.vec[1][0] + threshold);
        if b.vec[2][0] < lim {
            b.vec[2][0] = lim;
        }
        calchandle_fcurve(b, prev.as_ref(), next.as_ref(), sel_left, fcu.auto_smoothing);
        if b.is_autoh() && (i == 0 || i == n - 1) && fcu.extend == EXTRAPOLATE_CONSTANT {
            b.vec[0][1] = b.vec[1][1];
            b.vec[2][1] = b.vec[1][1];
            b.auto_handle_type = HD_AUTOTYPE_LOCKED_FINAL;
        }
        if let Some(p) = prev {
            if p.vec[1][0] >= fcu.bezt[i].vec[1][0] {
                fcu.bezt[i - 1].auto_handle_type = HD_AUTOTYPE_LOCKED_FINAL;
                fcu.bezt[i].auto_handle_type = HD_AUTOTYPE_LOCKED_FINAL;
            }
        }
    }
    if fcu.auto_smoothing != SMOOTH_NONE {
        handle_smooth_fcurve(&mut fcu.bezt);
    }
}

/// `calchandleNurb_intern` with `is_fcurve = true`, `skip_align = false`. `sel_left` is
/// `bezt->f1 & handle_sel_flag`.
fn calchandle_fcurve(bezt: &mut BezTriple, prev: Option<&BezTriple>, next: Option<&BezTriple>, sel_left: bool, smoothing: u8) {
    let eps = 1e-5f32;
    bezt.auto_handle_type = HD_AUTOTYPE_NORMAL;
    if bezt.h1 == 0 && bezt.h2 == 0 {
        return;
    }
    let p2 = bezt.vec[1];
    let mut pt = [0.0f32; 3];
    let p1 = match prev {
        None => {
            let p3 = next.unwrap().vec[1];
            pt = [2.0 * p2[0] - p3[0], 2.0 * p2[1] - p3[1], 2.0 * p2[2] - p3[2]];
            pt
        }
        Some(p) => p.vec[1],
    };
    let p3 = match next {
        None => {
            pt = [2.0 * p2[0] - p1[0], 2.0 * p2[1] - p1[1], 2.0 * p2[2] - p1[2]];
            pt
        }
        Some(nx) => nx.vec[1],
    };
    let _ = pt;
    let dvec_a = sub3(p2, p1);
    let dvec_b = sub3(p3, p2);
    let mut len_a = dvec_a[0];
    let mut len_b = dvec_b[0];
    if len_a == 0.0 {
        len_a = 1.0;
    }
    if len_b == 0.0 {
        len_b = 1.0;
    }
    let is_auto = |h: u8| h == hd::AUTO || h == hd::AUTO_ANIM;
    if is_auto(bezt.h1) || is_auto(bezt.h2) {
        let tvec = [
            dvec_b[0] / len_b + dvec_a[0] / len_a,
            dvec_b[1] / len_b + dvec_a[1] / len_a,
            dvec_b[2] / len_b + dvec_a[2] / len_a,
        ];
        let mut len = if smoothing != SMOOTH_NONE { 6.0f32 / 2.5614f32 } else { tvec[0] };
        len *= 2.5614f32;
        if len != 0.0 {
            let mut leftviolate = false;
            let mut rightviolate = false;
            if smoothing == SMOOTH_NONE {
                len_a = len_a.min(5.0 * len_b);
                len_b = len_b.min(5.0 * len_a);
            }
            if is_auto(bezt.h1) {
                len_a /= len;
                bezt.vec[0] = madd3(p2, tvec, -len_a);
                if bezt.h1 == hd::AUTO_ANIM {
                    if let (Some(prev), Some(next)) = (prev, next) {
                        let ydiff1 = prev.vec[1][1] - bezt.vec[1][1];
                        let ydiff2 = next.vec[1][1] - bezt.vec[1][1];
                        if (ydiff1 <= 0.0 && ydiff2 <= 0.0) || (ydiff1 >= 0.0 && ydiff2 >= 0.0) {
                            bezt.vec[0][1] = bezt.vec[1][1];
                            bezt.auto_handle_type = HD_AUTOTYPE_LOCKED_FINAL;
                        } else if ydiff1 <= 0.0 {
                            if prev.vec[1][1] > bezt.vec[0][1] {
                                bezt.vec[0][1] = prev.vec[1][1];
                                leftviolate = true;
                            }
                        } else if prev.vec[1][1] < bezt.vec[0][1] {
                            bezt.vec[0][1] = prev.vec[1][1];
                            leftviolate = true;
                        }
                    }
                }
            }
            if is_auto(bezt.h2) {
                len_b /= len;
                bezt.vec[2] = madd3(p2, tvec, len_b);
                if bezt.h2 == hd::AUTO_ANIM {
                    if let (Some(prev), Some(next)) = (prev, next) {
                        let ydiff1 = prev.vec[1][1] - bezt.vec[1][1];
                        let ydiff2 = next.vec[1][1] - bezt.vec[1][1];
                        if (ydiff1 <= 0.0 && ydiff2 <= 0.0) || (ydiff1 >= 0.0 && ydiff2 >= 0.0) {
                            bezt.vec[2][1] = bezt.vec[1][1];
                            bezt.auto_handle_type = HD_AUTOTYPE_LOCKED_FINAL;
                        } else if ydiff1 <= 0.0 {
                            if next.vec[1][1] < bezt.vec[2][1] {
                                bezt.vec[2][1] = next.vec[1][1];
                                rightviolate = true;
                            }
                        } else if next.vec[1][1] > bezt.vec[2][1] {
                            bezt.vec[2][1] = next.vec[1][1];
                            rightviolate = true;
                        }
                    }
                }
            }
            if leftviolate || rightviolate {
                let h1_x = bezt.vec[0][0] - p2[0];
                let h2_x = p2[0] - bezt.vec[2][0];
                if leftviolate {
                    bezt.vec[2][1] = p2[1] + ((p2[1] - bezt.vec[0][1]) / h1_x) * h2_x;
                } else {
                    bezt.vec[0][1] = p2[1] + ((p2[1] - bezt.vec[2][1]) / h2_x) * h1_x;
                }
            }
        }
    }
    if bezt.h1 == hd::VECT {
        bezt.vec[0] = madd3(p2, dvec_a, -1.0f32 / 3.0f32);
    }
    if bezt.h2 == hd::VECT {
        bezt.vec[2] = madd3(p2, dvec_b, 1.0f32 / 3.0f32);
    }
    let is_align = |h: u8| h == hd::ALIGN || h == hd::ALIGN_DOUBLESIDE;
    if bezt.h1 == hd::FREE || bezt.h2 == hd::FREE || (!is_align(bezt.h1) && !is_align(bezt.h2)) {
        return;
    }
    let mut len_a = len_v3(sub3(p2, bezt.vec[0]));
    let mut len_b = len_v3(sub3(p2, bezt.vec[2]));
    if len_a == 0.0 {
        len_a = 1.0;
    }
    if len_b == 0.0 {
        len_b = 1.0;
    }
    let len_ratio = len_a / len_b;
    let align_h2 = |b: &mut BezTriple| {
        if len_a > eps {
            let len = 1.0f32 / len_ratio;
            let h1 = b.vec[0];
            b.vec[2] = [p2[0] + len * (p2[0] - h1[0]), p2[1] + len * (p2[1] - h1[1]), p2[2] + len * (p2[2] - h1[2])];
        }
    };
    let align_h1 = |b: &mut BezTriple| {
        if len_b > eps {
            let len = len_ratio;
            let h2 = b.vec[2];
            b.vec[0] = [p2[0] + len * (p2[0] - h2[0]), p2[1] + len * (p2[1] - h2[1]), p2[2] + len * (p2[2] - h2[2])];
        }
    };
    if sel_left && bezt.select[0] {
        if is_align(bezt.h2) {
            align_h2(bezt);
        }
        if is_align(bezt.h1) {
            align_h1(bezt);
        }
    } else {
        if is_align(bezt.h1) {
            align_h1(bezt);
        }
        if is_align(bezt.h2) {
            align_h2(bezt);
        }
    }
}

fn is_free_auto_point(b: &BezTriple) -> bool {
    b.is_autoh() && b.auto_handle_type == HD_AUTOTYPE_NORMAL
}

/// `BKE_nurb_handle_smooth_fcurve` without cycles.
fn handle_smooth_fcurve(bezt: &mut [BezTriple]) {
    let total = bezt.len();
    let mut start = 0usize;
    let mut count = 1usize;
    for j in 1..total {
        if !is_free_auto_point(&bezt[j]) {
            handle_calc_smooth_fcurve(bezt, start, count + 1);
            start = j;
            count = 1;
        } else {
            count += 1;
        }
    }
    if count > 1 {
        handle_calc_smooth_fcurve(bezt, start, count);
    }
}

fn check_solve_end_handle(b: &BezTriple, htype: u8, end: bool) -> bool {
    htype == hd::VECT || (end && (htype == hd::AUTO || htype == hd::AUTO_ANIM) && b.auto_handle_type == HD_AUTOTYPE_NORMAL)
}

fn calc_handle_adj(hsize: &mut [f32; 2], dx: f32) -> f32 {
    let fac = dx / (hsize[0] + dx / 3.0);
    if fac < 1.0 {
        hsize[0] *= fac;
        hsize[1] *= fac;
    }
    1.0 - 3.0 * hsize[0] / dx
}

fn bezier_clamp(hmax: &mut [f32], hmin: &mut [f32], i: usize, dy: f32, no_reverse: bool, no_overshoot: bool) {
    if dy > 0.0 {
        if no_overshoot {
            hmax[i] = hmax[i].min(dy);
        }
        if no_reverse {
            hmin[i] = 0.0;
        }
    } else if dy < 0.0 {
        if no_reverse {
            hmax[i] = 0.0;
        }
        if no_overshoot {
            hmin[i] = hmin[i].max(dy);
        }
    } else if no_reverse || no_overshoot {
        hmax[i] = 0.0;
        hmin[i] = 0.0;
    }
}

fn output_handle(b: &mut BezTriple, right: bool, dy: f32, endpoint: bool) {
    let idx = if right { 2 } else { 0 };
    let mut newval = b.vec[idx];
    newval[1] = b.vec[1][1] + dy;
    let hr = if right { b.h2 } else { b.h1 };
    let hm = if right { b.h1 } else { b.h2 };
    if !matches!(hr, hd::AUTO | hd::AUTO_ANIM | hd::VECT) {
        return;
    }
    b.vec[idx] = newval;
    if matches!(hm, hd::ALIGN | hd::ALIGN_DOUBLESIDE) {
        let hlen = len_v3(sub3(b.vec[1], b.vec[2 - idx]));
        let h2len = len_v3(sub3(b.vec[1], b.vec[idx]));
        let tmp = sub3(b.vec[1], b.vec[idx]);
        b.vec[2 - idx] = madd3(b.vec[1], tmp, hlen / h2len);
    } else if endpoint && matches!(hm, hd::AUTO | hd::AUTO_ANIM | hd::VECT) {
        let tmp = sub3(b.vec[1], b.vec[idx]);
        b.vec[2 - idx] = [b.vec[1][0] + tmp[0], b.vec[1][1] + tmp[1], b.vec[1][2] + tmp[2]];
    }
}

/// `bezier_handle_calc_smooth_fcurve` with `cycle = false`.
fn handle_calc_smooth_fcurve(bezt: &mut [BezTriple], start: usize, count: usize) {
    let total = bezt.len();
    if count < 2 {
        return;
    }
    let first = start;
    let last = start + count - 1;
    let mut solve_first = check_solve_end_handle(&bezt[first], bezt[first].h2, start == 0);
    let mut solve_last = check_solve_end_handle(&bezt[last], bezt[last].h1, start + count == total);
    if count == 2 && solve_first == solve_last {
        return;
    }
    let _ = (&mut solve_first, &mut solve_last);
    let mut dx = vec![f32::NAN; count];
    let mut dy = vec![f32::NAN; count];
    let mut l = vec![0.0f32; count];
    let (mut a, mut b, mut c, mut d) = (vec![0.0f32; count], vec![0.0f32; count], vec![0.0f32; count], vec![0.0f32; count]);
    let mut h = vec![0.0f32; count];
    for i in 1..count {
        let j = start + i;
        dx[i] = bezt[j].vec[1][0] - bezt[j - 1].vec[1][0];
        dy[i] = bezt[j].vec[1][1] - bezt[j - 1].vec[1][1];
    }
    l[0] = 1.0;
    l[count - 1] = 1.0;
    for i in 1..count - 1 {
        l[i] = dx[i + 1] / dx[i];
    }
    let mut hmax = vec![f32::MAX; count];
    let mut hmin = vec![-f32::MAX; count];
    let mut clamped_cur = bezt[first].h1 == hd::AUTO_ANIM || bezt[first].h2 == hd::AUTO_ANIM;
    for i in 1..count {
        let j = start + i;
        let clamped_prev = clamped_cur;
        clamped_cur = bezt[j].h1 == hd::AUTO_ANIM || bezt[j].h2 == hd::AUTO_ANIM;
        bezier_clamp(&mut hmax, &mut hmin, i - 1, dy[i], clamped_prev, clamped_prev);
        bezier_clamp(&mut hmax, &mut hmin, i, dy[i] * l[i], clamped_cur, clamped_cur);
    }
    let mut first_handle_adj = 0.0f32;
    let mut last_handle_adj = 0.0f32;
    if !solve_first {
        let mut tmp = [bezt[first].vec[2][0] - bezt[first].vec[1][0], bezt[first].vec[2][1] - bezt[first].vec[1][1]];
        first_handle_adj = calc_handle_adj(&mut tmp, dx[1]);
        lock_unknown(&mut a, &mut b, &mut c, &mut d, 0, tmp[1]);
    } else {
        // bezier_eq_noaccel_right
        a[0] = 0.0;
        b[0] = 2.0;
        c[0] = 1.0 / l[1];
        d[0] = dy[1];
    }
    if !solve_last {
        let mut tmp = [bezt[last].vec[1][0] - bezt[last].vec[0][0], bezt[last].vec[1][1] - bezt[last].vec[0][1]];
        last_handle_adj = calc_handle_adj(&mut tmp, dx[count - 1]);
        lock_unknown(&mut a, &mut b, &mut c, &mut d, count - 1, tmp[1]);
    } else {
        // bezier_eq_noaccel_left
        let i = count - 1;
        a[i] = l[i] * l[i];
        b[i] = 2.0 * l[i];
        c[i] = 0.0;
        d[i] = dy[i] * l[i] * l[i];
    }
    for i in 1..count - 1 {
        // bezier_eq_continuous
        a[i] = l[i] * l[i];
        b[i] = 2.0 * (l[i] + 1.0);
        c[i] = 1.0 / l[i + 1];
        d[i] = dy[i] * l[i] * l[i] + dy[i + 1];
    }
    if count > 2 || solve_last {
        b[1] += l[1] * first_handle_adj;
    }
    if count > 2 || solve_first {
        b[count - 2] += last_handle_adj;
    }
    if tridiagonal_solve_with_limits(&mut a, &mut b, &mut c, &mut d, &mut h, &hmin, &hmax) {
        for i in 1..count - 1 {
            let j = start + i;
            let end = j == total - 1;
            output_handle(&mut bezt[j], false, -h[i] / l[i], end);
            output_handle(&mut bezt[j], true, h[i], end);
        }
        if solve_first {
            output_handle(&mut bezt[first], true, h[0], start == 0);
        }
        if solve_last {
            output_handle(&mut bezt[last], false, -h[count - 1] / l[count - 1], start + count == total);
        }
    }
}

fn lock_unknown(a: &mut [f32], b: &mut [f32], c: &mut [f32], d: &mut [f32], i: usize, value: f32) {
    a[i] = 0.0;
    c[i] = 0.0;
    b[i] = 1.0;
    d[i] = value;
}

fn tridiagonal_solve_with_limits(a: &mut [f32], b: &mut [f32], c: &mut [f32], d: &mut [f32], h: &mut [f32], hmin: &[f32], hmax: &[f32]) -> bool {
    let n = a.len();
    let (a0, b0, c0, d0) = (a.to_vec(), b.to_vec(), c.to_vec(), d.to_vec());
    let mut is_locked = vec![false; n];
    let mut num_unlocks = vec![0u8; n];
    loop {
        if !tridiagonal_solve_cyclic(a, b, c, d, h) {
            return false;
        }
        let mut all = false;
        let mut locked = false;
        let mut overshoot = false;
        let mut unlocked = false;
        loop {
            for i in 0..n {
                if h[i] >= hmin[i] && h[i] <= hmax[i] {
                    continue;
                }
                overshoot = true;
                let target = if h[i] > hmax[i] { hmax[i] } else { hmin[i] };
                if target != 0.0 || all {
                    is_locked[i] = true;
                    lock_unknown(a, b, c, d, i, target);
                    locked = true;
                }
            }
            all = true;
            if !(overshoot && !locked) {
                break;
            }
        }
        if !locked {
            for i in 0..n {
                if !is_locked[i] || num_unlocks[i] >= 2 {
                    continue;
                }
                let state = a0[i] * h[(i + n - 1) % n] + b0[i] * h[i] + c0[i] * h[(i + 1) % n] - d0[i];
                let relax = -state * b0[i];
                if (relax > 0.0 && h[i] < hmax[i]) || (relax < 0.0 && h[i] > hmin[i]) {
                    a[i] = a0[i];
                    b[i] = b0[i];
                    c[i] = c0[i];
                    d[i] = d0[i];
                    is_locked[i] = false;
                    num_unlocks[i] += 1;
                    unlocked = true;
                }
            }
        }
        if !(overshoot || unlocked) {
            break;
        }
    }
    true
}

/// `BLI_tridiagonal_solve`.
fn tridiagonal_solve(a: &[f32], b: &[f32], c: &[f32], d: &[f32], r_x: &mut [f32]) -> bool {
    let count = a.len();
    if count < 1 {
        return false;
    }
    let mut c1 = vec![0.0f64; count];
    let mut d1 = vec![0.0f64; count];
    let mut c_prev = c[0] as f64 / b[0] as f64;
    let mut d_prev = d[0] as f64 / b[0] as f64;
    c1[0] = c_prev;
    d1[0] = d_prev;
    for i in 1..count {
        let denum = b[i] as f64 - a[i] as f64 * c_prev;
        c_prev = c[i] as f64 / denum;
        d_prev = (d[i] as f64 - a[i] as f64 * d_prev) / denum;
        c1[i] = c_prev;
        d1[i] = d_prev;
    }
    let mut x_prev = d_prev;
    let mut i = count - 1;
    r_x[i] = x_prev as f32;
    while i > 0 {
        i -= 1;
        x_prev = d1[i] - c1[i] * x_prev;
        r_x[i] = x_prev as f32;
    }
    x_prev.is_finite()
}

/// `BLI_tridiagonal_solve_cyclic`.
fn tridiagonal_solve_cyclic(a: &[f32], b: &[f32], c: &[f32], d: &[f32], r_x: &mut [f32]) -> bool {
    let count = a.len();
    if count < 1 {
        return false;
    }
    if count == 1 {
        r_x[0] = d[0] / (a[0] + b[0] + c[0]);
        return r_x[0].is_finite();
    }
    if count == 2 {
        let a2 = [0.0, a[1] + c[1]];
        let c2 = [a[0] + c[0], 0.0];
        return tridiagonal_solve(&a2, b, &c2, d, r_x);
    }
    let a0 = a[0];
    let cn = c[count - 1];
    if a0 == 0.0 && cn == 0.0 {
        return tridiagonal_solve(a, b, c, d, r_x);
    }
    let mut b2 = b.to_vec();
    b2[0] -= a0;
    b2[count - 1] -= cn;
    let mut tmp = vec![0.0f32; count];
    tmp[0] = a0;
    tmp[count - 1] = cn;
    let tmp_in = tmp.clone();
    let success = tridiagonal_solve(a, &b2, c, &tmp_in, &mut tmp) && tridiagonal_solve(a, &b2, c, d, r_x);
    if success {
        let coeff = (r_x[0] + r_x[count - 1]) / (1.0 + tmp[0] + tmp[count - 1]);
        for i in 0..count {
            r_x[i] -= coeff * tmp[i];
        }
    }
    success
}

/// `subdivide_nonauto_handles` (animrig fcurve.cc).
fn subdivide_nonauto_handles(auto_smoothing: u8, bezt: &mut BezTriple, prev: &mut BezTriple, next: &mut BezTriple) {
    if prev.ipo != ipo::BEZ || bezt.ipo != ipo::BEZ {
        return;
    }
    let bezt_auto = bezt.is_autoh() || (bezt.h1 == hd::VECT && bezt.h2 == hd::VECT);
    let prev_auto = prev.is_autoh() || prev.h2 == hd::VECT;
    let next_auto = next.is_autoh() || next.h1 == hd::VECT;
    if bezt_auto && prev_auto && next_auto {
        return;
    }
    if !subdivide_handles(bezt, prev, next) {
        return;
    }
    if !bezt.is_autoh() {
        return;
    }
    if (prev_auto || next_auto) && auto_smoothing == SMOOTH_CONT_ACCEL {
        let hx = bezt.vec[1][0] - bezt.vec[0][0];
        let dx = bezt.vec[1][0] - prev.vec[1][0];
        if (hx - dx / 3.0).abs() < 0.001 {
            return;
        }
    }
    bezt.h1 = hd::ALIGN;
    bezt.h2 = hd::ALIGN;
}

/// `BKE_fcurve_bezt_subdivide_handles`.
fn subdivide_handles(bezt: &mut BezTriple, prev: &mut BezTriple, next: &mut BezTriple) -> bool {
    let pc = [prev.vec[1][0], prev.vec[1][1]];
    let nc = [next.vec[1][0], next.vec[1][1]];
    let new = [bezt.vec[1][0], bezt.vec[1][1]];
    if new[0] <= pc[0] || new[0] >= nc[0] {
        return false;
    }
    let mut phr = [prev.vec[2][0], prev.vec[2][1]];
    let mut nhl = [next.vec[0][0], next.vec[0][1]];
    correct_bezpart(pc, &mut phr, &mut nhl, nc);
    prev.vec[2][0] = phr[0];
    prev.vec[2][1] = phr[1];
    next.vec[0][0] = nhl[0];
    next.vec[0][1] = nhl[1];
    let mut roots = [0.0f32; 4];
    if findzero(new[0], pc[0], phr[0], nhl[0], nc[0], &mut roots) == 0 {
        return false;
    }
    let t = roots[0];
    if t <= 0.0 || t >= 1.0 {
        return false;
    }
    let interp = |a: [f32; 2], b: [f32; 2]| {
        let s = 1.0 - t;
        [s * a[0] + t * b[0], s * a[1] + t * b[1]]
    };
    let s10 = interp(pc, phr);
    let s11 = interp(phr, nhl);
    let s12 = interp(nhl, nc);
    let s20 = interp(s10, s11);
    let s21 = interp(s11, s12);
    let s3 = interp(s20, s21);
    prev.vec[2][0] = s10[0];
    prev.vec[2][1] = s10[1];
    next.vec[0][0] = s12[0];
    next.vec[0][1] = s12[1];
    let diff = [new[0] - s3[0], new[1] - s3[1]];
    bezt.vec[0][0] = s20[0] + diff[0];
    bezt.vec[0][1] = s20[1] + diff[1];
    bezt.vec[2][0] = s21[0] + diff[0];
    bezt.vec[2][1] = s21[1] + diff[1];
    true
}

pub fn register(_reg: &mut Registry) {}

#[cfg(test)]
mod tests {
    use super::*;

    fn lin(keys: &[(f32, f32)]) -> FCurve {
        let mut f = FCurve::new("location", 0);
        for &(x, y) in keys {
            let mut b = BezTriple::new_key(x, y, ipo::LIN, hd::AUTO_ANIM, 0, 0);
            b.select = [false; 3];
            f.bezt.push(b);
        }
        f
    }

    #[test]
    fn linear_and_constant_extrapolation() {
        let mut f = lin(&[(1.0, 0.0), (11.0, 10.0)]);
        assert_eq!(f.evaluate(6.0), 5.0);
        assert_eq!(f.evaluate(-5.0), 0.0);
        assert_eq!(f.evaluate(20.0), 10.0);
        f.extend = EXTRAPOLATE_LINEAR;
        assert_eq!(f.evaluate(21.0), 20.0);
    }

    #[test]
    fn bezier_insert_is_smooth() {
        let mut f = FCurve::new("location", 0);
        for (x, y) in [(1.0, 0.0), (10.0, 1.0), (20.0, 0.0)] {
            f.insert_vert(x, y, KeySettings::default(), InsertFlags::default());
        }
        // Auto-clamped handles at the extreme are flat.
        assert_eq!(f.bezt[1].vec[0][1], 1.0);
        assert_eq!(f.bezt[1].vec[2][1], 1.0);
        let v = f.evaluate(5.5);
        assert!(v > 0.0 && v < 1.0);
    }
}
