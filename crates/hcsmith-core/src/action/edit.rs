//! `action_edit`: the AnimAide key tools (ease, blend, scale and offset of keys).
//! Lane M5-C owns this file.
//!
//! A port of the AnimAide add-on (`curve_tools/ops.py`, `curve_tools/support.py`,
//! `utils/key.py`, `anim_offset/support.py`). AnimAide calculates in Python floats (f64) from the
//! float32 key values and writes `Keyframe.co_ui.y` (float32, the handles move with the key). Then
//! it calls `FCurve.update()`. This port does the same steps in the same order.
//!
//! Stable contract (the MotionBricks add-on uses it): [`Tool`], [`curve_tool`], [`OffsetMask`],
//! [`anim_offset`] and [`blend_offset`].

use super::fcurve::{self, BezTriple, FCurve};
use serde_json::{json, Value};

use super::gltf_anim;
use crate::ops::{opt, req, Ctx, OpSpec, PType, Registry};
use crate::{Error, Result};

/// The AnimAide curve tools (`ANIMAIDE_OT_*`, `tool_type`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Tool {
    /// `EASE_TO_EASE`: an S curve from the left to the right neighbour.
    EaseToEase,
    /// `EASE`: a C curve (ease in when factor > 0, ease out when factor < 0).
    Ease,
    /// `BLEND_EASE`: blend the keys to the ease curve.
    BlendEase,
    /// `BLEND_NEIGHBOR`: blend to the left (factor < 0) or right neighbour value.
    BlendNeighbor,
    /// `BLEND_DEFAULT`: blend to the default value of the property.
    BlendDefault { default: f64 },
    /// `BLEND_INFINITE`: blend to the slope of the left or right neighbours.
    BlendInfinite,
    /// `BLEND_FRAME`: blend to the curve value at the left or right reference frame.
    BlendFrame { left_frame: f32, right_frame: f32 },
    /// `BLEND_OFFSET`: move all keys by the gap to the left or right neighbour.
    BlendOffset,
    /// `TWEEN`: a linear value between the neighbours.
    Tween,
    /// `PUSH_PULL`: increase or decrease the difference to the linear curve.
    PushPull,
    /// `SCALE_LEFT`, `SCALE_RIGHT`, `SCALE_AVERAGE`: scale the values about the left neighbour,
    /// the right neighbour or the mean of the selected keys.
    ScaleLeft,
    ScaleRight,
    ScaleAverage,
}

impl Tool {
    /// The tool of an AnimAide `tool_type` name (`BLEND_DEFAULT` and `BLEND_FRAME` take their
    /// values from the arguments).
    pub fn from_name(name: &str, default: f64, left_frame: f32, right_frame: f32) -> Option<Tool> {
        Some(match name.to_ascii_uppercase().as_str() {
            "EASE_TO_EASE" => Tool::EaseToEase,
            "EASE" => Tool::Ease,
            "BLEND_EASE" => Tool::BlendEase,
            "BLEND_NEIGHBOR" => Tool::BlendNeighbor,
            "BLEND_DEFAULT" => Tool::BlendDefault { default },
            "BLEND_INFINITE" => Tool::BlendInfinite,
            "BLEND_FRAME" => Tool::BlendFrame { left_frame, right_frame },
            "BLEND_OFFSET" => Tool::BlendOffset,
            "TWEEN" => Tool::Tween,
            "PUSH_PULL" => Tool::PushPull,
            "SCALE_LEFT" => Tool::ScaleLeft,
            "SCALE_RIGHT" => Tool::ScaleRight,
            "SCALE_AVERAGE" => Tool::ScaleAverage,
            _ => return None,
        })
    }
}

/// `support.s_curve`.
pub fn s_curve(x: f64, slope: f64, width: f64, height: f64, xshift: f64, yshift: f64) -> f64 {
    let a = (x - xshift).powf(slope);
    let curve = height * (a / (a + (width - (x - xshift)).powf(slope))) + yshift;
    if x > xshift + width {
        height + yshift
    } else if x < xshift {
        yshift
    } else {
        curve
    }
}

/// `utils.clamp`.
fn clamp(v: f64, lo: f64, hi: f64) -> f64 {
    if v <= lo {
        lo
    } else if v >= hi {
        hi
    } else {
        v
    }
}

/// `rna_FKeyframe_ctrlpoint_ui_set` with a new y value (`k.co_ui.y = value`).
fn set_co_ui_y(b: &mut BezTriple, value: f64) {
    let v = value as f32;
    let dy = v - b.vec[1][1];
    b.vec[0][1] += dy;
    b.vec[1][1] = v;
    b.vec[2][1] += dy;
}

#[derive(Clone, Copy)]
struct Co {
    x: f64,
    y: f64,
}

fn co(b: &BezTriple) -> Co {
    Co { x: b.vec[1][0] as f64, y: b.vec[1][1] as f64 }
}

/// `utils.key.get_selected_neigbors` for a sorted selection: (left index, right index).
fn neighbours(n: usize, first: usize, last: usize) -> (usize, usize) {
    let l = if first == 0 { 0 } else { first - 1 };
    let r = if last == n - 1 { last } else { last + 1 };
    (l, r)
}

/// Run one AnimAide curve tool on the keys `selected` (key indices) of `fc`, like the operator in
/// `EXEC_DEFAULT` mode with these keys selected, then `FCurve.update()`. `factor` is the operator
/// property (stored as float32). `overshoot` gives the limits -2..2 (else -1..1).
pub fn curve_tool(fc: &mut FCurve, selected: &[usize], tool: Tool, factor: f64, overshoot: bool) -> Result<()> {
    let mut sel: Vec<usize> = selected.to_vec();
    sel.sort_unstable();
    sel.dedup();
    let n = fc.bezt.len();
    if sel.is_empty() || n == 0 {
        return Ok(());
    }
    if *sel.last().unwrap() >= n {
        return Err(Error::msg(format!("action_edit: key index {} out of range ({} keys)", sel.last().unwrap(), n)));
    }
    // `get_globals`: the original keys, the neighbours and the reference frames, before the edit.
    let factor = factor as f32 as f64;
    let (min_value, max_value) = if overshoot { (-2.0, 2.0) } else { (-1.0, 1.0) };
    let orig: Vec<Co> = fc.bezt.iter().map(co).collect();
    let (li, ri) = neighbours(n, sel[0], *sel.last().unwrap());
    let (left, right) = (orig[li], orig[ri]);
    let (lfi, _) = neighbours(n, li, li);
    let (_, rfi) = neighbours(n, ri, ri);
    let (left_far, right_far) = (orig[lfi], orig[rfi]);
    let refs = match tool {
        Tool::BlendFrame { left_frame, right_frame } => (fc.evaluate(left_frame) as f64, fc.evaluate(right_frame) as f64),
        _ => (0.0, 0.0),
    };
    let b = &mut fc.bezt;
    match tool {
        Tool::EaseToEase => {
            let local_y = right.y - left.y;
            let local_x = right.x - left.x;
            if local_x == 0.0 {
                return Ok(());
            }
            for &i in &sel {
                let x = co(&b[i]).x - left.x;
                let f = clamp(factor, min_value, max_value);
                let t = s_curve(x / local_x, 2.0, 1.0, 1.0, -f, 0.0);
                set_co_ui_y(&mut b[i], left.y + local_y * t);
            }
        }
        Tool::Ease => {
            let local_y = right.y - left.y;
            let local_x = right.x - left.x;
            let f = clamp(factor, min_value, max_value);
            let flipflop = f.abs();
            if local_x == 0.0 {
                return Ok(());
            }
            for &i in &sel {
                let x = co(&b[i]).x - left.x;
                let shift = if f > 0.0 { -1.0 } else { 0.0 };
                let slope = 1.0 + 5.0 * flipflop;
                let e = s_curve(x / local_x, slope, 2.0, 2.0, shift, shift);
                set_co_ui_y(&mut b[i], left.y + local_y * e);
            }
        }
        Tool::BlendEase => {
            let local_x = right.x - left.x;
            let f = clamp(factor, min_value, max_value);
            let flipflop = f.abs();
            if local_x == 0.0 {
                return Ok(());
            }
            for &i in &sel {
                let x = co(&b[i]).x - left.x;
                let shift = if f > 0.0 { -1.0 } else { 0.0 };
                let source = orig[i].y;
                let (delta, base) = if f > 0.0 { (right.y - source, source) } else { (source - left.y, left.y) };
                let e = s_curve(x / local_x, flipflop * 5.0, 2.0, 2.0, shift, shift);
                set_co_ui_y(&mut b[i], base + delta * e);
            }
        }
        Tool::BlendNeighbor => {
            let f = clamp(factor.abs(), 0.0, max_value);
            for &i in &sel {
                let delta = if factor < 0.0 { left.y - orig[i].y } else { right.y - orig[i].y };
                set_co_ui_y(&mut b[i], orig[i].y + delta * f);
            }
        }
        Tool::BlendDefault { default } => {
            let f = clamp(factor, min_value, max_value);
            for &i in &sel {
                set_co_ui_y(&mut b[i], default * f + orig[i].y * (1.0 - f));
            }
        }
        Tool::BlendInfinite => {
            let f = clamp(factor.abs(), min_value, max_value);
            // `left_far` / `right_far` exist when the neighbour exists (always for a selection).
            let (o, a) = if factor < 0.0 { (left_far.y - left.y, left_far.x - left.x) } else { (right_far.y - right.y, right_far.x - right.x) };
            for &i in &sel {
                let (new_a, refe) = if factor < 0.0 { (co(&b[i]).x - left.x, left.y) } else { (co(&b[i]).x - right.x, right.y) };
                let new_o = if a == 0.0 { 0.0 } else { new_a * o / a };
                let delta = refe + new_o - orig[i].y;
                set_co_ui_y(&mut b[i], orig[i].y + delta * f);
            }
        }
        Tool::BlendFrame { .. } => {
            let f = clamp(factor.abs(), 0.0, max_value);
            for &i in &sel {
                let delta = if factor < 0.0 { refs.0 - orig[i].y } else { refs.1 - orig[i].y };
                set_co_ui_y(&mut b[i], orig[i].y + delta * f);
            }
        }
        Tool::BlendOffset => {
            let f = clamp(factor, min_value, max_value);
            let (first, last) = (sel[0], *sel.last().unwrap());
            for &i in &sel {
                let delta = if f < 0.0 { orig[first].y - left.y } else { right.y - orig[last].y };
                set_co_ui_y(&mut b[i], orig[i].y + delta * f);
            }
        }
        Tool::Tween => {
            let f = clamp(factor, min_value, max_value);
            let local_y = right.y - left.y;
            let v = left.y + local_y * ((f + 1.0) / 2.0);
            for &i in &sel {
                set_co_ui_y(&mut b[i], v);
            }
        }
        Tool::PushPull => {
            let f = clamp(factor, min_value, max_value);
            let local_y = right.y - left.y;
            let local_x = right.x - left.x;
            for &i in &sel {
                let x = co(&b[i]).x - left.x;
                let lineal = left.y + local_y * (x / local_x);
                let delta = orig[i].y - lineal;
                set_co_ui_y(&mut b[i], lineal + delta * (f + 1.0));
            }
        }
        Tool::ScaleLeft | Tool::ScaleRight | Tool::ScaleAverage => {
            let f = clamp(factor, min_value, max_value);
            let pivot = match tool {
                Tool::ScaleLeft => left.y,
                Tool::ScaleRight => right.y,
                _ => sel.iter().fold(0.0, |s, &i| s + orig[i].y) / sel.len() as f64,
            };
            for &i in &sel {
                let delta = orig[i].y - pivot;
                set_co_ui_y(&mut b[i], orig[i].y + delta * f);
            }
        }
    }
    fc.update();
    Ok(())
}

/// The AnimOffset mask (`anim_offset/support.py`): full effect from `left_margin` to
/// `right_margin`, a blend to 0 at `left_blend` and `right_blend`. `interp` and `easing` are the
/// mask interpolation (AnimAide default `SINE`, `EASE_IN_OUT`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OffsetMask {
    pub left_blend: f32,
    pub left_margin: f32,
    pub right_margin: f32,
    pub right_blend: f32,
    pub interp: u8,
    pub easing: u8,
}

impl OffsetMask {
    pub fn new(left_blend: f32, left_margin: f32, right_margin: f32, right_blend: f32) -> OffsetMask {
        OffsetMask { left_blend, left_margin, right_margin, right_blend, interp: fcurve::ipo::SINE, easing: fcurve::easing::IN_OUT }
    }

    /// The mask F-curve (`utils.curve.new('Magnet', 4)`, `set_blend_values`, `mask_interpolation`).
    pub fn curve(&self) -> FCurve {
        let mut c = FCurve::new("Magnet", 0);
        for _ in 0..4 {
            c.bezt.push(BezTriple { select: [true; 3], ipo: fcurve::ipo::BEZ, h1: fcurve::hd::AUTO_ANIM, h2: fcurve::hd::AUTO_ANIM, ..Default::default() });
        }
        c.sort_time();
        c.handles_recalc();
        let pts = [(self.left_blend, 0.0), (self.left_margin, 1.0), (self.right_margin, 1.0), (self.right_blend, 0.0)];
        for (b, (x, y)) in c.bezt.iter_mut().zip(pts) {
            b.vec[1][0] = x;
            b.vec[1][1] = y;
        }
        let opposite = match self.easing {
            fcurve::easing::IN => fcurve::easing::OUT,
            fcurve::easing::OUT => fcurve::easing::IN,
            e => e,
        };
        c.bezt[0].ipo = self.interp;
        c.bezt[0].easing = self.easing;
        c.bezt[1].ipo = fcurve::ipo::LIN;
        c.bezt[1].easing = fcurve::easing::IN_OUT;
        c.bezt[2].ipo = self.interp;
        c.bezt[2].easing = opposite;
        c
    }

    /// The factor of a key at `frame` (`magnet`: 1 inside the margins, else the mask curve).
    pub fn factor(&self, curve: &FCurve, frame: f32) -> f64 {
        if self.left_margin <= frame && frame <= self.right_margin {
            1.0
        } else {
            curve.evaluate(frame) as f64
        }
    }
}

/// AnimOffset (`magnet`): add `delta` (times the mask factor) to all keys, then `FCurve.update()`.
/// Without a mask, all keys move by `delta`.
pub fn anim_offset(fc: &mut FCurve, delta: f64, mask: Option<&OffsetMask>) {
    let curve = mask.map(|m| m.curve());
    for k in 0..fc.bezt.len() {
        let x = fc.bezt[k].vec[1][0];
        let f = match (mask, &curve) {
            (Some(m), Some(c)) => m.factor(c, x),
            _ => 1.0,
        };
        let y = fc.bezt[k].vec[1][1] as f64;
        set_co_ui_y(&mut fc.bezt[k], y + delta * f);
    }
    fc.update();
}

/// AnimOffset with a target: the delta is `target - fc.evaluate(frame)` (`get_delta`), so that the
/// curve goes through `target` at `frame`. Returns the delta.
pub fn blend_offset(fc: &mut FCurve, frame: f32, target: f32, mask: Option<&OffsetMask>) -> f64 {
    let delta = target as f64 - fc.evaluate(frame) as f64;
    anim_offset(fc, delta, mask);
    delta
}

/// Simple glob: `*` matches any run of characters.
fn glob(pat: &str, s: &str) -> bool {
    let parts: Vec<&str> = pat.split('*').collect();
    if parts.len() == 1 {
        return pat == s;
    }
    let mut rest = s;
    for (i, p) in parts.iter().enumerate() {
        if i == 0 {
            match rest.strip_prefix(p) {
                Some(r) => rest = r,
                None => return false,
            }
        } else if i == parts.len() - 1 {
            return rest.ends_with(p);
        } else {
            match rest.find(p) {
                Some(at) => rest = &rest[at + p.len()..],
                None => return false,
            }
        }
    }
    true
}

/// Edit the F-curves of glTF animation `anim` like AnimAide in Blender (import, edit, export with
/// the exporter defaults), then put the result in place of the animation.
fn action_edit_op(ctx: &mut Ctx, a: &crate::ops::Args) -> Result<Value> {
    let anim = a.int("anim") as usize;
    let tool_name = a.str("tool").to_ascii_uppercase();
    let factor = a.opt_num("factor").unwrap_or(0.0);
    let range: Vec<f64> = a.raw("frames").as_array().map(|v| v.iter().filter_map(|x| x.as_f64()).collect()).unwrap_or_default();
    let filter = a.opt_str("channels").unwrap_or_else(|| "*".into());
    let fps = gltf_anim::scene_fps(&ctx.scene);
    let tg = gltf_anim::Targets::new(&ctx.scene);
    let names = gltf_anim::track_names(&ctx.scene);
    let name = names.get(anim).cloned().ok_or_else(|| Error::msg(format!("action_edit: animation {anim} does not exist")))?;
    let mut imp = gltf_anim::import_animation(&ctx.scene, &tg, anim, &name, fps)?;
    let mask = match a.raw("mask").as_array() {
        Some(m) if m.len() == 4 => {
            let v: Vec<f32> = m.iter().map(|x| x.as_f64().unwrap_or(0.0) as f32).collect();
            Some(OffsetMask::new(v[0], v[1], v[2], v[3]))
        }
        _ => None,
    };
    let refs: Vec<f64> = a.raw("target").as_array().map(|v| v.iter().filter_map(|x| x.as_f64()).collect()).unwrap_or_default();
    if tool_name != "OFFSET" && Tool::from_name(&tool_name, 0.0, 0.0, 0.0).is_none() {
        return Err(Error::msg(format!("action_edit: unknown tool '{tool_name}'")));
    }
    // AnimAide overshoot: the limits -2..2 when the factor is out of -1..1.
    let overshoot = factor.abs() > 1.0;
    let mut curves = 0usize;
    let mut keys = 0usize;
    for fc in imp.action.fcurves_all_mut() {
        let id = format!("{}[{}]", fc.data_path, fc.array_index);
        if !glob(&filter, &id) && !glob(&filter, &fc.data_path) {
            continue;
        }
        let sel: Vec<usize> = (0..fc.bezt.len()).filter(|&k| range.len() != 2 || (fc.bezt[k].vec[1][0] as f64 >= range[0] && fc.bezt[k].vec[1][0] as f64 <= range[1])).collect();
        if sel.is_empty() {
            continue;
        }
        // BLEND_DEFAULT: the RNA default of the property (`_rna_default`).
        let prop = fc.data_path.rsplit('.').next().unwrap_or("");
        let default = if prop == "scale" || (prop == "rotation_quaternion" && fc.array_index == 0) { 1.0 } else { 0.0 };
        let tool = Tool::from_name(&tool_name, default, refs.first().copied().unwrap_or(0.0) as f32, refs.get(1).copied().unwrap_or(0.0) as f32);
        match tool {
            Some(t) => curve_tool(fc, &sel, t, factor, overshoot)?,
            None => match (refs.first(), refs.get(1)) {
                (Some(&f), Some(&v)) => {
                    blend_offset(fc, f as f32, v as f32, mask.as_ref());
                }
                _ => anim_offset(fc, a.opt_num("delta").unwrap_or(0.0), mask.as_ref()),
            },
        }
        curves += 1;
        keys += sel.len();
    }
    let items: Vec<gltf_anim::ExportItem> = imp.slots.iter().map(|&(owner, slot)| gltf_anim::ExportItem { action: &imp.action, name: name.clone(), owner, slot, active: true }).collect();
    let st = gltf_anim::ExportSettings { fps, ..Default::default() };
    let anims = gltf_anim::export_items(&ctx.scene, &tg, &items, &st);
    let new = gltf_anim::write_animations(&mut ctx.scene, &anims, false);
    let doc = ctx.scene.doc_mut();
    let arr = doc["animations"].as_array_mut().ok_or_else(|| Error::msg("action_edit: no animations"))?;
    if let Some(&i) = new.first() {
        let v = arr.remove(i);
        arr[anim] = v;
    }
    Ok(json!({"animation": anim, "name": name, "curves": curves, "keys": keys}))
}

pub fn register(reg: &mut Registry) {
    reg.add(OpSpec {
        name: "action_edit",
        group: "rig",
        doc: "AnimAide key tools on an animation.",
        params: vec![
            req("tool", PType::Str, "ease_to_ease, ease, blend_{ease,neighbor,default,infinite,frame,offset}, tween, push_pull, scale_{left,right,average}, offset"),
            opt("anim", PType::Int, json!(0), ""),
            opt("factor", PType::Num, json!(0.0), "-1..1 (-2..2 overshoot)"),
            opt("frames", PType::Any, json!(null), "[first, last] keys; default: all"),
            opt("channels", PType::Str, json!("*"), "path glob"),
            opt("delta", PType::Num, json!(null), "offset: add"),
            opt("target", PType::Any, json!(null), "offset [frame, value] or blend_frame [l, r]"),
            opt("mask", PType::Any, json!(null), "offset mask [4 frames]"),
        ],
        run: std::sync::Arc::new(action_edit_op),
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn curve(pts: &[(f32, f32)]) -> FCurve {
        let mut c = FCurve::new("location", 0);
        for &(x, y) in pts {
            c.insert_vert(x, y, Default::default(), Default::default());
        }
        c
    }

    #[test]
    fn blend_neighbor_full_factor_reaches_neighbor() {
        let mut c = curve(&[(1.0, 0.0), (5.0, 2.0), (9.0, 4.0)]);
        curve_tool(&mut c, &[1], Tool::BlendNeighbor, 1.0, false).unwrap();
        assert_eq!(c.bezt[1].vec[1][1], 4.0);
        curve_tool(&mut c, &[1], Tool::BlendNeighbor, -1.0, false).unwrap();
        assert_eq!(c.bezt[1].vec[1][1], 0.0);
    }

    #[test]
    fn offset_mask_is_one_inside_and_zero_outside() {
        let m = OffsetMask::new(0.0, 4.0, 6.0, 10.0);
        let mut c = curve(&[(-2.0, 0.0), (2.0, 0.0), (5.0, 0.0), (8.0, 0.0), (12.0, 0.0)]);
        anim_offset(&mut c, 1.0, Some(&m));
        assert_eq!(c.bezt[0].vec[1][1], 0.0);
        assert_eq!(c.bezt[2].vec[1][1], 1.0);
        assert_eq!(c.bezt[4].vec[1][1], 0.0);
        assert!(c.bezt[1].vec[1][1] > 0.0 && c.bezt[1].vec[1][1] < 1.0);
    }
}
