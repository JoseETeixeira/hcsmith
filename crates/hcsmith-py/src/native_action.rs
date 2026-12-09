//! Native side of actions, F-curves, glTF animation and retarget (hcsmith-core
//! action/). Lane M5-C owns this file. The Python side is `_action.py`.
//!
//! `ActionData` holds one `hcsmith_core::action::Action`. The Python wrappers address the parts of
//! the action with index paths: layer `l`, strip `s`, channel bag `b`, F-curve `f`, key `k`.

use hcsmith_core::action::fcurve::{self, BezTriple, FCurve, InsertFlags, KeySettings};
use hcsmith_core::action::{edit, gltf_anim, Action, Channelbag, Layer, MixMode, Strip};
use crate::native_scene::SceneData;
use hcsmith_core::sidecar::Sidecar;
use pyo3::exceptions::{PyIndexError, PyKeyError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use std::path::Path;

fn rt<E: std::fmt::Display>(e: E) -> PyErr {
    PyRuntimeError::new_err(e.to_string())
}

fn idx_err(what: &str, i: usize, n: usize) -> PyErr {
    PyIndexError::new_err(format!("{what} index {i} out of range (size {n})"))
}

fn enum_err(what: &str, v: &str, names: &[&str]) -> PyErr {
    PyValueError::new_err(format!("{what}: enum {v:?} not found in ({})", names.iter().map(|n| format!("'{n}'")).collect::<Vec<_>>().join(", ")))
}

fn enum_index(what: &str, v: &str, names: &[&str]) -> PyResult<u8> {
    names.iter().position(|n| *n == v).map(|i| i as u8).ok_or_else(|| enum_err(what, v, names))
}

const MIX_NAMES: [&str; 5] = ["REPLACE", "OFFSET", "ADD", "SUBTRACT", "MULTIPLY"];

/// One Blender action.
#[pyclass(name = "ActionData", module = "hcsmith._native", unsendable)]
#[derive(Clone)]
pub struct ActionData {
    pub act: Action,
    /// Python-side identity: a counter so that wrappers can test `is` equality of the same action.
    pub uid: u64,
}

thread_local! {
    static NEXT_UID: std::cell::Cell<u64> = const { std::cell::Cell::new(1) };
}

fn next_uid() -> u64 {
    NEXT_UID.with(|c| {
        let u = c.get();
        c.set(u + 1);
        u
    })
}

impl ActionData {
    pub fn wrap(act: Action) -> ActionData {
        ActionData { act, uid: next_uid() }
    }
    fn layer(&self, l: usize) -> PyResult<&Layer> {
        let n = self.act.layers.len();
        self.act.layers.get(l).ok_or_else(|| idx_err("layer", l, n))
    }
    fn layer_mut(&mut self, l: usize) -> PyResult<&mut Layer> {
        let n = self.act.layers.len();
        self.act.layers.get_mut(l).ok_or_else(|| idx_err("layer", l, n))
    }
    fn strip(&self, l: usize, s: usize) -> PyResult<&Strip> {
        let ly = self.layer(l)?;
        ly.strips.get(s).ok_or_else(|| idx_err("strip", s, ly.strips.len()))
    }
    fn strip_mut(&mut self, l: usize, s: usize) -> PyResult<&mut Strip> {
        let ly = self.layer_mut(l)?;
        let n = ly.strips.len();
        ly.strips.get_mut(s).ok_or_else(|| idx_err("strip", s, n))
    }
    fn bag(&self, l: usize, s: usize, b: usize) -> PyResult<&Channelbag> {
        let st = self.strip(l, s)?;
        st.channelbags.get(b).ok_or_else(|| idx_err("channel bag", b, st.channelbags.len()))
    }
    fn bag_mut(&mut self, l: usize, s: usize, b: usize) -> PyResult<&mut Channelbag> {
        let st = self.strip_mut(l, s)?;
        let n = st.channelbags.len();
        st.channelbags.get_mut(b).ok_or_else(|| idx_err("channel bag", b, n))
    }
    fn fc(&self, p: (usize, usize, usize, usize)) -> PyResult<&FCurve> {
        let bag = self.bag(p.0, p.1, p.2)?;
        bag.fcurves.get(p.3).ok_or_else(|| idx_err("F-curve", p.3, bag.fcurves.len()))
    }
    fn fc_mut(&mut self, p: (usize, usize, usize, usize)) -> PyResult<&mut FCurve> {
        let bag = self.bag_mut(p.0, p.1, p.2)?;
        let n = bag.fcurves.len();
        bag.fcurves.get_mut(p.3).ok_or_else(|| idx_err("F-curve", p.3, n))
    }
}

type FcPath = (usize, usize, usize, usize);

fn key_get(b: &BezTriple, attr: &str) -> PyResult<Vec<f32>> {
    Ok(match attr {
        "co" | "co_ui" => vec![b.vec[1][0], b.vec[1][1]],
        "handle_left" => vec![b.vec[0][0], b.vec[0][1]],
        "handle_right" => vec![b.vec[2][0], b.vec[2][1]],
        "back" => vec![b.back],
        "amplitude" => vec![b.amplitude],
        "period" => vec![b.period],
        "interpolation" => vec![b.ipo as f32],
        "easing" => vec![b.easing as f32],
        "handle_left_type" => vec![b.h1 as f32],
        "handle_right_type" => vec![b.h2 as f32],
        "type" => vec![b.keyframe_type as f32],
        "select_left_handle" => vec![b.select[0] as u8 as f32],
        "select_control_point" => vec![b.select[1] as u8 as f32],
        "select_right_handle" => vec![b.select[2] as u8 as f32],
        _ => return Err(PyKeyError::new_err(format!("Keyframe has no attribute {attr:?}"))),
    })
}

fn key_set(b: &mut BezTriple, attr: &str, v: &[f32]) -> PyResult<()> {
    let need = |n: usize| -> PyResult<()> {
        if v.len() < n {
            Err(PyValueError::new_err(format!("Keyframe.{attr} needs {n} values")))
        } else {
            Ok(())
        }
    };
    match attr {
        // rna_FKeyframe_ctrlpoint_ui_set (`co_ui`): the handles move with the key.
        "co_ui" => {
            need(2)?;
            let (dx, dy) = (v[0] - b.vec[1][0], v[1] - b.vec[1][1]);
            b.vec[1][0] = v[0];
            b.vec[1][1] = v[1];
            b.vec[0][0] += dx;
            b.vec[0][1] += dy;
            b.vec[2][0] += dx;
            b.vec[2][1] += dy;
        }
        // rna_FKeyframe_ctrlpoint_set (`co`, also foreach_set): the handles do not move.
        "co" | "co_raw" => {
            need(2)?;
            b.vec[1][0] = v[0];
            b.vec[1][1] = v[1];
        }
        "handle_left" => {
            need(2)?;
            b.vec[0][0] = v[0];
            b.vec[0][1] = v[1];
        }
        "handle_right" => {
            need(2)?;
            b.vec[2][0] = v[0];
            b.vec[2][1] = v[1];
        }
        "back" => b.back = v[0],
        "amplitude" => b.amplitude = v[0],
        "period" => b.period = v[0],
        "interpolation" => b.ipo = v[0] as u8,
        "easing" => b.easing = v[0] as u8,
        "handle_left_type" => b.h1 = v[0] as u8,
        "handle_right_type" => b.h2 = v[0] as u8,
        "type" => b.keyframe_type = v[0] as u8,
        "select_left_handle" => b.select[0] = v[0] != 0.0,
        "select_control_point" => b.select[1] = v[0] != 0.0,
        "select_right_handle" => b.select[2] = v[0] != 0.0,
        _ => return Err(PyKeyError::new_err(format!("Keyframe has no attribute {attr:?}"))),
    }
    Ok(())
}

fn key_width(attr: &str) -> usize {
    match attr {
        "co" | "co_ui" | "co_raw" | "handle_left" | "handle_right" => 2,
        _ => 1,
    }
}

#[pymethods]
impl ActionData {
    #[new]
    fn py_new(name: &str) -> ActionData {
        ActionData::wrap(Action::new(name))
    }

    #[getter]
    fn uid(&self) -> u64 {
        self.uid
    }

    fn copy(&self) -> ActionData {
        ActionData::wrap(self.act.clone())
    }

    #[getter]
    fn get_name(&self) -> String {
        self.act.name.clone()
    }
    #[setter]
    fn set_name(&mut self, v: String) {
        self.act.name = v;
    }

    /// Get an action property: use_fake_user, use_frame_range, use_cyclic, frame_start, frame_end,
    /// frame_range, curve_frame_range, is_empty.
    fn get(&self, key: &str) -> PyResult<Vec<f32>> {
        let a = &self.act;
        Ok(match key {
            "use_fake_user" => vec![a.use_fake_user as u8 as f32],
            "use_frame_range" => vec![a.use_frame_range as u8 as f32],
            "use_cyclic" => vec![a.use_cyclic as u8 as f32],
            "frame_start" => vec![a.frame_start],
            "frame_end" => vec![a.frame_end],
            "frame_range" => a.frame_range().to_vec(),
            "curve_frame_range" => a.curve_frame_range().to_vec(),
            "is_empty" => vec![a.is_empty() as u8 as f32],
            _ => return Err(PyKeyError::new_err(format!("Action has no attribute {key:?}"))),
        })
    }

    /// Set an action property (the RNA setters).
    fn set(&mut self, key: &str, v: Vec<f32>) -> PyResult<()> {
        let a = &mut self.act;
        let x = *v.first().ok_or_else(|| PyValueError::new_err("no value"))?;
        match key {
            "use_fake_user" => a.use_fake_user = x != 0.0,
            "use_cyclic" => a.use_cyclic = x != 0.0,
            "use_frame_range" => {
                let on = x != 0.0;
                // rna_Action_use_frame_range_set: a blank range is set from the F-curves.
                if on && a.frame_start == a.frame_end && a.frame_start == 0.0 {
                    let r = a.curve_frame_range();
                    a.frame_start = r[0];
                    a.frame_end = r[1];
                }
                a.use_frame_range = on;
            }
            "frame_start" => {
                // rna_Action_start_frame_set: end follows start.
                a.frame_start = x;
                if a.frame_end < x {
                    a.frame_end = x;
                }
                a.use_frame_range = true;
            }
            "frame_end" => {
                a.frame_end = x;
                if a.frame_start > x {
                    a.frame_start = x;
                }
                a.use_frame_range = true;
            }
            "frame_range" => {
                if v.len() < 2 {
                    return Err(PyValueError::new_err("frame_range needs 2 values"));
                }
                a.use_frame_range = true;
                a.frame_start = v[0];
                a.frame_end = v[1].max(v[0]);
            }
            _ => return Err(PyKeyError::new_err(format!("Action has no writable attribute {key:?}"))),
        }
        Ok(())
    }

    // -- slots ------------------------------------------------------------------------------

    /// [(handle, identifier, target_id_type)] in order.
    fn slots(&self) -> Vec<(i32, String, String)> {
        self.act.slots.iter().map(|s| (s.handle, s.identifier.clone(), s.target_id_type.clone())).collect()
    }

    fn slot_new(&mut self, id_type: &str, name: &str) -> i32 {
        self.act.slot_new(id_type, name).handle
    }

    fn slot_remove(&mut self, handle: i32) -> PyResult<()> {
        let i = self.act.slots.iter().position(|s| s.handle == handle).ok_or_else(|| PyValueError::new_err(format!("slot {handle} is not in this action")))?;
        self.act.slots.remove(i);
        for l in &mut self.act.layers {
            for s in &mut l.strips {
                s.channelbags.retain(|c| c.slot_handle != handle);
            }
        }
        Ok(())
    }

    fn slot_set_identifier(&mut self, handle: i32, identifier: &str) -> PyResult<()> {
        let s = self.act.slots.iter_mut().find(|s| s.handle == handle).ok_or_else(|| PyValueError::new_err(format!("slot {handle} is not in this action")))?;
        s.identifier = identifier.to_string();
        Ok(())
    }

    // -- layers, strips, channel bags -------------------------------------------------------

    fn layer_count(&self) -> usize {
        self.act.layers.len()
    }

    /// `layers.new(name)`. Blender 5.2 allows one layer only.
    fn layer_new(&mut self, name: &str) -> PyResult<usize> {
        if !self.act.layers.is_empty() {
            return Err(PyRuntimeError::new_err(format!("An Action may not have more than one layer (\"{}\")", self.act.name)));
        }
        self.act.layers.push(Layer::new(name));
        Ok(self.act.layers.len() - 1)
    }

    fn layer_remove(&mut self, l: usize) -> PyResult<()> {
        self.layer(l)?;
        self.act.layers.remove(l);
        Ok(())
    }

    fn layer_get(&self, l: usize) -> PyResult<(String, f32, String)> {
        let ly = self.layer(l)?;
        let m = match ly.mix_mode {
            MixMode::Replace => 0,
            MixMode::Offset => 1,
            MixMode::Add => 2,
            MixMode::Subtract => 3,
            MixMode::Multiply => 4,
        };
        Ok((ly.name.clone(), ly.influence, MIX_NAMES[m].to_string()))
    }

    fn layer_set(&mut self, l: usize, key: &str, v: &Bound<'_, PyAny>) -> PyResult<()> {
        let ly = self.layer_mut(l)?;
        match key {
            "name" => ly.name = v.extract()?,
            "influence" => ly.influence = v.extract::<f32>()?.clamp(0.0, 1.0),
            "mix_mode" => {
                let s: String = v.extract()?;
                ly.mix_mode = match enum_index("mix_mode", &s, &MIX_NAMES)? {
                    0 => MixMode::Replace,
                    1 => MixMode::Offset,
                    2 => MixMode::Add,
                    3 => MixMode::Subtract,
                    _ => MixMode::Multiply,
                };
            }
            _ => return Err(PyKeyError::new_err(format!("ActionLayer has no attribute {key:?}"))),
        }
        Ok(())
    }

    fn strip_count(&self, l: usize) -> PyResult<usize> {
        Ok(self.layer(l)?.strips.len())
    }

    /// `strips.new(type='KEYFRAME')`. A layer has one strip only in Blender 5.2.
    fn strip_new(&mut self, l: usize) -> PyResult<usize> {
        let ly = self.layer_mut(l)?;
        if !ly.strips.is_empty() {
            return Err(PyRuntimeError::new_err("ActionStrips.new: a layer may have only one strip"));
        }
        ly.strips.push(Strip::default());
        Ok(0)
    }

    fn strip_remove(&mut self, l: usize, s: usize) -> PyResult<()> {
        self.strip(l, s)?;
        self.act.layers[l].strips.remove(s);
        Ok(())
    }

    /// Slot handles of the channel bags of a strip, in order.
    fn bags(&self, l: usize, s: usize) -> PyResult<Vec<i32>> {
        Ok(self.strip(l, s)?.channelbags.iter().map(|c| c.slot_handle).collect())
    }

    /// `channelbags.new(slot)`: an error when the slot has a bag.
    fn bag_new(&mut self, l: usize, s: usize, handle: i32) -> PyResult<usize> {
        if self.act.slot(handle).is_none() {
            return Err(PyValueError::new_err(format!("slot {handle} is not in this action")));
        }
        let st = self.strip_mut(l, s)?;
        if st.channelbag(handle).is_some() {
            return Err(PyRuntimeError::new_err("A channelbag for this slot already exists"));
        }
        st.channelbags.push(Channelbag { slot_handle: handle, ..Default::default() });
        Ok(st.channelbags.len() - 1)
    }

    fn bag_ensure(&mut self, l: usize, s: usize, handle: i32) -> PyResult<usize> {
        let st = self.strip_mut(l, s)?;
        st.channelbag_ensure(handle);
        Ok(st.channelbags.iter().position(|c| c.slot_handle == handle).unwrap())
    }

    fn bag_remove(&mut self, l: usize, s: usize, b: usize) -> PyResult<()> {
        self.bag(l, s, b)?;
        self.act.layers[l].strips[s].channelbags.remove(b);
        Ok(())
    }

    fn groups(&self, l: usize, s: usize, b: usize) -> PyResult<Vec<String>> {
        Ok(self.bag(l, s, b)?.groups.clone())
    }

    fn group_new(&mut self, l: usize, s: usize, b: usize, name: &str) -> PyResult<String> {
        let bag = self.bag_mut(l, s, b)?;
        let mut n = name.to_string();
        let mut k = 1;
        while bag.groups.iter().any(|g| *g == n) {
            n = format!("{name}.{k:03}");
            k += 1;
        }
        bag.groups.push(n.clone());
        Ok(n)
    }

    // -- F-curves ---------------------------------------------------------------------------

    /// [(data_path, array_index)] of a channel bag.
    fn fcurves(&self, l: usize, s: usize, b: usize) -> PyResult<Vec<(String, i32)>> {
        Ok(self.bag(l, s, b)?.fcurves.iter().map(|f| (f.data_path.clone(), f.array_index)).collect())
    }

    /// `fcurves.new(data_path, index, group_name)`: an error when the F-curve exists.
    #[pyo3(signature = (l, s, b, data_path, index=0, group=""))]
    fn fcurve_new(&mut self, l: usize, s: usize, b: usize, data_path: &str, index: i32, group: &str) -> PyResult<usize> {
        let bag = self.bag_mut(l, s, b)?;
        if bag.fcurve(data_path, index).is_some() {
            return Err(PyRuntimeError::new_err(format!("F-Curve '{data_path}[{index}]' already exists in action")));
        }
        bag.fcurve_ensure(data_path, index, Some(group));
        Ok(bag.fcurves.len() - 1)
    }

    #[pyo3(signature = (l, s, b, data_path, index=0, group=""))]
    fn fcurve_ensure(&mut self, l: usize, s: usize, b: usize, data_path: &str, index: i32, group: &str) -> PyResult<usize> {
        let bag = self.bag_mut(l, s, b)?;
        bag.fcurve_ensure(data_path, index, Some(group));
        Ok(bag.fcurves.iter().position(|f| f.array_index == index && f.data_path == data_path).unwrap())
    }

    fn fcurve_remove(&mut self, p: FcPath) -> PyResult<()> {
        self.fc(p)?;
        self.act.layers[p.0].strips[p.1].channelbags[p.2].fcurves.remove(p.3);
        Ok(())
    }

    fn fcurve_clear(&mut self, l: usize, s: usize, b: usize) -> PyResult<()> {
        self.bag_mut(l, s, b)?.fcurves.clear();
        Ok(())
    }

    /// F-curve properties: data_path, array_index, extrapolation, mute, auto_smoothing, color_mode,
    /// group, len, is_empty.
    fn fcurve_get(&self, py: Python<'_>, p: FcPath, key: &str) -> PyResult<Py<PyAny>> {
        let f = self.fc(p)?;
        Ok(match key {
            "data_path" => f.data_path.clone().into_pyobject(py)?.into_any().unbind(),
            "array_index" => f.array_index.into_pyobject(py)?.into_any().unbind(),
            "extrapolation" => (if f.extend == fcurve::EXTRAPOLATE_LINEAR { "LINEAR" } else { "CONSTANT" }).into_pyobject(py)?.into_any().unbind(),
            "mute" => pyo3::types::PyBool::new(py, f.is_muted()).to_owned().into_any().unbind(),
            "auto_smoothing" => (if f.auto_smoothing == fcurve::SMOOTH_NONE { "NONE" } else { "CONT_ACCEL" }).into_pyobject(py)?.into_any().unbind(),
            "color_mode" => (["AUTO_RAINBOW", "AUTO_RGB", "CUSTOM", "AUTO_YRGB"][f.color_mode.min(3) as usize]).into_pyobject(py)?.into_any().unbind(),
            "group" => match &f.group {
                Some(g) => g.clone().into_pyobject(py)?.into_any().unbind(),
                None => py.None(),
            },
            "len" => f.bezt.len().into_pyobject(py)?.into_any().unbind(),
            "is_empty" => pyo3::types::PyBool::new(py, f.is_empty()).to_owned().into_any().unbind(),
            _ => return Err(PyKeyError::new_err(format!("FCurve has no attribute {key:?}"))),
        })
    }

    fn fcurve_set(&mut self, p: FcPath, key: &str, v: &Bound<'_, PyAny>) -> PyResult<()> {
        let f = self.fc_mut(p)?;
        match key {
            "data_path" => f.data_path = v.extract()?,
            "array_index" => f.array_index = v.extract()?,
            "extrapolation" => {
                let s: String = v.extract()?;
                f.extend = enum_index("extrapolation", &s, &["CONSTANT", "LINEAR"])?;
            }
            "mute" => {
                if v.extract::<bool>()? {
                    f.flag |= fcurve::flag::MUTED;
                } else {
                    f.flag &= !fcurve::flag::MUTED;
                }
            }
            "auto_smoothing" => {
                let s: String = v.extract()?;
                f.auto_smoothing = enum_index("auto_smoothing", &s, &["NONE", "CONT_ACCEL"])?;
            }
            "group" => f.group = v.extract::<Option<String>>()?,
            "flag" => f.flag = v.extract()?,
            _ => return Err(PyKeyError::new_err(format!("FCurve has no writable attribute {key:?}"))),
        }
        Ok(())
    }

    /// `FCurve.evaluate(frame)`.
    fn evaluate(&self, p: FcPath, frame: f32) -> PyResult<f32> {
        Ok(self.fc(p)?.evaluate(frame))
    }

    /// `FCurve.range()`: [first key frame, last key frame].
    fn fcurve_range(&self, p: FcPath) -> PyResult<(f32, f32)> {
        Ok(self.fc(p)?.calc_range().unwrap_or((0.0, 0.0)))
    }

    /// `FCurve.update()`: sort the keys, merge duplicates, then recalculate the handles.
    fn fcurve_update(&mut self, p: FcPath) -> PyResult<()> {
        self.fc_mut(p)?.update();
        Ok(())
    }

    fn handles_recalc(&mut self, p: FcPath) -> PyResult<()> {
        self.fc_mut(p)?.handles_recalc();
        Ok(())
    }

    // -- keys -------------------------------------------------------------------------------

    /// All values of one key attribute, flat (`foreach_get`). Enum attributes give their int values.
    fn keys_get(&self, p: FcPath, attr: &str) -> PyResult<Vec<f32>> {
        let f = self.fc(p)?;
        let mut out = Vec::with_capacity(f.bezt.len() * key_width(attr));
        for b in &f.bezt {
            out.extend(key_get(b, attr)?);
        }
        Ok(out)
    }

    /// Set one key attribute for all keys, flat (`foreach_set`).
    fn keys_set(&mut self, p: FcPath, attr: &str, v: Vec<f32>) -> PyResult<()> {
        let w = key_width(attr);
        let f = self.fc_mut(p)?;
        if v.len() != f.bezt.len() * w {
            return Err(PyValueError::new_err(format!("foreach_set: {} values for {} keys of width {w}", v.len(), f.bezt.len())));
        }
        for (b, c) in f.bezt.iter_mut().zip(v.chunks(w)) {
            key_set(b, attr, c)?;
        }
        Ok(())
    }

    fn key_get(&self, p: FcPath, k: usize, attr: &str) -> PyResult<Vec<f32>> {
        let f = self.fc(p)?;
        let b = f.bezt.get(k).ok_or_else(|| idx_err("keyframe", k, f.bezt.len()))?;
        key_get(b, attr)
    }

    fn key_set(&mut self, p: FcPath, k: usize, attr: &str, v: Vec<f32>) -> PyResult<()> {
        let f = self.fc_mut(p)?;
        let n = f.bezt.len();
        let b = f.bezt.get_mut(k).ok_or_else(|| idx_err("keyframe", k, n))?;
        key_set(b, attr, &v)
    }

    /// `keyframe_points.insert(frame, value, options, keyframe_type)`: (index or -1).
    /// `options`: REPLACE, NEEDED, FAST. Uses the factory key settings (BEZIER, AUTO_CLAMPED).
    #[pyo3(signature = (p, frame, value, options=vec![], keyframe_type="KEYFRAME", interpolation="BEZIER", handle="AUTO_CLAMPED"))]
    fn key_insert(&mut self, p: FcPath, frame: f32, value: f32, options: Vec<String>, keyframe_type: &str, interpolation: &str, handle: &str) -> PyResult<i64> {
        let mut ins = InsertFlags::default();
        for o in &options {
            match o.as_str() {
                "REPLACE" => ins.replace_only = true,
                "NEEDED" => ins.needed = true,
                "FAST" => ins.fast = true,
                _ => return Err(enum_err("options", o, &["REPLACE", "NEEDED", "FAST"])),
            }
        }
        // rna_FKeyframe_points_insert: INSERTKEY_OVERWRITE_FULL is not set.
        let settings = KeySettings {
            interpolation: enum_index("interpolation", interpolation, &fcurve::ipo::NAMES)?,
            handle: enum_index("handle", handle, &fcurve::hd::NAMES)?,
            keyframe_type: enum_index("keyframe_type", keyframe_type, &fcurve::KEYTYPE_NAMES)?,
        };
        let f = self.fc_mut(p)?;
        Ok(f.insert_vert(frame, value, settings, ins).map(|i| i as i64).unwrap_or(-1))
    }

    /// `keyframe_points.add(count)` (`ED_keyframes_add`): new keys at (0, 0), BEZIER, AUTO_CLAMPED,
    /// selected.
    fn keys_add(&mut self, p: FcPath, count: usize) -> PyResult<()> {
        let f = self.fc_mut(p)?;
        for _ in 0..count {
            // Zeroed memory, then the API defaults.
            f.bezt.push(BezTriple { select: [true; 3], ipo: fcurve::ipo::BEZ, h1: fcurve::hd::AUTO_ANIM, h2: fcurve::hd::AUTO_ANIM, ..Default::default() });
        }
        Ok(())
    }

    /// `keyframe_points.remove(keyframe, fast)`.
    #[pyo3(signature = (p, k, fast=false))]
    fn key_remove(&mut self, p: FcPath, k: usize, fast: bool) -> PyResult<()> {
        let f = self.fc_mut(p)?;
        if k >= f.bezt.len() {
            return Err(PyValueError::new_err("Keyframe not in F-Curve"));
        }
        f.bezt.remove(k);
        if !fast {
            f.handles_recalc();
        }
        Ok(())
    }

    fn keys_clear(&mut self, p: FcPath) -> PyResult<()> {
        self.fc_mut(p)?.bezt.clear();
        Ok(())
    }

    // -- evaluation -------------------------------------------------------------------------

    /// `evaluate_action` for a slot: [(data_path, index, value)].
    fn evaluate_slot(&self, handle: i32, frame: f32) -> Vec<(String, i32, f32)> {
        self.act.evaluate(handle, frame)
    }

    /// Gate helper: all F-curves (layer, strip, bag order) evaluated at the float32 `frames`
    /// (little-endian bytes). Returns the values, one row for each F-curve, as float32 bytes.
    fn evaluate_all_bytes<'py>(&self, py: Python<'py>, frames: &[u8]) -> Bound<'py, PyBytes> {
        let fr: Vec<f32> = frames.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        let mut out = Vec::new();
        for f in self.act.fcurves_all() {
            for &t in &fr {
                out.extend_from_slice(&f.evaluate(t).to_le_bytes());
            }
        }
        PyBytes::new(py, &out)
    }

    /// [(data_path, array_index)] of all F-curves in layer, strip and bag order.
    fn fcurves_all(&self) -> Vec<(String, i32)> {
        self.act.fcurves_all().map(|f| (f.data_path.clone(), f.array_index)).collect()
    }

    // -- action_edit (AnimAide) -------------------------------------------------------------

    /// An AnimAide curve tool on the keys `keys` of one F-curve (`edit::curve_tool`).
    #[pyo3(signature = (p, tool, keys, factor, overshoot=false, default=0.0, left_frame=0.0, right_frame=0.0))]
    #[allow(clippy::too_many_arguments)]
    fn curve_tool(&mut self, p: FcPath, tool: &str, keys: Vec<usize>, factor: f64, overshoot: bool, default: f64, left_frame: f32, right_frame: f32) -> PyResult<()> {
        let t = edit::Tool::from_name(tool, default, left_frame, right_frame).ok_or_else(|| {
            enum_err("action_edit tool", tool, &["EASE_TO_EASE", "EASE", "BLEND_EASE", "BLEND_NEIGHBOR", "BLEND_DEFAULT", "BLEND_INFINITE", "BLEND_FRAME", "BLEND_OFFSET", "TWEEN", "PUSH_PULL", "SCALE_LEFT", "SCALE_RIGHT", "SCALE_AVERAGE"])
        })?;
        edit::curve_tool(self.fc_mut(p)?, &keys, t, factor, overshoot).map_err(rt)
    }

    /// AnimOffset on one F-curve: add `delta` (mask factor) to all keys. `mask`: (left_blend,
    /// left_margin, right_margin, right_blend); `interp`, `easing`: the mask interpolation.
    #[pyo3(signature = (p, delta, mask=None, interp="SINE", easing="EASE_IN_OUT"))]
    fn anim_offset(&mut self, p: FcPath, delta: f64, mask: Option<(f32, f32, f32, f32)>, interp: &str, easing: &str) -> PyResult<()> {
        let m = match mask {
            Some((a, b, c, d)) => {
                let mut m = edit::OffsetMask::new(a, b, c, d);
                m.interp = enum_index("interp", interp, &fcurve::ipo::NAMES)?;
                m.easing = enum_index("easing", easing, &["AUTO", "EASE_IN", "EASE_OUT", "EASE_IN_OUT"])?;
                Some(m)
            }
            None => None,
        };
        edit::anim_offset(self.fc_mut(p)?, delta, m.as_ref());
        Ok(())
    }
}

/// The actions of an M3 sidecar (`.glb` or `.hcs.json` path), in `bpy.data.actions` order.
#[pyfunction]
fn sidecar_actions(path: &str) -> PyResult<Vec<ActionData>> {
    let sc = Sidecar::open(Path::new(path)).map_err(rt)?;
    let mut out = Vec::new();
    for name in sc.names("actions") {
        out.push(ActionData::wrap(Action::from_sidecar(&sc, &name).map_err(rt)?));
    }
    Ok(out)
}

/// The Blender glTF importer actions of the scene: [(action, track_name, [(owner_uid, is_armature,
/// slot_handle)])]. `owner_uid` is None for the dummy root armature.
#[pyfunction]
#[pyo3(signature = (scene, fps=24.0))]
#[allow(clippy::type_complexity)]
fn gltf_actions(scene: PyRef<'_, SceneData>, fps: f32) -> PyResult<Vec<(ActionData, String, Vec<(Option<u64>, bool, i32)>)>> {
    let sc = scene.core_scene();
    let tg = gltf_anim::Targets::new(sc);
    let mut out = Vec::new();
    for imp in gltf_anim::import_all(sc, &tg, fps).map_err(rt)? {
        let slots = imp
            .slots
            .iter()
            .map(|&(o, h)| match o {
                gltf_anim::Owner::Armature(a) => {
                    let n = tg.arms[a].node;
                    (if n == usize::MAX { None } else { scene.uid_of(n) }, true, h)
                }
                gltf_anim::Owner::Node(n) => (scene.uid_of(n), false, h),
            })
            .collect();
        out.push((ActionData::wrap(imp.action), imp.track_name, slots));
    }
    Ok(out)
}

/// Replace the glTF animations of the scene with the sampled export of `items`:
/// [(action, animation name, owner_uid, slot_handle, active)] (the glTF exporter in ACTIONS mode).
/// Returns the number of animations.
#[pyfunction]
#[pyo3(signature = (scene, items, fps=24.0, frame_step=1, frame_range=None, optimize=true, keep_armature=true, keep_object=false))]
#[allow(clippy::too_many_arguments)]
fn gltf_export_actions(
    mut scene: PyRefMut<'_, SceneData>,
    items: Vec<(PyRef<'_, ActionData>, String, Option<u64>, i32, bool)>,
    fps: f32,
    frame_step: i32,
    frame_range: Option<(i32, i32)>,
    optimize: bool,
    keep_armature: bool,
    keep_object: bool,
) -> PyResult<usize> {
    let st = gltf_anim::ExportSettings { frame_step, frame_range, optimize, keep_anim_armature: keep_armature, keep_anim_object: keep_object, fps, slide_negative: true };
    let mut owners = Vec::new();
    for (_, _, uid, _, _) in &items {
        // None: the importer armature of a dummy root (`Armature.node == usize::MAX`).
        owners.push(match uid {
            Some(u) => scene.node_of(*u)?,
            None => usize::MAX,
        });
    }
    let anims = {
        let sc = scene.core_scene();
        let tg = gltf_anim::Targets::new(sc);
        let ex: Vec<gltf_anim::ExportItem> = items
            .iter()
            .zip(&owners)
            .filter_map(|((a, name, _, slot, active), &n)| {
                let owner = match tg.arms.iter().position(|t| t.node == n) {
                    Some(ai) => gltf_anim::Owner::Armature(ai),
                    None if n == usize::MAX => return None,
                    None => gltf_anim::Owner::Node(n),
                };
                Some(gltf_anim::ExportItem { action: &a.act, name: name.clone(), owner, slot: *slot, active: *active })
            })
            .collect();
        gltf_anim::export_items(sc, &tg, &ex, &st)
    };
    let n = anims.len();
    gltf_anim::write_animations(scene.core_scene_mut(), &anims, true);
    Ok(n)
}

pub fn register(_py: Python<'_>, m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<ActionData>()?;
    m.add_function(wrap_pyfunction!(sidecar_actions, m)?)?;
    m.add_function(wrap_pyfunction!(gltf_actions, m)?)?;
    m.add_function(wrap_pyfunction!(gltf_export_actions, m)?)?;
    m.add_function(wrap_pyfunction!(retarget_frames, m)?)?;
    Ok(())
}

/// Retarget gate helper: the target joint world matrices (Blender space, column-major) of each frame
/// of the source clip (`retarget::retarget_clip`). `map`: {target bone: source bone}. Returns
/// (bone names, frames, leg scale).
#[pyfunction]
#[pyo3(signature = (scene, source, map, target=None))]
#[allow(clippy::type_complexity)]
fn retarget_frames(scene: PyRef<'_, SceneData>, source: &str, map: std::collections::HashMap<String, String>, target: Option<&str>) -> PyResult<(Vec<String>, Vec<Vec<Vec<f32>>>, f32)> {
    use hcsmith_core::action::retarget;
    use hcsmith_core::armature;
    let (src_scene, _) = retarget::load_source_path(Path::new(source)).map_err(rt)?;
    let mut pairs: Vec<(String, String)> = map.into_iter().collect();
    pairs.sort();
    let dst_scene = scene.core_scene();
    let clip = retarget::retarget_clip(&src_scene, None, dst_scene, target, &pairs, 0, None, None).map_err(rt)?;
    let dst_world = armature::armature_world(dst_scene, &clip.dst);
    let frames = clip
        .poses
        .iter()
        .map(|pose| armature::evaluate_world(&clip.dst, &dst_world, pose).iter().map(|m| m.iter().flat_map(|c| c.iter().copied()).collect()).collect())
        .collect();
    Ok((clip.dst.bones.iter().map(|b| b.name.clone()).collect(), frames, clip.scale))
}
