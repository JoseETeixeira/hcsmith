//! Native side of `hcsmith.image` (`_hcsmith_native.ImageBuf`). Lane M4-A owns this file (it uses
//! the `hcsmith-image` crate).
//!
//! `ImageBuf` holds one Blender ImBuf (bottom-up rows; byte RGBA or float). The Python layer
//! (`python/hcsmith/image.py`) gives it the `bpy.types.Image` shape.

use hcsmith_image::save::{self, SaveOptions};
use hcsmith_image::{AlphaMode, ColorMode, FileType, ImBuf, LoadOptions, Space};
use pyo3::buffer::PyBuffer;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyBytes;

fn rt<E: std::fmt::Display>(e: E) -> PyErr {
    PyRuntimeError::new_err(e.to_string())
}

fn space(name: &str) -> PyResult<Space> {
    Space::from_name(name).ok_or_else(|| PyValueError::new_err(format!("colour space {name:?} is not supported (sRGB, Linear Rec.709, Non-Color)")))
}

/// One image buffer (Blender ImBuf).
#[pyclass(name = "ImageBuf", module = "_hcsmith_native")]
#[derive(Clone)]
pub struct ImageBuf {
    pub ib: ImBuf,
}

#[pymethods]
impl ImageBuf {
    /// Decode file bytes (PNG, JPEG) like `bpy.data.images.load` + the first pixel access.
    /// `colorspace`: the image colour space name or None (file default); `alpha_mode`:
    /// STRAIGHT, PREMUL, CHANNEL_PACKED or NONE.
    #[staticmethod]
    #[pyo3(signature = (data, colorspace=None, alpha_mode="STRAIGHT"))]
    fn decode(data: &[u8], colorspace: Option<&str>, alpha_mode: &str) -> PyResult<ImageBuf> {
        let cs = match colorspace {
            Some(n) if !n.is_empty() => Some(space(n)?),
            _ => None,
        };
        let am = AlphaMode::from_name(alpha_mode).ok_or_else(|| PyValueError::new_err(format!("alpha_mode {alpha_mode:?}")))?;
        let ib = ImBuf::load(data, &LoadOptions { colorspace: cs, alpha_mode: am }).map_err(rt)?;
        Ok(ImageBuf { ib })
    }

    /// A blank generated image (`bpy.data.images.new`).
    #[staticmethod]
    #[pyo3(signature = (width, height, alpha=true, float_buffer=false, color=(0.0, 0.0, 0.0, 1.0), colorspace="sRGB"))]
    fn generated(width: usize, height: usize, alpha: bool, float_buffer: bool, color: (f32, f32, f32, f32), colorspace: &str) -> PyResult<ImageBuf> {
        if width == 0 || height == 0 {
            return Err(PyValueError::new_err("image size must be at least 1 x 1"));
        }
        let c = [color.0, color.1, color.2, color.3];
        Ok(ImageBuf { ib: ImBuf::generated(width, height, alpha, float_buffer, c, space(colorspace)?) })
    }

    /// The file format of bytes ("png", "jpeg", "webp", "exr") or None.
    #[staticmethod]
    fn sniff(data: &[u8]) -> Option<&'static str> {
        hcsmith_image::codec::sniff(data)
    }

    fn copy(&self) -> ImageBuf {
        self.clone()
    }

    #[getter]
    fn size(&self) -> (usize, usize) {
        (self.ib.x, self.ib.y)
    }
    #[getter]
    fn channels(&self) -> usize {
        self.ib.channels
    }
    #[getter]
    fn is_float(&self) -> bool {
        self.ib.is_float()
    }
    #[getter]
    fn depth(&self) -> usize {
        self.ib.depth()
    }
    #[getter]
    fn colorspace(&self) -> &'static str {
        self.ib.colorspace.name()
    }
    #[getter]
    fn color_mode(&self) -> &'static str {
        self.ib.color_mode.name()
    }
    #[setter]
    fn set_color_mode(&mut self, v: &str) -> PyResult<()> {
        self.ib.color_mode = ColorMode::from_name(v).ok_or_else(|| PyValueError::new_err(format!("color_mode {v:?}")))?;
        Ok(())
    }
    #[getter]
    fn file_format(&self) -> &'static str {
        self.ib.ftype.name()
    }
    #[setter]
    fn set_file_format(&mut self, v: &str) -> PyResult<()> {
        self.ib.ftype = FileType::from_name(v).ok_or_else(|| PyValueError::new_err(format!("file_format {v:?} is not supported")))?;
        Ok(())
    }
    #[getter]
    fn png16(&self) -> bool {
        self.ib.png16
    }
    #[setter]
    fn set_png16(&mut self, v: bool) {
        self.ib.png16 = v;
    }
    #[getter]
    fn quality(&self) -> u8 {
        self.ib.quality
    }
    #[setter]
    fn set_quality(&mut self, v: u8) {
        self.ib.quality = v.min(100);
    }

    /// Number of values of `Image.pixels`.
    fn pixels_len(&self) -> usize {
        self.ib.pixels_len()
    }

    /// `Image.pixels` as a list of floats.
    fn pixels(&self) -> Vec<f32> {
        self.ib.pixels_get()
    }

    /// `Image.pixels` as little-endian float32 bytes.
    fn pixels_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        let v = self.ib.pixels_get();
        let b: Vec<u8> = v.iter().flat_map(|f| f.to_le_bytes()).collect();
        PyBytes::new(py, &b)
    }

    /// `foreach_get` into a writable buffer of float32 or float64 values. Returns False when the
    /// object has no such buffer (the caller then uses a sequence).
    fn pixels_into(&self, py: Python<'_>, obj: &Bound<'_, PyAny>) -> PyResult<bool> {
        let n = self.ib.pixels_len();
        if let Ok(buf) = PyBuffer::<f32>::get(obj) {
            if buf.readonly() || !buf.is_c_contiguous() {
                return Ok(false);
            }
            if buf.item_count() != n {
                return Err(PyRuntimeError::new_err(format!("internal error setting the array: length {} != {}", buf.item_count(), n)));
            }
            buf.copy_from_slice(py, &self.ib.pixels_get())?;
            return Ok(true);
        }
        if let Ok(buf) = PyBuffer::<f64>::get(obj) {
            if buf.readonly() || !buf.is_c_contiguous() {
                return Ok(false);
            }
            if buf.item_count() != n {
                return Err(PyRuntimeError::new_err(format!("internal error setting the array: length {} != {}", buf.item_count(), n)));
            }
            let v: Vec<f64> = self.ib.pixels_get().iter().map(|&x| x as f64).collect();
            buf.copy_from_slice(py, &v)?;
            return Ok(true);
        }
        Ok(false)
    }

    /// `Image.pixels` setter / `foreach_set`: a float32 or float64 buffer, or a sequence of numbers.
    fn set_pixels(&mut self, py: Python<'_>, obj: &Bound<'_, PyAny>) -> PyResult<()> {
        let v: Vec<f32> = if let Ok(buf) = PyBuffer::<f32>::get(obj) {
            buf.to_vec(py)?
        } else if let Ok(buf) = PyBuffer::<f64>::get(obj) {
            buf.to_vec(py)?.into_iter().map(|x| x as f32).collect()
        } else {
            obj.extract::<Vec<f64>>()?.into_iter().map(|x| x as f32).collect()
        };
        self.ib.pixels_set(&v).map_err(|e| PyRuntimeError::new_err(e))
    }

    /// `Image.scale(width, height)` (IMB_scale, box filter). Returns False if the size is the same.
    fn scale(&mut self, width: usize, height: usize) -> PyResult<bool> {
        self.ib.scale(width, height).map_err(rt)
    }

    /// Encode for `Image.save()`. `colorspace`: the image colour space; `generated`: the image is
    /// generated. `file_format`, `depth` (8/16), `color_mode`, `quality` override the defaults
    /// that Blender takes from the buffer. `as_render`: `Image.save_render` (`save_as_render`): the view transform
    /// of `view_settings` (JSON, the Blender names; None: Standard), the dither noise `dither` and the LUT folder
    /// override `ocio_dir`. Returns the file bytes.
    #[pyo3(signature = (colorspace, generated=false, file_format=None, depth=None, color_mode=None, quality=None, as_render=false, view_settings=None, dither=0.0, ocio_dir=None))]
    #[allow(clippy::too_many_arguments)]
    fn encode<'py>(
        &self,
        py: Python<'py>,
        colorspace: &str,
        generated: bool,
        file_format: Option<&str>,
        depth: Option<u8>,
        color_mode: Option<&str>,
        quality: Option<u8>,
        as_render: bool,
        view_settings: Option<&str>,
        dither: f32,
        ocio_dir: Option<String>,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let mut o = SaveOptions::from_imbuf(&self.ib, space(colorspace)?, generated);
        o.render = as_render;
        if let Some(v) = view_settings {
            o.view = Some(serde_json::from_str(v).map_err(|e| PyValueError::new_err(format!("view_settings: {e}")))?);
        }
        o.dither = dither;
        o.ocio_dir = ocio_dir;
        if let Some(f) = file_format {
            o.ftype = FileType::from_name(f).ok_or_else(|| PyValueError::new_err(format!("file_format {f:?} is not supported")))?;
            if o.ftype != FileType::Png {
                o.depth = 8;
            }
        }
        if let Some(d) = depth {
            o.depth = d;
        }
        if let Some(c) = color_mode {
            o.color_mode = ColorMode::from_name(c).ok_or_else(|| PyValueError::new_err(format!("color_mode {c:?}")))?;
        }
        if let Some(q) = quality {
            if q != 0 {
                o.quality = q.min(100);
            }
        }
        let bytes = save::encode(&self.ib, &o).map_err(rt)?;
        Ok(PyBytes::new(py, &bytes))
    }

    /// `pack()` of a changed image: (bytes, file_format).
    fn memorypack<'py>(&self, py: Python<'py>) -> PyResult<(Bound<'py, PyBytes>, &'static str)> {
        let (b, f) = save::memorypack(&self.ib).map_err(rt)?;
        Ok((PyBytes::new(py, &b), f))
    }

    fn __repr__(&self) -> String {
        format!("<ImageBuf {}x{} {} {}>", self.ib.x, self.ib.y, if self.ib.is_float() { "float" } else { "byte" }, self.ib.color_mode.name())
    }
}

pub fn register(_py: Python<'_>, m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<ImageBuf>()?;
    m.add("IMAGE_VERSION", hcsmith_image::VERSION)?;
    Ok(())
}
