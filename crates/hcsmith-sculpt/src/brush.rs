//! Brush settings (Blender 5.2 essentials asset defaults), falloff curves, hardness, strength.
//!
//! Ported from Blender 5.2 (fbe6228), GPL-2.0-or-later:
//! - `BKE_brush_curve_strength` (blenkernel/intern/brush.cc:1608)
//! - `apply_hardness_to_distances` (editors/sculpt_paint/mesh/sculpt.cc:7549)
//! - `brush_strength`, `brush_flip` (sculpt.cc:2329, 2316)
//! - `paint_stroke_overlapped_curve`, `paint_stroke_integrate_overlap` (editors/sculpt_paint/paint_stroke.cc:668)
//! - `calc_brush_cube_distances` (sculpt.cc:7510)
//! Defaults: `essentials_brushes-mesh_sculpt.blend` of Blender 5.2 (dump: sculpt/brush_defaults_5.2.json).

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BrushType {
    Draw,
    ClayStrips,
    Smooth,
    Inflate,
    Crease,
    Blob,
    Plane,
    Grab,
    Pinch,
    Layer,
    Mask,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Curve {
    Smooth,
    Smoother,
    Sphere,
    Root,
    Sharp,
    Linear,
    Pow4,
    InvSquare,
    Constant,
}

pub const CURVE_NAMES: &[&str] = &["smooth", "smoother", "sphere", "root", "sharp", "linear", "pow4", "invsquare", "constant"];

impl Curve {
    pub fn parse(s: &str) -> Option<Curve> {
        Some(match s {
            "smooth" => Curve::Smooth,
            "smoother" => Curve::Smoother,
            "sphere" => Curve::Sphere,
            "root" => Curve::Root,
            "sharp" => Curve::Sharp,
            "linear" => Curve::Linear,
            "pow4" => Curve::Pow4,
            "invsquare" => Curve::InvSquare,
            "constant" => Curve::Constant,
            _ => return None,
        })
    }
    pub fn name(self) -> &'static str {
        CURVE_NAMES[[Curve::Smooth, Curve::Smoother, Curve::Sphere, Curve::Root, Curve::Sharp, Curve::Linear, Curve::Pow4, Curve::InvSquare, Curve::Constant].iter().position(|&c| c == self).unwrap()]
    }

    /// `BKE_brush_curve_strength`: falloff value at `distance` for a brush of `radius`.
    pub fn strength(self, distance: f64, radius: f64) -> f64 {
        if distance >= radius {
            return 0.0;
        }
        let p = 1.0 - distance / radius;
        match self {
            Curve::Sharp => p * p,
            Curve::Smooth => 3.0 * p * p - 2.0 * p * p * p,
            Curve::Smoother => p * p * p * (p * (p * 6.0 - 15.0) + 10.0),
            Curve::Root => p.sqrt(),
            Curve::Linear => p,
            Curve::Constant => 1.0,
            Curve::Sphere => (2.0 * p - p * p).sqrt(),
            Curve::Pow4 => p * p * p * p,
            Curve::InvSquare => p * (2.0 - p),
        }
    }
}

/// `apply_hardness_to_distances(radius, hardness, distances)`.
pub fn apply_hardness(radius: f64, hardness: f64, d: f64) -> f64 {
    if hardness == 0.0 {
        return d;
    }
    let threshold = hardness * radius;
    if hardness == 1.0 {
        return if d < threshold { 0.0 } else { radius };
    }
    if d < threshold { 0.0 } else { (d / radius - hardness) / (1.0 - hardness) * radius }
}

/// `calc_brush_cube_distances<float2>`: rounded-square distance of a local brush position.
pub fn cube_distance(roundness: f64, x: f64, y: f64) -> f64 {
    let (lx, ly) = (x.abs(), y.abs());
    let roundness_rcp = if roundness != 0.0 { 1.0 / roundness } else { 0.0 };
    let hardness = 1.0 - roundness;
    if lx.max(ly) > 1.0 {
        return 1.0;
    }
    if lx.min(ly) > hardness {
        return ((lx - hardness).powi(2) + (ly - hardness).powi(2)).sqrt() * roundness_rcp;
    }
    if lx.max(ly) > hardness {
        return (lx.max(ly) - hardness) * roundness_rcp;
    }
    0.0
}

#[derive(Clone, Debug)]
pub struct Brush {
    pub ty: BrushType,
    /// Preset name for reports (Blender asset name).
    pub preset: &'static str,
    /// Blender "Strength" (0..1, squared internally; grab uses it unsquared).
    pub strength: f64,
    pub curve: Curve,
    pub hardness: f64,
    pub normal_radius_factor: f64,
    pub area_radius_factor: f64,
    /// BRUSH_AREA_RADIUS_PRESSURE.
    pub area_radius_pressure: bool,
    /// BRUSH_ACCUMULATE (only for brushes that support it; see `accum`).
    pub accumulate: bool,
    pub spacing_pct: f64,
    /// BRUSH_SPACE_ATTEN.
    pub space_atten: bool,
    /// BRUSH_DIR_IN (direction "subtract").
    pub dir_in: bool,
    pub plane_offset: f64,
    pub crease_pinch_factor: f64,
    pub tip_roundness: f64,
    pub tip_scale_x: f64,
    pub plane_height: f64,
    pub plane_depth: f64,
    /// plane_inversion_mode == SWAP_DEPTH_AND_HEIGHT.
    pub plane_swap: bool,
    /// Layer height (object units = metres at scale 1).
    pub layer_height: f64,
    pub front_face: bool,
    /// BRUSH_PLANE_TRIM with plane_trim value.
    pub plane_trim: Option<f64>,
    pub auto_smooth: f64,
    /// Smooth deform type SURFACE (`do_surface_smooth_brush`); false = LAPLACIAN.
    pub smooth_surface: bool,
    /// `surface_smooth_shape_preservation`.
    pub surface_alpha: f64,
    /// `surface_smooth_current_vertex`.
    pub surface_beta: f64,
    /// `surface_smooth_iterations`.
    pub surface_iterations: usize,
    /// hcsmith smooth mode "fit" (not Blender, `control.rs`): move toward the surface fitted around the region.
    pub smooth_fit: bool,
}

pub const BRUSH_NAMES: &[&str] = &["draw", "clay_strips", "smooth", "inflate", "crease", "crease_sharp", "blob", "flatten", "fill", "scrape", "grab", "pinch", "layer", "mask"];

impl Brush {
    /// Blender 5.2 essentials preset for an agent brush name.
    pub fn preset(name: &str) -> Option<Brush> {
        let base = Brush {
            ty: BrushType::Draw,
            preset: "Draw",
            strength: 0.5,
            curve: Curve::Smooth,
            hardness: 0.0,
            normal_radius_factor: 0.5,
            area_radius_factor: 0.5,
            area_radius_pressure: false,
            accumulate: false,
            spacing_pct: 10.0,
            space_atten: true,
            dir_in: false,
            plane_offset: 0.0,
            crease_pinch_factor: 0.5,
            tip_roundness: 1.0,
            tip_scale_x: 1.0,
            plane_height: 0.0,
            plane_depth: 0.0,
            plane_swap: false,
            layer_height: 0.05,
            front_face: false,
            plane_trim: None,
            auto_smooth: 0.0,
            smooth_surface: false,
            surface_alpha: 0.5,
            surface_beta: 0.5,
            surface_iterations: 4,
            smooth_fit: false,
        };
        Some(match name {
            "draw" => base,
            "clay_strips" => Brush { ty: BrushType::ClayStrips, preset: "Clay Strips", curve: Curve::Smoother, normal_radius_factor: 1.2, accumulate: true, spacing_pct: 5.0, space_atten: false, plane_offset: 0.15, tip_roundness: 0.15, ..base },
            "smooth" => Brush { ty: BrushType::Smooth, preset: "Smooth", strength: 0.7, spacing_pct: 5.0, space_atten: false, ..base },
            "inflate" => Brush { ty: BrushType::Inflate, preset: "Inflate/Deflate", ..base },
            "crease" => Brush { ty: BrushType::Crease, preset: "Crease Polish", strength: 0.25, dir_in: true, ..base },
            "crease_sharp" => Brush { ty: BrushType::Crease, preset: "Crease Sharp", strength: 0.6, curve: Curve::Pow4, accumulate: true, spacing_pct: 3.0, dir_in: true, crease_pinch_factor: 0.8, ..base },
            "blob" => Brush { ty: BrushType::Blob, preset: "Blob", ..base },
            "flatten" => Brush { ty: BrushType::Plane, preset: "Flatten/Contrast", normal_radius_factor: 0.75, area_radius_factor: 1.0, accumulate: true, plane_height: 1.0, plane_depth: 1.0, ..base },
            "fill" => Brush { ty: BrushType::Plane, preset: "Fill/Deepen", strength: 0.7, normal_radius_factor: 1.0, area_radius_factor: 1.0, accumulate: true, spacing_pct: 7.0, plane_height: 0.0, plane_depth: 1.0, plane_swap: true, ..base },
            "scrape" => Brush { ty: BrushType::Plane, preset: "Scrape/Fill", strength: 0.7, accumulate: true, spacing_pct: 7.0, plane_height: 1.0, plane_depth: 0.0, plane_swap: true, area_radius_pressure: true, ..base },
            "grab" => Brush { ty: BrushType::Grab, preset: "Grab", strength: 0.4, space_atten: false, ..base },
            "pinch" => Brush { ty: BrushType::Pinch, preset: "Pinch/Magnify", ..base },
            "layer" => Brush { ty: BrushType::Layer, preset: "Layer", strength: 1.0, hardness: 0.35, space_atten: false, layer_height: 0.05, ..base },
            "mask" => Brush { ty: BrushType::Mask, preset: "Mask", strength: 1.0, hardness: 0.5, ..base },
            _ => return None,
        })
    }

    /// `cache->accum` (sculpt.cc:5748): true unless the brush supports accumulate and has it off.
    pub fn accum(&self) -> bool {
        let supports = matches!(self.ty, BrushType::Draw | BrushType::Crease | BrushType::Blob | BrushType::Inflate | BrushType::ClayStrips | BrushType::Plane);
        if supports { self.accumulate } else { true }
    }

    /// `brush_flip`: -1 when the direction is "subtract".
    pub fn flip(&self) -> f64 {
        if self.dir_in { -1.0 } else { 1.0 }
    }

    /// `paint_stroke_integrate_overlap(brush, 1.0)`.
    pub fn overlap_factor(&self) -> f64 {
        if !(self.space_atten && self.spacing_pct < 100.0) {
            return 1.0;
        }
        let spacing = self.spacing_pct;
        let m = 10;
        let g = 1.0 / m as f64;
        let mut max: f64 = 0.0;
        for i in 0..m {
            let x = i as f64 * g;
            // paint_stroke_overlapped_curve (float arithmetic as Blender: n = int(100 / spacing))
            let clamped = spacing.max(0.1);
            let n = (100.0 / clamped) as i32;
            let h = clamped / 50.0;
            let x0 = x - 1.0;
            let mut sum = 0.0;
            for k in 0..n {
                let xx = (x0 + k as f64 * h).abs();
                if xx < 1.0 {
                    sum += self.curve.strength(xx, 1.0);
                }
            }
            max = max.max(sum.abs());
        }
        if max == 0.0 { 1.0 } else { 1.0 / max }
    }

    /// `brush_strength` (sculpt.cc:2329) with feather = 1 and the linear pressure curve of the presets.
    pub fn bstrength(&self, pressure: f64, overlap: f64) -> f64 {
        let root_alpha = self.strength;
        let alpha = root_alpha * root_alpha;
        let flip = self.flip();
        let feather = 1.0;
        match self.ty {
            BrushType::Draw | BrushType::Layer => alpha * flip * pressure * overlap * feather,
            BrushType::ClayStrips => alpha * flip * pressure.powf(1.5) * overlap * feather * 0.3,
            BrushType::Mask => alpha * flip * pressure * ((1.0 + overlap) / 2.0) * feather,
            BrushType::Crease | BrushType::Blob => alpha * flip * pressure * overlap * feather,
            BrushType::Inflate => {
                if flip > 0.0 { 0.25 * alpha * flip * pressure * overlap * feather } else { 0.125 * alpha * flip * pressure * overlap * feather }
            }
            BrushType::Plane => {
                if flip > 0.0 || self.plane_swap {
                    alpha * pressure * ((1.0 + overlap) / 2.0) * feather
                } else {
                    0.5 * alpha * pressure * overlap * feather
                }
            }
            BrushType::Smooth => flip * alpha * pressure * feather,
            BrushType::Pinch => {
                if flip > 0.0 { alpha * flip * pressure * overlap * feather } else { 0.25 * alpha * flip * pressure * overlap * feather }
            }
            BrushType::Grab => root_alpha * feather,
        }
    }

    /// Brushes that set `grab_delta` from the dab motion (`brush_delta_update`).
    pub fn uses_grab_delta(&self) -> bool {
        matches!(self.ty, BrushType::Grab | BrushType::ClayStrips | BrushType::Plane | BrushType::Pinch)
    }

    /// `sculpt_brush_needs_normal` for the ported brushes.
    pub fn needs_normal(&self) -> bool {
        matches!(self.ty, BrushType::Blob | BrushType::Crease | BrushType::Draw | BrushType::Layer | BrushType::ClayStrips)
    }
}
