//! Render camera with the Blender 5.2 camera rules (M6 step 0).
//!
//! Blender source: `blenkernel/intern/camera.cc` (`BKE_camera_params_init`, `BKE_camera_params_from_object`,
//! `BKE_camera_sensor_size`, `BKE_camera_sensor_fit`, `BKE_camera_params_compute_viewplane`,
//! `BKE_camera_params_compute_matrix`), `blenlib/intern/math_geom.cc` (`perspective_m4`, `orthographic_m4`),
//! `makesdna/DNA_camera_defaults.h` (defaults). Space: Z-up world metres, as `Scene` world matrices after
//! `axes::gltf_to_zup`. The camera looks along its local -Z axis; local +Y is up (Blender rule).
//!
//! Pixel rule: x from the left edge, y from the TOP edge (PNG rows), pixel centres at +0.5, as `raster_tri`.

use glam::{DMat4, DVec2, DVec3, DVec4};

/// Camera projection (`Camera.type`; PANO is not supported).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CameraType {
    Persp,
    Ortho,
}

/// `Camera.sensor_fit`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SensorFit {
    Auto,
    Horizontal,
    Vertical,
}

/// A render camera. `Default` = the Blender 5.2 defaults of `bpy.data.cameras.new()` at the origin.
#[derive(Clone, Debug)]
pub struct Camera {
    pub kind: CameraType,
    /// Object world matrix (Z-up, metres). Only the rotation and the location are used (Blender
    /// normalizes the matrix: `matrix_world.normalized()`).
    pub world: DMat4,
    pub lens_mm: f64,
    pub sensor_width_mm: f64,
    pub sensor_height_mm: f64,
    pub sensor_fit: SensorFit,
    pub ortho_scale_m: f64,
    pub shift_x: f64,
    pub shift_y: f64,
    pub clip_start: f64,
    pub clip_end: f64,
}

impl Default for Camera {
    fn default() -> Self {
        Camera {
            kind: CameraType::Persp,
            world: DMat4::IDENTITY,
            lens_mm: 50.0,
            sensor_width_mm: 36.0,
            sensor_height_mm: 24.0,
            sensor_fit: SensorFit::Auto,
            ortho_scale_m: 6.0,
            shift_x: 0.0,
            shift_y: 0.0,
            clip_start: 0.1,
            clip_end: 1000.0,
        }
    }
}

/// The view plane of `BKE_camera_params_compute_viewplane` (at the near clip for PERSP, in metres for ORTHO).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Viewplane {
    pub xmin: f64,
    pub xmax: f64,
    pub ymin: f64,
    pub ymax: f64,
    /// `viewdx`, `viewdy`: the size of one pixel on the view plane.
    pub dx: f64,
    pub dy: f64,
}

/// A projected point: pixel position (x from the left, y from the top) and the depth along the view axis
/// (metres in front of the camera; Blender `world_to_camera_view` z).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Projected {
    pub px: DVec2,
    pub depth: f64,
}

impl Camera {
    /// World matrix of a camera at `eye` that looks at `target`; `up` is the world up hint (Z-up: `DVec3::Z`).
    pub fn look_at(eye: DVec3, target: DVec3, up: DVec3) -> DMat4 {
        let back = (eye - target).normalize_or_zero(); // local +Z
        let back = if back.length_squared() > 0.0 { back } else { DVec3::Z };
        let mut right = up.cross(back);
        if right.length_squared() < 1e-24 {
            right = if back.z.abs() < 0.9 { DVec3::Z.cross(back) } else { DVec3::Y.cross(back) };
        }
        let right = right.normalize();
        let cam_up = back.cross(right);
        DMat4::from_cols(right.extend(0.0), cam_up.extend(0.0), back.extend(0.0), eye.extend(1.0))
    }

    /// The orthographic camera of the `render` op: view basis (`render::view_basis`), the centre of the fitted
    /// rectangle in view-plane metres (`center`, along `right` and `up`), and the pixel scale `px_per_m` of the
    /// frame `w` x `h` (pixels). The camera stands `dist` metres behind `center` along `fwd`.
    pub fn fitted_ortho(right: DVec3, up: DVec3, fwd: DVec3, center: DVec2, px_per_m: f64, w: usize, h: usize, dist: f64) -> Camera {
        let eye = right * center.x + up * center.y - fwd * dist;
        let world = DMat4::from_cols(right.extend(0.0), up.extend(0.0), (-fwd).extend(0.0), eye.extend(1.0));
        let viewfac = if w >= h { w as f64 } else { h as f64 };
        Camera { kind: CameraType::Ortho, world, ortho_scale_m: viewfac / px_per_m, clip_start: 0.0, clip_end: 2.0 * dist + 1e6, ..Default::default() }
    }

    /// `BKE_camera_sensor_size`.
    pub fn sensor_size(&self) -> f64 {
        if self.sensor_fit == SensorFit::Vertical { self.sensor_height_mm } else { self.sensor_width_mm }
    }

    /// `BKE_camera_sensor_fit` for a frame of `sizex` x `sizey` (pixels times pixel aspect).
    pub fn fit(&self, sizex: f64, sizey: f64) -> SensorFit {
        match self.sensor_fit {
            SensorFit::Auto => {
                if sizex >= sizey { SensorFit::Horizontal } else { SensorFit::Vertical }
            }
            f => f,
        }
    }

    /// `BKE_camera_params_compute_viewplane` (zoom 1, offset 0) for `winx` x `winy` pixels with the pixel
    /// aspect `aspx`, `aspy` (`render.pixel_aspect_x/y`).
    pub fn viewplane(&self, winx: usize, winy: usize, aspx: f64, aspy: f64) -> Viewplane {
        let (wx, wy) = (winx as f64, winy as f64);
        let ycor = aspy / aspx;
        let mut pixsize = match self.kind {
            CameraType::Ortho => self.ortho_scale_m,
            CameraType::Persp => (self.sensor_size() * self.clip_start) / self.lens_mm,
        };
        let viewfac = if self.fit(aspx * wx, aspy * wy) == SensorFit::Horizontal { wx } else { ycor * wy };
        pixsize /= viewfac;
        let dx = self.shift_x * viewfac;
        let dy = self.shift_y * viewfac;
        Viewplane {
            xmin: (-0.5 * wx + dx) * pixsize,
            xmax: (0.5 * wx + dx) * pixsize,
            ymin: (-0.5 * ycor * wy + dy) * pixsize,
            ymax: (0.5 * ycor * wy + dy) * pixsize,
            dx: pixsize,
            dy: ycor * pixsize,
        }
    }

    /// The projection matrix (`BKE_camera_params_compute_matrix`: `perspective_m4` or `orthographic_m4`),
    /// = `Object.calc_matrix_camera`.
    pub fn winmat(&self, winx: usize, winy: usize, aspx: f64, aspy: f64) -> DMat4 {
        let v = self.viewplane(winx, winy, aspx, aspy);
        let (n, f) = (self.clip_start, self.clip_end);
        let (xd, yd, zd) = (v.xmax - v.xmin, v.ymax - v.ymin, f - n);
        match self.kind {
            CameraType::Persp => DMat4::from_cols(
                DVec4::new(n * 2.0 / xd, 0.0, 0.0, 0.0),
                DVec4::new(0.0, n * 2.0 / yd, 0.0, 0.0),
                DVec4::new((v.xmax + v.xmin) / xd, (v.ymax + v.ymin) / yd, -(f + n) / zd, -1.0),
                DVec4::new(0.0, 0.0, (-2.0 * n * f) / zd, 0.0),
            ),
            CameraType::Ortho => DMat4::from_cols(
                DVec4::new(2.0 / xd, 0.0, 0.0, 0.0),
                DVec4::new(0.0, 2.0 / yd, 0.0, 0.0),
                DVec4::new(0.0, 0.0, -2.0 / zd, 0.0),
                DVec4::new(-(v.xmax + v.xmin) / xd, -(v.ymax + v.ymin) / yd, -(f + n) / zd, 1.0),
            ),
        }
    }

    /// World to camera space (`matrix_world.normalized().inverted()`).
    pub fn view_matrix(&self) -> DMat4 {
        let c = |i: usize| self.world.col(i).truncate();
        let w = DMat4::from_cols(c(0).normalize_or_zero().extend(0.0), c(1).normalize_or_zero().extend(0.0), c(2).normalize_or_zero().extend(0.0), self.world.col(3));
        w.inverse()
    }

    /// `BKE_camera_view_frame` (drawsize 1, object scale 1, no clip) = bpy `Camera.view_frame(scene)`: the frame
    /// corners in camera space (top right, bottom right, bottom left, top left). `aspect`: the scene frame size
    /// (`resolution_x * pixel_aspect_x`, `resolution_y * pixel_aspect_y`); `None` = no scene (aspect 1:1).
    pub fn view_frame(&self, aspect: Option<(f64, f64)>) -> [DVec3; 4] {
        let asp = match aspect {
            Some((ax, ay)) => {
                if self.fit(ax, ay) == SensorFit::Horizontal { (1.0, ay / ax) } else { (ax / ay, 1.0) }
            }
            None => (1.0, 1.0),
        };
        let (facx, facy, sx, sy, depth) = match self.kind {
            CameraType::Ortho => {
                let s = self.ortho_scale_m;
                (0.5 * s * asp.0, 0.5 * s * asp.1, self.shift_x * s, self.shift_y * s, -1.0)
            }
            CameraType::Persp => {
                let fac = 0.5;
                let half_sensor = 0.5 * self.sensor_size();
                (fac * asp.0, fac * asp.1, self.shift_x * fac * 2.0, self.shift_y * fac * 2.0, fac * self.lens_mm / -half_sensor)
            }
        };
        [
            DVec3::new(sx + facx, sy + facy, depth),
            DVec3::new(sx + facx, sy - facy, depth),
            DVec3::new(sx - facx, sy - facy, depth),
            DVec3::new(sx - facx, sy + facy, depth),
        ]
    }

    /// `bpy_extras.object_utils.world_to_camera_view`: x, y in 0..1 from the lower left corner of the frame and
    /// z = the depth in front of the camera. `aspect` as in [`Camera::view_frame`]. A perspective point at depth 0
    /// gives (0.5, 0.5, 0) as in Blender.
    pub fn world_to_camera_view(&self, p: DVec3, aspect: Option<(f64, f64)>) -> DVec3 {
        let local = self.view_matrix().transform_point3(p);
        let z = -local.z;
        let mut frame = self.view_frame(aspect);
        if self.kind == CameraType::Persp {
            if z == 0.0 {
                return DVec3::new(0.5, 0.5, 0.0);
            }
            for v in frame.iter_mut() {
                *v = -(*v / (v.z / z));
            }
        }
        let (min_x, max_x) = (frame[2].x, frame[1].x);
        let (min_y, max_y) = (frame[1].y, frame[0].y);
        DVec3::new((local.x - min_x) / (max_x - min_x), (local.y - min_y) / (max_y - min_y), z)
    }

    /// Project a world point to pixels of a `winx` x `winy` frame. `None` when the point is not in front of a
    /// perspective camera.
    pub fn project(&self, p: DVec3, winx: usize, winy: usize, aspx: f64, aspy: f64) -> Option<Projected> {
        let local = self.view_matrix().transform_point3(p);
        let depth = -local.z;
        if self.kind == CameraType::Persp && depth <= 0.0 {
            return None;
        }
        let clip = self.winmat(winx, winy, aspx, aspy) * local.extend(1.0);
        let ndc = clip.truncate() / clip.w;
        Some(Projected { px: DVec2::new((ndc.x + 1.0) * 0.5 * winx as f64, (1.0 - ndc.y) * 0.5 * winy as f64), depth })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_are_blender_defaults() {
        let c = Camera::default();
        assert_eq!((c.kind, c.lens_mm, c.sensor_width_mm, c.sensor_height_mm, c.sensor_fit), (CameraType::Persp, 50.0, 36.0, 24.0, SensorFit::Auto));
        assert_eq!((c.ortho_scale_m, c.clip_start, c.clip_end), (6.0, 0.1, 1000.0));
    }

    #[test]
    fn look_at_looks_along_minus_z() {
        let w = Camera::look_at(DVec3::new(0.0, -5.0, 0.0), DVec3::ZERO, DVec3::Z);
        let c = Camera { world: w, ..Default::default() };
        let p = c.project(DVec3::ZERO, 100, 100, 1.0, 1.0).unwrap();
        assert!((p.px - DVec2::splat(50.0)).length() < 1e-9 && (p.depth - 5.0).abs() < 1e-12);
        // +Z world is up in the image (smaller y).
        assert!(c.project(DVec3::new(0.0, 0.0, 0.5), 100, 100, 1.0, 1.0).unwrap().px.y < 50.0);
    }

    /// `fitted_ortho` gives the pixels of the `render` op projection (`render_cached` `to_px`).
    #[test]
    fn fitted_ortho_matches_render_op_projection() {
        for view in crate::render::VIEWS {
            let (right, up, fwd) = crate::render::view_basis(view).unwrap();
            for &(w, h) in &[(512usize, 512usize), (640, 360), (300, 700)] {
                let (center, scale) = (DVec2::new(0.3, -1.2), 123.4);
                let cam = Camera::fitted_ortho(right, up, fwd, center, scale, w, h, 50.0);
                for p in [DVec3::new(0.1, 0.2, 0.3), DVec3::new(-2.0, 1.5, 0.7), DVec3::new(1.0, -1.0, -3.0)] {
                    let q = DVec2::new(p.dot(right), p.dot(up)) - center;
                    let want = DVec2::new(w as f64 * 0.5 + q.x * scale, h as f64 * 0.5 - q.y * scale);
                    let got = cam.project(p, w, h, 1.0, 1.0).unwrap();
                    assert!((got.px - want).length() < 1e-9, "{view} {w}x{h}: {:?} vs {want:?}", got.px);
                }
            }
        }
    }
}
