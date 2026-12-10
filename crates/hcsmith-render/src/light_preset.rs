//! Light presets of the op `render_pbr` (a LightStudio-like setup for agents; no census script uses the
//! LightStudio add-on, so this is hcsmith design, not a port). Each preset places Blender lights relative to
//! the camera and to the bounding sphere of the shown objects, so the same preset gives the same look for a
//! 5 cm ring and for a 20 m building.
//!
//! - `three_point`: key (AREA, front right, high), fill (AREA, front left, low, 1/3 of the key), rim (AREA,
//!   behind, high). The classic product and character light.
//! - `rim`: two AREA rim lights behind the object (left and right) and a weak front fill: the silhouette reads
//!   well against a dark world.
//! - `hdr_env`: no lights; the world is the equirectangular image `hdr` (`world.env`).
//!
//! The light power is `k * d^2` (W) for a light at the distance `d`, so the irradiance at the object does not
//! change with its size. The values give a mid grey of about 0.5 (display) on a 0.8 albedo surface with AgX.

use crate::lights::LightValues;
use glam::{DMat4, DVec3};
use hcsmith_core::render::camera::Camera;

/// The preset names (`auto` = the scene lights when the scene has lights, else `three_point`).
pub const PRESETS: &[&str] = &["auto", "scene", "three_point", "rim", "hdr_env"];

/// The power factor of the key light (W per m^2 of distance).
const KEY_K: f64 = 40.0;

/// The light matrix (Blender object `matrix_world`, Z-up): at `pos`, -Z to `target`.
fn aim(pos: DVec3, target: DVec3) -> DMat4 {
    let d = (target - pos).normalize_or_zero();
    let up = if d.z.abs() > 0.999 { DVec3::Y } else { DVec3::Z };
    Camera::look_at(pos, target, up)
}

fn area(pos: DVec3, target: DVec3, power: f64, size: f64, size_y: Option<f64>) -> LightValues {
    let mut l = LightValues::new("AREA");
    l.world = aim(pos, target);
    l.energy = power as f32;
    l.size = size as f32;
    if let Some(sy) = size_y {
        l.shape = "RECTANGLE".into();
        l.size_y = sy as f32;
    }
    l.use_shadow = true;
    l
}

/// The lights of the preset `name` for the camera `cam` and the bounding sphere (`center`, `radius`) of the
/// shown objects. `hdr_env` and `scene` give no lights (the caller sets the world or reads the scene lights).
pub fn lights(name: &str, cam: &Camera, center: DVec3, radius: f64) -> Result<Vec<LightValues>, String> {
    let r = radius.max(0.01);
    let cw = cam.world;
    let right = cw.x_axis.truncate().normalize_or_zero();
    // The direction from the camera to the scene, without its vertical part (lights stay level for top views).
    let mut fwd = -cw.z_axis.truncate().normalize_or_zero();
    fwd.z = 0.0;
    if fwd.length() < 1e-6 {
        fwd = cw.y_axis.truncate();
        fwd.z = 0.0;
    }
    let fwd = fwd.normalize_or_zero();
    let up = DVec3::Z;
    let d = 3.0 * r;
    let at = |dir: DVec3| center + dir.normalize_or_zero() * d;
    let k = KEY_K * d * d;
    match name {
        "three_point" => Ok(vec![
            area(at(-fwd + 0.9 * right + 0.8 * up), center, k, 1.0 * r, None),
            area(at(-fwd - 1.0 * right + 0.2 * up), center, k / 3.0, 1.5 * r, None),
            area(at(fwd + 0.3 * right + 1.0 * up), center, 0.8 * k, 0.6 * r, Some(1.5 * r)),
        ]),
        "rim" => Ok(vec![
            area(at(fwd + 1.0 * right + 0.6 * up), center, 0.9 * k, 0.5 * r, Some(2.0 * r)),
            area(at(fwd - 1.0 * right + 0.6 * up), center, 0.9 * k, 0.5 * r, Some(2.0 * r)),
            area(at(-fwd + 0.4 * up), center, 0.15 * k, 2.0 * r, None),
        ]),
        "hdr_env" | "scene" => Ok(vec![]),
        _ => Err(format!("light_preset '{name}' is not valid ({})", PRESETS.join(", "))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn presets_scale_with_the_object_and_aim_at_it() {
        let cam = Camera { world: Camera::look_at(DVec3::new(0.0, -10.0, 1.0), DVec3::new(0.0, 0.0, 1.0), DVec3::Z), ..Default::default() };
        for (r, c) in [(0.05, DVec3::new(0.0, 0.0, 1.0)), (20.0, DVec3::new(3.0, 2.0, 1.0))] {
            let ls = lights("three_point", &cam, c, r).unwrap();
            assert_eq!(ls.len(), 3);
            for l in &ls {
                let pos = l.world.w_axis.truncate();
                let to = (c - pos).normalize();
                let minus_z = -l.world.z_axis.truncate().normalize();
                assert!((to - minus_z).length() < 1e-9, "the light does not aim at the centre");
                assert!(((pos - c).length() - 3.0 * r).abs() < 1e-9 * r.max(1.0));
            }
            // The key is in front of the object (the camera side) and on the camera right.
            let key = ls[0].world.w_axis.truncate() - c;
            assert!(key.y < 0.0 && key.x > 0.0 && key.z > 0.0);
            // Power grows with d^2.
            assert!((ls[0].energy as f64 - KEY_K * 9.0 * r * r).abs() < 1e-3 * ls[0].energy as f64);
        }
        assert!(lights("hdr_env", &cam, DVec3::ZERO, 1.0).unwrap().is_empty());
        assert!(lights("studio", &cam, DVec3::ZERO, 1.0).unwrap_err().contains("three_point"));
    }
}
