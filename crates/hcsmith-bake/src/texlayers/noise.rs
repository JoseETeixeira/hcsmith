// The functions `fade`, `negate_if`, `grad3`, `tri_mix`, `perlin_3d`, `snoise_wrap` and `snoise_3d` are ported
// from Blender v5.2.0 `intern/cycles/kernel/svm/noise.h` (adapted code from Open Shading Language).
// The notice of that source:
//
// SPDX-FileCopyrightText: 2009-2010 Sony Pictures Imageworks Inc., et al. All Rights Reserved.
// SPDX-FileCopyrightText: 2011-2022 Blender Foundation
//
// SPDX-License-Identifier: BSD-3-Clause
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are met:
//
// 1. Redistributions of source code must retain the above copyright notice, this
//    list of conditions and the following disclaimer.
//
// 2. Redistributions in binary form must reproduce the above copyright notice,
//    this list of conditions and the following disclaimer in the documentation
//    and/or other materials provided with the distribution.
//
// 3. Neither the name of the copyright holder nor the names of its
//    contributors may be used to endorse or promote products derived from
//    this software without specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
// AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
// IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
// DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
// FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
// DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
// SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
// CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
// OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
// OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

//! Cycles Noise Texture (3D, fBM) port. Sources (Blender v5.2.0):
//! `intern/cycles/util/hash.h` (Jenkins `hash_uint2/3`, `final`; Apache-2.0), `kernel/svm/noise.h` (scalar
//! `perlin_3d`, `snoise_3d`; BSD-3-Clause, notice above), `kernel/svm/fractal_noise.h` (`noise_fbm`; Apache-2.0),
//! `kernel/svm/noisetex.h` (`noise_texture_3d`, `svm_node_tex_noise`; Apache-2.0), `util/math_base.h` (`floorfrac`;
//! Apache-2.0). All math is f32, in the same order as the C++ code.

#[inline]
fn rot(x: u32, k: u32) -> u32 {
    x.rotate_left(k)
}

#[inline]
fn final_mix(mut a: u32, mut b: u32, mut c: u32) -> u32 {
    c ^= b;
    c = c.wrapping_sub(rot(b, 14));
    a ^= c;
    a = a.wrapping_sub(rot(c, 11));
    b ^= a;
    b = b.wrapping_sub(rot(a, 25));
    c ^= b;
    c = c.wrapping_sub(rot(b, 16));
    a ^= c;
    a = a.wrapping_sub(rot(c, 4));
    b ^= a;
    b = b.wrapping_sub(rot(a, 14));
    c ^= b;
    c = c.wrapping_sub(rot(b, 24));
    c
}

pub fn hash_uint2(kx: u32, ky: u32) -> u32 {
    let init = 0xdeadbeefu32.wrapping_add((2 << 2) + 13);
    let (mut a, mut b, c) = (init, init, init);
    b = b.wrapping_add(ky);
    a = a.wrapping_add(kx);
    final_mix(a, b, c)
}

pub fn hash_uint3(kx: u32, ky: u32, kz: u32) -> u32 {
    let init = 0xdeadbeefu32.wrapping_add((3 << 2) + 13);
    let (mut a, mut b, mut c) = (init, init, init);
    c = c.wrapping_add(kz);
    b = b.wrapping_add(ky);
    a = a.wrapping_add(kx);
    final_mix(a, b, c)
}

#[inline]
fn uint_to_float_incl(n: u32) -> f32 {
    n as f32 * (1.0f32 / 0xFFFF_FFFFu32 as f32)
}

pub fn hash_float2_to_float(x: f32, y: f32) -> f32 {
    uint_to_float_incl(hash_uint2(x.to_bits(), y.to_bits()))
}

#[inline]
fn fade(t: f32) -> f32 {
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

#[inline]
fn negate_if(v: f32, c: u32) -> f32 {
    if c != 0 { -v } else { v }
}

#[inline]
fn grad3(hash: u32, x: f32, y: f32, z: f32) -> f32 {
    let h = hash & 15;
    let u = if h < 8 { x } else { y };
    let vt = if h == 12 || h == 14 { x } else { z };
    let v = if h < 4 { y } else { vt };
    negate_if(u, h & 1) + negate_if(v, h & 2)
}

#[inline]
fn floorfrac(x: f32) -> (f32, i32) {
    let f = x.floor();
    (x - f, f as i32)
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn tri_mix(
    v0: f32,
    v1: f32,
    v2: f32,
    v3: f32,
    v4: f32,
    v5: f32,
    v6: f32,
    v7: f32,
    x: f32,
    y: f32,
    z: f32,
) -> f32 {
    let x1 = 1.0 - x;
    let y1 = 1.0 - y;
    let z1 = 1.0 - z;
    z1 * (y1 * (v0 * x1 + v1 * x) + y * (v2 * x1 + v3 * x))
        + z * (y1 * (v4 * x1 + v5 * x) + y * (v6 * x1 + v7 * x))
}

pub fn perlin_3d(x: f32, y: f32, z: f32) -> f32 {
    let (fx, xi) = floorfrac(x);
    let (fy, yi) = floorfrac(y);
    let (fz, zi) = floorfrac(z);
    let (xx, yy, zz) = (xi as u32, yi as u32, zi as u32);
    let u = fade(fx);
    let v = fade(fy);
    let w = fade(fz);
    let h = |a: u32, b: u32, c: u32| {
        hash_uint3(xx.wrapping_add(a), yy.wrapping_add(b), zz.wrapping_add(c))
    };
    tri_mix(
        grad3(h(0, 0, 0), fx, fy, fz),
        grad3(h(1, 0, 0), fx - 1.0, fy, fz),
        grad3(h(0, 1, 0), fx, fy - 1.0, fz),
        grad3(h(1, 1, 0), fx - 1.0, fy - 1.0, fz),
        grad3(h(0, 0, 1), fx, fy, fz - 1.0),
        grad3(h(1, 0, 1), fx - 1.0, fy, fz - 1.0),
        grad3(h(0, 1, 1), fx, fy - 1.0, fz - 1.0),
        grad3(h(1, 1, 1), fx - 1.0, fy - 1.0, fz - 1.0),
        u,
        v,
        w,
    )
}

/// The wrap of `snoise_3d`: `fmod(c, 100000) + precision_correction` on each axis.
#[inline]
fn snoise_wrap(p: [f32; 3]) -> [f32; 3] {
    p.map(|c| {
        let corr = if c.abs() >= 1_000_000.0 { 0.5 } else { 0.0 };
        c % 100_000.0 + corr
    })
}

/// Signed noise, about -1..1 (`snoise_3d`). Fast path from Angelo 2.3.0 (`intern/cycles/kernel/svm/noise.h`,
/// BSD-3-Clause): when every |p_i| < 100000, the `fmodf` calls are skipped. The wrap gives p_i back for each
/// value except -0.0: fmod keeps -0.0, and -0.0 + 0.0 (the correction) is +0.0. The output bits do not change,
/// because `floorfrac(-0.0)` and `floorfrac(+0.0)` both give (+0.0, 0). The test below examines this.
pub fn snoise_3d(p: [f32; 3]) -> f32 {
    let q = if p[0].abs() < 100_000.0 && p[1].abs() < 100_000.0 && p[2].abs() < 100_000.0 { p } else { snoise_wrap(p) };
    0.9820 * perlin_3d(q[0], q[1], q[2])
}

#[inline]
fn mixf(a: f32, b: f32, t: f32) -> f32 {
    a + t * (b - a)
}

pub fn noise_fbm(
    p: [f32; 3],
    detail: f32,
    roughness: f32,
    lacunarity: f32,
    normalize: bool,
) -> f32 {
    let mut fscale = 1.0f32;
    let mut amp = 1.0f32;
    let mut maxamp = 0.0f32;
    let mut sum = 0.0f32;
    let n = detail as i32;
    for _ in 0..=n {
        let t = snoise_3d(p.map(|c| fscale * c));
        sum += t * amp;
        maxamp += amp;
        amp *= roughness;
        fscale *= lacunarity;
    }
    let rmd = detail - detail.floor();
    if rmd != 0.0 {
        let t = snoise_3d(p.map(|c| fscale * c));
        let sum2 = sum + t * amp;
        return if normalize {
            mixf(
                0.5 * sum / maxamp + 0.5,
                0.5 * sum2 / (maxamp + amp) + 0.5,
                rmd,
            )
        } else {
            mixf(sum, sum2, rmd)
        };
    }
    if normalize {
        0.5 * sum / maxamp + 0.5
    } else {
        sum
    }
}

fn random_float3_offset(seed: f32) -> [f32; 3] {
    [
        100.0 + hash_float2_to_float(seed, 0.0) * 100.0,
        100.0 + hash_float2_to_float(seed, 1.0) * 100.0,
        100.0 + hash_float2_to_float(seed, 2.0) * 100.0,
    ]
}

#[inline]
fn add3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

/// Settings of the Noise Texture node (3D, fBM).
#[derive(Clone, Copy, Debug)]
pub struct NoiseParams {
    pub scale: f32,
    pub detail: f32,
    pub roughness: f32,
    pub lacunarity: f32,
    pub distortion: f32,
    pub normalize: bool,
}

impl Default for NoiseParams {
    fn default() -> Self {
        NoiseParams {
            scale: 5.0,
            detail: 2.0,
            roughness: 0.5,
            lacunarity: 2.0,
            distortion: 0.0,
            normalize: true,
        }
    }
}

/// `svm_node_tex_noise` (3D, fBM): (Fac, Color). The colour is computed only when `color` is true.
pub fn noise_texture(co: [f32; 3], np: &NoiseParams, color: bool) -> (f32, [f32; 3]) {
    let detail = np.detail.clamp(0.0, 15.0);
    let roughness = np.roughness.max(0.0);
    let mut p = co.map(|c| c * np.scale);
    if np.distortion != 0.0 {
        let d = np.distortion;
        p = add3(
            p,
            [
                snoise_3d(add3(p, random_float3_offset(0.0))) * d,
                snoise_3d(add3(p, random_float3_offset(1.0))) * d,
                snoise_3d(add3(p, random_float3_offset(2.0))) * d,
            ],
        );
    }
    let value = noise_fbm(p, detail, roughness, np.lacunarity, np.normalize);
    if !color {
        return (value, [value; 3]);
    }
    let g = noise_fbm(
        add3(p, random_float3_offset(3.0)),
        detail,
        roughness,
        np.lacunarity,
        np.normalize,
    );
    let b = noise_fbm(
        add3(p, random_float3_offset(4.0)),
        detail,
        roughness,
        np.lacunarity,
        np.normalize,
    );
    (value, [value, g, b])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn noise_in_range_and_continuous() {
        let np = NoiseParams::default();
        let a = noise_texture([0.1, 0.2, 0.3], &np, false).0;
        let b = noise_texture([0.1 + 1e-4, 0.2, 0.3], &np, false).0;
        assert!((0.0..=1.0).contains(&a));
        assert!((a - b).abs() < 1e-2);
        // Integer lattice points give 0 for plain Perlin noise.
        assert_eq!(perlin_3d(1.0, 2.0, 3.0), 0.0);
    }

    #[test]
    fn snoise_fast_path_is_bit_identical() {
        let slow = |p: [f32; 3]| {
            let q = snoise_wrap(p);
            0.9820 * perlin_3d(q[0], q[1], q[2])
        };
        let mut vals = vec![0.0f32, -0.0, 1e-30, -1e-30, 0.5, -0.5, 99_999.99, -99_999.99, 100_000.0, -100_000.0, 123_456.7, 1e6, -1e6, 3e7];
        let mut x = 0x9e37_79b9u32;
        for _ in 0..20_000 {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            vals.push(f32::from_bits(x & 0x7fff_ffff) % 300_000.0 * if x & 1 == 0 { 1.0 } else { -1.0 });
        }
        for w in vals.windows(3) {
            let p = [w[0], w[1], w[2]];
            assert_eq!(snoise_3d(p).to_bits(), slow(p).to_bits(), "{p:?}");
        }
    }
}
