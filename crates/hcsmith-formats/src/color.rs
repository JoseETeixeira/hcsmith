//! Blender color conversions that the importers and exporters use (math_color.cc).

/// Blender `srgb_to_linearrgb_v3_v3` on x86-64 (`srgb_to_linearrgb_v4_simd`): the SSE2 path with
/// the `fastpow24` approximation of `pow(x, 2.4)`. Each lane is independent, so one scalar lane
/// gives the same value as the v3/v4 call.
pub fn srgb_to_linearrgb_simd(c: f32) -> f32 {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        use std::arch::x86_64::*;
        let fastpow = |exp: u32, e2coeff: u32, arg: __m128| -> __m128 {
            let mut r = _mm_mul_ps(arg, _mm_castsi128_ps(_mm_set1_epi32(e2coeff as i32)));
            r = _mm_cvtepi32_ps(_mm_castps_si128(r));
            r = _mm_mul_ps(r, _mm_castsi128_ps(_mm_set1_epi32(exp as i32)));
            _mm_castsi128_ps(_mm_cvtps_epi32(r))
        };
        let improve = |old: __m128, x: __m128| -> __m128 {
            let a2 = _mm_mul_ps(old, old);
            let a4 = _mm_mul_ps(a2, a2);
            let t = _mm_div_ps(x, a4);
            let summ = _mm_add_ps(_mm_mul_ps(_mm_set1_ps(4.0), old), t);
            _mm_mul_ps(summ, _mm_set1_ps(1.0 / 5.0))
        };
        let cv = _mm_set1_ps(c);
        let lt = _mm_max_ps(_mm_mul_ps(cv, _mm_set1_ps(1.0 / 12.92)), _mm_set1_ps(0.0));
        let arg = _mm_mul_ps(_mm_add_ps(cv, _mm_set1_ps(0.055)), _mm_set1_ps(1.0 / 1.055));
        let mut x = fastpow(0x3F4CCCCD, 0x4F55A7FB, arg);
        let arg2 = _mm_mul_ps(arg, arg);
        let arg4 = _mm_mul_ps(arg2, arg2);
        x = improve(x, arg4);
        x = improve(x, arg4);
        x = improve(x, arg4);
        let gte = _mm_mul_ps(x, _mm_mul_ps(x, x));
        let v = if c < 0.04045 { lt } else { gte };
        _mm_cvtss_f32(v)
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        hcsmith_core::topomesh::srgb_to_linearrgb(c)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn close_to_powf() {
        for i in 0..=100 {
            let c = i as f32 / 100.0;
            let a = srgb_to_linearrgb_simd(c);
            let b = hcsmith_core::topomesh::srgb_to_linearrgb(c);
            assert!((a - b).abs() < 1e-5, "{c} {a} {b}");
        }
    }
}
