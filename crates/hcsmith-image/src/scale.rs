//! `IMB_scale` (Blender 5.2 source/blender/imbuf/intern/scaling.cc): the box filter that
//! `Image.scale()` uses (`BKE_image_scale` calls `IMB_scale(ibuf, w, h, IMBScaleFilter::Box,
//! false)`), and the nearest filter.
//!
//! The box filter is two passes: x (down: `scale_down_x_func`, up: `scale_up_x_func`) into a
//! temporary buffer of the source type, then y. Byte buffers round with `math::round` (half away
//! from zero) after each pass. All arithmetic is f32 in the source order.

/// Pixel type of a buffer pass: 4 x u8 (byte buffer) or N x f32.
trait Px: Copy {
    fn load(src: &[Self], i: usize, ch: usize) -> [f32; 4];
    fn store(dst: &mut [Self], i: usize, ch: usize, v: [f32; 4]);
}

impl Px for u8 {
    #[inline]
    fn load(src: &[u8], i: usize, _ch: usize) -> [f32; 4] {
        let o = i * 4;
        match src.get(o..o + 4) {
            Some(p) => [p[0] as f32, p[1] as f32, p[2] as f32, p[3] as f32],
            None => [0.0; 4],
        }
    }
    #[inline]
    fn store(dst: &mut [u8], i: usize, _ch: usize, v: [f32; 4]) {
        let o = i * 4;
        for c in 0..4 {
            // uchar4(math::round(pix)): float -> int conversion of the rounded value.
            dst[o + c] = v[c].round() as i32 as u8;
        }
    }
}

impl Px for f32 {
    #[inline]
    fn load(src: &[f32], i: usize, ch: usize) -> [f32; 4] {
        let o = i * ch;
        let Some(p) = src.get(o..o + ch) else { return [0.0; 4] };
        match ch {
            1 => [p[0]; 4],
            2 => [p[0], p[1], 0.0, 1.0],
            3 => [p[0], p[1], p[2], 1.0],
            _ => [p[0], p[1], p[2], p[3]],
        }
    }
    #[inline]
    fn store(dst: &mut [f32], i: usize, ch: usize, v: [f32; 4]) {
        let o = i * ch;
        dst[o..o + ch].copy_from_slice(&v[..ch]);
    }
}

#[inline]
fn add4(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]]
}
#[inline]
fn sub4(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2], a[3] - b[3]]
}
#[inline]
fn mul4(a: [f32; 4], s: f32) -> [f32; 4] {
    [a[0] * s, a[1] * s, a[2] * s, a[3] * s]
}
#[inline]
fn smul4(s: f32, a: [f32; 4]) -> [f32; 4] {
    [s * a[0], s * a[1], s * a[2], s * a[3]]
}
#[inline]
fn neg4(a: [f32; 4]) -> [f32; 4] {
    [-a[0], -a[1], -a[2], -a[3]]
}

/// Down-scale along one axis. `lines` lines of `n_in` pixels to `n_out` pixels; pixel `k` of
/// line `l` is at index `l * line_step + k * px_step` (the same index in source and destination
/// strides of the pass). Reads past the line continue in memory like the C pointer walk.
#[allow(clippy::too_many_arguments)]
fn down<T: Px>(src: &[T], dst: &mut [T], ch: usize, n_in: usize, n_out: usize, lines: usize, src_idx: impl Fn(usize, usize) -> usize, dst_idx: impl Fn(usize, usize) -> usize) {
    let add = (n_in as f32 - 0.01f32) / n_out as f32;
    let inv_add = 1.0f32 / add;
    for l in 0..lines {
        let mut k = 0usize;
        let mut sample = 0.0f32;
        let mut val = [0.0f32; 4];
        for x in 0..n_out {
            let mut nval = mul4(neg4(val), sample);
            sample += add;
            while sample >= 1.0 {
                sample -= 1.0;
                nval = add4(nval, T::load(src, src_idx(l, k), ch));
                k += 1;
            }
            val = T::load(src, src_idx(l, k), ch);
            k += 1;
            let pix = mul4(add4(nval, smul4(sample, val)), inv_add);
            T::store(dst, dst_idx(l, x), ch, pix);
            sample -= 1.0;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn up<T: Px>(src: &[T], dst: &mut [T], ch: usize, n_in: usize, n_out: usize, lines: usize, src_idx: impl Fn(usize, usize) -> usize, dst_idx: impl Fn(usize, usize) -> usize) {
    let add = (n_in as f32 - 0.001f32) / n_out as f32;
    if n_in == 1 {
        for l in 0..lines {
            for x in 0..n_out {
                let v = T::load(src, src_idx(l, 0), ch);
                T::store(dst, dst_idx(l, x), ch, v);
            }
        }
        return;
    }
    for l in 0..lines {
        let mut sample = -0.5f32 + add * 0.5f32;
        let mut counter = 0usize;
        let mut k = 0usize;
        let mut val = T::load(src, src_idx(l, 0), ch);
        let mut nval = T::load(src, src_idx(l, 1), ch);
        let mut diff = sub4(nval, val);
        if n_in > 2 {
            k += 2;
            counter += 2;
        }
        for x in 0..n_out {
            if sample >= 1.0 {
                sample -= 1.0;
                val = nval;
                nval = T::load(src, src_idx(l, k), ch);
                diff = sub4(nval, val);
                if counter + 1 < n_in {
                    k += 1;
                    counter += 1;
                }
            }
            let pix = add4(val, smul4(sample.max(0.0), diff));
            T::store(dst, dst_idx(l, x), ch, pix);
            sample += add;
        }
    }
}

/// `imb_scale_box` for one buffer type.
fn scale_box<T: Px + Default>(src: &[T], sw: usize, sh: usize, ch: usize, dw: usize, dh: usize) -> Vec<T> {
    let stride = if std::mem::size_of::<T>() == 1 { 4 } else { ch };
    let mut tmp = vec![T::default(); stride * dw * sh];
    // x pass: line = row y, pixel k at y * sw + k (source) and y * dw + x (temp).
    if dw < sw {
        down(src, &mut tmp, ch, sw, dw, sh, |l, k| l * sw + k, |l, x| l * dw + x);
    } else {
        up(src, &mut tmp, ch, sw, dw, sh, |l, k| l * sw + k, |l, x| l * dw + x);
    }
    let mut dst = vec![T::default(); stride * dw * dh];
    // y pass: line = column x, pixel k at k * dw + x. The C code writes `dst_ptr += ibufx` with
    // ibufx = the temp width (= dw), so the destination index is y * dw + x.
    if dh < sh {
        down(&tmp, &mut dst, ch, sh, dh, dw, |l, k| k * dw + l, |l, y| y * dw + l);
    } else {
        up(&tmp, &mut dst, ch, sh, dh, dw, |l, k| k * dw + l, |l, y| y * dw + l);
    }
    dst
}

/// Box scale of a byte buffer (4 x u8, `w * h` pixels).
pub fn box_u8(src: &[u8], w: usize, h: usize, nw: usize, nh: usize) -> Vec<u8> {
    scale_box(src, w, h, 4, nw, nh)
}

/// Box scale of a float buffer (`channels` x f32).
pub fn box_f32(src: &[f32], w: usize, h: usize, channels: usize, nw: usize, nh: usize) -> Vec<f32> {
    scale_box(src, w, h, channels, nw, nh)
}

/// Nearest scale (`scale_nearest`, 16.16 fixed point) of `px` elements of `elem` values each.
pub fn nearest<T: Copy>(src: &[T], w: usize, h: usize, elem: usize, nw: usize, nh: usize) -> Vec<T> {
    const FRAC: u32 = 16;
    let stepx = (((w as i64) << FRAC) + nw as i64 / 2) / nw as i64;
    let stepy = (((h as i64) << FRAC) + nh as i64 / 2) / nh as i64;
    let mut out = Vec::with_capacity(nw * nh * elem);
    let mut posy: i64 = 0;
    for _ in 0..nh {
        let row = (posy >> FRAC) as usize * w;
        let mut posx: i64 = 0;
        for _ in 0..nw {
            let i = (row + (posx >> FRAC) as usize) * elem;
            out.extend_from_slice(&src[i..i + elem]);
            posx += stepx;
        }
        posy += stepy;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn box_keeps_flat_colour() {
        let src: Vec<u8> = (0..16 * 8).flat_map(|_| [10u8, 200, 30, 255]).collect();
        for (nw, nh) in [(4, 2), (32, 16), (5, 3), (16, 8)] {
            let d = box_u8(&src, 16, 8, nw, nh);
            assert_eq!(d.len(), nw * nh * 4);
            assert!(d.chunks(4).all(|p| p == [10, 200, 30, 255]), "{nw}x{nh}");
        }
    }
}
