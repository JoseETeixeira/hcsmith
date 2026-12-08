//! Exact Euclidean distance transform with nearest-feature indices, 2-D.
//!
//! Port of SciPy `ndimage.distance_transform_edt(..., return_indices=True)` (BSD-3-Clause):
//! `_ComputeFT` and `_VoronoiFT` in `scipy/ndimage/src/ni_morphology.c` (rank 2, no sampling).
//! The same tie rules give the same nearest feature, so a gutter fill copies the same texel.

/// Nearest zero element for each element of `foreground` (true = non-zero input).
/// Returns (feature row, feature col) per element (row major), and the distance.
/// When the image has no zero element, the features are -1 and the distances are infinite.
pub fn feature_transform(foreground: &[bool], w: usize, h: usize) -> (Vec<[i32; 2]>, Vec<f64>) {
    assert_eq!(foreground.len(), w * h);
    let mut ft = vec![[0i32; 2]; w * h];
    let mut f = vec![[0i32; 2]; w.max(h)];
    let mut g = vec![0usize; w.max(h)];
    // d = 0: each column, along the rows.
    let mut col = vec![[0i32; 2]; h];
    for x in 0..w {
        for y in 0..h {
            col[y] = if foreground[y * w + x] { [-1, ft[y * w + x][1]] } else { [y as i32, x as i32] };
        }
        voronoi(&mut col, [0, x as i32], 0, &mut f, &mut g);
        for y in 0..h {
            ft[y * w + x] = col[y];
        }
    }
    // d = 1: each row, along the columns.
    for y in 0..h {
        let row = &mut ft[y * w..(y + 1) * w];
        voronoi(row, [y as i32, 0], 1, &mut f, &mut g);
    }
    let mut dist = vec![f64::INFINITY; w * h];
    for y in 0..h {
        for x in 0..w {
            let p = ft[y * w + x];
            if p[0] >= 0 {
                let dy = (p[0] - y as i32) as f64;
                let dx = (p[1] - x as i32) as f64;
                dist[y * w + x] = (dy * dy + dx * dx).sqrt();
            }
        }
    }
    (ft, dist)
}

/// `_VoronoiFT` for rank 2. `line` holds the features along axis `d`; `coor` is the line position.
fn voronoi(line: &mut [[i32; 2]], coor: [i32; 2], d: usize, f: &mut [[i32; 2]], g: &mut [usize]) {
    let len = line.len();
    let o = 1 - d;
    f[..len].copy_from_slice(line);
    let mut l: isize = -1;
    for ii in 0..len {
        if f[ii][0] >= 0 {
            let fd = f[ii][d] as f64;
            let tw = (f[ii][o] - coor[o]) as f64;
            let w_r = tw * tw;
            while l >= 1 {
                let idx1 = g[l as usize];
                let f1 = f[idx1][d] as f64;
                let idx2 = g[l as usize - 1];
                let a = f1 - f[idx2][d] as f64;
                let b = fd - f1;
                let c = a + b;
                let cc = coor[o] as f64;
                let tu = f[idx2][o] as f64 - cc;
                let tv = f[idx1][o] as f64 - cc;
                let u_r = tu * tu;
                let v_r = tv * tv;
                if c * v_r - b * u_r - a * w_r - a * b * c <= 0.0 {
                    break;
                }
                l -= 1;
            }
            l += 1;
            g[l as usize] = ii;
        }
    }
    let maxl = l;
    if maxl >= 0 {
        let mut l: isize = 0;
        let dist = |k: usize, ii: usize| -> f64 {
            let mut s = 0.0;
            for jj in 0..2 {
                let t = if jj == d { (f[k][jj] - ii as i32) as f64 } else { (f[k][jj] - coor[jj]) as f64 };
                s += t * t;
            }
            s
        };
        for ii in 0..len {
            let mut delta1 = dist(g[l as usize], ii);
            while l < maxl {
                let delta2 = dist(g[l as usize + 1], ii);
                if delta1 <= delta2 {
                    break;
                }
                delta1 = delta2;
                l += 1;
            }
            line[ii] = f[g[l as usize]];
        }
    }
}

/// `projection_atlas.pad_maps`: each unoccupied texel within `padding` pixels takes all channels
/// of its nearest occupied texel. Returns the gutter texel count.
pub fn pad_maps(maps: &mut [&mut [f32]], channels: &[usize], occupied: &[bool], w: usize, h: usize, padding: usize) -> usize {
    let fg: Vec<bool> = occupied.iter().map(|o| !o).collect();
    let (ft, dist) = feature_transform(&fg, w, h);
    let mut n = 0;
    for i in 0..w * h {
        if fg[i] && dist[i] <= padding as f64 {
            n += 1;
            let src = ft[i][0] as usize * w + ft[i][1] as usize;
            for (m, &c) in maps.iter_mut().zip(channels) {
                for k in 0..c {
                    m[i * c + k] = m[src * c + k];
                }
            }
        }
    }
    n
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn brute_force_distance() {
        let (w, h) = (23, 17);
        let mut s = 12345u32;
        let fg: Vec<bool> = (0..w * h)
            .map(|_| {
                s = s.wrapping_mul(1103515245).wrapping_add(12345);
                (s >> 16) % 7 != 0
            })
            .collect();
        let (ft, d) = feature_transform(&fg, w, h);
        for y in 0..h {
            for x in 0..w {
                let mut best = f64::INFINITY;
                for yy in 0..h {
                    for xx in 0..w {
                        if !fg[yy * w + xx] {
                            let dd = (((yy as f64) - y as f64).powi(2) + ((xx as f64) - x as f64).powi(2)).sqrt();
                            best = best.min(dd);
                        }
                    }
                }
                assert_eq!(d[y * w + x], best);
                assert!(!fg[ft[y * w + x][0] as usize * w + ft[y * w + x][1] as usize]);
            }
        }
    }
}
