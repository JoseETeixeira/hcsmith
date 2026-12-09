//! Port of Blender 5.2 `blenlib/intern/convexhull_2d.cc` (Andrew's monotone chain hull with the
//! `USE_CONVEX_CROSS_PRODUCT_ENSURE` checks, and the rotating-calipers AABB fit).
//! f32 arithmetic as in Blender.

type F2 = [f32; 2];

fn sincos_rotate_cw_x(sc: F2, p: F2) -> f32 {
    (sc[0] * p[0]) + (sc[1] * p[1])
}

fn sincos_rotate_cw_y(sc: F2, p: F2) -> f32 {
    (sc[1] * p[0]) - (sc[0] * p[1])
}

fn is_left(p0: F2, p1: F2, p2: F2) -> f32 {
    ((p1[0] - p0[0]) * (p2[1] - p0[1])) - ((p2[0] - p0[0]) * (p1[1] - p0[1]))
}

fn stack_finalize(points: &[F2], r: &[i32], range: &mut [i32; 2]) {
    let mut bot = range[0];
    let mut top = range[1];
    while top - bot >= 2 {
        if is_left(points[r[(top - 1) as usize] as usize], points[r[bot as usize] as usize], points[r[top as usize] as usize]) >= 0.0 {
            top -= 1;
            continue;
        }
        if is_left(points[r[top as usize] as usize], points[r[(bot + 1) as usize] as usize], points[r[bot as usize] as usize]) >= 0.0 {
            bot += 1;
            continue;
        }
        break;
    }
    range[0] = bot;
    range[1] = top;
}

fn stack_push(points: &[F2], r: &mut [i32], top: &mut i32, index: i32) {
    while *top > 0 && is_left(points[r[(*top - 1) as usize] as usize], points[index as usize], points[r[*top as usize] as usize]) >= 0.0 {
        *top -= 1;
    }
    *top += 1;
    r[*top as usize] = index;
}

fn sorted_impl(points: &[F2], r: &mut [i32]) -> i32 {
    let n = points.len() as i32;
    let mut top: i32 = -1;
    let minmin = 0;
    let maxmax = n - 1;
    let xmin = points[0][0];
    let mut i = 1;
    while i <= maxmax {
        if points[i as usize][0] != xmin {
            break;
        }
        i += 1;
    }
    let minmax = i - 1;
    if minmax == maxmax {
        stack_push(points, r, &mut top, minmin);
        if points[minmax as usize][1] != points[minmin as usize][1] {
            stack_push(points, r, &mut top, minmax);
        }
        return top;
    }
    let xmax = points[maxmax as usize][0];
    i = maxmax - 1;
    while i >= 0 {
        if points[i as usize][0] != xmax {
            break;
        }
        i -= 1;
    }
    let maxmin = i + 1;

    stack_push(points, r, &mut top, minmin);
    i = minmax;
    loop {
        i += 1;
        if i > maxmin {
            break;
        }
        if i < maxmin && is_left(points[minmin as usize], points[maxmin as usize], points[i as usize]) >= 0.0 {
            continue;
        }
        while top > 0 {
            if is_left(points[r[(top - 1) as usize] as usize], points[r[top as usize] as usize], points[i as usize]) > 0.0 {
                break;
            }
            top -= 1;
        }
        stack_push(points, r, &mut top, i);
    }

    if maxmax != maxmin {
        stack_push(points, r, &mut top, maxmax);
    }
    let bot = top;
    i = maxmin;
    loop {
        i -= 1;
        if i < minmax {
            break;
        }
        if i > minmax && is_left(points[maxmax as usize], points[minmax as usize], points[i as usize]) >= 0.0 {
            continue;
        }
        while top > bot {
            if is_left(points[r[(top - 1) as usize] as usize], points[r[top as usize] as usize], points[i as usize]) > 0.0 {
                break;
            }
            top -= 1;
        }
        if points[i as usize][0] == points[r[0] as usize][0] && points[i as usize][1] == points[r[0] as usize][1] {
            return top;
        }
        stack_push(points, r, &mut top, i);
    }
    if minmax != minmin && r[0] != minmin {
        stack_push(points, r, &mut top, minmin);
    }
    top
}

/// `BLI_convexhull_2d`: writes hull indices (counter-clockwise) to `r_points` and returns the
/// count. As in Blender, the caller reads `r_points[0..count]`.
pub fn convexhull_2d(points: &[F2], r_points: &mut [i32]) -> usize {
    let n = points.len();
    if n < 2 {
        if n == 1 {
            r_points[0] = 0;
        }
        return n;
    }
    let mut map: Vec<i32> = (0..n as i32).collect();
    // std::sort (ascending Y, then X). Equal points keep an unspecified order in C++ too; their
    // coordinates are equal, so the hull geometry is the same.
    map.sort_unstable_by(|&a, &b| {
        let (pa, pb) = (points[a as usize], points[b as usize]);
        if pa[1] < pb[1] {
            std::cmp::Ordering::Less
        } else if pa[1] > pb[1] {
            std::cmp::Ordering::Greater
        } else if pa[0] < pb[0] {
            std::cmp::Ordering::Less
        } else if pa[0] > pb[0] {
            std::cmp::Ordering::Greater
        } else {
            std::cmp::Ordering::Equal
        }
    });
    let sorted: Vec<F2> = map.iter().map(|&i| points[i as usize]).collect();
    let top = sorted_impl(&sorted, r_points);
    let mut range = [0, top];
    stack_finalize(&sorted, r_points, &mut range);
    for i in range[0]..=range[1] {
        r_points[i as usize] = map[r_points[i as usize] as usize];
    }
    ((range[1] - range[0]) + 1) as usize
}

fn sincos_canonical(sc: F2) -> F2 {
    if sc[0] < 0.0 {
        if sc[1] < 0.0 {
            [-sc[0], -sc[1]]
        } else if sc[0] == -1.0 && sc[1] == 0.0 {
            [-sc[0], sc[1]]
        } else {
            [sc[1], -sc[0]]
        }
    } else if sc[1] < 0.0 {
        [-sc[1], sc[0]]
    } else if sc[0] == 0.0 && sc[1] == 1.0 {
        [sc[1], sc[0]]
    } else {
        sc
    }
}

#[derive(Clone, Copy, Default)]
struct AngleCanonical {
    sincos: F2,
    sincos_canonical: F2,
    index: i32,
}

fn angle_cmp(a: &AngleCanonical, b: &AngleCanonical) -> i32 {
    if a.sincos_canonical[0] < b.sincos_canonical[0] {
        return -1;
    }
    if a.sincos_canonical[0] > b.sincos_canonical[0] {
        return 1;
    }
    if a.sincos_canonical[1] > b.sincos_canonical[1] {
        return -1;
    }
    if a.sincos_canonical[1] < b.sincos_canonical[1] {
        return 1;
    }
    if a.index > b.index {
        return -1;
    }
    if a.index < b.index {
        return 1;
    }
    0
}

#[derive(Clone, Copy, Default)]
struct HullAngleStep {
    next: Option<usize>,
    angle: AngleCanonical,
    index: i32,
    index_max: i32,
}

struct HullAngleIter<'a> {
    axis_ordered: Option<usize>,
    /// `axis[axis * 2 + i]`.
    axis: [HullAngleStep; 4],
    points: &'a [F2],
}

/// `math::normalize_and_get_length` for float2.
fn normalize_and_get_length(v: F2) -> (F2, f32) {
    let len_sq = v[0] * v[0] + v[1] * v[1];
    if len_sq > 1.0e-35 {
        let len = len_sq.sqrt();
        ([v[0] / len, v[1] / len], len)
    } else {
        ([0.0, 0.0], 0.0)
    }
}

fn insert_ordered(h: &mut HullAngleIter, ins: usize) {
    let mut prev: Option<usize> = None;
    let mut iter = h.axis_ordered;
    while let Some(it) = iter {
        if angle_cmp(&h.axis[it].angle, &h.axis[ins].angle) > 0 {
            prev = Some(it);
            iter = h.axis[it].next;
        } else {
            break;
        }
    }
    match prev {
        None => h.axis_ordered = Some(ins),
        Some(p) => h.axis[p].next = Some(ins),
    }
    h.axis[ins].next = iter;
}

fn step_on_axis(points: &[F2], hs: &mut HullAngleStep) -> bool {
    let n = points.len() as i32;
    while hs.index != hs.index_max {
        let i_curr = hs.index;
        let i_next = (hs.index + 1) % n;
        let p0 = points[i_curr as usize];
        let p1 = points[i_next as usize];
        let (sc, len) = normalize_and_get_length([p1[0] - p0[0], p1[1] - p0[1]]);
        hs.index = i_next;
        if len != 0.0 {
            hs.angle.sincos = sc;
            hs.angle.sincos_canonical = sincos_canonical(sc);
            hs.angle.index = i_curr;
            return true;
        }
    }
    hs.index = -1;
    false
}

fn angle_iter_init(points: &[F2]) -> HullAngleIter<'_> {
    let n = points.len() as i32;
    let n1 = n - 1;
    let mut h = HullAngleIter { axis_ordered: None, axis: [HullAngleStep::default(); 4], points };
    let mut range = [[0.0f32; 2]; 2];
    for axis in 0..2 {
        range[axis][0] = points[0][axis];
        range[axis][1] = points[0][axis];
    }
    for i in 1..n {
        let p = points[i as usize];
        for axis in 0..2 {
            if range[axis][0] < p[axis] {
                range[axis][0] = p[axis];
                h.axis[axis * 2].index = i;
            }
            if range[axis][1] > p[axis] {
                range[axis][1] = p[axis];
                h.axis[axis * 2 + 1].index = i;
            }
        }
    }
    for axis in 0..2 {
        for i in 0..2 {
            let i_orig = h.axis[axis * 2 + i].index;
            let mut i_curr = i_orig;
            loop {
                let i_prev = (i_curr + n1) % n;
                if i_prev == i_orig {
                    break;
                }
                let a = points[i_curr as usize];
                let b = points[i_prev as usize];
                let (sc, len) = normalize_and_get_length([a[0] - b[0], a[1] - b[1]]);
                if len != 0.0 {
                    if sc[axis].abs() > 0.5 {
                        break;
                    }
                    if sincos_canonical(sc)[0] != 1.0 {
                        break;
                    }
                }
                i_curr = i_prev;
                h.axis[axis * 2 + i].index = i_curr;
            }
        }
    }
    h.axis[0].index_max = h.axis[2].index; // West to south.
    h.axis[2].index_max = h.axis[1].index; // South to east.
    h.axis[1].index_max = h.axis[3].index; // East to north.
    h.axis[3].index_max = h.axis[0].index; // North to west.
    for axis in 0..2 {
        for i in 0..2 {
            let k = axis * 2 + i;
            h.axis[k].angle.index = h.axis[k].index;
            let mut hs = h.axis[k];
            let ok = step_on_axis(points, &mut hs);
            h.axis[k] = hs;
            if ok {
                insert_ordered(&mut h, k);
            }
        }
    }
    h
}

fn angle_iter_step(h: &mut HullAngleIter) {
    let k = h.axis_ordered.unwrap();
    h.axis_ordered = h.axis[k].next;
    let mut hs = h.axis[k];
    let ok = step_on_axis(h.points, &mut hs);
    h.axis[k] = hs;
    if ok {
        insert_ordered(h, k);
    }
}

fn extent_on_axis(points: &[F2], axis: usize, sign: i32, sc: F2, index_p: &mut i32) -> f32 {
    let n = points.len() as i32;
    let index_init = *index_p;
    let mut index_best = index_init;
    let val = |p: F2| if axis == 0 { sincos_rotate_cw_x(sc, p) } else { sincos_rotate_cw_y(sc, p) };
    let mut value_best = val(points[index_best as usize]);
    for count in 1..n {
        let index_test = (index_init + count) % n;
        let value_test = val(points[index_test as usize]);
        if if sign == -1 { value_test > value_best } else { value_test < value_best } {
            break;
        }
        value_best = value_test;
        index_best = index_test;
    }
    *index_p = index_best;
    value_best
}

fn aabb_fit_hull(points: &[F2]) -> f32 {
    let mut area_best = f32::MAX;
    let mut sincos_best: F2 = [0.0, 1.0];
    let mut index_best = i32::MAX;
    let mut h = angle_iter_init(points);
    // bounds_index[axis] = (min, max).
    let mut bi = [[h.axis[1].angle.index, h.axis[0].angle.index], [h.axis[2].angle.index, h.axis[3].angle.index]];
    while let Some(k) = h.axis_ordered {
        let hs = h.axis[k];
        let sc = hs.angle.sincos_canonical;
        let b0min = extent_on_axis(points, 0, -1, sc, &mut bi[0][0]);
        let b0max = extent_on_axis(points, 0, 1, sc, &mut bi[0][1]);
        let b1min = extent_on_axis(points, 1, -1, sc, &mut bi[1][0]);
        let b1max = extent_on_axis(points, 1, 1, sc, &mut bi[1][1]);
        let area_test = (b0max - b0min) * (b1max - b1min);
        if area_test < area_best || (area_test == area_best && hs.angle.index < index_best) {
            area_best = area_test;
            sincos_best = hs.angle.sincos;
            index_best = hs.angle.index;
        }
        angle_iter_step(&mut h);
    }
    if area_best != f32::MAX {
        // `atan2(float, float)` in C++ resolves to the double overload, then narrows.
        (sincos_best[0] as f64).atan2(sincos_best[1] as f64) as f32
    } else {
        0.0
    }
}

/// `BLI_convexhull_aabb_fit_points_2d`: the angle that gives the smallest AABB.
pub fn convexhull_aabb_fit_points_2d(points: &[F2]) -> f32 {
    let mut index_map = vec![0i32; points.len()];
    let hull_num = convexhull_2d(points, &mut index_map);
    if hull_num > 1 {
        let hull: Vec<F2> = index_map[..hull_num].iter().map(|&i| points[i as usize]).collect();
        return aabb_fit_hull(&hull);
    }
    0.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn square_hull_and_fit() {
        let pts = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [0.5, 0.5]];
        let mut r = [0i32; 5];
        let n = convexhull_2d(&pts, &mut r);
        assert_eq!(n, 4);
        let a = convexhull_aabb_fit_points_2d(&pts);
        assert!(a.abs() < 1e-6 || (a.abs() - std::f32::consts::FRAC_PI_2).abs() < 1e-6, "{a}");
        // A 45 degree rotated rectangle.
        let c = std::f32::consts::FRAC_1_SQRT_2;
        let rect = [[0.0, 0.0], [2.0 * c, 2.0 * c], [2.0 * c - c, 2.0 * c + c], [-c, c]];
        let a = convexhull_aabb_fit_points_2d(&rect);
        assert!(((a.abs() - std::f32::consts::FRAC_PI_4).abs()) < 1e-5, "{a}");
    }
}
