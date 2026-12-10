//! Contact stage (hcsmith code): plant intervals from foot height and speed, pinned plants, and short lifted steps
//! in place of the slow ground glides of the model output.
//!
//! 1. Ground frames of a foot: the ankle or the toe is within `band` (0.03 x height, the foot_skate rule) of its
//!    lowest point. Short gaps (2 frames or less, foot still near the ground) are bridged; runs of 1 frame are dropped.
//! 2. Each ground run is cut at the key frames into parts. The two ends of a part get an anchor: the key pose at a
//!    key, else the model foot at that end. A part whose anchors are within `slide_m` is one plant (the anchor is the
//!    key, or the frame of the lowest horizontal speed when the part has no key). A part whose anchors are further
//!    apart is plant -> step -> plant.
//! 3. A step is short: `d = clamp(ceil(dist x fps / swing_speed) + 2, min_swing, max_swing)` frames, centred at the frame
//!    of 50 % model travel (the speed peak of the model slide). The foot lifts on an arc (top: `lift` = 8-12 cm above
//!    the higher end). It moves up and down only while it is in the ground band (`u0`), and horizontally (quintic
//!    ease) and in rotation above it; the rest of the part holds the plants.
//! 4. The step windows of the two feet do not overlap the step windows and the model swings of the other foot
//!    (`support` frames of double support), if the parts have room: a step moves or gets shorter, and a placed step
//!    of the other foot can move too (joint search). Else the step stays and is marked `overlap`.
//! 5. Frames outside the plants and steps (the model lifts the foot, or no ground run) keep the model motion with a
//!    smooth correction between the fixed frames. Key frames are fixed with no correction.
//! 6. (C3) Large foot yaw: the signed yaw of a step comes from the model foot path (the foot turns the same way as the
//!    body, not the short way). A step with more than `yaw_spread` of yaw turns the foot over the full window; a step
//!    with more than `max_step_yaw` becomes sub-steps (anchors on the arc of the turn), so that the yaw is spread over
//!    the part and the two feet take turns. A turning step lifts on a soft arc (sin^2: no knee jump at lift-off).
//! 7. (C3) In-place loops: `motion_inbetween` with `travel_mps` runs the model and this stage in travel space (the key
//!    roots moved by travel x time) and takes the travel off after them, so a planted foot slides back at the travel
//!    speed in the in-place clip.

use crate::xf::{self, Q, Tf, V3};
use std::ops::Mul;

/// Planner settings.
#[derive(Clone, Copy, Debug)]
pub struct Params {
    pub fps: f32,
    /// Ground band height (m): 0.03 x the rig height.
    pub band: f32,
    /// A part whose anchors are further apart than this (m) is a step.
    pub slide_m: f32,
    /// Mean horizontal speed of a step (m/s).
    pub swing_speed: f32,
    pub min_swing: usize,
    pub max_swing: usize,
    /// Frames of double support between the step windows of the two feet.
    pub support: usize,
    /// (C3) A step with more foot yaw than this (rad) turns the foot with the signed path yaw over the full window.
    pub yaw_spread: f32,
    /// (C3) A step with more foot yaw than this (rad) becomes sub-steps of this yaw or less.
    pub max_step_yaw: f32,
    /// (C3) Mean foot yaw speed of a step (rad per frame): sets the shortest window of a turning step.
    pub yaw_rate: f32,
    /// (C4) Frames over which a plant hands the foot back to the model at a lift-off (the end of a ground run that
    /// is not a key) and takes it over at a touch-down (the start of a ground run that is not a key). 0 = C3.
    pub release: usize,
}

impl Params {
    pub fn new(fps: f32, band: f32) -> Params {
        Params {
            fps,
            band,
            slide_m: 0.05,
            swing_speed: 1.6,
            min_swing: 5,
            max_swing: 10,
            support: 2,
            yaw_spread: 100f32.to_radians(),
            max_step_yaw: 100f32.to_radians(),
            yaw_rate: 15f32.to_radians(),
            release: 0,
        }
    }
}

/// Foot motion of one leg in world space: the ankle (foot bone) transform per frame and the toe height.
pub struct Track<'a> {
    pub foot: &'a [Tf],
    pub toe_z: Option<&'a [f32]>,
}

/// One planned step: the foot holds `a` until `w0`, moves in `w0..=w1`, holds `b` from `w1` on. `lo..=hi` is the part
/// (the window can move inside it).
#[derive(Clone, Debug)]
pub struct Step {
    pub lo: usize,
    pub hi: usize,
    pub w0: usize,
    pub w1: usize,
    /// Centre wanted by the model travel.
    pub centre: usize,
    pub a: Tf,
    pub b: Tf,
    pub lift: f32,
    /// Part of the window (each end) in which the foot moves only up or down: it leaves and enters the ground band
    /// vertically, so a planted contact does not slide.
    pub u0: f32,
    /// The window overlaps a swing of the other foot (no room).
    pub overlap: bool,
    /// (C3) Signed foot yaw about up (rad) of a turning step; `None` = the C2 rotation (slerp).
    pub yaw: Option<f32>,
}

/// Plan of one leg.
#[derive(Clone, Debug, Default)]
pub struct LegPlan {
    pub ground: Vec<bool>,
    /// Plants: (first frame, last frame, anchor, end anchor, anchor frame). A plant between two keys within `slide_m`
    /// has `Some(end anchor)` (a linear blend from the first to the last frame).
    pub plants: Vec<(usize, usize, Tf, Option<Tf>, usize)>,
    pub steps: Vec<Step>,
    /// (C4) `Params::release` of the plan.
    pub release: usize,
}

fn smootherstep(u: f32) -> f32 {
    let u = u.clamp(0.0, 1.0);
    u * u * u * (u * (u * 6.0 - 15.0) + 10.0)
}

fn smoothstep(u: f32) -> f32 {
    let u = u.clamp(0.0, 1.0);
    u * u * (3.0 - 2.0 * u)
}

fn hdist(a: V3, b: V3) -> f32 {
    (a[0] - b[0]).hypot(a[1] - b[1])
}

fn qslerp(a: Q, b: Q, t: f32) -> Q {
    let b = if a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w < 0.0 { Q::new(-b.x, -b.y, -b.z, -b.w) } else { b };
    a.slerp(b, t).normalize()
}

/// Twist angle (rad, -pi..pi) of a world rotation about up (+Z).
pub fn twist_z(q: Q) -> f32 {
    let a = 2.0 * q.z.atan2(q.w);
    let pi = std::f32::consts::PI;
    if a > pi { a - 2.0 * pi } else if a < -pi { a + 2.0 * pi } else { a }
}

/// Signed yaw (rad) of the model foot from frame `a` to frame `b`: the sum of the frame-to-frame twists about up, so a
/// turn of 180 deg or more keeps its direction.
pub fn path_yaw(foot: &[Tf], a: usize, b: usize) -> f32 {
    (a + 1..=b).map(|f| twist_z(foot[f].q.mul(foot[f - 1].q.inverse()))).sum()
}

/// Rotation from `a` to `b` that turns by the signed `yaw` about up: the yaw is linear in `h`, the rest is a slerp.
pub fn turn(a: Q, b: Q, yaw: f32, h: f32) -> Q {
    let up = [0.0, 0.0, 1.0];
    let rest = Q::from_axis_angle(up, -yaw).mul(b).normalize();
    Q::from_axis_angle(up, yaw * h).mul(qslerp(a, rest, h)).normalize()
}

/// Point at fraction `u` of the turn by `yaw` that moves `a` to `b` (a rigid turn about a fixed up axis; the height is
/// linear). For a small yaw the straight line.
fn arc_point(a: V3, b: V3, yaw: f32, u: f32) -> V3 {
    let (s, c) = yaw.sin_cos();
    let det = 2.0 * (1.0 - c);
    let z = a[2] + (b[2] - a[2]) * u;
    if det < 1e-3 {
        let p = xf::lerp(a, b, u);
        return [p[0], p[1], z];
    }
    // (I - R) centre = b - R a
    let ra = [c * a[0] - s * a[1], s * a[0] + c * a[1]];
    let r = [b[0] - ra[0], b[1] - ra[1]];
    let cx = ((1.0 - c) * r[0] - s * r[1]) / det;
    let cy = (s * r[0] + (1.0 - c) * r[1]) / det;
    let (su, cu) = (yaw * u).sin_cos();
    let (dx, dy) = (a[0] - cx, a[1] - cy);
    [cx + cu * dx - su * dy, cy + su * dx + cu * dy, z]
}

/// One step in the part `lo..=hi` from `fa` to `fb`, its window centred at `centre`.
fn make_step(lo: usize, hi: usize, fa: Tf, fb: Tf, centre: usize, yaw: Option<f32>, p: &Params) -> Step {
    let dist = hdist(fa.p, fb.p);
    // Horizontal frames at swing_speed, plus one frame to lift and one to set down; a turning step also needs
    // yaw / yaw_rate frames.
    let mut d = (dist * p.fps / p.swing_speed).ceil() as usize + 2;
    if let Some(y) = yaw {
        d = d.max((y.abs() / p.yaw_rate).ceil() as usize);
    }
    let d = d.clamp(p.min_swing, p.max_swing).min(hi - lo - 2);
    let (w0, w1) = place(lo, hi, d, centre);
    let lift = (0.25 * dist + 0.07).clamp(0.08, 0.12);
    let top = fa.p[2].max(fb.p[2]) + lift - 0.5 * (fa.p[2] + fb.p[2]);
    let r = ((p.band + 0.005) / top).min(1.0);
    // The foot leaves the band at u0: sin(pi u0) = r (C2 arc), sin^2(pi u0) = r (soft arc of a turning step).
    let u0 = ((if yaw.is_some() { r.sqrt() } else { r }).asin() / std::f32::consts::PI).min(0.3);
    Step { lo, hi, w0, w1, centre, a: fa, b: fb, lift, u0, overlap: false, yaw }
}

/// Ground frames of one foot (step 1). A key frame near the ground (2 x band) joins the next ground run when the
/// frames between them are near the ground too (a small heel lift before a key does not end the plant).
pub fn ground_frames(t: &Track, band: f32, keys: &[usize]) -> Vec<bool> {
    let n = t.foot.len();
    let hb = t.foot.iter().map(|x| x.p[2]).fold(f32::INFINITY, f32::min);
    let tb = t.toe_z.map(|z| z.iter().copied().fold(f32::INFINITY, f32::min));
    let mut g: Vec<bool> = (0..n).map(|f| t.foot[f].p[2] <= hb + band || matches!((t.toe_z, tb), (Some(z), Some(b)) if z[f] <= b + band)).collect();
    // Bridge short gaps where the foot stays near the ground.
    let mut f = 0;
    while f < n {
        if !g[f] {
            let s = f;
            while f + 1 < n && !g[f + 1] {
                f += 1;
            }
            let near = (s..=f).all(|i| t.foot[i].p[2] <= hb + 2.0 * band);
            if s > 0 && f + 1 < n && f + 1 - s <= 2 && near {
                g[s..=f].iter_mut().for_each(|x| *x = true);
            }
        }
        f += 1;
    }
    let near = |f: usize| t.foot[f].p[2] <= hb + 2.0 * band || matches!((t.toe_z, tb), (Some(z), Some(b)) if z[f] <= b + 2.0 * band);
    for &k in keys.iter().filter(|&&k| k < n) {
        if g[k] || !near(k) {
            continue;
        }
        for dir in [-1i64, 1] {
            let mut f = k as i64 + dir;
            while f >= 0 && (f as usize) < n && !g[f as usize] && near(f as usize) {
                f += dir;
            }
            if f >= 0 && (f as usize) < n && g[f as usize] {
                let (a, b) = if dir < 0 { (f as usize + 1, k) } else { (k, f as usize - 1) };
                g[a..=b].iter_mut().for_each(|x| *x = true);
            }
        }
    }
    // Drop ground runs of one frame.
    for f in 0..n {
        if g[f] && (f == 0 || !g[f - 1]) && (f + 1 == n || !g[f + 1]) {
            g[f] = false;
        }
    }
    g
}

fn runs(mask: &[bool]) -> Vec<(usize, usize)> {
    let mut out = vec![];
    let mut f = 0;
    while f < mask.len() {
        if mask[f] {
            let s = f;
            while f + 1 < mask.len() && mask[f + 1] {
                f += 1;
            }
            out.push((s, f));
        }
        f += 1;
    }
    out
}

/// Horizontal speed (m/s) per frame, central difference.
pub fn hspeed(foot: &[Tf], fps: f32) -> Vec<f32> {
    let n = foot.len();
    (0..n)
        .map(|f| {
            let (a, b) = (f.saturating_sub(1), (f + 1).min(n - 1));
            if b == a { 0.0 } else { hdist(foot[b].p, foot[a].p) / (b - a) as f32 * fps }
        })
        .collect()
}

/// Plan of one leg (steps 1-3). `keys` are the key frames (sorted, 0-based).
pub fn plan_leg(t: &Track, keys: &[usize], p: &Params) -> LegPlan {
    let n = t.foot.len();
    let ground = ground_frames(t, p.band, keys);
    let speed = hspeed(t.foot, p.fps);
    let mut plan = LegPlan { ground: ground.clone(), release: p.release, ..Default::default() };
    for (s, e) in runs(&ground) {
        let mut cuts = vec![s];
        cuts.extend(keys.iter().copied().filter(|&k| k > s && k < e));
        cuts.push(e);
        for w in cuts.windows(2) {
            let (a, b) = (w[0], w[1]);
            if b <= a {
                continue;
            }
            let (ka, kb) = (keys.contains(&a), keys.contains(&b));
            let (fa, fb) = (t.foot[a], t.foot[b]);
            let dist = hdist(fa.p, fb.p);
            if dist <= p.slide_m {
                let af = match (ka, kb) {
                    (true, true) => {
                        plan.plants.push((a, b, fa, Some(fb), a));
                        continue;
                    }
                    (true, false) => a,
                    (false, true) => b,
                    (false, false) => (a..=b).min_by(|&x, &y| speed[x].total_cmp(&speed[y])).unwrap(),
                };
                plan.plants.push((a, b, t.foot[af], None, af));
                continue;
            }
            if b - a < p.min_swing + 2 {
                // No room for a step: the model motion stays between the two anchors (they are fixed frames).
                continue;
            }
            // (C3) Signed foot yaw of the part, from the model path.
            let yaw = path_yaw(t.foot, a, b);
            if yaw.abs() > p.max_step_yaw {
                let mut k = (yaw.abs() / p.max_step_yaw).ceil() as usize;
                while k > 1 && b - a < k * (p.min_swing + 2 + p.support) {
                    k -= 1;
                }
                if k > 1 {
                    // Sub-steps: equal sub-parts, anchors on the arc of the turn, the yaw spread in equal parts.
                    let anchor = |j: usize| {
                        if j == 0 {
                            fa
                        } else if j == k {
                            fb
                        } else {
                            let u = j as f32 / k as f32;
                            Tf::new(arc_point(fa.p, fb.p, yaw, u), turn(fa.q, fb.q, yaw, u))
                        }
                    };
                    for i in 0..k {
                        let (lo, hi) = (a + (b - a) * i / k, a + (b - a) * (i + 1) / k);
                        plan.steps.push(make_step(lo, hi, anchor(i), anchor(i + 1), (lo + hi) / 2, Some(yaw / k as f32), p));
                    }
                    continue;
                }
            }
            // Centre: 50 % of the model travel.
            let mut acc = vec![0f32; b + 1 - a];
            for f in a + 1..=b {
                acc[f - a] = acc[f - 1 - a] + hdist(t.foot[f].p, t.foot[f - 1].p);
            }
            let total = acc[b - a].max(1e-6);
            let centre = a + acc.iter().position(|&x| x >= 0.5 * total).unwrap_or((b - a) / 2);
            plan.steps.push(make_step(a, b, fa, fb, centre, (yaw.abs() > p.yaw_spread).then_some(yaw), p));
        }
    }
    let _ = n;
    plan
}

/// Window of `d` frames centred at `c`, inside `lo+1 ..= hi-1`.
fn place(lo: usize, hi: usize, d: usize, c: usize) -> (usize, usize) {
    let w0 = c.saturating_sub(d / 2).clamp(lo + 1, (hi - 1).saturating_sub(d).max(lo + 1));
    (w0, (w0 + d).min(hi - 1))
}

/// A step window: first and last frame.
type Win = (usize, usize);

/// Step 4: moves the step windows so that the feet are not in the air together: not in a step window or a model swing
/// (frames that are not ground) of the other foot, with `support` frames between. The steps are placed in time order,
/// each as near to its wanted centre as possible (a shorter window costs 2 frames per frame). If a step has no room,
/// one placed step of the other foot moves too (joint search, lowest total cost). Else the step keeps its window and
/// is marked `overlap`.
pub fn separate(plans: &mut [LegPlan; 2], p: &Params) {
    let swing: [Vec<bool>; 2] = [plans[0].ground.iter().map(|g| !g).collect(), plans[1].ground.iter().map(|g| !g).collect()];
    let mut order: Vec<(usize, usize)> = (0..2).flat_map(|l| (0..plans[l].steps.len()).map(move |i| (l, i))).collect();
    order.sort_by_key(|&(l, i)| plans[l].steps[i].centre);
    let wanted: [Vec<usize>; 2] = [plans[0].steps.iter().map(|s| s.w1 - s.w0).collect(), plans[1].steps.iter().map(|s| s.w1 - s.w0).collect()];
    let mut placed: [Vec<usize>; 2] = [vec![], vec![]];
    let clash = |a0: usize, a1: usize, b0: usize, b1: usize| a0.saturating_sub(p.support) <= b1 && b0 <= a1 + p.support;
    // Window (w0, w1) of `leg` is free of the placed steps of the other leg (except `skip`) and of its model swings.
    let free = |plans: &[LegPlan; 2], placed: &[Vec<usize>; 2], leg: usize, w0: usize, w1: usize, skip: Option<usize>| {
        let o = 1 - leg;
        let (s, e) = (w0.saturating_sub(p.support), (w1 + p.support).min(swing[o].len() - 1));
        !placed[o].iter().filter(|&&j| Some(j) != skip).any(|&j| clash(w0, w1, plans[o].steps[j].w0, plans[o].steps[j].w1))
            && !(s..=e).any(|f| swing[o][f])
    };
    // Candidate windows of a step, by cost.
    let cands = |st: &Step, d0: usize| {
        let mut v: Vec<(usize, usize, usize)> = vec![];
        for d in p.min_swing.min(d0)..=d0 {
            for w0 in st.lo + 1..st.hi {
                if w0 + d < st.hi {
                    v.push((w0, w0 + d, ((w0 + d / 2) as i64 - st.centre as i64).unsigned_abs() as usize + 2 * (d0 - d)));
                }
            }
        }
        v.sort_by_key(|c| c.2);
        v
    };
    for (l, i) in order {
        let st = plans[l].steps[i].clone();
        let mine = cands(&st, wanted[l][i]);
        if let Some(&(a, b, _)) = mine.iter().find(|c| free(plans, &placed, l, c.0, c.1, None)) {
            plans[l].steps[i].w0 = a;
            plans[l].steps[i].w1 = b;
            placed[l].push(i);
            continue;
        }
        let o = 1 - l;
        // (step of the other leg, my window, its window, cost)
        let mut best: Option<(usize, Win, Win, usize)> = None;
        for &j in &placed[o] {
            let t = plans[o].steps[j].clone();
            if t.hi <= st.lo || st.hi <= t.lo {
                continue;
            }
            let theirs = cands(&t, wanted[o][j]);
            for &(a, b, c1) in &mine {
                if best.as_ref().is_some_and(|x| c1 >= x.3) {
                    break;
                }
                if !free(plans, &placed, l, a, b, Some(j)) {
                    continue;
                }
                for &(x, y, c2) in &theirs {
                    if best.as_ref().is_some_and(|z| c1 + c2 >= z.3) {
                        break;
                    }
                    if !clash(a, b, x, y) && free(plans, &placed, o, x, y, None) {
                        best = Some((j, (a, b), (x, y), c1 + c2));
                        break;
                    }
                }
            }
        }
        match best {
            Some((j, (a, b), (x, y), _)) => {
                plans[l].steps[i].w0 = a;
                plans[l].steps[i].w1 = b;
                plans[o].steps[j].w0 = x;
                plans[o].steps[j].w1 = y;
            }
            None => plans[l].steps[i].overlap = true,
        }
        placed[l].push(i);
    }
}

/// Step 5: the foot target per frame. `None` = no change (the model frame is kept).
pub fn render(t: &Track, keys: &[usize], plan: &LegPlan) -> Vec<Option<Tf>> {
    let n = t.foot.len();
    let mut fixed: Vec<Option<Tf>> = vec![None; n];
    for &(a, b, anchor, end, _) in &plan.plants {
        for (f, slot) in fixed.iter_mut().enumerate().take(b + 1).skip(a) {
            *slot = Some(match end {
                // Two keys within slide_m: a linear blend keeps both keys.
                Some(e) => {
                    let u = (f - a) as f32 / (b - a).max(1) as f32;
                    Tf::new(xf::lerp(anchor.p, e.p, u), qslerp(anchor.q, e.q, u))
                }
                None => {
                    // (C4) Release / take-over: 0 = the anchor, 1 = the model foot.
                    let w = release_weight(plan, keys, a, b, f);
                    if w > 0.0 { Tf::new(xf::lerp(anchor.p, t.foot[f].p, w), qslerp(anchor.q, t.foot[f].q, w)) } else { anchor }
                }
            });
        }
    }
    for s in &plan.steps {
        for (f, slot) in fixed.iter_mut().enumerate().take(s.hi + 1).skip(s.lo) {
            *slot = Some(if f <= s.w0 {
                s.a
            } else if f >= s.w1 {
                s.b
            } else {
                let u = (f - s.w0) as f32 / (s.w1 - s.w0) as f32;
                let h = smootherstep((u - s.u0) / (1.0 - 2.0 * s.u0));
                let mut pos = xf::lerp(s.a.p, s.b.p, h);
                // The arc top is `lift` above the higher end (a raised heel at one end must not cut the band).
                let top = s.a.p[2].max(s.b.p[2]) + s.lift - (s.a.p[2] + (s.b.p[2] - s.a.p[2]) * 0.5);
                let arc = (std::f32::consts::PI * u).sin();
                pos[2] += top * if s.yaw.is_some() { arc * arc } else { arc };
                let q = match s.yaw {
                    None => qslerp(s.a.q, s.b.q, h),
                    // (C3) A turning step turns over the full window (the yaw is not packed into the horizontal part).
                    Some(y) => turn(s.a.q, s.b.q, y, smoothstep(u)),
                };
                Tf::new(pos, q)
            });
        }
    }
    for &k in keys {
        if k < n {
            fixed[k] = Some(t.foot[k]);
        }
    }
    // Free frames: the model motion plus a smooth correction between the fixed frames around them.
    let anchors: Vec<usize> = (0..n).filter(|&f| fixed[f].is_some()).collect();
    let corr = |f: usize| {
        let x = fixed[f].unwrap();
        (xf::sub(x.p, t.foot[f].p), x.q.mul(t.foot[f].q.inverse()).normalize())
    };
    let mut out = fixed.clone();
    for f in 0..n {
        if fixed[f].is_some() {
            continue;
        }
        let prev = anchors.iter().rev().find(|&&x| x < f).copied();
        let next = anchors.iter().find(|&&x| x > f).copied();
        let (dp, dq) = match (prev, next) {
            (Some(a), Some(b)) => {
                let ((pa, qa), (pb, qb)) = (corr(a), corr(b));
                let u = smoothstep((f - a) as f32 / (b - a) as f32);
                (xf::lerp(pa, pb, u), qslerp(qa, qb, u))
            }
            (Some(a), None) => corr(a),
            (None, Some(b)) => corr(b),
            (None, None) => continue,
        };
        let m = t.foot[f];
        out[f] = Some(Tf::new(xf::add(m.p, dp), dq.mul(m.q).normalize()));
    }
    out
}

/// (C4) Weight of the model foot in frame `f` of the plant `a..=b` (no end anchor): it rises to 1 over the last
/// `release` frames when `b` is a lift-off (the last frame of a ground run, not a key), and falls from 1 over the
/// first `release` frames when `a` is a touch-down (the first frame of a ground run, not a key, not frame 0).
pub fn release_weight(plan: &LegPlan, keys: &[usize], a: usize, b: usize, f: usize) -> f32 {
    let r = plan.release;
    if r == 0 || b <= a {
        return 0.0;
    }
    let n = plan.ground.len();
    let lift_off = !keys.contains(&b) && b + 1 < n && !plan.ground[b + 1];
    let touch_down = !keys.contains(&a) && a > 0 && !plan.ground[a - 1];
    // Both ends blend: each blend takes at most half of the plant (the middle holds the anchor).
    let r = if lift_off && touch_down { r.min((b - a) / 2) } else { r.min(b - a) };
    let mut w = 0f32;
    if lift_off && f + r > b {
        w = w.max(smoothstep((f + r - b) as f32 / (r + 1) as f32));
    }
    if touch_down && f < a + r {
        w = w.max(smoothstep((a + r - f) as f32 / (r + 1) as f32));
    }
    w
}

/// Source of the toe (local rotations of the toe bone and its children) per frame: `(i, j, w)` = the model toe of
/// frame `i` blended to the one of frame `j` by `w`; `None` = the model toe of the frame. In a plant the toe holds the
/// anchor frame (the toe tips do not slide); in a step it turns from the first to the second anchor.
pub fn toe_sources(n: usize, keys: &[usize], plan: &LegPlan) -> Vec<Option<(usize, usize, f32)>> {
    let mut out = vec![None; n];
    for &(a, b, _, end, af) in &plan.plants {
        for (f, slot) in out.iter_mut().enumerate().take(b + 1).skip(a) {
            *slot = Some(match end {
                Some(_) => (a, b, (f - a) as f32 / (b - a).max(1) as f32),
                // (C4) In a release / take-over the toe blends from the anchor toe to the model toe of the frame.
                None => match release_weight(plan, keys, a, b, f) {
                    w if w > 0.0 => (af, f, w),
                    _ => (af, af, 0.0),
                },
            });
        }
    }
    for s in &plan.steps {
        for (f, slot) in out.iter_mut().enumerate().take(s.hi + 1).skip(s.lo) {
            let u = if f <= s.w0 { 0.0 } else if f >= s.w1 { 1.0 } else { (f - s.w0) as f32 / (s.w1 - s.w0) as f32 };
            *slot = Some((s.lo, s.hi, smootherstep((u - s.u0) / (1.0 - 2.0 * s.u0))));
        }
    }
    for &k in keys {
        if k < n {
            out[k] = Some((k, k, 0.0));
        }
    }
    out
}

// ---- (C5) contact-phase timing ----

/// (C5) Linear value of the per-frame series `h` at the fractional frame `x`.
pub fn interp_at(h: &[f32], x: f32) -> f32 {
    let n = h.len();
    let x = x.clamp(0.0, (n - 1) as f32);
    let i = (x.floor() as usize).min(n - 1);
    let j = (i + 1).min(n - 1);
    h[i] + (h[j] - h[i]) * (x - i as f32)
}

/// (C5) Ground-band frame pairs (the foot_skate rule: both frames of the pair within `band` of the lowest point of
/// the bone) of the contact bones `hs` (heights per frame), with the frame `f` sampled at the source time `g[f]`, for
/// the pairs `lo + 1 ..= hi`.
pub fn band_pairs(hs: &[Vec<f32>], bottoms: &[f32], band: f32, g: &[f32], lo: usize, hi: usize) -> usize {
    let mut n = 0;
    for (h, &bot) in hs.iter().zip(bottoms) {
        for f in lo + 1..=hi {
            if interp_at(h, g[f - 1]) <= bot + band && interp_at(h, g[f]) <= bot + band {
                n += 1;
            }
        }
    }
    n
}

/// (C5) One re-timed key interval: the source frame `b_old` plays at the output frame `b_new`; `k0` and `k1` (keys)
/// do not move.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TimeMove {
    pub k0: usize,
    pub k1: usize,
    pub b_old: usize,
    pub b_new: usize,
    pub gain: usize,
}

/// (C5) Result of `retime_foot`: the source time of each output frame and the moves.
#[derive(Clone, Debug, Default)]
pub struct Retime {
    pub g: Vec<f32>,
    pub moves: Vec<TimeMove>,
    pub pairs_before: usize,
    pub pairs_after: usize,
}

/// (C5) Source time of the frames `k0..=k1` for one move: piecewise linear, `k0 -> k0`, `b_new -> b_old`, `k1 -> k1`.
fn move_map(m: &TimeMove, g: &mut [f32]) {
    let (k0, k1, bo, bn) = (m.k0 as f32, m.k1 as f32, m.b_old as f32, m.b_new as f32);
    for (f, x) in g.iter_mut().enumerate().take(m.k1 + 1).skip(m.k0) {
        let f = f as f32;
        *x = if f <= bn { k0 + (f - k0) * (bo - k0) / (bn - k0) } else { bo + (f - bn) * (k1 - bo) / (k1 - bn) };
    }
}

/// (C5) Contact-phase timing of one foot. `hs` are the heights per frame of its contact bones (the foot and its
/// lowest descendant, as foot_skate), `keys` the key frames (sorted), `target` the ground-band pairs of the foot in
/// the reference cadence. If the foot has fewer pairs, the foot motion is re-timed inside key intervals: in each
/// interval one source frame moves to an earlier or later output frame (a touch-down comes earlier, a lift-off
/// later), so the foot moves faster in the air part and slower in the ground part. The keys do not move, and no
/// part plays faster than `max_rate` x the clip. The moves are the cheapest set (frames moved) that reaches the
/// target; if no set reaches it, the set with the most pairs. `feasible(g, k0, k1)` refuses a move (for example a
/// foot out of the reach of the leg in a frame of `k0..=k1`).
pub fn retime_foot(hs: &[Vec<f32>], band: f32, keys: &[usize], target: usize, max_rate: f32, feasible: &dyn Fn(&[f32], usize, usize) -> bool) -> Retime {
    let n = hs.first().map_or(0, |h| h.len());
    let ident: Vec<f32> = (0..n).map(|f| f as f32).collect();
    let bottoms: Vec<f32> = hs.iter().map(|h| h.iter().copied().fold(f32::INFINITY, f32::min)).collect();
    let before = if n > 1 { band_pairs(hs, &bottoms, band, &ident, 0, n - 1) } else { 0 };
    let mut out = Retime { g: ident.clone(), moves: vec![], pairs_before: before, pairs_after: before };
    if n < 3 || before >= target {
        return out;
    }
    // Per key interval: for each gain, the cheapest move (cost = frames moved, then the highest rate).
    let mut opts: Vec<Vec<(usize, f32, TimeMove)>> = vec![];
    for w in keys.windows(2) {
        let (k0, k1) = (w[0], w[1].min(n - 1));
        if k1 < k0 + 2 {
            continue;
        }
        let base = band_pairs(hs, &bottoms, band, &ident, k0, k1);
        let mut best: Vec<Option<(f32, TimeMove)>> = vec![];
        for b_old in k0 + 1..k1 {
            for b_new in k0 + 1..k1 {
                if b_new == b_old {
                    continue;
                }
                let r1 = (b_old - k0) as f32 / (b_new - k0) as f32;
                let r2 = (k1 - b_old) as f32 / (k1 - b_new) as f32;
                let rate = r1.max(r2);
                if rate > max_rate + 1e-6 {
                    continue;
                }
                let mut m = TimeMove { k0, k1, b_old, b_new, gain: 0 };
                let mut g = ident.clone();
                move_map(&m, &mut g);
                let p = band_pairs(hs, &bottoms, band, &g, k0, k1);
                if p <= base || !feasible(&g, k0, k1) {
                    continue;
                }
                m.gain = p - base;
                let cost = b_old.abs_diff(b_new) as f32 + 0.01 * rate;
                if best.len() <= m.gain {
                    best.resize(m.gain + 1, None);
                }
                if best[m.gain].as_ref().is_none_or(|x| cost < x.0) {
                    best[m.gain] = Some((cost, m));
                }
            }
        }
        opts.push(best.into_iter().flatten().map(|(c, m)| (m.gain, c, m)).collect());
    }
    // Exact search over the intervals (few intervals, few options): the most pairs up to the deficit, then the
    // lowest cost.
    let deficit = target - before;
    let mut states: Vec<(usize, f32, Vec<TimeMove>)> = vec![(0, 0.0, vec![])];
    for o in &opts {
        let mut next = states.clone();
        for (gain, cost, moves) in &states {
            for &(g, c, m) in o {
                let mut v = moves.clone();
                v.push(m);
                next.push(((gain + g).min(deficit), cost + c, v));
            }
        }
        // Keep the cheapest state per capped gain.
        next.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.total_cmp(&b.1)));
        next.dedup_by(|b, a| a.0 == b.0);
        states = next;
    }
    let (_, _, moves) = states.into_iter().max_by(|a, b| a.0.cmp(&b.0).then(b.1.total_cmp(&a.1))).unwrap();
    for m in &moves {
        move_map(m, &mut out.g);
    }
    out.pairs_after = band_pairs(hs, &bottoms, band, &out.g, 0, n - 1);
    out.moves = moves;
    out
}

/// (C5) Lift-off and touch-down trim of a foot with MORE ground-band pairs than the reference cadence (`target`): the
/// foot slides in the band at the edge of a ground run (it leaves the ground late or lands early). The edge frame
/// whose band pairs have the highest drag (horizontal speed of the contact bones, `xy` per frame, m) is raised just
/// out of the band (all contact bones of the foot above `band` + 3 mm), one frame at a time, while the foot keeps at
/// least `target` pairs and the removed pairs are faster than the mean of the foot. Key frames do not change.
/// `ok(raise, f, z)` refuses a raise `z` of frame `f` (with the raises so far). Returns the raise (m) per frame.
pub fn trim_foot(hs: &[Vec<f32>], xy: &[Vec<[f32; 2]>], band: f32, keys: &[usize], target: usize, fps: f32, ok: &dyn Fn(&[f32], usize, f32) -> bool) -> Vec<f32> {
    let n = hs.first().map_or(0, |h| h.len());
    let mut raise = vec![0f32; n];
    if n < 3 {
        return raise;
    }
    let bottoms: Vec<f32> = hs.iter().map(|h| h.iter().copied().fold(f32::INFINITY, f32::min)).collect();
    let inb = |raise: &[f32], b: usize, f: usize| hs[b][f] + raise[f] <= bottoms[b] + band;
    let speed = |b: usize, f: usize| (xy[b][f][0] - xy[b][f - 1][0]).hypot(xy[b][f][1] - xy[b][f - 1][1]) * fps;
    loop {
        // Pairs and drag now.
        let (mut p, mut s) = (0usize, 0f32);
        for b in 0..hs.len() {
            for f in 1..n {
                if inb(&raise, b, f - 1) && inb(&raise, b, f) {
                    p += 1;
                    s += speed(b, f);
                }
            }
        }
        if p <= target {
            break;
        }
        let mean = s / p as f32;
        // Candidates: a non-key frame at the edge of a band run of a contact bone.
        let mut best: Option<(f32, usize, f32)> = None;
        for f in 1..n - 1 {
            if keys.contains(&f) || raise[f] > 0.0 {
                continue;
            }
            let edge = (0..hs.len()).any(|b| inb(&raise, b, f) && (!inb(&raise, b, f - 1) || !inb(&raise, b, f + 1)));
            if !edge {
                continue;
            }
            let (mut rp, mut rs) = (0usize, 0f32);
            for b in 0..hs.len() {
                for g in [f, f + 1] {
                    if inb(&raise, b, g - 1) && inb(&raise, b, g) {
                        rp += 1;
                        rs += speed(b, g);
                    }
                }
            }
            if rp == 0 || p - rp < target || rs / (rp as f32) <= mean {
                continue;
            }
            let v = rs / rp as f32;
            let z = (0..hs.len()).map(|b| bottoms[b] + band + 0.003 - hs[b][f]).fold(0f32, f32::max);
            if best.is_none_or(|x| v > x.0) && ok(&raise, f, z) {
                best = Some((v, f, z));
            }
        }
        let Some((_, f, z)) = best else { break };
        raise[f] = z;
    }
    raise
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::xf::QI;

    #[test]
    fn a_late_sliding_lift_off_is_trimmed_to_the_reference_pairs() {
        // One contact bone on the ground (0 m) in frames 0-8, still low in frames 9-10 but sliding fast, then up.
        let h: Vec<f32> = vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.02, 0.03, 0.2, 0.2];
        let xy: Vec<[f32; 2]> = (0..13).map(|f| [if f <= 8 { 0.0 } else { 0.06 * (f - 8) as f32 }, 0.0]).collect();
        let r = trim_foot(std::slice::from_ref(&h), std::slice::from_ref(&xy), 0.05, &[0, 12], 8, 30.0, &|_, _, _| true);
        // Before: pairs 1..=10 (10). Target 8: frames 10 and 9 are raised out of the band, slow frames stay.
        assert!(r[10] > 0.0 && r[9] > 0.0, "{r:?}");
        assert!(r.iter().take(9).all(|&x| x == 0.0), "{r:?}");
        assert!(h[10] + r[10] > 0.05 && h[9] + r[9] > 0.05);
        // Enough pairs already: no raise.
        assert!(trim_foot(std::slice::from_ref(&h), std::slice::from_ref(&xy), 0.05, &[0, 12], 10, 30.0, &|_, _, _| true).iter().all(|&x| x == 0.0));
        // A refused raise is not used.
        assert!(trim_foot(&[h], &[xy], 0.05, &[0, 12], 8, 30.0, &|_, _, _| false).iter().all(|&x| x == 0.0));
    }

    #[test]
    fn a_late_touch_down_comes_earlier_and_the_keys_stay() {
        // One contact bone: in the air (3 bands) to frame 3, then down over frames 4-5, on the ground from frame 5;
        // keys at 0 and 6 and 12. With 1 more pair as the target, the touch-down comes 1 frame earlier.
        let h: Vec<f32> = [3.0, 3.0, 3.0, 3.0, 1.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0].iter().map(|x| x * 0.05).collect();
        let hs = vec![h];
        let keys = [0, 6, 12];
        let r = retime_foot(&hs, 0.05, &keys, 8, 2.0, &|_, _, _| true);
        assert_eq!(r.pairs_before, 7);
        assert_eq!(r.pairs_after, 8, "{r:?}");
        assert_eq!(r.moves.len(), 1);
        let m = r.moves[0];
        assert!(m.k0 == 0 && m.k1 == 6 && m.b_new < m.b_old, "{m:?}");
        for &k in &keys {
            assert_eq!(r.g[k], k as f32);
        }
        assert!(r.g.windows(2).all(|w| w[1] >= w[0] && w[1] - w[0] <= 2.0 + 1e-5), "{:?}", r.g);
        // Enough pairs: no change.
        let r = retime_foot(&hs, 0.05, &keys, 7, 2.0, &|_, _, _| true);
        assert!(r.moves.is_empty() && r.g.iter().enumerate().all(|(f, &x)| x == f as f32));
        // A move that the caller refuses (out of reach) is not used.
        let r = retime_foot(&hs, 0.05, &keys, 8, 2.0, &|_, _, _| false);
        assert!(r.moves.is_empty() && r.g.iter().enumerate().all(|(f, &x)| x == f as f32));
    }

    #[test]
    fn a_plant_releases_at_a_lift_off_and_takes_over_at_a_touch_down() {
        let mut plan = LegPlan { ground: vec![false, true, true, true, true, true, true, false, false], release: 3, ..Default::default() };
        // keys at 0 and 8: the plant 1..=6 starts at a touch-down (1) and ends at a lift-off (6).
        let keys = [0, 8];
        let w: Vec<f32> = (1..=6).map(|f| release_weight(&plan, &keys, 1, 6, f)).collect();
        assert!(w[0] > 0.5 && w[1] > 0.0 && w[2] == 0.0 && w[3] == 0.0 && w[5] > w[4] && w[5] < 1.0, "{w:?}");
        // A plant that ends at a key is held to the key; release 0 is the C3 hold.
        assert_eq!(release_weight(&plan, &[0, 6], 3, 6, 6), 0.0);
        plan.release = 0;
        assert!((1..=6).all(|f| release_weight(&plan, &keys, 1, 6, f) == 0.0));
    }

    /// Ankle path: holds `a` to frame `g0`, glides on the ground to `b` at frame `g1`, holds `b` to the end.
    fn glide(n: usize, a: V3, b: V3, g0: usize, g1: usize) -> Vec<Tf> {
        (0..n)
            .map(|f| {
                let u = if f <= g0 { 0.0 } else if f >= g1 { 1.0 } else { (f - g0) as f32 / (g1 - g0) as f32 };
                Tf::new(xf::lerp(a, b, u), QI)
            })
            .collect()
    }

    fn params() -> Params {
        Params::new(30.0, 0.054)
    }

    #[test]
    fn a_ground_glide_becomes_a_short_lifted_step_and_the_keys_stay() {
        let (a, b) = ([0.0, 0.0, 0.1], [0.3, 0.0, 0.1]);
        let foot = glide(37, a, b, 10, 30);
        let t = Track { foot: &foot, toe_z: None };
        let keys = [0, 36];
        let plan = plan_leg(&t, &keys, &params());
        assert_eq!(plan.steps.len(), 1, "{plan:?}");
        let s = &plan.steps[0];
        let d = s.w1 - s.w0;
        assert!((5..=10).contains(&d) && d < 20, "the step must be shorter than the 20-frame model glide: {d}");
        assert!(s.w0 <= 20 && s.w1 >= 20, "the step is at the model travel centre: {:?}", (s.w0, s.w1));
        let out: Vec<Tf> = render(&t, &keys, &plan).into_iter().map(Option::unwrap).collect();
        // Keys exact.
        assert!(xf::length(xf::sub(out[0].p, a)) < 1e-6 && xf::length(xf::sub(out[36].p, b)) < 1e-6);
        // Pinned outside the window, moving only inside it.
        for f in 1..37 {
            let v = hdist(out[f].p, out[f - 1].p);
            if f <= s.w0 || f > s.w1 {
                assert!(v < 1e-6, "frame {f} moves {v} outside the step window");
            }
        }
        // The foot lifts on an arc of at least 8 cm.
        let top = out.iter().map(|x| x.p[2]).fold(f32::NEG_INFINITY, f32::max);
        assert!(top >= 0.1 + 0.08 - 1e-6, "lift {top}");
        // In the ground band (0.054 above the plant) the foot moves only vertically.
        for (f, x) in out.iter().enumerate().take(s.w1 + 1).skip(s.w0) {
            if x.p[2] - 0.1 < 0.054 {
                let (da, db) = (hdist(x.p, a), hdist(x.p, b));
                assert!(da < 1e-6 || db < 1e-6, "frame {f}: horizontal motion in the band ({da}, {db})");
            }
        }
        assert!(out[s.w0].p[2] < 0.1 + 1e-6 && out[s.w1].p[2] < 0.1 + 1e-6);
        // The toe holds the first anchor before the step and the second one after it.
        let toe = toe_sources(37, &keys, &plan);
        assert_eq!(toe[3], Some((0, 36, 0.0)));
        assert_eq!(toe[30], Some((0, 36, 1.0)));
        assert_eq!(toe[36], Some((36, 36, 0.0)));
    }

    #[test]
    fn the_arc_clears_the_higher_end() {
        // From a raised heel (ankle 0.2 m) down to a flat foot (0.1 m).
        let foot: Vec<Tf> = glide(31, [0.0, 0.0, 0.2], [0.3, 0.0, 0.1], 8, 22);
        let t = Track { foot: &foot, toe_z: Some(&[0.1f32; 31][..]) };
        let plan = plan_leg(&t, &[0, 30], &params());
        assert_eq!(plan.steps.len(), 1, "{plan:?}");
        let out: Vec<Tf> = render(&t, &[0, 30], &plan).into_iter().map(Option::unwrap).collect();
        let top = out.iter().map(|x| x.p[2]).fold(f32::NEG_INFINITY, f32::max);
        assert!(top >= 0.2 + 0.04 - 1e-5, "the arc top {top} must be lift above the higher end");
    }

    #[test]
    fn a_step_with_no_room_moves_the_step_of_the_other_foot() {
        // Both feet glide 0.3 m in frames 8-16; the part is 0..=20; each step needs 7 frames (+2 support): the first
        // placed step must move so that the second one fits.
        let left = glide(46, [0.0, 0.0, 0.1], [0.3, 0.0, 0.1], 8, 16);
        let right = glide(46, [0.0, 0.3, 0.1], [0.3, 0.3, 0.1], 8, 16);
        let keys = [0, 20, 45];
        let p = Params { min_swing: 7, max_swing: 7, ..params() };
        let (tl, tr) = (Track { foot: &left, toe_z: None }, Track { foot: &right, toe_z: None });
        let mut plans = [plan_leg(&tl, &keys, &p), plan_leg(&tr, &keys, &p)];
        separate(&mut plans, &p);
        let (a, b) = (&plans[0].steps[0], &plans[1].steps[0]);
        assert!(!a.overlap && !b.overlap, "{a:?} {b:?}");
        assert_eq!((a.w1 - a.w0, b.w1 - b.w0), (7, 7));
        assert!(a.w1 + p.support < b.w0 || b.w1 + p.support < a.w0, "windows {:?} {:?}", (a.w0, a.w1), (b.w0, b.w1));
    }

    #[test]
    fn a_small_heel_lift_before_a_key_does_not_end_the_plant() {
        // Ground at x 0 to frame 24; then the ankle rises 7 cm (above the band, below 2 x band) and moves 6 cm back
        // until the key at frame 30. The plant must reach the key: no free slide in the last frames.
        let foot: Vec<Tf> = (0..31)
            .map(|f| {
                let u = if f <= 25 { 0.0 } else { (f - 25) as f32 / 5.0 };
                Tf::new([-0.06 * u, 0.0, 0.1 + 0.07 * u], QI)
            })
            .collect();
        let t = Track { foot: &foot, toe_z: None };
        let keys = [0, 30];
        let g = ground_frames(&t, 0.054, &keys);
        assert!(g.iter().all(|&x| x), "{g:?}");
        let plan = plan_leg(&t, &keys, &params());
        let out: Vec<Tf> = render(&t, &keys, &plan).into_iter().map(Option::unwrap).collect();
        // A 6 cm move is a step (more than slide_m): outside its window the foot does not move.
        assert_eq!(plan.steps.len(), 1, "{plan:?}");
        let s = &plan.steps[0];
        for f in 1..31 {
            if f <= s.w0 || f > s.w1 {
                assert!(hdist(out[f].p, out[f - 1].p) < 1e-6, "frame {f}");
            }
        }
    }

    #[test]
    fn a_small_drift_is_one_pinned_plant() {
        let foot = glide(31, [0.0, 0.0, 0.1], [0.03, 0.0, 0.1], 5, 25);
        let t = Track { foot: &foot, toe_z: None };
        let plan = plan_leg(&t, &[0, 30], &params());
        assert!(plan.steps.is_empty());
        let out: Vec<Tf> = render(&t, &[0, 30], &plan).into_iter().map(Option::unwrap).collect();
        // Two keys 3 cm apart: the foot holds them both (linear blend), no step.
        assert!(xf::length(xf::sub(out[0].p, foot[0].p)) < 1e-6 && xf::length(xf::sub(out[30].p, foot[30].p)) < 1e-6);
        // No key inside: one anchor (lowest speed) for the whole run.
        let plan = plan_leg(&t, &[], &params());
        let out: Vec<Tf> = render(&t, &[], &plan).into_iter().map(Option::unwrap).collect();
        assert!(out.windows(2).all(|w| xf::length(xf::sub(w[1].p, w[0].p)) < 1e-6));
    }

    #[test]
    fn the_steps_of_the_two_feet_do_not_overlap() {
        let left = glide(46, [0.0, 0.0, 0.1], [0.3, 0.0, 0.1], 8, 16);
        let right = glide(46, [0.0, 0.3, 0.1], [0.3, 0.3, 0.1], 8, 16);
        let keys = [0, 20, 45];
        let p = params();
        let (tl, tr) = (Track { foot: &left, toe_z: None }, Track { foot: &right, toe_z: None });
        let mut plans = [plan_leg(&tl, &keys, &p), plan_leg(&tr, &keys, &p)];
        let (a, b) = (&plans[0].steps[0], &plans[1].steps[0]);
        assert!(a.w0 <= b.w1 && b.w0 <= a.w1, "the hand-made case starts with overlap");
        separate(&mut plans, &p);
        let (a, b) = (&plans[0].steps[0], &plans[1].steps[0]);
        assert!(!a.overlap && !b.overlap);
        assert!(a.w1 + p.support < b.w0 || b.w1 + p.support < a.w0, "windows {:?} {:?}", (a.w0, a.w1), (b.w0, b.w1));
        for s in [a, b] {
            assert!(s.w0 > s.lo && s.w1 < s.hi && s.w1 - s.w0 >= p.min_swing);
        }
    }

    #[test]
    fn a_model_swing_is_kept_with_a_smooth_end_correction() {
        // Ground 0..=9 at x 0, model swing (foot up 0.3 m) 10..=19, ground 20..=30 at x 0.4; the plant anchors are
        // the keys 0 and 30; a key at 15 inside the swing.
        let foot: Vec<Tf> = (0..31)
            .map(|f| {
                let x = if f < 10 { 0.0 } else if f >= 20 { 0.4 } else { 0.04 * (f - 10) as f32 + 0.02 };
                let z = if (10..20).contains(&f) { 0.4 } else { 0.1 };
                Tf::new([x, 0.0, z], QI)
            })
            .collect();
        let t = Track { foot: &foot, toe_z: None };
        let keys = [0, 15, 30];
        let plan = plan_leg(&t, &keys, &params());
        assert!(plan.steps.is_empty() && plan.plants.len() == 2, "{plan:?}");
        let out: Vec<Tf> = render(&t, &keys, &plan).into_iter().map(Option::unwrap).collect();
        assert!(xf::length(xf::sub(out[15].p, foot[15].p)) < 1e-6, "a key inside a swing has no correction");
        for x in &out[10..20] {
            assert!((x.p[2] - 0.4).abs() < 1e-6, "the model swing height stays");
        }
    }

    fn rz(a: f32) -> Q {
        Q::from_axis_angle([0.0, 0.0, 1.0], a)
    }

    #[test]
    fn turn_keeps_the_signed_yaw_direction() {
        let pi = std::f32::consts::PI;
        // 180 deg: the short way is not defined; the signed yaw sets it.
        let pos = turn(QI, rz(pi), pi, 0.5);
        let neg = turn(QI, rz(pi), -pi, 0.5);
        assert!((twist_z(pos) - pi / 2.0).abs() < 1e-4, "{}", twist_z(pos));
        assert!((twist_z(neg) + pi / 2.0).abs() < 1e-4, "{}", twist_z(neg));
        assert!(crate::rig::quat_angle_deg(turn(QI, rz(pi), pi, 1.0).inverse().mul(rz(pi))) < 1e-3);
        // The path yaw sums the frame twists: 200 deg in 20 frames stays 200 deg.
        let foot: Vec<Tf> = (0..21).map(|f| Tf::new([0.0; 3], rz((10.0 * f as f32).to_radians()))).collect();
        assert!((path_yaw(&foot, 0, 20).to_degrees() - 200.0).abs() < 1e-2);
    }

    /// Two feet of a body that turns by `deg` about (0, 0.125) in frames 5..=35 (the model glides the feet on the
    /// ground and turns them with the body).
    fn turning_feet(deg: f32) -> (Vec<Tf>, Vec<Tf>) {
        let c = [0.0, 0.125];
        let foot = |x: f32, y: f32| -> Vec<Tf> {
            (0..41)
                .map(|f| {
                    let u = ((f as f32 - 5.0) / 30.0).clamp(0.0, 1.0);
                    let a = deg.to_radians() * smoothstep(u);
                    let (s, co) = a.sin_cos();
                    let (dx, dy) = (x - c[0], y - c[1]);
                    Tf::new([c[0] + co * dx - s * dy, c[1] + s * dx + co * dy, 0.1], rz(a))
                })
                .collect()
        };
        (foot(0.19, 0.0), foot(-0.13, -0.05))
    }

    #[test]
    fn a_180_deg_turn_is_spread_over_sub_steps_that_turn_with_the_body() {
        let (left, right) = turning_feet(180.0);
        let keys = [0, 40];
        let p = params();
        let (tl, tr) = (Track { foot: &left, toe_z: None }, Track { foot: &right, toe_z: None });
        let mut plans = [plan_leg(&tl, &keys, &p), plan_leg(&tr, &keys, &p)];
        separate(&mut plans, &p);
        for (leg, t) in plans.iter().zip([&tl, &tr]) {
            assert_eq!(leg.steps.len(), 2, "{:?}", leg.steps);
            for s in &leg.steps {
                let y = s.yaw.expect("a turning step").to_degrees();
                assert!((y - 90.0).abs() < 0.5, "sub-step yaw {y}");
                assert!(!s.overlap, "{s:?}");
            }
            let out: Vec<Tf> = render(t, &keys, leg).into_iter().map(Option::unwrap).collect();
            assert!(xf::length(xf::sub(out[0].p, t.foot[0].p)) < 1e-6 && xf::length(xf::sub(out[40].p, t.foot[40].p)) < 1e-6);
            // The foot turns the same way as the body, in steps of at most 25 deg per frame.
            let mut total = 0.0;
            for f in 1..41 {
                let d = twist_z(out[f].q.mul(out[f - 1].q.inverse())).to_degrees();
                assert!((-0.01..=25.0).contains(&d), "frame {f}: yaw step {d}");
                total += d;
            }
            assert!((total - 180.0).abs() < 0.5, "total yaw {total}");
        }
        // The two feet take turns: no window overlaps a window of the other foot.
        for a in &plans[0].steps {
            for b in &plans[1].steps {
                assert!(a.w1 + p.support < b.w0 || b.w1 + p.support < a.w0, "{:?} {:?}", (a.w0, a.w1), (b.w0, b.w1));
            }
        }
        // The sub-step anchors are on the arc of the turn: the feet stay apart (a straight line would cross them).
        let (ml, mr) = (plans[0].steps[0].b.p, plans[1].steps[0].b.p);
        assert!(hdist(ml, mr) > 0.2, "mid anchors {ml:?} {mr:?}");
    }

    #[test]
    fn a_small_turn_keeps_the_c2_rotation() {
        let (left, _) = turning_feet(30.0);
        let t = Track { foot: &left, toe_z: None };
        let plan = plan_leg(&t, &[0, 40], &params());
        assert!(plan.steps.iter().all(|s| s.yaw.is_none()), "{:?}", plan.steps);
    }

    #[test]
    fn ground_frames_bridge_short_gaps_and_drop_single_frames() {
        let mut foot: Vec<Tf> = (0..12).map(|_| Tf::new([0.0, 0.0, 0.1], QI)).collect();
        foot[5].p[2] = 0.16; // 1-frame hop just above the band: bridged
        foot[0].p[2] = 0.5;
        foot[2].p[2] = 0.5; // frame 1 is a single ground frame: dropped
        let g = ground_frames(&Track { foot: &foot, toe_z: None }, 0.054, &[]);
        assert!(!g[1] && g[5] && g[4] && g[6]);
    }
}
