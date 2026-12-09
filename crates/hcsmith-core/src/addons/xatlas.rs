//! `uv_unwrap method=xatlas`: the UVgami xatlas engine. Lane M4b-B owns this file.
//!
//! UVgami (Blender extension) writes each mesh as an OBJ (world positions, Blender Z-up, triangles),
//! runs its xatlas engine with `--max-cost 2.0` (priority BALANCED), reads the charts back and then
//! packs them with `uv.average_islands_scale` + `uv.pack_islands(margin=0.001, rotate_method='AXIS_ALIGNED')`.
//! This file does the same steps in process: the vendored xatlas C++ source (`xatlas/vendor`, upstream
//! f700c77, MIT, built by `build.rs`) makes the charts (`ComputeCharts` with `maxCost` 2.0, then
//! `PackCharts` for the chart UVs), and `addons::uv_pack` (port of the Blender packer + UVgami stacks)
//! packs them with the UVgami options.
//!
//! Difference: the UVgami engine is a changed (private) xatlas build. On the same input OBJ it makes other
//! charts than upstream f700c77 (seams 1 to 5 % longer on 4 of 11 gate meshes with one ChartOptions set).
//! For this reason hcsmith adds two steps (public code only; lane notes, round 2):
//! - seam step: `ComputeCharts` with each ChartOptions set of `SEAM_CANDIDATES`; keep the charts with the
//!   shortest seams whose L2 stretch is at most the default set + `SEAM_STRETCH_BUDGET`;
//! - pack step: the UVgami pack (bit-equal to UVgami), then a second pack of that layout; keep the
//!   layout with the higher packing efficiency.
//!
//! The primitive gets new vertices: one for each xatlas output vertex (`xref` = the source vertex, so
//! all other attributes are copied), split only on chart seams. Positions and triangles do not change.

mod merge;

use crate::addons::uv_pack::{self, PackOptions};
pub use merge::{merge_charts, MergeRules, MergeStats};
use crate::mesh::{Attribute, MeshData};
use crate::ops::{Args, Registry};
use crate::{Error, Result};
use serde_json::{json, Value};

/// Extra `uv_unwrap` methods that this file implements.
pub const UV_METHODS: &[&str] = &["xatlas"];

/// UVgami priority values (`engines/xatlas/__init__.py`, `PRIORITY_VALUES`).
pub const MAX_COST_LESS_STRETCH: f32 = 0.1;
pub const MAX_COST_BALANCED: f32 = 2.0;
pub const MAX_COST_FEWER_SEAMS: f32 = 4.0;

#[repr(C)]
struct HcsXatlasOut {
    vertex_count: u32,
    index_count: u32,
    chart_count: u32,
    width: u32,
    height: u32,
    xref: *mut u32,
    uv: *mut f32,
    chart: *mut i32,
    index: *mut u32,
}

/// The `xatlas::ChartOptions` fields that the seam step changes (the others keep the xatlas defaults).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ChartOpts {
    pub max_cost: f32,
    pub max_iterations: u32,
    pub normal_deviation_weight: f32,
    pub roundness_weight: f32,
    pub straightness_weight: f32,
    pub normal_seam_weight: f32,
}

impl ChartOpts {
    const fn new(max_cost: f32, straightness: f32, roundness: f32, normal_deviation: f32) -> ChartOpts {
        ChartOpts { max_cost, max_iterations: 1, normal_deviation_weight: normal_deviation, roundness_weight: roundness, straightness_weight: straightness, normal_seam_weight: 4.0 }
    }
}

/// Seam step candidates (lane M4b-B round 2). The first is the xatlas default with the UVgami priority
/// BALANCED (maxCost 2.0). The others came from a forward search over a grid of maxCost {2, 2.5, 3, 4},
/// straightnessWeight {6, 12}, roundnessWeight {0.01, 0.03, 0.1, 0.3}, normalDeviationWeight {2, 4} on the 11
/// gate meshes (lane notes); 5 held-out meshes check them. normalSeamWeight has no effect here
/// (the input has no normals).
pub const SEAM_CANDIDATES: [ChartOpts; 7] = [
    ChartOpts::new(2.0, 6.0, 0.01, 2.0),
    ChartOpts::new(3.0, 6.0, 0.3, 2.0),
    ChartOpts::new(4.0, 6.0, 0.03, 4.0),
    ChartOpts::new(2.5, 12.0, 0.01, 2.0),
    ChartOpts::new(2.0, 12.0, 0.01, 4.0),
    ChartOpts::new(2.5, 12.0, 0.1, 2.0),
    ChartOpts::new(3.0, 6.0, 0.1, 2.0),
];

/// Stretch budget of the seam step: a candidate can have an L2 stretch up to the default L2 + this value.
pub const SEAM_STRETCH_BUDGET: f64 = 0.002;

/// Merge step shape rules (`MergeRules`): rectangle waste allowance and the long side limit
/// (x sqrt(total 3D area)). Selected on the 11 gate meshes from waste {0, 0.1, 0.3} x extent
/// {0.35, 0.5, 0.75} (lane notes, round 3): all 11 pass, best minimum pack efficiency ratio.
pub const MERGE_WASTE_SLACK: f64 = 0.0;
pub const MERGE_MAX_EXTENT: f64 = 0.5;

fn merge_rules(limit: f64) -> merge::MergeRules {
    merge::MergeRules { limit, waste_slack: MERGE_WASTE_SLACK, max_extent: MERGE_MAX_EXTENT }
}

unsafe extern "C" {
    fn hcs_xatlas_unwrap(pos: *const f32, vertex_count: u32, index: *const u32, index_count: u32, opt: *const ChartOpts, out: *mut HcsXatlasOut) -> i32;
    fn hcs_xatlas_free(out: *mut HcsXatlasOut);
}

/// The xatlas output mesh.
#[derive(Clone, Debug, Default)]
pub struct Charts {
    /// Source vertex of each output vertex.
    pub xref: Vec<u32>,
    /// UV of each output vertex in texels (0..width, 0..height).
    pub uv: Vec<[f32; 2]>,
    /// Chart of each output vertex (-1: in no chart).
    pub chart: Vec<i32>,
    /// Triangles (output vertex indices), in the input face order.
    pub index: Vec<u32>,
    pub chart_count: u32,
    pub width: u32,
    pub height: u32,
}

/// `xatlas::ComputeCharts` + `xatlas::PackCharts` for one triangle mesh (positions xyz, u32 triangles).
pub fn compute_charts(pos: &[f32], index: &[u32], opt: &ChartOpts) -> Result<Charts> {
    let nv = pos.len() / 3;
    if index.is_empty() || index.len() % 3 != 0 {
        return Err(Error::msg("xatlas: the mesh has no triangles"));
    }
    if index.iter().any(|&i| i as usize >= nv) {
        return Err(Error::msg("xatlas: an index is out of range"));
    }
    let mut out = HcsXatlasOut { vertex_count: 0, index_count: 0, chart_count: 0, width: 0, height: 0, xref: std::ptr::null_mut(), uv: std::ptr::null_mut(), chart: std::ptr::null_mut(), index: std::ptr::null_mut() };
    // SAFETY: the pointers and counts describe the slices above; the shim copies the input and
    // allocates the output arrays, which `hcs_xatlas_free` releases.
    let code = unsafe { hcs_xatlas_unwrap(pos.as_ptr(), nv as u32, index.as_ptr(), index.len() as u32, opt, &mut out) };
    if code != 0 {
        unsafe { hcs_xatlas_free(&mut out) };
        let what = match code {
            1 => "out of memory".to_string(),
            101 => "unspecified AddMesh error".into(),
            102 => "an index is out of range".into(),
            103 => "invalid face vertex count".into(),
            104 => "the index count is not a multiple of 3".into(),
            c => format!("error {c}"),
        };
        return Err(Error::msg(format!("xatlas: {what}")));
    }
    let n = out.vertex_count as usize;
    let ni = out.index_count as usize;
    // SAFETY: the shim filled n (or ni) elements of each array.
    let c = unsafe {
        Charts {
            xref: std::slice::from_raw_parts(out.xref, n).to_vec(),
            uv: std::slice::from_raw_parts(out.uv, 2 * n).chunks_exact(2).map(|p| [p[0], p[1]]).collect(),
            chart: std::slice::from_raw_parts(out.chart, n).to_vec(),
            index: std::slice::from_raw_parts(out.index, ni).to_vec(),
            chart_count: out.chart_count,
            width: out.width,
            height: out.height,
        }
    };
    unsafe { hcs_xatlas_free(&mut out) };
    Ok(c)
}

/// Seam length and L2 stretch of xatlas charts, as the gate measures them after the UVgami pack:
/// - seam: 3D length of the input edges whose two triangles use other output vertices at an end;
/// - L2: Sander L2 stretch, area weighted, after each chart is scaled to its 3D area (what
///   `uv.average_islands_scale` does), so 1.0 = no stretch.
pub fn chart_metrics(pos: &[f32], c: &Charts) -> (f64, f64) {
    let p = |v: u32| -> [f64; 3] {
        let i = 3 * v as usize;
        [pos[i] as f64, pos[i + 1] as f64, pos[i + 2] as f64]
    };
    // BTreeMap: a fixed sum order, so the seam length is the same in each run (the candidate choice uses it).
    let mut edges: std::collections::BTreeMap<(u32, u32), Vec<(u32, u32)>> = std::collections::BTreeMap::new();
    for t in c.index.chunks_exact(3) {
        for k in 0..3 {
            let (oa, ob) = (t[k], t[(k + 1) % 3]);
            let (a, b) = (c.xref[oa as usize], c.xref[ob as usize]);
            if a < b {
                edges.entry((a, b)).or_default().push((oa, ob));
            } else {
                edges.entry((b, a)).or_default().push((ob, oa));
            }
        }
    }
    let mut seam = 0.0f64;
    for ((a, b), r) in &edges {
        if r.len() >= 2 && r[1..].iter().any(|x| *x != r[0]) {
            let (pa, pb) = (p(*a), p(*b));
            seam += ((pa[0] - pb[0]).powi(2) + (pa[1] - pb[1]).powi(2) + (pa[2] - pb[2]).powi(2)).sqrt();
        }
    }
    let nch = c.chart_count as usize;
    let (mut a3, mut auv, mut l2a) = (vec![0.0f64; nch], vec![0.0f64; nch], vec![0.0f64; nch]);
    let mut tot3 = 0.0f64;
    for t in c.index.chunks_exact(3) {
        let ch = c.chart[t[0] as usize];
        if ch < 0 || ch as usize >= nch {
            continue;
        }
        let q = [p(c.xref[t[0] as usize]), p(c.xref[t[1] as usize]), p(c.xref[t[2] as usize])];
        let uv = |k: usize| c.uv[t[k] as usize];
        let (s, tt) = ([uv(0)[0] as f64, uv(1)[0] as f64, uv(2)[0] as f64], [uv(0)[1] as f64, uv(1)[1] as f64, uv(2)[1] as f64]);
        let area_uv = ((s[1] - s[0]) * (tt[2] - tt[0]) - (s[2] - s[0]) * (tt[1] - tt[0])) / 2.0;
        let e1 = [q[1][0] - q[0][0], q[1][1] - q[0][1], q[1][2] - q[0][2]];
        let e2 = [q[2][0] - q[0][0], q[2][1] - q[0][1], q[2][2] - q[0][2]];
        let cr = [e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]];
        let area3 = (cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2]).sqrt() / 2.0;
        if area_uv.abs() < 1e-12 || area3 == 0.0 {
            continue;
        }
        let mut l2 = 0.0;
        for j in 0..3 {
            let ss = (q[0][j] * (tt[1] - tt[2]) + q[1][j] * (tt[2] - tt[0]) + q[2][j] * (tt[0] - tt[1])) / (2.0 * area_uv);
            let st = (q[0][j] * (s[2] - s[1]) + q[1][j] * (s[0] - s[2]) + q[2][j] * (s[1] - s[0])) / (2.0 * area_uv);
            l2 += ss * ss + st * st;
        }
        let ci = ch as usize;
        a3[ci] += area3;
        auv[ci] += area_uv.abs();
        l2a[ci] += l2 / 2.0 * area3;
        tot3 += area3;
    }
    let mut num = 0.0;
    for ci in 0..nch {
        if a3[ci] > 0.0 {
            num += l2a[ci] * (auv[ci] / a3[ci]);
        }
    }
    (seam, if tot3 > 0.0 { (num / tot3).sqrt() } else { 1.0 })
}

/// Threads of the seam and merge steps: env HCSMITH_THREADS or 4 (the bake convention).
pub fn thread_count() -> usize {
    std::env::var("HCSMITH_THREADS").ok().and_then(|s| s.parse().ok()).unwrap_or(4usize).clamp(1, 32)
}

/// Seam step: xatlas charts for each of `SEAM_CANDIDATES` (HCSMITH_THREADS, default 4, at the same time), then the charts
/// with the shortest seams among those with L2 <= default L2 + `SEAM_STRETCH_BUDGET` (ties: the earlier
/// candidate). Returns the charts, the chosen candidate index and (seam, L2) of each candidate.
pub fn compute_charts_min_seams(pos: &[f32], index: &[u32]) -> Result<(Charts, usize, Vec<(f64, f64)>)> {
    let n = SEAM_CANDIDATES.len();
    // Each candidate has its own Atlas, so the thread count does not change the result.
    let threads = thread_count();
    let mut out: Vec<Option<Result<(Charts, (f64, f64))>>> = (0..n).map(|_| None).collect();
    let next = std::sync::atomic::AtomicUsize::new(0);
    let slots = std::sync::Mutex::new(&mut out);
    std::thread::scope(|sc| {
        for _ in 0..threads.min(n) {
            sc.spawn(|| loop {
                let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if i >= n {
                    break;
                }
                let r = compute_charts(pos, index, &SEAM_CANDIDATES[i]).map(|c| {
                    let m = chart_metrics(pos, &c);
                    (c, m)
                });
                slots.lock().unwrap()[i] = Some(r);
            });
        }
    });
    let mut res = Vec::with_capacity(n);
    for r in out {
        res.push(r.expect("xatlas candidate did not run")?);
    }
    let metrics: Vec<(f64, f64)> = res.iter().map(|r| r.1).collect();
    let limit = metrics[0].1 + SEAM_STRETCH_BUDGET;
    let mut best = 0usize;
    for (i, m) in metrics.iter().enumerate().skip(1) {
        // 1e-9 relative: equal seams (same edges, other sum order) are a tie, and the earlier candidate stays.
        if m.1 <= limit && m.0 < metrics[best].0 * (1.0 - 1e-9) {
            best = i;
        }
    }
    let charts = res.swap_remove(best).0;
    Ok((charts, best, metrics))
}

/// xatlas accepts a chart whose triangles are all flipped (`isChartParameterizationValid`: "OK if all
/// are flipped"), so a chart can come out mirrored. The UVgami engine output has no mirrored chart
/// (gate: 0 flipped triangles on 11 meshes), and a mirrored chart breaks tangent-space normal maps.
/// This mirrors each chart with a negative UV area sum in u, inside its own bounds (the packed place
/// does not change).
pub fn unmirror_charts(c: &mut Charts) {
    let nch = c.chart_count as usize;
    let mut area = vec![0.0f64; nch];
    for t in c.index.chunks_exact(3) {
        let ch = c.chart[t[0] as usize];
        if ch < 0 || ch as usize >= nch {
            continue;
        }
        let (a, b, d) = (c.uv[t[0] as usize], c.uv[t[1] as usize], c.uv[t[2] as usize]);
        area[ch as usize] += ((b[0] - a[0]) as f64) * ((d[1] - a[1]) as f64) - ((d[0] - a[0]) as f64) * ((b[1] - a[1]) as f64);
    }
    let mut lo = vec![f32::MAX; nch];
    let mut hi = vec![f32::MIN; nch];
    for (v, &ch) in c.chart.iter().enumerate() {
        if ch >= 0 && (ch as usize) < nch {
            lo[ch as usize] = lo[ch as usize].min(c.uv[v][0]);
            hi[ch as usize] = hi[ch as usize].max(c.uv[v][0]);
        }
    }
    for (v, &ch) in c.chart.iter().enumerate() {
        if ch >= 0 && (ch as usize) < nch && area[ch as usize] < 0.0 {
            c.uv[v][0] = lo[ch as usize] + hi[ch as usize] - c.uv[v][0];
        }
    }
}

/// What `unwrap_charts` did.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct UnwrapInfo {
    /// Chosen `SEAM_CANDIDATES` index (0 with an explicit ChartOpts).
    pub chosen: usize,
    /// (seam m, L2) of each evaluated candidate.
    pub candidates: Vec<(f64, f64)>,
    /// Merge step counters (zero with an explicit ChartOpts: no merge step).
    pub merge: MergeStats,
    /// (seam m, L2) of the final charts.
    pub result: (f64, f64),
}

/// Unwrap one triangle primitive in place: new vertices on the chart seams and TEXCOORD_0 from the
/// charts (texels / max(width, height), glTF v). No pack. `opt` None: the seam step, then the merge step
/// with the L2 budget (default L2 + `SEAM_STRETCH_BUDGET`); Some: one xatlas run with these options.
pub fn unwrap_charts(md: &mut MeshData, opt: Option<&ChartOpts>) -> Result<(Charts, UnwrapInfo)> {
    if md.mode != 4 {
        return Err(Error::msg("op 'uv_unwrap' method=xatlas: the primitive is not a triangle list (mode 4)"));
    }
    let n = md.vertex_count();
    let p = md.attr("POSITION").ok_or_else(|| Error::msg("op 'uv_unwrap': no POSITION"))?;
    // Blender axes (Z-up), like the OBJ that UVgami writes: (x, y, z) glTF -> (x, -z, y).
    let mut pos = Vec::with_capacity(n * 3);
    for i in 0..n {
        let r = p.row(i);
        pos.extend_from_slice(&[r[0], -r[2], r[1]]);
    }
    let (mut c, info) = match opt {
        Some(o) => {
            let c = compute_charts(&pos, &md.indices, o)?;
            let m = chart_metrics(&pos, &c);
            (c, UnwrapInfo { chosen: 0, candidates: vec![m], merge: MergeStats::default(), result: m })
        }
        None => {
            let (c, chosen, metrics) = compute_charts_min_seams(&pos, &md.indices)?;
            let (c, merge) = merge_charts(&pos, &c, &merge_rules(metrics[0].1 + SEAM_STRETCH_BUDGET), thread_count());
            let result = if merge.merges > 0 { chart_metrics(&pos, &c) } else { metrics[chosen] };
            (c, UnwrapInfo { chosen, candidates: metrics, merge, result })
        }
    };
    unmirror_charts(&mut c);
    let (attrs, targets) = md.gather_vertices(&c.xref);
    md.attrs = attrs;
    md.targets = targets;
    md.indices = c.index.clone();
    // One scale for u and v (the atlas can be wider than high): the charts keep their shape.
    let s = c.width.max(c.height).max(1) as f32;
    let mut uv = Vec::with_capacity(c.uv.len() * 2);
    for t in &c.uv {
        // xatlas v grows up, like Blender v; glTF v = 1 - Blender v.
        uv.extend_from_slice(&[t[0] / s, 1.0 - t[1] / s]);
    }
    md.set_attr(Attribute::new("TEXCOORD_0", 2, uv));
    Ok((c, info))
}

/// `uv_unwrap` for one primitive with a method of `UV_METHODS`: the seam step (`compute_charts_min_seams`),
/// then the UVgami pack (`PackOptions::uvgami`: average islands scale, margin 0.001 SCALED, AXIS_ALIGNED
/// rotation, stacks) two times, and the layout with the higher packing efficiency stays.
/// `margin_px`/`size_px` are not used here (a FRACTION margin makes Blender search the scale with many
/// packs); to get a pixel margin, run `uv_pack margin_px=.. size_px=..` after this op.
pub fn unwrap(md: &mut MeshData, method: &str, _a: &Args) -> Result<Value> {
    if method != "xatlas" {
        return Err(Error::msg(format!("op 'uv_unwrap': method '{method}' is not implemented")));
    }
    let (c, info) = unwrap_charts(md, None)?;
    let (chosen, metrics) = (info.chosen, &info.candidates);
    let o = PackOptions::uvgami();
    // Two packs: the CONCAVE packer reacts to the input layout, so a pack of the packed layout gives
    // another layout. Keep the layout with the higher packing efficiency (ties: the first) among the
    // layouts with no island overlap. The packer (bit-equal to Blender) can put two small islands over
    // each other; then up to 2 more packs run, each from the last layout.
    let mut layouts: Vec<(MeshData, Value, f64, bool)> = Vec::new();
    let mut cur = md.clone();
    for k in 0..4 {
        let p = uv_pack::pack_prims(&mut [&mut cur], &o)?;
        let e = pack_efficiency(&p);
        // Stacked copies (UVgami stacks) overlap by design: no check then.
        let ov = p["stacked_copies"].as_u64().unwrap_or(0) == 0 && islands_overlap(&cur);
        layouts.push((cur.clone(), p, e, ov));
        if k >= 1 && layouts.iter().any(|l| !l.3) {
            break;
        }
    }
    let eff: Vec<f64> = layouts.iter().map(|l| l.2).collect();
    let overlap: Vec<bool> = layouts.iter().map(|l| l.3).collect();
    let mut kept = 0;
    for i in 1..layouts.len() {
        let (bi, li) = (&layouts[kept], &layouts[i]);
        if (bi.3 && !li.3) || (bi.3 == li.3 && li.2 > bi.2) {
            kept = i;
        }
    }
    let (kept_md, pack, _, _) = layouts.swap_remove(kept);
    *md = kept_md;
    let opt = SEAM_CANDIDATES[chosen];
    Ok(json!({
        "method": "xatlas",
        "chart_options": {"candidate": chosen, "max_cost": opt.max_cost, "straightness": opt.straightness_weight, "roundness": opt.roundness_weight, "normal_deviation": opt.normal_deviation_weight},
        "seam_m": info.result.0,
        "seam_m_default": metrics[0].0,
        "seam_m_seam_step": metrics[chosen].0,
        "l2_stretch": info.result.1,
        "l2_stretch_default": metrics[0].1,
        "merge": {"pairs_tried": info.merge.pairs_tried, "merges": info.merge.merges, "seam_saved_m": info.merge.seam_saved},
        "charts": c.chart_count,
        "vertices": md.vertex_count(),
        "margin": o.margin,
        "pack": pack,
        "pack_efficiency": eff,
        "pack_overlap": overlap,
        "pack_kept": kept + 1,
    }))
}

/// True if two triangles of different UV islands (islands = triangles that share a vertex) overlap with
/// a positive area in TEXCOORD_0 (a uniform grid finds the near triangles; touching is not overlap).
pub fn islands_overlap(md: &MeshData) -> bool {
    let Some(uv) = md.attr("TEXCOORD_0") else { return false };
    let nv = md.vertex_count();
    let t: Vec<[f64; 2]> = (0..nv).map(|i| { let r = uv.row(i); [r[0] as f64, r[1] as f64] }).collect();
    let mut parent: Vec<usize> = (0..nv).collect();
    fn find(p: &mut [usize], mut x: usize) -> usize {
        while p[x] != x {
            p[x] = p[p[x]];
            x = p[x];
        }
        x
    }
    let tris: Vec<[usize; 3]> = md.indices.chunks_exact(3).map(|c| [c[0] as usize, c[1] as usize, c[2] as usize]).collect();
    for f in &tris {
        let r0 = find(&mut parent, f[0]);
        for &v in &f[1..] {
            let r = find(&mut parent, v);
            if r != r0 {
                parent[r] = r0;
            }
        }
    }
    let area = |f: &[usize; 3]| ((t[f[1]][0] - t[f[0]][0]) * (t[f[2]][1] - t[f[0]][1]) - (t[f[2]][0] - t[f[0]][0]) * (t[f[1]][1] - t[f[0]][1])) / 2.0;
    let live: Vec<usize> = (0..tris.len()).filter(|&i| area(&tris[i]).abs() >= 1e-12).collect();
    if live.len() < 2 {
        return false;
    }
    let isl: Vec<usize> = tris.iter().map(|f| find(&mut parent, f[0])).collect();
    let total: f64 = live.iter().map(|&i| area(&tris[i]).abs()).sum();
    let h = (2.0 * (total / live.len() as f64).sqrt()).clamp(1.0 / 2048.0, 1.0 / 8.0);
    let mut grid: std::collections::HashMap<(i64, i64), Vec<usize>> = std::collections::HashMap::new();
    for &i in &live {
        let f = &tris[i];
        let (mut lo, mut hi) = ([f64::MAX; 2], [f64::MIN; 2]);
        for &v in f {
            lo = [lo[0].min(t[v][0]), lo[1].min(t[v][1])];
            hi = [hi[0].max(t[v][0]), hi[1].max(t[v][1])];
        }
        for x in (lo[0] / h).floor() as i64..=(hi[0] / h).floor() as i64 {
            for y in (lo[1] / h).floor() as i64..=(hi[1] / h).floor() as i64 {
                grid.entry((x, y)).or_default().push(i);
            }
        }
    }
    // Separating axis test on the 6 edge normals; a gap of -1e-9 or more counts as separated.
    let separated = |a: &[usize; 3], b: &[usize; 3]| -> bool {
        for (p, q) in [(a, b), (b, a)] {
            for k in 0..3 {
                let (e0, e1) = (t[p[k]], t[p[(k + 1) % 3]]);
                let n = [e0[1] - e1[1], e1[0] - e0[0]];
                let l = (n[0] * n[0] + n[1] * n[1]).sqrt();
                if l == 0.0 {
                    continue;
                }
                let pr = |v: usize| (t[v][0] * n[0] + t[v][1] * n[1]) / l;
                let (pa0, pa1) = p.iter().fold((f64::MAX, f64::MIN), |m, &v| (m.0.min(pr(v)), m.1.max(pr(v))));
                let (qb0, qb1) = q.iter().fold((f64::MAX, f64::MIN), |m, &v| (m.0.min(pr(v)), m.1.max(pr(v))));
                if qb0 - pa1 >= -1e-9 || pa0 - qb1 >= -1e-9 {
                    return true;
                }
            }
        }
        false
    };
    for list in grid.values() {
        for i in 0..list.len() {
            for &j in &list[i + 1..] {
                let (a, b) = (list[i], j);
                if isl[a] != isl[b] && !separated(&tris[a], &tris[b]) {
                    return true;
                }
            }
        }
    }
    false
}

/// UV area / UV bounds of a `pack_prims` result; the bounds include the unit square.
fn pack_efficiency(p: &Value) -> f64 {
    let b: Vec<f64> = p["bounds"].as_array().map(|a| a.iter().filter_map(|v| v.as_f64()).collect()).unwrap_or_default();
    let area = p["uv_area"].as_f64().unwrap_or(0.0);
    if b.len() != 4 {
        return area;
    }
    area / ((b[2] - b[0].min(0.0)).max(1.0) * (b[3] - b[1].min(0.0)).max(1.0))
}

pub fn register(_reg: &mut Registry) {}

#[cfg(test)]
mod tests {
    use super::*;

    /// A unit cube with 8 shared vertices: xatlas cuts it into charts, and every output vertex keeps the
    /// position of its source vertex.
    #[test]
    fn cube_charts_keep_positions() {
        let pos: Vec<f32> = vec![0., 0., 0., 1., 0., 0., 1., 1., 0., 0., 1., 0., 0., 0., 1., 1., 0., 1., 1., 1., 1., 0., 1., 1.];
        let quads = [[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]];
        let mut idx = Vec::new();
        for q in quads {
            idx.extend_from_slice(&[q[0], q[1], q[2], q[0], q[2], q[3]]);
        }
        let mut md = MeshData::from_positions(&pos.chunks(3).map(|p| glam::Vec3::new(p[0], p[1], p[2])).collect::<Vec<_>>(), idx.clone());
        let (c, _) = unwrap_charts(&mut md, Some(&SEAM_CANDIDATES[0])).unwrap();
        assert!(c.chart_count >= 1);
        assert_eq!(md.indices.len(), idx.len());
        for (t, &i) in md.indices.iter().enumerate() {
            let src = idx[t] as usize;
            let p = md.pos(i as usize);
            assert_eq!([p.x, p.y, p.z], [pos[3 * src], pos[3 * src + 1], pos[3 * src + 2]]);
        }
        let uv = md.attr("TEXCOORD_0").unwrap();
        assert!(uv.data.iter().all(|v| (0.0..=1.0).contains(v)));
        // No mirrored chart: every triangle has a positive UV area in Blender v (= 1 - glTF v).
        for t in md.indices.chunks_exact(3) {
            let p = |i: u32| [uv.data[2 * i as usize], 1.0 - uv.data[2 * i as usize + 1]];
            let (a, b, d) = (p(t[0]), p(t[1]), p(t[2]));
            assert!((b[0] - a[0]) * (d[1] - a[1]) - (d[0] - a[0]) * (b[1] - a[1]) > 0.0);
        }
        // Same input, same output (no threads).
        let mut md2 = MeshData::from_positions(&pos.chunks(3).map(|p| glam::Vec3::new(p[0], p[1], p[2])).collect::<Vec<_>>(), idx);
        unwrap_charts(&mut md2, Some(&SEAM_CANDIDATES[0])).unwrap();
        assert_eq!(md, md2);
    }

    /// The seam step on a UV sphere: the chosen charts have seams <= the default charts, L2 within the
    /// budget, and the result is the same for the same input (threads do not change it).
    #[test]
    fn seam_step_is_deterministic_and_in_budget() {
        let (seg, rings) = (24usize, 12usize);
        let mut pos = Vec::new();
        for r in 0..=rings {
            let th = std::f32::consts::PI * r as f32 / rings as f32;
            for k in 0..seg {
                let ph = std::f32::consts::TAU * k as f32 / seg as f32;
                pos.push(glam::Vec3::new(th.sin() * ph.cos(), th.cos(), th.sin() * ph.sin()));
            }
        }
        let mut idx = Vec::new();
        for r in 0..rings {
            for k in 0..seg {
                let (a, b) = ((r * seg + k) as u32, (r * seg + (k + 1) % seg) as u32);
                let (c, d) = (a + seg as u32, b + seg as u32);
                if r > 0 {
                    idx.extend_from_slice(&[a, b, d]);
                }
                if r + 1 < rings {
                    idx.extend_from_slice(&[a, d, c]);
                }
            }
        }
        let mut md = MeshData::from_positions(&pos, idx.clone());
        let (_, info) = unwrap_charts(&mut md, None).unwrap();
        let m = &info.candidates;
        assert_eq!(m.len(), SEAM_CANDIDATES.len());
        assert!(m[info.chosen].0 <= m[0].0);
        assert!(info.result.0 <= m[info.chosen].0 + 1e-9);
        assert!(info.result.1 <= m[0].1 + SEAM_STRETCH_BUDGET + 1e-12);
        let mut md2 = MeshData::from_positions(&pos, idx);
        let (_, info2) = unwrap_charts(&mut md2, None).unwrap();
        assert_eq!(info, info2);
        assert_eq!(md, md2);
    }
}
