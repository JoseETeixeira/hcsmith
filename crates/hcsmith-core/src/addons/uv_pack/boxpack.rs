//! Port of Blender 5.2 `blenlib/intern/boxpack_2d.cc` (`BLI_box_pack_2d`, with USE_MERGE,
//! USE_FREE_STRIP and USE_PACK_BIAS) and of `blenlib/intern/sort.cc` (`BLI_qsort_r`, the
//! Bentley-McIlroy quicksort that `BLI_box_pack_2d` uses to sort vertices).

/// `BoxPack`: input `w`, `h`; output `x`, `y`.
#[derive(Clone, Copy, Debug, Default)]
pub struct BoxPack {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
    /// Vertex ids (BL, TR, TL, BR); internal.
    v: [usize; 4],
}

impl BoxPack {
    pub fn new(w: f32, h: f32) -> BoxPack {
        BoxPack { x: 0.0, y: 0.0, w, h, v: [0; 4] }
    }
}

#[derive(Clone, Copy, Default)]
struct BoxVert {
    x: f32,
    y: f32,
    free: i32,
    used: bool,
    index: u32,
    bias: f32,
    trb: Option<usize>,
    blb: Option<usize>,
    brb: Option<usize>,
    tlb: Option<usize>,
    isect_cache: [Option<usize>; 4],
}

const EPSILON: f32 = 0.0000001;
const EPSILON_MERGE: f32 = 0.00001;
const EPSILON_BIAS: f32 = 0.000001;
const BLF: i32 = 1;
const TRF: i32 = 2;
const TLF: i32 = 4;
const BRF: i32 = 8;
const CORNERFLAGS: i32 = BLF | TRF | TLF | BRF;
const BL: usize = 0;
const TR: usize = 1;
const TL: usize = 2;
const BR: usize = 3;

fn quad_flag(q: usize) -> i32 {
    1 << q
}

struct Packer<'a> {
    boxes: &'a mut [BoxPack],
    verts: Vec<BoxVert>,
}

impl Packer<'_> {
    fn xmin(&self, b: usize) -> f32 {
        self.verts[self.boxes[b].v[BL]].x
    }
    fn xmax(&self, b: usize) -> f32 {
        self.verts[self.boxes[b].v[TR]].x
    }
    fn ymin(&self, b: usize) -> f32 {
        self.verts[self.boxes[b].v[BL]].y
    }
    fn ymax(&self, b: usize) -> f32 {
        self.verts[self.boxes[b].v[TR]].y
    }
    fn v34x_update(&mut self, b: usize) {
        let v = self.boxes[b].v;
        self.verts[v[TL]].x = self.verts[v[BL]].x;
        self.verts[v[BR]].x = self.verts[v[TR]].x;
    }
    fn v34y_update(&mut self, b: usize) {
        let v = self.boxes[b].v;
        self.verts[v[TL]].y = self.verts[v[TR]].y;
        self.verts[v[BR]].y = self.verts[v[BL]].y;
    }
    fn xmin_set(&mut self, b: usize, f: f32) {
        let v = self.boxes[b].v;
        self.verts[v[TR]].x = f + self.boxes[b].w;
        self.verts[v[BL]].x = f;
        self.v34x_update(b);
    }
    fn xmax_set(&mut self, b: usize, f: f32) {
        let v = self.boxes[b].v;
        self.verts[v[BL]].x = f - self.boxes[b].w;
        self.verts[v[TR]].x = f;
        self.v34x_update(b);
    }
    fn ymin_set(&mut self, b: usize, f: f32) {
        let v = self.boxes[b].v;
        self.verts[v[TR]].y = f + self.boxes[b].h;
        self.verts[v[BL]].y = f;
        self.v34y_update(b);
    }
    fn ymax_set(&mut self, b: usize, f: f32) {
        let v = self.boxes[b].v;
        self.verts[v[BL]].y = f - self.boxes[b].h;
        self.verts[v[TR]].y = f;
        self.v34y_update(b);
    }
    fn isect(&self, a: usize, b: usize) -> bool {
        !(self.xmin(a) + EPSILON >= self.xmax(b)
            || self.ymin(a) + EPSILON >= self.ymax(b)
            || self.xmax(a) - EPSILON <= self.xmin(b)
            || self.ymax(a) - EPSILON <= self.ymin(b))
    }
    fn bias_update(&mut self, v: usize) {
        let vv = &mut self.verts[v];
        vv.bias = (vv.x * vv.y) * EPSILON_BIAS;
    }
    /// The USE_MERGE block: `A->free &= B->free & ~MASK; B = A;` (or the reverse), where A and B
    /// are vertex slots of two boxes.
    fn merge(&mut self, a_box: usize, a_slot: usize, b_box: usize, b_slot: usize, mask: i32) {
        let a = self.boxes[a_box].v[a_slot];
        let b = self.boxes[b_box].v[b_slot];
        if self.verts[a].used {
            self.verts[a].free &= self.verts[b].free & !mask;
            self.boxes[b_box].v[b_slot] = a;
        } else {
            self.verts[b].free &= self.verts[a].free & !mask;
            self.boxes[a_box].v[a_slot] = b;
        }
    }
}

fn vertex_sort(verts: &[BoxVert], bw: f32, bh: f32, i1: u32, i2: u32) -> i32 {
    let v1 = &verts[i1 as usize];
    let v2 = &verts[i2 as usize];
    if v1.free == 0 && v2.free == 0 {
        return 0;
    }
    if v1.free == 0 {
        return 1;
    }
    if v2.free == 0 {
        return -1;
    }
    let mut a1 = (v1.x + bw).max(v1.y + bh);
    let mut a2 = (v2.x + bw).max(v2.y + bh);
    a1 += v1.bias;
    a2 += v2.bias;
    if a1 > a2 {
        return 1;
    }
    if a1 < a2 {
        return -1;
    }
    0
}

/// `BLI_qsort_r` on a slice (Bentley-McIlroy; same comparisons and swaps as Blender).
pub fn qsort_r<T: Copy>(a: &mut [T], cmp: &mut impl FnMut(&T, &T) -> i32) {
    let mut base = 0usize;
    let mut n = a.len();
    loop {
        let s = &mut a[base..base + n];
        let mut swap_cnt = false;
        if n < 7 {
            for pm in 1..n {
                let mut pl = pm;
                while pl > 0 && cmp(&s[pl - 1], &s[pl]) > 0 {
                    s.swap(pl, pl - 1);
                    pl -= 1;
                }
            }
            return;
        }
        let mut pm = n / 2;
        if n > 7 {
            let mut pl = 0;
            let mut pn = n - 1;
            if n > 40 {
                let d = n / 8;
                pl = med3(s, pl, pl + d, pl + 2 * d, cmp);
                pm = med3(s, pm - d, pm, pm + d, cmp);
                pn = med3(s, pn - 2 * d, pn - d, pn, cmp);
            }
            pm = med3(s, pl, pm, pn, cmp);
        }
        s.swap(0, pm);
        let (mut pa, mut pb) = (1usize, 1usize);
        // pc, pd can go to 0 (one before pb's start); use isize.
        let (mut pc, mut pd) = ((n - 1) as isize, (n - 1) as isize);
        loop {
            while pb as isize <= pc {
                let r = cmp(&s[pb], &s[0]);
                if r > 0 {
                    break;
                }
                if r == 0 {
                    swap_cnt = true;
                    s.swap(pa, pb);
                    pa += 1;
                }
                pb += 1;
            }
            while pb as isize <= pc {
                let r = cmp(&s[pc as usize], &s[0]);
                if r < 0 {
                    break;
                }
                if r == 0 {
                    swap_cnt = true;
                    s.swap(pc as usize, pd as usize);
                    pd -= 1;
                }
                pc -= 1;
            }
            if pb as isize > pc {
                break;
            }
            s.swap(pb, pc as usize);
            swap_cnt = true;
            pb += 1;
            pc -= 1;
        }
        if !swap_cnt {
            for pm in 1..n {
                let mut pl = pm;
                while pl > 0 && cmp(&s[pl - 1], &s[pl]) > 0 {
                    s.swap(pl, pl - 1);
                    pl -= 1;
                }
            }
            return;
        }
        let pn = n;
        let r = pa.min(pb - pa);
        vecswap(s, 0, pb - r, r);
        let pd_u = pd as isize;
        let pc_u = pc;
        let r = ((pd_u - pc_u) as usize).min(pn - pd_u as usize - 1);
        vecswap(s, pb, pn - r, r);
        let r = pb - pa;
        if r > 1 {
            qsort_r(&mut s[..r], cmp);
        }
        let r = (pd_u - pc_u) as usize;
        if r > 1 {
            base += pn - r;
            n = r;
            continue;
        }
        return;
    }
}

fn med3<T: Copy>(s: &[T], a: usize, b: usize, c: usize, cmp: &mut impl FnMut(&T, &T) -> i32) -> usize {
    if cmp(&s[a], &s[b]) < 0 {
        if cmp(&s[b], &s[c]) < 0 {
            b
        } else if cmp(&s[a], &s[c]) < 0 {
            c
        } else {
            a
        }
    } else if cmp(&s[b], &s[c]) > 0 {
        b
    } else if cmp(&s[a], &s[c]) < 0 {
        a
    } else {
        c
    }
}

fn vecswap<T: Copy>(s: &mut [T], a: usize, b: usize, n: usize) {
    for i in 0..n {
        s.swap(a + i, b + i);
    }
}

/// `BLI_box_pack_2d` with `sort_boxes = false` (the only use in the UV packer). Returns
/// (tot_x, tot_y).
pub fn box_pack_2d(boxes: &mut [BoxPack]) -> (f32, f32) {
    let len = boxes.len();
    if len == 0 {
        return (0.0, 0.0);
    }
    let mut verts = vec![BoxVert::default(); 4 * len];
    let mut i = 0u32;
    for (bi, b) in boxes.iter_mut().enumerate() {
        let base = bi * 4;
        let frees = [CORNERFLAGS & !TRF, CORNERFLAGS & !BLF, CORNERFLAGS & !BRF, CORNERFLAGS & !TLF];
        for k in 0..4 {
            let v = &mut verts[base + k];
            v.free = frees[k];
            v.used = false;
            v.index = i;
            i += 1;
            match k {
                BL => v.trb = Some(bi),
                TR => v.blb = Some(bi),
                TL => v.brb = Some(bi),
                _ => v.tlb = Some(bi),
            }
            b.v[k] = base + k;
        }
    }
    let mut p = Packer { boxes, verts };
    let mut vertex_pack_indices: Vec<u32> = vec![0; 4 * len];

    // First box.
    let b0 = 0;
    let v = p.boxes[b0].v;
    p.verts[v[BL]].free = 0;
    p.verts[v[BR]].free &= !(BLF | BRF);
    p.verts[v[TL]].free &= !(BLF | TLF);
    let mut tot_x = p.boxes[b0].w;
    let mut tot_y = p.boxes[b0].h;
    p.xmin_set(b0, 0.0);
    p.ymin_set(b0, 0.0);
    p.boxes[b0].x = 0.0;
    p.boxes[b0].y = 0.0;
    for k in 0..4 {
        let vk = p.boxes[b0].v[k];
        p.verts[vk].used = true;
        p.bias_update(vk);
    }
    for k in 0..3 {
        vertex_pack_indices[k] = p.verts[p.boxes[b0].v[k + 1]].index;
    }
    let mut verts_pack_len = 3usize;

    for bi in 1..len {
        let (bw, bh) = (p.boxes[bi].w, p.boxes[bi].h);
        {
            let verts = &p.verts;
            qsort_r(&mut vertex_pack_indices[..verts_pack_len], &mut |a: &u32, b: &u32| vertex_sort(verts, bw, bh, *a, *b));
        }
        // Strip free vertices.
        let mut k = verts_pack_len - 1;
        while k != 0 && p.verts[vertex_pack_indices[k] as usize].free == 0 {
            k -= 1;
        }
        verts_pack_len = k + 1;

        let mut isect = true;
        let mut vi = 0;
        while vi < verts_pack_len && isect {
            let vert = vertex_pack_indices[vi] as usize;
            let mut j = 0;
            while j < 4 && isect {
                if p.verts[vert].free & quad_flag(j) != 0 {
                    let (vx, vy) = (p.verts[vert].x, p.verts[vert].y);
                    match j {
                        BL => {
                            p.xmax_set(bi, vx);
                            p.ymax_set(bi, vy);
                        }
                        TR => {
                            p.xmin_set(bi, vx);
                            p.ymin_set(bi, vy);
                        }
                        TL => {
                            p.xmax_set(bi, vx);
                            p.ymin_set(bi, vy);
                        }
                        _ => {
                            p.xmin_set(bi, vx);
                            p.ymax_set(bi, vy);
                        }
                    }
                    isect = false;
                    let cache = p.verts[vert].isect_cache[j];
                    if p.xmin(bi) < 0.0 || p.ymin(bi) < 0.0 || cache.is_some_and(|c| p.isect(bi, c)) {
                        isect = true;
                    } else {
                        for bt in 0..bi {
                            if p.isect(bi, bt) {
                                p.verts[vert].isect_cache[j] = Some(bt);
                                isect = true;
                                break;
                            }
                        }
                    }
                    if !isect {
                        tot_x = p.xmax(bi).max(tot_x);
                        tot_y = p.ymax(bi).max(tot_y);
                        p.verts[vert].free &= !quad_flag(j);
                        match j {
                            TR => {
                                p.boxes[bi].v[BL] = vert;
                                p.verts[vert].trb = Some(bi);
                            }
                            TL => {
                                p.boxes[bi].v[BR] = vert;
                                p.verts[vert].tlb = Some(bi);
                            }
                            BR => {
                                p.boxes[bi].v[TL] = vert;
                                p.verts[vert].brb = Some(bi);
                            }
                            _ => {
                                p.boxes[bi].v[TR] = vert;
                                p.verts[vert].blb = Some(bi);
                            }
                        }
                        let bv = p.boxes[bi].v;
                        if p.xmin(bi) <= 0.0 {
                            p.verts[bv[TL]].free &= !(TLF | BLF);
                            p.verts[bv[BL]].free &= !(TLF | BLF);
                        } else if p.ymin(bi) <= 0.0 {
                            p.verts[bv[BL]].free &= !(BRF | BLF);
                            p.verts[bv[BR]].free &= !(BRF | BLF);
                        }
                        let vv = p.verts[vert];
                        if let (Some(tlb), Some(trb)) = (vv.tlb, vv.trb).filter2(|a, b| bi == *a || bi == *b) {
                            if (p.boxes[tlb].h - p.boxes[trb].h).abs() < EPSILON_MERGE {
                                // A = trb->v[TL], B = tlb->v[TR], MASK = BLF | BRF.
                                p.merge(trb, TL, tlb, TR, BLF | BRF);
                            } else if p.boxes[tlb].h > p.boxes[trb].h {
                                let t = p.boxes[trb].v[TL];
                                p.verts[t].free &= !(TLF | BLF);
                            } else {
                                let t = p.boxes[tlb].v[TR];
                                p.verts[t].free &= !(TRF | BRF);
                            }
                        } else if let (Some(blb), Some(brb)) = (vv.blb, vv.brb).filter2(|a, b| bi == *a || bi == *b) {
                            if (p.boxes[blb].h - p.boxes[brb].h).abs() < EPSILON_MERGE {
                                // A = blb->v[BR], B = brb->v[BL], MASK = TRF | TLF.
                                p.merge(blb, BR, brb, BL, TRF | TLF);
                            } else if p.boxes[blb].h > p.boxes[brb].h {
                                let t = p.boxes[brb].v[BL];
                                p.verts[t].free &= !(TLF | BLF);
                            } else {
                                let t = p.boxes[blb].v[BR];
                                p.verts[t].free &= !(TRF | BRF);
                            }
                        }
                        let vv = p.verts[vert];
                        if let (Some(tlb), Some(blb)) = (vv.tlb, vv.blb).filter2(|a, b| bi == *a || bi == *b) {
                            if (p.boxes[tlb].w - p.boxes[blb].w).abs() < EPSILON_MERGE {
                                // A = blb->v[TL], B = tlb->v[BL], MASK = TRF | BRF.
                                p.merge(blb, TL, tlb, BL, TRF | BRF);
                            } else if p.boxes[tlb].w > p.boxes[blb].w {
                                let t = p.boxes[blb].v[TL];
                                p.verts[t].free &= !(TLF | TRF);
                            } else {
                                let t = p.boxes[tlb].v[BL];
                                p.verts[t].free &= !(BLF | BRF);
                            }
                        } else if let (Some(trb), Some(brb)) = (vv.trb, vv.brb).filter2(|a, b| bi == *a || bi == *b) {
                            if (p.boxes[trb].w - p.boxes[brb].w).abs() < EPSILON_MERGE {
                                // A = brb->v[TR], B = trb->v[BR], MASK = TLF | BLF.
                                p.merge(brb, TR, trb, BR, TLF | BLF);
                            } else if p.boxes[trb].w > p.boxes[brb].w {
                                let t = p.boxes[brb].v[TR];
                                p.verts[t].free &= !(TLF | TRF);
                            } else {
                                let t = p.boxes[trb].v[BR];
                                p.verts[t].free &= !(BLF | BRF);
                            }
                        }
                        for k in 0..4 {
                            let vk = p.boxes[bi].v[k];
                            if !p.verts[vk].used {
                                p.verts[vk].used = true;
                                p.bias_update(vk);
                                vertex_pack_indices[verts_pack_len] = p.verts[vk].index;
                                verts_pack_len += 1;
                            }
                        }
                        p.boxes[bi].x = p.xmin(bi);
                        p.boxes[bi].y = p.ymin(bi);
                    }
                }
                j += 1;
            }
            vi += 1;
        }
    }
    (tot_x, tot_y)
}

/// Helper for the `vert->a && vert->b && ELEM(box, vert->a, vert->b)` tests.
trait Filter2 {
    fn filter2(self, f: impl Fn(&usize, &usize) -> bool) -> (Option<usize>, Option<usize>);
}

impl Filter2 for (Option<usize>, Option<usize>) {
    fn filter2(self, f: impl Fn(&usize, &usize) -> bool) -> (Option<usize>, Option<usize>) {
        match self {
            (Some(a), Some(b)) if f(&a, &b) => (Some(a), Some(b)),
            _ => (None, None),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qsort_matches_sorted() {
        let mut v: Vec<i32> = (0..200).map(|i| (i * 7919) % 211 - 50).collect();
        let mut w = v.clone();
        qsort_r(&mut v, &mut |a: &i32, b: &i32| (*a > *b) as i32 - (*a < *b) as i32);
        w.sort();
        assert_eq!(v, w);
    }

    #[test]
    fn boxes_do_not_overlap() {
        let mut b: Vec<BoxPack> = (0..30).map(|i| BoxPack::new(1.0 + (i % 5) as f32 * 0.3, 0.5 + (i % 3) as f32 * 0.4)).collect();
        let (tx, ty) = box_pack_2d(&mut b);
        for i in 0..b.len() {
            assert!(b[i].x >= 0.0 && b[i].y >= 0.0 && b[i].x + b[i].w <= tx + 1e-5 && b[i].y + b[i].h <= ty + 1e-5);
            for j in 0..i {
                let sep = b[i].x + b[i].w <= b[j].x + 1e-5 || b[j].x + b[j].w <= b[i].x + 1e-5 || b[i].y + b[i].h <= b[j].y + 1e-5 || b[j].y + b[j].h <= b[i].y + 1e-5;
                assert!(sep, "{i} {j}");
            }
        }
    }
}
