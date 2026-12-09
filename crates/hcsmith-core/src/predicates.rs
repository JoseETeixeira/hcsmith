//! Port of the robust 2D predicates of Blender `blenlib/intern/math_boolean.cc` (Blender v5.2.0).
//!
//! Blender uses J. R. Shewchuk's public-domain `predicates.c` (May 18, 1996) in the namespace
//! `robust_pred`. This file ports the double-precision adaptive `orient2d` and `incircle` with
//! their expansion helpers, the error bounds of `exactinit()` and the `sgn` wrappers
//! `blender::orient2d(double2, ...)` and `blender::incircle(double2, ...)`.
//! The macros of the C file are small inline functions here. The operation order is unchanged,
//! so every intermediate value is the same as in Blender.

/// `epsilon` of `exactinit()`: the largest power of two with `1.0 + epsilon == 1.0` (2^-53).
const EPSILON: f64 = 1.0 / 9007199254740992.0;
/// `splitter` of `exactinit()`: 2^ceil(53 / 2) + 1.
const SPLITTER: f64 = 134217729.0;

const RESULTERRBOUND: f64 = (3.0 + 8.0 * EPSILON) * EPSILON;
const CCWERRBOUND_A: f64 = (3.0 + 16.0 * EPSILON) * EPSILON;
const CCWERRBOUND_B: f64 = (2.0 + 12.0 * EPSILON) * EPSILON;
const CCWERRBOUND_C: f64 = (9.0 + 64.0 * EPSILON) * EPSILON * EPSILON;
const ICCERRBOUND_A: f64 = (10.0 + 96.0 * EPSILON) * EPSILON;
const ICCERRBOUND_B: f64 = (4.0 + 48.0 * EPSILON) * EPSILON;
const ICCERRBOUND_C: f64 = (44.0 + 576.0 * EPSILON) * EPSILON * EPSILON;

#[inline(always)]
fn absolute(a: f64) -> f64 {
    if a >= 0.0 { a } else { -a }
}

/// `Fast_Two_Sum(a, b, x, y)`.
#[inline(always)]
fn fast_two_sum(a: f64, b: f64) -> (f64, f64) {
    let x = a + b;
    let bvirt = x - a;
    (x, b - bvirt)
}

/// `Two_Sum_Tail(a, b, x, y)`.
#[inline(always)]
fn two_sum_tail(a: f64, b: f64, x: f64) -> f64 {
    let bvirt = x - a;
    let avirt = x - bvirt;
    let bround = b - bvirt;
    let around = a - avirt;
    around + bround
}

/// `Two_Sum(a, b, x, y)`.
#[inline(always)]
fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let x = a + b;
    (x, two_sum_tail(a, b, x))
}

/// `Two_Diff_Tail(a, b, x, y)`.
#[inline(always)]
fn two_diff_tail(a: f64, b: f64, x: f64) -> f64 {
    let bvirt = a - x;
    let avirt = x + bvirt;
    let bround = bvirt - b;
    let around = a - avirt;
    around + bround
}

/// `Two_Diff(a, b, x, y)`.
#[inline(always)]
fn two_diff(a: f64, b: f64) -> (f64, f64) {
    let x = a - b;
    (x, two_diff_tail(a, b, x))
}

/// `Split(a, ahi, alo)`.
#[inline(always)]
fn split(a: f64) -> (f64, f64) {
    let c = SPLITTER * a;
    let abig = c - a;
    let ahi = c - abig;
    (ahi, a - ahi)
}

/// `Two_Product_Tail(a, b, x, y)`.
#[inline(always)]
fn two_product_tail(a: f64, b: f64, x: f64) -> f64 {
    let (ahi, alo) = split(a);
    let (bhi, blo) = split(b);
    let err1 = x - (ahi * bhi);
    let err2 = err1 - (alo * bhi);
    let err3 = err2 - (ahi * blo);
    (alo * blo) - err3
}

/// `Two_Product(a, b, x, y)`.
#[inline(always)]
fn two_product(a: f64, b: f64) -> (f64, f64) {
    let x = a * b;
    (x, two_product_tail(a, b, x))
}

/// `Two_Product_Presplit(a, b, bhi, blo, x, y)`.
#[inline(always)]
fn two_product_presplit(a: f64, b: f64, bhi: f64, blo: f64) -> (f64, f64) {
    let x = a * b;
    let (ahi, alo) = split(a);
    let err1 = x - (ahi * bhi);
    let err2 = err1 - (alo * bhi);
    let err3 = err2 - (ahi * blo);
    (x, (alo * blo) - err3)
}

/// `Square(a, x, y)`.
#[inline(always)]
fn square(a: f64) -> (f64, f64) {
    let x = a * a;
    let (ahi, alo) = split(a);
    let err1 = x - (ahi * ahi);
    let err3 = err1 - ((ahi + ahi) * alo);
    (x, (alo * alo) - err3)
}

/// `Two_One_Sum(a1, a0, b, x2, x1, x0)`.
#[inline(always)]
fn two_one_sum(a1: f64, a0: f64, b: f64) -> (f64, f64, f64) {
    let (i, x0) = two_sum(a0, b);
    let (x2, x1) = two_sum(a1, i);
    (x2, x1, x0)
}

/// `Two_One_Diff(a1, a0, b, x2, x1, x0)`.
#[inline(always)]
fn two_one_diff(a1: f64, a0: f64, b: f64) -> (f64, f64, f64) {
    let (i, x0) = two_diff(a0, b);
    let (x2, x1) = two_sum(a1, i);
    (x2, x1, x0)
}

/// `Two_Two_Sum(a1, a0, b1, b0, x3, x2, x1, x0)`.
#[inline(always)]
fn two_two_sum(a1: f64, a0: f64, b1: f64, b0: f64) -> [f64; 4] {
    let (j, z0, x0) = two_one_sum(a1, a0, b0);
    let (x3, x2, x1) = two_one_sum(j, z0, b1);
    [x0, x1, x2, x3]
}

/// `Two_Two_Diff(a1, a0, b1, b0, x3, x2, x1, x0)`.
#[inline(always)]
fn two_two_diff(a1: f64, a0: f64, b1: f64, b0: f64) -> [f64; 4] {
    let (j, z0, x0) = two_one_diff(a1, a0, b0);
    let (x3, x2, x1) = two_one_diff(j, z0, b1);
    [x0, x1, x2, x3]
}

/// `fast_expansion_sum_zeroelim()`: h = e + f. Returns the length of h.
fn fast_expansion_sum_zeroelim(
    elen: usize,
    e: &[f64],
    flen: usize,
    f: &[f64],
    h: &mut [f64],
) -> usize {
    // The C code reads e[elen] or f[flen] (one past the end) in some steps and does not use
    // the value. A read past the end returns 0.0 here.
    let eat = |i: usize| -> f64 { if i < e.len() { e[i] } else { 0.0 } };
    let fat = |i: usize| -> f64 { if i < f.len() { f[i] } else { 0.0 } };
    let mut enow = e[0];
    let mut fnow = f[0];
    let mut eindex = 0usize;
    let mut findex = 0usize;
    let mut q;
    if (fnow > enow) == (fnow > -enow) {
        q = enow;
        eindex += 1;
        enow = eat(eindex);
    } else {
        q = fnow;
        findex += 1;
        fnow = fat(findex);
    }
    let mut hindex = 0usize;
    if eindex < elen && findex < flen {
        let (qnew, hh);
        if (fnow > enow) == (fnow > -enow) {
            (qnew, hh) = fast_two_sum(enow, q);
            eindex += 1;
            enow = eat(eindex);
        } else {
            (qnew, hh) = fast_two_sum(fnow, q);
            findex += 1;
            fnow = fat(findex);
        }
        q = qnew;
        if hh != 0.0 {
            h[hindex] = hh;
            hindex += 1;
        }
        while eindex < elen && findex < flen {
            let (qnew, hh);
            if (fnow > enow) == (fnow > -enow) {
                (qnew, hh) = two_sum(q, enow);
                eindex += 1;
                if eindex < elen {
                    enow = e[eindex];
                }
            } else {
                (qnew, hh) = two_sum(q, fnow);
                findex += 1;
                if findex < flen {
                    fnow = f[findex];
                }
            }
            q = qnew;
            if hh != 0.0 {
                h[hindex] = hh;
                hindex += 1;
            }
        }
    }
    while eindex < elen {
        let (qnew, hh) = two_sum(q, enow);
        eindex += 1;
        if eindex < elen {
            enow = e[eindex];
        }
        q = qnew;
        if hh != 0.0 {
            h[hindex] = hh;
            hindex += 1;
        }
    }
    while findex < flen {
        let (qnew, hh) = two_sum(q, fnow);
        findex += 1;
        if findex < flen {
            fnow = f[findex];
        }
        q = qnew;
        if hh != 0.0 {
            h[hindex] = hh;
            hindex += 1;
        }
    }
    if q != 0.0 || hindex == 0 {
        h[hindex] = q;
        hindex += 1;
    }
    hindex
}

/// `scale_expansion_zeroelim()`: h = b * e. Returns the length of h.
fn scale_expansion_zeroelim(elen: usize, e: &[f64], b: f64, h: &mut [f64]) -> usize {
    let (bhi, blo) = split(b);
    let (mut q, hh) = two_product_presplit(e[0], b, bhi, blo);
    let mut hindex = 0usize;
    if hh != 0.0 {
        h[hindex] = hh;
        hindex += 1;
    }
    for &enow in &e[1..elen] {
        let (product1, product0) = two_product_presplit(enow, b, bhi, blo);
        let (sum, hh) = two_sum(q, product0);
        if hh != 0.0 {
            h[hindex] = hh;
            hindex += 1;
        }
        let (qn, hh) = fast_two_sum(product1, sum);
        q = qn;
        if hh != 0.0 {
            h[hindex] = hh;
            hindex += 1;
        }
    }
    if q != 0.0 || hindex == 0 {
        h[hindex] = q;
        hindex += 1;
    }
    hindex
}

/// `estimate()`: one-word estimate of an expansion.
fn estimate(elen: usize, e: &[f64]) -> f64 {
    let mut q = e[0];
    for &v in &e[1..elen] {
        q += v;
    }
    q
}

fn orient2dadapt(pa: [f64; 2], pb: [f64; 2], pc: [f64; 2], detsum: f64) -> f64 {
    let acx = pa[0] - pc[0];
    let bcx = pb[0] - pc[0];
    let acy = pa[1] - pc[1];
    let bcy = pb[1] - pc[1];

    let (detleft, detlefttail) = two_product(acx, bcy);
    let (detright, detrighttail) = two_product(acy, bcx);

    let b = two_two_diff(detleft, detlefttail, detright, detrighttail);

    let mut det = estimate(4, &b);
    let mut errbound = CCWERRBOUND_B * detsum;
    if det >= errbound || -det >= errbound {
        return det;
    }

    let acxtail = two_diff_tail(pa[0], pc[0], acx);
    let bcxtail = two_diff_tail(pb[0], pc[0], bcx);
    let acytail = two_diff_tail(pa[1], pc[1], acy);
    let bcytail = two_diff_tail(pb[1], pc[1], bcy);

    if acxtail == 0.0 && acytail == 0.0 && bcxtail == 0.0 && bcytail == 0.0 {
        return det;
    }

    errbound = CCWERRBOUND_C * detsum + RESULTERRBOUND * absolute(det);
    det += (acx * bcytail + bcy * acxtail) - (acy * bcxtail + bcx * acytail);
    if det >= errbound || -det >= errbound {
        return det;
    }

    let mut c1 = [0.0f64; 8];
    let mut c2 = [0.0f64; 12];
    let mut d = [0.0f64; 16];

    let (s1, s0) = two_product(acxtail, bcy);
    let (t1, t0) = two_product(acytail, bcx);
    let u = two_two_diff(s1, s0, t1, t0);
    let c1length = fast_expansion_sum_zeroelim(4, &b, 4, &u, &mut c1);

    let (s1, s0) = two_product(acx, bcytail);
    let (t1, t0) = two_product(acy, bcxtail);
    let u = two_two_diff(s1, s0, t1, t0);
    let c2length = fast_expansion_sum_zeroelim(c1length, &c1, 4, &u, &mut c2);

    let (s1, s0) = two_product(acxtail, bcytail);
    let (t1, t0) = two_product(acytail, bcxtail);
    let u = two_two_diff(s1, s0, t1, t0);
    let dlength = fast_expansion_sum_zeroelim(c2length, &c2, 4, &u, &mut d);

    d[dlength - 1]
}

/// `robust_pred::orient2d()`: adaptive exact 2D orientation. Positive if pa, pb, pc are CCW.
pub fn orient2d_value(pa: [f64; 2], pb: [f64; 2], pc: [f64; 2]) -> f64 {
    let detleft = (pa[0] - pc[0]) * (pb[1] - pc[1]);
    let detright = (pa[1] - pc[1]) * (pb[0] - pc[0]);
    let det = detleft - detright;
    let detsum;
    if detleft > 0.0 {
        if detright <= 0.0 {
            return det;
        }
        detsum = detleft + detright;
    } else if detleft < 0.0 {
        if detright >= 0.0 {
            return det;
        }
        detsum = -detleft - detright;
    } else {
        return det;
    }
    let errbound = CCWERRBOUND_A * detsum;
    if det >= errbound || -det >= errbound {
        return det;
    }
    orient2dadapt(pa, pb, pc, detsum)
}

/// One step of `incircleadapt` that adds `temp` to the running `fin` expansion
/// (`finlength = fast_expansion_sum_zeroelim(finlength, finnow, ...); swap(finnow, finother)`).
struct Fin {
    now: Vec<f64>,
    other: Vec<f64>,
    len: usize,
}

impl Fin {
    fn add(&mut self, tlen: usize, t: &[f64]) {
        self.len = fast_expansion_sum_zeroelim(self.len, &self.now, tlen, t, &mut self.other);
        std::mem::swap(&mut self.now, &mut self.other);
    }
}

#[allow(clippy::too_many_lines)]
fn incircleadapt(pa: [f64; 2], pb: [f64; 2], pc: [f64; 2], pd: [f64; 2], permanent: f64) -> f64 {
    let adx = pa[0] - pd[0];
    let bdx = pb[0] - pd[0];
    let cdx = pc[0] - pd[0];
    let ady = pa[1] - pd[1];
    let bdy = pb[1] - pd[1];
    let cdy = pc[1] - pd[1];

    let mut axbc = [0.0; 8];
    let mut axxbc = [0.0; 16];
    let mut aybc = [0.0; 8];
    let mut ayybc = [0.0; 16];
    let mut adet = [0.0; 32];
    let mut bxca = [0.0; 8];
    let mut bxxca = [0.0; 16];
    let mut byca = [0.0; 8];
    let mut byyca = [0.0; 16];
    let mut bdet = [0.0; 32];
    let mut cxab = [0.0; 8];
    let mut cxxab = [0.0; 16];
    let mut cyab = [0.0; 8];
    let mut cyyab = [0.0; 16];
    let mut cdet = [0.0; 32];
    let mut abdet = [0.0; 64];

    let (bdxcdy1, bdxcdy0) = two_product(bdx, cdy);
    let (cdxbdy1, cdxbdy0) = two_product(cdx, bdy);
    let bc = two_two_diff(bdxcdy1, bdxcdy0, cdxbdy1, cdxbdy0);
    let axbclen = scale_expansion_zeroelim(4, &bc, adx, &mut axbc);
    let axxbclen = scale_expansion_zeroelim(axbclen, &axbc, adx, &mut axxbc);
    let aybclen = scale_expansion_zeroelim(4, &bc, ady, &mut aybc);
    let ayybclen = scale_expansion_zeroelim(aybclen, &aybc, ady, &mut ayybc);
    let alen = fast_expansion_sum_zeroelim(axxbclen, &axxbc, ayybclen, &ayybc, &mut adet);

    let (cdxady1, cdxady0) = two_product(cdx, ady);
    let (adxcdy1, adxcdy0) = two_product(adx, cdy);
    let ca = two_two_diff(cdxady1, cdxady0, adxcdy1, adxcdy0);
    let bxcalen = scale_expansion_zeroelim(4, &ca, bdx, &mut bxca);
    let bxxcalen = scale_expansion_zeroelim(bxcalen, &bxca, bdx, &mut bxxca);
    let bycalen = scale_expansion_zeroelim(4, &ca, bdy, &mut byca);
    let byycalen = scale_expansion_zeroelim(bycalen, &byca, bdy, &mut byyca);
    let blen = fast_expansion_sum_zeroelim(bxxcalen, &bxxca, byycalen, &byyca, &mut bdet);

    let (adxbdy1, adxbdy0) = two_product(adx, bdy);
    let (bdxady1, bdxady0) = two_product(bdx, ady);
    let ab = two_two_diff(adxbdy1, adxbdy0, bdxady1, bdxady0);
    let cxablen = scale_expansion_zeroelim(4, &ab, cdx, &mut cxab);
    let cxxablen = scale_expansion_zeroelim(cxablen, &cxab, cdx, &mut cxxab);
    let cyablen = scale_expansion_zeroelim(4, &ab, cdy, &mut cyab);
    let cyyablen = scale_expansion_zeroelim(cyablen, &cyab, cdy, &mut cyyab);
    let clen = fast_expansion_sum_zeroelim(cxxablen, &cxxab, cyyablen, &cyyab, &mut cdet);

    let ablen = fast_expansion_sum_zeroelim(alen, &adet, blen, &bdet, &mut abdet);
    let mut fin = Fin {
        now: vec![0.0; 1152],
        other: vec![0.0; 1152],
        len: 0,
    };
    fin.len = fast_expansion_sum_zeroelim(ablen, &abdet, clen, &cdet, &mut fin.now);

    let mut det = estimate(fin.len, &fin.now);
    let mut errbound = ICCERRBOUND_B * permanent;
    if det >= errbound || -det >= errbound {
        return det;
    }

    let adxtail = two_diff_tail(pa[0], pd[0], adx);
    let adytail = two_diff_tail(pa[1], pd[1], ady);
    let bdxtail = two_diff_tail(pb[0], pd[0], bdx);
    let bdytail = two_diff_tail(pb[1], pd[1], bdy);
    let cdxtail = two_diff_tail(pc[0], pd[0], cdx);
    let cdytail = two_diff_tail(pc[1], pd[1], cdy);
    if adxtail == 0.0
        && bdxtail == 0.0
        && cdxtail == 0.0
        && adytail == 0.0
        && bdytail == 0.0
        && cdytail == 0.0
    {
        return det;
    }

    errbound = ICCERRBOUND_C * permanent + RESULTERRBOUND * absolute(det);
    det += ((adx * adx + ady * ady)
        * ((bdx * cdytail + cdy * bdxtail) - (bdy * cdxtail + cdx * bdytail))
        + 2.0 * (adx * adxtail + ady * adytail) * (bdx * cdy - bdy * cdx))
        + ((bdx * bdx + bdy * bdy)
            * ((cdx * adytail + ady * cdxtail) - (cdy * adxtail + adx * cdytail))
            + 2.0 * (bdx * bdxtail + bdy * bdytail) * (cdx * ady - cdy * adx))
        + ((cdx * cdx + cdy * cdy)
            * ((adx * bdytail + bdy * adxtail) - (ady * bdxtail + bdx * adytail))
            + 2.0 * (cdx * cdxtail + cdy * cdytail) * (adx * bdy - ady * bdx));
    if det >= errbound || -det >= errbound {
        return det;
    }

    let mut aa = [0.0; 4];
    let mut bb = [0.0; 4];
    let mut cc = [0.0; 4];
    if bdxtail != 0.0 || bdytail != 0.0 || cdxtail != 0.0 || cdytail != 0.0 {
        let (adxadx1, adxadx0) = square(adx);
        let (adyady1, adyady0) = square(ady);
        aa = two_two_sum(adxadx1, adxadx0, adyady1, adyady0);
    }
    if cdxtail != 0.0 || cdytail != 0.0 || adxtail != 0.0 || adytail != 0.0 {
        let (bdxbdx1, bdxbdx0) = square(bdx);
        let (bdybdy1, bdybdy0) = square(bdy);
        bb = two_two_sum(bdxbdx1, bdxbdx0, bdybdy1, bdybdy0);
    }
    if adxtail != 0.0 || adytail != 0.0 || bdxtail != 0.0 || bdytail != 0.0 {
        let (cdxcdx1, cdxcdx0) = square(cdx);
        let (cdycdy1, cdycdy0) = square(cdy);
        cc = two_two_sum(cdxcdx1, cdxcdx0, cdycdy1, cdycdy0);
    }

    let mut temp8 = [0.0; 8];
    let mut temp16a = [0.0; 16];
    let mut temp16b = [0.0; 16];
    let mut temp16c = [0.0; 16];
    let mut temp32a = [0.0; 32];
    let mut temp32b = [0.0; 32];
    let mut temp48 = [0.0; 48];
    let mut temp64 = [0.0; 64];
    let mut axtbc = [0.0; 8];
    let mut aytbc = [0.0; 8];
    let mut bxtca = [0.0; 8];
    let mut bytca = [0.0; 8];
    let mut cxtab = [0.0; 8];
    let mut cytab = [0.0; 8];
    let mut axtbclen = 0;
    let mut aytbclen = 0;
    let mut bxtcalen = 0;
    let mut bytcalen = 0;
    let mut cxtablen = 0;
    let mut cytablen = 0;
    let mut axtcc = [0.0; 8];
    let mut axtbb = [0.0; 8];
    let mut aytbb = [0.0; 8];
    let mut aytcc = [0.0; 8];
    let mut bxtaa = [0.0; 8];
    let mut bxtcc = [0.0; 8];
    let mut bytcc = [0.0; 8];
    let mut bytaa = [0.0; 8];
    let mut cxtbb = [0.0; 8];
    let mut cxtaa = [0.0; 8];
    let mut cytaa = [0.0; 8];
    let mut cytbb = [0.0; 8];

    // One block of the form:
    //   xtyz = scale(yz, tail); temp16a = scale(xtyz, 2 * d1);
    //   xtp = scale(p, tail); temp16b = scale(xtp, d2);
    //   xtq = scale(q, tail); temp16c = scale(xtq, -d3);
    //   temp32a = temp16a + temp16b; temp48 = temp16c + temp32a; fin += temp48.
    macro_rules! tail_block {
        ($yz:expr, $tail:expr, $d1:expr, $xtyz:ident, $xtyzlen:ident,
         $p:expr, $xtp:ident, $d2:expr, $q:expr, $xtq:ident, $d3:expr) => {{
            $xtyzlen = scale_expansion_zeroelim(4, &$yz, $tail, &mut $xtyz);
            let temp16alen = scale_expansion_zeroelim($xtyzlen, &$xtyz, 2.0 * $d1, &mut temp16a);
            let xtplen = scale_expansion_zeroelim(4, &$p, $tail, &mut $xtp);
            let temp16blen = scale_expansion_zeroelim(xtplen, &$xtp, $d2, &mut temp16b);
            let xtqlen = scale_expansion_zeroelim(4, &$q, $tail, &mut $xtq);
            let temp16clen = scale_expansion_zeroelim(xtqlen, &$xtq, -$d3, &mut temp16c);
            let temp32alen = fast_expansion_sum_zeroelim(
                temp16alen,
                &temp16a,
                temp16blen,
                &temp16b,
                &mut temp32a,
            );
            let temp48len = fast_expansion_sum_zeroelim(
                temp16clen,
                &temp16c,
                temp32alen,
                &temp32a,
                &mut temp48,
            );
            fin.add(temp48len, &temp48);
        }};
    }

    if adxtail != 0.0 {
        tail_block!(
            bc, adxtail, adx, axtbc, axtbclen, cc, axtcc, bdy, bb, axtbb, cdy
        );
    }
    if adytail != 0.0 {
        tail_block!(
            bc, adytail, ady, aytbc, aytbclen, bb, aytbb, cdx, cc, aytcc, bdx
        );
    }
    if bdxtail != 0.0 {
        tail_block!(
            ca, bdxtail, bdx, bxtca, bxtcalen, aa, bxtaa, cdy, cc, bxtcc, ady
        );
    }
    if bdytail != 0.0 {
        tail_block!(
            ca, bdytail, bdy, bytca, bytcalen, cc, bytcc, adx, aa, bytaa, cdx
        );
    }
    if cdxtail != 0.0 {
        tail_block!(
            ab, cdxtail, cdx, cxtab, cxtablen, bb, cxtbb, ady, aa, cxtaa, bdy
        );
    }
    if cdytail != 0.0 {
        tail_block!(
            ab, cdytail, cdy, cytab, cytablen, aa, cytaa, bdx, bb, cytbb, adx
        );
    }

    // Second-order blocks. `xt` is the tail of this point, (p1, p1t, p2, p2t) give the
    // two other points for the `bct` expansions.
    let mut xtyzt = [0.0; 16];
    let mut xtyztt = [0.0; 8];
    let mut yzt = [0.0; 8];
    let mut yztt = [0.0; 4];

    // The function for one point: compute yzt/yztt, then the x tail and y tail parts.
    // Arguments follow the C code of the `(adxtail != 0.0) || (adytail != 0.0)` block.
    #[allow(clippy::too_many_arguments)]
    fn second_order(
        fin: &mut Fin,
        others_nonzero: bool,
        // For `u`: Two_Product(o1xtail, o2y), Two_Product(o1x, o2ytail).
        // For `v`: Two_Product(o2xtail, -o1y), Two_Product(o2x, -o1ytail).
        o1x: f64,
        o1xtail: f64,
        o1y: f64,
        o1ytail: f64,
        o2x: f64,
        o2xtail: f64,
        o2y: f64,
        o2ytail: f64,
        // This point.
        dx: f64,
        dxtail: f64,
        dy: f64,
        dytail: f64,
        xtyz: &[f64],
        xtyzlen: usize,
        ytyz: &[f64],
        ytyzlen: usize,
        // `temp8 = scale(m1, dxtail) * o2ytail` (m1 = o2 lift) and `scale(m2, -dxtail) * o1ytail`.
        m_x_first: &[f64; 4],
        m_x_first_tail: f64,
        m_x_second: &[f64; 4],
        m_x_second_tail: f64,
        bufs: &mut (
            &mut [f64; 8],
            &mut [f64; 16],
            &mut [f64; 16],
            &mut [f64; 32],
            &mut [f64; 32],
            &mut [f64; 48],
            &mut [f64; 64],
            &mut [f64; 16],
            &mut [f64; 8],
            &mut [f64; 8],
            &mut [f64; 4],
        ),
    ) {
        let (temp8, temp16a, temp16b, temp32a, temp32b, temp48, temp64, xtyzt, xtyztt, yzt, yztt) =
            bufs;
        let yztlen;
        let yzttlen;
        if others_nonzero {
            let (ti1, ti0) = two_product(o1xtail, o2y);
            let (tj1, tj0) = two_product(o1x, o2ytail);
            let u = two_two_sum(ti1, ti0, tj1, tj0);
            let negate = -o1y;
            let (ti1, ti0) = two_product(o2xtail, negate);
            let negate = -o1ytail;
            let (tj1, tj0) = two_product(o2x, negate);
            let v = two_two_sum(ti1, ti0, tj1, tj0);
            yztlen = fast_expansion_sum_zeroelim(4, &u, 4, &v, &mut yzt[..]);

            let (ti1, ti0) = two_product(o1xtail, o2ytail);
            let (tj1, tj0) = two_product(o2xtail, o1ytail);
            **yztt = two_two_diff(ti1, ti0, tj1, tj0);
            yzttlen = 4;
        } else {
            yzt[0] = 0.0;
            yztlen = 1;
            yztt[0] = 0.0;
            yzttlen = 1;
        }

        if dxtail != 0.0 {
            let temp16alen = scale_expansion_zeroelim(xtyzlen, xtyz, dxtail, &mut temp16a[..]);
            let xtyztlen = scale_expansion_zeroelim(yztlen, &yzt[..], dxtail, &mut xtyzt[..]);
            let temp32alen =
                scale_expansion_zeroelim(xtyztlen, &xtyzt[..], 2.0 * dx, &mut temp32a[..]);
            let temp48len = fast_expansion_sum_zeroelim(
                temp16alen,
                &temp16a[..],
                temp32alen,
                &temp32a[..],
                &mut temp48[..],
            );
            fin.add(temp48len, &temp48[..]);
            if m_x_first_tail != 0.0 {
                let temp8len = scale_expansion_zeroelim(4, m_x_first, dxtail, &mut temp8[..]);
                let temp16alen = scale_expansion_zeroelim(
                    temp8len,
                    &temp8[..],
                    m_x_first_tail,
                    &mut temp16a[..],
                );
                fin.add(temp16alen, &temp16a[..]);
            }
            if m_x_second_tail != 0.0 {
                let temp8len = scale_expansion_zeroelim(4, m_x_second, -dxtail, &mut temp8[..]);
                let temp16alen = scale_expansion_zeroelim(
                    temp8len,
                    &temp8[..],
                    m_x_second_tail,
                    &mut temp16a[..],
                );
                fin.add(temp16alen, &temp16a[..]);
            }

            let temp32alen =
                scale_expansion_zeroelim(xtyztlen, &xtyzt[..], dxtail, &mut temp32a[..]);
            let xtyzttlen = scale_expansion_zeroelim(yzttlen, &yztt[..], dxtail, &mut xtyztt[..]);
            let temp16alen =
                scale_expansion_zeroelim(xtyzttlen, &xtyztt[..], 2.0 * dx, &mut temp16a[..]);
            let temp16blen =
                scale_expansion_zeroelim(xtyzttlen, &xtyztt[..], dxtail, &mut temp16b[..]);
            let temp32blen = fast_expansion_sum_zeroelim(
                temp16alen,
                &temp16a[..],
                temp16blen,
                &temp16b[..],
                &mut temp32b[..],
            );
            let temp64len = fast_expansion_sum_zeroelim(
                temp32alen,
                &temp32a[..],
                temp32blen,
                &temp32b[..],
                &mut temp64[..],
            );
            fin.add(temp64len, &temp64[..]);
        }
        if dytail != 0.0 {
            let temp16alen = scale_expansion_zeroelim(ytyzlen, ytyz, dytail, &mut temp16a[..]);
            let ytyztlen = scale_expansion_zeroelim(yztlen, &yzt[..], dytail, &mut xtyzt[..]);
            let temp32alen =
                scale_expansion_zeroelim(ytyztlen, &xtyzt[..], 2.0 * dy, &mut temp32a[..]);
            let temp48len = fast_expansion_sum_zeroelim(
                temp16alen,
                &temp16a[..],
                temp32alen,
                &temp32a[..],
                &mut temp48[..],
            );
            fin.add(temp48len, &temp48[..]);

            let temp32alen =
                scale_expansion_zeroelim(ytyztlen, &xtyzt[..], dytail, &mut temp32a[..]);
            let ytyzttlen = scale_expansion_zeroelim(yzttlen, &yztt[..], dytail, &mut xtyztt[..]);
            let temp16alen =
                scale_expansion_zeroelim(ytyzttlen, &xtyztt[..], 2.0 * dy, &mut temp16a[..]);
            let temp16blen =
                scale_expansion_zeroelim(ytyzttlen, &xtyztt[..], dytail, &mut temp16b[..]);
            let temp32blen = fast_expansion_sum_zeroelim(
                temp16alen,
                &temp16a[..],
                temp16blen,
                &temp16b[..],
                &mut temp32b[..],
            );
            let temp64len = fast_expansion_sum_zeroelim(
                temp32alen,
                &temp32a[..],
                temp32blen,
                &temp32b[..],
                &mut temp64[..],
            );
            fin.add(temp64len, &temp64[..]);
        }
    }

    let mut bufs = (
        &mut temp8,
        &mut temp16a,
        &mut temp16b,
        &mut temp32a,
        &mut temp32b,
        &mut temp48,
        &mut temp64,
        &mut xtyzt,
        &mut xtyztt,
        &mut yzt,
        &mut yztt,
    );

    if adxtail != 0.0 || adytail != 0.0 {
        // bct from (b, c): u = bdxtail*cdy + bdx*cdytail, v = cdxtail*(-bdy) + cdx*(-bdytail),
        // bctt = bdxtail*cdytail - cdxtail*bdytail.
        // x part: cc * adxtail * bdytail and bb * (-adxtail) * cdytail.
        second_order(
            &mut fin,
            bdxtail != 0.0 || bdytail != 0.0 || cdxtail != 0.0 || cdytail != 0.0,
            bdx,
            bdxtail,
            bdy,
            bdytail,
            cdx,
            cdxtail,
            cdy,
            cdytail,
            adx,
            adxtail,
            ady,
            adytail,
            &axtbc,
            axtbclen,
            &aytbc,
            aytbclen,
            &cc,
            bdytail,
            &bb,
            cdytail,
            &mut bufs,
        );
    }
    if bdxtail != 0.0 || bdytail != 0.0 {
        // cat from (c, a): u = cdxtail*ady + cdx*adytail, v = adxtail*(-cdy) + adx*(-cdytail),
        // catt = cdxtail*adytail - adxtail*cdytail.
        // x part: aa * bdxtail * cdytail and cc * (-bdxtail) * adytail.
        second_order(
            &mut fin,
            cdxtail != 0.0 || cdytail != 0.0 || adxtail != 0.0 || adytail != 0.0,
            cdx,
            cdxtail,
            cdy,
            cdytail,
            adx,
            adxtail,
            ady,
            adytail,
            bdx,
            bdxtail,
            bdy,
            bdytail,
            &bxtca,
            bxtcalen,
            &bytca,
            bytcalen,
            &aa,
            cdytail,
            &cc,
            adytail,
            &mut bufs,
        );
    }
    if cdxtail != 0.0 || cdytail != 0.0 {
        // abt from (a, b): u = adxtail*bdy + adx*bdytail, v = bdxtail*(-ady) + bdx*(-adytail),
        // abtt = adxtail*bdytail - bdxtail*adytail.
        // x part: bb * cdxtail * adytail and aa * (-cdxtail) * bdytail.
        second_order(
            &mut fin,
            adxtail != 0.0 || adytail != 0.0 || bdxtail != 0.0 || bdytail != 0.0,
            adx,
            adxtail,
            ady,
            adytail,
            bdx,
            bdxtail,
            bdy,
            bdytail,
            cdx,
            cdxtail,
            cdy,
            cdytail,
            &cxtab,
            cxtablen,
            &cytab,
            cytablen,
            &bb,
            adytail,
            &aa,
            bdytail,
            &mut bufs,
        );
    }

    fin.now[fin.len - 1]
}

/// `robust_pred::incircle()`: adaptive exact incircle test. Positive if pd is inside the
/// circle through pa, pb, pc (when they are CCW).
pub fn incircle_value(pa: [f64; 2], pb: [f64; 2], pc: [f64; 2], pd: [f64; 2]) -> f64 {
    let adx = pa[0] - pd[0];
    let bdx = pb[0] - pd[0];
    let cdx = pc[0] - pd[0];
    let ady = pa[1] - pd[1];
    let bdy = pb[1] - pd[1];
    let cdy = pc[1] - pd[1];

    let bdxcdy = bdx * cdy;
    let cdxbdy = cdx * bdy;
    let alift = adx * adx + ady * ady;

    let cdxady = cdx * ady;
    let adxcdy = adx * cdy;
    let blift = bdx * bdx + bdy * bdy;

    let adxbdy = adx * bdy;
    let bdxady = bdx * ady;
    let clift = cdx * cdx + cdy * cdy;

    let det = alift * (bdxcdy - cdxbdy) + blift * (cdxady - adxcdy) + clift * (adxbdy - bdxady);

    let permanent = (absolute(bdxcdy) + absolute(cdxbdy)) * alift
        + (absolute(cdxady) + absolute(adxcdy)) * blift
        + (absolute(adxbdy) + absolute(bdxady)) * clift;
    let errbound = ICCERRBOUND_A * permanent;
    if det > errbound || -det > errbound {
        return det;
    }
    incircleadapt(pa, pb, pc, pd, permanent)
}

/// `sgn()` of `math_boolean.cc`.
#[inline]
fn sgn(x: f64) -> i32 {
    if x > 0.0 {
        1
    } else if x < 0.0 {
        -1
    } else {
        0
    }
}

/// `blender::orient2d(const double2 &a, const double2 &b, const double2 &c)`: sign of the
/// exact orientation: 1 if CCW, -1 if CW, 0 if collinear.
#[inline]
pub fn orient2d(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> i32 {
    sgn(orient2d_value(a, b, c))
}

/// `blender::incircle(const double2 &a, ...)`: sign of the exact incircle determinant.
#[inline]
pub fn incircle(a: [f64; 2], b: [f64; 2], c: [f64; 2], d: [f64; 2]) -> i32 {
    sgn(incircle_value(a, b, c, d))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Small deterministic generator (xorshift64*), so the test needs no dependency.
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 >> 12;
            self.0 ^= self.0 << 25;
            self.0 ^= self.0 >> 27;
            self.0.wrapping_mul(0x2545F4914F6CDD1D)
        }
        fn int(&mut self, n: i64) -> i64 {
            (self.next() % (2 * n as u64 + 1)) as i64 - n
        }
    }

    /// Points are k * 2^-20 with |k| < 2^27: the f64 values and their differences are exact,
    /// but the products are not. Then the exact sign comes from i128 arithmetic on k.
    fn pt(k: [i64; 2]) -> [f64; 2] {
        let s = 1.0 / 1048576.0;
        [k[0] as f64 * s, k[1] as f64 * s]
    }

    fn exact_orient(a: [i64; 2], b: [i64; 2], c: [i64; 2]) -> i32 {
        let acx = (a[0] - c[0]) as i128;
        let acy = (a[1] - c[1]) as i128;
        let bcx = (b[0] - c[0]) as i128;
        let bcy = (b[1] - c[1]) as i128;
        (acx * bcy - acy * bcx).signum() as i32
    }

    #[test]
    fn orient2d_exact_sign() {
        let mut r = Rng(0x9E3779B97F4A7C15);
        let big = 1i64 << 26;
        for i in 0..200_000 {
            let a = [r.int(big), r.int(big)];
            let b = [r.int(big), r.int(big)];
            // Near-collinear c (half of the cases): on the line a-b plus a small offset.
            let c = if i % 2 == 0 {
                let t = r.int(1 << 10);
                [
                    a[0] + (b[0] - a[0]) / 1024 * t + r.int(2),
                    a[1] + (b[1] - a[1]) / 1024 * t + r.int(2),
                ]
            } else {
                [r.int(big), r.int(big)]
            };
            assert_eq!(
                orient2d(pt(a), pt(b), pt(c)),
                exact_orient(a, b, c),
                "{a:?} {b:?} {c:?}"
            );
        }
    }

    /// Minimal signed big integer (sign, little-endian u64 limbs) for the exact reference.
    #[derive(Clone, Debug)]
    struct Big {
        neg: bool,
        mag: Vec<u64>,
    }

    impl Big {
        fn from_i128(v: i128) -> Big {
            let m = v.unsigned_abs();
            let mut b = Big {
                neg: v < 0,
                mag: vec![m as u64, (m >> 64) as u64],
            };
            b.trim();
            b
        }
        fn trim(&mut self) {
            while self.mag.last() == Some(&0) {
                self.mag.pop();
            }
            if self.mag.is_empty() {
                self.neg = false;
            }
        }
        fn cmp_mag(a: &[u64], b: &[u64]) -> std::cmp::Ordering {
            if a.len() != b.len() {
                return a.len().cmp(&b.len());
            }
            for i in (0..a.len()).rev() {
                if a[i] != b[i] {
                    return a[i].cmp(&b[i]);
                }
            }
            std::cmp::Ordering::Equal
        }
        fn add_mag(a: &[u64], b: &[u64]) -> Vec<u64> {
            let mut r = Vec::new();
            let mut carry = 0u128;
            for i in 0..a.len().max(b.len()) {
                let s = *a.get(i).unwrap_or(&0) as u128 + *b.get(i).unwrap_or(&0) as u128 + carry;
                r.push(s as u64);
                carry = s >> 64;
            }
            r.push(carry as u64);
            r
        }
        fn sub_mag(a: &[u64], b: &[u64]) -> Vec<u64> {
            let mut r = Vec::new();
            let mut borrow = 0i128;
            for i in 0..a.len() {
                let mut d = a[i] as i128 - *b.get(i).unwrap_or(&0) as i128 - borrow;
                borrow = 0;
                if d < 0 {
                    d += 1i128 << 64;
                    borrow = 1;
                }
                r.push(d as u64);
            }
            r
        }
        fn add(&self, o: &Big) -> Big {
            let mut r = if self.neg == o.neg {
                Big {
                    neg: self.neg,
                    mag: Self::add_mag(&self.mag, &o.mag),
                }
            } else if Self::cmp_mag(&self.mag, &o.mag) != std::cmp::Ordering::Less {
                Big {
                    neg: self.neg,
                    mag: Self::sub_mag(&self.mag, &o.mag),
                }
            } else {
                Big {
                    neg: o.neg,
                    mag: Self::sub_mag(&o.mag, &self.mag),
                }
            };
            r.trim();
            r
        }
        fn neg(&self) -> Big {
            let mut r = self.clone();
            r.neg = !r.neg;
            r.trim();
            r
        }
        fn sub(&self, o: &Big) -> Big {
            self.add(&o.neg())
        }
        fn mul(&self, o: &Big) -> Big {
            let mut r = vec![0u64; self.mag.len() + o.mag.len() + 1];
            for (i, &x) in self.mag.iter().enumerate() {
                let mut carry = 0u128;
                for (j, &y) in o.mag.iter().enumerate() {
                    let t = r[i + j] as u128 + x as u128 * y as u128 + carry;
                    r[i + j] = t as u64;
                    carry = t >> 64;
                }
                let mut k = i + o.mag.len();
                while carry != 0 {
                    let t = r[k] as u128 + carry;
                    r[k] = t as u64;
                    carry = t >> 64;
                    k += 1;
                }
            }
            let mut b = Big {
                neg: self.neg != o.neg,
                mag: r,
            };
            b.trim();
            b
        }
        fn signum(&self) -> i32 {
            if self.mag.is_empty() {
                0
            } else if self.neg {
                -1
            } else {
                1
            }
        }
    }

    /// A float32-like value m * 2^-e (|m| < 2^24, 0 <= e <= 40) as (f64, integer scaled by 2^40).
    fn f32ish(r: &mut Rng) -> (f64, i128) {
        let m = r.int((1 << 24) - 1);
        let e = (r.next() % 41) as i32;
        let v = m as f64 * (2.0f64).powi(-e);
        (v, (m as i128) << (40 - e))
    }

    fn exact_incircle_big(p: [[i128; 2]; 4]) -> i32 {
        let d = p[3];
        let rel = |q: [i128; 2]| (Big::from_i128(q[0] - d[0]), Big::from_i128(q[1] - d[1]));
        let (adx, ady) = rel(p[0]);
        let (bdx, bdy) = rel(p[1]);
        let (cdx, cdy) = rel(p[2]);
        let alift = adx.mul(&adx).add(&ady.mul(&ady));
        let blift = bdx.mul(&bdx).add(&bdy.mul(&bdy));
        let clift = cdx.mul(&cdx).add(&cdy.mul(&cdy));
        let t1 = alift.mul(&bdx.mul(&cdy).sub(&cdx.mul(&bdy)));
        let t2 = blift.mul(&cdx.mul(&ady).sub(&adx.mul(&cdy)));
        let t3 = clift.mul(&adx.mul(&bdy).sub(&bdx.mul(&ady)));
        t1.add(&t2).add(&t3).signum()
    }

    #[test]
    fn orient2d_exact_sign_mixed_exponents() {
        // Float32-like values with mixed exponents: the differences are not always exact, so the
        // tail terms of orient2dadapt are used. c is on the line a-b in x (c = a), near in y.
        let mut r = Rng(0x5851F42D4C957F2D);
        for i in 0..200_000 {
            let mut f = [[0.0f64; 2]; 3];
            let mut k = [[0i128; 2]; 3];
            for j in 0..3 {
                for c in 0..2 {
                    let (v, n) = f32ish(&mut r);
                    f[j][c] = v;
                    k[j][c] = n;
                }
            }
            if i % 2 == 0 {
                f[2] = f[0];
                k[2] = k[0];
                let (v, n) = f32ish(&mut r);
                if v.abs() < 1e-6 {
                    f[2][1] += v;
                    k[2][1] += n;
                    if f[2][1] - f[0][1] != v {
                        continue; // The sum is not exact; skip.
                    }
                }
            }
            let big = |p: [i128; 2]| (Big::from_i128(p[0]), Big::from_i128(p[1]));
            let (ax, ay) = big(k[0]);
            let (bx, by) = big(k[1]);
            let (cx, cy) = big(k[2]);
            let det = ax
                .sub(&cx)
                .mul(&by.sub(&cy))
                .sub(&ay.sub(&cy).mul(&bx.sub(&cx)));
            assert_eq!(orient2d(f[0], f[1], f[2]), det.signum(), "{f:?}");
        }
    }

    #[test]
    fn incircle_exact_sign() {
        let mut r = Rng(0xD1B54A32D192ED03);
        let mut tails = 0;
        for i in 0..200_000 {
            let mut f = [[0.0f64; 2]; 4];
            let mut k = [[0i128; 2]; 4];
            for j in 0..4 {
                for c in 0..2 {
                    let (v, n) = f32ish(&mut r);
                    f[j][c] = v;
                    k[j][c] = n;
                }
            }
            if i % 2 == 0 {
                // Make d near-cocircular: d = a reflected over the line b-c is not exact, so
                // use d = a + tiny offset (incircle of a point near a vertex is near zero).
                let (v, n) = f32ish(&mut r);
                f[3] = [f[0][0] + v * 1e-30, f[0][1]];
                let _ = n;
                // Rebuild the exact value of d from its f64 (it may not be f32-like).
                let fx = f[3][0];
                let bits = fx.to_bits();
                let exp = ((bits >> 52) & 0x7ff) as i32;
                let man = (bits & ((1u64 << 52) - 1)) | if exp != 0 { 1u64 << 52 } else { 0 };
                let e2 = exp - 1075; // fx = man * 2^e2
                if e2 + 40 < 0 || e2 + 40 > 60 {
                    continue;
                }
                let n = (man as i128) << (e2 + 40);
                k[3] = [if fx < 0.0 { -n } else { n }, k[0][1]];
                tails += 1;
            }
            assert_eq!(
                incircle(f[0], f[1], f[2], f[3]),
                exact_incircle_big(k),
                "{f:?}"
            );
        }
        assert!(tails > 1000);
    }
}
