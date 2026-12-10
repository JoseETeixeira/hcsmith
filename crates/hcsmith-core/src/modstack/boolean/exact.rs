//! The arithmetic of the Blender EXACT boolean (`mpq_class` of GMP and `double`), for the
//! templated ports (`delaunay_2d.cc`, `mesh_intersect.cc`, `mesh_boolean.cc`).
//!
//! - [`Mpq`] is `num_rational::BigRational` (pure Rust, MIT or Apache-2.0). Like `mpq_class`,
//!   it keeps the value in lowest terms after each operation, so equal values compare equal.
//! - [`mpq_get_d`] is `mpq_get_d` of GMP: the conversion to `double` truncates (rounds toward
//!   zero). Blender uses this value (`FatCo::approx`) in the filters and in some length
//!   comparisons, so the rounding mode must be the same.
//! - [`Fat`] is `FatCo<T>` of `delaunay_2d.cc`.

use num_bigint::{BigInt, BigUint, Sign};
use num_rational::BigRational;
use num_traits::{One, ToPrimitive, Zero};

/// `mpq_class`.
pub type Mpq = BigRational;

/// `ldexp(m, e)` for an integer mantissa `m` < 2^53 (exact when the result is a normal number).
fn ldexp(m: f64, e: i64) -> f64 {
    let mut r = m;
    let mut e = e;
    while e > 1000 {
        r *= 2f64.powi(1000);
        e -= 1000;
    }
    while e < -1000 {
        r *= 2f64.powi(-1000);
        e += 1000;
    }
    r * 2f64.powi(e as i32)
}

/// `mpq_get_d`: the double nearest to `q` in the direction of zero.
pub fn mpq_get_d(q: &Mpq) -> f64 {
    let n = q.numer();
    if n.is_zero() {
        return 0.0;
    }
    let neg = n.sign() == Sign::Minus;
    let na: &BigUint = n.magnitude();
    let da: &BigUint = q.denom().magnitude();
    let nb = na.bits() as i64;
    let db = da.bits() as i64;
    // q = na / da is in [2^(nb-db-1), 2^(nb-db+1)). Scale by 2^s so the integer quotient has
    // 54 or 55 bits, then keep the top 53 bits (floor of a floor is the floor).
    let s = 54 - (nb - db);
    let quo = if s >= 0 {
        (na << (s as usize)) / da
    } else {
        na / (da << ((-s) as usize))
    };
    let qb = quo.bits() as i64;
    let drop = qb - 53;
    let m = if drop > 0 {
        (quo >> (drop as usize)).to_u64().unwrap()
    } else {
        quo.to_u64().unwrap()
    };
    let r = ldexp(m as f64, drop.max(0) - s);
    if neg { -r } else { r }
}

/// `mpq_class(double)`: the exact value of a finite double.
pub fn mpq_from_f64(v: f64) -> Mpq {
    Mpq::from_float(v).expect("finite double")
}

/// `FatCo<T>`: the exact coordinate, its double approximation and the absolute values of the
/// approximation (for the error bounds of the filters).
#[derive(Clone, Debug, PartialEq)]
pub struct Fat<T> {
    pub exact: [T; 2],
    pub approx: [f64; 2],
    pub abs_approx: [f64; 2],
}

impl<T: CdtNum> Fat<T> {
    /// `FatCo(const VecBase<T, 2> &v)`.
    pub fn new(v: [T; 2]) -> Self {
        let approx = [v[0].get_d(), v[1].get_d()];
        Fat {
            exact: v,
            approx,
            abs_approx: [approx[0].abs(), approx[1].abs()],
        }
    }
}

/// The template argument `T` of `delaunay_2d.cc` (`double` or `mpq_class`).
pub trait CdtNum: Clone + PartialEq + PartialOrd + std::fmt::Debug {
    /// `std::is_same_v<T, mpq_class>`.
    const EXACT: bool;
    fn from_int(v: i64) -> Self;
    fn add(&self, o: &Self) -> Self;
    fn sub(&self, o: &Self) -> Self;
    fn mul(&self, o: &Self) -> Self;
    fn div(&self, o: &Self) -> Self;
    /// `math_to_double` (`mpq_get_d` for `mpq_class`).
    fn get_d(&self) -> f64;
    fn is_zero_v(&self) -> bool;
    /// `filtered_orient2d<T>`.
    fn filtered_orient2d(a: &Fat<Self>, b: &Fat<Self>, c: &Fat<Self>) -> i32;
    /// `filtered_incircle<T>`.
    fn filtered_incircle(a: &Fat<Self>, b: &Fat<Self>, c: &Fat<Self>, d: &Fat<Self>) -> i32;
    /// `in_line<T>`.
    fn in_line(a: &Fat<Self>, b: &Fat<Self>, c: &Fat<Self>) -> bool;
    /// `math::interpolate(a, b, t)` = `a * (1 - t) + b * t`.
    fn interpolate(a: &[Self; 2], b: &[Self; 2], t: &Self) -> [Self; 2];
    /// `isect_seg_seg(v1, v2, v3, v4)` of `math_vec.cc`: the kind and `lambda` on `v1 v2`.
    fn isect_seg_seg(
        v1: &[Self; 2],
        v2: &[Self; 2],
        v3: &[Self; 2],
        v4: &[Self; 2],
    ) -> (IsectKind, Self);
}

/// `isect_result::kind`.
#[derive(PartialEq, Eq, Clone, Copy, Debug)]
pub enum IsectKind {
    /// `LINE_LINE_COLINEAR`.
    Colinear,
    /// `LINE_LINE_NONE`.
    None,
    /// `LINE_LINE_EXACT`.
    Exact,
    /// `LINE_LINE_CROSS`.
    Cross,
}

impl CdtNum for f64 {
    const EXACT: bool = false;
    #[inline]
    fn from_int(v: i64) -> Self {
        v as f64
    }
    #[inline]
    fn add(&self, o: &Self) -> Self {
        self + o
    }
    #[inline]
    fn sub(&self, o: &Self) -> Self {
        self - o
    }
    #[inline]
    fn mul(&self, o: &Self) -> Self {
        self * o
    }
    #[inline]
    fn div(&self, o: &Self) -> Self {
        self / o
    }
    #[inline]
    fn get_d(&self) -> f64 {
        *self
    }
    #[inline]
    fn is_zero_v(&self) -> bool {
        *self == 0.0
    }
    #[inline]
    fn filtered_orient2d(a: &Fat<f64>, b: &Fat<f64>, c: &Fat<f64>) -> i32 {
        crate::predicates::orient2d(a.approx, b.approx, c.approx)
    }
    #[inline]
    fn filtered_incircle(a: &Fat<f64>, b: &Fat<f64>, c: &Fat<f64>, d: &Fat<f64>) -> i32 {
        crate::predicates::incircle(a.approx, b.approx, c.approx, d.approx)
    }
    fn in_line(a: &Fat<f64>, b: &Fat<f64>, c: &Fat<f64>) -> bool {
        let (a, b, c) = (a.approx, b.approx, c.approx);
        let ab = [b[0] - a[0], b[1] - a[1]];
        let ac = [c[0] - a[0], c[1] - a[1]];
        let mut d = ab[0] * ac[0];
        d += ab[1] * ac[1];
        if d < 0.0 {
            return false;
        }
        let bc = [c[0] - b[0], c[1] - b[1]];
        let mut d2 = bc[0] * ac[0];
        d2 += bc[1] * ac[1];
        d2 >= 0.0
    }
    #[inline]
    fn interpolate(a: &[f64; 2], b: &[f64; 2], t: &f64) -> [f64; 2] {
        [a[0] * (1.0 - t) + b[0] * t, a[1] * (1.0 - t) + b[1] * t]
    }
    /// `isect_seg_seg(const double2 &v1, ...)`.
    fn isect_seg_seg(
        v1: &[f64; 2],
        v2: &[f64; 2],
        v3: &[f64; 2],
        v4: &[f64; 2],
    ) -> (IsectKind, f64) {
        let div = (v2[0] - v1[0]) * (v4[1] - v3[1]) - (v2[1] - v1[1]) * (v4[0] - v3[0]);
        if div == 0.0 {
            return (IsectKind::Colinear, 0.0);
        }
        let lambda = ((v1[1] - v3[1]) * (v4[0] - v3[0]) - (v1[0] - v3[0]) * (v4[1] - v3[1])) / div;
        let mu = ((v1[1] - v3[1]) * (v2[0] - v1[0]) - (v1[0] - v3[0]) * (v2[1] - v1[1])) / div;
        let kind = if (0.0..=1.0).contains(&lambda) && (0.0..=1.0).contains(&mu) {
            if lambda == 0.0 || lambda == 1.0 || mu == 0.0 || mu == 1.0 {
                IsectKind::Exact
            } else {
                IsectKind::Cross
            }
        } else {
            IsectKind::None
        };
        (kind, lambda)
    }
}

/// A rational as a numerator and a positive denominator, not reduced. The exact predicates use
/// it: a sign of a sum of products does not need the gcd reduction of `BigRational`.
pub(crate) struct Frac {
    pub(crate) n: BigInt,
    pub(crate) d: BigInt,
}

impl Frac {
    pub(crate) fn of(q: &Mpq) -> Frac {
        Frac {
            n: q.numer().clone(),
            d: q.denom().clone(),
        }
    }
    pub(crate) fn sub(&self, o: &Frac) -> Frac {
        if self.d == o.d {
            return Frac {
                n: &self.n - &o.n,
                d: self.d.clone(),
            };
        }
        Frac {
            n: &self.n * &o.d - &o.n * &self.d,
            d: &self.d * &o.d,
        }
    }
    pub(crate) fn mul(&self, o: &Frac) -> Frac {
        Frac {
            n: &self.n * &o.n,
            d: &self.d * &o.d,
        }
    }
    pub(crate) fn add(&self, o: &Frac) -> Frac {
        if self.d == o.d {
            return Frac {
                n: &self.n + &o.n,
                d: self.d.clone(),
            };
        }
        Frac {
            n: &self.n * &o.d + &o.n * &self.d,
            d: &self.d * &o.d,
        }
    }
    /// The sign of `self - o`.
    pub(crate) fn cmp_sign(&self, o: &Frac) -> i32 {
        let l = &self.n * &o.d;
        let r = &o.n * &self.d;
        match l.cmp(&r) {
            std::cmp::Ordering::Less => -1,
            std::cmp::Ordering::Equal => 0,
            std::cmp::Ordering::Greater => 1,
        }
    }
    /// The reduced value (one gcd).
    pub(crate) fn to_mpq(&self) -> Mpq {
        Mpq::new(self.n.clone(), self.d.clone())
    }
    pub(crate) fn sign(&self) -> i32 {
        match self.n.sign() {
            Sign::Minus => -1,
            Sign::NoSign => 0,
            Sign::Plus => 1,
        }
    }
}

/// `orient2d(const mpq2 &a, const mpq2 &b, const mpq2 &c)` of `math_boolean.cc`: the sign of
/// `(a0 - c0) * (b1 - c1) - (a1 - c1) * (b0 - c0)`.
pub fn orient2d_mpq(a: &[Mpq; 2], b: &[Mpq; 2], c: &[Mpq; 2]) -> i32 {
    let [a0, a1, b0, b1, c0, c1] = [&a[0], &a[1], &b[0], &b[1], &c[0], &c[1]].map(Frac::of);
    let detleft = a0.sub(&c0).mul(&b1.sub(&c1));
    let detright = a1.sub(&c1).mul(&b0.sub(&c0));
    detleft.cmp_sign(&detright)
}

/// `incircle(const mpq2 &a, ...)` of `math_boolean.cc`: the sign of its determinant.
pub fn incircle_mpq(a: &[Mpq; 2], b: &[Mpq; 2], c: &[Mpq; 2], d: &[Mpq; 2]) -> i32 {
    let [ax, ay, bx, by, cx, cy, dx, dy] =
        [&a[0], &a[1], &b[0], &b[1], &c[0], &c[1], &d[0], &d[1]].map(Frac::of);
    let adx = ax.sub(&dx);
    let bdx = bx.sub(&dx);
    let cdx = cx.sub(&dx);
    let ady = ay.sub(&dy);
    let bdy = by.sub(&dy);
    let cdy = cy.sub(&dy);
    let alift = adx.mul(&adx).add(&ady.mul(&ady));
    let blift = bdx.mul(&bdx).add(&bdy.mul(&bdy));
    let clift = cdx.mul(&cdx).add(&cdy.mul(&cdy));
    let t1 = alift.mul(&bdx.mul(&cdy).sub(&cdx.mul(&bdy)));
    let t2 = blift.mul(&cdx.mul(&ady).sub(&adx.mul(&cdy)));
    let t3 = clift.mul(&adx.mul(&bdy).sub(&bdx.mul(&ady)));
    t1.add(&t2).add(&t3).sign()
}

/// The sign of the dot product `(b - a) . (c - a)` (exact).
fn dot_sign_mpq(a: &[Mpq; 2], b: &[Mpq; 2], c: &[Mpq; 2]) -> i32 {
    let [a0, a1, b0, b1, c0, c1] = [&a[0], &a[1], &b[0], &b[1], &c[0], &c[1]].map(Frac::of);
    b0.sub(&a0)
        .mul(&c0.sub(&a0))
        .add(&b1.sub(&a1).mul(&c1.sub(&a1)))
        .sign()
}

impl CdtNum for Mpq {
    const EXACT: bool = true;
    fn from_int(v: i64) -> Self {
        Mpq::from_integer(BigInt::from(v))
    }
    fn add(&self, o: &Self) -> Self {
        self + o
    }
    fn sub(&self, o: &Self) -> Self {
        self - o
    }
    fn mul(&self, o: &Self) -> Self {
        self * o
    }
    fn div(&self, o: &Self) -> Self {
        self / o
    }
    fn get_d(&self) -> f64 {
        mpq_get_d(self)
    }
    fn is_zero_v(&self) -> bool {
        self.is_zero()
    }

    /// `filtered_orient2d<mpq_class>`.
    fn filtered_orient2d(a: &Fat<Mpq>, b: &Fat<Mpq>, c: &Fat<Mpq>) -> i32 {
        let det = (a.approx[0] - c.approx[0]) * (b.approx[1] - c.approx[1])
            - (a.approx[1] - c.approx[1]) * (b.approx[0] - c.approx[0]);
        let supremum = (a.abs_approx[0] + c.abs_approx[0]) * (b.abs_approx[1] + c.abs_approx[1])
            + (a.abs_approx[1] + c.abs_approx[1]) * (b.abs_approx[0] + c.abs_approx[0]);
        let index_orient2d = 6.0;
        let err_bound = supremum * index_orient2d * f64::EPSILON;
        if det.abs() > err_bound {
            return if det > 0.0 { 1 } else { -1 };
        }
        orient2d_mpq(&a.exact, &b.exact, &c.exact)
    }

    /// `filtered_incircle<mpq_class>`.
    fn filtered_incircle(a: &Fat<Mpq>, b: &Fat<Mpq>, c: &Fat<Mpq>, d: &Fat<Mpq>) -> i32 {
        let adx = a.approx[0] - d.approx[0];
        let bdx = b.approx[0] - d.approx[0];
        let cdx = c.approx[0] - d.approx[0];
        let ady = a.approx[1] - d.approx[1];
        let bdy = b.approx[1] - d.approx[1];
        let cdy = c.approx[1] - d.approx[1];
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

        let sup_adx = a.abs_approx[0] + d.abs_approx[0];
        let sup_bdx = b.abs_approx[0] + d.abs_approx[0];
        let sup_cdx = c.abs_approx[0] + d.abs_approx[0];
        let sup_ady = a.abs_approx[1] + d.abs_approx[1];
        let sup_bdy = b.abs_approx[1] + d.abs_approx[1];
        let sup_cdy = c.abs_approx[1] + d.abs_approx[1];
        let sup_bdxcdy = sup_bdx * sup_cdy;
        let sup_cdxbdy = sup_cdx * sup_bdy;
        let sup_alift = sup_adx * sup_adx + sup_ady * sup_ady;
        let sup_cdxady = sup_cdx * sup_ady;
        let sup_adxcdy = sup_adx * sup_cdy;
        let sup_blift = sup_bdx * sup_bdx + sup_bdy * sup_bdy;
        let sup_adxbdy = sup_adx * sup_bdy;
        let sup_bdxady = sup_bdx * sup_ady;
        let sup_clift = sup_cdx * sup_cdx + sup_cdy * sup_cdy;
        let sup_det = sup_alift * (sup_bdxcdy + sup_cdxbdy)
            + sup_blift * (sup_cdxady + sup_adxcdy)
            + sup_clift * (sup_adxbdy + sup_bdxady);
        let index = 14.0;
        let err_bound = sup_det * index * f64::EPSILON;
        if det.abs() > err_bound {
            return if det < 0.0 {
                -1
            } else if det > 0.0 {
                1
            } else {
                0
            };
        }
        incircle_mpq(&a.exact, &b.exact, &c.exact, &d.exact)
    }

    /// `in_line<mpq_class>`.
    fn in_line(a: &Fat<Mpq>, b: &Fat<Mpq>, c: &Fat<Mpq>) -> bool {
        let ab = [b.approx[0] - a.approx[0], b.approx[1] - a.approx[1]];
        let bc = [c.approx[0] - b.approx[0], c.approx[1] - b.approx[1]];
        let ac = [c.approx[0] - a.approx[0], c.approx[1] - a.approx[1]];
        let sup_ab = [
            b.abs_approx[0] + a.abs_approx[0],
            b.abs_approx[1] + a.abs_approx[1],
        ];
        let sup_bc = [
            c.abs_approx[0] + b.abs_approx[0],
            c.abs_approx[1] + b.abs_approx[1],
        ];
        let sup_ac = [
            c.abs_approx[0] + a.abs_approx[0],
            c.abs_approx[1] + a.abs_approx[1],
        ];
        let dot_ab_ac = ab[0] * ac[0] + ab[1] * ac[1];
        let sup_dot_ab_ac = sup_ab[0] * sup_ac[0] + sup_ab[1] * sup_ac[1];
        let index = 6.0;
        let err_bound = sup_dot_ab_ac * index * f64::EPSILON;
        if dot_ab_ac < -err_bound {
            return false;
        }
        let dot_bc_ac = bc[0] * ac[0] + bc[1] * ac[1];
        let sup_dot_bc_ac = sup_bc[0] * sup_ac[0] + sup_bc[1] * sup_ac[1];
        let err_bound = sup_dot_bc_ac * index * f64::EPSILON;
        if dot_bc_ac < -err_bound {
            return false;
        }
        // dot(b - a, c - a) < 0, then dot(c - b, c - a) >= 0, exact.
        if dot_sign_mpq(&a.exact, &b.exact, &c.exact) < 0 {
            return false;
        }
        // (c - b) . (c - a) = (b - c) . (a - c).
        dot_sign_mpq(&c.exact, &b.exact, &a.exact) >= 0
    }

    /// The value of `a * (1 - t) + b * t`, computed as `a + t * (b - a)` with one reduction.
    fn interpolate(a: &[Mpq; 2], b: &[Mpq; 2], t: &Mpq) -> [Mpq; 2] {
        let tf = Frac::of(t);
        let one = |k: usize| {
            let af = Frac::of(&a[k]);
            let r = af.add(&tf.mul(&Frac::of(&b[k]).sub(&af)));
            Mpq::new(r.n, r.d)
        };
        [one(0), one(1)]
    }

    /// `isect_seg_seg(const mpq2 &v1, ...)`: the same tests, on unreduced fractions.
    fn isect_seg_seg(
        v1: &[Mpq; 2],
        v2: &[Mpq; 2],
        v3: &[Mpq; 2],
        v4: &[Mpq; 2],
    ) -> (IsectKind, Mpq) {
        let [x1, y1, x2, y2, x3, y3, x4, y4] = [
            &v1[0], &v1[1], &v2[0], &v2[1], &v3[0], &v3[1], &v4[0], &v4[1],
        ]
        .map(Frac::of);
        let div = x2
            .sub(&x1)
            .mul(&y4.sub(&y3))
            .sub(&y2.sub(&y1).mul(&x4.sub(&x3)));
        if div.sign() == 0 {
            return (IsectKind::Colinear, Mpq::zero());
        }
        let y13 = y1.sub(&y3);
        let x13 = x1.sub(&x3);
        let lnum = y13.mul(&x4.sub(&x3)).sub(&x13.mul(&y4.sub(&y3)));
        let lambda = Mpq::new(&lnum.n * &div.d, &lnum.d * &div.n);
        let mudiv = y13.mul(&x2.sub(&x1)).sub(&x13.mul(&y2.sub(&y1)));
        let (ds, ms) = (div.sign(), mudiv.sign());
        let m_vs_d = mudiv.cmp_sign(&div);
        let mu_in = (ds > 0 && ms >= 0 && m_vs_d <= 0) || (ds < 0 && ms <= 0 && m_vs_d >= 0);
        let l_sign = if lambda.numer().sign() == Sign::Minus {
            -1
        } else {
            (!lambda.is_zero()) as i32
        };
        let l_le_1 = lambda.numer() <= lambda.denom();
        let kind = if l_sign >= 0 && l_le_1 && mu_in {
            if l_sign == 0 || lambda.is_one() || ms == 0 || m_vs_d == 0 {
                IsectKind::Exact
            } else {
                IsectKind::Cross
            }
        } else {
            IsectKind::None
        };
        (kind, lambda)
    }
}

/// `Mpq` one (for callers that do not import `num_traits`).
pub fn mpq_one() -> Mpq {
    Mpq::one()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn get_d_truncates() {
        // 1/3 rounds down in both modes; 2/3 rounds up to nearest, so truncation differs.
        let q = Mpq::new(BigInt::from(2), BigInt::from(3));
        let t = mpq_get_d(&q);
        assert!(t <= 2.0 / 3.0);
        assert!(Mpq::from_float(t).unwrap() <= q);
        let next = f64::from_bits(t.to_bits() + 1);
        assert!(Mpq::from_float(next).unwrap() > q);
        let n = Mpq::new(BigInt::from(-2), BigInt::from(3));
        assert_eq!(mpq_get_d(&n), -t);
        for v in [1.0, -0.1, 123456.789, 1e-300, 3.0e300, 0.5] {
            assert_eq!(mpq_get_d(&mpq_from_f64(v)), v);
        }
    }

    #[test]
    fn exact_predicates() {
        let p = |x: i64, y: i64| [Mpq::from_int(x), Mpq::from_int(y)];
        assert_eq!(orient2d_mpq(&p(0, 0), &p(1, 0), &p(0, 1)), 1);
        assert_eq!(orient2d_mpq(&p(0, 0), &p(1, 1), &p(2, 2)), 0);
        assert_eq!(incircle_mpq(&p(0, 0), &p(2, 0), &p(0, 2), &p(1, 1)), 1);
        let f = |x: i64, y: i64| Fat::new(p(x, y));
        assert_eq!(Mpq::filtered_orient2d(&f(0, 0), &f(1, 0), &f(0, 1)), 1);
        assert!(Mpq::in_line(&f(0, 0), &f(1, 1), &f(2, 2)));
        assert!(!Mpq::in_line(&f(1, 1), &f(0, 0), &f(2, 2)));
    }
}
