//! Float text of the `{fmt}` library (the Blender exporters use `fmt::format`).

/// `fmt::format("{:.Nf}", x)` for a float: the exact binary value, rounded half to even, with
/// "-" for negative values (also "-0.000000"), "inf", "-inf" and "nan".
pub fn fixed(x: f32, prec: usize) -> String {
    if x.is_nan() {
        return if x.is_sign_negative() { "-nan".into() } else { "nan".into() };
    }
    if x.is_infinite() {
        return if x < 0.0 { "-inf".into() } else { "inf".into() };
    }
    let s = format!("{:.*}", prec, x);
    if x.is_sign_negative() && !s.starts_with('-') {
        return format!("-{s}");
    }
    s
}

/// `fmt::format("{}", x)` for a float: the shortest text that gives the same float. Fixed
/// notation when the decimal exponent is in [-4, 16), else exponent notation ("1e-05").
pub fn shortest(x: f32) -> String {
    if x.is_nan() {
        return if x.is_sign_negative() { "-nan".into() } else { "nan".into() };
    }
    if x.is_infinite() {
        return if x < 0.0 { "-inf".into() } else { "inf".into() };
    }
    let neg = x.is_sign_negative();
    if x == 0.0 {
        return if neg { "-0".into() } else { "0".into() };
    }
    // Rust `{:e}` gives the shortest round-trip digits of the f32: d[.ddd]e<exp>.
    let e = format!("{:e}", x.abs());
    let (mant, exp) = e.split_once('e').unwrap();
    let exp: i32 = exp.parse().unwrap();
    let digits: String = mant.chars().filter(|c| *c != '.').collect();
    let n = digits.len() as i32;
    let mut out = String::new();
    if neg {
        out.push('-');
    }
    if exp < -4 || exp >= 16 {
        out.push_str(&digits[..1]);
        if n > 1 {
            out.push('.');
            out.push_str(&digits[1..]);
        }
        out.push('e');
        out.push(if exp < 0 { '-' } else { '+' });
        let a = exp.unsigned_abs();
        if a < 10 {
            out.push('0');
        }
        out.push_str(&a.to_string());
    } else if exp >= 0 {
        if n <= exp + 1 {
            out.push_str(&digits);
            for _ in 0..(exp + 1 - n) {
                out.push('0');
            }
        } else {
            out.push_str(&digits[..(exp + 1) as usize]);
            out.push('.');
            out.push_str(&digits[(exp + 1) as usize..]);
        }
    } else {
        out.push_str("0.");
        for _ in 0..(-exp - 1) {
            out.push('0');
        }
        out.push_str(&digits);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn fmt_rules() {
        assert_eq!(fixed(1.0, 6), "1.000000");
        assert_eq!(fixed(-0.0, 4), "-0.0000");
        assert_eq!(fixed(-1e-9, 6), "-0.000000");
        assert_eq!(fixed(0.0078125, 6), "0.007812");
        assert_eq!(shortest(2.0), "2");
        assert_eq!(shortest(0.1), "0.1");
        assert_eq!(shortest(1e-5), "1e-05");
        assert_eq!(shortest(0.0001), "0.0001");
        assert_eq!(shortest(1.5e-7), "1.5e-07");
        assert_eq!(shortest(1e16), "1e+16");
        assert_eq!(shortest(123456.0), "123456");
        assert_eq!(shortest(-2.5), "-2.5");
    }
}
