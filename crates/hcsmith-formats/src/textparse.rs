//! Text parse helpers of the Blender importers (`source/blender/io/common/intern/string_utils.cc`).
//!
//! `parse_float` follows `fast_float::from_chars` (general format, correctly rounded to float32,
//! out-of-range values give the fallback) and `parse_int` follows `std::from_chars` (base 10).
//! Positions are byte indices into the line slice.

/// `is_whitespace`: any ASCII control character or space.
#[inline]
pub fn is_ws(c: u8) -> bool {
    c <= b' '
}

pub fn drop_whitespace(s: &[u8], mut p: usize, end: usize) -> usize {
    while p < end && is_ws(s[p]) {
        p += 1;
    }
    p
}

pub fn drop_non_whitespace(s: &[u8], mut p: usize, end: usize) -> usize {
    while p < end && !is_ws(s[p]) {
        p += 1;
    }
    p
}

fn drop_plus(s: &[u8], p: usize, end: usize) -> usize {
    if p < end && s[p] == b'+' { p + 1 } else { p }
}

fn eq_nocase(s: &[u8], p: usize, end: usize, word: &[u8]) -> bool {
    end - p >= word.len() && s[p..p + word.len()].iter().zip(word).all(|(a, b)| a.to_ascii_lowercase() == *b)
}

/// Result of `fast_float::from_chars`: `Ok(value)` or `Err(())` for `invalid_argument` and
/// `result_out_of_range`, with the end position of the parsed text.
pub fn fast_float_from_chars(s: &[u8], first: usize, end: usize) -> (usize, Result<f32, ()>) {
    let mut i = first;
    let neg = i < end && s[i] == b'-';
    if neg {
        i += 1;
    }
    // inf, infinity, nan, nan(chars)
    if i < end && !s[i].is_ascii_digit() && s[i] != b'.' {
        if eq_nocase(s, i, end, b"nan") {
            let mut e = i + 3;
            if e < end && s[e] == b'(' {
                let mut k = e + 1;
                while k < end && (s[k].is_ascii_alphanumeric() || s[k] == b'_') {
                    k += 1;
                }
                if k < end && s[k] == b')' {
                    e = k + 1;
                }
            }
            let v = if neg { -f32::NAN } else { f32::NAN };
            return (e, Ok(v));
        }
        if eq_nocase(s, i, end, b"inf") {
            let e = if eq_nocase(s, i, end, b"infinity") { i + 8 } else { i + 3 };
            return (e, Ok(if neg { f32::NEG_INFINITY } else { f32::INFINITY }));
        }
        return (first, Err(()));
    }
    let start_digits = i;
    let mut nonzero = false;
    let mut ndigits = 0;
    while i < end && s[i].is_ascii_digit() {
        nonzero |= s[i] != b'0';
        ndigits += 1;
        i += 1;
    }
    if i < end && s[i] == b'.' {
        i += 1;
        while i < end && s[i].is_ascii_digit() {
            nonzero |= s[i] != b'0';
            ndigits += 1;
            i += 1;
        }
    }
    if ndigits == 0 {
        return (first, Err(()));
    }
    let mantissa_end = i;
    if i < end && (s[i] == b'e' || s[i] == b'E') {
        let mut j = i + 1;
        if j < end && (s[j] == b'+' || s[j] == b'-') {
            j += 1;
        }
        if j < end && s[j].is_ascii_digit() {
            while j < end && s[j].is_ascii_digit() {
                j += 1;
            }
            i = j;
        }
    }
    let _ = start_digits;
    let _ = mantissa_end;
    let text = std::str::from_utf8(&s[first..i]).unwrap_or("0");
    // Rust needs a digit before the exponent ("1.e5" is fine, ".e5" never gets here).
    let v: f32 = match text.parse::<f32>() {
        Ok(v) => v,
        Err(_) => {
            // "5." followed by an exponent: Rust accepts it; other forms do not reach here.
            return (first, Err(()));
        }
    };
    if v.is_infinite() || (v == 0.0 && nonzero) {
        return (i, Err(()));
    }
    (i, Ok(v))
}

/// `parse_float(p, end, fallback, dst, skip_space, require_trailing_space)`.
pub fn parse_float(s: &[u8], p: usize, end: usize, fallback: f32, skip_space: bool, require_trailing_space: bool) -> (usize, f32) {
    let mut p = p;
    if skip_space {
        p = drop_whitespace(s, p, end);
    }
    p = drop_plus(s, p, end);
    let (q, r) = fast_float_from_chars(s, p, end);
    match r {
        Err(()) => (q, fallback),
        Ok(v) => {
            if require_trailing_space && q < end && !is_ws(s[q]) {
                return (p, fallback);
            }
            (q, v)
        }
    }
}

/// `parse_floats`: `count` floats, each with `skip_space`.
pub fn parse_floats(s: &[u8], mut p: usize, end: usize, fallback: f32, dst: &mut [f32], require_trailing_space: bool) -> usize {
    for d in dst.iter_mut() {
        let (q, v) = parse_float(s, p, end, fallback, true, require_trailing_space);
        *d = v;
        p = q;
    }
    p
}

/// `std::from_chars(p, end, int&)`: returns (end of parsed text, value or error).
pub fn int_from_chars(s: &[u8], first: usize, end: usize) -> (usize, Result<i32, ()>) {
    let mut i = first;
    let neg = i < end && s[i] == b'-';
    if neg {
        i += 1;
    }
    let ds = i;
    let mut v: i64 = 0;
    let mut overflow = false;
    while i < end && s[i].is_ascii_digit() {
        if !overflow {
            v = v * 10 + (s[i] - b'0') as i64;
            if v > i32::MAX as i64 + 1 {
                overflow = true;
            }
        }
        i += 1;
    }
    if i == ds {
        return (first, Err(()));
    }
    let v = if neg { -v } else { v };
    if overflow || v > i32::MAX as i64 || v < i32::MIN as i64 {
        return (i, Err(()));
    }
    (i, Ok(v as i32))
}

/// `parse_int(p, end, fallback, dst, skip_space)`.
pub fn parse_int(s: &[u8], p: usize, end: usize, fallback: i32, skip_space: bool) -> (usize, i32) {
    let mut p = p;
    if skip_space {
        p = drop_whitespace(s, p, end);
    }
    p = drop_plus(s, p, end);
    let (q, r) = int_from_chars(s, p, end);
    (q, r.unwrap_or(fallback))
}

/// `StringRef::trim()`: drop leading and trailing " \t\n\v\f\r".
pub fn trim(s: &[u8]) -> &[u8] {
    let ws = |c: u8| matches!(c, b' ' | b'\t' | b'\n' | 0x0b | 0x0c | b'\r');
    let mut a = 0;
    let mut b = s.len();
    while a < b && ws(s[a]) {
        a += 1;
    }
    while b > a && ws(s[b - 1]) {
        b -= 1;
    }
    &s[a..b]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pf(t: &str) -> (usize, f32) {
        parse_float(t.as_bytes(), 0, t.len(), -7.0, true, false)
    }

    #[test]
    fn floats_like_fast_float() {
        assert_eq!(pf("1.5"), (3, 1.5));
        assert_eq!(pf(" +2"), (3, 2.0));
        assert_eq!(pf("-.5x"), (3, -0.5));
        assert_eq!(pf("7."), (2, 7.0));
        assert_eq!(pf("1e"), (1, 1.0));
        assert_eq!(pf("1e+3"), (4, 1000.0));
        assert_eq!(pf("abc").1, -7.0);
        assert_eq!(pf("1e50").1, -7.0);
        assert_eq!(pf("1e-50").1, -7.0);
        assert_eq!(pf("0e-50").1, 0.0);
        assert!(pf("inf").1.is_infinite());
        assert_eq!(pf("#c").1, -7.0);
    }

    #[test]
    fn ints_like_from_chars() {
        let t = b"-12/3";
        assert_eq!(parse_int(t, 0, t.len(), 9, false), (3, -12));
        let t = b"/3";
        assert_eq!(parse_int(t, 0, t.len(), 9, false), (0, 9));
        let t = b"99999999999";
        assert_eq!(parse_int(t, 0, t.len(), 9, false), (11, 9));
    }
}
