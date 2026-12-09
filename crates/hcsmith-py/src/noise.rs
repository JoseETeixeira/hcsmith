//! `hcsmith.math.noise`: port of `mathutils.noise` (`python/mathutils/mathutils_noise.cc`) and of
//! the blenlib noise kernels (`blenlib/intern/noise_c.cc`), Blender v5.2.0, float32.
//!
//! `noise`, `noise_vector`, `seed_set` and `random` follow Blender step by step, with all noise
//! bases. Like Blender, the module seeds its Mersenne Twister with the current time on import:
//! `noise_vector` uses offsets from that state, so its values are only reproducible after
//! `seed_set(n)` (n != 0).

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::cell::RefCell;

include!("noise_tables.rs");

// ------------------------------------------------------------------------------------------------
// Mersenne Twister (mathutils_noise.cc)
// ------------------------------------------------------------------------------------------------

const MT_N: usize = 624;
const MT_M: usize = 397;
const MATRIX_A: u64 = 0x9908_b0df;
const UMASK: u64 = 0x8000_0000;
const LMASK: u64 = 0x7fff_ffff;

struct Mt {
    state: [u64; MT_N],
    left: i32,
    initf: bool,
    next: usize,
    offset: [f32; 9],
}

fn twist(u: u64, v: u64) -> u64 {
    (((u & UMASK) | (v & LMASK)) >> 1) ^ (if v & 1 != 0 { MATRIX_A } else { 0 })
}

impl Mt {
    fn new() -> Mt {
        Mt { state: [0; MT_N], left: 1, initf: false, next: 0, offset: [0.0; 9] }
    }
    /// `init_genrand(s)`: `ulong` is 64-bit on Linux; the values are masked to 32 bits.
    fn init_genrand(&mut self, s: u64) {
        self.state[0] = s & 0xffff_ffff;
        for j in 1..MT_N {
            let p = self.state[j - 1];
            self.state[j] = (1_812_433_253u64.wrapping_mul(p ^ (p >> 30)).wrapping_add(j as u64)) & 0xffff_ffff;
        }
        self.left = 1;
        self.initf = true;
        let range = 32.0f32;
        for j in 0..9 {
            let v = self.state[MT_N - 9 + j];
            // float(int(*state_offset)) * (1.0f / (float(INT_MAX) / range))
            self.offset[j] = (v as u32 as i32) as f32 * (1.0f32 / (i32::MAX as f32 / range));
        }
    }
    fn next_state(&mut self) {
        if !self.initf {
            self.init_genrand(5489);
        }
        self.left = MT_N as i32;
        self.next = 0;
        let s = &mut self.state;
        let mut p = 0usize;
        for _ in 0..(MT_N - MT_M) {
            s[p] = s[p + MT_M] ^ twist(s[p], s[p + 1]);
            p += 1;
        }
        for _ in 0..(MT_M - 1) {
            s[p] = s[p + MT_M - MT_N] ^ twist(s[p], s[p + 1]);
            p += 1;
        }
        s[p] = s[p + MT_M - MT_N] ^ twist(s[p], s[0]);
    }
    /// `frand()`: float in [0, 1).
    fn frand(&mut self) -> f32 {
        self.left -= 1;
        if self.left == 0 {
            self.next_state();
        }
        let mut y = self.state[self.next];
        self.next += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c_5680;
        y ^= (y << 15) & 0xefc6_0000;
        y ^= y >> 18;
        y as f32 / 4_294_967_296.0f32
    }
    fn set_seed(&mut self, seed: i32) {
        if seed == 0 {
            let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
            self.init_genrand(t);
        } else {
            // init_genrand(ulong(int)): a negative seed is sign-extended.
            self.init_genrand(seed as i64 as u64);
        }
    }
}

thread_local! {
    static MT: RefCell<Mt> = RefCell::new({
        let mut m = Mt::new();
        m.set_seed(0);
        m
    });
}

// ------------------------------------------------------------------------------------------------
// Noise kernels (noise_c.cc)
// ------------------------------------------------------------------------------------------------

#[inline]
fn lerp(t: f32, a: f32, b: f32) -> f32 {
    a + t * (b - a)
}
#[inline]
fn npfade(t: f32) -> f32 {
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}
#[inline]
fn grad(hash_val: i32, x: f32, y: f32, z: f32) -> f32 {
    let h = hash_val & 15;
    let u = if h < 8 { x } else { y };
    let v = if h < 4 {
        y
    } else if h == 12 || h == 14 {
        x
    } else {
        z
    };
    (if (h & 1) == 0 { u } else { -u }) + (if (h & 2) == 0 { v } else { -v })
}
#[inline]
fn hs(i: i32) -> i32 {
    HASH[i as usize] as i32
}

fn new_perlin(mut x: f32, mut y: f32, mut z: f32) -> f32 {
    let mut u = x.floor();
    let mut v = y.floor();
    let mut w = z.floor();
    let xx = (u as i32) & 255;
    let yy = (v as i32) & 255;
    let zz = (w as i32) & 255;
    x -= u;
    y -= v;
    z -= w;
    u = npfade(x);
    v = npfade(y);
    w = npfade(z);
    let a = hs(xx) + yy;
    let aa = hs(a) + zz;
    let ab = hs(a + 1) + zz;
    let b = hs(xx + 1) + yy;
    let ba = hs(b) + zz;
    let bb = hs(b + 1) + zz;
    lerp(
        w,
        lerp(v, lerp(u, grad(hs(aa), x, y, z), grad(hs(ba), x - 1.0, y, z)), lerp(u, grad(hs(ab), x, y - 1.0, z), grad(hs(bb), x - 1.0, y - 1.0, z))),
        lerp(
            v,
            lerp(u, grad(hs(aa + 1), x, y, z - 1.0), grad(hs(ba + 1), x - 1.0, y, z - 1.0)),
            lerp(u, grad(hs(ab + 1), x, y - 1.0, z - 1.0), grad(hs(bb + 1), x - 1.0, y - 1.0, z - 1.0)),
        ),
    )
}

fn new_perlin_u(x: f32, y: f32, z: f32) -> f32 {
    0.5 + 0.5 * new_perlin(x, y, z)
}

fn org_blender_noise(x: f32, y: f32, z: f32) -> f32 {
    let fx = x.floor();
    let fy = y.floor();
    let fz = z.floor();
    let ox = x - fx;
    let oy = y - fy;
    let oz = z - fz;
    let ix = fx as i32;
    let iy = fy as i32;
    let iz = fz as i32;
    let jx = ox - 1.0;
    let jy = oy - 1.0;
    let jz = oz - 1.0;
    let mut cn1 = ox * ox;
    let mut cn2 = oy * oy;
    let mut cn3 = oz * oz;
    let mut cn4 = jx * jx;
    let mut cn5 = jy * jy;
    let mut cn6 = jz * jz;
    cn1 = 1.0 - 3.0 * cn1 + 2.0 * cn1 * ox;
    cn2 = 1.0 - 3.0 * cn2 + 2.0 * cn2 * oy;
    cn3 = 1.0 - 3.0 * cn3 + 2.0 * cn3 * oz;
    cn4 = 1.0 - 3.0 * cn4 - 2.0 * cn4 * jx;
    cn5 = 1.0 - 3.0 * cn5 - 2.0 * cn5 * jy;
    cn6 = 1.0 - 3.0 * cn6 - 2.0 * cn6 * jz;
    let b00 = hs(hs(ix & 255) + (iy & 255));
    let b10 = hs(hs((ix + 1) & 255) + (iy & 255));
    let b01 = hs(hs(ix & 255) + ((iy + 1) & 255));
    let b11 = hs(hs((ix + 1) & 255) + ((iy + 1) & 255));
    let b20 = iz & 255;
    let b21 = (iz + 1) & 255;
    let h = |k: i32| {
        let o = 3 * hs(k) as usize;
        [HASHVECTF[o], HASHVECTF[o + 1], HASHVECTF[o + 2]]
    };
    let mut n = 0.5f32;
    let terms = [
        (cn1 * cn2 * cn3, b20 + b00, ox, oy, oz),
        (cn1 * cn2 * cn6, b21 + b00, ox, oy, jz),
        (cn1 * cn5 * cn3, b20 + b01, ox, jy, oz),
        (cn1 * cn5 * cn6, b21 + b01, ox, jy, jz),
        (cn4 * cn2 * cn3, b20 + b10, jx, oy, oz),
        (cn4 * cn2 * cn6, b21 + b10, jx, oy, jz),
        (cn4 * cn5 * cn3, b20 + b11, jx, jy, oz),
        (cn4 * cn5 * cn6, b21 + b11, jx, jy, jz),
    ];
    for (i, k, a, b, c) in terms {
        let g = h(k);
        n += i * (g[0] * a + g[1] * b + g[2] * c);
    }
    if n < 0.0 {
        0.0
    } else if n > 1.0 {
        1.0
    } else {
        n
    }
}

/// `g_perlin_data_ub` is `const char` in Blender. The bytes are read as unsigned: this gives the
/// same values as `blender -b` 5.2 on x86-64 Linux (differential test, max error 0).
#[inline]
fn pub_(i: i32) -> i32 {
    PERLIN_UB[i as usize] as i32
}

fn noise3_perlin(vec: [f32; 3]) -> f32 {
    let setup = |val: f32| {
        let t = val + 10000.0f32;
        let b0 = (t as i32) & 255;
        let b1 = (b0 + 1) & 255;
        let r0 = t - t.floor();
        let r1 = r0 - 1.0;
        (b0, b1, r0, r1)
    };
    let (bx0, bx1, rx0, rx1) = setup(vec[0]);
    let (by0, by1, ry0, ry1) = setup(vec[1]);
    let (bz0, bz1, rz0, rz1) = setup(vec[2]);
    let i = pub_(bx0);
    let j = pub_(bx1);
    let b00 = pub_(i + by0);
    let b10 = pub_(j + by0);
    let b01 = pub_(i + by1);
    let b11 = pub_(j + by1);
    let surve = |t: f32| t * t * (3.0 - 2.0 * t);
    let at = |k: i32, rx: f32, ry: f32, rz: f32| {
        let q = PERLIN_V3[k as usize];
        rx * q[0] + ry * q[1] + rz * q[2]
    };
    let sx = surve(rx0);
    let sy = surve(ry0);
    let sz = surve(rz0);
    let u = at(b00 + bz0, rx0, ry0, rz0);
    let v = at(b10 + bz0, rx1, ry0, rz0);
    let a = lerp(sx, u, v);
    let u = at(b01 + bz0, rx0, ry1, rz0);
    let v = at(b11 + bz0, rx1, ry1, rz0);
    let b = lerp(sx, u, v);
    let c = lerp(sy, a, b);
    let u = at(b00 + bz1, rx0, ry0, rz1);
    let v = at(b10 + bz1, rx1, ry0, rz1);
    let a = lerp(sx, u, v);
    let u = at(b01 + bz1, rx0, ry1, rz1);
    let v = at(b11 + bz1, rx1, ry1, rz1);
    let b = lerp(sx, u, v);
    let d = lerp(sy, a, b);
    1.5 * lerp(sz, c, d)
}

fn org_perlin_noise_u(x: f32, y: f32, z: f32) -> f32 {
    0.5 + 0.5 * noise3_perlin([x, y, z])
}

/// `BLI_noise_voronoi` with the real distance (the only metric that the noise bases use).
fn voronoi_da(x: f32, y: f32, z: f32) -> [f32; 4] {
    let xi = x.floor() as i32;
    let yi = y.floor() as i32;
    let zi = z.floor() as i32;
    let mut da = [1e10f32; 4];
    for xx in xi - 1..=xi + 1 {
        for yy in yi - 1..=yi + 1 {
            for zz in zi - 1..=zi + 1 {
                // HASHPNT(x, y, z)
                let k = hs((hs((hs(zz & 255) + yy) & 255) + xx) & 255) as usize * 3;
                let p = [HASHPNTF[k], HASHPNTF[k + 1], HASHPNTF[k + 2]];
                let xd = x - (p[0] + xx as f32);
                let yd = y - (p[1] + yy as f32);
                let zd = z - (p[2] + zz as f32);
                let d = (xd * xd + yd * yd + zd * zd).sqrt();
                if d < da[0] {
                    da[3] = da[2];
                    da[2] = da[1];
                    da[1] = da[0];
                    da[0] = d;
                } else if d < da[1] {
                    da[3] = da[2];
                    da[2] = da[1];
                    da[1] = d;
                } else if d < da[2] {
                    da[3] = da[2];
                    da[2] = d;
                } else if d < da[3] {
                    da[3] = d;
                }
            }
        }
    }
    da
}

fn cell_noise_u(x: f32, y: f32, z: f32) -> f32 {
    let x = (x + 0.000001f32) * 1.00001f32;
    let y = (y + 0.000001f32) * 1.00001f32;
    let z = (z + 0.000001f32) * 1.00001f32;
    let xi = x.floor() as i32;
    let yi = y.floor() as i32;
    let zi = z.floor() as i32;
    let mut n = (xi.wrapping_add(yi.wrapping_mul(1301)).wrapping_add(zi.wrapping_mul(314159))) as u32;
    n ^= n << 13;
    let v = n.wrapping_mul(n.wrapping_mul(n).wrapping_mul(15731).wrapping_add(789221)).wrapping_add(1376312589);
    v as f32 / 4294967296.0f32
}

/// `BLI_noise_generic_noise(noisesize, x, y, z, hard, noisebasis)`.
pub fn generic_noise(noisesize: f32, mut x: f32, mut y: f32, mut z: f32, hard: bool, basis: i32) -> f32 {
    let f: fn(f32, f32, f32) -> f32 = match basis {
        1 => org_perlin_noise_u,
        2 => new_perlin_u,
        3 => |x, y, z| voronoi_da(x, y, z)[0],
        4 => |x, y, z| voronoi_da(x, y, z)[1],
        5 => |x, y, z| voronoi_da(x, y, z)[2],
        6 => |x, y, z| voronoi_da(x, y, z)[3],
        7 => |x, y, z| {
            let d = voronoi_da(x, y, z);
            d[1] - d[0]
        },
        8 => |x, y, z| {
            let d = voronoi_da(x, y, z);
            let t = 10.0 * (d[1] - d[0]);
            if t > 1.0 { 1.0 } else { t }
        },
        14 => cell_noise_u,
        _ => {
            x += 1.0;
            y += 1.0;
            z += 1.0;
            org_blender_noise
        }
    };
    if noisesize != 0.0 {
        let ns = 1.0f32 / noisesize;
        x *= ns;
        y *= ns;
        z *= ns;
    }
    if hard {
        return (2.0 * f(x, y, z) - 1.0).abs();
    }
    f(x, y, z)
}

const NOISE_TYPES: [(&str, i32); 10] = [
    ("BLENDER", 0),
    ("PERLIN_ORIGINAL", 1),
    ("PERLIN_NEW", 2),
    ("VORONOI_F1", 3),
    ("VORONOI_F2", 4),
    ("VORONOI_F3", 5),
    ("VORONOI_F4", 6),
    ("VORONOI_F2F1", 7),
    ("VORONOI_CRACKLE", 8),
    ("CELLNOISE", 14),
];

fn basis_of(name: Option<&str>, func: &str) -> PyResult<i32> {
    match name {
        None => Ok(1),
        Some(n) => NOISE_TYPES.iter().find(|(k, _)| *k == n).map(|(_, v)| *v).ok_or_else(|| {
            let all: Vec<String> = NOISE_TYPES.iter().map(|(k, _)| format!("'{k}'")).collect();
            PyValueError::new_err(format!("{func}: '{n}' not found in ({})", all.join(", ")))
        }),
    }
}

fn parse_pos(p: &Bound<'_, PyAny>, what: &str) -> PyResult<[f32; 3]> {
    let v = crate::math::parse_n(p, 3, what)?;
    Ok([v[0], v[1], v[2]])
}

/// `noise.noise(position, *, noise_basis='PERLIN_ORIGINAL')`.
#[pyfunction]
#[pyo3(signature = (position, *, noise_basis=None))]
pub fn noise(position: &Bound<'_, PyAny>, noise_basis: Option<&str>) -> PyResult<f64> {
    let nb = basis_of(noise_basis, "noise")?;
    let v = parse_pos(position, "noise: invalid 'position' arg")?;
    Ok((2.0f32 * generic_noise(1.0, v[0], v[1], v[2], false, nb) - 1.0) as f64)
}

/// `noise.noise_vector(position, *, noise_basis='PERLIN_ORIGINAL')`: noise at 3 positions moved
/// by the seed offsets.
#[pyfunction]
#[pyo3(signature = (position, *, noise_basis=None))]
pub fn noise_vector(py: Python<'_>, position: &Bound<'_, PyAny>, noise_basis: Option<&str>) -> PyResult<Py<crate::math::Vector>> {
    let nb = basis_of(noise_basis, "noise_vector")?;
    let v = parse_pos(position, "noise_vector: invalid 'position' arg")?;
    let ofs = MT.with(|m| m.borrow().offset);
    let mut r = vec![0f32; 3];
    for j in 0..3 {
        let o = &ofs[j * 3..j * 3 + 3];
        r[j] = 2.0f32 * generic_noise(1.0, v[0] + o[0], v[1] + o[1], v[2] + o[2], false, nb) - 1.0;
    }
    crate::math::vec_obj(py, r)
}

/// `noise.seed_set(seed)`: 0 uses the current time.
#[pyfunction]
pub fn seed_set(seed: i32) {
    MT.with(|m| m.borrow_mut().set_seed(seed));
}

/// `noise.random()`: float in [0, 1).
#[pyfunction]
pub fn random() -> f64 {
    MT.with(|m| m.borrow_mut().frand()) as f64
}

pub fn register(py: Python<'_>, math: &Bound<'_, PyModule>) -> PyResult<()> {
    let m = PyModule::new(py, "noise")?;
    m.add("__doc__", "hcsmith.math.noise: mathutils.noise (noise, noise_vector, seed_set, random).")?;
    m.add("__name__", "hcsmith.math.noise")?;
    m.add_function(wrap_pyfunction!(noise, &m)?)?;
    m.add_function(wrap_pyfunction!(noise_vector, &m)?)?;
    m.add_function(wrap_pyfunction!(seed_set, &m)?)?;
    m.add_function(wrap_pyfunction!(random, &m)?)?;
    math.add_submodule(&m)?;
    py.import("sys")?.getattr("modules")?.set_item("hcsmith.math.noise", &m)?;
    Ok(())
}
