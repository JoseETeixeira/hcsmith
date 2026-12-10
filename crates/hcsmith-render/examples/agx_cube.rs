//! Gate 1 (hcsmith side): the 33^3 colour cube through the hcsmith display transform (view AgX, looks None and
//! AgX - Punchy). Writes OUT/hcsmith_none.rgb and OUT/hcsmith_punchy.rgb: 3 bytes per colour, colour index
//! k = r + 33 g + 1089 b, levels v[0] = 0, v[i] = 2^(-10 + 16 (i - 1) / 31).
use hcsmith_render::agx::{Display, ViewSettings};

fn level(i: usize) -> f32 {
    if i == 0 { 0.0 } else { (2.0f64).powf(-10.0 + 16.0 * (i as f64 - 1.0) / 31.0) as f32 }
}

fn main() {
    let out = std::env::args().nth(1).expect("usage: agx_cube OUT_DIR [LOOK...]");
    // Default: the gate 1 looks. Other looks (dev checks): OUT/hcsmith_l<i>.rgb.
    let extra: Vec<String> = std::env::args().skip(2).collect();
    let mut looks: Vec<(String, String)> = vec![("None".into(), "none".into()), ("AgX - Punchy".into(), "punchy".into())];
    if !extra.is_empty() {
        looks = extra.iter().enumerate().map(|(i, l)| (l.clone(), format!("l{i}"))).collect();
    }
    for (look, name) in looks.iter().map(|(a, b)| (a.as_str(), b.as_str())) {
        let d = Display::new(&ViewSettings { view_transform: "AgX".into(), look: look.into(), ..Default::default() }).unwrap();
        let mut buf = Vec::with_capacity(33 * 33 * 33 * 3);
        for k in 0..33 * 33 * 33 {
            let c = [level(k % 33), level((k / 33) % 33), level(k / 1089)];
            buf.extend(d.apply(c).map(Display::to_u8));
        }
        std::fs::write(format!("{out}/hcsmith_{name}.rgb"), buf).unwrap();
    }
}
