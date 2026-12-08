//! Test helper: write the MikkTSpace tangents per corner (f32 x, y, z, sign) of the first mesh object.
//! `dump_tangents IN.glb UVSET OUT.f32`
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let scene = hcsmith_core::Scene::load(std::path::Path::new(&a[1])).expect("load");
    let node = scene.instances()[0].node;
    let mut m = hcsmith_bake::tess::BakeMesh::from_scene(&scene, node).expect("mesh");
    m.ensure_tangents(a[2].parse().unwrap());
    let mut out = Vec::new();
    for t in &m.tangents {
        for c in t.to_array() {
            out.extend_from_slice(&c.to_le_bytes());
        }
    }
    std::fs::write(&a[3], out).expect("write");
    println!("corners {}", m.tangents.len());
}
