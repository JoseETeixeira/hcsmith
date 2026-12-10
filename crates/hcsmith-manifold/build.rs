//! Build the vendored Manifold library v3.5.2 (static, no TBB, no system library) and the C shim.
//! Flags follow the Manifold CMakeLists for a Release build: C++17, -O3, -ffp-contract=off,
//! -fexcess-precision=standard (no FMA contraction, so the float results do not change).
fn main() {
    let src = [
        "boolean3.cpp",
        "boolean_result.cpp",
        "constructors.cpp",
        "csg_tree.cpp",
        "edge_op.cpp",
        "execution_impl.cpp",
        "face_op.cpp",
        "impl.cpp",
        "manifold.cpp",
        "minkowski.cpp",
        "polygon.cpp",
        "properties.cpp",
        "quickhull.cpp",
        "sdf.cpp",
        "smoothing.cpp",
        "sort.cpp",
        "subdivision.cpp",
        "tree2d.cpp",
    ];
    let mut b = cc::Build::new();
    b.cpp(true)
        .std("c++17")
        .include("manifold-3.5.2/include")
        .include("manifold-3.5.2/src")
        .define("MANIFOLD_PAR", "-1")
        .opt_level(3)
        .flag_if_supported("-ffp-contract=off")
        .flag_if_supported("-fexcess-precision=standard")
        .flag_if_supported("-fexceptions")
        .warnings(false);
    for s in src {
        b.file(format!("manifold-3.5.2/src/{s}"));
    }
    b.file("shim/hcsmith_manifold.cpp");
    b.compile("hcsmith_manifold");
    println!("cargo:rerun-if-changed=shim/hcsmith_manifold.cpp");
    println!("cargo:rerun-if-changed=manifold-3.5.2");
}
