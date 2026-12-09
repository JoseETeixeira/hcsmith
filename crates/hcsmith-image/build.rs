//! Build the codec shim (csrc/jpeg_shim.c) and link the system libjpeg-turbo (`-ljpeg`) and
//! libwebp (`-lwebp`).
//! Blender 5.2 reads and writes JPEG with libjpeg-turbo (format_jpeg.cc); the same library gives
//! the same pixels (float IDCT/FDCT, fancy upsampling).
fn main() {
    println!("cargo:rerun-if-changed=csrc/jpeg_shim.c");
    cc::Build::new().file("csrc/jpeg_shim.c").opt_level(2).warnings(false).compile("hcsmith_jpeg_shim");
    println!("cargo:rustc-link-lib=jpeg");
    println!("cargo:rustc-link-lib=webp");
}
