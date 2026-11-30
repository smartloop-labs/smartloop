// The Vulkan loader ships in `lib/` beside the binaries of a packaged build
// (see the main crate's build.rs); look there first on Linux.
fn main() {
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("linux") {
        println!("cargo:rustc-link-arg-bins=-Wl,-rpath,$ORIGIN/lib");
    }
}
