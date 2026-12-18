use std::env;

fn main() {
    println!("cargo:rerun-if-env-changed=DEP_LOOM_RUNNER_RPATH_ARGS");
    if let Ok(raw) = env::var("DEP_LOOM_RUNNER_RPATH_ARGS") {
        for arg in raw.split('\x1f').filter(|s| !s.is_empty()) {
            println!("cargo:rustc-link-arg={arg}");
        }
    }
}
