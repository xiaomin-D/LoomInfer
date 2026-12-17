use std::env;
use std::path::{Path, PathBuf};

fn has_runner_lib(dir: &Path) -> bool {
    dir.join("libloom_runner.so").exists()
        || dir.join("libloom_runner.dylib").exists()
        || dir.join("loom_runner.lib").exists()
        || dir.join("loom_runner.dll").exists()
}

fn resolve_engine_lib_dir(manifest_dir: &Path) -> PathBuf {
    for var_name in ["LOOM_ENGINE_LIB_DIR", "LOOM_BUILD_DIR"] {
        if let Ok(dir) = env::var(var_name) {
            if !dir.trim().is_empty() {
                let p = PathBuf::from(dir);
                return p.canonicalize().unwrap_or(p);
            }
        }
    }
    let repo_root = manifest_dir.join("../..");
    for rel in ["build", "build/Release", "build_mac", "build/Debug"] {
        let cand = repo_root.join(rel);
        if has_runner_lib(&cand) {
            return cand.canonicalize().unwrap_or(cand);
        }
    }
    let fallback = repo_root.join("build");
    fallback.canonicalize().unwrap_or(fallback)
}

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let abi_header = manifest_dir.join("../../runtime/include/loom.h");
    let abi_header = abi_header.canonicalize().unwrap_or(abi_header);

    println!("cargo:rerun-if-env-changed=LOOM_ENGINE_LIB_DIR");
    println!("cargo:rerun-if-env-changed=LOOM_BUILD_DIR");
    println!("cargo:rerun-if-env-changed=LOOM_RELEASE_RPATH");
    println!("cargo:rerun-if-changed={}", abi_header.display());

    if env::var("CARGO_FEATURE_MOCK").is_ok() {
        return;
    }

    let lib_dir = resolve_engine_lib_dir(&manifest_dir);
    let release_rpath_mode = env::var("LOOM_RELEASE_RPATH")
        .ok()
        .map(|v| v.trim().to_ascii_lowercase())
        .filter(|v| !v.is_empty() && v != "0");

    println!("cargo:rustc-link-search=native={}", lib_dir.display());
    println!("cargo:rustc-link-lib=dylib=loom_runner");

    // Embed RPATH on Unix so libloom_runner.{so,dylib} resolves cleanly without LD_LIBRARY_PATH.
    // When LOOM_RELEASE_RPATH is set ("cpu" or "cuda"/"1"), emit strictly relocatable paths with zero build-tree paths.
    if cfg!(target_os = "linux") {
        if let Some(mode) = release_rpath_mode.as_deref() {
            if mode == "cpu" {
                println!("cargo:rustc-link-arg=-Wl,-rpath,$ORIGIN/../lib");
            } else {
                println!(
                    "cargo:rustc-link-arg=-Wl,-rpath,$ORIGIN/../lib:/usr/local/cuda/lib64:/usr/local/cuda/targets/x86_64-linux/lib:/usr/local/cuda-12.9/lib64:/usr/local/cuda-12.8/lib64:/usr/lib/wsl/lib"
                );
            }
        } else {
            println!(
                "cargo:rustc-link-arg=-Wl,-rpath,$ORIGIN/../lib:{}",
                lib_dir.display()
            );
            for extra in [
                "/usr/local/cuda/lib64",
                "/usr/local/cuda/targets/x86_64-linux/lib",
                "/usr/local/cuda-12.9/lib64",
                "/usr/local/cuda-12.8/lib64",
                "/usr/lib/wsl/lib",
            ] {
                if Path::new(extra).exists() {
                    println!("cargo:rustc-link-arg=-Wl,-rpath,{extra}");
                }
            }
        }
    } else if cfg!(target_os = "macos") {
        if release_rpath_mode.is_some() {
            println!("cargo:rustc-link-arg=-Wl,-rpath,@loader_path/../lib");
        } else {
            println!("cargo:rustc-link-arg=-Wl,-rpath,{}", lib_dir.display());
        }
    }
}
