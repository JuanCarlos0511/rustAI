//! With the `cuda` feature, compiles every `kernels/*.cu` to PTX in OUT_DIR.
//! Without it, does nothing, so machines without the CUDA toolkit build normally.
//!
//! Environment variables:
//!   NVCC       path to nvcc (default: `nvcc` on PATH)
//!   CUDA_ARCH  target architecture (default: sm_86, the RTX 3060)

use std::{env, fs, path::PathBuf, process::Command};

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=kernels");
    println!("cargo:rerun-if-env-changed=NVCC");
    println!("cargo:rerun-if-env-changed=CUDA_ARCH");

    if env::var_os("CARGO_FEATURE_CUDA").is_none() {
        return;
    }

    let nvcc = env::var("NVCC").unwrap_or_else(|_| "nvcc".into());
    let arch = env::var("CUDA_ARCH").unwrap_or_else(|_| "sm_86".into());
    let out = PathBuf::from(env::var("OUT_DIR").unwrap());

    let mut kernels: Vec<PathBuf> = fs::read_dir("kernels")
        .expect("kernels/ directory not found")
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|e| e == "cu"))
        .collect();
    kernels.sort();

    for src in kernels {
        let ptx = out.join(src.with_extension("ptx").file_name().unwrap());
        let status = Command::new(&nvcc)
            .args(["-ptx", "-O3", &format!("-arch={arch}"), "-lineinfo", "-o"])
            .arg(&ptx)
            .arg(&src)
            .status()
            .unwrap_or_else(|e| {
                panic!("could not run `{nvcc}` ({e}). Install the CUDA toolkit or set NVCC=/path/to/nvcc")
            });
        if !status.success() {
            panic!("nvcc failed on {}", src.display());
        }
    }
}
