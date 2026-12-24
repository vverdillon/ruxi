//! Compiles the CUDA kernels to a cubin that `cuda.rs` embeds.
use std::{env, path::Path, process::Command};

fn main() {
    println!("cargo:rerun-if-changed=kernels/kernels.cu");
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    let cuda = env::var("CUDA_HOME").unwrap_or("/usr/local/cuda".into());
    let out = Path::new(&env::var("OUT_DIR").unwrap()).join("kernels.cubin");
    let ok = Command::new(format!("{cuda}/bin/nvcc"))
        .args(["-O3", "-std=c++17", "-arch=sm_120", "-use_fast_math", "-cubin", "-o"])
        .arg(&out)
        .arg("kernels/kernels.cu")
        .status()
        .expect("nvcc not found, set CUDA_HOME")
        .success();
    assert!(ok, "nvcc failed");
    println!("cargo:rustc-link-search=native={cuda}/targets/x86_64-linux/lib");
    println!("cargo:rustc-link-arg=-Wl,-rpath,{cuda}/targets/x86_64-linux/lib");
}
