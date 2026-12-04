//! matvec-cuda: y = W · x on the GPU with a real weight matrix from a .safetensors file.
//!
//! For every kernel in KERNELS: checks the result against the CPU reference (src/lib.rs),
//! then times it with CUDA events and reports GB/s and the percentage of the GPU's peak bandwidth.
//!
//! Usage: cargo run --release --features cuda --bin matvec-cuda -- <file.safetensors> [tensor]

use cudarc::driver::{CudaContext, CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg, sys};
use cudarc::nvrtc::Ptx;
use memmap2::Mmap;
use rustai::{die, dummy_input, load_matrix, matvec};
use std::{env, fs::File, sync::Arc};

const DEFAULT_TENSOR: &str = "model.language_model.layers.3.self_attn.q_proj.weight";
const PTX: &str = include_str!(concat!(env!("OUT_DIR"), "/matvec.ptx"));

const WARMUP: usize = 5;
const RUNS: usize = 50;
/// Max |y_gpu - y_cpu| relative to max |y_cpu|. The GPU sums in a different order, so results
/// are not bit-identical; for BF16 weights with FP32 accumulation the error should be far below this.
const TOLERANCE: f32 = 1e-3;

/// A kernel version: its name in kernels/matvec.cu and how to size the launch.
struct Kernel {
    name: &'static str,
    config: fn(rows: u32) -> LaunchConfig,
}

const KERNELS: &[Kernel] = &[Kernel {
    name: "matvec_bf16_warp_per_row",
    config: |rows| {
        const THREADS: u32 = 256; // 8 warps = 8 rows per block
        LaunchConfig { grid_dim: (rows.div_ceil(THREADS / 32), 1, 1), block_dim: (THREADS, 1, 1), shared_mem_bytes: 0 }
    },
}];

fn check<T>(r: Result<T, impl std::fmt::Debug>, what: &str) -> T {
    r.unwrap_or_else(|e| die(format!("{what}: {e:?}")))
}

/// Theoretical peak bandwidth in GB/s: 2 transfers per clock (DDR) × memory clock × bus width.
fn peak_bandwidth_gbs(ctx: &Arc<CudaContext>) -> f64 {
    use sys::CUdevice_attribute::*;
    let clock_khz = check(ctx.attribute(CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE), "memory clock") as f64;
    let bus_bits = check(ctx.attribute(CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH), "bus width") as f64;
    2.0 * clock_khz * 1e3 * (bus_bits / 8.0) / 1e9
}

/// The problem living on the GPU: inputs, output and sizes passed to every kernel.
struct Device {
    w: CudaSlice<u8>,
    x: CudaSlice<f32>,
    y: CudaSlice<f32>,
    rows: i32,
    cols: i32,
}

fn launch(stream: &Arc<CudaStream>, f: &CudaFunction, cfg: LaunchConfig, d: &mut Device) {
    let mut b = stream.launch_builder(f);
    b.arg(&d.w).arg(&d.x).arg(&mut d.y).arg(&d.rows).arg(&d.cols);
    // SAFETY: the argument list matches the kernel signature (W, x, y, rows, cols), and the
    // grid covers exactly `rows` rows, each reading `cols` elements.
    check(unsafe { b.launch(cfg) }, "kernel launch");
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let path = args.get(1).unwrap_or_else(|| die(format!("usage: {} <file.safetensors> [tensor]", args[0])));
    let name = args.get(2).map_or(DEFAULT_TENSOR, String::as_str);

    let file = File::open(path).unwrap_or_else(|e| die(format!("could not open {path}: {e}")));
    let mmap = unsafe { Mmap::map(&file) }.unwrap_or_else(|e| die(format!("mmap failed: {e}")));
    let w = load_matrix(&mmap, name);
    let x = dummy_input(w.cols);

    let ctx = check(CudaContext::new(0), "could not open GPU 0 (is the NVIDIA driver installed?)");
    let stream = ctx.default_stream();
    let peak = peak_bandwidth_gbs(&ctx);
    let (_, total_mem) = check(ctx.mem_get_info(), "memory info");
    println!("GPU: {}  ({:.1} GB, peak ≈ {peak:.0} GB/s)", check(ctx.name(), "device name"), total_mem as f64 / 1e9);
    println!("{name}: [{} x {}] BF16, {:.2} MB\n", w.rows, w.cols, w.bytes.len() as f64 / 1e6);

    println!("CPU reference...");
    let y_ref = matvec(&w, &x);
    let ref_max = y_ref.iter().fold(0f32, |m, v| m.max(v.abs()));

    // The weights go to the GPU as raw bytes; the kernel reads them as __nv_bfloat16.
    // cudaMalloc returns 256-byte aligned memory, so the mmap's lack of alignment does not matter.
    let mut d = Device {
        w: check(stream.clone_htod(w.bytes), "copy W to GPU"),
        x: check(stream.clone_htod(&x), "copy x to GPU"),
        y: check(stream.alloc_zeros::<f32>(w.rows), "alloc y"),
        rows: w.rows as i32,
        cols: w.cols as i32,
    };

    let module = check(ctx.load_module(Ptx::from_src(PTX)), "load PTX");
    // Bytes that must cross the memory bus: all of W, x once, y once.
    let bytes = (w.bytes.len() + 4 * w.cols + 4 * w.rows) as f64;
    let timing = Some(sys::CUevent_flags::CU_EVENT_DEFAULT);

    println!("\n{:<28} {:>10} {:>11} {:>8} {:>10}", "kernel", "time", "bandwidth", "% peak", "rel. err");
    for k in KERNELS {
        let f = check(module.load_function(k.name), k.name);
        let cfg = (k.config)(w.rows as u32);

        // 1. Correctness: clear y, run once, compare against the CPU.
        check(stream.memset_zeros(&mut d.y), "clear y");
        launch(&stream, &f, cfg, &mut d);
        let y = check(stream.clone_dtoh(&d.y), "copy y to host");
        let err = y.iter().zip(&y_ref).fold(0f32, |m, (a, b)| m.max((a - b).abs())) / ref_max;
        if err.is_nan() || err > TOLERANCE {
            println!("{:<28} FAILED: relative error {err:.2e} > {TOLERANCE:.0e}", k.name);
            continue;
        }

        // 2. Speed: warm up, then best of RUNS measured with events on the GPU itself.
        for _ in 0..WARMUP {
            launch(&stream, &f, cfg, &mut d);
        }
        let mut best_ms = f32::INFINITY;
        for _ in 0..RUNS {
            let start = check(stream.record_event(timing), "record start");
            launch(&stream, &f, cfg, &mut d);
            let end = check(stream.record_event(timing), "record end");
            best_ms = best_ms.min(check(start.elapsed_ms(&end), "elapsed"));
        }
        let gbs = bytes / (best_ms as f64 / 1e3) / 1e9;
        println!("{:<28} {:>7.1} µs {:>6.1} GB/s {:>7.1}% {:>10.1e}", k.name, best_ms * 1e3, gbs, 100.0 * gbs / peak, err);
    }

    if w.bytes.len() <= 3 << 20 {
        println!("\nnote: W fits in the 3 MB L2 cache, so bandwidth may exceed what DRAM can deliver.");
    }
}
