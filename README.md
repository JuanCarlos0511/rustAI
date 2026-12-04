# rustAI

CPU inference for LLMs written from scratch in Rust, with no AI libraries. It starts by reading the
weights at the byte level and works toward optimized kernels for ternary models (BitNet b1.58).

The project has three programs:

- **`tensor-inspect`**: opens a `.safetensors` file with `mmap` and analyzes any tensor down to the bit
  level. It detects and unpacks 2-bit ternary weights.
- **`matvec`**: matrix × vector multiplication (`y = W·x`) on a real model matrix, with timing and
  bandwidth measurement. This is the operation that dominates text generation on CPU.
- **`matvec-cuda`**: the same operation on an NVIDIA GPU. Every kernel version is checked against the
  CPU result, then timed with CUDA events and reported as a percentage of peak bandwidth.

## Usage

```sh
cargo build --release

# List every tensor in the file
cargo run --release -- model.safetensors

# Statistics for one tensor (a fragment of the name is enough)
cargo run --release -- model.safetensors layers.3.self_attn.q_proj.weight

# matvec benchmark
cargo run --release --bin matvec -- model.safetensors [tensor]

# Tests
cargo test --bin matvec

# GPU matvec (needs an NVIDIA GPU, the driver and the CUDA toolkit; kernels target sm_86 by default)
cargo run --release --features cuda --bin matvec-cuda -- model.safetensors [tensor]
```

The CUDA code is behind the `cuda` feature, so a plain `cargo build` works on machines without CUDA.
Kernels live in `kernels/*.cu`; `build.rs` compiles them to PTX with `nvcc` (override with `NVCC`
and `CUDA_ARCH`).

## Examples

### BF16 tensor (Qwen3.5 2B)

```
model.language_model.layers.3.self_attn.q_proj.weight  BF16 [4096, 2048]  (16.78 MB at offset 3051841936)

  elements       8388608
  min / max      -0.248047 / +0.320312
  mean / std     +0.000045 / 0.016050
  L2 norm        46.4872
  exact zeros    0 (0.0000%)
  |x| < 0.01σ    80845 (0.9637%)
  outliers >6σ   1166 (0.0139%)

  histogram (μ ± 4σ):
  ...
  -0.00597 │███████████████████████████████████████████ 864292
  -0.00196 │██████████████████████████████████████████████████ 989867
  +0.00205 │█████████████████████████████████████████████████ 980296
  +0.00606 │████████████████████████████████████████████ 874380
  ...
```

### Packed ternary tensor (Falcon3 3B 1.58-bit)

```
model.layers.0.mlp.gate_proj.weight  U8 [2304, 3072]  (7.08 MB at offset 1618007836)

  weights        28311552 (4 per byte)
  -1             10081399 (35.61%)
   0             8153510 (28.80%)  ← actual sparsity
  +1             10076643 (35.59%)
  code 3         0 (must be 0)
  weight_scale   25.75  → W_real ≈ {-1, 0, +1} / 25.75 = ±0.038835
```

## How it works

**safetensors format.** The file is memory-mapped with `mmap`, so nothing is copied into RAM until
it is touched:

```
[0 .. 8)      little-endian u64 = N, header size
[8 .. 8+N)    JSON: {"name": {"dtype", "shape", "data_offsets": [start, end]}, ...}
[8+N .. )     raw tensor bytes; offsets are relative to this point
```

**BF16 → f32.** BF16 is exactly the upper 16 bits of an f32 (1 sign bit, 8 exponent bits, 7 mantissa
bits), so the conversion is a single shift: `f32::from_bits((bits as u32) << 16)`. Bytes are read
with `from_le_bytes` because the mmap does not guarantee the alignment needed to reinterpret
pointers.

**Packed ternary.** Each `u8` holds 4 two-bit weights (`0 → -1`, `1 → 0`, `2 → +1`), and a separate
`<name>_scale` tensor carries the scale. That is why a tensor with shape `[2304, 3072]` actually
contains 9216 × 3072 weights.

## Results: BF16 matvec

Matrix `layers.3.self_attn.q_proj` from Qwen3.5 2B: 4096 × 2048 in BF16 (16.78 MB). Best time out
of 20 runs.

| Version                   | Time    | Bandwidth | GFLOP/s |
|---------------------------|---------|-----------|---------|
| Scalar, 1 thread          | 5.98 ms | 2.80 GB/s | 2.8     |

**Why it is slow.** In `acc += w * x` every addition depends on the previous one, and since
floating-point addition is not associative, the compiler cannot reorder it to use SIMD. On top of
that, the matrix almost fits in the L3 cache (18 MiB), so the current bottleneck is compute, not
memory.

**Hardware:** Intel Core Ultra X7 358H (16 threads, AVX2 + FMA, 18 MiB L3), 15 GB RAM,
rustc 1.99.1, Linux.

## Roadmap

- [x] Read safetensors with mmap and compute per-tensor statistics
- [x] Detect and count packed ternary weights
- [x] Scalar BF16 matvec with GB/s measurement
- [ ] Row-parallel matvec with `rayon`
- [ ] Multiple accumulators / SIMD (AVX2 and ARM NEON)
- [ ] Packed ternary (2-bit) kernel compared against BF16 and Q4
- [ ] Roofline chart with matrices that do not fit in cache
- [ ] GGUF support and checkpoint diffing in `tensor-inspect`
- [x] CUDA scaffolding: `matvec-cuda` harness, warp-per-row BF16 kernel checked against the CPU
- [ ] Vectorized GPU matvec close to peak bandwidth (RTX 3060, ~360 GB/s)
- [ ] Inference engine that generates text with BitNet b1.58 2B4T, compared against bitnet.cpp
