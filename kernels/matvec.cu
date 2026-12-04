// y = W · x on the GPU. W is BF16 row-major [rows, cols], x and y are f32.
//
// Compiled to PTX by build.rs (nvcc -ptx -arch=sm_86) and launched from src/bin/matvec-cuda.rs.
// `extern "C"` keeps the symbol name unmangled so Rust can look it up by name.

#include <cuda_bf16.h>

// v0 — one warp (32 threads) per row.
//
// Each lane walks the row with a stride of 32, so in every iteration the 32 lanes read 32
// consecutive BF16 values (64 contiguous bytes): the reads are coalesced. Each lane keeps a
// partial sum in a register, and at the end the warp adds the 32 partials with shuffles,
// without touching shared memory.
//
// Launch: blockDim.x a multiple of 32, gridDim.x = ceil(rows / (blockDim.x / 32)).
extern "C" __global__ void matvec_bf16_warp_per_row(
    const __nv_bfloat16* __restrict__ W,
    const float* __restrict__ x,
    float* __restrict__ y,
    int rows,
    int cols)
{
    const int warps_per_block = blockDim.x / 32;
    const int row  = blockIdx.x * warps_per_block + threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    if (row >= rows) return;  // the whole warp exits together, so the shuffles below stay safe

    const __nv_bfloat16* w_row = W + (size_t)row * cols;
    float acc = 0.0f;
    for (int c = lane; c < cols; c += 32)
        acc += __bfloat162float(w_row[c]) * x[c];

    // Tree reduction inside the warp: 16, 8, 4, 2, 1 → lane 0 ends with the full sum.
    for (int offset = 16; offset > 0; offset /= 2)
        acc += __shfl_down_sync(0xffffffff, acc, offset);

    if (lane == 0) y[row] = acc;
}

// ─── YOUR PART ──────────────────────────────────────────────────────────────
// v1 — vectorized loads: each lane reads 8 BF16 at once (one 16-byte `uint4`) instead of 1.
//      Fewer load instructions per byte; the goal is to get close to the ~360 GB/s peak.
// v2 — tune: rows per block, more than one row per warp, keeping x in shared memory.
// Add each version as a new `extern "C"` kernel and register it in KERNELS in matvec-cuda.rs.
