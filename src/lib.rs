//! Shared code for the binaries: safetensors matrix loading and the CPU reference matvec.
//!
//! `matvec` (CPU) and `matvec-cuda` (GPU) both use this, so the GPU result is always checked
//! against the same scalar implementation.

use serde_json::Value;
use std::process;

/// Weight matrix exactly as stored in the file: raw bytes, not converted.
pub struct RawMatrix<'a> {
    pub bytes: &'a [u8], // rows * cols * 2 bytes, row-major, little-endian
    pub rows: usize,
    pub cols: usize,
}

pub fn die(msg: impl std::fmt::Display) -> ! {
    eprintln!("{msg}");
    process::exit(1)
}

/// Reads the safetensors header and returns the raw slice of BF16 tensor `name`.
pub fn load_matrix<'a>(file: &'a [u8], name: &str) -> RawMatrix<'a> {
    if file.len() < 8 {
        die("file too short");
    }
    let n = u64::from_le_bytes(file[..8].try_into().unwrap()) as usize;
    let base = 8 + n;
    if base > file.len() {
        die("header larger than the file");
    }
    let header: Value = serde_json::from_slice(&file[8..base]).unwrap_or_else(|e| die(format!("invalid header: {e}")));

    let Some(info) = header.get(name) else {
        eprintln!("'{name}' not found. Available q_proj tensors:");
        for k in header.as_object().unwrap().keys().filter(|k| k.contains("q_proj")) {
            eprintln!("  {k}");
        }
        process::exit(1);
    };
    let dtype = info["dtype"].as_str().unwrap();
    if dtype != "BF16" {
        die(format!("'{name}' is {dtype}, expected BF16"));
    }
    let shape: Vec<usize> = info["shape"].as_array().unwrap().iter().map(|d| d.as_u64().unwrap() as usize).collect();
    let [rows, cols] = shape[..] else {
        die(format!("'{name}' has shape {shape:?}, expected a 2D matrix"));
    };
    let ini = info["data_offsets"][0].as_u64().unwrap() as usize;
    let fin = info["data_offsets"][1].as_u64().unwrap() as usize;
    if base + fin > file.len() || fin - ini != rows * cols * 2 {
        die(format!("'{name}' offsets do not match its shape"));
    }
    RawMatrix { bytes: &file[base + ini..base + fin], rows, cols }
}

/// Dummy but deterministic input vector (same result on every run).
pub fn dummy_input(len: usize) -> Vec<f32> {
    (0..len).map(|i| (i as f32 * 0.37).sin()).collect()
}

/// BF16: 1 sign bit, 8 exponent bits, 7 mantissa bits — the upper half of an f32.
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// y[r] = Σ_c W[r][c] · x[c]  — scalar reference, one thread.
pub fn matvec(w: &RawMatrix, x: &[f32]) -> Vec<f32> {
    let mut y = vec![0.0f32; w.rows];
    for r in 0..w.rows {
        let mut acc = 0.0f32;
        for c in 0..w.cols {
            let i = 2 * (r * w.cols + c);
            let bits = u16::from_le_bytes([w.bytes[i], w.bytes[i + 1]]);
            let peso = bf16_to_f32(bits);
            acc += peso * x[c];
        }
        y[r] = acc;
    }
    y
}
