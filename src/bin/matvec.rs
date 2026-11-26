//! matvec: y = W · x con una matriz de pesos real leída de un .safetensors.
//!
//! Andamiaje (ya hecho): mmap, encabezado JSON, slice &[u8] de la matriz, vector de entrada.
//! Tu parte: los `todo!()` de la sección "TU PARTE", medir con Instant, y después los
//! experimentos (rayon por filas, ternario empaquetado).
//!
//! Uso:   cargo run --release --bin matvec -- <archivo.safetensors> [tensor]
//! Tests: cargo test --bin matvec

use memmap2::Mmap;
use serde_json::Value;
use std::{env, fs::File, process, time::Instant};

// En Qwen3.5 la capa 0 es de atención lineal; la primera con self_attn.q_proj es la 3
const DEFAULT_TENSOR: &str = "model.language_model.layers.3.self_attn.q_proj.weight";

/// Matriz de pesos tal como vive en el archivo: bytes crudos, sin convertir.
struct RawMatrix<'a> {
    bytes: &'a [u8], // rows * cols * 2 bytes, fila por fila (row-major), little-endian
    rows: usize,
    cols: usize,
}

fn die(msg: impl std::fmt::Display) -> ! {
    eprintln!("{msg}");
    process::exit(1)
}

/// Lee el encabezado safetensors y devuelve el slice crudo del tensor `name`.
fn load_matrix<'a>(file: &'a [u8], name: &str) -> RawMatrix<'a> {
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

/// Vector de entrada ficticio pero determinista (mismo resultado en cada corrida).
fn dummy_input(len: usize) -> Vec<f32> {
    (0..len).map(|i| (i as f32 * 0.37).sin()).collect()
}

// ─── TU PARTE ────────────────────────────────────────────────────────────────

/// BF16: 1 bit de signo, 8 de exponente, 7 de mantisa.
/// Pista: compáralo con el layout de un f32 (1 / 8 / 23). ¿Qué parte del f32 le falta a BF16?
fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// y[r] = Σ_c W[r][c] · x[c]
/// Pista: W[r][c] ocupa los bytes [2·(r·cols + c), 2·(r·cols + c) + 2) de `w.bytes`, en little-endian.
fn matvec(w: &RawMatrix, x: &[f32]) -> Vec<f32> {
    let mut y = vec![0.0f32; w.rows];
    for r in 0..w.rows {
        let mut acc = 0.0f32;
        for c in 0..w.cols{
            let i = 2*(r * w.cols + c);
            let bits = u16::from_le_bytes([w.bytes[i], w.bytes[i+1]]);
            let peso = bf16_to_f32(bits);
            acc += peso * x[c];
        }
        y[r] = acc;
    }
    y
}

// ─────────────────────────────────────────────────────────────────────────────

fn main() {
    let args: Vec<String> = env::args().collect();
    let path = args.get(1).unwrap_or_else(|| die(format!("usage: {} <file.safetensors> [tensor]", args[0])));
    let name = args.get(2).map_or(DEFAULT_TENSOR, String::as_str);

    let file = File::open(path).unwrap_or_else(|e| die(format!("could not open {path}: {e}")));
    let mmap = unsafe { Mmap::map(&file) }.unwrap_or_else(|e| die(format!("mmap failed: {e}")));
    let w = load_matrix(&mmap, name);
    println!("{name}: [{} x {}] BF16, {:.2} MB", w.rows, w.cols, w.bytes.len() as f64 / 1e6);

    let x = dummy_input(w.cols);


    let inicio = Instant::now();
    // TODO: mide cuánto tarda esto con std::time::Instant
    let y = matvec(&w, &x);
    // let dur = inicio/elapsed();





    let mut mejor = f64::INFINITY;
    for _ in 0..20 {
        let inicio = Instant::now();
        let r = matvec(&w, &x);
        std::hint::black_box(&r);            // ver nota abajo
        let ms = inicio.elapsed().as_secs_f64() * 1e3;                        // ms de esta llamada
        mejor = mejor.min(ms);
    }

    let gbs = (w.bytes.len() as f64/1e9)/(mejor/1e3);

    println!("bandwidth: {:.2} GB/s", gbs);




    println!("time (best of 20): {:.2} ms", mejor);


    let norm = y.iter().map(|v| v * v).sum::<f32>().sqrt();
    println!("y[0..4] = {:?}", &y[..4.min(y.len())]);
    println!("‖y‖     = {norm}");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bf16_valores_conocidos() {
        assert_eq!(bf16_to_f32(0x3F80), 1.0);
        assert_eq!(bf16_to_f32(0xC000), -2.0);
        assert_eq!(bf16_to_f32(0x3E80), 0.25);
        assert_eq!(bf16_to_f32(0x4049), 3.140625); // π con solo 7 bits de mantisa
        assert_eq!(bf16_to_f32(0x0000), 0.0);
        assert!(bf16_to_f32(0x8000).is_sign_negative()); // -0.0
        assert_eq!(bf16_to_f32(0x7F80), f32::INFINITY);
        assert!(bf16_to_f32(0x7FC0).is_nan());
    }

    #[test]
    fn matvec_matriz_2x3() {
        // W = [[1, -2,  0.5     ],
        //      [0.25, 0, 3.140625]]   en BF16 little-endian, fila por fila
        let bytes = [0x80, 0x3F, 0x00, 0xC0, 0x00, 0x3F, 0x80, 0x3E, 0x00, 0x00, 0x49, 0x40];
        let w = RawMatrix { bytes: &bytes, rows: 2, cols: 3 };
        assert_eq!(matvec(&w, &[1.0, 2.0, 3.0]), vec![-1.5, 9.671875]);
    }
}
