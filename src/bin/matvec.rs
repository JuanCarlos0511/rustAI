//! matvec: y = W · x con una matriz de pesos real leída de un .safetensors.
//!
//! Andamiaje (ya hecho): mmap, encabezado JSON, slice &[u8] de la matriz, vector de entrada.
//! Tu parte: los `todo!()` de la sección "TU PARTE", medir con Instant, y después los
//! experimentos (rayon por filas, ternario empaquetado).
//!
//! Uso:   cargo run --release --bin matvec -- <archivo.safetensors> [tensor]
//! Tests: cargo test --bin matvec

use memmap2::Mmap;
use rustai::{die, dummy_input, load_matrix, matvec};
use std::{env, fs::File, time::Instant};

// En Qwen3.5 la capa 0 es de atención lineal; la primera con self_attn.q_proj es la 3
const DEFAULT_TENSOR: &str = "model.language_model.layers.3.self_attn.q_proj.weight";

// RawMatrix, load_matrix, dummy_input, bf16_to_f32 y matvec viven en src/lib.rs
// para que matvec-cuda use exactamente la misma referencia en CPU.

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
    use rustai::{RawMatrix, bf16_to_f32, matvec};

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
