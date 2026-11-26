//! tensor-inspect: abre un .safetensors con mmap y analiza un tensor a nivel de bits,
//! sin ninguna librería de IA.
//!
//! Formato safetensors:
//!   [0 .. 8)      u64 little-endian = N, tamaño del encabezado
//!   [8 .. 8+N)    JSON: {"nombre": {"dtype", "shape", "data_offsets": [ini, fin]}, ...}
//!   [8+N .. )     bytes crudos de todos los tensores; los offsets son relativos a este punto
//!
//! Uso:
//!   tensor-inspect <archivo.safetensors>            lista los tensores
//!   tensor-inspect <archivo.safetensors> <nombre>   estadísticas (acepta un fragmento del nombre)

use memmap2::Mmap;
use serde_json::Value;
use std::{env, fs::File, process, time::Instant};

struct Tensor {
    name: String,
    dtype: String,
    shape: Vec<usize>,
    start: usize, // offset absoluto dentro del archivo
    end: usize,
}

fn parse_header(file: &[u8]) -> Result<Vec<Tensor>, String> {
    if file.len() < 8 {
        return Err("file too short".into());
    }
    let n = u64::from_le_bytes(file[..8].try_into().unwrap()) as usize;
    let base = 8 + n;
    if base > file.len() {
        return Err(format!("{n}-byte header does not fit in the file"));
    }
    let json: Value = serde_json::from_slice(&file[8..base]).map_err(|e| e.to_string())?;

    let mut tensors = Vec::new();
    for (name, info) in json.as_object().ok_or("header is not a JSON object")? {
        if name == "__metadata__" {
            continue;
        }
        let off = &info["data_offsets"];
        let (ini, fin) = (off[0].as_u64().unwrap() as usize, off[1].as_u64().unwrap() as usize);
        if base + fin > file.len() {
            return Err(format!("{name}: offsets outside the file"));
        }
        tensors.push(Tensor {
            name: name.clone(),
            dtype: info["dtype"].as_str().unwrap().to_string(),
            shape: info["shape"].as_array().unwrap().iter().map(|d| d.as_u64().unwrap() as usize).collect(),
            start: base + ini,
            end: base + fin,
        });
    }
    Ok(tensors)
}

// BF16 son exactamente los 16 bits altos de un f32: basta desplazar 16 a la izquierda.
// Se lee byte a byte (from_le_bytes) porque el mmap no garantiza alineación para castear punteros.
fn bf16_to_f32(b: [u8; 2]) -> f32 {
    f32::from_bits((u16::from_le_bytes(b) as u32) << 16)
}

/// Dos pasadas en streaming sobre el mmap: no se copia el tensor a RAM.
fn analyze<I: Iterator<Item = f32>>(vals: impl Fn() -> I) {
    // Pasada 1: momentos, extremos y ceros exactos
    let (mut n, mut sum, mut sumsq, mut zeros) = (0u64, 0f64, 0f64, 0u64);
    let (mut min, mut max) = (f32::INFINITY, f32::NEG_INFINITY);
    for x in vals() {
        n += 1;
        sum += x as f64;
        sumsq += x as f64 * x as f64;
        zeros += (x == 0.0) as u64;
        min = min.min(x);
        max = max.max(x);
    }
    let mean = sum / n as f64;
    let std = (sumsq / n as f64 - mean * mean).max(0.0).sqrt();
    let pct = |c: u64| 100.0 * c as f64 / n as f64;

    println!("  elements       {n}");
    println!("  min / max      {min:+.6} / {max:+.6}");
    println!("  mean / std     {mean:+.6} / {std:.6}");
    println!("  L2 norm        {:.4}", sumsq.sqrt());
    println!("  exact zeros    {zeros} ({:.4}%)", pct(zeros));
    if std == 0.0 {
        println!("  (constant tensor)");
        return;
    }

    // Pasada 2: histograma en [media-4σ, media+4σ], casi-ceros y outliers
    const BINS: usize = 32;
    let (lo, hi) = (mean - 4.0 * std, mean + 4.0 * std);
    let mut hist = [0u64; BINS];
    let (mut below, mut above, mut near_zero, mut outliers) = (0u64, 0u64, 0u64, 0u64);
    for x in vals() {
        let x = x as f64;
        near_zero += (x.abs() < 0.01 * std) as u64;
        outliers += ((x - mean).abs() > 6.0 * std) as u64;
        if x < lo {
            below += 1;
        } else if x >= hi {
            above += 1;
        } else {
            hist[(((x - lo) / (hi - lo)) * BINS as f64).min((BINS - 1) as f64) as usize] += 1;
        }
    }
    // En una gaussiana, |x-μ| > 6σ ocurre ~2 veces por cada mil millones: cualquier cifra notable es un outlier real
    println!("  |x| < 0.01σ    {near_zero} ({:.4}%)", pct(near_zero));
    println!("  outliers >6σ   {outliers} ({:.4}%)", pct(outliers));
    println!("\n  histogram (μ ± 4σ):");
    let peak = *hist.iter().max().unwrap();
    for (i, &c) in hist.iter().enumerate() {
        let center = lo + (i as f64 + 0.5) * (hi - lo) / BINS as f64;
        let bar = "█".repeat((c * 50 / peak.max(1)) as usize);
        println!("  {center:+.5} │{bar} {c}");
    }
    println!("  out of range: {below} below, {above} above");
}

/// Pesos ternarios empaquetados al estilo BitNet de transformers: 4 pesos por byte, 2 bits cada uno.
/// Código 0,1,2 → -1,0,+1 (el 3 nunca debería aparecer). El bit-field i del byte [r][c]
/// corresponde a la fila i*R + r de la matriz real, que por eso mide [4*R, C].
fn analyze_ternary(bytes: &[u8], scale: f32) {
    let mut counts = [0u64; 4];
    for &b in bytes {
        for i in 0..4 {
            counts[((b >> (2 * i)) & 0b11) as usize] += 1;
        }
    }
    let n = counts.iter().sum::<u64>();
    let pct = |c: u64| 100.0 * c as f64 / n as f64;
    println!("  weights        {n} (4 per byte)");
    println!("  -1             {} ({:.2}%)", counts[0], pct(counts[0]));
    println!("   0             {} ({:.2}%)  ← actual sparsity", counts[1], pct(counts[1]));
    println!("  +1             {} ({:.2}%)", counts[2], pct(counts[2]));
    println!("  code 3         {} (must be 0)", counts[3]);
    // En transformers (BitLinear con pesos empaquetados) la salida se divide por weight_scale
    println!("  weight_scale   {scale}  → W_real ≈ {{-1, 0, +1}} / {scale} = ±{:.6}", 1.0 / scale);
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        eprintln!("usage: {} <file.safetensors> [tensor]", args[0]);
        process::exit(1);
    }
    let file = File::open(&args[1]).unwrap_or_else(|e| {
        eprintln!("could not open {}: {e}", args[1]);
        process::exit(1);
    });
    // mmap: el SO pagina el archivo bajo demanda; un modelo de 4 GB "abre" instantáneamente
    let mmap = unsafe { Mmap::map(&file) }.expect("mmap failed");
    let mut tensors = parse_header(&mmap).unwrap_or_else(|e| {
        eprintln!("invalid header: {e}");
        process::exit(1);
    });
    tensors.sort_by(|a, b| a.name.cmp(&b.name));

    let Some(query) = args.get(2) else {
        let mut total = 0;
        for t in &tensors {
            total += t.end - t.start;
            println!("{:<70} {:>5} {:>16} {:>9.2} MB", t.name, t.dtype, format!("{:?}", t.shape), (t.end - t.start) as f64 / 1e6);
        }
        println!("\n{} tensors, {:.2} GB of data", tensors.len(), total as f64 / 1e9);
        return;
    };

    // Coincidencia exacta; si no, nombres que contengan el fragmento (desempata el que termina en él)
    let matches: Vec<&Tensor> = match tensors.iter().find(|t| &t.name == query) {
        Some(t) => vec![t],
        None => {
            let hits: Vec<&Tensor> = tensors.iter().filter(|t| t.name.contains(query.as_str())).collect();
            let tail: Vec<&Tensor> = hits.iter().copied().filter(|t| t.name.ends_with(query.as_str())).collect();
            if tail.len() == 1 { tail } else { hits }
        }
    };
    let t = match matches.as_slice() {
        [t] => *t,
        [] => {
            eprintln!("no tensor contains '{query}'");
            process::exit(1);
        }
        many => {
            eprintln!("'{query}' is ambiguous, it matches:");
            many.iter().for_each(|t| eprintln!("  {}", t.name));
            process::exit(1);
        }
    };

    let bytes = &mmap[t.start..t.end];
    println!("{}  {} {:?}  ({:.2} MB at offset {})\n", t.name, t.dtype, t.shape, bytes.len() as f64 / 1e6, t.start);
    let clock = Instant::now();
    match t.dtype.as_str() {
        "BF16" => analyze(|| bytes.as_chunks::<2>().0.iter().map(|&b| bf16_to_f32(b))),
        "F32" => analyze(|| bytes.as_chunks::<4>().0.iter().map(|&b| f32::from_le_bytes(b))),
        "U8" => match tensors.iter().find(|s| s.name == format!("{}_scale", t.name)) {
            Some(s) if s.dtype == "BF16" => analyze_ternary(bytes, bf16_to_f32([mmap[s.start], mmap[s.start + 1]])),
            _ => eprintln!("U8 without a '<name>_scale' tensor: unknown packing format"),
        },
        d => eprintln!("dtype {d} not supported yet"),
    }
    println!("\n  time           {:.1} ms", clock.elapsed().as_secs_f64() * 1e3);
}
