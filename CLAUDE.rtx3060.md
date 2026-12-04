# rustAI — máquina GPU (RTX 3060)

Estas instrucciones aplican a la PC con la RTX 3060. Ahí se compilan, ejecutan y miden los kernels
CUDA. El código de CPU se desarrolla sobre todo en la laptop (Intel Arc, sin CUDA). Las dos máquinas
se sincronizan con git a través de `main`.

El proyecto: inferencia de LLMs escrita desde cero en Rust, sin librerías de IA, orientada a modelos
ternarios (BitNet b1.58). Es parte de la tesis del usuario y de su portafolio para puestos de
inference/kernel engineer. Lee `README.md` para el contexto general y los resultados de CPU.

## Hardware de esta máquina

| | RTX 3060 (Ampere, GA106, `sm_86`) |
|---|---|
| SMs | 28 (3584 núcleos CUDA), warp de 32 |
| VRAM | 12 GB GDDR6, bus de 192 bits |
| Ancho de banda máximo | ~360 GB/s |
| FP32 | ~12.7 TFLOPS |
| Tensor cores | 3ª gen: FP16/BF16 (acumulación FP32 a media velocidad en GeForce), TF32, INT8, INT4 |
| Shared memory | hasta ~100 KB por SM; más de 48 KB por bloque requiere `cudaFuncSetAttribute` |
| L2 | 3 MB |

**Al empezar una sesión de benchmarks, confirma con `nvidia-smi`.** La variante de 8 GB tiene bus
de 128 bits (~240 GB/s) y la de laptop tiene 6 GB. Si el modelo o la VRAM no coinciden, corrige esta
tabla antes de reportar porcentajes.

**No existe en esta GPU** (es de Hopper/Blackwell): FP8, TMA, `wgmma`, clusters de bloques,
FlashAttention 3. Usa `mma.sync`/WMMA, `cp.async` y `ldmatrix`. Compila siempre para
`-arch=sm_86`.

## Organización del código CUDA

- La parte GPU va detrás del feature de Cargo `cuda`, que no está activo por defecto, para que
  `cargo build` siga funcionando en la laptop sin CUDA. Nunca hagas que el build por defecto dependa
  de `nvcc` o de los drivers.
- Los kernels se lanzan desde Rust con la crate `cudarc`.
- El código fuente de los kernels va en `kernels/*.cu`, con `extern "C"` para que Rust los encuentre
  por nombre. Con el feature `cuda`, `build.rs` compila cada `.cu` a PTX con
  `nvcc -ptx -O3 -arch=sm_86 -lineinfo`, y Rust lo incluye con
  `include_str!(concat!(env!("OUT_DIR"), "/<archivo>.ptx"))`. Variables de entorno: `NVCC` (ruta a
  nvcc) y `CUDA_ARCH` (por defecto `sm_86`).
- Los binarios GPU van en `src/bin/` con el sufijo `-cuda` y llevan `required-features = ["cuda"]`
  en `Cargo.toml`.
- `src/bin/matvec-cuda.rs` es el arnés de pruebas: cada versión del kernel se registra en `KERNELS`
  (nombre + configuración de lanzamiento) y el binario la valida contra la CPU y la mide. Para una
  versión nueva: agrega el kernel en `kernels/matvec.cu` y una entrada en `KERNELS`; no hagas un
  binario nuevo.
- `src/lib.rs` (crate `rustai`) tiene el código compartido: `load_matrix`, `dummy_input`,
  `bf16_to_f32` y el `matvec` escalar que sirve de referencia. `src/main.rs` (tensor-inspect) todavía
  tiene su propio `parse_header`.

## Comandos

```sh
cargo build --release --features cuda
cargo run --release --features cuda --bin matvec-cuda -- model.safetensors [tensor]
cargo test --features cuda

nvidia-smi                                   # GPU, driver, VRAM, procesos
ncu --set full -o perfil ./target/release/matvec-cuda model.safetensors   # Nsight Compute, por kernel
nsys profile ./target/release/matvec-cuda model.safetensors               # Nsight Systems, línea de tiempo
```

## Reglas de medición

Los números terminan en el README y en la tesis, así que tienen que ser defendibles:

- **Primero la corrección, después la velocidad.** Compara cada kernel contra la referencia en CPU
  (el `matvec` escalar). Acumula en FP32. Tolerancia de error relativo: ~1e-3 para BF16. Un kernel
  rápido que da resultados incorrectos no se reporta.
- Mide el tiempo con eventos CUDA o con `synchronize` alrededor del lanzamiento, nunca con el reloj
  del host sin sincronizar. Haz varias ejecuciones de calentamiento y reporta la mejor de N (N ≥ 20),
  igual que en la versión de CPU.
- **Ancho de banda** = bytes leídos y escritos (pesos + `x` + `y`) / tiempo. Reporta siempre el
  porcentaje respecto al máximo (~360 GB/s). La meta para el matvec BF16 es 80–90 %.
- Para los kernels limitados por cómputo (GEMM, prefill), reporta GFLOP/s y el porcentaje del máximo
  de la unidad que realmente usas (FP32 o tensor cores).
- No compares tiempos de matrices que caben en L2 (3 MB) con matrices que no caben sin aclararlo.
- Antes de afirmar que algo es más rápido, explica la causa con `ncu`: accesos coalescidos,
  ocupación, conflictos de bancos, cuello de botella de memoria o de cómputo.
- Cada tabla de resultados lleva una línea de hardware: GPU, driver, versión de CUDA, rustc.

## Ruta GPU

1. Matvec BF16: versión ingenua (un warp por fila) → lecturas vectorizadas → ajuste del tamaño de
   bloque. Roofline junto a la versión de CPU.
2. Matvec ternario (2 bits, desempaquetado en registros, sumas y restas sin multiplicar), comparado
   contra BF16 y Q4.
3. Kernels del transformer: RMSNorm, RoPE, SiLU fusionada, online softmax.
4. GEMM con tiles en shared memory, después con tensor cores (`mma.sync`).
5. FlashAttention 2 simplificada.
6. Generar texto con BitNet b1.58 2B4T en GPU y compararlo con bitnet.cpp y llama.cpp.

## Convenciones

- El código, los comentarios y el README van en inglés. Las conversaciones con el usuario, en
  español.
- El usuario está aprendiendo CUDA. Cuando escribas o cambies un kernel, explica brevemente el
  porqué de cada optimización: qué problema de memoria o de ejecución resuelve.
- Haz commits solo cuando el usuario lo pida. Actualiza las tablas y la ruta del README cuando haya
  resultados nuevos medidos.
