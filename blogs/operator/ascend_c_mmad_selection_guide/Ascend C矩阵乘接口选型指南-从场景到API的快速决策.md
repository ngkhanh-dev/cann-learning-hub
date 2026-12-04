# Choosing an Ascend C Matrix Multiplication API

> Developers new to Ascend C often ask how to choose among Mmad, MmadWithBias, and the Fixpipe APIs.
> I ran into this myself. I initially used Mmad for every workload, then wrote separate instructions for bias addition and quantization. That implementation was 30% slower. Later, I tried LoadDataWithTranspose on a workload that did not need transposition and introduced unnecessary overhead.

---

## 1. Ascend C Matrix Multiplication Hardware
Choose an API based on how the Cube matrix computation unit in the Ascend AI Core works:
1. **Computation:** Cube accelerates matrix multiplication. Its default input and output are in 16×16 NZ fractal format. Other layouts may require conversion, which adds overhead.
2. **Data flow:** `Global Memory (GM) → L1 → L0A/L0B → Cube → L0C → L1 → Global Memory (GM)`. Reducing transfers improves performance.
3. **Output-path operations:** Fixpipe can apply quantization, ReLU, and layout conversion while transferring Cube results, avoiding separate transfers and computation instructions.

---

## 2. API Categories and Use Cases
The table compares common APIs by functionality, use case, performance benefit, and development effort.

| Category | Representative APIs | Functionality | Use cases | Performance benefit | Development effort |
|-------------------------|----------------------------------|------------------------------------------------------------------------------|--------------------------------------------------------------------------|------------------------|------------|
| Basic matrix multiplication | `Mmad` | Compute C = A × B | Matrix multiplication without additional features | Minimal overhead | Low |
| Matrix multiplication with additional features | `MmadWithBias`, `MmadWithSparse`, `Mmad(enable_unitflag=true)` | Bias addition, sparse computation, and control via unitflag | 1. Fully connected layers with bias<br>2. Sparse LLM inference<br>3. Workloads with strict numerical requirements | Hardware implementation of supported features | Medium |
| Flexible loading | `LoadData3DV2`, `LoadDataWithTranspose` | Transposition, configurable fractal loading, and multiple data types | 1. Transposing A or B<br>2. Loading tiles of large matrices<br>3. Mixed-precision computation | Less manual transposition and partitioning overhead | Medium |
| Streaming output (Fixpipe) | `FixpipeCo12C1`, `FixpipeCo12GM`, and others | Direct output transfers with quantization, ReLU, NZ-to-ND conversion, or channel splitting | 1. Quantization or activation after matrix multiplication<br>2. Output directly to GM without further computation | Fewer transfers and lower bandwidth use | Medium to high |
| Batched matrix multiplication | `BatchMmad` | Transfer and multiply batches of matrices | Batches of small matrices, such as inference across multiple samples | Lower loop overhead and higher compute density | Medium |

---

## 3. Selection Guide
Use the following steps to select an API for your workload.

### Step 1. Identify Required Features
✅ **Quantization, activation, or layout conversion after multiplication:** Use **Fixpipe** to perform these operations on the output path without writing separate transfer and compute code. The reported improvement starts at 30%.
✅ **Sparse matrix multiplication:** Use `MmadWithSparse`. The hardware implements sparse computation, with reported gains of 2–4× over standard Mmad at high sparsity.
✅ **Matrix multiplication with bias:** Use `MmadWithBias` to add bias in hardware without separate vector addition instructions.
✅ **Batches of small matrices:** Use `BatchMmad` to reduce loop overhead and increase compute density.

### Step 2. Check Layout and Data Types
✅ **Transpose A or B:** Use `LoadDataWithTranspose` or a version of `Mmad` with a transpose option. Hardware transposition is reported to be 5–10× faster than a manual implementation.
✅ **Load large matrices in tiles:** Use `LoadData3DV2` for configurable tile sizes and automatic alignment.
✅ **Mixed precision with S8 input, F16 compute, and F32 output:** Use a mixed-precision `Mmad` interface. Adapt the `mmad_s8_f16_f32_with_A_B_transpose_option` example.

### Step 3. Balance Performance and Numerical Requirements
✅ **Performance-sensitive workloads with less stringent numerical requirements, such as many inference workloads:** Use standard `Mmad` with `unitflag` disabled.
✅ **Workloads with stricter numerical requirements and some performance headroom, such as training or accuracy-sensitive inference:** Enable `unitflag` and consult the `mmad_unitflag` example.

### Step 4. Default for Plain Matrix Multiplication
Use basic `Mmad` when no additional features are required. It is the simplest implementation and avoids added overhead.

---

## 4. Common Pitfalls and Best Practices
### Using Basic Mmad for Every Workload
I used to write separate transfers and compute instructions for quantization and ReLU after matrix multiplication. Switching to Fixpipe halved the amount of code and improved performance by 30%. For bias, quantization, or activation, use a combined API when supported.

### Transposing Matrices Manually
Use LoadDataWithTranspose to transpose in hardware. This simplifies the code and can be several times faster than a manual implementation using vector instructions.

### Enabling unitflag for Every Workload
The article reports that using unitflag for accuracy-sensitive cases can cost 10–20% in performance. Benchmark with it disabled when the workload permits.

### Prefer Combined APIs
Use `MmadWithBias` for bias addition or `Fixpipe` for output quantization where supported. The hardware implementations can reduce code and avoid separate `Mmad + Add` or `Mmad + quantization` operations.

### Use LoadData3DV2 for Large Matrices
LoadData3DV2 offers configurable tile loading and automatic alignment. The article reports more than 20% higher tile-loading efficiency than standard LoadData for large matrices.

### Use MmadWithSparse for Supported Sparse Inputs
For sufficiently sparse B matrices, MmadWithSparse can provide several-fold gains without additional implementation effort.

---

## 5. Example Index
The official samples provide runnable code for these interfaces:
| API or feature | Sample path |
|------------------------|--------------------------------------------------------------------------|
| Basic Mmad | `examples/01_simd_cpp_api/02_features/03_basic_api/01_matrix_compute/mmad` |
| Mmad with bias | `examples/01_simd_cpp_api/02_features/03_basic_api/01_matrix_compute/mmad_with_bias` |
| Sparse Mmad | `examples/01_simd_cpp_api/02_features/03_basic_api/01_matrix_compute/mmad_with_sparse` |
| Mixed-precision Mmad with transposition | `examples/01_simd_cpp_api/02_features/03_basic_api/01_matrix_compute/mmad_s8_f16_f32_with_A_B_transpose_option` |
| LoadData3DV2 | `examples/01_simd_cpp_api/02_features/03_basic_api/01_matrix_compute/mmad_load3dv2` |
| Fixpipe output-path quantization | `examples/01_simd_cpp_api/02_features/03_basic_api/01_matrix_compute/fixpipe_co12gm_quantization_s322f16` |
| Batched Mmad | `examples/01_simd_cpp_api/02_features/03_basic_api/01_matrix_compute/batch_mmad` |

---

## Summary
Ascend C offers matrix multiplication APIs for different hardware capabilities and workloads. Use the hardware-native operation where possible to reduce software overhead and implementation effort.

> This article draws on the official Ascend C examples at <https://gitcode.com/cann/asc-devkit/blob/master/examples/01_simd_cpp_api/02_features/03_basic_api/01_matrix_compute/README.md>. The examples can be run directly.
