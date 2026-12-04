# QwenRoPeCustomOpt Experiment Log

> **Project**: Optimizing a custom RoPE operator in Ascend C
> **Hardware**: 8 × Ascend 910B4 (CANN 8.5.0), Kunpeng-920
> **Model**: Qwen2.5-0.5B (24 layers, 14 Q heads, 2 KV heads, head_dim=64)
> **Author**: ChenHui, 2026-07

---

## Contents

1. [Optimization Overview](#1-optimization-overview)
2. [V1: Compact Layout and Dynamic Tiling](#2-v1-compact-layout-and-dynamic-tiling)
3. [V2: Incremental Indexing](#3-v2-incremental-indexing)
4. [V3: Short-Sequence Tiling Heuristic](#4-v3-short-sequence-tiling-heuristic)
5. [V4: Fused Q/K Dispatch](#5-v4-fused-qk-dispatch)
6. [V5: NPU-Resident Operator Path](#6-v5-npu-resident-operator-path)
7. [Profiling Methodology](#7-profiling-methodology)
8. [End-to-End Performance](#8-end-to-end-performance)
9. [Version History](#9-version-history)

---

## 1. Optimization Overview

| Version | Optimization | Mechanism | Expected Benefit |
|:---:|---|---|---|
| V1 | Layout + Tiling | Compact cosine and sine tables reduce H2D traffic. Dynamic allocation across up to 32 cores increases parallelism. | 8–16× less trigonometric data and 3.7× kernel speedup |
| V2 | Index | Incremental indexing at boundaries replaces division and modulo for every row. | Removes expensive AI Core division |
| V3 | Heuristic | Cap short sequences at 8 cores to limit scheduling overhead. | More stable short-sequence performance |
| V4 | Q/K Fusion | Apply RoPE to Q and K in one operator call. | Saves one dispatch, cosine and sine H2D transfer, and synchronization |
| V5 | NPU-Resident | Keep inputs and outputs on the NPU. | Removes about 430 µs of transfers per layer |

---

## 2. V1: Compact Layout and Dynamic Tiling

### 2.1 Compact Cosine and Sine Tables

**Problem**: The baseline expands the cosine and sine tables across attention heads before passing them to the kernel.

```
Baseline:
  Q RoPE: cos/sin shape [batch × heads × seq, dim] = [1792, 64] (458 KB)
  K RoPE: cos/sin shape [batch × kvheads × seq, dim] = [256, 64] (65 KB)
  H2D transfers: 523 KB

Optimized:
  Q RoPE: cos/sin shape [batch × seq, dim] = [128, 64] (32 KB)
  K RoPE: same shape; all heads share the same trigonometric table
  H2D transfers: 32 KB (16× less)
```

**Approach**: The cosine and sine entries depend on the batch element and sequence position. The expanded layout duplicates the same entries `num_heads` times. With compact storage, the kernel maps the input row index to the corresponding table row:

```
trig_row = batch × seqLen + seqPos
```

The tiling structure grows from 4 fields to 8 with `seqLen`, `numHeads`, `trigTokens`, and `compactTrig`.

### 2.2 Dynamic Tiling Across Cores

**Problem**: The baseline uses a fixed 8 cores and underuses the 32 cores of the 910B for larger token counts.

**Approach**: Select the core count dynamically from the number of rows and distribute the rows using ceiling division:

```cpp
coreNum     = totalTokens <= 16 ? 8 : 32;
rowsPerCore = (totalTokens + coreNum - 1) / coreNum;
```

The kernel uses `GetBlockIdx() × rowsPerCore` to find its starting row. Each core processes its rows independently.

**Results**:

| totalTokens | blockDim=8 | blockDim=32 | Speedup |
|------------:|-----------:|------------:|------:|
| 10 | 6.8 us | 7.8 us | 0.87× (scheduling overhead exceeds compute time) |
| 70 | 13.1 us | 7.4 us | 1.77× |
| 1792 | 262.5 us | 69.8 us | **3.76×** |

---

## 3. V2: Incremental Indexing

### 3.1 Problem

With compact storage, mapping an input row to its trigonometric row requires division and modulo:

```cpp
for (row = startRow; row < endRow; row++) {
    batch  = row / (numHeads * seqLen);   // Division (~30 cycles)
    seqPos = row % seqLen;                // Modulo
    trigRow = batch * seqLen + seqPos;
}
```

### 3.2 Approach

Compute the indices once for the first row. For subsequent rows, increment the indices and handle boundaries:

```cpp
// Initialize once per core
batch       = startRow / (numHeads * seqLen);
rowInBatch  = startRow - batch * (numHeads * seqLen);
seqPos      = rowInBatch % seqLen;

for (row = startRow; row < endRow; row++) {
    trigRow = batch * seqLen + seqPos;   // Multiplication and addition only

    seqPos++;                             // Wrap at seqLen
    if (seqPos >= seqLen) seqPos = 0;

    rowInBatch++;                         // Move to the next batch element at rowsPerBatch
    if (rowInBatch >= numHeads * seqLen) {
        rowInBatch = 0; batch++; seqPos = 0;
    }
}
```

**Tiles can start at any row**. Incremental indexing handles transitions between batch elements and heads.

---

## 4. V3: Short-Sequence Tiling Heuristic

**Approach**: When totalTokens ≤ 16, the cost of scheduling additional cores outweighs the parallelism gains. Cap execution at 8 cores for these inputs.

```cpp
uint32_t choose_core_num(int64_t totalTokens) {
    int64_t maxCore = totalTokens <= 16 ? 8 : 32;
    return std::max(1u, uint32_t(std::min(maxCore, totalTokens)));
}
```

---

## 5. V4: Fused Q/K Dispatch

### 5.1 Problem

The baseline submits two operator calls per layer, each transferring the cosine and sine tables and synchronizing independently:

```
rope_compact(q, cos, sin) → H2D(q) + H2D(cos/sin) + launch + sync + D2H(q)
rope_compact(k, cos, sin) → H2D(k) + H2D(cos/sin) + launch + sync + D2H(k)
```

This transfers the tables twice and performs two synchronizations.

### 5.2 Approach

Combine the dispatches in one call to `rope_qk_compact(q, k, cos, sin, seq, q_heads, k_heads)`:

```
h2d(q) + h2d(k) + h2d(cos/sin once) + h2d(tiling_q + tiling_k)
→ launch Q kernel
→ launch K kernel  (same stream, different tiling)
→ sync (once)
→ d2h(q_out) + d2h(k_out)
```

Q and K have different head counts and are computed separately. The fusion combines their host-side dispatch.

---

## 6. V5: NPU-Resident Operator Path

### 6.1 Problem

The CPU-input path incurs fixed transfer overhead for each RoPE layer:

| Component | Duration |
|---|---|
| aclrtMemcpy (H2D/D2H ×8) | ~304 us |
| aclrtSynchronizeStream | ~147 us |
| Kernel compute | ~152 us |
| **Total** | **~531 us** |

### 6.2 Two PyTorch Dispatch Paths

Register two dispatch paths in `rope_basline_torch.asc`:

```cpp
// Path 1: CPU tensor → H2D → kernel → D2H
TORCH_LIBRARY_IMPL(qwen_rope_custom_opt, CompositeExplicitAutograd, m) {
    m.impl("rope_qk_compact", rope_qk_compact_npu);
}

// Path 2: NPU tensor → zero-copy operator
TORCH_LIBRARY_IMPL(qwen_rope_custom_opt, AutogradPrivateUse1, m) {
    m.impl("rope_qk_compact", rope_qk_compact_npu_resident);
}
```

Key differences in the NPU-resident implementation:

```cpp
// CPU-input path (baseline):
auto x_c = x.contiguous().to(at::kFloat);            // Use CPU memory
aclrtMemcpy(g_xD, ..., x_c.data_ptr(), ..., HOST_TO_DEVICE);  // H2D
// ... kernel ...
auto y = at::empty({...}, at::kFloat);               // Allocate on CPU
aclrtMemcpy(y.data_ptr(), ..., g_yD, ..., DEVICE_TO_HOST);    // D2H

// NPU-resident path:
auto x_c = x.contiguous();                           // Already on the NPU
auto y = at::empty({...}, x_c.options());            // Allocate on the NPU
ACLRT_LAUNCH_KERNEL(rope_baseline_kernel)(
    ..., x_c.data_ptr(),           // NPU device pointer; no H2D transfer
    ..., y.data_ptr(),             // NPU device pointer; no D2H transfer
    ...);
```

### 6.3 When the NPU-Resident Path Is Selected

After `model.to("npu")`, the weights, activations, and outputs of the Q/K/V projections are on the NPU. After overriding `apply_rotary_pos_emb`, the dispatcher selects the NPU-resident path automatically.

```
q_proj(hidden_states) → NPU tensor
    → apply_rotary_pos_emb(q, k, cos, sin)
        → dispatcher: tensor.device = "npu:0"
            → AutogradPrivateUse1
                → rope_qk_compact_npu_resident()
                    → data_ptr() passes the NPU pointer directly
                    → no H2D or D2H transfer
```

### 6.4 Validation

The msprof trace for native NPU forward execution showed all operators running on the NPU:

| Operator Type | Execution Engine |
|---|---|
| MatMulV2 (Q/K/V/O + FFN) | AI_CORE (Cube) |
| FlashAttentionScore | MIX_AIC |
| RoPE suboperators | AI_VECTOR_CORE |
| Swish/Silu | AI_VECTOR_CORE |
| RMSNorm | AI_VECTOR_CORE |

---

## 7. Profiling Methodology

### 7.1 Using msprof to Guide Optimization

After V4, profile the fused Q/K RoPE operator with `msprof` from CANN 8.5:

```bash
"$ASCEND_HOME_PATH/tools/profiler/bin/msprof" \
    --application="python3 /tmp/profile_target.py" \
    --output="./output/msprof_torch_op" \
    --runtime-api=on --task-time=on --ai-core=on \
    --aic-metrics=Memory --sys-hardware-mem=on
```

### 7.2 Key Measurements

| Component | Duration (µs) | Share |
|---|---|---|
| aclrtMemcpy | ~304 | 57% |
| aclrtSynchronizeStream | ~147 | 28% |
| Kernel compute | ~152 | 29% |

**AI Vector memory bandwidth was 0.089 GB/s**, or 0.007% of the rated 1200 GB/s HBM bandwidth. Scalar GM accesses were the kernel bottleneck.

### 7.3 Optimization Order

```
msprof → copies and synchronization account for 85% → prioritize NPU residency (V5)
      → kernel accounts for 29% → then optimize vectorization, UB, and pipelines (Route B)
      → bandwidth is 0.089 GB/s → prioritize vectorization before pipelining
```

---

## 8. End-to-End Performance

### 8.1 CPU-path E2E

| seq | Native RoPE (ms) | Custom CPU-Input Path (ms) | Speedup |
|----:|---------------:|---------------------:|--------:|
| 32 | 934 | 971 | 0.96× |
| 64 | 2038 | 1569 | 1.30× |
| 128 | 847 | 480 | 1.76× |

Transfers on the custom CPU-input path cost about 12 ms. At longer sequence lengths, native CPU RoPE takes more time and the custom path overtakes it.

### 8.2 NPU E2E (model.to("npu"))

| seq | Native NPU (ms) | Custom NPU-Resident (ms) | Speedup |
|----:|--------------:|-------------------------:|--------:|
| 8 | 40.9 | 38.9 | 1.05× |
| 32 | 43.6 | 41.0 | 1.06× |
| 64 | 40.8 | 41.7 | 0.98× |

The FFN (4864→896→4864 MatMul) dominates short sequences, making RoPE timing differences hard to distinguish from noise. At longer sequences, the custom path's `.contiguous()` introduces an on-device copy that offsets the fused kernel savings.

### 8.3 NPU-Resident Operator in Isolation

| seq | CPU-path (us) | NPU-resident (us) | speedup |
|----:|--------------:|------------------:|--------:|
| 64 | 611 | 646 | 0.95× |
| 128 | 917 | 660 | 1.39× |

---

## 9. Version History

```
f74ff1b  Baseline (QwenRoPeCustom)
  │
ae6d295  V1: Compact cos/sin tables and dynamic core count (8→32)
bd79231  V2: Replace per-row division and modulo with incremental indexing
c758adf  V3: Short-sequence tiling heuristic (≤16 tokens → 8 cores)
2b639ef  V4: Fused Q/K RoPE in one operator call
05891ba  V5: NPU-resident tensor path (AutogradPrivateUse1 dispatch)
06073a0  Tests: test_npu_e2e.py and test_npu_benchmark.py
6e0c1d3  Environment setup: _setup_env.py detects CANN and injects the environment with os.execve
```

### Test Scripts

| Script | Purpose |
|---|---|
| `tests/test_torch_op.py` | Single-operator correctness for CPU inputs |
| `tests/test_npu_resident.py` | Correctness for three NPU-resident variants: baseline, compact, and fused |
| `tests/test_npu_e2e.py` | End-to-end token matching |
| `tests/test_npu_benchmark.py` | Native and custom NPU performance comparison |
| `tests/_setup_env.py` | Automatic CANN environment detection and setup |

To run a test: `cd ~/Projects/QwenRoPeCustomOpt && python3 tests/<script>.py`.
