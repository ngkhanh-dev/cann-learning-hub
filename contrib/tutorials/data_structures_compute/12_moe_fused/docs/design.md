# moe_router_fused: Scalar Fused Operator Design

> Lab 12. Fused MoE Operators and Performance Analysis
> Target: Ascend 910B3 (ascend910b, architecture 3510) with CANN 9.0.0.
> Precision: FP16 inputs and outputs with FP32 internal computation.
> Reference: The scalar `attention_custom` operator in `08_engineering_deployment_and_perf_analysis`.

## 0. Implementation History and Scalar Design

The project evaluated three approaches. Toolchain and hardware issues observed on 910B with CANN 9.0.0 blocked the first two.
The final implementation follows the scalar pattern in Chapter 08's `attention_custom`:

| Approach | Implementation | Observed Blockers and Results |
| -- | -- | -- |
| A. Cube and vector high-level APIs | Cube Matmul API and high-level TopK | In KFC mode, `IterateAll` accessed DDR out of bounds (MTE 546). `GetTensorC(LocalTensor)` returned C0/NZ fractal layout and produced all-zero output. Constraints such as FP32 C baseN=16 and a TopK inner dimension divisible by 32 complicated tiling for E≤64. |
| B. Vector-only (AIV) | DataCopy, vector Mul/Add tree reduction, and scalar softmax and TopK | The tested vector Cast did not support BF16↔FP32, so the interface changed to FP16. `SyncAll()` selected MIX compilation, where vector instructions did no work on AIC and the two tasks raced to write outputs. Reduction instructions vcadd, vpadd, and vcgadd produced no result on 910B AIV and high-level ReduceSum hung. Vector stores followed by scalar `GetValue` in the same loop produced timing-dependent zero reads, even with blockDim=1. |
| C. Scalar (final) | Scalar GM loads and FMA, ordinary UB arrays, zero vector instructions, queues, or workspace | All 8 cases passed deterministically in 3 runs (§10). Scalar pipeline throughput limits performance (§7). |

Chapter 08's `attention_custom` passed in the same environment
(S=512, maxAbsErr≈6e-5) using scalar GM accesses and ordinary UB arrays.
The accompanying `practice_vectorize_answer.md` also documents the compiler issue
when a loop mixes scalar reads with vector instructions.

## 1. Operator Definition

**moe_router_fused** combines four MoE routing operations into one scalar kernel:

```
scores      = x @ W_gate                (scalar dot products)
gate_scores = softmax(scores, dim=-1)   (scalar max, exp, and sum per row)
topk_scores, topk_idx = topk(gate_scores, K, dim=-1, largest=True)  (K passes of maximum selection)
topk_weights = topk_scores / sum(topk_scores, dim=-1)   (scalar renormalization)
```

| Item | Specification |
| -- | -- |
| Input x | [N, D], FP16, ND (row-major) |
| Input w_gate | [D, E], FP16, ND (row-major) |
| Attribute k | INT, top-K count (1 ≤ K ≤ realE) |
| Attribute e | INT, active expert count realE (≤ E, default E). Columns [realE, E) are padding and are excluded. |
| Output topk_idx | [N, K], INT32, ND |
| Output topk_weights | [N, K], FP16, ND (each row sums to 1 before output quantization) |

Constraints: N ≥ 1; 1 ≤ realE ≤ E ≤ 32 (`kMaxE=32` limits kernel arrays); D ≥ 1. Scalar operations do not require vector alignment.

**Why the interface uses FP16**: On path B, vector Cast reported
`not support bf16 type cast` for BF16↔FP32. C++ scalar casts could avoid that instruction,
but the final interface uses FP16 to match the regenerated test data and Chapter 08 reference.

M5 baseline: four built-in torch_npu operators in sequence, `matmul → softmax → topk → div`.

## 2. Data Flow

### 2.1 Operator-Level Data Flow Before and After Fusion

```
Unfused (four kernels, intermediates written to GM):
  GM: x ─┐
         ├─[matmul]─→ GM: scores ─→[softmax]─→ GM: gate ─→[topk]─→ GM: topk_scores ─→[div]─→ GM: weights
  GM: W ─┘                                        GM: topk_idx ──────────────────────────→ output

Fused (one scalar kernel, all intermediates in UB arrays):
  GM: x ─┐
         ├─[scalar dot]─→ UB: scoresRow ─→[scalar softmax]─→[K maximum-selection passes]─→[renorm]─→ GM: topk_idx
  GM: W ─┘   (GetValue)    (member array)                                              (SetValue)  GM: topk_weights
```

The fused kernel keeps `scores / gate_scores / topk_scores` on chip.
Their shapes are [N,E], [N,E], and [N,K]. Eliminating their GM write and read passes
also allows four kernel launches to become one.

### 2.2 Per-Core Kernel Data Flow for Row n

```
① scores[n,e] = Σ_d x[n,d] * w_gate[d,e]        e ∈ [0, realE)
   Scalar GM reads: contiguous xGlobal.GetValue(n*D+d), and wGlobal.GetValue(d*E+e) with stride E.
   Convert FP16 to FP32, accumulate in FP32, and track the row maximum for the first softmax pass.
② Softmax: v = FastExp(scores[e] - rowMax). Divide by the row sum in place to repurpose scoresRow as gate scores.
③ TopK: Repeat K times. Select with strict greater-than comparison, record the index, and mask the selected element with sentinel -1e30.
④ Renormalize: sumK = Σ_k topkVal[k]. Write each result:
   idxGlobal.SetValue(n*K+k, topkIdxArr[k])   (INT32)
   wtGlobal.SetValue(n*K+k, half(topkVal[k]/sumK))
```

Implementation notes:
- The scalar kernel omits TPipe, TQue, DataCopy, and vector instructions. Chapter 08 observed MIX crashes,
  TQue/printf issues, and compiler issues combining UB GetValue with large loops in this environment.
- FastExp uses Chapter 08's polynomial approximation over [-20, 0], within BF16 or FP16 output accuracy requirements.
- A strict `>` comparison keeps the lowest index on ties as in the reference. Test data avoid near ties;
  the comparison also allows abs(Δw) < 1e-4 for tie handling.

## 3. Tiling with Contiguous Multicore Row Blocks

### 3.1 Why Strided Partitioning Failed

Chapter 08 uses a strided loop, `for (n = blockIdx; n < N; n += blockDim)`.
**The same partitioning produced nondeterministic output errors in this operator**:

- On 910B, scalar GM accesses (`GetValue` and `SetValue`) go through L2;
  the 3510 path in `kernel_tensor_impl.h` uses `ExtractL2CacheGmAddr`.
  cache line = 64B，`kernel_utils_constants.h: CACHE_LINE_SIZE = 64`）；
- **Concurrent scalar writes to a shared 64-byte cache line can lose updates**.
  The tested hardware does not guarantee coherence for concurrent writes to that line across cores.
- Each output row uses only K*4B for idx and K*2B for wt. With strided partitioning,
  different cores write interleaved output bytes in the same lines, and some idx or wt values remain zero.
- At blockDim=1, results consistently passed; at blockDim=16 or 40, about 30–60% of elements
  were lost, with different patterns across runs. The reported failure is in writeback.
- Chapter 08 attention writes 64 half values per row, or 128 B, spanning at least two full lines.
  Its row partition gives each cache line one writer.

On 3510, `SetL2CacheHint(CACHE_MODE_DISABLE)` was ineffective because `SetValue` and
`GetValue` mask the high address bits carrying the cache mode.

### 3.2 Contiguous Blocks with 64-Byte-Aligned Boundaries

Assign **one writer per output cache line**:

```
R_align    = 64 / gcd(2K, 64)        // Row alignment making each wt block a multiple of 64 B
                                     // idx also aligns; K=2 → 16 rows, K=4 → 8, K=8 → 4
if N < R_align:  blockDim = 1, rowsPerCore = N              // One core for a short input
else:            blockDim = min(GetCoreNumAiv(), N / R_align)
                 rowsPerCore = R_align * ceil(N / (blockDim * R_align))  // Round up to balance work
                 blockDim = ceil(N / rowsPerCore)                        // Recompute the active core count
core c ∈ [0, blockDim):  n ∈ [c*rowsPerCore, (c+1)*rowsPerCore)   // The last core ends at N
```

- Boundaries are multiples of R_align, so both idx (K*4B/row) and wt (K*2B/row)
  start on 64-byte boundaries. The final block can end at unaligned N because only
  its core writes the final line.
- Round rowsPerCore up to avoid assigning all remaining rows to the last core.
  Rounding down at N=1024 and E=32 gave the final core 3.7× the rows and increased total runtime 2.7×.
- Ascend 910B3 has 40 AIV cores (`GetCoreNumAiv()`). At N=4096 and K=2, blockDim=37 and rowsPerCore=112.
- Inputs with N < R_align use one core. At that size, launch overhead dominates.

### 3.3 Tiling Data (`op_kernel/moe_router_fused_tiling.h`)

```cpp
struct MoeRouterFusedTilingData {
    uint32_t N, D, E, realE, K;   // Shapes and attributes
    uint32_t blockDim;            // Active core count
    uint32_t rowsPerCore;         // Rows per core, aligned to 64 B; the last core handles the tail
};
```

Host tiling does not require MultiCoreMatmulTiling, TopKTilingFunc, or workspace.
Declaring LibApi workspace would add a Matmul dependency and trigger MIX compilation.

## 4. Per-Core UB Budget

| Item | Size |
| -- | -- |
| scoresRow[kMaxE=32] FP32 | 128 B |
| topkVal[32] FP32 + topkIdxArr[32] INT32 | 256 B |
| Total (class member arrays) | < 0.5 KB |

This is below the 910B per-core UB capacity (192 KB) and the 32 KB stack-frame limit measured in Chapter 08.
The scalar design requires neither queue buffers nor workspace. The estimated 104 KB budget for
path A is therefore replaced by a much smaller allocation.

## 5. Estimated HBM Traffic Before and After Fusion

Let N/D/E/K denote shapes and cores = blockDim. Element sizes are FP16=2 B, FP32=4 B, and INT32=4 B.
Intermediates are scores[N,E], gate_scores[N,E], and topk_scores[N,K], using two-byte elements as in the baseline.

| Tensor | Baseline (Four Operators) | Fused (One Kernel) | Notes |
| -- | -- | -- | -- |
| Read x | N·D·2 | N·D·2 | Same |
| Read W_gate | D·E·2 (plus multicore replication) | cores·D·E·2 logical bytes. W is only a few KB; with L2 hits (192 MB cache), incremental HBM traffic is near zero. | Scalar cores reread W elementwise and rely on L2 for reuse |
| Write and read scores (softmax) | 2·N·E·2 | **0** | Retained in a UB array |
| Write and read gate (topk) | 2·N·E·2 | **0** | Reuses scoresRow in place |
| Write and read topk_scores (div) | 2·N·K·2 | **0** | Retained in topkVal |
| Write topk_idx | N·K·4 | N·K·4 | Same final output |
| Write topk_weights | N·K·2 | N·K·2 | Same final output |
| **Reported subtotal for intermediate GM traffic** | **16NE + 8NK (B)** | **0** | 100% reduction |

Reported example (N=128, D=512, E=16, K=2): approximately 34.8 KB of baseline intermediate traffic, eliminated by fusion.
Reported example (N=4096, D=2048, E=8, K=2): approximately 576 KB of baseline intermediate traffic, eliminated by fusion.

With two-byte elements and one write and one read per intermediate, the three per-tensor rows sum to `8NE + 4NK` bytes. The reported subtotal above is twice that amount.

**Measurement scope:** Fusion removes intermediate GM transfers independently of compute implementation.
In the measured scalar implementation, compute throughput dominates (§7).

## 6. Top-K Algorithm Selection

| Approach | Algorithm | Complexity per Row | Decision |
| -- | -- | -- | -- |
| A. K passes of max and mask | K linear maximum scans, each followed by sentinel masking | O(K·E), E≤32 and K≤8 | **Selected**: deterministic selection with lowest-index tie handling |
| B. High-level Ascend C TopK | Radix selection | O(E) | Evaluated in approach A. Repacking is required for inner%32==0, and this path was dropped with the Cube/Vector design. |
| C. Full sort | Comparison sort | O(E·log E) | Top-K requires selection of K elements; a complete ordering is unnecessary. |

K maximum scans implement partial selection. Fusion is feasible when the subgraph's intermediates
fit in UB and have no cross-core dependencies along the partitioned axis.
Here, intermediates use at most 0.5 KB per row, and token rows are independent.

## 7. Measured Cost of Scalar Execution

- Per row, the scalar path reads D values of x and D·E weights from GM and performs D·E scalar FMA operations.
- Chapter 08 measured effective scalar GM load latency of about 50 ns per read per core (attention at S=512, about 85 ms and 67M reads across 40 cores).
- **Measured timings** use event timing in `test/main.cpp --bench` with three warm-up runs. Parentheses report blockDim:

| Case | Shape (N·D·E·K) | Measured Fused | Four-Operator Baseline (M1) | Ratio |
| -- | -- | -- | -- | -- |
| case_16_256_8_2 | 16·256·8·2 | 0.335 ms (bd=1) | — (launch floor ~0.23 ms) | ~1.5× |
| case_128_512_16_2 | 128·512·16·2 | 2.36 ms (bd=8) | 0.226 ms | ~10× slower |
| case_1024_1024_32_4 | 1024·1024·32·4 | 105.7 ms (bd=32) | 0.263 ms | ~400× slower |
| case_4096_2048_8_2 | 4096·2048·8·2 | 60.6 ms (bd=37) | 0.310 ms | ~200× slower |

- **Speedup targets were unmet** (at least 1.5× for small N and 1.1× for large N).
  The scalar design accepted this trade-off (§0).
- Fusion removes intermediate GM traffic and three launches. Scalar
  GM read latency times the read count then dominates. Arithmetic intensity is low,
  at about one scalar operation per byte. Fusion changes the movement of data.
  Scalar, vector, and Cube pipelines determine compute throughput.
- Tests found and fixed a core load imbalance. With floor rounding and a last-core tail,
  at N=1024 and E=32 the last core had 3.7× the rows and dictated the 281 ms runtime.
  Rounding up rowsPerCore and recomputing the active core count reduced it to 105.7 ms (§3.2).
- The final M5 report will include a full A/B comparison and msprof data for aiv_vec_ratio≈0 and PipeUtilization.

## 8. Precision and Boundary Handling

| Item | Handling |
| -- | -- |
| Internal precision | FP32 dot products, softmax, TopK, and renormalization. Convert FP16 to FP32 on input and output weights back to FP16. |
| Softmax overflow | Subtract the row maximum to keep exp inputs at or below 0. FastExp clips to [-20, 0]. |
| Ties | Strict `>` retains the lowest index in the reference comparison. The comparator tolerates ties with abs(Δw)<1e-4. |
| E padding | realE identifies active experts. Exclude padded columns from softmax and TopK. |
| N tail | The last core handles remaining rows (§3.2). Loop bounds use N. |
| Output tolerances | Indices match elementwise except for tolerated ties. Weights use rtol=atol=1e-2, with measured max_abs≈7e-4. |

## 9. Project Layout

```
12_moe_fused/
├── docs/design.md                     # This document
├── data/case_<N>_<D>_<E>_<K>/         # Eight generated and ignored test cases
│   ├── meta.json                      # N/D/E(active)/E_pad/K
│   ├── x_fp16.bin / wgate_fp16.bin    # FP16 inputs
│   └── ref_topk_idx.npy / ref_topk_weights.npy  # FP32 reference
├── src/custom_op/                     # Operator project, following the Chapter 08 template
│   ├── op_host/moe_router_fused.cpp   # TilingFunc (§3.2) and FP16/INT32 registration
│   ├── op_kernel/moe_router_fused.cpp # Scalar kernel
│   ├── op_kernel/moe_router_fused_tiling.h
│   ├── test/main.cpp                  # aclnn C++ test: NPY, tie-aware comparison, and --dump
│   ├── test/run.sh                    # Deploy opp_pkg, build, and run one case
│   └── build.sh                       # CMake preset build and .run package
└── tools/
    ├── moe_ref.py                     # FP32 reference (M1)
    ├── gen_test_data.py               # Test data generator (M1)
    ├── test_moe_router.py             # Parameterized regression (M4)
    └── run_all.sh                     # Run the full regression suite
```

## 10. Acceptance Checklist

- [x] All 8 cases passed deterministically across 3 runs, including N=16, unaligned N=100/129, E=4,
      E=32/K=4, and N=4096/D=2048.
      idx matched elementwise (100%), and wt max_abs was at most 7.6e-4 versus the 1e-2 tolerance.
- [x] Single-core blockDim=1 and multicore blockDim=6–40 passed.
- [x] Chapter 08 attention_custom passed again as an environment control.
- [x] Lost multicore writes were isolated and corrected with contiguous, 64-byte-aligned blocks (§3).
- [x] UB usage below 0.5 KB (§4) and in-bounds tiling covering all N rows, with the tail on the last core.
- [x] FP16 input, FP32 computation, FP16 output, and overflow-resistant softmax (§8).
- [x] HBM traffic estimates (§5) and Top-K algorithm selection (§6).
- [ ] M5 device benchmarking and msprof comparison are in progress.
