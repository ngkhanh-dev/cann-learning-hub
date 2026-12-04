# Lab 12. Fused MoE Operator Platform Guide

## Requirements

| Component | Requirement |
|------|------|
| Processor | Huawei Ascend 910B3 (Atlas A2 series) |
| CANN SDK | 9.0.0+ (ascend-toolkit) |
| Python | 3.11 or later with NumPy, PyTorch, and torch_npu. Only baseline timing requires torch_npu. |
| Build tools | CMake 3.19 or later and GCC |

## Identify the Target Platform

```bash
# Check the NPU model
npu-smi info

# Verify the CANN environment
source $ASCEND_HOME_PATH/set_env.sh
```

| NPU Model | TARGET Value | SoC Version |
|----------|-----------|----------|
| Ascend910B3 (Atlas A2) | `ascend910b` | ascend910b |

## Running the Lab

```bash
# 1. Load the CANN environment
source $ASCEND_HOME_PATH/set_env.sh

# 2. Enter the lab directory
cd 12_moe_fused

# 3. Generate 8 boundary cases with fixed seed=42 (repeatable generation)
python3 tools/gen_test_data.py

# 4. Build the operator package (about 2–3 minutes)
cd src/custom_op && bash build.sh && cd ../..

# 5. Verify one case, e.g. case_128_512_16_2
bash src/custom_op/test/run.sh data/case_128_512_16_2

# 6. Run the regression suite for all 8 cases
bash tools/run_all.sh

# 7. Measure with events using --bench followed by the iteration count
bash src/custom_op/test/run.sh data/case_128_512_16_2 --bench 100
```

`test/run.sh` deploys the operator package to `build_out/opp_pkg` (used as `ASCEND_CUSTOM_OPP_PATH`),
builds the aclnn test program, runs the test, and reports comparisons. Deployment uses user privileges.

## Expected Output

Single case (case_128_512_16_2):

```text
[tiling] moe_router_fused N=128 D=512 E=16 realE=16 K=2 blockDim=8 rowsPerCore=16
[case] N=128 D=512 E=16 K=2
[idx ] match=256/256 tie_diff=0 real_diff=0
[wt  ] max_abs=6.066561e-04 max_rel=1.816886e-03 fail=0/256
PASS
```

Regression (`tools/run_all.sh`): 8/8 PASS. idx matches elementwise. The error in wt is on the scale of
FP16 quantization, with measured max_abs ≤ 7.6e-4 against a 1e-2 tolerance.

Scalar fused performance on 910B3 with 40 AIV cores:

| Case (N·D·E·K) | blockDim | Measured Fused Runtime | Four-Operator Baseline | Notes |
| -- | -- | -- | -- | -- |
| 16·256·8·2 | 1 | ~0.34 ms | — (launch floor ~0.23 ms) | Launch-bound at small N |
| 128·512·16·2 | 8 | ~2.4 ms | 0.226 ms | Dominated by scalar load latency |
| 1024·1024·32·4 | 32 | ~106 ms | 0.263 ms | Compute-intensive |
| 4096·2048·8·2 | 37 | ~61 ms | 0.310 ms | Compute-intensive |

As shown in Step 7 of 12.02, fusion removes intermediate GM transfers and reduces four launches to one.
Scalar computation throughput then limits performance, despite the reduced memory traffic.

## Platform Details

| Item | 910B3 (Atlas A2) |
|------|-------------------|
| AI Core (AIV) count | 40 |
| UB capacity | ~192 KB per core (this operator uses < 0.5 KB) |
| L2 cache line | 64B（`kernel_utils_constants.h: CACHE_LINE_SIZE = 64`） |
| TARGET value | ascend910b |
| Multicore partitioning | Contiguous blocks: `[c*rowsPerCore, (c+1)*rowsPerCore)`, with the last core handling the tail |

## Troubleshooting

### 1. Why Are Some Multicore Output Elements Randomly Zero While Single-Core Results Pass?

**Cause**: Scalar GM writes in `SetValue` go through L2. Concurrent writes by multiple cores to the same 64-byte cache line
can lose updates nondeterministically because writes are not coherent between cores. With strided row partitioning
(`n = coreId; n += blockDim`), adjacent rows interleave their output bytes across cores.
This can make several cores write to the same line.

**Resolution**: The host TilingFunc splits rows into contiguous blocks and aligns boundaries to 64 bytes with
`R_align = 64/gcd(2K,64)` rows, giving each cache line one writer.
Round up rowsPerCore for balanced partitions. See `docs/design.md`, Section 3.

### 2. Why Does the Lab Use Scalar Code?

On 910B with CANN 9.0.0 the authors observed toolchain issues involving
BF16 vector Cast, SyncAll selecting MIX mode, reduction instructions, and code generation for loops that mix scalar loads with vector instructions.
The chapter uses the same scalar approach as Chapter 8 to focus on the data layout required for fusion.
The advanced exercise in 12.03 discusses vectorization trade-offs.

### 3. Does `SetL2CacheHint(CACHE_MODE_DISABLE)` Resolve Multicore Write Conflicts?

On 3510 (910B), `SetValue` and `GetValue` mask the high address bits that carry the
cache mode, and the hint was ineffective in testing. Use cache-line-aligned partitions to avoid shared writes.

### 4. Why Are msopgen or msprof Missing?

**Cause**: The CANN environment has not been loaded.

**Resolution**: Run `source $ASCEND_HOME_PATH/set_env.sh`, then verify:
`ls $ASCEND_HOME_PATH/bin/ | grep -E "msopgen|msprof|mssanitizer"`。

## Implementation Notes

1. `test/run.sh` deploys the operator package automatically through `ASCEND_CUSTOM_OPP_PATH`.
   It uses a user-writable location.
2. Recreate `data/` (about 59 MB) with `tools/gen_test_data.py`. The generated test data are excluded from Git.
3. `test/main.cpp` supports `--dump <prefix>` to export kernel outputs for offline comparison and
   `--bench <iters>` for event-based timing.
