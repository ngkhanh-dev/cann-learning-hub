# Deployment and Performance Analysis Lab: Platform Guide

## Requirements

| Component | Requirement |
|------|------|
| Processor | Huawei Ascend 910B3 (Atlas A2 series) |
| CANN SDK | 9.0.0+ (ascend-toolkit) |
| Python | 3.11 or later with NumPy and PyTorch |
| Build tools | CMake and GCC |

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
cd src/attention_op

# 3. Build and package the operator, then install to ${HOME}/vendors/customize
bash scripts/build_ops.sh

# 4. Set the custom OPP path and configure LD_LIBRARY_PATH automatically
source scripts/env_custom_opp.sh

# 5. Build the runner
bash scripts/build_runner.sh

# 6. Generate test cases for 512, 1024, 2048, and 4096
python3 scripts/gen_data.py

# 7. Run the benchmark for correctness and timing
aclnn_runner/build/main_attention_benchmark data 512 64
```

## Expected Output

```
[Attention] seq_len=512 dim=64 time=85.0 ms (0.4 GFLOPS)
  maxAbsErr=0.000061 maxRelErr=5.044118
  result: PASS
```

Measurements for different seq_len values using 40 AIV cores:

| seq_len | 512 | 1024 | 2048 | 4096 |
|---------|-----|------|------|------|
| Duration (ms) | 85 | 355 | 1386 | 5506 |

## Profiling and Complexity Analysis

```bash
# Collect msProf data on-device for length 512 (about 1–2 minutes)
bash scripts/run_profiling.sh 512 --output prof
# Reports are in prof/prof_512/OPPROF_*/; inspect OpBasicInfo.csv and PipeUtilization.csv

# Enable instrumentation for msSanitizer memory checking
mssanitizer -t memcheck aclnn_runner/build/main_attention_benchmark data 512 64 1 1
```

## Platform Details

| Item | 910B3 (Atlas A2) |
|------|-------------------|
| AI Core (AIV) count | 40 |
| UB capacity | ~192 KB per core (GetCoreMemSize reported 196352 B) |
| TARGET value | ascend910b |
| Multicore partitioning | Independent rows: `row = blockIdx; row < S; row += blockDim`, blockDim=40 |
| Lab limits | seq_len ≤ 4096, dim ≤ 64 (32 KB kernel stack-frame limit) |

## Troubleshooting

### 1. `stack frame size (33312) exceeds limit (32768)`

**Cause**: Local or member arrays in the kernel exceed the AIV stack-frame limit.

**Resolution**: Reduce array sizes. For example, with seq_len capped at 4096, scoresRow occupies 4096 × 4 B = 16 KB.
Reuse arrays where possible. Apply softmax in place to turn scoresRow into P.

### 2. `Get regInfo failed, socVersion does not support opType`

**Cause**: The msOpGen `-c` option does not match the target SoC.

**Resolution**: Identify the model with `npu-smi info`. Use `-c ai_core-ascend910b` for 910B3.

### 3. msProf Reports `aiv_vec_ratio` of 0

**Cause**: The reference kernel is scalar. It uses scalar GM accesses and ordinary UB arrays, so it issues no vector instructions.
Scalar GM access latency is the bottleneck to investigate.

**Resolution**: Analyze `aiv_time` in `PipeUtilization.csv` alongside `Task Duration`.
See the 08.03 exercise for vectorization.

### 4. The Build Environment Cannot Find msopgen, msprof, or mssanitizer

**Cause**: The CANN environment is inactive or the installed package omits those tools.

**Resolution**: Run `source $ASCEND_HOME_PATH/set_env.sh` and verify the tools:
`ls $ASCEND_HOME_PATH/bin/ | grep -E "msopgen|msprof|msdebug|mssanitizer"`。

## Implementation Notes

1. Install the operator package to `${HOME}/vendors/customize` with user privileges.
2. The lab uses the scalar multicore pattern from Chapter 02 StackExprOps to avoid advanced combinations that are unreliable in this environment,
   including MIX tasks and combinations of TQue or UB GetValue with large loops.
3. msDebug requires the driver debug channel (`--full` / `/proc/debug_switch`), which may be unavailable in the cloud environment.
   If unavailable, review the commands and supported operations.
4. The measurements illustrate O(S²) scaling: doubling seq_len produces roughly 4× the runtime, and a single run at 4096 takes about 5–6 seconds.
