# Ascend C FP32 SpMV and Mixed-Precision Host Prototypes Lab Guide

## 1. Implementation Scope

The FP32 Ascend C RTC device path uses `AscendCSpmvBackend`. It allocates CSR, x, and y with `aclrtMalloc` and performs H2D and D2H transfers with `aclrtMemcpy`. The RTC flow is `aclrtcCreateProg` → `aclrtcCompileProg` → `aclrtcGetBinDataSize`/`aclrtcGetBinData` → `aclrtBinaryLoadFromData` → `aclrtBinaryGetFunction` → `aclrtLaunchKernelWithConfig` → `aclrtSynchronizeStream`. The FP16, BF16, and persistent C++ loops are labeled **Host Prototype** and produce host measurements.

The comparison covers the CPU reference, host prototypes, and Ascend C FP32 device baseline. Mark a row as NPU only when `Actual Backend=Ascend C RTC` appears in the log (`actual_backend=ascend_c` in CSV) and device setup, H2D, kernel launch and synchronization, and D2H all succeed. `ascendc_launch_to_complete_ms` measures host submission through stream completion.

## 2. Build and Verify the Supported Paths

```bash
cd src/ascend_spmv
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DSPMV_REAL_ASCENDC=ON
cmake --build build -j
./build/bin/spmv_benchmark --warmup 1 --repeat 10 \
  --results-dir results/current --csv results/current/spmv_benchmark.csv
```

Compare each path with `spmv_csr_reference` and record the relative error. Apply the `1e-6` FP32 tolerance to FP32 results and use the course's separate thresholds for BF16 and FP16.

## 3. Evidence for the Ascend C Device Path

```text
Host CSR/x → Device allocation → H2D → Ascend C kernel launch
         → CSR row processing / Vector API → device synchronization → D2H
         → CPU reference verification
```

Treat 950 SIMT as a design template until the target hardware logs and toolchain evidence are available. Provide API calls, build artifacts, and execution logs for each step in the report.

| Path | Actual backend | Error | Time (ms) | Device evidence | Conclusion |
|---|---|---:|---:|---|---|
| CPU reference | CPU | 0 | | N/A | reference |
| baseline prototype | Host CPU | | | none | algorithm prototype |
| optimized prototype | Host CPU | | | none | algorithm prototype |

Exercise: Diagram the resource lifecycle and RTC calls in `AscendCSpmvBackend`, and identify the FP16, BF16, and persistent host prototypes. See the solutions in `answer/`.
