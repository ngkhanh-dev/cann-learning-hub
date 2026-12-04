# Ascend C FP32 CSR SpMV

This project contains an Ascend C FP32 SpMV device implementation and labeled mixed-precision host prototypes. Interpret the device and host measurements separately.

## Device Execution Path

`AscendCSpmvBackend` executes these steps:

```text
aclInit / aclrtSetDevice / aclrtCreateStream
  → aclrtcCreateProg(kernels/spmv_fp32_kernel.cpp)
  → aclrtcCompileProg
  → aclrtcGetBinDataSize / aclrtcGetBinData
  → aclrtBinaryLoadFromData
  → aclrtBinaryGetFunction
  → aclrtMalloc(CSR, x, y)
  → aclrtMemcpy(H2D)
  → aclrtLaunchKernelWithConfig
  → aclrtSynchronizeStream
  → aclrtMemcpy(D2H)
  → CPU reference error
```

The kernel partitions work by row so that each AI Core writes to a distinct `y[row]` location. The baseline uses FP32 CSR values, FP32 inputs, and FP32 accumulation. It uses the `dav-2201` target (Ascend 910B3), as in the course's other RTC examples.

The FP16, BF16, and persistent variants continue to run in host-side C++ and OpenMP loops. Their types and CSV fields use `HostPrototype*` and `host_prototype_*`, respectively. Use their results to study data layouts and algorithms and report them only as host measurements.

## Building and Running on the Device

```bash
source "${ASCEND_HOME:?Set ASCEND_HOME to the CANN Toolkit root directory}/set_env.sh"
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DSPMV_REAL_ASCENDC=ON
cmake --build build -j
./build/bin/spmv_benchmark --matrix U1 --warmup 3 --repeat 10 \
  --results-dir results/current --csv results/current/spmv_benchmark.csv
```

`SPMV_REAL_ASCENDC=ON` is the default device mode. CMake fails if it cannot find `acl/acl.h`, `libascendcl`, or `libacl_rtc`. Use the following host configuration only for local syntax checks:

```bash
cmake -S . -B build-host -DSPMV_REAL_ASCENDC=OFF
```

This configuration produces host prototype results.

## Required Run Data

For a device run, record `Actual Backend=Ascend C RTC` in the log (`actual_backend=ascend_c` in CSV), the device ID, matrix dimensions, host-to-device transfer time (`ascendc_transfer_in_ms`), kernel launch-to-completion time including synchronization (`ascendc_launch_to_complete_ms`), device-to-host transfer time (`ascendc_transfer_out_ms`), error relative to the CPU reference, and the exit code. The FP32 relative error tolerance is `1e-6`. The historical CSV files document fields from the earlier host simulation. Generate device results using the commands above.

The Ascend 950 SIMT template requires separate validation on Ascend 950.
