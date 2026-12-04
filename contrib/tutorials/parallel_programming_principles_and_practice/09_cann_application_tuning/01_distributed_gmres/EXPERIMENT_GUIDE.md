# Distributed GMRES: Controlled Tuning Lab Guide

## 1. Backend and Objective

The device-resident GMRES path runs SpMV, Dot, Norm, AXPY, Scale, and residual updates in Ascend C RTC kernels. HCCL reduces device results directly. The host handles small Hessenberg and Givens scalars and final validation. Keep matrix, restart, tolerance, rank count, and devices fixed while measuring compute, HCCL, transfers, synchronization, and solve time. Change one tuning variable at a time.

## 2. Build, Baseline, and msprof

```bash
cd src/dis_gmres
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DDIS_GMRES_FORCE_STUB=OFF
cmake --build build -j
./build/bin/dis_gmres --matrix U2 --rank 0 --world-size 1 --device 0 \
  --warmup 0 --repeat 5 --restart 30 --max-iterations 300 --tolerance 1e-6

msprof --application="./build/bin/dis_gmres --matrix U2 --rank 0 --world-size 1 --device 0 --warmup 0 --repeat 5 --restart 30 --max-iterations 300 --tolerance 1e-6" \
  --output=./profiling/baseline --runtime-api=on --task-time=on
msprof --export=on --output=./profiling/baseline
```

For multi-rank profiling, use `msprof --application=...` to start each rank with the project rank table. First verify communication without profiling. If export options vary across CANN versions, use the equivalent options from `msprof --help` and preserve application arguments.

## 3. Analysis, Controlled Tuning, and Validation

Match Summary and Timeline data to the program's timing fields for SpMV, Dot, AXPY, Communication, and Synchronization. Select the dominant stage and vary only one option, for example `--partition rows|nnz`, `--no-openmp`, or `--unfused-vector-ops`. The `cgs` path is currently disabled and can be used to verify capability reporting. Repeat the same profile after tuning.

| Metric | Before | After | Improvement |
|---|---:|---:|---:|
| Total time | | | |
| SpMV | | | |
| Dot | | | |
| AXPY | | | |
| Communication | | | |
| Residual/error | | | |
| Speedup | 1.00 | | |

Both runs must satisfy `residual <= 1e-6` with identical iteration settings. Use timeline evidence to explain the bottleneck and why other stages were kept fixed.

## 4. Verification on Ascend Hardware

```bash
source "${ASCEND_HOME:?Set ASCEND_HOME to the CANN Toolkit root directory}/set_env.sh"
cd contrib/tutorials/parallel_programming_principles_and_practice/09_cann_application_tuning/01_distributed_gmres/src/dis_gmres
DIS_GMRES_REQUIRE_REAL=1 bash scripts/build.sh

# Single rank: correctness and baseline
bash scripts/run.sh --npus 1 --matrix U1 --orthogonalization mgs \
  --warmup 0 --repeat 3 --restart 30 --max-iterations 300 --tolerance 1e-6

# Multiple ranks: use a rank table with the actual HCCN IP addresses
RANK_TABLE_FILE=/path/to/rank_table_4p.json \
  bash scripts/run.sh --npus 4 --matrix U2 --orthogonalization mgs \
  --warmup 0 --repeat 3 --restart 30 --max-iterations 300 --tolerance 1e-6

# Profile
rm -rf profiling/u2_device_baseline
msprof --application="./build/bin/dis_gmres --matrix U2 --rank 0 --world-size 1 --device 0 --orthogonalization mgs --warmup 0 --repeat 3" \
  --output=profiling/u2_device_baseline --runtime-api=on --task-time=on
msprof --export=on --output=profiling/u2_device_baseline
```

Record `compute backend = Ascend C RTC Device GMRES`, target device, iterations, residual, SpMV/Dot/AXPY/Norm, HCCL, transfer and synchronization times, and exit code. Multi-rank host staging handles final output and scalar control. Global vectors use device placement and HCCL AllReduce.
