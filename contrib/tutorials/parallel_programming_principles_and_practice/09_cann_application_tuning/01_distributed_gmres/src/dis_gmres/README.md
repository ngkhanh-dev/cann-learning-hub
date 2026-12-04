# Dis-GMRES: Tuning Distributed GMRES with CANN and HCCL

This project extends restarted GMRES to a multi-rank Ascend solver. Each rank owns a contiguous CSR row partition. CSR, solution, residual, and Arnoldi basis buffers remain on-device during a solve. Ascend C RTC kernels in `kernels/gmres_ops.cpp` execute SpMV, Dot, Norm, AXPY, Scale, and residual updates. HCCL reduces cross-rank scalars directly from device buffers.

> The device build requires ACL, HCCL, and `acl_rtc`. Use `DIS_GMRES_FORCE_STUB=ON` for single-rank CPU unit tests without CANN. On the device path, the host handles only small Hessenberg and Givens operations and final verification.

## Project Layout

```text
Dis-GMRES/
├── CMakeLists.txt
├── include/                  # CSR, GMRES, HCCL, and profiling interfaces
├── src/
│   ├── csr_matrix.cpp        # Ascend-GMRES-compatible CSR1 I/O and generation
│   ├── npu_compute.cpp       # ACL RTC, persistent DeviceVector, and launches
│   ├── npu_gmres.cpp         # Device-resident Arnoldi and GMRES
│   ├── spmv.cpp              # Host stub and correctness backend
│   ├── hccl_comm.cpp         # ACL runtime, HCCL, and persistent device buffers
│   ├── gmres.cpp             # Distributed restarted GMRES
│   └── main.cpp              # Benchmark, correctness, and CSV output
├── tools/matrix_generator.cpp
├── scripts/
│   ├── build.sh
│   ├── run.sh
│   ├── run_scaling.sh
│   └── generate_rank_table.py
├── tests/test_core.cpp
├── matrices/                # CSR1 cache, with large files excluded from Git
├── results/                 # CSV output and rank logs
└── docs/experiment_guide.md
```

## Algorithm and Optimizations

### Distributed Data Flow

```text
local Device v --Device placement + HCCL AllReduce--> global Device v
                                  |
Device CSR rows ------------Ascend C SpMV----------> local Device w
                                                    |
Ascend C dot/norm (Device scalar) --HCCL AllReduce--+
                                                    |
                              Ascend C AXPY/Scale / x update
```

- `--partition rows`: Split by equal row count to establish an imbalance baseline.
- `--partition nnz`: Split by cumulative nonzeros in CSR `row_ptr`. This is the default for long-tailed matrices.
- `--orthogonalization mgs`: Modified Gram–Schmidt with multiple scalar AllReduce calls per iteration.
- `--orthogonalization cgs`: Communication-avoiding classical Gram–Schmidt is a design target. The device implementation explicitly reports `Device CGS multi-dot kernel is not enabled` and exits without CPU fallback. Probe support and require correctness before including it in comparisons.
- Reuse CSR partitions, Arnoldi buffers, and HCCL device buffers. Matrix generation or loading, partitioning, and communicator setup occur once outside repeat. Each solve rebuilds NpuCompute, RTC state, and device vectors. `--warmup N` performs and discards N extra complete solver invocations.
- Each process owns one NPU and one ACL stream. Explicit synchronization after HCCL calls provides a baseline for asynchronous or two-stream experiments.
- `world_size=1` (`--npus 1`) takes a fast path. `gather_spmv` runs local SpMV directly, and Dot and Norm read local device scalars. It skips identity AllReduce, global-vector assembly, and associated buffers. The numerical workflow is preserved. Multi-device runs retain explicit HCCL and the existing synchronization boundaries.

## Data Compatibility

Sizes, seeds, matrix types, and GMRES defaults match the local `Ascend-GMRES` project:

| Matrix | rows | cols | Initial Target nnz | Structure |
|---|---:|---:|---:|---|
| U1 | 100,000 | 100,000 | 1,000,000 | Uniform |
| U2 | 1,000,000 | 1,000,000 | 10,000,000 | Uniform |
| L1 | 100,000 | 100,000 | 1,000,000 | Long-tail |
| L2 | 1,000,000 | 1,000,000 | 10,000,000 | Long-tail |
| B1 | 100,000 | 100,000 | 1,000,000 | Block structured |
| B2 | 1,000,000 | 1,000,000 | 10,000,000 | Block structured |

`make_gmres_ready_matrix` inserts or rewrites diagonal entries to ensure strict diagonal dominance. Final nnz may exceed the original targets. The binary layout matches the reference project:

```text
magic "CSR1"
int32 rows, int32 cols, int64 nnz
int32 row_ptr[rows+1]
int32 col_idx[nnz]
float values[nnz]
```

Defaults are `restart=30`, `max_iterations=10000`, and `tolerance=1e-6`. The explicit stopping condition is `||b-Ax||₂ / ||b||₂ <= 1e-6`. Place reference-generated `.csrbin` files in `matrices/` to reuse them directly.

## Local Development and Basic Validation

On macOS or a system without CANN, build the host stub. It permits only `world-size=1` to keep results without communication distinct from HCCL:

```bash
cd src/dis_gmres
DIS_GMRES_STUB=1 bash scripts/build.sh
bash scripts/run.sh --npus 1 --matrix U1 --warmup 0 --repeat 1 --no-openmp
```

The build script runs `ctest`. To check formatting and scripts:

```bash
cmake --build build --parallel
ctest --test-dir build --output-on-failure
bash -n scripts/build.sh scripts/run.sh scripts/run_scaling.sh
python3 -m py_compile scripts/generate_rank_table.py
```

## Output and Correctness

Every rank prints a summary (`[rank r] observed global residual / local solution relative error / local total / local SpMV / local HCCL comm / local AllReduce calls`). Rank 0 also prints a critical-path summary. `last_result.residual` is the same global convergence residual on all ranks. The local solution error compares the rank's partition with the true solution. The communicator aggregates `total_ms` and each stage through `HcclAllReduce(MAX)`. Use that critical-path wall time for speedup. SUM/world_size gives mean rank time. AllReduce and AllGather counts use the maximum per-rank count as the logical number of calls per solve.

Rank 0 reports the following fields. Timings use MAX aggregation; counts use the largest per-rank count:

- `SpMV / Dot / AXPY / Norm / Givens`: Local computation.
- `HCCL communication`: Time from collective submission through stream completion.
- `ACL transfer`: Host-to-device and device-to-host copies.
- `kernel launch`: Host submission overhead for Ascend C RTC kernels. Use the `msprof` timeline for device execution time.
- `synchronization`: Wait time in `aclrtSynchronizeStream`.
- `AllReduce / AllGather calls`: Separate counts. The device path combines device placement and AllReduce to form the global vector and reports 0 AllGather calls.

Results are written to `results/dis_gmres.csv`; rank logs go to `results/rank_<rank>.log`. A valid run meets all conditions below:

```text
backend = ACL + HCCL          # Remote multi-device run
converged = yes
residual <= 1e-6
solution relative error < 1e-3
All ranks exit with code 0
```

## Performance Experiments

Establish a baseline and vary one factor at a time:

```bash
# MGS communication baseline
bash scripts/run.sh --npus 4 --matrix U2 --orthogonalization mgs --warmup 0 --repeat 10

# Device MGS baseline (the current CGS path exits without CPU fallback)
bash scripts/run.sh --npus 4 --matrix U2 --orthogonalization mgs --warmup 0 --repeat 10

# Compare equal row counts with nnz balancing; L2 shows the largest difference
bash scripts/run.sh --npus 4 --matrix L2 --partition rows --warmup 0 --repeat 10
bash scripts/run.sh --npus 4 --matrix L2 --partition nnz --warmup 0 --repeat 10

# 1/2/4/8 scaling
NPU_LIST=1,2,4,8 MATRIX=U2 WARMUP=0 REPEAT=10 bash scripts/run_scaling.sh
```

Run all matrices at 2, 4, and 8 devices and generate CSV and Markdown tables:

```bash
# Prepare a matching rank_table_2p/4p/8p.json for each communicator size
RANK_TABLE_DIR=/path/to/rank-tables \
WARMUP=0 REPEAT=10 \
bash scripts/run_full_scaling.sh
```

The default sweep covers `U1,U2,L1,L2,B1,B2` at `2,4,8` devices, for 18 configurations. Results:

```text
results/dis_gmres_scaling.csv
results/dis_gmres_scaling.md
results/dis_gmres_scaling_logs/<matrix>_<npus>p.log
```

On one node, omit the table to use the root-info fallback in `run.sh` for 2, 4, or 8 devices:

```bash
WARMUP=0 REPEAT=10 bash scripts/run_full_scaling.sh
```

Generate one table for each communicator size. Use separate JSON files for 2, 4, and 8 devices:

```bash
python3 scripts/generate_rank_table.py --server-ip <server-ip> \
  --device-id 0 1 --device-ip <ip0> <ip1> --output rank_tables/rank_table_2p.json
python3 scripts/generate_rank_table.py --server-ip <server-ip> \
  --device-id 0 1 2 3 --device-ip <ip0> <ip1> <ip2> <ip3> \
  --output rank_tables/rank_table_4p.json
python3 scripts/generate_rank_table.py --server-ip <server-ip> \
  --device-id 0 1 2 3 4 5 6 7 --device-ip <ip0> <ip1> <ip2> <ip3> <ip4> <ip5> <ip6> <ip7> \
  --output rank_tables/rank_table_8p.json
```

The script parses each rank 0 log for rows, cols, nnz, iterations, residual, single-device baseline, distributed total, SpMV, HCCL, ACL transfer, synchronization, call counts, error, and status. The baseline comes from the parsed 1-rank `RESULT_TOTAL_MS` per matrix. A `status=pass` result requires valid baseline, distributed time, residual, backend, and solution error fields. Missing or malformed fields mark the row as `fail` and cause a nonzero exit. Test parsing without hardware with `bash scripts/run_full_scaling.sh --selfcheck`.

## Historical Ascend 910B Results: Host Compute with HCCL

The original project recorded these results. New measurements depend on hardware, software, and run settings.

The historical path used C++ reference computation, OpenMP, and communication-avoiding CGS. The current device-resident implementation uses Ascend C RTC and device AllReduce. The sweep covered six matrices (U1/U2/L1/L2/B1/B2) at 2, 4, and 8 devices, totaling 18 configurations, with one shared baseline per matrix. It used 16 CPU helper threads per rank, `DIS_GMRES_OMP_MIN_ELEMENTS=262144`, fused vector operations, and communication-avoiding CGS. All results recorded `backend=ACL + HCCL` and `status=pass`. Times are in ms, and Speedup is `Single baseline / Distributed total`. The historical distributed total was the mean rank time. The current implementation reports the MAX critical-path wall time.

| Matrix | NPU | Threads/rank | Single baseline | Distributed total | HCCL communication | SpMV | Speedup | Error | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| U1 | 2 | 16 | 19.129057 | 19.538063 | 8.906129 | 2.215168 | 0.979066x | 3.620848e-07 | pass |
| U1 | 4 | 16 | 19.129057 | 16.292006 | 8.808275 | 1.587339 | 1.174138x | 3.620859e-07 | pass |
| U1 | 8 | 16 | 19.129057 | 21.390001 | 13.790679 | 3.600613 | 0.894299x | 3.621108e-07 | pass |
| U2 | 2 | 16 | 233.990051 | 154.624176 | 20.760078 | 64.896622 | 1.513282x | 3.645335e-07 | pass |
| U2 | 4 | 16 | 233.990051 | 143.348724 | 33.566620 | 35.184116 | 1.632313x | 3.636084e-07 | pass |
| U2 | 8 | 16 | 233.990051 | 126.988274 | 43.687115 | 26.551434 | 1.842611x | 3.636169e-07 | pass |
| L1 | 2 | 16 | 136.957077 | 112.483116 | 37.229870 | 11.265843 | 1.217579x | 7.182257e-07 | pass |
| L1 | 4 | 16 | 136.957077 | 91.816193 | 42.587967 | 9.391436 | 1.491644x | 7.243675e-07 | pass |
| L1 | 8 | 16 | 136.957077 | 117.064957 | 76.069054 | 17.276428 | 1.169924x | 7.364425e-07 | pass |
| L2 | 2 | 16 | 1125.075195 | 662.428467 | 80.596817 | 247.254944 | 1.698410x | 8.461028e-07 | pass |
| L2 | 4 | 16 | 1125.075195 | 589.755676 | 97.935974 | 110.216820 | 1.907697x | 8.572833e-07 | pass |
| L2 | 8 | 16 | 1125.075195 | 514.265991 | 164.219788 | 79.827782 | 2.187730x | 8.348097e-07 | pass |
| B1 | 2 | 16 | 50.121986 | 45.301388 | 19.529480 | 3.481659 | 1.106412x | 2.680080e-07 | pass |
| B1 | 4 | 16 | 50.121986 | 35.103085 | 19.521671 | 1.685282 | 1.427851x | 2.668504e-07 | pass |
| B1 | 8 | 16 | 50.121986 | 51.526711 | 37.715828 | 4.155228 | 0.972738x | 2.733200e-07 | pass |
| B2 | 2 | 16 | 345.893982 | 281.466400 | 37.651932 | 38.619873 | 1.228900x | 2.670109e-07 | pass |
| B2 | 4 | 16 | 345.893982 | 242.054367 | 63.657917 | 17.552639 | 1.428993x | 2.740948e-07 | pass |
| B2 | 8 | 16 | 345.893982 | 199.688873 | 90.198616 | 8.945267 | 1.732165x | 2.669805e-07 | pass |

### Correctness

All 18 historical configurations passed. Explicit relative residuals were `3.58e-7` to `6.71e-7`, below `1e-6`. Solution errors were `2.67e-7` to `8.57e-7`. U matrices took six iterations, B matrices 12, and L matrices 24. Iteration counts stayed consistent across 2, 4, and 8 devices with CSR partitioning, collectives, and fused orthogonalization.

### Best Configurations and Speedup

| Matrix | Best NPU Count | Single baseline | Best Distributed | Speedup | Time Reduction | Parallel Efficiency |
|---|---:|---:|---:|---:|---:|---:|
| U1 | 4 | 19.129 | 16.292 | 1.174x | 14.8% | 29.4% |
| U2 | 8 | 233.990 | 126.988 | 1.843x | 45.7% | 23.0% |
| L1 | 4 | 136.957 | 91.816 | 1.492x | 33.0% | 37.3% |
| L2 | 8 | 1125.075 | 514.266 | **2.188x** | **54.3%** | 27.3% |
| B1 | 4 | 50.122 | 35.103 | 1.428x | 30.0% | 35.7% |
| B2 | 8 | 345.894 | 199.689 | 1.732x | 42.3% | 21.7% |

15 of 18 configurations exceeded `1x`. L2 achieved `2.188x` on eight devices; U2 and B2 achieved `1.843x` and `1.732x`, respectively. Small matrices peaked on four devices: U1 `1.174x`, L1 `1.492x`, and B1 `1.428x`. The best configuration depends on the computation available to amortize collective latency.

### Compute and Communication Scaling

- U2 improved from two to four to eight devices. SpMV fell from `64.897` to `26.551 ms`; HCCL rose from `20.760` to `43.687 ms`. Compute savings outweighed the increase, so eight devices performed best.
- L2 SpMV fell from `247.255` to `79.828 ms`. Despite HCCL taking `164.220 ms` on eight devices, the complete solve fell from `1125.075` to `514.266 ms`, the largest speedup in the sweep.
- B2 SpMV fell from `38.620` to `8.945 ms`, while eight-device HCCL rose to `90.199 ms`. The measured `1.732x` speedup could become communication-bound at higher counts.
- U1, L1, and B1 regressed at eight devices. U1 and B1 reached only `0.894x` and `0.973x`. L1 fell from `1.492x` at four to `1.170x` at eight. HCCL took `13.791/76.069/37.716 ms`, respectively, offsetting further compute savings.
- ACL transfer did not scale proportionally to local SpMV: U2 `13.009--21.125 ms`, L2 about `68.495--69.842 ms`, and B2 `27.565--46.003 ms`. Those transfers staged data between host reference compute and HCCL device buffers. The current solver keeps CSR, `x`, and `y` on-device during a solve.

`synchronization_ms` overlaps with `hccl_ms` in this breakdown. At eight devices, synchronization was `19.275/78.498/46.327 ms` for U2/L2/B2, pointing to collective critical paths and uneven arrival times as tuning targets.

### Optimizations in the Historical Version

1. **Thread count and scheduling**. Cap each rank at 16 OpenMP threads and scale down for available host CPUs. Set `OMP_WAIT_POLICY=PASSIVE`, `GOMP_SPINCOUNT=0`, and `KMP_BLOCKTIME=0` to prevent busy-waiting during HCCL synchronization.
2. **Fused vector operations**. Share a parallel region across the CGS local Dot products. Fuse orthogonalization AXPY and final solution updates to reduce memory passes and team launches.
3. **Parallelization threshold**. Run vectors shorter than `262144` serially to avoid parallel launch overhead.
4. **Collective reduction**. Start with `r=b` for a zero initial guess, skipping one zero-vector SpMV, one AllGather, and one Norm AllReduce. Reuse `||b||` in explicit residual checks. U matrices dropped from 16 AllReduce and 8 AllGather calls to 14/7, with L at 52/27 and B at 26/13.
5. **Buffer reuse**. Persist the AllGather host buffers, global input workspace, and Arnoldi basis buffers.
6. **Baseline consistency**. Share one single-rank baseline per matrix across 2, 4, and 8 devices to avoid speedup distortion from baseline jitter.

### Before and After Tuning

Compare distributed total at fixed device count to avoid historical baseline variation:

| Matrix | NPU | Distributed Before | Distributed After | End-to-End Reduction |
|---|---:|---:|---:|---:|
| U1 | 4 | 697.988 | 16.292 | 42.84x |
| U2 | 8 | 1646.913 | 126.988 | 12.97x |
| L1 | 4 | 18508.430 | 91.816 | 201.58x |
| L2 | 8 | 18574.357 | 514.266 | 36.12x |
| B1 | 4 | 4290.529 | 35.103 | 122.22x |
| B2 | 8 | 6989.999 | 199.689 | 35.00x |

The gains came from reducing OpenMP oversubscription, parallel-region overhead for short operations, and scheduling differences before ranks entered HCCL. The tuned historical implementation reached 1.73×–2.19× for large matrices on eight devices and 1.17×–1.49× for small matrices on four. Previously all configurations were slower than the single-device baseline.

These are end-to-end results for the historical configuration. Its `SpMV/Dot/AXPY/Norm` ran in the C++ reference backend while ACL/HCCL used the device. The current implementation runs local computation on-device through `gmres_spmv/gmres_dot/gmres_axpy/gmres_scale/gmres_sub` in `kernels/gmres_ops.cpp`, compiled, loaded, and launched by `npu_compute.cpp`. CSR, `x`, and `y` stay on-device during a solve.

## Appendix: Historical Ascend 910B Baseline Before Tuning

The remote Ascend 910B `dis_gmres_scaling.csv` predates the second round of tuning. All 18 configurations reported `backend=ACL + HCCL` and `status=pass`. Times are in ms, and Speedup is `Single baseline / Distributed total`.

| Matrix | NPU | Iter | Single baseline | Distributed total | Speedup | SpMV | HCCL communication | ACL transfer | Solution error |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| U1 | 2 | 6 | 63.175 | 1441.713 | 0.044x | 89.187 | 169.878 | 62.531 | 3.62e-7 |
| U1 | 4 | 6 | 50.766 | 697.988 | 0.073x | 62.353 | 105.114 | 7.154 | 3.62e-7 |
| U1 | 8 | 6 | 48.646 | 411.675 | 0.118x | 31.631 | 57.908 | 8.665 | 3.62e-7 |
| U2 | 2 | 6 | 586.891 | 1716.021 | 0.342x | 172.156 | 186.506 | 47.874 | 3.64e-7 |
| U2 | 4 | 6 | 436.540 | 842.613 | 0.518x | 154.103 | 97.809 | 23.340 | 3.64e-7 |
| U2 | 8 | 6 | 406.113 | 1646.913 | 0.247x | 110.387 | 334.984 | 36.223 | 3.64e-7 |
| L1 | 2 | 24 | 264.050 | 11737.031 | 0.022x | 324.828 | 680.572 | 131.956 | 7.18e-7 |
| L1 | 4 | 24 | 281.900 | 18508.430 | 0.015x | 483.201 | 3123.421 | 130.782 | 7.24e-7 |
| L1 | 8 | 24 | 294.613 | 13540.314 | 0.022x | 324.797 | 3989.676 | 78.273 | 7.36e-7 |
| L2 | 2 | 24 | 4523.563 | 14332.820 | 0.316x | 604.022 | 704.753 | 210.965 | 8.35e-7 |
| L2 | 4 | 24 | 2337.410 | 7414.675 | 0.315x | 455.173 | 2066.614 | 76.973 | 8.57e-7 |
| L2 | 8 | 24 | 15368.075 | 18574.357 | 0.827x | 539.561 | 3340.674 | 178.287 | 8.35e-7 |
| B1 | 2 | 12 | 89.560 | 5201.979 | 0.017x | 227.804 | 642.589 | 70.191 | 2.68e-7 |
| B1 | 4 | 12 | 85.655 | 4290.530 | 0.020x | 177.432 | 986.062 | 36.618 | 2.67e-7 |
| B1 | 8 | 12 | 87.322 | 3834.750 | 0.023x | 163.178 | 944.184 | 32.565 | 2.73e-7 |
| B2 | 2 | 12 | 369.832 | 4275.973 | 0.086x | 182.053 | 373.599 | 82.861 | 2.66e-7 |
| B2 | 4 | 12 | 316.369 | 2497.772 | 0.127x | 153.148 | 444.526 | 46.177 | 2.74e-7 |
| B2 | 8 | 12 | 466.411 | 6989.999 | 0.067x | 279.655 | 1409.877 | 104.748 | 2.67e-7 |

### Analysis

#### Correctness

All 18 runs completed, with `solution_error` between `2.66e-7` and `8.57e-7`, below the `1e-3` threshold. U1/U2 took six iterations, L1/L2 took 24, and B1/B2 took 12. The original CSV omitted residuals because the parser used the wrong delimiter for `RESULT_RESIDUAL=`. `run_full_scaling.sh` now parses it. The table uses original log errors and pass states; rerunning the sweep fills in residuals.

#### Overall Scaling

No speedup exceeded 1. L2 on eight devices was best at `0.827x`, about 1.21 times the single-device runtime. U2 peaked at `0.518x` on four. U1 peaked at `0.118x` on eight, L1 at `0.015x` on four, B1 at `0.023x` on eight, and B2 at `0.127x` on four.

Interpret L2's eight-device row cautiously. Its `15368.075 ms` single baseline was much higher than the `4523.563/2337.410 ms` recorded for two and four devices, suggesting CPU, bandwidth, or scheduling variability. Repeat the single-device baseline independently and use the median. Check for leftover ranks, concurrent jobs, and CPU oversubscription before drawing scaling conclusions.

The historical C++ reference path ran `SpMV/Dot/AXPY/Norm` on the host, used host AllGather for the global vector and AllReduce for inner products and norms, and incurred staging and stream synchronization for collectives. Fixed costs outweighed reduced compute for U1, L1, and B1. This analysis applies to that host-compute path.

#### Communication and Synchronization

- U1: Eight-device local SpMV took `31.631 ms`, HCCL took `57.908 ms`, and distributed total was `411.675 ms`.
- U2: Four-device HCCL took `97.809 ms` versus `334.984 ms` at eight, favoring four.
- L1: HCCL at four and eight devices took `3123.421/3989.676 ms`, with synchronization at `3069.926/3866.893 ms`.
- L2: Eight-device HCCL and synchronization took `3340.674 ms` and `3164.090 ms`, respectively, compared with `539.561 ms` for local SpMV.
- B1/B2: Eight-device HCCL took `944.184 ms` and `1409.877 ms`, respectively, substantially more than local SpMV.

The historical CGS implementation used 16 AllReduce and 8 AllGather calls for U1/U2, 55/28 for L1/L2, and 28/14 for B1/B2. Future experiments could overlap collectives and local SpMV on separate streams or reduce synchronization with s-step or batched orthogonalization.

#### Historical Optimization Plan

The current version implements the first two items below. The remaining two are extensions:

1. Replace the reference kernel in `src/spmv.cpp` with an Ascend C CSR SpMV kernel on the AI Core.
2. Keep CSR, global `x`, and local `y` on-device to eliminate iteration-level staging.
3. Use asynchronous HCCL, two streams, and events to overlap local compute and communication.
4. Compare row and nnz balancing on long-tailed L1/L2 matrices and record each rank's maximum-to-mean nnz ratio.

The appendix establishes correctness of the old distributed workflow and provides a baseline for later tuning. Measure the current device GMRES path independently.

## Reproducing and Tuning the Historical Host-Compute Version

The historical tuning addressed Dot, AXPY, and synchronization costs. The current device path uses Ascend C vector kernels.

- `run.sh` capped each rank at 16 OpenMP threads and scaled down to fit the host CPU budget.
- `OMP_WAIT_POLICY=PASSIVE`, `GOMP_SPINCOUNT=0`, and `KMP_BLOCKTIME=0` kept worker threads from spinning during HCCL.
- `DIS_GMRES_OMP_MIN_ELEMENTS=262144` selected serial execution for shorter vectors and avoided region launch overhead.
- CGS local Dot products shared a parallel region. Orthogonalization AXPY and solution updates also used fused loops.
- AllGather host send and receive buffers and global input workspace were persistent.
- With a zero initial guess, `r=b` skipped one zero-vector SpMV, AllGather, and Norm AllReduce.
- Explicit residual calculations reused `||b||`, removing another AllReduce.
- The sweep shared one single-rank baseline per matrix at 2, 4, and 8 devices to avoid fluctuations like the historical L2 eight-device baseline.

U1 dropped from 16 AllReduce and 8 AllGather calls to 14/7. L and B matrices also saved two AllReduce calls and one AllGather per solve. The program and CSV report `OpenMP threads per rank`, `OpenMP minimum elements`, and `vector operations`.

Archive the old results before retesting remotely:

```bash
cp results/dis_gmres_scaling.csv results/dis_gmres_scaling_before_opt.csv
cp results/dis_gmres_scaling.md results/dis_gmres_scaling_before_opt.md
git pull origin main
source "${ASCEND_HOME:?Set ASCEND_HOME to the CANN Toolkit root directory}/set_env.sh"
bash scripts/build.sh
```

Start with U2, L2, and B2, where speedup is most likely:

```bash
DIS_GMRES_THREADS_PER_RANK=16 \
DIS_GMRES_OMP_MIN_ELEMENTS=262144 \
bash scripts/run_full_scaling.sh \
  --matrices U2,L2,B2 \
  --npus-list 2,4,8 \
  --warmup 2 --repeat 5
```

After checking correctness, run all 18 cases:

```bash
DIS_GMRES_THREADS_PER_RANK=16 \
DIS_GMRES_OMP_MIN_ELEMENTS=262144 \
WARMUP=3 REPEAT=10 \
bash scripts/run_full_scaling.sh
```

With sufficient CPUs, test 4, 8, and 16 helper threads per rank. The runner caps the count at host capacity:

```bash
for threads in 4 8 16; do
  DIS_GMRES_THREADS_PER_RANK="${threads}" \
  FULL_SCALING_CSV="results/scaling_threads_per_rank_${threads}.csv" \
  FULL_SCALING_MD="results/scaling_threads_per_rank_${threads}.md" \
  bash scripts/run_full_scaling.sh --matrices U2,L2,B2 --npus-list 2,4,8 \
    --warmup 2 --repeat 5
done
```

To match total CPU helpers across single- and multi-device runs, set `DIS_GMRES_TOTAL_THREADS=16`. This isolates algorithm and HCCL scaling from the effects of extra CPU resources.

Choose the lowest `distributed_ms` among runs that meet residual and solution error criteria. Confirm proposed improvements with repeated measurements.

For `N>1`, `run.sh` measures a single-device baseline using identical matrix and GMRES inputs, then launches N ranks and passes the baseline wall time to rank 0. Efficiency is `speedup / N`. Compare speedup only with the same matrix, precision, restart, and tolerance.

See the [experiment guide](docs/experiment_guide.md) for exercises and reporting tables.

## Remote Ascend NPU Test Workflow

### 1. Clone or Update the Source

First checkout:

```bash
git clone git@gitcode.com:maeveyixue/Dis-GMRES.git
cd Dis-GMRES
```

Existing checkout:

```bash
cd Dis-GMRES
git pull origin main
```

### 2. Load CANN and Check the Devices

```bash
source "${ASCEND_HOME:?Set ASCEND_HOME to the CANN Toolkit root directory}/set_env.sh"
npu-smi info
cmake --version
g++ --version
```

Some releases use this path:

```bash
source "${ASCEND_HOME:?Set ASCEND_HOME to the CANN Toolkit root directory}/bin/setenv.bash"
```

For a nondefault toolkit installation:

```bash
export ASCEND_HOME_PATH=/actual/path/to/ascend-toolkit/latest
source "${ASCEND_HOME_PATH}/bin/setenv.bash"
```

Check that `npu-smi info` reports all intended devices as Healthy and that at least `--npus` devices are available.

### 3. Build

```bash
bash scripts/build.sh
```

CMake must report:

```text
Dis-GMRES ACL/HCCL backend=1 (1=real, 0=host stub)
```

If it reports `0`, check `ASCEND_HOME_PATH`, `acl/acl.h`, `hccl/hccl.h`, `libascendcl.so`, and `libhccl.so` before recording NPU results.

### 4. Single-Device Correctness

```bash
bash scripts/run.sh --npus 1 --matrix U1 --warmup 0 --repeat 3
```

Verify `backend = ACL + HCCL`, convergence, and error thresholds. Local compute uses the Ascend C RTC kernels in `kernels/gmres_ops.cpp`. This run verifies the device GMRES/HCCL data flow and AI Core SpMV.

### 5. Prepare a Single-Node HCCL Rank Table

Find the server's service IP and the HCCN IP for each NPU. Commands may vary by model:

```bash
hostname -I
for id in 0 1 2 3; do hccn_tool -i "${id}" -ip -g; done
```

Use those addresses to generate a four-device table:

```bash
python3 scripts/generate_rank_table.py \
  --server-ip 192.168.1.10 \
  --device-id 0 1 2 3 \
  --device-ip 192.168.100.101 192.168.100.102 192.168.100.103 192.168.100.104 \
  --output rank_table_4p.json
export RANK_TABLE_FILE="${PWD}/rank_table_4p.json"
```

On one host, `run.sh` can initialize with `HcclGetRootInfo` and a temporary shared file. The rank table is useful for diagnosing rank-to-device mapping.

### 6. Run on Multiple Devices

```bash
bash scripts/run.sh \
  --npus 4 \
  --rank-table "${RANK_TABLE_FILE}" \
  --matrix U2 \
  --partition nnz \
  --orthogonalization mgs \
  --warmup 0 \
  --repeat 10
```

Inspect all ranks:

```bash
for log in results/rank_*.log; do echo "===== ${log} ====="; tail -n 30 "${log}"; done
```

### 1. Validate and Profile Results

```bash
tail -n 2 results/dis_gmres.csv
NPU_LIST=1,2,4,8 MATRIX=U2 WARMUP=0 REPEAT=10 bash scripts/run_scaling.sh
column -s, -t < results/scaling_U2.csv
```

Use the CANN profiler with the options from the host's `msprof --help`:

```bash
msprof --output=results/msprof_4p \
  --application="bash scripts/run.sh --npus 4 --rank-table ${RANK_TABLE_FILE} --matrix U2 --warmup 0 --repeat 3"
```

Inspect HCCL timeline events, host–device copies, synchronization gaps, rank arrival times, and AllReduce counts. The Ascend C kernels include `gmres_spmv/gmres_dot/gmres_axpy/gmres_scale/gmres_sub`. Verify the SpMV AI Core task in the profiler and use AI Core utilization and kernel time for compute comparisons.

## Git Workflow

```bash
git status
git add .
git commit -m "Implement distributed GMRES optimization experiment"
git push origin main
```

Keep cached matrices, results CSVs, rank logs, and local reference directories out of commits. These artifacts are covered by `.gitignore`.
