# Ascend GMRES Sparse Linear Solver Test Framework

> This course uses this directory as an internal solver library for `ascend_xyce`. Build and run with the scripts under `src/ascend_xyce`.

This project implements restarted GMRES for sparse linear systems and compares:

- `CPU single-thread GMRES`
- `CPU OpenMP16 GMRES`
- `HostPrototype optimized GMRES`

The experiment evaluates persistent CSR, BF16 CSR compression, and host prototype BLAS-1 and SpMV acceleration for iterative scientific computing.

> **Legacy scope**. This project was vendored into Ascend-Xyce with its original host prototypes and historical results. The active wrapper's `AscendDevice` path uses `xyce_npu_solver` built from the separate `dis_gmres` implementation; `XyceLinearSolverAdapter::solve` calls `dis_gmres::distributed_gmres`. This directory still provides CPU baselines and host prototypes such as `spmv/npu_spmv.cpp`. Its `run.sh` default `--warmup 3` is specific to this project. The current wrapper uses `ASCEND_XYCE_WARMUP=0`. Measurements below are historical host results.

GMRES solves a system of the form:

```text
A * x = b
```

Matrix `A` uses compressed sparse row storage:

```text
row_ptr
col_idx
values
```

## Environment

Use a host system with CPU and OpenMP support.

Requirements:

- Host prototype：Host CPU/OpenMP
- CANN：9.0.0
- C++17
- CMake 3.16 or later
- OpenMP for CPU multithreading

Check the environment:

```bash
npu-smi info
cmake --version
g++ --version
```

Load the CANN environment variables:

```bash
source "${ASCEND_HOME:?Set ASCEND_HOME to the CANN Toolkit root directory}/set_env.sh"
```

If CANN is installed elsewhere, source `set_env.sh` from that installation.

## Obtaining the Source

```bash
git clone git@gitcode.com:maeveyixue/Ascend-GMRES.git
cd Ascend-GMRES
```

If the source is already present:

```bash
cd Ascend-GMRES
git pull origin main
```

## Build

Recommended script:

```bash
bash scripts/build.sh
```

Equivalent commands:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release --parallel
```

The executable is built at:

```text
build/bin/gmres_benchmark
```

The matrix generator is built at:

```text
build/bin/uniform_generator
build/bin/longtail_generator
build/bin/block_generator
```

## Benchmark

Run the benchmark:

```bash
bash scripts/run.sh --warmup 3 --repeat 10
```

Alternatively, launch the executable directly:

```bash
./build/bin/gmres_benchmark \
  --warmup 3 \
  --repeat 10 \
  --matrix-dir matrices \
  --results-dir results \
  --csv results/gmres_benchmark.csv
```

Test one matrix:

```bash
./build/bin/gmres_benchmark --matrix U2 --warmup 3 --repeat 10
```

The first run generates and caches matrices in `matrices/`. Later runs reuse that cache.

## GMRES Parameters

The benchmark uses standard restarted GMRES:

- restart：`30`
- max iteration：`10000`
- convergence tolerance：`1e-6`
- Stopping condition: `||b-Ax|| / ||b|| < 1e-6`

## Test Matrices

The project reuses the synthetic CSR matrices from Ascend-SpMV.

| Matrix | rows | cols | Nonzero Count | Structure |
|---|---:|---:|---:|---|
| U1 | 100,000 | 100,000 | 1,000,000 | Uniform |
| U2 | 1,000,000 | 1,000,000 | 10,000,000 | Uniform |
| L1 | 100,000 | 100,000 | 1,000,000 | Long-tail |
| L2 | 1,000,000 | 1,000,000 | 10,000,000 | Long-tail |
| B1 | 100,000 | 100,000 | 1,000,000 | Block structured |
| B2 | 1,000,000 | 1,000,000 | 10,000,000 | Block structured |

## Output Files

The benchmark writes to:

```text
results/gmres_benchmark.csv
```

Inspect the results:

```bash
column -s, -t < results/gmres_benchmark.csv | less -S
```

## Solver Output Fields

The console lists all three solvers for each matrix:

- `iterations`: GMRES iteration count.
- `residual`: Final relative residual.
- `converged`: Whether the solve converged.
- `time(ms)`: Mean time for a complete solve.
- `speedup_vs_cpu_single`: Speedup over the single-threaded CPU solver.
- `solution_error_vs_cpu`: Error relative to the single-threaded CPU solution vector.

The host prototype also reports:

- `cold_start_ms`: Persistent CSR initialization including CSR preparation and BF16 conversion.
- `warm_ms`: Time in the GMRES iteration region.
- `fp32_bytes`：FP32 CSR footprint
- `bf16_bytes`：BF16 CSR footprint
- `compression_ratio`: FP32-to-BF16 storage ratio.

## Operator-Level GMRES Profiling

The benchmark breaks down the complete solve:

- `SpMV`: Arnoldi step `w = A * v`.
- `Dot`: Inner products used to construct Hessenberg.
- `AXPY`: Updates such as `w = w - h*v` and solution vector updates.
- `Norm`: L2 norm.
- `Givens`: Givens rotations, Hessenberg updates, and triangular back-substitution.
- `Residual`: Explicit relative residual check.
- `Other`: Solver overhead outside those categories.

The corresponding CSV fields include:

```text
cpu_single_spmv_ms
cpu_single_dot_ms
cpu_single_axpy_ms
cpu_single_norm_ms
cpu_single_givens_ms
cpu_single_residual_ms
cpu_single_other_ms

cpu_openmp16_spmv_ms
cpu_openmp16_dot_ms
cpu_openmp16_axpy_ms
cpu_openmp16_norm_ms
cpu_openmp16_givens_ms
cpu_openmp16_residual_ms
cpu_openmp16_other_ms

host_prototype_spmv_ms
host_prototype_dot_ms
host_prototype_axpy_ms
host_prototype_norm_ms
host_prototype_givens_ms
host_prototype_residual_ms
host_prototype_other_ms
```

Additional output:

```text
*_avg_spmv_per_iteration
*_avg_dot_per_iteration
*_avg_axpy_per_iteration
```

These fields show the average per-iteration costs of SpMV, Dot, and AXPY.

## Historical Experiment Results

Launch command:

```bash
bash scripts/run.sh --warmup 3 --repeat 10
```

### Total Solve Performance

Times are in milliseconds.

The table shows historical results from the original standalone experiment. Hardware, software, and execution settings affect new measurements.

| Matrix | Iter | CPU single | CPU OpenMP16 | HostPrototype optimized | Host prototype speedup vs CPU single | Host prototype vs OpenMP16 | Host prototype solution error |
|---|---:|---:|---:|---:|---:|---:|---:|
| U1 | 6 | 49.069 | 30.520 | 25.700 | 1.91x | 1.19x | 0.001812 |
| U2 | 6 | 1233.249 | 212.963 | 214.878 | 5.74x | 0.99x | 0.001817 |
| L1 | 24 | 203.708 | 58.444 | 40.898 | 4.98x | 1.43x | 0.002152 |
| L2 | 24 | 4648.904 | 730.353 | 690.150 | 6.74x | 1.06x | 0.002149 |
| B1 | 12 | 61.991 | 26.758 | 25.964 | 2.39x | 1.03x | 0.000697 |
| B2 | 12 | 710.382 | 151.593 | 153.877 | 4.62x | 0.99x | 0.000701 |

All matrices converged to the `1e-6` residual target. The host prototype solution error versus the single-threaded CPU reference ranged from `7e-4` to `2.2e-3` with BF16 storage and FP32 accumulation.

### Host Prototype Persistent CSR

| Matrix | cold start(ms) | warm(ms) | FP32 bytes | BF16 bytes | compression ratio |
|---|---:|---:|---:|---:|---:|
| U1 | 5.990 | 19.035 | 9,199,956 | 6,999,968 | 1.314285 |
| U2 | 45.675 | 159.878 | 91,999,932 | 69,999,950 | 1.314286 |
| L1 | 3.624 | 38.603 | 9,199,916 | 6,999,938 | 1.314285 |
| L2 | 48.037 | 643.372 | 91,999,940 | 69,999,956 | 1.314286 |
| B1 | 3.947 | 23.364 | 9,200,004 | 7,000,004 | 1.314286 |
| B2 | 45.781 | 119.970 | 92,000,004 | 70,000,004 | 1.314286 |

BF16 CSR reduced the matrix footprint from about `92MB` to about `70MB`, a stable `1.314x` compression ratio. Lower footprint affects repeated SpMV throughout GMRES.

## Profiling Analysis

### 1. SpMV Dominates Runtime

SpMV took a large fraction of single-threaded CPU time:

- U2: 734.929 ms / 1233.249 ms, `59.59%`
- L2: 2930.341 ms / 4648.904 ms, `63.03%`
- B2: 310.567 ms / 710.382 ms, `43.44%`

The residual check also computes `A*x`. For example, U2 residual verification took `380.823ms` (`30.88%`) on the single-threaded CPU. Together with Arnoldi SpMV, matrix–vector multiplication accounted for more than `90%` of its runtime.

Sparse multiplication dominates the solve. Givens rotations and small Hessenberg operations contribute little to the total.

### 2. The Host Prototype Mainly Reduces SpMV Time

On large matrices, the optimized host prototype reduced SpMV time relative to the single-threaded CPU:

| Matrix | CPU single SpMV | Host prototype SpMV | SpMV speedup |
|---|---:|---:|---:|
| U2 | 734.929ms | 94.832ms | 7.75x |
| L2 | 2930.341ms | 377.807ms | 7.76x |
| B2 | 310.567ms | 36.653ms | 8.42x |

Mean time per iteration:

- U2：CPU single `122.488ms/iter`，Host prototype `15.805ms/iter`
- L2：CPU single `122.098ms/iter`，Host prototype `15.742ms/iter`
- B2：CPU single `25.714ms/iter`，Host prototype `3.054ms/iter`

Persistent CSR avoids repeated matrix transfers within the iteration loop and BF16 values reduce memory traffic, which lowers the measured SpMV cost.

### 3. Host Prototype End-to-End Speedup

Total solve speedup of the optimized host prototype over the single-threaded CPU:

- U1：`1.91x`
- U2：`5.74x`
- L1：`4.98x`
- L2：`6.74x`
- B1：`2.39x`
- B2：`4.62x`

All matrices except the small U1 case exceeded `2x`. U2 and L2 reached `5.74x` and `6.74x`, respectively.

### 4. Comparison with the 16-Thread OpenMP Baseline

CPU OpenMP16 parallelizes SpMV, Dot, AXPY, and Norm and serves as a strong CPU baseline.

Compared with OpenMP16:

- U1: host prototype `25.700ms`, OpenMP16 `30.520ms`.
- U2: host prototype `214.878ms`, OpenMP16 `212.963ms`.
- L1: host prototype `40.898ms`, OpenMP16 `58.444ms`.
- L2: host prototype `690.150ms`, OpenMP16 `730.353ms`.
- B1: host prototype `25.964ms`, OpenMP16 `26.758ms`.
- B2: host prototype `153.877ms`, OpenMP16 `151.593ms`.

The prototype exceeded the single-threaded target and was faster than OpenMP16 for U1, L1, L2, and B1. The other two were close.

### 5. BLAS-1 Cost

Dot and AXPY shares in the optimized host prototype varied across matrices:

- U2：Dot `4.52%`，AXPY `5.01%`
- L2：Dot `13.86%`，AXPY `10.29%`
- B2：Dot `20.27%`，AXPY `18.04%`

On large U2 and L2 matrices, SpMV and residual checking still accounted for most of the time.

### 6. Givens and Hessenberg Cost

Givens timings were about `0.01ms` for all matrices, or roughly `0.00%` to `0.03%`. For these workloads, large vector and sparse matrix operations offer more room for optimization than the small Hessenberg updates.

## Conclusions

The historical experiment found:

- All three solvers converged to the `1e-6` residual target.
- SpMV and the residual check that uses an SpMV dominated runtime.
- Persistent CSR, BF16 storage, and FP32 accumulation substantially reduced SpMV cost in the optimized host prototype.
- The optimized host prototype exceeded `5x` speedup over the single-threaded CPU on U2 and L2.
- The prototype was broadly comparable to CPU OpenMP16 and faster on several matrices.
- BF16 yielded a stable `1.314x` CSR compression ratio while meeting the residual target.
