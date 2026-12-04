# Ascend-Xyce: Xyce-Style Workload with Ascend GMRES

Ascend-Xyce connects a Xyce-style workload to device-resident Ascend GMRES. The CPU assembles the matrix and computes the reference. Ascend C RTC kernels perform SpMV, Dot, Norm, AXPY, Scale, and residual updates. Krylov vectors stay on the device during each solve.

The target call flow is:

```text
Xyce
  |
  v
Linear Solver
  |
  v
GMRES
  |
  v
Ascend Device GMRES backend
  |
  v
FP32 CSR SpMV + Device vector kernels
  |
  v
Ascend AI Core
```

The project connects through a wrapper and adapter, leaving upstream Xyce source intact. The common linear solver interface is:

```text
solve(A, b, x)
```

The device solver reuses ACL RTC and HCCL from `dis_gmres`. The single-threaded CPU and OpenMP solvers are baselines. This workflow verifies the sparse solve path through the wrapper. Running the full Xyce binary requires separate validation.

## Environment

Use an Ascend NPU host with:

- Device: Ascend NPU supporting the `dav-2201` target
- CANN：9.0.0
- Compiler: GCC/g++ with C++17 support
- Build tool: CMake 3.16 or later
- CPU parallelism: OpenMP
- Git to obtain Ascend-Xyce, Ascend-GMRES, and Xyce source

Check the host environment:

```bash
npu-smi info
cmake --version
g++ --version
git --version
```

Load the CANN environment:

```bash
source "${ASCEND_HOME:?Set ASCEND_HOME to the CANN Toolkit root directory}/set_env.sh"
```

If CANN is installed elsewhere, source `set_env.sh` from that installation.

## Obtain the Source

First checkout:

```bash
cd /mnt/workspace
git clone git@gitcode.com:maeveyixue/Ascend-Xyce.git
cd Ascend-Xyce
```

Existing checkout:

```bash
cd /mnt/workspace/Ascend-Xyce
git pull origin main
```

## Project Layout

```text
Ascend-Xyce/
├── CMakeLists.txt
├── README.md
├── third_party/
│   └── Xyce/
├── backend/
│   ├── gmres/
│   ├── spmv/
│   └── precision/
├── include/
├── src/
├── benchmark/
├── scripts/
├── matrices/
├── results/
└── docs/
```

Key paths:

- `third_party/Xyce/source`: Optional upstream source, fetched only with `ASCEND_XYCE_FETCH_XYCE=1`.
- `backend/gmres`: Ascend-GMRES integration.
- `backend/spmv`: BF16 persistent CSR SpMV notes.
- `backend/precision`: BF16 and FP32 mixed-precision notes.
- `benchmark/xyce_benchmark.cpp`: Benchmark entry point.
- `docs/xyce_solver_flow.md`: Assembly and solver calls in the Xyce-style adapter and device GMRES prototype.
- `results/xyce_benchmark.csv`: Benchmark results.

## Build

Run the build script:

```bash
bash scripts/build.sh
```

By default, the script builds the wrapper benchmark without fetching upstream Xyce:

1. Locate or fetch `Ascend-GMRES`.
2. Build the Ascend-Xyce wrapper benchmark.
3. Set `ASCEND_XYCE_FETCH_XYCE=1` to fetch Xyce into `third_party/Xyce/source`, and `ASCEND_XYCE_BUILD_XYCE=1` to attempt a full upstream build.

The script locates `Ascend-GMRES` in this order:

1. Environment variable `ASCEND_GMRES_DIR`.
2. Adjacent directory `../Ascend-GMRES`.
3. Clone `git@gitcode.com:maeveyixue/Ascend-GMRES.git`.

To use an existing Ascend-GMRES checkout:

```bash
export ASCEND_GMRES_DIR=/mnt/workspace/Ascend-GMRES
bash scripts/build.sh
```

The built executable is at:

```text
build/bin/xyce_benchmark
```

To explicitly request the default wrapper-only build:

```bash
ASCEND_XYCE_FETCH_XYCE=0 bash scripts/build.sh
```

To try a full upstream Xyce build, first enable fetching:

```bash
ASCEND_XYCE_FETCH_XYCE=1 ASCEND_XYCE_BUILD_XYCE=1 bash scripts/build.sh
```

Upstream Xyce has additional build dependencies. The verified prototype has the CPU assemble a Xyce-style sparse system and calls device GMRES via `XyceLinearSolverAdapter::solve`. A complete upstream deployment still needs validation for netlist parsing, Newton iteration, transient stepping, Trilinos/Epetra, and the `TYPE=ASCEND` solver registration.

## Run the Benchmark

Run:

```bash
bash scripts/run.sh
```

The default equivalent command is:

```bash
./build/bin/xyce_benchmark \
  --warmup 0 \
  --repeat 10 \
  --matrix-dir matrices \
  --results-dir results \
  --csv results/xyce_benchmark.csv
```

To run one matrix, for example U2:

```bash
./build/bin/xyce_benchmark --matrix U2 --warmup 0 --repeat 10
```

An unknown matrix name exits nonzero before opening or truncating the CSV:

```bash
./build/bin/xyce_benchmark --matrix UNKNOWN --warmup 0 --repeat 10
echo $?   # 2
```

On a host without an NPU, this check verifies matrix names only and does not run a solver or write CSV:

```bash
./build/bin/xyce_benchmark --check-matrix U1; echo $?   # 0
./build/bin/xyce_benchmark --check-matrix NOPE; echo $? # 2
```

Read the output CSV:

```bash
cat results/xyce_benchmark.csv
```

Alternatively:

```bash
column -s, -t < results/xyce_benchmark.csv | less -S
```

## Acceptance Checks

- **Convergence**. Every solver must achieve relative residual `< 1e-6`. Otherwise, `XyceApplicationWrapper::run` throws and the benchmark exits nonzero.
- **Solution error**. Apply `kSolutionErrorTolerance = 1.0e-3`, matching dis_gmres. Before returning or writing a result, check error against the constructed `expected_solution` and independently against the CPU reference if provided. A failed check exits nonzero without a passing row.
- **Row count**. Each selected matrix requires exactly three solver rows (CPU single, CPU OpenMP16, Ascend Device). Header-only or mismatched output exits nonzero.
- **CSV precision**. Write `final_residual` and `solution_error_vs_cpu` in scientific notation with at least nine significant digits. Time fields use fixed six-decimal precision.

## Solver Variants

Run three solvers per matrix:

- `Xyce CPU single GMRES`
- `Xyce CPU OpenMP16 GMRES`
- `Xyce Ascend Device GMRES (Ascend C RTC)`

Fixed GMRES parameters:

- restart：`30`
- max iteration：`10000`
- tolerance：`1e-6`
- Stopping condition: `||b-Ax|| / ||b|| < 1e-6`

## Test Matrices

Six CSR matrices are supported:

| Matrix | rows | cols | Nonzero Count | Structure |
|---|---:|---:|---:|---|
| U1 | 100,000 | 100,000 | 1,000,000 | Uniform |
| U2 | 1,000,000 | 1,000,000 | 10,000,000 | Uniform |
| L1 | 100,000 | 100,000 | 1,000,000 | Long-tail |
| L2 | 1,000,000 | 1,000,000 | 10,000,000 | Long-tail |
| B1 | 100,000 | 100,000 | 1,000,000 | Block structured |
| B2 | 1,000,000 | 1,000,000 | 10,000,000 | Block structured |

Matrix format:

```text
row_ptr
col_idx
values
```

The search order is:

1. Read `matrices/*.csrbin` in this project.
2. Otherwise try the adjacent `../Ascend-GMRES/matrices`.
3. If neither is available, generate compatible synthetic CSR matrices.

## CSV Fields

`results/xyce_benchmark.csv` records one row per solver:

- `matrix`: Matrix name.
- `rows` / `cols` / `nnz`: Dimensions and nonzero count.
- `solver`: Solver.
- `total_simulation_ms`: Complete wrapper runtime.
- `matrix_assembly_ms`: Matrix and RHS assembly time.
- `linear_solver_ms`: GMRES solve time.
- `iterations`: GMRES iteration count.
- `final_residual`: Final relative residual in scientific notation with at least nine significant digits.
- `converged`: Convergence status.
- `speedup_vs_cpu_single`: Total-runtime speedup versus the single-threaded CPU.
- `solution_error_vs_cpu`: Relative error against the single-threaded CPU solution in scientific notation with at least nine significant digits. `run()` checks error against constructed `expected_solution` independently with a 1e-3 threshold.
- `spmv_ms`: Total SpMV time inside GMRES.
- `dot_ms`: Total dot product time.
- `axpy_ms`: Total AXPY time.
- `norm_ms`: Total norm time.
- `givens_ms`: Givens and Hessenberg update time.
- `residual_ms`: Explicit residual check time.
- `other_ms`: Other solver overhead.
- `device_transfer_ms`: Total H2D and D2H vector transfer time.
- `hccl_ms`: Accumulated HCCL collective time (AllReduce and AllGather) from submission through synchronization.
- `kernel_launch_ms`: Total duration of the device launch calls themselves.
- `synchronization_ms`: Accumulated stream wait time. It overlaps with operator-stage and HCCL timings.
- `avg_spmv_per_iteration`: Mean SpMV time per iteration.
- `avg_dot_per_iteration`: Mean Dot time per iteration.
- `avg_axpy_per_iteration`: Mean AXPY time per iteration.

## Historical Benchmark Results

> **Historical CPU/OpenMP prototype results.** These tables document the experimental setup and CPU comparisons. Collect fresh device data with `AscendDevice`, recording hardware model, CANN version, and profiler evidence, to evaluate NPU performance.

Launch command:

```bash
bash scripts/run.sh
```

### Total Runtime

Times are in ms. `Host prototype speedup` uses `total_simulation_ms`. These are historical records from the original project. New results vary with hardware, software, and configuration.

| Matrix | Iter | CPU single sim | CPU OpenMP16 sim | Host prototype optimized sim | Host prototype speedup vs CPU single | Host prototype vs OpenMP16 | Host prototype solution error |
|---|---:|---:|---:|---:|---:|---:|---:|
| U1 | 6 | 55.724 | 32.468 | 29.722 | 1.87x | 1.09x | 0.001812 |
| U2 | 6 | 1263.038 | 365.314 | 390.688 | 3.23x | 0.94x | 0.001817 |
| L1 | 24 | 215.730 | 62.989 | 90.853 | 2.37x | 0.69x | 0.002152 |
| L2 | 24 | 3872.288 | 847.908 | 876.536 | 4.42x | 0.97x | 0.002149 |
| B1 | 12 | 64.742 | 36.779 | 22.138 | 2.92x | 1.66x | 0.000697 |
| B2 | 12 | 757.500 | 218.736 | 234.437 | 3.23x | 0.93x | 0.000701 |

All matrices converged with the `1e-6` residual target. Host prototype solution error against the single-threaded CPU reference was approximately `7e-4` to `2.2e-3` with BF16 storage and FP32 accumulation.

### Linear Solver Runtime

Times are in ms.

| Matrix | CPU single linear | CPU OpenMP16 linear | Host prototype optimized linear | Host prototype linear speedup vs CPU single |
|---|---:|---:|---:|---:|
| U1 | 48.478 | 24.906 | 21.192 | 2.29x |
| U2 | 1070.211 | 202.853 | 215.011 | 4.98x |
| L1 | 210.594 | 55.352 | 82.403 | 2.53x |
| L2 | 3716.399 | 693.209 | 704.738 | 5.27x |
| B1 | 59.324 | 31.194 | 15.330 | 3.87x |
| B2 | 693.179 | 154.864 | 158.004 | 4.39x |

The optimized host prototype exceeded `2x` on all matrices in linear solver time compared with the single-threaded baseline. U2 and L2 reached `4.98x` and `5.27x`.

### Persistent CSR in the Host Prototype

| Matrix | cold start(ms) | warm(ms) | FP32 bytes | BF16 bytes | compression ratio |
|---|---:|---:|---:|---:|---:|
| U1 | 3.476 | 15.317 | 9,199,956 | 6,999,968 | 1.314285 |
| U2 | 44.330 | 158.482 | 91,999,932 | 69,999,950 | 1.314286 |
| L1 | 3.778 | 78.581 | 9,199,916 | 6,999,938 | 1.314285 |
| L2 | 46.268 | 657.213 | 91,999,940 | 69,999,956 | 1.314286 |
| B1 | 3.934 | 13.231 | 9,200,004 | 7,000,004 | 1.314286 |
| B2 | 42.205 | 126.819 | 92,000,004 | 70,000,004 | 1.314286 |

Persistent BF16 CSR achieved a `1.314x` compression ratio. For the large matrix with one million rows and about 11 million nonzeros, footprint fell from about 92 MB to 70 MB, reducing SpMV memory traffic.

## Analysis

### 1. Host Prototype Speedup over the Single-Threaded CPU

Using total time, the optimized prototype compared as follows:

- U1：`1.87x`
- U2：`3.23x`
- L1：`2.37x`
- L2：`4.42x`
- B1：`2.92x`
- B2：`3.23x`

Every matrix except the smaller U1 case exceeded `2x`. U1 achieved `2.29x` for linear solve time alone. These results describe the historical host prototype.

### 2. SpMV Dominates GMRES

SpMV accounted for a large fraction of single-threaded CPU time:

- U2：`624.461ms / 1070.211ms = 58.35%`
- L2：`2283.970ms / 3716.399ms = 61.46%`
- B2：`304.036ms / 693.179ms = 43.86%`

The residual check also computes explicit `A*x`. For U2:

- CPU single SpMV：`624.461ms`
- CPU single Residual：`327.254ms`
- Combined time: `951.715ms`.
- Share of linear solver time: about `88.9%`.

Sparse multiplication and residual checks dominate. Givens rotations and small Hessenberg operations account for little of the cost.

### 3. The Prototype Mainly Reduces SpMV Time

The optimized host prototype reduced SpMV time relative to the single-threaded CPU:

| Matrix | CPU single SpMV | Host prototype SpMV | SpMV speedup |
|---|---:|---:|---:|
| U1 | 22.605 | 3.346 | 6.76x |
| U2 | 624.461 | 94.919 | 6.58x |
| L1 | 102.792 | 13.568 | 7.58x |
| L2 | 2283.970 | 371.259 | 6.15x |
| B1 | 25.338 | 3.058 | 8.29x |
| B2 | 304.036 | 39.240 | 7.75x |

Mean per iteration:

- U2：CPU single `104.077ms/iter`，Host prototype `15.820ms/iter`
- L2：CPU single `95.165ms/iter`，Host prototype `15.469ms/iter`
- B2：CPU single `25.336ms/iter`，Host prototype `3.270ms/iter`

Persistence and BF16 storage changed the host memory footprint and traffic. The current `LinearSolverKind::AscendDevice` path uses Ascend C kernels. Measure it directly to assess NPU bandwidth and transfers.

### 4. Comparison with the 16-Thread OpenMP Baseline

CPU OpenMP16 parallelizes SpMV, Dot, AXPY, and Norm across 16 threads.

Using total runtime:

- U1: Host prototype about `1.09x` faster than OpenMP16.
- U2: Host prototype speedup versus OpenMP16 about `0.94x`.
- L1: Host prototype speedup versus OpenMP16 about `0.69x`.
- L2: Host prototype speedup versus OpenMP16 about `0.97x`.
- B1: Host prototype about `1.66x` faster than OpenMP16.
- B2: Host prototype speedup versus OpenMP16 about `0.93x`.

The optimized prototype exceeded the single-threaded baseline. It beat OpenMP16 on U1 and B1 and was close on U2, L2, and B2. OpenMP16 was faster on L1, where more iterations made Dot and AXPY a larger share of host prototype time.

### 5. BLAS-1 Cost Varies by Matrix

Dot and AXPY shares in the optimized host prototype:

- U2：Dot `4.20%`，AXPY `4.95%`
- L2：Dot `15.48%`，AXPY `10.76%`
- B2：Dot `21.25%`，AXPY `18.63%`
- L1：Dot `35.34%`，AXPY `33.73%`

SpMV remained dominant for large uniform U2. Dot and AXPY mattered more for L1 and B2, affecting the comparison with OpenMP16 while preserving speedup versus the single-threaded CPU.

### 6. Givens and Hessenberg Cost

Givens timings ranged from `0.003ms` to `0.042ms`, close to `0%` of runtime. Large vector operations and SpMV account for most of the cost.

### 7. Wrapper Runtime Includes Assembly and Adapter Overhead

`total_simulation_ms` exceeds `linear_solver_ms` because it includes:

- RHS construction.
- Xyce matrix adapter
- solver prepare
- Wrapping the linear solve call.

U2 example:

- CPU single simulation：`1263.038ms`
- CPU single linear solver：`1070.211ms`
- Host prototype simulation：`390.688ms`
- Host prototype linear solver：`215.011ms`

Use `linear_solver_ms` and stage profiles to analyze the backend. Use `total_simulation_ms` for the full wrapper workload.

## Historical Host Prototype Conclusions

The historical results show:

- All three solvers converged.
- The optimized host prototype achieved `1.87x` to `4.42x` total speedup over the single-threaded CPU.
- Linear solve speedup was `2.29x` to `5.27x`.
- SpMV and residual verification dominated GMRES.
- Persistent BF16 CSR in the host prototype achieved about `6x` to `8x` for SpMV over the selected CPU baseline.
- The BF16 CSR compression ratio was `1.314x`.
- Givens and Hessenberg costs were small.
- The optimized prototype was broadly comparable to OpenMP16 and faster for some matrices.

The current device backend calls `dis_gmres::distributed_gmres` from `XyceLinearSolverAdapter::solve` for `LinearSolverKind::AscendDevice`. CMake target `xyce_npu_solver` compiles the separate `dis_gmres` source. The vendored `backend/gmres/Ascend-GMRES` provides CPU baselines and legacy host prototypes. Evaluate NPU acceleration using current hardware backend and device output, numerical error, and profiler timelines.
