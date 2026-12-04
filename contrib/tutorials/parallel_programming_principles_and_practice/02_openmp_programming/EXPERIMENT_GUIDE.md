# OpenMP SpMV Lab Guide

## 1. Objective and Backend

Use OpenMP to run CSR SpMV on the **CPU**. Build the project, verify correctness with 1, 2, 4, and 8 threads, and analyze scaling. Use `src/` as provided.

## 2. Computation and Scheduling

The main loop is in `src/openmp_spmv/src/cpu_omp_spmv.cpp`:

```cpp
#pragma omp parallel for schedule(runtime)
for (std::int32_t row = 0; row < matrix.rows; ++row) {
    float sum = 0.0F;
    for (std::int32_t index = matrix.row_ptr[row];
         index < matrix.row_ptr[row + 1]; ++index) {
        sum += matrix.values[index] * x[matrix.col_idx[index]];
    }
    (*y)[row] = sum;
}
```

Threads share the read-only CSR arrays and `x`. The variables `row`, `index`, and `sum` are private to each iteration. Each iteration writes to a distinct `y[row]`. `OMP_NUM_THREADS` controls the thread count, and `OMP_SCHEDULE` selects the policy used by `schedule(runtime)`. With uniform row lengths, `static` has low overhead. For long-tailed matrices, measure any load balance improvement from `dynamic`.

There are six matrices. U1 and U2 have relatively uniform row lengths. L1 and L2 concentrate long rows in contiguous regions, and B1 and B2 have block sparsity. The suffixes 1 and 2 indicate two sizes. Vary either thread count or scheduling policy in each comparison.

## 3. Building and Running

Complete Lab 3.1 first and confirm that `clang++ -v` identifies BiSheng. The build script passes `clang++` explicitly to CMake.

```bash
cd src/openmp_spmv
bash scripts/build.sh

OMP_NUM_THREADS=1 OMP_SCHEDULE=static ./build/bin/spmv_benchmark --matrix U1 --warmup 1 --repeat 10
OMP_NUM_THREADS=2 OMP_SCHEDULE=static ./build/bin/spmv_benchmark --matrix U1 --warmup 1 --repeat 10
OMP_NUM_THREADS=4 OMP_SCHEDULE=static ./build/bin/spmv_benchmark --matrix U1 --warmup 1 --repeat 10
OMP_NUM_THREADS=8 OMP_SCHEDULE=static ./build/bin/spmv_benchmark --matrix U1 --warmup 1 --repeat 10

# Compare scheduling on uniform U1 and long-tailed L1
OMP_NUM_THREADS=4 OMP_SCHEDULE=static ./build/bin/spmv_benchmark --matrix U1 --warmup 1 --repeat 10
OMP_NUM_THREADS=4 OMP_SCHEDULE=dynamic,16 ./build/bin/spmv_benchmark --matrix U1 --warmup 1 --repeat 10
OMP_NUM_THREADS=4 OMP_SCHEDULE=static ./build/bin/spmv_benchmark --matrix L1 --warmup 1 --repeat 10
OMP_NUM_THREADS=4 OMP_SCHEDULE=dynamic,16 ./build/bin/spmv_benchmark --matrix L1 --warmup 1 --repeat 10
```

Use `bash scripts/run.sh` as the launch shortcut. Confirm the actual OpenMP thread count and CPU backend in the log.

## 4. Correctness, Performance, and Exercise

Use serial `CpuSingleBackend` as the reference and record the relative error against the `1e-6` tolerance. Let `T1` be `cpu_single_ms` and `Tp` be `cpu_openmp_ms` with p threads. Calculate `Speedup=T1/Tp` and `Efficiency=Speedup/p`. Estimate effective bandwidth as the program's byte count divided by compute time, and document the traffic model.

| Threads | Time (ms) | Relative error | Pass | Speedup | Efficiency | Bandwidth (GB/s) |
|---:|---:|---:|:---:|---:|---:|---:|
| 1 | | | | 1.00 | 1.00 | |
| 2 | | | | | | |
| 4 | | | | | | |
| 8 | | | | | | |

Exercise: compare `static` and `dynamic,16` with matrix, warm-up, and repetition count fixed. Explain how memory bandwidth, scheduling overhead, and row length distribution limit SpMV speedup. Consult `answer/` for reference solutions.
