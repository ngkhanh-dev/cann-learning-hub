# MPI SpMV Lab Guide

## 1. Objective, Source, and Communication Flow

This lab runs local CSR SpMV on the **CPU**. MPI distributes rows, broadcasts the input vector, and gathers the output. Initialize with `MPI_Init`, `MPI_Comm_rank`, and `MPI_Comm_size`. Assign each rank a row interval, broadcast the complete `x` with `MPI_Bcast`, and collect variable-length `local_y` segments with `MPI_Gatherv`.

```cpp
MPI_Init(&argc, &argv);
MPI_Comm_rank(MPI_COMM_WORLD, &rank);
MPI_Comm_size(MPI_COMM_WORLD, &process_count);
MPI_Bcast(x->data(), static_cast<int>(x->size()), MPI_FLOAT, 0, MPI_COMM_WORLD);
MPI_Gatherv(local_y.data(), local_rows, MPI_FLOAT, /* ... */, MPI_COMM_WORLD);
```

## 2. Building and Running on One Host

```bash
cd src/mpi_spmv
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
mpirun -np 1 ./build/spmv_mpi
mpirun -np 2 ./build/spmv_mpi
mpirun -np 4 ./build/spmv_mpi
```

A single-host multiprocess run validates rank assignments, Broadcast/Gatherv, and correctness. Evaluate multi-node scaling separately.

## 3. Multi-Node Run

Create a `hostfile`:

```text
node01 slots=2
node02 slots=2
```

Set up the same executable path and MPI environment on both nodes, then run:

```bash
mpirun -np 4 --hostfile hostfile ./build/spmv_mpi
```

## 4. Validation, Reporting, and Analysis

Use the `-np 1` CPU result as the reference. For 2 and 4 ranks, check the maximum relative error against a tolerance of `1e-6`. Record communicator size, row range, computation time, communication time, and total time for each process. Compute imbalance as `(max_rank_compute-avg_rank_compute)/avg_rank_compute`.

| Ranks | Compute (ms) | Communication (ms) | Total (ms) | Imbalance | Relative error | Pass |
|---:|---:|---:|---:|---:|---:|:---:|
| 1 | | | | | 0 | |
| 2 | | | | | | |
| 4 | | | | | | |

Exercise: Compare row-count and nnz-based partitioning. Explain why communication can account for a larger fraction of runtime as rank count increases. See the solutions in `answer/`.
