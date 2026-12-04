# Chapter 5. OpenMP Shared-Memory Programming

## Overview

This chapter uses compiler directives to express thread-level parallelism and lets OpenMP manage thread creation, work distribution, and teardown. Topics include fork–join and `parallel`, data scoping and four data clauses, `reduction`, loop-carried dependencies, four loop scheduling policies, reuse of parallel regions, `nowait`, false sharing, `collapse` with `simd`, and task parallelism.

Nine labs each cover one concept and add one construct or small implementation change per version, starting with a serial baseline. All versions are timed and validated in the same run using identical data and environment conditions.

The GEMM project adds OpenMP to Chapter 3's single-threaded NEON implementation. It includes two baselines, naive OpenMP, OpenMP with cache-blocked NEON, the same directive applied to the packed version, and a correction using thread-private buffers. One comparison has a high speedup yet lower absolute performance than single-threaded code. The packed version demonstrates a race that can pass small tests without crashing or issuing a warning. The project also measures strong scaling by varying thread count with the code fixed.

## Audience and Prerequisites

Complete the Pthreads labs in Chapter 4 to understand explicit synchronization and the trade-offs of the OpenMP abstraction. The project also requires the Chapter 3 NEON GEMM lab.

This chapter runs on the CPU.

## Learning Objectives

- Explain the OpenMP and Pthreads abstractions, fork–join execution, and the semantics of `parallel`.
- Control data scope with `private`, `firstprivate`, `lastprivate`, and `shared`, and require explicit scope with `default(none)`.
- Replace critical sections with `reduction` where appropriate and explain private initialization and merge timing.
- Determine whether a loop can run in parallel, and eliminate removable loop-carried dependencies.
- Choose a scheduling policy for irregular work and quantify load imbalance.
- Reuse parallel regions to reduce fork–join overhead and determine when implicit barriers can be removed safely.
- Use thread-local data and array-section reductions to remove races and false sharing.
- Combine thread-level and data-level parallelism with `collapse` and `simd`, and parallelize recursion or irregular work with `task`.
- Design a strong-scaling experiment and explain why speedup can improve while absolute runtime stays worse than a single-threaded implementation.

## Lab Outline

The notebooks are in this directory, with reference implementations in `answer/`.

| Section | Description | Difficulty | Estimated Time | Notebook |
| -------- | ------------------------------------- | -------- | -------- | ---------------------------------------------------------- |
| 5.1 Lab 1 | Hello World and fork–join: thread IDs and thread count | ⭐ | 10–20 min | [05.01_hello.ipynb](./05.01_hello.ipynb) |
| 5.2 Lab 2 | Trapezoidal integration: data scoping, synchronization, and reduction | ⭐⭐ | 30–40 min | [05.02_trapezoid.ipynb](./05.02_trapezoid.ipynb) |
| 5.3 Lab 3 | Fibonacci and Leibniz series: loop-carried dependencies | ⭐⭐⭐ | 30–40 min | [05.03_dependency.ipynb](./05.03_dependency.ipynb) |
| 5.4 Lab 4 | Triangular workload: loop scheduling and load balance | ⭐⭐ | 30–40 min | [05.04_schedule.ipynb](./05.04_schedule.ipynb) |
| 5.5 Lab 5 | Odd–even transposition sort: parallel region reuse and synchronization granularity | ⭐⭐⭐ | 30–40 min | [05.05_oddeven_sort.ipynb](./05.05_oddeven_sort.ipynb) |
| 5.6 Lab 6 | Histograms: data races and false sharing | ⭐⭐⭐⭐ | 30–40 min | [05.06_histogram.ipynb](./05.06_histogram.ipynb) |
| 5.7 Lab 7 | Matrix–vector multiplication: nested loop parallelism and SIMD | ⭐⭐⭐ | 30–40 min | [05.07_gemv_simd.ipynb](./05.07_gemv_simd.ipynb) |
| 5.8 Lab 8 | Recursive merge sort with OpenMP tasks | ⭐⭐⭐⭐ | 30–40 min | [05.08_task_mergesort.ipynb](./05.08_task_mergesort.ipynb) |
| 5.9 Lab Project | GEMM optimization with OpenMP and NEON | ⭐⭐⭐⭐⭐ | 60–90 min | [05.09_omp_gemm.ipynb](./05.09_omp_gemm.ipynb) |

Reference implementation: [answer/omp_gemm_ext_ref.c](./answer/omp_gemm_ext_ref.c).

## Verified Online Lab Environments
| Lab Environment | Image Template | Python Kernel | Details |
| --- | --- | --- | --- |
| cann-learning-hub online notebooks | `cann_9.0.0_py3.11-A2-arm` | Python 3.11.15 | Use the online links where provided to open and run the notebooks. |
| CANNLab cloud development environment | `cann_9.0.0_py3.11-A2-arm` | Python 3.11.4 | Follow the [CANNLab Environment Guide](https://gitcode.com/cann/cann-learning-hub/blob/master/docs/CANNLab_env_experience_guide.md) to create an environment and run the notebooks. |

> For local use, install the required CANN release using the corresponding version of the [CANN Installation Guide](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/600alpha003/softwareinstall/instg/atlasdeploy_03_0001.html).

## Running the Labs

- Verify OpenMP compiler support with `echo | gcc -fopenmp -dM -E - | grep _OPENMP`, then use `nproc` to check the available cores.
- Some labs use `OMP_NUM_THREADS` and `OMP_SCHEDULE`. In the scheduling lab, `OMP_SCHEDULE` controls `schedule(runtime)`.
- The notebooks generate source files with `%%writefile`. Run cells from top to bottom using Shift+Enter.
- The packed version in the project contains an intentional race that may be silent and may only appear at larger problem sizes. Observe it, then apply the fix in the notebook.
- For strong scaling, keep the code fixed and vary thread count. Adjust the sweep to the available cores.
- Compare relative changes and their causes. Timings vary with core count, compiler version, and system load.
- The maintainers configure online lab links. Entries without a link currently show `-`.
