![OpenMP Programming](./images/readme_cover.png)

---

# OpenMP Programming (CANN Module 3.2)

## Overview

Learn shared-memory parallel programming through sparse matrix–vector multiplication (SpMV). Start with compressed sparse row (CSR) storage, then implement and validate OpenMP SpMV and analyze scaling and memory bandwidth. The lab uses the CPU/OpenMP subset of Ascend-SpMV.

## Audience and Prerequisites

You should know C or C++, CSR matrices, and basic parallel programming. Complete Module 3.1 and verify that `clang++ -v` identifies BiSheng. This lab runs on the CPU.

## Learning Objectives

- Explain CSR storage and the basic SpMV computation.
- Use OpenMP parallel regions, reductions, and scheduling.
- Implement and verify shared-memory SpMV with OpenMP.
- Analyze scaling and memory bandwidth by changing one variable at a time, and support conclusions with measurements.

## Lab Outline

This directory contains the lab materials, with solutions in `answer/`, images in `images/`, and code in `src/`.

| Section | Description | Notebook |
|------|------|----------|
| 2.1 Introduction | Lab overview | [02.01_chapter_intro.ipynb](./02.01_chapter_intro.ipynb) |
| 2.2 CSR and SpMV | Storage layout and computation | [02.02_csr_and_spmv_basics.ipynb](./02.02_csr_and_spmv_basics.ipynb) |
| 2.3 OpenMP Programming Model | Parallel execution and core directives | [02.03_openmp_programming_model.ipynb](./02.03_openmp_programming_model.ipynb) |
| 2.4 OpenMP SpMV Implementation | Implementation and correctness checks | [02.04_openmp_spmv_implementation.ipynb](./02.04_openmp_spmv_implementation.ipynb) |
| 2.5 Scaling and Bandwidth | Performance analysis methods | [02.05_scaling_and_bandwidth_analysis.ipynb](./02.05_scaling_and_bandwidth_analysis.ipynb) |
| 2.6 Chapter Exercise | Chapter test | [02.06_chapter_test.ipynb](./02.06_chapter_test.ipynb) |

## Supported Hardware and Verified Lab Environment

| Item | Details |
|------|------|
| Supported hardware | CANNLab Atlas A3 host CPU. U1 and L1 were verified with `static` and `dynamic,16` scheduling. |
| CANNLab | Atlas A3, SoC `Ascend910_9362`, CANN 9.0, device 0 |
| Image template | `cann_9.0.0-py3.11-A3-arm-20260829` |
| Notebook kernel | Python 3.11.4 (CANN), kernelspec `python3` |
| CANNLab guide | [CANNLab Environment Guide](../../../../docs/CANNLab_env_experience_guide.md) |

## Lab Environment

- The CPU lab requires the Kunpeng BiSheng host compiler `clang++`, CMake, and OpenMP. It was verified on the CANNLab Atlas A3 host CPU (Ascend910_9362). Historical records also include a server with 16 cores and 16 processes running CANN 9.0.0.
- Locate CANN through environment variables such as `$ASCEND_TOOLKIT_HOME` or `$ASCEND_HOME_PATH`.
- The teaching notebooks were kept unexecuted during local development. Build instructions and reference results come from the original project's documentation, source, scripts, CSVs, and run logs. Use current runs to establish correctness and interpret performance trends, as timings vary with hardware, compiler, and load.