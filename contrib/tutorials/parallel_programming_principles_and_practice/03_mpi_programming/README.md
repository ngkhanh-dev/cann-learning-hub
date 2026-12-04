![MPI Programming](./images/readme_cover.png)

---

# MPI Programming (CANN Module 3.3)

## Overview

Learn distributed-memory parallel programming through SpMV. Use the MPI process model to partition CSR data, implement distributed SpMV, and analyze scaling across processes. This lab uses mpi-SpMV and builds on the shared-memory OpenMP lab in Module 3.2.

## Audience and Prerequisites

You should know C or C++, CSR matrices, and basic parallel programming. Complete Module 3.2 first. This lab uses CPU-based MPI.

## Learning Objectives

- Explain MPI processes, communicators, point-to-point operations, and collectives.
- Partition computation by CSR rows and design the communication flow.
- Implement and verify distributed SpMV with MPI.
- Analyze scaling by varying one parameter at a time and report communication and compute costs separately.

## Lab Outline

This directory contains the lab materials, with solutions in `answer/`, images in `images/`, and code in `src/`.

| Section | Description | Notebook |
|------|------|----------|
| 3.1 Introduction | Lab overview | [03.01_chapter_intro.ipynb](./03.01_chapter_intro.ipynb) |
| 3.2 MPI Programming Model | Processes and communication primitives | [03.02_mpi_programming_model.ipynb](./03.02_mpi_programming_model.ipynb) |
| 3.3 CSR Data Partitioning | Partition strategies and boundary data | [03.03_csr_data_partitioning.ipynb](./03.03_csr_data_partitioning.ipynb) |
| 3.4 Distributed SpMV Implementation | Implementation and correctness checks | [03.04_distributed_spmv_implementation.ipynb](./03.04_distributed_spmv_implementation.ipynb) |
| 3.5 MPI Scaling | Multiprocess performance analysis | [03.05_mpi_scaling_analysis.ipynb](./03.05_mpi_scaling_analysis.ipynb) |
| 3.6 Chapter Exercise | Chapter test | [03.06_chapter_test.ipynb](./03.06_chapter_test.ipynb) |

## Supported Hardware and Verified Lab Environment

| Item | Details |
|------|------|
| Supported hardware | CANNLab Atlas A3 host CPU, verified with `mpirun -np 2`. Computation runs on the CPU. |
| CANNLab | Atlas A3, SoC `Ascend910_9362`, CANN 9.0, device 0 |
| Image template | `cann_9.0.0-py3.11-A3-arm-20260829` |
| Notebook kernel | Python 3.11.4 (CANN), kernelspec `python3` |
| CANNLab guide | [CANNLab Environment Guide](../../../../docs/CANNLab_env_experience_guide.md) |

## Lab Environment

- The lab requires C++17, CMake, an MPI C++ compiler wrapper, and `mpirun`. The recorded CANNLab A3 host run used `mpirun -np 2`. Historical records also include a server with 16 cores and 16 processes running CANN 9.0.0.
- Locate CANN through environment variables such as `$ASCEND_TOOLKIT_HOME` or `$ASCEND_HOME_PATH`.
- The teaching notebooks were kept unexecuted during local development. Build notes and reference results come from the original project's documentation, source, scripts, CSVs, and run logs. Use current runs to assess correctness and trends. Timings vary with hardware, MPI implementation, and system load.