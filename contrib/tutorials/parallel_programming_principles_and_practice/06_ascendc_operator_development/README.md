![Operator Development: SpMV and RoPE](./images/readme_cover.png)

---

# Operator Development (CANN Module 4.3)

## Shared Entry Point and Assessment

This four-hour lab has **two tracks** under a single module number, 4.3. Start with the shared introduction and finish with the shared assessment.

- Shared introduction: [06.01_chapter_intro.ipynb](./06.01_chapter_intro.ipynb)
- Shared assessment: [06.02_chapter_test.ipynb](./06.02_chapter_test.ipynb)
- Assessment solutions: [answer/06.02_chapter_test_answer.md](./answer/06.02_chapter_test_answer.md)
- Track A, SpMV backend development (`01_ascendc_spmv/`): [01.01_chapter_intro.ipynb](./01_ascendc_spmv/01.01_chapter_intro.ipynb)
- Track B, RoPE operator development (`02_rope_operator/`): [02.01_chapter_intro.ipynb](./02_rope_operator/02.01_chapter_intro.ipynb)

## Overview

Module 4.3 covers operator development through two tracks:

- **Track A: SpMV backend development** (`01_ascendc_spmv/`). Study Ascend-SpMV's backend, mixed-precision, partitioning, and persistent prototypes together with an Ascend C SIMD Vector Core kernel verified on A3. Verify builds, correctness, and performance.
- **Track B: RoPE operator development** (`02_rope_operator/`). Run rotary positional embedding (RoPE) on the supported SIMD (AIV/Vector Core) path and examine the SIMT template for Ascend 950. Use Ascend C runtime compilation (RTC) for the operator workflow.

## Audience and Prerequisites

You should know C or C++, sparse matrices, and Ascend C basics. The RoPE track also requires tensor layouts, Vector Core execution, and stream synchronization.

## Learning Objectives

Track A. SpMV backend development:

- Explain the interface and execution model for interchangeable SpMV backends.
- Explain the design of mixed precision, nnz-aware partitioning, and persistent CSR.
- Identify where the code actually executes using build and API evidence, and verify backend correctness.

Track B. RoPE operator development:

- Explain the RoPE pair-planar layout.
- Run SIMD/Vector Core RTC on Atlas A3 (SoC Ascend910_9362). The compiler target identifier is `dav-2201`; earlier implementations and validation used 910B3.
- Study thread-level mapping with the Ascend 950 SIMT template, which still requires device validation.

## Lab Outline

### Track A. SpMV Backend Development

The `01_ascendc_spmv/` directory contains `answer/`, `images/`, and `src/`.

| Section | Description | Notebook |
|------|------|----------|
| 1.1 Introduction | Lab overview | [01.01_chapter_intro.ipynb](./01_ascendc_spmv/01.01_chapter_intro.ipynb) |
| 1.2 Backend Interface and Execution Model | Backend interface design | [01.02_backend_interface_and_execution_model.ipynb](./01_ascendc_spmv/01.02_backend_interface_and_execution_model.ipynb) |
| 1.3 Precision and Partitioning | Mixed precision and partitioning | [01.03_precision_and_partition.ipynb](./01_ascendc_spmv/01.03_precision_and_partition.ipynb) |
| 1.4 Persistent CSR Context | Designing a persistent context | [01.04_persistent_context.ipynb](./01_ascendc_spmv/01.04_persistent_context.ipynb) |
| 1.5 Build, Correctness, and Performance | Building and validating the implementation | [01.05_build_validation_and_performance.ipynb](./01_ascendc_spmv/01.05_build_validation_and_performance.ipynb) |
| 1.6 Chapter Exercise | Chapter test | [01.06_chapter_test.ipynb](./01_ascendc_spmv/01.06_chapter_test.ipynb) |

### Track B. RoPE Operator Development

The `02_rope_operator/` directory contains `answer/`, `images/`, and `src/`.

| Section | Description | Notebook |
|------|------|----------|
| 2.1 Introduction | RoPE semantics and SIMD/SIMT scope | [02.01_chapter_intro.ipynb](./02_rope_operator/02.01_chapter_intro.ipynb) |
| 2.2 SIMD and SIMT | SIMD RTC hardware run and SIMT template | [02.02_rope_simd_simt.ipynb](./02_rope_operator/02.02_rope_simd_simt.ipynb) |
| 2.3 Chapter Test | End-to-end SIMD hardware exercise | [02.03_chapter_test.ipynb](./02_rope_operator/02.03_chapter_test.ipynb) |

To run the RoPE lab, enter this module directory and run `bash 02_rope_operator/src/run_rope_lab.sh --warmup 2 --repeat 5`.

## Validation Scope

- **SpMV device path**: Ascend C SIMD/Vector Core was verified on A3. SpMV SIMT still requires device validation.
- **RoPE SIMD/RTC**: Verified on Atlas A3 (SoC Ascend910_9362). `dav-2201` is the compiler target identifier. Earlier implementations and validation used 910B3.
- **RoPE SIMT**: Ascend 950 template. On the current A3 the status is `DEFERRED_UNSUPPORTED_TARGET`.

## Supported Hardware and Verified Lab Environment

- Verified hardware: Atlas A3 (SoC Ascend910_9362).
- CANNLab image: `cann_9.0.0-py3.11-A3-arm-20260829`.
- Notebook kernel: Python 3.11.4 (CANN), kernelspec `python3`.
- CANNLab setup: [CANNLab Environment Guide](../../../../docs/CANNLab_env_experience_guide.md).
