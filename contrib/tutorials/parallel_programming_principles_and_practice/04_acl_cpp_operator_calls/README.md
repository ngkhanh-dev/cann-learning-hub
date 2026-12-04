![Calling ACL Operator Libraries from C and C++](./images/readme_cover.png)

---

# Calling ACL Operator Libraries from C and C++ (CANN Module 4.1)

## Overview

Use AscendCL (ACL) to call Ascend operator libraries from C or C++. Learn ACL Runtime resource management, then run ACLNN GEMM and ops-sparse SpMV using their full API lifecycles. Compare the dense and sparse interfaces. The lab is based on acl-c/GEMM-acl and SpMV-acl.

## Audience and Prerequisites

You should know C or C++, CMake, matrix multiplication, and COO and CSR sparse storage. Review ACL Runtime initialization, device memory, and streams before starting.

## Learning Objectives

- Initialize ACL Runtime, manage devices and contexts, and release resources.
- Run ACLNN GEMM and ops-sparse SpMV using their complete API lifecycles.
- Select dense or sparse operator APIs for the workload.
- Use build and execution evidence to distinguish the CPU reference from ACL operator execution.

## Lab Outline

This directory contains the lab materials, with solutions in `answer/`, images in `images/`, and code in `src/`.

| Section | Description | Notebook |
|------|------|----------|
| 4.1 Introduction | Lab overview | [04.01_chapter_intro.ipynb](./04.01_chapter_intro.ipynb) |
| 4.2 ACL Runtime and Resources | Initialization and resource management | [04.02_acl_runtime_and_resources.ipynb](./04.02_acl_runtime_and_resources.ipynb) |
| 4.3 ACLNN GEMM | Dense operator calls | [04.03_aclnn_gemm.ipynb](./04.03_aclnn_gemm.ipynb) |
| 4.4 ops-sparse SpMV | Sparse operator calls | [04.04_acl_sparse_spmv.ipynb](./04.04_acl_sparse_spmv.ipynb) |
| 4.5 Comparing Dense and Sparse APIs | Differences and selection criteria | [04.05_dense_sparse_api_comparison.ipynb](./04.05_dense_sparse_api_comparison.ipynb) |
| 4.6 Chapter Exercise | Chapter test | [04.06_chapter_test.ipynb](./04.06_chapter_test.ipynb) |

## Supported Hardware and Verified Lab Environment

| Item | Details |
|------|------|
| Supported hardware | Atlas A3 (SoC Ascend910_9362). SpMV requires a separate ops-sparse package matching CANN. |
| CANNLab | Atlas A3, SoC `Ascend910_9362`, CANN 9.0, device 0 |
| Image template | `cann_9.0.0-py3.11-A3-arm-20260829` |
| Notebook kernel | Python 3.11.4 (CANN), kernelspec `python3` |
| CANNLab guide | [CANNLab Environment Guide](../../../../docs/CANNLab_env_experience_guide.md) |

## Lab Environment

- Use matching Ascend Toolkit and ACL library versions. Both operators were verified on CANNLab Atlas A3 with the required packages. If ops-sparse is absent, install it using `EXPERIMENT_GUIDE.md`. SpMV calls the external ops-sparse library. Identify the AI Core execution subtype only when profiler data supports it. Historical data used Ascend 910B or 910B3 with CANN 9.0.0.
- Locate CANN through environment variables such as `$ASCEND_TOOLKIT_HOME` or `$ASCEND_HOME_PATH`.
- The teaching notebooks were kept unexecuted during local development. Build notes and reference results come from the original project's documentation, source, scripts, CSVs, and run logs. Verify the current device with a current run. Timings vary with hardware, CANN version, and system load.
