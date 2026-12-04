![Calling ACL Operator Libraries from Python](./images/readme_cover.png)

---

# Calling ACL Operator Libraries from Python (CANN Module 4.2)

## Overview

Use **direct pyACL operator APIs** in this lab: `acl.blas.gemm_ex` for GEMM and
`acl.op.execute_v2("SparseTensorDenseMatMul", ...)` for SpMV. ATC builds a single-operator OM for the target device.
The runtime finds the implementation through `acl.op.set_model_dir`, using the direct API for each operator.

## Audience and Prerequisites

You should know Python, NumPy, matrix multiplication, and COO sparse storage. Review ACL Runtime
initialization, device memory, and streams before starting.

## Learning Objectives

- Initialize ACL, allocate device memory, transfer data, submit operators asynchronously, synchronize, and release resources.
- Explain the dense GEMM and COO SpMV interface contracts.
- Validate NPU outputs against a NumPy reference.

## Supported Hardware and Verified Lab Environment

| Item | Details |
|------|------|
| Supported hardware | Verified on Atlas A3 (SoC Ascend910_9362). Other A3 models require separate validation. Historical records also include Ascend 910B3. |
| CANNLab | CANN 9.0 with image `cann_9.0.0-py3.11-A3-arm-20260829` |
| Notebook kernel | Python 3.11.4 (CANN), kernelspec `python3` |
| CANNLab guide | [CANNLab Environment Guide](../../../../docs/CANNLab_env_experience_guide.md) |
| Lab validation | On 2026-09-02, GEMM and SpMV ran on Atlas A3 and passed NumPy validation. SpMV used the AI CPU/tf_kernel path (`aicore_accelerated=false`). |

## Execution Scope

| Operator | Entry Point | Behavior Verified with CANN 9.0 |
|------|-------------|-------------------|
| GEMM | `acl.blas.gemm_ex` | Device execution. Identify the kernel type from evidence collected in the current run. |
| SpMV | `acl.op.execute_v2("SparseTensorDenseMatMul", ...)` | AI CPU/tf_kernel path with `aicore_accelerated=false`. |

Both paths build single-operator OM files with ATC, then register the directory with `acl.op.set_model_dir`.
Verify current execution with evidence from the current run. OM files, successful imports, and historical logs are prerequisites or references.

## Lab Outline

| Section | Description | Notebook |
|------|------|----------|
| 5.1 Introduction | API paths and lab environment | [05.01_chapter_intro.ipynb](./05.01_chapter_intro.ipynb) |
| 5.2 Calling GEMM | `acl.blas.gemm_ex` | [05.02_gemm.ipynb](./05.02_gemm.ipynb) |
| 5.3 Calling SpMV | `acl.op.execute_v2` | [05.03_spmv.ipynb](./05.03_spmv.ipynb) |
| 5.4 Chapter Exercise | Knowledge check and basic, intermediate, and advanced exercises | [05.04_chapter_test.ipynb](./05.04_chapter_test.ipynb) |

Start Jupyter in this directory and run the notebooks in order.
