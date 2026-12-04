![HCCL Programming](./images/readme_cover.png)

---

# HCCL Programming (CANN Module 4.4)

## Overview

Learn multi-device communication using the Huawei Collective Communication Library (HCCL). The lab introduces ranks and communicators, traces Broadcast and AllGather for distributed SpMV, and implements and measures the communication path. It uses hccl-spmv and extends the MPI programming lab to Ascend devices.

## Audience and Prerequisites

You should know C or C++, distributed programming with MPI, and Ascend hardware. Complete Module 3.3 first. The documented path uses a single-rank communicator (world1). Multi-device execution still requires hardware validation.

## Learning Objectives

- Explain HCCL ranks, devices, communicators, and collective primitives.
- Model the Broadcast and AllGather data flow of distributed SpMV.
- Implement the HCCL communication workflow and verify correctness.
- Analyze multi-NPU scaling and identify its communication costs when measurement data are available.

## Lab Outline

This directory contains the lab materials, with solutions in `answer/`, images in `images/`, and code in `src/`.

| Section | Description | Notebook |
|------|------|----------|
| 7.1 Introduction | Lab overview | [07.01_chapter_intro.ipynb](./07.01_chapter_intro.ipynb) |
| 7.2 Ranks and Communicators | Concepts and initialization | [07.02_hccl_rank_and_communicator.ipynb](./07.02_hccl_rank_and_communicator.ipynb) |
| 7.3 Distributed SpMV Data Flow | Communication pattern design | [07.03_distributed_spmv_dataflow.ipynb](./07.03_distributed_spmv_dataflow.ipynb) |
| 7.4 HCCL Communication Implementation | Implementation and validation | [07.04_hccl_spmv_implementation.ipynb](./07.04_hccl_spmv_implementation.ipynb) |
| 7.5 Multi-Rank Scaling | Multi-NPU performance analysis | [07.05_multi_npu_scaling_analysis.ipynb](./07.05_multi_npu_scaling_analysis.ipynb) |
| 7.6 Chapter Exercise | Chapter test | [07.06_chapter_test.ipynb](./07.06_chapter_test.ipynb) |

## Supported Hardware and Verified Lab Environment

| Item | Details |
|------|------|
| Supported hardware | Atlas A3 (SoC Ascend910_9362). Single-rank world1 path available. HCCL with 2, 4, or 8 devices still requires validation. |
| CANNLab | Atlas A3, SoC `Ascend910_9362`, CANN 9.0, device 0 |
| Image template | `cann_9.0.0-py3.11-A3-arm-20260829` |
| Notebook kernel | Python 3.11.4 (CANN), kernelspec `python3` |
| CANNLab guide | [CANNLab Environment Guide](../../../../docs/CANNLab_env_experience_guide.md) |

## Lab Environment

- Use matching Ascend Toolkit and HCCL versions. Historical runs used Ascend 910B or 910B3 and CANN 9.0.0.
- The documented execution path is world1. Multi-NPU scaling conclusions require fresh runs on 2, 4, or 8 devices.
- Locate CANN through environment variables such as `$ASCEND_TOOLKIT_HOME` or `$ASCEND_HOME_PATH`.
- The teaching notebooks were kept unexecuted during local development. Build notes and reference results come from the original project's documentation, source, scripts, CSVs, and run logs. Use current hardware evidence for a PASS. The lab focuses on communication within the distributed SpMV workflow.
