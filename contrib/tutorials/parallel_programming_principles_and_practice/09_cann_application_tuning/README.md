![CANN Application Tuning: Dis-GMRES and MuduoXinyu](./images/readme_cover.png)

---

# CANN Application Tuning (CANN Module 5.2)

## Shared Entry Point and Assessment

This two-hour lab has **two tracks** under a single module number, 5.2. Start with the shared introduction and finish with the shared assessment.

- Shared introduction: [09.01_chapter_intro.ipynb](./09.01_chapter_intro.ipynb)
- Shared assessment: [09.02_chapter_test.ipynb](./09.02_chapter_test.ipynb)
- Assessment solutions: [answer/09.02_chapter_test_answer.md](./answer/09.02_chapter_test_answer.md)
- Track A, Dis-GMRES tuning (`01_distributed_gmres/`): [01.01_chapter_intro.ipynb](./01_distributed_gmres/01.01_chapter_intro.ipynb)
- Track B, MuduoXinyu attention A/B tuning (`02_muduoxinyu_optimization/`): [02.01_chapter_intro.ipynb](./02_muduoxinyu_optimization/02.01_chapter_intro.ipynb)

## Overview

Module 5.2 covers CANN application tuning through two tracks:

- **Track A: Dis-GMRES tuning** (`01_distributed_gmres/`). Profile distributed GMRES and investigate compute, communication, memory, and scheduling bottlenecks.
- **Track B: MuduoXinyu attention A/B tuning** (`02_muduoxinyu_optimization/`). Compare the FP32 multi-operator attention baseline (A) and a single FP16 FlashAttention operator, `aclnnIncreFlashAttentionV4` (B). Build and smoke-test both paths on an NPU and verify correctness before benchmarking. The comparison evaluates the complete implementation change.

The fault-enabled Add example stays in Module 5.1. Module 5.2 uses only these two tuning tracks.

## Audience and Prerequisites

You should know C++, ACLNN, basic performance statistics, and model inference. The MuduoXinyu track also requires building an NPU backend and understanding autoregressive decoding.

## Learning Objectives

Track A. Dis-GMRES:

- Use profiler results to identify compute, communication, memory, and scheduling bottlenecks.
- Tune computation and communication by changing one variable at a time.
- Draw conclusions that can be checked against the measurements.

Track B. MuduoXinyu attention:

- Compare an FP32 multi-operator path and FP16 FlashAttention.
- Check exact token matches, fallback, and operator call counts.
- Run one warm-up and three measured runs to determine whether fusion improves performance.

## Lab Outline

### Track A. Dis-GMRES Tuning

The `01_distributed_gmres/` directory contains `answer/`, `images/`, and `src/`.

| Section | Description | Notebook |
|------|------|----------|
| 1.1 Introduction | Lab overview | [01.01_chapter_intro.ipynb](./01_distributed_gmres/01.01_chapter_intro.ipynb) |
| 1.2 Distributed GMRES Profiling | Collect and interpret profile data | [01.02_distributed_gmres_profiling.ipynb](./01_distributed_gmres/01.02_distributed_gmres_profiling.ipynb) |
| 1.3 Baseline and Bottleneck Identification | Establish the baseline and identify bottlenecks | [01.03_baseline_and_bottleneck_analysis.ipynb](./01_distributed_gmres/01.03_baseline_and_bottleneck_analysis.ipynb) |
| 1.4 Compute and Communication Tuning | Design tuning experiments | [01.04_compute_and_communication_tuning.ipynb](./01_distributed_gmres/01.04_compute_and_communication_tuning.ipynb) |
| 1.5 Memory, Scheduling, and Scaling | Analyze memory and scheduling | [01.05_memory_scheduling_and_scaling.ipynb](./01_distributed_gmres/01.05_memory_scheduling_and_scaling.ipynb) |
| 1.6 Chapter Exercise | Chapter test | [01.06_chapter_test.ipynb](./01_distributed_gmres/01.06_chapter_test.ipynb) |

### Track B. MuduoXinyu Attention A/B Tuning

The `02_muduoxinyu_optimization/` directory contains `answer/`, `images/`, and `src/`.

| Section | Description | Notebook |
|------|------|----------|
| 2.1 Introduction | A/B paths and prerequisites | [02.01_chapter_intro.ipynb](./02_muduoxinyu_optimization/02.01_chapter_intro.ipynb) |
| 2.2 Multi-Operator Attention and FlashAttention | Setup, patch, build, and device comparison | [02.02_multi_operator_vs_flash_attention.ipynb](./02_muduoxinyu_optimization/02.02_multi_operator_vs_flash_attention.ipynb) |
| 2.3 Chapter Test | Independent A/B exercise | [02.03_chapter_test.ipynb](./02_muduoxinyu_optimization/02.03_chapter_test.ipynb) |

Complete 02.01 → 02.02 → 02.03 in order. Prepare a clean MuduoXinyu baseline repository, the model, and the tokenizer.

## Validation and Benchmark Scope

- **Dis-GMRES**: The host CPU controls the outer GMRES loop, and AI Cores execute operations such as SpMV, Dot, and AXPY. World1 passed. HCCL scaling to 2, 4, or 8 devices still requires validation.
- **MuduoXinyu**: Functional and data validation passed on Atlas A3. Mean throughput was `166.35666666666665` tokens/s for A and `170.086` tokens/s for B, a `+2.24176969162644%` change (`performance_valid=true`, `performance_beneficial=true`). This result applies to the model, parameters, and run order used in that environment. Repeat the controlled comparison elsewhere and report decreases as measured.
- Compare against a baseline under controlled conditions, verify correctness, then interpret performance. Dis-GMRES varies one factor. The MuduoXinyu paths change both operator organization and dtype, so attribute differences to the full implementation while holding model, input, decoding parameters, environment, and measurement method fixed.

## Supported Hardware and Verified Lab Environment

- Environment: AI compute environment.
- Verified hardware: Atlas A3 (SoC Ascend910_9362).
- CANNLab image: `cann_9.0.0-py3.11-A3-arm-20260829`.
- Notebook kernel: Python 3.11.4 (CANN), kernelspec `python3`.
- CANNLab setup: [CANNLab Environment Guide](../../../../docs/CANNLab_env_experience_guide.md).
