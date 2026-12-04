# Chapter 2. Parallel Hardware and Software Architecture

## Overview

This chapter establishes the hardware foundations for the course. The theory covers processor pipelines, superscalar execution, out-of-order execution, and branch prediction. It also covers the memory hierarchy, caches and TLBs, the 3C cache miss model, MESI, Flynn's taxonomy, SIMD, UMA and NUMA, and parallel software execution.

The integrated lab uses three controlled experiments to measure how the memory system affects performance. First, change only loop order and observe an order-of-magnitude runtime difference. Next, identify the effective transfer granularity (cache line size) from a change in the cost per read as stride increases. Finally, use randomized pointer chasing to measure cache capacity and latency at each level. Compare measured and documented hardware parameters and use them to explain the traversal time ratios. The extension exercise applies blocking to matrix transposition to exploit spatial locality.

## Audience and Prerequisites

You should know C, arrays, and pointers. This chapter runs on a single CPU thread and introduces its performance concepts from the ground up.

Review memory hierarchies and locality before starting. The cache line size and cache capacities measured here inform the NEON blocking and packing in Chapter 3, false sharing in Chapter 4, and false sharing and array-section reductions in Chapter 5.

## Learning Objectives

- Explain locality and why memory levels closer to the processor are smaller and faster.
- Identify the sources of cache misses with the 3C model.
- Measure cache line size and cache capacity and access latency at each level.
- Use measured hardware parameters to explain runtime differences between traversal orders that perform the same amount of computation.
- Use blocking to exploit spatial locality.

## Lab Outline

The notebooks are in this directory, with reference implementations in `answer/`.

| Section | Description | Difficulty | Estimated Time | Notebook |
| -------- | ---------------------------------------- | ------ | -------- | ------------------------------------------------ |
| 2.1 Lab Project | Measuring the memory hierarchy and optimizing access with traversal order, stride, pointer chasing, and blocked transposition | ⭐⭐⭐ | 40–60 min | [02.01_arch_perf.ipynb](./02.01_arch_perf.ipynb) |

Reference implementation: [answer/transpose_ext_ref.c](./answer/transpose_ext_ref.c).

## Verified Online Lab Environments
| Lab Environment | Image Template | Python Kernel | Details |
| --- | --- | --- | --- |
| cann-learning-hub online notebooks | `cann_9.0.0_py3.11-A2-arm` | Python 3.11.15 | Use the online links where provided to open and run the notebooks. |
| CANNLab cloud development environment | `cann_9.0.0_py3.11-A2-arm` | Python 3.11.4 | Follow the [CANNLab Environment Guide](https://gitcode.com/cann/cann-learning-hub/blob/master/docs/CANNLab_env_experience_guide.md) to create an environment and run the notebooks. |

> For local use, install the required CANN release using the corresponding version of the [CANN Installation Guide](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/600alpha003/softwareinstall/instg/atlasdeploy_03_0001.html).

## Running the Labs

- This lab requires the standard C library and GCC. It runs without CANN, NEON, or threading libraries.
- The notebooks generate source files with `%%writefile`. Run cells from top to bottom using Shift+Enter.
- Focus on transition points and ratios. Timing varies with processor model, memory frequency, and system load.
- If pointer chasing suggests a different cache hierarchy from `lscpu`, check whether you are running on physical hardware, in a virtual machine, or in an emulator.
- The maintainers configure online lab links. Entries without a link currently show `-`.
