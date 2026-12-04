# Chapter 3. ARM NEON SIMD Programming

## Overview

This chapter introduces data-level parallelism: one instruction processes multiple elements on a CPU core. The theory covers NEON registers and vector types, six instruction categories (memory, arithmetic, comparison, conversion and rounding, bitwise, and logical), and optimization methods that apply beyond these examples.

Seven labs progress from scalar code to vectorized code, structured memory access, and combined optimizations. AXPY introduces vectorization and GEMV introduces reduction, multiple accumulators, and unrolling. Four image exercises (RGB↔BGR, white balance, RGB-to-grayscale, and YUV-to-RGB) cover interleaving, widening, and fixed-point arithmetic. The final single-core GEMM applies the memory parameters measured in Chapter 2 in five stages: scalar baseline, NEON vectorization, 4×4 register blocking, cache blocking across three dimensions, and packing B tiles.

Each version adds one technique and one results row so its effects can be compared with the previous version. Every version is validated with a relative tolerance that scales with accumulation length, since floating-point addition is not associative.

## Audience and Prerequisites

You should know C, arrays, and pointers. Complete Chapter 2 first. The cache blocking and packing labs use the cache line size and capacities measured there.

The labs run on one CPU thread. Chapter 5 adds OpenMP parallelism to the GEMM implementation developed here.

## Learning Objectives

- Match NEON registers and vector types and choose intrinsics for the element type.
- Explain and use memory, arithmetic, comparison, conversion, bitwise, and logical instructions.
- Vectorize common algorithms and handle tails, alignment, and interleaving correctly.
- Explain how multiple accumulators break dependency chains, cache blocking improves arithmetic intensity, and packing makes memory access more contiguous.
- Verify vectorized outputs and quantify performance changes.
- Measure, identify the cause of a bottleneck, optimize, and verify.

## Lab Outline

The notebooks are in this directory.

| Section | Description | Difficulty | Estimated Time | Notebook |
| -------- | --------------------------------------------- | ------- | -------- | ------------------------------------------------------ |
| 3.1 Lab 1 | AXPY (y ← a·x + y): serial baseline, NEON vectorization, and loop unrolling | ⭐ | 20–30 min | [03.01_axpy.ipynb](./03.01_axpy.ipynb) |
| 3.2 Lab 2 | GEMV with NEON reductions, multiple accumulators, and register blocking | ⭐⭐ | 30–40 min | [03.02_gemv.ipynb](./03.02_gemv.ipynb) |
| 3.3 Lab 3 | RGB-to-BGR channel rearrangement with structured memory operations and deinterleaving | ⭐⭐ | 20–30 min | [03.03_rgb2bgr.ipynb](./03.03_rgb2bgr.ipynb) |
| 3.4 Lab 4 | Gray World white balance: interleaved input, statistics, gains, and writeback | ⭐⭐⭐ | 30–40 min | [03.04_whitebalance.ipynb](./03.04_whitebalance.ipynb) |
| 3.5 Lab 5 | RGB-to-grayscale conversion with type widening and fixed-point arithmetic | ⭐⭐ | 30–40 min | [03.05_rgb2gray.ipynb](./03.05_rgb2gray.ipynb) |
| 3.6 Lab 6 | YUV420-to-RGB format conversion | ⭐⭐⭐ | 40–50 min | [03.06_yuv2rgb.ipynb](./03.06_yuv2rgb.ipynb) |
| 3.7 Lab Project | GEMM (C = A · B) with five stages of optimization | ⭐⭐⭐⭐ | 60–90 min | [03.07_gemm.ipynb](./03.07_gemm.ipynb) |

> Complete the labs in order. Lab 2 builds on Lab 1, and the project uses the first six labs.


## Verified Online Lab Environments
| Lab Environment | Image Template | Python Kernel | Details |
| --- | --- | --- | --- |
| cann-learning-hub online notebooks | `cann_9.0.0_py3.11-A2-arm` | Python 3.11.15 | Use the online links where provided to open and run the notebooks. |
| CANNLab cloud development environment | `cann_9.0.0_py3.11-A2-arm` | Python 3.11.4 | Follow the [CANNLab Environment Guide](https://gitcode.com/cann/cann-learning-hub/blob/master/docs/CANNLab_env_experience_guide.md) to create an environment and run the notebooks. |

> For local use, install the required CANN release using the corresponding version of the [CANN Installation Guide](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/600alpha003/softwareinstall/instg/atlasdeploy_03_0001.html).

## Running the Labs

- These labs require AArch64 and NEON. Confirm that `uname -m` returns `aarch64`.
- The notebooks generate source files with `%%writefile`. Run cells from top to bottom using Shift+Enter.
- Time and verify every version in the same run so they use identical data and environment conditions.
- The relative tolerance scales with accumulation length. Changing the addition order through vectorization can introduce small deviations from scalar summation.
- Use relative changes across versions and explain their causes. Speedup depends on the processor, compiler, and system load.
- Attempt the hands-on exercises and review questions before continuing.
- The maintainers configure online lab links. Entries without a link currently show `-`.
