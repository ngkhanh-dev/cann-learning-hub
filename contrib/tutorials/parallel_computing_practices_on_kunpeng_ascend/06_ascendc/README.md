# Chapter 6. Ascend C Operator Development

## Overview

This chapter covers Ascend AI processor architecture, CANN software layers, and the Ascend C host–device model, including kernel qualifiers, launch syntax, asynchronous submission, and SPMD. It also covers the CopyIn–Compute–CopyOut pipeline, two-level partitioning, vector and reduction APIs, operator fusion, and matrix computation with the Cube unit.

Seven labs build on one another. Hello World establishes the heterogeneous execution workflow. Vector addition introduces the three-stage pipeline and two-level partitioning. ReduceSum combines intra-core and cross-core reduction. Sigmoid compares manual code with a high-level API and evaluates precision. A three-operator expression, `y = σ(a·x + b) ⊙ v`, is implemented in four increasingly fused versions to compare predicted and measured memory traffic gains. MatMul compares AIV vector execution with the high-level Cube Matmul API. The final Softmax project combines reductions, numerical stability, and fusion across five controlled versions.

## Audience and Prerequisites

You should know C or C++ and have completed the CPU parallel programming in Chapters 2–5. The memory hierarchy and work partitioning inform the on-chip buffer calculations and two-level splits used here.

Prior Ascend experience is optional. You should be able to read basic C++ classes and templates.

## Learning Objectives

- Explain the Scalar, Vector, and Cube units, on-chip memory hierarchy, and CANN software layers.
- Write, compile, and run Ascend C kernels. Explain kernel qualifiers, the three launch arguments, and asynchronous submission.
- Use the SPMD model and `GetBlockIdx()` to partition data across cores.
- Implement CopyIn–Compute–CopyOut and choose between TQue and TBuf.
- Partition work across and within cores, handle tail cores and tiles and alignment, and overlap transfers and computation with double buffering.
- Implement hierarchical reductions and avoid intermediate overflow and output quantization errors.
- Calculate memory traffic before and after fusion and explain the expected upper bound and trade-offs.
- Use the high-level Matmul API on Cube and compare GFLOPS with a vector implementation.

## Lab Outline

The notebooks are in this directory.

| Section | Description | Difficulty | Estimated Time | Notebook |
| -------- | ------------------------------ | -------- | -------- | ---------------------------------------------------- |
| 6.1 Lab 1 | Ascend C Hello World: heterogeneous execution and kernels | ⭐ | 25–35 min | [06.01_hello_world.ipynb](./06.01_hello_world.ipynb) |
| 6.2 Lab 2 | Vector Add: three-stage pipeline and multicore partitioning | ⭐⭐⭐ | 50–60 min | [06.02_vector_add.ipynb](./06.02_vector_add.ipynb) |
| 6.3 Lab 3 | ReduceSum: intra-core and cross-core reduction | ⭐⭐⭐⭐ | 50–60 min | [06.03_reduce_sum.ipynb](./06.03_reduce_sum.ipynb) |
| 6.4 Lab 4 | Sigmoid: high-level APIs and precision trade-offs | ⭐⭐⭐ | 50–60 min | [06.04_sigmoid.ipynb](./06.04_sigmoid.ipynb) |
| 6.5 Lab 5 | Operator fusion to reduce memory traffic | ⭐⭐⭐ | 40–50 min | [06.05_fusion.ipynb](./06.05_fusion.ipynb) |
| 6.6 Lab 6 | MatMul: from the Vector unit to the Cube unit | ⭐⭐⭐⭐ | 50–60 min | [06.06_matmul.ipynb](./06.06_matmul.ipynb) |
| 6.7 Lab Project | Combining reduction, numerical stability, and fusion in Softmax | ⭐⭐⭐⭐⭐ | 60–70 min | [06.07_softmax.ipynb](./06.07_softmax.ipynb) |

> Complete the labs in order. Lab 1 establishes the build, execution, and debugging workflow, and Lab 2 establishes the three-stage pipeline.

## Verified Online Lab Environments
| Lab Environment | Image Template | Python Kernel | Details |
| --- | --- | --- | --- |
| cann-learning-hub online notebooks | `cann_9.0.0_py3.11-A2-arm` | Python 3.11.15 | Use the online links where provided to open and run the notebooks. |
| CANNLab cloud development environment | `cann_9.0.0_py3.11-A2-arm` | Python 3.11.4 | Follow the [CANNLab Environment Guide](https://gitcode.com/cann/cann-learning-hub/blob/master/docs/CANNLab_env_experience_guide.md) to create an environment and run the notebooks. |

> For local use, install the required CANN release using the corresponding version of the [CANN Installation Guide](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/600alpha003/softwareinstall/instg/atlasdeploy_03_0001.html).

## Running the Labs

- Verify that `npu-smi info` can see the device, `$ASCEND_TOOLKIT_HOME` is set, and `bisheng` is on `PATH`.
- If checks fail, rerun the environment preparation cell. If they still fail, run `source $ASCEND_TOOLKIT_HOME/set_env.sh` and restart the kernel.
- The notebooks write one `.asc` file in stages with `%%writefile`, ending with `main`. Run cells in order using Shift+Enter to produce a complete source file.
- Lab 1 compiles one `.asc` file directly with `bisheng`, then shows the CMake project workflow and compares their uses.
- Hello World output order can vary across cores under SPMD execution.
- Use the notebook's environment query to determine on-chip buffer capacity and available cores. Base buffer usage calculations on those measurements.
- Compare relative performance changes and their causes. Timings and GFLOPS vary with processor, CANN version, and system load.
- Attempt the hands-on exercises and review questions before continuing.
- The maintainers configure online lab links. Entries without a link currently show `-`.
