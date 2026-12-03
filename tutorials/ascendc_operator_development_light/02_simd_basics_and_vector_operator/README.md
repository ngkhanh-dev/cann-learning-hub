# Chapter 2: Ascend C SIMD Programming Basics and Vector Operator Development (A2/A3)

## Chapter Overview

This chapter follows the progression "understand the programming model → implement operators → support varying input scales." It begins by establishing a solid foundation in SIMD/SPMD execution and the Ascend C API hierarchy, then uses the Add operator to introduce the TPipe/TQue framework as well as manual memory allocation and synchronization management, followed by a basic Sigmoid implementation, generalized tiling design, and comprehensive vector operator practice.

## Prerequisites

- Complete Chapter 1 and be able to compile and run the Hello World sample.
- Familiarity with basic C/C++ memory operations, with the CANN toolchain and NPU runtime environment properly configured.

## Learning Objectives

- Understand hierarchical memory access, SIMD/SPMD execution, and the division of responsibilities across Ascend C APIs.
- Organize CopyIn, Compute, and CopyOut pipeline tasks using TPipe/TQue.
- Manually plan and allocate Unified Buffer (UB) memory and explicitly manage pipeline synchronization.
- Implement direct kernel function invocation and design generalized tiling strategies for diverse shapes, data types, and tail blocks.

## Notebooks and Online Labs

| Notebook | Online Lab |
| --- | --- |
| [02.01 Chapter Introduction](02.01_chapter_intro.ipynb) | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/ascendc_operator_development_light&scanFilePath=tutorials/ascendc_operator_development_light/02_simd_basics_and_vector_operator/02.01_chapter_intro.ipynb) |
| [02.02 SIMD Programming and Ascend C API Overview](02.02_simd_programming_and_ascendc_api_overview.ipynb) | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/ascendc_operator_development_light&scanFilePath=tutorials/ascendc_operator_development_light/02_simd_basics_and_vector_operator/02.02_simd_programming_and_ascendc_api_overview.ipynb) |
| [02.03 Vector Operator Development with TPipe/TQue](02.03_vector_operator_development_with_tpipe_tque.ipynb) | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/ascendc_operator_development_light&scanFilePath=tutorials/ascendc_operator_development_light/02_simd_basics_and_vector_operator/02.03_vector_operator_development_with_tpipe_tque.ipynb) |
| [02.04 Manual Memory Allocation and Synchronization Management](02.04_manual_memory_allocation_and_sync_management.ipynb) | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/ascendc_operator_development_light&scanFilePath=tutorials/ascendc_operator_development_light/02_simd_basics_and_vector_operator/02.04_manual_memory_allocation_and_sync_management.ipynb) |
| [02.05 Kernel Function Practice](02.05_kernel_function_practice.ipynb) | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/ascendc_operator_development_light&scanFilePath=tutorials/ascendc_operator_development_light/02_simd_basics_and_vector_operator/02.05_kernel_function_practice.ipynb) |
| [02.06 Generalized Tiling Design](02.06_generalized_tiling_design.ipynb) | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/ascendc_operator_development_light&scanFilePath=tutorials/ascendc_operator_development_light/02_simd_basics_and_vector_operator/02.06_generalized_tiling_design.ipynb) |
| [02.07 Vector Operator Development Practice](02.07_vector_operator_practice.ipynb) | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/ascendc_operator_development_light&scanFilePath=tutorials/ascendc_operator_development_light/02_simd_basics_and_vector_operator/02.07_vector_operator_practice.ipynb) |

## Files and Execution Instructions

Study the notebooks in filename-prefix order, starting with `.01` for the chapter introduction. Launch and run the notebooks from this chapter directory. In this chapter, `images/` stores course figures, `src/` contains companion source code, and `answer/` holds reference solutions. Runtime-generated `Sources/` or `output/` directories are kept separate from repository companion resources. Complete the TODO code sections in the exercises before executing verification.

[Back to Tutorial Table of Contents](../README.md)
