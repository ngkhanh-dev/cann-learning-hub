# Ascend C Operator Development Tutorial Series (Direct Kernel Invocation)

This tutorial guides you through high-performance Ascend C operator development for Ascend NPUs, covering operator kernel functions, operator compilation, tiling computation, matrix operator development, Cube-Vector (CV) fused operator development, operator debugging and performance tuning, and AclGraph graph-capture compilation and execution.

The tutorial is organized by chapter, and each chapter includes:

- Notebooks: Course concepts and exercises suitable for self-paced study or instructor-led teaching; runnable in lightweight notebooks provided by GitCode or in a local JupyterLab environment.
- src: Course source code available for developers to download and modify.

## Target Audience

- Developers who want to understand and master Ascend C operator programming
- AI algorithm engineers, C/C++ developers, and operator development engineers

## Prerequisites

Before starting this tutorial, we recommend completing the following preparation:

- Read the `cann_basics` section in [cann-learning-hub Quick Start](https://gitcode.com/cann/cann-learning-hub/tree/master/quick_start) to understand AI fundamentals, NPU hardware architecture, and the CANN software stack
- Have a working foundation in C/C++ programming
- Understand the basic concepts of parallel programming

## Hardware and Software Requirements

| Item | Requirement |
| --------- | ------------------------------------------------------ |
| Supported Hardware | Atlas A2 Training/Inference Series, Atlas A3 Training/Inference Series |
| CANN Version | 9.0.0 or later |
| Python | 3.11 |

## Online Experience Environments

This tutorial supports the following online experience environments:

| Environment | Image Template / Version | Python Kernel | Notes |
| ----------------------------------- | ------------------------ | -------------- | -------------------------------------------------------------------------------------------------------------------------------------------------- |
| cann-learning-hub Online Notebook | cann_9.0.0_py3.11-A2-arm | Python 3.11.15 | Click the "Try Online" links in the notebook tables below to open and run directly |
| CANNLab Cloud Dev Environment | cann_9.0.0_py3.11-A2-arm | Python 3.11.4 | Follow the [CANNLab Environment Guide](https://gitcode.com/cann/cann-learning-hub/blob/master/docs/CANNLab_env_experience_guide.md) to create a CANNLab environment and run the notebooks |

> **Note:** For offline local execution, you must install the matching CANN software yourself. Refer to the [CANN Installation Guide](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/600alpha003/softwareinstall/instg/atlasdeploy_03_0001.html) and select the documentation for your corresponding CANN version.

## Course Navigation

The course is organized into the following eight chapters. Start each chapter by reading the chapter introduction, then follow the numbered notebooks in order. Set the chapter directory containing the notebook as your working directory to avoid relative resource path resolution errors.

### Chapter 1: Fundamentals of Operator Development

| Notebook | Try Online | Status |
| --------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | --------- |
| [01.01 Chapter Introduction](01_basic_overview/01.01_chapter_intro.ipynb) | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/ascendc_operator_development_light&scanFilePath=tutorials/ascendc_operator_development_light/01_basic_overview/01.01_chapter_intro.ipynb) | ✅ Published |
| [01.02 AI and Operator Fundamentals](01_basic_overview/01.02_ai_and_operator_basics.ipynb) | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/ascendc_operator_development_light&scanFilePath=tutorials/ascendc_operator_development_light/01_basic_overview/01.02_ai_and_operator_basics.ipynb) | ✅ Published |
| [01.03 CANN Architecture and Ascend NPU Principles](01_basic_overview/01.03_cann_arch_ascend_npu_principle.ipynb) | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/ascendc_operator_development_light&scanFilePath=tutorials/ascendc_operator_development_light/01_basic_overview/01.03_cann_arch_ascend_npu_principle.ipynb) | ✅ Published |
| [01.04 Basic Concepts of Ascend C Operator Development](01_basic_overview/01.04_ascend_c_op_dev_basic_concepts.ipynb) | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/ascendc_operator_development_light&scanFilePath=tutorials/ascendc_operator_development_light/01_basic_overview/01.04_ascend_c_op_dev_basic_concepts.ipynb) | ✅ Published |
| [01.05 Ascend C Hello World](01_basic_overview/01.05_HelloWorld.ipynb) | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/ascendc_operator_development_light&scanFilePath=tutorials/ascendc_operator_development_light/01_basic_overview/01.05_HelloWorld.ipynb) | ✅ Published |
| [01.06 Chapter Practice](01_basic_overview/01.06_chapter_practice.ipynb) | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/ascendc_operator_development_light&scanFilePath=tutorials/ascendc_operator_development_light/01_basic_overview/01.06_chapter_practice.ipynb) | ✅ Published |

### Chapter 2: Ascend C SIMD Programming Fundamentals and Vector Operator Development

| Notebook | Try Online | Status |
| ----------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------- |
| [02.01 Chapter Introduction](02_simd_basics_and_vector_operator/02.01_chapter_intro.ipynb) | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/ascendc_operator_development_light&scanFilePath=tutorials/ascendc_operator_development_light/02_simd_basics_and_vector_operator/02.01_chapter_intro.ipynb) | ✅ Published |
| [02.02 Overview of SIMD Programming and Ascend C APIs](02_simd_basics_and_vector_operator/02.02_simd_programming_and_ascendc_api_overview.ipynb) | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/ascendc_operator_development_light&scanFilePath=tutorials/ascendc_operator_development_light/02_simd_basics_and_vector_operator/02.02_simd_programming_and_ascendc_api_overview.ipynb) | ✅ Published |
| [02.03 TPipe/TQue Programming Framework and Vector Operator Development](02_simd_basics_and_vector_operator/02.03_vector_operator_development_with_tpipe_tque.ipynb) | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/ascendc_operator_development_light&scanFilePath=tutorials/ascendc_operator_development_light/02_simd_basics_and_vector_operator/02.03_vector_operator_development_with_tpipe_tque.ipynb) | ✅ Published |
| [02.04 Manual Memory Allocation and Synchronization Management](02_simd_basics_and_vector_operator/02.04_manual_memory_allocation_and_sync_management.ipynb) | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/ascendc_operator_development_light&scanFilePath=tutorials/ascendc_operator_development_light/02_simd_basics_and_vector_operator/02.04_manual_memory_allocation_and_sync_management.ipynb) | ✅ Published |
| [02.05 Kernel Function Practice](02_simd_basics_and_vector_operator/02.05_kernel_function_practice.ipynb) | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/ascendc_operator_development_light&scanFilePath=tutorials/ascendc_operator_development_light/02_simd_basics_and_vector_operator/02.05_kernel_function_practice.ipynb) | ✅ Published |
| [02.06 Generalized Tiling Design](02_simd_basics_and_vector_operator/02.06_generalized_tiling_design.ipynb) | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/ascendc_operator_development_light&scanFilePath=tutorials/ascendc_operator_development_light/02_simd_basics_and_vector_operator/02.06_generalized_tiling_design.ipynb) | ✅ Published |
| [02.07 Vector Operator Development Practice](02_simd_basics_and_vector_operator/02.07_vector_operator_practice.ipynb) | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/ascendc_operator_development_light&scanFilePath=tutorials/ascendc_operator_development_light/02_simd_basics_and_vector_operator/02.07_vector_operator_practice.ipynb) | ✅ Published |

### Chapter 3: Ascend C SIMD Matrix Operator Programming

| Notebook | Try Online | Status |
| ------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | --------- |
| [03.01 Chapter Introduction](03_simd_cube_operator/03.01_chapter_intro.ipynb) | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/ascendc_operator_development_light&scanFilePath=tutorials/ascendc_operator_development_light/03_simd_cube_operator/03.01_chapter_intro.ipynb) | ✅ Published |
| [03.02 Introduction to Matrix Multiplication](03_simd_cube_operator/03.02_introduction_to_matrix_multiplication.ipynb) | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/ascendc_operator_development_light&scanFilePath=tutorials/ascendc_operator_development_light/03_simd_cube_operator/03.02_introduction_to_matrix_multiplication.ipynb) | ✅ Published |
| [03.03 Matrix Multiplication Operator Development with High-Level APIs](03_simd_cube_operator/03.03_matrix_multiplication_operator_development_with_high_level_api.ipynb) | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/ascendc_operator_development_light&scanFilePath=tutorials/ascendc_operator_development_light/03_simd_cube_operator/03.03_matrix_multiplication_operator_development_with_high_level_api.ipynb) | ✅ Published |
| [03.04 Matmul Comprehensive Practice](03_simd_cube_operator/03.04_matmul_practice.ipynb) | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/ascendc_operator_development_light&scanFilePath=tutorials/ascendc_operator_development_light/03_simd_cube_operator/03.04_matmul_practice.ipynb) | ✅ Published |

### Chapter 4: Ascend C SIMD Fused Operator Programming

| Notebook | Try Online | Status |
| -------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------- |
| [04.01 Chapter Introduction](04_simd_mix_operator/04.01_chapter_intro.ipynb) | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/ascendc_operator_development_light&scanFilePath=tutorials/ascendc_operator_development_light/04_simd_mix_operator/04.01_chapter_intro.ipynb) | ✅ Published |
| [04.02 Introduction to Fused Operator Concepts](04_simd_mix_operator/04.02_fused_operator_concept_intro.ipynb) | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/ascendc_operator_development_light&scanFilePath=tutorials/ascendc_operator_development_light/04_simd_mix_operator/04.02_fused_operator_concept_intro.ipynb) | ✅ Published |
| [04.03 CV Fused Operator Development](04_simd_mix_operator/04.03_cv_fused_operator_development.ipynb) | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/ascendc_operator_development_light&scanFilePath=tutorials/ascendc_operator_development_light/04_simd_mix_operator/04.03_cv_fused_operator_development.ipynb) | ✅ Published |
| [04.04 CV Fused Operator Practice](04_simd_mix_operator/04.04_cv_fused_operator_practice.ipynb) | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/ascendc_operator_development_light&scanFilePath=tutorials/ascendc_operator_development_light/04_simd_mix_operator/04.04_cv_fused_operator_practice.ipynb) | ✅ Published |

### Chapter 5: Ascend C Debugging and Performance Profiling

| Notebook | Try Online | Status |
| --------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------- |
| [05.01 Chapter Introduction](05_debug_and_profile/05.01_chapter_intro.ipynb) | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/ascendc_operator_development_light&scanFilePath=tutorials/ascendc_operator_development_light/05_debug_and_profile/05.01_chapter_intro.ipynb) | ✅ Published |
| [05.02 NPU On-Board Debugging](05_debug_and_profile/05.02_NPU_On-Board_Debugging.ipynb) | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/ascendc_operator_development_light&scanFilePath=tutorials/ascendc_operator_development_light/05_debug_and_profile/05.02_NPU_On-Board_Debugging.ipynb) | ✅ Published |
| [05.03 On-Board Operator Performance Tuning](05_debug_and_profile/05.03_profiling_tool_usage.ipynb) | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/ascendc_operator_development_light&scanFilePath=tutorials/ascendc_operator_development_light/05_debug_and_profile/05.03_profiling_tool_usage.ipynb) | ✅ Published |
| [05.04 Operator Simulation Profiling and Tuning](05_debug_and_profile/05.04_simulation_analysis.ipynb) | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/ascendc_operator_development_light&scanFilePath=tutorials/ascendc_operator_development_light/05_debug_and_profile/05.04_simulation_analysis.ipynb) | ✅ Published |

### Chapter 6: Ascend C SIMD Best Practices

| Notebook | Try Online | Status |
| ----------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | --------- |
| [06.01 Chapter Introduction](06_simd_best_practices/06.01_chapter_intro.ipynb) | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/ascendc_operator_development_light&scanFilePath=tutorials/ascendc_operator_development_light/06_simd_best_practices/06.01_chapter_intro.ipynb) | ✅ Published |
| [06.02 Operator Performance Optimization Best Practices](06_simd_best_practices/06.02_best_practice.ipynb) | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/ascendc_operator_development_light&scanFilePath=tutorials/ascendc_operator_development_light/06_simd_best_practices/06.02_best_practice.ipynb) | ✅ Published |

### Chapter 7: Ascend C Single-Operator Invocation in PyTorch

| Notebook | Try Online | Status |
| ----------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------- |
| [07.01 Chapter Introduction](07_pytorch_single_operator_call/07.01_chapter_intro.ipynb) | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/ascendc_operator_development_light&scanFilePath=tutorials/ascendc_operator_development_light/07_pytorch_single_operator_call/07.01_chapter_intro.ipynb) | ✅ Published |
| [07.02 Direct Kernel Invocation in PyTorch](07_pytorch_single_operator_call/07.02_kernel_pytorch_call.ipynb) | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/ascendc_operator_development_light&scanFilePath=tutorials/ascendc_operator_development_light/07_pytorch_single_operator_call/07.02_kernel_pytorch_call.ipynb) | ✅ Published |
| [07.03 Comprehensive Practice on PyTorch Operator Invocation](07_pytorch_single_operator_call/07.03_pytorch_operator_practice.ipynb) | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/ascendc_operator_development_light&scanFilePath=tutorials/ascendc_operator_development_light/07_pytorch_single_operator_call/07.03_pytorch_operator_practice.ipynb) | ✅ Published |

### Chapter 8: Ascend C Operator Graph Integration

| Notebook | Try Online | Status |
| ------------------------------------------------------------------------------------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------- |
| [08.01 Chapter Introduction](08_operator_graph_integration/08.01_chapter_intro.ipynb) | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/ascendc_operator_development_light&scanFilePath=tutorials/ascendc_operator_development_light/08_operator_graph_integration/08.01_chapter_intro.ipynb) | ✅ Published |
| [08.02 AclGraph Graph-Capture Compilation and Execution](08_operator_graph_integration/08.02_aclgraph_compile_launch.ipynb) | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/ascendc_operator_development_light&scanFilePath=tutorials/ascendc_operator_development_light/08_operator_graph_integration/08.02_aclgraph_compile_launch.ipynb) | ✅ Published |
