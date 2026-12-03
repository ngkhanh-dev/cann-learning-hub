# Ascend C Operator Development Tutorial Series

This tutorial guides you through the end-to-end workflow of developing high-performance Ascend C operators for Ascend NPUs. It covers foundational operator concepts, kernel function development, engineering-grade templated tiling programming, high-level APIs for matrix multiplication, fused operators, operator debugging, and performance optimization, helping developers systematically master Ascend C operator development.

The tutorial is organized by chapters, and each chapter includes the following materials:
- Notebooks: Contains course concepts and hands-on exercises suitable for self-study or instructor-led teaching. They can be run on the lightweight notebook environment provided by GitCode, or locally by setting up JupyterLab.
- SRC: Contains all course source code for developers to download and modify.
- PPT (Under Construction): Contains lecture slides for each lesson.

## Target Audience

- Developers looking to learn and master Ascend C operator programming
- AI algorithm engineers, C/C++ developers, and operator development engineers

## Prerequisites

Before starting this tutorial, it is recommended to complete the following preparation:

- Read the `cann_basics` section in the [cann-learning-hub Quick Start](https://gitcode.com/cann/cann-learning-hub/quick_start) to understand AI fundamentals, NPU hardware architecture, and the CANN software stack
- Have a solid foundation in C/C++ programming
- Understand basic concepts of parallel programming

## Overall Learning Objectives

- Master Ascend C kernel function development and invocation, and understand its programming paradigm and API system
- Master engineering-grade operator development techniques, including templated tiling programming, `Tbuf`, and `Workspace` mechanisms
- Master matrix multiplication operator development using high-level APIs (MIX / Cube mode)
- Master typical fused operator development such as VV fusion and CV fusion
- Master Ascend C functional debugging methods and the performance optimization toolchain (`msProf`)

## Hardware and Software Compatibility

| Item | Requirement |
| --- | --- |
| Supported Hardware | Atlas A2 Training/Inference Series Products, Atlas A3 Training/Inference Series Products |
| CANN Version | 9.0.0 and above |
| Python | 3.11 |

## Online Experience Environments

This tutorial supports the following online experience environments:

| Environment | Image Template / Version | Python Kernel | Notes |
| --- | --- | --- | --- |
| cann-learning-hub Online Notebook | cann_9.0.0_py3.11-A2-arm | Python 3.11.15 | Click the "Try Online" links in the notebook tables below to open and run directly |
| CANNLab Cloud Development Environment | cann_9.0.0_py3.11-A2-arm | Python 3.11.4 | Refer to the [CANNLab Environment Experience Guide](https://gitcode.com/cann/cann-learning-hub/blob/master/docs/CANNLab_env_experience_guide.md) to create a CANNLab environment and run notebooks |

> **Note:** For offline local execution, you must install the compatible CANN software yourself. Please refer to the [CANN Installation Guide](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/600alpha003/softwareinstall/instg/atlasdeploy_03_0001.html) and select the documentation matching your CANN version.

## Ascend C Operator Development Series (Beginner)

### Chapter 1: A High-Performance Operator Development Language for Ascend NPUs

| Notebook | Link | Status |
|--|--|--|
| 1.1 Chapter Introduction | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/ascendc_operator_development&scanFilePath=tutorials/ascendc_operator_development/01_basic_overview/01.01_chapter_intro.ipynb) | ✅ Published |
| 1.2 AI and Operator Fundamentals | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/ascendc_operator_development&scanFilePath=tutorials/ascendc_operator_development/01_basic_overview/01.02_ai_and_operator_basics.ipynb) | ✅ Published |
| 1.3 CANN Architecture and Ascend NPU Principles | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/ascendc_operator_development&scanFilePath=tutorials/ascendc_operator_development/01_basic_overview/01.03_cann_arch_ascend_npu_principle.ipynb) | ✅ Published |
| 1.4 Basic Concepts of Ascend C Operator Development | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/ascendc_operator_development&scanFilePath=tutorials/ascendc_operator_development/01_basic_overview/01.04_ascend_c_op_dev_basic_concepts.ipynb) | ✅ Published |
| 1.5 Chapter Practice | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/ascendc_operator_development&scanFilePath=tutorials/ascendc_operator_development/01_basic_overview/01.05_chapter_practice.ipynb) | ✅ Published |

### Chapter 2: Ascend C Operator Development Fundamentals

| Notebook | Link | Status |
|--|--|--|
| 2.1 Chapter Introduction | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/ascendc_operator_development&scanFilePath=tutorials/ascendc_operator_development/02_AscendC_basic/02.01_chapter_intro.ipynb) | ✅ Published |
| 2.2 Ascend C "Hello World" | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/ascendc_operator_development&scanFilePath=tutorials/ascendc_operator_development/02_AscendC_basic/02.02_HelloWorld.ipynb) | ✅ Published |
| 2.3 Ascend C Programming Paradigm and API Introduction | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/ascendc_operator_development&scanFilePath=tutorials/ascendc_operator_development/02_AscendC_basic/02.03_ascendc_programming_paradigm_and_api_introduction.ipynb) | ✅ Published |
| 2.4 Kernel Functions Based on the Add Operator | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/ascendc_operator_development&scanFilePath=tutorials/ascendc_operator_development/02_AscendC_basic/02.04_introduction_to_kernel_functions_based_on_add_operator.ipynb) | ✅ Published |
| 2.5 Chapter Practice | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/ascendc_operator_development&scanFilePath=tutorials/ascendc_operator_development/02_AscendC_basic/02.05_chapter_test.ipynb) | ✅ Published |

## Ascend C Operator Development Series (Intermediate)

### Chapter 3: Vector Operator Development

| Notebook | Link | Status |
|--|--|--|
| 3.1 Chapter Introduction | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/ascendc_operator_development&scanFilePath=tutorials/ascendc_operator_development/03_intermediate_vector_operator_development/03.01_chapter_intro.ipynb) | ✅ Published |
| 3.2 Engineering-Grade Operator Development Introduction | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/ascendc_operator_development&scanFilePath=tutorials/ascendc_operator_development/03_intermediate_vector_operator_development/03.02_operator_engineering_intro.ipynb) | ✅ Published |
| 3.3 aclnn and pybind Invocation | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/ascendc_operator_development&scanFilePath=tutorials/ascendc_operator_development/03_intermediate_vector_operator_development/03.03_acl_pybind_call.ipynb) | ✅ Published |
| 3.4 Generalized Tiling Design | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/ascendc_operator_development&scanFilePath=tutorials/ascendc_operator_development/03_intermediate_vector_operator_development/03.04_generalized_tiling_design.ipynb) | ✅ Published |
| 3.5 Templated Tiling Programming, Attributes, Tbuf, and Workspace Usage | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/ascendc_operator_development&scanFilePath=tutorials/ascendc_operator_development/03_intermediate_vector_operator_development/03.05_tiling_template_attr_tbuf_workspace.ipynb) | ✅ Published |
| 3.6 Chapter Practice | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/ascendc_operator_development&scanFilePath=tutorials/ascendc_operator_development/03_intermediate_vector_operator_development/03.06_chapter_practice.ipynb) | ✅ Published |

### Chapter 4: Matrix Operator Development

| Notebook | Link | Status |
|--|--|--|
| 4.1 Chapter Introduction | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/ascendc_operator_development&scanFilePath=tutorials/ascendc_operator_development/04_matmul_basic/04.01_chapter_intro.ipynb) | ✅ Published |
| 4.2 Matrix Multiplication Introduction | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/ascendc_operator_development&scanFilePath=tutorials/ascendc_operator_development/04_matmul_basic/04.02_matrix_multiplication_introduction.ipynb) | ✅ Published |
| 4.3 Matrix Multiplication Operator Development with High-Level APIs | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/ascendc_operator_development&scanFilePath=tutorials/ascendc_operator_development/04_matmul_basic/04.03_matrix_multiplication_operator_development_with_high_level_api.ipynb) | ✅ Published |
| 4.4 Chapter Practice | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/ascendc_operator_development&scanFilePath=tutorials/ascendc_operator_development/04_matmul_basic/04.04_chapter_test.ipynb) | ✅ Published |

### Chapter 5: Fused Operator Development

| Notebook | Link | Status |
|--|--|--|
| 5.1 Chapter Introduction | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/ascendc_operator_development&scanFilePath=tutorials/ascendc_operator_development/05_fused_operator_development/05.01_chapter_intro.ipynb) | ✅ Published |
| 5.2 Fused Operator Concepts | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/ascendc_operator_development&scanFilePath=tutorials/ascendc_operator_development/05_fused_operator_development/05.02_fused_operator_concept_intro.ipynb) | ✅ Published |
| 5.3 VV Fused Operator Development | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/ascendc_operator_development&scanFilePath=tutorials/ascendc_operator_development/05_fused_operator_development/05.03_vv_fused_operator_development.ipynb) | ✅ Published |
| 5.4 CV Fused Operator Development | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/ascendc_operator_development&scanFilePath=tutorials/ascendc_operator_development/05_fused_operator_development/05.04_cv_fused_operator_development.ipynb) | ✅ Published |
| 5.5 Chapter Practice | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/ascendc_operator_development&scanFilePath=tutorials/ascendc_operator_development/05_fused_operator_development/05.05_chapter_practice.ipynb) | ✅ Published |

### Chapter 6: CANN Open-Source Operator Repository — One-Stop Platform for All-Scenario Ascend NPU Heterogeneous Computing Operator Development, Verification, and Contribution

| Notebook | Link | Status |
|--|--|--|
| 6.1 Chapter Introduction | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/ascendc_operator_development&scanFilePath=tutorials/ascendc_operator_development/06_opensource_repo_operator_intro_and_contribution/06.01_chapter_intro.ipynb) | ✅ Published |
| 6.2 Open-Source Repository Overview and Verification | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/ascendc_operator_development&scanFilePath=tutorials/ascendc_operator_development/06_opensource_repo_operator_intro_and_contribution/06.02_opensource_repo_intro_and_verification.ipynb) | ✅ Published |
| 6.3 Operator Development Based on the Open-Source Repository | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/ascendc_operator_development&scanFilePath=tutorials/ascendc_operator_development/06_opensource_repo_operator_intro_and_contribution/06.03_operator_development_based_on_opensource_repo.ipynb) | ✅ Published |
| 6.4 Writing and Verifying Unit Tests (UT) | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/ascendc_operator_development&scanFilePath=tutorials/ascendc_operator_development/06_opensource_repo_operator_intro_and_contribution/06.04_ut_st_writing_and_verification.ipynb) | ✅ Published |
| 6.5 Chapter Practice | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/ascendc_operator_development&scanFilePath=tutorials/ascendc_operator_development/06_opensource_repo_operator_intro_and_contribution/06.05_chapter_practice.ipynb) | ✅ Published |

## Ascend C Operator Development Series (Advanced)
### Chapter 7: Ascend C Operator Functional Debugging

| Notebook | Link | Status |
|--|--|--|
| 7.1 Chapter Introduction | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/ascendc_operator_development&scanFilePath=tutorials/ascendc_operator_development/07_Troubleshooting/07.01_chapter_intro.ipynb) | ✅ Published |
| 7.2 CPU-Domain Twin Debugging | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/ascendc_operator_development&scanFilePath=tutorials/ascendc_operator_development/07_Troubleshooting/07.02_CPU_Debugging_Overview.ipynb) | ✅ Published |
| 7.3 NPU-Domain On-Board Debugging | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/ascendc_operator_development&scanFilePath=tutorials/ascendc_operator_development/07_Troubleshooting/07.03_NPU_On-Board_Debugging.ipynb) | ✅ Published |
| 7.4 Typical Issues in Ascend C Operator Development | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/ascendc_operator_development&scanFilePath=tutorials/ascendc_operator_development/07_Troubleshooting/07.04_Typical_Issues_in_AscendC_Operator_Development.ipynb) | ✅ Published |
| 7.5 Chapter Practice | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/ascendc_operator_development&scanFilePath=tutorials/ascendc_operator_development/07_Troubleshooting/07.05_chapter_test.ipynb) | ✅ Published |


### Chapter 8: Ascend C Operator Performance Optimization

| Notebook | Link | Status |
|--|--|--|
| 8.1 Chapter Introduction | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/ascendc_operator_development&scanFilePath=tutorials/ascendc_operator_development/08_performance_optimization/08.01_chapter_intro.ipynb) | ✅ Published |
| 8.2 msProf Profiling Tool Usage Tips | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/ascendc_operator_development&scanFilePath=tutorials/ascendc_operator_development/08_performance_optimization/08.02_profiling_tool_usage.ipynb) | ✅ Published |
| 8.3 Simulation Analysis | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/ascendc_operator_development&scanFilePath=tutorials/ascendc_operator_development/08_performance_optimization/08.03_simulation_analysis.ipynb) | ✅ Published |
| 8.4 Typical Examples of Ascend C Operator Performance Optimization | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/ascendc_operator_development&scanFilePath=tutorials/ascendc_operator_development/08_performance_optimization/08.04_ascendc_op_perf_optimization_demo.ipynb) | ✅ Published |
| 8.5 Chapter Practice | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/ascendc_operator_development&scanFilePath=tutorials/ascendc_operator_development/08_performance_optimization/08.05_chapter_practice.ipynb) | ✅ Published |

### Chapter 9: Ascend C Operator Development Practice

 | Notebook | Link | Status |
 |--|--|--|
 | 9.1 Vector Operator Development Practice | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/ascendc_operator_development&scanFilePath=tutorials/ascendc_operator_development/09_course_practice/09.01_vector_ops_practice.ipynb) | ✅ Published |
