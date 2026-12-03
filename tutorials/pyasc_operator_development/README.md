# PyAsc Operator Development Tutorial Series

This tutorial series is the companion to the Ascend C Operator Development Tutorial Series, guiding you through **pyasc**—a high-performance Ascend NPU operator development approach built on native Python syntax. The pyasc programming interfaces map 1:1 to the Ascend C library interfaces, enabling you to develop operators using familiar Python syntax.

The tutorial is organized by chapter, with each chapter containing:
- **Notebooks**: Course concepts and practice exercises designed for self-study or instructor-led sessions. They can be run on the lightweight notebooks provided by GitCode, or locally by setting up JupyterLab.
- **SRC**: All source code used in the course, available for developers to download and modify.

> **Note:**
> - This tutorial **depends on the Ascend C Operator Development Tutorial Series as a prerequisite**. It is recommended to complete the first two chapters of the beginner Ascend C course to master fundamental operator concepts and kernel function development before starting this course.
> - This tutorial is currently validated on the Atlas A2 (910B) and Atlas A3 (910C) product series.

## Target Audience

- Developers who have completed the Ascend C Operator Development Tutorial Series (at least the first two beginner chapters).
- Developers familiar with Python programming who wish to develop Ascend operators using native Python syntax.
- Developers with a basic understanding of operator development concepts (kernel functions, tiling, data movement, pipeline synchronization, etc.).

## Overall Learning Objectives

- Master pyasc kernel function development and invocation, and understand the `@asc.jit` compilation mechanism.
- Master engineering-grade operator development based on the `TPipe`/`TQue` framework.
- Master developing MIX/Cube mode matrix operators using the high-level `Matmul` API.
- Master fused operator development.
- Master pyasc debugging interfaces (`printf`/`dump_tensor`) and performance tuning tools (`msprof op`).

## Hardware and Software Requirements

| Item | Requirement |
| --- | --- |
| Supported Hardware | Atlas A2 (910B), Atlas A3 (910C) |
| CANN Version | 8.5.0.alpha001 or later |
| pyasc Version | v1.1.0 or later |
| Python | 3.9–3.12 |
| CPU Architecture | aarch64 / x86_64 |

## Online Experience Environments

This tutorial supports the following online environments:

| Environment | Image Template / Version | Python Kernel | Notes |
| --- | --- | --- | --- |
| cann-learning-hub Online Notebook | cann_9.0.0_py3.11-A2-arm | Python 3.11.15 | Click the "Try Online" links in the notebook tables below to open and run directly |
| CANNLab Cloud Dev Environment | cann_9.0.0_py3.11-A2-arm | Python 3.11.4 | Refer to the [CANNLab Environment Experience Guide](../../docs/CANNLab_env_experience_guide.md) to create a CANNLab environment and run notebooks |

> **Note:** For offline local execution, you must install the compatible CANN software and pyasc yourself. See [Development Environment and Sample Execution](./01_pyasc_overview/01.04_environment_and_installation.ipynb) for details.

## Course Syllabus

### PyAsc Operator Development Series (Beginner)

#### Chapter 1: PyAsc Overview and Environment Setup

| Notebook | Link | Status |
|--|--|--|
| 1.1 Chapter Introduction | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/pyasc_operator_development&scanFilePath=tutorials/pyasc_operator_development/01_pyasc_overview/01.01_chapter_intro.ipynb) | ✅ Published |
| 1.2 PyAsc Positioning and Overall Architecture | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/pyasc_operator_development&scanFilePath=tutorials/pyasc_operator_development/01_pyasc_overview/01.02_pyasc_overview_and_architecture.ipynb) | ✅ Published |
| 1.3 Project Directory Layout | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/pyasc_operator_development&scanFilePath=tutorials/pyasc_operator_development/01_pyasc_overview/01.03_project_layout_and_first_run.ipynb) | ✅ Published |
| 1.4 Development Environment and Sample Execution | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/pyasc_operator_development&scanFilePath=tutorials/pyasc_operator_development/01_pyasc_overview/01.04_environment_and_installation.ipynb) | ✅ Published |
| 1.5 Chapter Practice | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/pyasc_operator_development&scanFilePath=tutorials/pyasc_operator_development/01_pyasc_overview/01.05_chapter_practice.ipynb) | ✅ Published |

#### Chapter 2: PyAsc Kernel Function Development Basics

| Notebook | Link | Status |
|--|--|--|
| 2.1 Chapter Introduction | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/pyasc_operator_development&scanFilePath=tutorials/pyasc_operator_development/02_kernel_function_basic/02.01_chapter_intro.ipynb) | ✅ Published |
| 2.2 PyAsc Programming Paradigm | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/pyasc_operator_development&scanFilePath=tutorials/pyasc_operator_development/02_kernel_function_basic/02.02_pyasc_programming_paradigm.ipynb) | ✅ Published |
| 2.3 Kernel Function Definition and JIT Compilation | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/pyasc_operator_development&scanFilePath=tutorials/pyasc_operator_development/02_kernel_function_basic/02.03_kernel_function_and_jit.ipynb) | ✅ Published |
| 2.4 Tensor and Data Movement | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/pyasc_operator_development&scanFilePath=tutorials/pyasc_operator_development/02_kernel_function_basic/02.04_tensor_and_data_transfer.ipynb) | ✅ Published |
| 2.5 Manual Pipeline Synchronization | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/pyasc_operator_development&scanFilePath=tutorials/pyasc_operator_development/02_kernel_function_basic/02.05_manual_pipeline_sync.ipynb) | ✅ Published |
| 2.6 Kernel Invocation and Verification | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/pyasc_operator_development&scanFilePath=tutorials/pyasc_operator_development/02_kernel_function_basic/02.06_kernel_launch_and_verification.ipynb) | ✅ Published |
| 2.7 Chapter Practice | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/pyasc_operator_development&scanFilePath=tutorials/pyasc_operator_development/02_kernel_function_basic/02.07_chapter_practice.ipynb) | ✅ Published |

### PyAsc Operator Development Series (Intermediate)

#### Chapter 3: Vector Operator Development

| Notebook | Link | Status |
|--|--|--|
| 3.1 Chapter Introduction | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/pyasc_operator_development&scanFilePath=tutorials/pyasc_operator_development/03_vector_operator_development/03.01_chapter_intro.ipynb) | ✅ Published |
| 3.2 Vector Operator Compute Model and Typical Scenarios | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/pyasc_operator_development&scanFilePath=tutorials/pyasc_operator_development/03_vector_operator_development/03.02_vector_compute_model.ipynb) | ✅ Published |
| 3.3 Vector Data Access and Parallel Tiling | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/pyasc_operator_development&scanFilePath=tutorials/pyasc_operator_development/03_vector_operator_development/03.03_vector_data_access_and_tiling.ipynb) | ✅ Published |
| 3.4 Design, Implementation, Compilation, and Verification of Vector Operators | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/pyasc_operator_development&scanFilePath=tutorials/pyasc_operator_development/03_vector_operator_development/03.04_implementation_and_verification.ipynb) | ✅ Published |
| 3.5 Chapter Practice | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/pyasc_operator_development&scanFilePath=tutorials/pyasc_operator_development/03_vector_operator_development/03.05_chapter_practice.ipynb) | ✅ Published |

#### Chapter 4: High-Level Matmul API Operator Development

| Notebook | Link | Status |
|--|--|--|
| 4.1 Chapter Introduction | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/pyasc_operator_development&scanFilePath=tutorials/pyasc_operator_development/04_matmul_operator_development/04.01_chapter_intro.ipynb) | ✅ Published |
| 4.2 Basic Matmul Implementation | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/pyasc_operator_development&scanFilePath=tutorials/pyasc_operator_development/04_matmul_operator_development/04.02_matmul_basics_and_basic_api.ipynb) | ✅ Published |
| 4.3 High-Level Matmul API | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/pyasc_operator_development&scanFilePath=tutorials/pyasc_operator_development/04_matmul_operator_development/04.03_advanced_matmul_api.ipynb) | ✅ Published |
| 4.4 Cube-Only and MIX Mode Matmul Development | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/pyasc_operator_development&scanFilePath=tutorials/pyasc_operator_development/04_matmul_operator_development/04.04_cube_only_and_mix_mode_matmul.ipynb) | ✅ Published |
| 4.5 Chapter Practice | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/pyasc_operator_development&scanFilePath=tutorials/pyasc_operator_development/04_matmul_operator_development/04.05_chapter_practice.ipynb) | ✅ Published |


### PyAsc Operator Development Series (Advanced)

#### Chapter 5: Fused Operator Development

| Notebook | Link | Status |
|--|--|--|
| 5.1 Chapter Introduction | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/pyasc_operator_development&scanFilePath=tutorials/pyasc_operator_development/05_fused_operator_development/05.01_chapter_intro.ipynb) | ✅ Published |
| 5.2 CV Architecture and Fused Operators | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/pyasc_operator_development&scanFilePath=tutorials/pyasc_operator_development/05_fused_operator_development/05.02_fusion_value_and_boundaries.ipynb) | ✅ Published |
| 5.3 Developing CV Fused Operators Based on the MatmulLeakyRelu Sample | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/pyasc_operator_development&scanFilePath=tutorials/pyasc_operator_development/05_fused_operator_development/05.03_common_fusion_patterns.ipynb) | ✅ Published |
| 5.4 Chapter Practice | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/pyasc_operator_development&scanFilePath=tutorials/pyasc_operator_development/05_fused_operator_development/05.04_chapter_practice.ipynb) | ✅ Published |

#### Chapter 6: Operator Debugging and Performance Tuning

| Notebook | Link | Status |
|--|--|--|
| 6.1 Chapter Introduction | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/pyasc_operator_development&scanFilePath=tutorials/pyasc_operator_development/06_debug_and_profiling/06.01_chapter_intro.ipynb) | ✅ Published |
| 6.2 Functional Debugging | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/pyasc_operator_development&scanFilePath=tutorials/pyasc_operator_development/06_debug_and_profiling/06.02_functional_debugging.ipynb) | ✅ Published |
| 6.3 Performance Tuning | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/pyasc_operator_development&scanFilePath=tutorials/pyasc_operator_development/06_debug_and_profiling/06.03_performance_profiling.ipynb) | ✅ Published |
| 6.4 Chapter Practice | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/pyasc_operator_development&scanFilePath=tutorials/pyasc_operator_development/06_debug_and_profiling/06.04_chapter_practice.ipynb) | ✅ Published |
