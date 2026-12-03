# AutoFuse Automatic Fusion Development Tutorial Series

This tutorial series is designed for developers who want to understand and master Ascend's AutoFuse automatic fusion capabilities, compiled from official CANN documentation. The curriculum serves both general users and advanced developers: building foundational understanding from scratch and progressing step by step to fusion principles and hands-on practice.

## Tutorial Structure

The tutorial is organized by chapters, each containing the following:

- **Notebooks**: Cover course concepts, executable examples, and exercises, suitable for self-study or instructor-led training. They can be run directly in the lightweight Notebook environment provided by GitCode, or locally in a self-hosted JupyterLab instance.
- **answer**: Provides reference answers to end-of-section and chapter exercises for self-assessment and verification.
- **images**: Stores diagram assets required by each chapter, referenced via relative paths in the Notebooks.

> **Notes**
>
> - The AutoFuse automatic fusion feature is supported only on Atlas 350 accelerator cards, Atlas A2 training/inference series products, and Atlas A3 training/inference series products.
> - How AutoFuse is enabled depends on the integration route. For the GE graph compilation route, enable automatic fusion via the `AUTOFUSE_FLAGS` environment variable before model graph compilation. For the Inductor integration route, no additional environment variable is currently required—simply import `inductor_npu_ext` in your Python script. Once enabled, AutoFuse automatically identifies fusible operator patterns, generates fused kernels, and performs related optimizations during compilation, eliminating the need to manually write fusion code.

## Hardware and Software Compatibility

| Item               | Requirement                                                                                  |
| ------------------ | -------------------------------------------------------------------------------------------- |
| Supported Hardware | Atlas 350 accelerator card, Atlas A2 training/inference series, Atlas A3 training/inference series |
| CANN Version       | 9.0.0 and above                                                                              |
| Python             | 3.11                                                                                         |

## Online Experience Environments

This tutorial supports the following online experience environments:

| Environment                         | Image Template / Version | Python Kernel  | Description                                                                                                                                                   |
| ----------------------------------- | ------------------------ | -------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| cann-learning-hub Online Notebook   | cann_9.0.0_py3.11-A2-arm | Python 3.11.15 | Click the "Try Online" links in each Notebook table below to open and run directly                                                                            |
| CANNLab Cloud Dev Environment       | cann_9.0.0_py3.11-A2-arm | Python 3.11.4  | Refer to the [CANNLab Environment Experience Guide](https://gitcode.com/cann/cann-learning-hub/blob/master/docs/CANNLab_env_experience_guide.md) to create a CANNLab environment and run notebooks |

> **Note:** For offline local execution, you must install the matching CANN software yourself; see the [CANN Installation Guide](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/600alpha003/softwareinstall/instg/atlasdeploy_03_0001.html) for details. In addition, only Chapter 4 requires an A3 environment, with the official CANN 9.1.0 release.

## Course Syllabus

### Chapter 1: AutoFuse Basic Overview

Build an overall understanding of AutoFuse and master basic enablement methods

| Notebook                           | Link                                                                                                                                                                                                                                                                              | Status       |
| ---------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------ |
| 1.1 Chapter Introduction           | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/autofusion_development&scanFilePath=tutorials/autofusion_development/01_basic_overview/01.01_chapter_intro.ipynb)         | ✅ Published |
| 1.2 Introduction to AutoFuse       | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/autofusion_development&scanFilePath=tutorials/autofusion_development/01_basic_overview/01.02_autofuse_introduction.ipynb) | ✅ Published |
| 1.3 AutoFuse Enablement Basics     | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/autofusion_development&scanFilePath=tutorials/autofusion_development/01_basic_overview/01.03_enable_autofusion.ipynb)     | ✅ Published |
| 1.4 Chapter Exercises              | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/autofusion_development&scanFilePath=tutorials/autofusion_development/01_basic_overview/01.04_chapter_practice.ipynb)      | ✅ Published |

### Chapter 2: AutoFuse Automatic Fusion Principles

Gain an in-depth understanding of the core mechanisms of fusion condition judgment and fusion strategy solving

| Notebook                       | Link                                                                                                                                                                                                                                                                                         | Status       |
| ------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------ |
| 2.1 Chapter Introduction       | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/autofusion_development&scanFilePath=tutorials/autofusion_development/02_autofusion_principles/02.01_chapter_intro.ipynb)             | ✅ Published |
| 2.2 Fusion Condition Judgment  | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/autofusion_development&scanFilePath=tutorials/autofusion_development/02_autofusion_principles/02.02_fusion_condition_judgment.ipynb) | ✅ Published |
| 2.3 Fusion Strategy Solving    | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/autofusion_development&scanFilePath=tutorials/autofusion_development/02_autofusion_principles/02.03_fusion_strategy_solving.ipynb)   | ✅ Published |
| 2.4 Chapter Exercises          | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/autofusion_development&scanFilePath=tutorials/autofusion_development/02_autofusion_principles/02.04_chapter_practice.ipynb)          | ✅ Published |

### Chapter 3: AutoFuse Project Practice and Debugging

Oriented toward real-world project development, covering advanced configuration and troubleshooting methods

| Notebook                                    | Link                                                                                                                                                                                                                                                                                           | Status          |
| ------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------- |
| 3.1 Chapter Introduction                    | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/autofusion_development&scanFilePath=tutorials/autofusion_development/03_practice_and_debugging/03.01_chapter_intro.ipynb)              | ✅ Published    |
| 3.2 Advanced AutoFuse Enablement            | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/autofusion_development&scanFilePath=tutorials/autofusion_development/03_practice_and_debugging/03.02_enable_autofusion_advanced.ipynb) | ✅ Published    |
| 3.3 PyTorch Integration Project Practice    | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/autofusion_development&scanFilePath=tutorials/autofusion_development/03_practice_and_debugging/03.03_pytorch_project_practice.ipynb)   | ✅ Published    |
| 3.4 TensorFlow Integration Project Practice | Online experience under construction                                                                                                                                                                                                                                                           | ⏳ Unpublished  |
| 3.5 Chapter Exercises                       | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/autofusion_development&scanFilePath=tutorials/autofusion_development/03_practice_and_debugging/03.05_chapter_practice.ipynb)           | ✅ Published    |

### Chapter 4: Qwen3-1.7B SFT vs. AutoFuse Comparison Practice

Using the Qwen3-1.7B model, explore the performance differences with AutoFuse enabled vs. disabled

<table>
<tr><th>Notebook</th><th>Link</th><th>Status</th></tr>
<tr><td>4.1 Chapter Introduction</td><td rowspan="4" align="center">
Run in CANNLab<br>
(<a href="../../docs/CANNLab_env_experience_guide.md">CANNLab Environment Experience Guide</a>)
</td><td>✅ Published</td></tr>
<tr><td>4.2 Environment Setup</td><td>✅ Published</td></tr>
<tr><td>4.3 Training Process and Result Inspection</td><td>✅ Published</td></tr>
<tr><td>4.4 Chapter Exercises</td><td>✅ Published</td></tr>
</table>
