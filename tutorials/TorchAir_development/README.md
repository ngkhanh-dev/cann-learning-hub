# TorchAir Graph Mode Optimization Tutorial Series

TorchAir (Torch Ascend Intermediate Representation) is a graph-mode capability extension library for Ascend Extension for PyTorch (`torch_npu`). It provides an Ascend-device-friendly `torch.compile` graph-mode backend, enabling graph-mode inference acceleration and performance optimization for PyTorch networks on Ascend NPUs.

This tutorial is designed for deep learning and Large Language Model (LLM) inference developers interested in graph-mode compilation acceleration on Ascend NPUs—particularly the `npugraph_ex` backend based on `torch.compile`. It covers everything from the fundamental principles and issue scoping of `npugraph_ex` to static memory reuse, advanced multi-stream parallel optimization, practical deployment, and troubleshooting.


The tutorial is organized into chapters, each containing:
- **Notebooks**: Detailed conceptual explanations, configuration code examples, and interactive hands-on exercises that can be launched with one click in the Ascend cloud development environment (CANNLab) provided by GitCode, or run locally in Jupyter Lab.
- **Answer**: Reference solutions for each chapter's accompanying exercises.

---
## Target Audience

- Algorithm and engineering practitioners running PyTorch model inference on Huawei Ascend NPUs
- Framework developers seeking to understand the principles and best practices of `npugraph_ex`
- Engineers troubleshooting performance or correctness issues with `npugraph_ex`

## Prerequisites

Before starting this tutorial, it is recommended that you have the following foundational knowledge and skills:
- Familiarity with Python and basic usage of the PyTorch deep learning framework.
- Understanding of the `torch.compile` mechanism and basic concepts of FX computation graphs (FX Graphs).
- Basic understanding of Ascend NPU hardware acceleration and the `torch_npu` driver.

## Supported Products

- Ascend 950PR/Ascend 950DT
- Atlas A3 Training Series Products / Atlas A3 Inference Series Products
- Atlas A2 Training Series Products / Atlas A2 Inference Series Products

## TorchAir Version Compatibility Matrix

TorchAir does not have a standalone installation package. It is a built-in third-party library within Ascend Extension for PyTorch (`torch_npu`), released together with the `torch_npu` package. Simply installing `torch_npu` gives you access to TorchAir capabilities.
TorchAir must match the corresponding versions of PyTorch, TorchNPU, CANN firmware, and Python environment. The current compatibility matrix is shown below:

| TorchAir Main Branch | TorchNPU Version | TorchNPU Main Branch | PyTorch Version | CANN Version | Python Version                                           |
| --------------- | ------------ | --------------- | ---------- | ------------ | -------------------------------------------------------- |
| 26.0.0          | 2.9.0.post2  | v2.9.0-26.0.0   | 2.9.0      | 9.0.0       | Python3.10.x / Python3.11.x / Python3.12.x / Python3.13.x |
| 26.0.0          | 2.8.0.post4  | v2.8.0-26.0.0   | 2.8.0      | 9.0.0       | Python3.9.x / Python3.10.x / Python3.11.x / Python3.12.x / Python3.13.x |
| 26.0.0          | 2.7.1.post4  | v2.7.1-26.0.0   | 2.7.1      | 9.0.0       | Python3.9.x / Python3.10.x / Python3.11.x / Python3.12.x / Python3.13.x |
| 7.3.0           | 2.9.0        | v2.9.0-7.3.0    | 2.9.0      | 8.5.0       | Python3.10.x / Python3.11.x / Python3.12.x / Python3.13.x |
| 7.3.0           | 2.8.0.post2  | v2.8.0-7.3.0    | 2.8.0      | 8.5.0       | Python3.9.x / Python3.10.x / Python3.11.x / Python3.12.x / Python3.13.x |
| 7.3.0           | 2.7.1.post2  | v2.7.1-7.3.0    | 2.7.1      | 8.5.0       | Python3.9.x / Python3.10.x / Python3.11.x / Python3.12.x / Python3.13.x |
| 7.3.0           | 2.6.0.post5  | v2.6.0-7.3.0    | 2.6.0      | 8.5.0       | Python3.9.x / Python3.10.x / Python3.11.x                |
| 7.2.0           | 2.8.0        | v2.8.0-7.2.0    | 2.8.0      | 8.3.RC1     | Python3.9.x / Python3.10.x / Python3.11.x / Python3.12.x / Python3.13.x |
| 7.2.0           | 2.7.1        | v2.7.1-7.2.0    | 2.7.1      | 8.3.RC1     | Python3.9.x / Python3.10.x / Python3.11.x / Python3.12.x / Python3.13.x |
| 7.2.0           | 2.6.0.post3  | v2.6.0-7.2.0    | 2.6.0      | 8.3.RC1     | Python3.9.x / Python3.10.x / Python3.11.x                |
| 7.2.0           | 2.1.0.post17 | v2.1.0-7.2.0    | 2.1.0      | 8.3.RC1     | Python3.8.x / Python3.9.x / Python3.10.x / Python3.11.x  |
| 7.1.0           | 2.6.0        | v2.6.0-7.1.0    | 2.6.0      | 8.2.RC1     | Python3.9.x / Python3.10.x / Python3.11.x                |
| 7.1.0           | 2.5.1.post1  | v2.5.1-7.1.0    | 2.5.1      | 8.2.RC1     | Python3.9.x / Python3.10.x / Python3.11.x                |
| 7.1.0           | 2.1.0.post13 | v2.1.0-7.1.0    | 2.1.0      | 8.2.RC1     | Python3.8.x / Python3.9.x / Python3.10.x / Python3.11.x  |
| 7.0.0           | 2.5.1        | v2.5.1-7.0.0    | 2.5.1      | 8.1.RC1     | Python3.9.x / Python3.10.x / Python3.11.x                |
| 7.0.0           | 2.4.0.post4  | v2.4.0-7.0.0    | 2.4.0      | 8.1.RC1     | Python3.8.x / Python3.9.x / Python3.10.x / Python3.11.x  |
| 7.0.0           | 2.3.1.post6  | v2.3.1-7.0.0    | 2.3.1      | 8.1.RC1     | Python3.8.x / Python3.9.x / Python3.10.x / Python3.11.x  |
| 7.0.0           | 2.1.0.post12 | v2.1.0-7.0.0    | 2.1.0      | 8.1.RC1     | Python3.8.x / Python3.9.x / Python3.10.x / Python3.11.x  |

## Hardware & Software Requirements

| Item | Requirement |
| --- | --- |
| Supported Hardware | Atlas A2 Training/Inference Series Products, Atlas A3 Training/Inference Series Products |
| CANN Version | 9.1.0 and above |
| Python | 3.11 |
| PyTorch / torch_npu | 2.10.0 and above |

## Online Experience Environment

This tutorial supports the following online experience environment:

| Environment                     | Image Template / Version   | Python Kernel  | Description                                                                                                                                          |
| ------------------------------- | -------------------------- | -------------- | ------------------------------------------------------------------------------------------------------------------------------------------- |
| CANNLab Cloud Dev Environment   | cann\_9.0.0\_py3.11-A2-arm | Python 3.11.4  | Refer to the [CANNLab Environment Experience Guide](https://gitcode.com/cann/cann-learning-hub/blob/master/docs/CANNLab%5Fenv%5Fexperience%5Fguide.md) to create a CANNLab environment and run the notebooks. **After creating the environment, upgrade the CANN package to 9.1.0 first.** |

> **Note:** For offline local experience, you need to install the matching CANN software yourself. Please refer to the [CANN Installation Guide](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/600alpha003/softwareinstall/instg/atlasdeploy%5F03%5F0001.html) for details.

---

## Tutorial Chapter Navigation

This tutorial is divided into three parts that progressively explain the graph-mode capabilities of `npugraph_ex`.
### Part 1: `npugraph_ex` Background & Quick Start

#### Chapter 1: Background & Prerequisites
This chapter provides a theoretical foundation. By learning the principles and core concepts of `npugraph_ex` along with the `torch.compile` mechanism, developers will build an underlying theoretical framework and thoroughly understand the design philosophy and core acceleration mechanisms of this Ascend-dedicated graph-mode backend.

| Notebook             | Status |
|:------------------------| :--- |
| **1.1 Chapter Introduction**           | ✅ Published |
| **1.2 torch.compile Principles** | ✅ Published |
| **1.3 NPUGraph Principles**     | ✅ Published |
| **1.4 npugraph_ex Basic Concepts** | ✅ Published |
| **1.5 Chapter Exercises**           | ✅ Published |


#### Chapter 2: Quick Start
This chapter provides a complete hands-on walkthrough demonstrating from scratch how to verify the Ascend runtime environment, build a test model, and enable the `npugraph_ex` backend for graph compilation. It helps developers directly observe the inference acceleration achieved by the `npugraph_ex` Capture and Replay mechanism and quickly master basic TorchAir graph-mode usage.

| Notebook    | Status |
|:---------------| :--- |
| **2.1 Chapter Introduction**   | ✅ Published |
| **2.2 Hands-on Example** | ✅ Published |
| **2.3 Chapter Exercises**   | ✅ Published |

---

### Part 2: `npugraph_ex` Advanced Optimization

#### Chapter 3: Core Features
This chapter introduces commonly used core features of `npugraph_ex`, including Host-side and Device-side heterogeneous memory optimization, cross-hardware pipeline scheduling, and hardware-specialized operator refreshing, helping developers understand the memory allocation mechanisms and optimization strategies of `npugraph_ex`.
| Notebook        | Status   |
|:------------------|:-------|
| **3.1 Chapter Introduction**      | ✅ Published |
| **3.2 Core Features Overview**    | ✅ Published |
| **3.3 In-place Operator Optimization**    | ✅ Published |
| **3.4 Memory Reuse**     | ✅ Published |
| **3.5 FX Pass Optimization** | ✅ Published |
| **3.6 Chapter Exercises**      | ✅ Published |

#### Chapter 4: Deep Optimization
This chapter introduces advanced features of `npugraph_ex`, covering compilation artifact persistence, fine-grained scheduling of low-level chip compute core resources, and heterogeneous operator generation and scheduling strategies. These optimizations deliver significant gains in demanding LLM inference scenarios such as high concurrency and long sequences.
| Notebook                      | Status |
|:--------------------------------| :--- |
| **4.1 Chapter Introduction**                    | ✅ Published |
| **4.2 Model Compilation Caching**                | ✅ Published |
| **4.3 Multi-Stream Expression**                  | ✅ Published |
| **4.4 AI-Core and Vector-Core Core Limiting** | ✅ Published |
| **4.5 Static Kernel Compilation**            | ✅ Published |
| **4.6 SuperKernel Feature**           | ✅ Published |
| **4.7 Chapter Exercises**                    | ✅ Published |


### Part 3: `npugraph_ex` Practice & Troubleshooting
#### Chapter 5: Practice & Troubleshooting
This chapter introduces common DFX (Design for X) features of `npugraph_ex`, including saving compile-time intermediate representations (IR) and monitoring runtime operator data overflows on-chip—highly effective for diagnosing compilation failures, accuracy anomalies, and similar issues. Additionally, this chapter outlines the practical workflow for Ascend C custom operator kernel direct invocation and AclGraph graphification.
| Notebook             | Status |
|:-----------------------| :--- |
| **5.1 Chapter Introduction**          | ✅ Published |
| **5.2 Saving Graph Compilation Debug Info** | ✅ Published |
| **5.3 Operator Data-Dump Feature**  | ✅ Published |
| **5.4 Multi-Stream Concurrent Deadlock Detection**     | ✅ Published |
| **5.5 Common Troubleshooting Methods**      | ✅ Published |
| **5.6 Operator Graph Integration Practice**      | ✅ Published |
| **5.7 Chapter Exercises**        | ✅ Published |
