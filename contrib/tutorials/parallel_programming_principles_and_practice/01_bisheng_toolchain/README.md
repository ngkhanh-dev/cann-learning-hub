![Installing the BiSheng Compiler](./images/readme_cover.png)

---

# Installing the BiSheng Compiler (CANN Module 3.1)

## Overview

This is the first of ten CANN labs (3.1–5.3). It prepares the build environment for the OpenMP, MPI, ACL, and operator development labs. Check the CANN environment and verify the Kunpeng BiSheng host compiler in the cloud sandbox. Identify the CANN heterogeneous compiler entry point, build a host C++ program, and check the HPC toolchain dependencies.

## Audience and Prerequisites

This lab is for learners with basic C, C++, or Python who are starting the CANN and HPC labs. You can complete it before studying NPU operator development.

## Learning Objectives

- Check the CANN 9.0 environment and distinguish the host compiler toolchain from the Ascend C and AI Core toolchain.
- Identify the Kunpeng BiSheng host compiler (`clang` and `clang++`) and the separate CANN heterogeneous compiler (`bisheng`).
- Build a host C++ program and configure HPC toolchain dependencies.
- Diagnose the environment and prepare builds for the later labs.

## Lab Outline

This directory contains the lab materials, with solutions in `answer/`, images in `images/`, and code in `src/`.

| Section | Description | Notebook |
|------|------|----------|
| 1.1 Introduction | Lab overview | [01.01_chapter_intro.ipynb](./01.01_chapter_intro.ipynb) |
| 1.2 CANN Development Environment | Environment checks and compiler toolchains | [01.02_cann_development_environment.ipynb](./01.02_cann_development_environment.ipynb) |
| 1.3 BiSheng Compiler Basics | Compiler concepts and basic usage | [01.03_bisheng_compiler_basics.ipynb](./01.03_bisheng_compiler_basics.ipynb) |
| 1.4 Host C++ Build Workflow | Hands-on host builds | [01.04_host_cpp_build_workflow.ipynb](./01.04_host_cpp_build_workflow.ipynb) |
| 1.5 HPC Toolchain Dependencies | Dependency identification and configuration | [01.05_hpc_toolchain_dependencies.ipynb](./01.05_hpc_toolchain_dependencies.ipynb) |
| 1.6 Chapter Exercise | Chapter test | [01.06_chapter_test.ipynb](./01.06_chapter_test.ipynb) |

## Supported Hardware and Verified Lab Environment

| Item | Details |
|------|------|
| Supported hardware | Toolchain checks were run in CANNLab on Atlas A3 (SoC Ascend910_9362) |
| CANNLab | Atlas A3, SoC `Ascend910_9362`, CANN 9.0, device 0 |
| Image template | `cann_9.0.0-py3.11-A3-arm-20260829` |
| Notebook kernel | Python 3.11.4 (CANN), kernelspec `python3` |
| CANNLab guide | [CANNLab Environment Guide](../../../../docs/CANNLab_env_experience_guide.md) |

## Lab Environment

- The CANNLab A3 image provides `bisheng`, the heterogeneous compiler. Install the Kunpeng BiSheng host compiler separately to obtain `clang` and `clang++`.
- Follow the [official installation guide](https://www.hikunpeng.com/document/detail/zh/kunpengdevps/compilation/ug-bisheng/kunpengbisheng_06_0005.html) to download, verify, and install the host compiler. Run `hash -r` after setup, then verify with `clang -v` and `clang++ -v`.
- Locate CANN through environment variables such as `$ASCEND_TOOLKIT_HOME` or `$ASCEND_HOME_PATH`.