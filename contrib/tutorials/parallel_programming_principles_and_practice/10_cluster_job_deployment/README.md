![Cluster Job Deployment and Management: Xyce](./images/readme_cover.png)

---

# Cluster Job Deployment and Management (CANN Module 5.3)

## Overview

Deploy and manage a CANN/HPC workload on a cluster using the Ascend-Xyce wrapper and adapter. Learn the application and adapter structure, dependencies, builds, benchmark configuration, job logs, and troubleshooting. The lab uses the Ascend-Xyce wrapper and adapter and the Ascend-GMRES project.

## Audience and Prerequisites

You should know C or C++, CMake, and HPC build and deployment basics. Complete Module 5.2 first. This module covers the wrapper and adapter workload and its jobs, with full upstream netlist simulation outside its scope.

## Learning Objectives

- Explain the Ascend-Xyce wrapper and adapter integration.
- Prepare dependencies and build and deploy the workload.
- Configure and launch benchmarks.
- Diagnose failures from job logs and solver results and report the evidence collected.

## Lab Outline

This directory contains the lab materials, with solutions in `answer/`, images in `images/`, and code in `src/`.

| Section | Description | Notebook |
|------|------|----------|
| 10.1 Introduction | Lab overview | [10.01_chapter_intro.ipynb](./10.01_chapter_intro.ipynb) |
| 10.2 Xyce Application and Adapter | Integration and scope | [10.02_xyce_application_and_adapter.ipynb](./10.02_xyce_application_and_adapter.ipynb) |
| 10.3 Dependencies, Build, and Deployment | Dependency setup and build workflow | [10.03_dependency_and_build_deployment.ipynb](./10.03_dependency_and_build_deployment.ipynb) |
| 10.4 Launching and Configuring the Benchmark | Launch and parameter management | [10.04_benchmark_launch_and_configuration.ipynb](./10.04_benchmark_launch_and_configuration.ipynb) |
| 10.5 Results and Troubleshooting | Diagnose failures from logs and results | [10.05_logs_results_and_troubleshooting.ipynb](./10.05_logs_results_and_troubleshooting.ipynb) |
| 10.6 Chapter Exercise | Chapter test | [10.06_chapter_test.ipynb](./10.06_chapter_test.ipynb) |

## Supported Hardware and Verified Lab Environment

| Item | Details |
|------|------|
| Supported hardware | Atlas A3 (SoC Ascend910_9362) verified for the course wrapper and adapter and device GMRES. Full upstream Xyce remains outside the verified workflow. |
| CANNLab | Atlas A3, SoC `Ascend910_9362`, CANN 9.0, device 0 |
| Image template | `cann_9.0.0-py3.11-A3-arm-20260829` |
| Notebook kernel | Python 3.11.4 (CANN), kernelspec `python3` |
| CANNLab guide | [CANNLab Environment Guide](../../../../docs/CANNLab_env_experience_guide.md) |

## Lab Environment

- Historical records used Ascend 910B or 910B3 and CANN 9.0.0. Deployment also requires a build environment for Xyce and its dependencies.
- Locate CANN through environment variables such as `$ASCEND_TOOLKIT_HOME` or `$ASCEND_HOME_PATH`.
- The teaching notebooks were kept unexecuted during local development. Build instructions and reference results come from the original project's documentation, source, scripts, CSVs, and run logs. Report scheduler jobs or hardware results only when you have current evidence.
- The wrapper and adapter and device GMRES workload passed on A3. Full simulation with an upstream Xyce netlist, Newton/time-step integration, Trilinos/Epetra, and `TYPE=ASCEND` remains unimplemented or unverified.
