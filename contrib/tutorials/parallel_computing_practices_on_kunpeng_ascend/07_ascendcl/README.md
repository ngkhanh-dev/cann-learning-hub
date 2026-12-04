# Chapter 7. AscendCL Application Development

## Overview

This chapter builds on Ascend C operator development to run, optimize, and measure complete applications. It covers the AscendCL runtime and resource lifecycle, including device, context, and stream, memory types and transfers, stream-level concurrency, events and device-side timing, the two-phase aclnn operator API, and the ATC-to-aclmdl inference workflow.

Seven labs cover: creating a seven-step application skeleton and validating resource setup and cleanup; measuring page-locked memory and transfer bandwidth; overlapping transfers and computation across streams; using events for timing and cross-stream dependencies; managing workspace for aclnn; converting and loading models through ATC and aclmdl; and deploying an object detector. Verify environment information, resource cleanup, and error reporting before starting performance measurements.

The final project deploys YOLOv13 from PyTorch weights as an AscendCL inference program. Export ONNX, convert to `.om` with ATC, implement an AscendCL application, then build, run, and validate it. Version 1 converts inputs to FLOAT, divides by 255, and changes HWC to CHW on the CPU. Version 2 runs those steps inside the model with static AIPP.

## Audience and Prerequisites

Complete Chapter 6 first. Kernel launch and asynchronous submission concepts underpin stream semantics and synchronization. You should know C or C++. The project also requires basic Python and familiarity with deep learning models.

## Learning Objectives

- Initialize AscendCL and manage the lifecycle of device, context, and stream resources.
- Use pageable host, page-locked host, and device memory, and measure and explain H2D and D2H bandwidth.
- Pipeline copies and computation across streams, and estimate and verify the upper bound on speedup.
- Use events for device timing and cross-stream dependencies, and explain why host timing is misleading for asynchronous submissions.
- Follow the two-phase aclnn API and manage workspace and executor lifetimes.
- Convert models with ATC and load and execute offline models with aclmdl.
- Deploy an object detector end to end and break down latency into preprocessing, inference, and postprocessing.
- Offload preprocessing to static AIPP and measure the trade-offs.

## Lab Outline

The notebooks are in this directory.

| Section | Description | Difficulty | Estimated Time | Notebook |
| -------- | ---------------------------------- | ------- | -------- | ------------------------------------------------------ |
| 7.1 Lab 1 | Application framework, seven-step workflow, and resource lifecycle | ⭐⭐ | 30–40 min | [07.01_acl_skeleton.ipynb](./07.01_acl_skeleton.ipynb) |
| 7.2 Lab 2 | Host and device memory and transfers: page-locked memory and bandwidth | ⭐⭐⭐ | 50–60 min | [07.02_acl_memory.ipynb](./07.02_acl_memory.ipynb) |
| 7.3 Lab 3 | Streams and task parallelism: overlapping transfers and compute | ⭐⭐ | About 40 min | [07.03_acl_stream.ipynb](./07.03_acl_stream.ipynb) |
| 7.4 Lab 4 | Synchronization and profiling: events, cross-stream dependencies, and device timing | ⭐⭐ | 40–50 min | [07.04_acl_event.ipynb](./07.04_acl_event.ipynb) |
| 7.5 Lab 5 | Single-operator calls with the two-phase aclnn API | ⭐⭐⭐ | 40–50 min | [07.05_aclnn_op.ipynb](./07.05_aclnn_op.ipynb) |
| 7.6 Lab 6 | Model inference from ATC to aclmdl | ⭐⭐⭐ | 50–60 min | [07.06_acl_model.ipynb](./07.06_acl_model.ipynb) |
| 7.7 Lab Project | End-to-end YOLOv13 deployment with a static AIPP comparison | ⭐⭐⭐⭐ | 60–80 min | [07.07_acl_detect.ipynb](./07.07_acl_detect.ipynb) |

> Complete the labs in order. Lab 1 establishes the resource management skeleton used throughout the chapter.

## Verified Online Lab Environments
| Lab Environment | Image Template | Python Kernel | Details |
| --- | --- | --- | --- |
| CANNLab cloud development environment | `cann_9.0.0_py3.11-A2-arm` | Python 3.11.4 | Follow the [CANNLab Environment Guide](https://gitcode.com/cann/cann-learning-hub/blob/master/docs/CANNLab_env_experience_guide.md) to create an environment and run the notebooks. |

> For local use, install the required CANN release using the corresponding version of the [CANN Installation Guide](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/600alpha003/softwareinstall/instg/atlasdeploy_03_0001.html).

## Running the Labs

- Verify device visibility with `npu-smi info` and confirm that `$ASCEND_TOOLKIT_HOME` is set. For Labs 6 and 7, also check that `which atc` finds ATC.
- If checks fail, rerun the setup cell. If they still fail, run `source $ASCEND_TOOLKIT_HOME/set_env.sh` in the terminal and restart the kernel.
- The notebooks generate source files with `%%writefile`. Run cells from top to bottom using Shift+Enter.
- Lab 1 covers environment checks, matching allocation with cleanup, and tracing error codes. Performance measurement starts in Lab 2.
- Host elapsed time can be misleading for asynchronous submissions. From Lab 3 onward, report device timing from events. Lab 4 examines this distinction.
- Lab 7 downloads YOLOv13 weights and dependencies and generates ONNX and `.om` files locally. For offline use, prepare them in advance.
- ATC conversion can take several minutes. Convert again after changing the conversion parameters.
- Timings and bandwidth depend on processor, CANN version, PCIe configuration, and load. Compare the proportion of time spent in each stage and how that changes.
- Attempt the hands-on exercises and review questions before continuing.
- The maintainers configure online lab links. Entries without a link currently show `-`.
