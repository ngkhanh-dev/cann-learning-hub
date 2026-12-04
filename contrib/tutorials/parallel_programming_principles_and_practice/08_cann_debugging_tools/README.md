![Debugging CANN Programs](./images/readme_cover.png)

---

# Debugging CANN Programs (CANN Module 5.1)

## Overview

Use an Ascend C Add operator with selectable diagnostic cases to learn
memcheck, racecheck, initcheck, synccheck, and msDebug. The four msSanitizer cases are available as both a standalone ASC example
and a standard operator project.

The Add operator is a **debugging example** for locating, verifying, and correcting faults.
It belongs to Module 5.1; Module 5.2 uses separate tuning experiments.

## Audience and Prerequisites

You should know C++, Ascend C, CMake, and basic operator build workflows. Before starting,
verify that you can build and run a simple vector kernel with CANN.

## Learning Objectives

- Trace invalid device accesses, pipeline races, uninitialized reads, and mismatched synchronization events to their source.
- Explain when to use `target_compile_options` and when to use the operator project's compile-option APIs.
- Use msDebug breakpoints, call stacks, stack frames, and source listings.

## Supported Hardware and Verified Lab Environment

| Item | Details |
|------|------|
| Supported hardware | Verified on Atlas A3 (SoC Ascend910_9362). The standard A3 project uses compiler target `ascend910_93`. The msDebug run located a breakpoint, call stack, frame, and source location. Historical records also include Ascend 910B3. |
| CANNLab | CANN 9.0 with image `cann_9.0.0-py3.11-A3-arm-20260829` |
| Notebook kernel | Python 3.11.4 (CANN), kernelspec `python3` |
| CANNLab guide | [CANNLab Environment Guide](../../../../docs/CANNLab_env_experience_guide.md) |
| Lab validation | Atlas A3, 2026-09-02. All four tools reported `EXPECTED_DIAGNOSTIC` in both project forms for their fault cases. The run covered this single-device debugging workflow. |

msDebug requires the administrator to enable debugging and grant the current user read and write access to `/dev/drv_debug`. The lab code uses the existing system permissions.

<img src="./images/debug_fault_tool_matrix.svg" width="760" style="display:block; margin-left:0;" />

| Status | Meaning |
|------|------|
| `PASS` | The baseline or corrected program finished normally and passed the required checks |
| `EXPECTED_DIAGNOSTIC` | The fault case produced the diagnostic for the selected MODE. Record the tool's exit code separately. |
| `BLOCKED` | A required tool, debug switch, or device access permission is missing |

## Lab Outline

| Section | Description | Notebook |
|------|------|----------|
| 8.1 Introduction | Tools, diagnostic cases, statuses, and permissions | [08.01_chapter_intro.ipynb](./08.01_chapter_intro.ipynb) |
| 8.2 msDebug and msSanitizer | Four diagnostics in both project forms and source-level debugging | [08.02_msdebug_mssanitizer.ipynb](./08.02_msdebug_mssanitizer.ipynb) |
| 8.3 Chapter Exercise | Knowledge check and basic, intermediate, and advanced exercises | [08.03_chapter_test.ipynb](./08.03_chapter_test.ipynb) |
