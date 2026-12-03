# Chapter 5: Ascend C Debugging and Performance Profiling

## Chapter Overview

Focusing on on-board NPU debugging, on-board performance profiling, and simulation-based tuning, this chapter teaches how to inspect runtime data, collect performance metrics, and pinpoint performance hotspots. By comparing profiling data before and after toggling debug printouts, you will understand the impact of debug output on execution latency.

## Prerequisites

- Completion of Chapter 2, with mastery of the Add operator, CMake compilation, and direct Host invocation workflow.
- On-board experiments require an available NPU; simulation experiments require matching simulation libraries and the `msProf` simulator tool.

## Learning Objectives

- Use `DumpTensor` and `printf` to assist in diagnosing Kernel issues.
- Use `msProf` to collect and interpret on-board performance profiling data.
- Combine simulation traces and source-line information to analyze performance hotspots.

## Notebooks and Online Experience

| Notebook | Online Experience |
| --- | --- |
| [05.01 Chapter Introduction](05.01_chapter_intro.ipynb) | [Launch Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/ascendc_operator_development_light&scanFilePath=tutorials/ascendc_operator_development_light/05_debug_and_profile/05.01_chapter_intro.ipynb) |
| [05.02 NPU On-Board Debugging](05.02_NPU_On-Board_Debugging.ipynb) | [Launch Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/ascendc_operator_development_light&scanFilePath=tutorials/ascendc_operator_development_light/05_debug_and_profile/05.02_NPU_On-Board_Debugging.ipynb) |
| [05.03 On-Board Operator Profiling and Tuning](05.03_profiling_tool_usage.ipynb) | [Launch Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/ascendc_operator_development_light&scanFilePath=tutorials/ascendc_operator_development_light/05_debug_and_profile/05.03_profiling_tool_usage.ipynb) |
| [05.04 Operator Simulation Analysis and Tuning](05.04_simulation_analysis.ipynb) | [Launch Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/ascendc_operator_development_light&scanFilePath=tutorials/ascendc_operator_development_light/05_debug_and_profile/05.04_simulation_analysis.ipynb) |

## Files and Execution Notes

Study the notebooks in order of their filename prefixes, where `.01` is the chapter introduction. Launch or run the notebooks from this chapter's directory. In this chapter, `images/` stores course figures, `src/` stores accompanying source code, and `answer/` stores reference solutions. Runtime-generated `Sources/` or `output/` directories are kept separate from repository resources. Complete any placeholder code in the exercises before running verification.

[Back to Tutorial Table of Contents](../README.md)
