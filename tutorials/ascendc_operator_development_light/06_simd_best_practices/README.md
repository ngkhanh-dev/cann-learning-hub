# Chapter 6: Ascend C SIMD Best Practices (Typical Operators and Extreme Performance)

## Chapter Overview

After mastering operator development and performance profiling, this chapter covers key optimization techniques such as multi-core parallelism, pipeline parallelism, and memory access optimization, paired with best-practice examples to clarify their applicable conditions.

## Prerequisites

- Completion of Chapters 2 and 5, with an understanding of data tiling, synchronization, Double Buffer, and performance profiling.
- For optimization topics involving matrix and fused operators, completing Chapters 3 and 4 first is recommended.

## Learning Objectives

- Understand optimization directions for inter-core load balancing and multi-core parallelism.
- Learn pipeline optimization methods such as Double Buffer and UnitFlag.
- Recognize memory access issues such as UB Bank conflicts and L2 Cache control, and select optimization strategies based on measurements.

## Notebooks and Online Experience

| Notebook | Online Experience |
| --- | --- |
| [06.01 Chapter Introduction](06.01_chapter_intro.ipynb) | [Launch Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/ascendc_operator_development_light&scanFilePath=tutorials/ascendc_operator_development_light/06_simd_best_practices/06.01_chapter_intro.ipynb) |
| [06.02 Operator Performance Optimization Best Practices](06.02_best_practice.ipynb) | [Launch Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/ascendc_operator_development_light&scanFilePath=tutorials/ascendc_operator_development_light/06_simd_best_practices/06.02_best_practice.ipynb) |

## Files and Execution Notes

Study the notebooks in order of their filename prefixes, where `.01` is the chapter introduction. Launch or run the notebooks from this chapter's directory. Runtime-generated `Sources/` or `output/` directories are kept separate from repository resources. Complete any placeholder code in the exercises before running verification.

[Back to Tutorial Table of Contents](../README.md)
