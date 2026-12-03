# Chapter 4: Ascend C SIMD Fused Operator Programming

## Chapter Overview

Learn fused operators that execute collaboratively across Cube and Vector units. Starting from fusion concepts, we move into CV fused operator implementation, and finally consolidate dataflow, synchronization, tiling, and direct kernel launch through the MatmulSinh hands-on practice.

## Prerequisites

- Complete Chapters 2 and 3, mastering vector operators, matrix operators, and tiling.
- Be able to read and compile Ascend C Kernel and Host invocation code.

## Learning Objectives

- Understand the purpose of operator fusion and the collaboration mechanism between Cube and Vector units.
- Organize dataflow, synchronization, and Host-side parameters for fused operators.
- Complete the implementation, direct kernel launch, and accuracy verification of a CV fused operator.

## Notebooks & Online Experience

| Notebook | Online Experience |
| --- | --- |
| [04.01 Chapter Introduction](04.01_chapter_intro.ipynb) | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/ascendc_operator_development_light&scanFilePath=tutorials/ascendc_operator_development_light/04_simd_mix_operator/04.01_chapter_intro.ipynb) |
| [04.02 Fused Operator Concepts](04.02_fused_operator_concept_intro.ipynb) | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/ascendc_operator_development_light&scanFilePath=tutorials/ascendc_operator_development_light/04_simd_mix_operator/04.02_fused_operator_concept_intro.ipynb) |
| [04.03 CV Fused Operator Development](04.03_cv_fused_operator_development.ipynb) | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/ascendc_operator_development_light&scanFilePath=tutorials/ascendc_operator_development_light/04_simd_mix_operator/04.03_cv_fused_operator_development.ipynb) |
| [04.04 CV Fused Operator Practice](04.04_cv_fused_operator_practice.ipynb) | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/ascendc_operator_development_light&scanFilePath=tutorials/ascendc_operator_development_light/04_simd_mix_operator/04.04_cv_fused_operator_practice.ipynb) |

## Files & Execution Notes

Study the notebooks in filename-prefix order, starting with `.01` for the chapter introduction. Launch or run the notebooks from this chapter's directory. In this chapter, `images/` stores course figures and `answer/` stores reference solutions. Runtime-generated `Sources/` or `output/` directories are kept separate from repository companion resources. Complete the TODO code in the exercises before executing verification.

[Back to Tutorial Index](../README.md)
