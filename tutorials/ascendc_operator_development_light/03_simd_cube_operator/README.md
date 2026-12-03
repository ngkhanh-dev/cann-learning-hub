# Chapter 3: Ascend C SIMD Cube (Matrix) Operator Programming

## Chapter Overview

This chapter introduces matrix multiplication data shapes, storage formats, and tiling methods, and guides you through developing a matrix operator using the Matmul high-level API, implementing Host-side tiling, compiling and running the operator, and completing a comprehensive practice exercise.

## Prerequisites

- Completed Chapter 2, with a solid grasp of direct kernel invocation, data movement, and tiling fundamentals.
- Familiarity with matrix multiplication and C/C++ project builds, with an available CANN and NPU runtime environment.

## Learning Objectives

- Understand matrix multiplication data layouts, tiling, and the matrix programming paradigm.
- Implement a matrix multiplication operator using the Matmul high-level API and pass tiling parameters.
- Complete the comprehensive Matmul practice exercise and verify output accuracy.

## Notebooks & Online Lab

| Notebook | Online Lab |
| --- | --- |
| [03.01 Chapter Introduction](03.01_chapter_intro.ipynb) | [Launch Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/ascendc_operator_development_light&scanFilePath=tutorials/ascendc_operator_development_light/03_simd_cube_operator/03.01_chapter_intro.ipynb) |
| [03.02 Introduction to Matrix Multiplication](03.02_introduction_to_matrix_multiplication.ipynb) | [Launch Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/ascendc_operator_development_light&scanFilePath=tutorials/ascendc_operator_development_light/03_simd_cube_operator/03.02_introduction_to_matrix_multiplication.ipynb) |
| [03.03 Matrix Multiplication Operator Development with High-Level API](03.03_matrix_multiplication_operator_development_with_high_level_api.ipynb) | [Launch Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/ascendc_operator_development_light&scanFilePath=tutorials/ascendc_operator_development_light/03_simd_cube_operator/03.03_matrix_multiplication_operator_development_with_high_level_api.ipynb) |
| [03.04 Matmul Practice](03.04_matmul_practice.ipynb) | [Launch Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/ascendc_operator_development_light&scanFilePath=tutorials/ascendc_operator_development_light/03_simd_cube_operator/03.04_matmul_practice.ipynb) |

## Files & Execution Notes

Follow the notebooks in order of their filename prefix; `.01` is the chapter introduction. Launch and run the notebooks from this chapter's directory. In this chapter, `images/` stores course figures and `answer/` stores reference solutions. Generated `Sources/` or `output/` directories are kept separate from repository companion resources. Complete all TODO code sections in the exercises before running verification.

[Back to Tutorial Table of Contents](../README.md)
