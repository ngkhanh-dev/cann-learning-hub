# Chapter 7: Ascend C Single-Operator Invocation in PyTorch

## Chapter Overview

Integrate Ascend C custom operators into PyTorch. First, use `Add` to learn two direct kernel invocation approaches—`pybind11` and `torch.library`—then master binding, compilation, and correctness verification through comprehensive Softmax and Matmul hands-on exercises.

## Prerequisites

- Complete Chapter 2 and understand kernels, host invocation, and the compilation workflow; the Matmul exercise also requires knowledge from Chapter 3.
- Install compatible versions of PyTorch, `torch_npu`, `pybind11`, Python development headers, and the CANN toolchain.

## Learning Objectives

- Expose custom kernel invocation interfaces via `pybind11`.
- Register and invoke custom operators via `torch.library`.
- Complete framework integration and accuracy verification for Softmax and Matmul.

## Notebooks & Online Lab

| Notebook | Online Lab |
| --- | --- |
| [07.01 Chapter Introduction](07.01_chapter_intro.ipynb) | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/ascendc_operator_development_light&scanFilePath=tutorials/ascendc_operator_development_light/07_pytorch_single_operator_call/07.01_chapter_intro.ipynb) |
| [07.02 Direct Kernel Invocation in PyTorch](07.02_kernel_pytorch_call.ipynb) | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/ascendc_operator_development_light&scanFilePath=tutorials/ascendc_operator_development_light/07_pytorch_single_operator_call/07.02_kernel_pytorch_call.ipynb) |
| [07.03 Comprehensive PyTorch Operator Invocation Practice](07.03_pytorch_operator_practice.ipynb) | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/ascendc_operator_development_light&scanFilePath=tutorials/ascendc_operator_development_light/07_pytorch_single_operator_call/07.03_pytorch_operator_practice.ipynb) |

## Files & Execution Notes

Follow the notebooks in filename-prefix order, starting with `.01` for the chapter introduction. Launch and run the notebooks from this chapter's directory. In this chapter, `src/` stores companion source code and `answer/` stores reference solutions. Generated `Sources/` or `output/` directories are kept separate from the repository's companion assets. Complete the TODO code sections in the exercises before running verification.

[Back to Tutorial Table of Contents](../README.md)
