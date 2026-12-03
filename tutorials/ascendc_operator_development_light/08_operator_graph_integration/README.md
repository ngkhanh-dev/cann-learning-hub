# Chapter 8: Ascend C Operator Graph Integration (PyTorch, AclGraph)

## Chapter Overview

Building on PyTorch single-operator invocation, this chapter covers AclGraph graph compilation and execution. You will learn how capture, instantiation, and replay reduce repeated Host-side launch overhead, and verify graph execution of custom operators.

## Prerequisites

- Complete Chapter 7 and master `pybind11` and `torch.library` integration methods.
- Configure a compatible PyTorch, `torch_npu`, CANN, and NPU environment. Refer to the notebooks in this chapter for specific API support requirements.

## Learning Objectives

- Understand the relationship between AclGraph and NPUGraph, as well as the capture, instantiation, and replay workflow.
- Learn how to use explicit graph execution and the `torch.compile` backend.
- Verify the numerical results of custom operators after graph integration and observe execution latency.

## Notebooks & Online Experience

| Notebook | Online Experience |
| --- | --- |
| [08.01 Chapter Introduction](08.01_chapter_intro.ipynb) | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/ascendc_operator_development_light&scanFilePath=tutorials/ascendc_operator_development_light/08_operator_graph_integration/08.01_chapter_intro.ipynb) |
| [08.02 AclGraph Compilation and Launch](08.02_aclgraph_compile_launch.ipynb) | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/ascendc_operator_development_light&scanFilePath=tutorials/ascendc_operator_development_light/08_operator_graph_integration/08.02_aclgraph_compile_launch.ipynb) |

## Files & Execution Notes

Follow the notebooks in filename-prefix order; `.01` is the chapter introduction. Launch or run the notebooks from this chapter's directory. In this chapter, `src/` stores the accompanying source code, and `answer/` stores the reference answers. Generated `Sources/` or `output/` directories are kept separate from repository assets. Complete any placeholder code in the exercises before running verification.

[Back to Tutorial Table of Contents](../README.md)
