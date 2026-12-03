# Direct Kernel Invocation Samples in PyTorch

Lesson: [07.02 Direct Kernel Invocation in PyTorch](../../../07.02_kernel_pytorch_call.ipynb) · [Chapter 7 Overview](../../../README.md)

## Overview

Using the same Ascend C `add_custom` kernel, this directory demonstrates two approaches for integrating a custom operator into PyTorch for direct kernel invocation.

## Directory Structure

```
├── common
│   └── add_custom.asc        // Reusable Ascend C kernel (including the add_custom_impl entry point)
├── pybind                    // pybind11 invocation approach
└── torch_library             // torch.library invocation approach
```

## Sample List

| Directory | Description |
| --- | --- |
| [pybind](./pybind) | Wraps the kernel as a Python module function using `pybind11` |
| [torch_library](./torch_library) | Registers the kernel as a PyTorch custom operator using `torch.library` |
