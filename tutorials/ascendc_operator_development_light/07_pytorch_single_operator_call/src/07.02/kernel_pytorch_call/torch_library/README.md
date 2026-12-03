# torch.library Invocation Approach

Lesson: [07.02 Direct Kernel Invocation in PyTorch](../../../../07.02_kernel_pytorch_call.ipynb) · [Chapter 7 Overview](../../../../README.md)

## Overview

This sample uses PyTorch's `torch.library` mechanism to register the `add_custom` kernel as a custom operator, which is invoked via `torch.ops` after loading the shared library in Python.

## Directory Structure

```
├── CMakeLists.txt        // CMake build configuration
├── torch_binding.cpp     // torch.library wrapper and operator registration
├── add_custom_test.py    // PyTorch invocation and accuracy verification script
└── README.md             // Sample documentation
```

> The kernel implementation is located in the parent directory at `../common/add_custom.asc`.

## Sample Description

- In `torch_binding.cpp`, `ascendc_add` obtains the current NPU stream via `c10_npu::getCurrentNPUStream()` and invokes `add_custom_impl` to launch kernel execution.
- `TORCH_LIBRARY(ascendc_ops, m)` defines the operator namespace and schema, and `TORCH_LIBRARY_IMPL(ascendc_ops, PrivateUse1, m)` registers the NPU implementation under the `PrivateUse1` dispatch key.
- In `add_custom_test.py`, `torch.ops.load_library(...)` loads the shared library, invokes `torch.ops.ascendc_ops.ascendc_add(...)`, and verifies the result against `torch.add`.

## Build and Run

```bash
source ${install_path}/cann/set_env.sh # `${install_path}` is the CANN installation directory; defaults to `/usr/local/Ascend` if unspecified.

mkdir -p build && cd build
cmake -DCMAKE_ASC_ARCHITECTURES=dav-2201 ..
make -j
python3 ../add_custom_test.py    # Run from the build directory
```

Prints `OK` when accuracy verification passes.
