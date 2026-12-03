# pybind11 Invocation Approach

Lesson: [07.02 Direct Kernel Invocation in PyTorch](../../../../07.02_kernel_pytorch_call.ipynb) · [Chapter 7 Overview](../../../../README.md)

## Overview

This sample uses `pybind11` to wrap the `add_custom` kernel as a Python module function, which can be imported and invoked directly from Python.

## Directory Structure

```
├── CMakeLists.txt        // CMake build configuration
├── pybind_binding.cpp    // pybind11 wrapper and module binding
├── add_custom_test.py    // PyTorch invocation and accuracy verification script
└── README.md             // Sample documentation
```

> The kernel implementation is located in the parent directory at `../common/add_custom.asc`.

## Sample Description

- In `pybind_binding.cpp`, `ascendc_add` obtains the current NPU stream via `c10_npu::getCurrentNPUStream()` and invokes `add_custom_impl` to launch kernel execution; `PYBIND11_MODULE(ascendc_ops, m)` exports it as the `ascendc_add` function in the Python module `ascendc_ops`.
- In `add_custom_test.py`, after `import ascendc_ops`, the script calls `ascendc_ops.ascendc_add(...)` and verifies the result against `torch.add`.

## Build and Run

```bash
source ${install_path}/cann/set_env.sh # `${install_path}` is the CANN installation directory; defaults to `/usr/local/Ascend` if unspecified.

mkdir -p build && cd build
cmake -DCMAKE_ASC_ARCHITECTURES=dav-2201 ..
make -j
python3 ../add_custom_test.py    # Run from the build directory
```

Prints `OK` when accuracy verification passes.
