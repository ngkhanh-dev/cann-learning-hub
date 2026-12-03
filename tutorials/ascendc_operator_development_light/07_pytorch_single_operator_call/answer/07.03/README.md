# 07.03 PyTorch Operator Invocation Practice: Reference Solutions

Lesson: [07.03 Comprehensive PyTorch Operator Invocation Practice](../../07.03_pytorch_operator_practice.ipynb) · [Chapter 7 Overview](../../README.md)

Both exercises provide complete integration projects for both Pybind11 and Torch Library, sharing the same Ascend C kernel per exercise. The target architecture is fixed to `dav-2201` for Atlas A2/A3. The runtime environment requires CANN, matching PyTorch / `torch_npu`, Python development headers, `pybind11`, CMake, and a C++ compiler.

## Directory Structure

```text
07.03/
├── run_all.sh
├── softmax/
│   ├── common/softmax_custom.asc
│   ├── pybind/           # CMakeLists.txt, pybind_binding.cpp, softmax_test.py
│   └── torch_library/    # CMakeLists.txt, torch_binding.cpp, softmax_test.py
└── matmul/
    ├── common/mmad_custom.asc
    ├── pybind/           # CMakeLists.txt, pybind_binding.cpp, matmul_test.py
    └── torch_library/    # CMakeLists.txt, torch_binding.cpp, matmul_test.py
```

## Build and Verify All Solutions at Once

Run the following in this directory:

```bash
bash run_all.sh
```

The script automatically loads the CANN environment and sequentially builds and tests all four projects. Each project is loaded in a separate Python process to avoid conflicts between operators of the same name across the two binding mechanisms. Any failure stops execution and returns a non-zero exit code.

You can specify the environment and build directory via environment variables:

```bash
ASCEND_SET_ENV=/usr/local/Ascend/cann/set_env.sh \
PYTHON_BIN=/path/to/python3 \
BUILD_ROOT=/tmp/07.03_build \
BUILD_JOBS=2 \
bash run_all.sh
```

`PYTHON_BIN` should point to a Python interpreter with PyTorch, `torch_npu`, and `pybind11` installed.

## Build and Run Individually

Run the following commands in this directory (using the Softmax Pybind11 project as an example):

```bash
source /usr/local/Ascend/cann/set_env.sh
cmake -S softmax/pybind -B build/softmax/pybind \
    -DCMAKE_ASC_ARCHITECTURES=dav-2201 \
    -DPython3_EXECUTABLE="$(command -v python3)"
cmake --build build/softmax/pybind --parallel 2
python3 softmax/pybind/softmax_test.py --build-dir build/softmax/pybind
```

The other three projects are located at `softmax/torch_library`, `matmul/pybind`, and `matmul/torch_library`. The corresponding test script is `softmax_test.py` or `matmul_test.py`, with `--build-dir` set to that project's actual build directory.

## Softmax

- Input and output: `(128, 128)`, `torch.float32`, contiguous NPU tensor.
- Python API: `ascendc_softmax.softmax(x)` for Pybind11; `torch.ops.ascendc_softmax.softmax(x)` for Torch Library.
- Based on Case 0 of `softmax_high_performance`, preserving the MemBase execution sequence of `ReduceMax`, `Duplicate`, `Sub`, `Exp`, `ReduceSum`, `Duplicate`, and `Div` within the per-row loop.
- On A2/A3, `GetValue` is used to read reduction results before scalar broadcasting, with Vector/Scalar synchronization added accordingly. One row is processed per iteration to bound Unified Buffer (UB) usage.
- Verifies random inputs, large positive values, large negative values, constant inputs, and row-wise normalization; compared against CPU PyTorch Softmax with tolerances `rtol=1e-5, atol=1e-6`.

## Matmul

- Input `A`: `(M, K)`; input `B_T`: `(N, K)`; output `C`: `(M, N)`. Fixed `M=K=N=8192`; all inputs and outputs are `torch.float16` contiguous NPU tensors.
- Computes `C = A @ B_T.T` without bias, where `B_T` is stored in physical memory in transposed row-major layout.
- Python API: `ascendc_matmul.matmul(a, bt)` for Pybind11; `torch.ops.ascendc_matmul.matmul(a, bt)` for Torch Library.
- The reference sample targets CANN 9.2.0 and above; this solution replaces `ceil_div` with an equivalent integer helper function for CANN 9.1 compatibility.
- Based on the A2/A3 path of `matmul_basic_api_high_performance`, adopting the fixed parameters of Scenario 1 and 24 logical compute blocks while retaining double buffering, large-chunk data movement, `UnitFlag`, and tail-block handling.
- Random inputs are compared against full CPU FP32 matrix multiplication cast to FP16 with tolerances `rtol=2e-3, atol=2e-3`; an asymmetric permutation-matrix test case strictly verifies the `B_T` transpose semantics.
- Full-matrix verification consumes additional CPU memory and executes a full CPU matrix multiplication; runtime depends on CPU performance.

Both exercises also verify that inputs are not modified in-place, that execution works on a non-default NPU stream, and that invalid device, shape, dtype, or non-contiguous inputs are rejected. These solutions target forward inference and do not implement autograd.

## Code Attribution

The operators are adapted from the following samples in `asc-devkit`, retaining their original source license headers:

- `examples/01_simd_cpp_api/05_best_practices/02_reg_compute/softmax_high_performance`: Case 0.
- `examples/01_simd_cpp_api/05_best_practices/01_matrix_compute/matmul_basic_api_high_performance`: A2/A3 branch.

The PyTorch integration projects are based on `07_pytorch_single_operator_call/src/07.02/kernel_pytorch_call` in this repository. The solutions build standalone without depending on an external `asc-devkit` source directory.

## Verified Test Results

Executed `run_all.sh` on Ascend 910B4, CANN 9.1.0, Python 3.12.13, PyTorch 2.7.1, and `torch_npu` 2.7.1.post10. All four projects compiled successfully and passed all tests.

| Operator | Pybind11 | Torch Library | Numerical Verification |
| --- | --- | --- | --- |
| Softmax | Passed | Passed | Maximum absolute error across all four input sets does not exceed `3.58e-7`; normalization check passed |
| Matmul | Passed | Passed | Full random-matrix comparison passed within `rtol=2e-3, atol=2e-3`; permutation-matrix case matched element-wise exactly |

The maximum absolute error for the Matmul random case is `0.125`, with all elements satisfying the combined relative and absolute tolerances above; this does not imply exact element-wise equality. Atlas A3 was not tested on this machine.
