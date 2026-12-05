# The as_strided Operator

## Operator Overview

- **Operator name**: as_strided
- **Category**: Conversion (Index/Gather)
- **Supported data types**: float16, float32, int32
- **Target processor**: ascend910b
- **Created**: 2026-05-06
- **Development status**: Complete

## Mathematical Definition

```
Input:      input_x, any shape, dtype ∈ {float16, float32, int32}
Attributes: size[n], the size of each output dimension
            stride[n], the stride of each output dimension (positive, negative, or zero)
            storage_offset, the initial offset (>= 0)
Output:     output, with shape = size and the same dtype as input_x

Indexing equation:
output[i_0, i_1, ..., i_{n-1}] = input_x[storage_offset + Σ(i_j × stride_j)]

where i_j ∈ [0, size_j) and j = 0, 1, ..., n-1
```

## Directory Layout

```
as_strided/
├── code/
│   ├── op_kernel/        # Device kernel source
│   │   ├── as_strided.cpp         # Kernel computation
│   │   ├── as_strided_tiling.h    # Tiling data structure
│   │   └── tiling_key_as_strided.h # TilingKey definitions
│   ├── op_host/          # Host source
│   │   └── as_strided.cpp         # Host tiling logic
│   └── build/            # Build output
├── scripts/
│   ├── golden.py         # Golden reference implementation
│   └── gen_data.py       # Test data generation
├── docs/                 # Design, plan, environment, and review documents
├── run_test.py           # Accuracy verification script
└── README.md
```

## Build and Run

### Build

```bash
cd code/build
cmake ..
make -j
```

### Install

```bash
bash code/build/scripts/install.sh
```

### Test

```bash
python3 run_test.py
```

## API Mapping

| Operation | Ascend C API | Description |
|---------|-------------|------|
| Transfer input from GM to UB | DataCopyPad | Full input in Path A or individual elements in Path B |
| Gather from the offset table | Gather | Path A uses the hardware instruction to gather within UB by byte offset |
| Transfer the offset table from GM to UB | DataCopyPad | Copy the host-computed offset table from the tiling data |
| Transfer the output from UB to GM | DataCopyPad | Write back unaligned data with padding handled by the API |
| Write individual elements (Path B fallback) | GetValue + SetValue | Fallback for large inputs. Its performance is outside the acceptance criteria. |

### Execution Path Selection

- **Path A** is the primary path. Copy the full input to UB and use Gather. Select this path when `inputTotalBytes + offsetTableBytes + outputTileBytes×2 ≤ UBBudget`.
- **Path B** uses elementwise DataCopyPad reads when the full input is too large to fit in UB.

### Offset Table Precomputation

- **Preferred path**: The host precomputes the offset table and appends it to the tiling data. The kernel copies it from GM to UB with DataCopyPad, eliminating the SetValue loop, division, and modulo operations.
- **Fallback**: If the table exceeds the tiling data capacity, the kernel computes indices incrementally with a mixed-radix counter using addition, subtraction, and comparison.

## Known Limitations

1. **Path B performance**. Elementwise GetValue and SetValue calls are slow. This path is reserved for large inputs, and its performance is outside the acceptance criteria.
2. **Clamping with negative strides**. A negative stride that produces an out-of-bounds source index is clamped to `input[0]`. PyTorch rejects negative strides, so its behavior differs in this case.
3. **BF16 support**. The current implementation supports float16, float32, and int32.
4. **Offset table capacity**. If the number of output elements exceeds the tiling data capacity, the kernel falls back to incremental indexing and still uses SetValue to build the Gather offsets, at a performance cost.

## Accuracy Criteria

| Data type | rtol | atol | Description |
|---------|------|------|------|
| float32 | 1e-5 | 1e-5 | Single-precision floating point |
| float16 | 1e-3 | 1e-3 | Half-precision floating point |
| int32 | 0 | 0 | Exact bitwise match |

## References

- Development report: README.md
- Development tutorial: docs/TUTORIAL.md
- Design document: docs/DESIGN.md
- Design walkthrough: docs/WALKTHROUGH.md
- Code review: docs/REVIEW.md
- Development plan: docs/PLAN.md
- Environment check: docs/environment.json
