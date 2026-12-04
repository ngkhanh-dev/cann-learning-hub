# 01.05 Independent Exercise: Reference Explanation

Complete the three TODOs and the full self-check before consulting [`student_compute.h`](./student_compute.h). Pay attention to the units of the three expressions and their call sites.

## 1. `StudentBlockOffset`: Global Offset Between Blocks

### Derivation

Each logical block processes `blockLength` contiguous elements. With zero-based `blockIdx`, its global starting element is:

```text
blockOffset = blockIdx × blockLength
```

With default `N=16384` and `blockDim=8`, `blockLength=2048`. Block 2 starts at `2×2048=4096`.

### Result

Reference implementation:

```cpp
__aicore__ inline uint32_t StudentBlockOffset(
    uint32_t blockLength, uint32_t blockIdx)
{
    return blockLength * blockIdx;
}
```

The return value is an index in `float32` elements. The caller uses it to advance the GM pointers for `x`, `y`, and `z`.

### What to Observe

A correct implementation gives each logical block a disjoint GM range. With the placeholder 0, every block processes the initial range and the full numerical tests fail.

### Common Errors

- Multiplying by `sizeof(float)` even though C++ pointer arithmetic already scales by element size.
- Using `blockLength + blockIdx`.
- Replacing the logical `blockIdx` argument with the physical core count.

## 2. `StudentTileOffset`: Offset Within a Block

### Derivation

`progress` is the current tile index within the block, and `tileLength` is the number of elements per tile:

```text
tileOffset = progress × tileLength
```

With default `tileLength=256`, tile 3 starts at intra-block index `3×256=768`. Within block 2, its global start is `4096+768=4864` and its range is `[4864, 5120)`.

### Result

Reference implementation:

```cpp
__aicore__ inline uint32_t StudentTileOffset(
    int32_t progress, uint32_t tileLength)
{
    return static_cast<uint32_t>(progress) * tileLength;
}
```

Return an element offset within the current block. `GlobalTensor::SetGlobalBuffer` has already applied the block offset.

### What to Observe

Iteration `p` of `Process` handles the block's GM tile `p`. If the offset is always 0, the loop repeatedly processes tile 0 and leaves the remaining tiles uncomputed.

### Common Errors

- Using `progress + tileLength`.
- Applying `blockOffset` twice.
- Confusing `progress` with a queue slot index. It runs from 0 to `tileCount-1` even when each queue has only one slot.

## 3. `STUDENT_COMPUTE`: Vector Computation

### Derivation

`CopyIn` moves the current `x` and `y` tiles from GM into input queues. `Compute` dequeues two input tensors of type `LocalTensor<float>` and allocates one output tensor of that type. The exercise requires elementwise addition:

```text
z[i] = x[i] + y[i], 0 <= i < len
```

Use the vector addition API for two input tensors.

### Result

Reference implementation:

```cpp
#define STUDENT_COMPUTE(z, x, y, len) \
    AscendC::Add((z), (x), (y), (len))
```

`x` and `y` are dequeued input tensors, `z` is newly allocated from the output queue, and `len` is the current `tileLength`.

### What to Observe

The placeholder `AscendC::Adds(z, x, 0.0F, len)` copies `x` by adding zero. After replacing it with `AscendC::Add`, the comparison against the CPU reference should pass for every element.

### Common Errors

- Using `Adds`, which adds a scalar to a tensor.
- Reversing input and output argument positions.
- Using a scalar `for` loop instead of the Ascend C Vector API.
- Passing `blockLength` instead of the `tileLength` corresponding to the LocalTensor.

## 4. Complete Reference Code

The three pieces together are:

```cpp
#pragma once

__aicore__ inline uint32_t StudentBlockOffset(
    uint32_t blockLength, uint32_t blockIdx)
{
    return blockLength * blockIdx;
}

__aicore__ inline uint32_t StudentTileOffset(
    int32_t progress, uint32_t tileLength)
{
    return static_cast<uint32_t>(progress) * tileLength;
}

#define STUDENT_COMPUTE(z, x, y, len) \
    AscendC::Add((z), (x), (y), (len))
```

`vector_add_student.asc` is a standalone starter independent of `src/demo`. Complete the interfaces in `student_compute.h`.

## 5. Reading the Full Self-Check

The self-check verifies, in order:

1. The three interfaces use the required parameters and `AscendC::Add`.
2. The project builds in a clean directory.
3. All three invalid shapes are rejected before kernel launch.
4. The three valid shapes have the expected output fields and meet `max_abs_error<=1e-6`.

Valid cases:

| `N` | `blockDim` | `tileCount` | Purpose |
| ---: | ---: | ---: | :--- |
| 16384 | 8 | 8 | Default configuration |
| 28672 | 4 | 7 | Valid odd `tileCount`, confirming independence from buffer slot count |
| 65536 | 8 | 8 | Verifies data coverage at a larger size |

Expect three successful interface checks, a clean build, 3/3 invalid cases rejected, 3/3 valid numerical cases passed, and `SELF_CHECK PASS`. All three valid cases had zero maximum absolute error in the hardware run.

The starter builds but fails interface checks, so the self-check initially skips valid-shape numerical tests. If the completed TODOs still yield `SELF_CHECK FAIL`, investigate the first `[FAIL]` entry.

### Common Errors

- Looking only at the final status and missing the first failure.
- Rebuilding an existing directory without verifying a clean build.
- Editing the self-check or tests instead of correcting `student_compute.h`.
- Spot-checking a few initial values instead of verifying full output coverage.

## 6. Completion Checklist

- Implement only the three required pieces in `student_compute.h`.
- Pass all interface checks and the clean build.
- Reject all three invalid shapes on the host.
- Pass numerical validation for all three valid shapes.
- Confirm `SELF_CHECK PASS`.
- Explain the separate roles of the block offset, tile offset, and vector addition.
