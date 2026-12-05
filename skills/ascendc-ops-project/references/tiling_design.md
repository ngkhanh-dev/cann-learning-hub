# Ascend C Operator Tiling Quick Reference

This guide summarizes the `ascendc-tiling-design` skill.

---

## Operator Categories

| Category | Characteristics | Examples | Tiling complexity |
|------|------|---------|--------------|
| **Elementwise** | Identical input and output shapes, with independent computation for each element | Sin, Cos, Abs, Exp | Low |
| **Reduction** | Reduces along an axis, including variants that track indices | ReduceSum, Softmax, LayerNorm, ArgMax | High |
| **Broadcast** | Aligns inputs with different shapes through broadcasting | Add, Mul, Sub | Medium |
| **Conversion** | Changes a layout or shape, or combines or splits tensors | Transpose, Concat, Split | Medium |
| **Matrix multiplication** | Compute-intensive matrix products on the Cube unit | MatMul, BatchMatMul | High |
| **Convolution** | Applies a sliding window over spatial dimensions | Conv2D, DepthwiseConv | High |

---

## Design Considerations for All Categories

### 1. Partition Work Across Cores

Determine how to distribute work across AI Cores.

Consider the following factors.
- Load balance. Distribute work as evenly as possible.
- Data locality. Assign adjacent data to the same core when possible.
- Tile granularity. Small tiles incur scheduling overhead, while large tiles can reduce parallelism.

Record these decisions.
- [ ] How work is partitioned, including the split dimension
- [ ] Amount of work per AI Core
- [ ] Number of AI Cores used

### 2. Partition Work into Tiles for UB

Determine how much data one tile can process.

Consider the following factors.
- UB capacity (192 KB on A2/A3 and 248 KB on A5)
- Data processed per tile
- Whether processing requires multiple chunks

Record these decisions.
- [ ] Amount of data processed per tile
- [ ] Whether to split processing into chunks
- [ ] Formula for the chunk size

### 3. Plan Buffer Allocation

Identify the buffers and their sizes.

Account for these buffers and options.
- Input buffer (`inQueue`)
- Output buffer (`outQueue`)
- Intermediate computation buffers (`tmpBuf`, `workBuf`, and others)
- Double buffering

Record these decisions.
- [ ] Each buffer and its purpose
- [ ] Formula for each buffer's size
- [ ] Total UB usage

### 4. Cover Execution Branches

Identify the cases that require distinct handling.

Typical conditions include the following.
- Data type: FP32, FP16, BF16, or INT8
- Tensor size: large or small
- Data alignment: 32-byte aligned or unaligned
- Boundary cases: minimum, maximum, and special values

Record these decisions.
- [ ] Branch selection conditions
- [ ] Handling for each branch
- [ ] Boundary test cases

---

## Elementwise Operator Tiling

### Identify an Elementwise Operation

Elementwise operations have identical input and output shapes and no dependencies between elements.

```
Given: N input shapes and M output shapes

Are all input and output shapes identical?
  ├─ YES → Elementwise. Flatten to dim0 and process linearly in 1D.
  └─ NO  → Broadcast
```

### General Rules

- **Multicore alignment**. Align the element count to a multiple of 512 (`ELEM_ALIGN_FACTOR`) and assign at least 4 KB of data per core.
- **UB alignment**. Align to 256 B for efficient vector instructions.
- **Full and final blocks**. The final block may be smaller, changing the loop count and tail size.

### Tiling Parameter Example

```cpp
// Host-side tiling calculation
constexpr uint64_t UB_SIZE = 192 * 1024;  // UB capacity on A2/A3
constexpr uint32_t TYPE_SIZE = sizeof(T);
constexpr uint32_t ELEM_ALIGN_FACTOR = 512;

// 1. Calculate the total element count.
uint32_t totalLength = 1;
for (int i = 0; i < rank; i++) {
    totalLength *= shape_dims.GetDim(i);
}

// 2. Partition work across cores.
uint32_t coreNum = platform.GetCoreNum();
uint32_t totalLengthAligned = ((totalLength + ELEM_ALIGN_FACTOR - 1) / ELEM_ALIGN_FACTOR) * ELEM_ALIGN_FACTOR;
uint32_t avgLengthPerCore = totalLengthAligned / coreNum;
uint32_t tailLength = totalLengthAligned % coreNum;

// 3. Partition work into tiles for UB.
// Double buffering: two input and two output buffers.
uint32_t tileSize = (UB_SIZE / 4) / TYPE_SIZE;
tileSize = (tileSize / ELEM_ALIGN_FACTOR) * ELEM_ALIGN_FACTOR;  // Round down for alignment

// 4. Populate the tiling data.
tiling->totalLength = totalLength;
tiling->tileSize = tileSize;
tiling->blockDim = coreNum;
```

---

## Reduction Operator Tiling

### Key Considerations

- **Multiple reduction axes**. Handle the axis argument, including reductions over more than one dimension.
- **Intermediate results**. Allocate buffers for partial reductions.
- **Numerical stability**. Softmax subtracts the maximum first. LayerNorm requires the mean and variance.

### Common Patterns

| Pattern | Use cases | Characteristics |
|------|---------|------|
| **Row-wise processing** | Softmax, LayerNorm | Process independent rows in parallel |
| **Blocked reduction** | ReduceSum on large tensors | Accumulate partial reductions and combine them at the end |
| **Welford's algorithm** | LayerNorm | Computes mean and variance in a single pass |

---

## Broadcast Operator Tiling

### Key Considerations

- **Broadcast alignment**. Align the dimensions of inputs with different shapes according to the broadcast rules.
- **Memory access**. Repeated reads of a small tensor may benefit from a specialized access pattern.

### Common Patterns

| Pattern | Use cases | Characteristics |
|------|---------|------|
| **Scalar broadcast** | Add(x, scalar) | Copy the scalar to UB and use Adds or Muls as appropriate |
| **Vector broadcast** | Add([N], [1]) | Replicate the smaller vector using the ARA pattern |
| **Multidimensional broadcast** | Add([B,N,C], [1,N,1]) | Compute broadcast strides |

---

## Tiling Data Structure Template

```cpp
// op_kernel/op_tiling.h
struct TilingData {
    // Shared parameters
    uint32_t totalLength;    // Total number of elements
    uint32_t tileSize;       // Elements processed per tile
    uint32_t blockDim;       // Number of cores
    int32_t dtype;           // Data type
    
    // Elementwise parameters
    // No additional parameters
    
    // Reduction parameters
    uint32_t axis;           // Reduction axis
    uint32_t axisLength;     // Reduction axis length
    uint32_t outerLength;    // Outer loop count
    uint32_t innerLength;    // Inner loop count
    
    // Broadcast parameters
    uint32_t broadcastDim;   // Broadcast dimension
    uint32_t broadcastSize;  // Broadcast size
};
```

---

## Checklists

### Tiling Design

- [ ] Identify the operator category, such as elementwise, reduction, or broadcast.
- [ ] Design the multicore partition.
- [ ] Determine the tile size for UB.
- [ ] Allocate input, output, and intermediate buffers.
- [ ] Evaluate double buffering.
- [ ] Cover data type, shape, and alignment branches.
- [ ] Design boundary tests.

### Host Implementation

- [ ] Compute `totalLength` correctly.
- [ ] Set `blockDim` correctly.
- [ ] Compute `tileSize` correctly.
- [ ] Handle the final core and final tile.
- [ ] Read attributes and value-dependent inputs correctly.
- [ ] Set the workspace size.

### Kernel Implementation

- [ ] Use `blockIdx_` to compute offsets.
- [ ] Handle the final core and final tile.
- [ ] Use `DataCopyPad` for unaligned transfers.
- [ ] Manage buffers with EnQue, DeQue, and FreeTensor as appropriate.
- [ ] Support the required data types with templates.
