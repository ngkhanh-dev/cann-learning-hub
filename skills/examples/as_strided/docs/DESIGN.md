# as_strided Operator Design and Implementation

---

## 0. Overview

### 0.0 Scope of the Requirements

This is a general-purpose operator. It accepts float16, float32, and int32, and supports arbitrary shapes and strides for ranks 1 through 4.

### 0.1 Operator Specification

| Item | Specification |
|-----|------|
| Operator name | as_strided |
| Operator category | Conversion (Index/Gather) |
| Scope | General-purpose |
| Supported data types | float16, float32, int32 |
| Target processor | ascend910b |
| Constraints | Strides may be positive, negative, or zero. The storage offset must be nonnegative. Transfers that are not 32-byte aligned are supported. |

---

## 1. Operator Design

### 1.1 Mathematical Definition

```
Input:      input_x, any shape, dtype ∈ {float16, float32, int32}
Attributes: size[n], output dimension sizes
            stride[n], output strides, which may be positive, negative, or zero
            storage_offset, a nonnegative base offset
Output:     output, with shape = size and the same dtype as input_x

Indexing equation:
output[i_0, i_1, ..., i_{n-1}] = input_x[storage_offset + Σ(i_j × stride_j)]

where i_j ∈ [0, size_j) and j = 0, 1, ..., n-1
```

Each position in the flattened output gathers an element from the input. The stride vector and storage offset determine the source position, which may be noncontiguous.

### 1.2 API Mapping

| Operation | API | Key parameters | Layout |
|---------|---------|---------|---------|
| Copy input from GM to UB | DataCopyPad | blockCount=1, blockLen=inputBytes | Contiguous GM to contiguous UB |
| Gather elements by offset | Gather | dst, src, srcOffset, srcBaseOffset=0, count | Gather within UB using byte offsets |
| Copy output from UB to GM | DataCopyPad | blockCount=1, blockLen=outputBytes | Contiguous UB to contiguous GM |
| Copy offset table from GM to UB | DataCopyPad | blockCount=1, blockLen=offsetTileBytes | Contiguous device-side offset storage to UB |
| Copy one element from GM to UB (Path B) | DataCopyPad | blockCount=1, blockLen=sizeof(T) | One GM element to UB |

#### 1.2.1 Validate API Semantics

| API | Layout | Requirement | Overload | Constraints | Match |
|-----|---------|---------|---------|---------|-----|
| DataCopyPad (GM→UB) | Contiguous GM data that may be unaligned to 32 bytes | Copy the full input to UB | `DataCopyPad(dst, src, DataCopyExtParams, DataCopyPadExtParams)` | dst starts at a 32-byte boundary. blockLen is in bytes. | ✅ |
| Gather (UB→UB) | Contiguous input in UB and a uint32_t table of byte offsets | Gather source elements by offset | `Gather<T>(dst, src, srcOffset, srcBaseOffset, count)` | dst, src, and srcOffset start at 32-byte boundaries. T supports half, float, and int32_t. Offsets are in bytes, and srcBaseOffset aligns to the element size. | ✅ |
| DataCopyPad (UB→GM) | Contiguous UB data with a potentially unaligned logical length | Copy output to GM | `DataCopyPad(dst, src, DataCopyExtParams)` | src starts at a 32-byte boundary. blockLen is in bytes. The destination in GM has no alignment constraint in this case. | ✅ |
| DataCopyPad (offset table→UB) | Contiguous precomputed table in GM | Copy offsets to UB | `DataCopyPad(dst, src, DataCopyExtParams, DataCopyPadExtParams)` | dst starts at a 32-byte boundary. blockLen is in bytes. | ✅ |

**Verification checklist**
- [x] GM→UB DataCopyPad supports unaligned transfer lengths from contiguous GM.
- [x] Gather supports half, float, and int32_t with input data and byte offsets in UB.
- [x] UB→GM DataCopyPad supports unaligned transfer lengths and omits padding when writing to GM.
- [x] DataCopyPad can move a contiguous precomputed offset table to UB.
- [x] Checked the API usage against the official documentation.
- [x] Recorded the verification.

**Gather constraints**
- The target supports half, float, and int32_t. ✅
- srcOffset is a `LocalTensor<uint32_t>` containing byte offsets. ✅
- srcBaseOffset is a uint32_t byte offset aligned to the element size. ✅
- count is the number of elements to gather. ✅
- The dst, src, and srcOffset start addresses must be 32-byte aligned. ✅
- Each offset must address valid source data in UB. Host precomputation guards invalid indices. ✅

### 1.3 Data Flow

**Path A: Stage the entire input in UB.**

```
Host: compute srcIdx for each output and constrain it to [0, inputTotalElements-1].
      Write the resulting byte offsets to device-side table storage.

Input input_x (GlobalTensor)
    ↓ DataCopyPad (copy the entire input once)
Input input_x (LocalTensor, VECIN)
    ↓ [per tile loop:]
    Offset table workspace[offsetStart..offsetStart+tileSize] (GlobalTensor)
    ↓ DataCopyPad (copy the current tile's offset table)
    Offset table offsetLocal (LocalTensor, VECCALC)
    ↓ Gather (read inputLocal using the offset table)
Output output (LocalTensor, VECOUT, double-buffered)
    ↓ DataCopyPad (unaligned writeback)
Output output (GlobalTensor)
```

**Path B: Use the fallback when the full input cannot fit in UB.**

```
Host: compute srcIdx for each output and constrain it to [0, inputTotalElements-1].
      Write the resulting srcIdx table to device-side storage.

[per tile loop:]
    Source index table workspace[srcIdxStart..srcIdxStart+tileSize] (GlobalTensor)
    ↓ DataCopyPad (copy the current tile's source indices)
    Source index table srcIdxLocal (LocalTensor, VECCALC)
    ↓ [per element in tile:]
    Input input_x[srcIdx[i]] (GlobalTensor)
        ↓ DataCopyPad (copy one element, blockLen=sizeof(T))
    Temporary tmpLocal (LocalTensor, VECIN, 32-byte aligned)
        ↓ GetValue and SetValue place the element in the output tile
Output output (LocalTensor, VECOUT)
    ↓ DataCopyPad (unaligned writeback)
Output output (GlobalTensor)
```

### 1.4 Computation

**Host precomputation and kernel execution**

```
Precompute once on the host. The original design sketches use workspace for the table. The implementation appends it to tiling data as described in §1.5.
  1. For each output element f ∈ [0, totalOutputElements):
     a. Recover the multidimensional index (i_0,...,i_{n-1}) from the flat index f.
     b. Compute srcIdx = storage_offset + Σ(i_j × stride_j).
     c. Ensure srcIdx is in [0, inputTotalElements - 1].
     d. For Path A, fill the byte offset table with offset[f] = srcIdx × sizeof(T).
        For Path B, fill the source index table with srcIdxTable[f] = srcIdx.

Execute the kernel one tile at a time:
  Path A:
    1. Use DataCopyPad to copy the current tile's offsets into UB.
    2. Use Gather to read inputLocal into outputLocal.
    3. Use DataCopyPad to write back to GM.
  Path B:
    1. Use DataCopyPad to copy the current tile's source indices into UB.
    2. Read inputGlobal[srcIdx[i]] from GM into tmpLocal one element at a time with DataCopyPad.
    3. Use GetValue and SetValue to place each element in outputLocal.
    4. Use DataCopyPad to write back to GM.
```

**Execution path comparison**

| Operation | Path A (full input in UB) | Path B (input in GM) |
|------|-------------------|---------------------|
| Input staging | One full GM→UB DataCopyPad | Elementwise GM→UB DataCopyPad |
| Offset or index table | Precompute byte offsets on the host and transfer them to UB with DataCopyPad | Precompute source indices on the host and transfer them to UB with DataCopyPad |
| Gather operation | Gather hardware instruction | Elementwise GetValue and SetValue |
| Output writeback | Batched UB→GM DataCopyPad | Batched UB→GM DataCopyPad |
| Transfer pattern | One large input DMA, then one table DMA, Gather, and writeback DMA per tile | One table DMA and one writeback DMA per tile, plus one DMA per output element |

**Design decisions**

1. **Path selection**. The host checks whether the input, offset tile, and output buffers fit the UB budget. The double-buffered Path A condition is given in §2.4.1.
2. **Index precomputation**. Compute source indices and byte offsets on the host to avoid repeated SetValue, division, and modulo in the main execution path.
3. **Bounds handling**. Check source indices against [0, inputTotalElements-1] during precomputation. Invalid indices from negative strides or other parameters must not produce out-of-range Gather offsets.
4. **Zero stride**. All positions along the dimension refer to the same source element. Gather can consume repeated offsets.
5. **Unaligned transfers**. Use DataCopyPad for CopyIn and CopyOut.
6. **Double buffering**. Double-buffer Path A's outQueueDst so the current tile's CopyOut can overlap with Gather and offset CopyIn for the next tile.

**Length parameters**

| Parameter | Logical length | Aligned length |
|---------|-----------|-----------|
| DataCopyPad blockLen / Gather count | ✓ | ✗ |
| UB data offset or buffer size | ✗ | ✓ |

### 1.5 Memory and Buffer Plan

**UB capacity**. Ascend 910B (DAV_2201) has **192 KiB (196608 bytes)** of UB according to the `__NPU_ARCH__ == 2201` definition in CANN 9.0.0's `kernel_utils_constants.h`.

> This design uses a compile-time constant because `GetUBSizeInBytes()` is unavailable on the target.

**Path A buffers**

| Buffer | Purpose | Size | TPosition | Double buffering |
|------------|------|---------|-----------|--------------|
| inQueueSrc | Full input | AlignUp(inputTotalElements × sizeof(T), 32) | VECIN | No, one full-input CopyIn |
| tmpQueueOffset | Gather offsets | AlignUp(tileSize × sizeof(uint32_t), 32) | VECCALC | No |
| outQueueDst | Output tile | AlignUp(tileSize × sizeof(T), 32) | VECOUT | **Yes**, to overlap CopyOut and Compute |

**Total Path A UB use**

```
ubUsed = AlignUp(inputTotalElements × sizeof(T), 32)    // Full input
       + AlignUp(tileSize × 4, 32)                        // Offset table
       + AlignUp(tileSize × sizeof(T), 32) × 2            // Double-buffered output tile
```

Constraint: `ubUsed ≤ 192 KiB (196608 bytes)`.

**Path B buffers**

| Buffer | Purpose | Size | TPosition | Double buffering |
|------------|------|---------|-----------|--------------|
| inQueueTmp | Temporary storage for one element | 32 bytes (minimum alignment unit) | VECIN | No |
| tmpQueueSrcIdx | Source index table | AlignUp(tileSize × sizeof(uint32_t), 32) | VECCALC | No |
| outQueueDst | Output tile | AlignUp(tileSize × sizeof(T), 32) | VECOUT | No |

**Total Path B UB use**

```
ubUsed = 32                                              // Temporary storage for one element
       + AlignUp(tileSize × 4, 32)                        // Source index table
       + AlignUp(tileSize × sizeof(T), 32)                // Output tile
```

**Offset and index table storage**

| Table | Size | Storage | Fallback |
|------|------|---------|------|
| Path A: byte offsets | totalOutputElements × sizeof(uint32_t) | Appended to tiling data | Compute indices incrementally in the kernel if the table exceeds capacity |
| Path B: source indices | totalOutputElements × sizeof(uint32_t) | Appended to tiling data | Compute indices incrementally in the kernel if the table exceeds capacity |

> CANN 9.0's gert::TilingContext does not expose GetWorkspaceData, so TilingFunc appends the table to the tiling payload with `GetRawTilingData()->Append()`. The kernel obtains the address with `tiling + sizeof(AsStridedTilingData)` and copies the table to UB with DataCopyPad. If the table exceeds the tiling capacity, a mixed-radix counter advances indices using additions, subtractions, and comparisons.

---

## 2. Architecture

### 2.1 Multicore Partitioning

| Item | Description |
|-----|------|
| Partitioning dimension | Flatten the output and assign contiguous element ranges |
| Elements per core | `coreElements = CeilDiv(totalOutputElements, blockDim)` |
| Active cores | Compute `blockDim = min(available AI Cores, totalOutputElements)` at runtime |
| Load balance | Divide output elements across cores and assign the remainder to the final active range |

The kernel calculates its own range using shared tiling data.

```cpp
uint32_t blockIdx = GetBlockIdx();
uint32_t coreElements = CeilDiv(totalOutputElements, blockDim);
uint32_t coreOffset = blockIdx * coreElements;
// Adjust the final core's range.
if (coreOffset + coreElements > totalOutputElements) {
    coreElements = totalOutputElements - coreOffset;
}
```

### 2.2 UB Tiling

| Item | Description |
|-----|------|
| UB capacity | 192 KiB on ascend910b (DAV_2201) |
| Elements per iteration | tileSize output elements |
| Batching | Process the output in tiles |
| Tile size | See the calculation below |

**Tile-size calculation**

```cpp
constexpr uint32_t UB_SIZE = 196608;  // 192KB (DAV_2201)
constexpr uint32_t RESERVED = 8192;   // Reserve 8 KiB.
uint32_t ubBudget = UB_SIZE - RESERVED;  // 188416

if (pathA) {
    // Path A: the full input is in UB. Budget for offsets and two output tiles.
    uint32_t inputBytes = AlignUp(inputTotalElements * sizeof(T), 32);
    uint32_t remainBudget = ubBudget - inputBytes;
    // Offset table: tileSize * 4. Output: tileSize * sizeof(T) * 2.
    uint32_t perTileBytes = 4 + sizeof(T) * 2;  // Bytes per element
    tileSize = (remainBudget / perTileBytes) & ~0x7;  // Round down to a multiple of eight elements.
    tileSize = max(tileSize, 8);  // Use at least eight elements.
} else {
    // Path B: budget for the source index table and one output tile.
    uint32_t remainBudget = ubBudget - 32;  // Subtract temporary storage for one element.
    // Source indices: tileSize * 4. Output: tileSize * sizeof(T).
    uint32_t perTileBytes = 4 + sizeof(T);  // Bytes per element
    tileSize = (remainBudget / perTileBytes) & ~0x7;
    tileSize = max(tileSize, 8);
}
```

### 2.3 Branch Coverage

| Condition | Handling |
|---------|---------|
| Data type | Dispatch through TilingKey using DT_FLOAT16(0), DT_FLOAT(1), or DT_INT32(2) and a templated kernel |
| Input size (Path A/B) | The host checks whether the input fits the UB budget and sets pathFlag |
| Large shape | Multicore partitioning and a loop over UB tiles |
| Small shape | One core or a few cores, possibly with a single tile |
| Aligned transfers | Use the same DataCopyPad path for CopyIn and CopyOut |
| Unaligned transfers | DataCopyPad handles padding. blockLen contains the logical byte count. |
| Positive stride | Compute the index normally and use a nonnegative byte offset |
| Negative stride | Bounds-check source indices during precomputation to prevent out-of-range Gather |
| Zero stride | Repeated offsets read the same source element |
| Out-of-range index | Substitute source index 0 when srcIdx < 0 or srcIdx >= inputTotalElements to avoid a hardware fault |

### 2.4 Path-Specific Design

#### 2.4.1 Path A: Full Input in UB with Gather

**Condition**: `inputTotalBytes + offsetTableTileBytes + outputTileBytes × 2 ≤ UBBudget`

**Initialization pseudocode**

```cpp
// Bind flattened one-dimensional GlobalBuffer views.
inputGlobal.SetGlobalBuffer((__gm__ T*)inputGM);
outputGlobal.SetGlobalBuffer((__gm__ T*)outputGM);
offsetGlobal.SetGlobalBuffer((__gm__ uint32_t*)workspaceGM);  // Precomputed offsets in workspace in this sketch.

// Copy the complete input once.
LocalTensor<T> inputLocal = inQueueSrc.AllocTensor<T>();
DataCopyExtParams inParams{1, (uint32_t)(inputTotalElements * sizeof(T)), 0, 0, 0};
DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
DataCopyPad(inputLocal, inputGlobal, inParams, padParams);
inQueueSrc.EnQue(inputLocal);
```

**Computation pseudocode**

```cpp
// Path A: the input is in UB (inputLocal). Process the output one tile at a time.
LocalTensor<T> inputLocal = inQueueSrc.DeQue<T>();  // Reuse the full input throughout Process.

for (uint32_t tile = 0; tile < tilesPerCore; tile++) {
    uint32_t tileStart = coreOffset + tile * tileSize;
    uint32_t curTileSize = min(tileSize, coreElements - tile * tileSize);

    // 1. Copy the current tile's Gather byte offsets from workspace in this sketch.
    LocalTensor<uint32_t> offsetLocal = tmpQueueOffset.AllocTensor<uint32_t>();
    DataCopyExtParams offParams{1, curTileSize * sizeof(uint32_t), 0, 0, 0};
    DataCopyPadExtParams<uint32_t> offPadParams{false, 0, 0, 0};
    DataCopyPad(offsetLocal, offsetGlobal[tileStart], offParams, offPadParams);
    tmpQueueOffset.EnQue(offsetLocal);

    // 2. Gather values.
    LocalTensor<uint32_t> offLocal = tmpQueueOffset.DeQue<uint32_t>();
    LocalTensor<T> outputLocal = outQueueDst.AllocTensor<T>();
    Gather(outputLocal, inputLocal, offLocal, 0, curTileSize);
    outQueueDst.EnQue(outputLocal);
    tmpQueueOffset.FreeTensor(offLocal);

    // 3. Write the tile to GM.
    LocalTensor<T> outLocal = outQueueDst.DeQue<T>();
    DataCopyExtParams outParams{1, curTileSize * sizeof(T), 0, 0, 0};
    DataCopyPad(outputGlobal[tileStart], outLocal, outParams);
    outQueueDst.FreeTensor(outLocal);
}

inQueueSrc.FreeTensor(inputLocal);
```

**Buffers**

| Buffer | Purpose | Size | Double buffering |
|------------|------|---------|--------------|
| inQueueSrc | Full input | AlignUp(inputTotalElements × sizeof(T), 32) | No |
| tmpQueueOffset | Gather offsets per tile | AlignUp(tileSize × 4, 32) | No |
| outQueueDst | Output tile | AlignUp(tileSize × sizeof(T), 32) | **Yes** |

#### 2.4.2 Path B: Elementwise DataCopyPad for Large Inputs

**Condition**: `inputTotalBytes + offsetTableTileBytes + outputTileBytes × 2 > UBBudget`

**Initialization pseudocode**

```cpp
// Bind flattened one-dimensional GlobalBuffer views.
inputGlobal.SetGlobalBuffer((__gm__ T*)inputGM);
outputGlobal.SetGlobalBuffer((__gm__ T*)outputGM);
srcIdxGlobal.SetGlobalBuffer((__gm__ uint32_t*)workspaceGM);  // Precomputed indices in workspace in this sketch.
```

**Computation pseudocode**

```cpp
// Path B: the input stays in GM. Read one element at a time and assemble an output tile.
LocalTensor<T> outputLocal = outQueueDst.AllocTensor<T>();

for (uint32_t tile = 0; tile < tilesPerCore; tile++) {
    uint32_t tileStart = coreOffset + tile * tileSize;
    uint32_t curTileSize = min(tileSize, coreElements - tile * tileSize);

    // 1. Copy the current tile's source indices from workspace in this sketch.
    LocalTensor<uint32_t> srcIdxLocal = tmpQueueSrcIdx.AllocTensor<uint32_t>();
    DataCopyExtParams idxParams{1, curTileSize * sizeof(uint32_t), 0, 0, 0};
    DataCopyPadExtParams<uint32_t> idxPadParams{false, 0, 0, 0};
    DataCopyPad(srcIdxLocal, srcIdxGlobal[tileStart], idxParams, idxPadParams);
    tmpQueueSrcIdx.EnQue(srcIdxLocal);

    LocalTensor<uint32_t> idxLocal = tmpQueueSrcIdx.DeQue<uint32_t>();

    // 2. Read elements from GM into the output tile in UB.
    for (uint32_t i = 0; i < curTileSize; i++) {
        uint32_t srcIdx = idxLocal.GetValue(i);  // Read the precomputed source index.
        // Copy one input element from GM into temporary UB storage.
        LocalTensor<T> tmpLocal = inQueueTmp.AllocTensor<T>();
        DataCopyExtParams inParams{1, sizeof(T), 0, 0, 0};
        DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
        DataCopyPad(tmpLocal, inputGlobal[srcIdx], inParams, padParams);
        inQueueTmp.EnQue(tmpLocal);

        // Write the temporary value to its place in the output tile.
        LocalTensor<T> valLocal = inQueueTmp.DeQue<T>();
        T val = valLocal.GetValue(0);
        outputLocal.SetValue(i, val);
        inQueueTmp.FreeTensor(valLocal);
    }

    tmpQueueSrcIdx.FreeTensor(idxLocal);

    // 3. Write the tile to GM.
    outQueueDst.EnQue(outputLocal);
    LocalTensor<T> outLocal = outQueueDst.DeQue<T>();
    DataCopyExtParams outParams{1, curTileSize * sizeof(T), 0, 0, 0};
    DataCopyPad(outputGlobal[tileStart], outLocal, outParams);
    outQueueDst.FreeTensor(outLocal);
    outputLocal = outQueueDst.AllocTensor<T>();
}
```

**Buffers**

| Buffer | Purpose | Size |
|------------|------|---------|
| inQueueTmp | Temporary storage for one element | 32 bytes |
| tmpQueueSrcIdx | Source indices per tile | AlignUp(tileSize × 4, 32) |
| outQueueDst | Output tile | AlignUp(tileSize × sizeof(T), 32) |

**Performance considerations**
- Path B uses scalar GetValue and SetValue on LocalTensor inside UB. The API allows these accesses, but their throughput is limited. Path B is the fallback for large inputs and is outside performance acceptance.
- Copying a precomputed index table with DataCopyPad removes repeated division and modulo from the kernel.

### 2.5 TilingData Layout

```cpp
struct AsStridedTilingData {
    uint32_t totalOutputElements;   // Total output elements = product(size)
    uint32_t tileSize;              // Elements per tile
    uint32_t inputTotalElements;    // Total input elements
    uint32_t ndim;                  // Rank (1–4)
    uint32_t size[4];               // Output dimension sizes
    int32_t stride[4];              // Signed output strides
    int32_t storageOffset;          // Storage offset
    uint32_t dimStride[4];          // Cumulative dimension strides used for host precomputation
    uint32_t pathFlag;              // 0=PathA, 1=PathB
    uint32_t blockDim;              // Core count. Use GetBlockIdx() to compute each core's offset.
    uint32_t offsetTableInTiling;   // 1: appended table. 0: incremental kernel indexing.
};
```

**Layout rationale**
- The host writes TilingData once and every core reads it. The kernel computes `coreElements` and `coreOffset` using `GetBlockIdx()` and `blockDim`.
- Retain `dimStride` for host-side offset precomputation. The precomputed kernel branch does not need it for indexing.
- `offsetTableInTiling` records whether the table was appended. When it is 1, DataCopyPad loads the table. When it is 0, the kernel computes indices incrementally.

**Cumulative dimension strides on the host**

```cpp
// dimStride[d] = size[d+1] * size[d+2] * ... * size[ndim-1]
// For example, in 3D: dimStride[0] = size[1]*size[2], dimStride[1] = size[2], dimStride[2] = 1.
dimStride[ndim - 1] = 1;
for (int d = ndim - 2; d >= 0; d--) {
    dimStride[d] = dimStride[d + 1] * size[d + 1];
}
```

**Host-side offset precomputation**

```cpp
// Precompute one offset or source index per output element.
uint32_t* offsetTable = workspace;  // Path A: byte offsets. Path B: source indices.
for (uint32_t f = 0; f < totalOutputElements; f++) {
    // Recover multidimensional indices from the flat index.
    int32_t srcIdx = storageOffset;
    uint32_t remaining = f;
    for (int d = 0; d < ndim; d++) {
        uint32_t i_d = remaining / dimStride[d];
        remaining = remaining % dimStride[d];
        srcIdx += (int32_t)i_d * stride[d];
    }
    // Guard against invalid offsets from negative strides or out-of-range parameters.
    if (srcIdx < 0 || (uint32_t)srcIdx >= inputTotalElements) {
        srcIdx = 0;  // Substitute a valid index to avoid a device fault.
    }
    if (pathA) {
        offsetTable[f] = (uint32_t)srcIdx * sizeof(T);  // byte offset for Gather
    } else {
        offsetTable[f] = (uint32_t)srcIdx;  // element index for DataCopyPad
    }
}
```

### 2.6 Host Tiling Workflow

```cpp
// 1. Read attributes.
auto size = op.GetAttrListInt("input_size");
auto stride = op.GetAttrListInt("input_stride");
auto storageOffset = op.GetAttrInt("input_storage_offset");

// 2. Compute the total output element count.
uint32_t totalOutputElements = 1;
for (auto s : size) totalOutputElements *= s;

// 3. Compute dimStride.
// Use the calculation in §2.5.

// 4. Select the execution path.
uint32_t inputTotalElements = op.GetInputShape(0).TotalCount();
uint32_t inputBytes = inputTotalElements * sizeof(T);
uint32_t ubBudget = 196608 - 8192;  // 192KB - 8KB reserved = 188416
uint32_t tileSize = ...;  // Use the calculation in §2.2.
uint32_t offsetTileBytes = AlignUp(tileSize * 4, 32);
uint32_t outputTileBytes = AlignUp(tileSize * sizeof(T), 32);
bool pathA = (inputBytes + offsetTileBytes + outputTileBytes * 2 <= ubBudget);  // Double Buffer

// 5. Partition the output across cores.
uint32_t coreNum = platform_ascendc::PlatformAscendCManager::GetInstance()->GetCoreNumAiv();
uint32_t blockDim = min(coreNum, totalOutputElements);

// 6. Precompute the offset table and append it to tiling data.
// Use the host precomputation in §2.5.
// If the table fits, append it and set offsetTableInTiling=1.
// Otherwise set offsetTableInTiling=0 to select incremental kernel indexing.

// 7. Fill TilingData.
tiling.totalOutputElements = totalOutputElements;
tiling.tileSize = tileSize;
tiling.inputTotalElements = inputTotalElements;
tiling.ndim = size.size();
tiling.blockDim = blockDim;
// ... remaining fields ...
```

---

## 3. Design Checklist
- [x] Flatten and partition output elements across cores. Compute coreOffset in the kernel.
- [x] Budget Path A UB for the full input, offset table, and two output tiles. Budget Path B UB for one temporary element, the source index table, and one output tile.
- [x] Define buffer layouts, sizes, and double buffering for both paths.
- [x] Cover three data types, both paths, positive/negative/zero strides, aligned and unaligned transfers, and invalid indices.
- [x] Specify Gather, the elementwise fallback, and host precomputation.
- [x] Specify storage for precomputed byte offsets and source indices.
- [x] Guard source indices for negative-stride and out-of-range cases.
