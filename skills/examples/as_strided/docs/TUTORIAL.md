# Ascend C Operator Development Tutorial: as_strided

> This tutorial uses the CANNJudge as_strided problem to cover requirements, architecture, a design walkthrough, implementation, review, fixes, performance verification, submission, and ranking. It includes the design, source code, review evidence, and lessons from the exercise.

---

## Contents

1. [Development workflow](#1-development-workflow)
2. [Step 1: Environment and CANNJudge template](#step-1-environment-and-cannjudge-template)
3. [Step 2: Requirements and architecture](#step-2-requirements-and-architecture)
4. [Step 2.5: Design walkthrough](#step-25-design-walkthrough)
5. [Step 3: Implementation and source code](#step-3-implementation-and-source-code)
6. [Step 4: Code review](#step-4-code-review)
7. [Step 5: Review fixes](#step-5-review-fixes)
8. [Step 6: Performance verification](#step-6-performance-verification)
9. [Step 7: CANNJudge submission and ranking](#step-7-cannjudge-submission-and-ranking)
10. [Lessons from the exercise](#lessons-from-the-exercise)

---

## 1. Development Workflow

This Ascend C exercise follows seven development steps, each with a verification checkpoint.

```
Step 1: Check the environment and download the CANNJudge starter project → verify all_passed.
Step 2: Design (Architect) → DESIGN.md and PLAN.md
Step 2.5: Walk through the design (Developer and Architect) → WALKTHROUGH.md
Step 3: Implementation (Developer) → build and tests passed
Step 4: Review (Reviewer) → REVIEW.md (PASS or FAIL)
Step 5: Address review findings, up to three rounds in this workflow → PASS
Step 6: Verify performance → archive profiling data
Step 7: Submit to CANNJudge → check the ranking
```

**Development practices**
- **Build incrementally**. Compile the empty kernel, add tiling, implement computation, and run the tests.
- **Design first**. Review the design before writing the implementation.
- **Verify APIs**. Check the documented constraints for each API used.
- **Start from the template**. Download the CANNJudge project layout for the problem.

---

## Step 1: Environment and CANNJudge Template

### 1.1 Initialize the Local Project Directory

```bash
bash workflows/scripts/init_operator_project.sh as_strided
```

Create the local documentation directory:
```
operators/as_strided/
├── docs/       # DESIGN.md, PLAN.md, REVIEW.md, and other documents
├── build/      # Build output
└── test/       # Test data
```

> `init_operator_project.sh` creates the documentation and test layout. Obtain the source directory from the problem's template so the build layout matches the evaluator.

### 1.2 Verify the Environment

```bash
bash workflows/scripts/verify_environment.sh as_strided
```

Check the CANN installation, compiler, headers, libraries, and NPU.

All checks passed for the example, with an Ascend 910B3 available.

| Field | Value |
|------|-----|
| CANN version | 9.0.0 |
| Compiler | /home/developer/Ascend/cann-9.0.0/aarch64-linux/ccec_compiler/bin/bisheng |
| NPU available | true |
| Device architecture | ascend910b (DAV_2201) |

### 1.3 Download the CANNJudge Starter Project

**Why start from the template?**

The evaluator expects a project layout with CMakeLists.txt, op_kernel/, and op_host/. The reported evaluator used CANN 8.5, while local development used CANN 9.0. A project created independently may have the following incompatibilities.
- A CMakeLists.txt format mismatch can prevent compilation.
- Incorrect filenames can prevent the evaluator from finding the entry point.
- API namespace differences can cause kernel compilation errors.

#### Option A: Download with the CANNJudge Skill

The `cannjudge-submit` skill signs in, downloads the project, and extracts it.

```
User: Download the CANNJudge as_strided starter project.

Agent using the cannjudge-submit skill:
1. Sign in to CANNJudge using RSA ciphertext.
2. Read the problem name, description, and problem_id through the API.
3. Download the starter project ZIP.
4. Extract it under operators/as_strided/code/.
5. Show the layout and editable files.
```

#### Option B: Download Directly through the API

```python
import requests, zipfile

session = requests.Session()
session.post('https://cannjudge.cn/api/users/login',
             json={"email": "your_email", "password": "your_password"})

problem_id = '69ce61bdfecdf0da46ccc4a0'  # as_strided
resp = session.get(f'https://cannjudge.cn/api/problems/{problem_id}/package',
                   params={"userId": user_id}, timeout=60)
with open("project.zip", "wb") as f:
    f.write(resp.content)
with zipfile.ZipFile("project.zip", "r") as zf:
    zf.extractall("operators/as_strided/code/")
```

**Downloaded project layout**

```
operators/as_strided/code/
├── CMakeLists.txt                  # Top-level build using npu_op_package
├── op_kernel/
│   ├── CMakeLists.txt              # Kernel build rules
│   ├── as_strided.cpp              # Kernel stub
│   ├── as_strided_tiling.h         # Tiling structure to extend
│   └── tiling_key_as_strided.h     # TilingKey for three data types
└── op_host/
    ├── CMakeLists.txt              # Host build rules
    └── as_strided.cpp              # Host tiling with attribute retrieval
```

> The evaluator in this exercise used CANN 8.5 and needed an explicit `using namespace AscendC;` in the kernel source. The local CANN 9.0 build already resolved these names. See [lesson 2](#2-cann-namespace-compatibility).

---

## Step 2: Requirements and Architecture

### 2.1 Operator Definition

PyTorch's **as_strided** operation creates a tensor view with the specified size, stride, and storage_offset. This Ascend C implementation materializes the result.

**Indexing equation**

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

Each position in the flattened output gathers an input element at a location determined by the strides and offset. The source reads may be noncontiguous.

**Inputs, attributes, and output**

| Role | Name | Type | Description |
|------|--------|------|------|
| INPUT | input_x | tensor (float16/float32/int32) | Input of any supported shape |
| ATTR | input_size | list_int | Output tensor shape |
| ATTR | input_stride | list_int | Output strides, which may be positive, negative, or zero |
| ATTR | input_storage_offset | int | Storage offset (≥ 0) |
| OUTPUT | output | tensor | Shape is input_size and dtype matches input_x |

**Accuracy targets**: float32 rtol/atol < 1e-5, float16 rtol/atol < 1e-3, and exact bitwise matching for int32.

### 2.2 Design Decisions

#### Decision 1: Two Execution Paths

| Path | Condition | Implementation | Performance |
|------|------|------|------|
| **Path A** | The entire input fits in the UB budget | Full-input DataCopyPad → Gather → DataCopyPad writeback | One large input DMA followed by one Gather per tile |
| **Path B** | The input exceeds the UB budget | Read individual elements from GM with DataCopyPad | Slower fallback |

UB capacity is 192 KiB. If the complete input cannot fit in the available capacity, Path B reads the necessary elements individually from GM.

Select the execution path as follows.

```
Path A: inputBytesAligned + offsetTileBytes + outputTileBytes × 2 ≤ UBBudget (192KB - 8KB)
Path B: otherwise
```

**Execution path comparison**

| Operation | Path A (full input in UB) | Path B (input in GM) |
|------|-------------------|---------------------|
| Input staging | One full GM→UB DataCopyPad | Elementwise GM→UB DataCopyPad |
| Offset or index table | Precompute byte offsets on the host, append to tiling data, and copy to UB with DataCopyPad | Precompute source indices on the host, append to tiling data, and copy to UB with DataCopyPad |
| Gather operation | Gather hardware instruction | Elementwise GetValue and SetValue |
| Output writeback | Batched UB→GM DataCopyPad | Batched UB→GM DataCopyPad |
| Transfer pattern | One large input DMA, then one table DMA, Gather, and writeback DMA per tile | One table DMA and one writeback DMA per tile, plus one DMA per output element |

#### Decision 2: Precompute Offsets on the Host

The device kernel has constraints on scalar floating-point and integer conversions. Repeated division and modulo in `__aicore__` are especially expensive for this design.

Precompute one entry per output element on the host, append it to the tiling binary with `GetRawTilingData()->Append()`, and transfer it to UB via DataCopyPad.

**Host precomputation**

```cpp
// dimStride[d] = size[d+1] * size[d+2] * ... * size[ndim-1]
dimStrideArr[ndim - 1] = 1;
for (int d = ndim - 2; d >= 0; d--) {
    dimStrideArr[d] = dimStrideArr[d + 1] * sizeArr[d + 1];
}

// Precompute the offset table.
for (uint32_t f = 0; f < totalOutputElements; f++) {
    int32_t srcIdx = storageOffset;
    uint32_t remaining = f;
    for (uint32_t d = 0; d < ndim; d++) {
        uint32_t i_d = remaining / dimStrideArr[d];
        remaining = remaining % dimStrideArr[d];
        srcIdx += (int32_t)i_d * strideArr[d];
    }
    // Clamp defensively to handle out-of-bounds indices from negative strides.
    if (srcIdx < 0 || (uint32_t)srcIdx >= inputTotalElements) {
        srcIdx = 0;
    }
    if (pathFlag == 0) {
        offsetTable[f] = (uint32_t)srcIdx * dtype_size;  // Path A: byte offset
    } else {
        offsetTable[f] = (uint32_t)srcIdx;                // Path B: element index
    }
}

// Append the table to the tiling data.
auto rawTiling = context->GetRawTilingData();
if (currentSize + tableBytes <= capacity) {
    rawTiling->Append(offsetTable.data(), totalOutputElements);
    offsetTableInTiling = 1;
}
```

#### Decision 3: Incremental Indexing Fallback

When a large output produces a table that exceeds the tiling capacity, the kernel uses a mixed-radix counter. Additions, subtractions, and comparisons replace integer division and modulo in the per-element loop.

```cpp
__aicore__ inline void advanceIncrementalState() {
    int32_t d = (int32_t)ndim - 1;
    multiIdx[d]++;
    curSrcIdx += strideArr[d];
    while (d > 0 && multiIdx[d] >= sizeArr[d]) {
        curSrcIdx -= (int32_t)sizeArr[d] * strideArr[d];
        multiIdx[d] = 0;
        d--;
        multiIdx[d]++;
        curSrcIdx += strideArr[d];
    }
    if (curSrcIdx < 0 || (uint32_t)curSrcIdx >= inputTotalElements) {
        curSrcIdx = 0;
    }
}
```

### 2.3 API Mapping and Validation

| Operation | API | Constraints | Verified |
|------|-----|---------|------|
| GM→UB transfer | DataCopyPad | Supports unaligned lengths. The destination starts at a 32-byte boundary. | ✅ |
| Gather within UB | Gather | srcOffset holds uint32_t byte offsets. Supports half, float, and int32_t. | ✅ |
| UB→GM transfer | DataCopyPad | Omits padding when writing to GM | ✅ |
| Offset table GM→UB | DataCopyPad | Load precomputed offsets from tiling data | ✅ |

#### API Semantics

| API | Layout | Requirement | Overload | Constraints | Match |
|-----|---------|---------|---------|---------|------|
| DataCopyPad (GM→UB) | Contiguous GM data that may be unaligned to 32 bytes | Copy the full input to UB | `DataCopyPad(dst, src, DataCopyExtParams, DataCopyPadExtParams)` | dst starts at a 32-byte boundary. blockLen is in bytes. | ✅ |
| Gather (UB→UB) | Contiguous input in UB and a uint32_t table of byte offsets | Gather source elements by offset | `Gather<T>(dst, src, srcOffset, srcBaseOffset, count)` | dst, src, and srcOffset start at 32-byte boundaries. T supports half, float, and int32_t. Offsets are in bytes, and srcBaseOffset aligns to the element size. | ✅ |
| DataCopyPad (UB→GM) | Contiguous UB data with a potentially unaligned logical length | Copy output to GM | `DataCopyPad(dst, src, DataCopyExtParams)` | src starts at a 32-byte boundary. blockLen is in bytes. The destination in GM has no alignment constraint in this case. | ✅ |
| DataCopyPad (Tiling→UB) | Contiguous precomputed offsets in tiling data | Copy offsets to UB | `DataCopyPad(dst, src, DataCopyExtParams, DataCopyPadExtParams)` | dst starts at a 32-byte boundary. blockLen is in bytes. | ✅ |

**Gather constraints**
- The target supports half, float, and int32_t. ✅
- srcOffset is a `LocalTensor<uint32_t>` containing byte offsets. ✅
- srcBaseOffset is a uint32_t byte offset aligned to the element size. ✅
- The dst, src, and srcOffset start addresses must be 32-byte aligned. ✅
- Each offset must address valid source data in UB. Host precomputation guards invalid indices. ✅

**DataCopyPad constraints**
- A3 supports GM→VECIN/VECOUT and VECIN/VECOUT→GM. ✅
- The API constraints cited here exclude direct GM→VECCALC on A3. The included source still declares the offset and index queues as VECCALC. Check the supported transfer route for the target and overload before reusing those queues.
- blockLen is in [1, 2097151], covering both the full input transfer in Path A and single-element transfers in Path B. ✅

**Length parameters**

| Parameter | Logical length | Aligned length |
|---------|-----------|-----------|
| DataCopyPad blockLen / Gather count | ✓ | ✗ |
| UB data offset or buffer size | ✗ | ✓ |

### 2.4 Data Flow

**Path A: Full input in UB**

```
Host precomputation: compute srcIdx for each output and constrain it to [0, N-1].
                     Append the byte offsets to the tiling data.

Input input_x (GlobalTensor)
    ↓ DataCopyPad (copy the full input once)
Input input_x (LocalTensor, VECIN)
    ↓ [per tile loop:]
    Offset table tilingGM[offsetStart..] (GlobalTensor)
    ↓ DataCopyPad (copy the current tile's offsets)
    Offset table offsetLocal (LocalTensor, VECCALC)
    ↓ Gather (read inputLocal using the offset table)
Output output (LocalTensor, VECOUT, double-buffered)
    ↓ DataCopyPad (unaligned writeback)
Output output (GlobalTensor)
```

**Path B: Large-input fallback**

```
Host precomputation: compute srcIdx for each output and constrain it to [0, N-1].
            write source indices and append them to the tiling data.

[per tile loop:]
    Source index table tilingGM[srcIdxStart..] (GlobalTensor)
    ↓ DataCopyPad (copy the current tile's source indices)
    ↓ [per element in tile:]
    Input input_x[srcIdx[i]] (GlobalTensor)
        ↓ DataCopyPad (copy one element)
    Temporary tmpLocal (LocalTensor, VECIN)
        ↓ GetValue and SetValue place the element in the output tile
Output output (LocalTensor, VECOUT)
    ↓ DataCopyPad (unaligned writeback)
Output output (GlobalTensor)
```

### 2.5 Buffer Plan

**UB capacity**: ascend910b (DAV_2201) has **192 KiB (196608 bytes)**.

> The target does not expose `GetUBSizeInBytes()`. The example uses a compile-time constant.

**Path A**:

| Buffer | Purpose | Size | TPosition | Double buffering |
|--------|------|---------|-----------|---------------|
| inQueueSrc | Full input | AlignUp(N × sizeof(T), 32) | VECIN | No, a single CopyIn stages the full input |
| tmpQueueOffset | Gather offsets | AlignUp(tileSize × 4, 32) | VECCALC | No |
| outQueueDstA | Output tile | AlignUp(tileSize × sizeof(T), 32) | VECOUT | **Yes**, to overlap CopyOut and Compute |

**Total Path A UB use**

```
ubUsed = AlignUp(inputTotalElements × sizeof(T), 32)    // Full input
       + AlignUp(tileSize × 4, 32)                        // Offset table
       + AlignUp(tileSize × sizeof(T), 32) × 2            // Double-buffered output tile
```

Constraint: `ubUsed ≤ 192 KiB (196608 bytes)`.

**Path B**:

| Buffer | Purpose | Size | TPosition |
|--------|------|---------|-----------|
| inQueueTmp | Temporary storage for one element | 32 bytes (minimum alignment unit) | VECIN |
| tmpQueueSrcIdx | Source indices | AlignUp(tileSize × 4, 32) | VECCALC |
| outQueueDstB | Output tile | AlignUp(tileSize × sizeof(T), 32) | VECOUT |

**Offset and index table storage**

| Table | Size | Storage | Fallback |
|------|------|---------|------|
| Path A: byte offsets | totalOutputElements × sizeof(uint32_t) | Appended to tiling data | Compute indices incrementally in the kernel if the table exceeds capacity |
| Path B: source indices | totalOutputElements × sizeof(uint32_t) | Appended to tiling data | Compute indices incrementally in the kernel if the table exceeds capacity |

### 2.6 Multicore Partitioning

| Item | Description |
|------|------|
| Partitioning dimension | Flatten the output and assign contiguous element ranges |
| Elements per core | `coreElements = CeilDiv(totalOutputElements, blockDim)` |
| Active cores | `blockDim = min(available AI Cores, totalOutputElements)` |
| Load balance | Divide the output across cores and assign the remainder to the final active range |

The kernel calculates its own range using shared tiling data.

```cpp
uint32_t blockIdx = GetBlockIdx();
uint32_t coreElements = CeilDiv(totalOutputElements, blockDim);
uint32_t coreOffset = blockIdx * coreElements;
if (coreOffset + coreElements > totalOutputElements) {
    coreElements = totalOutputElements - coreOffset;
}
```

> All cores read the same TilingData. Each computes `coreElements` and `coreOffset` in the kernel with `GetBlockIdx()`.

### 2.7 UB Tiling and Tile Size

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
    uint32_t perTileBytes = 4 + sizeof(T);  // Bytes per element
    tileSize = (remainBudget / perTileBytes) & ~0x7;
    tileSize = max(tileSize, 8);
}
```

### 2.8 Branch Coverage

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

### 2.9 TilingData Layout

```cpp
struct AsStridedTilingData {
    uint32_t totalOutputElements;   // Total output elements = product(size)
    uint32_t tileSize;              // Elements per tile
    uint32_t inputTotalElements;    // Total input elements
    uint32_t ndim;                  // Rank (1–4)
    uint32_t size[4];               // Output dimension sizes
    int32_t stride[4];              // Signed strides for the output dimensions
    int32_t storageOffset;          // Storage offset
    uint32_t dimStride[4];          // Cumulative dimension strides
    uint32_t pathFlag;              // 0=PathA, 1=PathB
    uint32_t blockDim;              // Number of cores used
    uint32_t offsetTableInTiling;   // 1 if the offset table is appended to tiling data
};
```

**Layout rationale**
- Each core computes `coreElements` and `coreOffset` with `GetBlockIdx()` from shared tiling data.
- `offsetTableInTiling` is 1 when DataCopyPad can load the appended table or 0 when the kernel must compute indices incrementally.
- `dimStride` supports host precomputation and initialization of the incremental fallback.

### 2.10 Path A Pseudocode

**Initialization**

```cpp
// Bind flattened one-dimensional GlobalBuffer views.
inputGlobal.SetGlobalBuffer((__gm__ T*)inputGM);
outputGlobal.SetGlobalBuffer((__gm__ T*)outputGM);
offsetTableGlobal.SetGlobalBuffer((__gm__ uint32_t*)(tiling_addr + sizeof(AsStridedTilingData)));

// Copy the complete input once.
LocalTensor<T> inputLocal = inQueueSrc.AllocTensor<T>();
DataCopyExtParams inParams{1, inputTotalElements * sizeof(T), 0, 0, 0};
DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
DataCopyPad(inputLocal, inputGlobal, inParams, padParams);
inQueueSrc.EnQue(inputLocal);
```

**Computation in the primary branch (offsetTableInTiling==1)**

```cpp
LocalTensor<T> inputLocal = inQueueSrc.DeQue<T>();  // Reuse the full input throughout Process.

for (uint32_t tile = 0; tile < tilesPerCore; tile++) {
    uint32_t tileStart = coreOffset + tile * tileSize;
    uint32_t curTileSize = min(tileSize, coreElements - tile * tileSize);

    // 1. Copy the tile's Gather byte offsets from tiling data.
    LocalTensor<uint32_t> offsetLocal = tmpQueueOffset.AllocTensor<uint32_t>();
    DataCopyExtParams offParams{1, curTileSize * sizeof(uint32_t), 0, 0, 0};
    DataCopyPadExtParams<uint32_t> offPadParams{false, 0, 0, 0};
    DataCopyPad(offsetLocal, offsetTableGlobal[tileStart], offParams, offPadParams);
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

---

## Step 2.5: Design Walkthrough

The Developer reviews the architecture from an implementation perspective before coding.

### Nine Findings

| # | Issue | Severity | Category | Architect's response |
|---|------|---------|------|---------------|
| 1 | UB capacity was assumed to be 248 KiB. The device has 192 KiB. | 🔴 Blocker | Memory planning | ✅ Corrected |
| 2 | Building offsets with scalar SetValue is expensive | 🟡 Discussion | Pseudocode feasibility | ✅ Precompute on the host |
| 3 | Negative strides can produce out-of-range offsets | 🟡 Discussion | Pseudocode feasibility | ✅ Guard invalid indices |
| 4 | Shared TilingData holds per-core fields | 🟡 Discussion | Multicore partitioning | ✅ Compute per-core values in the kernel |
| 5 | Missing double buffering strategy | 🟡 Discussion | Memory planning | ⚠️ Enable double buffering for Path A |
| 6 | Path B uses scalar GetValue and SetValue | 🟡 Discussion | Pseudocode feasibility | ⚠️ Document the fallback |
| 7 | Path A pseudocode omits CopyIn | 🟢 Suggestion | Pseudocode feasibility | ✅ Added |
| 8 | Recovering multidimensional indices uses division and modulo | 🟢 Suggestion | Pseudocode feasibility | ✅ Addressed through host precomputation |
| 9 | The outputGlobal offset convention needs clarification | 🟢 Suggestion | Pseudocode feasibility | ✅ Clarified |

#### Finding 1: Incorrect UB Capacity (Blocker)

The design set `constexpr uint32_t UB_SIZE = 253952; // 248KB`. The Developer verified the hardware constant in CANN 9.0.0's `kernel_utils_constants.h`.

```cpp
// __NPU_ARCH__ == 2201 (Ascend 910B series)
const uint32_t TOTAL_UB_SIZE = 192 * 1024;  // 196608 bytes
```

The actual capacity is **192 KiB (196608 bytes)**. A 248 KiB allocation plan can exceed UB in `InitBuffer` and cause a runtime failure.

| Source | UB capacity | Architecture |
|------|---------|---------|
| Original design | 248 KiB (253952 bytes) | ascend910b |
| CANN 9.0.0 `kernel_utils_constants.h` | **192KB (196608 bytes)** | DAV_2201 |
| API best practices `api-buffer.md` | 192 KB | A2/A3 |

Set `UB_SIZE` to 196608 instead of 253952 and `ubBudget` to 188416 instead of 245760. The example uses a compile-time value because the target does not expose `GetUBSizeInBytes()`.

#### Finding 2: Scalar Offset-Table Construction

The SetValue documentation warns that repeated scalar LocalTensor writes reduce throughput. A tile of several thousand elements would issue several thousand SetValue calls outside the vector pipeline.

The host now precomputes the table and appends it with `GetRawTilingData()->Append()`. DataCopyPad loads it into UB. The precomputed branch needs no SetValue loop, integer division, or modulo.

#### Finding 3: Negative Source Indices

If `storageOffset + Σ(i_j × stride_j) < 0`, the signed source index can produce a negative byte offset. Conversion to `LocalTensor<uint32_t>` offsets wraps it (for example, -4 becomes 0xFFFFFFFC), which can cause an out-of-UB access.

The implementation checks srcIdx against [0, inputTotalElements - 1] during host precomputation. It substitutes zero for an invalid index to avoid a device exception.

#### Finding 4: Per-Core Values in Shared TilingData

In direct invocation, the host writes TilingData once and every core reads it. If the shared coreOffset is zero, every core starts at the same position, leaving the other partitions unprocessed.

The design stores `blockDim` and computes each range with `GetBlockIdx()`, removing both per-core fields from TilingData.

#### Finding 5: Double Buffering

The Developer compared the two branches.
- **Path A**. Double-buffer `outQueueDst` with `InitBuffer(que, 2, size)` so CopyOut for one tile can overlap Gather and offset CopyIn for the next.
- **Path B**. Scalar operations dominate. The first implementation uses single buffering.

The revised design double-buffers the Path A output queue only.

The walkthrough surfaced nine problems before implementation, including the UB allocation error that could have caused a runtime failure.

---

## Step 3: Implementation and Source Code

### 3.1 Incremental Implementation

Start with the CANNJudge starter project and extend its source.

```
Step A: Copy the CANNJudge template into code/ and compile the empty kernel.
Step B: Extend the tiling data and implement host tiling, then rebuild.
Step C: Implement the kernel computation and rebuild.
Step D: Add test cases and run the accuracy checks.
```

### 3.2 Complete Source: op_kernel/as_strided_tiling.h

```cpp
// Tiling data structure.
#pragma once

#include <cstdint>

struct AsStridedTilingData {
    uint32_t totalOutputElements;   // Total output elements = product(size)
    uint32_t tileSize;              // Elements per tile
    uint32_t inputTotalElements;    // Total input elements
    uint32_t ndim;                  // Rank (1–4)
    uint32_t size[4];               // Output dimension sizes
    int32_t stride[4];              // Signed strides for the output dimensions
    int32_t storageOffset;          // Storage offset
    uint32_t dimStride[4];          // Cumulative dimension strides used for host precomputation
    uint32_t pathFlag;              // 0=PathA, 1=PathB
    uint32_t blockDim;              // Number of cores used
    uint32_t offsetTableInTiling;   // 1: appended table. 0: compute indices in the kernel.
};
```

### 3.3 Complete Source: op_kernel/tiling_key_as_strided.h

```cpp
// TilingKey template definitions.
#pragma once

#include "ascendc/host_api/tiling/template_argument.h"

ASCENDC_TPL_ARGS_DECL(AsStrided,
    ASCENDC_TPL_DATATYPE_DECL(DT_INPUT_X, C_DT_FLOAT16, C_DT_FLOAT, C_DT_INT32),
);

ASCENDC_TPL_SEL(
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_DATATYPE_SEL(DT_INPUT_X, C_DT_FLOAT16, C_DT_FLOAT, C_DT_INT32),
    ),
);
```

### 3.4 Complete Source: op_kernel/as_strided.cpp

```cpp
// Device kernel implementation.
#include "kernel_operator.h"

#include "as_strided_tiling.h"

#include "tiling_key_as_strided.h"

using namespace AscendC;

template <typename DT_INPUT_X>
class KernelAsStrided {
public:
    __aicore__ inline KernelAsStrided() {}

    __aicore__ inline void Init(GM_ADDR input_x, GM_ADDR output,
                                GM_ADDR tiling_addr,
                                uint32_t totalOutputElementsVal,
                                uint32_t tileSizeVal,
                                uint32_t inputTotalElementsVal,
                                uint32_t ndimVal,
                                uint32_t size0, uint32_t size1, uint32_t size2, uint32_t size3,
                                int32_t stride0, int32_t stride1, int32_t stride2, int32_t stride3,
                                int32_t storageOffsetVal,
                                uint32_t dimStride0, uint32_t dimStride1, uint32_t dimStride2, uint32_t dimStride3,
                                uint32_t pathFlagVal,
                                uint32_t blockDimVal,
                                uint32_t offsetTableInTilingVal) {
        // Store tiling data
        totalOutputElements = totalOutputElementsVal;
        tileSize = tileSizeVal;
        inputTotalElements = inputTotalElementsVal;
        ndim = ndimVal;
        sizeArr[0] = size0; sizeArr[1] = size1; sizeArr[2] = size2; sizeArr[3] = size3;
        strideArr[0] = stride0; strideArr[1] = stride1; strideArr[2] = stride2; strideArr[3] = stride3;
        storageOffset = storageOffsetVal;
        dimStrideArr[0] = dimStride0; dimStrideArr[1] = dimStride1;
        dimStrideArr[2] = dimStride2; dimStrideArr[3] = dimStride3;
        pathFlag = pathFlagVal;
        blockDimValue = blockDimVal;
        offsetTableInTiling = offsetTableInTilingVal;

        // Set global buffers (1D flattened view)
        inputGlobal.SetGlobalBuffer((__gm__ DT_INPUT_X*)input_x);
        outputGlobal.SetGlobalBuffer((__gm__ DT_INPUT_X*)output);

        // Set offset table global buffer (located after AsStridedTilingData in tiling GM)
        if (offsetTableInTiling == 1) {
            offsetTableGlobal.SetGlobalBuffer(
                (__gm__ uint32_t*)(tiling_addr + sizeof(AsStridedTilingData)));
        }

        // Compute core task range
        uint32_t blockIdx = GetBlockIdx();
        coreElements = CeilDiv(totalOutputElements, blockDimValue);
        coreOffset = blockIdx * coreElements;
        if (coreOffset >= totalOutputElements) {
            coreElements = 0;
            return;
        }
        if (coreOffset + coreElements > totalOutputElements) {
            coreElements = totalOutputElements - coreOffset;
        }

        // Initialize buffers based on path
        if (pathFlag == 0) {
            // Path A: full input in UB + offset table + output tile (Double Buffer)
            uint32_t inputBytes = AlignUp32(inputTotalElements * (uint32_t)sizeof(DT_INPUT_X));
            uint32_t offsetBytes = AlignUp32(tileSize * (uint32_t)sizeof(uint32_t));
            uint32_t outputBytes = AlignUp32(tileSize * (uint32_t)sizeof(DT_INPUT_X));

            pipe.InitBuffer(inQueueSrc, 1, inputBytes);
            pipe.InitBuffer(tmpQueueOffset, 1, offsetBytes);
            pipe.InitBuffer(outQueueDstA, 2, outputBytes);  // Double Buffer for Path A

            // Copy full input to UB (only once)
            LocalTensor<DT_INPUT_X> inputLocal = inQueueSrc.AllocTensor<DT_INPUT_X>();
            DataCopyExtParams inParams{1, inputTotalElements * (uint32_t)sizeof(DT_INPUT_X), 0, 0, 0};
            DataCopyPadExtParams<DT_INPUT_X> padParams{false, 0, 0, (DT_INPUT_X)0};
            DataCopyPad(inputLocal, inputGlobal, inParams, padParams);
            inQueueSrc.EnQue(inputLocal);
        } else {
            // Path B: single element temp + srcIdx table + output tile
            uint32_t srcIdxBytes = AlignUp32(tileSize * (uint32_t)sizeof(uint32_t));
            uint32_t outputBytes = AlignUp32(tileSize * (uint32_t)sizeof(DT_INPUT_X));

            pipe.InitBuffer(inQueueTmp, 1, 32);
            pipe.InitBuffer(tmpQueueSrcIdx, 1, srcIdxBytes);
            pipe.InitBuffer(outQueueDstB, 1, outputBytes);
        }
    }

    __aicore__ inline void Process() {
        if (coreElements == 0) return;

        if (pathFlag == 0) {
            ProcessPathA();
        } else {
            ProcessPathB();
        }
    }

private:
    __aicore__ inline uint32_t AlignUp32(uint32_t value) {
        return (value + 31) / 32 * 32;
    }

    __aicore__ inline uint32_t CeilDiv(uint32_t a, uint32_t b) {
        return (a + b - 1) / b;
    }

    // Initialize incremental index state for on-the-fly computation
    // Sets multiIdx[] and curSrcIdx for the given flat output index
    __aicore__ inline void initIncrementalState(uint32_t flatIdx) {
        curSrcIdx = storageOffset;
        uint32_t remaining = flatIdx;
        for (uint32_t d = 0; d < ndim; d++) {
            multiIdx[d] = remaining / dimStrideArr[d];
            remaining = remaining % dimStrideArr[d];
            curSrcIdx += (int32_t)multiIdx[d] * strideArr[d];
        }
        // Defensive clamp
        if (curSrcIdx < 0 || (uint32_t)curSrcIdx >= inputTotalElements) {
            curSrcIdx = 0;
        }
    }

    // Advance incremental state to next output element (no division/modulo)
    __aicore__ inline void advanceIncrementalState() {
        // Mixed-radix counter: increment last dimension, carry as needed
        int32_t d = (int32_t)ndim - 1;
        multiIdx[d]++;
        curSrcIdx += strideArr[d];
        while (d > 0 && multiIdx[d] >= sizeArr[d]) {
            // Dimension d overflowed: reset and carry to d-1
            curSrcIdx -= (int32_t)sizeArr[d] * strideArr[d];
            multiIdx[d] = 0;
            d--;
            multiIdx[d]++;
            curSrcIdx += strideArr[d];
        }
        // Defensive clamp
        if (curSrcIdx < 0 || (uint32_t)curSrcIdx >= inputTotalElements) {
            curSrcIdx = 0;
        }
    }

    // Path A: input fully in UB + Gather
    __aicore__ inline void ProcessPathA() {
        // Input is already in UB (copied in Init)
        LocalTensor<DT_INPUT_X> inputLocal = inQueueSrc.DeQue<DT_INPUT_X>();

        uint32_t tilesPerCore = CeilDiv(coreElements, tileSize);

        if (offsetTableInTiling == 1) {
            // Preferred path: offset table pre-computed in Host, stored in tiling data
            // DataCopyPad from tiling GM to UB, then Gather — no SetValue, no division/modulo
            for (uint32_t tile = 0; tile < tilesPerCore; tile++) {
                uint32_t tileStart = coreOffset + tile * tileSize;
                uint32_t curTileSize = tileSize;
                if (tileStart + curTileSize > coreOffset + coreElements) {
                    curTileSize = coreOffset + coreElements - tileStart;
                }

                // 1. DataCopyPad offset table from tiling GM to UB
                LocalTensor<uint32_t> offsetLocal = tmpQueueOffset.AllocTensor<uint32_t>();
                DataCopyExtParams offParams{1, curTileSize * (uint32_t)sizeof(uint32_t), 0, 0, 0};
                DataCopyPadExtParams<uint32_t> offPadParams{false, 0, 0, (uint32_t)0};
                DataCopyPad(offsetLocal, offsetTableGlobal[tileStart], offParams, offPadParams);
                tmpQueueOffset.EnQue(offsetLocal);

                // 2. Gather: collect elements from inputLocal using offsetLocal
                LocalTensor<uint32_t> offLocal = tmpQueueOffset.DeQue<uint32_t>();
                LocalTensor<DT_INPUT_X> outputLocal = outQueueDstA.AllocTensor<DT_INPUT_X>();
                Gather(outputLocal, inputLocal, offLocal, 0, curTileSize);
                outQueueDstA.EnQue(outputLocal);
                tmpQueueOffset.FreeTensor(offLocal);

                // 3. CopyOut: write output tile to GM
                LocalTensor<DT_INPUT_X> outLocal = outQueueDstA.DeQue<DT_INPUT_X>();
                DataCopyExtParams outParams{1, curTileSize * (uint32_t)sizeof(DT_INPUT_X), 0, 0, 0};
                DataCopyPad(outputGlobal[tileStart], outLocal, outParams);
                outQueueDstA.FreeTensor(outLocal);
            }
        } else {
            // Fallback path: on-the-fly computation using incremental index (no division/modulo)
            // Still uses SetValue for offset table construction, but avoids expensive div/mod
            for (uint32_t tile = 0; tile < tilesPerCore; tile++) {
                uint32_t tileStart = coreOffset + tile * tileSize;
                uint32_t curTileSize = tileSize;
                if (tileStart + curTileSize > coreOffset + coreElements) {
                    curTileSize = coreOffset + coreElements - tileStart;
                }

                // 1. Compute byte offsets for this tile using incremental state
                if (tile == 0) {
                    initIncrementalState(tileStart);
                }

                LocalTensor<uint32_t> offsetLocal = tmpQueueOffset.AllocTensor<uint32_t>();
                for (uint32_t i = 0; i < curTileSize; i++) {
                    offsetLocal.SetValue(i, (uint32_t)curSrcIdx * (uint32_t)sizeof(DT_INPUT_X));
                    if (i + 1 < curTileSize) {
                        advanceIncrementalState();
                    }
                }
                tmpQueueOffset.EnQue(offsetLocal);

                // 2. Gather: collect elements from inputLocal using offsetLocal
                LocalTensor<uint32_t> offLocal = tmpQueueOffset.DeQue<uint32_t>();
                LocalTensor<DT_INPUT_X> outputLocal = outQueueDstA.AllocTensor<DT_INPUT_X>();
                Gather(outputLocal, inputLocal, offLocal, 0, curTileSize);
                outQueueDstA.EnQue(outputLocal);
                tmpQueueOffset.FreeTensor(offLocal);

                // 3. CopyOut: write output tile to GM
                LocalTensor<DT_INPUT_X> outLocal = outQueueDstA.DeQue<DT_INPUT_X>();
                DataCopyExtParams outParams{1, curTileSize * (uint32_t)sizeof(DT_INPUT_X), 0, 0, 0};
                DataCopyPad(outputGlobal[tileStart], outLocal, outParams);
                outQueueDstA.FreeTensor(outLocal);

                // Advance to next tile start
                if (tilesPerCore > 1 && tile + 1 < tilesPerCore) {
                    advanceIncrementalState();
                }
            }
        }

        inQueueSrc.FreeTensor(inputLocal);
    }

    // Path B: per-element DataCopyPad from GM (fallback for large inputs)
    __aicore__ inline void ProcessPathB() {
        uint32_t tilesPerCore = CeilDiv(coreElements, tileSize);

        if (offsetTableInTiling == 1) {
            // Preferred path: srcIdx table pre-computed in Host, stored in tiling data
            // DataCopyPad from tiling GM to UB, then per-element read — no division/modulo
            for (uint32_t tile = 0; tile < tilesPerCore; tile++) {
                uint32_t tileStart = coreOffset + tile * tileSize;
                uint32_t curTileSize = tileSize;
                if (tileStart + curTileSize > coreOffset + coreElements) {
                    curTileSize = coreOffset + coreElements - tileStart;
                }

                // 1. DataCopyPad srcIdx table from tiling GM to UB
                LocalTensor<uint32_t> srcIdxLocal = tmpQueueSrcIdx.AllocTensor<uint32_t>();
                DataCopyExtParams idxParams{1, curTileSize * (uint32_t)sizeof(uint32_t), 0, 0, 0};
                DataCopyPadExtParams<uint32_t> idxPadParams{false, 0, 0, (uint32_t)0};
                DataCopyPad(srcIdxLocal, offsetTableGlobal[tileStart], idxParams, idxPadParams);
                tmpQueueSrcIdx.EnQue(srcIdxLocal);

                LocalTensor<uint32_t> idxLocal = tmpQueueSrcIdx.DeQue<uint32_t>();

                // 2. Per-element: read srcIdx from table, DataCopyPad from GM, SetValue to output
                LocalTensor<DT_INPUT_X> outputLocal = outQueueDstB.AllocTensor<DT_INPUT_X>();
                for (uint32_t i = 0; i < curTileSize; i++) {
                    uint32_t srcIdx = idxLocal.GetValue(i);

                    // DataCopyPad single element from GM to UB
                    LocalTensor<DT_INPUT_X> tmpLocal = inQueueTmp.AllocTensor<DT_INPUT_X>();
                    DataCopyExtParams inParams{1, (uint32_t)sizeof(DT_INPUT_X), 0, 0, 0};
                    DataCopyPadExtParams<DT_INPUT_X> padParams{false, 0, 0, (DT_INPUT_X)0};
                    DataCopyPad(tmpLocal, inputGlobal[srcIdx], inParams, padParams);
                    inQueueTmp.EnQue(tmpLocal);

                    // Read value and write to output position
                    LocalTensor<DT_INPUT_X> valLocal = inQueueTmp.DeQue<DT_INPUT_X>();
                    DT_INPUT_X val = valLocal.GetValue(0);
                    outputLocal.SetValue(i, val);
                    inQueueTmp.FreeTensor(valLocal);
                }

                tmpQueueSrcIdx.FreeTensor(idxLocal);

                // 3. CopyOut: write output tile to GM
                outQueueDstB.EnQue(outputLocal);
                LocalTensor<DT_INPUT_X> outLocal = outQueueDstB.DeQue<DT_INPUT_X>();
                DataCopyExtParams outParams{1, curTileSize * (uint32_t)sizeof(DT_INPUT_X), 0, 0, 0};
                DataCopyPad(outputGlobal[tileStart], outLocal, outParams);
                outQueueDstB.FreeTensor(outLocal);
            }
        } else {
            // Fallback path: on-the-fly computation using incremental index (no division/modulo)
            for (uint32_t tile = 0; tile < tilesPerCore; tile++) {
                uint32_t tileStart = coreOffset + tile * tileSize;
                uint32_t curTileSize = tileSize;
                if (tileStart + curTileSize > coreOffset + coreElements) {
                    curTileSize = coreOffset + coreElements - tileStart;
                }

                // Initialize incremental state at tile start
                if (tile == 0) {
                    initIncrementalState(tileStart);
                }

                // Per-element: use incremental srcIdx, DataCopyPad from GM, SetValue to output
                LocalTensor<DT_INPUT_X> outputLocal = outQueueDstB.AllocTensor<DT_INPUT_X>();
                for (uint32_t i = 0; i < curTileSize; i++) {
                    // DataCopyPad single element from GM to UB
                    LocalTensor<DT_INPUT_X> tmpLocal = inQueueTmp.AllocTensor<DT_INPUT_X>();
                    DataCopyExtParams inParams{1, (uint32_t)sizeof(DT_INPUT_X), 0, 0, 0};
                    DataCopyPadExtParams<DT_INPUT_X> padParams{false, 0, 0, (DT_INPUT_X)0};
                    DataCopyPad(tmpLocal, inputGlobal[(uint32_t)curSrcIdx], inParams, padParams);
                    inQueueTmp.EnQue(tmpLocal);

                    // Read value and write to output position
                    LocalTensor<DT_INPUT_X> valLocal = inQueueTmp.DeQue<DT_INPUT_X>();
                    DT_INPUT_X val = valLocal.GetValue(0);
                    outputLocal.SetValue(i, val);
                    inQueueTmp.FreeTensor(valLocal);

                    // Advance to next element
                    if (i + 1 < curTileSize) {
                        advanceIncrementalState();
                    }
                }

                // CopyOut: write output tile to GM
                outQueueDstB.EnQue(outputLocal);
                LocalTensor<DT_INPUT_X> outLocal = outQueueDstB.DeQue<DT_INPUT_X>();
                DataCopyExtParams outParams{1, curTileSize * (uint32_t)sizeof(DT_INPUT_X), 0, 0, 0};
                DataCopyPad(outputGlobal[tileStart], outLocal, outParams);
                outQueueDstB.FreeTensor(outLocal);

                // Advance to next tile start
                if (tilesPerCore > 1 && tile + 1 < tilesPerCore) {
                    advanceIncrementalState();
                }
            }
        }
    }

    // Pipe and Queues
    TPipe pipe;
    TQue<TPosition::VECIN, 1> inQueueSrc;        // Path A: full input
    TQue<TPosition::VECIN, 1> inQueueTmp;        // Path B: single element temp
    TQue<TPosition::VECCALC, 1> tmpQueueOffset;  // Path A: Gather offset table
    TQue<TPosition::VECCALC, 1> tmpQueueSrcIdx;  // Path B: srcIdx table
    TQue<TPosition::VECOUT, 2> outQueueDstA;     // Path A: output tile (Double Buffer)
    TQue<TPosition::VECOUT, 1> outQueueDstB;     // Path B: output tile

    // Global tensors
    GlobalTensor<DT_INPUT_X> inputGlobal;
    GlobalTensor<DT_INPUT_X> outputGlobal;
    GlobalTensor<uint32_t> offsetTableGlobal;    // Offset/srcIdx table in tiling GM

    // Tiling data
    uint32_t totalOutputElements;
    uint32_t tileSize;
    uint32_t inputTotalElements;
    uint32_t ndim;
    uint32_t sizeArr[4];
    int32_t strideArr[4];
    int32_t storageOffset;
    uint32_t dimStrideArr[4];
    uint32_t pathFlag;
    uint32_t blockDimValue;
    uint32_t offsetTableInTiling;

    // Core task range
    uint32_t coreElements;
    uint32_t coreOffset;

    // Incremental index state (for on-the-fly fallback)
    int32_t curSrcIdx;
    uint32_t multiIdx[4];
};

template <typename DT_INPUT_X>
__global__ __aicore__ void as_strided(GM_ADDR input_x, GM_ADDR output, GM_ADDR workspace, GM_ADDR tiling) {
    REGISTER_TILING_DEFAULT(AsStridedTilingData);
    GET_TILING_DATA_WITH_STRUCT(AsStridedTilingData, tiling_data, tiling);
    KernelAsStrided<DT_INPUT_X> op;
    op.Init(input_x, output, tiling,
            tiling_data.totalOutputElements,
            tiling_data.tileSize,
            tiling_data.inputTotalElements,
            tiling_data.ndim,
            tiling_data.size[0], tiling_data.size[1], tiling_data.size[2], tiling_data.size[3],
            tiling_data.stride[0], tiling_data.stride[1], tiling_data.stride[2], tiling_data.stride[3],
            tiling_data.storageOffset,
            tiling_data.dimStride[0], tiling_data.dimStride[1], tiling_data.dimStride[2], tiling_data.dimStride[3],
            tiling_data.pathFlag,
            tiling_data.blockDim,
            tiling_data.offsetTableInTiling);
    op.Process();
}
```

### 3.5 Complete Source: op_host/as_strided.cpp

```cpp
// Host tiling implementation.
#include "register/op_def_registry.h"

#include "tiling/platform/platform_ascendc.h"

#include <algorithm>
#include <cstring>
#include <vector>

#include "../op_kernel/as_strided_tiling.h"

#include "../op_kernel/tiling_key_as_strided.h"

namespace optiling {
    static inline uint32_t AlignUp(uint32_t value, uint32_t alignment) {
        return (value + alignment - 1) / alignment * alignment;
    }

    static ge::graphStatus TilingFunc(gert::TilingContext *context) {
        // 1. Read platform information.
        auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
        int32_t num_cores_aiv = platform.GetCoreNumAiv();

        // 2. Read the operator input metadata.
        const gert::Tensor *tensor_input_x = context->GetRequiredInputTensor(0);
        ge::DataType dtype_input_x = tensor_input_x->GetDataType();
        int dtype_size = ge::GetSizeByDataType(dtype_input_x);  // Element sizes: 2, 4, or 4 bytes.
        uint32_t inputTotalElements = tensor_input_x->GetShapeSize();

        // 3. Read attributes.
        const gert::RuntimeAttrs *attrs = context->GetAttrs();
        const gert::TypedContinuousVector<int64_t> *attr_size = attrs->GetListInt(0);
        const gert::TypedContinuousVector<int64_t> *attr_stride = attrs->GetListInt(1);
        const int64_t *attr_storage_offset = attrs->GetInt(2);

        uint32_t ndim = static_cast<uint32_t>(attr_size->GetSize());
        int32_t storageOffset = static_cast<int32_t>(*attr_storage_offset);

        // 4. Compute the output element count and dimStride.
        uint32_t totalOutputElements = 1;
        uint32_t sizeArr[4] = {1, 1, 1, 1};
        int32_t strideArr[4] = {0, 0, 0, 0};
        uint32_t dimStrideArr[4] = {1, 1, 1, 1};

        const int64_t *sizeData = attr_size->GetData();
        const int64_t *strideData = attr_stride->GetData();
        for (uint32_t d = 0; d < ndim; d++) {
            sizeArr[d] = static_cast<uint32_t>(sizeData[d]);
            strideArr[d] = static_cast<int32_t>(strideData[d]);
            totalOutputElements *= sizeArr[d];
        }

        // dimStride[d] = size[d+1] * size[d+2] * ... * size[ndim-1]
        dimStrideArr[ndim - 1] = 1;
        for (int d = static_cast<int>(ndim) - 2; d >= 0; d--) {
            dimStrideArr[d] = dimStrideArr[d + 1] * sizeArr[d + 1];
        }

        // 5. Choose a path and compute tileSize.
        constexpr uint32_t UB_SIZE = 196608;  // 192KB for ascend910b (DAV_2201)
        constexpr uint32_t RESERVED = 8192;   // Reserve 8 KiB.
        uint32_t ubBudget = UB_SIZE - RESERVED;  // 188416

        uint32_t inputTotalBytes = inputTotalElements * static_cast<uint32_t>(dtype_size);
        uint32_t inputBytesAligned = AlignUp(inputTotalBytes, 32);

        uint32_t tileSize = 0;
        uint32_t pathFlag = 0;  // 0=PathA, 1=PathB

        // Path A: stage the entire input in UB.
        if (inputBytesAligned < ubBudget) {
            uint32_t remainBudget = ubBudget - inputBytesAligned;
            // Offsets: tileSize * 4. Output: tileSize * dtypeSize * 2 for double buffering.
            uint32_t perTileBytes = 4 + static_cast<uint32_t>(dtype_size) * 2;
            tileSize = (remainBudget / perTileBytes) & ~0x7u;  // Round down to a multiple of eight.
            tileSize = std::max(tileSize, 8u);

            // Check Path A feasibility.
            uint32_t offsetTileBytes = AlignUp(tileSize * 4, 32);
            uint32_t outputTileBytes = AlignUp(tileSize * static_cast<uint32_t>(dtype_size), 32);
            if (inputBytesAligned + offsetTileBytes + outputTileBytes * 2 <= ubBudget) {
                pathFlag = 0;  // Path A
            } else {
                pathFlag = 1;  // Path B
            }
        } else {
            pathFlag = 1;  // Path B
        }

        if (pathFlag == 1) {
            // Path B: budget for the source index table and one output tile.
            uint32_t remainBudget = ubBudget - 32;  // Subtract temporary storage for one element.
            uint32_t perTileBytes = 4 + static_cast<uint32_t>(dtype_size);
            tileSize = (remainBudget / perTileBytes) & ~0x7u;
            tileSize = std::max(tileSize, 8u);
        }

        // 6. Partition the output across cores.
        uint32_t blockDim = std::min(static_cast<uint32_t>(num_cores_aiv), totalOutputElements);
        if (blockDim == 0) blockDim = 1;

        // 7. Precompute offsets on the host to avoid kernel division, modulo, and scalar SetValue.
        std::vector<uint32_t> offsetTable(totalOutputElements);
        for (uint32_t f = 0; f < totalOutputElements; f++) {
            // Recover multidimensional indices from the flat index.
            int32_t srcIdx = storageOffset;
            uint32_t remaining = f;
            for (uint32_t d = 0; d < ndim; d++) {
                uint32_t i_d = remaining / dimStrideArr[d];
                remaining = remaining % dimStrideArr[d];
                srcIdx += static_cast<int32_t>(i_d) * strideArr[d];
            }
            // Guard against invalid offsets from negative strides or out-of-range parameters.
            if (srcIdx < 0 || static_cast<uint32_t>(srcIdx) >= inputTotalElements) {
                srcIdx = 0;
            }
            if (pathFlag == 0) {
                // Path A: byte offset for Gather
                offsetTable[f] = static_cast<uint32_t>(srcIdx) * static_cast<uint32_t>(dtype_size);
            } else {
                // Path B: element index for DataCopyPad
                offsetTable[f] = static_cast<uint32_t>(srcIdx);
            }
        }

        // 8. Populate TilingData and try to append the offset table.
        AsStridedTilingData *tiling = context->GetTilingData<AsStridedTilingData>();
        tiling->totalOutputElements = totalOutputElements;
        tiling->tileSize = tileSize;
        tiling->inputTotalElements = inputTotalElements;
        tiling->ndim = ndim;
        for (uint32_t d = 0; d < 4; d++) {
            tiling->size[d] = sizeArr[d];
            tiling->stride[d] = strideArr[d];
            tiling->dimStride[d] = dimStrideArr[d];
        }
        tiling->storageOffset = storageOffset;
        tiling->pathFlag = pathFlag;
        tiling->blockDim = blockDim;

        // Append the precomputed offsets when capacity permits.
        uint32_t offsetTableInTiling = 0;
        auto rawTiling = context->GetRawTilingData();
        if (rawTiling != nullptr) {
            size_t tableBytes = totalOutputElements * sizeof(uint32_t);
            size_t currentSize = rawTiling->GetDataSize();
            size_t capacity = rawTiling->GetCapacity();
            if (currentSize + tableBytes <= capacity) {
                // The offset table fits in the tiling data.
                rawTiling->Append(offsetTable.data(), totalOutputElements);
                offsetTableInTiling = 1;
            }
        }
        tiling->offsetTableInTiling = offsetTableInTiling;

        // 9. Set the tiling key.
        uint32_t DT_INPUT_X = static_cast<uint32_t>(dtype_input_x);
        ASCENDC_TPL_SEL_PARAM(context, DT_INPUT_X);

        // 10. Set the launch core count.
        context->SetBlockDim(blockDim);

        // 11. Set workspace size. The offset table is stored in tiling data.
        size_t *currentWorkspace = context->GetWorkspaceSizes(1);
        currentWorkspace[0] = 0;

        return ge::GRAPH_SUCCESS;
    }
}  // namespace optiling

namespace ge {
    static graphStatus InferShape(gert::InferShapeContext *context) {
        const gert::RuntimeAttrs *attrs = context->GetAttrs();
        const gert::TypedContinuousVector<int64_t> *attr_size = attrs->GetListInt(0);

        gert::Shape *output_shape = context->GetOutputShape(0);
        const int64_t *sizeData = attr_size->GetData();
        for (size_t i = 0; i < attr_size->GetSize(); i++) {
            output_shape->AppendDim(sizeData[i]);
        }
        return GRAPH_SUCCESS;
    }
    static graphStatus InferDataType(gert::InferDataTypeContext *context) {
        const ge::DataType input_dtype = context->GetInputDataType(0);
        context->SetOutputDataType(0, input_dtype);
        return ge::GRAPH_SUCCESS;
    }
}  // namespace ge

namespace ops {
    class AsStrided : public OpDef {
    public:
        explicit AsStrided(const char *name) : OpDef(name) {
            this->Input("input_x")
                .ParamType(REQUIRED)
                .DataType({ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_INT32})
                .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
            this->Output("output")
                .ParamType(REQUIRED)
                .DataType({ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_INT32})
                .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
            this->Attr("input_size").AttrType(REQUIRED).ListInt();
            this->Attr("input_stride").AttrType(REQUIRED).ListInt();
            this->Attr("input_storage_offset").AttrType(REQUIRED).Int();
            this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
            this->AICore()
                .SetTiling(optiling::TilingFunc)
                .AddConfig("ascend910b");
        }
    };
    OP_ADD(AsStrided);
}  // namespace ops
```

### 3.6 Build Commands

```bash
cd operators/as_strided/code
mkdir -p build && cd build
cmake .. && make -j
```

### 3.7 Test Plan

| ID | Case | Input shape | size | stride | storage_offset | dtype | Expected output |
|-----|---------|---------|------|--------|----------------|-------|---------|
| T1 | Basic 1D positive stride | [10] | [3] | [2] | 1 | float32 | input[1],input[3],input[5] |
| T2 | Basic 2D positive strides | [12] | [2,3] | [3,1] | 0 | float32 | 2×3 matrix view |
| T3 | Negative stride | [10] | [3] | [-1] | 9 | float32 | input[9],input[8],input[7] |
| T4 | Zero stride | [10] | [3] | [0] | 5 | float32 | input[5],input[5],input[5] |
| T5 | Distinct strides across three dimensions | [24] | [2,2,3] | [6,3,1] | 0 | float32 | 3D view |
| T6 | Nonzero offset | [20] | [3] | [2] | 3 | float16 | input[3],input[5],input[7] |
| T7 | Unaligned 4D case | [64] | [2,2,2,2] | [8,4,2,1] | 0 | float16 | 4D view |
| T8 | Basic int32 case | [10] | [3] | [2] | 1 | int32 | Integer indexing |
| T9 | Large tensor, designated Path A in the original plan | [50000] | [10000] | [3] | 0 | float32 | Large-input case. The profiling route is recorded in §8. |
| T10 | Offset at the boundary | [10] | [1] | [1] | 9 | float32 | input[9] |

**Accuracy criteria**

| Data type | rtol | atol | Description |
|---------|------|------|------|
| float32 | 1e-5 | 1e-5 | Single precision |
| float16 | 1e-3 | 1e-3 | Half precision |
| int32 | 0 | 0 | Exact bitwise match |

---

## Step 4: Code Review

The review scores seven criteria out of 100.

### Initial Review (FAIL, 75/100)

| Criterion | Maximum | Initial score | Notes |
|------|------|---------|------|
| 1. Build verification | 10 | 10 | ✅ |
| 2. Architecture | 15 | 15 | ✅ TPipe/TQue, entry attributes, and balanced memory lifecycle |
| 3. Coding practices | 15 | 10 | ⚠️ Scalar SetValue loop |
| 4. Performance | 20 | 13 | ⚠️ No double buffering. Division and modulo remained. |
| 5. Test coverage | 15 | 15 | ✅ |
| 6. Accuracy | 10 | 10 | ✅ |
| 7. Documentation | 15 | 2 | ❌ Incomplete README.md |
| **Total** | **100** | **75** | **FAIL** |

Required fix MF-1: Path A still used a SetValue loop to build the Gather offsets even though DESIGN.md specified host precomputation.

---

## Step 5: Review Fixes

### Changes

| Finding | Change | Verification |
|--------|------|------|
| MF-1 | Precompute offsets on the host, append them to tiling data, and load with DataCopyPad | ✅ Removes SetValue and division and modulo from the primary branch |
| SF-1 | Set BUFFER_NUM=2 for Path A outQueueDstA | ✅ Enables double buffering |
| SF-2 | Add the equation, build instructions, API mapping, and limitations to README.md | ✅ |
| SF-3 | Tighten FP32 tolerance from 1e-4 to 1e-5 | ✅ |
| SF-4 | Implement host precomputation as specified in DESIGN.md | ✅ |

### Follow-Up Review (PASS, 98/100)

| Criterion | Maximum | Follow-up score | Notes |
|------|------|---------|------|
| 1. Build verification | 10 | 10 | ✅ Independent build succeeded without warnings |
| 2. Architecture | 15 | 15 | ✅ Correct TPipe/TQue pattern and balanced memory lifecycle |
| 3. Coding practices | 15 | 14 | ⚠️ Primary Path A is vectorized. Its fallback and Path B still use SetValue. |
| 4. Performance | 20 | 19 | ⚠️ Efficient primary Path A, with Path B documented as a fallback |
| 5. Test coverage | 15 | 15 | ✅ |
| 6. Accuracy | 10 | 10 | ✅ |
| 7. Documentation | 15 | 15 | ✅ |
| **Total** | **100** | **98** | **PASS** |

**Coding practices after the fixes**

| Branch | SetValue/GetValue | Division/modulo | Assessment |
|---------|----------------------|-------------|------|
| Primary Path A (offsetTableInTiling==1) | None | None | ✅ DataCopyPad and Gather |
| Path A fallback (offsetTableInTiling==0) | SetValue builds offsets | None. advanceIncrementalState uses addition, subtraction, and comparison. | ⚠️ Runs when the offset table exceeds tiling capacity |
| Precomputed Path B (offsetTableInTiling==1) | Elementwise GetValue and SetValue | None. Read srcIdx from the table. | ⚠️ Documented fallback |
| Incremental Path B (offsetTableInTiling==0) | Elementwise GetValue and SetValue | None. Uses advanceIncrementalState. | ⚠️ Documented fallback |

### Verify Pipeline Synchronization

The code uses EnQue and DeQue for dependencies across pipelines and contains no `PipeBarrier` calls.

| Sequence | Producer pipeline | Consumer pipeline | Synchronization | Assessment |
|---------|---------|---------|---------|------|
| DataCopyPad (GM→UB, full input) → EnQue | MTE2 | - | Implicit through EnQue | Correct |
| DataCopyPad (GM→UB, offset table) → EnQue | MTE2 | - | Implicit through EnQue | Correct |
| DeQue → Gather | - | V | Implicit through DeQue | Correct |
| Gather → EnQue | V | - | Implicit through EnQue | Correct |
| DeQue → DataCopyPad (UB→GM) | - | MTE3 | Implicit through DeQue | Correct |

### Accuracy Results

| ID | Case | dtype | Result | max_diff | Execution |
|-----|------|-------|------|----------|---------|
| T1 | Basic 1D positive stride | float32 | ✅ PASS | 0.000000e+00 | NPU |
| T2 | Basic 2D positive strides | float32 | ✅ PASS | 0.000000e+00 | NPU |
| T3 | Negative stride | float32 | ✅ PASS | 0.000000e+00 | CPU(golden) |
| T4 | Zero stride | float32 | ✅ PASS | 0.000000e+00 | NPU |
| T5 | Distinct strides across three dimensions | float32 | ✅ PASS | 0.000000e+00 | NPU |
| T6 | Nonzero offset | float16 | ✅ PASS | 0.000000e+00 | NPU |
| T7 | Unaligned 4D case | float16 | ✅ PASS | 0.000000e+00 | NPU |
| T8 | Basic int32 case | int32 | ✅ PASS | 0.000000e+00 | NPU |
| T9 | Large input, designated Path A in the test plan | float32 | ✅ PASS | 0.000000e+00 | NPU |
| T10 | Offset at the boundary | float32 | ✅ PASS | 0.000000e+00 | NPU |

as_strided indexes and copies data. The review uses bitwise matching as the criterion and reports max_diff=0 for all cases.

---

## Step 6: Performance Verification

### 6.1 Profiler Configuration

| Item | Value |
|------|------|
| Capture method | torch_npu.profiler (PipeUtilization) |
| Workload | T9: input=[50000], output=[10000], stride=[3], offset=0, FP32 |
| Warm-up iterations | 10 |
| Profiled iterations | 20 |

### 6.2 Key Metrics

| Metric | Value | Assessment |
|------|------|------|
| Task Duration (avg) | 12.92 us | ✅ |
| Block Dim | 40 | ✅ All cores active |
| Dominant pipeline | MTE2 (60.8%) | ✅ Consistent with a gather-like workload |
| aiv_vec_ratio | 2.8% | ✅ Low vector utilization for this workload |
| aiv_scalar_ratio | 31.5% | ⚠️ Address computation overhead |
| aiv_mte3_ratio | 6.7% | ✅ |
| icache_miss_rate | 0.0% | ✅ No measured instruction-cache misses |

### 6.3 End-to-End Latency

| Measurement | Median | P95 |
|---------|--------|-----|
| as_strided + contiguous | 126.66 us | 147.19 us |
| Kernel only (profiler) | 12.92 us | 14.14 us |

### 6.4 Scaling

| Configuration | Input | Output | Latency |
|------|------|------|------|
| Small | 1K | 100 | 43.37 us |
| Medium | 10K | 1K | 42.97 us |
| Large (T9) | 50K | 10K | 43.01 us |
| XL | 100K | 20K | 43.28 us |
| XXL | 500K | 100K | 78.36 us |

**Recorded decision**: ✅ Met. The kernel ran in approximately 12.9 us with all cores active, MTE2 was dominant as expected for gather-like operations, and no instruction-cache misses were recorded.

---

## Step 7: CANNJudge Submission and Ranking

### 7.1 Source Files

The registry-based submission uses four source files corresponding to the downloaded template.

| # | File | Purpose |
|---|------|------|
| 1 | `op_kernel/as_strided_tiling.h` | Tiling data structure |
| 2 | `op_kernel/tiling_key_as_strided.h` | TilingKey |
| 3 | `op_host/as_strided.cpp` | Host tiling |
| 4 | `op_kernel/as_strided.cpp` | Device kernel implementation |

### 7.2 Submit the Project

#### Option A: Submit through the CANNJudge Skill

The `cannjudge-submit` skill submits the source, waits for the result, and retrieves the ranking.

```
User: Submit as_strided to CANNJudge and show the rank.

Agent using the cannjudge-submit skill:
1. Read the four source files.
2. Call the submission API and wait for evaluation.
3. Read each case's status, precision_ratio, time, and best_time.
4. Calculate time/best_time.
5. Retrieve the leaderboard and show the submission's rank.
```

#### Option B: Submit Directly through the API

```python
from pathlib import Path
code_dir = Path("operators/as_strided/code")
tiling_h = (code_dir / "op_kernel/as_strided_tiling.h").read_text()
tiling_key_h = (code_dir / "op_kernel/tiling_key_as_strided.h").read_text()
host_cpp = (code_dir / "op_host/as_strided.cpp").read_text()
kernel_cpp = (code_dir / "op_kernel/as_strided.cpp").read_text()

payload = {
    "problemId": "69ce61bdfecdf0da46ccc4a0",
    "userId": user_id,
    "tiling_h": tiling_h, "tiling_key_h": tiling_key_h,
    "host_cpp": host_cpp, "kernel_cpp": kernel_cpp
}
resp = session.post("https://cannjudge.cn/api/submissions/submit", json=payload)
```

### 7.3 First Submission: Compile Error

The evaluator used CANN 8.5 and reported a compile error when looking up unqualified types in the `AscendC::` namespace. The local CANN 9.0 environment already resolved those names.

**Fix**: Add `using namespace AscendC;` at the top of `as_strided.cpp`.

### 7.4 Second Submission: All Cases Passed

| Case | Status | precision | Time | best_time | Ratio |
|------|------|-----------|------|-----------|------|
| Case 1 | ✅ Pass | 1.0 | 4.64ms | 3.86ms | 1.20x |
| Case 2 | ✅ Pass | 1.0 | 7.08ms | 7.08ms | **1.00x (matched best)** |
| Case 3 | ✅ Pass | 1.0 | 91.42ms | 83.70ms | 1.09x |
| Case 4 | ✅ Pass | 1.0 | 5.30ms | 5.08ms | 1.04x |
| Case 5 | ✅ Pass | 1.0 | 51.30ms | 51.30ms | **1.00x (matched best)** |

All five cases passed with `precision=1.0`. Two matched the recorded best time.

### 7.5 Leaderboard

**Recorded as_strided rank: first**

| Rank | User | Status | Score |
|------|------|------|------|
| **1** | **Our submission** | **Pass** | **88.29** |
| 2 | fuyangchenghu | Pass | 75.04 |
| 3 | OpenSourced+v | Wrong Answer | 0.00 |

The submission led the runner-up by 13 points. Case 3 took 91.42 ms against a recorded best time of 83.70 ms. The report identifies the Path B fallback as a possible cause.

### 7.6 End-to-End Workflow with Both Skills

Combine `cannjudge-submit` and `ascendc-ops-project` for development and submission.

```
User: Develop as_strided and submit it to CANNJudge.

Agent workflow:
┌─────────────────────────────────────────────────────┐
│ 1. cannjudge-submit: sign in, download the template, and read the problem.
│ 2. ascendc-ops-project: design, implement, compile, and test.
│ 3. cannjudge-submit: submit, wait for the result, and look up the rank.
│ 4. If evaluation fails: diagnose the error, fix the code, and submit the revision.
└─────────────────────────────────────────────────────┘
```

---

## Lessons from the Exercise

### 1. Use the CANNJudge Starter Project

**Symptom**: A self-generated project failed to build after submission.

**Cause**: The evaluator expects specific CMakeLists.txt conventions, filenames, and build rules.

**Resolution**: Download the problem's starter project via the CANNJudge API or the `cannjudge-submit` skill and implement the editable source.

### 2. CANN Namespace Compatibility

**Symptom**: The local CANN 9.0 build passed, but the submission reported `unknown type name 'TPipe'; did you mean 'AscendC::TPipe'?`.

**Cause**: The CANN 8.5 evaluator required types in the `AscendC::` namespace. The local CANN 9.0 header already made those names available without qualification.

**Resolution**: Add `using namespace AscendC;` to the kernel .cpp file for compatibility with the two environments used here.

### 3. UB Capacity Varies by Architecture

**Symptom**: The design assumed 248 KiB. Ascend 910B (DAV_2201) has 192 KiB.

**Cause**: The reported A5 and A3 capacities are 248 KiB and 192 KiB respectively. The target does not expose `GetUBSizeInBytes()`.

**Resolution**: Verify the capacity for the target in `kernel_utils_constants.h`.

### 4. Scalar GetValue and SetValue Limit Throughput

**Symptom**: The first review failed because Path A built its offset table with a SetValue loop.

**Cause**: Each scalar GetValue or SetValue accesses one element.

**Resolution**: Prefer bulk transfers with DataCopyPad and vector computation with Gather. Document any remaining scalar accesses in fallback paths.

### 5. Device Division and Modulo Are Expensive

**Symptom**: Reconstructing multidimensional indices with division and modulo slowed the kernel.

**Cause**: The report attributes the costs to software-emulated division and modulo on the target AI Core.

**Resolution**: Precompute indices on the host or advance them incrementally with a mixed-radix counter using addition, subtraction, and comparison.

### 6. TilingData Is Shared Across Cores

**Symptom**: The design stored coreElements and coreOffset in the shared tiling structure.

**Cause**: The host writes TilingData once and every core reads the same structure.

**Resolution**: Derive each core's range in the kernel using `GetBlockIdx()`.

### 7. TilingFunc Cannot Populate Workspace Directly

**Symptom**: The design placed the table in workspace, but TilingFunc could not obtain a workspace pointer.

**Cause**: CANN 9.0's gert::TilingContext did not expose GetWorkspaceData.

**Resolution**: Append the table with `GetRawTilingData()->Append()` and access it through an offset from the tiling pointer.

### 8. Use DataCopyPad for Unaligned Transfers

**Symptom**: The design considered separate code paths for aligned and unaligned lengths.

**Cause**: DataCopyPad handles padding for unaligned transfers.

**Resolution**: Use a common DataCopyPad path for both.

### 9. Gather Takes Byte Offsets

**Symptom**: Gather reads uint32_t byte offsets from srcOffset.

**Cause**: Byte addressing lets the API express offsets for different element sizes.

**Resolution**: Multiply each source index by sizeof(T) during host precomputation.

### 10. Guard Source Indices with Negative Strides

**Symptom**: An invalid negative srcIdx can produce an out-of-range Gather offset and a device exception.

**Cause**: A negative offset wraps to a large positive value when converted to uint32_t.

**Resolution**: Validate srcIdx against [0, inputTotalElements-1] before converting to bytes. The implementation substitutes index zero to avoid a device fault.

### 11. Use Separate Queues for Different Buffering Requirements

**Symptom**: With a shared outQueueDst, enabling double buffering reserved unnecessary UB for Path B.

**Cause**: Path A and Path B have different queue and buffering requirements.

**Resolution**: Use separate TQue members and set BUFFER_NUM per path.

### 12. Review the Design Before Implementation

The walkthrough found nine problems, including one blocker, before the team began coding.

A design walkthrough from the implementation perspective helps catch details that may escape an architectural review.

---

## Appendix: CANNJudge Details

| Item | Value |
|------|-----|
| Operator | asstrided |
| problem_id | 69ce61bdfecdf0da46ccc4a0 |
| Competition | Season 2 CANN Operator Challenge |
| contest_id | 69ca2c89a7cc112762fee9f2 |
| Supported data types | float16, float32, int32 |
| CANNJudge CANN version | 8.5.0-beta.1 |
| Local CANN version | 9.0.0 |
| Target processor | ascend910b |
| Final review decision | PASS (98/100) |
| CANNJudge ranking | First for this problem (score=88.29) |
