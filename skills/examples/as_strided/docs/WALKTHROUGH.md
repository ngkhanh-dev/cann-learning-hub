# as_strided Design Walkthrough

## Review Decision
- [ ] Ready for implementation
- [x] Revise the design before implementation
- [ ] Major design problems prevent implementation

## Review Summary

The review focused on DESIGN.md §1 (API mapping and data flow) and §2.4 (pseudocode). It identified one blocker, an incorrect UB capacity that could cause runtime failure, and five issues for discussion involving performance, correctness, or missing design detail. DataCopyPad, Gather, SetValue, and GetValue were checked for availability and signature compatibility. The review identified opportunities to use them more efficiently.

---

## Findings

### 1. DAV_2201 UB Capacity Is 192 KB
- **Category**: Memory planning
- **Severity**: 🔴 Blocker
- **Design reference**: DESIGN.md §1.5 (buffer planning) and §2.2 (UB tiling)
- **Issue**: The design uses `constexpr uint32_t UB_SIZE = 253952; // 248KB`. CANN 9.0.0 defines the capacity in `kernel_utils_constants.h` as follows.
  ```cpp
  // __NPU_ARCH__ == 2201 (Ascend 910B series)
  const uint32_t TOTAL_UB_SIZE = 192 * 1024;  // 196608 bytes
  ```
  The hardware has **192 KB (196608 bytes)** of UB. The buffer plan, tile size, and Path A/B decision were derived from the 248 KB assumption.
- **Developer assessment**: A 248 KB buffer plan can exceed the 192 KB capacity during `InitBuffer` and cause runtime failure. Path A assumed about 245 KB of usable UB, so reducing the budget also changes the largest input it can handle and the Path A/B threshold.
- **Proposed changes**
  1. Set `UB_SIZE` to `192 * 1024 = 196608`.
  2. Compute `ubBudget = 196608 - 8192 = 188416`, reserving 8 KB.
  3. Recompute the Path A tile size and the threshold for selecting Path A or B.
  4. Consider querying UB capacity with `GetUBSizeInBytes()` or a platform API.

---

### 2. Path A Builds the Offset Table One Element at a Time
- **Category**: Pseudocode feasibility
- **Severity**: 🟡 Discussion
- **Design reference**: DESIGN.md §2.4.1 (Path A pseudocode, lines 262–273)
- **Issue**: The pseudocode calls `offsetLocal.SetValue(i, srcIdx * sizeof(T))` for each Gather offset. The SetValue documentation warns that frequent scalar writes to LocalTensor reduce performance. A tile with thousands of elements would require thousands of scalar calls without using the vector engine.
- **Developer assessment**: Each SetValue call writes one element, whereas a vector operation can process 128 or 64 elements at once. Offset generation can dominate execution time for an indexing-intensive operator such as as_strided.
- **Proposed changes**
  1. **Host precomputation** (preferred). Compute the entire offset table on the host, pass it through workspace, and copy it into UB in the kernel. This requires workspace proportional to `totalOutputElements × 4` bytes.
  2. **1D specialization**. In 1D the offsets form an arithmetic progression. Generate them with `Arange + Muls + Adds`.
  3. **Hybrid approach**. Vectorize the 1D case and use SetValue or host precomputation for higher ranks.

---

### 3. Negative Strides Can Produce Out-of-Bounds Gather Offsets
- **Category**: Pseudocode feasibility
- **Severity**: 🟡 Discussion
- **Design reference**: DESIGN.md §1.4 (line 127) and §2.3 (line 242)
- **Issue**: The design assumes byte offsets stay nonnegative with a negative stride. This assumes every source index is valid. If `storageOffset + Σ(i_j × stride_j) < 0`, the signed `srcIdx` is negative. Storing the derived byte offset in `LocalTensor<uint32_t>` wraps it to a large unsigned value, such as -4 becoming 0xFFFFFFFC. Gather then accesses outside UB.
- **Developer assessment**: Invalid input parameters should be handled before issuing a device access. An out-of-bounds access can produce a hardware exception, a device hang, or an HCCL timeout.
- **Proposed changes**
  1. **Defensive clamping**. Check that `srcIdx >= 0 && srcIdx < inputTotalElements`. Substitute an offset of zero on failure so Gather reads `input[0]` and avoids a crash.
  2. **Base offset**. Use the minimum source index as `srcBaseOffset` to make relative offsets nonnegative. This requires a separate scan.
  3. **Host validation**. Validate parameters during tiling. The simplest fallback is to select Path B and clamp invalid indices.

---

### 4. Shared TilingData Contains Per-Core Values
- **Category**: Multicore partitioning
- **Severity**: 🟡 Discussion
- **Design reference**: DESIGN.md §2.5 (TilingData, lines 369–370)
- **Issue**: TilingData declares `coreElements` and `coreOffset` as per-core values. In direct invocation, the host writes the structure once and all cores read it. The partitioning formula in §2.1 already computes `coreOffset = GetBlockIdx() * coreElements` inside the kernel.
- **Developer assessment**: A shared coreOffset of zero would cause every core to start at the output origin. Only core 0 would use its intended region.
- **Proposed changes**
  1. Remove `coreElements` and `coreOffset` from TilingData.
  2. Compute the per-core values in kernel initialization using `GetBlockIdx()`.
     ```cpp
     uint32_t blockIdx = GetBlockIdx();
     uint32_t coreElements = CeilDiv(totalOutputElements, blockDim);
     uint32_t coreOffset = blockIdx * coreElements;
     if (coreOffset + coreElements > totalOutputElements) {
         coreElements = totalOutputElements - coreOffset;
     }
     ```
  3. Keep `totalOutputElements` and `blockDim` in TilingData, or store the common partition size as `coreElementsPerCore`.

---

### 5. The Design Omits Double Buffering
- **Category**: Memory planning
- **Severity**: 🟡 Discussion
- **Design reference**: DESIGN.md §1.5 (buffer planning) and §2.4 (pseudocode)
- **Issue**: The pseudocode serializes CopyIn, Compute, and CopyOut. Double buffering can overlap MTE2 and MTE3 transfers with vector computation and hide transfer latency.
- **Developer assessment**
  - **Path A**. Copy the complete input once and reuse it. Double-buffer `outQueueDst` with `InitBuffer(que, 2, size)` to overlap one tile's CopyOut with the following tile's Gather.
  - **Path B**. Elementwise scalar computation limits the benefit. Double buffering `outQueueDst` remains an option.
  - **Offset table**. A table generated with SetValue requires no MTE transfers. If the host precomputes the offsets and the kernel copies them with DataCopy, consider double buffering the transfer queue.
- **Proposed changes**
  1. For Path A, double-buffer `outQueueDst` using `InitBuffer(outQueueDst, 2, tileSize * sizeof(T))`.
  2. For Path A, keep `inQueueSrc` single-buffered because it performs one full CopyIn.
  3. Document the buffering scheme in DESIGN.md §1.5.

---

### 6. Path B Uses Scalar GetValue and SetValue for Every Element
- **Category**: Pseudocode feasibility
- **Severity**: 🟡 Discussion
- **Design reference**: DESIGN.md §2.4.2 (Path B pseudocode, lines 313–334)
- **Issue**: Path B calls `GetValue(0)` on a temporary LocalTensor and `SetValue(i, val)` on the output tensor for each element. The API guidance in api-transpose.md §3 identifies these low-throughput scalar UB accesses as an antipattern. Each element also requires `DataCopyPad(blockLen=sizeof(T))`, with DMA setup overhead far larger than the 2- or 4-byte payload.
- **Developer assessment**: Path B is intended for large inputs and is already slower than Path A. The review estimates that scalar transfers could make it two to three orders of magnitude slower for outputs with thousands of elements.
- **Proposed changes**
  1. **Host-computed source indices and batched DataCopyPad**. Compute source GM offsets on the host and pass them through workspace. Read the values per tile. Individual DMA operations may still be required, but this can avoid intermediate GetValue and SetValue calls.
  2. **Accept the fallback's performance**. Document Path B as a fallback for inputs above 188 KB and exclude it from performance acceptance.
  3. **Explore DataCopyPad blockCount**. For suitable index patterns, group segments in a call with `blockCount > 1`.

---

### 7. Path A Pseudocode Omits the Initial CopyIn
- **Category**: Pseudocode feasibility
- **Severity**: 🟢 Suggestion
- **Design reference**: DESIGN.md §2.4.1 (Path A pseudocode)
- **Issue**: The pseudocode starts with the tile loop and omits DataCopyPad for the full input from GM to UB. This DMA operation can exceed 100 KB. Show the transfer parameters and EnQue/DeQue steps.
- **Developer assessment**: The pseudocode should specify whether CopyIn runs during initialization or during the first Process iteration, whether the queue uses EnQue and DeQue, and how DataCopyPad is configured.
- **Proposed change**: Show CopyIn before the tile loop in §2.4.1.
  ```cpp
  // Path A CopyIn: transfer the full input once.
  LocalTensor<T> inputLocal = inQueueSrc.AllocTensor<T>();
  DataCopyExtParams inParams{1, inputTotalElements * sizeof(T), 0, 0, 0};
  DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
  DataCopyPad(inputLocal, inputGlobal, inParams, padParams);
  inQueueSrc.EnQue(inputLocal);
  // Dequeue inputLocal for use in the subsequent tile loop.
  ```

---

### 8. Multidimensional Indexing Uses Integer Division and Modulo
- **Category**: Pseudocode feasibility
- **Severity**: 🟢 Suggestion
- **Design reference**: DESIGN.md §2.4.1 (lines 268–269) and §2.4.2 (lines 319–320)
- **Issue**: Recovering multidimensional indices uses `i_d = remaining / dimStride[d]` and `remaining = remaining % dimStride[d]`. Scalar integer division and modulo can take tens of cycles on the NPU. A 4D tile with 1,000 elements needs 8,000 operations across both kinds.
- **Developer assessment**: With rank at most 4, the overhead can still occupy a large share of Compute. A 1D specialization avoids it entirely.
- **Proposed changes**
  1. **1D specialization**. For `ndim=1`, use `srcIdx = storageOffset + flatIdx * stride[0]`.
  2. **Incremental indexing**. Start at tileStart and advance multidimensional indices with a carry counter.
     ```cpp
     // Initialization: curIdx[0..ndim-1] = decompose(tileStart)
     // At each step, increment curIdx[ndim-1] and carry on overflow.
     ```
  3. Retain the initial implementation if needed for v1 and revisit it during optimization.

---

### 9. Check the Output Offset Used by DataCopyPad
- **Category**: Pseudocode feasibility
- **Severity**: 🟢 Suggestion
- **Design reference**: DESIGN.md §2.4.1 (line 286) and §2.4.2 (line 341)
- **Issue**: The pseudocode calls `DataCopyPad(outputGlobal[tileStart], outLocal, outParams)`. GlobalTensor subscripting takes an element offset, so the expression is correct for the flattened output if the GlobalBuffer points to its base.
- **Developer assessment**: Binding the output with `SetGlobalBuffer((__gm__ T*)outputGM)` makes `outputGlobal[tileStart]` index from the flattened base address. Show the binding in the design.
- **Proposed change**: Add `outputGlobal.SetGlobalBuffer((__gm__ T*)outputGM)` to the initialization pseudocode.

---

## API Verification

| API | Variant search command | Available variants | Selected variant | A3 support | Signature match |
|-----|------------|-----------|---------|---------|---------|
| Gather | `ls asc-devkit/docs/api/context/ \| grep -iE "^Gather"` | Gather.md, Gather-51.md, Gatherb(ISASI).md, GatherB.md, GatherMask.md, Gather (Register Source Operand Supported).md | Gather.md (processes the first n tensor elements) | ✅ | ✅ |
| DataCopyPad | `ls asc-devkit/docs/api/context/ \| grep -iE "^DataCopyPad"` | DataCopyPad(ISASI).md | DataCopyPad(ISASI).md | ✅ (GM↔VECIN/VECOUT) | ✅ |
| SetValue | `ls asc-devkit/docs/api/context/ \| grep -iE "^SetValue"` | SetValue.md, SetValue-3.md | SetValue.md (LocalTensor) | ✅ | ✅ |
| GetValue | `ls asc-devkit/docs/api/context/ \| grep -iE "^GetValue"` | GetValue.md, GetValue-1.md | GetValue.md (LocalTensor) | ✅ | ✅ |

**Gather constraints** recorded from Gather.md
- ✅ A3 supports int16_t, uint16_t, int32_t, uint32_t, float, half, and bfloat16_t, covering the design's half, float, and int32_t types.
- ✅ srcOffset uses `LocalTensor<uint32_t>` and byte offsets.
- ✅ srcBaseOffset is a uint32_t byte offset. The design uses zero.
- ✅ The starting addresses of dst, src, and srcOffset require 32-byte alignment.
- ✅ Each srcOffset must align to the src element size. The design uses `srcIdx * sizeof(T)`.
- ⚠️ The offset must stay within the input data in UB. In particular, require srcIdx < inputTotalElements.

**DataCopyPad constraints** recorded from DataCopyPad(ISASI).md
- ✅ A3 supports GM→VECIN/VECOUT and VECIN/VECOUT→GM.
- ⚠️ GM→VECCALC is unavailable on A3. The design uses the supported transfer routes.
- ✅ blockLen is in [1, 2097151], covering the full transfer in Path A and the element transfers in Path B.

**Gather-51** is unavailable on Atlas A3 training and inference products.

---

## UB Capacity Verification

| Source | UB capacity | Architecture |
|------|---------|---------|
| DESIGN.md | 248KB (253952 bytes) | ascend910b |
| CANN 9.0.0 `kernel_utils_constants.h` for `__NPU_ARCH__==2201` | **192 KB (196608 bytes)** | DAV_2201 (Ascend 910B series) |
| Device identified by npu-smi | 910B3 | DAV_2201 |
| API best practices `api-buffer.md` | 192 KB | A2/A3 |

The 192 KB capacity reduces the usable Path A UB budget compared with the original 248 KB assumption, affecting the Path A/B threshold and tile size. The revised calculation in finding 1 yields 188416 bytes.

---

## Review Totals

| Severity | Count | Findings |
|---------|------|---------|
| 🔴 Blocker | 1 | #1 |
| 🟡 Discussion | 5 | #2, #3, #4, #5, #6 |
| 🟢 Suggestion | 3 | #7, #8, #9 |
| **Total** | **9** |

---

### Architect's Responses

#### 1. Correct UB Capacity for DAV_2201
- **Disposition**: Revised.
- **Rationale**: CANN 9.0.0 defines `TOTAL_UB_SIZE = 192 * 1024` for `__NPU_ARCH__ == 2201`. The 910B3 is a DAV_2201 device. An InitBuffer allocation based on 248 KB could exceed capacity and fail at runtime.
- **Reference**: `/home/developer/Ascend/cann-9.0.0/aarch64-linux/asc/impl/basic_api/utils/kernel_utils_constants.h`, lines 128–130.
- **Changes in DESIGN.md**
  1. §1.5 corrects the UB capacity from 248 KB to 192 KB (196608 bytes).
  2. §2.2 changes `UB_SIZE` from 253952 to 196608 and `ubBudget` from 245760 to 188416.
  3. §2.6 uses `ubBudget = 196608 - 8192` during host tiling.
  4. The review found that `GetUBSizeInBytes()` is unavailable for the target. The design uses the compile-time value 196608.

#### 2. Precompute the Path A Offset Table
- **Disposition**: Revised.
- **Rationale**: The SetValue documentation warns against frequent scalar LocalTensor writes. The host now precomputes the offsets and passes them through workspace; the kernel transfers them to UB with DataCopyPad. This removes scalar SetValue calls for the table and requires `totalOutputElements × 4` bytes of workspace.
- **References**: `asc-devkit/docs/api/context/SetValue.md` and the documented GM-to-local transfer routes in `asc-devkit/docs/api/context/DataCopyPad(ISASI).md`.
- **Changes in DESIGN.md**
  1. §1.2 maps the GM-to-UB offset-table transfer to DataCopyPad, from workspace into UB.
  2. §1.3 shows Path A copying the table from workspace and removes per-tile byte-offset generation.
  3. §1.4 distinguishes host precomputation from kernel execution.
  4. §2.4.1 replaces the SetValue loop with the DataCopyPad transfer from workspace.
  5. §2.5 adds pseudocode for host-side offset precomputation.
  6. §1.5 adds the workspace allocation table.

#### 3. Keep Gather Offsets In Bounds
- **Disposition**: Revised.
- **Rationale**: Gather requires in-range UB offsets. A negative index wraps on conversion to `uint32_t`. Host precomputation now checks the valid interval `[0, inputTotalElements - 1]` and substitutes index zero on a bounds violation. This avoids an invalid device read without adding work to the kernel.
- **Reference**: The srcOffset requirements in `asc-devkit/docs/api/context/Gather.md`.
- **Changes in DESIGN.md**
  1. §1.4 documents defensive clamping in item 3.
  2. §2.3 now specifies how host precomputation bounds indices for negative strides.
  3. §2.3 adds a row for out-of-bounds accesses.
  4. §2.5 adds bounds handling to the offset precomputation pseudocode.

#### 4. Compute Per-Core Values Inside the Kernel
- **Disposition**: Revised.
- **Rationale**: In direct invocation, the host writes TilingData once and all cores read it. If the recorded coreOffset is zero, only core 0 uses its intended region. TilingData now carries `blockDim` and each core computes its range using `GetBlockIdx()`.
- **Reference**: Shared TilingData semantics for direct invocation.
- **Changes in DESIGN.md**
  1. §2.5 removes `coreElements` and `coreOffset` from TilingData and adds `blockDim`.
  2. §2.1 specifies that each core computes its range at runtime.
  3. §2.5 explains why shared tiling data omits per-core fields.

#### 5. Double-Buffer Path A Output
- **Disposition**: Partially revised.
- **Rationale**: Double-buffering Path A's `outQueueDst` overlaps the current tile's CopyOut with the next tile's Gather and offset CopyIn. `inQueueSrc` copies the full input once, so it remains single-buffered. Scalar computation limits the gains for Path B, so Path B keeps single buffering in v1.
- **References**: `asc-devkit/docs/api/context/SetDoubleBuffer.md` and the double-buffering discussion in the API best practices.
- **Changes in DESIGN.md**
  1. §1.5 adds a buffering column and identifies Path A outQueueDst as the double-buffered queue.
  2. §1.5 doubles the output tile term in Path A's UB usage.
  3. §1.4 documents double buffering in item 6.
  4. §2.2 accounts for both output buffers in Path A's perTileBytes (`sizeof(T) * 2`).

#### 6. Limit Scalar Work in Path B
- **Disposition**: Partially revised.
- **Rationale**: An elementwise DataCopyPad call creates one small DMA transfer per element. The host-computed srcIdx table eliminates division and modulo in the kernel. GetValue and SetValue remain necessary in this design to place each transferred element at its output offset in the local tile. Path B is a fallback and its performance is outside the acceptance criteria.
- **Reference**: `asc-devkit/docs/api/context/SetValue.md` constraints and the Path B design assumption for inputs above 188 KB.
- **Changes in DESIGN.md**
  1. §2.4.2 adds a DataCopyPad transfer of the srcIdx table from workspace and removes the index computation loop.
  2. §1.5 adds tmpQueueSrcIdx to the Path B buffer plan.
  3. §2.4.2 flags the GetValue and SetValue pattern and excludes Path B from performance acceptance.

#### 7. Show Path A CopyIn in the Pseudocode
- **Disposition**: Revised.
- **Rationale**: CopyIn is the major DMA operation for Path A and may transfer more than 100 KB. The new initialization pseudocode includes SetGlobalBuffer and the full DataCopyPad CopyIn.
- **Reference**: GM-to-local transfer support in `asc-devkit/docs/api/context/DataCopyPad(ISASI).md`.
- **Changes in DESIGN.md**
  1. §2.4.1 adds initialization showing flattened GlobalBuffer binding and the full DataCopyPad CopyIn.
  2. The Compute pseudocode starts by dequeuing inputLocal.

#### 8. Move Division and Modulo to the Host
- **Disposition**: Addressed by finding 2.
- **Rationale**: Host precomputation performs the index arithmetic, including division and modulo for multidimensional reconstruction. The kernel consumes the resulting offsets. The review considered the CPU cost negligible for this design.
- **Basis**: Host-side computation avoids NPU scalar division and modulo.
- **Change in DESIGN.md**: §1.4 divides the operation into host precomputation and kernel execution.

#### 9. Bind GlobalTensor to the Flattened Base
- **Disposition**: Revised.
- **Rationale**: `outputGlobal[tileStart]` relies on the flattened base address. Initialization now shows `outputGlobal.SetGlobalBuffer((__gm__ T*)outputGM)` and `inputGlobal.SetGlobalBuffer((__gm__ T*)inputGM)` for the two GlobalTensor objects.
- **Reference**: `asc-devkit/docs/api/context/SetGlobalBuffer.md`. GlobalTensor subscripting uses element offsets.
- **Changes in DESIGN.md**: §2.4.1 and §2.4.2 add GlobalBuffer binding to the initialization pseudocode.

---

### Response Totals
- Six findings were accepted (#1, #2, #3, #4, #7, #9), two were partially addressed (#5, #6), and one was resolved through another change (#8).
- DESIGN.md was updated to reflect the review.
