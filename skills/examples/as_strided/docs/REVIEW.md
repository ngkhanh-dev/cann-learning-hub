# as_strided Operator Follow-Up Review

**Review date**: 2026-05-06
**Reviewer**: Independent reviewer, follow-up round
**Operator**: as_strided
**Source path recorded in the review**: operators/as_strided/
**Scope**: Verify fixes for MF-1 and SF-1 through SF-4.

---

## Review Decision

| Item | Result |
|------|------|
| **Decision** | **PASS** |
| **Total score** | **98 / 100** |
| **Required fixes** | None |
| **Recommended fixes** | One low-priority item: scalar SetValue in the Path A fallback |

---

## Verification of Previous Fixes

### MF-1: Replace the Path A SetValue Loop — Fixed

The original Path A built the Gather offset table with a `for` loop and a scalar `SetValue` for every element. The `computeSrcIdx()` routine also used integer division and modulo, which are expensive on the NPU.

**Verification**

| Path | Before | After | Assessment |
|------|--------|--------|------|
| Primary Path A (offsetTableInTiling==1) | SetValue loop, division, and modulo | Precompute offsets on the host, append them to tiling data, then copy to UB with DataCopyPad and use Gather | ✅ Removes SetValue, division, and modulo |
| Path A fallback (offsetTableInTiling==0) | SetValue loop, division, and modulo | Generate indices with advanceIncrementalState using addition, subtraction, and comparison, then populate the table with SetValue | ⚠️ Removes division and modulo. SetValue remains for insufficient tiling-data capacity. |
| Path B | GetValue, SetValue, division, and modulo | Precompute srcIdx on the host and load it with DataCopyPad. Retain GetValue and SetValue in the fallback. | ⚠️ Removes division and modulo from index generation |

**Host implementation** (op_host/as_strided.cpp, lines 103–153)
- Precompute one entry per output element: bytes for Path A and source indices for Path B.
- Attempt to append the table through `GetRawTilingData()->Append()`.
- If capacity is insufficient, set `offsetTableInTiling=0` to select incremental kernel indexing.

**Kernel implementation** (op_kernel/as_strided.cpp)
- `offsetTableInTiling==1`: DataCopyPad copies offsets from tiling GM (lines 162–167), and Gather reads the input (line 172). This branch uses no SetValue, division, or modulo.
- `offsetTableInTiling==0`: Advance indices incrementally and write offsets with SetValue (lines 198–203). This branch uses no division or modulo.

MF-1 is resolved for the primary branch. The capacity fallback still uses SetValue, with incremental indexing replacing division and modulo.

### SF-1: Implement Double Buffering — Fixed

**Verification**
- Line 337 declares `TQue<TPosition::VECOUT, 2> outQueueDstA;` with BUFFER_NUM=2. ✅
- Line 71 initializes two buffers with `pipe.InitBuffer(outQueueDstA, 2, outputBytes);`. ✅
- Path B uses its own `outQueueDstB` with BUFFER_NUM=1. ✅

### SF-2: Complete README.md — Fixed

**Verification**
- Indexing equation: `output[i_0,...,i_{n-1}] = input_x[storage_offset + Σ(i_j × stride_j)]`. ✅
- CMake, build, installation, and test commands. ✅
- API mapping for DataCopyPad, Gather, GetValue, and SetValue. ✅
- Limitations involving Path B performance, negative-stride bounds handling, BF16 availability, and offset table capacity. ✅
- Accuracy criteria table. ✅

### SF-3: Tighten FP32 Tolerances — Fixed

**Verification**
- gen_data.py line 160: `rtol, atol = 1e-5, 1e-5`. ✅
- run_test.py line 117: `rtol = 1e-3 if dtype == np.float16 else 1e-5`. ✅

### SF-4: Align Design and Implementation — Fixed

**Verification**

| Item | DESIGN.md | Implementation | Match |
|--------|-----------|------|--------|
| Offset table | Host precomputation, tiling data, and DataCopyPad | Host precomputes and appends in lines 103–153. Kernel copies with DataCopyPad in lines 162–167. | ✅ |
| Fallback | Incremental indexing when tiling data capacity is insufficient | offsetTableInTiling==0 selects advanceIncrementalState | ✅ |
| Double buffering | Path A outQueueDst with BUFFER_NUM=2 | TQue<..., 2> on line 337 | ✅ |
| Workspace | Store the table in tiling data and set workspace to zero | currentWorkspace[0]=0 on lines 164–165 | ✅ |

---

## Score Breakdown

| Criterion | Maximum | Score | Notes |
|------|------|------|------|
| 1. Build verification | 10 | 10 | Independent build succeeded without warnings |
| 2. Architecture | 15 | 15 | Correct TPipe/TQue pattern, entry attributes, and memory lifecycle |
| 3. Coding practices | 15 | 14 | Vector API score of 3/4. The primary Path A is vectorized. Its fallback and Path B still use SetValue. |
| 4. Performance | 20 | 19 | Compute efficiency score of 3/4. The primary Path A is efficient, with Path B documented as a fallback. |
| 5. Test coverage | 15 | 15 | FP32 tolerances tightened to 1e-5 with full planned coverage |
| 6. Accuracy | 10 | 10 | FP32, FP16, and int32 cases passed with max_diff=0 |
| 7. Documentation | 15 | 15 | README.md covers the equation, build, APIs, and limitations |
| **Total** | **100** | **98** | |

---

## Step 0: Environment

| Field | Value |
|------|-----|
| CANN version | 9.0.0 |
| Compiler | /home/developer/Ascend/cann-9.0.0/aarch64-linux/ccec_compiler/bin/bisheng |
| NPU available | true |
| NPU count | 1 |
| Device architecture | ascend910b (DAV_2201) |
| validation.all_passed | true |

---

## Step 1: Independent Build Verification

### 1.1 Verify CMake Configuration

The project uses the CANN operator package build system (`npu_op_package` and `npu_op_kernel_library`). The review verified `find_package(ASC REQUIRED)` and `ASCEND_COMPUTE_UNIT ascend910b`.

### 1.2 Independent Compilation

```
rm -rf build/* && cmake .. && make -j
```

The reviewer reported a successful build without errors or warnings.

---

## Step 2: Code Quality

### Criterion 2: Architectural Conformance (15/15)

| Check | Requirement | Result | Score |
|--------|------|------|------|
| 2.1 TPipe/TQue | Use TPipe and TQue | ✅ `TPipe pipe; TQue<...>` | 3/3 |
| 2.2 Entry-point attributes | `__global__ __aicore__` | ✅ Line 368 | 3/3 |
| 2.3 Definition order | Define the kernel class before the entry point | ✅ KernelAsStrided (lines 8–365) precedes as_strided (lines 368–385) | 3/3 |
| 2.4 Memory lifecycle | Pair EnQue with DeQue and AllocTensor with FreeTensor | ✅ EnQue=10, DeQue=10, AllocTensor=10, FreeTensor=10 | 3/3 |
| 2.5 Complete data flow | CopyIn, Compute, and CopyOut in both paths | ✅ | 3/3 |

### Criterion 3: Coding Practices (14/15)

| Check | Requirement | Result | Score |
|--------|------|------|------|
| 3.1 Vector APIs | Use vector APIs for bulk work and avoid scalar GetValue/SetValue loops | ⚠️ Primary Path A (offsetTableInTiling==1) is vectorized. The Path A fallback and Path B still use SetValue. | **3/4** |
| 3.2 API constraints | Follow documented API preconditions | ✅ DataCopyPad and Gather parameters match the documented constraints | 4/4 |
| 3.3 Alignment | Meet 32-byte alignment | ✅ Use AlignUp32 for allocation and DataCopyPad for unaligned lengths | 4/4 |
| 3.4 Naming | Use clear names without collisions | ✅ | 3/3 |

**3.1 Detailed analysis after the fixes**

| Branch | SetValue/GetValue | Division/modulo | Assessment |
|---------|----------------------|-------------|------|
| Primary Path A (offsetTableInTiling==1) | None | None | ✅ DataCopyPad and Gather |
| Path A fallback (offsetTableInTiling==0) | SetValue builds the offset table (line 199) | None. advanceIncrementalState uses additions, subtractions, and comparisons. | ⚠️ Scalar writes remain when the table exceeds tiling capacity |
| Precomputed Path B (offsetTableInTiling==1) | GetValue reads srcIdx (line 255), then GetValue and SetValue place elements (lines 266–267) | None. srcIdx comes from the precomputed table. | ⚠️ Documented fallback outside performance acceptance |
| Incremental Path B (offsetTableInTiling==0) | Elementwise GetValue and SetValue (lines 306–307) | None. Uses advanceIncrementalState. | ⚠️ Documented fallback |

The reviewer awarded 3/4. The primary branch is vectorized. The capacity fallback and Path B retain scalar accesses.

### Criterion 4: Performance (19/20)

| Check | Requirement | Result | Score |
|--------|------|------|------|
| 4.1 Hardware parameters | Determine core count and UB capacity | ✅ Get the core count with `GetCoreNumAiv()`. Accept constexpr UB_SIZE=196608 because GetUBSizeInBytes() is unavailable on the target. | 4/4 |
| 4.2 Multicore parallelism | Partition along an appropriate dimension and balance work | ✅ Partition the output evenly, use GetBlockIdx(), and skip cores with coreElements=0 | 4/4 |
| 4.3 Pipeline and double buffering | TQue with BUFFER_NUM=2 | ✅ Path A outQueueDstA uses two buffers (lines 71 and 337) | 4/4 |
| 4.4 Synchronization | Account for each dependency | ✅ EnQue and DeQue provide implicit synchronization. No PipeBarrier calls are present. | 4/4 |
| 4.5 Compute efficiency and device performance | Batch operations, avoid row-wise API loops, and avoid repeated GM reads where possible | ⚠️ Efficient primary Path A, scalar SetValue in its fallback, and documented elementwise Path B | **3/4** |

**4.4 Synchronization by dependency**

The code uses EnQue and DeQue for dependencies across pipelines and contains no `PipeBarrier` calls.

| Sequence | Producer pipeline | Consumer pipeline | Synchronization | Assessment |
|---------|---------|---------|---------|------|
| DataCopyPad (GM→UB, full input) → EnQue | MTE2 | - | Implicit through EnQue | Correct |
| DataCopyPad (GM→UB, offset table) → EnQue | MTE2 | - | Implicit through EnQue | Correct |
| DeQue → Gather | - | V | Implicit through DeQue | Correct |
| Gather → EnQue | V | - | Implicit through EnQue | Correct |
| DeQue → DataCopyPad (UB→GM) | - | MTE3 | Implicit through DeQue | Correct |

Barrier redundancy is not applicable because the code has no PipeBarrier calls. Score: 4/4.

**4.5 Compute efficiency after the fixes**

1. **Primary Path A**. Precompute offsets on the host, DMA the table with DataCopyPad, gather in hardware, and DMA the result back. The branch avoids scalar indexing, division, and modulo. ✅
2. **Path A fallback**. Advance indices with addition, subtraction, and comparison, write offsets with SetValue, then use Gather and DataCopyPad. The SetValue loop runs when the table exceeds tiling capacity. ⚠️
3. **Path B**. Copy the precomputed srcIdx table with DataCopyPad, read indices with GetValue, and place individual elements with DataCopyPad, GetValue, and SetValue. Elementwise DMA remains a source of overhead. ⚠️

The reviewer awarded 3/4, accounting for the fast primary branch and the slower documented fallback.

---

## Step 3: Conformance to the Design

| Check | DESIGN.md | Implementation | Match |
|--------|---------------|---------|--------|
| Offset table | Precompute on the host, append to tiling data, and copy to UB | Host lines 103–153 and kernel lines 162–167 | ✅ |
| Fallback | Use incremental indexing when the table exceeds tiling capacity | offsetTableInTiling==0 selects advanceIncrementalState | ✅ |
| Double buffering | BUFFER_NUM=2 for Path A outQueueDst | TQue<VECOUT, 2> on line 337 | ✅ |
| Workspace | Use tiling data for the table and set workspace to zero | Lines 164–165 | ✅ |
| Execution path | Select Path A or B based on UB capacity | Matches | ✅ |
| Multicore partitioning | Compute blockDim dynamically and use GetBlockIdx() in the kernel | Matches | ✅ |
| Bounds handling | Substitute index 0 for an out-of-range srcIdx | Host lines 114–116 and kernel lines 120–122 | ✅ |

The follow-up review found that the implementation addressed all design mismatches identified in the previous round.

---

## Step 4: Test Coverage

| Level | Requirement | Coverage | Result |
|---------|------|---------|------|
| Level 0 | Required: basic cases of 8–16 elements | T1 (3 elements), T2 (6), T3 (3), T4 (3), T5 (12), T6 (3), T8 (3), T10 (1) | ✅ |
| Level 1 | Recommended: typical workload of about 1K elements | T7 (16 FP16 elements in 4D), T9 (10000 FP32 elements) | ✅ |
| Level 2 | Recommended: boundary and zero values | T3 (negative stride), T4 (zero stride), T10 (boundary offset=9) | ✅ |
| Level 3 | Optional: large-input performance | T9 (50000 input elements) | ✅ |

**Data types**: float32 (T1–T5, T9, T10), float16 (T6, T7), int32 (T8). ✅
**Strides**: positive (T1, T2, T5–T9), negative (T3), and zero (T4). ✅
**Ranks**: 1D (T1, T3, T4, T6, T8–T10), 2D (T2), 3D (T5), and 4D (T7). ✅

---

## Step 5: Documentation

| Check | Requirement | Status | Score |
|--------|------|------|------|
| 7.1 README.md | Required | ✅ Present | 3/3 |
| 7.2 Indexing equation | output[i_0,...] = input[storage_offset + Σ(i_j × stride_j)] | ✅ Included | 3/3 |
| 7.3 Build and run guide | CMake, build, installation, and test commands | ✅ Included | 3/3 |
| 7.4 API mapping and constraints | DataCopyPad, Gather, GetValue/SetValue, and offset table precomputation | ✅ Included | 3/3 |
| 7.5 Known limitations | Path B performance, negative-stride bounds handling, BF16 availability, and offset table capacity | ✅ Included | 3/3 |

---

## Step 6: Numerical Accuracy

### 6.1 Independent Test Results

The reviewer ran `run_test.py` on a system with an available NPU. T3 was checked with the CPU reference.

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

### 6.2 Tolerances

| Data type | Test rtol/atol | Recommended criterion | Meets criterion |
|---------|---------------|---------|------|
| FP32 | 1e-5 / 1e-5 | 1e-5 / 1e-5 | ✅ |
| FP16 | 1e-3 / 1e-3 | 1e-3 / 1e-3 | ✅ |
| int32 | Exact match | Exact match | ✅ |
| BF16 | N/A, unsupported | N/A | N/A |

### 6.3 Score

| Check | Score | Notes |
|--------|------|------|
| 6.1 All FP32 cases pass | 4/4 | max_diff=0 |
| 6.2 All FP16 cases pass | 3/3 | max_diff=0 |
| 6.3 BF16 coverage | 3/3 | N/A, unsupported by this operator |

---

## Hardware Parameters

| Check | Search command | Result | Assessment |
|--------|----------|------|------|
| Hard-coded blockDim | `grep -n "blockDim\s*=\s*[0-9]" as_strided.cpp` | No match | ✅ Pass |
| Hard-coded blockIdx | `grep -n "blockIdx\s*=\s*[0-9]" as_strided.cpp` | No match | ✅ Pass |
| Hard-coded UB capacity | `grep -n "196608" as_strided.cpp` | Host uses constexpr UB_SIZE=196608 | ⚠️ Accepted because GetUBSizeInBytes() is unavailable for the target |

---

## Final Checks

### Deliverables

| # | Deliverable | Path | Status |
|---|--------|------|------|
| D1 | Operator source | code/op_kernel/as_strided.cpp | ✅ Independent build succeeded without warnings |
| D2 | Build configuration | code/CMakeLists.txt | ✅ find_package(ASC REQUIRED), ascend910b |
| D3 | Golden data generation | scripts/gen_data.py | ✅ Supports float32, float16, and int32 |
| D4 | Runner | run.sh | ✅ Runs successfully |
| D5 | Operator documentation | README.md | ✅ Overview, formula, API mapping, build guide, and limitations |
| D6 | Design | docs/DESIGN.md | ✅ Requirements, API mapping, UB planning, and accuracy strategy |
| D7 | Development plan | docs/PLAN.md | ✅ Completed stages and recorded test results |
| D8 | Review report | docs/REVIEW.md | ✅ This report |

### Code Cleanliness

| # | Check | Result | Assessment |
|---|--------|------|------|
| C1 | Leftover printf or cout | None | ✅ |
| C2 | Leftover TODO or FIXME | None | ✅ |
| C3 | Commented-out code | No large blocks | ✅ |
| C4 | Debug constants | None | ✅ |

### Accuracy Coverage by Type

| dtype | Cases | Passed | max_diff | Status |
|-------|--------|------|----------|------|
| float32 | 7 (T1-T5,T9,T10) | 7 | 0.000000e+00 | ✅ PASS |
| float16 | 2 (T6,T7) | 2 | 0.000000e+00 | ✅ PASS |
| int32 | 1 (T8) | 1 | 0.000000e+00 | ✅ PASS |
| bfloat16 | N/A, unsupported | - | - | N/A |

---

## Recommended Fixes

### SF-1 (New): SetValue Remains in the Path A Fallback

**Location**: `code/op_kernel/as_strided.cpp`, lines 198–203.

**Issue**: The fallback selected by offsetTableInTiling==0 still uses a SetValue loop to fill the Gather offset table. This branch runs when the table exceeds tiling capacity and already uses advanceIncrementalState to avoid division and modulo.

**Impact**: Low. It affects unusually large outputs and already avoids the expensive arithmetic of the original branch.

**Possible follow-up**: Evaluate whether batched appends can help within the total tiling capacity, or use workspace for very large tables if the host can populate it through a supported interface.

---

## Detailed Scoring Checklist

### Criterion 1: Build (10/10)

| Check | Maximum | Score | Assessment |
|--------|------|------|------|
| 1.1 Independent build succeeds | 7 | 7 | ✅ |
| 1.2 No source-level warnings | 3 | 3 | ✅ |

### Criterion 2: Architecture (15/15)

| Check | Maximum | Score | Assessment |
|--------|------|------|------|
| 2.1 TPipe/TQue pattern | 3 | 3 | ✅ |
| 2.2 Correct entry-point attributes | 3 | 3 | ✅ |
| 2.3 Correct definition order | 3 | 3 | ✅ |
| 2.4 Balanced memory lifecycle | 3 | 3 | ✅ |
| 2.5 Complete data flow | 3 | 3 | ✅ |

### Criterion 3: Coding Practices (14/15)

| Check | Maximum | Score | Assessment |
|--------|------|------|------|
| 3.1 Vector APIs | 4 | 3 | ⚠️ Primary Path A is vectorized. The fallback and Path B retain SetValue. |
| 3.2 API constraints | 4 | 4 | ✅ |
| 3.3 Data alignment | 4 | 4 | ✅ |
| 3.4 Naming | 3 | 3 | ✅ |

### Criterion 4: Performance (19/20)

| Check | Maximum | Score | Assessment |
|--------|------|------|------|
| 4.1 Hardware parameters | 4 | 4 | ✅ |
| 4.2 Multicore parallelism | 4 | 4 | ✅ |
| 4.3 Pipeline and double buffering | 4 | 4 | ✅ Path A double buffering is implemented |
| 4.4 Synchronization | 4 | 4 | ✅ EnQue/DeQue synchronize implicitly without PipeBarrier |
| 4.5 Compute efficiency and device performance | 4 | 3 | ⚠️ Efficient primary Path A and documented Path B fallback |

### Criterion 5: Test Coverage (15/15)

| Check | Maximum | Score | Assessment |
|--------|------|------|------|
| 5.1 Test data generation | 4 | 4 | ✅ |
| 5.2 Result verification script | 4 | 4 | ✅ |
| 5.3 Level 0 coverage | 4 | 4 | ✅ |
| 5.4 Documented accuracy criteria | 3 | 3 | ✅ FP32 rtol/atol of 1e-5/1e-5 |

### Criterion 6: Accuracy (10/10)

| Check | Maximum | Score | Assessment |
|--------|------|------|------|
| 6.1 All FP32 cases pass | 4 | 4 | ✅ |
| 6.2 All FP16 cases pass | 3 | 3 | ✅ |
| 6.3 BF16 coverage | 3 | 3 | N/A, unsupported |

### Criterion 7: Documentation (15/15)

| Check | Maximum | Score | Assessment |
|--------|------|------|------|
| 7.1 README.md present | 3 | 3 | ✅ |
| 7.2 Indexing equation | 3 | 3 | ✅ |
| 7.3 Build and run guide | 3 | 3 | ✅ |
| 7.4 API mapping and constraints | 3 | 3 | ✅ |
| 7.5 Known limitations | 3 | 3 | ✅ |

---

## Review Totals

| Category | Count | ID |
|------|------|------|
| 🔴 Required | 0 | - |
| 🟡 Recommended | 1 | SF-1 (low priority) |
| **Total** | **1** | |

---

## Follow-Up Summary

The initial review returned FAIL (75/100). The follow-up verified the required fix MF-1 and all four previous recommendations, SF-1 through SF-4.

- **MF-1**: Host precomputation and DataCopyPad replace the primary Path A SetValue loop and remove division and modulo from that branch.
- **SF-1**：Double Buffer → Path A outQueueDstA BUFFER_NUM=2
- **SF-2**: README.md now contains the formula, build guide, API mapping, and limitations.
- **SF-3**: FP32 rtol and atol tightened from 1e-4 to 1e-5.
- **SF-4**: Host precomputation follows DESIGN.md.

The follow-up decision is **PASS**, with 98/100 and no required fixes.
