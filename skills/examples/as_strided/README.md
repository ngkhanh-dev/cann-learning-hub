# Developing an Ascend C Operator on CANNJudge with CANNBot: as_strided

> A practice report from the CANNJudge public problem set, based on a Season 2 CANN Operator Challenge problem.

## 1. Background

The CANNJudge public problem set includes problems from past CANN Operator Challenges. I selected the apparently simple **as_strided** operator, which defines a strided view.

Mathematical definition:

$$\text{output}[i_0, i_1, \ldots, i_{n-1}] = \text{input}[\text{storage\_offset} + \sum_{j} i_j \times \text{stride}_j]$$

The operator supports float16, float32, and int32, arbitrary shapes of rank 1 through 4, and positive, negative, or zero strides.

At first it looked like a straightforward indexed gather. In Ascend C, it also involves UB capacity, Gather byte offsets, host precomputation, incremental indexing, and namespace compatibility. The CANNBot design walkthrough exposed a blocking issue before implementation. The final submission passed all five cases with `precision=1.0`.

## 2. Tools and Workflow: CANNBot and Cloud Development

### 2.1 Open the Cloud Development Environment

1. Open [cann-learning-hub](https://www.gitcode.com/cann/cann-learning-hub) and sign in to GitCode.
2. Select **Cloud Development** to open the online development environment.

![GitCode repository page](experience-report/image.png)

3. Run these commands in the terminal:

```bash
git clone https://gitcode.com/cann/cann-learning-hub.git
cd cann-learning-hub
opencode
```

![Cloud development terminal](experience-report/image-1.png)

### 2.2 Automated Login with RSA

For the RSA workflow used in this report, CANNBot signs in to CANNJudge to download and submit projects. Provide RSA ciphertext and keep the plaintext password out of chat.

The server generates a key pair and retains the private key. On your computer, encrypt your password with the public key and pass the ciphertext to CANNBot. CANNBot decrypts it in memory to call the login API. With this workflow the plaintext stays out of chat, logs, and files.

**Step 1. Generate the key pair in the cloud terminal.**

```bash
cd skills/cannjudge-submit
python3 generate_key.py
```

The script creates two files.
- `private.pem` is the private key. Keep it on the cloud development server.
- `public.pem` is the public key. Download it to your computer.

**Step 2. Download the public key and encryption script.**

In the cloud file browser, right-click each file and select **Download**.
- `skills/cannjudge-submit/public.pem` is the public key.
- `skills/cannjudge-submit/encrypt_password.py` is the encryption script.

**Step 3. Encrypt the password on your computer.**

```bash
pip install pycryptodome
python3 encrypt_password.py --public-key public.pem
```

Enter your CANNJudge password at the script's prompt. Give CANNBot the resulting RSA ciphertext. You can reuse it while the key pair and password remain the same.

### 2.3 Start Operator Development from a Prompt

Enter this prompt in opencode:

```
Implement the as_strided operator for https://cannjudge.cn/public/s2/asstrided
```

CANNBot recognizes the problem URL and runs the following workflow.

1. **Collect login details**. In the RSA workflow, CANNBot asks for an email address and ciphertext.
2. **Download the project**. Fetch the as_strided starter project from CANNJudge.
3. **Check the environment**. Verify the CANN installation, compiler, and NPU.
4. **Design the architecture**. The Architect analyzes requirements, verifies APIs, and writes DESIGN.md and PLAN.md.
5. **Walk through the design**. The Developer examines the implementation details and identifies nine issues.
6. **Implement the operator**. The Developer writes the complete code.
7. **Review the code**. The Reviewer assesses the implementation independently and scores it out of 100.
8. **Address review findings**. Fix the issues identified during review.
9. **Profile the NPU**. Collect performance data.
10. **Submit to CANNJudge**. Upload four source files and poll for the evaluation result.

![Complete CANNBot workflow](experience-report/image-3.png)

## 3. Design: Two Execution Paths

### 3.1 Operator Characteristics

The operator gathers each output element from a potentially noncontiguous position in the input tensor. Three constraints shape the design.

- **Negative and zero strides**. A negative stride traverses source indices in descending order. A zero stride maps multiple output elements to the same source.
- **Dynamic indexing cost**. The device implementation has constraints on scalar floating-point and integer conversions, and integer division and modulo are expensive inside `__aicore__`.
- **Limited UB capacity**. Ascend 910B has 192 KiB of UB. Large inputs cannot be staged in full.

### 3.2 Execution Path Selection

| Path | Condition | Implementation | Performance |
|------|------|------|------|
| **Path A** | The entire input fits in the UB budget | Full-input DataCopyPad → Gather → DataCopyPad writeback | One large input DMA followed by one Gather per tile |
| **Path B** | The input exceeds the UB budget | Read individual elements from GM with DataCopyPad | Slower fallback |

The path is selected as follows.

```
Path A: inputBytesAligned + offsetTileBytes + outputTileBytes × 2 ≤ UBBudget (192KB - 8KB)
Path B: otherwise
```

### 3.3 Precompute the Offset Table on the Host

Recovering multidimensional indices for each element would require costly scalar division and modulo in the device kernel. The report attributes this cost to software emulation.

Precompute one source index per output element on the host. Append the table to the tiling binary with `GetRawTilingData()->Append()`, then load it into UB with DataCopyPad in the kernel.

```cpp
// Precompute the table once on the host.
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
    offsetTable[f] = (uint32_t)srcIdx * dtype_size;  // byte offset for Gather
}
// Append the table to the tiling data.
rawTiling->Append(offsetTable.data(), totalOutputElements);
```

This removes scalar SetValue calls and division and modulo from the precomputed Path A branch.

## 4. Design Walkthrough

Before implementation, the CANNBot Developer reviewed the Architect's design and found nine issues, including one blocker.

### Blocking Issue: Incorrect UB Capacity

**Initial design**: `constexpr uint32_t UB_SIZE = 253952; // 248KB`

**Review finding**: CANN 9.0.0's `kernel_utils_constants.h` specifies **192 KiB (196608 bytes)** for Ascend 910B (DAV_2201).

```cpp
// __NPU_ARCH__ == 2201 (Ascend 910B series)
const uint32_t TOTAL_UB_SIZE = 192 * 1024;  // 196608 bytes
```

A 248 KiB buffer plan would exceed UB during `InitBuffer` and could cause a runtime failure. The design's usable budget for Path A falls from 245760 bytes to 188416 bytes, reducing the input size it can stage in full.

**Correction**: Change `UB_SIZE` from 253952 to 196608 and `ubBudget` from 245760 to 188416.

> Confirm the target architecture's UB capacity in `kernel_utils_constants.h`. The report records 248 KiB for A5 and 192 KiB for A3, with `GetUBSizeInBytes()` unavailable for the target.

### Other Findings

| # | Issue | Architect's response |
|---|------|---------------|
| 2 | Scalar SetValue slows offset-table generation | ✅ Precompute on the host and transfer with DataCopyPad |
| 3 | Negative strides can produce out-of-bounds Gather offsets | ✅ Clamp indices defensively |
| 4 | Shared TilingData cannot store different values per core | ✅ Compute them in the kernel with GetBlockIdx() |
| 5 | The design lacked double buffering | ⚠️ Enable it for Path A |
| 6 | Path B uses scalar GetValue and SetValue | ⚠️ Document the fallback |

The review let the team correct the UB allocation on paper before encountering and diagnosing a runtime buffer failure.

![Submission and revision history](experience-report/image-4.png)

## 5. Code Review

### Initial Review: FAIL (75/100)

| Criterion | Maximum | Score | Finding |
|------|------|------|---------|
| Build verification | 10 | 10 | ✅ |
| Architectural conformance | 15 | 15 | ✅ |
| Coding practices | 15 | 10 | ⚠️ Offset generation uses a SetValue loop |
| Performance | 20 | 13 | ⚠️ Missing double buffering and scalar division and modulo |
| Test coverage | 15 | 15 | ✅ |
| Numerical accuracy | 10 | 10 | ✅ |
| Documentation | 15 | 2 | ❌ Incomplete README.md |

The required fix was to replace the Path A loop that built the Gather offset table with SetValue.

### Follow-Up Review: PASS (98/100)

The revision addressed the findings as follows.

| Finding | Change | Result |
|--------|------|------|
| MF-1 | Precompute offsets on the host, append them to tiling data, and load with DataCopyPad | ✅ Removes SetValue and division and modulo from the primary branch |
| SF-1 | Set BUFFER_NUM=2 for Path A outQueueDstA | ✅ Enables double buffering |
| SF-2 | Complete README.md | ✅ |
| SF-3 | Tighten FP32 tolerance from 1e-4 to 1e-5 | ✅ |
| SF-4 | Implement host precomputation as specified in DESIGN.md | ✅ |

After the fixes, the review classified each branch as follows.

| Branch | SetValue/GetValue | Division/modulo | Assessment |
|---------|-------------------|---------|------|
| Primary Path A | None | None | ✅ Vectorized data path |
| Path A fallback | SetValue when the offset table exceeds tiling capacity | None | ⚠️ Capacity fallback |
| Path B | GetValue and SetValue | None | ⚠️ Documented fallback |

## 6. CANNJudge Submission

### 6.1 First Submission: Compile Error

The first submission failed to compile. The CANNJudge environment used CANN 8.5, where Ascend C types needed the `AscendC::` namespace. The local CANN 9.0 environment already made the names available without qualification.

**Fix**: Add `using namespace AscendC;` at the top of `as_strided.cpp`.

> This resolved the namespace error in the CANN 8.5 evaluator while retaining local CANN 9.0 compatibility.

### 6.2 Second Submission: 5/5 Cases Passed

| Case | Status | precision | Time | best_time | Ratio |
|------|------|-----------|------|-----------|------|
| Case 1 | ✅ Pass | 1.0 | 4.64ms | 3.86ms | 1.20x |
| Case 2 | ✅ Pass | 1.0 | 7.08ms | 7.08ms | **1.00x (matched best)** |
| Case 3 | ✅ Pass | 1.0 | 91.42ms | 83.70ms | 1.09x |
| Case 4 | ✅ Pass | 1.0 | 5.30ms | 5.08ms | 1.04x |
| Case 5 | ✅ Pass | 1.0 | 51.30ms | 51.30ms | **1.00x (matched best)** |

All five cases passed with `precision=1.0`, and two matched the recorded best time.

![Final evaluation result](experience-report/image-5.png)

![Per-case evaluation details](experience-report/image-6.png)

### 6.3 Performance and Optimization Opportunities

The remaining cases were slower than the recorded best times.

| Case | Time | best_time | Ratio | Analysis |
|------|------|-----------|------|------|
| Case 1 | 4.64ms | 3.86ms | 1.20x | Small input, with launch overhead accounting for a large share |
| Case 2 | 7.08ms | 7.08ms | **1.00x** | Matched best |
| Case 3 | 91.42ms | 83.70ms | 1.09x | May have used Path B, a candidate for optimization |
| Case 4 | 5.30ms | 5.08ms | 1.04x | Close to best |
| Case 5 | 51.30ms | 51.30ms | **1.00x** | Matched best |

> Screenshot reference: the CANNJudge as_strided result page (https://cannjudge.cn/public/s2/asstrided) shows the five passing cases and their reported timings.

## 7. NPU Profiling

### 7.1 Key Metrics

| Metric | Value | Assessment |
|------|------|------|
| Task Duration (avg) | 12.92 us | ✅ |
| Block Dim | 40 | ✅ All cores active |
| Dominant pipeline | MTE2 (60.8%) | ✅ Consistent with a gather-like workload |
| aiv_vec_ratio | 2.8% | ✅ Low vector utilization for this workload |
| aiv_scalar_ratio | 31.5% | ⚠️ Address computation overhead |
| icache_miss_rate | 0.0% | ✅ No measured instruction-cache misses |

### 7.2 Scaling

| Configuration | Input | Output | Latency |
|------|------|------|------|
| Small | 1K | 100 | 43.37 us |
| Medium | 10K | 1K | 42.97 us |
| Large | 50K | 10K | 43.01 us |
| XL | 100K | 20K | 43.28 us |
| XXL | 500K | 100K | 78.36 us |

Latency remains near 43 us from Small through XL, which suggests launch overhead dominates. Latency rises with data size at XXL.

> Screenshot reference: as_strided task duration and pipeline utilization in msprof.

## 8. Issues Encountered

| # | Issue | Stage | Takeaway | Severity |
|---|---|------|--------|---------|
| 1 | CANNJudge starter project | Setup | Download the platform's template so the project conforms to the evaluator's build environment. | 🔴 |
| 2 | Namespace differences between CANN 8.5 and 9.0 | First submission | Add `using namespace AscendC;` to make the kernel compile in the evaluator environment used here. | 🔴 |
| 3 | UB capacity varies by architecture | Design | Ascend 910B has 192 KiB of UB. The target does not support `GetUBSizeInBytes()`. | 🔴 |
| 4 | Scalar GetValue and SetValue have low throughput | Code review | Prefer vector APIs for bulk work. | 🟡 |
| 5 | Scalar division and modulo are expensive in `__aicore__` | Design | Move repeated index arithmetic to the host. | 🟡 |
| 6 | TilingData is shared across cores | Design walkthrough | Compute per-core values using GetBlockIdx(). | 🟡 |
| 7 | TilingFunc cannot populate workspace directly | Design | CANN 9.0 lacked GetWorkspaceData in the environment used here. Append the data to the tiling payload. | 🟡 |
| 8 | DataCopyPad handles unaligned transfers | Implementation | Use a common transfer path for aligned and unaligned inputs. | 🟢 |
| 9 | Gather uses byte offsets | Implementation | Multiply each host-computed index by sizeof(T). | 🟢 |
| 10 | Negative strides can lead to invalid source indices | Design walkthrough | Guard the indices before the Gather can trigger a device fault. | 🟡 |
| 11 | Double buffering requires separate queues by path | Code review | Configure BUFFER_NUM independently for each path's TQue. | 🟢 |
| 12 | A design walkthrough surfaces issues early | Workflow | The walkthrough found nine issues, including one blocker, before implementation. | ✅ |

Troubleshooting took about 6.5 hours for erf and about 2 hours for as_strided. The report attributes at least four hours of avoided rework to the design walkthrough.

## 9. Architecture

### 9.1 Path A Data Flow

```
Host precomputation: compute srcIdx for each output and clamp it to [0, N-1],
                     then generate byte offsets and append them to the tiling data.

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

### 9.2 Path A Buffer Plan

| Buffer | Purpose | TPosition | Double buffering |
|--------|------|-----------|---------------|
| inQueueSrc | Complete input | VECIN | No |
| tmpQueueOffset | Gather offset table | VECCALC | No |
| outQueueDstA | Output tile | VECOUT | **Yes** |

### 9.3 TilingData Layout

```cpp
struct AsStridedTilingData {
    uint32_t totalOutputElements;   // Total output elements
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
// The appended offset table follows as an array of uint32_t values.
```

### 9.4 Incremental Indexing Fallback

If the table exceeds the tiling data capacity, the kernel walks the multidimensional indices with a mixed-radix counter. Each increment uses additions, subtractions, and comparisons.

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
    // Defensive clamp
    if (curSrcIdx < 0 || (uint32_t)curSrcIdx >= inputTotalElements) {
        curSrcIdx = 0;
    }
}
```

## 10. CANNBot Workflow Retrospective

### 10.1 Seven-Step Workflow

```
Step 1: Environment check → all checks passed
Step 2: Design (Architect) → DESIGN.md and PLAN.md
Step 2.5: Design walkthrough (Developer and Architect) → WALKTHROUGH.md, nine findings
Step 3: Implementation (Developer) → build and tests passed
Step 4: Review (Reviewer) → FAIL (75/100)
Step 5: One revision round → PASS (98/100)
Step 6: Performance acceptance → criteria met
Step 7: CANNJudge submission → 5/5 cases passed
```

### 10.2 Roles

| Role | Responsibility | Contribution |
|-------|------|---------|
| **Architect** | Analyze requirements, verify APIs, design the architecture | Proposed two paths and host precomputation, then accepted six changes during the walkthrough |
| **Developer** | Implement, build, and test | Found nine issues, including one blocker, and implemented the operator and fixes |
| **Reviewer** | Independently review and score out of 100 | Initial FAIL (75/100), follow-up PASS (98/100) |

### 10.3 Estimated Rework Avoided

| Finding | Without walkthrough (estimate) | With walkthrough (observed) | Estimated time saved |
|------|---------------|---------------|------|
| Incorrect UB capacity | Diagnose a runtime failure (~3h) | Found during design (~0h of rework) | **3h** |
| Scalar SetValue pattern | Fix after code review (~1h) | Found during design (~0h of rework) | **1h** |
| Incorrect shared TilingData layout | Diagnose multicore outputs (~2h) | Found during design (~0h of rework) | **2h** |
| **Total** | - | - | **~6h** |

## 11. Lessons for Future Operators

### Before Implementation

1. **Download the CANNJudge starter project** so the source layout and build system match the evaluator.
2. **Verify UB capacity** for the target. `GetUBSizeInBytes()` is unavailable on some architectures.
3. **Walk through the design** from the implementation perspective to catch missing details before coding.

### During Implementation

4. **Precompute indices on the host** to remove repeated division, modulo, and scalar SetValue calls from the primary kernel path.
5. **Compute byte offsets for Gather** by multiplying the index by sizeof(T).
6. **Guard invalid indices** before a signed stride can produce an out-of-bounds device access.
7. **Compute per-core values with GetBlockIdx()**. Keep shared data in TilingData.
8. **Configure double buffering on separate TQue instances** when execution paths need different BUFFER_NUM settings.

### Before Submission

9. **Check namespace compatibility**. Explicit `using namespace AscendC;` resolved the evaluator's CANN 8.5 compile error in this exercise.
10. **Check the first evaluation case**. The evaluator used here skipped subsequent cases when the first failed.

### Tooling

11. A CANNBot prompt starts the design, walkthrough, implementation, review, and submission workflow.
12. GitCode Cloud Development includes the CANN toolchain for the workflow shown here.
13. RSA login keeps plaintext out of chat when you provide the encrypted password.

## 12. Comparison with erf Development

| Criterion | erf (preliminary round) | as_strided (Season 2) |
|------|------------|-----------------|
| Troubleshooting time | ~6.5 hours | ~2 hours |
| Submissions | 4 | 2 (one compile error and one pass) |
| First result | Wrong Answer (precision=0.1875) | Compile Error |
| Final result | 15/15 PASS | 5/5 PASS |
| Review timing | No design walkthrough, with issues found after implementation | Walkthrough caught a blocker before implementation |
| Main lessons | Accuracy, alignment, and synchronization | UB capacity, host precomputation, and namespace compatibility |

The report attributes the difference in troubleshooting time to the design walkthrough and earlier review.

## 13. Further Performance Tuning

The functionality passed all five evaluation cases with `precision=1.0`. Case 3 took 91.42 ms against a best time of 83.70 ms and may have used the Path B fallback.

Guiding further performance work requires understanding the following.

- How tiling affects core utilization and UB access efficiency.
- How the Cube and Vector pipelines work together.
- How double and triple buffering support prefetch.
- How L0A, L0B, and L0C capacity affects buffer allocation.

The first five chapters of the Ascend C operator development tutorial in [cann-learning-hub](https://www.gitcode.com/cann/cann-learning-hub) cover these topics.

| Chapter | Topic | Relevance to Performance |
|------|------|-----------------|
| 1 | Ascend C programming model and hardware architecture | Understand the Cube, Vector, and Scalar pipelines on the AI Core |
| 2 | Data transfer and buffer management | Learn UB, L1, and L0 capacity and alignment constraints |
| 3 | Vector computation APIs | Understand pipeline behavior and performance characteristics |
| 4 | Tiling design | Partition across cores and UB tiles, and handle execution branches |
| 5 | Pipeline overlap and double buffering | Overlap MTE2, Vector, and MTE3 work and prefetch data |

For this implementation, the report identifies three possible areas to investigate.

1. **Case 3 and the Path B fallback**. If the full input does not fit in UB, test transferring it in larger batches.
2. **Scalar utilization of 31.5%**. Investigate whether coarser tiles reduce address calculation overhead.
3. **Regular stride patterns**. Use larger sequential reads when the access pattern permits them.

## 14. Conclusion

The design walkthrough uncovered incorrect UB capacity, per-core fields in shared TilingData, and an inefficient SetValue loop before implementation. The report estimates roughly six hours of avoided rework across those findings.

The Architect proposed the design, the Developer reviewed its feasibility and implemented it, and the Reviewer assessed the result independently. A single walkthrough round used documented API behavior to resolve the Developer's findings.

Compared with the repeated debugging iterations for erf, the as_strided walkthrough moved several failures earlier in the process.

The passing submission provides a working baseline for applying the first five chapters of [cann-learning-hub](https://www.gitcode.com/cann/cann-learning-hub) to further performance work.

See the [as_strided tutorial](docs/TUTORIAL.md) and [operator documentation](as_strided.md) for the design, walkthrough, review, and source code.

---

*This report is based on the as_strided practice exercise in the CANNJudge public problem set, originally from the Season 2 CANN Operator Challenge. The tutorial and source are in `skills/examples/as_strided/` in [cann-learning-hub](https://www.gitcode.com/cann/cann-learning-hub).*
