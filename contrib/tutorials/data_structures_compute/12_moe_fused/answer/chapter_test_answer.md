# Chapter 12 Quiz Solutions and Explanations

## Multiple-Choice Questions

### Question 1. B

Fusion combines a subgraph. In the four-operator sequence, each of the three intermediates, scores [N,E],
gate_scores [N,E], and topk_scores [N,K], is written to and read from GM once. The lab's traffic model
gives 16·N·E + 8·N·K bytes for two-byte elements. Keeping these tensors in UB eliminates those transfers.
Reads of x and W and final output writes are common to both implementations.

### Question 2. B

Perform K rounds of maximum selection and masking. Each round scans E elements, giving O(K·E).
For comparison, the cost of a full sort is independent of K. Top-K needs only the K selected elements.
When E ≤ 32 and K ≤ 8, K maximum-selection passes are simple and sufficiently fast.

### Question 3. B

On 910B, scalar GM stores through SetValue pass through L2 with 64-byte cache lines.
Multiple cores writing to the same line have no write-coherence or atomic read-modify-write guarantee.
A later write may overwrite an earlier update or lose some written bytes, causing nondeterministic output errors.
Use cache-line-aligned contiguous partitions so that each line has exactly one writer.

### Question 4. C

For K=2, 2K=4, gcd(4,64)=4, and R_align = 64/4 = 16 rows.
Sixteen rows of wt occupy 16 × (2 × 2) = 64 B, exactly one cache line.
The same number of rows of idx occupy 16 × (2 × 4) = 128 B, two aligned lines.

### Question 5. B

The vector implementation (Track B) reported that vector Cast did not support BF16↔FP32
("not support bf16 type cast"). The interface switched to FP16 and the test data were regenerated.
The final scalar implementation also uses FP16, consistent with the data, reference, and Chapter 8.
Scalar C++ conversions do not depend on vector Cast and could support BF16 in a separate extension.

## Fill-in-the-Blank Questions

### Question 6. 64

`kernel_utils_constants.h` defines `const uint32_t CACHE_LINE_SIZE = 64;`.

### Question 7. ≤; Cross-core

Fusion is feasible when row-tiled intermediates fit within per-core UB capacity (192 KB) and the partitioned dimension
has no cross-core dependencies. Here, token rows are independent.
Counterexamples include very large E, causing a tile to exceed UB, or softmax with cross-row normalization.

### Question 8. 4; 1

Matmul, softmax, topk, and division are combined into one launch.
For small N, launch and scheduling overhead dominate. Compute accounts for less than 10% of the four-operator path's roughly 0.22–0.31 ms,
so reducing launch count provides the main benefit at small N.
