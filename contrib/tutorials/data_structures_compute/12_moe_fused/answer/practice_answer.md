# Chapter 12 Programming Exercises: Reference Solutions

> These exercises use the 12.02 project in `src/custom_op/`. After each change, run
> `bash tools/run_all.sh` and confirm 8/8 PASS.

## Exercise 1 (Basic). Add a Test Shape

### Change

Add this entry to `CASES` in `tools/gen_test_data.py`:

```python
CASES = [
    ...
    ("case_64_256_8_2", 64, 256, 8, 2),     # New case: N=64
]
```

### Run and Verify

```bash
python3 tools/gen_test_data.py
bash src/custom_op/test/run.sh data/case_64_256_8_2
# Expected: PASS (128/128 idx entries match)
```

### Partitioning

With K=2, `R_align = 64/gcd(4,64) = 16` rows and `blockDim = min(40, 64/16) = 4`.
`rowsPerCore = 16 × ceil(64/(4×16)) = 16`，`blockDim = ceil(64/16) = 4`。

The four cores process 16 rows each. Each core's idx segment occupies 16 × 8 B = 128 B (two full cache lines),
and its wt segment occupies 16 × 4 B = 64 B (one full line). No line is shared across cores.

## Exercise 2 (Intermediate). Keep W_gate in UB

### Stack-Frame Budget

The 910B per-core stack-frame limit is 32 KB, as verified in Chapter 8. The member array
`float wT[kMaxE][kMaxD]` uses `E·D·4B` bytes, giving the following bound for keeping the full array on-chip:

```
E·D·4 ≤ 32768  →  D·E ≤ 8192 elements
```

| Case | D·E | 4B×D·E | Full Array Fits? |
| -- | -- | -- | -- |
| case_16_256_8_2 | 2048 | 8KB | ✅ |
| case_128_512_16_2 | 8192 | 32 KB | ✅ At the limit |
| case_1024_1024_32_4 | 32768 | 128 KB | ❌ Tile the array |
| case_4096_2048_8_2 | 16384 | 64 KB | ❌ Tile the array |

### Tiling Along D

If the weights do not all fit, split W of shape [D, E] into groups of `dBlock` rows.
Each group must satisfy `dBlock·E·4B ≤ 32KB` (for E=32, dBlock ≤ 256). The outer loop is:

```cpp
// Pseudocode: keep one tile along D resident
for (uint32_t d0 = 0; d0 < D; d0 += dBlock) {
    // 1) Load w_gate[d0:d0+dBlock, :] with scalar reads, transposed into wT[e][d_local] in UB
    // 2) For each row, accumulate scores[n][e] += Σ_{d in tile} x[n][d]·wT[e][d-d0]
}
// Preserve partial scores across tiles. For a row-at-a-time implementation,
// store the E partial sums in UB and complete all tiles before advancing to the next row.
```

An outer row loop and inner tile loop reloads all W tiles for each row, limiting reuse. The lab proposes
an outer tile loop and inner row loop, with partial scores staged in UB. One row's E partial sums
fit in `scoresRow` (128 B at E ≤ 32); a tiled implementation must also budget storage for other live rows.

### Validation

```bash
cd src/custom_op && bash build.sh
bash ../../tools/run_all.sh          # Require 8/8 PASS
bash test/run.sh ../../data/case_4096_2048_8_2 --bench 10   # Compare with the baseline
```

Expected: scalar GM reads for W drop from `N·D·E` to `D·E` per core when the weights are reused. L2 and UB reuse
help larger inputs. Reads of x and scalar FMA remain, so the asymptotic computation cost stays the same.

## Exercise 3 (Advanced). Diagnose Lost Writes from Shared Cache Lines

### Reproducing the Incorrect Result in the Lab

1. Temporarily edit `Process()` in `op_kernel/moe_router_fused.cpp`:

```cpp
const uint32_t coreId = static_cast<uint32_t>(GetBlockIdx());
const uint32_t blockDim = static_cast<uint32_t>(GetBlockNum());
for (uint32_t n = coreId; n < N; n += blockDim) {   // Strided partition for the diagnostic exercise
    ...
}
```

Set the host partition in `op_host/moe_router_fused.cpp` to
`blockDim = min(coreNum, N)` and `rowsPerCore = 0` (unused by this kernel loop). Rebuild:

```bash
cd src/custom_op && bash build.sh
```

2. Run three times and dump the results:

```bash
for i in 1 2 3; do
  bash test/run.sh ../../data/case_128_512_16_2 --dump /tmp/repro_$i | grep -E "idx |wt "
done
```

3. Check whether the three runs yield different idx match and wt fail counts (examples: 134/256, 152/256,
   and 118/256). Comparing `--dump` outputs shows whether the affected rows change between runs.

### Cause

For case_128_512_16_2 (K=2), idx contains 128 × 8 B = 1 KB, or 16 cache lines of 64 B each.
With strided partitioning, core c processes rows {c, c+blockDim, ...}. Each line contains 8 rows.
When blockDim ≥ 8, these 8 rows lie on different cores writing into the same cache line.
Concurrent scalar writes across cores have no coherence guarantee for that line, so some updates are lost.
`SetL2CacheHint(CACHE_MODE_DISABLE)` was ineffective on 3510 because the high address bits are masked.
Use aligned contiguous partitions to avoid shared writes.

### Restore the Correct Partitioning

Restore contiguous blocks in `Process()` and `R_align` partitioning on the host (the original 12.02 implementation).
Rebuild and confirm:

```bash
bash ../../tools/run_all.sh    # Confirm 8/8 PASS again
```

### Optional Extension. Vectorization

Replace the scalar dot product with batched `DataCopy` and vector `Mul` and `Add`, following the Chapter 8 exercise.
The known toolchain limitations listed in 12.02 Step 4.2 may prevent a passing run. If so,
record the msProf `aiv_vec_ratio` reading and the observed failure, such as MIX execution or a scalar-read race.
A report describing the vectorization approach and the confirmed toolchain limits satisfies the exercise.
