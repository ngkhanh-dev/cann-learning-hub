# Reference Solution: Vectorizing the Attention Operator

> See the programming exercise in 08.03. In Stage B (o = P × V), replace
> per-element scalar GM reads in the inner k loop with batched DataCopy and vector accumulation,
> then check that msProf reports a substantial increase in `aiv_vec_ratio` from approximately 0.

## 1. Vectorization Approach

Original scalar Stage B:

```cpp
for (uint32_t j = 0; j < dim; ++j) {          // Iterate over the output dimension
    float s = 0.0f;
    for (uint32_t k = 0; k < seqLen; ++k) {   // Inner k loop: two scalar GM reads per element
        s += scoresRow[k] * static_cast<float>(vGlobal.GetValue(k * dim + j));
    }
    oRow[j] = s;
}
```

Key changes:

1. **Interchange the loops**. Iterate over k in the outer loop and handle all 64 elements of the dim vector together.
2. **Preload V into UB**. Copy it in one transfer with `DataCopy(vUb, vGlobal, seqLen * dim)` (64 KB).
   Inside the k loop, copy the row at `vUb[k * dim]` within UB to avoid scalar GM reads.
3. **Multiply a vector by a scalar**. P[k] is the scalar `scoresRow[k]` in UB.
   Use `Muls(vRowF, vRowF, pik, dim)` for the broadcast multiplication and `Add(oRowF, oRowF, vRowF, dim)` for accumulation.
4. **Convert half to float**. Cast each V row to float before multiplying and accumulating.

## 2. Core Implementation

```cpp
// New UB buffers, initialized in Init:
//   AscendC::TBuf<AscendC::TPosition::VECCALC> vUbBuf;      // Full V, [S, D], half
//   AscendC::TBuf<AscendC::TPosition::VECCALC> vRowFBuf;    // One V row, [D], float
//   pipe.InitBuffer(vUbBuf, seqLen * dim * sizeof(half));
//   pipe.InitBuffer(vRowFBuf, dim * sizeof(float));

// Stage B, for each row:
// Preload V into UB once per batch or core
AscendC::DataCopy(vUb, vGlobal, seqLen * dim);      // MTE2
AscendC::SyncAll();

for (uint32_t k = 0; k < seqLen; ++k) {
    AscendC::DataCopy(vRowH, vUb[k * dim], dim);    // UB-to-UB row copy
    AscendC::Cast(vRowF, vRowH, AscendC::RoundMode::CAST_NONE, dim);
    float pik = scoresRow[k];                        // P scalar from the UB array
    AscendC::Muls(vRowF, vRowF, pik, dim);           // Broadcast multiplication
    AscendC::Add(oRowF, oRowF, vRowF, dim);          // Vector accumulation
}
AscendC::SyncAll();
AscendC::Cast(oRowH, oRowF, AscendC::RoundMode::CAST_NONE, dim);
AscendC::SyncAll();
AscendC::DataCopy(oGlobal[row * dim], oRowH, dim);  // MTE3 writeback
```

## 3. Validation

```bash
# 1. Rebuild and install the modified kernel
cd src/attention_op
source $ASCEND_HOME_PATH/set_env.sh
bash scripts/build_ops.sh

# 2. Run the numerical regression and require PASS
source scripts/env_custom_opp.sh
aclnn_runner/build/main_attention_benchmark data 512 64

# 3. Compare aiv_vec_ratio before and after
bash scripts/run_profiling.sh 512 --output prof
python3 -c "
import glob, csv
p = glob.glob('prof/prof_512/OPPROF_*')[-1]
r = next(csv.DictReader(open(f'{p}/PipeUtilization.csv')))
print('aiv_vec_ratio =', r['aiv_vec_ratio'])   # Approximately 0 before vectorization
"
```

## 4. Toolchain Limitations

- The lab toolchain has a compiler defect when **scalar reads and vector instructions share a loop**.
  The 08.02 implementation uses scalar code to avoid it. If the vectorized version produces unexpected results, such as uniform rows,
  check for that combination. Possible experiments include:
  1. Load `pik` from GM with `vGlobal` or `qGlobal.GetValue` to avoid scalar UB reads.
  2. Separate the loops, loading the scalar array before the vector-only loop.
  3. Use a compile-time constant loop bound or template unrolling for the k loop.
- If toolchain constraints prevent the vectorized case from passing, document the observed output and msProf counter differences.
  A report describing the vectorization approach and the confirmed environment limits satisfies the exercise.

## 5. Expected Results

| Metric | Scalar Baseline (08.02) | Expected Vectorized Result |
| -- | -- | -- |
| aiv_vec_ratio | ≈ 0 | Clearly above 0 as the share of vector instructions grows |
| Task Duration | ~85 ms (512) | Lower after removing scalar GM reads |
| Accuracy | PASS (maxAbsErr ≈ 6e-5) | PASS, with possibly larger errors within tolerance |
