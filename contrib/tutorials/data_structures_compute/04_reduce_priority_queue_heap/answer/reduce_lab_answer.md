# ReduceLab Exercise Solutions

## Exercise 1. Complete the ReduceSum Data Movement Logic

### Task

Read inputs, compute a local reduction, and write back the result.

### Approach

1. Use `GetBlockIdx()` to determine each core's range, `[start, end)`.
2. Read input elements individually from GM with `GetValue()`.
3. Convert to float for accumulation to avoid FP16 precision loss.
4. Use `SetValue()` to write the partial result to output tensor `y[blockId]`.

### Implementation

Reference files:
```bash
cat answer/reduce_sum_todo_answer.cpp
```

---

## Exercise 2. Implement ReduceMax

### Task

Adapt the ReduceSum implementation to compute a maximum.

### Approach

1. Initialize the local maximum to `-1e30f`, an approximation of negative infinity.
2. Scan the inputs and compare with `if (v > localMax)`.
3. Keep the largest value.
4. Write the maximum to `y[blockId]`.

### Implementation

Reference files:
```bash
cat answer/reduce_max_answer.cpp
```

---

## Exercise 3. Verify the Results

### Task

Run the benchmark and confirm that all three operators report PASS.

### Validation

Compare the outputs after the run:
```bash
cat answer/expected_output.txt
```

The lab passes when the NPU produces the expected outputs for all three operators (3/3 PASS).

---

## Chapter Test Solutions

### Multiple-Choice Questions
1. D (910B has 20+ AI Cores)
2. C (0–19, since 910B has 20+ cores)
3. B (to avoid FP16 precision loss)
4. B (D-cache or UB hardware error 507015)

### Fill-in-the-Blank Questions
5. Consistent
6. int64_t
7. Min-heap

### Short-Answer Questions
8. GM → DataCopy → UB → Compute → DataCopy → GM
9. Some chips restrict writes to the workspace GM region through D-cache. CANN manages the output tensor.
10. custom_ops/json + scripts/build_ops.sh + aclnn_runner/main_xxx_benchmark.cpp
