# Operator Accuracy Verification Quick Reference

This guide summarizes the `ops-precision-standard` skill.

---

## Choosing an Accuracy Standard

```
Does the operator generate random numbers?
  ├─ Yes → Random-number generation standard
  └─ No → Does it perform numerical computation?
           ├─ No → Non-computational operator standard
           └─ Yes → Check the input and output data types
                    ├─ All integer → Integer computation standard
                    ├─ Integer ↔ floating-point → Quantized computation standard
                    └─ All floating-point → Floating-point computation standard (most common)
```

---

## Floating-Point Operator Accuracy (Community Standard)

### Scope

**Applicable operators** perform numerical computation in floating point.

**Metrics** are MERE and MARE compared with a data-type-specific threshold.

### Thresholds by Data Type

| Data type | Threshold | Approximate value |
|---------|-----------|------|
| **FLOAT16** | 2^-10 | 0.000977 |
| **BFLOAT16** | 2^-7 | 0.00781 |
| **FLOAT32** | 2^-13 | 0.000122 |
| **HiFLOAT32** | 2^-11 | 0.000488 |
| **FLOAT8 E4M3** | 2^-3 | 0.125 |
| **FLOAT8 E5M2** | 2^-2 | 0.25 |

### Acceptance Criteria

Both conditions must hold.
1. MERE < Threshold
2. MARE < 10 * Threshold

### Error Metrics

**Mean relative error (MERE)**
```
MERE = avg(|actual - golden| / (|golden| + 1e-7))
```

**Maximum relative error (MARE)**
```
MARE = max(|actual - golden| / (|golden| + 1e-7))
```

---

## Accuracy Verification Templates

### C++ Test Code

```cpp
#include <cmath>
#include <vector>
#include <iostream>

template<typename T>
bool compare_result(const std::vector<T>& output, const std::vector<T>& expected, 
                   float rtol = 1e-3, float atol = 1e-3) {
    float mere_sum = 0.0f;
    float mare_max = 0.0f;
    if (output.size() != expected.size()) {
        return false;
    }
    for (size_t i = 0; i < output.size(); i++) {
        float diff = std::abs((float)output[i] - (float)expected[i]);
        float rel_error = diff / (std::abs((float)expected[i]) + 1e-7f);
        mere_sum += rel_error;
        mare_max = std::max(mare_max, rel_error);
    }
    
    float mere = mere_sum / output.size();
    float mare = mare_max;
    
    // Select the threshold for the data type.
    float threshold = 0.000122f;  // FP32
    if constexpr (std::is_same<T, half>::value) {
        threshold = 0.000977f;  // FP16
    }
    
    bool mere_pass = mere < threshold;
    bool mare_pass = mare < 10 * threshold;
    
    if (!mere_pass || !mare_pass) {
        std::cerr << "Accuracy check failed: MERE=" << mere << ", MARE=" << mare
                  << ", threshold=" << threshold << std::endl;
        return false;
    }
    
    return true;
}
```

### Python Verification Script

```python
import numpy as np

def check_precision_threshold(npu_output, golden_output):
    """Check whether the output meets the accuracy criteria."""
    
    # Select the threshold for the data type.
    dtype_thresholds = {
        "float16": 2**-10,      # 0.000977
        "float32": 2**-13,      # 0.000122
        "bfloat16": 2**-7,      # 0.00781
    }
    
    threshold = dtype_thresholds.get(npu_output.dtype.name, 2**-13)
    mare_threshold = 10 * threshold
    
    # Compute the error metrics.
    diff = np.abs(npu_output - golden_output)
    rel_error = diff / (np.abs(golden_output) + 1e-7)
    
    mere = np.mean(rel_error)
    mare = np.max(rel_error)
    
    mere_pass = mere < threshold
    mare_pass = mare < mare_threshold
    is_pass = mere_pass and mare_pass
    
    return {
        'is_pass': is_pass,
        'mere': float(mere),
        'mare': float(mare),
        'threshold': float(threshold),
        'mare_threshold': float(mare_threshold),
        'mere_pass': mere_pass,
        'mare_pass': mare_pass,
    }

# Example usage
npu_output = run_operator_on_npu()
golden_output = run_reference_on_cpu()

result = check_precision_threshold(npu_output, golden_output)
if not result['is_pass']:
    print(f"Accuracy check failed: MERE={result['mere']:.6f}, MARE={result['mare']:.6f}")
```

---

## Special Cases

### Values Near Zero

Values close to zero can magnify relative error.

Use absolute and relative tolerances together.
```python
# Combine absolute and relative tolerances.
tolerance = atol + rtol * np.abs(golden_output)
is_pass = np.all(diff < tolerance)
```

### Handling Infinities and NaNs

```python
# Check for infinities and NaNs.
if np.any(np.isinf(npu_output)) or np.any(np.isnan(npu_output)):
    print("Output contains infinities or NaNs")
    is_pass = False

# Check that infinities and NaNs occur at corresponding positions.
inf_match = np.equal(np.isinf(npu_output), np.isinf(golden_output))
nan_match = np.equal(np.isnan(npu_output), np.isnan(golden_output))
if not (np.all(inf_match) and np.all(nan_match)):
    print("Infinity or NaN positions do not match")
    is_pass = False
```

### FP16 Rounding Error

The lower precision of FP16 makes accumulated rounding error more likely.

Consider these approaches.
- Use FP32 for intermediate kernel computations.
- Use a looser tolerance for FP16 where the applicable specification allows it.

---

## Integer Operator Accuracy

### Scope

Operators with integer inputs and outputs, such as integer arithmetic and bitwise operations.

### Acceptance Criteria

**Exact match**. Every output value must equal the reference.

```python
is_pass = np.array_equal(npu_output, golden_output)
```

---

## Non-Computational Operator Accuracy

### Scope

Operators that perform no numerical computation, such as Reshape, Transpose, Concat, and Split.

### Acceptance Criteria

**Exact match**. Every output value must equal the reference.

```python
is_pass = np.array_equal(npu_output, golden_output)
```

---

## Test Case Design

### Shape Coverage

- Small shapes: [2, 3], [4, 5, 6]
- Medium shapes: [32, 64], [16, 32, 64]
- Large shapes: [1024, 1024], [256, 512, 512]
- Boundary shapes: [1], [1, 1, 1]

### Data Type Coverage

- FP32 (default)
- FP16 (common)
- BF16 (optional)
- INT32 (where applicable)

### Value Coverage

- Typical values: generate at random
- Boundary values: 0, 1, -1, maximum, and minimum
- Special values: infinities, NaNs, and values close to zero

### Attribute Coverage

- Different axis values
- Attribute combinations such as `exclusive` and `reverse`
- Boundary attribute values

---

## Checklists

### Accuracy Verification

- [ ] Identify the operator category: floating-point, integer, or non-computational.
- [ ] Select the applicable accuracy standard.
- [ ] Implement a golden reference.
- [ ] Design tests for shapes, data types, values, and attributes.
- [ ] Run the tests and collect results.
- [ ] Diagnose failing cases.
- [ ] Verify that all cases pass.

### Test Report

- Total test cases
- Counts of passed and failed cases
- Details for failing cases, including shape, dtype, and error values
- Performance data (optional)
