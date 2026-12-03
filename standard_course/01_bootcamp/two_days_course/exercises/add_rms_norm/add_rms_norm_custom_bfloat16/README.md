# Custom `AddRmsNorm` Operator

This directory provides a minimal working custom PyTorch `AddRmsNorm` operator (supporting `BFLOAT16` only), demonstrating the complete workflow of developing, registering, and invoking a custom PyTorch operator.

## Functional Description

`RmsNorm` is a normalization operator widely used in Large Language Models (LLMs). Compared with `LayerNorm`, it omits the mean-subtraction step. The `AddRmsNorm` fused operator fuses the preceding element-wise `Add` operator into `RmsNorm` to reduce memory data movement (loads and stores).

- Formula:

  $$
  x_i=x1_{i}+x2_{i}
  $$

  $$
  \operatorname{RmsNorm}(x_i)=\frac{x_i}{\operatorname{Rms}(\mathbf{x})} gamma_i, \quad \text { where } \operatorname{Rms}(\mathbf{x})=\sqrt{\frac{1}{n} \sum_{i=1}^n x_i^2+epsilon}
  $$

## File Structure

```text
add_rms_norm_custom_bfloat16/
├── add_rms_norm_custom.asc        # Device kernel + Host launcher
├── torch_binding.cpp              # torch.library registration
├── CMakeLists.txt                 # Builds libascendc_kernels.so and libascendc_ops.so
└── test_add_rms_norm_custom.py    # Direct invocation test
```

## Parameters

| Parameter | Direction | Data Type | Description |
| --- | --- | --- | --- |
| `x1` / `x2` | Input | `BFLOAT16` | Input tensors for the `Add` operation, corresponding to `x1` / `x2` in the formula. |
| `gamma` | Input | `BFLOAT16` | Scaling factor (weight) for `RmsNorm`, corresponding to `gamma` in the formula. |
| `epsilon` | Input | `FLOAT32` | Small constant added to the denominator for numerical stability, corresponding to `epsilon` in the formula. |

## Return Values

| Name | Data Type | Description |
| --- | --- | --- |
| `y` | `BFLOAT16` | Final normalized output, corresponding to `RmsNorm(x)` in the formula. |
| `rstd` | `FLOAT32` | Reciprocal of the root mean square, corresponding to `1 / Rms(x)` in the formula. |
| `x` | `BFLOAT16` | Result of the `Add` operation, corresponding to `x` in the formula. |

## Build and Run

```bash
cd add_rms_norm_custom_bfloat16
mkdir -p build && cd build
cmake ..
make -j
python3 ../test_add_rms_norm_custom.py
```
