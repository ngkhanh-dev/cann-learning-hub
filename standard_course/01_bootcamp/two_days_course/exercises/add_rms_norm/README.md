# Overview

This directory provides a minimal working custom PyTorch `AddRmsNorm` operator and walks through the complete workflow for integrating it into the Qwen3-1.7B model under `tutorials/llm_inference/qwen3_1.7B`.

## Step 1: Develop the `AddRmsNorm` Operator

Refer to the `add_rms_norm_custom_bfloat16` subdirectory under the current directory for the operator source code.

For functional specifications and verification instructions, see `add_rms_norm_custom_bfloat16/README.md`.

After completing development, be sure to follow the build and run instructions in `add_rms_norm_custom_bfloat16/README.md` to confirm that `libascendc_ops.so` is generated successfully and the single-operator unit test passes.

## Step 2: Enable `AddRmsNorm` Optimization in the Model

Modify the Qwen model configuration files:

- `tutorials/llm_inference/qwen3_1.7B/src/inference_scripts/recipe_qwen3_1_7b/models/qwen/config/qwen3_1_7b_1tp.yaml`
- `tutorials/llm_inference/qwen3_1.7B/src/inference_scripts/recipe_qwen3_1_7b/models/qwen/config/qwen3_1_7b_1tp_profile.yaml`

Set both `enable_npu_rmsnorm` and `enable_add_rmsnorm` to `True` in both files so the optimization takes effect.

## Step 3: Replace the Native `AddRmsNorm` Operator with the Custom Operator in Qwen Accuracy Verification

Modify the file:

`tutorials/llm_inference/qwen3_1.7B/src/qwen3_npu_adaptation.py`

Changes (all inside the `run_add_rmsnorm_precision_check` function):

1. Load the custom operator library.
Locate the `import torch_npu` statement and add the following line immediately after it (replace `\<path\>` with the actual path to `libascendc_ops.so`):

```python
torch.ops.load_library("\<path\>/libascendc_ops.so")
```

2. Locate the `dtype_map` definition and remove the `float16` and `float32` entries (the custom `AddRmsNorm` operator in this example only implements `bfloat16`).

3. Replace the operator call under test.

Locate the following line:

```python
opt_norm, _, opt_sum = torch_npu.npu_add_rms_norm(residual, hidden_states, weight, epsilon)
```

Replace it with:

```python
opt_norm, _, opt_sum = torch.ops.ascendc_ops.ascendc_add_rms_norm_custom(residual, hidden_states, weight, epsilon)
```

## Step 4: Replace the Native `AddRmsNorm` Operator with the Custom Operator in Qwen Inference

Modify the file:

`tutorials/llm_inference/qwen3_1.7B/src/inference_scripts/recipe_qwen3_1_7b/models/qwen/models/modeling_qwen.py`

1. Load the custom operator library.

Locate the `import torch_npu` statement and add the following line immediately after it (replace `\<path\>` with the actual path to `libascendc_ops.so`):

```python
torch.ops.load_library("\<path\>/libascendc_ops.so")
```

2. Replace the `AddRmsNorm` operator call.

Locate the following line:

```python
y, _, x = torch_npu.npu_add_rms_norm(residual, hidden_states, self.weight, self.variance_epsilon)
```

Replace it with:

```python
y, _, x = torch.ops.ascendc_ops.ascendc_add_rms_norm_custom(residual, hidden_states, self.weight, self.variance_epsilon)
```

## Step 5: Accuracy Verification and Inference Script After Operator Replacement

Copy `op_custom_test.py` from this directory to `tutorials/llm_inference/qwen3_1.7B/op_custom_test.py` and run it.

**Notes**

Before running this script, ensure the following prerequisites are met:

1. Complete the foundational tutorial under `tutorials/llm_inference/qwen3_1.7B/` and verify that the baseline model runs properly.

2. Ensure the custom operator has been compiled and verified, and that `libascendc_ops.so` is accessible.
