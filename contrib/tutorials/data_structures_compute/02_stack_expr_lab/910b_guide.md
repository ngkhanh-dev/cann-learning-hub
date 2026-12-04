# Stack-Based Expression Evaluation Lab: Platform Guide

## Requirements

| Component | Requirement |
|------|------|
| Processor | Huawei Ascend 910A3, 910B, or 310B |
| CANN SDK | 9.0.0+ (ascend-toolkit) |
| Python | 3.11 or later with NumPy |
| Build tools | CMake and GCC |

## Identify the Target Platform

```bash
# Check the NPU model
npu-smi info

# Verify the CANN environment
source $ASCEND_HOME_PATH/set_env.sh
```

Use the output of `npu-smi info` to select the TARGET value:

| NPU Model | TARGET Value | SoC Version |
|----------|-----------|----------|
| Ascend910 (A3) | `ascend910_93` | ascend910_93 |
| Ascend910B | `ascend910b` | ascend910b |
| Ascend310B1 | `ascend310b` | ascend310b |

## Running the Lab

```bash
# 1. Load the CANN environment
source $ASCEND_HOME_PATH/set_env.sh

# 2. Enter the lab directory
cd src/stack_expr_lab

# 3. Build the operators with TARGET set for the current platform
TARGET=ascend910_93 bash scripts/build_ops.sh

# 4. Set the custom OPP path and configure LD_LIBRARY_PATH automatically
source scripts/env_custom_opp.sh

# 5. Build the runner
bash scripts/build_runner.sh

# 6. Generate the test data
python3 scripts/gen_data.py

# 7. Run the benchmark
aclnn_runner/build/main_stack_benchmark data
```

## Expected Output

```
=== Stack Expression Evaluation Lab Benchmark ===
BLOCK_DIM=8 EXPR_LEN=128 TOKEN_LEN=64

[BracketMatch] time=0.0076 ms
  expr[0]: result=0 ref=0 OK
  expr[1]: result=0 ref=0 OK
  expr[2]: result=0 ref=0 OK
  expr[3]: result=2 ref=2 OK
  expr[4]: result=1 ref=1 OK
  expr[5]: result=3 ref=3 OK
  expr[6]: result=0 ref=0 OK
  expr[7]: result=0 ref=0 OK
  PASS

[SuffixEval]   time=0.0074 ms
  expr[0]: result=11.0000 ref=11.0000 err=0.0000 OK
  expr[1]: result=8.0000 ref=8.0000 err=0.0000 OK
  expr[2]: result=5.0000 ref=5.0000 err=0.0000 OK
  expr[3]: result=14.0000 ref=14.0000 err=0.0000 OK
  expr[4]: result=12.0000 ref=12.0000 err=0.0000 OK
  expr[5]: result=9.0000 ref=9.0000 err=0.0000 OK
  expr[6]: result=30.0000 ref=30.0000 err=0.0000 OK
  expr[7]: result=40.0000 ref=40.0000 err=0.0000 OK
  PASS

[InfixToPostfix] time=0.0080 ms
  expr[0]: abc*+ OK
  expr[1]: ab+c* OK
  expr[2]: abc+* OK
  expr[3]: 42*7+82/- OK
  expr[4]: ab+ OK
  expr[5]: a OK
  expr[6]: ab*cd*+ OK
  expr[7]: ab+cd-* OK
  PASS

=== Result: 3/3 PASS ===
```

## Platform Differences

| Item | 310B | 910A3 | 910B |
|------|------|-------|------|
| AI Core count | 8 | 8+ | 20+ |
| BLOCK_DIM | 8 | 8 | 20 |
| UB capacity | ~256 KB per core | ~512 KB per core | ~512 KB per core |
| TARGET value | ascend310b | ascend910_93 | ascend910b |

## Troubleshooting

### 1. `Get regInfo failed, socVersion does not support opType`

**Cause**: TARGET does not match the actual NPU SoC.

**Resolution**: Confirm the model with `npu-smi info`, set the matching TARGET, and rebuild the operators.

### 2. `array is only valid for Local Memory, not allowed to have __ubuf__`

**Cause**: CANN 9.0 and later restrict `__ubuf__` to pointer usage, so array declarations with this qualifier fail.

**Resolution**: Declare each stack array as a regular kernel class member without `__ubuf__`. The compiler allocates it in Local Memory.

### 3. `TilingContext has no member named GetAttrValue`

**Cause**: In CANN 9.0, `gert::TilingContext` has no `GetAttrValue` API.

**Resolution**: Derive the parameters from the input shape in TilingFunc (`blockLength = totalLen / blockDim`).

## Implementation Notes

1. All three operators process individual characters or tokens and use the AI Core Scalar unit.
2. The compiler allocates stack arrays declared as kernel class members in Local Memory.
3. Each core evaluates one expression independently using SPMD, with no inter-core communication.
4. Stack depth is limited to MAX_STACK_SIZE (256), which is sufficient for these examples.
