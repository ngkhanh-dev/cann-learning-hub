# Chapter 2. Stack-Based Expression Evaluation

This lab implements expression evaluation operators in Ascend C and CANN using last-in, first-out (LIFO) stacks.

## Supported Platforms

| Platform | Processor | SoC Version | Status |
|------|------|----------|------|
| Ascend 910A3 | Ascend910 | ascend910_93 | ✅ Verified |
| Ascend 910B | Ascend910B | ascend910b | ✅ Adapted |
| Ascend 310B | Ascend310B1 | ascend310b | ✅ Adapted |

## Online Lab Environment

The lab was verified in the **CANNLab cloud development environment**:

| Environment | Status | Details |
| -- | -- | -- |
| CANNLab cloud development environment | ✅ Verified | NPU image: `cann_9.0.0_py3.11-A2-arm`. Instance: `1*NPU 910B3 16vCPUs 32GiB`. Python kernel: Python 3.11.15. |

See the [CANNLab Environment Guide](https://gitcode.com/cann/cann-learning-hub/blob/master/docs/CANNLab_env_experience_guide.md) for setup and usage.

## Operators

| Operator | Function | Core Data Structure |
|------|------|------------|
| BracketMatchLite | Check bracket matching | Array-based stack in Local Memory with a top index |
| SuffixEvalLite | Evaluate postfix expressions | Operand stack |
| InfixToPostfixLite | Convert infix to postfix | Operator stack |

## Learning Objectives

1. Implement a LIFO stack on the NPU with a kernel member array and a top index.
2. Map push and pop operations to updates of that index.
3. Relate coordination between two stacks to coordination between multiple queues on an AI accelerator.
4. Trace the GM → kernel → CopyOut data flow.
5. Distribute independent expressions across cores with SPMD.

## Quick Start

```bash
# Load the CANN environment
source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh
# Alternatively: source $ASCEND_HOME_PATH/set_env.sh

# Identify the target chip with npu-smi info
# 910A3: TARGET=ascend910_93
# 910B:  TARGET=ascend910b
# 310B:  TARGET=ascend310b

# Build the operators
cd src/stack_expr_lab
TARGET=ascend910_93 bash scripts/build_ops.sh

# Build the runner and run the benchmark
source scripts/env_custom_opp.sh
bash scripts/build_runner.sh
python3 scripts/gen_data.py
aclnn_runner/build/main_stack_benchmark data
```

## Implementation Notes

### Stack Storage

Declare the stack array as an Ascend C kernel class member. The compiler allocates it in **Local Memory**:

```cpp
class KernelBracketMatchLite {
    // ...
private:
    char ubStack[MAX_STACK_SIZE];  // Stack storage in Local Memory
    uint32_t top = 0;              // Stack top index
};
```

> In CANN 9.0 and later, use `__ubuf__` for pointer casts.
> The compiler places local and member arrays in Local Memory by default.

### Passing Tiling Parameters

Derive the length processed by each core from the input shape in TilingFunc:

```cpp
uint32_t blockDim = 8;
uint32_t blockLength = totalLen / blockDim;
tiling->exprLength = blockLength;  // Each core processes exprLength characters
```

### Generating Multiple Operator Projects

If the JSON defines multiple operators, use `-op` to generate each project separately:

```bash
msopgen gen -i ops.json -c ai_core-ascend910_93 -op BracketMatchLite -m 0
msopgen gen -i ops.json -c ai_core-ascend910_93 -op SuffixEvalLite -m 1
msopgen gen -i ops.json -c ai_core-ascend910_93 -op InfixToPostfixLite -m 1
```

## Directory Structure

```
02_stack_expr_lab/
├── 02.01_chapter_intro.ipynb   # Chapter introduction
├── 02.02_stack_expr_lab.ipynb  # Hands-on lab
├── 02.03_chapter_test.ipynb    # Chapter test
├── 910b_guide.md               # 910B platform guide
├── answer/                    # Reference solutions
├── images/                    # Diagrams
└── src/stack_expr_lab/         # Operator source code
```

> See [910b_guide.md](./910b_guide.md) for CANNLab and 910B setup instructions.
