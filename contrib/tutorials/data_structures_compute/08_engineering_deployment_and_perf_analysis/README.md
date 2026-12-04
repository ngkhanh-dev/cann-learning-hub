# Chapter 8. Deployment and Performance Analysis

Use an attention operator (QKᵀ → scale → softmax → AV) to practice the Ascend C workflow: **generate with msOpGen, implement the host and kernel, build and package, deploy, call through aclnn, profile with msProf, and diagnose with msSanitizer**. Derive and measure the O(S²) scaling of the attention computation.

## Supported Platforms

| Platform | Processor | SoC Version | Status |
|------|------|----------|------|
| Ascend 910B3 | Ascend910B | ascend910b | ✅ Verified |

Verified with CANN 9.0.0 or later on Atlas A2 with 40 AIV cores.

## Online Lab Environment

The lab was verified in the **CANNLab cloud development environment**:

| Environment | Status | Details |
| -- | -- | -- |
| CANNLab cloud development environment | ✅ Verified | NPU image: `cann_9.0.0_py3.11-A2-arm`. Instance: `1*NPU 910B3 16vCPUs 32GiB`. Python kernel: Python 3.11.15. |

See the [CANNLab Environment Guide](https://gitcode.com/cann/cann-learning-hub/blob/master/docs/CANNLab_env_experience_guide.md) for setup and usage.

## Learning Objectives

1. **Generate a project with msOpGen** from the ops.json prototype.
2. **Implement host and kernel logic** with Tiling, InferShape, InferDataType, and a straightforward three-stage attention algorithm.
3. **Build, package, and deploy** with build.sh and a .run installer, then call the operator through aclnn.
4. **Profile with msProf** and interpret op_summary, OpBasicInfo, and PipeUtilization.
5. **Analyze O(S²) scaling** across sequence lengths and compare the theory with FlashAttention.
6. **Use msSanitizer and msDebug** to diagnose errors.

## Why Use Scalar Attention Across Multiple Cores?

The kernel uses **scalar GM accesses and ordinary UB arrays**, distributing rows across 40 cores:

- This matches the verified API subset and avoids combinations that are unreliable in the lab environment, including MIX tasks and long loops combining TQue or UB GetValue operations.
- The scalar results (85, 355, 1386, and 5506 ms) illustrate approximately 4× growth each time sequence length doubles.
- Row partitioning is a separate SPMD exercise: `row = blockIdx; row < S; row += blockDim`. The measured speedup was 38×.

The 08.03 exercise explores Cube Matmul and vectorized softmax.

## Prerequisites

Complete the following before starting:
- Chapters `01`–`07`, covering data layout, memory access, parallel computing, matrix multiplication tiling, stack-based expression evaluation, and operator and profiling fundamentals.
- Ascend C project generation, tiling, and kernel structure, for example through the add_custom template.

## Quick Start

```bash
# Load the CANN environment
source $ASCEND_HOME_PATH/set_env.sh
# Alternatively: source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh

# Build the operator (about 2–3 minutes)
cd src/attention_op
bash scripts/build_ops.sh

# Build the runner, generate test data, and run the benchmark
source scripts/env_custom_opp.sh
bash scripts/build_runner.sh
python3 scripts/gen_data.py 512 1024 2048 4096 --dim 64
aclnn_runner/build/main_attention_benchmark data 512 64

# Collect msProf data
bash scripts/run_profiling.sh 512 --output prof
```

## Chapter Outline

| Notebook | Contents | Status |
| -- | -- | -- |
| [08.01 Introduction](08.01_chapter_intro.ipynb) | Prerequisites, objectives, navigation, and data flow | ✅ Verified |
| [08.02 Hands-On Lab](08.02_attention_operator_lab.ipynb) | Six stages: setup, project creation, implementation, deployment, profiling, and complexity analysis | ✅ Verified |
| [08.03 Chapter Exercise](08.03_chapter_test.ipynb) | Programming exercise and quiz | ✅ Verified |

## Directory Structure

```
08_engineering_deployment_and_perf_analysis/
├── 08.01_chapter_intro.ipynb   # Chapter introduction
├── 08.02_attention_operator_lab.ipynb  # Hands-on lab
├── 08.03_chapter_test.ipynb    # Chapter exercise and test
├── 910b_guide.md               # 910B platform guide
├── answer/                    # Reference solutions
├── images/                    # Data flow, workflow, and O(S²) diagrams
└── src/attention_op/           # Operator project source
    ├── custom_ops/            # ops.json and msOpGen-generated project
    ├── aclnn_runner/          # aclnn benchmark runner
    ├── scripts/               # Build, packaging, deployment, and profiling scripts
    └── data/                  # Test data and PyTorch reference outputs
```

> See [910b_guide.md](./910b_guide.md) for CANNLab and 910B setup instructions.
