# Chapter 12. Fused MoE Operators and Performance Analysis

Design, implement, and measure a **four-in-one fused operator** for the mixture-of-experts (MoE) router path `matmul → softmax → topk → renorm`. The implementation keeps intermediate tensors on chip and reduces four kernel launches to one. Analyze the data structures that make fusion possible, the selection algorithm behind Top-K, and the resulting performance.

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

1. **Determine whether the data support fusion**. Per-tile intermediate tensors must fit in UB and have no cross-core dependencies. This operator needs less than 0.5 KB per row.
2. **Keep intermediates on chip**. Move scores, gate, and topk_scores from GM to UB, eliminating their GM traffic.
3. **Treat Top-K as selection**. Use K passes of maximum selection and masking, O(K·E), instead of an O(E·log E) full sort.
4. **Complete the operator workflow**. Set up the project, implement host tiling and the scalar kernel, build and deploy, call through aclnn, and run all 8 regression cases.
5. **Respect multicore write constraints**. Scalar GM writes use L2 cache with 64-byte lines. Prevent lost writes with contiguous chunks and cache-line-aligned boundaries.
6. **Interpret performance**. Quantify savings from lower memory traffic and fewer launches and compare them with scalar compute throughput limits.

## Why Does This Lab Use Scalar Code?

As in Chapter 8, the baseline uses **scalar GM access, ordinary UB arrays, and contiguous multicore partitioning**:

- It follows the verified API subset in Chapter 2 StackExprOps and Chapter 8 attention_custom. Step 4 of 12.02 describes environment issues with MIX tasks, TQue, reduction instructions, and mixing scalar reads with vector instructions.
- The lab focuses on feasibility, intermediate tensor traffic, Top-K selection, partitioning, and cache line constraints.
- Step 7 of 12.02 measures how fusion changes the memory access pattern while scalar throughput remains a bottleneck.

## Prerequisites

Complete these chapters before starting:

- Chapter 2, Stack-Based Expression Evaluation: implement data structures in ordinary UB arrays and build a scalar operator.
- Chapter 8, Deployment and Performance Analysis: build, package, deploy, and call operators through aclnn, and partition scalar work across cores.

## Quick Start

```bash
# Load the CANN environment
source $ASCEND_HOME_PATH/set_env.sh

# Generate 8 boundary cases with fixed seed=42
python3 tools/gen_test_data.py

# Build the operator package (about 2–3 minutes)
cd src/custom_op && bash build.sh && cd ../..

# Verify all 8 cases
bash tools/run_all.sh

# For case_128_512_16_2, use events and average 100 runs
bash src/custom_op/test/run.sh data/case_128_512_16_2 --bench 100
```

## Chapter Outline

| Notebook | Contents | Status |
| -- | -- | -- |
| [12.01 Introduction](12.01_chapter_intro.ipynb) | Prerequisites, objectives, navigation, and fused data flow | ✅ Verified |
| [12.02 Hands-On Lab](12.02_moe_router_fused_lab.ipynb) | Seven stages: setup, baseline, design, source, deployment, regression, and timing | ✅ Verified |
| [12.03 Chapter Exercise](12.03_chapter_test.ipynb) | Basic, intermediate, and advanced programming exercises plus a quiz | ✅ Verified |

## Directory Structure

```
12_moe_fused/
├── 12.01_chapter_intro.ipynb        # Chapter introduction
├── 12.02_moe_router_fused_lab.ipynb # Hands-on lab
├── 12.03_chapter_test.ipynb         # Chapter exercise and test
├── README.md                       # Chapter overview
├── 910b_guide.md                   # 910B3 platform guide
├── answer/                         # Programming and quiz solutions
├── images/                         # Fused data flow and multicore partition diagrams
├── docs/design.md                  # Operator design document
├── data/                           # Generated with gen_test_data.py and excluded from Git
├── src/custom_op/                  # Operator project (op_host, op_kernel, and test)
└── tools/                          # Reference code, data generation, and regression scripts
```
