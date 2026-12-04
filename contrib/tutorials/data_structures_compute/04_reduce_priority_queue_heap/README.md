# Chapter 4. Reduction Operators and Heap-Based Priority Queues

This Ascend C and CANN lab implements Reduce and TopK operators using tree reductions and min-heap priority queues.

## Supported Platforms

| Platform | Processor | Status |
|------|------|------|
| Ascend 310B | Ascend310B1 | ✅ Verified |
| Ascend 910B | Ascend910B | ✅ Verified |
| Ascend A2/A3 | Atlas inference cards | ✅ Adapted |

## Operators

| Operator | Purpose | Core Data Structure |
|------|------|------------|
| ReduceSumLite | Sum reduction | Tree reduction with an accumulator |
| ReduceMaxLite | Maximum reduction | Tree reduction with comparisons |
| TopKReduceLite | Top-K selection | Min-heap |

## Learning Objectives

1. Represent trees with parent, left, and right arrays.
2. Convert recursive reductions to iterative ones.
3. Trace data through GM, UB, Compute, and CopyOut.
4. Partition work across cores and implement hierarchical reduction using platform-specific core counts.
5. Use heaps for top-K selection.

## Quick Start

```bash
# Load the CANN environment using the actual installation path
source /home/developer/Ascend/cann-9.0.0/set_env.sh
# Alternatively
source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh

# Build the operators (910B by default, TARGET=ascend310b for 310B)
cd src/reduce_lab
TARGET=ascend910b bash scripts/build_ops.sh  # 910B
# Alternatively
TARGET=ascend310b bash scripts/build_ops.sh  # 310B

# Deploy to the lab-specific OPP path instead of a system-wide directory
# Build the runner and run the benchmark
source scripts/env_custom_opp.sh
bash scripts/build_runner.sh
python3 scripts/gen_data.py --num_tokens 1024 --top_k 4
aclnn_runner/build/main_reduce_benchmark data 1024 4
```

## Cross-Platform Configuration

`build_ops.sh` adjusts the host `BLOCK_DIM` constant based on TARGET: 8 for 310B and 20 for 910B. It passes the same value to the runner build. Each AI Core writes its partial result to a dedicated 64-byte output slot. The host reads the first element from each slot to complete the reduction and avoid multicore DCache writeback contention.

## Directory Structure

```
04_reduce_priority_queue_heap/
├── 04.01_chapter_intro.ipynb   # Chapter introduction
├── 04.02_reduce_lab.ipynb      # Hands-on lab
├── 04.03_chapter_test.ipynb    # Chapter test
├── 910b_guide.md               # 910B platform guide
├── answer/                    # Reference solutions
├── images/                    # Topology diagrams
└── src/reduce_lab/             # Operator source code
```
