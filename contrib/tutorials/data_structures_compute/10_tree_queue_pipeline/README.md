# 10_tree_queue_pipeline

This lab combines tree dependencies, a priority queue, and three-stage Ascend C pipelining in one scheduling problem. The input is a tree with a duration for each task. Use BFS to discover dependency levels, a min-heap to track ready work, and compare FIFO and priority ordering for the `CopyIn → Compute → CopyOut` pipeline.

The focus is representing dependencies with array indices, making ready tasks available to a queue, and overlapping pipeline stages with double buffering.

![Tree task queue and double-buffered pipeline](./images/tree_queue_pipeline.svg)

## Intended Audience and Prerequisites

You should know arrays, queues, trees, and heaps and be able to read basic Python functions, JSON, and C/C++ control flow. Complete the earlier queue, heap, and operator labs before reading the Ascend C project.

The reference uses only the Python 3.8+ standard library. The 910B device notebook also requires Linux, CANN 8.5+, `cmake`, `gcc`, `bash`, and an available Ascend 910B. Without device access, you can run the reference sections of 10.01 and 10.02.

## Supported Platforms

| Platform | Processor | Status |
|------|------|------|
| Ascend 310B | Ascend310B1 | Adapted |
| Ascend 910B | Ascend910B | Verified |

The chapter was tested on a remote Ascend 910B. In a pull request, record the actual hardware, CANN version, environment, and notebook verification results. Report Python reference and device outputs separately.

## Online Lab Environment

Start with the [CANNLab Environment Guide](../../../../docs/CANNLab_env_experience_guide.md), then open notebooks in order: 10.01 → 10.02 → 10.03. Repository maintainers configure the GitCode online links after submission to the `test` branch.

## Source Course Materials

- Lecture 4, Queues and Pipelines: FIFO, producer–consumer coordination, TPipe, EnQue/DeQue, double buffering, and the three pipeline stages.
- Lecture 5, Trees and Heaps: parent arrays, BFS frontiers, complete binary trees, heap updates, and priority queues.

## Chapter Outline

| Section | Topic | Notebook |
|------|------|----------|
| 10.01 | Tree dependencies, FIFO queues, and ready-task priority queues | [Introduction](./10.01_chapter_intro.ipynb) |
| 10.02 | BFS frontiers, heap scheduling, and three-stage simulation | [Hands-on lab](./10.02_tree_queue_lab.ipynb) |
| 10.03 | Scheduling correctness, buffer depth, and performance | [Chapter test](./10.03_chapter_test.ipynb) |

Complete `10.01 → 10.02 → 10.03` in order. Solutions are in `answer/`, and `src/tree_queue_lab/` contains the Python reference and Ascend C project.

## Learning Objectives

1. Represent tree relationships using a `parent[i]` array without pointer chasing.
2. Compute levels and dependency release order using BFS frontiers.
3. Implement a ready queue with a binary heap and compare FIFO with priority scheduling.
4. Model double buffering with depth 2 and observe overlap of `CopyIn`, `Compute`, and `CopyOut` with two Compute lanes.
5. Verify that each task runs once and parents complete before their children.

## Quick Start

```bash
cd src/tree_queue_lab
python3 scripts/gen_data.py --num_nodes 31 --seed 10
python3 scripts/run_lab.py --data_dir data --output data/output.json
python3 scripts/verify_results.py data/output.json
```

Expected output:

- BFS levels and each node's `depth`.
- Task order under FIFO and priority scheduling.
- Double-buffered `end_to_end` time for both orders.
- Validation of parent–child dependencies, heap order, and pipeline stage relationships.

## 910B Ascend C Entry Point

`TreeQueuePipelineLite` is the device operator. The host constructs the dependency tree and FIFO or priority order. Given that order, the ACLNN operator models two buffer slots, two Compute lanes, and three-stage timing. It returns each task's `CopyOut` completion time and dependency check.

```bash
cd src/tree_queue_lab
source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh
TARGET=ascend910b bash scripts/build_ops.sh
source scripts/env_custom_opp.sh
bash scripts/build_runner.sh
python3 scripts/gen_data.py --num_nodes 31 --seed 10 --output data
aclnn_runner/build/main_tree_queue_benchmark data priority
aclnn_runner/build/main_tree_queue_benchmark data fifo
```

The kernel uses one control block for deterministic cross-task dependencies. Tiling supplies `queue_depth=2` and `compute_lanes=2`. Use this implementation for porting and correctness validation of dependent scheduling logic.

## Mapping to Ascend C

The host traverses the tree and controls scheduling. The 910B project passes `parent`, `cost`, and `order` as tensors to `TreeQueuePipelineLite`. The kernel accesses them through GlobalTensor. Tiling carries the task count, buffer depth, and Compute lane count. A follow-up can pack one frontier's node attributes into a contiguous tensor in Local Memory and use TQue to pass it between stages.

## Directory Structure

```text
10_tree_queue_pipeline/
├── 10.01_chapter_intro.ipynb
├── 10.02_tree_queue_lab.ipynb
├── 10.03_chapter_test.ipynb
├── 910b_guide.md
├── answer/
├── images/
│   └── tree_queue_pipeline.svg
└── src/tree_queue_lab/
    ├── aclnn_runner/
    ├── custom_ops/
    └── scripts/
```
