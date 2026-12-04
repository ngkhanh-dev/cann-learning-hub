# tree_queue_lab Source Code

This directory contains the Chapter 10 Python reference and Ascend C project for 910B. The Python simulation uses the standard library to release tree dependencies, schedule ready tasks, and simulate `CopyIn / Compute / CopyOut`. The device implementation uses the ACLNN interface for `TreeQueuePipelineLite` to verify the same ordering and pipeline timing.

## Input Data

`data/input.json` contains these fields:

| Field | Meaning |
|------|------|
| `parent` | `parent[i]` is the parent of node `i`; the root uses `-1` |
| `cost` | Compute duration for node `i` |
| `copy_in` | CopyIn duration per task |
| `copy_out` | CopyOut duration per task |
| `queue_depth` | Number of reusable buffer slots. The default simulates double buffering. |
| `compute_lanes` | Number of parallel Compute lanes |

## Running the Simulation

```bash
python3 scripts/gen_data.py --num_nodes 31 --seed 10
python3 scripts/run_lab.py --data_dir data --output data/output.json
python3 scripts/verify_results.py data/output.json
```

`run_lab.py` prints BFS levels, FIFO and priority order, and pipeline completion time for both orders. `verify_results.py` checks that each task runs once, parents run before children, and pipeline stages follow their required order without invalid overlaps.

## Running on 910B

```bash
source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh
TARGET=ascend910b bash scripts/build_ops.sh
source scripts/env_custom_opp.sh
bash scripts/build_runner.sh
python3 scripts/gen_data.py --num_nodes 31 --seed 10 --output data
aclnn_runner/build/main_tree_queue_benchmark data priority
```

`TreeQueuePipelineLite` accepts `parent`, `cost`, and the host-generated `order` and returns `stage_end` and `dependency_ok`. The device kernel uses one control block to handle task dependencies. Buffer depth and the number of Compute lanes are passed in the tiling data.

## Implemented Algorithms

- `bfs_frontier`: Maintains a FIFO frontier with `deque` to determine levels and dependency release order.
- `priority_schedule`: Uses `heapq` to track ready tasks and prioritize branches with more remaining subtree work.
- `pipeline_schedule`: Uses a finite number of buffer slots and Compute lanes and records the start and end of all three stages.

This implementation illustrates and validates the algorithms. See `910b_guide.md` for how to decompose the same data flow for Ascend C.
