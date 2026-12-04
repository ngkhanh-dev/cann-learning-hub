# Tree-Structured Task Queues and Pipeline Scheduling: 910B Guide

## Requirements

| Component | Requirement |
|------|------|
| Processor | Huawei Ascend 910B3 |
| CANN SDK | CANN 9.1.0 (verified) |
| Python | 3.8 or later, standard library only |
| Build tools | CMake and GCC |

## Running the Lab

```bash
# 1. Load CANN using the actual installation path
source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh
# Alternatively
source /home/developer/Ascend/cann-8.5.2/set_env.sh

# 2. Enter the lab directory
cd src/tree_queue_lab

# 3. Build the operator (default TARGET=ascend910b)
TARGET=ascend910b bash scripts/build_ops.sh

# 4. Set the custom OPP path
source scripts/env_custom_opp.sh

# 5. Build the runner
bash scripts/build_runner.sh

# 6. Generate test data and run the benchmark
python3 scripts/gen_data.py --num_nodes 31 --seed 10 --output data
aclnn_runner/build/main_tree_queue_benchmark data priority
aclnn_runner/build/main_tree_queue_benchmark data fifo
```

## Expected Output

```
=== Tree Queue Pipeline 910B Benchmark ===
tasks=31 order=priority queue_depth=2 compute_lanes=2 block_dim=1
[pipeline] time=0.00X ms end=116.0000 ref=116.0000 max_error=0.0000 PASS
[dependency] value=1 PASS
```

`max_error=0` means the device `stage_end` matches the Python reference exactly. `dependency value=1` means all parent–child ordering constraints are satisfied.

## Remote Validation

The Python reference, operator build, ACLNN runner, and priority and FIFO benchmarks were verified on a remote Ascend 910B environment. Record the actual CANN version, exact device model, and terminal results in the pull request for review.

## Verified 910B3 Results

Validation used CANN 9.1.0 and Ascend 910B3. At the time, the project was copied to an ASCII-only path under `/tmp` because msopgen could not parse the old Chinese directory name. The current `10_tree_queue_pipeline` directory can be built in place.

- Operator build, deployment, and execution: PASS
- `priority` mode: `max_error=0.0000 PASS`
- `fifo` mode: `max_error=0.0000 PASS`
- Parent–child ordering: PASS
- `CopyIn → Compute → CopyOut` timing: PASS

## 910B and 310B Differences

| Item | 310B | 910B |
|------|------|------|
| Build target | `TARGET=ascend310b bash scripts/build_ops.sh` | `TARGET=ascend910b bash scripts/build_ops.sh` |
| AI Core count | 8 | 20+ |
| Kernel execution model | One control block, as on 910B | One control block for deterministic scheduling of dependent tasks |
| Partitioning | Tiling supplies `taskCount`, `queueDepth`, and `computeLanes` | The same tiling fields determine tree size and level scheduling |

The scheduling loop has inter-task dependencies. On 910B, `COMPUTE_LANES` models compute concurrency in-kernel. The host passes `taskCount`, `queueDepth`, and `computeLanes` in the tiling data.

## Porting Approach

1. Generate `parent`, `depth`, frontier bounds, and task indices on the host (see `scripts/scheduler.py`).
2. Copy node attributes for one frontier into contiguous Local Memory to avoid pointer chasing and recursion.
3. Batch node attribute transformations during Compute.
4. Use input and output TQue instances for `CopyIn → Compute → CopyOut`, starting with double buffering at depth 2.
5. Check that node order, parent–child constraints, and task results match the Python reference.

## Implementation Notes

1. **ASCII paths**. The project and its build paths now use ASCII names. Run `build_ops.sh` in place.
2. **Dynamic output shape**. `stage_end` matches the length of `parent`, which is passed to the kernel as tiling field `taskCount`.
3. **Scalar workspace writes on 910B can trigger D-cache errors**. The kernel checks parent–child constraints by scanning at runtime instead of writing a position table. The overhead is small for 31 tasks.
4. **Collect device results on hardware**. Record `end_to_end` and `stage_end` on the 910B. Report Python simulation data separately.
5. **Queue depth 1 versus 2**. At depth 2, stages should overlap while the result sequence and numerical outputs remain consistent.
