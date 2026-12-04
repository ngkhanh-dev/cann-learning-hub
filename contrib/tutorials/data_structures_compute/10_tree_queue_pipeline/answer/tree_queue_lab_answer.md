# Chapter 10 Lab Explanation

## 1. Why Start with BFS?

The `parent` array stores the tree structure as integer indices. BFS releases work from the root in FIFO order, giving both `depth` and frontiers. A child task becomes ready only after its parent completes.

## 2. Why Use a Priority Queue?

FIFO respects dependencies but selects work without considering the remaining cost of each branch. The reference implementation accumulates `subtree_work` from leaves to root and prioritizes ready tasks with larger remaining subtrees. Pop a ready task and then insert its children into the heap. Every heap entry is ready because its parent has already completed.

## 3. Observing Pipeline Overlap

Each task passes through these stages in order:

```text
CopyIn -> Compute -> CopyOut
```

`pipeline_schedule` sets `queue_depth=2` for two reusable buffers and `compute_lanes=2` for parallel Compute lanes. Use the three stage intervals for each node in `events` to verify:

- Compute starts after CopyIn finishes.
- CopyOut starts after Compute finishes.
- The previous task's CopyOut completes before the buffer slot is reused.
- The schedule enforces parent–child ordering independently of the timing simulation.

## 4. Evaluating the Results

Use final runtime together with these checks:

1. The schedule includes every node exactly once.
2. Every parent precedes its children.
3. FIFO and priority yield different orders.
4. Each task follows the required stage order.
5. Changes in `queue_depth`, `compute_lanes`, or task duration produce results consistent with resource limits.

On the default input, priority order expands branches with more remaining work first. With two buffers and two Compute lanes, this slightly reduces end-to-end simulation time. The result validates the simulation and is separate from measured Ascend performance.

## 5. Porting to Ascend C

For device execution, pack one frontier's attributes into contiguous tensors and pass them through CopyIn, Compute, and CopyOut via TQue. Keep parent indices, heap maintenance, and frontier boundaries on the host. Record dependency order, tensor correctness, pipeline events, and measured device performance separately.
