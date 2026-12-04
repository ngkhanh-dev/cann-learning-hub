# AOT SuperKernel, Part 1: Graph Execution Optimization

## What Is AOT SuperKernel?

> Ahead-of-Time (AOT) SuperKernel fuses operator binaries at the model level. Before model execution, it identifies eligible tasks and combines them into one SuperKernel task to reduce runtime scheduling overhead.

This article introduces the graph execution concepts needed to understand AOT SuperKernel.

![superkernel_task_fusion](images/superkernel_task_fusion.png)

The figure compares scheduling before and after several tasks are fused into one SuperKernel task.

## Aclgraph and Graph Execution

During graph execution, the hardware scheduler uses the Model Runtime Instance (ModelRI) supplied by Aclgraph to schedule each stream and execute its tasks in order, as shown below.

![aclgraph_stream_task_scheduling](images/aclgraph_stream_task_scheduling.png)

The figure shows streams and tasks as organized by the Aclgraph hardware scheduler, including ordering within a stream and dependencies across streams.

- A task is the basic scheduling unit in Aclgraph. Different task types contain different execution information.

  - A kernel task specifies the kernel entry point, arguments, block count, and kernel type.

  - An event task represents synchronization and can record, wait for, or reset an event.

- A stream is a queue of tasks scheduled on the device. Tasks are scheduled in queue order within a stream. Event tasks typically express dependencies across streams.

Individual kernel runtimes account for only part of total model latency. As the graph grows, the hardware scheduler handles more tasks across more streams, and scheduling becomes a larger factor in graph performance.

Graphs with many small kernel tasks or frequent cross-stream dependencies incur two main costs:

- Scheduling gaps. Each task takes time to schedule. The cumulative waiting time becomes more significant as the graph and task count grow.

- Frequent kernel launches. Starting NPU computation incurs a fixed cost independent of the work itself. This cost is particularly visible for small inference tasks.

> SuperKernel reduces scheduling gaps and launch overhead by changing how tasks are scheduled across the graph while preserving original Aclgraph semantics and kernel computation.

## Generating a SuperKernel Task

Before execution, Aclgraph provides stream and task information. SuperKernel uses it to identify eligible tasks and fuse them into one schedulable SuperKernel task. Generation uses four kinds of information:

1. Scope boundaries: Determine which tasks can execute within one SuperKernel dispatch.

2. Subtask layout: Represent Aclgraph tasks as subtasks within the fused task.

3. Synchronization: Preserve original stream dependencies and insert the required inter-task synchronization.

4. Runtime entry point: Generate a schedulable SuperKernel entry point and its arguments.

![superkernel_task_generation](images/superkernel_task_generation.png)

The figure shows how the ahead-of-time stage converts stream and task information from Aclgraph into a fused task for runtime execution.

## Where the Performance Gains Come From

The gains depend on the graph and typically come from three scheduling changes:

- Fewer launches. One SuperKernel launch replaces multiple task launches and their associated overhead.

- Less scheduling wait. Scheduling the tasks together shortens the gaps that would occur between separately scheduled tasks.

- Cross-operator pipelining. When correctness and dependencies permit, SuperKernel can optimize synchronization and pipeline adjacent subtasks at finer granularity as soon as their dependencies are satisfied.

![superkernel_performance_benefits](images/superkernel_performance_benefits.png)

The figure compares separate tasks with a fused SuperKernel task and shows the effects of fewer launches, shorter scheduling gaps, and pipelining.

## Execution Correctness

When the tasks satisfy the fusion requirements and synchronization is retained, SuperKernel preserves the original computations and dependencies while changing their execution schedule.

Correctness depends on the following:

- Original tasks execute as subtasks, with their key execution parameters translated into an equivalent form.

- Synchronization between subtasks preserves the original task dependencies.

- When a scheduling change cannot be proven safe, SuperKernel retains the original schedule.

SuperKernel also emits SK Meta diagnostics, including failure reasons, device arguments, and profiling information. Use them to determine whether SuperKernel is enabled and how it executes in Aclgraph.

## Summary

> SuperKernel uses Aclgraph stream and task information to transform part of a graph into one schedulable task, subject to correctness constraints.

The next article covers the AOT SuperKernel architecture, how it consumes PyTorch graph compilation output, and how task generation connects to runtime execution.
