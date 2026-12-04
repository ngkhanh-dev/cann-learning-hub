## Improving Throughput with Overlap Scheduling
### 1. Background
Inference systems commonly pair a CPU with accelerator cards. The CPU schedules work, and the accelerators execute it. Late CPU dispatch leaves accelerators idle. Overlap scheduling runs CPU scheduling and accelerator computation concurrently to **hide CPU scheduling latency, increase device utilization, and improve throughput**. This article explains how it works on Ascend.

### 2. How Overlap Scheduling Works
Without overlap scheduling, the CPU dispatches a batch, the NPU computes it, and the CPU waits for completion before scheduling the next batch.
Overlap scheduling dispatches work early. While the NPU computes the current batch, the CPU
schedules and dispatches the next one. With asynchronous dispatch and a task queue, the CPU can enqueue prepared batches in advance while the NPU continuously takes work from the queue.
![overlap_principle](images/overlap_principle.jpeg)

The figure compares execution with overlap scheduling disabled and enabled. Overlap removes idle gaps on the NPU, reduces total execution time, and improves throughput.

### 3. SGLang Overlap Scheduling on Ascend
#### 3.1 Background

SGLang serves large language models and vision-language models across configurations ranging from a single device to large distributed clusters. Its Ascend NPU integration uses overlap scheduling to improve inference throughput.

#### 3.2 Architecture

SGLang uses two asynchronous threads and queues to decouple request handling from NPU execution:

##### Thread 1: Scheduler

- Receive inference requests, assemble batches, and submit them to the task queue (`input_queue`).
- Read inference results from the output queue (`output_queue`) and return them.

##### Thread 2: Executor

- Read batches from the task queue.
- Dispatch batches to the NPU and write results to the output queue.

#### 3.3 Execution

| Step | Thread 1: Scheduler | Thread 2: Executor | Notes |
| ---- | ---------------------------------------------------------- | ---------------------------------------------- | ---------------------------- |
| 1 | Receive requests, enqueue batches 1 and 2, and wait for batch 1 | — | Queue two batches at startup |
| 2 | Wait for results | Run batch 1, enqueue its result, and begin batch 2 | — |
| 3 | Read the result of batch 1, enqueue batch 3, and wait for batch 2 | Run batch 2 | CPU result handling overlaps with NPU execution |
| 4 | Wait for results | Finish batch 2, enqueue its result, and begin batch 3 | — |
| 5+ | Read the result of batch 2, enqueue batch 4, and wait for batch 3 | Finish batch 3 and begin batch 4 | Repeat |

**Design details**

- **Dispatch ahead:** Queue two batches at startup so the NPU has work ready after the first one completes.
- **Pipeline overlap:** The scheduler handles results and builds new batches while the executor dispatches compute to the NPU.
- **Asynchronous queues:** The task and output queues let the threads communicate without serializing their work.

This design overlaps CPU request processing and NPU inference to keep the accelerator busy.
The figure below illustrates the resulting schedule:
![sglang_shedule_timeline.](images/sglang_shedule_timeline.jpeg)

Scheduling and result collection usually take less time than NPU execution. By dispatching two batches at startup and one per subsequent iteration, the NPU can continue processing without unnecessarily delaying the first result.
The complete call stack is illustrated below:
![sglang_overlap_interfacing](images/sglang_overlap_interfacing.jpeg)

Implementation: <https://github.com/sgl-project/sglang>.

#### 3.4 Measured Results
In initial benchmarks on **LongCat-Flash** (560 billion parameters), overlap scheduling improved throughput by about **1.7×** for batch size 8 and an input length of 4K:
| Batch size | Input length | Overlap | End-to-end time (ms) | TPS |
|-------|----------|---------|-----------------|--------|
| 8 | 4K | Off | 79 | 101.27 |
| 8 | 4K | On | 45 | 177.78 |


### 4. Common Problems and Solutions
#### 4.1 Problem
On Ascend, operators with value-dependent tiling can block task dispatch, interrupt CPU–NPU overlap, and reduce throughput.

##### Tiling
Tiling partitions operator inputs for parallel execution across NPU cores. Tiling calculations usually run on the CPU and depend only on input shapes. Some operators also need actual input values.
For example, ReduceSum sums tensor elements along the specified axes. It has two inputs:
- axes: The dimensions to reduce.
- x: The tensor to reduce.

Tiling must read the axes values to determine the number of elements along each relevant dimension of x and compute how to partition the work.

##### Performance Bottleneck

Value-dependent tiling can reduce throughput as follows:

1. Data transfer: Copy required input values from NPU memory to the CPU, where tiling runs.
2. Blocking synchronization: The CPU calls aclrtSynchronizeStream to wait for the copy to finish, blocking the scheduler thread.
3. Delayed dispatch: The blocked scheduler cannot dispatch following tasks on time. CPU and NPU execution fall out of overlap and overall throughput falls.

The figure shows the interrupted pipeline:
![overlap_blocking_profiling](images/overlap_blocking_profiling.png)

As shown, repeated aclrtSynchronizeStream calls block dispatch and increase NPU idle time.

#### 4.2 Solutions

The tiling inputs reside on the NPU while tiling runs on the CPU. Move tiling computation to the device to avoid synchronization across devices. Two approaches are available:

##### Option 1. Compute Tiling Inside the Kernel
Compute tiling within the operator kernel using the NPU scalar units. For ReduceSum, read axes through GetValue and partition the input based on those values and its shape, entirely on the NPU.

##### Option 2. Offload Tiling to AICPU
Use Ascend's tiling offload feature to compute tiling on the device-side AICPU without copying inputs back to the CPU or synchronizing between devices.
For usage, see:
https://www.hiascend.com/document/detail/zh/canncommercial/850/opdevg/Ascendcopdevg/atlas_ascendc_10_00014.html


### 5. Summary
Overlap scheduling improves throughput by keeping Ascend devices busy while the CPU prepares additional work. Developers can apply the same technique in other AI frameworks and contribute their implementations upstream.

 

 

 
