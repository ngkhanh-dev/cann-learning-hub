# Optimizing DeepSeek-R1 Inference on Atlas 900 A3 SuperPoD


## 1. Background

This deployment targeted high-throughput DeepSeek-R1 inference with time to first token (TTFT) below 2 s and time per output token (TPOT) below 50 ms. Iterative optimization across Omni-Infer and CANN reached 608 queries per minute (QPM) on an 11-node cluster in a 7P8-1D32 configuration. The 3,000-example dataset had maximum and mean input lengths of 16K and 3.5K tokens and maximum and mean output lengths of 32K and 1.2K tokens.

## 2. Omni-Infer Optimizations

### **2.1 MoE Expert Load Balancing (OmniPlacement) and Sparse Attention (OmniAttn)**

Omni-Infer is an inference acceleration toolkit for Ascend hardware. It integrates with mainstream open-source large-model serving frameworks such as vLLM.

Uneven expert activation can cause significant MoE load imbalance, while dense attention increases KV cache footprint and compute. OmniPlacement addresses the former through adaptive expert placement, and OmniAttn sparsifies attention to improve throughput and latency.

1. OmniPlacement uses expert replicas and lightweight scheduling to adapt to changing loads and balance expert utilization. Its mechanisms include:

- Initial static placement: Build a load matrix from historical activations and use a heap-based greedy algorithm to assign expert replicas and minimize imbalance.
- Dynamic adjustment: Monitor activations in real time with a sliding average to reduce noise, forecast demand, and trigger nonblocking weight migration.
- Per-layer replication: Assign more expert replicas to layers with greater imbalance, balancing memory cost against load distribution.

2. OmniAttn compresses the KV cache. An evolutionary search finds compression patterns that reduce memory and attention compute without materially affecting generation quality. Its mechanisms include:

- Per-layer compression: Use the Transformer layer as the smallest compression unit to avoid tensor-parallel synchronization delays.
- Pattern search: Use a genetic algorithm to explore candidate configurations efficiently at inference-only cost.

### **2.2 OmniProxy**

OmniProxy is a global scheduler aware of prefill–decode disaggregation. It combines performance prediction, inference cycles, and automatic prefix caching (APC) to coordinate prefill and decode under changing workloads.

Key mechanisms:
 ① A unified eight-stage request lifecycle: tokenization, APC matching, prefill queueing/scheduling/execution, and decode queueing/scheduling/execution.
 ② Real-time collection of request metrics, such as prompt length and prefix match score, and instance metrics, such as queue length and throughput.
 ③ Delayed dispatch and reordering to improve batching and load distribution based on the upstream batching cycle.
 ④ Omni Adaptive Scheduling (OAS): Cache-aware load balancing for prefill and longest processing time first (LPT) for decode.

### **2.3 Balance Decode and Prefill**

Two ways to increase throughput are reducing decode TPOT and increasing concurrency.

Lower TPOT and greater concurrency increase the load on prefill. Add prefill nodes or improve scheduling and concurrency on existing nodes. The figure shows the relationships:

![decode_prefill_qpm_relationship](images/decode_prefill_qpm_relationship.png)

A 5P1D ratio achieved 517 QPM. The increase from 4P1D to 5P1D suggested that 6P1D could reach 600 QPM.

| xPyD | Concurrency | Batch size per die | QPM |
| --- | --- | --- | --- |
| 4P8-1D32 | 1536 | 24 | 411 |
| 5P8-1D32 | 2048 | 32 | 517 |
| 6P8-1D32 | 3072 | 48 | 613.2 |

A 6P1D deployment reached 613.2 QPM, but TTFT was still 5 s. Increasing prefill capacity to 7P1D and concurrency to 3,168 reduced TTFT to 1.93 s. With a larger share of resources assigned to prefill, the decode side needed to compensate for the throughput trade-off. Low-level CANN optimizations reduced decode TPOT from 50 ms to 47 ms.

## **3. Low-Level CANN Optimizations**

### **3.1 Dual-Pipeline Microbatching**

LLM prefill is compute-intensive and incurs significant communication overhead. Because different hardware units handle computation and communication, overlapping them can improve prefill performance and potentially hide communication latency.
 Split the input into two microbatches and schedule them in two pipelines to overlap computation with communication.

![microbatch_optimize_comparison](images/microbatch_optimize_comparison.png)

The original DeepSeek microbatch implementation uses RoCE transfers with little SM usage, so overlapping communication has little effect on compute operators. On Ascend, Dispatch and Combine can consume many AI Cores and interfere with concurrent streams. Splitting the batch also divides each matrix multiplication into two calls, doubling memory traffic in this workload. Explicitly partition cores across the two streams to prevent contention. For long sequences, allocate 16 AIC and 32 AIV cores to attention and 8 AIC and 16 AIV cores to MoE. For shorter sequences, halve the attention allocation to balance attention and MoE runtimes.

For example, split the batch into two microbatches on entering the MoE layer. Run microbatch 1's attn0 on the main stream before partitioning cores. After attn0, create a second stream for MoE and partition cores between the two streams. Each microbatch alternates between streams, allowing computation and communication to overlap. After the last MoE computation for microbatch 2, concatenate both results and resume normal execution.

![microbatch_dual_pipeline_optimization_execution_diagram](images/microbatch_dual_pipeline_optimization_execution_diagram.png)

### **3.2 SuperKernel**

SuperKernel uses graph information and JIT compilation to combine kernels in a marked graph region into a new operator:

![superkernel_example](images/superkernel_example.png)

The fusion is at the compiled binary scheduling level. A single SuperKernel calls the original kernels as subfunctions in sequence, reducing overhead and improving hardware utilization.
 Compared with dispatching each operator separately, SuperKernel reduces scheduling delays between tasks and shortens kernel startup. Flushing modified cache contents at task boundaries also saves some stack space.

The implementation can fuse 58 of DeepSeek-R1's 61 layers into one SuperKernel, yielding an average model-wide performance gain of approximately 10–20%.

### **3.3 TorchAir Graph Compilation Cache**

The first graph compilation with torch.compile can take substantial time. For latency-sensitive inference and elastic scaling, a compilation cache can reduce latency for the first request after startup.
 Graph compilation includes Dynamo compilation and Ascend IR graph compilation. TorchAir's [cache_compile API](https://www.hiascend.com/document/detail/zh/Pytorch/710/modthirdparty/torchairuseguide/torchair_00081.html) caches compiled artifacts on disk to shorten torch.compile graph-mode startup. In this deployment, cached compilation for decode improved TPOT by approximately 2 ms.

![torchair_graph_optimize](images/torchair_compile_cache.png)

## **Summary: Omni-Infer and CANN Optimizations and Open-Source Code**

Coordinated framework and system changes addressed communication bottlenecks, scheduling imbalance, launch overhead, and redundant computation. DeepSeek-R1 reached 608 QPM on Atlas 900 A3 SuperPoD using Omni-Infer for scheduling and CANN for low-level execution.

Operator source is available from the [CANN community](https://gitcode.com/cann).

Omni-Infer source: [omniinfer](https://gitee.com/omniai/omniinfer).

TorchAir source: [torchair](https://gitcode.com/Ascend/torchair).
