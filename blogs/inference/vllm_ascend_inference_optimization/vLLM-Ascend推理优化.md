# vLLM-Ascend Inference Optimization


Deploying large models at low latency and reasonable cost remains challenging, even with expensive hardware. Efficient inference is increasingly important as adoption grows.

vLLM is an open-source inference engine known for efficient memory management. The open-source vLLM-Ascend project adapts it to Ascend hardware. This article introduces both projects and describes several LLM inference optimizations.

**1. The vLLM Inference Engine**

vLLM provides high-throughput, memory-efficient serving for large models. It uses PagedAttention to manage KV cache memory and supports several inference optimizations.

1.1 **Memory Allocation in Conventional Inference**

Conventional inference allocates contiguous memory for the attention key-value cache generated for a sequence, such as a user's question. Sequence lengths vary and are hard to predict. Fragmentation and over-allocation can leave available memory unusable for new requests, limiting concurrency and throughput.

1.2 **PagedAttention**

PagedAttention stores logically contiguous key and value tensors in noncontiguous physical memory. It divides each sequence's KV cache into blocks containing a fixed number of tokens. The attention kernel locates and reads the blocks during computation.

![pagedattention_memory_management](images/pagedattention_memory_management.gif)

This provides:

- Noncontiguous storage: A sequence's KV cache can span multiple physically separate blocks.
- Less memory waste: The allocator can reuse fixed-size blocks independently, reducing fragmentation.
- Sharing: Requests with shared prompt prefixes can reuse cache blocks, reducing duplicate computation and memory usage.

These changes allow vLLM to serve more requests on the same hardware.

**2. vLLM-Ascend: Inference on Ascend**
 **2.1 Overview**

vLLM-Ascend extends vLLM with Ascend-specific computation and memory management for LLM inference.

![vllm_ascend_architecture](images/vllm_ascend_architecture.png)

**2.2 Why Use vLLM-Ascend?**

vLLM-Ascend uses a hardware plugin to adapt operators and memory scheduling while retaining core mechanisms such as PagedAttention. It supports the vLLM V1 engine and runs dense and mixture-of-experts models on Ascend. With vLLM-Ascend installed, launching vLLM uses the NPU backend while retaining the familiar serving workflow. The project publishes source code and continues to adapt new features.

**2.3 Inference Optimization Examples**

This section covers several high-impact optimizations: whole-graph execution through TorchAir, multi-stream MoE and MLA, removal of redundant communication when transitioning from TP to EP, and elimination of Transpose and Cumsum in large-EP deployments.

**2.3.1 Double Decode Throughput with TorchAir Graph Compilation**

Ascend Extension for PyTorch (torch_npu) runs eager-mode PyTorch on Ascend, but frequent dispatch can make inference scheduling-bound. In the DeepSeek-V3 MLA trace below, the NPU spends much of its time idle while the CPU schedules operators.

![eager_mode_dispatch_overhead_profiling](images/eager_mode_dispatch_overhead_profiling.png)

PyTorch 2.0 introduced torch.compile, which uses TorchDynamo for graph capture and allows multiple operators to be dispatched together. TorchAir lowers the captured graph to Ascend IR for NPU execution. Enabling [TorchAir graph mode in vLLM](https://github.com/vllm-project/vllm-ascend/pull/789) eliminates the decode-phase per-operator dispatch overhead observed during rollout.

The following single-layer trace shows the removal of scheduling gaps after enabling TorchAir graph mode:

![torchair_graph_mode_profiling](images/torchair_graph_mode_profiling.png)

In a two-layer dense + MoE network, graph mode reduced inference time by 9.5 ms. On the full 671B-parameter model, decode throughput doubled.

**2.3.2 Improve MoE and MLA Throughput with Multiple Streams**

[TorchAir graph mode](https://www.hiascend.com/document/detail/zh/Pytorch/700/modthirdparty/torchairuseguide/torchair_0033.html) can express multi-stream execution in model scripts. Independent operators in DeepSeek-V3 can use separate streams to improve decode performance.

**MoE: Overlap Communication and Computation**

DeepSeek-V3 computes both routed and shared expert outputs. Expert parallelism (EP) shards routed expert weights, requiring AlltoAll before and after GroupedMatmul through an MC2 operator. Tensor parallelism (TP) shards shared expert weights and uses AllReduce after Matmul. The two expert computations are independent.

The baseline trace shows shared and routed expert computation executing in series. It reveals two issues:

![moe_serial_execution_profiling](images/moe_serial_execution_profiling.png)

- Cube units sit idle when MC2 runs communication and vector work.
- The shared-expert AllReduce overlaps with MC2 and competes for bandwidth.

Use a separate stream for shared expert computation. Overlap its gate_up_proj with the routed experts' dispatch communication and its down_proj with combine. This hides communication behind compute and reduces decode time. ![moe_multistream_parallel_execution](images/moe_multistream_parallel_execution.png)

Replicating the shared expert weights removes the AllReduce after down_proj and avoids its trailing latency. The shared expert matrix multiplications are small enough that MC2 can hide most of their runtime even with TP disabled.

**MLA: Overlap Cube and Vector Work**

Some operations in the DeepSeek-V3 MLA block are independent. The baseline executes them serially.

![mla_serial_execution_profiling](images/mla_serial_execution_profiling.png)

Schedule independent Cube and Vector operations on separate streams to improve decode performance.

![mla_cv_parallel_execution](images/mla_cv_parallel_execution.png)

The trace below shows a model segment with both MoE and MLA multi-stream changes enabled:

![moe_multistream_optimized_profiling](images/moe_multistream_optimized_profiling.png)
 ![mla_multistream_optimized_profiling](images/mla_multistream_optimized_profiling.png)

Shared expert compute and MLA vector work move to secondary streams, where communication and Cube compute hide much of their runtime. This reduces decode TPOT by 6 ms and raises overall inference throughput by 7%.

**2.3.3 Eliminate Redundant Communication and Computation**

To fit DeepSeek-V3 across devices, inference uses TP for MLA and EP for MoE. The baseline runs AllReduce for TP in the MLA layer, then uses Split in the MoE layer to extract the local shard. This transition introduces redundant communication and computation.

![tp_to_ep_redundant_communication](images/tp_to_ep_redundant_communication.png)

Replace MLA's AllReduce with ReduceScatter during decode so each device receives only the data required for its local MoE computation. Move the AllGather from the end of MoE into MLA to preserve TP semantics. AllReduce transfers about as much data as ReduceScatter and AllGather combined. This maintains the MLA communication volume while removing the former MoE AllGather and Split.
 ![tp_to_ep_zero_redundancy_communication](images/tp_to_ep_zero_redundancy_communication.png)

The change removes StridedSlice and AllGather from MoE and reduces communication imbalance between devices. TPOT decreased by more than 2 ms and decode throughput increased by more than 3%.

**2.3.4 Remove Transpose and Cumsum from the Decode Critical Path**

**Redundant Transpose**

DeepSeek-V3 commonly uses a large EP degree to reduce how many routed experts each GroupedMatmul handles. In an EP256 trace, an extra Transpose before GroupedMatmul instead degraded performance.
 ![ep256_transpose_profiling](images/ep256_transpose_profiling.png)
 ![ep256_operator_profiling](images/ep256_operator_profiling.png)

The Transpose operations took 175 µs per MoE layer. Comparing the model code and the graph dump from EP128, where Transpose was absent, exposed the cause:

With EP256 and one expert per device, an expert weight dimension of size one caused TorchAir's enable_view_optimize pass to insert a Reshape around the weight Transpose. See the [view operator optimization guide](https://www.hiascend.com/document/detail/zh/Pytorch/710/modthirdparty/torchairuseguide/torchair_00033.html).
 ![enable_view_optimize_insert_reshape](images/enable_view_optimize_insert_reshape.png)

The added Reshape prevented GroupedMatmulTransFusionPass from matching the intended pattern, so Transpose remained in the executable graph.

![groupedmatmultransfusionpass_pattern_mismatch](images/groupedmatmultransfusionpass_pattern_mismatch.png)

**Redundant Cumsum**

DeepSeek-V3 batches routed expert matrix multiplications with GroupedMatmul. The torch_npu API npu_grouped_matmul takes group_list to specify the actual M dimension for each multiplication. It accepts cumulative offsets or individual sizes. The baseline used cumulative offsets, requiring Cumsum in MoE.

![grouped_matmul_cumsum_operator](images/grouped_matmul_cumsum_operator.png)

TorchAir enables enable_view_optimize by default to fuse successive view operators. This pattern does not occur here, so disabling it in additional_config lets the Transpose and GroupedMatmul fusion proceed.

![disable_enable_view_optimize_config](images/disable_enable_view_optimize_config.png)

Change group_list_type in the model's npu_grouped_matmul call to provide individual sizes and avoid Cumsum.

These two changes removed Transpose and Cumsum from the MoE critical path. GroupedMatmul itself became slightly slower, but net decode time improved by 158 µs per layer, totaling approximately 9.6 ms per model step (roughly 9 ms when reported as a rounded figure). At 3,000 steps, 3,000 × 9.6 ms is approximately 28.8 s, saving more than 28 s of rollout time.

![transpose_cumsum_elimination_profiling](images/transpose_cumsum_elimination_profiling.png)

**3. Summary**

The open-source vLLM-Ascend project improves the efficiency and cost of LLM serving on Ascend. The version described in this article was used in several production deployments and supported:

1. Native vLLM features except Inductor, including prefill–decode disaggregation, chunked prefill, prefix caching, parallelism settings, multiple LoRA adapters, function calling, MTP, graph mode, and static load balancing.

2. More than 40 models, including dense models such as Qwen and Llama, sparse MoE models such as DeepSeek, and multimodal models such as Qwen VL.

3. Ascend contributions including long-context support, dynamic and data-parallel load balancing, communication–computation fusion, post-processing optimization, asynchronous scheduling, dual-batch overlap, and quantization.

The project publishes source code and continues to integrate features and optimizations. Developers can use the repository to provide feedback and contribute.

[vLLM-Ascend repository](https://github.com/vllm-project/vllm-ascend)

[vLLM-Ascend documentation](https://vllm-ascend.readthedocs.io/en/latest)
