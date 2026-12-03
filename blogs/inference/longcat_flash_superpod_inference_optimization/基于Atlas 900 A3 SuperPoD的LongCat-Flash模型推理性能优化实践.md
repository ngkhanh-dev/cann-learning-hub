# Optimizing LongCat-Flash Inference on Atlas 900 A3 SuperPoD

## Background

LongCat-Flash is an open-source mixture-of-experts (MoE) model with 560 billion parameters. It uses two architectural techniques:

1. **Zero-computation experts** allocate compute dynamically. Depending on the context, the model activates 18.6–31.3 billion parameters per token, averaging 27 billion.
 
2. **Shortcut-connected MoE** increases overlap between communication and computation. Hiding communication behind computation improves inference efficiency and throughput relative to models of similar size.
 
LongCat-Flash is competitive among large language models, especially on agent tasks. After adaptation and tuning on Ascend, the model reached 10 ms time per output token (TPOT), the average latency per generated token after the first token. The sections below describe the optimizations used.

## Key Optimizations

### 1. Multi-Stream Execution and Cube/Vector Core Allocation

Operations that can execute independently can use several streams. Overlapping their execution reduces total compute time. Distribute cores across streams so that one stream does not monopolize the device and limit operator concurrency.
The baseline LongCat-Flash implementation used a four-stage Single-Batch Overlap (SBO) pipeline:
 ![single_batch_overlap](images/single_batch_overlap.png)

On Ascend, multi-stream execution and explicit Cube/Vector core allocation provided further gains:

Schedule the second attention stage and FFN experts earlier. Adjust the compute and vector core allocation so both streams finish at roughly the same time without a significant straggler. Stage 1 uses all available compute and vector cores by default. In Stage 2, stream 0 uses c16v32 and stream 1 uses c8v16.
 ![cv_core_control](images/cv_core_control.png)

### 2. SuperKernel

SuperKernel fuses operator binaries at the kernel scheduling level. It builds a combined entry point from already compiled code, then calls the original kernels as subfunctions. Compared with dispatching operators individually, it reduces scheduling waits and overhead and uses gaps between tasks to reduce operator startup costs.
Enable SuperKernel to improve end-to-end LongCat-Flash performance. Because streams use different core allocations, define each fusion scope around the corresponding stream and core allocation. The figure shows the scopes used for LongCat-Flash:

![superkernel_optimize](images/superkernel_optimize.png)

### 3. Weight Prefetching

The Ascend npu_prefetch API uses spare bandwidth during computation to move weights for memory-bound operators into the L2 cache ahead of use.
Prefetch weights for QuantBatchMatmul (QBMM), MLA_Prolog, and Router Matmul. Scheduling QBMM weight prefetch earlier creates a larger prefetch window for memory-intensive operators such as MLA_Prolog and improves operator performance. The figure shows the prefetch sequence:
 ![weight_prefetching](images/weight_prefetching.png)

### 4. Multi-Token Prediction

Multi-token prediction (MTP) adds modules that let the main model produce multiple tokens per inference step. It performs more computation for a similar amount of data movement compared with emitting one token, using more of the chip's compute capacity and improving effective per-token latency and throughput.
The open-source LongCat-Flash implementation provides MTP1 with one module. Ascend additionally supports MTP2 with two modules. In low-latency workloads, the extra module can increase the expected tokens per step with only a small increase in step latency, improving end-to-end performance.

### 5. Static Graph Compilation and Caching

A static graph compiles and optimizes the full model before inference, then dispatches the complete graph. A dynamic graph is constructed during execution and supports varying input shapes and graph structures. Static graphs can improve inference performance. Dynamic graphs provide flexibility and avoid an upfront compile.
Static graph inference reduces host-side tiling computation and scheduling overhead in LongCat-Flash. Cache the compiled graph on disk to reuse it across runs, reducing repeated compilation and graph startup costs.

## Summary

Other Ascend optimizations include replacing operators with fused implementations, optimizing cosine and sine computations, and using a fixed-size KV cache. The [LongCat-Flash optimization guide](https://gitcode.com/cann/cann-recipes-infer/tree/master/docs/models/longcat-flash/longcat_flash_optimization.md) provides the full procedure and code. The project also uses CANN's SuperKernel and multi-stream core allocation features. Developers can share issues and optimization suggestions with the CANN community.
The open-source Ascend implementation achieved 10 ms TPOT. Its documented adaptation and tuning workflow provides a reference for other MoE models.
