# Optimizing Large Language Model Inference with xLLM

## 1. Background

As large language models see wider use in customer service, search and recommendations, and online shopping, inference performance and deployment efficiency become more important. In 20 days, this project combined the open-source xLLM framework with Atlas 800I A3 hardware to improve performance for Qwen3-30B-MoE, DeepSeek-V3.2, and ChatGLM 4.6/4.7. The project reports gains of approximately 58–103%.

## 2. About xLLM

xLLM is an open-source LLM inference and serving framework for enterprise deployment. Its architecture separates the serving layer from the inference engine. The serving layer supports elastic scheduling of online and offline requests, dynamic prefill–decode (PD) disaggregation, hybrid EPD, and fault tolerance for high availability. The engine supports multi-stream computation, graph fusion, speculative decoding, dynamic load balancing, and global KV cache management. On Ascend, xLLM supports deployment of models such as DeepSeek-V3.1 and Qwen2/3. Customer workloads include customer service, risk control, supply-chain optimization, and ad recommendations.

![xllm_framework_architecture](images/xllm_framework_architecture.png)

## 3. Optimizations

1. General xLLM framework optimizations:

![deepseek_model_optimization_summary](images/deepseek_model_optimization_summary.png)

2. Model-specific optimizations: a) Qwen3-30B-MoE
Operator level: Replace SwiGLU with a faster implementation, optimize GroupMatmul, eliminate Cast operations, and replace the fused MoEInitRoutingV3 operator.
Framework level: Enable MTP and EAGLE3.

b）DeepSeek-V3.2：
Operator level: Enable NZ layout for GroupMatmul, replace o_proj with a fused einsum operator, and replace the fused gmmSwigluQuant and MoeInitRoutingV3 operators.
Framework level: Enable aclgraph and MTP (K=3).

c）ChatGLM 4.6/4.7:
Operator level: Add FlashDecoding support to PageAttention.
Framework level: Enable aclgraph and ChunkPrefill.

![chatglm_model_optimization_summary](images/chatglm_model_optimization_summary.png)

## 4. Optimization Results

| Model | Target (E2E latency or TPS) | Before | After | Reported gain |
| --- | --- | --- | --- | --- |
| Qwen3-30B-MOE | 4s | 5.1s | 2.75s | 85.45% |
| DeepSeek-V3.2 | 55 | 27 | 55.2 | 104.44% |
| GLM-4.6/4.7 | 60 | 51 | 81 | 58.82% |

## 5. Summary

xLLM helped deploy and optimize LLM inference on Ascend, increasing throughput while reducing response latency and resource consumption. The open-source repository tracks ongoing changes to the framework.

xLLM repository: https://github.com/jd-opensource/xllm

More about xLLM: https://oxygen.jd.com/sdetail/xLLM
