# DeepSeek V4 Support on Ascend Supernodes

DeepSeek V4-Pro and V4-Flash were released as open source on April 24, 2026. They extend the context length from 128K to 1M and introduce sliding-window KV cache and compression to reduce attention computation and memory access. Architectural changes improve support for agent and coding workloads. Ascend supports the DeepSeek V4 family across its supernodes. The Ascend 950 implementation combines fused kernels, multi-stream execution, and quantization for high-throughput, low-latency inference. The Ascend A3 supernode implementation also includes a cluster training reference for fine-tuning.

## 1. Long-Context Inference on Ascend 950 Supernodes

At an 8K input length, DeepSeek V4-Pro achieves approximately 4,700 decode tokens per second per card at around 20 ms TPOT. V4-Flash achieves approximately 1,600 decode tokens per second per card at around 10 ms TPOT. These offline benchmarks exclude serving-layer scheduling and framework load balancing. The results reflect three architecture changes:

- Native low-precision acceleration: FP8, MXFP8, and MXFP4 support can reduce memory usage by more than 50% and double compute throughput while maintaining model accuracy.

- Sparse memory access: Hardware acceleration for noncontiguous access reduces bandwidth bottlenecks when routing tokens to experts.

- A stronger Vector–Cube data path: The memory architecture reduces data movement overhead between vector and matrix units, lowering end-to-end latency.

The system also combines component, protocol, and optical/electrical interconnect improvements. It scales in increments of 64 cards and supports a nonblocking interconnect for up to 8,192 cards.

The jointly designed supernode targets low latency and high throughput for 4K–1M context lengths while controlling cost and supporting scale-out to clusters of around 10,000 devices. NAND SSU-based KV cache provides low-cost, high-capacity storage for long sequences.

## 2. More Than 2,000 Decode TPS per Card for DeepSeek V4-Flash on A3 Supernodes

The liquid-cooled Atlas 900 A3 SuperPoD and air-cooled Atlas 800 A3 use a peer architecture with unified global memory addressing and up to 784 GB/s point-to-point bandwidth. Configurations range from 32 to 384 devices for high-throughput, high-concurrency workloads in internet services, telecommunications, and finance. The article describes Ascend as the only mature platform commercially deployed at scale in its domestic market.

On a 64-card Ascend A3 supernode, vLLM with large expert parallelism achieves more than 2,000 decode TPS per card for DeepSeek V4-Flash with 8K input and 1K output tokens. Ascend A3 also supports V4-Pro inference, with further tuning underway.

## 3. Open-Source DeepSeek V4 Continued Pretraining with Sparse Attention, mHC, TorchTitan-NPU, and AutoFuse

Ascend CANN delivered day-zero continued pretraining (CPT) support for DeepSeek V4-Flash on a 64-card A3 supernode. Combining TorchTitan-NPU with AutoFuse achieved up to 1,100 tokens per second per device. Three system optimizations contribute:

Simplified distributed parallelism: Large expert parallelism with pure FSDP suits the supernode, reduces integration and communication overhead, and minimizes memory usage.

Graph compilation and automatic fusion: TorchTitan-NPU enables training graph compilation with torch.compile. Inductor and the Ascend C-based AutoFuse code generation backend fuse vector operators end to end, improving model performance by up to 31.8%.

Fused sparse attention: NPU operators such as SparseAttnSharedkv and LightningIndexer balance work across cores and tune the trade-off between memory access and sparse computation.

## 4. Open-Source PyPTO and TileLang Implementations

PyPTO provides Python APIs for custom operator development, reducing implementation effort through Python-native syntax.

Compiler-assisted development: PyPTO handles pipelining and memory management automatically, so developers can focus on the computation. This can shorten DeepSeek V4 operator development to days.

High-performance kernel generation: PyPTO generates optimized kernels for attention, Compressor, and mHC without requiring developers to manage synchronization and data movement manually.

Cross-generation PTO ISA compatibility: A common virtual instruction set allows the same operator source to target multiple accelerator generations. Bisheng compiler Vector Fusion can improve fusion at the microkernel level.

TileLang-Ascend: This Ascend-optimized TileLang implementation offers Expert and Developer modes with Ascend C primitives and PTO AS interfaces, supporting different front ends and compilers. TileAI published the DeepSeek V4 implementation and plans continued feature and performance improvements.

Ascend A2, A3, and 950 support DeepSeek V4-Flash and V4-Pro. Ascend continues to develop its compute platform and open ecosystem in collaboration with customers and developers.

## 5. Resources

- DeepSeek V4 inference optimization: <https://gitcode.com/cann/cann-recipes-infer/tree/master/docs/models/deepseek-v4/deepseek_v4_inference_guide.md>

- DeepSeek V4 fused Ascend C operators: <https://gitcode.com/cann/cann-recipes-infer/tree/master/docs/models/deepseek-v4/deepseek_v4_ascendc_operator_guide.md>

- Simplified training optimization on CANN with TorchTitan-NPU and AutoFuse:
https://gitcode.com/cann/cann-recipes-train/blob/master/docs/llm_pretrain/deepseek-v4_torchtitan_npu_autofuse.md

- vLLM and its Ascend implementation: <https://docs.vllm.ai/projects/ascend/en/v0.13.0/tutorials/DeepSeek-V4.html>

- SGLang and its Ascend implementation: <https://github.com/sgl-project/sglang/issues/23598>

- TileLang-Ascend community:
https://github.com/tile-ai/tilelang-ascend
