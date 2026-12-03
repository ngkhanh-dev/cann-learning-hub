# KV Cache Pooling and Transfer with HIXL, Mooncake, and vLLM

## Background

Prefix caching reuses prompt prefixes across requests during large language model (LLM) inference. It reduces the number of tokens computed during prefill and lowers time to first token (TTFT). It is particularly effective for long sequences, long system prompts, multi-turn conversations, and domain-specific workloads. Increasing the hit rate is important to inference efficiency at cluster scale.

![kvcache_reuse](images/kvcache_reuse.png)

High-bandwidth memory on a single device limits KV cache capacity. KV cache pooling combines high-bandwidth memory, DRAM, and SSD storage into a shared pool. Making cached prefixes visible across nodes increases the chance of a hit for each request.

At cluster scale, improving prefix cache hit rates through pooling helps reduce LLM inference costs. To be effective, pooled KV cache requires fast host-to-host (H2H) and device-to-device (D2D) transfers, with transfer latency below computation latency.

Open-source CANN HIXL provides fast KV cache transfers between prefill and decode nodes on Ascend. Together with Mooncake and vLLM, it enables KV cache pooling and high-throughput transfers for large inference clusters.

## Architecture

HIXL (Huawei Xfer Library) is a CANN one-sided communication library for point-to-point data transfers in clusters. Mooncake Transfer Engine and Mooncake Store build on that capability to give vLLM efficient KV cache transfers and pooled storage on Ascend.

![vLLM, Mooncake, and HIXL architecture](images/vllm_mooncake_hixl_interfacing.png)

- vLLM integrates with Mooncake for cache sharing and transfer.
  vLLM's V1 engine adds two connectors for native Mooncake integration:
  MooncakeConnectorV1
  For low-latency transfers, MooncakeConnectorV1 calls the Mooncake Transfer Engine directly and sends KV cache over a point-to-point channel as inference produces it, reducing forwarding overhead.
  MooncakeStoreConnectorV1
  For pooled reuse, MooncakeStoreConnectorV1 connects to Mooncake Store and applies a pooling policy. It writes KV data that does not require immediate reuse to centralized storage for sharing across nodes.
- Mooncake Transfer Engine uses HIXL for faster transfers.
  The Ascend Direct Transport backend wraps HIXL. Callers supply the destination node and memory details, while the backend establishes connections and registers memory. It improves device-memory transfers through a relay mode that addresses the performance bottleneck of Mooncake's default host-memory path. See <https://github.com/kvcache-ai/Mooncake/pull/740>.
- Storage APIs support higher throughput on Ascend.
  Mooncake Store adds batch_put_from_multi_buffers and batch_get_into_multi_buffers. Combining multiple small transfers into batches improves scheduling efficiency on Ascend. See <https://github.com/kvcache-ai/Mooncake/pull/929>.

## Summary

HIXL is designed for straightforward integration with existing software. Its open-source release enabled community collaboration on the vLLM, Mooncake, and HIXL stack, establishing a preferred KV cache pooling solution on Ascend. The article reports a 40% improvement in TTFT in a joint customer deployment.

The integration contributed Ascend Direct Transport to Mooncake and the Mooncake Connector to vLLM-Ascend. Early access to the CANN source and the ability to adapt it helped the teams complete the work quickly.

As Ascend CANN's open-source components mature, developers can adapt this foundation to build AI applications across industries.

**HIXL repository: https://gitcode.com/cann/hixl**
