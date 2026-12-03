# Reducing Tail Latency in Reinforcement Learning Inference with HIXL

Ascend CANN's open-source release gives developers more flexibility to build AI applications. HIXL, CANN's one-sided communication library, is available as open source. Its modular design and efficient transfers support prefill–decode disaggregation, weight updates in RL post-training, and model weight caching.

#### Deploying Prefill–Decode Disaggregation for RL Inference

One customer divided an in-house reinforcement learning workload into training and inference phases. During inference, uneven workloads caused a long latency tail, reducing throughput and leaving some compute idle in a cluster with thousands of accelerators.

The customer integrated Mooncake into its inference framework and used HIXL for data transfers between prefill and decode. HIXL transfers the pooled KV cache across distributed nodes through one-sided communication. Faster transfers reduce idle compute caused by stragglers and improve cluster utilization and inference efficiency.
 ![framework_hixl_interfacing](images/framework_hixl_interfacing.png)

- **Mooncake Store:** A distributed KV cache storage engine that manages and stores reusable cache entries across the inference cluster.
- **Mooncake Transfer Engine:** A high-performance transfer engine that supports multiple communication backends and integrates HIXL through Ascend Direct Transport.
- **HIXL:** Ascend's open-source one-sided communication library provides high-performance, zero-copy point-to-point transfers of KV cache data between prefill and decode nodes.

#### Iterating on Open-Source Components

Before Ascend CANN was open source, developers encountering an issue or new requirement had to wait for a release, sometimes delaying their projects. Open-source HIXL supports:

- Faster fixes: Developers can identify and resolve issues through the community without waiting for the next official release.
- Workload-specific changes: Developers can adapt and optimize the source for their use cases.
- Community contributions: Developers can upstream optimizations from production workloads, helping improve support for real applications.

#### Continued Open-Source Development

Open-source HIXL is part of Ascend CANN's work to make foundational software available to developers. Access to the source helps developers adopt the tooling and contribute optimizations. CANN plans to continue releasing core components so developers can build and tune software for their own AI workloads.

#### **Further Reading**

HIXL project:
 [https://gitcode.com/cann/hixl](https://gitcode.com/cann/hixl)

Example: Integrating HIXL with Mooncake:

[https://gitcode.com/cann/hixl/blob/master/examples/third_parties/mooncake_store/python/README.md](https://gitcode.com/cann/hixl/blob/master/examples/third_parties/mooncake_store/python/README.md)

Mooncake project:

[https://github.com/kvcache-ai/mooncake](https://github.com/kvcache-ai/mooncake)
