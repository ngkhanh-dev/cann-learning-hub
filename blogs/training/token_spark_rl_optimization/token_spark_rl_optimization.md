# Optimizing Token Spark Reinforcement Learning on Ascend Clusters

## 1. Background: Reinforcement Learning and Large-Scale Inference

Reinforcement learning (RL) helps large models improve reasoning, alignment, and performance on complex tasks. Compared with pretraining or supervised fine-tuning, RL adds a loop of large-scale sampling, inference, reward evaluation, and policy updates. This increases demands on cluster throughput, reliability, and scheduling.

The in-house Spark model uses a sparse mixture-of-experts (MoE) architecture and trains on a cluster with approximately 10,000 Ascend 910-series devices. CANN and the Token Spark team optimized expert load balancing, prefill and decode efficiency during sampling, and dynamic decode scheduling.

This article compares the workflow before and after optimization and describes expert placement, two-phase sampling, dynamic decode scheduling, and parallel beam search.

## 2. Separate Training, Prefill, and Decode

Originally, training and inference sampling alternated sequentially, with prefill and decode mixed within the sampling phase. At ten-thousand-device scale, interleaving batched prefill, long-sequence decode, task scheduling, and resource transitions created idle gaps and local load imbalance.

![rl_flow_before](images/rl_flow_before.png)

Figure 1. Original iteration workflow with mixed prefill and decode

In the optimized workflow, training collects MoE expert load data to guide placement for subsequent sampling. Prefill and decode run as separate sampling phases. Prefill writes the KV cache to a shared KVStore, and decode retrieves and reuses it. Decode requests are routed dynamically to available model groups to reduce tail latency and hotspots.

![rl_flow_after](images/rl_flow_after.png)

Figure 2. Optimized workflow with expert load data, separate prefill and decode phases, and a shared KVStore

Figure 2 uses MooncakeStore, a distributed KV cache storage service. It stores the KV cache generated during prefill and makes it available to decode. On Ascend, its Ascend Direct Transport backend uses HIXL (Huawei Xfer Library), a one-sided point-to-point communication library. MooncakeStore exposes cache reads and writes to the inference workflow, and HIXL transports the data across the cluster.

![mooncakestore_hixl_integration](images/mooncakestore_hixl_integration.png)

Figure 3. MooncakeStore and HIXL integration

## 3. MoE Expert Load Balancing

### 3.1 Uneven Expert Load from Sparse Activation

Mixture-of-experts models scale parameter count by replacing some feedforward layers with expert subnetworks. A gate or router selects a small subset of experts for each input token.

Selective activation lets the model increase capacity while computing with only a fraction of its parameters per token.

Expert activation rates vary. During RL sampling and inference, the router selects experts according to the input. Some experts receive more tokens for particular tasks, semantic patterns, or data distributions.

Assigning the same number of experts to each NPU can produce uneven compute load. Spreading a few hot experts helps only partially. Placement must balance the aggregate expected load on each device cluster-wide.

![moe_expert_imbalance](images/moe_expert_imbalance.png)

Figure 4. Uneven expert compute across devices

Example: Placing 256 experts across 16 NPUs

An even split by expert ID gives each NPU 16 experts. If the experts on some NPUs have much higher combined routing probability, those NPUs handle more computation while others sit partly idle. This creates hotspots, communication waits, and lower throughput.

### 3.2 Load-Aware Placement Across NPUs

The Token Spark team and CANN use expert load profiles to guide placement on Ascend. Measure expert utilization during training, then redistribute experts for sampling so the expected aggregate load is similar across NPUs.

#### 3.2.1 Expert Load Metrics

The number of tokens assigned to each expert serves as its load estimate. When loading the model, group experts so that the combined load on each NPU is as even as possible.

![moe_expert_balance](images/moe_expert_balance.png)

Figure 5. Balanced expert compute across devices

Each of the 16 NPUs still holds 16 experts, but placement now aims to equalize the sum of their routing probabilities. For example, the reported totals are about 3.1% on NPU 0, 3.0% on NPU 1, and 3.2% on NPU 2, with the remaining devices at similar levels. Even when individual expert loads differ, device-level loads become more uniform.

Optimize placement globally, combining high-, medium-, and low-load experts. This reduces per-device hotspots, compute waits, and communication congestion, improving throughput and stability during sampling.

## 4. Two-Phase Sampling

### 4.1 Limitations of Mixed Prefill and Decode

RL sampling consists of prefill and decode. Prefill processes prompts in large batches and produces the KV cache. Decode uses that cache to generate output token by token. Prefill is compute-heavy and benefits from large batches, whereas decode uses many iterations and can exhibit a long tail because output lengths vary.

When prefill and decode share devices and run concurrently under data parallelism plus expert parallelism (DP+EP), decode often waits for prefill. Scheduling can leave significant idle gaps, especially at scale.

### 4.2 Run Prefill and Decode Separately on the Same Devices

The optimized workflow uses the same NPU pool for both stages but schedules them separately. Each phase can use batching and scheduling suited to its workload without competing for the same resources at the same time.

Prefill batches prompts and writes their KV caches to the shared KVStore. Decode retrieves the corresponding cache entries and continues generation. Prefill can form larger batches, and decode can schedule long-sequence generation without frequent prefill interruptions.

Separate phases reduce idle gaps caused by mixed scheduling and local imbalance, improving overall device utilization at ten-thousand-device scale.

## 5. Dynamically Schedule Decode Requests

Decode is particularly susceptible to stragglers because output lengths vary. With static bindings, a request stays on its assigned model group until it finishes. Groups with shorter outputs can sit idle while others process long requests.

Example: 2,048 requests and 32 model groups

With 64 requests per group, the original implementation performs decode within each request's initial group. Groups with long outputs remain busy while those with short outputs finish earlier.

With the shared KVStore, any available decode group can pull a request and use its prefill cache. Dispatching work according to current load reduces waiting between short and long requests, relieves hotspots, and increases throughput.

## 6. Parallel Beam Search with KV Cache Reuse

Beam search is used in some sampling or inference workloads to generate multiple candidate sequences. It retains several high-scoring candidates and extends them before choosing an output.

Multiple branches increase decode work. If they run on one model group or a small set of devices, limited parallelism and long branches can delay the entire request.

Use the shared KVStore and dynamic decode scheduling to reuse one prefill cache across branches and spread those branches over multiple model groups. This avoids redundant prefill and improves decode parallelism.

## 7. Results

Sampling accounts for a significant share of RL training time. Expert balancing, separate prefill and decode phases, KV cache reuse, and dynamic scheduling improved sampling throughput, reliability, and resource use. In the large-scale workload, inference was 30% faster and end-to-end RL training efficiency improved by about 16%.

The design runs stably on the Token Spark ten-thousand-device cluster. It shows how model behavior, hardware capabilities, and cluster scheduling can be tuned together for large-scale MoE post-training.

HIXL repository:

https://gitcode.com/cann/hixl

Mooncake repository:

https://github.com/kvcache-ai/Mooncake
