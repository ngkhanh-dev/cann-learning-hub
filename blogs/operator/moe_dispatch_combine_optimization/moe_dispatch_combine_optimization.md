# Optimizing Dispatch and Combine for Mixture-of-Experts Models

### Background

Mixture-of-experts (MoE) increases model capacity without increasing compute proportionally. Dispatch and Combine implement key parts of routing. A customer optimized the open-source CANN implementations to improve MoE throughput in a production workload.

### Dispatch and Combine

MoE uses sparse activation to increase capacity while controlling compute. A conventional feedforward network applies the same parameters to each token. An MoE router instead selects a small group of experts per token, activating only that subset of parameters. A typical MoE module has four stages:

- Gating and routing: The gate computes expert compatibility scores or probabilities from each token's hidden state. The router selects experts using those scores, for example the K highest-scoring experts.

- Dispatch: Send tokens to their selected experts. Expert parallelism can place experts on different ranks, so Dispatch transfers tokens across ranks.

- Expert computation: Each expert applies its forward computation to its subset of tokens. Activating a few experts per token limits compute while preserving model capacity.

- Combine: Aggregate expert outputs and restore the original token order. If several experts handle one token, compute a weighted combination of their outputs.

![dispatch_combine_process](images/dispatch_combine_process.jpeg)

Dispatch and Combine perform significant cross-rank data exchange and aggregation, so they often limit MoE throughput.

### Dispatch and Combine Optimizations

#### 1. Eliminate Redundant Transfers

Top-k routing assigns each token to K experts. Multiple selected experts can reside on one rank. This creates optimization opportunities for both Dispatch and Combine:

(1) Dispatch

The baseline Dispatch sends the same token to a separate buffer for each selected expert, even on the same destination rank. Instead, group the selected experts by destination rank, send the token once per rank, and copy it locally into the experts' input buffers.

![dispatch_rank_deduplication](images/dispatch_rank_deduplication.jpeg)

(2) Combine

After expert computation, a rank may hold several outputs for one token. The baseline Combine transfers each output separately and then computes the weighted sum on the destination rank. Instead, compute a local weighted partial sum for each token, transfer that partial result, and combine it with partial results from other ranks at the destination.

![combine_local_weighted_merge](images/combine_local_weighted_merge.jpeg)

The additional local operations save enough cross-rank transfers to improve overall operator performance.

#### 2. Reduce Dispatch Overhead

Dispatch and Combine rely on remote direct memory access (RDMA) for cross-rank transfers. In the original implementation, AIV writes the shared-memory address, length, and other transfer details into a message area in Global Memory. AICPU on the same device reads the message and uses two cores to issue the RDMA transfer. This creates two bottlenecks:

1. The long dispatch path increases launch latency.

2. Using only two AICPU cores limits dispatch concurrency.

Issue RDMA commands directly from AIV to shorten the path and reduce launch overhead. The 24 AIV cores can issue more transfers concurrently than the two-core AICPU implementation, improving Dispatch and Combine throughput.

![aiv_direct_rdma_path](images/aiv_direct_rdma_path.jpeg)

#### 3. Overlap Transfers with Computation

AIV issues an RDMA command, but the transfer itself does not need AIV. AIV resources are allocated per operator and usually held until it completes. Embedding the transfer inside Dispatch or Combine therefore ties up vector cores while data is in flight.

Split each operation into preprocessing, RDMA transfer, and post-processing. A preprocessing operator organizes the data and issues RDMA, then releases its AIV resources. A post-processing operator reads the results after completion. During the transfer, unrelated operators can use the released AIV resources, improving concurrency and throughput.

![preprocess_postprocess_operator_split](images/preprocess_postprocess_operator_split.jpeg)

For example, if Dispatch or Combine and a vector operator share an input without depending on each other's output, CANN can schedule them on separate streams. In the baseline, Dispatch or Combine holds the vector cores throughout. With the split, the other vector operator can run during the RDMA transfer.

![multistream_parallel_execution](images/multistream_parallel_execution.jpeg)

### Summary

The customer's optimizations improved throughput stability, particularly when cross-rank communication dominated execution. The open-source implementations provided a starting point for workload-specific optimization. CANN continues to improve baseline operator performance, readability, and usability.

 CANN community: <https://gitcode.com/cann/>
