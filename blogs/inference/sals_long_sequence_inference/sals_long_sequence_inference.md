# Optimizing Long-Sequence Inference with SALS

## Background

Long-context inference can be slow and memory-intensive. The paper SALS: Sparse Attention in Latent Space for KV Cache Compression (arxiv.org/abs/2510.24273) proposes online sparsification to reduce latency with nearly unchanged model accuracy. SALS can be applied to existing open-source models, including those without native sparse attention.

This article describes the implementation and tuning of Quant SALS Indexer (QSI) and Sparse Flash Attention Antiquant (SFAA) on Ascend NPUs. For a GQA model at 10K sequence length, SALS improved per-layer performance by 10–15% at 4× sparsity and 15–25% at 6× sparsity relative to dense FlashAttention. Gains increase with sequence length.

## Algorithm Overview

SALS first selects sparse tokens, then computes sparse attention, as shown below:

![sals_algorithm_overview](images/sals_algorithm_overview.png)

After low-rank preprocessing, two fused operators perform the main computation:

- QSI

  - QSI computes top-k token indices from the query and a low-rank key cache. It scans the full sequence, so low-rank head dimensions and low-bit quantization reduce its cost.

- SFAA

  - SFAA computes attention over QSI's selected tokens. Its computation resembles standard attention, but the main challenge is optimizing sparse memory accesses.

## Quant Sals Indexer（QSI）

`Quant Sals Indexer` returns the top-$k$ positions for each query token. In decode, the index query $Q_{index}$ has shape $1 \times d$ because preprocessing averages across the query group dimension. The index key $K_{index}$ has shape $S_k \times d$, where $d$ is the per-head dimension and $S_k$ is the context length. The implementation uses INT4 quantization for long contexts:

$\text{sparse\_indices} = \text{Top-}k\left\{\text{argsort}\left( \text{LSE}_{\text{block}}\left( \left( \mathbf{Q}_{\text{int4}} @ \mathbf{K}_{\text{int4}}^\top\right) \odot\left( \mathbf{s}_q \otimes\mathbf{s}_k \right); SparseBlockSize \right) \right) \right\}\cup\mathcal{Fix}$

Here, $\mathcal{Fix}$ is the set of fixed tail-block indices. The block-level log-sum-exp operator $\text{LSE}_{\text{block}}(\cdot; SparseBlockSize)$ is defined as:

$\text{LSE}_{\text{block}}(\mathbf{S}; b) = \left[ \underbrace{\max(\mathbf{S}_i)}_{m_i} + \log\left( \sum\exp\left( \mathbf{S}_i - m_i \right) \right) \right]_{i=0}^{B-1}, \quad\mathbf{S}_i = \mathbf{S}[:, i \cdot b : (i+1) \cdot b]$

The computation proceeds as follows:

1. Multiply the INT4 query $\mathbf{Q}_{\text{int4}}$ by the INT4 key $\mathbf{K}_{\text{int4}}$ to obtain $\mathbf{S}_{\text{int}}$.

2. Dequantize: $\mathbf{S} = \mathbf{S}_{\text{int}} \odot \left( \mathbf{s}_q \otimes \mathbf{s}_k \right)$.

3. Compute block-level log-sum-exp (LSE). Partition keys into $B$ blocks of size $SparseBlockSize$ and compute LSE for each block except the fixed tail blocks. LSE approximates the total attention weight of a block.

4. Sort and select the top-$k$ blocks.

5. Append the token indices for the fixed tail blocks $\mathcal{Fix}$.

## QSI Tiling

QSI uses a $(16,2048)$ tile to limit pipeline startup and drain overhead, hide Cube–Vector synchronization behind compute, and reduce scalar overhead for inter-core synchronization.

In-core tiling uses:

- L1 allocations:

  - Double buffering for $Q_{index}$, with $1\text{ KB}$ allocated.

  - Triple buffering for $K_{index}$, with $96\text{ KB}$ allocated and an L1 tile of $(1024,64)$.

- Double buffering in L0A, L0B, and L0C, with $\text{1 KB}$, $\text{64 KB}$, and $\text{128 KB}$ allocated, respectively, to improve hardware utilization.

## Exact Top-k Selection in QSI

QSI must find the exact top $k$ indices, such as 2,048, for each token over sequences of hundreds of thousands of tokens.

The implementation uses Ascend sorting instructions:

- Group sorting: Stably sort each group of 32 sparse blocks in descending $Score$ order and output both the sorted scores and indices.

![group_sort_stage](images/group_sort_stage.png)

- Merge: Merge up to four sorted vectors at a time, starting from lengths 32, 128, or 512, until the vector reaches 2,048 elements. Preserve stable descending $Score$ order and carry the corresponding indices.

![merge_sort_stage](images/merge_sort_stage.png)

- Reduce: Merge up to four sorted vectors of length 2,048. Keep the first $k=2048$ results and repeat against remaining vectors until the globally highest-scoring indices are found.

![topk_reduction_stage](images/topk_reduction_stage.png)

## Sparse Flash Attention Antiquant（SFAA）

SALS uses INT8 key and value inputs to reduce memory use for long contexts. The SFAA computation is:

$Attention=\text{softmax}(\frac{Q @ \text{Dequant}({\tilde{K}^{INT8}},{Scale_K})^T}{\sqrt{d_k}})@\text{Dequant}(\tilde{V}^{INT8},{Scale_V})$

Here $\tilde{K},\tilde{V}$ are the selected key and value entries, for example from `Quant Sals Indexer`. They are typically sparse or block-sparse. $d_k$ is the per-head dimension of $Q,\tilde{K}$.
SFAA reduces instructions and combines transfers for noncontiguous accesses. Its computation follows a four-stage FlashAttention pipeline:

- $C_1$：$Q@K^T$；

- $V_1$：online softmax；

- $C_2$：$P@V$；

- $V_2$：rescaling $O$。

## SFAA Tiling

Each `SFAA` iteration uses a tile of $(gSize\times QuerySharetoken,1024)$. In the decode example, $gSize=10$ and $QueryShareToken = QueryToken=3$. All query tokens use the same sparse indices, so the tile is $(30,1024)$.

In-core tiling:

- L1 allocations:

- Keep $Q$ resident and allocate $64\text{ KB}$.

  - Triple-buffer $K$ with $192\text{ KB}$.

  - Quadruple-buffer $V$ with $256\text{ KB}$.

  - Each $K/V$ transfer uses a $(128,512)$ tile.

- Double-buffer L0A, L0B, and L0C with $\text{64 KB}$, $\text{64 KB}$, and $\text{128 KB}$, respectively. In $C_1$, L0A and L0B receive $(128,64)$ and $(256,128)$ tiles. In $C_2$, both receive $(128,128)$ tiles.

## SFAA Pipeline

Efficient fusion requires coordination between Cube and Vector cores. SFAA has four dependent stages, $C_1,V_1,C_2,V_2$. A straightforward schedule leaves idle gaps in both streams, as shown in the upper trace. Preloading overlaps Vector work with Cube work during steady-state execution, leaving startup and drain overhead at the ends. The lower trace shows the resulting improvement.

![preload_pipeline_optimization](images/preload_pipeline_optimization.png)

## SFAA Memory Access Optimization

A memory operation has an instruction-issue phase and a transfer phase. In dense attention, data typically moves contiguously and each transfer takes longer than issuing the instruction. With noncontiguous SFAA accesses, transfers may complete faster than instructions can be issued, creating a bottleneck.

![discrete_memory_access_bottleneck](images/discrete_memory_access_bottleneck.png)

Issue memory instructions from Vector cores to double the issue rate. Pair noncontiguous accesses using srcGap to raise effective transfer bandwidth.

![vector_pairwise_memory_access](images/vector_pairwise_memory_access.png)

Offload some memory operations to Cube cores to balance memory traffic between Cube and Vector. Compared with the Vector-only version, this improved measured performance by 10–15%.

![cube_vector_memory_balance](images/cube_vector_memory_balance.png)

## Core Allocation with AICPU Tiling

Variable batch lengths and causal masks can leave some cores with more work than others, allowing the slowest core to determine the total kernel time. A separate tiling operator calculates a balanced allocation.

## AICPU Tiling

1. Split tiling.

Traditional tiling computes both TilingKey and core allocation. Complex allocation can increase host latency enough to become the bottleneck.

![aicpu_tiling_split](images/aicpu_tiling_split.png)

Move core allocation into an AICPU tiling operator to reduce host compute. It takes the AI Core operator's input shapes and supplies a balanced allocation to that operator.

2. Use separate streams.

Run AICPU tiling and the downstream operator on separate streams so tiling can start early and overlap with other work. Use record and wait events for inter-stream synchronization.

![aicpu_tiling_multistream_overlap](images/aicpu_tiling_multistream_overlap.png)

## Tiling Algorithm

With variable-length inputs, assigning whole computation rows to cores can cause severe imbalance. Split rows into blocks, group the blocks, compute them, and aggregate the results to balance the work.

![tiling_load_balancing_workflow](images/tiling_load_balancing_workflow.png)

SparseFlashAttentionAntiquant has two core allocation challenges:

- Challenge 1: Batch sequence lengths and masks cause large differences in work per row.

Use a FlashAttention cost model to divide rows into tiles and estimate the runtime of each tile. Estimate total work and the mean per core, then use the mean as a theoretical per-core bound when assigning work.

![basic_block_cost_model](images/basic_block_cost_model.png)

Use three levels of allocation to reduce the cost of computing assignments:

![hierarchical_task_allocation](images/hierarchical_task_allocation.png)

- Challenge 2: Rows can span several cores, creating a variable number of reduction tasks.

After FlashAttention, reduce the partial results for any row split across cores. The number of reductions and their rows vary by input. Partition these tasks along QSxGroup and distribute them across all Vector cores for reduction along the KV axis, preventing a subset of cores from becoming a bottleneck.

The QSI and SFAA operators are available in the CANN community. Use the issue tracker to share feedback:

https://gitcode.com/cann/ops-transformer/tree/master/experimental/attention/quant_sals_indexer
https://gitcode.com/cann/ops-transformer/tree/master/experimental/attention/quant_sals_indexer_metadata
https://gitcode.com/cann/ops-transformer/tree/master/experimental/attention/sparse_flash_attention_antiquant
https://gitcode.com/cann/ops-transformer/tree/master/experimental/attention/sparse_flash_attention_antiquant_metadata
