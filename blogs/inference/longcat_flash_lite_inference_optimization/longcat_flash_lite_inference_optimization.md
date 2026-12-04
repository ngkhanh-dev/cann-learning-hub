# Optimizing LongCat-Flash-Lite Inference on Ascend

## Background

LongCat-Flash-Lite is an open-source mixture-of-experts (MoE) model that extends LongCat-Flash with N-gram embeddings. It grows capacity in the embedding layer as well as in expert layers while keeping the active parameter count low. The model has 68.5 billion parameters, with about 2.9–4.5 billion activated per token. N-gram embeddings account for 31.4 billion parameters, or roughly 46% of the total. This design supports agent, coding, and mathematical reasoning tasks while enabling high-throughput inference.

The Ascend implementation uses TP4, DP8, and EP32 and supports both N-gram embeddings and EAGLE3 speculative decoding. The custom Ascend C operator ComputeNGramIds accelerates N-gram ID generation. SuperKernel fuses operators into a larger execution unit to reduce runtime scheduling overhead. The optimized model achieves a time per output token (TPOT) below 5 ms.

## 1. Model Features

### 1.1 N-gram Embeddings: Scaling the Embedding Layer

MoE expands total model capacity while keeping active parameters per token low. Each token is routed to a subset of experts. As expert count grows, the gains diminish while routing, communication, memory access, and scheduling become more expensive.

LongCat-Flash-Lite adds capacity to the embedding layer. An embedding lookup retrieves the vector associated with a token ID. Each token accesses only a few entries even when the table is large, so the embedding layer can increase model capacity through naturally sparse access.

An N-gram is a contiguous sequence of N tokens. A unigram contains one token, a bigram contains two, and a trigram contains three. For example, for the token sequence “you are welcome,” the token “welcome” has the unigram “welcome,” the bigram “are welcome,” and the trigram “you are welcome.”

A conventional embedding looks up the current token. N-gram embeddings also represent groups formed by that token and its predecessors. The model hashes the groups to look them up in an extended embedding table, then combines the results with the base embedding to represent both the current token and local context.

![ngram_embedding_architecture](images/ngram_embedding_architecture.png)

This mechanism has three main benefits:

- Sparse embedding lookups increase model capacity without the additional communication and scheduling costs of adding more MoE experts.

- Modeling local token co-occurrence helps with code, tool calls, and structured text, where nearby tokens carry important meaning.

- Moving some capacity into the embedding layer reduces the number of expert parameters that must be active while retaining expressive capacity.

### 1.2 EAGLE3 Speculative Decoding: Validate Several Tokens Together

Autoregressive decoding normally requires a full target-model forward pass for each generated token. Longer outputs increase end-to-end latency. Speculative decoding uses a lightweight draft path to predict several candidate tokens and verifies them with the target model. Accepted candidates advance generation by several tokens in one verification pass. The target model still controls verification, preserving generation quality.

EAGLE3 improves draft predictions by reusing intermediate features from the target model. The draft path proposes tokens closer to the target distribution, increasing acceptance.

Key features of EAGLE3:

- Direct token prediction: The draft path learns to predict tokens that the target model is likely to accept.

- Multi-layer feature fusion: Lower layers encode lexical and local patterns, middle layers provide richer semantic information, and upper layers are closer to the output distribution. Combining all three gives the draft path more context than relying on the final layer alone.

- Training-time test: At inference time, later draft tokens depend on earlier draft predictions. Training exclusively on single-step predictions can cause a mismatch. EAGLE3 simulates multi-step inference during training so the draft path learns to continue from its own predictions, making candidate sequences more stable.

## 2. Ascend-Specific Optimizations

### 2.1 ComputeNGramIds: Accelerate N-gram ID Generation

Before looking up embeddings, compute the table IDs for the contiguous token sequences ending at each position. Hash the current and preceding tokens for each sequence length n and subtable k, then add the subtable's prefix offset to obtain the final embedding row index.

Implementing this logic as several small framework operators incurs scheduling and memory transfer overhead. The custom Ascend C operator `ComputeNGramIds` fuses the full ID generation workflow.

`ComputeNGramIds` outputs a tensor of shape `[token_num, (oe_n - 1) * oe_k]` with the N-gram ID for each combination of token, N-gram order, and subtable. Inputs include `oe_weights`, `oe_mods`, `exclusive_oe_embeder_size_sums`, `oe_token_table`, `row_indices`, `column_starts`, and `exclusive_req_len_sums`. They describe hash weights, subtable moduli, embedding table offsets, and requests' positions in the token table.

The kernel copies small metadata, including `oe_weights`, `oe_mods`, embedding table offsets, and request lengths, into the Unified Buffer (UB). It divides work across cores by `(request, n, k)`. For each token, the NPU reads the current and preceding tokens from `oe_token_table`, computes `token * weight`, accumulates modular terms, applies the final modulo, adds the prefix offset, and writes the N-gram ID.

Fusing loops, hashing, modular arithmetic, and offset calculation into one NPU kernel reduces launch overhead and intermediate data transfers, improving N-gram embedding performance.

### 2.2 SuperKernel: Reduce Scheduling Overhead through Fusion

Inference time includes both compute, such as matrix multiplication, and overhead from scheduling, dispatch, and synchronization. Ascend SuperKernel groups operators within a selected region into a single kernel dispatch, reducing per-operator scheduling and runtime waits.

The LongCat-Flash-Lite implementation places all operators in the SuperKernel fusion scope. Its operators use relatively small shapes and move limited data, so changing their AIC and AIV core counts has little effect on individual execution time. This allows the core ratios to be adjusted for fusion.

Before enabling SuperKernel, profiling shows a 4.69 ms inference step with many gaps in the compute pipeline.

![superkernel_before_profiling](images/superkernel_before_profiling.png)

With SuperKernel enabled, the inference step takes 4.06 ms. Fusion reduces scheduling overhead, making the pipeline more continuous.

![superkernel_after_profiling](images/superkernel_after_profiling.png)

ComputeNGramIds and SuperKernel address different costs. ComputeNGramIds reduces work within N-gram embedding by fusing ID generation into one kernel. SuperKernel cuts scheduling overhead across the model. Together they improve end-to-end latency on top of the gains from sparse activation and speculative decoding.

## Summary

LongCat-Flash-Lite increases model capacity with N-gram embeddings while keeping active parameters low, and uses EAGLE3 speculative decoding to increase tokens generated per inference step. The Ascend implementation further improves performance through hardware- and software-specific optimizations. CANN plans to extend support for MoE and speculative decoding to ease deployment of more open-source models.
