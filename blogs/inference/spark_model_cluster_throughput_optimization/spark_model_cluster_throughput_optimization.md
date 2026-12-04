# Improving Spark Model Throughput on an Ascend Cluster

## Attention at Long Context Lengths

Longer context windows help large models handle code, agent tasks, questions spanning multiple documents, and long reports. They also increase compute and memory traffic during training and inference, making attention a bottleneck at long sequence lengths.

With conventional dense attention, each token attends to all previous tokens. Attention computation scales quadratically with sequence length, so growing context windows can limit overall throughput and deployment efficiency.

On September 29, 2025, DeepSeek-V3.2-Exp introduced DeepSeek Sparse Attention (DSA) to reduce the cost of long-context attention. CANN added native DSA support and began releasing core operators in November 2025 for dense warmup, sparse training, and inference. iFLYTEK's Spark model combines MoE with DSA on Ascend, achieving up to 4.5× long-context inference throughput on the same hardware budget.

## DSA Architecture

The [DeepSeek-V3.2 technical report](https://github.com/deepseek-ai/DeepSeek-V3.2-Exp/blob/main/DeepSeek_V3_2.pdf) introduced DSA for long-context training and inference. A Lightning Indexer and fine-grained top-k token selection replace full-context interaction in MLA with dynamically selected sparse computation, reducing compute and memory access.

DSA has three main components, shown below:

- Lightning Indexer: A lightweight indexer that scores the relevance of previous tokens to the current query token.

- Top-k token selection: Selects the highest-scoring key-value tokens and creates sparse indices.

- Sparse attention: Runs the main attention computation only on the selected KV tokens.

![dsa_sparse_attention_optimization](images/dsa_sparse_attention_optimization.png)

DSA

DSA architecture

The indexer scores earlier K/V tokens for each query Q. The selector chooses the k highest-scoring tokens, and attention runs only on those tokens. The main attention computation drops from O(L²) to O(L × k), where L is sequence length and k, the number of KV tokens selected per query, is typically much smaller than L. This reduces compute and memory pressure while aiming to preserve model quality.

## CANN DSA Operators for Training and Inference

CANN provides operators for dense warmup, sparse training, and inference. Together they support migration from dense attention to DSA sparse attention on Ascend NPUs.

## Dense Warmup: Initialize the Lightning Indexer

This short phase initializes the Lightning Indexer. The model retains its original dense attention and freezes all other parameters. The training objective aligns indexer scores with the main attention distribution.

The model still uses MLA during dense warmup. KL loss trains the indexer to match the dense attention distribution and learn which tokens to select in the sparse phase.

CANN provides these operators for warmup:

| Operator | Purpose |
| --- | --- |
| DenseLightningIndexerSoftmaxLse | Compute the log-sum-exp intermediate for Lightning Indexer softmax in dense attention. |
| DenseLightningIndexerGradKLLoss | Compute Lightning Indexer backward gradients with fused KL loss to align with the dense attention distribution. |

## Sparse Training: Enable Sparse Flash Attention

After dense warmup, train the main model and indexer jointly with fine-grained token selection. The Lightning Indexer generates sparse top-k indices from its relevance scores. Main attention runs only on those KV tokens.

CANN provides these operators for sparse training:

| Operator | Purpose |
| --- | --- |
| LightningIndexer | Generate sparse top-k indices identifying relevant context for the current token. |
| SparseFlashAttention | Run efficient sparse attention forward computation using the selected indices. |
| SparseFlashAttentionGrad | Compute sparse attention gradients in the backward pass. |
| SparseLightningIndexerGradKLLoss | Compute Lightning Indexer gradients and KL loss to continue optimizing the indexer. |

## Deployment: Efficient Long-Context Inference

During inference, LightningIndexer builds sparse indices from the current context and SparseFlashAttention consumes them. Selecting the KV tokens most relevant to each query reduces long-context attention compute while aiming to preserve generation quality.

## Long-Context Performance Gains

iFLYTEK adapted Spark to dynamic sparse attention using CANN DSA operators and validated training and inference.

Training: On a thousand-device Ascend cluster, about three days of continued training converted Spark from dense attention to DSA while recovering the original model's quality. This shortened the migration and reduced compute and engineering effort.

Inference: With 64 concurrent requests, fixed 1K output length, and the same total compute capacity, DSA showed greater benefits at longer input lengths. First-response performance was approximately 1.34× the baseline at 32K and 1.55× at 64K. Decode performance reached approximately 2.00× at 64K, and decode throughput reached up to 4.5× at 128K.

## Summary

CANN publishes DSA operators in its Transformer repositories for model architecture work, training migration, and inference optimization. These operators make it possible to move from dense to sparse attention and recover comparable model quality with a short continued training phase.

With 64 concurrent requests and fixed 1K outputs, Spark reaches up to approximately 4.5× the original decode throughput at 128K input. Dynamic sparsity reduces attention computation while preserving model quality, improving throughput for long contexts and concurrent inference.

## References

- ops-transformer repository:
https://gitcode.com/cann/ops-transformer

- DSA operator source:
https://gitcode.com/cann/ops-transformer/tree/master/attention

- DeepSeek-V3.2 technical report: <https://github.com/deepseek-ai/DeepSeek-V3.2-Exp/blob/main/DeepSeek_V3_2.pdf>
