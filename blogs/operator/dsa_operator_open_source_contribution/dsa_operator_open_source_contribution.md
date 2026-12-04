# Contributing FP32 Support to Open-Source DSA Operators

Traditional Transformer attention scales quadratically with sequence length, increasing the cost of long-context training and inference. DeepSeek-V3.2-Exp introduced DeepSeek Sparse Attention (DSA), which the DeepSeek-V3.2 family continued to develop. DSA uses lightweight indexing, fine-grained token selection, and sparse attention to compute only over the top-k relevant tokens. iFLYTEK and CANN contributed DSA training operators to the open-source ops-transformer repository. The work met the needs of iFLYTEK's long-context Spark MoE model and shows how to customize an open-source operator, tune it, and contribute the changes upstream.

## 1. What Is DSA?

DeepSeek Sparse Attention is designed for long sequences. A Lightning Indexer scores the relevance of previous K/V tokens for each query Q. A top-k selector picks the k highest-scoring tokens, and the attention computation uses only those tokens. This reduces main attention complexity from O(L²) to O(Lk), where L is sequence length and k is the number of KV tokens selected per query. The figure shows the Lightning Indexer and top-k selector described in the DSA paper:

![dsa_sparse_attention_architecture](images/dsa_sparse_attention_architecture.jpeg)

DSA architecture
DSA offers three benefits:

1. Efficiency: Sparse attention reduces training and inference costs for long contexts. DeepSeek-V3.2-Exp improves long-context efficiency and achieves benchmark results broadly comparable with DeepSeek-V3.1-Terminus.

2. Resource usage: Processing fewer tokens in the attention stage reduces compute pressure for long-sequence training and inference.

3. Engineering flexibility: DSA can be combined with FP8, BF16, or FP16 optimizations and provides a clear target for operator optimization on different hardware.

Typical workloads include very long text generation, model pretraining, multimodal long sequences, and long-context MoE training, especially at context lengths of 128K and above.

## 2. Customization Requirements and FP32 Support

CANN provides six core DSA operators for sparse attention, sparse index generation, backpropagation, and loss computation. For implementations, see the attention directory of ops-transformer: <https://gitcode.com/cann/ops-transformer/tree/master/attention>.

- SparseFlashAttention: Computes forward attention using sparse indices.

- LightningIndexer: Selects the top-k positions and generates sparse indices.

- SparseFlashAttentionGrad: Implements sparse attention backpropagation.

- SparseLightningIndexerGradKLLoss: Computes gradients and KL loss for the sparse branch.

- DenseLightningIndexerGradKLLoss: Computes gradients and KL loss for the dense reference branch.

- DenseLightningIndexerSoftmaxLse: Produces softmax and log-sum-exp intermediate statistics for the dense branch.

Together, these operators cover index selection, attention computation, and training optimization.
The original implementations support FP16 and BF16 weights for some DSA operators, balancing computation, device memory, and accuracy in typical workloads. iFLYTEK's long-context MoE model uses FP32 weight parameters. The mismatch complicated numerical alignment, comparison, and debugging when validating different training implementations. The contribution added FP32 support to these parameters:

- LightningIndexer: FP32 weight.

- SparseLightningIndexerGradKLLoss: FP32 weight and dweight.

- DenseLightningIndexerGradKLLoss: FP32 weight and dweight.

- DenseLightningIndexerSoftmaxLse: FP32 weight.

## 3. From Requirements to an Upstream Contribution

SparseLightningIndexerGradKLLoss illustrates how external developers took FP32 support from requirements analysis to an upstream merge.

### 3.1 Prepare and Study the Operator

The CANN ops-transformer repository provides source, build instructions, examples, and documentation for Transformer operators. Quick starts and development guides explain project layout, compilation, and debugging. The repository supports building custom operator packages, ops-transformer packages, or an ops-transformer static library. A custom package lets developers build and debug a subset of operators independently, avoiding a full repository build. Operator READMEs document purpose, input and output parameters, data types, formulas, and call examples. SparseLightningIndexerGradKLLoss implements the Lightning Indexer backward pass with fused KL loss, training the indexer against a target distribution derived from attention scores. The call examples can also be adapted to validate new behavior.

See:

https://www.hiascend.com/document/detail/zh/Pytorch/730/apiref/torchnpuCustomsapi/docs/context/torch_npu-npu_sparse_lightning_indexer_grad_kl_loss.md

### 3.2 Implement FP32 Support

The goal was to support FP32 for the weight and dweight parameters of SparseLightningIndexerGradKLLoss. The implementation involved four areas:

- Operator definition: Add FP32 to the definition and specify the required parameter layouts.

- Shape inference: Update the infershape implementation so FP32 tensor dimensions remain consistent.

- Tiling: Update tiling to produce an appropriate partitioning strategy for FP32.

- Kernel computation: Add the FP32 computation path and verify forward and backward results.

Apply analogous changes to LightningIndexer, DenseLightningIndexerGradKLLoss, and DenseLightningIndexerSoftmaxLse. See the changes below for the full FP32 support:
https://gitcode.com/cann/ops-transformer/pull/2033

### 3.3 Debug with the Community and Submit the Changes

Developers reported problems through CANN issues with the observed behavior, reproduction steps, and test environment. Maintainers and technical experts helped diagnose data-type, build, and runtime problems. This shortened debugging and validation. After implementation and multiple rounds of testing, the developers submitted the FP32 support to ops-transformer in a community PR, making it available for similar long-context training workloads.

## 4. What the Contribution Enabled

FP32 weight support across the four operators met the training requirements of iFLYTEK's long-context MoE model. For contributors, clear documentation, reusable build and debugging steps, and issue-based collaboration made it easier to understand the operators and validate changes. For the project, requirements and code from production workloads broadened operator coverage. Other developers can follow the same process: identify a workload requirement, adapt and validate an existing operator, and contribute the reusable improvement upstream.

## References

- SparseLightningIndexerGradKLLoss API documentation: <https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/900beta2/API/aolapi/context/ops-transformer/aclnnSparseLightningIndexerGradKLLoss.md>

- ops-transformer PR：
https://gitcode.com/cann/ops-transformer/pull/2033
