# Fusing CrossEntropyLoss and ZLoss

**1. Background and Problem**

Operator-level optimization can improve end-to-end efficiency in large-model training. CANN provides open-source operator implementations and Ascend C so developers can adapt kernels to their workloads.

Profiling a production training workload with MindStudio Insight showed that loss computation took a disproportionate amount of time near the end of the pipeline. The original cross-entropy and ZLoss computations ran as a sequence of small vector operators, incurring overhead as shown below.

![tail_loss_pipeline_profiling](images/tail_loss_pipeline_profiling.png)

This article reviews cross-entropy and ZLoss and explains how the customer extended the open-source CANN cross-entropy operator to fuse the two. Integrating the fused operator increased end-to-end MoE training efficiency by 5.2% and relieved the pipeline bottleneck. The implementation was contributed upstream through a pull request.

**2. Cross-Entropy and ZLoss**

**Cross-Entropy Loss**

Cross-entropy is a central loss function for classification and measures the difference between two probability distributions. For a classification problem with C classes and a batch of N samples:

logits: A tensor of shape (N, C) containing the model's score for each class and sample.

labels: A tensor of shape (N,) containing each sample's target class in [0, C−1] or ignore_index.

weight: A tensor of shape (C,) containing class weights.

ignore_index: An integer label value to exclude from the loss.

Compute cross-entropy as follows:

![cross_entropy_loss_formula](images/cross_entropy_loss_formula.png)

**ZLoss**

Regularization terms such as L1 and L2 can help prevent overfitting. ZLoss is a regularizer used in certain models to penalize a large log-sum-exp of logits and improve numerical stability. It is computed from the squared log-sum-exp of each sample's logits. For sample i in the cross-entropy example above:

![zloss_formula](images/zloss_formula.png)

Typical reasons to use ZLoss include:

1. Control model complexity: Penalize extreme logits that the model might otherwise use to overfit training data.

2. Improve numerical stability: Large logits can produce a large ![zloss_equation](images/zloss_equation.png) in softmax computation and cause numerical problems such as overflow. ZLoss can restrain large values and stabilize training.

3. Smooth the output distribution: Limiting logit magnitude can reduce excessively peaked class probabilities and may improve calibration and generalization.

**Relationship Between the Losses**

![cross_entropy_zloss_relationship](images/cross_entropy_zloss_relationship.png)

**3. Root Cause of the Bottleneck**

**Ascend C operators execute on AI Cores. Understanding the hardware helps explain the bottleneck.**

![ai_core_architecture](images/ai_core_architecture.png)

The diagram shows the AI Core's compute, storage, and data transfer components.

- Compute resources include Cube, Vector, and Scalar units.
- Storage consists of internal and external memory:
  Internal AI Core storage is called Local Memory.
  External storage accessible by the AI Core is called Global Memory.
- Direct Memory Access (DMA) units move data between Global Memory and Local Memory.

The red arrows in the diagram show the three main stages of data processing:

1. CopyIn: DMA moves the input to Local Memory.

2. Compute: The Vector or Cube unit computes the result and writes it to Local Memory.

3. CopyOut: DMA moves the result back to Global Memory.

MindStudio Insight showed a chain of small vector operators such as Exp, Log, and Power in the original loss calculation. Each reads its input from GM and writes an intermediate result back to GM for the next operator. Fusing these steps reduces unnecessary memory traffic.

![vector_operator_pipeline_before_fusion](images/vector_operator_pipeline_before_fusion.png)

**4. Fused Operator Design and Implementation**

**Design:** CrossEntropyLossWithZLoss combines the vector operations into one kernel, computing the outputs directly from the input logits. The kernel produces CELoss and ![zloss_equation2](images/zloss_equation2.png) without writing intermediate tensors to Global Memory.

**Implementation base:** The customer extended the optimized CrossEntropyLoss implementation in CANN's open-source ops-nn repository. The extension computes the auxiliary ZLoss and saves lseForZLoss for backpropagation. The two values reuse the log-sum-exp calculated for log_prob. Building on tested source code shortened development.

**Key changes**

1. Host code retains the existing partitioning strategy and allocates two temporary buffers during tiling for ZLoss and lseForZLoss.

![tiling_buffer_allocation](images/tiling_buffer_allocation.png)

2. Kernel code partitions ZLoss and lseForZLoss work across cores.

![zloss_multicore_partition](images/zloss_multicore_partition.png)

3. Kernel code computes ZLoss and lseForZLoss using the log-sum-exp already calculated for log_prob.

![zloss_lse_computation](images/zloss_lse_computation.png)

4. Kernel code writes the ZLoss and lseForZLoss outputs to GM.

![zloss_output_writeback](images/zloss_output_writeback.png)

**Performance:** Replacing the small vector operators with the fused CrossEntropyLossWithZLoss operator on A2 at batch size 8,192 improved forward performance by 4.37×, backward performance by 8.39×, and average compute performance by 6.26×. Integration improved end-to-end MoE training efficiency by 5.2%, relieving the loss calculation bottleneck near the end of the pipeline.

![fused_operator_performance_comparison](images/fused_operator_performance_comparison.png)

**Upstream Contribution**

After validation, the customer submitted the implementation upstream through a PR. The code is at <https://gitee.com/ascend/cann-ops/tree/master/src/contrib/loss/cross_entropy_loss_with_zloss>. The article notes a planned move to <https://gitcode.com/cann>. The contribution provides a reference for adapting CANN operators to customer workloads.

**Reusing and Contributing Open-Source Operators**

CANN's operator library provides a starting point for workload-specific implementations. Developers can adapt existing code with Ascend C and contribute reusable optimizations upstream for others to build on.
