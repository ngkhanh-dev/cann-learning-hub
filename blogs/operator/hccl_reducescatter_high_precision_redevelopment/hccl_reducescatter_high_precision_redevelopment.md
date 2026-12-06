# Improving HCCL ReduceScatter Accuracy

### Background

Large models use distributed computing to overcome single-device compute and memory limits. Communication across nodes can then limit performance. Huawei Collective Communication Library (HCCL) provides high-performance collectives for data and model parallelism within and across Ascend hosts.
A production workload used HCCL ReduceScatter with BF16 inputs and outputs and needed higher numerical accuracy. This article shows how to adapt the open-source implementation while preserving performance.

### ReduceScatter Overview

ReduceScatter comprises two steps:

- Reduce: Combine data at matching positions across all ranks.
- Scatter: Partition the reduced result so each rank receives one portion.
  In the diagram, ranks sum values with the same color (the same position). Each rank receives the reduced portion whose index matches its own rank.

### Baseline Implementation

HCCL ReduceScatter uses four steps:
 ① Copy each rank's input into its cclBuffer.
 ② Copy the required data at the matching positions from peer ranks to the local cclBuffer.
 ③ Sum the data with the **MTE3 unit**.
 ④ Copy the reduced result to the output buffer.
 
 ![reducescatter_original_workflow](images/reducescatter_original_workflow.png)

### Optimized Implementation

#### Numerical Accuracy

Provided the arithmetic stays within range, accumulating in FP32 improves numerical accuracy. The simplest change is to cast BF16 input to FP32 before ReduceScatter and cast the reduced FP32 output back to BF16, as shown below:

 ![fp32_cast_based_reducescatter_optimization](images/fp32_cast_based_reducescatter_optimization.png)

#### Performance

**1. Reduce copy overhead**
 In the baseline, Steps ①, ②, and ④ are copies. Casting at the operator boundary doubles the transferred data because those copies move FP32 instead of BF16. Since copying does not alter values, move the casts inside the operator, immediately before and after the reduction in Step ③. This retains FP32 computation without expanding the transferred data.

**2. Improve computation efficiency**
 MTE3 reduction is bandwidth-limited, and the new casts add work. Execute `Cast + reduction (Add) + Cast` on the AIV vector units to improve computation efficiency.

**3. Parallelize computation**
 The original MTE3 reduction processes a complete block. With AIV, split a block across multiple cores and compute the portions in parallel. The diagram shows the pipeline before and after a two-way split:
 
 ![reducescatter_parallel_pipeline](images/reducescatter_parallel_pipeline.png)

Smaller chunks shorten each operation and allow multiple AIV cores to work in parallel.

### Summary

The optimized ReduceScatter improved numerical accuracy with almost no performance change, meeting the workload requirements. The same approach can inform other HCCL operator optimizations.

HCCL repository: [HCCL](https://gitcode.com/cann/hccl)
