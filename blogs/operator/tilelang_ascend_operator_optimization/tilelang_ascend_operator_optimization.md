# Optimizing TileLang-Ascend Operator Performance

## Introduction

operator performance optimization was key to overall training and inference efficiency in the AI large model age.

TileLang is an domain-specific language (DSL) for high performance operator development, using a simple intuitive programming paradigm that allows developers to describe computational logic in close mathematical expression. TileLang has significantly lowered the development threshold compared to the traditional handwritten operator development, enabling developers to achieve higher performance operator development and excellence more efficiently.

TileLang-Ascend is a high performance operator development framework for Ascend NPU that provides a strong performance optimization capability while maintaining usability. Through built-in optimisation language (e.g.) `T.pipelined`、`T.tile` (e.g.) and automation optimization strategies that allow developers to easily achieve advanced optimization techniques such as internuclear pipeline, nuclear parallel, memory permanent, etc., without the need for manual preparation of complex synchronization and scheduling codes. This design concept of "high-level abstract + bottom optimization" makes performance optimization on TileLang-Ascend both efficient and easy.

This text presents the system's contents under the TileLang-Ascend framework. operator Performance optimization methodology with Flash Attention (FA) and Sparse Flash Attention (SFA) operator For example, the practical application and significant impact of the optimisation approach are demonstrated.

## 1.Performance optimization methods

### 1.1 Let's get the monoliths fast enough, then talk about multi-nuclear synergy.

In TileLang-Ascend, operator performance optimizes in two natural layers: C/V intranuclear optimisation (if single core is fast enough) and C/V internuclear optimization (multi-nuclear power is not efficient in parallel).

Why do you usually choose to do it first? The reason is practical: if the single core itself has a lot of bubbles and waits, it's between the cores. pipeline Any design will be delayed-- slow. pipeline Hurry up. pipeline The optimisation space was locked to death before it opened. Conversely, once the single kernel is fully filled, the effect of internuclear pipeline will be fully released.

| Optimizing the level | Core issues | Typical method |
| --- | --- | --- |
| C/V Nuclear (Intra-Core) | Can single kernel calculations and removals overlap adequately? | Cube Nuclear L1 Permanent, MultiBuffer, Vector Nuclear Num_steps quantization |
| C/V Nuclear (Inter-Core) | Between Cube and Vector pipeline Can you hold on? | Num_steps |

### 1.2 optimization is not an action, but a closed ring

Performance optimization is not a "checking of a couple of means" but a "checking for change" loop:

```
Benchmark → identify the bottleneck → tune → measure the improvement
      ↑
      └──────────────── repeat ←───────────────────────┘

```

Specifically, four steps:

1. Establish a baseline: get initial performance data from the project and clarify the current version of the time-consuming distribution.

2. Positioning bottlenecks: whether to determine whether the bottlenecks arise mainly from kernel computing, data movement, or nuclear synchronisation and scheduling .

3. Implementation optimization: select the most appropriate means around the main bottlenecks, avoiding a one-time over-optimization and influencing the positioning of problems.

4. Validation of benefits: Compare performance changes before and after optimization, confirm whether the benefits are stable, and check whether new bottlenecks are introduced.

After several rounds, performance is reduced to a more stable state.

### 1.3 Three principles, running through

In its practical implementation, the recommendations have been structured around the following three principles:

| Principles | Annotations |
| --- | --- |
| Cover it up. pipeline | It'll take a while. pipeline Use as much time as you can. pipeline Cover it. |
| Reduction of bubbles | Optimizing task layout and reducing internuclear waiting time |
| Sink to Single Bound | Optimize to a single type if desired pipeline bound |

## 2. Nuclear optimization

### 2.1 Dobuffer: Move and calculate. Stop running.

Cube or Vector can open multiple buffers, for example, in the case of Vector, and calculate the queues, MTE2 and MTE3 rows, which are independent and naturally parallel. Many Buffer uses this feature to divide the data into multiple parts, allowing the CoppyIn, Compute, and CoppyOut to stagger, for example:

```
Serial mode:
  — — — — — — — — — — — — — — — — — — — — — — — — — — — —
  [MTE2][VEC][MTE3][MTE2][VEC][MTE3]

Double Buffer:
  — — — — — — — — — — — — — — — — — — — — — — — — — — — —
  buffer0: [MTE2][VEC][MTE3]
  buffer1:       [MTE2][VEC][MTE3]

```

The principle is simple: buffer0 and buffer1 use different address space, and when buffer0 does Compute, buffer 1 can move into the next data, the time to move is "hidden" behind the calculation, and the waiting time for the Vector unit is directly reduced. More buffer numbers could also be selected on the basis of the total data available on the basis of the number of loops, but as the number of buffers increases, so will the space occupied.

### 2.2 Cube Nuclear: L1 Residential, pipeline trying to optimize to a single bood

When Cube turns on the matrix, the L1 capacity is limited, and the Q/K/V matrix is not always available. This is the time to choose: to have the highest rate of reuse in L1, to move only other matrices in batches and to reduce the number of moves between GM↔L1.

In the case of FA operator, common strategy:

| Policy | Conditions of application | Practice |
| --- | --- | --- |
| Large Reuse | L1 Rich | Q Continues multiple fundamental blocks in L1 with KVs at a time |
| Small Reuse | L1 nervous. | Q Keep only one basic block, save space |

Select which of the permanent residences is based on the operator access mode, and then the KV will be permanently resident, with similar effects.

After permanent residence, the next step is to absorb a single Bound. In ideal condition, Cube, there should be only one left on the core. pipeline It's a bottleneck. The rest. pipeline It's all covered up:

```
Pre-optimal (pipeline lines):
Timeline →
MTE:  [==]        [==]
M:          [===]      [===]
FIX:                         [==============]

Optimize after (FIX as Bound, MTE and M is hidden by it):
Timeline →
       |- One FIX cycle -|
MTE:  [==]                      ← Hidden by FIX
M:           [===]              ← Hidden by FIX
FIX:  [=============]           ← Bottleneck stage

```

When both MTE (handling) and M (mixing) are covered by the FIX phase, there's only one bottleneck for the system. pipeline The judgement that optimisation (currently FIX) can lead to further performance enhancement is critical and determines which direction of optimization is valid.

### 2.3 Vector core: merge to quantization+ command

Victor's frequent bottleneck is scalar, which is responsible for measuring and process control, and it's blocking the entire process. pipeline, so the optimal direction is clear: replace the scalar loop with a tile operation and allow a batch of data to be processed at once.

```
# Before optimization: operation m_i-element-by-element scalar
for h_i in range(block_M // 2):
    T.tile.sub(acc_s_ub[h_i, :], acc_s_ub[h_i, :], m_i[h_i])

# After optimization: once wildcast + once tile operation
T.tile.broadcast(m_i_2d, m_i, tmp_ub)
T.tile.sub(acc_s_ub, acc_s_ub, m_i_2d)

```

After the reduction, scalal can be further consolidated to reduce the number of orders issued:

```
# Before optimization: two directives
T.tile.mul(acc_s_ub, acc_s_ub, sm_scale)
T.tile.sub(acc_s_ub, acc_s_ub, m_i_2d)

# Optimized: One axpy done
T.tile.axpy(acc_s_ub, m_i_2d, sm_scale)

```

The number of dispatches under the command directly affects the scheduling cost of the Vector module. Especially in high-frequency cycles, one less command, one less per round. scheduling The beats, which accumulated to help improve performance, were also very helpful.

## 3.Interkernel optimization: pipeline efficiency upgrade for Cube and Vector

When the core is done, the next bottleneck usually moves to the connection between Cube and Vector. CV Integration operator The following order is suggested: pipeline Good, good, good. pipeline Deepness – Lowers the cost of synchronisation between nuclears.

### 3.1 num_staps adjusted: Control pipeline depth to reduce bubbles

`T.Pipelined`is the pipeline cycle original for TileLang-Ascend, used to organize the ordinary cycle into an overlapping execution`producer/consumer`pipeline . The Cube core is usually used as a C/V internuclear pipeline scene`producer`, write the intermediate result to workspace; Vector Nuclear as`consumer`, read the results from workspace and continue processing.

`num_stages`Organisation`producer`and`consumer`The maximum number of buffers available between them determines how many intermediate results versions this pipeline can keep simultaneously. Suitable.`num_stages`It increases the overlap of tasks before and after assignments and reduces the waiting time between Cube and Vector.

For CV integration operator, when there are more task blocks involved in pipeline and when the C-V nuclear implementation time is uneven`num_stages`Can reduce bubbles:

![num_stages_pipeline_optimization](images/num_stages_pipeline_optimization.png)

### 3.2 Synchronization between Nuclears

Too frequent synchronization between nuclears increases Scalar's control costs and is easy to show.`scalar bound`; However, the low number of synchronizations may reduce the parallelity between the C/V nuclears, resulting in loss of performance. A better number of synchronizations should be selected, taking into account simultaneous costs and parallel benefits, while ensuring correctness:

```
# Prior to optimization: synchronise each task
for i in range(n):
    process()
    sync()

# After optimization: Synchronize after multiple tasks
for i in range(n):
    process()
    if i % 2 == 1:
        sync()

```

If it is confirmed that synchronization between nuclears is time-consuming, the performance gain of the cross_interval parameter can be increased, starting with a frequency that can be tested from "one synchronization for each 2 mission" and then adjusted according to the profiling, the principle is the same as that of the previous overlap rings: change one variable, measure a round of data, confirm that the direction is right and continue.

## 4.Practical case one: Flash Attention operator optimization

Flash Attention is the core of the Transformer model operator, whose performance directly affects model training and inference efficiency.

### 4.1 performance test

Enter parameter definition:

| Parameters | Value | Annotations |
| --- | --- | --- |
| B | 1 | Catch Size |
| Q_N | 12 | Query Sequence Length |
| KV_N | 1 | KV sequences |
| D | 128 | Hide layer dimensions |
| S | 32K/64K/128K | Sequence Length |
| block_size | 128 | Block Size |

Optimal performance result:

| S | Ascend C | TileLang | Performance percentage (Ascend C/TileLang) |
| --- | --- | --- | --- |
| 32K | 37555u | 46643u | 80.52% |
| 64K | 149578u | 185188u | 80.77% |
| 128K | 600018u | 741211u | 80.95% |

### 4.2 Optimization strategy and benefit analysis

For FA operator, we have adopted the following optimized combinations:

1. L1 Memory permanent: The Q Matrix continues multiple blocks in L1, reducing GM access

2. Command quantization: Convert scalal operations to tile operations, reducing scalar commands -- original Ascend C operator  36%

3. MultiBuffer: Nuclear pipeline parallel, masking data movement delays

4. Elimination of nuclear redundancy: --- Original Ascend C operator  50%

5. T. Pipelined Original: Open Nuclear Room CV pipeline, maximize the Cube and Vector nuclear parallels, adjust the Num_staps to 8 --- Original Ascend C operator  60%

6. Optimizing the number of simultaneous distributions between nuclears: one sync between nuclears for every two missions -- original Ascend C operator  72%

7. Less command: use axpy instead of mul and sub, and lower number of orders sent -- original Ascend C operator  80%

### 4.3 Optimization

Systemic optimization, FA operator Ascend C was achieved with the high development efficiency of TileLang operator  80%, mixed programming mode operator  60% .

| Optimise entry | L1 Permanent Memory | Command quantization | More Buffer | Elimination of redundancy in the core | CV pipelined | Optimize the number of synchronised distributions between the cores | Reduction in the number of commands | Performance (A3) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| flash_attn_bhsd_expert_h16_d128.py | √ | √ | √ | √ | √ | √ | √ | 80% |
| flash_attn_bhsd_auto_pipeline_h16_d128.py | √ | √ | √ | × | √ | × | √ | 60% |

operator Achieved:https://github.com/tile-ai/tilelang-ascend/tree/ascendc_pto/examples/flash_attention/fa_opt

## 5.Practical Cases II: Sparse Flash Attention operator optimization

Sparse Flash Attention (SFA) is the core attention mechanism introduced in DeepSeek v3. 2. This section shows the complete optimization path from the baseline version to the extreme optimisation version.

### 5.1 performance test

Enter parameter definition:

- T=1, B=1, Q_N=128, KV_N=1

- D=512, D_rope=64

- sparse_size=2048, block_size=128

Three sets of testsshape (only different on KV_S):

| Numbering | KV_S | Annotations |
| --- | --- | --- |
| shape0 | 2560 | Short Sequence |
| shape1 | 6400 | Medium Sequence |
| shape2 | 48000 | Long sequence |

### 5.2 Optimization strategy and benefit analysis

Take the example of kv_s=2560shape:

Phase I: Baseline  Developmenter (performance enhancement 42%)

By optimising the Broadcast, multiple instructions are combined to reduce the cost of the instructions. At the same time, for discrete memory access, the kvgather is removed as a continuous memory and the performance is raised from 602 to 347.

Phase 2: Developer  T. Pipelined (Emergency 63%)

Introduction of rarity memory access optimization and CV pipeline, use `T.pipelined` The original language opens the pipeline between the Cube and Vector Nuclears. Performance was raised from 347 to 127.

Phase III: T. Pipelined  no_cv_pipeline (performance enhancement 14%)

Increases the size of the Gath Kv and Copy out data per round by increasing s2-size (64→ 256) to facilitate memory access-sprawl; At the same time, increasing the size of the base block would further enhance the Cube side computing efficiency. Performance was raised from 127us to 109us.

### 5.3 Optimization

From the baseline to the optimal version, the overall performance has been enhanced to 82% (602us § 109us), which has fully validated the validity of the systematization methodology. On the tilelang-ascend warehouse, we have provided four versions of progressive optimization:

| Documentation | Fixed Core | S2-size | kvgather with continuous removal | Astro-copy/kernel manual sync | Ping-Pong | CV pipeline | Broadcast optimization. | AXPY Optimization | Performance data (A3) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sparse_flash_attn_pa_baseline.py | √ | 64 | × | × | × | × | × | × | 602us |
| sparse_flash_attn_pa_developer.py | √ | 64 | √ | × | × | × | √ | × | 347us |
| sparse_flash_attn_pa.py | √ | 64 | √ | √ | √ | √ | √ | √ | 127us |
| sparse_flash_attn_pa_no_cv_pipeline.py | √ | 256 | √ | √ | √ | × | √ | √ | 109us |

- sparse_flash_attn_pa_baseline.py:https://github.com/tile-ai/tilelang-ascend/blob/ascendc_pto/examples/sparse_flash_attention/bench_sfa/sparse_flash_attn_pa_baseline.py

- sparse_flash_attn_pa_developer.py:https://github.com/tile-ai/tilelang-ascend/blob/ascendc_pto/examples/sparse_flash_attention/bench_sfa/sparse_flash_attn_pa_developer.py

- sparse_flash_attn_pa.py:https://github.com/tile-ai/tilelang-ascend/blob/ascendc_pto/examples/sparse_flash_attention/bench_sfa/sparse_flash_attn_pa.py

- sparse_flash_attn_pa_no_cv_pipeline.py:https://github.com/tile-ai/tilelang-ascend/blob/ascendc_pto/examples/sparse_flash_attention/bench_sfa/sparse_flash_attn_pa_no_cv_pipeline.py

- operator Achieved:https://github.com/tile-ai/tilelang-ascend/tree/ascendc_pto/examples/sparse_flash_attention/bench_sfa

## VI. PERFORMANCE CHECKLIST

In the process of actual optimization, it is recommended that the following list be examined on a case-by-case basis:

- Collect msprof performance data

- Analysis of C/V Nuclear Time Ratio

- Try different. `num_stages` Value

- Check L1/L0 memory utilization

- Confirm Double Buffer is on.

- Optimize scalar. quantization

- Reduce unnecessary synchronisation between nuclears

## VII. FACTUAL ISSUES AND SOLUTIONS

| Phenomena | Possible causes | Solutions |
| --- | --- | --- |
| C. Bubbles. | V Nuclear takes time, num_staps too small | Increase num_steps |
| Memory overflow | Num_steps too big or buffer | Less fraction parameters |
| I'm gonna slow down. | Scalar overdos | Use T.tile to quantization |
| GM bandwidth not full | Inefficient data movement | Open L1 Permanent, Double Buffer |

## Concluding remarks

operator Performance Optimization is a systematic project that requires synergy of effort from both the inner and internuclear dimensions. This paper shows the path of complete optimization from methodological to practical, through two practical cases: FA and SFA. TileLang-Ascend provides the required performance-allocation capabilities while helping developers to increase their development efficiency. More developers are welcome to join in the construction of high-performance operator. The TileLang community has opened full examples, performance scripts and optimization guides to welcome experiences and contributions.

## Related resources

- TileLang-Ascend Programming Guide:https://github.com/tile-ai/tilelang-ascend/blob/ascendc_pto/docs/TileLang-Ascend%20Programming%20Guide.md

- TileLang-Ascend key feature document:https://github.com/tile-ai/tilelang-ascend/tree/ascendc_pto/docs/tutorials

- MindStudio Insight download:https://gitcode.com/Ascend/msinsight/releases/tag_MindStudio_26.0.0-alpha.1?isLogin=1
