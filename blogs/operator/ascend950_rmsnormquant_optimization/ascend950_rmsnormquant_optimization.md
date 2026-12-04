# Staged RmsNormQuant Optimization on Ascend 950

CANN-samples are a pool of high-performance, field operator-based, field-based, practical models and system-based, aligned knowledge that is dedicated to providing developers with optimized and reusable methodologies and best practice codes. This series will continue to present typical examples from warehouses and share our thoughts and experiences in the operator optimization process.

> Experimental platform: Ascend 950PR (64 Vector Core Simulation Environment)
Specification:`x[4096, 8192] float16 → y[4096, 8192] int8`
Optimizing result: 7693us →49.0us, total acceleration over 157x

## Overview

This document documents the performance optimization process of Vector integrating operator RmsNomQuant on Ascend Assend950. RmsNomQuant is LLM inference & RmsNom Normalization and Int8 quantization The integration. operator, write back + read in by eliminating the middle result memory access Efficiency is better than separation. Optimize direct translation of the most basic formula, gradually identifying and eliminating each layer of performance bottlenecks, and ultimately achieving 157 Multiply performance acceleration.

Through this paper, readers will have the following:

- Performance modelling method for Vector operator - How to determine how to stop Memory Boud, Compute Boud and pipeline by profiling

- Four key optimization technologies: multi-nuclear parallel, memory stream (VF RegaPI), Double Buffer (pipeline overlap), full use of UB available space

- Optimizing the decision-making judgement logic - when to compress the computing link, when to turn on double buffering and when to increase the UB utilization

- Numeric optimisation method: two-point cumulative (Pairwise Application) and iterative rsqrt

Full text structure:

1. operator Numerical: formulae, operator characteristics, performance modelling base

2. operator Optimization practice: 7 step-by-step optimisation steps (Step 0 ~ Step 6), each step containing optimised objectives, code achievement, profiling data and bottleneck analysis

3. Overall benefits: summary of full-process performance data

4. Optimization strategy summary: optimized rhythm, bottleneck judgement rules, core technology extraction

## operator Implementation Rationale

### Function description

- operator function: Calculates RMS Normalization on line to input matrix, multiplied by the learning weight gamma, and then maps it to int8 output through the quantization parameter.

- Calculating formula:

$\text{RMS}_i = \sqrt{\frac{1}{r}\sum_{j=0}^{r-1}x_{i,j}^2 + \varepsilon}$

$\text{norm}_{i,j} = \frac{x_{i,j}}{\text{RMS}_i} \cdot \gamma_j$

$y_{i,j} = \text{clamp}\!\left(\text{round}\!\left(\text{norm}_{i,j} \cdot s + b\right),\ -128,\ 127\right)$

- Description of parameters:

| Variable Name | Description | Dtype | Shape |
| --- | --- | --- | --- |
| x | Input Matrix | float16 | (token_num, hidden_size) |
| gamma | Normalize weights | float16 | (hidden_size,) |
| scale | quantization Scale factor | float16 | (1,) |
| offset | quantization deviation | int8 | (1,) |
| y | Output Matrix | int8 | (token_num, hidden_size) |
| ε | Value Stabilised Constant | — | 1e-6 |

### operator Features

1. Inter-line independence: RMS per line relies only on its own data and is naturally suited to a line-by-line multi-nuclear parallel.

2. Line inside reduction:`hidden_size=8192`, the column direction cannot be broken at will, the median value of ReduceSum needs to be saved.

3. gamma cross line sharing: 4096 row shares the same gamma (16 KB).

### Performance Modelling

RmsNomQuant is a pure Vector operator, executed in a single kernel pipeline for MTE2 (GM→UB moving)→VEC (vector calculation) MMTE3 (UB→GM moving). Ideally, three pipeline to be executed in parallel, with the overall latency floor determined by the slowest pipeline phase:

$T_{\text{total}} = \max(T_{\text{vec}},\ T_{\text{mte2}},\ T_{\text{mte3}}) + T_{\text{overhead}}$

The follow-up optimization process is structured around three analytical dimensions, each corresponding to the core indicators that can be read directly from the profiling data as a capture of performance optimization.

#### pipeline Parallel

Core indicators:`aiv_vec_ratio`、`aiv_mte2_ratio`、`aiv_mte3_ratio`— VEC, MTE2, MTE3 pipeline by their respective time-consuming ratio.

There are two typical models for three pipeline relationships:

| Mode | Features | Basis of judgment |
| --- | --- | --- |
| Serial (pipeline pause) | VEC alternate with MTE2 without time overlap | vec + mte2 ≈ 100% |
| Overlap (pipeline Parallel) | VEC Parallel implementation with MTE2 with workload during the same cycle | vec + mte2 ≫ 100% |

In serial mode, the highest percentage of pipeline is the performance bottleneck:

| Bound Type | The bottleneck. | Basis of judgment |
| --- | --- | --- |
| Memory Bound | GM→UB Inadequate porter capacity | aiv_mte2_ratio significantly higher than other |
| Compute Bound | Ingestion deficiency in vector calculation units | aiv_vec_ratio significantly higher than other |

Optimization aims to promote pipeline Moving from a serial to an overlapping mode to an overlapping mode `vec + mte2 ≫ 100%`— that is, MTE2 moving in parallel with the VEC calculation for the same time period, using the time spent by one party to conceal the time spent by the other party.

Define dominant pipeline ratio (Dominant Pipeline Ratio) = max (on the basis of the three above-mentioned articles)`aiv_vec_ratio`, `aiv_mte2_ratio`, `aiv_mte3_ratio`). This indicator points directly to the type of bottleneck (VEC up to Compute Bound and MTE2 up to Memory Bound) in the serial mode, and the busiest pipeline in the time of the unit in the overlapping mode. This item is shown in subsequent Step performance tables and one of the objectives of optimization is to facilitate its achievement in an overlapping mode 80% Over.

#### Utilization of resources

Core indicators: bandwidth, IPC, nuclear. The location of the bottleneck pipeline requires further quantization the extent to which the pipeline utilizes hardware resources.

Bandwidth: TB/s of data actually completed per second by MTE2/MTE3 pipeline, through `bytes read and written / operator execution time` estimate. The current platform theoretical bandwidth ceiling is 1.6 TB/s. The further the bandwidth deviates from the theoretical ceiling, the greater the excavation space for portability efficiency.

IPC (Instructions Per Cycle): Number of commands processed per cycle by VEC pipeline. Directives such as Add, Mul support two launches with an IPC ceiling of 2; Instructions like ReduceSum support only single launch with an IPC ceiling of 1. The theoretical ceiling for the IPC as a whole depends on the mix of different types of commands in operator and needs to be analysed in conjunction with the specific realization.

Numerical: Number of Vector Cores involved in parallel calculations. The number of nuclears directly determines the computing and handling capabilities available, in separate parallels between the different nuclears.

The goal of optimization was to bring the utilization of resources closer to the theoretical ceiling.

#### Computation simplified

Core indicator: Removal reuse rate, calculation of reuse rate. This dimension cannot be observed directly from the profiling data and is analysed in conjunction with the operator formula - reducing redundant handling and computational operations by extracting the public factor, adjusting the calculation order, referring repeated handling to extra-cycle.

The goal of optimization is to reduce the overall load and calculation of operator without changing the mathematical syntax.

## Environmental preparation and compilation run

This is the first step of this document. `Samples/2_Performance/rms_norm_quant_story/src/` A separate source file below (`0_naive.cpp` ~ `6_binary_sum.cpp`), which can be independently compiled and run.

Compilation:

After installing the CANN environment according to the Repository README.md, compile the project root catalogue:

```
cd ~/cann-samples
cmake -S . -B build -DNPU_ARCH=dav-3510
cmake --build build --target rms_norm_quant_story

```

Execute simulations:

The performance data in this paper are obtained via a cansim simulation. Take Step 0 for example:

```
mkdir -p record && cd record/
cannsim record ~/cann-samples/build/Samples/2_Performance/rms_norm_quant_story/rms_norm_quant_0_naive -s Ascend950 --gen-report

```

Analyse pipeline:

Log directory after emulation is completed `report/trace_core0.json` Command pipeline record for 0 nuclear, through browser `chrome://tracing/` or Perfetto generates pipeline point maps (as tested below for pipeline or point maps). Later Step simply replaces the corresponding binary name.

![single_core_pipeline_trace](images/single_core_pipeline_trace.png)

Using this figure as an example, it can be observed:

1. Sitting horizontally represents the time order in which we are, and because of the simulation of pipeline, 1us actually represents the 1cycle of the Vector module.

2. The vertical coordinates describe the components. pipeline Swimming lane. Some of the components have multiple sub-tracks because of the existence of concurrent blocks that are staggered for clarity.

3. MTE2、MTE3、VEC pipeline Red, blue and orange, respectively.

4. PUSHQ is the swimming lane of the VEC function (VF), RVECEX/RVECLD/RVECST is the command actually executed in VF, i.e. each piece of VF in PUSHQ is the outer layer of all RVECEX/RVECLD/RVECST instructions in the same period.

![vector_function_ipc_estimation](images/vector_function_ipc_estimation.png)

A point-map can also be used to estimate the IPC situation in each section of VF. In short, box target VF RFECEX section, get all the commands, divided by the time-consuming statistics (the number of hours we take here is the number of cycles)

> Note: Command-level simulations are more expensive and time-consuming. It is recommended to use smaller inputshapes at the analysis stage to optimize the simulations and to achieve the target upgrades and then to actually validate them in the NPU upper board environment.

## operator Optimisation Practice

### Step 0 - Naive Baseline (7693 us)

Directly translates the mathematical formula into AscendC standard API without any optimization, first establishing a measurable baseline of exposed bottlenecks.

Means of implementation:

```
// src/0_naive.cpp
for (int64_t loop = 0; loop < tilingData_->a; loop++) {
    CopyInGamma();   // Gamma moved from GM to UB per round to participate in calculations
    CopyInX(loop);
    Compute();
    CopyOut(loop);
}

```

`Compute()` Each step of API calls in, the VEC module loads the source data from the UB into the register, performs the corresponding calculations, and returns the results to the corresponding destination in the UB:

```
Cast(gamma_fp32, gamma_fp16, r);
Cast(x_fp32, x_fp16, r);
Mul(rms_buf, x_fp32, x_fp32, r);
ReduceSum(reduce_buf, rms_buf, r);
Duplicate(rms_buf, reduce_buf, r);
Muls(rms_buf, rms_buf, r_inv, r);
Adds(rms_buf, rms_buf, epsilon, r);
Sqrt(rms_buf, rms_buf, r);
Div(x_fp32, x_fp32, rms_buf, r);
Mul(rms_buf, x_fp32, gamma_fp32, r);
Muls(rms_buf, rms_buf, scale, r);
Adds(rms_buf, rms_buf, offset, r);
Cast(y, rms_buf, CAST_RINT, r);

```

Performance data:

| Indicators | Value |
| --- | --- |
| Task Duration | 7693 us |
| Block Num | 1 |
| MTE2 bandwidth | 0.008TB/s |
| IPC | 1.10 |
| aiv_vec_ratio | 67.2% |
| aiv_mte2_ratio | 29.9% |
| aiv_mte3_ratio | 11.7% |
| vec+mte2 | 97.1% |
| dominant pipeline ratio | 67.2% (VEC) |

![naive_baseline_pipeline](images/naive_baseline_pipeline.png)

No overlap between the MTE2 and VEC on the point chart. twice per cycle (MTE2)`x` and `gamma`), of which `gamma` The same data was moved each time.

Diagnosis of problems:

1. `VEC + MTE2 = 97.1%`, the sum of the two is close to 100% and is typical of a serial pattern with a point chart showing a rotation between the METE2 and VEC without overlap;

2. The dominant pipeline ratio is 67.2%. Vector computation is the bottleneck, so this case is compute-bound.

3. The bandwidth utilization rate is extremely low and far from the theoretical bandwidth of hardware;

4. Only 1 Block, 63 Vector Core is available;

5. The IPC is low and requires inspection of the launch of vector instructions.

### Step 1 — Gamma preload (6790 us, 1.13x)

Optimizing thinking: Observation formula is known, gamma shares all token (line) and read-only. Step 0 and the gamma is being re-carried in each cycle-- 4096 It's the same one that's recycling. 16 KB data. By referring the gamma removal from the loop to the loop and placing it in the UB throughout the life cycle of operator, this redundancy is eliminated:

```
// Step 0                          // Step 1
for (loop) {                       CopyInGamma();
    CopyInGamma();       →        for (loop) {
    CopyInX(loop);                    CopyInX(loop);
    Compute();                        Compute();
    CopyOut(loop);                    CopyOut(loop);
}                                  }

```

Performance data:

| Indicators | Step 0 | Step 1 | Change |
| --- | --- | --- | --- |
| Task Duration | 7693 us | 6790 us | -11.7% |
| Block Num | 1 | 1 | No change |
| MTE2 bandwidth | 0.008TB/s | 0.009TB/s | A small lift. |
| IPC | 1.10 | 1.10 | No change |
| aiv_vec_ratio | 67.2% | 69.0% | Basic unchanged |
| aiv_mte2_ratio | 29.9% | 27.8% | A small drop. |
| VEC + MTE2 | 97.1% | 96.8% | It's still a string. |
| dominant pipeline ratio | 67.2% (VEC) | 69.0% (VEC) | VEC is still in the lead. |

![gamma_preload_pipeline](images/gamma_preload_pipeline.png)

Optimization effect: eliminated 4095 Secondary redundant MTE2 removal, MTE2 time-consuming as expected. As VEC and MTE2 remain a symbiotic model, overall returns are limited but provide the basis for follow-up optimization.

> Extended reflection: preloaded board weighing

> Preloading is not a zero cost: gamma is permanently located in UB and occupies approximately 49 KB (fp16 move into buffer + fp32 work buffer), which represents approximately 10% of the total UB. This space is no longer available to accommodate additional line data and will slightly compress the number of rows per loop that can be processed.

> The other side of the board is the gain - saving 4095 time, accumulated redundancy of approximately 64 MB, MTE2 handling, far exceeding the spatial cost in magnitude. In general, the loss or loss from preloading depends on the ratio of shared data to the UB capacity: the smaller the margin, the more negligible the space cost; When the amount of shared data is approaching half of the UB capacity, preloading would severely squeeze the processing space, leading to a steep increase in the number of loops and a single load that is not sufficient to fill the bandwidth, which is more reasonable at this point. In this case, the gamma only 16 KB and the plate clearly prefers the side of the earnings.

### Step 2 — Multi-kernel Parallel (113.6 us, 59.8x)

Optimizing thinking: Step 1's profiling data show the highest VEC share and is a current performance bottleneck. At the same time Block uses only 1, leaving 63 Vector Core free. Use inter-line independence to distribute 4096 lines evenly to 64 Block in parallel.

4096 lines are evenly distributed by row to 64 Vector Core, each nuclear process 64:

```
// src/2_multi_core.cpp — Init()
blockIdx_ = AscendC::GetBlockIdx();
if (blockIdx_ == AscendC::GetBlockNum() - 1) {
    curblockFactor_ = tilingData_->blockTail;
} else {
    curblockFactor_ = tilingData_->blockFactor;
}
xGm_.SetGlobalBuffer(x + blockIdx_ * tilingData_->blockFactor * r);
yGm_.SetGlobalBuffer(y + blockIdx_ * tilingData_->blockFactor * r);

```

Host code passed `<<<blockNum, 0, stream>>>` Starts 64 nuclears.

Performance data:

| Indicators | Step 1 | Step 2 | Change |
| --- | --- | --- | --- |
| Task Duration | 6790 us | 113.6 us | -98.3% |
| Block Num | 1 | 64 | — |
| MTE2 bandwidth | 0.009TB/s | 0.53TB/s | It's going up. |
| IPC | 1.10 | 1.10 | No change |
| aiv_vec_ratio | 69.0% | 65.8% | Basic unchanged |
| aiv_mte2_ratio | 27.8% | 29.0% | Basic unchanged |
| VEC + MTE2 | 96.8% | 94.8% | There's still a chain of conduct in the core. |
| dominant pipeline ratio | 69.0% (VEC) | 65.8% (VEC) | The VEC drops slightly. |

Parallel efficiency: real acceleration ratio `6790 / 113.6 = 59.8x`, the full core utilization rate is `59.8 / 64 = 93.4%`Close to ideal linear acceleration. The pipeline ratio remained essentially unchanged, indicating that the proceeds were derived entirely from parallel upgrades and that the single kernel had remained unchanged.

![multicore_parallel_pipeline](images/multicore_parallel_pipeline.png)

Optimizing effects:

1. VEC calculation speed for Block alone is constant and overall performance enhancement is achieved by parallel 64 Block processing;

2. From the original single Block move to the 64 Block move in parallel, the bandwidth utilization rate has been increased accordingly, but there is still some room for theoretical ceilings.

### Step 3 — Registration data stream (VF RegaPI, 84.1us, 1.35x)

Optimizing thinking: Step 2 profiling data show that VEC share is still the highest in parallel 64 kernels, indicating that single-nuclear VEC computing efficiency is key to further optimization. At this point, the IPC is only 1.10, the command level is not parallel enough, and the objective of this round is to upgrade the IPC indicator.

The abstract level of standard AscendC API is "UB to UB", each operation by default writes the result back to UB:

```
UB → registers → compute → registers → UB → registers → compute → registers → UB → ...

```

VF RegAPI（`__simd_vf__`) allows direct operation of vectors (`RegTensor`) to move the intermediate value over the register, thereby reducing the large number of UBs and data movement between the register:

```
UB → registers → compute → registers → compute → registers → UB → ...

```

```
// src/3_vf.cpp — ComputeRmsVf()
AscendC::RegAPI::Duplicate(vregReduceSum, 0);
for (uint16_t i = 0; i < vfLoopRNum_; i++) {  // r= 8192→ 128 cycle
    preg = AscendC::RegAPI::UpdateMask<float>(r);
    DataCopy<DATA_TYPE, DIST_UNPACK_B16>(vregXIn, xInAddr + i * VL_B32_SIZE);
    Cast<float, DATA_TYPE>(vregX, vregXIn, preg);    // Fp16 ffp32 in register
    Mul(vregXQuared, vregX, vregX, preg);            // %1 of the memory
    Add(vregReduceSum, vregReduceSum, vregXQuared, pregAll);  // Add to the register
}
ReduceSum(vregReduceSum, vregReduceSum, preg);
Sqrt(vregRms, vregReduceSum, preg);
DataCopy<float, DIST_FIRST_ELEMENT_B32>(rmsAddr, vregRms, preg);  // Write only one mark

```

128 Subcycle `vregReduceSum` Always added to the register and only ultimately wrote back to the UB.`ComputeNormQuantVf` Similarly, + quantization is all done on the register.

Performance data:

| Indicators | Step 2 | Step 3 | Change |
| --- | --- | --- | --- |
| Task Duration | 113.6 us | 84.1 us | -26.0% |
| MTE2 bandwidth | 0.53TB/s | 0.72TB/s | Small up. |
| IPC | 1.10 | 1.34 | Up. |
| aiv_vec_ratio | 65.8% | 54.5% | Down |
| aiv_mte2_ratio | 29.0% | 41.5% | Up. |
| VEC + MTE2 | 94.8% | 96.0% | Still basic string |
| dominant pipeline ratio | 65.8% (VEC) | 54.5% (VEC) | VEC is dropping significantly, approaching MTE2 |

![register_dataflow_pipeline](images/register_dataflow_pipeline.png)

Optimizing effects:

1. IPC upgrades from 1.10 to 1.34, individual VEC from Block calculates the toll up, and end-to-end time decreases accordingly;

2. The increased speed of the calculations by the VEC resulted in a more intensive handling of the MTE2 and an increase in bandwidth utilization.`aiv_mte2_ratio` The increase is the passive effect of a declining share of VEC, not an absolute increase in the time spent by MTE2;

3. The dominant pipeline ratio ratio from 65.8% to 54.5%, VEC to MTE2 is closer to 1: 1, which is the best time to open Double Buffer.

### Step 4 — Double Buffer（54.3 us，1.55x）

Optimization: Step 3 project data show that VEC processing speed has increased significantly, but `VEC + MTE2 = 96.0%`, MTE2 and VEC in Block are still executed in a series. The next goal is to adopt pipeline Overlapping, to enable MTE2 removal to be performed in parallel with VEC calculations.

Code only changes the number of buffers:

```
// src/3_vf.cpp               // src/4_double_buffer.cpp
static constexpr size_t       static constexpr size_t
    BUF_NUM = 1;      →           BUF_NUM = 2;

```

`BUF_NUM = 1` Move one batch, count one and move the next (single line);`BUF_NUM = 2` , the next catch has started moving (overlapping). API for AscendC Resource Management`TQue`) Manages such ping-pong scheduling automatically through abstract queues (EnQue, DeQue, etc.).

Performance data:

| Indicators | Step 3 | Step 4 | Change |
| --- | --- | --- | --- |
| Task Duration | 84.1 us | 54.3 us | -35.4% |
| MTE2 bandwidth | 0.72TB/s | 1.12TB/s | Small up. |
| IPC | 1.34 | 1.34 | No change |
| aiv_vec_ratio | 54.5% | 86.9% | Up. |
| aiv_mte2_ratio | 41.5% | 79.2% | Up. |
| aiv_mte3_ratio | 17.5% | 28.0% | Up. |
| VEC + MTE2 | 96.0% | 166.1% | Significant overlap |
| dominant pipeline ratio | 54.5% (VEC) | 86.9% (VEC) | First break. 80% |

![double_buffer_pipeline](images/double_buffer_pipeline.png)

Optimizing effects:

1. `VEC + MTE2 = 166.1%`, there is a significant overlap between two pipelines of the MTE2 and VEC, and a shift from a serial mode to a parallel mode within Block;

2. dominant pipeline ratio jumped from 54.5% to 86.9%, breaking through 80% for the first time - in an overlapping mode, MTE2 moves run simultaneously with VEC calculations, with both pipeline time ratios increasing significantly;

3. MTE2 move is no longer blocked by the VEC calculation cycle, with an increased frequency of moves and a further increase in bandwidth utilization.

### Step 5 — UB multi-line batch processing (49.0 us, 1.11x)

Optimizing thinking: Step 4 has achieved an pipeline overlap between MTE2 and VEC, but there is still a gap between the bandwidth (1.12 TB/s) and the IPC (1.34) theoretical ceiling. Step 4 in `ubFactor = 1`, handles only 1 rows per cycle, 64 times for single kernels, and the cost of recycling (command launch, queue scheduling) is higher in total time. Increasing the volume of data processed per round would allow for a flat share of fixed costs, while increasing bandwidth and IPC utilization.

#### UB Space Modelling

Meaning of ubActor:`ubFactor` is the number of rows that are processed in a UB cycle. Step 4 in `ubFactor = 1`, move only 1 line to UB for each round, so that the single kernel must be recycled 64 times. Step 5 aims to solve the maximum amount of UB space allowed `ubFactor`, allowing as many lines as possible to be processed per round, thereby reducing the number of loops.

The total space consumption of UB consists of two components:

$\text{UB}_{\text{total}} = \text{fixedSize} + \text{ubFactor} \times \text{linearCoef}$

- Fixed part (fixedSize): fp16 of gamma moves to buffer and fp32 resident buffers, size and size `ubFactor` Not at all.

- LinearCoef x ubActor: Input, output and intermediate result space required per line, with `ubFactor` Linear growth. Because it's open. double buffering （`BUF_NUM = 2`), the input and output buffer each requires two alternate uses.

Space requirements for buffer zones:

| buffer zone | Size | Annotations |
| --- | --- | --- |
| gammaInQueue_ | rAlign × 2B | gamma fp16 move to buffer (fixed) |
| gammaBuf_ | rAlign × 4B | gamma to float32 permanent UB (fixed) |
| xInQueue_ | rAlign × 2B × 2 × ubFactor | Enter float16, double buffering per line |
| yOutQueue_ | rAlign × 1B × 2 × ubFactor | Output int8, double buffering per row |
| rmsBuf_ | 4B × ubFactor | One float32 RMS mark per row |

of which `rAlign = 8192` The number of elements that are aligned to the line direction,`× 2` From `BUF_NUM = 2`（ double buffering ）.

corresponding code (`src/5_ub_utilization.cpp:438-442`）：

```
int64_t fixedSize = rAlign * (sizeof(half) + sizeof(float)) + BLOCK_BYTES;
//                 = 8192 × 6 + 32 = 49,184 B
int64_t linearCoef = rAlign * (sizeof(half)*2 + sizeof(int8_t)*2) + sizeof(float);
//                  = 8192 × 6 + 4 = 49,156 B
int64_t maxUbFactor = (ubSize - fixedSize) / linearCoef;  // ≈ 10

```

#### Three-storey cycle structure

Optimizes a three-tiered circular division of labour:

```
Parallel between cores: BlockIdx ( 64 Nuclear x 64 Line/kernel = 4096 Lines)
  └─ UB loop: ⌈64/10⌉ = 7 iterations (4 rows in the final iteration)
       └─ Within-row loop: ⌈8192/64⌉ = 128 iterations (VF vector segments)

```

Key mechanisms:`DataCopyExtParams.blockCount = ubFactor` Combine MTE2 DMA Transfers `ubFactor` Okay, not launch. `ubFactor` Sub-Independent DMA Request.

Performance data:

| Indicators | Step 4 | Step 5 | Change |
| --- | --- | --- | --- |
| Task Duration | 54.3 us | 49.0 us | -9.8% |
| MTE2 bandwidth | 1.12TB/s | 1.24TB/s | Small up. |
| IPC | 1.34 | 1.42 | Small up. |
| aiv_vec_ratio | 86.9% | 82.9% | A small drop. |
| aiv_mte2_ratio | 79.2% | 73.8% | A small drop. |
| aiv_mte3_ratio | 28.0% | 10.5% | -62.5% |
| VEC + MTE2 | 166.1% | 156.7% | Still high overlaps |
| dominant pipeline ratio | 86.9% (VEC) | 82.9% (VEC) | Maintained above 80% |

![ub_multirow_batch_pipeline](images/ub_multirow_batch_pipeline.png)

Optimizing effects:

1. (a) Cycles from 64 to 7, with a larger volume of data processed and a small increase in bandwidth and IPC;

2. dominant pipeline ratio 82.9%, which remains above 80%, but slightly lower than Step 4 — a decrease in the share of Scalar scheduling has led to a passive decline of the ratio of VEC and MTE2 and not a deterioration in efficiency.

49.0 us is the best for performance. Cumulative acceleration 157 times.

So, our 5 step performance was optimized, with the following aggregate data changes:

![rmsnormquant_performance_overview](images/rmsnormquant_performance_overview.png)

As can be seen, the enhancement of performance indicators (bandwidth, IPC, pipeline overlap, dominant pipeline ratio) is positively related to the end-to-end time-consuming decline, which can be used as an effective catch during performance optimization.

### Step 6 — Two-point add-ups + overlap rsqrt (49.5 us, this step is more precise)

Optimization objective: to improve the accuracy of the values, with performance largely unchanged.

Step 3 ~ 5, line squared and 128 times through float32 register `Add(vregReduceSum, vregReduceSum, vregXQuared)` Complete, make up a typical linear accumulation. machine accuracy for float32 $\varepsilon \approx 1.2 \times 10^{-7}$（$2^{-23}$) Linear cumulative floating point relative error threshold is $O(n \cdot \varepsilon)$- Yeah. $n=8192$The error is above bound. $10^{-3}$. This means that RMS values vary in a thousandth of a magnitude, which may lead to export deviations in the vicinity of the quantization boundary 1 Quant level, with large-scale inference amplifications. The root cause of the error is the incoherence of the floating point addition:$(a \oplus b) \oplus c \neq a \oplus (b \oplus c)$, each step of the linear add-up error is scaled up by subsequent action.

Two points added. The core idea is to reduce the depth of the chain of accumulation. Will be a length $n$ , the vectors are divided into two parts, and then merged:

$\text{Sum}(x_0, \ldots, x_{n-1}) = \text{Sum}(x_0, \ldots, x_{n/2-1}) + \text{Sum}(x_{n/2}, \ldots, x_{n-1})$

The ideal two-point-in-the-half adds up to the error line. $O(n\varepsilon)$Down to $O(\log n \cdot \varepsilon)$. This example will use a line 8192 elements from the folding point `binaryAddPoint` (a) The location is divided into two consecutive paragraphs (`r=8192` 4096) after two stages ReduceSum reduction - although not fully retraced, the depth of the chain has been removed $O(n)$The scale is significantly reduced.

![binary_reduction_workflow](images/binary_reduction_workflow.png)

There is no value dependency between data loading, squares and additions in the back and back periods, and compilers/hardware can launch these non-reliance instructions twice during the same cycle. I'm going to go to the bathroom. `LocalMemBar` After synchronisation, phase 2 will finalize the 64 metrics `ReduceSum`. Key Snippets:

```
// src/6_binary_sum.cpp — ComputeSquareReduceSum<true>()
// First half: x[0..4095]. Second half: x[4096..8191].
DataCopy<DATA_TYPE>(vregXIn1, xInAddr + loopA*rAlign_ + i*VL_B32_SIZE);
Cast<float>(vregX1, vregXIn1, pregAll);
DataCopy<DATA_TYPE>(vregXIn2,
    xInAddr + loopA*rAlign_ + binaryAddPoint + i*VL_B32_SIZE);
Cast<float>(vregX2, vregXIn2, preg);

Mul(vregXQuared1, vregX1, vregX1, pregAll);    // Previous Square
Mul(vregXQuared2, vregX2, vregX2, preg);       // Rear Square
Add(vregReduceSum, vregXQuared1, vregXQuared2, pregAll);  // add
ReduceSum(vregReduceSum, vregReduceSum, pregAll);          // reduction is a mark

```

The price is... `rmsBuf_` From `ubFactor × 4B` Increase to `ubFactor × 256B`，`ubFactor` From 10 to 9, the UB cycle has changed from 7 to 8, with minimal impact.

rsqrt. Normalization needs to be calculated $\text{rstd} = 1/\sqrt{\text{var}}$. Step 3 ~ The command chain used by 5 is:

```
// Step 3 ~ 5: Hardware Div + Sqrt
Sqrt(vregRms, vregReduceSum, preg);   // rms = √var
// . . . . . . . . . . . . . . . . ..
Div(vregNorm, vregX, vregRms, preg);  // norm = x / rms

```

Step 6 by Hardware `Div` + `Sqrt` Obtaining initial estimates $y_0 = \sqrt{1/\text{var}}$, and add a chain to add more precision to replace direct hardware with two rounds of Newton-Raphson `Div`/`Sqrt` Outcome.

Initial estimate:

```
Div(r, one, var, pregLoop);     // r = 1/var
Sqrt(y, r, pregLoop);           // y₀ = √(1/var) = rsqrt(var)

```

First round (Newton-Raphson):

$y_1 = y_0 \cdot \left(\frac{3}{2} - \frac{\text{var}}{2} \cdot y_0^2\right)$

```
Muls(t, var, float(-0.5), pregLoop);  // t = -0.5 * var
Mul(t, t, y, pregLoop);               // t = -0.5 * var * y₀
Duplicate(t1, 1.5);                   // ★t1 must preset 1.5 because the next step is to add synonyms, Mula
Mula(t1, t, y, pregLoop);             // t1 = 1.5 + t * y₀ = 1.5 - 0.5 * var * y₀²
Mul(rstd, y, t1, pregLoop);           // rstd = y₀ * (1.5 - 0.5 * var * y₀²)

```

`Mula(dst, src1, src2)` = `dst += src1 * src2`, achieve the multiplying of integration.

Second round (repair form Newton amendments): orders $e = 1 - \text{var} \cdot y_1^2$, amend the step $y_2 = y_1 \cdot \left(1 + \frac{e}{2}\right)$- This form is equal to Newton-Raphson formula algebra, but it is easier to operate directly on the register.

```
Duplicate(s, 1.0);                      // ★s must preset 1, as the following is the cumulative synonym, Mula
Muls(t3, var, float(-1.0), pregLoop);   // t3 = -var
Mula(s, t3, r, pregLoop);               // s = 1 - var* (1/ var) = 0 (r remains 1/ var)
Muls(t4, rstd, float(-1.0), pregLoop);  // t4 = -rstd
Mula(r, t4, rstd, pregLoop);            // r = (1/var) - rstd²
Mula(s, var, r, pregLoop);              // s = 0 + var*((1/var)-rstd2) = 1 - var*rstd2 = e (defect)
Mul(s, s, rstd, pregLoop);              // s = e * rstd
Mula(rstd, s, scalar1, pregLoop);       // rstd += e * rstd * 0.5

```

We'll have two rounds. 10 Article `Muls`/`Mul`/`Mula` Command. Compared to hardware `Div` and `Sqrt`(Delay usually) 10 + cycle), these instructions are delayed low and launchable in two vectors pipeline It can be effectively concealed. At the same time `ComputeNormQuantVf` Replace the sync with the following:

```
// Step 6: Div to Mul
Mul(vregNorm, vregX, vregRms, preg);  // norm = x * rstd = x / rms

```

Overlayed result `rstd`(reuse in code) `vregRms` Variable Name Storage) is already $1/\text{rms}$And by the closeness of the`Div` By `Mul` Replace.

Performance data:

| Indicators | Step 5 | Step 6 |
| --- | --- | --- |
| Task Duration | 49.0 us | 49.5 us |
| Cumulative acceleration ratio | 157.0x | 155.4x |

latency Increase 0.5 us (~ 1%) in the range of measurement errors. The double-cum-pressure has lowered the cumulative error, and the rsqrt overlap removes the reliance on hardware Div/Sqrt round-up error.

The figure below shows the two-point cumulative realization of the non-dependant command in the back and back of the same VF. `RV_VADD` and `RV_VCADD` Two vector instructions are executed in parallel at the same time) and this is the main reason why higher IPC values can be maintained and thus performance is not poor compared to the previous step.

![binary_reduction_dual_issue_pipeline](images/binary_reduction_dual_issue_pipeline.png)

## Overall proceeds

| Step | Core Actions | Duration (us) | Step acceleration | Cumulative acceleration |
| --- | --- | --- | --- | --- |
| 0 | Naive Baseline | 7693 | — | 1.0x |
| 1 | Gamma preload | 6790 | 1.13x | 1.13x |
| 2 | Multi-kernel Parallel | 113.6 | 59.8x | 67.7x |
| 3 | Register data stream | 84.1 | 1.35x | 91.5x |
| 4 | Double Buffer | 54.3 | 1.55x | 141.7x |
| 5 | UB Multi-line Batch Process | 49.0 | 1.11x | 157.0x |
| 6 | Two points added. | 49.5 | ≈1.0x | 155.4x |

## Summary of Optimization Strategy

### Optimize rhythm

The order of seven steps of optimization follows a core principle: positioning bottlenecks before advising on symptoms. There are three phases:

Phase I: Basic optimization with low input and high return (Step 1 ~ 2)

The code changes are small and the benefits can be directly expected. Step 1 refers read-only data to the loop, and Step 2 opens multinucleic parallels -- these steps do not require in-depth hardware details, but contribute the maximum acceleration ratio (67.7x).

Phase two: Deep optimization based on hardware understanding (Step 3 ~ 5)

This phase is premised on the premise that fundamental optimization has narrowed the bottlenecks from "resource idle" to "uninuclear efficiency". Step 3 Compresses VEC links through a memory stream, creating proportional conditions for pipeline overlaps in Step 4; Step 4 opens Double Buffer after VEC/MTE2 ratio close to 1:1, with the largest 1.55x acceleration in the acquisition phase; Step 5 Further excavation of UB space utilization, amortization of fixed costs. Three steps to form an evolutionary link of "compressing overstretch".

Phase III: Precision Improvement (Step 6)

After performance bottlenecks are achieved, the switch to numerical quality optimization. Double + overlap rsqrt improves the accumulation accuracy of float points and the quality of decompositions without retreating.

### The bottleneck judgment rule.

Step 2 → 3 → 4 There is a key judgement in the transition: when to start Double Buffer. This can be summarized as the following progressive rules:

> dominant pipeline ratio > 65% and VEC → VEC is a bottleneck, compressed computing chain (if replaced by RegaPI); dominant pipeline ratio down to 55%, VEC ≈MTE2 → close, with Double Buffer achieving pipeline overlap; dominant pipeline ratio Break 80%,`vec + mte2 ≫ 100%` • pipeline has fully overlapped and reduced fixed costs (e.g. increased UB utilization).

Among these are dominant pipeline ratio, which is the core quantization indicator for supporting judgements: it indicates the attribution of bottlenecks under the serial mode and the marking of pipeline in the overlapping mode (≥80%) has reached an efficient range. Early opening of Double Buffer had limited effect - the ratio of VEC to MTE2 was much higher, MTE2 was waiting for most of the time during the calculation of the VEC, with minimal overlapping gains. Step 3 first presses dominant pipeline ratio from 65.8% to 54.5% through VF optimization, and the ratio of VEC to MTE2 is close to 1:1, when the double buffering overlap efficiency is highest.

### Core technologies

1. Register Level Data Flow (VF RegaPI)

The abstract level of standard API is UB to UB, and each operation triggers one UB reading and one UB writing. VF RegaPI breaks this abstract and the developers directly control the vector register, with the intermediate value remaining throughout the cycle, and writing back UB only once after the cycle has ended. This replacement reduced the large number of redundant moves between the UB ↔ register, the effect of which was directly reflected in the upgrading of the IPC.

2. pipeline Timing Options for Overlapping

The benefits of Double Buffer depend on the matching of the workload of the two pipeline segments. Step 3 first compresses VEC to bring the ratio closer to 1: 1, Step 4 then opens double buffering to 1.55x faster. Compression and overlap — rather than direct overlap — are at the heart of this judgement. This rule can be extended to other Vector operator: When VECs are far higher than MTE2, preference should be given to optimizing the VEC links and to opening pipeline overlaps when the ratios are close.

3. UB Space Modelling

UB Utility optimization requires a distinction between fixed costs (e.g. gamma buffer zone, size versus size) `ubFactor` Irrelevance) and linear costs (e.g. x/y/rs buffer zone, as large as possible `ubFactor` Linear Growth, which creates the UB Space Equation:

$\text{UB}_{\text{total}} = \text{fixedSize} + \text{ubFactor} \times \text{linearCoef}$

`calcMaxUbFactor` The essence of the function is the maximum line capacity to solve at a given UB total. This model can be applied directly to other Vector operator - recalculating only to the actual buffer needs of operator `fixedSize` and `linearCoef`.

## References

rims_norm_quant Performance optimization guide and source code:`cann-samples/Samples/2_Performance/rms_norm_quant_story`。`README.md` Describes the performance optimization guide for step by step,`src/` Each Step in the directory corresponds to a separate file (`0_naive.cpp` ~ `6_binary_sum.cpp`), which can be compiled and run.

CANN-samples:

https://gitcode.com/cann/cann-samples
