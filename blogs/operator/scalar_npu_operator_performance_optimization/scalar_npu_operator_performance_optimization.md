# Diagnosing and Optimizing Scalar-Bound Operators on Ascend NPUs

## Summary

The Scalar unit in an Ascend NPU AI Core dispatches instructions and computes addresses. When Scalar becomes the bottleneck (ScalarBound), Cube, Vector, and MTE pipelines can stall. An analysis of Ascend 950 samples found that Cube and Mix operators were most affected, with a reported share above 97%. A high proportion of load/store instructions, typically above 30%, was the main contributor. These instructions often arise from compiler register spills.

The case studies on FusedInferAttentionScore and QuantBatchMatmul cover four techniques: (1) instruction-cache prefetching, (2) static LocalTensor construction, (3) replacing member variables with local variables, and (4) eliminating multiple levels of pointer dereferencing. Average Scalar time fell by 33% and 50%, respectively, and end-to-end performance increased by 15% and 10%. The article also provides 7 coding practices and a workflow for diagnosing ScalarBound.

## 1. Ascend AI Core Architecture

### 1.1 AI Core Architecture Overview

AI Core is the Ascend NPU compute unit. It uses multiple parallel pipelines to execute deep learning operators:

- Cube: Performs matrix multiply-accumulate (MMAD) and handles the core computation in Matmul, Conv, and FlashAttention.

- Vector: Performs vector computation, such as elementwise operations and reductions.

- MTE (Memory Transfer Engineering): responsible for data movement between different storage levels, divided into:

  - MTE1：L1 -> L0

  - MT2: External storage (GM/DRR) - > L1/UB

  - MTE3: L1/UB-> External Storage

- Sclar Unit: the main player of this paper, which is responsible for the calculation of the scale, the calculator of the address, the construction of the command parameters, and the distribution of instructions for other pipeline.

- FixPipe: L0C-> External storage/UB and data format conversion and reprocessing.

Each pipeline receives the command through the Issue queue, and multiple pipelines can be executed in parallel.

## 2. Profile of Scalar module

The Scalar Unit is the volume operation pipeline in AI Core, which is responsible for the calculation of the scale in operator, including: calculation of the memory access address, and the command parameters for the construction of units such as Vector/Cube/MTE.

In addition, Scalar is responsible for the distribution of instructions. Scalar will distribute the instructions to different directions according to the type of instruction, as shown in the figure below. pipeline Issue in the queue. For example:`CopyGmToUbuf`Instructions will be distributed to the Issue queue of the MTE2 module;`MMAD`Instructions are distributed to the Issue queue of the Cube module.

![scalar_instruction_dispatch](images/scalar_instruction_dispatch.png)

Scalar Command Distribution of Maps

> Since Scalar has the role of "centre" for the distribution of instructions, its performance directly affects the ability of all other pipeline to run at full capacity.

> If an pipeline Queue queue is full (as shown in the Vector module above), the back pressure prevents Scalar from moving forward.

## 3. Impact of ScalarBound on performance

### 3.1 Definition of ScalarBound

As mentioned above, the Scalar module distributes instructions for other pipeline units. Ideally, Scalar should be able to distribute the instructions to the Issue queues of pipeline in a timely manner so that all pipelines remain full in parallel.

This is known as ScalarBound when the Scalar module itself becomes a bottleneck in the timely distribution of instructions for other pipeline, resulting in bubble (free cycle) from pipeline.

### 3.2 ScalarBound for operator performance

The impact on performance of ScalarBound is reflected mainly at two levels:

Impact one: causing pipeline interruptions and destruction of command parallelism. Conv2D below operator In the case of the MTE2 and MTE1 the interval is greater. 1000 It's a cyclique. pipeline Visible bubbles with severe damage to command level parallel:

![conv2d_pipeline_stall](images/conv2d_pipeline_stall.png)

Examples of Conv2D pipeline interruption

Impact two: Scalar's own high time-consuming directly slows down operator total time-consuming. Even if the disruption effect on other pipeline is not considered for the time being, Scalar ' s own implementation will take a long time to cover. The following graph shows a time-consuming distribution of CatchMatmur operator pipeline each, in which Scalar spends 18155 cycles, far beyond the other pipeline:

![batch_matmul_pipeline_latency](images/batch_matmul_pipeline_latency.png)

CatchMatmul pipeline time-consuming distributions

## 4. SclarBound operator Status Analysis

### 4.1 Experimental Environment

| Item | Annotations |
| --- | --- |
| Chip Platform | Ascend 950 |
| CANN Version | 9.0 (specific version updated with publication) |
| Profiling Tool | msprof+cannsim |
| Total size by case | About 8000+ examples (with different shape/precision combinations) |

> Note: All performance data are collected on the basis of the specific environment mentioned above. Specific values may vary under different chip models or versions of CANN, but the optimization trends and conclusions are generic.

### 4.2 ScalarBound operator Statistics

We've counted the tests together. operator Use individual cases pipeline, the screening criteria are:

1. operator end-to-end total time > 10us (noise excluding minor cases)

2. Scalar has the highest percentage of total time spent on operator.

After a manual confirmation of the existence of ScalarBound, the distribution is as follows:

| Op Name | Count | Type Classification |
| --- | --- | --- |
| conv2dv2 | 160 | Conv |
| mat_mul_v3 | 152 | Matmul |
| conv3d_backprop_input_v2 | 142 | Conv |
| quant_batch_matmul_v3 | 127 | Matmul( quantization ) |
| conv3d_backprop_filter_v2 | 122 | Conv |
| fused_infer_attention_score | 96 | Mix(FlashAttention) |
| batch_mat_mul_v3 | 70 | Matmul |
| weight_quant_batch_matmul_v2 | 52 | Matmul( quantization ) |
| quant_batch_matmul_v4 | 39 | Matmul( quantization ) |
| conv2d_backprop_filter_v3 | 33 | Conv |
| conv3dv2 | 25 | Conv |
| extend_conv2d | 20 | Conv |
| flash_attention_score | 18 | Mix(FlashAttention) |
| conv2d_backprop_input_v2 | 16 | Conv |
| conv3d_transpose_v2 | 14 | Conv |
| flash_attention_score_grad | 10 | Mix(FlashAttention) |
| split_v | 9 | Vector |

> Count: The operator shows the number of cases in which ScalarBound is concentrated in the test (differentshape/configuration is counted as different cases)

Key findings: The FlashAttenance + Matmul + Conv class has a total of 1096, representing 99.2% of the total SclarBound case (1105). Vector class operator Not really. 1% .

Conclusion: Cube-type operator (Matmul/Conv) and Mix-type operator (FlashAttention) are areas of heavy disaster in ScalarBound and should be given an optimal focus. Vector-type operator ScalarBound issues are relatively unfocused (not to say that they do not exist, but that the Vector scene is not analysed in depth).

### 4.3 ScalarBound Reason Analysis

The three main causes of ScalarBound are:

| Reason | Description | Whether or not it's Scalar's own problem |
| --- | --- | --- |
| Load relies on blockage. | Sclar calculates the results of implementation that rely on the Load command (e.g., load data from the padding), and Sclar is unable to advance until Load is finished | Yes. |
| Compute too many commands | Scalar calculates too many commands to distribute as fast as other pipeline consumption rates. | Yes. |
| Counter-pressure jamming | One or more Issue queues are full, back-to-back blocking Scalar cannot continue distribution | Not normally (other pipeline bottlenecks) |

From the actual analysis of Cube/Mix operator, Load/Store command numbers generally exceed 30%, and inter-command RAW data reliance is the main reason for Scalar pipeline stal, most of which comes from waiting for the results of the Load command.

> Core conclusion: The key to eliminating operator SclarBound is not to reduce the number of Scalar ' s calculation instructions, but to effectively reduce the number of Load/Store commands.

### 4.4 Load/Store causes

The compiler uses the register to keep the variables as much as possible, but the number of hardware repositories is limited. When the number of active variables exceeds the number of available transmitters, the compiler must select a register and save its current value through the Store command to the memory, which is called the sender Spill. When the variable is needed again, the compiler reads the memory from the memory in the Load command.

> The memory is located in Global Memorial, and if dcache miss, Load needs hundreds of cycles to complete.

![register_spill](images/register_spill.png)

Cannot initialise Evolution's mail component.

The sender Spil process is not visible to programmers and is therefore easy to ignore in the operator development. However, the operator coding will significantly influence the decision on the distribution of the translator's register, which in turn will affect the frequency of Spill and the total amount of Load/Store command. The following coding mode can easily exacerbate the memory carrier Spill:

- Class membership variables are too many (each member is required to pass)`this`Pointer + offset access, increased memory pressure)

- Copy of structural variables (Load/Store triggers a large number of fields)

- Too long a variable life cycle (occupation of memory space for long periods of time and squeeze of other variables)

- Multi-level pointer dereferencing (each level of decitation introduces Load's chain of dependence)

The following graph shows the large number of Load/Store instructions introduced by a structural copying process:

![struct_copy_load_store](images/struct_copy_load_store.png)

Log/Store command for structure copy introduction

## 5. operator Scalar Optimization Practice

Based on two typical operators: FusedInferAttentionScore and QuantBatchMatmul, this section elaborates on targeted optimization tools and their effects, in conjunction with the root causes of Scalar performance bottlenecks.

> The selection was based on the following: these two operators represent the typical scenes of the Mix (FlashAttention, covering the Cube+Vector+MTE synergy) and Cube quantization (QuantBatchMatmul, command-intensive), respectively, and the larger scope of ScalarBound optimisation.

### 5.1 FusedInferAttentionScore

#### 5.1.1 Optimisation Tool

##### Tool 1: icche prefetch eliminate icche miss

Rationale: Analysis of the PC (Program Counter) address at the time of operator execution, which changes with cycle, identifies the location of the icache miss. When Scalar needs to load the command from I-Cache but the cache is missed, dozens to hundreds of cycle waits are generated.

Diagnosis: Draw a line "PC address vs Cycle". The horizontal red line appearing in the figure indicates that icche miss (PC address unchanged, indicating waiting for the command to be loaded) and the longer the red line is the longer the waiting time:

Before optimisation (with iache miss):

![icache_miss_before_optimization](images/icache_miss_before_optimization.png)

Diagnosis of icche misss

Optimization method: Inserts the icche prefetch command (through AssendC in prefetch API) at a key location in the code and loads the command to be executed in advance to I-Cache.

Applicable condition: The code is large (e.g., exceeding I-Cache capacity) and there is a scenario in the loop calling large functions.

After optimisation (icache miss total elimination):

![icache_miss_after_optimization](images/icache_miss_after_optimization.png)

After eliminating instruction-cache misses

> Note: The location and prefetch volume of icche prefetch need to be improved according to the actual code layout. prefetch waste bandwidth prematurely, and prefetch is too late to remove miss. It is generally recommended that 1-2 base block prefetch be called before the loop entry or function.

##### Tool two: static creation of LocalTensor

Principle:`TPipe::InitBuffer`A generic buffer management framework for AscendC supports dynamic allocation, status tracking and queue scheduling. However, in a scenario where the number of buffers such as FlashAttention is fixed and the address layout is known, the cost of Scalar (internal conditionality judgement, queue operation, etc.) of these generic capabilities is unnecessarily wasted.

Applicable conditions: Buffer layout is fully determined (number, size, deviation is known) during the compilation phase, with no dynamic distribution of needs.

Before optimisation, buffer passes`TBuf`and`TQue`Dynamic distribution:

```
for (int32_t i = 0; i < L1KVNumSacler; ++i) {
    pipe->InitBuffer(tmpBufL1KV[i], KV_L1_SIZE);
    L1KVTensorPingPong[i] = tmpBufL1KV[i].template Get<T>();
}

pipe->InitBuffer(tmpBufL1Q, Q_L1_SIZE);
L1QTensorPingPong = tmpBufL1Q.template Get<T>();

pipe->InitBuffer(tmpBufL1KRope, K_ROPE_SIZE);
L1KRopeTensor = tmpBufL1KRope.template Get<T>();

```

It's not a good idea.`LocalTensor`Created by Constant Direct Static, Type (`TPosition`) Manually specified with address deviation:

```
L1KVTensorPingPong0 = LocalTensor<T>(TPosition::B1, (Q_L1_SIZE + 2 * P_L1_SIZE) * 2, KV_L1_SIZE);
L1KVTensorPingPong1 = LocalTensor<T>(TPosition::B1, (Q_L1_SIZE + 2 * P_L1_SIZE + KV_L1_SIZE) * 2, KV_L1_SIZE);
L1KVTensorPingPong2 = LocalTensor<T>(TPosition::B1, (Q_L1_SIZE + 2 * P_L1_SIZE + 2 * KV_L1_SIZE) * 2, KV_L1_SIZE);

L1QTensorPingPong = LocalTensor<T>(TPosition::A1, 0, Q_L1_SIZE);
L1KRopeTensor = LocalTensor<T>(TPosition::B1, (Q_L1_SIZE + 2 * P_L1_SIZE + 3 * KV_L1_SIZE) * 2, K_ROPE_SIZE);

```

The rules for calculating offsets are:`start address = sum of preceding buffer sizes * 2`(by 2 because of ping-pong double buffering),`size = number of elements in this buffer`.

Effect: Change L1 level only,`TPipe::InitBuffer`The number of calls and implementation of cycles has declined significantly, with head-cost optimizations of about 900 cycles and end-to-end time-consuming optimizations of about 0.5us.

##### Tool III: Use local variables to improve local access to data

Principle:`ConstParam`Saves the parameters required during the FlushAttention calculation and is frequently accessed during the operator execution. It is by default a member variable of the class -- which means that the compiler (1) must pass through`this`Pointers + offset access; (2) Alias analysis does not rule out the possibility that other fingers can modify it; (3) After a cross-function call, you must reload from the memory. Together, these factors have led to a large number of Load directives.

Applicable condition: The parameter is used only for a single function (or a small number of internal functions) and does not need to be shared across multiple non-internal functions.

before optimization (`constParam`As class membership variable:

```
template <typename PFAT>
class PromptFlashAttentionNormalBNS1PreloadBasicApi {
    ...
protected:
    ...
    ConstParam constParam;
}

```

Optimize (renumbered local variables in function):

```
template<typename PFAT>
__aicore__ inline void PromptFlashAttentionNormalBNS1PreloadBasicApi<PFAT>::Init()
{
    ConstParam constParam;
    ...
}

```

Effects: Cube Nuclear Scalar is time-consuming to optimize 15%, Load/Store command numbers are significantly reduced and dcache misss are completely eliminated.

##### Tool four: optimized copy of tilingdata

Rationale: When Kernel starts, it is the practice to create a tilingdata object on a pad and then to insert the kernel into the pointed tilingdata memory block of the stack into the object. For a large operator (multiple fields, total size) of the FlashAttention type of tilingdata, the copying process will introduce a large number of Load/Store commands, resulting in a surge in operator head costs.

Optimization method: read the Tilingdata parameters directly through the kernel to save the transit process for copying.

Effect:

| Use Case Name | Head cost of software (prior to optimization, cycle) | Head cost of software (excerpt, cycle) | Optimized range |
| --- | --- | --- | --- |
| bf16_8_128_4096_512_bsnd_rope | 9060 | 4117 | -54.6% |
| BF16_FP4_E2M1_BF16_64_8_4096_128_GQA_KAnti_pto_noff_VAnti_pto_noff | 8626 | 4426 | -48.7% |

#### 5.1.2 Optimise Results

Below is a comparison of the end-to-end performance data of the 8 group according to the differentshape/configuration. Optimizes the average time spent by Scalar to decrease 33.22% (arithmetic average), end-to-end to increase 14.74%, and ScalarBound to eliminate it completely.

Table 5 - 1 UsedInferAttentionScore Optimization Pre- and In: cycle

| Total after optimization | SCALAR | CUBE | VECTOR | MTE1 | MTE2 | MTE3 | FIXPIPE | Total before optimization | ScALAR before optimizing | Scalar optimisation ratio | end-to-end Scale Up |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 19890 | 9979 | 5343 | 7273 | 6479 | 11084 | 974 | 1547 | 24408 | 14876 | 32.92% | 18.51% |
| 27432 | 14425 | 4867 | 7894 | 8001 | 16158 | 1336 | 2579 | 32400 | 19148 | 24.67% | 15.33% |
| 20250 | 9512 | 4419 | 6759 | 6330 | 10591 | 984 | 1617 | 25182 | 13293 | 28.44% | 19.59% |
| 20268 | 11077 | 2472 | 5885 | 6424 | 10122 | 818 | 1608 | 24210 | 14187 | 21.92% | 16.28% |
| 22212 | 8692 | 686 | 5159 | 1145 | 4989 | 1788 | 995 | 26208 | 12881 | 32.52% | 15.25% |
| 21240 | 9899 | 4444 | 7212 | 6245 | 10348 | 1053 | 1591 | 24354 | 14229 | 30.43% | 12.79% |
| 26820 | 8377 | 2844 | 4770 | 6043 | 9575 | 2110 | 1720 | 32166 | 16935 | 50.53% | 16.62% |
| 50832 | 13416 | 18230 | 18561 | 15372 | 16455 | 5803 | 8347 | 52704 | 24114 | 44.36% | 3.55% |

### 5.2 QuantBatchMatmul

#### 5.2.1 Optimisation Tool

##### Tool I: Use local variables to improve local access to data

Rationale: When local variables are used and defined to be as close as possible to the location in which they are used, the compiler is more likely to slow the variables into the register, significantly reducing the number of Load/Store commands.

Conditions of application: A life-cycle controlled scenario applicable to the use of parameters within a single calculation stage.

Before optimization: The code uses a God Class to save all parameters and creates class objects well in advance of the function entry. The variable life cycle runs through the function and the compiler tends to spill it out onto the pad.

Optimization: Defines the parameters required for the local structure to save calculations while streamlining the categories of membership variables:

```
using BlockMmad = Cmct::Gemm::Block::BlockMmadGmm<
        BlockMmadPolicy, AType, LayoutA, BType, LayoutB, CType, LayoutC, biasType, LayoutBias, L1Tileshape,
        L0Tileshape>;
using QbmmKernel = Cmct::Gemm::Kernel::QuantMmBatchPertile<ProblemShape, BlockMmad, BlockEpilogue, BlockScheduler>;
using Params = typename QbmmKernel::Params;
using QbmmTiling = typename QbmmKernel::QBMMTiling;

QbmmTiling qbmmParams{

    tilingParamsIn->params.batchC,
    tilingParamsIn->params.batchA1,
    tilingParamsIn->params.batchA2,
    tilingParamsIn->params.batchA3,
    ...
    ...
};

Params params = {
    {1, 1, 1, 1},
    {x, weight, y, bias},
    {y, scale, perTokenScale, nullptr, static_cast<uint32_t>(tilingParamsIn->matmulTiling.baseM),
     static_cast<uint32_t>(tilingParamsIn->matmulTiling.baseN),
     static_cast<uint32_t>(tilingParamsIn->matmulTiling.baseK), tilingParamsIn->params.groupSizeM,
     tilingParamsIn->params.groupSizeN, tilingParamsIn->params.groupSizeK},
    qbmmParams};
QbmmKernel qbmm;
qbmm(params);

__aicore__ inline void operator()(const Params& params)
{
    Run(params);
}

```

##### Tool two: eliminate the Tiling multilevel pointer dereferencing

Rationale: Each level of de-reference to multi-level needles introduces a Load command and there is a data-dependent chain between these Loads, which delays over-incrementation. The change to a value type of polymer structure removes the middle pointer jump.

Applicable condition: The parameter is read-only during the life cycle of the kernel or can be copied locally at the initialization stage.

before optimization (`matmulTiling_`Yes.`TCubeTiling`Type of group member pointer variable:

```
class MatMulPerBlock {
protected:
    const TCubeTiling *matmulTiling_;
};
isTailBL1 = (kInner + minStepK_) >= matmulTiling_->Kb;

```

Each visit`matmulTiling_`membership variable (e.g.,`Kb`We need to get to Load first. `matmulTiling_`Cannot initialise Evolution's mail component.`Kb`offset and Load `Kb`, the value of which is also Load, twice, and an additional add-on command is included in the middle:

![pointer_dereference_loads](images/pointer_dereference_loads.png)

Load command for multilevel pointer dereferencing

Optimized: by`tuple`Value variable of type`problemShape_`To store shape information:

```
using TupleShape = AscendC::Shape<int64_t, int64_t, int64_t>;              // m,n,k
TupleShape problemShape_;
Get<MNK_K>(problemShape_);

```

`problemShape_`is the value type (non-guide), and access to the membership variable takes only Load once:

![value_type_single_load](images/value_type_single_load.png)

Single Load Access Value Type Members

##### Tool III: Solve the problems of the arrays that render constant transmission ineffective

Rationale: similar to the FusedInferAttentionScore, this operator also tried to create it through static constants`LocalTensor`To reduce Scalar's command. However, actual tests found that Scalar was not time-consuming.

Each DataCopy call reads and checks the destination TPosition at runtime even when the value in LocalTensor<T>& dst is known at compile time:

![constant_propagation_failure](images/constant_propagation_failure.png)

Deactivation of constant transmission

The reason for this is that the categories contain group type membership variables (e.g.,`event_t eventIdV2Mte2[2]`）. When by dynamic subscript`x1ScalePingPongID_`When the array is visited, the compiler cannot determine the subscript and must assume that the array elements may be modified. As array members share the same structure's internal layout with other members, the compiler conservatively relinquishes the constant transmission and constant folding optimization of all members of the structure as a whole.

Conditions of application: triggers when there are several groups of members and other members requiring constant optimization in a class/structure. If the arrays are independent (not coexisting with other members that need to be optimized), the impact is limited.

Prior to optimization: Class variables include arrays that store sync eventsId for use in different buffer zones under the Ping-pong mode:

```
class MatMulPerBlock {
protected:
    event_t eventIdV2Mte2[2] = {EVENT_ID0, EVENT_ID1};
    event_t eventIdV2Mte3[2] = {EVENT_ID0, EVENT_ID1};
    uint16_t x1ScalePingPongID_ = 0;
}
SetFlag<HardEvent::V_MTE2>(eventIdV2Mte2[x1ScalePingPongID_]);
x1ScalePingPongID_ ^= 1;

```

Optimized: Remove the array type membership variable in the class and replace it with an independent target member:

```
class MatMulPerBlock {
protected:
    uint16_t x1ScalePingPongID_ = 0;
}
SetFlag<HardEvent::V_MTE2>(x1ScalePingPongID_);
x1ScalePingPongID_ ^= 1;

```

#### 5.2.2 Optimise Results

Below is a comparison of the end-to-end performance data of the 25 group according to the differentshape/configuration. Optimizes the average time spent by Scalar to decrease 30.3% (arithmetic average), end-to-end to increase 10.37%, and ScalarBound to eliminate it completely.

Table 5 - 2 QuantBatchMatmul

| Total after optimization | Optimize after SCALAR | Total before optimization | ScALAR before optimizing | Scalar optimisation ratio | end-to-end Scale Up |
| --- | --- | --- | --- | --- | --- |
| 7965374 | 1611787 | 8294647 | 2153329 | 25.15% | 3.97% |
| 10872031 | 2425274 | 12207123 | 3819802 | 36.51% | 10.94% |
| 5034884 | 1295635 | 5704961 | 1558552 | 16.87% | 11.75% |
| 65962366 | 8666010 | 71878373 | 16711983 | 48.15% | 8.23% |
| 4464038 | 1210496 | 5078586 | 1429136 | 15.30% | 12.10% |
| 7965374 | 1611787 | 8318603 | 2159788 | 25.37% | 4.25% |
| 3580631 | 1449553 | 3716591 | 1584385 | 8.51% | 3.66% |
| 11006577 | 2459560 | 12008279 | 3811651 | 35.47% | 8.34% |
| 16610969 | 2813659 | 17569001 | 4354076 | 35.38% | 5.45% |
| 20919479 | 3953740 | 22124823 | 5858260 | 32.51% | 5.45% |
| 40338010 | 6032413 | 43561074 | 10464468 | 42.35% | 7.40% |
| 15060759 | 2386686 | 16167320 | 3900448 | 38.81% | 6.84% |
| 5661563 | 1648400 | 6074752 | 2115224 | 22.08% | 6.80% |
| 4537665 | 1607619 | 5028119 | 2041225 | 21.24% | 9.75% |
| 5817233 | 1436143 | 5865284 | 1598135 | 10.13% | 0.82% |
| 4708601 | 1907522 | 6330356 | 2988020 | 36.16% | 25.62% |
| 56515161 | 7875640 | 60259530 | 14673669 | 46.32% | 6.21% |
| 8407417 | 3027709 | 11603878 | 5386442 | 43.79% | 27.55% |
| 2262011 | 958752 | 3027156 | 1533945 | 37.50% | 25.28% |
| 3240292 | 1084115 | 3264983 | 1168450 | 7.22% | 0.76% |
| 45299475 | 13069434 | 60964231 | 25882265 | 49.50% | 25.69% |
| 8495102 | 1968114 | 9244449 | 2824228 | 30.32% | 8.11% |
| 18927267 | 3084501 | 21381647 | 5501899 | 43.94% | 11.48% |
| 35455432 | 5011354 | 40085011 | 9478127 | 47.13% | 11.55% |
| 2358969 | 866393 | 2658785 | 1118957 | 22.57% | 11.28% |

## 6. Summary of optimized methodology

Chapter 5 shows two specific operator optimisation practices from which the chapter extracts generic optimization models, develops reusable methodologies and gives diagnostic processes.

### 6.1 Optimization model for extraction from practice

The following four types of common optimisation model can be summarized from the experiences of the FusedInferAttentionScore and QuantBatchMatmul:

| Mode | Core idea | Typical method | Reciprocal practice |
| --- | --- | --- | --- |
| Reduction of memory access | Reduction of Load/Store command and lower sender Spill | Local variables to replace membership variables; Static creation of LocalTensor; Remove Multilevel Pointers | 5.1 Tool XXIII; 5.2 Tool One Two Three |
| Improve Command Cache | Elimination of I-Cache Miss and guarantee of continuous supply of Scalar command stream | icache prefetch ; Simplification of codes; Circulation reduces code size | 5.1 Tool I |
| Improve Data Cache | Increase spatial/time locality of data access | The definition of variable is close to use; Avoid large structures; Reduce Data Copy | 5.1 Tool IV; 5.2 Tool I |
| Remove barriers to the optimization of compilers | Help compilers complete constant diffusion, constant folding, etc. optimization | Remove dynamic index arrays from structures; Replace the pointer type with the value type | 5.2 Tool II-III |

Priority recommendations for the modalities:

1. First, "Reducing memory visits": This is the direction where input output is highest, since Load/Store is the leading cause of ScalarBound (exceeding 30%), and the optimisation method usually involves only modifying the code structure and not involving arithmetic changes.

2. Second, concern is "eliminate barriers to the optimization of compilers: these problems are very hidden (unavailable to compilers acting programmers), but the cost of repair is generally low (modification of the membership variable type, adjustment of the structure layout).

3. The final processing of "cache/dcache associated optimization" requires diagnostics using the profiling tool (PC-Cyclé, cache miss) and repeated attempts are required for entanglement (prefetch location, prefetch volume).

### 6.2 ScalarBound diagnostic process

When operator is suspected to exist in ScalalarBound, the following steps are recommended for diagnosis and treatment:

```
Step 1: Collecting Profiling data
    └─ Tools: msprof or cannsim simulation
    └─ Command: msprof --application=./your_op --output=./prof_data
    └─ Output: per-pipeline timings, including Scalar, and instr_popped_log.dump

Step 2: Determining Scalar's time-consuming ratio
    └─ Inspect the cycle distribution across pipelines.
    └─ If Scalar time exceeds the other pipeline times, the operator may be ScalarBound.
    └─ For a more precise diagnosis, inspect the timeline for idle gaps on Cube or MTE.

Step 3: Analyse Scalar bottleneck type
    ├─ Use instr_popped_log.dump to calculate the proportion of load/store instructions.
    │   └─ Above 30% → inspect register spills in Step 4a.
    ├─ Plot PC versus cycle count to check for instruction-cache misses.
    │   └─ Long horizontal segments → inspect the instruction cache in Step 4b.
    └─ Inspect the branch misprediction rate.
        └─ High misprediction rate → investigate branch prediction in Step 4c.

Step 4: Targeted optimization
    ├─ 4a: Register spilling → review the code using the guidance in Section 7.
    │   ├─ Too many member variables? Replace them with local variables (7.4).
    │   ├─ Dynamically indexed arrays in structures? Eliminate the arrays (7.1).
    │   ├─ Multiple levels of pointer dereferencing? Use value types (7.6).
    │   ├─ Variables defined too early? Move declarations closer to use (7.5).
    │   └─ Expensive tiling data copies? Read the input arguments directly (Section 5.1, technique 4).
    ├─ 4b: Instruction-cache misses → prefetch instructions and reduce code size.
    └─ 4c: Branch prediction → separate regular iterations from tail tiles (7.2) and use explicit for loops (7.3).

Step 5: Validate optimization
    └─ Collect profiling data again and compare with the baseline.
    └─ Compare Scalar cycles, load/store instruction counts, and end-to-end time.

```

> Synergy between Scalar and other optimizations: before starting Scalar optimization, it should be confirmed operator This is the first time that the government has been able to use the technology to support the development of the technology. These issues should be addressed as a matter of priority if the smallness of the tiling particles leads to an overspending ratio of kernel start-up costs, or if the inappropriate move strategy of the MTE leads to low bandwidth utilization.

## 7. Scalar High Performance operator Encoding Principles

Based on the optimisation practice of chapter 5 and the methodological summary of chapter 6, this chapter extracts the coding principle of article 7 for Scalar high performance operator. Each principle contains three parts: "principle", "practice" and "negative/positive example".

> Core principles: The common objective of all principles is to help compilers to improve the allocation and constant diffusion optimization of their transmitters, thereby reducing the Load/Store directive and ultimately the risk of ScularBound.

### 7.1 Physician array in structure

Rationale

The array of members in the structure, if accessed through dynamic subscripts (wiring-time variables), will result in the failure of the Alias Analysis analysis of the compiler, thereby disrupting constant transmission and constant folding optimization.

Specific mechanisms: When the compiler cannot determine the exact value of the dynamic subscript, it must take into account the worst-case scenario - where the subscript may cross the border or, when calculated, properly point to other members of the structure. In order to ensure correctness, the compiler will abandon the constant transmission of all members of the structure and read it from memory.

If other structures include the structure (as members or successors), the failure of alias analysis spreads upwards and pollutes the parent structure.

Practice

- Splits the different elements in the array into separate marker membership variables

- If the synonym of the array is "multiple separate states", each state is named after a separate variable.

Example:

When the structure does not contain dynamic index arrays, the compiler successfully completes the constant folding and assigns the constant value directly to the sender:

![constant_folding_without_array](images/constant_folding_without_array.png)

Constant folding of countless groups

When using dynamic variables`index`Access structure arrays`obj_array[index]`At the time, the compiler can't be sure.`index`, conservatively compiled — abandon constant transmission and read from memory:

![dynamic_index_conservative_compilation](images/dynamic_index_conservative_compilation.png)

Conservative compiler with dynamic index arrays

quantization reference: in QuantBatchMatmul operator (5.2.1 Tool III), remove category`event_t`When arrayed, the example Scalar takes an average time to decrease 50%, in conjunction with other optimizations.

### 7.2 Cycle main tailings separated

Rationale

For Cube operators such as convolution and matrix multiplication, the reduction loop over K is usually the hottest compute path and runs for tens to hundreds of iterations. Handling the first tile, periodic events, and tail tiles with if statements in one for loop adds 3 branch checks per iteration, even though most iterations only need the main computation.

Scalar's branch forecaster is simpler, but it's a "false for most of the time, but occasionally true" model.`k == 0`、`k % N == 0`) The projected effect is poor. In the thermal path, the cost of failure of each branch forecast is magnified.

Practice

The single cycle is divided into three paragraphs:

1. Prologue (first block): only 1 time to handle initialization logic

2. Hot Loop (median segment): circular subject, zero branch, containing only pure calculations and parameter updates

3. Epilogue (end block): only 1 time to handle closing logic

Example:

Prior to optimization (single cycle, 3 branch judgements at each time):

```
__aicore__ inline void ReduceK_InlineChecks(KernelCtx* self) {
    uint64_t maxK = self->ctx.maxKInterLoop;
    for (uint64_t k = 0; k < maxK; k++) {
        if (k == 0) {
          SetInitialParams();
     }

        if (k % self->multiKAL1 == 0) {
            MTE2_LoadAL1();
        }
     UpdataParams(k);
        if (k == maxK - 1) {
            SetFinalParams();
        }
        compute();
    }
}

```

Optimized (triple segment, Hot Loop branch):

```
__aicore__ inline void ReduceK_ThreeStage(KernelCtx* self) {
    uint64_t k = 0;
    uint64_t maxK = self->ctx.maxKInterLoop;
    uint64_t segmentEnd = self->ctx.loadAkIter;

    if (k < maxK) {
        SetInitialParams();
        UpdataParams(k);
        compute();
        k++;
    }
    while (k < maxK - 1) {
        if unlikely(k == segmentEnd) {
            MTE2_LoadAL1();
            segmentEnd += self->ctx.loadAkIter;
        }
        while(k < segmentEnd) {
            UpdataParams(k);
            compute();
            k++;
        }
    }
    UpdataParams(k);
    SetFinalParams();
    compute();
}

```

Applicable conditions and concerns: When the number of loops is less (< 5 times), the increased volume of codes resulting from three-part splits may trigger I-Cache miss, which needs to be weighed.

### 7.3 Affordable writing loop code

Rationale

Scalar's branch forecaster is much less complex than the generic CPU.`if/else`Branches are often difficult to predict accurately. When operator passes the invisible state machine (e.g.)`while(iterate())`When a loop is combined with a return value control, each Tile switch triggers a large number of introspections, the deeper the nesting level, and the more frequent successive branch prediction failures (a Tile switch may trigger 3-5 consecutive mics.)

In addition, state machine functions (e.g.`Iterate`The size of the code is usually large (in hundreds of rows) to deal with the Tail and boundary conditions of various dimensions, which are easily triggered by I-Cache miss.

Showable.`for`The cycle has two advantages:

- Hardware level:`for`The loop jump without the branch forecaster (using a dedicated loop hardware) will not occur

- Compiler level: compilers are more likely to loop through the loop, loop out of the non-relationship variables, etc.

Practice

Replace hidden state cycle with visible multi-layered nesting`for`Circulation.

Example:

Prior to optimization (invisible state machine, complex control stream):

```
while (IterateMFirstMMode(self, enPartialSum)) {
   LoadAL1(...);
   IterateK(self, ...);
   FreeTensor();
}

template <class Intf>
__aicore__ inline bool IterateMFirstMMode(Intf *self)
{
    if (IterateL0MFirstMMode<Intf>(self)) {
        returntrue;
    }

    if ASCEND_IS_AIC_CONV {
        if constexpr (!Intf::groupOptPreloadFlag) {
            if (self->ctx.kAL1fullload) {
                self->ctx.queueAL1.FreeTensor(self->ctx.al1);
            }
        }
    }

    self->ctx.mAL1Iter++;
    self->ctx.loadAL1Flag = true;
    if (self->ctx.mAL1Iter != self->ctx.ddr2l1LoopM) {
        CalcMDirectionVar<Intf>(self);
        returntrue;
    } else {
        self->ctx.mAL1Iter = 0;
        CalcMDirectionVar<Intf>(self);
    }

    if constexpr (Intf::isConv3D) {
        self->ctx.dOutIter++;
        if (self->ctx.dOutIter != self->ctx.ddr2l1LoopD) {
            returntrue;
        } else {
            self->ctx.dOutIter = 0;
        }
    }

    self->ctx.batchIter++;
    if (self->ctx.batchIter != self->ctx.ddr2l1LoopBatch) {
        self->ctx.loadAL1Flag = true;
        self->ctx.loadBL1Flag = false;
        returntrue;
    } else {
        self->ctx.batchIter = 0;
    }

    // And then there's the multilayered judgment.
    returnfalse;
}

```

After optimization (obvious nesting for loops, code fully inlined and linear):

```
for (uint64_t nBL1 = 0; nBL1 < self->ctx.ddr2l1LoopN; ++nBL1) {
    for (uint64_t batch = 0; batch < self->ctx.ddr2l1LoopBatch; ++batch) {
        for (uint64_t mAL1 = 0; mAL1 < self->ctx.ddr2l1LoopM; ++mAL1) {
            self->ctx.nBL1Iter = nBL1;
            self->ctx.batchIter = batch;
            self->ctx.mAL1Iter = mAL1;
            CalcMDirectionVar(self);

            for (uint64_t nL0 = 0; nL0 < self->ctx.l12l0LoopN; ++nL0) {
                self->ctx.nL0Iter = nL0;
                self->ctx.loadBL0Flag = true;
                for (uint64_t mL0 = 0; mL0 < self->ctx.l12l0LoopM; ++mL0) {
                    self->ctx.mL0Iter = mL0;
                    self->ctx.loadBL0Flag = false;

                    // Perform actual calculation tasks for L0 layers
                }
            }
        }
    }
}

```

### 7.4 Use local variables as much as possible

Rationale

There are three essential differences between local and membership variables at the compiler optimization level:

(1) The ease with which the register is assigned

- Local variables: Active ranges are not normally called across functions (unless the address is taken), and compilers can accurately analyse their usage points. Many local variables may never enter memory and operate exclusively in the register.

- Member variable: belongs to an object and the compiler must pass`this`Pointers + offset access. Even if...`this`In the register, at least one memory access is still required for each reading and writing member variable (unless the compiler proves that the member can remain in the register for a long period of time — but this assumption is not usually allowed under alias analysis).

（ 2 The conservativeness of Alias Analysis

The compiler must ensure that the same variable is read twice and that the first reading cannot be repeated if there is an unknown writing in the middle.

- Local variables: If the address is not taken, the compiler knows that there is no other pointer to point to it and can boldly optimize multiple readings to the memory. For example...`x = a + b; y = a * 2;`Medium`a`It will not be accidentally modified in the middle, and it will be possible to stay in the memory.

- Member variable: Other codes may modify the same object by other points or references. The compiler usually cannot prove that the two points are not directed to the same object (i.e., the question of the "pointing aliases"), so that each reading of the membership variable may need to be reloaded from memory.

```
void foo(Point* p1, Point* p2) {
    p1->x = 10;
    p2->x = 20;   // If p1 = p2, p1->x is modified
    // The compiler cannot determine whether p1 and p2 point to the same object
    int v = p1->x; // Must read from memory again
}

```

(3) Behavior called across functions

- Local variable (no address taken): The compiler knows that the call function does not have an address for the variable, so that the local variable can safely call across functions in the register.

- Member variable: The compiler usually assumes that any external function may modify any member of the object (unless there is a member)`const`is a member function marked or a strict aliasing rule. After a normal function is called, the member variable's cache value is discarded and reloads from the memory.

```
struct S { int x; };
void use(S* s) {
    s->x = 1;
    some_func();   // The compiler does not know if some_fund will modify s->x
    int y = s->x;  // Reread s->x from memory
}

```

Practice

- Change the parameter frequently visited during the calculation from class member variable to local variable within function

- Local variables are defined before function entry or first use, and values are obtained by function parameter or initialization list

quantization reference: in UsedInferAttentionScore (5.1.1 tool III), only replace`constParam`From membership variable to local variable, the Cube nuclear scalar takes time to decrease 15%.

### 7.5 variable definition close to usage position

Rationale

The compiler needs to map the variables to the register. The longer the variable is active (Live Range), that is, from definition to last use of the code range, the longer it takes to occupy the memory.

- Cost of a long life cycle: Variables occupy a register for long periods and may not be sufficient when compilers encounter other variables and are forced to use the repository, Spill.

- Closeness to the effects of use: variables are defined before they are really needed and active status ends immediately after they are used. The short life-cycle variables may be directly using the temporary register, or even optimized.

Practice

Moves the definition of the variable to the line close to which it is first used, avoiding a concentration of all variables at the top of the function.

Example:

```
// Reverse: Defines prematurely, life cycle crossing 100 line code
void foo() {
    int a = 1;          // Life cycle starts with function
    // ... 100 lines of computation with multiple function calls ...
    printf("%d", a);    // It's the last one.
}

// Front: Close to use
void foo() {
    // ... 100 Line complex calculations...
    int a = 1;          // Close-neighbor Use Location
    printf("%d", a);
}

```

### 7.6 Avoid multilevel pointer dereferencing

Rationale

Multilevel (e.g., multilevel)`T`、`Struct* -> member*`This raises three questions:

（ 1 More. memory access Delay

Each level of interpretation is essentially a Load directive and there is data dependency between these Loads (the result of the previous Load is the address of the next Load), delaying the accumulation of the chain.

(2) Disruption of local access to data

The various levels of multi-level finger addresses may be scattered in different locations within the stacks, and each level of decitation may trigger a D-Cache miss. The single-level array (continuous memory layout) is much better localized through a cacheline prefetch element.

(3) composer optimization difficulties

- Pointer aliases problem: compilers are not sure if a level of content in the pointer will be modified by other writing operations, and each decitation must be reloaded from memory

- Call across functions: when multilevel points are passed as parameters, extracts from inside functions are not usually optimized

Practice

- Superseding multi-level fingers with polymeric structures of value type

- If parameters are read-only during the Kernel life cycle, a one-time copy to local value variable during the initialization phase

Example:

```
// Reverse: Multilevel Pointers, 2 Load per visit
class MatMulPerBlock {
protected:
    const TCubeTiling *matmulTiling_;  // Pointers
};
isTailBL1 = (kInner + minStepK_) >= matmulTiling_->Kb;  // 2 Load

// Front: Value type, 1 Load
using TupleShape = AscendC::Shape<int64_t, int64_t, int64_t>;
TupleShape problemShape_;  // Value Type
Get<MNK_K>(problemShape_);  // 1 Load

```

### 7.7 Avoid the use of superstructure

Rationale (1) Cache locality

D-Cache's cacheline size is 64 bytes. When the structure is too large, visits to different members may fall on different cachelines, resulting in an increase in the number of D-Cache misss. It is generally recommended that the size of the structure be kept within 64 bytes (1 cachelines), with a maximum of 128 bytes.

（ 2 ） register spilling

The compiler cannot fully place the superstructure into the register and must be assigned to the memory. Each interview member produces the Load/Store command.

(3) Pointing to introduce aliases

In order to avoid the cost of copying, large structures are usually passed through the pointer, but this introduces the problem of aliases - the compiler cannot determine whether the two points are directed to the same memory and therefore cannot be radically optimized.

```
void compute(struct Huge *a, struct Huge *b) {
    a->data[0] = 1;
    b->data[0] = 2;   // If a = b, the previous assigned value is overridden
    int x = a->data[0]; // The compiler must read again from the memory (b possible aliasa)
}

```

Practice

- Disassemble large structures into multiple small structures by function (each < 64 byte)

- Thermal path only retains the small structural pointers/references required at the current stage of calculation

- Consider local copy (value semantic) instead of pointer transmission to optimize compilers

## 8. Summary and the way forward

### 8.1 Core Conclusion

1. The essence of SclarBound is that there are too many Load/Store commands: the main reason for SclarBound is not that there are too many Scal calculations, but that a large number of Load/Store commands, caused by the sender Spill, blocked Scalar pipeline. The key to eliminating ScalarBound is to reduce Load/Store.

2. Cube/Mix operator It is a disaster-stricken area: statistical analysis shows that FlashAttention, Matmul, Conv, three categories operator For ScalalarBound. 97% Over. Vector-type operator's ScalalarBound issues are relatively unfocused.

3. The coding is based on the following coding patterns: there are too many variables in the class membership, the structure contains a dynamic index array, multilevel pointer dereferencing, the life cycle of the variable, etc., which prevent the compiler from assigning the memory and optimizing the constant transmission, and this is a direct incentive for Load/Store to do so.

4. Optimization effects are significant: two typical operator optimization practices show that Scalar can reduce 30%-50% and end-to-end performance enhancement 3%-27% by targeting code restructuring (not involving algorithmal changes).
