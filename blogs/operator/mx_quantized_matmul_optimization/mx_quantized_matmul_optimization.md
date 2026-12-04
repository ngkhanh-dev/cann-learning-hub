# Optimizing MX-Quantized Matrix Multiplication

CANN-samples are a high-performance, hands-on sample library provided by the CANN community, which is dedicated to providing developers with optimized methods and best practice codes that can be reused. This series will continue to present typical examples from warehouses and share our thoughts and experiences in the operator optimization process.

cann-samples：

https://gitcode.com/cann/cann-samples

## This paper will help you.

- Hardware acceleration mechanism to understand MX quantization: MX quantization achieves advantages over traditional quantization

- Mastering performance modelling methods: quantitative analysis of Bound types, targeting optimization, avoiding blinding excellence

- Understanding core optimization thinking: rationale and application of key strategies such as SWAT

- Understanding the TensorAPI paradigm: how to use Layout's simplified coordinates in abstraction and reduce code volume by 60%+

## operator Function Description

| Contrast | MXFP8 | MXFP4 |
| --- | --- | --- |
| A/B data type | float8_e4m3fn | float4_e2m1 |
| quantization Method | GroupSize= 32 _Other Organiser quantization | GroupSize= 32 _Other Organiser quantization |
| ScaleA/B data type | float8_e8m0 | float8_e8m0 |
| device memory Compressivity | About 50% decrease in memory occupancy compared to FP16/BF16 | About 75% decrease in memory occupancy compared to FP16/BF16 |
| Typical application scenario | The training scene, balancing speed with accuracy. | Model inference, focusing on device memory efficiency and inference speed |

Calculating Formula

## MX quantization Rationale

### Technical background

MX quantization is a grouping quantization program for GroupSize=32 with Scale type float8_e8m0. In effect, it is equal to the traditional PerGroup quantization; However, there are significant differences between the two at the level of realization:

| Feature | MX quantization |
| --- | --- |
| quantization Effects | Group quantization (Equivalent) |
| Scale particle size | Fixed GroupSize=32 |
| Means of implementation | Pure Cube Nuclear Calculator<br>Hardware automatically completes the Scale Multiplication |
| Usability | High<br>Only remove data to the specified buffer zone without Scale Multiplication Code |
| Performance impact | No additional expenses<br>Scale Multiply blends to MMAD command, zero extra time |
| Block Code | ~ 350 TensorAPI<br>Simple handling calculations based only on latout+coordinates |
| Scale coordinates calculation | Need manual alignment of coordinates on L0 Buffer |

### Hardware acceleration mechanism

The core advantage of MX quantization is that hardware support automatically operates on the Scale, bringing significant ease of use and performance enhancement. The traditional PerGroup quantization requires AIC (Cube) and AIV (Vector) to work together:

```
// Traditional PerGroup quantization: AIC+AIV co-processing (complex and performance limited)
// AIC (Cube Nuclear): Execute quantization Matrix Multiply
for (int g = 0; g < K/G; g++) {
    // MMAD calculation: quantization After A x quantization Back B, output int32 to L0C.
    MMAD(l0c, a_quantized[g], b_quantized[g]);
    // Fixpipe automatically moves L0C  UB (for AIV reading)
}

// AIV (Vector Nuclear): Visible implementation of Scale Multiplication and Cumulative (performance bottlenecks)
for (int g = 0; g < K/G; g++) {
    // Scale to UB (additional data removal costs)
    CopyIn(scaleA_ub[g], scaleA[g]);
    CopyIn(scaleB_ub[g], scaleB[g]);

    // Show-Accelerated Scale Multiplication (Calculating Time-consuming + AIC-AIV Synchronization Costs)
    temp = scaleA_ub[g] * scaleB_ub[g];  // Broadcast Multiply
    output += l0c_ub[g] * temp;          // Multiplication by element + add

    // Synchronize waiting for AIC data for the next round
    SyncWait(aic_signal);
}

```

MMAD hardware for MX quantization automatically completes the Scale Multiplication:

```
// MX quantization: Pure Cube Nuclear Calculator (Automated hardware integration of Scale multipliers)
// Only remove data to the specified buffer zone without the Scale Multiplication Code
for (int g = 0; g < K/G; g++) {
    // Data removal: A/B § L0A/L0B, Scale § L0A_MX/L0B_MX
    LoadData(l0a, a[g], scaleA[g]);  // Data + Scale.
    LoadData(l0b, b[g], scaleB[g]);

    // MMAD command self-executed: A x B x ScaleA x ScaleB
    // No AIV participation, no visible Scale Multiplication, zero extra costs
    MMAD(l0c, l0a, l0b);  // Output already contains the results of the Scale Multiplication
}

```

Scale was moved in advance to an independent buffer zone`L0A_MX`and`L0B_MX`, the hardware automatically completes the scale application at the time of MMAD command implementation, without the need for AIV participation, extra calculations and synchronisation.

### Accessibility and performance enhancement

#### Accessibility

| Dimensions | MX quantization | Increase Effects |
| --- | --- | --- |
| Inter-nuclear collaboration | Cube only. | Develop less complex 50% |
| Synchronise Management | No sync required | Code volume reduction 30%+ |
| Scale's moving. | Automatically remove to L0_MX | No extra removal logic required |
| Scale Multiplication | Hardware Completion | No Scale Multiplication Code required |

Development efficiency enhancement: MX quantization does not need to understand the complex concepts of AIC and AIV pipeline, synchronization mechanisms, buffer zone management, etc.; Only data movement and coordinates mapping are required, and the developers ' learning curves are significantly reduced.

#### Performance enhancement

| Dimensions | MX quantization | Performance enhancement |
| --- | --- | --- |
| Calculate Unit | Pure AIC (MMAD Integration Scale) | Zero extra costs |
| Pipeline overlap | Continuous Cube pipeline | Greater pipeline overlap |
| Total time-consuming | MMAD only | Overall time-consuming 60% |

Performance bottleneck elimination: MX quantization Completely eliminates the AIV bottleneck through hardware integration and achieves the ideal state for the Pure Cube template.

### Data removal process

The complete data removal process at MXquantization is shown in the following graphs:

![mx_quantization_data_movement](images/mx_quantization_data_movement.png)

Figure 2. MX quantization data removal process: GM  L1  L0/L0_MX  MMAD calculation

Key points:

- Enter Matrix A/B: GM § L1 § L0A/L0B

- Scale: GM L1  L0A_MX/L0B_MX (Independent buffer zone)

- MMD command: Automatically complete A x B x ScaleA x ScaleB

Developer core task: precise control of input matrix correspondence with Scale's coordinates.

### Realization of constraints

Development of MX quantization  operator Attention needs to be given to the following key constraints:

1. KD alignment constraint: as the minimum fractal on the L0_MX buffer zone is`(16, 2)`, the minimum unit of the corresponding matrix in the direction of K is 64, which requires BaseK to be an integer of 64.

2. K-axis zero padding: Under constraint 1, a K dimension that is not a multiple of 64 has two cases:

  - When entering the K-dimensional inner axis of the matrix, enter the layout as`(m, k)`or`(n, k)`I'll be back in a few minutes.`ND2NZ`Instructions can automatically complete k-direction zero; Only when MXFP8 and Ceil (K/ 32) is an odd number, zero is required;

- When the K dimension of the input matrix is in the outer axis, enter the layout as`(k, m)`or`(k, n)`I'll be back in a few minutes.`ND2NZ`Command cannot complete the K orientation zero. 16 It's still not the same. 64 Hand-in-the-move K to zero. Recommended zero: use`SET2D`Zero target address for L1 buffer zone + `ND2NZ`Jump to target address.

1. Commands are bound:`MMAD`Command needs to be closed`gemv`Function.

- Detailed statement of constraints: See Performance Optimization Guide:https://gitcode.com/cann/cann-samples/blob/master/Samples/2_Performance/matmul_story/docs/quant_matmul_mx_performance.md

Developer suggests that a breach of the restraint may result in a error in operation or a loss of performance, and recommends that hardware limitations be fully understood before development.

## Performance modelling methods

### Why do you need performance modelling?

Traditional ways of adjusting often rely on experience or a large number of test errors. The core value of performance modelling is that it will be aligned through quantization, predictable and removable:

| Modalities | Characteristics | Problem |
| --- | --- | --- |
| Empirical. | Selecting optimization strategy based on instinct | Experience is hard to reuse, and the new scene needs to be retraced. |
| A lot of mistakes. | Try multiple configurations to select the best | It's a high time cost, and it might miss the best solution. |
| Performance Modelling | quantization analysis of pipeline time-consuming | Target optimized, method removable |

### Theory Time-consuming Formula

The sample created a complete performance modelling system, and the pipeline theory took time as follows:

MBAD calculates time:

$$T_{MMAD} = \dfrac{M \times K \times N}{16 \times C0 \times 16 \times \text{core count} \times \text{frequency}}$$

of which`16 × C0 × 16`This is the calculation of each MX quantization taken on Cube. Of these, MXFP8 scenes.`C0 = 32`MXFP4`C0 = 64`.

MTE2 move time (GM to L1):

$$T_{MTE2} = \dfrac{\text{GM transfer size}}{\text{GM bandwidth}} + \dfrac{\text{L2 transfer size}}{\text{L2 bandwidth}}$$

MTE1 moving time (L1 to L0):

$$T_{MTE1} = \dfrac{\text{MTE1 bytes per core}}{\text{MTE1 bandwidth per core}}$$

FIXPIPE MOVEMENT TIME (L0C to GM):

$$T_{FIXPIPE} = \dfrac{\text{output transfer size}}{\text{L2 bandwidth}}$$

### Bound Type Judgement

By comparing the pipeline time-consuming, the type of performance bottlenecks can be quantified:

| Bound Type | Conditions of judgment | Features | Optimize orientation |
| --- | --- | --- | --- |
| Cube Bound |  | Calculating to the limit | Attention load balancing |
| MTE2 Bound |  | GM to L1 is restricted. | Reduction in data movement and increase in bandwidth utilization |
| MTE1 Bound |  | L1 to L0 is restricted. | Elimination of Bank conflict and optimization of portability efficiency |
| FIXPIPE Bound |  | L0C to GM is restricted. | K-Short needs to focus on increasing bandwidth utilization |

### Bound's judgment.

The case of MTE2 Bound is described as an example of the process:

Step 1: Calculating the theory MMAD takes time

$$T_{MMAD} = \dfrac{M \times K \times N}{16 \times C0 \times 16 \times \text{core count} \times \text{frequency}}$$

Step 2: Calculate the time it takes to move MTE2

$$T_{MTE2} = \dfrac{\text{GM transfer size}}{\text{GM bandwidth}} + \dfrac{\text{L2 transfer size}}{\text{L2 bandwidth}}$$

Step 3: Compare Judgement

- If $T_{MMAD} \geq T_{MTE2}$ Cube Bound (calculations reached limits)

- If $T_{MTE2} > T_{MMAD}$ MTE2 Bound (restricted removal)

Key insight: Accurate positioning bottlenecks through quantitative analysis to avoid the "blind touch" style of excellence. The formula described above can be analysed: an increase in baseM/baseN would reduce the rate of duplicate removal and make it easier to reach Cube Boud.

For a detailed description of the process and parameters, see the performance modelling section.

Performance modelling chapter:

https://gitcode.com/cann/cann-samples/blob/master/Samples/2_Performance/matmul_story/docs/quant_matmul_mx_performance.md#%E7%AE%97%E5%AD%90%E6%80%A7%E8%83%BD%E5%BB%BA%E6%A8%A1

### Example of performance: 8192×8192 matrix

Using the examples M=N=K=8192, MXFP4, 32 nuclear, 1.65GHz, Global Memory bandwidth 1.6T/s, L2 bandwidth 5.2T/s, baseM=baseN=baseK=256, the pipeline theory takes time:

| pipeline | Formula calculation | Theories take time. |
| --- | --- | --- |
| MMAD | 8192³ / (16 × 64 × 16 × 32 × 1.65GHz) | ~635 us |
| MTE2 | Global Memory load / Global Memory bandwidth + L2 load / L2 bandwidth | ~455 us |
| MTE1 | Single NUCLEAR METE1 Portload / Single NUCLEAR METE1 velocity | ~163 us |
| FIXPIPE | Output Port / L2 bandwidth | ~25 us |

Conclusion: The scene is Cube Bound, which focuses on SWAT optimizing L2 hits.

## Core optimization strategy

This sample has achieved a complete system of optimization strategies (see further guidance on performance optimization) and highlights the most representative ones.

Performance optimization guidelines:

https://gitcode.com/cann/cann-samples/blob/master/Samples/2_Performance/matmul_story/docs/quant_matmul_mx_performance.md

> The following optimization strategy is not limited to MX quantization scenes, and Matmul operator can be adapted to the energy.

### SWAT: Slip window template

Solving the problem: the first round of L2 caches in the multinuclear scene is low

Column-first allocation assigns narrow regions to each core. This leads to low L2 reuse in the first round and higher hit rates in later rounds, so execution is not Cube-bound when data is first read from Global Memory. SWAT uses square partitions to reach Cube-bound execution in the first round and Z-shaped traversal to improve L2 reuse across rounds.

![swat_partition_principle](images/swat_partition_principle.png)

Figure 3. SWAT schematic: optimized first round of L2 hits and achieved Cube Ratio optimisation

Simulation effect: The image shows`(1024, 1024)x(1024, 8192)`The matrix multiplyses the comparison results of the simulation pipeline before and after SWAT. It is clear that the same basic block cuts optimized the first cycle of the MTE2 combined bandwidth, resulting in an operator Cube Ratio upgrade from 79.1% to 86.7% due to differences in layout.

![swat_pipeline_comparison](images/swat_pipeline_comparison.png)

Figure 4. SWAT pipeline Effect Comparison: The above is the traditional row/column priority; The next part is SWAT realized.

### End wheel load balancing

Solving the problem: the computational load imbalance resulting from the last round of basic fast distributions, which is largely fast in the multi-nuclear distribution process

Core principle: to achieve a calculation of the whole load balancing by having the final round of basic fast-forward secondary fractions and calculating redistribution

![tail_block_load_balancing_principle](images/tail_block_load_balancing_principle.png)

Figure 5. End wheel load balancing schematic: achieves multiple load balancing by secondary fractions and eliminates the waste of final compute capacity.

Simulation effect: The image shows`(2560, 1024)x(1024, 2560)`A comparison of the arrays multiplied by the fractions by base blocks (256, 256) produces 100 base blocks, the last round being only 4 when divided on the basis of 32. This can be done by re-severing the base blocks to 8 times, thereby reallocating them to the 32 nuclear balance calculation and reducing the time-consumingness of the maximum.

![tail_block_pipeline_comparison](images/tail_block_pipeline_comparison.png)

Figure 6. End wheel load balancing pipeline Effect Comparison: The top does not enable the end block to be used for a second load balancing.

### UnitFlag

Solving the problem: When you move in for the purpose of trying to calculate memory access There is a need to improve as fast as possible the essentially fast Size, thereby reducing the volume of duplicate transfers. For this reason, it was not possible to open the Louble Buffer at L0C, which caused MMAD and FIXP to break the flow. Synchronization of the two levels can be achieved through Unitflag capabilities.

![unitflag_pipeline_principle](images/unitflag_pipeline_principle.png)

Figure 7. UnitFlag pipeline schematic: provides a fine particle size synchronisation of 512 B particles, increasing parallels when L0C Double Buffer cannot be opened.

Simulation effect: The image shows`(1024, 1024)x(1024, 4096)`Matrix times the result of the comparison of the Unitflag before and after pipeline. The Unitflag has been opened to increase the parallels between MMAD and FIXP pipeline, and Cube Ratio has been raised from 89.5% to 90.9%.

![unitflag_pipeline_comparison](images/unitflag_pipeline_comparison.png)

Figure 8. Unitflag pipeline Effect Comparison: The previous part is Unitflag unopened; The next part is to open Unitflag.

### More optimization strategy

In addition to the above-mentioned highlights, the warehouse includes the following optimization techniques:

| Optimization strategy | Problem solving. | Applied scene |
| --- | --- | --- |
| Scale Cache Optimization | Scale's not happy with the bandwidth. | Small matrix, MTE2 Bound |
| Full load optimization | MTE2 Bound | The Decode scene. |
| Double Buffer | pipeline Stop | There's plenty of buffer zones. |
| L1 Bank Conflict Optimization | MTE1 rate down. | The Bank conflict scene. |

Detailed rationales, code realizations and effect comparisons are referred to the performance optimization guide and the example code in the warehouse.

Guidelines for optimization:

https://gitcode.com/cann/cann-samples/blob/master/Samples/2_Performance/matmul_story/docs/quant_matmul_mx_performance.md

Example code:

https://gitcode.com/cann/cann-samples/tree/master/Samples/2_Performance/matmul_story/matmul_recipes/examples/quant_matmul_mxfp4

## Code realization: TensorAPI paradigm

### The pains of tradition.

quantization arrays multiplied by complex data movement: GM→L1L0 and with different layout rules for each level:

| buffer zone | Routine | Coordinate calculation complexity |
| --- | --- | --- |
| GM | ND Routine | Simple |
| L1 | NZ/ZN rectangular | Complicated. Need to move. |
| L0 | ZN/Zz/Nn Routine | It's complicated. The rules are different. |

Traditional realization requires the setting of a large number of parameters for each move manually. Take the ND2NZ removal from GM to L1:

```
// Traditional: Manual setting of ND2NZ parameters (up to 10 parameters)
AscendC::Nd2NzParams nd2nzParams;
nd2nzParams.ndNum = 1;
nd2nzParams.nValue = nDim;
nd2nzParams.dValue = dDim;
nd2nzParams.srcNdMatrixStride = 1;
nd2nzParams.srcDValue = transA ? m_ : k_;
nd2nzParams.dstNzC0Stride = transA ? curPadAKL1 : curAlignM;
nd2nzParams.dstNzNStride = 1;
nd2nzParams.dstNzMatrixStride = 1;
AscendC::DataCopy(al1Local, aGlobal, nd2nzParams);

// Manual calculation of L1 buffer zone deviations (complex and easy to mis)
uint64_t l1Offset = IS_FP4
    ? AscendC::TOTAL_L1_SIZE * (bufferId & 1)
    : (AscendC::TOTAL_L1_SIZE >> 1) * (bufferId & 1);
l1BufferAOffset_[bufferId] = l1Offset + aL1OneBuffer_ * (bufferId >> 1);
l1BufferBOffset_[bufferId] =
    l1Offset + aL1OneBuffer_ * (l1BufNum_ >> 1) + bL1OneBuffer_ * (bufferId >> 1);

```

L1 to L0 moves are more complex, requiring both data and Scale loads, and different templates cannot be effectively reused, leading to repeated wheels:

```
// Traditional: Manually set LoadData parameters (up to 8 parameters)
AscendC::LoadData2DParamsV2 loadDataParams;
loadDataParams.mStartPosition = 0;
loadDataParams.kStartPosition = CeilDiv(iter * baseK_, C0_SIZE);
loadDataParams.mStep = m1;
loadDataParams.kStep = CeilDiv(curKL0, C0_SIZE);
loadDataParams.srcStride = loadDataParams.mStep;
loadDataParams.dstStride = loadDataParams.mStep;
loadDataParams.ifTranspose = false;

// Scale loads require extra setting of LoadData2DMMxParams
AscendC::LoadData2DMxParams loadData2DMxParams;
loadData2DMxParams.xStartPosition = 0;
loadData2DMxParams.yStartPosition = CeilDiv(iter * baseK_, MXFP_DIVISOR_SIZE);
loadData2DMxParams.xStep = m1;
loadData2DMxParams.yStep = CeilDiv(curKL0, MXFP_DIVISOR_SIZE);
loadData2DMxParams.srcStride = CeilDiv(curScaleKL1, MXFP_DIVISOR_SIZE);
loadData2DMxParams.dstStride = loadData2DMxParams.yStep;

// Carrying out (need to simultaneously enter data sheets and scale loads)
AscendC::LoadData(l0aLocal, al1Local, scaleAl1Local, loadDataParams, loadData2DMxParams);

```

Summary of issues:

- There are a number of parameters, and the combination of different layout rules is different.

- Offset calculations are complex and involve a number of factors such as bufferId, scalable size, alignment requirements, etc.

- Data and Scale are treated separately. Code repeats.

### The core paradigm of TensorAPI

The example uses the TensorAPI paradigm of "Layout Abstract + Automatic Coordinate Map" to encapsulate complexity to the bottom:

Step 1: Create Layout description layout

```
// One line of code describes the NZ layout of L1 (substituting manual settings for 10 ND2NZ parameters)
auto layoutAL1 = AscendC::Te::MakeNzLayout<AType>(curM, curKL0);

// Create ZN layout for L0
auto layoutBL0 = AscendC::Te::MakeZnLayout<BType>(curKL0, curN);

// Create Scale Zz rectangulation
auto layoutScaleAL0 = AscendC::Te::MakeZzLayout<fp8_e8m0_t>(
    curM, CeilDiv(curKL0, MXFP_DIVISOR_SIZE) * MXFP_MULTI_BASE_SIZE);

```

Step 2: Create Tensor binding address with Layout

```
// Binding L1 buffer zone address with Layout
auto tensorAL1 = AscendC::Te::MakeTensor(
    AscendC::Te::MakeL1memPtr<AType>(l1BufferAOffset_[l1BufId]),
    layoutAL1);

```

Step 3: Slice to get subtensions (framework automatically calculates coordinate map)

```
// From GM mass slices, frame automatically handles ND→NZ's coordinate map
auto gmBlockA = gmA(
    AscendC::Te::MakeCoord(0, kL1Offset),      // Start Coordinates
    AscendC::Te::MakeShape(curM, curGmAKL1));  // Subtension Shape

// Slice from L1
auto tensorBlockAL1 = tensorAL1(
    AscendC::Te::MakeCoord(0, kL0Offset),
    AscendC::Te::MakeShape(curM, curKL0));

```

Step 4: Execute operations (framework automatically processes transposition of cross-level coordinates)

```
// GM to L1 handling (framework automatically fills DataCopy parameters)
auto copyGM2L1 = AscendC::Te::MakeCopy(AscendC::Te::CopyGM2L1{});
AscendC::Te::Copy(copyGM2L1, tensorAL1, gmBlockA);

// Removal of L1 to L0 (framework automatically processes the coordinates of data sheets and Scale)
auto copyL12L0 = AscendC::Te::MakeCopy(AscendC::Te::CopyL12L0{});
AscendC::Te::Copy(copyL12L0, tensorAL0, tensorBlockAL1);

```

### Code volume comparison

Take the core data removal logic for example:

| Means of implementation | Number of Code Lines | Number of parameters | Key characteristics |
| --- | --- | --- | --- |
| Traditional methods | ~ Line 80 | 10+parameter/subparameter | You can't make a mistake without your hands. |
| TensorAPI paradigm | ~ Line 30 | 3 - 4 parameter/subparameter | Layout is abstract, logical. |

Full code example: See Quant_matmul_mxfp4_swat.asc in the warehouse, showing the full TensorAPI implementation of the SWAT template, which includes core logic such as data movement, coordinates mapping, optimization strategy application, etc.

quant_matmul_mxfp4_swat.asc：

https://gitcode.com/cann/cann-samples/blob/master/Samples/2_Performance/matmul_story/matmul_recipes/examples/quant_matmul_mxfp4/quant_matmul_mxfp4_swat.asc

### The core values of TensorAPI

1. Declaration programming: Developer simply states "what's the data layout," not "how to calculate the coordinates deviation."

2. Type security: Layout information code is in type system, which allows for a non-matching of the layout during the compilation period

3. Reusable: The same code can be adapted to different layouts (ND/Nz/Zn/Zz/Nn)

4. Maintenance: Core logic is simple and easy to understand and modify

5. Extendable: Supports custom removal logic, highly customized

## Quick Start and Performance Validation

```
cd Samples/2_Performance/matmul_story/matmul_recipes/examples/quant_matmul_mxfp4

# Autobuild + AutoRecommend Best Algorithms + Run
bash scripts/run.sh 16 2048 16384

# Specify target executable, skip to reconstruct
bash scripts/run.sh \
  --target quant_matmul_mxfp4_a_full_load --skip-build 16 2048 16384

# View Full Help
bash scripts/run.sh --help

```

### Performance Validation

Readers can experience the impact of optimization by:

1. Compare different optimization strategies: running different executables (e.g.`quant_matmul_mxfp4_swat`、`quant_matmul_mxfp4_a_full_load`）

2. Test different array sizes: Try different scales of 8192×8192, 4096×4096, 1024×1024 and so on, observing performance differences

3. Analysis of Bound Type: Combining performance modelling formulas to understand performance bottlenecks at different scales

4. Profiling analysis: Analysis of pipeline time-consuming and validation of theoretical modelling using the AscendProfiling tool

Typical effects reference:

```
[Profile Breakdown]
+--------------------------------+----------+---------+----------+---------+---------+------------+--------------+
| candidate                      |kernel(us)| mac(us) |scalar(us)| mte1(us)| mte2(us)|fixpipe(us) |icache_miss(%)|
+================================+==========+=========+==========+=========+=========+============+==============+
| quant_matmul_mxfp4_swat        |    12.345|   1.234 |     0.567|   0.123 |   0.456 |     0.789 |        0.100 |
| quant_matmul_mxfp4_a_full_load |    15.678|   2.100 |     0.800|   0.200 |   0.300 |     0.500 |        0.250 |
+--------------------------------+----------+---------+----------+---------+---------+------------+--------------+

```

## Summing up

`quant_matmul_mxfp8`and`quant_matmul_mxfp4`The example provides a complete solution for MXFP8/MXFP4quantization matrix, which represents a significant improvement over the traditional approach:

### Accessibility

- Hardware integration design: MMAD command automatically completes the Scale Multiplication without AIV participation, developing reduced complexity 50%+

- Pure Cube Nuclear Calculator: No double-nuclear code is required to manage synchronous logic, and the overall code volume is reduced by 60%+ (with about 30%+ not sync relevant code)

- TensorAPI paradigm: Layout abstract + automatic coordinate map, significantly lowering development thresholds and shorter learning cycles for newcomers

### Performance enhancement

- Zero extra cost: Scale Multiply to MMAD Command

- Pure Cube Achieved: Elimination of AIV bottlenecks in traditional programmes

- Memory efficiency: reduced memory occupancy of input

### Development support

- Performance modelling methods: helping developers to analyse bottlenecks in science, target optimization and avoid blinding excellence

- Systemic optimization strategy: SWAT, Double Buffer, UnitFlag, etc., covering different Bound types of scenes, as detailed in the Performance Optimization Guide
Performance optimization guidelines:
https://gitcode.com/cann/cann-samples/blob/master/Samples/2_Performance/matmul_story/docs/quant_matmul_mx_performance.md

- Full example code: provide TensorAPI realization reference, fast-track manual development

We hope that this example will help developers to quickly master the optimal methods of quantization matrixing, and look forward to community feedback and advice. If you have any questions, you are welcome to raise them in GitCode Issues.

Related resources:

- Performance optimization guidelines:`Samples/2_Performance/matmul_story/docs/quant_matmul_mx_performance.md`

- MXFP8 sample code:`Samples/2_Performance/matmul_story/matmul_recipes/examples/quant_matmul_mxfp8/`

- MXFP4 sample code:`Samples/2_Performance/matmul_story/matmul_recipes/examples/quant_matmul_mxfp4/`

``
