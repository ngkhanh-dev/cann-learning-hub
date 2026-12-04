# Advanced Performance Optimization for MX-Quantized GroupedMatmul

CANN-samples are a sample collection of high performance practices provided by the CANN community and are committed to providing developers with optimized methods and good practice codes that can be reused. This series will continue to present typical examples from warehouses and share our thoughts and experiences in the operator optimization process.

cann-samples：

https://gitcode.com/cann/cann-samples

## This paper will help you.

- Know GroupedMatmul (GMM) operator: Sub-group Matmul, dedicated to addressing performance bottlenecks caused by the imbalance in the number of tokens by different experts in MoE (mixed expert model).

- NPU mechanisms for MX quantization: how to achieve MX quantization arrays in a pure AICore.

- Understanding the GMM MX core optimization: load balancing, the rationale and application of key strategies such as private format removal.

## 1 operator Function Description

In GMM, assume there is.`E`Experts, with group values entered for each expert`group_list`Specified, allow group values as 0, indicating that the expert was not selected.

- When clustering on M axis, the M value by each group`group_list`Here you go, dimension.`N`、`K`Same among all groups;

- K-valued by each of the K-axis groups`group_list`Here you go, dimension.`M`、`N`Same for all groups, only for training scenarios.

### 1.1 MX quantization formula

For each experte:

$$C^{(e)}_{i, j} = \sum^{ceil(K/G)-1}_{g=0}\left(scaleA^{(e)}_{i, g} \cdot scaleB^{(e)}_{g, j} \cdot \sum^{G-1}_{k'=0} (A^{(e)}_{i, gG+k'} \cdot B^{(e)}_{gG + k', j}) \right)$$

G = 32 For MX. quantization Kvigroup size.

### 1.2 GMM calculation logic

GMM can be seen as`E`Composition of individual Matmul, updated by group`A/B/ScaleA/ScaleB/C` GM base offset.

**M Axis ** to group the current group`(M_e, N, K)`is considered as a single MX array multiplied. Splits the entire matrix into multiple line dimension M submersible arrays based on line dimension M, A (M, K) B (E, N, K), with K axis length for any K, NPU MXscape`ceil(K/64) * 2`. Groups B matrices are identical in size, and each group output is grouped along M dimensions.

![gmm_m_axis_grouping](images/gmm_m_axis_grouping.png)

Figure 1. GMM M Axis Logical Diagram

**K Axis Group** The current group`(M, N, K_e)`is considered as a single MX array multiplied. A (K, M) B (K, N) is based on the internal volume contraction dimension K. Cuts KD into multiple sub-channel blocks, with the output of the groups being of the same size, and the results are calculated separately and sequenced on the corresponding K-discrete.

![gmm_k_axis_grouping](images/gmm_k_axis_grouping.png)

Figure 2. GMM K Axis Logical Chart

### 1.3 Supported MX quantization

#### 1.3.1 MXFP4 Parameter Description

MXFP4 aims to pursue excellent cache utilization and performance, but its accuracy is limited and does not support the iterative needs of the training scene, and currently GMM MXFP4 supports only the M-axis group inference Scene.

![mxfp4_parameters](images/mxfp4_parameters.png)

> Note: NZ/ZN of MXFP4 is the last two dimensions`(16, 64)`.

#### 1.3.2 MXFP8 Parameter Description

To distinguish clearly between the two groups, the logical shape and layout of the parameters are given below by the **M axis**and the**K axis**, respectively.

![mxfp8_parameters](images/mxfp8_parameters.png)

> Note: NZ/ZN of MXFP8 is the last two dimensions`(16, 32)`.

## Mechanism for 2 NPU to achieve MX quantization

### 2.1 Hardware

The NPU MX matrix multiplied by the index only in the float 8_e8m0 format, which, in conjunction with the A/B matrix, stored data endings with local indices, integrates the zoom factors through indexation in the array, avoiding the loss of the value area from the visible dequantization.

### 2.2 index separation from tail count

In the normal float8/float4 arrays, the parts and components of the PE calculation for each MMAD are composed of symbols, indices and tails, and the MX matrix is multiplied.

- Individual float numbers can be recorded as

$$x = \text{sign} \times 2^{e} \times m$$

of which $e$ And it's an index.$m$ For the tail count.

- The fractions of the two low bit floats are multiplied as

$$c_{\text{fp}} = \left( \text{sign}_A \times 2^{e_A} \times m_A \right) \cdot \left( \text{sign}_B \times 2^{e_B} \times m_B \right) = \text{sign} \times 2^{e_A+e_B} \times (m_A \cdot m_B)$$

- The fraction of MX is

$$c_{\text{mx}} = c_{\text{fp}} \times 2^{e_{\text{scaleA}}} \times 2^{e_{\text{scaleB}}} = \text{sign} \times 2^{e_A+e_B + e_{\text{scaleA}} + e_{\text{scaleB}}} \times (m_A \cdot m_B)$$

Ascend AI Core performs an MX matrix multiply-accumulate in one cycle per tile (FP8: 16 × 16 × 32, FP4: 16 × 16 × 64), at the same compute rate as ordinary matrix multiplication at the corresponding bit width.

## 3 GMM MX Core Optimization Practice

This example has achieved a complete system of optimization strategies (for details see CANN-samples GMM mx quantization Performance Optimization Documentation), with the following highlights of the most representative GMMs.

### 3.1 Three Load-Balancing Implementations

- Calculating formula for core load balancing rates

$$\text{core load balance ratio} = \frac{\text{mean load}}{\text{maximum load}} \times 100\%$$

The load here is only calculated for M/K/N dimensions, and the average load is an indicator of the ideal level of total evenness of the core. The operator performance enhancement is positively related to the load balancing ratio, but the two do not necessarily have an equal proportion.

- MEM bood, operator performance increase is generally less than the core load balancing rate;

- CUBE boom, the operator performance increase rate is approximately equal to the core load balancing rate increase.

#### 3.1.1 group room load balancing

Use base blocks for each GMM cluster`(baseM, baseN)`The strategy is multi-nuclear, and it is highly likely that the number of block blocks in the single group of Matmul cannot be divided by the number of nuclear pieces opened. In order to efficiently use each nuclear, the next subgroup, Matmul, will then allocate the number of nuclears from the last cluster, Matmul, down to avoid each cluster, Matmul, starting with 0.

![inter_group_load_balancing](images/inter_group_load_balancing.png)

Figure 3. Group internuclear load balancing schematic: Continuous use of nuclear

The average load in the above chart is 2.8 (56 Blocks/ 20 cores), the maximum load before and after optimization is 4 and 3 respectively, and the load balancing rate is raised from 70% to 93.33%.

#### 3.1.2 M axis group M load balancing

Grouping of M axes per cluster`M_e`Unknown on host side, if each group follows the base block`(baseM, baseN)`Nuclear separation, with the possibility that some nuclear M axis calculations are BaseM, while others are far smaller than BaseM, the overall performance of operator will be determined by the late completion of the calculation, which is the problem of poor performance caused by “fast slow cores”.

![m_axis_load_balancing](images/m_axis_load_balancing.png)

Figure 4. M axis group M load balancing schematic: dynamically adjust the calculation of M per group

The figure above is an Mload balancing schematic for 1 specialists, which ran on 32 and ran on 2. Before optimization, the even 2 rotation M axis count is 256, the odd 2 rotation M axis count is 128, and the core load balancing rate is 75%. Enabling group M load balancing After that, all the M-axis of the Mirium were calculated. 192 Nuclear load balancing Rate 100% .

> The current experimental environment is Ascend950PR, GM bandwidth 1.6T/s, 32 nuclear.

With E=2, grouping along M, K=2048, N=8192, and group sizes of 384, 800, and 1900, baseN stays at 256. baseM changes from 256 to 192, 208, and 240, respectively.

![m_axis_load_balancing_performance](images/m_axis_load_balancing_performance.png)

Figuure 5. Nuclear load balancing rates and operator performances for different groups of M (fixed E=2, K=2048, N= 8192)

#### 3.1.3 Last group tailing load balancing

When processing different specifications for input, the basic blocks divided cannot be evenly distributed to all cores, resulting in an imbalance in the division. The final round of fundamental blocks needs to be split twice (supporting the division of M and N axes) so that they are distributed as evenly as possible to the multinucleics, with full compute capacity.

![tail_group_load_balancing](images/tail_group_load_balancing.png)

Figure 6. Last group tailing load balancing schematic: double-severing of the last round of fundamentals (support to cut M and N axes)

> The current experimental environment is Ascend950PR, GM bandwidth 1.6T/s, 32 nuclear.

E= 2 M axis group, group_list={256,256}，M=1024，K=2048，N=5120

![tail_group_pipeline_comparison](images/tail_group_pipeline_comparison.png)

Figure 7. Last group tail load balancing nuclear 0 and nuclear 31 pipeline graph: top no tail load balancing and bottom with tail load balancing

Before final-round balancing, the busiest core (core 0) processes two (256, 256) tiles. Only eight cores work in the final round, and the core load balance ratio is 62.5%. After balancing, every core processes one (256, 256) tile and one (128, 128) final-round tile, giving a 100% balance ratio.

### 3.2 Scalar optimization.

GMM's kernel main processes are:

```cpp
void Run(const Params& params) {
    // Initialization
    Init(params);

    // Create scheduling Device
    using SchedulerOp = BlockScheduler;
    SchedulerOp bs(params.schedulerParams);

    // Walking through all clusters
    for (uint32_t groupIdx = 0; groupIdx < groupNum_; ++groupIdx) {
        // Update the current group offset
        UpdateOffset(groupIdx);

        // Sets the M,N,K of the current grouping
        SetMNK(groupIdx);

        // Fetching M and K of the Problem Shape
        auto M = get<MNK_M>(problemShape_);
        auto K = get<MNK_K>(problemShape_);

        // Skip this group if M or K is wrong
        if (M <= 0 || K <= 0) {
            continue;
        }

        // Update MMAD moduleshape parameters
        mmadOp_.UpdateParamsForNextProblem(problemShape_);

        // Mload balancing for M axis
        BaseMBalance(bs, M, params.kernelParams.baseM);

        // Construct scheduling device problem shape (M, N, K, 1)
        typename SchedulerOp::TupleShape bsProblemShape = {M, N, K, 1L};

        // Next question to update scheduling
        bs.UpdateNextProblem(bsProblemShape);

        // To judge whether to be the last group and to split
        if (IsLastGroupAndNeedSplit(bs, groupIdx)) {
            bs.UpdateTailTile();  // To cut the end wheels.
            ProcessSingleGroup(params, bs, false);   // false: tail processing, including the group's tensor construction
        } else {
            ProcessSingleGroup(params, bs, true);    // True: Normal process, including the group's tensor structure
        }
    }
}
```

From the main flow Run function, all except the Group Matrix Multiply calculation in ProcessSingleGroup are scalar. GMM scallar optimisation entry:

- Not every nuclear needs to calculate each expert, information is not necessarily not updated, such as group deviations, MMADshape updates, the group's tensor structure

- In each cycle, whether or not the last group is decided and the end of the group is divided.

- Reduce double counting, e.g., cross-section M axis B

- Use biting to the extent possible

- Reduce if scalar judgement, using constant judgement whenever possible

- Avoid creating new unnecessary variables

After master process optimization:

```cpp
void Run(const Params& params) {
    Init(params);

    // Create scheduling Device
    using SchedulerOp = BlockScheduler;
    SchedulerOp bs(params.schedulerParams);

    // GroupNum_-1 groups before processing
    for (uint32_t groupIdx = 0; groupIdx < groupNum_ - 1; ++groupIdx) {
        SetMNK(groupIdx);
        auto M = get<MNK_M>(problemShape_);
        auto K = get<MNK_K>(problemShape_);
        if (M <= 0 || K <= 0) {
            continue;
        }
        BaseMBalance(bs, M, params.kernelParams.baseM);
        bs.UpdateNextProblem(problemShape_);
        ProcessSingleGroup<false>(params, bs, groupIdx);   // Normal process
    }

    // Handle last group (groupNum_ > 0)
    uint32_t groupIdx = groupNum_ - 1;
    SetMNK(groupIdx);
    auto M = get<MNK_M>(problemShape_);
    auto K = get<MNK_K>(problemShape_);
    if (M > 0 && K > 0) {
        BaseMBalance(bs, M, params.kernelParams.baseM);
        bs.UpdateNextProblem(problemShape_);
        if (IfNeedSplit(bs)) {
            bs.UpdateTailTile(); // To cut the end wheels.
            ProcessSingleGroup<true>(params, bs, groupIdx);   // End split process, including the group's tensor structure
        } else {
            ProcessSingleGroup<false>(params, bs, groupIdx);  // Normal process, including the group's tensor configuration
        }
    }
}
```

> The current experimental environment is Ascend950PR, GM bandwidth 1.6T/s, 32 nuclear.

E = 128, M axis grouping, M = 256, M = 32768, K = 2048, N = 96

| | dur(us) | mac_t | mac_r | scalar_t | scalar_r | mte1_t | mte1_r | mte2_t | mte2_r | fixp_t | fixp_r |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Before scalar optimizes | **67.608**| 17.258 | 0.258 |**20.172** | 0.302 | 10.012 | 0.15 | 56.556 | 0.846 | 13.32 | 0.199 |
| Sclar optimized. | **65.297**| 16.929 | 0.262 |**15.772** | 0.244 | 9.8 | 0.152 | 57.389 | 0.889 | 12.623 | 0.195 |

This example basemm= 256 ，baseN= 96, each core every second 32 One expert calculates one specialist (block block only), and scalar takes time from 20 17us down to 15.77us (optimal) 4.4us， 21.8% ), scalar by 30.2% Down to 24.4% . operator takes only from 67 608us to 65 297us, and scalar optimisation for operator depends on scalar blocking pipeline or scalar boom, and scalar optimization is mandatory.

### 3.3 Private data layout with high port bandwidth

Data and scale can be used directly in private format from GM (collectively known as GM) `NZ`) Load to L1, thereby increasing the port bandwidth of MTE2.

#### 3.3.1 weight NZ

![weight_nz_format_conversion](images/weight_nz_format_conversion.png)

Figure 8. DataB Offline Private Format Rationale: Data Distribution Process in Private Formats

> The current experimental environment is Ascend950PR and Ascend950DT, GM bandwidth 1.6T/s and 4T/s, 32 nuclear.

E=6，group_list={1,1,1,1,1,1}M = 32, K = 1536, N = 24576, **mem boom, profit scene**

| Chip | Full ND time (us) | B NZ timed (us) | Performance optimization rate |
| --- | --- | --- | --- |
| 950PR | 149.707 | 148.984 | 0.48% |
| 950DT | 83.688 | 75.669 | 9.58% |

#### 3.3.2 scaleB NZ

Because the K dimension of the scale has a group size = 32 times the K dimension of the data, the K axis of the scale is usually smaller or does not even match 256B, resulting in lower bandwidth utilization than data removal for instructions with formatting.

Further, scale data are removed from L1 to L0A_MX or L0B_MX without conversion (transpose). Therefore, private format for scaleB in GM should be consistent with storage format on L1 and L0B_MX, i.e. `(n1, ceil(k/64), n0, 2)`of which `n0=16`, `n1=ceil(n/n0)`.

![scaleb_nz_format_conversion](images/scaleb_nz_format_conversion.png)

Figure 9. ScaleB offline private format schematics: data-distribution process in private format

> The current experimental environment is Ascend950PR and Ascend950DT, GM bandwidth 1.6T/s and 4T/s, 32 nuclear.

E=6，group_list={1,1,1,1,1,1}M = 32, K = 1536, N = 24576, **mem boom, profit scene**

| Chip | Full ND time (us) | ScaleB NZ time-consuming (us) | Performance optimization rate |
| --- | --- | --- | --- |
| 950PR | 149.707 | 149.54 | 0.11% |
| 950DT | 83.688 | 82.951 | 0.88% |

### 3.4 Double Page Table

By default, GM data entered L1 via L2 cache, but because of the weight of the data, the loading process will force the valid data in L2 to rewrite to GM, resulting in an additional MTE2 expense. If weight data are used only once in the context of the minim (<=baseM) scenario, and if they are loaded directly from GM to L1, not only will not add to the time of the original load, but may also avoid the need for non-essential L2 back-to-back data.

![dual_page_table_pipeline](images/dual_page_table_pipeline.png)

Figure 10. Double-page table pipeline schematic: less L2 echoes to enhance MTE2 performance by controlling not entering L2

> The current experimental environment is Ascend950PR, GM bandwidth 1.6T/s, 32 nuclear.

E= 48 M axis group, group_list={256,256,...,256}, M = 12288, K = 2048, N = 5120 Enter A 24MB, enter B 480MB, output 120 MB, baseM = 256, baseN = 256, each specialist is loaded from GM only once, and if input B is loaded into L2, the probability of output returns to L2.

> Note: In the single operator performance test, the L2 cache was initially empty, and the small-scale weight data, even if loaded to L2, did not exceed the L2 capacity and therefore performance remained stable. In the whole network environment, the L2 cache already contains a dirty data area, and even if the total input output of operator does not exceed the L2 capacity, the probability is that L2 data will be rewritten to GM, leading to a poor performance of MTE2.

| | dur(us) | mac_t | mac_r | scalar_t | scalar_r | mte1_t | mte1_r | mte2_t | mte2_r | fixp_t | fixp_r |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| No double-page table | 458.426 | 314.602 | 0.687 | 53.674 | 0.117 | 105.023 | 0.229 | **451.33** | 0.986 | 176.431 | 0.385 |
| Double-page table | 427.128 | 313.737 | 0.736 | 53.958 | 0.127 | 105.515 | 0.247 | **420.085** | 0.985 | 169.479 | 0.398 |

### 3.5 2-Buffer VS 3-Buffer

Double Buffer used two buffer zones to alternate: one for the current calculation and the other for the preparation of the next round in parallel. Hide memory access delays by calculating overlaps with data loading/preparation pipeline Stop. Raise. operator  throughput .

- **Double Buffer（2-Buffer） vs 3-Buffer**

  - `A1 + B1 + scaleA + scaleB + A3 <= HALF_L1_SIZE`

  - `A2 + B2 + scaleA + scaleB + B3 <= HALF_L1_SIZE`

    Of these, A1 = A2 = A3, B1 = B2 = B3, and A1/B1 = data volume for A/B/MTE2 move to L1 once. Note that the third buffer in 3-Buffer will result in L1 bank condition, with benefits at Membound. The amount of data for a MTE2 with bandwidth is 64 KB. MX requires that A/B/scaleA and scaleB be moved to L1. The original data volume for the Dataat and scale matrices is approximately 32:1, and host is unable to obtain specific values in the group_list, so basemm, GMM MX supports 3-Buffer at most, generally based on M of the original matrix of A.

- **2-Buffer**: Two turns of buffer covering the basic overlap of “current calculation/next round preparation” with lower resource costs.

- **3-Buffer**: Compared to 2-Buffer, 3-Buffer adds only a third phase buffer (A/B data) on the L1 side, L0 level remains 2-Bffer to reduce the risk of diversion due to the lack of bandwidth and twitching.

- **Enabling 3-Buffer condition**: L1 capacity constraints to be met, maintained`baseM/baseN/baseK`Block size does not introduce new bottlenecks. The current GMM MX 3 - Buffer is required to meet the above-mentioned L1 capacity constraints.

![n_buffer_pipeline](images/n_buffer_pipeline.png)

Figure 11. N-Buffer pipeline schematic: request bandwidth up by sending more MTE2

> The current experimental environment is Ascend 950DT, GM bandwidth 4T/s, 32 nuclear.

The following results are from the MXFP8 ND scenes under different shapes:

- E=6，group_list={1,1,1,1,1,1}M = 32, K = 3584, N = 2560, **MEM boom, profit scene**

| | dur(us) | mac_t | mac_r | scalar_t | scalar_r | mte1_t | mte1_r | mte2_t | mte2_r | fixp_t | fixp_r |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2Buffer | 22.654 | 5.314 | 0.239 | 6.689 | 0.301 | 6.923 | 0.311 | 19.255 | 0.866 | 3.55 | 0.16 |
| 3Buffer | 21.746 | 5.354 | 0.251 | 7.379 | 0.346 | 7.518 | 0.352 | 17.964 | 0.841 | 3.117 | 0.146 |

- E=3，group_list={10,10,10}M = 2048, K = 2048, N = 5120, **MEM boom, profit scene**

| | dur(us) | mac_t | mac_r | scalar_t | scalar_r | mte1_t | mte1_r | mte2_t | mte2_r | fixp_t | fixp_r |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2Buffer | 12.796 | 3.1 | 0.247 | 4.47 | 0.356 | 4.003 | 0.319 | **10.572** | 0.842 | 3.628 | 0.23 |
| 3Buffer | 12.371 | 3.177 | 0.262 | 4.691 | 0.386 | 4.441 | 0.366 | **10.15** | 0.836 | 3.26 | 0.26 |

- E=2，group_list={2048,2048}M = 4096, K = 2048, N = 5120, **CUBE boom, non-profit scene**

Power. 3 -Buffer performance is not yielding, MTE2 has expected benefits, but MTE1 is because 3 - Buffer added L1 Bank Confect to the worse.

| | dur(us) | mac_t | mac_r | scalar_t | scalar_r | mte1_t | mte1_r | mte2_t | mte2_r | fixp_t | fixp_r |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2Buffer | 106.745 | 101.48 | 0.956 | 19.934 | 0.188 | 34.753 | 0.327 | 91.753 | 0.864 | 55.291 | 0.521 |
| 3Buffer | 106.98 | 101.466 | 0.952 | 20.373 | 0.191 | 37.513 | 0.352 | 89.596 | 0.84 | 56.141 | 0.527 |

- E=8, group_list={4096,4096,4096,4096,4096,4096,4096,4096}, M=32768, K=4096, N=7168. **Cube-bound, with no performance gain.**

In super-shape, the increase in scalar and L1 bank condition caused by 3-Buffer has led to a marked increase in scalar and MTE1, while the decomposition of single pipeline can be concealed by CUBE calculations on Assend,950 and the performance of operator is flat.

| | dur(us) | mac_t | mac_r | scalar_t | scalar_r | mte1_t | mte1_r | mte2_t | mte2_r | fixp_t | fixp_r |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2Buffer | 2245.45 | 2238.978 | 0.997 | 377.817 | 0.168 | 776.054 | 0.346 | 1788.711 | 0.797 | 618.712 | 0.276 |
| 3Buffer | 2245.647 | 2239.781 | 0.998 | 401.602 | 0.179 | 826.549 | 0.368 | 1789.974 | 0.797 | 621.594 | 0.277 |

## 4 Summary

Based on a description of the logic of GMM operator calculation and the NPU MX matrix multiply realization, the system has streamlined performance optimization practices at the GMM core and analysed accordingly. operator Recommendations for the development of good practices:

- Sclar optimization: non-necessary non-renewal, streamlined calculations and judgements, reuse deviations, constant priority

- load balancing: Nuclear freeness, as balanced as possible for each nuclear calculation

- Increased port efficiency: high L2 hit rate, private format move, avoidance of unnecessary L2 echoes, surge of porter instructions

## 5 Appendix

### 5.1 Several groups of MXFP8 typical KN MBU and MFU

E= 6, Global ND, M axis group, group_list = {m,m,...}，M = E \* m，{K, N}={2048, 7168}，{7168, 2048}，{4096, 3072}，{1536, 4096}，{4096, 4096}，{4096, 7168}，{7168,4096}.

> The current experimental environment is Ascend950PR, GM bandwidth 1.6T/s, 32 nuclear.

#### 5.1.1 MBU: Memory Bandwidth Utilization (use of memory bandwidth)

MBU is intended to capture the GM bandwidth utilization rate for operator and assumes that the size of the GM reading and writing data is the sum of the input and output. In the MX scenario, the amount of data entered by two additional scale factors will also need to be considered.

- Normal MBU formula:

$$\text{mbu} = \frac{(M \times K) \times \text{sizeof}_A + (E \times N \times K) \times \text{sizeof}_B + (M \times N) \times \text{sizeof}_C }{\text{duration} \times BW_{GM}}$$

- MX MBU formula:

$$\text{mbu} = \frac{(M \times K) \times \text{sizeof}_A + (E \times N \times K) \times \text{sizeof}_B + (M + N) \times K / 32 + (M \times N) \times \text{sizeof}_C}{\text{duration} \times BW_{GM}}$$

Of which,$\text{duration}$ Yes. operator Time-consuming (unit:us), molecules are the size of the input output (unit: B), GM bandwidth $BW_{GM} = 1.6 \times 10^6$.

![mbu_chart](images/mbu_chart.jpeg)

Figure 12. MBU diagram: a fixed E/K/M equilibrium M value{1,64,128,192,256,384}MBU Line Chart

The parameters associated with the output L2 cache are not visibly controlled in the operator actual achievement. If the output data can be fully contained in the L2 cache, it is not necessary to write back the GM from L2. The two anomalies explained in the figure above:

- When K=7168, N=2048, m=384 corresponding MBU is better than m=256. The reason is that the output data in both cases did not exceed the L2 capacity (i.e. no rewriting GM) in the single operator test, and the L2 mean rate was higher in the matrix B at m=384, thus operator timed and m was not linearly increasing.

- MBU values exceed 1 because the output data are stored in the L2 cache in a single operator test and the L2 bandwidth (5.2 T/s) is much higher than the GM bandwidth (1.6 T/s) in the current experimental environment.

Therefore, if an evaluation of MBU is to be made, it is recommended that`m=1`, at which point the effect of L2 on input and output can be largely eliminated.

#### 5.1.2 MFU: Model FLOPs Utilization (model floating point utilization rate)

MFU is the key indicator for measuring whether chips compute capacity are being used effectively.

- MFU formula:

$$\text{mfu} = \frac{M \times K \times N \times 2}{\text{duration} \times \text{TFLOPS}}$$

Of which,$\text{duration}$ is the time-consuming (unit:us) of operator, the molecule being the matrix of theory multiplied by the total,$\text{TFLOPS}$ is the theoretical compute capacity value, which is 8bit matrix times 865T in this experimental environment.

![mfu_chart](images/mfu_chart.jpeg)

Figure 13. MFU diagram: a fixed E/K/M equilibrium M value{1024,2048,4096,6144,8192}MFU Line Chart

For all (K, N) combinations, MFU values increase with m and generally show a steady upward trend. Of these, K=7168, N=4096 and K=4096, N=7168, two large shapes, MFU values are always in the highest range (up to 99.5%). The MFU value decreased slightly as a result of the L2 cache behaviour.

### 5.2 cann-samples-related resources

- Guide to performance optimization: Samtles/2_Performance/grouped_matmul_sory/docs/quant_grouped_matmul_mx_performance.md

- MXFP8 sample code: Samples/2_Performance/grouped_matmul_sory/grouped_matmul_recipes/examples/quant_grouped_matmul_mxfp8

- MXFP4 sample code: Sampres/2_Performance/grouped_matmul_sory/grouped_matmul_recipes/examples/quant_grouped_matmul_mxfp4

We hope that the example will help developers to quickly grasp the optimization of the GMM MX matrix, and look forward to community feedback and advice. If there are any questions, they are welcome to be raised at CANN-samples issue.
