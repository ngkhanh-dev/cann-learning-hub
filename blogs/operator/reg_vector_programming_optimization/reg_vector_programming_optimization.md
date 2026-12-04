# Optimizing Register-Based Vector Programming

## Background

The basic Ascend C APIs provide vector operators through LocalTensor inputs and outputs in Local Memory. For performance-critical workloads, they offer limited control over the scheduling of data movement and vector operations, which can leave Regbase hardware underused.

To this end, Assend 950 supports the reg vector calculation programming, with Assend C providing the interfaces to allow the developers to directly operate the Vector computing memory in the chip and to organize the data loading, calculation and storage process between Unified Buffer (UB) and the sender. Computation data can be processed on a multi-step basis in the register to reduce unnecessary intermediate failure and repeated handling, thus increasing data reuse efficiency and operator performance.

This paper presents the best thinking on how reg vector programming can improve the utilization of the transmitter by grouping the transmitter.

## Question introduced

In the case of vector integration operator, we assume that there is a vector integration operator formula as follows:

```
y = (x1 + x2) * x3 + x4 * (1 - x3)
```

The characteristics of the data type are as follows:

- Enter x1, x2, x3, x4 for BF16

- Output y to BF16

- FP32 is used for intermediate calculations to ensure accuracy

That requires frequent conversions of BF16->FP32 and FP32->BF16 in the calculation, as intermediate calculations and input output data types are not consistent.

Main features achieved before optimization:

- 64 elements BF16 per round

- BF16->FP32 Use CAST_BF16_TO_FP32_ZERO to form only a set of FP32 senders computing links

- Main path uses DIST_UNPACK_B16 to load BF16 and DIST_PANK_B32 to write back BF16

- Calculating Links to Single Groups

The logic is simple but does not make full use of the properties of the BF16 low-bit width data that can be mapped in Regbase to the position of the two layouts of ZERO/ONE. For Regbase API of Ascend 950PR, the 128 BF16 elements can be broken into 64 32 FP32 plane in parallel processing, so there is a problem of vector particle size and underutilization of the sender.

## Optimizing ideas

The core idea of this optimization is to use RegLayout: ZERO and RegLayout:ONE to break BF16 data into two sets of FP32 depository links and to complete the calculation of two sets of data in the same cycle.

Optimizing the post-main path processing process:

- Load 128 elements per wheel

- Two pastes for the same group BF16 register

  - CAST_BF16_TO_FP32_ZERO Generate Zero side FP32 register

  - CAST_BF16_TO_FP32_ONE Generates one side FP32 register

- Perform numeracy calculations for two sets of zero/one FP32 units, respectively

- First one side results when BF16 is written back, then cast side results

- Finally write back to UB via DIST_NORM

The strategy is essentially to turn the original single link:

```
64 BF16 -> 64 FP32 -> compute -> 64 BF16
```

Extended to two links:

```
128 BF16 -> 64 FP32(ZERO) + 64 FP32(ONE) -> compute twice -> 128 BF16
```

## Key Design Point

### Add CastTrain

Adds four new groups: AscendC: MicroAPI: CastTrait, display description of the register layout of BF16/FP32 conversion, saturation mode, mask mode and rounding mode.

```cpp
constexpr AscendC::MicroAPI::CastTrait CAST_BF16_TO_F32_ZERO = {
    AscendC::MicroAPI::RegLayout::ZERO,
    AscendC::MicroAPI::SatMode::UNKNOWN,
    AscendC::MicroAPI::MaskMergeMode::ZEROING,
    AscendC::RoundMode::UNKNOWN
};

constexpr AscendC::MicroAPI::CastTrait CAST_BF16_TO_F32_ONE = {
    AscendC::MicroAPI::RegLayout::ONE,
    AscendC::MicroAPI::SatMode::UNKNOWN,
    AscendC::MicroAPI::MaskMergeMode::ZEROING,
    AscendC::RoundMode::UNKNOWN
};

constexpr AscendC::MicroAPI::CastTrait CAST_F32_TO_BF16_ZERO = {
    AscendC::MicroAPI::RegLayout::ZERO,
    AscendC::MicroAPI::SatMode::NO_SAT,
    AscendC::MicroAPI::MaskMergeMode::MERGING,
    AscendC::RoundMode::CAST_RINT
};

constexpr AscendC::MicroAPI::CastTrait CAST_F32_TO_BF16_ONE = {
    AscendC::MicroAPI::RegLayout::ONE,
    AscendC::MicroAPI::SatMode::NO_SAT,
    AscendC::MicroAPI::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT
};
```

### Extension of main cycle vector length from 64 to 128

Before optimization:

```cpp
constexpr uint32_t VL = 64;
uint32_t loopNum = count / VL;
uint32_t tailCount = count % VL;
MaskReg maskFull = UpdateMask<float>(VL);
```

After optimization:

```cpp
constexpr uint32_t VL = 128;
uint32_t loopNum = count / VL;
uint32_t tailCount = count % VL;
uint32_t vl = VL / 2;
MaskReg maskBF16 = CreateMask<bfloat16_t>();
MaskReg maskFP32 = UpdateMask<float>(vl);
```

VL = 128 here means 128 BF16 elements per round; vl = 64 means that each group of FP32 repositories handles 64 elements after split.

### BF16 to FP32 split by Zero/one

Using the above operator example, each input is optimized to generate two sets of FP32 repositories. And the configuration of LoadDist needs to be modified from DIST_UNPACK_B16 to DIST_NORM.

```cpp
LoadAlign<bfloat16_t, LoadDist::DIST_NORM>(vb16, x1Ub + base);
Cast<float, bfloat16_t, CAST_BF16_TO_F32_ZERO>(vx1, vb16, maskBF16);
Cast<float, bfloat16_t, CAST_BF16_TO_F32_ONE>(vx1One, vb16, maskBF16);

LoadAlign<bfloat16_t, LoadDist::DIST_NORM>(vb16, x2Ub + base);
Cast<float, bfloat16_t, CAST_BF16_TO_F32_ZERO>(vx2, vb16, maskBF16);
Cast<float, bfloat16_t, CAST_BF16_TO_F32_ONE>(vx2One, vb16, maskBF16);
```

x3/x4 also splits with Zero/one. This allows subsequent calculations to be performed in two FP32 units.

### FP32 computational links are copied to two groups

Before optimization, only one group was calculated:

```cpp
Add(vresult, vx1, vx2, maskFull);
Mul(vresult, vresult, vx3, maskFull);
... ...
```

After optimization, two groups of zero/ones will operate in parallel:

```cpp
Add(vresult, vx1, vx2, maskFP32);
Add(vresultOne, vx1One, vx2One, maskFP32);
Mul(vresult, vresult, vx3, maskFP32);
Mul(vresultOne, vresultOne, vx3One, maskFP32);
... ...
```

### FP32 to BF16 merge in one to Zero

When you write back, you have to deal with ONE and ZERO.

```cpp
Cast<bfloat16_t, float, CAST_F32_TO_BF16_ONE>(vb16, vresultOne, maskFP32);
Cast<bfloat16_t, float, CAST_F32_TO_BF16_ZERO>(vb16, vresult, maskFP32);
StoreAlign<bfloat16_t, StoreDist::DIST_NORM>(yUb + base, vb16, maskBF16);
```

The order cannot be adjusted at will here because CAST_F32_TO_BF16_ZERO uses Mask MergeMode:MERGING to merge the Zero side results in the final BF16 register; CEST_F32_TO_BF16_ONE is restricted to MaskMegeMode:ZEROING, which is used to write first to one side results, while other unwritten positions are defaulted zero, leaving the Zero side side result coverage to write. The StoneAlign here also needs to change the StreetDist from DIST_PANK_B32 to DIST_NORM.

## Optimize the contrast between the rear

| Dimensions | Before optimizing | Optimize after |
| --- | --- | --- |
| Main loop VL | 64 | 128 |
| BF16 elements per round | 64 | 128 |
| FP32 Calculating Links | Single Link | Zero/one two-link |
| BF16 -> FP32 cast | layoutZMrgZ | CAST_BF16_TO_F32_ZERO + CAST_BF16_TO_F32_ONE |
| FP32 -> BF16 cast | layoutZMrgZRndRSatNS | CAST_F32_TO_BF16_ONE + CAST_F32_TO_BF16_ZERO |
| Main Pathload/store | DIST_UNPACK_B16 / DIST_PACK_B32 | DIST_NORM / DIST_NORM |
| Main points of return | Make Simple | Higher vector particle size and memory utilization |

## Summary

This optimisation mode applies to the following types of Regbase operator:

- Input/output to BF16

- FP32 intermediate

- Bf16-> fp32 and fp32-> bf16 conversions are frequent in the main path

- Small single-wheel vector particle size, low-bit wide data layout not fully utilized

- Bigshape main cycle takes a high proportion of time.

Reuse steps are as follows:

1. Confirm the original primary cycle BF16 processing particle size and FP32 register usage

2. Define Zero/one pairs CastTrain

3. Switch BF16 Main Pathload/store to DIST_NORM

4. Enter each BF16 into two sets of FP32 registers

5. Copy FP32 computational links to Zero/one

6. First one, then cast Zero

7. Align path and end block path, verify accuracy separately

8. Use msprof to compare before/after with larger shampee
