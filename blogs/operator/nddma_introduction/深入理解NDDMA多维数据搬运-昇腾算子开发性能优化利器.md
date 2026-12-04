# Multidimensional Data Movement with NDDMA

---

## 🔥 Introduction: Are you still recycling data manually?

In Ascend C operator Do you often encounter these pains in the development process:
- You have to write your own loops to be inefficient.
- Matrix conversion requires manual calculation of deviation address, long code and easy error
- It's a multi-dimensional data cut, a broadcast that requires a multi-layer loop. compute capacity It's all wasted on the data.

Today, we present the new generation of Ascend C chip hardware feature: **NDDMA (N-Dimensional DMA, multidimensional direct memory access)**, which can automatically complete multiple changes like Padding/Transpose/Broadcast/Slice in the process of data movement**, and can do dozens of lines of code with only one API call, with multiple performances!

After reading this, you will get:
1. Understanding the core principles and advantages of NDDMA
2. Master of 5 typical NNDDA use scenes
3. See how NNDDA's parameters are configured
4. ✅ Learn to integrate NDDMA in your own operator
5. Get the list of NDDMA best practices.

---

## Base concept: What is NDDMA?

### DEDMA Definitions
The NDDMA (N-Dimensional DMA) is a hardware acceleration multi-dimensional data removal function provided by the **Ascend new generation chip (Atlas 350 acceleration card and follow-up product),** which supports flexible configuration of step length (Stride) and Padding parameters for each dimension, and automated data conversions while moving data.

### Official support
| Products | Whether NNDDA is supported |
| ---- | ---- |
| Atlas 350 acceleration card | Full support. |
| Atlas A3/A2 series | Not yet. |
| Old Atlas inference/ Training Series | Not yet. |

### DNDDA vs Traditional DataCopy Comparison
| Contrast | Tradition 1DataCoppy | NDDMA Multidimensional DMA |
|--------|-----------------|--------------|
| Support dimension | We can only move one dimension in succession. | Support N-D (max. 5-D) |
| Data Conversion | It takes software recycling to complete the move. | Move + change step complete, hardware acceleration |
| Code volume | Need to write multi-layered computing address | Configure parameters, one API call complete |
| Performance | Software loops cost a lot, CPU takes a lot. | Hardware autoprocessing, efficiency enhancement 3 ~ 5 times |
| Applied scene | Simple Continuous Data Removal | Complex multi-dimensional data transformation scenario |

---

## Typical application scenario: 5 I'm running out of power.

We'll take the official example. `data_copy_gm2ub_nddma` For example, see what common data operations NNDDA can achieve:

### Scene 1:Padding Filling
**Demand**: input `[16, 32]` Matrix, Fill 0, Output `[32, 64]`
```cpp
// Parameter Configuration
AscendC::NdDmaLoopInfo<2> loopInfo{
  {1, 32},      // Step per dimension
  {1, 64},      // destination dimensionstep
  {32, 16},     // Total Source Length
  {15, 13},     // Left/Uppading
  {17, 3}       // right/downpadding
};
AscendC::NdDmaParams<float, 2> params{loopInfo, 0}; // Padding is 0
AscendC::DataCopy<float, 2>(xLocal, xGm, params);
```
**Application site**: The file layer input features boundary to be filled to ensure that the output size remains constant.

### Scene 2: Nearest Padding Recent Neighbor Filling
**Demand**: input `[28, 15]` Matrix, fill to `[32, 32]`, use boundary data instead of 0
```cpp
AscendC::NdDmaLoopInfo<2> loopInfo{{1, 15}, {1, 32}, {15, 28}, {11, 3}, {6, 1}};
AscendC::NdDmaParams<float, 2> params{loopInfo, 0};
static constexpr AscendC::NdDmaConfig dmaConfig = {true}; // Open the nearest neighbor fill.
AscendC::DataCopy<float, 2, dmaConfig>(xLocal, xGm, params);
```
**Application scene**: image pre-processing, high border accuracy operator.

### Scene 3: Transpose Conversion
**Demand**: input `[16, 64]` Matrix, Convert To `[64, 16]`
```cpp
// Key: Exchange source and destination stride configuration
AscendC::NdDmaLoopInfo<2> loopInfo{{1, 64}, {16, 1}, {64, 16}, {0, 0}, {0, 0}};
AscendC::NdDmaParams<float, 2> params{loopInfo, 0};
AscendC::DataCopy<float, 2>(xLocal, xGm, params);
```
**Application scene**: pre-dimensional conversion of arrays, Transformer Attention Layer QKV-dimensional exchange.

### Scene 4: Broadcast
**Demand**: input `[1, 16]` vectors, broadcast as `[3, 16]` Matrix
```cpp
// Key: Set the source of broadcast dimensions to 0, repeat the same line
AscendC::NdDmaLoopInfo<2> loopInfo{{1, 0}, {1, 16}, {16, 3}, {0, 0}, {0, 0}};
AscendC::NdDmaParams<float, 2> params{loopInfo, 0};
AscendC::DataCopy<float, 2>(xLocal, xGm, params);
```
**Application scenario**: offset added, unilayered parameters broadcast, vector matrix calculation.

### Scene 5:Slice Slice
**Needs**: From `[32, 64]` Pick the upper left corner in the big matrix `[16, 16]` Subsets
```cpp
AscendC::NdDmaLoopInfo<2> loopInfo{{1, 64}, {1, 16}, {16, 16}, {0, 0}, {0, 0}};
AscendC::NdDmaParams<float, 2> params{loopInfo, 0};
AscendC::DataCopy<float, 2>(xLocal, xGm, params);
```
**Application scenario**: Characteristic block calculation, large slice processing.

---

## Core code depth: how do parameters fit?

The core of NNDDA is `NdDmaLoopInfo` This parameter structure, we use two-dimensionals as an example to decode the meaning of each field:

```cpp
// 2D NNDDA Parameter Configuration
AscendC::NdDmaLoopInfo<2> loopInfo{
  {srcStep0, srcStep1},    // The length of steps per dimension of the source data (number of elements per step)
  {dstStep0, dstStep1},    // The length of the destination data per dimension
  {srcLen0, srcLen1},      // Total length of source data per dimension
  {padLeft0, padLeft1},    // Left/padding length per dimension
  {padRight0, padRight1}   // Page length per dimension to the right/down
};
```

### Core rationale: Change through Step
The essence of different operations is different configurations of the length of the steps:
- **Conversion**: step configuration for exchange sources and purpose
- **Broadcasting**: 0 (repeated reading of the same location)
- **Slice**: Set source length to the required size of the slice
- **Padding**: Configure up and downpading parameters

---

## Complete implementation process: from input to output

Take as an example the complete official sample, and look at the integration process of NDDMA in operator:

### Step 1: Define scenario parameters
```cpp
#if SCENARIO_NUM == 1
    constexpr uint32_t SRC_TOTAL_LENGTH = 16 * 32;
    constexpr uint32_t DST_TOTAL_LENGTH = 32 * 64;
// Parameters for other scenarios...
#endif
```

### Step 2: kernel Achieved
```cpp
template <typename T>
class KernelDataCopy {
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, uint32_t xCountIn, uint32_t yCountIn, AscendC::TPipe* pipeIn) {
        // Initialize Global Memory pointers and queues
        xGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x));
        yGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y));
        pipe->InitBuffer(inQueueX, 1, xCount * sizeof(T));
        pipe->InitBuffer(outQueueY, 1, yCount * sizeof(T));
    }

    __aicore__ inline void Process() {
        CopyIn();  // Moved from GM to UB using NDDMA while completing the conversion
        CopyOut(); // Remove GM from UB
    }

private:
    __aicore__ inline void CopyIn() {
        AscendC::LocalTensor<T> xLocal = inQueueX.AllocTensor<T>();
        // Configure NDDMA parameters according to different scenarios
        if constexpr (scenarioNum == 1) {
            AscendC::NdDmaLoopInfo<2> loopInfo{{1, 32}, {1, 64}, {32, 16}, {15, 13}, {17, 3}};
            AscendC::NdDmaParams<T, 2> params{loopInfo, 0};
            AscendC::NdDmaDci(); // Refresh Cache
            AscendC::DataCopy<T, 2>(xLocal, xGm, params);
        }
        // Parameter Configuration of Other Scenes...
        inQueueX.EnQue(xLocal);
    }

    __aicore__ inline void CopyOut() {
        // And then they moved the GM back from UB.
        AscendC::LocalTensor<T> xLocal = inQueueX.DeQue<T>();
        AscendC::LocalTensor<T> yLocal = outQueueY.AllocTensor<T>();
        AscendC::DataCopy(yLocal, xLocal, yCount);
        outQueueY.EnQue<T>(yLocal);
        inQueueX.FreeTensor(xLocal);
        
        AscendC::LocalTensor<T> yOutLocal = outQueueY.DeQue<T>();
        AscendC::DataCopy(yGm, yOutLocal, yCount);
        outQueueY.FreeTensor(yOutLocal);
    }
};
```

### Step 3: kernel Call
```cpp
__global__ __vector__ void datacopy_custom(GM_ADDR x, GM_ADDR y) {
    AscendC::TPipe pipe;
    KernelDataCopy<float> op;
    op.Init(x, y, SRC_TOTAL_LENGTH, DST_TOTAL_LENGTH, &pipe);
    op.Process();
}
```

---

## • Summary of best practices: a guide to safe haven

### Note using NDDMA:
1. **Chip compatibility check**: confirm first whether the target chip supports NDDA, currently only Atlas 350 and subsequent product support
2. **Width alignment requirements**: Different data types have different alignment requirements and float type recommendations are aligned to 32 bytes
3. **Reasonable configuration of Queue depth**: Configure reasonable Queue depth according to the size of the data to avoid overflow of memory
4. **Call NdDmadci to refresh cache**: every time a NDDMA call is recommended to update cache to ensure data consistency
5. **Priority hardware for conversion**: no software loop for any operation that can be done via NDDA
6. **❌ Do not read data immediately after NDDMA**: need to wait until the DMA port is complete before the data is operational
7. **❌ Do not configure dimensions beyond hardware support**: current maximum support 5-dimensional configuration

### Performance optimization techniques:
- As much as possible, multiple consecutive small moves are combined into one NNDDA call to reduce DMA start-up costs
- Rationalize stride parameters to keep memory access as continuous as possible and improve the Cache Hit
- For complex scenarios, multiple changes can be combined into a NDDMA move

---

## • Summary and review

Today, we learn Ascend NDDMA multi-dimensional data-handling technology:
1. **What's NDDMA?** A multidimensional data removal interface for hardware acceleration to support moving + transformation step complete
2. **5 Model scenario**: Padding/Nearest Padding/Transpose/Broadcast/Slick
3. **Parameter configuration method**: 5 group parameters for NdDma LoopInfo structures
4. **Complete Implementation Process**: Full Process from Parameter Definition to Integrated kernel
5. **Best practices**: use of care and performance optimization techniques

NDDMA is... Ascend  operator Development of performance-enhancing sharps, especially for data-intensive operator, with a good NDDMA, you can significantly reduce the cost of data removal, compute capacity It's really in the calculations.

---

## References
1. [CANN official file: multidimensional data movement (ISSI)](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/900beta2/API/ascendcopapi/atlasascendc_api_07_00131.html)
2. Ascend Official sample warehouse:[data_copy_gm2ub_nddma](https://gitcode.com/cann/asc-devkit/blob/master/examples/01_simd_cpp_api/02_features/03_basic_api/00_data_movement/data_copy_gm2ub_nddma/README.md)
3. Ascend C operator Development Guide
