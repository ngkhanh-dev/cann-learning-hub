# Understanding Regbase Programming Through Vector Addition

Hello, welcome to the deep exploration tour of Ascend C's in-depth learning programming. Yes. Ascend In the development ecology of the AI chip, Ascend C, as a high-performance programming language for AI Core, provides us with a complete programming system from top abstract to bottom-level control. And in this system, the Regbase programming paradigm is like a sophisticated surgical knife -- it allows us to operate the hardware register directly to control the flow of data and the computation process with the most fine particle size.

In the depth learning operator development, we often face a choice between fast delivery using a well-enclosed top API or deep-down exploitation of every silk potential. For most of the scenes, the top API is good enough; But the Regbase programming paradigm has become our secret weapon on the key path to extreme performance.

This paper will start with a hardware memory structure that will take down the core principles and best practices of regbase programming from one layer to another through a real vector-cum-accuracy case. Whether you're a newcomer to Ascend C or a senior developer who wants to get to the bottom of the board, I'm sure this article will give you new inspiration.

## I. Why do you need Regbase?

In the programming system of AscendC, there are two main programming paradigms:

- **Mambase (based on RAM)**: API is heavily enclosed and easily developed using LocalTensor
- **Regbase (remote memory)**: direct operation vector sender, maximum flexibility and optimal performance

The Regbase Vector Calculator API is designed specifically for the RegBase architecture, which allows us to directly operate the Vector units in the chip. The core difference between Regbase and base API is that:

| Feature | Basic API | Regbase API |
|------|---------|-------------|
| Enter Output | LocalTensor | Reg Vector Calculator |
| Right of control | Sealed Process | Self-control of data movement and calculation by users |
| Flexibility | Secondary | It's very high. |

## II. SIMD Vector Memory Architecture In-depth Analysis

Before we start writing codes, we must understand the memory level of hardware, which is the basis for Regbase programming.

### 2.1 Memory Tier Structure

```
┌─────────────────────────────────────────┐
│          Global Memory (GM)             │
│          High capacity, slower access   │
└────────────────┬────────────────────────┘
                 │ DataCopy
                 ↓
┌─────────────────────────────────────────┐
│          Unified Buffer (UB)             │
│          Shared within a core            │
└────────────────┬────────────────────────┘
                 │ Load/Store
                 ↓
┌─────────────────────────────────────────┐
│          VF vector register file         │
│          SIMD-private, close to compute  │
│  ┌───────────────────────────────────┐  │
│  │ RegTensor1: register tensor       │  │
│  │ RegTensor2: register tensor       │  │
│  │ MaskReg: mask register            │  │
│  └───────────────────────────────────┘  │
└─────────────────────────────────────────┘
```

### 2.2 Critical Hardware Constraint (Very important!) ）

**Rule No. 1: Cannot load directly from GM to the register**

The SIMD architecture does not support the direct loading of data from Global Memory to Reg vector computing of the register. The data flow must be:
```
GM → UB → VF registers → compute → VF registers → UB → GM
```

**Rule number two: all VF Reg share the same UB**

In an AI Core, all vector units share the same Unified Buffer. This means we need to plan the use of UB rationally.

**Rule III: The register is private memory**

Each vector unit has its own privately owned VF Reg, which provides natural support for data parallelism.

## III. REgbase programming model

### 3.1 vector function

The core of regbase programming is vector function. Use`__simd_vf__`Tags:

```cpp
template <typename T>
__simd_vf__ inline void AddVF(__ubuf__ T* dstAddr, ...)
{
    // The code in this is sent to the vector operation.
    // Calculate API server using the Reg vector
}
```

`__simd_vf__`It's a compiler command, which tells the compiler:
- This function is to be performed on the vector operation unit
- inside a function you can calculate API using a Reg vector
- Caller needs to call this function from AI Core's vector control stream

### 3.2 Regbase vs Mambase Call Level Contrast

Let us understand the differences between the two paradigms by means of a comparative map:

**Mambase Call Level:**
```
Kernel → LocalTensor → basic API (automatic transfers) → compute
```

**Regbase calling level:**
```
Kernel → UB pointer → load into registers → compute → store to UB
```

That's the source of Regbase's flexibility -- you control every step.

## IV. In-depth cases: matrix-line cumulative

Now we're going to use a practical case to show the complete process of regbase programming. The functions to be achieved are:

Enter a 64×64 matrix to add row by row:
```
y[0] = x[0]
y[1] = x[1] + y[0]
y[2] = x[2] + y[1]
...
y[i] = x[i] + y[i-1]
```

### 4.1 Overall architecture design

We use a classic three-part structure:

```cpp
__aicore__ inline void Process()
{
    CopyIn();   // 1. GM → UB
    Compute();  // 2. UB — Reg — Calculating
    CopyOut();  // 3. UB → GM
}
```

### 4.2 CopyIn: Data moved from GM to UB

```cpp
__aicore__ inline void CopyIn()
{
    // Allocation of LocalTensor from Queue
    AscendC::LocalTensor<T> xLocal = inQueueX.AllocTensor<T>();

    // Execute Global Memory to Unified Buffer
    AscendC::DataCopy(xLocal, xGm, count);

    // Join the team for follow-up use by Compute
    inQueueX.EnQue<T>(xLocal);
}
```

**Key points:**
- `DataCopy`It's an anecdotal, but the queuing mechanism will help us with the synchronization.
- Use queues to easily expand to pipeline in parallel

### 4.3 Compute: depth of core calculations

This is the best part. Let's break it down one by one:

```cpp
__aicore__ inline void Compute()
{
    // 1. Remove input Tensor
    AscendC::LocalTensor<T> xLocal = inQueueX.DeQue<T>();
    AscendC::LocalTensor<T> yLocal = outQueueY.AllocTensor<T>();

    // 2. Copy x to y (y [0]=x [0]])
    AscendC::DataCopy(yLocal, xLocal, inner * outter);

    // 3. Get the physical address of UB -- this is the bridge linking UB to the register.
    __ubuf__ T* dstAddr = reinterpret_cast<__ubuf__ T*>(yLocal.GetPhyAddr());

    // 4. Calculate the amount of data that a single vector operation can process
    constexpr uint32_t oneRepeatSize = AscendC::GetVecLen() / sizeof(T);

    // 5. How many turns do you need to calculate?
    uint16_t repeatTimes = AscendC::CeilDivision(inner, oneRepeatSize);

    // 6. Call real Regbase to calculate
    AddVF(dstAddr, inner, outter, repeatTimes, oneRepeatSize);

    outQueueY.EnQue<T>(yLocal);
}
```

**One deep understanding of one RepeatSize:**

`AscendC::GetVecLen()`Returns the bytes of a vector unit that can be processed at once. For float32:
- Assuming vector length is 256 bytes
- OneRepeatSize = 256/ 4 = 64 float
- That means a vector command can handle the addition of 64 floats.

That's the power of SIMD!

### 4.4 AddVF: The essence of Regbase programming

Now let's go deep into the core vector function:

```cpp
template <typename T>
__simd_vf__ inline void AddVF(__ubuf__ T* dstAddr, uint32_t inner, uint32_t outter,
                              uint32_t repeatTimes, uint32_t oneRepeatSize)
{
    // ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    // Step one: Create a mask register
    // ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    // All elements are involved in the calculation.
    AscendC::Reg::MaskReg mask = AscendC::Reg::CreateMask<T, AscendC::Reg::MaskPattern::ALL>();

    // The role of the mask: In vector calculations, sometimes we just have to deal with some elements.
    // For example, the last time a repeat might be less than one RepeatSize element.
    // It'll take a mask to get mask off the over-extended element.

    // ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    // Step two: declaration of register loads
    // ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    AscendC::Reg::RegTensor<T> srcReg;  // Store line 1
    AscendC::Reg::RegTensor<T> dstReg;  // Store line i+1, as a result

    // RegTensor is an abstract vector register.
    // It's not a single register, it's a combination of a set of transmitters.
    // Capable of accommodating one RepeatSize T-type elements

    // ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    // Step three: Outer cycle (through rows)
    // ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    // Note that this is outter-1, because we're dealing with the i+1 lines.
    for (uint16_t i = 0; i < outter - 1; ++i) {

        // ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        // Step four: inner cycle (through a row of data blocks)
        // ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

        for (uint16_t j = 0; j < repeatTimes; ++j) {

            // ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
            // Step five: Load - Loading from UB to register
            // ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

            // Load data from line 1 to srcReg
            AscendC::Reg::LoadAlign(srcReg, dstAddr + i * inner + j * oneRepeatSize);

            // Load data from line i+1 to dstReg
            AscendC::Reg::LoadAlign(dstReg, dstAddr + (i + 1) * inner + j * oneRepeatSize);

            // LoadAlign requires that the address be aligned to the vector boundary
            // That's why we calculated one RepeatSize and cut the data accordingly.

            // ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
            // Step six: Compute - vector addition
            // ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

            // Execute: dstReg = dstReg + srcReg
            AscendC::Reg::Add(dstReg, dstReg, srcReg, mask);

            // It's a vector order!
            // One RepeatSize elements are completed at the same time during a clock cycle
            // That's the core strength of the SIMD architecture.

            // ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
            // Step seven: Store - Repository of UB from the register
            // ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

            AscendC::Reg::StoreAlign(dstAddr + (i + 1) * inner + j * oneRepeatSize, dstReg, mask);

            // Now the results in the dstReg have been rewritten.
            // The next i+1 is here i+1

            // ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
            // Step 8: Memory Barrier - Memory barrier
            // ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

            AscendC::Reg::LocalMemBar<AscendC::Reg::MemType::VEC_STORE,
                                       AscendC::Reg::MemType::VEC_LOAD>();

            // Xiang, this is the most critical line of code!

            // Why do you need a barrier?
            // Because next cycle i = current i + 1
            // That's when the srcReg was now the dstReg.
            // We have to make sure that Store's done before we can execute the next Load.

            // The meaning of the barrier:
            // "All the VEC_STORE operations before the barrier are completed,
            //  "to perform the VEC_LOAD operation after the barrier."

            // Without this code, there's a data competition, and it's a mistake!
        }
    }
}
```

## V. pipeline Synchronous Control Depth Parsing

In the code above, we used it.`LocalMemBar`And this is a synchronisation mechanism in regbase programming. Let's get to the point of synchronization.

### 5.1 Why do you need to synchronize?

Modern processors are executed in a random manner and hardware reorders instructions to optimize performance. However, where data are dependent, we must ensure that certain directives are completed before others.

In our case, the data depend on:
```
Store row i+1 → load row i+1 as the next src
```

### 5.2 LogalMembar's working principles

```cpp
LocalMemBar<BeforeType, AfterType>()
```

This barrier guarantees:
- Of All Types`BeforeType`The command is completed before the barrier.
- Then you can execute the type`AfterType`Commands

Common memory type:
- `VEC_STORE`: vector storage command
- `VEC_LOAD`: vector load command
- `VEC_CMP`: vector comparison command

## VI. DESCREAM OF REG VALUATION TRANSFERS

### 6.1 MaskReg (shadow register)

The mask register is used to control which elements of the vector calculation are involved in the calculation.

```cpp
// Common mask mode
MaskPattern::ALL          // All elements involved.
MaskPattern::SEQUENCE     // Participation of the former N element
MaskPattern::EVERY_OTHER  // One by one.
```

### 6.2 RegTensor (receiver stretch)

RegTensor is an abstract concept that represents a set of vectors that can accommodate multiple data elements.

```cpp
AscendC::Reg::RegTensor<T> reg;
```

RegTensor's capacity by`GetVecLen()`and data type T jointly.

## VII. BEST PRACTICE OF REgbase programming

### 7.1 Data Alignment

Always Use`LoadAlign`and`StoreAlign`to ensure that the address is aligned to the vector boundary. The alignment visit was much faster than the non-segment visit.

### 7.2 Rational use of mask

Don't always use it`ALL`Mode. In the last rotation of the cycle, if the data are less than one vector length, cross-border access should be avoided with the appropriate mask.

### 7.3 Reduce the use of memory barriers

Memory barriers affect performance because they suspend pipeline. The barriers are used only where data are truly dependent.

### 7.4 fully utilize vector length

The more data are processed by a single vector operation, the more efficient the calculation is. Press as much as possible.`oneRepeatSize`To organize the data.

## VIII. SUMMARY AND REVIEW

Today, we look into the Regbase programming paradigm from the hardware architecture. Let's take a look at the main points:

### Review of core knowledge points

1. **Memory level**: GM  UB  VF Reg, understand this stream as the foundation
2. **Vector function**: Use`__simd_vf__`Mark, execute in vector units
3. **Regbase :CreateMask  Load Compute  Store
4. **Memory barrier**: used when data are relied upon to ensure correctness
5. **Data alignment**: align access to optimize performance

### The regbase fit.

- Critical path requiring extreme performance
- A special calculation mode that API cannot satisfy
- A scene requiring precision control command scheduling
- Algorithms with special requirements for data layout

Regbase programming, although at a lower level, is precisely this direct control of hardware that allows us to fully exploit the computing potential of the Ascend chip. I hope this in-depth analysis will help you better understand and use Regbase!

---

**References:**
- CANN community version 9.0.0-beta. 2 development document
- Ascend C operator Development Guide - Reg Vector Calculating Programming
- This document code case reference:https://gitcode.com/cann/asc-devkit/blob/master/examples/01_simd_cpp_api/00_introduction/04_reg_compute/add

(This example achieves y=x+x self-increment (4 nuclear segment), no Local Membar, no Create Mask (covering interface is AscendC: Reg: Updatemask). This paper is based on the CANN asc-devkit sample, supporting Ascend 950PR/Ascend 950DT products)
