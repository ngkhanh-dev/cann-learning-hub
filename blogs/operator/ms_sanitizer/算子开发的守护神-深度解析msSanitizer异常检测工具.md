# Diagnosing Operator Errors with msSanitizer

Welcome to the Ascend C operator development tool depth exploration series. Yes. operator Have you ever encountered a problem in the development process: the code seems to be logical, but there are mysterious errors in precision, memory access anomalies, or an inexplicable failure of synchronisation?

Yes. Ascend In the development ecology of the AI chip, the MindSudio Sanitizer is our guardian of abnormal detection. It is a tool designed specifically for the development of a single operator site, capable of detecting and repairing a variety of anomalies at an early stage and ensuring the quality and stability of operator.

From the core function of msanitizer, this paper will provide an insight into how to use this tool to detect and locate anomalies through a practical Add operator case. Whether you're a newcomer to Ascend C or a senior developer who wants to improve the efficiency of development, I'm sure this article will give you new inspiration.

## I. Why do you need memsanizer?

In the Ascend C operator development, we face a few common anomalies:

| Unusual type | Problem expression | The difficulty of locating. |
|---------|---------|---------|
| Memory problem | Illegal reading and writing, memory leaks, asymmetrical access | ⭐⭐⭐⭐⭐ |
| Data competition issues | pipeline Interkernel/Internucletic Competition leads to an anomaly in accuracy | ⭐⭐⭐⭐ |
| No initialization problem | Dirt data reading leads to error of result | ⭐⭐⭐ |
| Synchronization problem | Sync command unmatched resulting in follow-up operator failed | ⭐⭐⭐⭐ |

These problems are often hidden — code translations are passed and even in some cases are functioning properly, but problems arise under certain conditions. The appearance of msSanitizer is intended to help us discover these problems at an early stage.

### Four core competencies for msSanitizer

There are four types of core abnormality detection functions offered by msSanitizer:

1. **Memory detection** - location of illegal reading and writing, nucleotide pedals, asymmetrical access, memory leaks, illegal release, etc.
2. **Competition testing** - Data competition issues identified such as pipeline competition, pipeline competition, internuclear competition etc.
3. **No initialization test** - detection of dirty data reading from memory not initialized
4. **Synchronization detection** - Position pre-sequencing unmatched synchronised command problem in operator

### Use Preconditions

Before using msanitizer, recommend adoption.`msOpST`The tool completes the operator function test in a real hardware environment to ensure that the basic function is correct before using msSanitizer for a depth anomaly test.

## II. GUIDELINES FOR THE USE OF MSSANITizer

### 2.1 Basic Usage Process

1. **Environmental Preparedness**: Reference to the "Environmental Preparedness" section in the operator Development Tool Document
2. **Compile operator**: Standard Assend C compilation process
3. **Generate test data**: rungen_data.py generate input data
4. **Run using msanitizer**: select different detection models as required
5. **Analysis of false information**: positioning problems based on msanitizer output

### 2.2 Common Command Summary

```bash
# Basic testing (illegal reading and writing / unsynchronous access)
mssanitizer ./demo

# Open memory leaks.
mssanitizer ./demo --leak-check=yes

# Enable assigned memory unused check
mssanitizer ./demo --check-unused-memory=yes

# Competition testing
mssanitizer ./demo --tool=racecheck

# No initialization test
mssanitizer ./demo --tool=initcheck
```

### 2.3 How to read the msSanitizer false information

The format for reporting errors in msSanitizer is uniform, and learning to read the format allows for quick positioning:

```
== sync, corrected by elderman ==
== sync, corrected by elderman == operator Name
== sync, corrected by elderman ==
```

**Key message interpretation:**
- **Error type: illigal write/misaligned access/LeakCheck etc., telling you what the problem is.
- **Size **: number of bytes abnormally accessed
- **Address**: Specific memory address of an anomaly
- **Memory type: UB (Unified Buffer Unified buffer zone)/ GM (Global Memory Global Memory)
- **operatorname**: Which operator problem
- **Block information**: Which AI Core/AIV block
- **Equipment number: ** On which equipment

### 2.4 Supported Products

- Atlas A3 training series/Atlas A3inference series
- Atlas A2 Training Series/Atlas A2 inference Series

### 2.5 Usage Limit

There are two types of unsupported detection scenes in msSanitizer:
- Not supported for multiline operator Test.
- Not supporting the detection of vector-class computation instructions that use masks

## Best practices: how to use msSanitizer efficiently

### 3.1 Test Order Recommendation

It is recommended that the tests be conducted in the following order, which will help you to systematically identify the problem:

1. **Pre-check basic function**: use msOpST to ensure that operator is correct
2. **Recheck memory test**: Fundamental problems of illegal reading and writing, alignment, etc.
3. **Leak detection**: ensure no memory leaks
4. **Final competition and initialization**: discovery of more hidden parallel problems

### 3.2 Checklist for Common Problems

| Problem phenomenon | Possible causes | Suggested Test Tool |
|---------|---------|-------------|
| Run crash | Illegal reading and writing, as opposed to alignment | Basicssanitizer |
| Wrong result. | Data competition, non-initialization | --tool=racecheck/initcheck |
| Continued growth of memory | Memory leaks | --leak-check=yes |
| Good times, bad times. | Data competition | --tool=racecheck |

## iv. msSanitizer's memory detection depth resolution

Now, through a practical Add operator case, let's see how msSanitizer helps us detect all kinds of RAM anomalies.

### 4.1 Case Background: Add operator Achieved

What we're about to achieve is a fixed shape. 72×4096 Adds operator, the formula is simple:

```python
z = x + y
```

Of which:
- x: Input, shape [72, 4096] and data type float
- y: Enter, shape [72, 4096] and data type float
- z: Output, shape [72, 4096] and data type float

A classic three-part implementation process for Add operator:
1. **CopyIn**: Removal of xGm and yGm on Global Memory to Local Memory
2. **Compute**: add-on to xLocal and yLocal
3. **CopyOut**: Removal of results from zLocal to Global Memory

### 4.2 Anomalous Scenario I: Illegal reading and writing

**Problem description**: Visits to undistributed memory areas

**Recover method**: Use wrong port size in DataCopy

```cpp
// 1. correct datacopy
AscendC::DataCopy(xLocal, xGm[i * TILE_LENGTH], TILE_LENGTH);    

// 2. illegal read of xGm (TILE_LENGTH*2)
// AscendC::DataCopy(xLocal, xGm[i * TILE_LENGTH], TILE_LENGTH * 2);
```

**** Problem analysis: Local Tensor x Local assigned the size of Tile_Length, but was misfilled with Tile_Length* 2, greater than the size of the xLocal assigned, thus triggering illegal reading and writing.

**:
```
====== ERROR: illegal write of size 16384
======    at 0x0 on UB in add_custom
======    in block aiv(0-7) on device 0
```

In the way we read it:
- `illegal write of size 16384`: Illegal writing of 16384 bytes detected
- `at 0x0 on UB`: abnormally occurred at 0x0 address in Unified Buffer
- `in add_custom`: in add_custom operator
- `in block aiv(0-7)`: in AIV 0-7

### 4.3 Anomalous scenario II: non-synchronous access

**Problem description**: Memory access does not meet byte alignment requirements

**Recover method**: use unaligned UB side address

```cpp
// 1. correct datacopy
AscendC::DataCopy(xLocal, xGm[i * TILE_LENGTH], TILE_LENGTH);    

// 3. misaligned access of xLocal (should be 32Byte aligned)
// AscendC::DataCopy(xLocal[5], xGm[i * TILE_LENGTH], TILE_LENGTH);
```

**Question analysis**: DataCoppy GM->UB handling, while the UB side address requires 32B alignment requirements, xLocal [5] is 5* sizeof(float) = 20 byte, does not match 32B, triggering an anomaly of alignment.

**:
```
====== ERROR: misaligned access of size 32
======    at 0x14 on UB in add_custom
======    in block aiv(0-7) on device 0
```

**Hardware background**:
In the Ascend AI chip, access by Unified Buffer usually requires the 32 byte alignment. Inconsistent access can lead to reduced performance, even hardware anomalies. These problems can be accurately detected by msSanitizer.

### 4.4 Anomalous Scenario III: Memory Leaks

**Problem description**: Unreleased after application for memory use, resulting in a continuous increase in memory occupancy during program operations

**Recover method**: Commentation of memory release code

```cpp
// 1. correct free for memory. If deleted, it will trigger memory leak check.  
aclrtFree(tilingDevice);
```

**Problem analysis**: After aclrtfree has been noted, tillingDevice has not been released after use, thus triggering RAM leakage detection.

**Note **: Call msanitizer to enter`--leak-check=yes`To open the assigned RAM leak check.

**:
```
====== ERROR: LeakCheck: detected memory leaks

======    Direct leak of 64 byte(s)
======      at 0x12c0c0013000 on GM
======      allocated in :0 (serialNo:0)
```

### 4.5 Anomalous scenario IV: assigned memory not used

**Problem description**: Unused after distribution of memory, resulting in waste of resources

**Recover method**: Allocation of memory in excess of actual requirements

```cpp
// 1. correct malloc for memory
aclrtMalloc((void **)(&inputDevice[i]), inputsInfo[i].length, ACL_MEM_MALLOC_HUGE_FIRST);

// 2. needed inputsInfo[i].length, but malloc length * 5, therefore trigger unused memory
// aclrtMalloc((void **)(&inputDevice[i]), inputsInfo[i].length * 5, ACL_MEM_MALLOC_HUGE_FIRST);
```

**Question analysis**: InputDevice[i] actually needs to be assigned inputsInfo[i]. Length, but inputsInfo[i].length*5, of which inputsInfo[i].length*4X was not used, triggering the unused RAM test of the allocation.

**Note **: Call msanitizer to enter`--check-unused-memory=yes`to open the assigned memory unused check.

**:
```
====== WARNING: Unused memory of 4718624 byte(s)
======    at 0x12c041200000 on GM
======    code in :0 (serialNo:260)
```

## V. COMPETITION EXCHANGE: Identified hidden problems in parallel calculations

Data competition is a common but difficult to locate problem in a multi-nuclear or pipeline parallel setting. The competition detection function of msSanitizer can help us to identify such problems.

### 5.1 What's a data competition?

The data competition takes place in:
- Multiple executables (different pipeline, different cores) visit the same memory at the same time
- At least one interview is about writing operations.
- There is no correct synchronisation mechanism to guarantee access sequence

In the pipeline parallel implementation of Add operator, we use SetFlag and WaitFlag to guarantee the removal of MTE2 GM->UB and the time series of Vector calculating Adds.

### 5.2 Anomalous scene: pipeline competition

**Problem description**: Delete synchronisation command, leading to calculation and removal of data

**Recover method**: Comment on SetFlag and WaitFlag

```cpp
// dependency of PIPE_MTE2 & PIPE_V caused by xLocal/yLocal in one single loop
// If SetFlag and WaitFlag are deleted, will trigger RAW 
AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
```

**Problem analysis**: Time series used by SetFlag and WaitFlag to secure MTE2 handling and Vector calculations. Deleting may lead to the calculation of Add before moving data, leading to reading of old data (RAW hazard), thus triggering competition testing.

**Note **: Call msanitizer to enter`--tool=racecheck`To start the competition test.

**:
```
====== ERROR: Potential RAW hazard detected at UB in add_custom on device 0:
======    PIPE_MTE2 Write at RAW()+0x4000 in block 0 (aiv) on device 0 at pc current 0xd08 (serialNo:25)
======    xxxxx
======    PIPE_V Read at RAW()+0x4000 in block 0 (aiv) on device 0 at pc current 0x1578 (serialNo:28)
======    xxxxx
```

**How to understand RAW haszard**:
- RAW = Read After Writer
- PIPE_MTE2 written at 0x4,000
- PIPE_V read at the same address
- But there is no correct sync to ensure that we read it when it's done.

## VI. Non-initialization of testing: a mysterious error to prevent dirty data

Direct reading without initialization after the memory application is one of the common reasons for the operator accuracy anomaly. Such problems are particularly hidden because the value of uninitiated memory is uncertain — sometimes it happens to be. 0 And the results look normal; Sometimes random values, the results are wrong.

### 6.1 Anomalous scene: not initialised read

**Problem description**: Memory application is not initialized, memory is not written, and uninitial value is read directly

**Recover method**: Comment on the initialization of GlobalBuffer

```cpp
// correct initialize of zGm. 
// If deleted, it will trigger uninitialized read
zGm.SetGlobalBuffer((__gm__ float *)z + AscendC::GetBlockIdx() * singleCoreLength, singleCoreLength);
```

**Problem analysis**: The zGm on the device side was not initialized prior to use, thus triggering the non-introduction test.

**Note **: Call msanitizer to enter`--tool=initcheck`To open an uninitiated test.

**:
```
====== ERROR: uninitialized read of size 1179648
======    at 0x12c041600000 on GM
```

## VII. SUMMARY AND REVIEW

Today, we went into the msanitizer anomaly detection tool, "Guardian" developed by Ascend C operator. Let's take a look at the main points:

### Review of core knowledge points

1. **Four major detection capabilities**: RAM, competitive, non-initial, synchronized testing
2. **How to read errors**: have access to a uniform reporting error format and quickly position the problem
3. **Memory detection**: Illegal reading and writing, unsynchronized access, memory leaks, unused memory
4. **Competition test**: Discovery pipeline Intern, pipeline Intra-nuclear data competition
5. **Non-initialization of detection**: Mystery error to prevent reading of dirty data
6. **Command options**: Select different detection modes as required

### The value of msSanitizer

- **Early detection of problems**: problem detected at the development stage to avoid online malfunctions
- **Precision location**: provision of detailed error reporting information to help fast-track positioning
- **Comprehensive coverage**: Covering all kinds of anomalies such as memory, competition, initialization, etc.
- **Easy to use **: Simple command line interface, fast-tracking hands

Although they are just tools, they are tools that make our operator development more robust and efficient. Hopefully, this in-depth analysis will help you to better use the msSanitizer to write a better Ascend C operator!

---

**References:**
- CANN community version 9.0.0-beta. 2 development document - msSanitizer
- This document code case reference:https://gitcode.com/cann/asc-devkit/blob/master/examples/01_simd_cpp_api/01_utilities/05_sanitizer/ms_sanitizer

(This paper is based on the CANN asc-devkit sample to support Atlas A3/A2 training and the inference series)
