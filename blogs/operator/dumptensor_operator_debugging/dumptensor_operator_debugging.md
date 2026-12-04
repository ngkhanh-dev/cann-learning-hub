# Debugging Incorrect Operator Outputs with DumpTensor

On CPUs, `printf` can inspect intermediate values. An NPU operator normally exposes only its final output, which makes on-chip state harder to inspect.

`DumpTensor` Filling this gap. It allows operator to print out the Tensor contents of any storage location (GM, UB, L1) at the time of operation, to create an observable point at every step of the data flow, and to debug the black box into the white box.

This is a full presentation through a real Bug case. `DumpTensor` and debugging ideas.

## API Annotations

### Basic interfaces

```
// Print LocalTensor
AscendC::DumpTensor(const LocalTensor<T> &tensor, uint32_t desc, uint32_t dumpSize);

// Print GlobalTensor
AscendC::DumpTensor(const GlobalTensor<T>& tensor, uint32_t desc, uint32_t dumpSize);

```

| Parameters | Type | Annotations |
| --- | --- | --- |
| tensor | LocalTensor / GlobalTensor | Tensor to Print |
| desc | uint32_t | Custom identifier to distinguish between different print points, suggested sequentially numbered |
| dumpSize | uint32_t | Number of elements printed |

### Matrix-style output

When Tensor represents a two-dimensional matrix, you can enter shape information and output more intuitive:

```
uint32_t shape[] = {3, 3};
AscendC::ShapeInfo shapeInfo(2, shape);  // 2 dimensions, shape 3x3
AscendC::DumpTensor(tensor, 10, 9, shapeInfo);

```

Output:

```
DumpTensor: desc=10, addr=0, data_type=float16, position=UB, dump_size=9
[[1.000000, 2.000000, 3.000000],
 [4.000000, 5.000000, 6.000000],
 [7.000000, 8.000000, 9.000000]]

```

### Print local data

`DumpTensor` Supports printing from any Tensor offset position:

```
// Print 16 elements starting with the 64 element
AscendC::DumpTensor(xLocal[64], 0, 16);

```

That's it. `DumpTensor` Core usage. The following documents can be consulted for complete argument description and example calls:

- DumpTensor API Documenthttps://www.hiascend.com/document/detail/zh/CANNCommunityEdition/900beta1/API/ascendcopapi/atlasascendc_api_07_0192.html

- Asc-tools: Kernel Debug Data Show Samplehttps://gitcode.com/cann/asc-tools/tree/master/examples/01_show_kernel_debug_data

- Ascend C operator Development Document Manualhttps://www.hiascend.com/document/detail/zh/CANNCommunityEdition/900beta1/opdevg/Ascendcopdevg/atlas_ascendc_map_10_0002.html

## Debug thinking: moving forward along the data stream

The core idea for adding the print point is that the first output anomaly is found, and the problem is there, along the data flow direction, from the front end (input data) to the back.

```
Input → [dump 1] → CopyIn → [dump 2] → Compute → [dump 3] → CopyOut → [dump 4] → Output

```

Confirm the original input correctly at the print point 1 and then move to the print point 2 to verify the port results, and so on - the first abnormal print point is the wrong step. Once it's located at the problem point, there is no need to look back.

## Actual case: Add operator Output of the second half of the data error

### Problem description

Develops an Add operator, adding two vectors to each element. operator Discreet data using Tiling `Process(progress)` Complete the removal and calculation of each piece,`progress` is the current iterative block index (starting with 0). This example is divided into two different categories, each dealing with 8 elements:

- Enter `x`(block 0 responsible part):`[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]`

- Enter `y`：`[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]`

- Expected output:`[2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17]`

- Actual output:`[2, 3, 4, 5, 6, 7, 8, 9, 2, 3, 4, 5, 6, 7, 8, 9]`

The latter part of the data is clearly a repetition of the first iterative result. However, by looking at the code, the problem may arise in the context of input data, removal logic or computational logic, which is not easy to judge.

### Problem code

`Process` is the main cycle of operator, which is called in turn by the number of Tile by the CopyIn → Compute  CopyOut,`progress` It's a circular variable. `i`, which indicates that the first blocks are currently being dealt with:

```
__aicore__ inline void Process()
{
    int32_t loopCount = this->tileNum * BUFFER_NUM;
    for (int32_t i = 0; i < loopCount; i++) {
        CopyIn(i);
        Compute(i);
        CopyOut(i);
    }
}

```

Each of the three sub-functions is assigned to each function. `progress` Calculate the offset address in GM for the current block for parameters:

```
__aicore__ inline void CopyIn(int32_t progress)
{
    AscendC::LocalTensor<float> xLocal = inQueueX.AllocTensor<float>();
    AscendC::LocalTensor<float> yLocal = inQueueY.AllocTensor<float>();
    AscendC::DataCopy(xLocal, xGm, this->tileLength);  // Xiao Xiang, move it from scratch every time
    AscendC::DataCopy(yLocal, yGm, this->tileLength);  // Xiao Xiang, move it from scratch every time
    inQueueX.EnQue(xLocal);
    inQueueY.EnQue(yLocal);
}

__aicore__ inline void Compute(int32_t progress)
{
    AscendC::LocalTensor<float> xLocal = inQueueX.DeQue<float>();
    AscendC::LocalTensor<float> yLocal = inQueueY.DeQue<float>();
    AscendC::LocalTensor<float> zLocal = outQueueZ.AllocTensor<float>();
    AscendC::Add(zLocal, xLocal, yLocal, this->tileLength);
    inQueueX.FreeTensor(xLocal);
    inQueueY.FreeTensor(yLocal);
    outQueueZ.EnQue<float>(zLocal);
}

__aicore__ inline void CopyOut(int32_t progress)
{
    AscendC::LocalTensor<float> zLocal = outQueueZ.DeQue<float>();
    AscendC::DataCopy(zGm[progress * this->tileLength], zLocal, this->tileLength);
    outQueueZ.FreeTensor(zLocal);
}

```

### Add Print Point, Step by Step

Step 1: Validate GM side raw input data

Yes. `Process` function is printed before the function is looped:

```
AscendC::DumpTensor(xGm, 1, 8);
AscendC::DumpTensor(yGm, 2, 8);

```

Output:

```
DumpTensor: desc=1, position=GM, data_type=float32, dump_size=8
[ 1.000000, 2.000000, 3.000000, 4.000000, 5.000000, 6.000000, 7.000000, 8.000000 (the first Tile data)

DumpTensor: desc=2, position=GM, data_type=float32, dump_size=8
[1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000]  ✓

```

The original input is correct. The problem is not at the source of the data.

Step 2: Validate moving UB data

Yes. `CopyIn` It's... `EnQue` Print before. Since the same line of code will be implemented at each rotation, it will be necessary to distinguish the output from the output from the output from the output from the output from the output from the output from that of the other line - `progress` Collapse to `desc` Up: 0 Sub-Extraction `desc=10`, the 1-EXT output `desc=11`And so on.

```
// progress=0 gives desc=10, progress=1 gives desc=11, and so on.
AscendC::DumpTensor(xLocal, 10 + progress, this->tileLength);

```

First time output (progress=0):

```
DumpTensor: desc=10, position=UB, dump_size=8
[1.000000, 2.000000, 3.000000, 4.000000, 5.000000, 6.000000, 7.000000, 8.000000]  ✓

```

Second round (progress=1) output:

```
DumpTensor: desc=11, position=UB, dump_size=8
[1.000000, 2.000000, 3.000000, 4.000000, 5.000000, 6.000000, 7.000000, 8.000000]  ✗  Expected [9, 10, 11, 12, 13, 14, 15, 16]

```

The problem was identified: the data moved in the second time was identical to the first time, with a description `CopyIn` No press. `progress` Advances the address deviation, reading from the GM starting position every time.

### Repair

```
__aicore__ inline void CopyIn(int32_t progress)
{
    AscendC::LocalTensor<float> xLocal = inQueueX.AllocTensor<float>();
    AscendC::LocalTensor<float> yLocal = inQueueY.AllocTensor<float>();
    // Repair: calculate correct GM offset address with progress
    AscendC::DataCopy(xLocal, xGm[progress * this->tileLength], this->tileLength);
    AscendC::DataCopy(yLocal, yGm[progress * this->tileLength], this->tileLength);
    inQueueX.EnQue(xLocal);
    inQueueY.EnQue(yLocal);
}

```

Prints the second time after restoration `[9, 10, 11, 12, 13, 14, 15, 16]`, the final output becomes correctly `[2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17]`.

Tips: Remove DumpTensor after debugging, otherwise it affects operator performance.

## Summing up

The newly provided DumpTensor tool by Ascend C further enhances the problem positioning capability in the operator development: when an operator precision anomaly occurs, the developers can print Tensor data directly for the operator internal stages, and quickly judge whether the problem is specific to input processing, the computation process or the write-back of results, thus significantly shortening the path and increasing the debugging efficiency. AssendC is also continuously upgrading around ease of use, continuously reducing the costs of operator development and maintenance by simplifying the complexity of the project, emphasizing capacity for measurement, optimizing problem positioning experiences and introducing AI-assisted programming, enabling developers to achieve operator realization, validation and optimization more efficiently and continuously improving development efficiency and experience.
