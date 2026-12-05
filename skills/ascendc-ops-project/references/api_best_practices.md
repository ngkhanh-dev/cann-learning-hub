# Ascend C API Best Practices

This quick reference draws on the `ascendc-api-best-practices` skill.

---

## APIs Restricted to Debugging

Avoid these APIs in production code.

| API | Performance issue | Alternative |
|-----|---------|---------|
| `GlobalTensor::SetValue()` | Writes one element at a time | `DataCopyPad` |
| `GlobalTensor::GetValue()` | Reads one element at a time | `DataCopyPad` |

Use them for debugging only.
```cpp
// Debugging: inspect one element
AscendC::printf("debug: xGm[0]=%f\n", xGm.GetValue(0));
```

---

## Choosing Between DataCopy and DataCopyPad

**Prefer DataCopyPad.**

| Scenario | API | Rationale |
|-----|-----|------|
| **Unaligned or uncertain alignment** | `DataCopyPad` | Handles aligned and unaligned transfers and avoids boundary errors |
| **Transfer size is a multiple of 32 bytes** | `DataCopy` or `DataCopyPad` | Use `DataCopy` when alignment is guaranteed. `DataCopyPad` handles more cases. |

### 32-Byte Alignment Requirements

| Data type | Elements per aligned unit | Minimum alignment (bytes) |
|---------|-----------|--------------|
| half (2 bytes) | 16 | 32 |
| float (4 bytes) | 8 | 32 |
| int32_t (4 bytes) | 8 | 32 |

### DataCopyPad Example

```cpp
// CopyIn（GM → UB）
AscendC::DataCopyParams copyParams{1, cols * sizeof(float), 0, 0};
AscendC::DataCopyPadParams padParams{false, 0, 0, 0};
AscendC::DataCopyPad(xLocal, xGm, copyParams, padParams);

// CopyOut（UB → GM）
AscendC::DataCopyPad(yGm, yLocal, copyParams);
```

---

## Choosing Between TBuf and TQue

| Scenario | Recommended type | Rationale |
|-----|---------|------|
| MTE2/MTE3 transfer buffer | `TQue<VECIN/VECOUT>` | Use EnQue and DeQue to overlap transfers with vector computation |
| Vector computation scratch buffer | `TBuf<VECCALC>` | Use `Get<T>()` for a buffer with no MTE transfers |
| Double buffering | `TQue` + `InitBuffer(que, 2, size)` | Set `num=2` in `InitBuffer` |

### Using TQue

```cpp
// Keep the template depth at 1. Set the InitBuffer num argument for double buffering.
AscendC::TQue<AscendC::TPosition::VECIN, 1> inQueueX;
pipe->InitBuffer(inQueueX, 2, bufferSize);  // num=2 enables double buffering

AscendC::LocalTensor<half> x = inQueueX.AllocTensor<half>();
AscendC::DataCopyPad(x, xGm, {1, size * sizeof(half), 0, 0}, {false, 0, 0, 0});
inQueueX.EnQue(x);
// ...
AscendC::LocalTensor<half> xLocal = inQueueX.DeQue<half>();
inQueueX.FreeTensor(xLocal);
```

### Using TBuf

```cpp
// TBuf for computation only
AscendC::TBuf<AscendC::TPosition::VECCALC> workBuf;
pipe->InitBuffer(workBuf, bufferSize);

// Get the tensor with Get<T>(). There is no explicit release step.
AscendC::LocalTensor<float> work = workBuf.Get<float>();
// ... computation ...
// No FreeTensor call is needed
```

---

## Overlapping Transfers and Computation with Double Buffering

### How It Works

**Double buffering uses two buffers for inbound and outbound transfers, allowing MTE2 and MTE3 to overlap transfers with vector computation.**

Overlapping work hides transfer latency.

### Configuration

| Buffer type | InitBuffer num | Rationale |
|------------|----------------|------|
| `TQue<VECIN>` (MTE2 transfers) | **2** | Enables double buffering to overlap with vector computation |
| `TQue<VECOUT>` (MTE3 transfers) | **2** | Enables double buffering to overlap with vector computation |
| `TBuf<VECCALC>` (computation only) | - | TBuf performs no MTE transfers |

### TQue Buffer Limits

| Product family | eventID count | Maximum TQue count |
|---------|-------------|---------------|
| Atlas A2/A3 series | 8 | 8 |

**Queue limits depend on the buffering configuration.**
- Single buffering (`num=1`) supports up to eight TQue instances.
- Double buffering (`num=2`) uses two buffers per TQue and supports up to four instances.

---

## repeatTime Limits

When `repeatTime` is a `uint8_t`, its maximum is 255. Larger values overflow and produce incorrect results.

### Affected APIs

| API category | API names | Parameter limit |
|---------|---------|---------|
| Binary operations | Sub, Add, Mul, Div, Max, Min | `repeatTime` ≤ 255 |
| Unary operations | Exp, Log, Sqrt, Abs, Neg | `repeatTime` ≤ 255 |
| Scalar operations | Muls, Adds, Divs | `repeatTime` ≤ 255 |

### Workarounds

**Limit `R_max` on the host (preferred).**
```cpp
constexpr uint32_t MAX_REPEAT_TIMES = 255;
uint32_t R_max = (UB_SIZE - overheadBytes) / bytesPerRow;
R_max = std::min(R_max, MAX_REPEAT_TIMES);  // Cap R_max at 255
```

**Process batches in the kernel.**
```cpp
constexpr uint32_t MAX_REPEAT = 255;
uint32_t processedRows = 0;
while (processedRows < rowCount) {
    uint32_t batchRepeat = std::min(rowCount - processedRows, MAX_REPEAT);
    // ... call the API with batchRepeat
    processedRows += batchRepeat;
}
```

---

## Troubleshooting

| Symptom | Likely cause | Remedy |
|---------|---------|---------|
| Incorrect data in unaligned transfers | DataCopy used for unaligned data | Use DataCopyPad |
| Incorrect results at R=256 | repeatTime overflow | Cap R_max at 255 or split into batches |
| Compiler reports "half precision operation not allowed" | FP16 arithmetic restriction | Convert to FP32 for computation |
