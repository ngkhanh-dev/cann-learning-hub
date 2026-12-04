# 01.04 Interactive Tiling Visualization: Reference Explanation

`tiling_record.py` is the programming exercise solution. Its output should agree with `derive_tiling(28672, 4, 7, 3, 6)` in the notebook.

Work out element counts, indices, and bytes before checking the solution. Intervals are half-open: `[start, stop)`.

## 1. Deriving the Parameters

The exercise uses `N=28672`, `blockDim=4`, and `tileCount=7`. With `float32`, each element takes 4 bytes.

### Derivation

Divide the global array evenly across logical blocks:

```text
blockLength = N / blockDim
            = 28672 / 4
            = 7168 elements
```

Then partition each block into GM tiles of equal length:

```text
tileLength = blockLength / tileCount
           = 7168 / 7
           = 1024 elements

tileBytes = tileLength × sizeof(float)
          = 1024 × 4
          = 4096 Byte
```

### Result

- `blockLength=7168` elements.
- `tileLength=1024` elements.
- `tileBytes=4096` Byte；
- `4096 % 32 == 0`, satisfying the 32-byte alignment requirement of the contiguous `DataCopy` in this lab.

### What to Observe

The call to `derive_tiling` in 01.04 should return normally. During a valid run, each of the four blocks processes 7,168 elements and executes seven tile transfers in, compute stages, and transfers out.

### Common Errors

- Using `N / tileCount` directly. Calculate `blockLength` first and subdivide each block.
- Reporting `tileLength=1024` bytes. It is an element count corresponding to 4,096 bytes.
- Interpreting `tileCount=7` as seven queue slots. It counts actual GM tiles per core and is independent of `TQue` buffer slots.

## 2. Global Range of Block 3, Tile 6

### Derivation

Blocks and tiles use zero-based indices. Block 3 starts at:

```text
blockOffset = 3 × blockLength
            = 3 × 7168
            = 21504
```

Tile 6 starts within that block at:

```text
tileOffset = 6 × tileLength
           = 6 × 1024
           = 6144
```

The global start and end are:

```text
globalStart = blockOffset + tileOffset
            = 21504 + 6144
            = 27648

globalStop = globalStart + tileLength
           = 27648 + 1024
           = 28672
```

### Result

Block 3, tile 6 starts at `27648` and covers `[27648, 28672)`. This range contains `28672-27648=1024` elements and ends at valid index `28671`.

### What to Observe

This is the final tile of the final block, so its exclusive upper bound equals `N`. The condition `i < 28672` stays in bounds. Using `i <= 28672` accesses one extra element.

### Common Errors

- Substituting indices 2 and 5 because of one-based counting.
- Using only the intra-block offset `6144` and dropping the block start `21504`.
- Writing `[27648, 28671)` and skipping the last element.

## 3. Three Invalid Configurations

### Derivation and Results

| Configuration | First Failed Condition | Calculation | Reason |
| --- | --- | --- | --- |
| `N=16385, blockDim=8, tileCount=8` | `N % blockDim == 0` | `16385 % 8 = 1` | The elements cannot be evenly partitioned across 8 logical blocks |
| `N=16384, blockDim=8, tileCount=7` | `blockLength % tileCount == 0` | `blockLength=2048`, `2048 % 7 = 4` | A block cannot be divided into 7 equal tiles |
| `N=8200, blockDim=8, tileCount=1` | `tileBytes % 32 == 0` | `blockLength=tileLength=1025`, `tileBytes=4100`, `4100 % 32 = 4` | A contiguous `DataCopy` transfer is not 32-byte aligned |

### What to Observe

Each case causes `derive_partition` to raise `ValueError` at a different check. The full host program should reject all three before kernel launch.

### Common Errors

- Checking only that `N` is divisible by `blockDim`.
- Accepting the third configuration because `8200 % 8 == 0` without converting tile length to bytes.
- Rounding down to pass validation. This lab has no tail-core or tail-tile handling, so rounding skips data.

## 4. Meaning of `blockDim`

### Derivation

`blockDim` is the number of logical blocks in the kernel launch. The kernel uses `GetBlockNum()` for the count and `GetBlockIdx()` for the current logical block index, then calculates its GM region.

### Result

`blockDim=8` means eight logical blocks were launched. The runtime and hardware map and schedule them onto physical execution resources.

### What to Observe

With default `N=16384`, `blockDim=8`, and `tileCount=8`:

- `blockLength=2048`；
- `tileLength=256`；
- `tileBytes=1024`；
- Block 2, tile 3 starts at `2×2048+3×256=4864` and covers `[4864, 5120)`.

This indexing follows the launch parameters regardless of the number of physical resources.

### Common Errors

- Substituting the device's physical core count for `blockDim` in address calculations.
- Omitting `GetBlockIdx()`, so every logical block starts at global index 0.
- Confusing default `tileCount=8` with the one queue slot allocated for single buffering.
