# 01.03 Vector Add Lab: Reference Explanation

`run_case.py` is the reference implementation for Exercise 7. It separates argument construction from result validation. Each command argument is a separate list element. The validator checks shape, tile length, and numerical accuracy in addition to process status.

Use this page to check completed work. Runtime varies with device, clock frequency, and system load. Compare arguments, numerical results, and timing scope instead of matching one example duration.

## 1. Partitioning the New Configuration

The exercise uses `N=32768`, `blockDim=4`, and `tileCount=16` with `float32` elements.

### Derivation

```text
blockLength = 32768 / 4 = 8192 elements
tileLength  = 8192 / 16 = 512 elements
tileBytes   = 512 × 4 = 2048 Byte
```

Apply the following three validation checks in order:

- `32768 % 4 == 0`；
- `8192 % 16 == 0`；
- `2048 % 32 == 0`。

### Result

The configuration is valid. Each logical block processes 8,192 elements across 16 GM tiles of 512 `float32` elements each.

### What to Observe

From the built project directory, run:

```bash
./vector_add --length 32768 --block-dim 4 --tile-count 16 \
  --seed 7 --warmup 1 --iterations 5
```

On success, the `METRIC` line should contain at least:

- `length=32768`、`block_dim=4`、`tile_count=16`；
- `tile_length=512`、`buffer_num=1`；
- `correctness=PASS` and `max_abs_error<=1e-6`.
- `timing_scope=launch_plus_sync`。

### Common Errors

- Changing `N` while still expecting the default `blockLength=2048` and `tileLength=256`.
- Assuming `tileCount=16` turns on 16 buffers. Lab 01 uses single buffering by default (`buffer_num=1`).
- Checking the exit code alone and missing shape, tile length, and correctness in `METRIC`.

## 2. `tileCount` and Queue Slots

### Derivation

`tileCount` determines the partition:

```text
tileLength = blockLength / tileCount
```

`Process` runs `tileCount` iterations, so each block covers that many GM tiles. `TQue` has fixed queue depth `kQueueDepth=1`. `InitBuffer` receives `kBufferNum`, which sets how many physical buffers in Local Memory the queue can rotate through.

### Result

These parameters control independent properties:

- `tileCount=16`: Each block processes 16 tiles.
- `buffer_num=1`: Each queue has one LocalTensor slot and uses single buffering.
- Changing queue slots should preserve the number of tiles covered by `Process` and the numerical result.

The course reports the following totals for the three queues:

```text
queue_bytes = 3 × buffer_num × tileLength × sizeof(float)
            = 3 × 1 × 512 × 4
            = 6144 Byte
```

### What to Observe

`tile_count=16` and `buffer_num=1` can appear together. In the default configuration, `tile_count=8` and `buffer_num=1` mean that each core processes eight tiles with one buffer slot.

### Common Errors

- Looping only `tileCount / buffer_num` times, which skips half the input under double buffering.
- Computing `tileLength` from `buffer_num`.
- Treating `queue_bytes` as total GM traffic. The field reports on-core queue buffer size.

## 3. Invalid Length `N=32769`

### Derivation

```text
32769 % 4 = 1
```

The first violated constraint is `N % blockDim == 0`. Integer division would give only `32769 / 4 = 8192` elements to each block. The four blocks would cover 32,768 elements and leave the last unassigned.

### Result

The host must reject the shape with exit code 2 before allocating resources and launching the kernel. The lab partitions evenly across blocks and has no tail-core handling.

### What to Observe

Run:

```bash
./vector_add --length 32769 --block-dim 4 --tile-count 16 \
  --seed 7 --warmup 1 --iterations 5
```

The first error should contain `length must be divisible by blockDim=4`. Expect exit code 2 and no successful `correctness=PASS` metric.

### Common Errors

- Relying on the kernel to handle the remainder.
- Returning success after rounding down on the host and leaving the final element uncomputed.
- Validating only the first 32,768 elements and missing the tail.

## 4. Omitting the `GetBlockIdx()` Offset

### Derivation

Compute the GM start offset as:

```text
blockOffset = blockLength × GetBlockIdx()
```

If `blockOffset` is always 0, the four logical blocks bind their GlobalTensors to `[0, 8192)` rather than to disjoint intervals.

### Result

Multiple logical blocks access and write the first range, and `[8192, 32768)` is left incomplete. Equal values in the first range do not resolve incomplete coverage or concurrent writes.

### What to Observe

The CPU reference compares all `N` elements. Expect `correctness=FAIL` or failure of a numerical test. The initial range may look correct even though many later values are wrong.

### Common Errors

- Spot-checking only the first few values.
- Assuming redundant multicore work affects performance alone.
- Applying the block offset in `CopyIn` without using the same addressing scheme in `CopyOut`.

## 5. Queue States for One Tile

### Derivation

The input and output tile lifecycles are:

| Stage | Input Queues `inQueueX/inQueueY` | Output Queue `outQueueZ` |
| --- | --- | --- |
| `CopyIn` | `AllocTensor → DataCopy(GM→Local) → EnQue` | Idle |
| `Compute` | `DeQue → Read → FreeTensor` | `AllocTensor → Add writes output → EnQue` |
| `CopyOut` | Slot returned | `DeQue → DataCopy(Local→GM) → FreeTensor` |

`EnQue` makes the produced LocalTensor available to the next stage through `DeQue`. `FreeTensor` returns the slot once the consumer finishes.

### Result

The input dependencies are:

```text
CopyIn EnQue → Compute DeQue → Compute FreeTensor
```

The output dependencies are:

```text
Compute EnQue → CopyOut DeQue → CopyOut FreeTensor
```

With the default single buffer, each queue provides one slot. A later tile can advance once the current tile releases its slot.

### What to Observe

One tile moves from GM to local storage, goes through vector addition, and returns to GM. The slot becomes available again. Omitting `EnQue` breaks producer-to-consumer notification. Omitting `FreeTensor` leaves the slot occupied and prevents later `AllocTensor` calls from acquiring it.

### Common Errors

- Reading a LocalTensor from another stage after `DataCopy` without establishing the dependency through `EnQue/DeQue`.
- Releasing inputs before `Add` finishes.
- Freeing `zLocal` before `CopyOut` consumes the output.
- Enqueuing and freeing `x` while omitting the corresponding operations for `y`.

## 6. Interpreting `avg_kernel_us`

### Derivation

After warm-up, the host timer covers multiple kernel launches and one final stream synchronization. The program divides the elapsed time by the number of iterations. It excludes H2D, D2H, and CPU reference validation and includes amortized host launch and synchronization overhead.

### Result

`avg_kernel_us` measures the mean host-observed `launch_plus_sync` time. Use device-side profiler metrics to report kernel task duration and label the source.

### What to Observe

`avg_kernel_us` can differ from the Task Duration reported by `msprof` because they use different timing boundaries. Compare runs with the same environment, parameters, and timing definition.

### Common Errors

- Inferring from the field name that host overhead was excluded.
- Subtracting one msprof task duration from the multi-run host mean and attributing the difference to the kernel implementation.
- Reporting timing without `N`, `blockDim`, `tileCount`, `buffer_num`, and the measurement scope.
