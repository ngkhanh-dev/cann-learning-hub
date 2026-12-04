# 03.03 Lab Exercise Solutions

## 1. Calculating Buffer Usage

    def queue_payload_bytes(tile_length, buffer_num, tensor_count=3, dtype_bytes=4):
        if tile_length <= 0 or buffer_num not in (1, 2):
            raise ValueError('invalid pipeline configuration')
        return tensor_count * buffer_num * tile_length * dtype_bytes

The default configuration uses 3,072 bytes with single buffering and 6,144 bytes with double buffering, a ratio of 2.

## 2. Prefetch and Drain Order

Prime the double-buffered pipeline with <code>CopyIn(0)</code>. In each iteration, dequeue the current tile and prefetch <code>tile+1</code> if it exists. Starting at the second iteration, write back <code>tile-1</code>, then compute the current tile. After the loop, write back the final tile.

Dequeue the current input first because queue depth is fixed at 1. Enqueuing tiles 0 and 1 before DeQue exceeds the depth. The current LocalTensor still holds the first physical slot, and the prefetch uses the second one.

## 3. Boundary Cases

- <code>tileCount=1</code>: One pre-load, one computation, and one final writeback. There is no subsequent tile to overlap.
- <code>tileCount=2</code>: Prefetch tile 1 in iteration 0, write tile 0 in iteration 1, and write tile 1 after the loop.
- Any positive tile count: <code>tile+1&lt;tileCount</code> prevents reading past the last tile, and <code>tile&gt;0</code> prevents unsigned underflow in <code>tile-1</code>.

## 4. Interpreting Performance

Use correctness, queue configuration, and calculated resource usage as acceptance checks. Treat speedup from host timing as a measurement to repeat. <code>avg_kernel_us</code> averages several kernel launches followed by one stream synchronization and includes amortized host launch and synchronization costs. Device-side Task Duration from msprof uses a different measurement boundary. Repeat with the same shapes, tile partitioning, and timing method before reporting speedup.
