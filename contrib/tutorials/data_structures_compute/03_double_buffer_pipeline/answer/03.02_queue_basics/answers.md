# 03.02 Review Exercise Solutions

## 1. depth and num

The second template argument of <code>TQue&lt;position, depth&gt;</code> specifies how many tensors may be queued. The <code>num</code> argument to <code>InitBuffer(queue, num, size)</code> specifies how many physical buffers to allocate. This schedule dequeues the current tile before prefetching the next, so at most one tensor is queued at a time and <code>depth=1</code> is sufficient. Increase <code>num</code> from 1 to 2 to allocate two buffer slots.

## 2. Tensor Lifecycle

Input tensor lifecycle: <code>AllocTensor → DataCopy → EnQue → DeQue → Compute → FreeTensor</code>. Output tensor lifecycle: <code>AllocTensor → Compute → EnQue → DeQue → DataCopy → FreeTensor</code>.

<code>EnQue/DeQue</code> transfer ownership and synchronize pipeline stages. Skipping EnQue after the transfer may allow the Vector stage to read before MTE2 finishes. Skipping FreeTensor after use leaves no reusable slot for later tiles.

## 3. Local Memory Budget

The lab uses three TQue instances, two for input and one for output. The queue payload per core is:

    queueBytes = 3 × bufferNum × tileLength × sizeof(float)

The defaults are <code>tileLength=256</code> and <code>sizeof(float)=4</code>.

- Single buffering: <code>3 × 1 × 256 × 4 = 3072 Byte</code>.
- Double buffering: <code>3 × 2 × 256 × 4 = 6144 Byte</code>.

This is the combined payload for the three queues in each logical block. Use it directly to check the per-core UB budget. The global memory footprint of the complete tensors is a separate quantity.

## 4. tileCount and bufferNum

<code>tileCount</code> determines how many global memory tiles each block covers and thus the data range and loop count. <code>bufferNum</code> controls the number of physical slots per queue. With double buffering, the default configuration still processes 8 tiles. The loop count remains <code>tileCount</code>.
