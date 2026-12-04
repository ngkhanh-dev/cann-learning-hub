# MoE Sorting and Fusion Lab Solutions

## Chapter Test Solutions

1. B: Scanning E experts with a fixed-size min-heap costs about `O(E log K)`.
2. B: This lab sets `BLOCK_DIM=16` for 910B and 8 for 310B.
3. B: `sortedOrder` stores the order of token–slot pairs bucketed by expert. Permute uses that order to move tokens.
4. `blockDim`。
5. `ascend910b`。
6. `Weight`.

## Programming Exercise Notes

### Task 1

QuickSort builds score and expert ID arrays for each token and partitions them using an explicit stack. HeapSort builds a max-heap from all experts and repeatedly removes the maximum. Both rank higher scores first and break ties by choosing the lower expert ID. They write the first `K=2` results to indices and probs.

### Task 2

`build_ops.sh` defaults to `TARGET=ascend910b` and sets host `BLOCK_DIM` to 16. Setting `TARGET=ascend310b` selects 8. The kernels use `tokensPerCore` and `rowsPerCore` from tiling data, so the kernel implementation can be shared across chips.

### Task 3

- `route`: Kernel time for selecting experts with TopK, QuickSort, or HeapSort.
- `order+copy`: Copy indices to the host, build sortedOrder, and copy it to the device.
- `permute`: Rearrange tokens, weights, and token IDs using sortedOrder.
- `unpermute`: Weight and restore expert outputs to the original token order using sortedIndices.
- `end_to_end`: Total time from routing to completion of unpermutation.

Use end-to-end timing to account for sorting order construction and token movement as well as the routing kernel.
