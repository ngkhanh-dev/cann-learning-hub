# 11.03 Reference Solution

The reference implementation in `student_compute.h` addresses three points:

1. Calculate contiguous, non-overlapping inter-core offsets with `blockFormer * blockIdx`.
2. Use `blockTail` for the last block and `blockFormer` for all other blocks.
3. Compute the set intersection per physical unit with `ComputeSetAnd(z, x, y, len)`. The helper reinterprets dense `uint8` and bitmap `uint32` LocalTensor values as `uint16` before applying bitwise AND through the base API supported by Atlas A2 and CANN 9.0. The reinterpretation preserves global memory layout and traffic.

The host uses the same bitmap packing rules. For `U=31/32/33`, the normalized input keeps every unused high bit in the last word and any row padding at 0.
