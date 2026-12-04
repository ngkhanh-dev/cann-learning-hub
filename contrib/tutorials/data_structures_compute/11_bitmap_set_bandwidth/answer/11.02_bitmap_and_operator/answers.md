# 11.02 Exercise Solutions

- `DenseAnd` transfers `3 * N * AlignUp(U, 32)` bytes of physical data.
- `BitmapAnd` transfers `3 * N * AlignUp(CeilDiv(U, 32), 8) * 4` bytes of physical data.
- For short rows, 32-byte row padding and kernel launch overhead dominate. Measure the speedup instead of extrapolating it from the theoretical 8× compression ratio.
- The lab uses single buffering. The three queues occupy `3 * 8192 = 24576` bytes in total. This keeps the comparison focused on data representation and global memory traffic.
