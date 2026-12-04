# 09.02 Review Questions and Solutions

1. A `TOMBSTONE` keeps the probe sequence intact. Treating it as an empty slot can cause lookup to miss a valid key stored farther along the sequence.
2. A higher load factor leaves fewer empty slots and increases the likelihood of clustering. Mean, P99, and maximum probe lengths generally rise.
3. A structure-of-arrays layout allows a lookup to read state and key fields first and fetch the value only on a hit. This reduces memory traffic for misses.
4. `probe_counts` measures algorithmic accesses. NPU timings also include hashing, branches, global memory accesses, and kernel launch overhead.
