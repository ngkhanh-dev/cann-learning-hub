# 05.02 Review Exercise Solutions

1. Pull partitions work by destination, so each core computes and writes its own `dist_out[v]`. Each output has one writer per iteration and needs no `AtomicMin`. Push partitions by source vertex or edge, so multiple sources can try to relax the same destination concurrently.
2. `65536` `float32` distances require `256 KiB`, exceeding the `192 KiB` UB before offsets, edge tiles, or outputs are allocated. Keep the full pair of distance arrays in GM and store only the current destination and edge tiles in each core's UB. Transfer or cache source distances in tiles as needed.
3. Synchronizing on the host ensures all cores finish writing `d^(k+1)` before exchanging input and output buffers. Otherwise, the next iteration can read a partially written array and violate synchronous Bellman–Ford semantics.
4. A few destinations in a power-law graph may have very high in-degree. Equal vertex counts per core can still assign far more edges to some cores, creating load imbalance and long-tail execution time. Partition by CSR edge-count prefix sums, split exceptionally large rows, or use a dynamic task queue where needed.
