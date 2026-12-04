# 06.01 Review Exercise Solutions

1. In a contiguous array, the host can derive transfer offsets, lengths, and tails ahead of time. The Ascend C kernel can then use `DataCopy` to move tiles from Global Memory (GM) to the Unified Buffer (UB).
2. With separate chaining, each node must be read before locating the next node. Chain lengths vary across queries, leading to small random accesses and uneven iteration counts.
3. Four-slot bucketized cuckoo hashing uses a contiguous layout. Each key has a small number of candidate positions, each bucket occupies a fixed 32-byte region, and each query checks a fixed number of candidate slots.
4. Reading two buckets may load one extra bucket for some hits. It gives a predictable control flow and memory access bound, simplifying multicore partitioning, UB budgeting, and result verification.
