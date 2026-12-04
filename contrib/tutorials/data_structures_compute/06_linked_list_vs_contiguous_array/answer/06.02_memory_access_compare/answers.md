# 06.02 Exercise Solutions

1. `blockNum=min(1000,20)=20`，`queriesPerCore=ceil(1000/20)=50`。
2. Separate chaining compares entries by following `next` pointers. The query's match position and the bucket's chain length determine the number of loop iterations.
3. The contiguous bucket layout reads 2 buckets and checks 8 slots per query. It moves `2×32B=64B` of table data.
4. A value can be any `int32`, including 0 or -1. A separate found flag distinguishes a miss unambiguously.
