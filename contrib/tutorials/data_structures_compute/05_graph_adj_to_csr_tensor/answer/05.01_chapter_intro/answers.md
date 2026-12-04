# 05.01 Exercise Solutions

1. In the transposed (incoming-edge) CSR used here, `row_ptr[v+1] - row_ptr[v]` gives the number of edges that end at vertex `v`. In ordinary outgoing-edge CSR, it gives the out-degree of `v`.
2. Pull mode partitions work by destination vertex. Exactly one AI Core writes each `dist_out[v]`, preventing cross-core write conflicts.
3. Use two distance buffers so each iteration reads only `d^(k)`. An in-place update depends on the execution order of the cores and violates synchronous Bellman–Ford semantics.
