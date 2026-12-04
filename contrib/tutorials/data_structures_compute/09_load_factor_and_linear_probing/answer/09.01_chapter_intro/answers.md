# 09.01 Exercise Solutions

1. An `EMPTY` slot has never been occupied, so no record from the probe sequence can lie beyond it. A `TOMBSTONE` marks a deleted record. Valid records may follow it, so continue probing.
2. `α=n/M=128/256=0.5`。
3. Values may legitimately be 0. Separate `hit_flags` distinguish a hit from a miss unambiguously.
4. `blockNum=min(1000,20)=20`，`queriesPerCore=ceil(1000/20)=50`。
