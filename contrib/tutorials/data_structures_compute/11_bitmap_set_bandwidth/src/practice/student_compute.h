#pragma once

// TODO 1: Compute the starting element index of the current block in the flattened physical array.
__aicore__ inline uint32_t StudentBlockOffset(uint32_t blockFormer, uint32_t blockIdx)
{
    return 0U;
}

// TODO 2: Return blockFormer for regular blocks and blockTail for the last block.
// The starter code returns blockTail, which runs safely but omits data in multi-block cases.
__aicore__ inline uint32_t StudentCurrentUnits(
    uint32_t blockIdx,
    uint32_t blockNum,
    uint32_t blockFormer,
    uint32_t blockTail)
{
    return blockTail;
}

// TODO 3: Replace the placeholder computation x & x with the set intersection x & y.
#define STUDENT_COMPUTE(z, x, y, len) \
    ComputeSetAnd((z), (x), (x), (len))
