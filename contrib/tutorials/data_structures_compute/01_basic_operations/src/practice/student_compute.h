#pragma once

// TODO 1: Compute the starting element index of the current core in Global Memory (GM).
// Hint: Each core processes blockLength consecutive elements, and blockIdx starts from 0.
__aicore__ inline uint32_t StudentBlockOffset(uint32_t blockLength, uint32_t blockIdx)
{
    return 0U;
}

// TODO 2: Compute the starting element index of the current tile within this core's data segment.
// Hint: progress is the tile index, and tileLength is the number of elements in a single tile.
__aicore__ inline uint32_t StudentTileOffset(int32_t progress, uint32_t tileLength)
{
    return 0U;
}

// TODO 3: Replace the placeholder computation with element-wise vector addition z = x + y.
// The current placeholder only copies x; it compiles, but will not pass numerical accuracy verification.
#define STUDENT_COMPUTE(z, x, y, len) AscendC::Adds((z), (x), 0.0F, (len))
