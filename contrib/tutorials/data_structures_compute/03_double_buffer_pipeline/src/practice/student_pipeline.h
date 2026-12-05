#pragma once

#include <cstdint>

// TODO 1: Double buffering requires allocating two physical buffers per TQue.
// The current value 1 is a runnable single-buffer baseline; change it to 2.
constexpr int32_t kStudentBufferNum = 1;

// TODO 2: Refactor the current strictly sequential schedule into a double-buffered prefetch schedule.
// Requirements:
// 1. Call CopyIn(0) before the loop;
// 2. In each iteration, DeQue the current inputs first;
// 3. Call CopyIn(tile + 1) when there is a next tile;
// 4. Call CopyOut(tile - 1) starting from the second iteration;
// 5. Compute the current tile;
// 6. Call CopyOut(tileCount - 1) after the loop.
template <typename Pipeline>
__aicore__ inline void StudentProcess(Pipeline &pipeline, uint32_t tileCount)
{
    // Single-buffer starter: produces correct results, but CopyIn, Compute, and CopyOut run strictly sequentially.
    for (uint32_t tile = 0; tile < tileCount; ++tile) {
        pipeline.CopyIn(tile);
        auto xLocal = pipeline.DeQueX();
        auto yLocal = pipeline.DeQueY();
        pipeline.Compute(xLocal, yLocal);
        pipeline.CopyOut(tile);
    }
}
