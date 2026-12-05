/*
 * ============================================================
 * ReduceSumLite — Host-Side Code (Tutorial Edition)
 * ============================================================
 *
 * [Host-Side Responsibilities]
 * 1. TilingFunc: Compute the tiling strategy from the input tensor shape
 * 2. InferShape: Define the shape of the output tensor
 * 3. OP_ADD: Register the operator with the CANN framework
 *
 * [Tiling Mechanism]
 *   The Host runs on the CPU and determines "how to partition"
 *   The Kernel runs on the AI Core and determines "what to compute"
 *   The Tiling struct serves as the bridge between the two
 */
#include "reduce_sum_lite_tiling.h"
#include "register/op_def_registry.h"

namespace optiling {
/*
 * [Cross-Chip Adaptation Notes — Is BLOCK_DIM Hardcoded?]
 *
 * Currently BLOCK_DIM=8 is hardcoded because the CANN 8.0 SDK lacks an API
 * to dynamically query the core count.
 *
 * [Recommended Approach] In CANN 8.2+, use PlatformAscendC to query dynamically:
 *   #include "platform/platform_infos_lite_def.h"
 *   platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
 *   uint32_t blockDim = platform.GetCoreNumAiv();  // 310B=8, 910B=20+, A2=24, A3=24
 *   context->SetBlockDim(blockDim);
 *
 * [Current Approach] Hardcode BLOCK_DIM=8 for 310B compatibility.
 *   When running on 910B/A2/A3, update this value to the corresponding core count.
 *
 * [Core Principles] The keys to cross-chip adaptation are:
 *   1. Compute BLOCK_DIM / blockDim on the Host/Tiling side; do not hardcode it in the Kernel
 *   2. Compute totalLength dynamically from the input shape; do not hardcode it
 *   3. The Kernel executes strictly according to tiling parameters, agnostic to the specific chip model
 */
static constexpr uint32_t BLOCK_DIM = 8;  // ⚠️ 310B=8, 910B=20+, A2=24, A3=24
static constexpr uint32_t TILE_LEN = 1024;
// GlobalTensor::SetValue writes through the per-core DCache. Give each core a
// separate 64-byte line so partial results cannot overwrite one another.
static constexpr uint32_t CACHE_LINE_BYTES = 64;
static constexpr uint32_t OUTPUT_STRIDE = CACHE_LINE_BYTES / sizeof(uint16_t);

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    ReduceSumLiteTilingData tiling;
    const gert::StorageShape *xShape = context->GetInputShape(0);
    const gert::Shape &shape = xShape->GetStorageShape();
    uint32_t totalLength = static_cast<uint32_t>(shape.GetShapeSize());

    uint32_t blockDim = BLOCK_DIM;

    // [Tiling Calculation]
    // blockLength: Number of elements per core = ceil(N / blockDim)
    // tileLength: Process 1024 elements per iteration (to reduce UB pressure)
    // tileNum: Number of loop iterations required per core
    // lastTileLength: The final iteration may have fewer than 1024 elements
    uint32_t blockLength = (totalLength + blockDim - 1) / blockDim;
    uint32_t tileLength = TILE_LEN;
    uint32_t tileNum = (blockLength + tileLength - 1) / tileLength;
    uint32_t lastTileLength = blockLength - (tileNum - 1) * tileLength;
    if (tileNum == 0) { tileNum = 1; lastTileLength = 0; }

    context->SetBlockDim(blockDim);
    tiling.set_totalLength(totalLength);
    tiling.set_blockLength(blockLength);
    tiling.set_tileLength(tileLength);
    tiling.set_tileNum(tileNum);
    tiling.set_lastTileLength(lastTileLength);
    tiling.set_outputSize(blockDim * OUTPUT_STRIDE);
    tiling.set_outputStride(OUTPUT_STRIDE);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    context->SetTilingKey(0);  // TilingKey must match the kernel entry point

    // workspace = 0: results are written directly to the output tensor, no workspace needed
    size_t *workspace = context->GetWorkspaceSizes(1);
    workspace[0] = 0;
    return ge::GRAPH_SUCCESS;
}
}

namespace ge {
/*
 * [InferShape] Define the shape of the output tensor
 * The shape of output y is [BLOCK_DIM * OUTPUT_STRIDE]. Each core uses only one slot,
 * separated by a DCache cache line, and the Host aggregates these partial sums.
 * The Host reads the per-core slots from y and sums them to obtain the final result
 */
static ge::graphStatus InferShape(gert::InferShapeContext *context)
{
    gert::Shape *yShape = context->GetOutputShape(0);
    *yShape = gert::Shape({static_cast<int64_t>(optiling::BLOCK_DIM) * optiling::OUTPUT_STRIDE});
    return ge::GRAPH_SUCCESS;
}
}

namespace ops {
/*
 * [Operator Registration]
 * - Define the dtype and format of inputs and outputs
 * - Bind InferShape and TilingFunc
 * - Specify target platforms via AddConfig
 */
class ReduceSumLite : public OpDef {
public:
    explicit ReduceSumLite(const char *name) : OpDef(name)
    {
        this->Input("x").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("y").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->SetInferShape(ge::InferShape);
        this->AICore().SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("ascend310b");
        this->AICore().AddConfig("ascend910b");
    }
};
OP_ADD(ReduceSumLite);
}
