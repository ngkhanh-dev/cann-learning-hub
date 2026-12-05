#include "top_k_reduce_lite_tiling.h"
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
 * [Core Principles] The keys to cross-chip adaptation are:
 *   1. Compute BLOCK_DIM / blockDim on the Host/Tiling side; do not hardcode it in the Kernel
 *   2. Compute totalLength dynamically from the input shape; do not hardcode it
 *   3. The Kernel executes strictly according to tiling parameters, agnostic to the specific chip model
 */
static constexpr uint32_t BLOCK_DIM = 8;  // ⚠️ 310B=8, 910B=20+, A2=24, A3=24
static constexpr uint32_t TILE_LEN = 1024;
static constexpr uint32_t TOP_K = 4;
static constexpr uint32_t CACHE_LINE_BYTES = 64;
static constexpr uint32_t VALUE_STRIDE = CACHE_LINE_BYTES / sizeof(uint16_t);
static constexpr uint32_t INDEX_STRIDE = CACHE_LINE_BYTES / sizeof(uint32_t);
static_assert(TOP_K <= VALUE_STRIDE && TOP_K <= INDEX_STRIDE, "TopK output must fit in one cache-line slot");

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    TopKReduceLiteTilingData tiling;
    const gert::StorageShape *xShape = context->GetInputShape(0);
    const gert::Shape &shape = xShape->GetStorageShape();
    uint32_t totalLength = static_cast<uint32_t>(shape.GetShapeSize());

    uint32_t blockDim = BLOCK_DIM;
    uint32_t blockLength = (totalLength + blockDim - 1) / blockDim;
    uint32_t tileLength = TILE_LEN;
    uint32_t tileNum = (blockLength + tileLength - 1) / tileLength;
    uint32_t lastTileLength = blockLength - (tileNum - 1) * tileLength;
    if (tileNum == 0) { tileNum = 1; lastTileLength = 0; }

    context->SetBlockDim(blockDim);
    tiling.set_totalLength(totalLength);
    tiling.set_topK(TOP_K);
    tiling.set_blockLength(blockLength);
    tiling.set_tileLength(tileLength);
    tiling.set_tileNum(tileNum);
    tiling.set_lastTileLength(lastTileLength);
    tiling.set_blockDim(blockDim);
    tiling.set_valueStride(VALUE_STRIDE);
    tiling.set_indexStride(INDEX_STRIDE);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    context->SetTilingKey(0);

    size_t *workspace = context->GetWorkspaceSizes(1);
    workspace[0] = 0;
    return ge::GRAPH_SUCCESS;
}
}

namespace ge {
static ge::graphStatus InferShape(gert::InferShapeContext *context)
{
    gert::Shape *valuesShape = context->GetOutputShape(0);
    gert::Shape *indicesShape = context->GetOutputShape(1);
    *valuesShape = gert::Shape({static_cast<int64_t>(optiling::BLOCK_DIM) * optiling::VALUE_STRIDE});
    *indicesShape = gert::Shape({static_cast<int64_t>(optiling::BLOCK_DIM) * optiling::INDEX_STRIDE});
    return ge::GRAPH_SUCCESS;
}
}

namespace ops {
class TopKReduceLite : public OpDef {
public:
    explicit TopKReduceLite(const char *name) : OpDef(name)
    {
        this->Input("x").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("values").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("indices").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->SetInferShape(ge::InferShape);
        this->AICore().SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("ascend310b");
        this->AICore().AddConfig("ascend910b");
    }
};
OP_ADD(TopKReduceLite);
}
