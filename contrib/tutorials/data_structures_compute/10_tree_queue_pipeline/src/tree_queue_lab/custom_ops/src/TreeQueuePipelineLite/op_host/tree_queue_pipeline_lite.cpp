/*
 * TreeQueuePipelineLite — 910B pedagogical Host/Tiling implementation
 *
 * Dependency control for parent and order is handled by the Host-side Python/reference implementation.
 * The Device side simulates the three-stage timing of two buffer slots and two Compute lanes according to order,
 * and outputs each task's CopyOut completion time and the dependency verification result.
 */
#include "tree_queue_pipeline_lite_tiling.h"
#include "register/op_def_registry.h"

namespace optiling {
static constexpr uint32_t BLOCK_DIM = 1;
static constexpr uint32_t QUEUE_DEPTH = 2;
static constexpr uint32_t COMPUTE_LANES = 2;
static constexpr float COPY_IN = 1.0f;
static constexpr float COPY_OUT = 1.0f;

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    TreeQueuePipelineLiteTilingData tiling;
    const gert::StorageShape *parentShape = context->GetInputShape(0);
    uint32_t taskCount = static_cast<uint32_t>(parentShape->GetStorageShape().GetShapeSize());

    // Scheduling has cross-task dependencies, so use one control block to keep timing deterministic;
    // Compute lane parallelism on 910B is represented inside the kernel via COMPUTE_LANES.
    context->SetBlockDim(BLOCK_DIM);
    tiling.set_taskCount(taskCount);
    tiling.set_queueDepth(QUEUE_DEPTH);
    tiling.set_computeLanes(COMPUTE_LANES);
    tiling.set_copyIn(COPY_IN);
    tiling.set_copyOut(COPY_OUT);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
                       context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    context->SetTilingKey(0);

    size_t *workspace = context->GetWorkspaceSizes(1);
    workspace[0] = static_cast<size_t>(taskCount) * sizeof(int32_t);
    return ge::GRAPH_SUCCESS;
}
}

namespace ge {
static ge::graphStatus InferShape(gert::InferShapeContext *context)
{
    const gert::Shape *parentShape = context->GetInputShape(0);
    int64_t taskCount = parentShape->GetDim(0);
    *context->GetOutputShape(0) = gert::Shape({taskCount});
    *context->GetOutputShape(1) = gert::Shape({1});
    return ge::GRAPH_SUCCESS;
}
}

namespace ops {
class TreeQueuePipelineLite : public OpDef {
public:
    explicit TreeQueuePipelineLite(const char *name) : OpDef(name)
    {
        this->Input("parent").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("cost").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("order").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("stage_end").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("dependency_ok").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->SetInferShape(ge::InferShape);
        this->AICore().SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("ascend910b");
        this->AICore().AddConfig("ascend310b");
    }
};
OP_ADD(TreeQueuePipelineLite);
}
