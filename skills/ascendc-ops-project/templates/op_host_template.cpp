#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "../op_kernel/${OPERATOR_NAME}_tiling.h"

namespace optiling {

static ge::graphStatus TilingFunc(gert::TilingContext *context) {
    // 1. Get tiling data struct
    auto tiling = context->GetTilingData<${OPERATOR_CLASS}TilingData>();
    
    // 2. Get platform information
    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint64_t ub_size;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ub_size);
    auto aivNum = platform.GetCoreNum();
    
    // 3. Get input and output shapes
    auto input_shape = context->GetInputShape(0);
    uint32_t inputTotalElements = input_shape->GetStorageShape().GetShapeSize();
    
    auto output_shape = context->GetOutputShape(0);
    uint32_t totalElements = output_shape->GetStorageShape().GetShapeSize();
    
    // 4. Get attributes (modify as needed)
    // auto attrs = context->GetAttrs();
    // auto param1 = attrs->GetListInt(0)->GetData();
    // auto param2 = *attrs->GetInt(1);
    
    // 5. Set tiling data
    tiling->totalElements = totalElements;
    tiling->inputTotalElements = inputTotalElements;
    // ... set other parameters ...
    
    // 6. Compute tiling strategy (simple case: single core)
    uint32_t blockNum = 1;
    if (totalElements > 8192) {
        blockNum = std::min(aivNum, (totalElements + 8191) / 8192);
    }
    
    uint32_t elementsPerCore = (totalElements + blockNum - 1) / blockNum;
    uint32_t tailElements = totalElements - elementsPerCore * (blockNum - 1);
    
    tiling->blockNum = blockNum;
    tiling->numPerCore = elementsPerCore;
    tiling->tailNumLastCore = tailElements;
    
    // 7. Set blockDim (required!)
    context->SetBlockDim(blockNum);
    
    // 8. Set workspace (optional)
    size_t *workspace = context->GetWorkspaceSizes(1);
    workspace[0] = 0;
    
    return ge::GRAPH_SUCCESS;
}

} // namespace optiling

namespace ge {
static graphStatus InferShape(gert::InferShapeContext *context) {
    // TODO: Implement shape inference
    return GRAPH_SUCCESS;
}

static graphStatus InferDataType(gert::InferDataTypeContext *context) {
    // TODO: Implement data type inference
    return ge::GRAPH_SUCCESS;
}
}

namespace ops {
class ${OPERATOR_CLASS} : public OpDef {
public:
    explicit ${OPERATOR_CLASS}(const char *name) : OpDef(name) {
        // Input definition (modify as needed)
        this->Input("input_x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_INT32})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        
        // Output definition
        this->Output("output")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_INT32})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        
        // Attribute definition (add as needed)
        // this->Attr("param1")
        //     .AttrType(REQUIRED)
        //     .ListInt();
        // this->Attr("param2")
        //     .AttrType(REQUIRED)
        //     .Int();
        
        // Register functions
        this->SetInferShape(ge::InferShape)
              .SetInferDataType(ge::InferDataType);
        this->AICore()
            .SetTiling(optiling::TilingFunc)
            .AddConfig("ascend910b");
    }
};
OP_ADD(${OPERATOR_CLASS});
} // namespace ops
