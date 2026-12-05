/**
 * Ascend C Operator Host-Side Code Template
 * 
 * Usage:
 * 1. Replace "Op" with the actual operator name
 * 2. Modify the TilingData struct
 * 3. Implement the TilingFunc logic
 * 4. Modify the operator registration section
 */

#include "../op_kernel/op_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {

static ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    OpTilingData *tiling = context->GetTilingData<OpTilingData>();
    
    // ==================== 1. Get input shape ====================
    const gert::StorageShape* x_shape = context->GetInputShape(0);
    auto shape_dims = x_shape->GetStorageShape();
    int32_t rank = shape_dims.GetDimNum();
    
    // ==================== 2. Compute total number of elements ====================
    uint32_t totalLength = 1;
    for (int i = 0; i < rank; i++) {
        totalLength *= shape_dims.GetDim(i);
    }
    
    // ==================== 3. Get attributes (if any) ====================
    auto attrs = context->GetAttrs();
    bool attr_bool = false;
    int32_t attr_int = 0;
    float attr_float = 0.0f;
    
    if (attrs != nullptr) {
        // Bool attribute
        if (attrs->GetBool(0) != nullptr) {
            attr_bool = *attrs->GetBool(0);
        }
        // Int attribute
        if (attrs->GetInt(1) != nullptr) {
            attr_int = *attrs->GetInt(1);
        }
        // Float attribute
        if (attrs->GetFloat(2) != nullptr) {
            attr_float = *attrs->GetFloat(2);
        }
    }
    
    // ==================== 4. Get input tensor data (ValueDepend) ====================
    // If ValueDepend is configured, input tensor values can be read during the tiling stage
    // auto input_tensor = context->GetInputTensor(1);
    // int32_t input_value = 0;
    // if (input_tensor != nullptr) {
    //     auto dtype = input_tensor->GetDataType();
    //     if (dtype == ge::DT_INT32) {
    //         const int32_t* data = input_tensor->GetData<int32_t>();
    //         if (data != nullptr) input_value = data[0];
    //     } else if (dtype == ge::DT_INT64) {
    //         const int64_t* data = input_tensor->GetData<int64_t>();
    //         if (data != nullptr) input_value = static_cast<int32_t>(data[0]);
    //     }
    // }
    
    // ==================== 5. Get data type ====================
    auto input_dtype = context->GetInputDesc(0)->GetDataType();
    
    // ==================== 6. Compute tiling parameters ====================
    // TODO: Compute required parameters according to operator logic
    
    // ==================== 7. Set tiling data ====================
    tiling->totalLength = totalLength;
    tiling->dtype = static_cast<int32_t>(input_dtype);
    // tiling->otherParams = ...;
    
    // ==================== 8. Set core count ====================
    uint32_t coreNum = platform.GetCoreNum();
    uint32_t blockDim = 1;  // Use a single core for simple scenarios
    // Or set based on workload: blockDim = std::min(outerLength, coreNum);
    context->SetBlockDim(blockDim);
    tiling->blockDim = blockDim;
    
    // ==================== 9. Set workspace ====================
    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    // If workspace is required:
    // size_t userWorkspaceSize = ...;
    // size_t systemWorkspaceSize = platform.GetLibApiWorkSpaceSize();
    // currentWorkspace[0] = userWorkspaceSize + systemWorkspaceSize;
    currentWorkspace[0] = 0;  // No workspace required
    
    return ge::GRAPH_SUCCESS;
}

} // namespace optiling

// ==================== Shape Inference ====================

namespace ge {

static ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    const gert::Shape* x_shape = context->GetInputShape(0);
    gert::Shape* y_shape = context->GetOutputShape(0);
    *y_shape = *x_shape;  // Output shape matches input shape
    return GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    const auto inputDataType = context->GetInputDataType(0);
    context->SetOutputDataType(0, inputDataType);  // Output data type matches input data type
    return ge::GRAPH_SUCCESS;
}

} // namespace ge

// ==================== Operator Registration ====================

namespace ops {

class Op : public OpDef {
public:
    explicit Op(const char* name) : OpDef(name)
    {
        // Input x
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_INT32, ge::DT_INT8})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        
        // If there are additional inputs (e.g., axis), configure ValueDepend
        // this->Input("axis")
        //     .ParamType(REQUIRED)
        //     .DataType({ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32,
        //                ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64})
        //     .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
        //              ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
        //     .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
        //                          ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
        //     .ValueDepend(REQUIRED, DependScope::TILING);
        
        // Output y
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_INT32, ge::DT_INT8})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        
        // Optional attributes
        this->Attr("attr_bool").AttrType(OPTIONAL).Bool(false);
        this->Attr("attr_int").AttrType(OPTIONAL).Int(0);
        this->Attr("attr_float").AttrType(OPTIONAL).Float(0.0f);
        
        // Register shape inference and data type inference
        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
        
        // Register tiling function and target chip
        this->AICore().SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("ascend910b");
    }
};

OP_ADD(Op);

} // namespace ops
