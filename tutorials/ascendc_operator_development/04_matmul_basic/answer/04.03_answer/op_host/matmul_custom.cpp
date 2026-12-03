
// Include custom tiling struct header defining MatmulCustomTilingData
#include "matmul_custom_tiling.h"
// Ascend operator registration interface for defining operator attributes, inputs, and outputs
#include "register/op_def_registry.h"
// Ascend platform information interface for querying chip version, memory size, etc.
#include "tiling/platform/platform_ascendc.h"
// Core matrix multiplication tiling APIs, including MultiCoreMatmulTiling
#include "tiling/tiling_api.h"
// Use the matmul_tiling namespace to simplify type names
using namespace matmul_tiling;

namespace optiling {

// Invoked by the Ascend graph compiler during graph construction to dynamically generate tiling parameters for matrix multiplication.
static ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    // -------------------- Step 1: Create Multi-Core Tiling Object --------------------
    // 1.1 Obtain platform information of the current runtime environment (chip model, etc.)
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    
    // 1.2 Set input matrix shapes for matrix multiplication
    int32_t M = 1024;
    int32_t N = 2048;      // Number of columns in B
    int32_t K = 512;      // Number of columns in A / rows in B
    // M = 1024, N = 2048, K = 512
    // 1.3 Specify base tile size (computation volume per single Cube instruction), fixed at 128x128 here
    int32_t baseM = 128;
    int32_t baseN = 128;
    
    // 1.4 Instantiate the multi-core tiling object with platform information
    MultiCoreMatmulTiling cubeTiling(ascendcPlatform);
    
    // -------------------- Step 2: Configure Matrix Properties and Tiling Strategy --------------------
    // 2.1 Set the number of AI Cores participating in multi-core parallel computation (must match subsequent SetBlockDim)
    cubeTiling.SetDim(2);   // Use 2 cores for parallel computation
    
    // 2.2 Configure matrix A: memory position GM, data format ND, data type FP16
    cubeTiling.SetAType(TPosition::GM, CubeFormat::ND, matmul_tiling::DataType::DT_FLOAT16);
    // 2.3 Configure matrix B: also GM, ND, FP16
    cubeTiling.SetBType(TPosition::GM, CubeFormat::ND, matmul_tiling::DataType::DT_FLOAT16);
    // 2.4 Configure matrix C: output in GM, ND, FP32
    cubeTiling.SetCType(TPosition::GM, CubeFormat::ND, matmul_tiling::DataType::DT_FLOAT);
    // 2.5 Configure Bias: GM, ND, FP32
    cubeTiling.SetBiasType(TPosition::GM, CubeFormat::ND, matmul_tiling::DataType::DT_FLOAT);
    
    // 2.6 Set actual matrix shape (used for computation)
    cubeTiling.SetShape(M, N, K);
    // 2.7 Set original shape (used for tail-block handling; identical to actual shape here)
    cubeTiling.SetOrgShape(M, N, K);
    
    // 2.8 Fix base tile dimensions: baseM=128, baseN=128, baseK=-1 means automatically selected by the library
    cubeTiling.SetFixSplit(baseM, baseN, -1);
    
    // 2.9 Enable Bias addition
    cubeTiling.SetBias(true);
    
    // 2.10 Set L1 buffer allocation ratios; -1 means automatically allocated by the tiling library
    cubeTiling.SetBufferSpace(-1, -1, -1);
    
    // -------------------- Step 3: Generate Tiling Parameters --------------------
    // 3.1 Instantiate custom tiling struct to receive the generated parameters
    MatmulCustomTilingData tiling;
    
    // 3.2 Call GetTiling to populate the computed tiling parameters into tiling.cubeTilingData
    if (cubeTiling.GetTiling(tiling.cubeTilingData) == -1) {
        return ge::GRAPH_FAILED;   // Tiling generation failed
    }
    
    // 3.3 Query the Unified Buffer (UB) size (in bytes) per AI Core on the current platform
    uint64_t localMemSize;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, localMemSize);
    tiling.set_localMemSize(localMemSize);   // Store in tiling data for kernel workspace allocation
    
    // -------------------- Platform-Specific Configuration --------------------
    // Set BlockDim and TilingKey based on chip version; the kernel selects its execution path using TilingKey
    if (ascendcPlatform.GetSocVersion() == platform_ascendc::SocVersion::ASCEND310P) {
        // Ascend310P platform: use 2 Cube cores, TilingKey=2 (corresponds to Process<true> branch)
        context->SetBlockDim(2);
        context->SetTilingKey(2);
    } else {
        /* 
         * For decoupled-architecture chips (e.g., Ascend910B), AIC:AIV = 1:2, meaning 1 Cube core corresponds to 2 Vector cores.
         * SetDim(2) specifies the number of Vector cores, whereas SetBlockDim must be set to the number of Cube cores (1 here).
         * Here TilingKey=1 (corresponds to Process<false> branch), letting the kernel manage UB space automatically per platform.
         */
        context->SetBlockDim(1);
        context->SetTilingKey(1);
    }
    
    // -------------------- Write Tiling Data to Context Buffer --------------------
    // Serialize the tiling object into the buffer provided by context so the kernel can parse it via GET_TILING_DATA
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
                        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    
    // -------------------- Set Workspace Size --------------------
    // User-defined workspace (not required by this operator, set to 0)
    size_t userWorkspaceSize = 0;
    // System workspace: temporary memory required internally by Matmul high-level APIs, queried via platform interface
    size_t systemWorkspaceSize = static_cast<size_t>(ascendcPlatform.GetLibApiWorkSpaceSize());
    // Request a workspace array (size 1) from the framework to store the total workspace size
    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = userWorkspaceSize + systemWorkspaceSize;
    
    return ge::GRAPH_SUCCESS;
}

} // namespace optiling

namespace ge {

static ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    const gert::Shape* a_shape = context->GetInputShape(0);   // a: [M, K]
    const gert::Shape* b_shape = context->GetInputShape(1);   // b: [K, N]
    gert::Shape* y_shape = context->GetOutputShape(0);        // c: [M, N]
    *y_shape = *a_shape;
    y_shape->SetDim(1, b_shape->GetDim(1));                   // Dimension N of c comes from b
    return GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    context->SetOutputDataType(0, ge::DT_FLOAT);              // Output is fixed to FP32
    return ge::GRAPH_SUCCESS;
}

} // namespace ge

namespace ops {

class MatmulCustom : public OpDef {
public:
    explicit MatmulCustom(const char* name) : OpDef(name)
    {
        this->Input("a")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("b")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("bias")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("c")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->SetInferShape(ge::InferShape)
            .SetInferDataType(ge::InferDataType);
        this->AICore()
            .SetTiling(optiling::TilingFunc);   // Register the tiling function
        this->AICore().AddConfig("ascend910b");
        this->AICore().AddConfig("ascend910_93");
    }
};

OP_ADD(MatmulCustom);

} // namespace ops