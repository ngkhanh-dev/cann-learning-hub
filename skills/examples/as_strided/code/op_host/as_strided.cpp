// Host-side Tiling implementation
#include "register/op_def_registry.h"

#include "tiling/platform/platform_ascendc.h"

#include <algorithm>
#include <cstring>
#include <vector>

#include "../op_kernel/as_strided_tiling.h"

#include "../op_kernel/tiling_key_as_strided.h"

namespace optiling {
    static inline uint32_t AlignUp(uint32_t value, uint32_t alignment) {
        return (value + alignment - 1) / alignment * alignment;
    }

    static ge::graphStatus TilingFunc(gert::TilingContext *context) {
        // 1. Retrieve platform information
        auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
        int32_t num_cores_aiv = platform.GetCoreNumAiv();

        // 2. Retrieve operator input information
        const gert::Tensor *tensor_input_x = context->GetRequiredInputTensor(0);
        ge::DataType dtype_input_x = tensor_input_x->GetDataType();
        int dtype_size = ge::GetSizeByDataType(dtype_input_x);  // Element byte size: 2/4/4
        uint32_t inputTotalElements = tensor_input_x->GetShapeSize();

        // 3. Retrieve attributes
        const gert::RuntimeAttrs *attrs = context->GetAttrs();
        const gert::TypedContinuousVector<int64_t> *attr_size = attrs->GetListInt(0);
        const gert::TypedContinuousVector<int64_t> *attr_stride = attrs->GetListInt(1);
        const int64_t *attr_storage_offset = attrs->GetInt(2);

        uint32_t ndim = static_cast<uint32_t>(attr_size->GetSize());
        int32_t storageOffset = static_cast<int32_t>(*attr_storage_offset);

        // 4. Compute total output elements and dimStride
        uint32_t totalOutputElements = 1;
        uint32_t sizeArr[4] = {1, 1, 1, 1};
        int32_t strideArr[4] = {0, 0, 0, 0};
        uint32_t dimStrideArr[4] = {1, 1, 1, 1};

        const int64_t *sizeData = attr_size->GetData();
        const int64_t *strideData = attr_stride->GetData();
        for (uint32_t d = 0; d < ndim; d++) {
            sizeArr[d] = static_cast<uint32_t>(sizeData[d]);
            strideArr[d] = static_cast<int32_t>(strideData[d]);
            totalOutputElements *= sizeArr[d];
        }

        // dimStride[d] = size[d+1] * size[d+2] * ... * size[ndim-1]
        dimStrideArr[ndim - 1] = 1;
        for (int d = static_cast<int>(ndim) - 2; d >= 0; d--) {
            dimStrideArr[d] = dimStrideArr[d + 1] * sizeArr[d + 1];
        }

        // 5. Execution path selection and tileSize calculation
        constexpr uint32_t UB_SIZE = 196608;  // 192KB for ascend910b (DAV_2201)
        constexpr uint32_t RESERVED = 8192;   // Reserve 8KB
        uint32_t ubBudget = UB_SIZE - RESERVED;  // 188416

        uint32_t inputTotalBytes = inputTotalElements * static_cast<uint32_t>(dtype_size);
        uint32_t inputBytesAligned = AlignUp(inputTotalBytes, 32);

        uint32_t tileSize = 0;
        uint32_t pathFlag = 0;  // 0=PathA, 1=PathB

        // Path A: Full input fits in Unified Buffer (UB)
        if (inputBytesAligned < ubBudget) {
            uint32_t remainBudget = ubBudget - inputBytesAligned;
            // Offset table: tileSize * 4, output: tileSize * dtypeSize * 2 (double buffering)
            uint32_t perTileBytes = 4 + static_cast<uint32_t>(dtype_size) * 2;
            tileSize = (remainBudget / perTileBytes) & ~0x7u;  // Align down to a multiple of 8 elements
            tileSize = std::max(tileSize, 8u);

            // Verify Path A feasibility
            uint32_t offsetTileBytes = AlignUp(tileSize * 4, 32);
            uint32_t outputTileBytes = AlignUp(tileSize * static_cast<uint32_t>(dtype_size), 32);
            if (inputBytesAligned + offsetTileBytes + outputTileBytes * 2 <= ubBudget) {
                pathFlag = 0;  // Path A
            } else {
                pathFlag = 1;  // Path B
            }
        } else {
            pathFlag = 1;  // Path B
        }

        if (pathFlag == 1) {
            // Path B: Without full input in UB; tileSize is bounded by srcIdx table + output tile
            uint32_t remainBudget = ubBudget - 32;  // Subtract single-element temporary buffer
            uint32_t perTileBytes = 4 + static_cast<uint32_t>(dtype_size);
            tileSize = (remainBudget / perTileBytes) & ~0x7u;
            tileSize = std::max(tileSize, 8u);
        }

        // 6. Multi-core partitioning
        uint32_t blockDim = std::min(static_cast<uint32_t>(num_cores_aiv), totalOutputElements);
        if (blockDim == 0) blockDim = 1;

        // 7. Precompute offset table (computed once on Host to eliminate division/modulo and SetValue in kernel)
        std::vector<uint32_t> offsetTable(totalOutputElements);
        for (uint32_t f = 0; f < totalOutputElements; f++) {
            // Reconstruct multi-dimensional index from flat index
            int32_t srcIdx = storageOffset;
            uint32_t remaining = f;
            for (uint32_t d = 0; d < ndim; d++) {
                uint32_t i_d = remaining / dimStrideArr[d];
                remaining = remaining % dimStrideArr[d];
                srcIdx += static_cast<int32_t>(i_d) * strideArr[d];
            }
            // Defensive clamp: prevent out-of-bounds Gather offsets caused by negative strides or out-of-range parameters
            if (srcIdx < 0 || static_cast<uint32_t>(srcIdx) >= inputTotalElements) {
                srcIdx = 0;
            }
            if (pathFlag == 0) {
                // Path A: byte offset for Gather
                offsetTable[f] = static_cast<uint32_t>(srcIdx) * static_cast<uint32_t>(dtype_size);
            } else {
                // Path B: element index for DataCopyPad
                offsetTable[f] = static_cast<uint32_t>(srcIdx);
            }
        }

        // 8. Populate TilingData and attempt to append the offset table to tiling data
        AsStridedTilingData *tiling = context->GetTilingData<AsStridedTilingData>();
        tiling->totalOutputElements = totalOutputElements;
        tiling->tileSize = tileSize;
        tiling->inputTotalElements = inputTotalElements;
        tiling->ndim = ndim;
        for (uint32_t d = 0; d < 4; d++) {
            tiling->size[d] = sizeArr[d];
            tiling->stride[d] = strideArr[d];
            tiling->dimStride[d] = dimStrideArr[d];
        }
        tiling->storageOffset = storageOffset;
        tiling->pathFlag = pathFlag;
        tiling->blockDim = blockDim;

        // Attempt to append the offset table to tiling data (to avoid SetValue loops in the kernel)
        uint32_t offsetTableInTiling = 0;
        auto rawTiling = context->GetRawTilingData();
        if (rawTiling != nullptr) {
            size_t tableBytes = totalOutputElements * sizeof(uint32_t);
            size_t currentSize = rawTiling->GetDataSize();
            size_t capacity = rawTiling->GetCapacity();
            if (currentSize + tableBytes <= capacity) {
                // Sufficient capacity; append offset table to tiling data
                rawTiling->Append(offsetTable.data(), totalOutputElements);
                offsetTableInTiling = 1;
            }
        }
        tiling->offsetTableInTiling = offsetTableInTiling;

        // 9. Configure tiling key
        uint32_t DT_INPUT_X = static_cast<uint32_t>(dtype_input_x);
        ASCENDC_TPL_SEL_PARAM(context, DT_INPUT_X);

        // 10. Configure launch core count
        context->SetBlockDim(blockDim);

        // 11. Configure workspace size (offset table is stored in tiling data, so no workspace is needed)
        size_t *currentWorkspace = context->GetWorkspaceSizes(1);
        currentWorkspace[0] = 0;

        return ge::GRAPH_SUCCESS;
    }
}  // namespace optiling

namespace ge {
    static graphStatus InferShape(gert::InferShapeContext *context) {
        const gert::RuntimeAttrs *attrs = context->GetAttrs();
        const gert::TypedContinuousVector<int64_t> *attr_size = attrs->GetListInt(0);

        gert::Shape *output_shape = context->GetOutputShape(0);
        const int64_t *sizeData = attr_size->GetData();
        for (size_t i = 0; i < attr_size->GetSize(); i++) {
            output_shape->AppendDim(sizeData[i]);
        }
        return GRAPH_SUCCESS;
    }
    static graphStatus InferDataType(gert::InferDataTypeContext *context) {
        const ge::DataType input_dtype = context->GetInputDataType(0);
        context->SetOutputDataType(0, input_dtype);
        return ge::GRAPH_SUCCESS;
    }
}  // namespace ge

namespace ops {
    class AsStrided : public OpDef {
    public:
        explicit AsStrided(const char *name) : OpDef(name) {
            this->Input("input_x")
                .ParamType(REQUIRED)
                .DataType({ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_INT32})
                .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
            this->Output("output")
                .ParamType(REQUIRED)
                .DataType({ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_INT32})
                .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
            this->Attr("input_size").AttrType(REQUIRED).ListInt();
            this->Attr("input_stride").AttrType(REQUIRED).ListInt();
            this->Attr("input_storage_offset").AttrType(REQUIRED).Int();
            this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
            this->AICore()
                .SetTiling(optiling::TilingFunc)
                .AddConfig("ascend910b");
        }
    };
    OP_ADD(AsStrided);
}  // namespace ops
