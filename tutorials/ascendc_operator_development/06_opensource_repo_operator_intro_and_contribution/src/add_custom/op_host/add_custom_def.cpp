#include "register/op_def_registry.h"

namespace ops {
class AddCustom : public OpDef {
public:
    explicit AddCustom(const char* name) : OpDef(name)
    {
        // Input parameter specifications
        this->Input("x1")                                       // Definition of input x1
            .ParamType(REQUIRED)                                // Required input
            .DataType({ge::DT_FLOAT, ge::DT_INT32})             // Supported data types
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})             // Supported tensor formats
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND}) // Tensor formats for unknown shapes
            .AutoContiguous();                                  // Automatic memory contiguity
        this->Input("x2")                                       // Definition of input x2
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_INT32})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();
        this->Output("y") // Definition of output y
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_INT32})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();

        this->AICore().AddConfig("ascend910b");
        this->AICore().AddConfig("ascend910_93");
    }
};
OP_ADD(AddCustom); // Register operator in the operator information library
} // namespace ops