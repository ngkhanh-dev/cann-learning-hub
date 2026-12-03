#include "register/op_def_registry.h"

namespace ops {
class Sigmoid : public OpDef {
public:
    explicit Sigmoid(const char* name) : OpDef(name)
    {
        // Input parameter specification
        this->Input("x")                                       // Input x1 definition
            .ParamType(REQUIRED)                                // Required input
            .DataType({ge::DT_FLOAT, ge::DT_INT32})             // Supported data types
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})             // Supported tensor formats
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND}) // Supported formats for unknown shapes
            .AutoContiguous();                                  // Automatic memory contiguity
        this->Output("y") // Output y definition
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_INT32})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();
        this->AICore().AddConfig("ascend910b");
        this->AICore().AddConfig("ascend910_93");
    }
};
OP_ADD(Sigmoid); // Register operator in the operator info library
} // namespace ops