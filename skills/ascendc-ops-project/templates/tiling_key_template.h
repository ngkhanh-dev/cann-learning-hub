#ifndef TILING_KEY_${OPERATOR_NAME}_H
#define TILING_KEY_${OPERATOR_NAME}_H
#include "ascendc/host_api/tiling/template_argument.h"

// Tiling template parameter declarations
ASCENDC_TPL_ARGS_DECL(${OPERATOR_CLASS},  // Operator name
// DataType template parameter declarations
ASCENDC_TPL_DATATYPE_DECL(D_T_X, C_DT_FLOAT, C_DT_FLOAT16, ASCENDC_TPL_INPUT(0)),  // Data type of input x
ASCENDC_TPL_DATATYPE_DECL(D_T_Y, C_DT_FLOAT, C_DT_FLOAT16, ASCENDC_TPL_INPUT(1)),  // Data type of input y
ASCENDC_TPL_DATATYPE_DECL(D_T_Z, C_DT_FLOAT, C_DT_FLOAT16, ASCENDC_TPL_OUTPUT(0)), // Data type of output z
// Custom UINT template parameter declaration
ASCENDC_TPL_UINT_DECL(TILE_NUM, ASCENDC_TPL_8_BW, ASCENDC_TPL_UI_MIX, 2, 0, 2, 3, 5, 10),
// Custom bool template parameter declaration
ASCENDC_TPL_BOOL_DECL(IS_SPLIT, 0, 1),
);

// Define valid parameter combinations
ASCENDC_TPL_SEL(
    // Combination 1: float32 type
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_DATATYPE_SEL(D_T_X, C_DT_FLOAT),
        ASCENDC_TPL_DATATYPE_SEL(D_T_Y, C_DT_FLOAT),
        ASCENDC_TPL_DATATYPE_SEL(D_T_Z, C_DT_FLOAT),
    ),
    // Combination 2: float16 type
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_DATATYPE_SEL(D_T_X, C_DT_FLOAT16),
        ASCENDC_TPL_DATATYPE_SEL(D_T_Y, C_DT_FLOAT16),
        ASCENDC_TPL_DATATYPE_SEL(D_T_Z, C_DT_FLOAT16),
    ),
);

#endif  // TILING_KEY_${OPERATOR_NAME}_H
