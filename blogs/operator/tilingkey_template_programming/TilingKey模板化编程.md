# TilingKey Template Programming

## Basic knowledge preparedness

The content of this paper is derived from the Ascend C operator development, and readers who are not yet aware of the operator development can learn through the following resources:

[Ascend C operator Development Document Manual](https://www.hiascend.com/document/redirect/CannCommunityOpdevAscendC)

[Ascend C operator Development Series](https://gitcode.com/cann/cann-learning-hub/tree/master/tutorials/ascendc_operator_development)

## Background

As more and more users develop operator based on Ascend C, user-friendly issues in the development of operator have been fed back, with multiple scenarios for operator 's efficient development and maintenance management being the pain point for users. This time, the operator development for ease of use has been done in the full open source of CANN, and the TilingKey template programming for the development of multiple scenarios operator has effectively addressed the issue of multiple scenarios operator development management.

## Show me the light.

The TilingKey template programming has the following features:

- Reduce icche miss and scalar time, enhance operator call performance
- Upgrade operator development efficiency through template development

- operator code readability and maintenance enhancement

## Technical Details

The same operator with a variety of realizations during the operator development process; To be able to correctly load the corresponding operator at the time of operation, the TilingKey concept will be introduced in the Tiling Implementation. Tiling Key is a... operator The internal method of distinguishing the Kernel code in order to distinguish between different scenarios, similar to the Template template mechanism of C++, can reduce unnecessary icche miss and scalar time-consuming and help optimize the performance of Kernel by calling it single-time. Different Kernel branches can be marked by TilingKey, and the Host side sets TilingKey, so that the corresponding branch can be selected, for example: an operator with different shapes has different algorithm logics, the Kernel side can choose different algorithm logics by TilingKey, and the Host side of Tiling is also different, and the Host/Kernel side is connected by the same TilingKey.

If there's the following Kernel code:

```

if (condition) {
  ProcessA();
} else {
  ProcessB();
}
```

​

If the ProcessA and ProcessB functions are very large, then the code above is larger when compiled, and Kernel only selects each time he runs. 1 branch, condition judgement and jump to a certain degree ( 16 -32K, there's a icche miss. This situation can be optimized through TilingKey, setting different TilingKey 1 and 2 to 2 Kernel processing functions:

```

if (TILING_KEY_IS(1)) {
  ProcessA();
} else if (TILING_KEY_IS(2)) {
  ProcessB();
}
```

​

This automatically recognizes 2 TilingKey and compiles 2 Kernel portal functions, and converts the condition judgement to constant fold. It also needs to be matched to the Host Tiling function to determine that the scene of the ProcessA is set to TilingKey as 1 and the scene of the ProcessB to TilingKey as 2:

```

static ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    // some code
    if (condition) {
        context->SetTilingKey(1);
    } else {
        context->SetTilingKey(2);
    }
    return ge::GRAPH_SUCCESS;
}
```

​

However, the above-mentioned programming method raises questions for other users reading the code: if the user calls from the function to view the code from the portal and sees two branches: TILING_KEY_IS (1) and TILING_KEY_IS (2), then the user will not understand the meaning of “1” and “2”. Especially in the context of multiple TilingKey scenes, developers rely on TilingKey to manage Kernel ' s realization, with considerable complexity in terms of both management and use. So, in order to simplify the process and eliminate the problem of TilingKey's invisibility and understanding, we have introduced a template programming approach to replace the traditional TilingKey programming programme, thereby reducing the reliance on TilingKey numeric markers and making Kernel's management more intuitive and efficient.

Specific development steps are as follows:

![tilingkey_template_programming_workflow](images/tilingkey_template_programming_workflow.png)

We'll use the add to define it. operator Develop a model that details specific uses:

1 In ** Custom operator Add the header file defining the template parameters and the template parameter combination under the op_kernel directory of Project**, where the header file is named tiling_key_add_custom.h

The header document needs to contain the template header ascendc/host_api/tiling/templace_arch.h.

Defines the template parameters ASCEND_TPL_ARGS_DECL and the template parameters combination ASCEND_TPL_ARGS_SEL (available template). See template parameters for specific API references.

**Template parameter definition:**

[https://www.hiascend.com/document/detail/zh/canncommercial/82RC1/API/ascendcopapi/atlasascendc_api_07_00011.html](https://weibo.cn/sinaurl?u=https%3A%2F%2Fwww.hiascend.com%2Fdocument%2Fdetail%2Fzh%2Fcanncommercial%2F82RC1%2FAPI%2Fascendcopapi%2Fatlasascendc_api_07_00011.html)

```

#include"ascendc/host_api/tiling/template_argument.h"
#define ADD_TPL_FP16 1  // Data type identifier
#define ADD_TPL_FP32 0
#Decine ADD_TPL_ND 2/ / Data Format Definitions
#define ADD_TPL_NZ 29
// Template parameters
ASCENDC_TPL_ARGS_DECL(AddTemplateCustom, // operator OpType
ASCENDC_TPL_DTYPE_DECL(D_T_X, ADD_TPL_FP16, ADD_TPL_FP32), // Template parameter definition for the DataType type: input parameter x data type, ranged from float16/float32
ASCENDC_TPL_DTYPE_DECL(D_T_Y, ADD_TPL_FP16, ADD_TPL_FP32), // Template parameter definition for the DataType type: Enter the data type for the parameter y, range of values is float16/float32
ASCENDC_TPL_DTYPE_DECL(D_T_Z, ADD_TPL_FP16, ADD_TPL_FP32), // Template parameter definition for the DataType type: enter the data type for the parameter z, with a range from float16/float32
ASCENDC_TPL_UINT_DECL(TILE_NUM, ASCENDC_TPL_8_BW, ASCENDC_TPL_UI_MIX, 2, 0, 2, 3, 5, 10, 12, 13, 9, 8),// Customized template parameters for UINT types (unsigned orthopaedic): the template parameters are the number of blocks cut and the encoded bits are the ASCENDC_TPL_8_BW i.e. 8 bits, indicating that the number of template parameters does not exceed the range of 8 bit expression; ASCENDC_TPL_UI_MIX indicates a range of values expressed in a blended mode with data from group 2{0-2}、{3-5}10, 12, 13, 9, 8 with final result{0, 1, 2, 3, 4, 5, 10, 12, 13, 9, 8}
ASCENDC_TPL_BOOL_DECL(IS_SPLIT, 0, 1), // Custom Bool type template parameter definition: the template parameter is whether to cut the sign bits, the range of values is 0 and 1, 1 for cut, 0 for not split
);
// Template Parameter Group
// When calling GET_TPL_TILING_KEY to get TilingKey, the interface inside checks that TilingKey is legal
ASCENDC_TPL_SEL(
    ASCENDC_TPL_ARGS_SEL(
    ASCENDC_TPL_DTYPE_SEL(D_T_X, ADD_TPL_FP16),
    ASCENDC_TPL_DTYPE_SEL(D_T_Y, ADD_TPL_FP16),
    ASCENDC_TPL_DTYPE_SEL(D_T_Z, ADD_TPL_FP16),
    ASCENDC_TPL_UINT_SEL(TILE_NUM, ASCENDC_TPL_UI_LIST, 1, 8),
    ASCENDC_TPL_BOOL_SEL(IS_SPLIT, 0, 1),
    ),
    ASCENDC_TPL_ARGS_SEL(
    ASCENDC_TPL_DTYPE_SEL(D_T_X, ADD_TPL_FP32),
    ASCENDC_TPL_DTYPE_SEL(D_T_Y, ADD_TPL_FP32),
    ASCENDC_TPL_DTYPE_SEL(D_T_Z, ADD_TPL_FP32),
    ASCENDC_TPL_UINT_SEL(TILE_NUM, ASCENDC_TPL_UI_LIST, 1, 8),
    ASCENDC_TPL_BOOL_SEL(IS_SPLIT, 0, 1),
    ),
);
```

2 Host side call**Get_TPL_TILING_KEY** interface generation of TilingKey

**GET_TPL_TILING_KEY：**

https://www.hiascend.com/document/detail/zh/canncommercial/82RC1/API/ascendcopapi/atlas_ascendc_10_00008.html

The Host realization document contains the first file that defines the template parameters and the template parameters in 1.

Call on the GET_TPL_TILING_KEY interface to generate TilingKey, GET_TPL_TILING_KEY to enter parameters that are specific to template parameters and that are carried in the same order as the template parameters in the first file that defines the template parameters and the template parameter combination.

```

#include "tiling_key_add_custom.h"
static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    TilingData tiling;
    uint32_t totalLength = context->GetInputShape(0)->GetOriginShape().GetShapeSize();
    ge::DataType dtype_x = context->GetInputDesc(0)->GetDataType();
    ge::DataType dtype_y = context->GetInputDesc(1)->GetDataType();
    ge::DataType dtype_z = context->GetOutputDesc(1)->GetDataType();
    uint32_t D_T_X = ADD_TPL_FP32, D_T_Y=ADD_TPL_FP32, D_T_Z=ADD_TPL_FP32, TILE_NUM=1, IS_SPLIT=0;
    if(dtype_x == ge::DataType::DT_FLOAT){
        D_T_X = ADD_TPL_FP32;
    }else if(dtype_x == ge::DataType::DT_FLOAT16){
        D_T_X = ADD_TPL_FP16;
    }
    if(dtype_y == ge::DataType::DT_FLOAT){
        D_T_Y = ADD_TPL_FP32;
    }else if(dtype_y == ge::DataType::DT_FLOAT16){
        D_T_Y = ADD_TPL_FP16;
    }
    if(dtype_z == ge::DataType::DT_FLOAT){
        D_T_Z = ADD_TPL_FP32;
    }else if(dtype_z == ge::DataType::DT_FLOAT16){
        D_T_Z = ADD_TPL_FP16;
    }
    if(totalLength< MIN_LENGTH_FOR_SPLIT){
        IS_SPLIT = 0;
        TILE_NUM = 1;
    }else{
        IS_SPLIT = 1;
        TILE_NUM = DEFAULT_TILE_NUM;
    }
    context->SetBlockDim(BLOCK_DIM);
    tiling.set_totalLength(totalLength);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    const uint64_t tilingKey = GET_TPL_TILING_KEY(D_T_X, D_T_Y, D_T_Z, TILE_NUM, IS_SPLIT);
    context->SetTilingKey(tilingKey);
    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;
    return ge::GRAPH_SUCCESS;
}
```

3 Kernel Side Implementation

- The Kernel realization document contains the first file that defines the template parameters and the template parameters in 1.
- kernel Adds the template template to support the transfer of template parameters, which need to be aligned with the order of template parameters in the first file that defines the template parameters and the combination of template parameters.
- Selects the different Kernel side by judging the branch of the template parameters.

```

#include "tiling_key_add_custom.h"
...
...
template<int D_T_X, int D_T_Y, int D_T_Z, int TILE_NUM, int IS_SPLIT>
 __global__ __aicore__ void add_custom(GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR workspace, GM_ADDR tiling)
 {
     GET_TILING_DATA(tiling_data, tiling);
     if(D_T_X == ADD_TPL_FP32 && D_T_Y == ADD_TPL_FP32 && D_T_Z == ADD_TPL_FP32){
         KernelAdd<float, float, float> op;
         op.Init(x, y, z, tiling_data.totalLength, TILE_NUM, IS_SPLIT);
         op.Process1();
     }else if(D_T_X == ADD_TPL_FP16 && D_T_Y == ADD_TPL_FP16 && D_T_Z == ADD_TPL_FP16){
         KernelAdd<half, half, half> op;
         if(IS_SPLIT == 0){            op.Init(x, y, z, tiling_data.totalLength, TILE_NUM, IS_SPLIT);
            op.Process1();
         }else if(IS_SPLIT==1){
         op.Init(x, y, z, tiling_data.totalLength, TILE_NUM, IS_SPLIT);
         op.Process2();        }    }}
```

Part of the core of the currently open ops-nn and ops-transformer warehouse operator Optimization based on the template programming approach has been completed, and interested students can visit ops-n ' s warehouse BatMatMulV3 operator And ops-transformer warehouse FA operator .

**ops-nn warehouse BatMatMulV3 operator:**

https://gitcode.com/cann/ops-nn/tree/master/matmul/batch_mat_mul_v3

**Ops-transformer warehouse FA operator:**

https://gitcode.com/cann/ops-transformer/tree/master/attention/flash_attention_score

## Summary

The TilingKey template programming provides a simple multi-scenes operator programming paradigm, simplifys the development difficulties of operator and actually increases the efficiency of operator implementation, and helps developers to develop more easily high performance multiple scenarios operator.


