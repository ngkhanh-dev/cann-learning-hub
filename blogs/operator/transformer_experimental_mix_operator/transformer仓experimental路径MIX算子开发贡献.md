# Contributing a MIX Operator to the Transformer Experimental Directory

#### Background

The main business of the author is AI Speeding, and in the analysis of the business-related Transformer network, it was found that the current common AIG, multimodule, VLM, LLM have a RoPE (Rotary Positioning Embedding, Rotation Positioning) algorithm, with a high percentage of RoPE operator implementation, with the exception of FA (Flash Attention) and mamul, with the third being RoPE, which is made up of a number of basic Vector operations that take far longer than expected, and is proportional to the whole network 10%, as shown in the figure below.
 ![flux_network_rope_profiling](images/flux_network_rope_profiling.png)

The analysis revealed two aspects of performance:
 1) Even- and odd-indexed element operations are a poor fit for the Ascend 910 series.
 2) Some RoPE-3D implementations cannot be replaced with an equivalent RoPE-1D implementation.
 In order to address this problem, we found that each step of dismantling RoPE by fine particle size actually could be replaced by a matrix of **full mathematical equivalents: a new right matrix mat=[D, D], x=[B, N, S, D], a new calculation x@mat, the rest of the same, which is much faster than previous ones such as rearrange, due to Cube ' s high compute capacity and the continuity of the calculation**, as shown in the figure below:
 ![rope_matrix_multiplication_replacement](images/rope_matrix_multiplication_replacement.png)

Especially in 3D scenes where there's a further reduction in slick and so on. operator Quantities of natural capacity to combine 3D into 1D, as shown in the figure below:
 ![rope_3d_to_1d_simplification](images/rope_3d_to_1d_simplification.png)

**In order to fully develop algorithmic capabilities, integration operator is an important optimisation, so when the operator does not exist in CANN operator warehouse, we need to develop custom operator**.
 The following chapter will describe in detail how to develop a custom operator formula based on the open source documents and examples already available in Ascend to achieve our algorithms and optimize their objectives.

Design details can be used for the design of the issue(s)[https://gitcode.com/cann/ops-transformer/issues/61](https://gitcode.com/cann/ops-transformer/issues/61) ). More detailed algorithmic principles can be used to refer to our ** algorithmal paper on CVPR voting, Efficient Matrix Application for Rotary Position Embeding**, expected 2 Month is open.
 The current chapter begins with an end-of-the-life optimisation, as shown in the table, where our algorithm is referred to as ROME, which has a very good effect on the single operator and the whole net (the whole network test can use Mindspeed).
 ![rome_single_operator_performance](images/rome_single_operator_performance.png)

![rome_full_network_performance](images/rome_full_network_performance.png)

#### ii. Customized operator Development: Development of the Pybind Academy based on the Web

Yes. operator Before we develop, we first need to convert our needs from algorithmic principles to text description: this algorithm designs formulas to`out=x * cos + x @ mat * sin`of which`x=[B,N,S,D]`This is the original input for the RoPE algorithm.`mat=[D,D]`To create a new matrix that is unique to this programme, `sin/cos=[1, 1, S, D]`Same as the original RoPE algorithm. So this algorithm is a ** that requires the use of both Cube (mode multiplied) and Vector (vector) MiX for operator** integration. Research has revealed that industry is the most commonly used.`D=128`, so the custom operator described here only prepares support`D=128`Inputs and Ascend`910 series`Environment, subsequent generic versions are expected to be published through the official version of CANN.

##### Step1: operator development preparation:

Pybind programming entry from the website README. (The latest version of README in the custom operator development was 8.3RC1:
 `https://www.hiascend.com/document/detail/zh/canncommercial/83RC1/opdevg/Ascendcopdevg/atlas_ascendc_10_0057.html`
 According to the web, we have found a path to the samples:
 `https://gitee.com/ascend/samples/tree/master/operator/ascendc/0_introduction`
 Because of our goal, operator It's a miX blend. operator So we've gone through the path, and we've picked a better-looking mix mix. operator Programming process as a reference:
 `https://gitee.com/ascend/samples/blob/master/operator/ascendc/0_introduction/22_baremix_kernellaunch/BareMixInvocation/baremix_custom.cpp`

##### Step2: operator Development

Realize process design: Because of the properties of the 910 series CV separation (data on Cube must be stored through L2 or high bandwidth) we analyse the metory booms for mamul calculations and Vector calculations, so we use the calculation of mamul before calculating Vector.
 We'll use the reference example to achieve it.`ASCEND_IS_AIC, ASCEND_IS_AIV`To separate the Cube from the Vector part, according to the Web, this benefit is Cube and Vector decoupling, without concern for Cube and Vector numbers (C/V=1/ 2), then passing.`CrossCoreSetFlag， CrossCoreWaitFlag`To control communication between C and V.

```
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);  // dry kernel type: KERNEL_TYPE_MIX_xxx
    TPipe tpipe;
    TCubeTiling tilingLocal;
    RopeMatrix::CopyTiling(&tilingLocal, tiling);
    if ASCEND_IS_AIC {
        ...
        AscendC::CrossCoreSetFlag<0x2, PIPE_FIX>(0x8); // set flag after matmul
    }
    if ASCEND_IS_AIV {
        AscendC::CrossCoreWaitFlag(0x8); // wait matmul outputs
        ...
    }
```

And then, based on that logic, we can do it. operator Achieved, and actual realization is available`https://gitcode.com/cann/ops-transformer/tree/master/experimental/posembedding/rope_matrix`Medium-op_host and op_kernel directories.

##### Step3: Fitorch

Walk Through`https://gitee.com/ascend/samples/tree/master/operator/ascendc/0_introduction`We have tested and streamlined a camake and torch equivalents to the MIX integration operator (reference 13_matmulleakyrelu_kernelanch and 22_baremix_kernelaraunch) and retained two of the core:

 **1. Compilation function**
 
 A. CMakeLists.txt: So-files for the compilation of the Kernel side execution, which uses the auto_gen strategy to generate intermediate files that users need not care about, just to be aware of the export counterpart so;
 
 B.setup.py: To compile the torch pybind function and install "python setup.py built_ext-inplace" after completion, which can be called directly by torch.
 
 **2. Interface achieves torch_interface.cpp: User needs core components that match**

Implementation of 'Torch_interface.cpp': It can be divided into three components, PYBIND11_MODULE, ACLRT_LAUNCH_KERNEL and tiling.

**(1) PYBIND11_MODULE**

As indicated below, the rules will suffice.

```
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("rope_matrix_kernel_bf16", &rope_matrix_kernel_bf16, "rope_matrix_kernel_bf16");
}
```

 **(2) ACLRT_LAUNCH_KERNEL**

 This is used for automatically generated files generated from the making of the make. Users usually don't care. Interested classmates can compile files from grep. See "ACLT_LAUNCH_KERNEL" is essentially an extern "C" global statement. This function calls the external interface of the Kernel function (which requires an external C declaration).

```
at::Tensor rope_matrix_kernel_bf16(at::Tensor x, at::Tensor y, at::Tensor sin, at::Tensor cos)
{
    ...

    ACLRT_LAUNCH_KERNEL(rope_matrix_kernel_bf16)(
        blockDims, aclstream,
        (uint8_t*)(x.storage().data()),
        (uint8_t*)(y.storage().data()),
        (uint8_t*)(sin.storage().data()),
        (uint8_t*)(cos.storage().data()),
        (uint8_t*)(output.storage().data()),
        (uint8_t*)(workspace_tensor.storage().data()),
        tilingDevice);
}
```

 **(3) tiling construction**

 One of the calls by ACLRT_LAUNCH_KERNEL is TilingDevice, which is a memory space on the side of Device.
 First allocate memory space:`aclrtMalloc((void **)&tilingDevice, tilingFileSize, ACL_MEM_MALLOC_HUGE_FIRST)`
 And then a copy:`aclrtMemcpy(tilingDevice, tilingFileSize, tilingHost, tilingFileSize, ACL_MEMCPY_HOST_TO_DEVICE);`
 The host side of it.`tilingHost`The parameters are similar to normal C and C++ New memory operations, but they need to be used `aclrtMallocHost`Interfaces and`aclrtMemcpy(..., ACL_MEMCPY_HOST_TO_HOST)`Interfaces replace normal Malloc and memcpy.
 The following can eventually be mentioned:`https://gitcode.com/xuyun15/ops-transformer/blob/xy_bak_dev/experimental/posembedding/rope_matrix/torch_interface.cpp`

##### Step4: Performance optimization

Upon completion of Step2 and Step3`python+torch`test cases, use`torch_profiling`We did performance tests. We found out. operator Whether it's Vector or Cube.`memory copy in(MTE2)`The costs were higher than expected, so we analysed and optimized each of them in detail.

 **(1) Tiling optimisation: Tiling becomes S-cut and is pingpong on BN.**
 
 Description of the mamul component code, only Vector's profiling. `Vector memory copy in`It's more expensive than expected. 1 More than enough to compare our achievement with the original RoPE. operator （`https://gitcode.com/cann/ops-transformer/blob/master/posembedding/rotary_position_embedding/rotate_half_bf16.h`We've found the difference between tling: because of the dimension of x`[B,N,S,D]`sin/cos dimensions`[1,1,S,D]`, the first version of the programme is the BNS-direction equally, which leads to a repetition of Sin and cos, which is not the actual number of copies.`S*D`It's about the same as x.`B*N*S*D`, so Vector's part`memory copy in`Double expense. The Vector component was therefore optimized by reference to the original RoPE from the open source warehouse. Because `CrossCoreSetFlag`Only nuclear synchronization is supported (e.g. 20 Cube and 40 Vector, Cube0 only synchronises with Vector0 and Vector1), so we need synchronizing to change the timul tiling to cut S-axis.

```
Take [B,N,S,D] = [1,24,28799,128], Cube20 nuclear, Vector40, for example:
We can cut S=28799 into 40: 720* 39+719;
Cube of this non-tailed block executes 720* 2, Vector executes 720, Vector of the tail executes 719, Cube of the tail executes (720 + 719).
```

**(2) matmul optimisation: Right matrix cache recovery.**

 By profiling, we recognize that the cost of metamy copy in (MTE2) at the time of administration of matmul is much greater than expected (theoretically copy in value)`left matrix + right matrix * corenum`). Based on right. Ascend Hardware knowledge, which is generally the reason for the excessive cost of memory copy in, is that the left matrix and the right matrix have been copied several times (which is why I think most of the scenes are more expensive than expected).
 Analysis has shown that the right matrix has remained constant during the application of this algorithm and is [D, D], and Transformer network D is generally 64, 128 and 192, so that the right matrix is less than 100 K, and this small storage charge can be kept at L1 or even L0B (where some knowledge of the Ascend hardware is required). So we finally chose the right matrix cache. Fortunately, the high API provides the function.`https://www.hiascend.com/document/detail/zh/canncommercial/83RC1/API/ascendcopapi/atlasascendc_api_07_0614.html`).
 Before optimization:

```
typedef MatmulType<AscendC::TPosition::GM, CubeFormat::ND, A_T> aType;
typedef MatmulType<AscendC::TPosition::GM, CubeFormat::ND, B_T> bType;
typedef MatmulType<AscendC::TPosition::GM, CubeFormat::ND, C_T> cType;
typedef MatmulType<AscendC::TPosition::GM, CubeFormat::ND, C_T> biasType;
Matmul<aType, bType, cType, biasType> matmulObj;
```

Optimized: The difference is that the right matrix MatmulType configuration requires an additional configuration of the IBSHARE parameter as True.

```
typedef MatmulType<AscendC::TPosition::GM, CubeFormat::ND, A_T> aType;
typedef MatmulType<AscendC::TPosition::GM, CubeFormat::ND, B_T, false, LayoutMode::NONE, true> bType;
typedef MatmulType<AscendC::TPosition::GM, CubeFormat::ND, C_T> cType;
typedef MatmulType<AscendC::TPosition::GM, CubeFormat::ND, C_T> biasType;
Matmul<aType, bType, cType, biasType> matmulObj;
```

##### Step5: Summary

Eventually, a whole project directory can be constructed

```
  ${op_class}                                          # class
  ├── ${op_name}                                       # name
  │   ├── inc                                          # define a struct as TCubeTiling, which can be call by both op_device and op_host
  │   │   └── ${op_name}_extern.h
  │   ├── op_host                                      # Tiling、InferShape(If needed, custom operator may not need)...
  │   │   ├── ${op_name}_tiling.h
  │   │   └── ${op_name}_tiling.cpp                    # Tiling
  │   ├── op_kernel                                    # kernel
  │   │   ├── ${op_name}.cpp                           # kernel input
  │   │   ├── ${op_name}.h                             # fused vector part
  │   │   └── ${op_name}_cube.h                        # matrix part
  │   ├── CMakeLists.txt                               # makefile
  │   ├── torch_interface.cpp                          # for torch pybind mode, for torch calling
  │   ├── build_torch.sh                               # 3 file to install a lib which can be call by torch
  │   ├── setup.py
  │   ├── ascendc_extension.py
  │   ├── test_rope.py                                 # test file: contain how to gen the [d, d] rope-matrix,
  │   └── README.md                                    # readme
```

Initial open source project path can be consulted:
 `https://gitcode.com/xuyun15/ops-transformer/blob/xy_bak_dev/experimental/posembedding/rope_matrix/README.md`

#### Open-source contribution: from pybind (AMLRT_LAUNCH_KERNEL)--"experimental" mode

As an excellent algorithm design and realization, we believe that algorithms should be contributed to open-source communities for wider user reference and use.
 Through official guidance, we have identified the opening source contribution warehouse address:`https://gitcode.com/cann/ops-transformer`. The final algorithm was also delivered to the open source warehouse:`https://gitcode.com/cann/ops-transformer/blob/master/experimental/posembedding/rope_matrix/README.md`, the open source process is described in detail below.

##### Step1: Communication with Open Source Room Owner for contribution

`ops-transformer`The warehouse is connected to Transformer. operator In the warehouse, two contribution paths are provided:
 **1. The full-volume component contribution modality requires the preparation of the full-volume component.**
 **2. The kennel directly: the experimental directory accepts the kernel directly, in a manner similar to pybind, which is the preferred way for our torch users and the way this paper contributes.**
 To this end, we first aligned the detailed contribution of the experiential path with the Owner of ops-transformer, which ultimately decided on the ▁** mode + RunopApiV2 interface** in a way that is less acl-related and translated than the pybind approach mentioned in the previous chapter, and the pybind mode distinguishes between host and kernel, while the user side perception on the top is closer to the CUDA custom operator call, to a way that is closer to the C++ call, without the need to make obvious host and kernel communications.

##### Step2: Pybind Project before adjustment

Available for reference`https://gitcode.com/cann/ops-transformer/pull/299`. We have made the following adjustments:

1. Updates cann and toch:
   Use the latest CANN release and PyTorch >2.4. The article recommends downloading the matching package from <https://gitcode.com/Ascend/pytorch/releases> and installing that package with pip.
2. Update gcc version:
   gcc>9, note that ccec-v queries are required to confirm ccec links to the correct version;
3. The torch compiles the entry was deleted:
   That one's...
   Experimental npu_ops_transformer_ext path completed
   , the operator under all of the experimental paths is compiled into a whl package (specifically using the reference README);
4. Catalogue restructuring:
   (a) Both tiling and kernel are adjusted to h files, and the current NET translation works, if stated in h files, are able to be compiled in cpp documents but cannot be performed;
5. Custom typedef uint8_t char_t;:
   If you do not use high-level API, you will be mistaken.
6. Second namespace:
   All files use a level-level namespace npu_ops_transformer_ext and a user-defined level-level namespace, which needs to be the same, and all documents need to be so, otherwise they cannot be compiled;
7. Namespace visible call:
   Because the names of the names of the two names are renamed in the different names of Kernel and Host, and the new compilations do not distinguish between the sides of the Kernel and the host, it is not possible to use the namesspace matmul_tiling; using the namespace matmul; using the namespace AscendC; and not to use them simultaneously, otherwise the projects are miswritten. For this code to be adjusted to the class and structure of the namespace to be called as displayed, e.g.: TTOSItion to mamul_tiling:: TPOSATION;
8. CMakeLists rewrite:
   Please refer to the code on the library, COMPILE_FLAGS “~npu-arch=dav-2201-xasc-ltiling_api-lplatform-lregister” for MEX integration operator, if Victor operator can refer to the ops-math warehouse compilation project;
9. Rewrite torch_interface.cpp, as follows:

(1) First needs to fill the new operator interface in the TORCH_LIBRAY function under the npu_ops_transformer_ext/ npu_ops_def. cpp path:

```
"m.def("rope_matrix(Tensor x, Tensor y, Tensor sin, Tensor cos) ->Tensor");"
```

(2) Toch_interface. cpp Adds to the TORCH_LIBRAY_IMPL registration function, the function type must correspond to the previous one, and if multiple TORCH_LIBARY_IMPL registrations exist, note that each function needs to meet this condition and if there is a '&' reference symbol that needs to be kept at the same time between functions

```
// Register Ascend implementations for RopeMatrix
TORCH_LIBRARY_IMPL(npu_ops_transformer_ext, PrivateUse1, m)
{
    m.impl("rope_matrix", rope_matrix_npu);
}
// Register Meta Function for RopeMatrix
TORCH_LIBRARY_IMPL(npu_ops_transformer_ext, Meta, m)
{
    m.impl("rope_matrix", TORCH_FN(rope_matrix_meta));
}
```

(3) Toch_interface. cpp deletes all acl-related uses and directly passes into the host side defined variables, but the call is made according to the following pattern:`<<<>>> + RunOpApiV2`

```
// then design rope_matrix_npu
at::Tensor rope_matrix_kernel(at::Tensor &x, at::Tensor &y, at::Tensor &sin, at::Tensor &cos)
{
    ...

    auto acl_call = [=]() -> int {
        rope_matrix_kernel<bfloat16_t><<<blockDims, nullptr, aclstream>>>(
            (GM_ADDR)(x.storage().data()),
            (GM_ADDR)(y.storage().data()),
            (GM_ADDR)(sin.storage().data()),
            (GM_ADDR)(cos.storage().data()),
            (GM_ADDR)(output.storage().data()),
            (GM_ADDR)(workspaceTensor.storage().data()),
            ropeTiling,
            mmTilingData);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApiV2("RopeMatrix", acl_call);
}
```

##### Step3: Summary

Eventually, a whole project directory can be constructed

```
  ${op_class}                                          # class
  ├── ${op_name}                                       # name
  │   ├── inc                                          # define aRopeMatrixTiling like TCubeTiling, which can be call by both op_device and op_host
  │   │   └── ${op_name}_extern.h
  │   ├── op_host                                      # Tiling、InferShape(If needed, custom operator may not need)...
  │   │   └── ${op_name}_tiling.h                      # Tiling
  │   ├── op_kernel                                    # kernel
  │   │   ├── ${op_name}.h                             # fused vector part
  │   │   └── ${op_name}_cube.h                        # matrix part
  │   ├── tests                                        # tests
  │   │   └── test_rope.py                             # test file: contain how to gen the [d, d] rope-matrix,
  │   ├── CMakeLists.txt                               # makefile
  │   ├── torch_interface.cpp                          # for torch calling
  │   └── README.md                                    # readme
```

The work was compiled and executed as follows:

```
# How to run this sub-project$, please first read the reade at "experimental/npu_ops_transformer_ext"
path="path for experimental"
cd $path/npu_ops_transformer_ext
python -m build --wheel -n
cd dist
pip install *.whl --force-reinstall --no-deps
cd $path/posembedding/rope_matrix/tests
python ./test_rope.py # full code can be find at the last of readme.
```

#### FAQ: Lessons learned from open source contributions from Ascend CANN

Since we were the first to contribute to the mirch's mirix at ops-transformer warehouse, operator There are certain problems and difficulties that are inevitable in the process, and we're doing this with an assue.`https://gitcode.com/cann/ops-transformer/issues`The search authors Xuyun15 and jimmy_lin (Jimmy_lin) have documented the problem, and open-source students have been enthusiastically associated and have made some improvements based on our questions.
 If you have problems in making open source contributions, you can also record and contact open source Owner in the way that you are being asked to do so.

---

The original author of this post is **Fahren 2012 The Central Media Technology Institute of the Laboratory AI Acceleration Team**, in Roman RoPE_Matrix operator Developed by the team as an open source for ops-transformer operator The first contribution of the Xeroxmental path operator Successfully landed. Thanks to the selfless sharing of the team, the help developer was able to participate efficiently in the open source ecological contribution of Ascend CANN.

**Original link**:[https://www.hiascend.com/developer/blog/details/02120199330272228240](https://www.hiascend.com/developer/blog/details/02120199330272228240)

**Rope-Matrix Integration operator Contribution Address**:[https://gitcode.com/cann/ops-transformer/blob/master/experimental/posembedding/rope_matrix/README.md](https://gitcode.com/cann/ops-transformer/blob/master/experimental/posembedding/rope_matrix/README.md)
