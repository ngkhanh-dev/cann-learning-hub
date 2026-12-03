# Building, Packaging, and Deploying Custom Operators

## Overview

This example shows how to build a simple custom operator, package it, and deploy it to a CANN environment.

## Supported Products

This example supports the following products:
- Ascend 950PR/Ascend 950DT
- Atlas A3 Training Series / Atlas A3 Inference Series
- Atlas A2 Training Series / Atlas A2 Inference Series
- Atlas 200I/500 A2 Inference Products
- Atlas Inference Series

> Note: This project contains several operator examples. Check the supported product models for each example.

## Directory Structure

```
add_custom_template/
├── CMakeLists.txt
├── README.md
├── run_deploy.sh
├── run_test.sh
├── framework
│   └── CMakeLists.txt
├── op_host
│   ├── CMakeLists.txt
│   └── add_custom_template.cpp
├── op_kernel
│   ├── CMakeLists.txt
│   ├── add_custom_template.cpp
│   └── add_custom_template_tiling_xxx.cpp  # Tiling file whose name is truncated in the illustration
└── test
    ├── CMakeLists.txt
    ├── README.md
    ├── main.cpp
    └── run.sh
```

## Operator Descriptions

The Add operator returns the sum of its two inputs:

```
z = x + y
```

AddCustomTilingSink and AddCustomTemplate implement the same computation as Add. AddCustomTemplate demonstrates templated tiling. Developers can pass input and output types, shapes, and additional configuration parameters to simplify or unify the implementation. AddCustomTilingSink demonstrates device-side tiling. The value of input `y` is a tiling dependency and distinguishes compile-time and runtime workspace configurations.

LeakyRelu applies leaky rectification elementwise and returns the result.
Its mathematical definition is:

$$
y=
\begin{cases}
x, \quad x\geq 0\\
a*x, \quad x<0
\end{cases}
$$
Here, `a` is a scalar.

## Operator Specifications

- Add
  <table>
  <tr><td rowspan="1" align="center">Operator Type (OpType)</td><td colspan="4" align="center">Add</td></tr>
  </tr>
  <tr><td rowspan="3" align="center">Inputs</td><td align="center">name</td><td align="center">shape</td><td align="center">data type</td><td align="center">format</td></tr>
  <tr><td align="center">x</td><td align="center">8 * 2048</td><td align="center">float</td><td align="center">ND</td></tr>
  <tr><td align="center">y</td><td align="center">8 * 2048</td><td align="center">float</td><td align="center">ND</td></tr>
  </tr>
  </tr>
  <tr><td rowspan="1" align="center">Output</td><td align="center">z</td><td align="center">8 * 2048</td><td align="center">float</td><td align="center">ND</td></tr>
  </tr>
  <tr><td rowspan="1" align="center">Kernel Name</td><td colspan="4" align="center">add_custom, add_custom_tiling_sink</td></tr>
  </table>

- AddCustomTemplate

  <table>
  <tr><td rowspan="1" align="center">Operator Type (OpType)</td><td colspan="4" align="center">Add</td></tr>
  </tr>
  <tr><td rowspan="3" align="center">Inputs</td><td align="center">name</td><td align="center">shape</td><td align="center">data type</td><td align="center">format</td></tr>
  <tr><td align="center">x</td><td align="center">8 * 2048</td><td align="center">float</td><td align="center">ND</td></tr>
  <tr><td align="center">y</td><td align="center">8 * 2048</td><td align="center">float</td><td align="center">ND</td></tr>
  </tr>
  </tr>
  <tr><td rowspan="1" align="center">Output</td><td align="center">z</td><td align="center">8 * 2048</td><td align="center">float</td><td align="center">ND</td></tr>
  </tr>
  <tr><td rowspan="1" align="center">Kernel Name</td><td colspan="4" align="center">add_template_custom</td></tr>
  <tr><td rowspan="6" align="center">Template Parameters</td><td colspan="4" align="center">template&lt;typename D_T_X, typename D_T_Y, typename D_T_Z, int TILE_NUM, int IS_SPLIT&gt;</td>
      <tr><td>D_T_X</td><td colspan="1">typename</td><td colspan="2">Data type (float16 or float)</td></tr>
      <tr><td>D_T_Y</td><td colspan="1">typename</td><td colspan="2">Data type (float16 or float)</td></tr>
      <tr><td>D_T_Z</td><td colspan="1">typename</td><td colspan="2">Data type (float16 or float)</td></tr>
      <tr><td>TILE_NUM</td><td colspan="1">int</td><td colspan="2">Tile count</td></tr>
      <tr><td>IS_SPLIT</td><td colspan="1">int</td><td colspan="2">Enable tiling</td></tr>
  </tr>
  </table>

- LeakyRelu

  <table>
  <tr><td rowspan="1" align="center">Operator Type (OpType)</td><td colspan="4" align="center">LeakyRelu</td></tr>
  </tr>
  <tr><td rowspan="3" align="center">Inputs</td><td align="center">name</td><td align="center">shape</td><td align="center">data type</td><td align="center">format</td></tr>
  <tr><td align="center">x</td><td align="center">8 * 200 * 1024</td><td align="center">float</td><td align="center">ND</td></tr>
  <tr><td align="center">negative_slope</td><td align="center">0.0</td><td align="center">float</td><td align="center">ND</td></tr>
  </tr>
  </tr>
  <tr><td rowspan="1" align="center">Output</td><td align="center">y</td><td align="center">8 * 200 * 1024</td><td align="center">float</td><td align="center">ND</td></tr>
  </tr>
  <tr><td rowspan="1" align="center">Kernel Name</td><td colspan="4" align="center">leaky_relu_custom</td></tr>
  </table>

## Implementation

- Add</br>
  - Kernel implementation:</br>
    The Ascend C vector API `Add` operates on `LocalTensor` objects. Copy the inputs to on-chip memory, add them with the API, and copy the result back to external memory.</br>
    Add runs in three stages. `CopyIn` moves input tensors `xGm` and `yGm` from global memory to `xLocal` and `yLocal` in local memory. `Compute` adds the tensors and stores the result in `zLocal`. `CopyOut` copies the result to output tensor `zGm` in global memory.

  - Tiling implementation:</br>
    The `AddCustomTilingData` fields control partitioning for parallel computation. This example uses `totalLength` for the total data size and `tileNum` for the number of tiles per core. The kernel can divide `totalLength` by the number of participating cores to determine each core's share.</br>

- AddCustomTemplate</br>
  This operator behaves like Add and uses the same `CopyIn`, `Compute`, and `CopyOut` pipeline. The tiling implementation comprises a tiling template and TilingData fields:
  - The tiling template has five parameters. `D_T_X`, `D_T_Y`, and `D_T_Z` specify the types of inputs x and y and output z. `TILE_NUM` sets the tile count per core. `IS_SPLIT` enables tiled computation. When `IS_SPLIT` is 0, `TILE_NUM` is ignored. The template parameters replace the traditional TilingKey.

  - TilingData has one field, `totalLength`, for the total amount of data processed across all cores.</br>


- AddCustomTilingSink</br>
  This operator behaves like Add and uses the same three-stage `CopyIn`, `Compute`, and `CopyOut` pipeline. It uses `KERNEL_TASK_TYPE_DEFAULT` to require mixed AIC/AIV execution for device-side tiling. The tiling functions are implemented in `add_custom_tiling_sink_tiling.cpp`, and `DEVICE_IMPL_OP_OPTILING` registers the device-side tiling function.</br>

- LeakyRelu</br>
  - Kernel implementation:</br>
    The Ascend C vector API `LeakyRelu` operates on a `LocalTensor`. Copy the input to on-chip memory, apply the leaky ReLU operation, and copy the result back to external memory.</br>
    LeakyReluCustom runs in three stages. `CopyIn` moves input tensor `xGm` from global memory to `xLocal` in local memory. `Compute` applies LeakyRelu to `xLocal` and stores the result in `yLocal`. `CopyOut` copies the result to output tensor `yGm` in global memory.</br>

  - Tiling implementation:</br>
    `LeakyReluCustomTilingData` contains three fields. `totalLength` and `tileNum` control partitioning as in Add. `negativeSlope` specifies the slope for negative inputs and is passed to the kernel as a computation parameter.</br>


<a id="operatorcompile"></a>
## Build and Run

Build, package, and deploy the custom operator by running these steps from the example root directory.

- Configure environment variables

  Choose the setup command that corresponds to how the CANN development toolkit was installed.
  - CANN installed by root at the default path

    ```bash
    source /usr/local/Ascend/cann/set_env.sh
    ```

  - CANN installed by a non-root user at the default path

    ```bash
    source $HOME/Ascend/cann/set_env.sh
    ```

  - CANN installed at a custom path, `install_path`

    ```bash
    source ${install_path}/cann/set_env.sh
    ```

- Build, package, and deploy the operator

  ```bash
  mkdir -p build && cd build
  cmake .. && make -j binary package
  ./custom_opp_*.run
  ```

  The following output indicates success.

  ```log
  SUCCESS
  ```
