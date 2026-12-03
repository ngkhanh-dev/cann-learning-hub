# Add Operator Sample with Framework-Inserted Pipeline Synchronization (Ascend C)

## Overview

Based on an Ascend C Python project, this sample demonstrates an Add operator implementation where pipeline synchronization is automatically inserted by the Ascend C framework.

## Supported AI Processors
- Ascend 910C
- Ascend 910B

## Sample Implementation

- Sample Specifications

  <table>
  <tr><td rowspan="1" align="center">Operator Type (OpType)</td><td colspan="5" align="center">Add</td></tr>
  </tr>
  <tr><td rowspan="3" align="center">Operator Inputs</td><td align="center">name</td><td align="center">shape</td><td align="center">data type</td><td align="center">format</td></tr>
  <tr><td align="center">x</td><td align="center">\</td><td align="center">float</td><td align="center">ND</td></tr>
  <tr><td align="center">y</td><td align="center">\</td><td align="center">float</td><td align="center">ND</td></tr>
  </tr>
  </tr>
  <tr><td rowspan="1" align="center">Operator Output</td><td align="center">z</td><td align="center">\</td><td align="center">float</td><td align="center">ND</td></tr>
  </table>

- Operator Implementation

  This sample implements an Add operator of shape `[8, 2048]`, where pipeline synchronization during computation is handled by the Ascend C framework.
  - Kernel Implementation

    Execution flow of the Add operator: first transfer the input tensors `x_gm` and `y_gm` from Global Memory to Local Memory and store them in `x_local` and `y_local`; next perform element-wise addition on `x_local` and `y_local` and store the result in `z_local`; finally transfer the output data from `z_local` to the output tensor `z_gm` in Global Memory.

    The Local Memory tensors `x_local`, `y_local`, and `z_local` used during computation are allocated via the `TPipe` `alloc_tensor` interface, released via `free_tensor`, and passed between stages via the `enque`/`deque` interfaces. Throughout this process, the Ascend C framework automatically inserts the corresponding synchronization events without requiring manual `set_flag`/`wait_flag` calls.
  - Tiling Implementation

    This sample operator uses two tiling parameters: `total_length` and `TILE_NUM`. `total_length` denotes the total number of elements to be computed, and `TILE_NUM` denotes the number of data tiles on each core. For example, once `total_length` is passed to the kernel side, dividing it by the number of participating cores yields the workload per core, thereby completing multi-core data partitioning.

## Build and Execution
For environment setup, refer to the [Development Environment and Sample Execution](../../../01.04_environment_and_installation.ipynb) chapter. After configuring the environment, run the following commands from the `cann-learning-hub` repository root to verify functionality.
```
cd tutorials/pyasc_operator_development/01_pyasc_overview/src/tutorials/02_add_framework
python3 add_framework.py -r [RUN_MODE] -v [SOC_VERSION]
```
Script arguments:
- `RUN_MODE`: Compilation and execution mode; supports NPU simulator or NPU on-device execution, corresponding to `[Model/NPU]`.
- `SOC_VERSION`: Ascend AI processor model. If you are unsure of the exact `[SOC_VERSION]`, run `npu-smi info` on the server equipped with the Ascend AI processor and prepend `Ascend` to the `Name` field—for example, if `Name` is `xxxyy`, set `[SOC_VERSION]` to `Ascendxxxyy`.

Example (replace `Ascendxxxyy` with the actual AI processor model):
```
python3 add_framework.py -r Model -v Ascendxxxyy
```
When execution completes and `"Sample add_framework run success."` appears in the console output, the sample has succeeded.

Note: `torch_npu` does not yet support Python 3.12, so this sample cannot run in NPU mode in a Python 3.12 environment.
