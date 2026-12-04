# Building Custom Operator Packages from Multiple Vendors in Parallel

## 1. Background

As the self-defined operator development scale increases, it is becoming more common for developers to maintain multiple operator packages in a code repository. Different operator may come from different business groups and may need to be delivered independently according to different Vendor. Each Vendor has its own source directory, chip model configuration, reliance parameters and installation package output requirements.

If manual catalogue-by-catalogue compilation is still used, the process can easily become cumbersome:

- Each Vendor repeats the configuration, compiles and wraps the command.

- Multiple installation package output paths are not uniform and follow-up and release costs are high.

- Different Ascend chip models are supported by operator, and manual configurations are prone to error.

- There is a lack of uniformity between sub-engineering scheduling, and the build process needs to be reorganized when Vendor is added.

It is these issues that many Vendor compile in parallel. Its core objective is not to change the manner in which each operator project is achieved internally, but to add a single portal to the outer layer, organizing several independent Vendor projects, triggering, building in parallel and producing separately.

In addition to reducing the operational complexity, there is a direct benefit to many Vendor parallel compilations: when there is no strong reliance between multiple Vendor subengineerings, the top layer can be constructed in parallel to bring the total time from the "Vendor compilations " to "the maximum Vendor compilations with a small scheduling cost". In a typical multiplicity of Vendor scenes, the overall length of compilation is about 40% shorter than the number of line-by-line compilations. Actual benefits are affected by such factors as the number of CPUs, I/Os, reliance on downloads, size of sub-engineering.

In short, it is:

> A top-level entrance is unified scheduling, multiple Vendor projects are independently compiled and eventually generate their respective installation packages.

## 2. Introduction to the programme

Many Vendor parallel compilations can be understood in three layers: top-level construction portals, independent Vendor sub-engineering, and independent output.

![multi_vendor_parallel_compilation_workflow](images/multi_vendor_parallel_compilation_workflow.png)

MultiVendor Customized operator Parallel Compilation Process

The first level is the top-level construction entrance. Top-level engineering is responsible for managing which Vendor sub-engineering, where each sub-engineering is, what Vendor name is used and which Ascend chip models need to be compiled. When the developers execute the compilation command, only the construction needs to be initiated from the top entrance.

The second floor is independent Vendor sub-engineering. Each Vendor sub-engineering retains its own directory structure and CMake logic. It could be flat directory structure, or it could be. `framework`、`op_host`、`op_kernel` These stratification structures. Top level only. scheduling No forced sub-engineering works are carried out.

The third level is independent output. Each Vendor sub-engineering compilation is completed and generates its own intermediate product and `custom_opp_*.run` Install the package. The different Vendor output directories are separated from each other to facilitate follow-up installation, testing, archiving and publication.

This organization is appropriate for the following scenarios:

- Maintain multiple custom operator in one repository.

- Multiple business teams maintain their Vendor operator packages.

- It is hoped that multiple operator packages will be compiled and packaged at once.

- It is hoped that the chip model, the reliance on parameters and the installation of the output catalogue will be managed uniformly.

- It is hoped that the different Vendor products will not affect each other so as to facilitate the identification of problems.

## 3. Core achievement

The key to parallel compilations by many Vendor is that each Vendor sub-engineering is treated as a stand-alone project and the top-level engineering is unified scheduling.

In CMake, you can use `ExternalProject_Add` Make this happen. This part of the logical envelope is set up as a function in the reference project:

```
function(add_parallel_vendor_project target_name source_dir vendor_name compute_units)

```

This function can be understood as "Registration of a Vendor compile task". It receives four main types of information:

| Parameters | Role | Annotations |
| --- | --- | --- |
| target_name | Top Task Name | Could not close temporary folder: %s |
| source_dir | Subengineering Source Directory | Point to the path of the specific operator project |
| vendor_name | Vendor Name | For passing to sub-engineering and for packing |
| compute_units | Chip Model Configuration | Specifies the Ascend Chip model that needs to be compiled |

Take two Vendor projects, for example, the top level CMake can be registered as follows:

```
add_parallel_vendor_project(
    add_custom
    ${CMAKE_CURRENT_SOURCE_DIR}/add_custom
    add_custom
    "${ADD_CUSTOM_ASCEND_COMPUTE_UNIT}"
)

add_parallel_vendor_project(
    leaky_relu_custom
    ${CMAKE_CURRENT_SOURCE_DIR}/leaky_relu_custom
    leaky_relu_custom
    "${LEAKY_RELU_ASCEND_COMPUTE_UNIT}"
)

```

Of which the chip model can be configured uniformly on the top floor:

```
set(ADD_CUSTOM_ASCEND_COMPUTE_UNIT ascend910 ascend310p ascend310b ascend910b ascend950)
set(LEAKY_RELU_ASCEND_COMPUTE_UNIT ascend910b)

```

The advantage of doing so is that each Vendor can keep its own chip-type range, and the top layer can manage these configurations in a unified manner.

## 4. Engineering structure

In order to have a more intuitive understanding of the mechanism, the following works can be considered:

Parallel_ops_package multiVendor parallel compilation reference project:

https://gitcode.com/cann/asc-devkit/tree/master/examples/01_simd_cpp_api/02_features/99_acl_based/00_acl_compilation/parallel_ops_package

The project contains two Vendor sub-engineering projects:

- `add_custom`: Using flat directory organizations, Host, Kernel, Tiling are at the same level.

- `leaky_relu_custom`: use a layered directory tissue that contains `framework`、`op_host`、`op_kernel` Catalogue.

The catalogue is structured as follows:

```
parallel_ops_package
├── CMakeLists.txt
├── add_custom
│   ├── CMakeLists.txt
│   ├── add_custom_host.cpp
│   ├── add_custom_kernel.cpp
│   └── add_custom_tiling.h
├── leaky_relu_custom
│   ├── CMakeLists.txt
│   ├── framework
│   ├── op_host
│   └── op_kernel
└── README.md

```

As can be seen from this structure, multiVendor parallel compilation does not require that all sub-engineerings use exactly the same directory style. Sub-engineering can access the top layer scheduling as long as it can independently compile and package custom operator.

This level of engineering is concerned with “how the source code is organized”. The top-level directory maintains a single entry, the Vendor subdirectories save their own host, Kernel, Tiling, frame fit-out etc. This would have the advantage of maintaining the independence of the Vendor projects and integrating them into the same compilation process through top-level engineering.

## 5. Operational Practice

Under the reference engineering root catalogue, more Vendor parallel compilations can be completed through the following steps.

### 5.1 Configure Environment Variables

Configure the environment variables for the installation path of the package according to the current environment of CANN:

```
source ${install_path}/cann/set_env.sh

```

Of which,`${install_path}` Installs directories for the CANN package. If no path is specified at the time of installation, usually located `/usr/local/Ascend`.

### 5.2 performs compilation and packing

Enter the downloaded reference project directory:

```
cd parallel_ops_package

```

Execute CMake configuration and build:

```
cmake -S . -B build
cmake --build build -j

```

Here. `-j` represents parallel construction. The top layer CMake will perform more than scheduling Vendor subengineering while advancing their respective compilation and packing processes.

### 5.3 Installed operator Packages

Once the compilation is completed, the resulting items can be installed separately `custom_opp_*.run` Package:

```
./build/add_custom/custom_opp_*.run
./build/leaky_relu_custom/custom_opp_*.run

```

After successful implementation, the terminal will display:

```
SUCCESS

```

## 6. Product Output

After the completion of the parallel compilation of many Vendor, different Vendor will be exported to their own separate directories:

| Vendor Project | Output Directory | Output Contents |
| --- | --- | --- |
| add_custom | build/add_custom/ | AddCustom intermediate product and installation package |
| leaky_relu_custom | build/leaky_relu_custom/ | Middle product and installation package for LeakyReluCustom |

This way of isolating the catalogue can lead to clearer project management:

- The compilers do not cover each other.

- The installation path of each Vendor package is fixed to facilitate automated script processing.

- When a Vendor compilation fails, it can be located faster to the corresponding sub-engineering.

- Upon subsequent publication, the file or delivery may be made independently of Vendor.

## 7. Extension

When a Vendor project is needed, no rewriting of the build process is required, but only a new set of configurations is needed in the top layer CMake.

Assuming that the new project directory is:

```
my_op_custom

```

The chip type supported by the project can be defined first:

```
set(MY_OP_ASCEND_COMPUTE_UNIT ascend910b)

```

Then register the new Vendor compiler task:

```
add_parallel_vendor_project(
    my_op_custom
    ${CMAKE_CURRENT_SOURCE_DIR}/my_op_custom
    my_op_custom
    "${MY_OP_ASCEND_COMPUTE_UNIT}"
)

```

Re-execution after completion:

```
cmake -S . -B build
cmake --build build -j

```

The new Vendor project will be involved in parallel with existing projects. With the increase in Vendor, the top level CMake remains a unified portal, and developers do not need to switch multiple directories over and over.

## 8. Use of recommendations

In order to make the parallel processing of Vendor more stable, it is suggested that attention be paid to the following points.

First, to ensure that every Vendor sub-engineering can be compiled independently.

The top CMake is responsible for harmonizing scheduling, but does not fix the source, CMake or dependency problems within the sub-engineering. Before access to the top level works, it should be confirmed that the sub-engineering itself can complete the compilation and packing.

Second, keep Vendor name unique.

`vendor_name` It affects the packing name and the installation path. Several Vendor projects do not recommend the same name, which may result in product cover or problem location difficulties.

Third, the chip model is configured according to the actual product.

The Ascend chip model may differ from one operator to another. In the case of reference projects, for example,`add_custom` Support multiple chip models.`leaky_relu_custom` Configure As `ascend910b`. The actual development should be based on the target product and operator support.

Fourthly, public dependence is managed in a unified manner.

If multiple Vendor sub-engineering relies on the same third party resources, it is recommended that the sub-engineering be configured and passed on to the top floor. In the reference project,`leaky_relu_custom` Used `NLOHMANN_JSON_URL` Parameter, top layer CMake will pass on to counterpart engineering when needed.

## 9. Summary

Multi-Vendor parallel compilation provides a more scalable custom operator (c) The way engineering is organized. It achieves a trigger, parallel construction, separate packaging and independent output through the top CMake unified scheduling multiple independent Vendor subengineering.

This way reduces the risk of duplication of operations, reduces the probability of misconfiguration of parameters and makes the construction product more clearly manageable than by manually compiling it from one directory to another. When several Vendor sub-engineerings can move in parallel, they can also turn the chain waiting into parallel execution, further shortening the overall build waiting time.

The developers can look first. `parallel_ops_package` The project understands the overall process and then applies the same organisational approach to its own multioperator and multiVendor projects.

Core values can be summarized as follows:

> A single portal is constructed with multiple Vendor independent outputs.
