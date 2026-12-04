[![Practical Compiler Design with CANN](./images/header.png)](https://e.huawei.com/cn/talent/learning/#/zone?customizedZoneId=Z1b0GdpXDAXhEh9nj6BITx5ThRE/)

------

## Course Overview

Compiler design is a core subject in computer science, software engineering, and related disciplines. It explains how high-level programming languages are translated into machine code. Heterogeneous architectures that include AI accelerators such as NPUs introduce new compiler requirements. Developing high-performance operators and making effective use of the hardware are central to deploying AI applications.

This course combines classical compiler theory and practical work on the Huawei Ascend platform. It introduces compilation for the Ascend AI processor and the CANN heterogeneous computing architecture. Using the open-source PyAsc compiler framework, students learn the compilation pipeline, including compiler optimization, the Python frontend, the MLIR-based ASC-IR intermediate representation, and Ascend C code generation. The labs connect classical compiler techniques to AI compiler development.

The course was developed by Yin Chen and his team at Harbin Institute of Technology.

## Intended Audience

Basic compiler theory, Python, and C++ are recommended. The course introduces Ascend C as needed.

- Computer science, software engineering, and related undergraduates, typically in the second semester of their second year or in their third year.
- Developers interested in programming language implementation and how compilers work.
- Developers who want to build the programming and compiler knowledge required for AI processor software stacks or operator libraries.

## Learning Objectives

- Explain compiler structure, the compilation pipeline, and the principles and implementation techniques at each stage.
- Independently design and implement a compiler prototype with a frontend and backend.
- Understand AI compiler architecture and compilation optimizations for heterogeneous computing with Ascend CANN.
- Explain the fundamentals and use cases of Ascend C operator programming.
- Develop the design and implementation skills needed for systems software, AI frameworks, or processor software stacks.

## Supported Hardware

| Hardware | Validation status |
| -- | -- |
| Atlas A2 series | ✅ Verified |
| Atlas A3 series | 🚧 Verification pending |

Verified software version: CANN 9.0.0.

## Verified Online Lab Environments

- GitCode online notebooks
- CANNLab cloud development environment
  - NPU image template: `cann_9.0.0_py3.11-A2-arm`
  - Instance specification: `1*NPU 910B3 16vCPUs 32GiB`
  - Python kernel: Python 3.11.15

See the [CANNLab Environment Guide](https://gitcode.com/cann/cann-learning-hub/blob/master/docs/CANNLab_env_experience_guide.md) for setup and usage instructions.

## Course Outline

### Chapter 1. Compiler Optimization

| Notebook | Link | Status |
| -- | -- | -- |
| 01 Verifying BiSheng Compiler Optimizations | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/pyasc_compiler_development&scanFilePath=contrib/tutorials/pyasc_compiler_development/01_bisheng_compiler_optimization/01_bisheng_compiler_optimization.ipynb) | ✅ Published |

### Chapter 2. PyAsc Python Frontend

| Notebook | Link | Status |
| -- | -- | -- |
| 02 A Simple PyAsc Operator | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/pyasc_compiler_development&scanFilePath=contrib/tutorials/pyasc_compiler_development/02_pyasc_simple_operator/02_pyasc_simple_operator.ipynb) | ✅ Published |
| 03 Python–C Frontend Mapping | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/pyasc_compiler_development&scanFilePath=contrib/tutorials/pyasc_compiler_development/03_python_c_mapping/03_python_c_mapping.ipynb) | ✅ Published |

### Chapter 3. MLIR and Code Generation

| Notebook | Link | Status |
| -- | -- | -- |
| 04 Defining ASC-IR in MLIR | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/pyasc_compiler_development&scanFilePath=contrib/tutorials/pyasc_compiler_development/04_mlir_asc_ir/04_mlir_asc_ir.ipynb) | ✅ Published |
| 05 Generating Ascend C from ASC-IR | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/pyasc_compiler_development&scanFilePath=contrib/tutorials/pyasc_compiler_development/05_ascir_to_ascendc/05_ascir_to_ascendc.ipynb) | ✅ Published |

## References

- [PyAsc repository](https://gitcode.com/cann/pyasc)
- [CANN community](https://gitcode.com/cann/community)
- [PyAsc quickstart](https://gitcode.com/cann/pyasc/blob/master/docs/quick_start.md)
- [PyAsc architecture](https://gitcode.com/cann/pyasc/blob/master/docs/architecture_introduction.md)

## License

The course is licensed under [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0).
