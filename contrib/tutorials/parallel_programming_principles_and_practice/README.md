[![Parallel Programming Principles and Practice on Ascend](./images/readme_cover.png)](https://e.huawei.com/cn/talent/learning/#/zone?customizedZoneId=CGuWmOTPyk8D6pEvQS7esX9GJCg)

---

# Parallel Programming Principles and Practice on Ascend

## Course Overview

This course teaches parallel programming on the Chinese-developed Ascend platform using the BiSheng compiler toolchain, OpenMP, MPI, AscendCL, Ascend C, and HCCL. It also covers debugging and optimization of CANN applications and deploying cluster jobs. The course contains 10 labs over 22 class hours, numbered 3.1–5.3 in the original curriculum.

## Intended Audience

The course is intended for learners with basic C, C++, or Python who want to study parallel programming, Ascend operator calls, and CANN application development. Follow the sequence below and consult each chapter README for prerequisites.

## Learning Objectives

After completing the course, you will be able to:

- Build a basic host project with the BiSheng compiler.
- Explain the parallel execution and communication models of OpenMP, MPI, and HCCL.
- Call Ascend operators from C, C++, and Python, and develop operators in Ascend C.
- Diagnose program errors and identify application bottlenecks with CANN tools.
- Build and deploy CANN and HPC applications, run jobs, and manage results.

## Supported Hardware and Software

| Item | Requirement |
|---|---|
| Verified hardware | Atlas A3 (Ascend910_9362 SoC) |
| CANN version | 9.0.0 |
| Python | 3.11 |
| Multi-device requirements | HCCL multi-device labs require at least two NPUs. A single NPU supports the `world1` track. |

## Verified Online Lab Environment

| Lab environment | Image template / Version | Python kernel | Notes |
|---|---|---|---|
| CANNLab cloud development environment | `cann_9.0.0-py3.11-A3-arm-20260829` | Python 3.11.4 (CANN) | Follow the environment instructions in the chapter README. |

See the [CANNLab Environment Guide](../../../docs/CANNLab_env_experience_guide.md) for setup instructions.

## Course Outline

| Order | Original lab number | Lab | Class hours | Chapter |
|---|---|---|---:|---|
| 01 | 3.1 | Installing the BiSheng Compiler | 2 | [01_bisheng_toolchain](./01_bisheng_toolchain/) |
| 02 | 3.2 | OpenMP Programming | 2 | [02_openmp_programming](./02_openmp_programming/) |
| 03 | 3.3 | MPI Programming | 2 | [03_mpi_programming](./03_mpi_programming/) |
| 04 | 4.1 | Calling ACL Operator Libraries from C or C++ | 2 | [04_acl_cpp_operator_calls](./04_acl_cpp_operator_calls/) |
| 05 | 4.2 | Calling ACL Operator Libraries from Python | 2 | [05_acl_python_operator_calls](./05_acl_python_operator_calls/) |
| 06 | 4.3 | Operator Development (SpMV and RoPE) | 4 | [06_ascendc_operator_development](./06_ascendc_operator_development/) |
| 07 | 4.4 | HCCL Programming | 2 | [07_hccl_programming](./07_hccl_programming/) |
| 08 | 5.1 | Debugging CANN Programs | 2 | [08_cann_debugging_tools](./08_cann_debugging_tools/) |
| 09 | 5.2 | Tuning CANN Applications (Dis-GMRES and MuduoXinyu) | 2 | [09_cann_application_tuning](./09_cann_application_tuning/) |
| 10 | 5.3 | Deploying and Managing Cluster Jobs (Xyce) | 2 | [10_cluster_job_deployment](./10_cluster_job_deployment/) |

> Labs 4.3 and 5.2 each have one entry point and assessment. Consult the chapter READMEs for their internal learning paths.

The OpenMP, MPI, Ascend C, GMRES, and Xyce chapters share CSR data and CPU reference implementations in `common/sparse`. Each chapter has its own lab entry point.

## Authors

Weixing Ji, Jianhua Gao, Yizhuo Wang, Yixue Yang, and Junlin Fu
