[![Data Structures for High-Performance Computing](./images/READMEImage.png)](https://e.huawei.com/cn/talent/learning/#/zone?customizedZoneId=qS4mF6lijbGojmzxSlKlhX4ccow)

------

## Course Overview

Growing demand for high-performance computing and AI has broadened the scope of data structures education beyond serial CPU implementations. This course uses the Huawei Ascend platform and CANN to teach data structures for high-performance computing through modular labs. The labs cover parallel and distributed computing and operator development, each with runnable Ascend C code. Students can pair the labs with the corresponding Huawei ICT Academy course to study the material in more depth. The labs build skills in designing, implementing, debugging, and optimizing operators for Ascend NPUs, from data structures and algorithm design through performance evaluation.

## Intended Audience

Basic C or C++ and data structures are recommended. The course introduces Ascend C as needed.

- Learners interested in parallel or distributed computing or operator development who want to study data structures and parallel algorithms.
- Learners who want to extend their data structures knowledge to data layout, storage, and parallel algorithm implementation in high-performance computing.
- Learners interested in Huawei Ascend and Ascend C operator development.

## Learning Objectives

- Explain data structure design principles for high-performance computing.
- Apply basic methods for designing and implementing parallel algorithms.
- Develop operators for the Huawei Ascend platform.

## Supported Hardware

| Hardware | Validation status |
| -- | -- |
| Atlas A2 series | ✅ Verified |

Verified software version: CANN 9.0.0.

## Verified Online Lab Environments

- GitCode online notebooks
- CANNLab cloud development environment
  - NPU image template: `cann_9.0.0_py3.11-A2-arm`
  - Instance specification: `1*NPU 910B3 16vCPUs 32GiB`
  - Python kernel: Python 3.11.15

See the [CANNLab Environment Guide](https://gitcode.com/cann/cann-learning-hub/blob/master/docs/CANNLab_env_experience_guide.md) for setup and usage instructions.

## Course Outline

### Chapter 1. High-Performance Computing Fundamentals

| Notebook | Link | Status |
| --- | --- | --- |
| 01.00 Implementing Sum Operators for Different Storage Layouts (Walkthrough) | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/data_structure_for_hpc&scanFilePath=contrib/tutorials/data_structure_for_hpc/01_base/01.00_intra_storage_sum.ipynb) | ✅ Published |
| 01.00 Implementing Sum Operators for Different Storage Layouts (Hands-On Lab) | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/data_structure_for_hpc&scanFilePath=contrib/tutorials/data_structure_for_hpc/01_base/01.00_intra_storage_sum_practice.ipynb) | ✅ Published |
| 01.01 Vector ReLU Operator with Static Tensors | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/data_structure_for_hpc&scanFilePath=contrib/tutorials/data_structure_for_hpc/01_base/01_01_extra_ascendc_static_tensor_relu_vector.ipynb) | ✅ Published |

### Chapter 2. Parallel Computing

| Notebook | Link | Status |
| --- | --- | --- |
| 02.00 Parallel Prefix Sum with a Balanced Binary Tree | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/data_structure_for_hpc&scanFilePath=contrib/tutorials/data_structure_for_hpc/02_parallel_computing/02.00_intra_prefix_sum_balanced_tree.ipynb) | ✅ Published |
| 02.01 Network Fault Diagnosis with Parallel Breadth-First Search (Walkthrough) | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/data_structure_for_hpc&scanFilePath=contrib/tutorials/data_structure_for_hpc/02_parallel_computing/02.01_extra_ascendc_parallel_bfs_diagnosis.ipynb) | ✅ Published |
| 02.01 Network Fault Diagnosis with Parallel Breadth-First Search (Hands-On Lab) | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/data_structure_for_hpc&scanFilePath=contrib/tutorials/data_structure_for_hpc/02_parallel_computing/02.01_extra_ascendc_parallel_bfs_diagnosis_practice.ipynb) | ✅ Published |
| 02.02 Tiling for Matrix Multiplication | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/data_structure_for_hpc&scanFilePath=contrib/tutorials/data_structure_for_hpc/02_parallel_computing/02.02_extra_ascendc_static_tensor_matmul.ipynb) | ✅ Published |
| 02.03 Sparse Matrix Storage Formats and Tiled Computation | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/data_structure_for_hpc&scanFilePath=contrib/tutorials/data_structure_for_hpc/02_parallel_computing/02.03_extra_spmv_storage_format.ipynb) | ✅ Published |

### Chapter 3. Distributed Computing

| Notebook | Link | Status |
| --- | --- | --- |
| 03.01 Distributed Word Frequency Counting with HCCL | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/data_structure_for_hpc&scanFilePath=contrib/tutorials/data_structure_for_hpc/03_distributed_computing/03.01_inclass_hccl_string_statistics.ipynb) | ✅ Published |
| 03.02 Simulating a Distributed Hash Table with a Consistent Hash Ring | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/data_structure_for_hpc&scanFilePath=contrib/tutorials/data_structure_for_hpc/03_distributed_computing/03.02_extra_consistent_hash_table.ipynb) | ✅ Published |
| 03.03 Dynamic Updates and Local Data Migration in a Distributed B+ Tree | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/data_structure_for_hpc&scanFilePath=contrib/tutorials/data_structure_for_hpc/03_distributed_computing/03.03_extra_distributed_bplus_tree.ipynb) | ✅ Published |
| 03.04 HCCL-Based CSR Graph Partitioning | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/data_structure_for_hpc&scanFilePath=contrib/tutorials/data_structure_for_hpc/03_distributed_computing/03.04_extra_hccl_csr_graph_partition.ipynb) | ✅ Published |

### Chapter 4. Operator Development

| Notebook | Link | Status |
| --- | --- | --- |
| 04.00 Softmax Operator Optimization with CANN | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/data_structure_for_hpc&scanFilePath=contrib/tutorials/data_structure_for_hpc/04_operator_development/04_00_extra_ascendc_cann_softmax.ipynb) | ✅ Published |
| 04.01 Low-Precision Matrix Multiplication Optimization | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/data_structure_for_hpc&scanFilePath=contrib/tutorials/data_structure_for_hpc/04_operator_development/04.01_extra_low_precision_gemm.ipynb) | ✅ Published |
| 04.02 Implementing and Optimizing the Forward Pass of a Convolutional Classification Head | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/data_structure_for_hpc&scanFilePath=contrib/tutorials/data_structure_for_hpc/04_operator_development/04.02_extra_ascendc_static_tensor_conv_head_kernel_event.ipynb) | ✅ Published |
| 04.03 Vector RMSNorm Implementation and Pipeline Optimization | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/data_structure_for_hpc&scanFilePath=contrib/tutorials/data_structure_for_hpc/04_operator_development/04.03_extra_ascendc_tensor_rmsnorm.ipynb) | ✅ Published |
