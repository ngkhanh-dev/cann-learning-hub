[![Data Structures and Algorithm Design](./images/READMEImage.png)](https://e.huawei.com/cn/talent/learning/#/zone?customizedZoneId=qS4mF6lijbGojmzxSlKlhX4ccow)

------

## Course Overview

This course connects arrays, stacks, queues, priority queues, graphs, linked lists, and sorting with Ascend C operator development. Twelve labs introduce how data structures are organized and accessed in heterogeneous computing and turn those concepts into operators that students can compile, run, and verify.

The first labs cover environment setup, VectorAdd, and data tiling. Parenthesis matching, expression evaluation, and double-buffered pipelines introduce practical uses of stacks, queues, and the producer–consumer model. The middle labs examine reduction operators and priority queues, graph adjacency lists and sparse representations, linked lists and contiguous storage, and sorting for data rearrangement. The final labs cover deployment, load factors and linear probing, tree-structured task queues, bitmap set intersection, and fused mixture-of-experts (MoE) operators. They relate data structure choices to memory access, pipeline scheduling, and operator performance.

## Intended Audience

The course is for learners with some C or C++ and basic data structures who want to develop Ascend C operators through hands-on labs. Before starting, you should:

- Understand one-dimensional arrays, queues, integer division, and half-open intervals that include the lower bound.
- Be able to use the Linux command line, CMake, and Jupyter notebooks.
- Be able to read basic C or C++ code.
- Ascend C custom operator development is introduced during the course.

## Learning Objectives

After completing the course, you will be able to:

1. Explain key properties of arrays, stacks, queues, priority queues, graphs, linked lists, and sorting algorithms, and analyze how those data structures are stored, accessed, and used.
2. Select data layouts and processing methods for specific Ascend workloads.
3. Set up an Ascend C development environment, build a project that calls a kernel directly, compile and run it, and verify the results.
4. Design a tiling scheme based on input size, core count, and tile count. Account for multicore partitioning, 32-byte alignment, Unified Buffer capacity, and coverage of the input data.
5. Organize data transfers and computation with TPipe, TQue, GlobalTensor, and LocalTensor, and overlap transfers with computation using queues and double buffering.
6. Apply stacks, priority queues, adjacency lists, sparse representations, linked structures, and sorting to expression evaluation, reductions, graph representation, and data rearrangement.
7. Validate operators with invalid-input checks, edge cases, and CPU reference results. Diagnose common partitioning, memory access, and scheduling problems.
8. Generate operators, integrate host and kernel code, package and deploy the result, and collect and interpret performance data.
9. Carry an operator project from problem analysis and data structure selection through algorithm design, implementation, testing, and deployment.

## Supported Hardware

| Hardware | Validation status |
| --- | --- |
| Atlas A2 | ✅ Verified |

## Online Lab Environments

- GitCode online notebooks
- CANNLab cloud development environment
  - NPU image template: `cann_9.0.0_py3.11-A2-arm`
  - Instance specification: `1*NPU 910B3 16vCPUs 32GiB`
  - Python kernel: Python 3.11.4

See the [CANNLab Environment Guide](https://gitcode.com/cann/cann-learning-hub/blob/master/docs/CANNLab_env_experience_guide.md) for setup and usage instructions.


## Course Outline

### Chapter 1. Operator Development Fundamentals

| Notebook | Link | Status |
| --- | --- | --- |
| 01.01 Chapter Overview | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/data_structures_compute&scanFilePath=contrib/tutorials/data_structures_compute/01_basic_operations/01.01_chapter_intro.ipynb) | ✅ Published |
| 01.02 One-Step Environment and Project Setup | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/data_structures_compute&scanFilePath=contrib/tutorials/data_structures_compute/01_basic_operations/01.02_environment_and_project.ipynb) | ✅ Published |
| 01.03 VectorAdd Operator Lab | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/data_structures_compute&scanFilePath=contrib/tutorials/data_structures_compute/01_basic_operations/01.03_vector_add_operator.ipynb) | ✅ Published |
| 01.04 Interactive Visualization of Tiling | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/data_structures_compute&scanFilePath=contrib/tutorials/data_structures_compute/01_basic_operations/01.04_tiling_visualization.ipynb) | ✅ Published |
| 01.05 Chapter Exercise: Implementing VectorAdd | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/data_structures_compute&scanFilePath=contrib/tutorials/data_structures_compute/01_basic_operations/01.05_chapter_test.ipynb) | ✅ Published |

### Chapter 2. Parenthesis Matching and Expression Evaluation

| Notebook | Link | Status |
| --- | --- | --- |
| 02.01 Chapter Overview | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/data_structures_compute&scanFilePath=contrib/tutorials/data_structures_compute/02_stack_expr_lab/02.01_chapter_intro.ipynb) | ✅ Published |
| 02.02 Parenthesis Matching and Expression Evaluation Lab | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/data_structures_compute&scanFilePath=contrib/tutorials/data_structures_compute/02_stack_expr_lab/02.02_stack_expr_lab.ipynb) | ✅ Published |
| 02.03 Chapter Exercise and Test | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/data_structures_compute&scanFilePath=contrib/tutorials/data_structures_compute/02_stack_expr_lab/02.03_chapter_test.ipynb) | ✅ Published |

### Chapter 3. Double-Buffered Data Pipelines

| Notebook | Link | Status |
| --- | --- | --- |
| 03.01 Chapter Overview | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/data_structures_compute&scanFilePath=contrib/tutorials/data_structures_compute/03_double_buffer_pipeline/03.01_chapter_intro.ipynb) | ✅ Published |
| 03.02 TQue Fundamentals | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/data_structures_compute&scanFilePath=contrib/tutorials/data_structures_compute/03_double_buffer_pipeline/03.02_queue_basics.ipynb) | ✅ Published |
| 03.03 Double-Buffered VectorAdd | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/data_structures_compute&scanFilePath=contrib/tutorials/data_structures_compute/03_double_buffer_pipeline/03.03_double_buffer_vector_add.ipynb) | ✅ Published |
| 03.04 Chapter Exercise: Implementing Double-Buffered Scheduling | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/data_structures_compute&scanFilePath=contrib/tutorials/data_structures_compute/03_double_buffer_pipeline/03.04_chapter_test.ipynb) | ✅ Published |

### Chapter 4. Reduction Operators and Heap Simulation with a Priority Queue

| Notebook | Link | Status |
| --- | --- | --- |
| 04.01 Chapter Overview | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/data_structures_compute&scanFilePath=contrib/tutorials/data_structures_compute/04_reduce_priority_queue_heap/04.01_chapter_intro.ipynb) | ✅ Published |
| 04.02 Reduction Operator and Priority Queue Lab | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/data_structures_compute&scanFilePath=contrib/tutorials/data_structures_compute/04_reduce_priority_queue_heap/04.02_reduce_lab.ipynb) | ✅ Published |
| 04.03 Chapter Test | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/data_structures_compute&scanFilePath=contrib/tutorials/data_structures_compute/04_reduce_priority_queue_heap/04.03_chapter_test.ipynb) | ✅ Published |

### Chapter 5. Converting Graph Adjacency Lists to CSR Sparse Tensors

| Notebook | Link | Status |
| --- | --- | --- |
| 05.01 Graph Adjacency Lists and Parallel Single-Source Shortest Paths (SSSP) | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/data_structures_compute&scanFilePath=contrib/tutorials/data_structures_compute/05_graph_adj_to_csr_tensor/05.01_chapter_intro.ipynb) | ✅ Published |
| 05.02 Developing a Parallel SSSP Operator with CSR Conversion | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/data_structures_compute&scanFilePath=contrib/tutorials/data_structures_compute/05_graph_adj_to_csr_tensor/05.02_parallel_sssp.ipynb) | ✅ Published |
| 05.03 Chapter Exercise: Converting Adjacency Lists to CSR Sparse Tensors | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/data_structures_compute&scanFilePath=contrib/tutorials/data_structures_compute/05_graph_adj_to_csr_tensor/05.03_chapter_practice.ipynb) | ✅ Published |

### Chapter 6. Memory Access in Linked Lists and Contiguous Arrays

| Notebook | Link | Status |
| --- | --- | --- |
| 06.01 Chapter Overview | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/data_structures_compute&scanFilePath=contrib/tutorials/data_structures_compute/06_linked_list_vs_contiguous_array/06.01_chapter_intro.ipynb) | ✅ Published |
| 06.02 Linked List and Contiguous Array Memory Access Lab | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/data_structures_compute&scanFilePath=contrib/tutorials/data_structures_compute/06_linked_list_vs_contiguous_array/06.02_memory_access_compare.ipynb) | ✅ Published |
| 06.03 Chapter Exercise | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/data_structures_compute&scanFilePath=contrib/tutorials/data_structures_compute/06_linked_list_vs_contiguous_array/06.03_chapter_practice.ipynb) | ✅ Published |

### Chapter 7. Optimizing Fused MoE Operators with Sorting

| Notebook | Link | Status |
| --- | --- | --- |
| 07.01 Chapter Overview | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/data_structures_compute&scanFilePath=contrib/tutorials/data_structures_compute/07_sort_for_moe_fusion/07.01_chapter_intro.ipynb) | ✅ Published |
| 07.02 Sorting-Based MoE Routing Lab | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/data_structures_compute&scanFilePath=contrib/tutorials/data_structures_compute/07_sort_for_moe_fusion/07.02_moe_sort_lab.ipynb) | ✅ Published |
| 07.03 Chapter Test | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/data_structures_compute&scanFilePath=contrib/tutorials/data_structures_compute/07_sort_for_moe_fusion/07.03_chapter_test.ipynb) | ✅ Published |

### Chapter 8. Deployment and Performance Analysis

| Notebook | Link | Status |
| --- | --- | --- |
| 08.01 Chapter Overview | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/data_structures_compute&scanFilePath=contrib/tutorials/data_structures_compute/08_engineering_deployment_and_perf_analysis/08.01_chapter_intro.ipynb) | ✅ Published |
| 08.02 Deploying an Attention Operator | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/data_structures_compute&scanFilePath=contrib/tutorials/data_structures_compute/08_engineering_deployment_and_perf_analysis/08.02_attention_operator_lab.ipynb) | ✅ Published |
| 08.03 Chapter Exercise and Test | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/data_structures_compute&scanFilePath=contrib/tutorials/data_structures_compute/08_engineering_deployment_and_perf_analysis/08.03_chapter_test.ipynb) | ✅ Published |

### Chapter 9. Memory Access Optimization with Load Factors and Linear Probing

| Notebook | Link | Status |
| --- | --- | --- |
| 09.01 Chapter Overview | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/data_structures_compute&scanFilePath=contrib/tutorials/data_structures_compute/09_load_factor_and_linear_probing/09.01_chapter_intro.ipynb) | ✅ Published |
| 09.02 Batched Lookups with Open Addressing | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/data_structures_compute&scanFilePath=contrib/tutorials/data_structures_compute/09_load_factor_and_linear_probing/09.02_open_addressing_lookup.ipynb) | ✅ Published |
| 09.03 Chapter Exercise | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/data_structures_compute&scanFilePath=contrib/tutorials/data_structures_compute/09_load_factor_and_linear_probing/09.03_chapter_practice.ipynb) | ✅ Published |

### Chapter 10. Tree-Structured Task Queues and Pipeline Scheduling

| Notebook | Link | Status |
| --- | --- | --- |
| 10.01 Chapter Overview | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/data_structures_compute&scanFilePath=contrib/tutorials/data_structures_compute/10_tree_queue_pipeline/10.01_chapter_intro.ipynb) | ✅ Published |
| 10.02 Tree-Structured Task Queue and Pipeline Scheduling Lab | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/data_structures_compute&scanFilePath=contrib/tutorials/data_structures_compute/10_tree_queue_pipeline/10.02_tree_queue_lab.ipynb) | ✅ Published |
| 10.03 Chapter Test | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/data_structures_compute&scanFilePath=contrib/tutorials/data_structures_compute/10_tree_queue_pipeline/10.03_chapter_test.ipynb) | ✅ Published |

### Chapter 11. Bitmap Compression and Bandwidth Optimization for Set Intersection

| Notebook | Link | Status |
| --- | --- | --- |
| 11.00 Chapter Overview | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/data_structures_compute&scanFilePath=contrib/tutorials/data_structures_compute/11_bitmap_set_bandwidth/11.00_chapter_intro.ipynb) | ✅ Published |
| 11.01 Designing a Bitmap Set Data Structure | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/data_structures_compute&scanFilePath=contrib/tutorials/data_structures_compute/11_bitmap_set_bandwidth/11.01_bitmap_set_structure.ipynb) | ✅ Published |
| 11.02 Set Intersection Operator and Bandwidth Lab | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/data_structures_compute&scanFilePath=contrib/tutorials/data_structures_compute/11_bitmap_set_bandwidth/11.02_bitmap_and_operator.ipynb) | ✅ Published |
| 11.03 Chapter Exercise: Implementing Bitmap Set Intersection | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/data_structures_compute&scanFilePath=contrib/tutorials/data_structures_compute/11_bitmap_set_bandwidth/11.03_chapter_test.ipynb) | ✅ Published |

### Chapter 12. Fused MoE Operators and Performance Analysis

| Notebook | Link | Status |
| --- | --- | --- |
| 12.01 Chapter Overview | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/data_structures_compute&scanFilePath=contrib/tutorials/data_structures_compute/12_moe_fused/12.01_chapter_intro.ipynb) | ✅ Published |
| 12.02 Fused MoE Router Operator Lab | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/data_structures_compute&scanFilePath=contrib/tutorials/data_structures_compute/12_moe_fused/12.02_moe_router_fused_lab.ipynb) | ✅ Published |
| 12.03 Chapter Exercise and Test | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/data_structures_compute&scanFilePath=contrib/tutorials/data_structures_compute/12_moe_fused/12.03_chapter_test.ipynb) | ✅ Published |
