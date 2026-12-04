[![Parallel Computing in Practice on Kunpeng and Ascend](./images/readme_cover.png)](https://e.huawei.com/cn/talent/ict-academy/#/ict-courses-detail?courseId=Nyj5J_JYIT2qMx-6Q88ToU0iJPw)

---

# Parallel Computing in Practice on Kunpeng and Ascend

## Course Overview

This engineering course uses Kunpeng CPUs and Ascend AI accelerators to teach parallel computing from single-core execution through multicore and heterogeneous systems. It starts with parallel hardware and software architecture and the memory hierarchy, then covers ARM NEON SIMD, Pthreads multithreading, OpenMP shared-memory programming, custom Ascend C operators, and heterogeneous application development with AscendCL. The final lab deploys and tunes an object detection model end to end.

The full course is 48 hours, with 26 hours of theory and 22 hours of labs. This repository provides the lab component for Chapters 2–7, comprising **41 Jupyter notebooks** with an estimated completion time of 24–32 hours. Each experiment starts with a baseline, changes one factor, compares measurements, and analyzes the cause of the difference. Verify correctness first, then connect performance changes to a specific hardware mechanism or code change.

## Intended Audience and Prerequisites

The course is for second-year and later students in computer science, AI, software engineering, and related fields, and for developers interested in parallel or heterogeneous computing.

You should know basic C or C++, computer organization, operating systems, and program debugging. The course introduces SIMD, multithreading, and Ascend development as needed. Follow the chapter order below and consult each chapter README for specific requirements.

## Learning Objectives

After completing the course, you will be able to:

- Use the Roofline model and performance metrics to quantify bottlenecks and measure characteristics of the memory hierarchy.
- Vectorize with NEON intrinsics and use register blocking, cache blocking, and memory packing to optimize single-core performance.
- Use Pthreads for task decomposition, synchronization, and thread pools. Diagnose data races, deadlocks, and false sharing.
- Parallelize loops and tasks with OpenMP, implement reductions, balance work through scheduling, and eliminate loop-carried dependencies.
- Develop and tune custom vector, reduction, fused, and matrix operators with Ascend C.
- Use AscendCL to manage resources, transfer data, pipeline work across streams, and measure device-side performance.
- Use ATC and AscendCL to deploy and profile a deep learning model from weight export through edge inference.

## Supported Hardware and Software

| Component | Requirement |
| -------------- | -------------------------------------------------------- |
| CPU labs (Chapters 2–5) | Physical multicore AArch64 hardware with NEON support, such as Kunpeng |
| NPU labs (Chapters 6–7) | Atlas A2 or A3 training and inference products |
| CANN version | 9.0.0 or later |
| Compilers | CPU: GCC with OpenMP support. Ascend C: `bisheng`. AscendCL: `g++`. |
| Python         | 3.11                                                     |

## Verified Online Lab Environments
| Lab environment | Image template / Version | Python kernel | Notes |
| --- | --- | --- | --- |
| cann-learning-hub online notebooks | `cann_9.0.0_py3.11-A2-arm` | Python 3.11.15 | Open the notebooks from the links in the chapter tables. |
| CANNLab cloud development environment | `cann_9.0.0_py3.11-A2-arm` | Python 3.11.4 | Follow the [CANNLab Environment Guide](https://gitcode.com/cann/cann-learning-hub/blob/master/docs/CANNLab_env_experience_guide.md) to create an environment and run the notebooks. |

> **Local use**. Install CANN using the [CANN Installation Guide](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/600alpha003/softwareinstall/instg/atlasdeploy_03_0001.html) for your version.
## Course Outline

### Chapter 2. Parallel Hardware and Software Architecture

| Notebook | Link | Status |
| --- | --- | --- |
| 02.01 Lab Project: Measuring the Memory Hierarchy and Optimizing Memory Access | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/parallel_computing_practices_on_kunpeng_ascend&scanFilePath=contrib/tutorials/parallel_computing_practices_on_kunpeng_ascend/02_arch/02.01_arch_perf.ipynb) | ✅ Published |

### Chapter 3. ARM NEON SIMD Programming

| Notebook | Link | Status |
| --- | --- | --- |
| 03.01 AXPY: Scaled Vector Addition | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/parallel_computing_practices_on_kunpeng_ascend&scanFilePath=contrib/tutorials/parallel_computing_practices_on_kunpeng_ascend/03_simd/03.01_axpy.ipynb) | ✅ Published |
| 03.02 GEMV: Matrix–Vector Multiplication | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/parallel_computing_practices_on_kunpeng_ascend&scanFilePath=contrib/tutorials/parallel_computing_practices_on_kunpeng_ascend/03_simd/03.02_gemv.ipynb) | ✅ Published |
| 03.03 RGB-to-BGR Channel Reordering | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/parallel_computing_practices_on_kunpeng_ascend&scanFilePath=contrib/tutorials/parallel_computing_practices_on_kunpeng_ascend/03_simd/03.03_rgb2bgr.ipynb) | ✅ Published |
| 03.04 Gray World White Balance | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/parallel_computing_practices_on_kunpeng_ascend&scanFilePath=contrib/tutorials/parallel_computing_practices_on_kunpeng_ascend/03_simd/03.04_whitebalance.ipynb) | ✅ Published |
| 03.05 RGB-to-Grayscale Conversion | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/parallel_computing_practices_on_kunpeng_ascend&scanFilePath=contrib/tutorials/parallel_computing_practices_on_kunpeng_ascend/03_simd/03.05_rgb2gray.ipynb) | ✅ Published |
| 03.06 YUV420-to-RGB Conversion | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/parallel_computing_practices_on_kunpeng_ascend&scanFilePath=contrib/tutorials/parallel_computing_practices_on_kunpeng_ascend/03_simd/03.06_yuv2rgb.ipynb) | ✅ Published |
| 03.07 Lab Project: General Matrix Multiplication (GEMM) | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/parallel_computing_practices_on_kunpeng_ascend&scanFilePath=contrib/tutorials/parallel_computing_practices_on_kunpeng_ascend/03_simd/03.07_gemm.ipynb) | ✅ Published |

### Chapter 4. Pthreads Multithreading

| Notebook | Link | Status |
| --- | --- | --- |
| 04.01 Hello World: Fork–Join and Nondeterminism | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/parallel_computing_practices_on_kunpeng_ascend&scanFilePath=contrib/tutorials/parallel_computing_practices_on_kunpeng_ascend/04_pthread/04.01_helloworld.ipynb) | ✅ Published |
| 04.02 Matrix–Vector Multiplication: Data Decomposition and Thread Arguments | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/parallel_computing_practices_on_kunpeng_ascend&scanFilePath=contrib/tutorials/parallel_computing_practices_on_kunpeng_ascend/04_pthread/04.02_gemv.ipynb) | ✅ Published |
| 04.03 Estimating π: Data Races and Lock Granularity | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/parallel_computing_practices_on_kunpeng_ascend&scanFilePath=contrib/tutorials/parallel_computing_practices_on_kunpeng_ascend/04_pthread/04.03_pi.ipynb) | ✅ Published |
| 04.04 Dining Philosophers: Deadlock, Livelock, and Resource Ordering | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/parallel_computing_practices_on_kunpeng_ascend&scanFilePath=contrib/tutorials/parallel_computing_practices_on_kunpeng_ascend/04_pthread/04.04_philosophers.ipynb) | ✅ Published |
| 04.05 Message Passing: Four Synchronization Strategies | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/parallel_computing_practices_on_kunpeng_ascend&scanFilePath=contrib/tutorials/parallel_computing_practices_on_kunpeng_ascend/04_pthread/04.05_sendmsg.ipynb) | ✅ Published |
| 04.06 Producer–Consumer: Four Bounded Buffer Implementations | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/parallel_computing_practices_on_kunpeng_ascend&scanFilePath=contrib/tutorials/parallel_computing_practices_on_kunpeng_ascend/04_pthread/04.06_prodcons.ipynb) | ✅ Published |
| 04.07 Vector Normalization and Barriers | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/parallel_computing_practices_on_kunpeng_ascend&scanFilePath=contrib/tutorials/parallel_computing_practices_on_kunpeng_ascend/04_pthread/04.07_normalize.ipynb) | ✅ Published |
| 04.08 Concurrent Linked Lists: Locking for Read-Heavy Workloads | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/parallel_computing_practices_on_kunpeng_ascend&scanFilePath=contrib/tutorials/parallel_computing_practices_on_kunpeng_ascend/04_pthread/04.08_linkedlist.ipynb) | ✅ Published |
| 04.09 False Sharing in Correct Multithreaded Programs | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/parallel_computing_practices_on_kunpeng_ascend&scanFilePath=contrib/tutorials/parallel_computing_practices_on_kunpeng_ascend/04_pthread/04.09_falsesharing.ipynb) | ✅ Published |
| 04.10 Lab Project: A Pthreads Thread Pool and Its Applications | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/parallel_computing_practices_on_kunpeng_ascend&scanFilePath=contrib/tutorials/parallel_computing_practices_on_kunpeng_ascend/04_pthread/04.10_threadpool.ipynb) | ✅ Published |

### Chapter 5. OpenMP Shared-Memory Programming

| Notebook | Link | Status |
| --- | --- | --- |
| 05.01 Hello World and the Fork–Join Model | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/parallel_computing_practices_on_kunpeng_ascend&scanFilePath=contrib/tutorials/parallel_computing_practices_on_kunpeng_ascend/05_openmp/05.01_hello.ipynb) | ✅ Published |
| 05.02 Trapezoidal Integration | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/parallel_computing_practices_on_kunpeng_ascend&scanFilePath=contrib/tutorials/parallel_computing_practices_on_kunpeng_ascend/05_openmp/05.02_trapezoid.ipynb) | ✅ Published |
| 05.03 Fibonacci Numbers and the Leibniz Series | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/parallel_computing_practices_on_kunpeng_ascend&scanFilePath=contrib/tutorials/parallel_computing_practices_on_kunpeng_ascend/05_openmp/05.03_dependency.ipynb) | ✅ Published |
| 05.04 Triangular Workloads: Loop Scheduling and Load Balancing | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/parallel_computing_practices_on_kunpeng_ascend&scanFilePath=contrib/tutorials/parallel_computing_practices_on_kunpeng_ascend/05_openmp/05.04_schedule.ipynb) | ✅ Published |
| 05.05 Odd–Even Transposition Sort | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/parallel_computing_practices_on_kunpeng_ascend&scanFilePath=contrib/tutorials/parallel_computing_practices_on_kunpeng_ascend/05_openmp/05.05_oddeven_sort.ipynb) | ✅ Published |
| 05.06 Histogram Computation | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/parallel_computing_practices_on_kunpeng_ascend&scanFilePath=contrib/tutorials/parallel_computing_practices_on_kunpeng_ascend/05_openmp/05.06_histogram.ipynb) | ✅ Published |
| 05.07 Matrix–Vector Multiplication with Nested Loop Parallelism and SIMD | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/parallel_computing_practices_on_kunpeng_ascend&scanFilePath=contrib/tutorials/parallel_computing_practices_on_kunpeng_ascend/05_openmp/05.07_gemv_simd.ipynb) | ✅ Published |
| 05.08 Recursive Merge Sort with OpenMP Tasks | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/parallel_computing_practices_on_kunpeng_ascend&scanFilePath=contrib/tutorials/parallel_computing_practices_on_kunpeng_ascend/05_openmp/05.08_task_mergesort.ipynb) | ✅ Published |
| 05.09 Lab Project: Optimizing GEMM with OpenMP and NEON | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/parallel_computing_practices_on_kunpeng_ascend&scanFilePath=contrib/tutorials/parallel_computing_practices_on_kunpeng_ascend/05_openmp/05.09_omp_gemm.ipynb) | ✅ Published |

### Chapter 6. Ascend C Operator Development

| Notebook | Link | Status |
| --- | --- | --- |
| 06.01 Ascend C Hello World | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/parallel_computing_practices_on_kunpeng_ascend&scanFilePath=contrib/tutorials/parallel_computing_practices_on_kunpeng_ascend/06_ascendc/06.01_hello_world.ipynb) | ✅ Published |
| 06.02 Add: Vector Addition | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/parallel_computing_practices_on_kunpeng_ascend&scanFilePath=contrib/tutorials/parallel_computing_practices_on_kunpeng_ascend/06_ascendc/06.02_vector_add.ipynb) | ✅ Published |
| 06.03 ReduceSum: Reduction Operator | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/parallel_computing_practices_on_kunpeng_ascend&scanFilePath=contrib/tutorials/parallel_computing_practices_on_kunpeng_ascend/06_ascendc/06.03_reduce_sum.ipynb) | ✅ Published |
| 06.04 Sigmoid Activation | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/parallel_computing_practices_on_kunpeng_ascend&scanFilePath=contrib/tutorials/parallel_computing_practices_on_kunpeng_ascend/06_ascendc/06.04_sigmoid.ipynb) | ✅ Published |
| 06.05 Fused Operators | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/parallel_computing_practices_on_kunpeng_ascend&scanFilePath=contrib/tutorials/parallel_computing_practices_on_kunpeng_ascend/06_ascendc/06.05_fusion.ipynb) | ✅ Published |
| 06.06 MatMul: Matrix Multiplication | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/parallel_computing_practices_on_kunpeng_ascend&scanFilePath=contrib/tutorials/parallel_computing_practices_on_kunpeng_ascend/06_ascendc/06.06_matmul.ipynb) | ✅ Published |
| 06.07 Softmax | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/parallel_computing_practices_on_kunpeng_ascend&scanFilePath=contrib/tutorials/parallel_computing_practices_on_kunpeng_ascend/06_ascendc/06.07_softmax.ipynb) | ✅ Published |

### Chapter 7. AscendCL Application Development

<table>
  <thead>
    <tr>
      <th>Notebook</th>
      <th>Status</th>
      <th>Online Lab</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>07.01 Application Framework and Runtime Resources</td>
      <td>✅ Published</td>
      <td rowspan="7">
        Run in CANNLab (
        <a href="https://gitcode.com/cann/cann-learning-hub/blob/master/docs/CANNLab_env_experience_guide.md">
          CANNLab setup guide
        </a>
        ）
      </td>
    </tr>
    <tr>
      <td>07.02 Host and Device Memory and Data Transfers</td>
      <td>✅ Published</td>
    </tr>
    <tr>
      <td>07.03 Streams and Task-Level Parallelism</td>
      <td>✅ Published</td>
    </tr>
    <tr>
      <td>07.04 Synchronization and Performance Measurement</td>
      <td>✅ Published</td>
    </tr>
    <tr>
      <td>07.05 Single-Operator Calls with the Two-Phase aclnn API</td>
      <td>✅ Published</td>
    </tr>
    <tr>
      <td>07.06 Model Inference from ATC to aclmdl</td>
      <td>✅ Published</td>
    </tr>
    <tr>
      <td>07.07 Lab Project: Deploying Object Detection Inference</td>
      <td>✅ Published</td>
    </tr>
  </tbody>
</table>

> Chapter 1, Introduction to Parallel Computing, covers concepts and levels of parallelism, Amdahl's and Gustafson's laws, the Roofline model, and the PCAM methodology. It is theory-only, so the lab repository starts at `02_`.

Each chapter ends with a **lab project** that combines its techniques: memory hierarchy measurements in Chapter 2, stepwise GEMM optimization in Chapter 3, a thread pool in Chapter 4, GEMM with OpenMP and NEON in Chapter 5, Softmax in Chapter 6, and end-to-end object detection deployment in Chapter 7.

## Directory Structure

```
parallel_computing_practices_on_kunpeng_ascend/
├── README.md                 # Course overview
├── 02_arch/                  # Chapter 2: Parallel hardware and software architecture
│   ├── README.md
│   ├── 02.01_arch_perf.ipynb
│   └── answer/               # Reference implementations for extension exercises
├── 03_simd/                  # Chapter 3: ARM NEON SIMD programming
├── 04_pthread/               # Chapter 4: Pthreads multithreading
├── 05_openmp/                # Chapter 5: OpenMP shared-memory programming
├── 06_ascendc/               # Chapter 6: Ascend C operator development
└── 07_ascendcl/              # Chapter 7: AscendCL application development
```

- The notebooks contain the lab source code in `%%writefile` cells that generate project files as you work.
- The `answer/` directories provide reference implementations for **extension exercises**. Attempt the main exercises independently before checking solutions.

## Study Guidelines

1. **Follow the chapter order**. Chapters 3–5 use GEMM as a running optimization example. The Chapter 5 project builds on the NEON implementation from Chapter 3. In Chapters 6 and 7, each lab builds on the compilation and execution workflow of the preceding lab.
2. **Use physical hardware**. Most conclusions depend on measured cache, multicore, and NPU behavior, which simulators may fail to reproduce.
3. **Verify correctness before assessing performance**. Pass the correctness checks in each lab before interpreting the benchmarks.
4. **Compare trends across versions**. Execution times vary with the hardware, compiler version, and system load. Study the relative changes and what caused them.

## Course Author

Chang Kong (School of Artificial Intelligence, Shenzhen Polytechnic University)
