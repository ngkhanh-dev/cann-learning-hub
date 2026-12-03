# *Parallel Computing* Course Syllabus

> This document is the **single-course implementation file** for *Parallel Computing* (Traditional Course Catalog · Parallel and Heterogeneous Computing Track; Discipline Coverage Master Table P1: "Ascend Edition Mainline Course · Benchmarked Against ECE408"); for the overall plan, see [README.md](./README.md) in this directory.
> Integration positioning: **M2 Module Insertion + Lab Integration** — the traditional parallel computing core (parallel fundamentals / parallel algorithms / OpenMP shared memory / MPI message passing) remains intact, while Part 4 serves as the **● Ascend/CANN Integrated Unit** (Chapter 6, tentatively 2 class hours: **CPU–NPU Heterogeneous Computing → NPU Architecture → Ascend C Operator Programming**; hands-on depth is delivered through Labs 3 and 4).
> Overarching narrative: **Paradigm Migration of Parallel Concepts** — data partitioning (PCAM domain decomposition → NPU tiling), communication–computation overlap (MPI non-blocking communication → NPU double-buffered pipelining), and reduction/collective communication (MPI Allreduce → SuperPod collective communication); the three CPU paradigms teach "how to parallelize," while Chapter 6 uses the NPU to teach "how to parallelize AI workloads," forming mirror images of each other.

---

## 1. Basic Course Information

| Item | Content |
|------|---------|
| **Course Title** | Parallel Computing (Ascend Heterogeneous Integrated Edition) |
| **Course Type** | Traditional Course · Undergraduate Computer Science Major Course (3 credits / 42 class hours, tentative) |
| **Class Hours** | 26 lecture hours (tentative) + 16 lab hours (4 labs × 4 hours); four-part structure with labs interleaved by chapter; **Chapter 6 tentatively 2 class hours** (hour reallocation pending final confirmation) |
| **Target Audience** | Upper-division undergraduate students who have completed Data Structures and Principles of Computer Organization |
| **Prerequisites** | C/C++ (pointers / structs / Makefile); Principles of Computer Organization (memory hierarchy / pipelining / CPI); Data Structures and Algorithms (complexity analysis); basic Linux CLI operations |
| **Course Slides** | Chapters 1–5 use existing course slides (Pthreads/OpenMP/MPI aligned with Pacheco's companion materials); Chapter 6 (● integrated unit, tentatively 2 class hours) uses [npu_architecture_and_ascend_c_programming_introduction](../00_atomic_courses/04_ops_programming/01_ascendc/npu_architecture_and_ascend_c_programming_introduction.pptx) (Introduction to NPU Architecture and Ascend C Heterogeneous Programming) |
| **Primary Textbook (Proposed)** | Peter Pacheco, *An Introduction to Parallel Programming* (Pthreads / OpenMP / MPI programming mainline) |
| **Reference Textbooks (Proposed)** | Guoliang Chen, *Parallel Computing: Architecture, Algorithms, Programming* (architecture and algorithms framework); Hennessy & Patterson, *Computer Architecture: A Quantitative Approach* (DLP / GPU / WSC chapters) |
| **Ascend References** | Huawei Ascend Community *CANN Documentation*, *Ascend C Programming Guide*, and AscendCL API Reference (for Chapter 6 and labs; portal: <https://www.hiascend.com/cann/document>) |
| **Practice Platform** | Multicore CPU server / cluster (OpenMP: single-node multicore; MPI: `mpicc` multi-process, single-node multi-node simulation supported); CANNLab cloud development environment (recommended) or local Ascend environment (Atlas A2/A3 series, for Chapter 6 and Labs 3–4); `cann-learning-hub` guided Notebooks; CANNJudge automated grading |
| **Completion Criteria** | Homework & in-class exercises (20%) + 4 Labs (20%) + Capstone Project (20%: **two mandatory components — "Same Workload, Four Paradigms" comparative report + `sigmoid` functional bring-up**, plus three optional bonus tiers for `add_rms_norm`) + Closed-Book Final Exam (40%, including cross-paradigm comprehensive questions) — weights are tentative and finalized prior to term start |

---

## 2. Course Objectives and Content Planning

### 2.1 Three-Dimensional Objectives

| Dimension | Achievement Requirements |
|-----------|--------------------------|
| **Knowledge Objectives** | ① Master parallel architectures and performance models (Flynn's taxonomy / Amdahl's Law / Gustafson's Law / strong & weak scaling / interconnect cost); ② Master the PCAM parallel algorithm design methodology and classic parallel algorithms (reduction / scan / matrix multiplication / sorting); ③ Master shared-memory (Pthreads/OpenMP) and message-passing (MPI) programming models; ④ Master NPU heterogeneous architecture and the Ascend C operator programming model |
| **Skill Objectives** | ① Perform PCAM design for a given problem and quantitatively estimate communication overhead; ② Write correct, efficient parallel programs in OpenMP/MPI and diagnose data races, deadlocks, and false sharing; ③ Develop vector operators in Ascend C and optimize them with tiling and double buffering guided by profiling data; ④ Benchmark, compare, and evaluate trade-offs across paradigms (Serial / OpenMP / MPI / Ascend C) |
| **Literacy Objectives** | Cultivate "Partitioning–Communication–Mapping" parallel thinking; appreciate the paradigm migration of parallel concepts (data partitioning → tiling, communication–computation overlap → double buffering, reduction → collective communication); build rigorous quantitative engineering habits (substantiating every conclusion with speedup, efficiency, and utilization data) |

### 2.2 Graduate Competency Profile

Upon completing this course, students will be able to:

- **Decompose**: Perform domain or functional decomposition on a problem, draw task dependency graphs and communication patterns, and devise mapping strategies;
- **Quantify**: Use Amdahl/Gustafson laws and the α-β model to bound speedup and compute communication volume (including Ring Allreduce derivations);
- **Implement**: Produce runnable implementations across OpenMP, MPI, and Ascend C (including non-blocking communication and tiling);
- **Optimize**: Locate and eliminate data races, deadlocks, and false sharing; use `msprof` to pinpoint NPU bottlenecks and report before/after optimization benchmarks;
- **Compare**: Answer "which paradigm fits this workload and why" — articulating the performance ceilings and trade-offs of shared memory, message passing, and heterogeneous computing.

### 2.3 Course Content Plan (Four Parts)

| Part | Chapters | Lecture Hours | Core Progression | Interleaved Labs |
|------|----------|---------------|------------------|------------------|
| **Part 1: Parallel Computing Fundamentals** | Ch. 1–2 | 8 | Why parallelize → platform taxonomy & programming model overview → performance laws → hardware & interconnects (coherence / NUMA / topology) | — |
| **Part 2: Parallel Algorithms** | Ch. 3 | 6 | Four-step PCAM methodology → communication patterns & cost → reduction / scan / matrix multiplication / sorting → load balancing | — |
| **Part 3: Parallel Programming** | Ch. 4–5 | 10 | Shared memory (Pthreads/OpenMP) → message passing (MPI point-to-point / collective / blocked matrix multiplication) | Lab 1 (Ch. 4), Lab 2 (Ch. 5) |
| **Part 4: Parallel Computing for AI** | Ch. 6 | 2 (tentative) | **● Ascend/CANN Integrated Unit**: CPU–NPU heterogeneous computing → NPU architecture → Ascend C operator programming; synthesis of parallel paradigm migration | Lab 3, Lab 4 (Ch. 6) |

---

## 3. Prerequisites

### 3.1 Knowledge Prerequisites (Mandatory)

| Category | Requirements |
|----------|--------------|
| Programming Languages | C/C++ fundamentals (pointers, structs, function pointers, Makefile; both MPI and OpenMP expose C/Fortran interfaces) |
| Computer Architecture | Principles of Computer Organization: memory hierarchy (registers / Cache / main memory), pipelining, CPI and performance breakdown |
| Algorithms | Data Structures and Algorithms: time complexity analysis, divide-and-conquer (merge sort / quicksort) |
| System Operations | Linux command line (basic SSH, compilation, and job submission) |

### 3.2 Domain Prerequisites (None Mandatory)

- No prior background in AI or Large Language Models (LLMs) is required — Chapter 6 starts from AI workload profiling;
- Students are encouraged to preview [quick_start/cann_basics](../../quick_start/cann_basics/) (`02_what_is_npu`, `03_what_is_cann`, ~30 minutes) before Chapter 6 to build foundational NPU/CANN vocabulary.

### 3.3 Environment Prerequisites

- **CPU Environment (Ch. 4–5 / Labs 1–2)**: Multicore Linux server (`gcc -fopenmp`) or small cluster (`mpicc` / `mpirun`); MPI supports single-node multi-process simulation of multiple nodes, ensuring uninterrupted teaching even with limited cluster resources;
- **NPU Environment (Ch. 6 / Labs 3–4)**: CANNLab cloud development environment (browser-based, recommended) or a local Ascend environment with CANN 8.5.0+ deployed (Atlas A2/A3 series); instructors should test beforehand and pin CANN/driver versions, compute quotas, and access windows;
- **Benchmarking Discipline**: Fix input sizes, warm-up passes, and repeated-measurement protocols across all performance comparisons, retaining raw logs; speedup and efficiency must specify the execution environment (core count / node count / degree of parallelism); report CPU and NPU results separately without direct cross-platform ranking.

---

## 4. Teaching Schedule and Lecture Slides (PPT) (26 Tentative Lecture Hours · 6 Chapters)

| Chapter | Topic | Key Content | Lecture Slides (PPT) |
|---------|-------|-------------|----------------------|
| Chapter 1 | Introduction to Parallel Computing | Why parallelize; Flynn's taxonomy and platform spectrum; programming model overview; performance metrics and Amdahl/Gustafson laws | 4 hours, existing course slides |
| Chapter 2 | Parallel Hardware and Interconnection Networks | Cache coherence and false sharing; NUMA; interconnect topologies and cost models; a glimpse of accelerators | 4 hours, existing course slides |
| Chapter 3 | Parallel Algorithm Design | PCAM methodology; communication patterns and α-β model; reduction / scan / matrix multiplication / sorting; load balancing | 6 hours, existing course slides |
| Chapter 4 | Shared-Memory Parallel Programming | Pthreads threads and synchronization; OpenMP incremental parallelization; data scoping and scheduling; false sharing measurement | 4 hours, existing course slides |
| Chapter 5 | Message-Passing Parallel Programming (MPI) | SPMD and the six core functions; point-to-point / non-blocking; collective communication and Allreduce; data partitioning and virtual topologies; matrix multiplication in practice | 6 hours, existing course slides |
| **Chapter 6** | **Parallel Computing for AI: CPU–NPU Heterogeneous Computing, NPU Architecture, and Ascend C Operator Programming** | **● Ascend/CANN Integrated Unit (tentatively 2 class hours)**: ① CPU–NPU heterogeneous computing (why heterogeneous / Host–Device collaboration); ② NPU architecture (compute / memory / data-movement units; hardware-managed Cache vs. software-managed on-chip memory); ③ Ascend C operator programming (SIMD-primary, SIMT-assisted; tiling) | 2 hours (tentative), [NPU Architecture and Ascend C Programming Introduction PPT](../00_atomic_courses/04_ops_programming/01_ascendc/npu_architecture_and_ascend_c_programming_introduction.pptx) (Part 1 The Compute Question → ①; Part 2 Inside the Chip → ②; Part 3 The Art of Programming → ③) |

> **Key Notes:**
> - Overall teaching goal: Perform PCAM design and quantitative analysis; write and debug OpenMP/MPI/Ascend C programs; support conclusions with performance metrics (speedup / efficiency / utilization);
> - Chapters 1–5 constitute the traditional parallel core (24 hours) using existing course slides (Pthreads/OpenMP/MPI aligned with Pacheco's companion materials); lightweight CANN touchpoints: Chapters 1–3 ○ (NPU examples for performance laws / foreshadowing Chapter 6 / noting that blocking and reduction reappear on NPUs), Chapter 5 ◐ (`Allreduce` ↔ SuperPod collective communication);
> - **Chapter 6 (tentatively 2 class hours)** (● Ascend/CANN Integrated Unit): CPU–NPU heterogeneous computing → NPU architecture → Ascend C operator programming; theoretical slides use [NPU Architecture and Ascend C Programming Introduction PPT](../00_atomic_courses/04_ops_programming/01_ascendc/npu_architecture_and_ascend_c_programming_introduction.pptx); in-class practice is detailed in Section 5.2 and CANNJudge assignments in Section 6.2; hands-on depth such as single-operator API calls and `msprof` tuning is carried by Labs 3 and 4;
> - Paradigm migration runs throughout the course: data partitioning (Ch. 3 → NPU tiling), communication–computation overlap (Ch. 5 non-blocking communication → NPU double buffering), and reduction (MPI `Allreduce` → collective communication) — the three CPU paradigms and the NPU paradigm mirror one another.

---

## 5. Practical Content per Session (16 Lab Hours + `cann-learning-hub` Guided Practice)

> Course practice consists of two components: **four formal course labs** (16 hours across CPU clusters and Ascend environments, graded) and **Chapter 6 in-class guided practice** (`cann-learning-hub` Notebooks paired with lectures). Labs 1–4 form a progressive evidence chain ("same workload, escalating paradigms") that directly supplies material for the capstone project.

### 5.1 Course Lab Overview (Labs 1–4, 16 Class Hours)

| Lab | Hours | Chapter | Content | Paradigm / Platform |
|-----|-------|---------|---------|---------------------|
| Lab 1: Shared-Memory Parallel Programming | 4 | Ch. 4 | OpenMP matrix multiplication parallelization: comparing `static` / `dynamic` / `guided` scheduling; parallel reduction (`reduction` clause); false sharing experiment (reproducing timing degradation) and elimination via cache-line alignment; submit speedup curves and analysis across core counts | OpenMP / Multicore CPU |
| Lab 2: MPI Distributed Parallel Programming | 4 | Ch. 5 | Point-to-point and collective communication exercises (including deadlock reproduction and prevention); MPI matrix multiplication (row/column blocking); non-blocking `Isend`/`Irecv` communication–computation overlap optimization; strong/weak scaling tests and efficiency curves | MPI / CPU Cluster or Single-Node Multi-Process |
| Lab 3: NPU Fundamentals and Ascend Execution Baseline | 4 | Ch. 6 | `cann_basics` Notebook walkthrough (NPU architecture and CANN components) → end-to-end single-operator API invocation (ACL initialization → memory allocation → transfer → execution → synchronization → release, observing Host–Device dataflow) → bring-up of the first custom Ascend C operator (`Add`); document input shapes, data types, error tolerances, and environment versions | Ascend / CANNLab |
| Lab 4: Ascend C Operator Development and Tuning | 4 | Ch. 6 | Implement two vector operator variants (one Tensor API, one C API) → `msprof` profiling (unit utilization / pipeline traces) → tiling and double-buffering optimization → before/after performance comparison; combine with CPU results from Labs 1–2 for cross-paradigm comparison (reported separately, no cross-platform ranking) | Ascend C / Ascend |

### 5.2 Chapter 6 In-Class Practice (Hosted on `cann-learning-hub`, Paired with 2 Class Hours)

> In-class practice is delivered via guided Notebooks on [cann-learning-hub](https://gitcode.com/cann/cann-learning-hub/), paired with the 2 lecture hours; hands-on depth such as single-operator API calls and performance tuning is handled in Labs 3–4 (see Section 5.1); when hardware resources are constrained, substitute analytical walkthroughs and note this explicitly.

| Class Hour | Practice Topic | Practice Content | Practice Path (`cann-learning-hub`) |
|------------|----------------|------------------|-------------------------------------|
| 1 | CPU–NPU Heterogeneous Computing & NPU Architecture | Interactive in-class walkthrough: why NPUs are needed / CPU vs. NPU compute gap / AI Core three engines and multi-level memory hierarchy; post-class CPU vs. NPU matrix multiplication benchmark, read alongside the Lab 1 OpenMP speedup curve | In-class: [quick_start/cann_basics](../../quick_start/cann_basics/) `02_what_is_npu`; Post-class: `04_npu_practice` Problems 1–2 |
| 2 | First Custom Ascend C Operator | End-to-end guided practice on an Add-style vector operator: tiling struct → kernel class → `CopyIn`/`Compute`/`CopyOut` → compile, run, and verify accuracy; advanced: static Tensor vector operator, glimpse of SIMT | Guided: [quick_start/first_custom_operator](../../quick_start/first_custom_operator/); Advanced: [tutorials/ascendc_operator_development_light/02_AscendC_basic](../../tutorials/ascendc_operator_development_light/02_AscendC_basic/) |

### 5.3 Lab Requirements and Constraints

- **Lab 1**: Speedup curves must specify core counts and scheduling policies; false sharing experiments must retain before/after comparison data;
- **Lab 2**: Deadlock reproduction must include root-cause analysis and prevention strategies; communication overlap optimization must report before/after communication time share;
- **Lab 3**: Focus on establishing a reproducible baseline, with key emphasis on separating computation and transfer phases; submit execution logs and a Host–Device dataflow diagram;
- **Lab 4**: Tiling modifications must justify block dimensions under UB capacity constraints; optimization claims must be backed by profiling data (utilization / pipeline traces) and before/after timings rather than theoretical expectations;
- **Universal Discipline**: Fix inputs and measurement conditions, preserve raw logs, and report CPU and NPU results separately without direct cross-platform ranking.

---

## 6. Post-Class Exercises and Assignments

> The assignment system has two tiers: **per-chapter exercises** reinforcing methodology and quantitative analysis (counted toward coursework grades), and the **capstone project** as the final course deliverable — a mandatory "Same Workload, Four Paradigms" comparative report + four-tier CANNJudge operator tasks (mandatory entry-level `sigmoid` + three optional bonus tiers for `add_rms_norm`, aligned with the One-Day Bootcamp capstone design).

### 6.1 Per-Chapter Exercises and Mini-Assignments

| Chapter | Key Exercise / Mini-Assignment Topics |
|---------|---------------------------------------|
| Chapter 1 | Quantitative Amdahl / Gustafson calculations (including an example on "NPU fraction and speedup upper bound in a CPU+NPU heterogeneous system"); Flynn's taxonomy comparison (SIMD vs. SIMT vs. MIMD) |
| Chapter 2 | False sharing scenario analysis (root cause of timing gap and elimination strategy); α-β cost estimation for broadcast / reduction on a given topology |
| Chapter 3 | PCAM design for a given problem (task dependency graph + communication pattern + mapping strategy); Cannon's algorithm communication volume derivation; hand-trace of Blelloch scan |
| Chapter 4 | OpenMP code analysis (identify data races and determine variable scoping); scheduling clause selection essay (workloads suited to `static`/`dynamic`/`guided`) |
| Chapter 5 | MPI code analysis (deadlock diagnosis and refactoring); Ring Allreduce communication volume derivation; communication volume calculation for row/column blocking |
| Chapter 6 | Conceptual distinctions (SIMD vs. SIMT vs. Cube / hardware-managed vs. software-managed memory); tiling data-movement calculation (given UB capacity and data width); **Cross-paradigm essay**: structural comparison of data partitioning, communication–computation overlap, and reduction across CPU paradigms (OpenMP/MPI) and the NPU paradigm (Ascend C) |

### 6.2 Capstone Project

> **CANNJudge operator assignments follow a four-tier progression (aligned with the [One-Day Bootcamp Syllabus](../01_bootcamp/syllabus_one_day_bootcamp.md) capstone)**: `sigmoid` is the **mandatory entry tier** (correctness gate bridging from the Lab 3/4 `Add` walkthrough to the first independently written Ascend C operator); **the `add_rms_norm` capstone operator consists of two stages** — **Stage 1 · Functional Bring-Up** (Task 2, passing CANNJudge) → **Stage 2 · Continuous Performance Optimization** (Task 4, speedup data + optimization path analysis); Task 3 (PyTorch integration) is an independent dimension. The `add_rms_norm` component shares its source with Lecture 4 of *Computer Architecture* and is cross-recognized between the two courses without duplicate effort.

| Assignment | Tier | Content | Assessment Criteria |
|------------|------|---------|---------------------|
| **"Same Workload, Four Paradigms" Comprehensive Report** | **Mandatory** (Course-Specific Tier) | Select a workload (matrix multiplication or an operator-level lab task recommended) and complete four implementations: **Serial → OpenMP → MPI → Ascend C**; provide correctness verification, performance benchmarks (fixed inputs and conditions), and speedup / efficiency / strong-scaling curves for each; conclude by answering "which paradigm should be chosen for this workload and why" (including ceiling and overhead analysis) | Correctness of all four implementations + measurement rigor (environment specification / repeated runs) + quantitative basis for cross-paradigm comparison and trade-off analysis |
| **Task 1 · Vector Operator `sigmoid` Functional Bring-Up** | **Mandatory** (CANNJudge Entry Tier) | Develop the `sigmoid` vector operator to full functional correctness — the first step from "guided `Add`" to "writing an operator independently" | Pass CANNJudge evaluation (correctness gate: multi-shape / multi-dtype / precision compliance) |
| Task 2 · `add_rms_norm` Functional Bring-Up | Optional Bonus | Implement the `add_rms_norm` vector operator (shapes matched to Qwen3-1.7B) using basic APIs or C APIs to full functional correctness; grading link: <https://cannjudge.cn/public/vector/addrmsnormqwen3> | Pass CANNJudge evaluation (correctness) |
| Task 3 · `add_rms_norm` Model Integration | Optional Bonus | Integrate the `add_rms_norm` operator into **PyTorch Qwen3-1.7B** and compare end-to-end inference performance against the baseline model | End-to-end full-model integration runs cleanly, inference outputs are accurate + performance comparison data and analysis |
| Task 4 · `add_rms_norm` Continuous Optimization | Optional Bonus | **Continuously optimize** `add_rms_norm` performance: analyze bottlenecks, list pipeline utilization for each hardware unit on Atlas A2/A3 or Ascend 950 architecture, propose optimizations, and submit optimized benchmark data and operator code | Speedup data + optimization path analysis (profiling evidence + change log) + pipeline utilization comparison |

> Students may complete the capstone via self-study on [CANN-LearningHub](https://gitcode.com/cann/cann-learning-hub/) and CANNJudge (portal: <https://gitcode.com/cann>); the four tiers match the Bootcamp progression (guided practice → `sigmoid` → three `add_rms_norm` tiers). Students with no prior operator development background only need to complete the two mandatory tiers.

---

## 7. Further Reading and References

| Resource | Link | Purpose |
|----------|------|---------|
| Huawei Ascend CANN Documentation | <https://www.hiascend.com/cann/document> | Designated reference for Chapter 6 and Labs 3–4 |
| Ascend C API Implementation & Samples | <https://gitcode.com/cann/asc-devkit> | API source code, API usage examples, operator reference implementations |
| Ascend C Programming Guide | <https://asc.gitcode.com> | Programming model, API usage, and best practices |
| CANN Operator Domain Samples Repository | <https://gitcode.com/cann/cann-samples/tree/master/Samples/> | Domain-specific operator implementation samples (Lab 4 reference) |
| CANN Learning Hub | <https://gitcode.com/cann/cann-learning-hub/> | Full-stack tutorials and Notebook exercises (Chapter 6 in-class practice platform) |
| Textbook: *Ascend C Heterogeneous Parallel Programming* | <https://gitcode.com/HIT1920/AscendCBook> | Heterogeneous parallel programming textbook (Chapter 6 extended reading) |
