# Traditional Course · *AI Chip Technology*: Course Syllabus

> This document is the **single-course implementation syllabus** for *AI Chip Technology* (Traditional Course Catalog · Course 12, East China Normal University); see [README.md](./README.md) in this directory for the master plan.
> Course Positioning: **Traditional Neural Networks & AI Chip Design Course + Ascend Commercial Case Insertion** — Part 1 preserves the core AI chip design theory intact (each chapter concludes with an Ascend ◐ comparative case), Part 2 delivers a 3-class-hour ● core lecture on "Modern AI Chip Architecture: Ascend Da Vinci Dissection", and after-class **CANN-Lab dual-mode labs** (on-board benchmarking + simulation dissection) ground every architectural concept taught in class onto measured hardware pipelines.
> Adoption Cost: Part 2 lecture slides are **ready to use** — [*The Source of Computing Power: AI Workloads, Ascend Architecture, and Ascend C Programming*](../00_atomic_courses/04_ops_programming/05_npu_architecture/source_of_computing_power_ai_workloads_ascend_architecture_and_ascend_c_programming.pptx) (107 slides covering Ascend architecture and Ascend C programming in full; see Section 4.2 for slide-range mapping); lab code reuses ready-made high-performance Matmul samples from the `asc-devkit` repository, enabling students to start out of the box from scratch.

---

## 1. Course Overview

| Item | Details |
|------|------|
| **Course Title** | AI Chip Technology |
| **Course Type** | Traditional Course · Major Elective (School of Integrated Circuits / Microelectronics) |
| **Credit Hours** | **48 credit hours** (16 weeks × 3 credit hours): Part 1: 39 credit hours (Weeks 1–13, traditional neural networks & AI chip design core) + Part 2: 3 credit hours (Week 14, Ascend architecture core lecture ●) + Part 3: 6 credit hours (Weeks 15–16, CANN-Lab guidance, presentations, and wrap-up) + 4–6 extracurricular lab hours (counted toward the capstone assignment) |
| **Target Audience** | Primarily junior undergraduates in Integrated Circuits; **proficient in C, less familiar with C++/Python** (labs are tailored accordingly; see Section 5 "Student Background Adaptation") |
| **Prerequisites** | Digital Circuits, Computer Organization, C Programming; basic linear algebra (matrix multiplication) |
| **Lecture Materials** | Part 1 retains existing AI chip design slides; Part 2 uses [*The Source of Computing Power: AI Workloads, Ascend Architecture, and Ascend C Programming*](../00_atomic_courses/04_ops_programming/05_npu_architecture/source_of_computing_power_ai_workloads_ascend_architecture_and_ascend_c_programming.pptx) (107 slides; see Section 4.2 for the 3-hour slide mapping) |
| **Lab Platform** | **CANN-Lab** (after-class labs): Ascend physical board (on-board benchmarking) + simulation mode (pipeline dissection); sample code sourced from the [asc-devkit](https://gitcode.com/cann/asc-devkit) repository |
| **Completion Criteria** | Final exam + CANN-Lab lab report (on-board utilization data + simulation pipeline dependency analysis + optimization recommendations; see Section 6.2) |

---

## 2. Course Objectives and Content Plan

### 2.1 Three-Dimensional Objectives

| Objective Dimension | Expected Outcomes |
|---------|---------|
| **Knowledge Objectives** | (1) Master neural network fundamentals and core AI chip design principles: workload characteristics, systolic arrays, dataflow taxonomy, memory hierarchy, low-precision arithmetic, and hardware-software co-design; (2) Systematically understand the Ascend Da Vinci architecture: 3-core heterogeneity (Cube/Vector/Scalar), multi-level memory (UB/L1/L0), data movement (DMA/NDDMA), SPMD programming model, and CANN software stack; (3) Understand the 950-generation SIMD/SIMT converged architecture and supernode system scale-out |
| **Skill Objectives** | (1) Analyze commercial AI chips from dataflow and memory-hierarchy perspectives; (2) Use `msopprof` on physical hardware to collect and interpret **utilization and Cycles of data movement, Cube, and Vector units**; (3) Interpret hardware pipelines (MTE/Cube/Vector) in simulation mode, identify parallel vs. serial relationships and dependency sources, and propose optimization recommendations |
| **Engineering Mindset** | Establish a tri-partite verification habit of "Classroom Architecture Diagram ↔ Commercial Chip ↔ Measured Pipeline" — every paper architecture must be mapped directly onto measured pipeline traces |

### 2.2 Graduate Competency Profile

Upon completing this course, students will be able to:

- **Map Concepts**: Map every architectural concept learned in class to real Da Vinci hardware (systolic array ↔ Cube, scratchpad ↔ UB/L1/L0, DMA ↔ three-level MTE data movement);
- **Measure Performance**: Independently compile, run, and profile the Matmul sample on physical hardware, producing a structured table of unit utilization and Cycles;
- **Read Pipelines**: Interpret simulation pipeline diagrams, annotate dependency types (data dependency / resource dependency) between pipeline segments, and pinpoint parallel vs. serial boundaries;
- **Prescribe Optimizations**: Formulate structured performance optimization recommendations with expected gains based on bottleneck classification (bandwidth-bound / compute-bound / synchronization-bound).

### 2.3 Course Content Plan (Three Parts)

| Part | Weeks | Core Content | Key Deliverable |
|------|------|---------|---------|
| Part 1: Neural Networks and AI Chip Design (Traditional Core) | Weeks 1–13 | Follows existing course syllabus; each chapter concludes with a ◐ Ascend comparison card | Traditional problem sets + design exercises |
| **Part 2: Modern AI Chip Architecture (● Core Lecture)** | Week 14 | Ascend Da Vinci dissection: compute & memory → programming model & software stack → generational evolution & supernodes | Architecture mapping notes |
| Part 3: CANN-Lab Labs and Capstone Assignment | Weeks 15–16 (+ extracurricular) | On-board benchmarking + simulation dissection + optimization recommendations | Lab report |

---

## 3. Prerequisites

### 3.1 Knowledge Prerequisites (Mandatory)

| Category | Requirement |
|------|------|
| Hardware Fundamentals | Digital circuits, computer organization (pipelining, cache, DMA concepts) |
| Programming Languages | **Proficient in C** (pointers, memory layout, Makefile projects); C++/Python not required (labs are adapted accordingly) |
| Mathematical Foundation | Matrix multiplication and blocked/tiled matrix multiplication |

### 3.2 Domain Preparation (Recommended)

- Before the Week 14 core lecture, preview [quick_start/cann_basics](../../quick_start/cann_basics/) (NPU hardware architecture and CANN software stack, ~30 minutes);
- Review "Pipelining and Hazards" from Computer Organization — the dependency analysis in Lab 2 uses the exact same methodology.

### 3.3 Environment Prerequisites

- **Physical Board Environment**: Ascend development environment with CANN deployed (Atlas-series physical card) and `msopprof` performance profiling tool;
- **Simulation Environment**: Local CANN simulation mode installation (no physical card required; used in Lab 2);
- **Code Repository**: `asc-devkit` (<https://gitcode.com/cann/asc-devkit>).

---

## 4. Teaching Schedule and Lecture Materials (PPT)

### 4.1 Part 1: Neural Networks and AI Chip Design (39 Credit Hours, Weeks 1–13, Traditional Core Preserved)

Retains the existing syllabus for neural networks and AI chip design (neural network fundamentals, AI chip architecture taxonomy, systolic arrays, memory hierarchy, low-precision arithmetic, design methodology, frontier topics, etc.) without altering its core content.

> **Integration Approach (Swap the Chip, Keep the Course)**: Each chapter closes with a ◐-level Ascend comparison card (≤5 minutes each, e.g., systolic array ↔ Cube, scratchpad ↔ UB/L1/L0). These cards assemble into a complete architectural blueprint during the Week 14 core lecture.

### 4.2 Part 2: Modern AI Chip Architecture (3 Credit Hours, Week 14 ● Core Lecture)

> Suggested Topic Title: ***Modern AI Chip Architecture: Ascend Da Vinci Dissection*** — packing 13 weeks of architectural theory into one real commercial chip.
> All three class hours **uniformly use** [*The Source of Computing Power: AI Workloads, Ascend Architecture, and Ascend C Programming*](../00_atomic_courses/04_ops_programming/05_npu_architecture/source_of_computing_power_ai_workloads_ascend_architecture_and_ascend_c_programming.pptx) (107 slides), selecting relevant sections directly with no extra slide authoring needed.

| Schedule | Session | Topic | Key Content | Lecture PPT |
|------|------|------|---------|---------|
| **Week 14 (3 credit hours ● Core Lecture)** | Lectures 1–3 | Modern AI Chip Architecture: Ascend Da Vinci Dissection | (1) Da Vinci compute & memory architecture: 3-core heterogeneity (Cube = millstone / Vector = parallel knives / Scalar = head chef), multi-level memory (UB/L1/L0), three-level data movement (MTE: GM↔UB↔L0), NDDMA, and data layouts; (2) Programming model & software stack: SPMD (one kernel function, hundreds/thousands of execution instances), Ascend C multi-tier APIs (C API = manual / Tensor API = automatic), CANN layered architecture — viewing "how software unlocks hardware" from a chip designer's lens; (3) Generational evolution & system scale-out: 950 new architecture (SIMD-primary, SIMT-assisted converged design), supernode interconnect (HCCS / multi-chip scale-out) — how architectural evolution responds to LLM demands | 3h, [*The Source of Computing Power*](../00_atomic_courses/04_ops_programming/05_npu_architecture/source_of_computing_power_ai_workloads_ascend_architecture_and_ascend_c_programming.pptx) (107 slides): Part 2 "Ascend Architecture" P29–85 ((1): Compute P29–49 / Memory P50–74 / Data Movement P75–85) + Part 3 "Ascend C Programming" P87–105 ((2): CANN Overview P88 / C API P95 / Tensor API P96 / SPMD P97 / SIMD Kernel P98–99 / Hybrid Programming P102–103 / CANNBot P104) + 950 Evolution P33–40 ((3)); Part 1 "The Computing Power Question" P5–27 as opening lead-in or pre-class preview |

> **Key Teaching Notes:**
> - Lecture 1 uses Part 1 "The Computing Power Question" (P5–27, LLM workload characterization) as an opening lead-in or pre-class preview — first clarify "why the chip looks like this", then dissect "what the chip looks like";
> - Three-step progression: hardware structure (compute / memory / data movement) → software enablement (SPMD / API / CANN) → evolutionary trajectory (950 / supernodes); each lecture ties back to the corresponding ◐ Ascend comparison cards from Part 1 (systolic array ↔ Cube, scratchpad ↔ UB/L1/L0, DMA ↔ MTE);
> - Unifying thread: **Classroom Architecture Diagram ↔ Commercial Chip ↔ (Lab) Measured Pipeline** — Lecture 3 concludes by previewing the CANN-Lab labs (see Section 5), completing the "Theory → Chip → Pipeline" closed loop.

### 4.3 Part 3: CANN-Lab Guidance and Wrap-Up (6 Credit Hours, Weeks 15–16)

| Week | Topic | Description |
|------|------|------|
| 15 | CANN-Lab Guidance Session | Environment verification + Lab 1 walkthrough demo + distribution of data recording and dependency analysis templates |
| 16 | Lab Report Defense + Course Summary | "Classroom Architecture Diagram ↔ Measured Pipeline" comparative defense; full-course wrap-up |

---

## 5. Hands-On Practice (Pre-Class Preview + CANN-Lab Dual-Mode Labs)

> **Student Background Adaptation (for Junior Integrated Circuits Majors)**: Proficient in C, unfamiliar with C++/Python — (1) Labs focus on **reading structure, tuning parameters, and inspecting pipelines**, rather than writing operators from scratch; (2) C++ constructs in samples (templates/classes) are treated through a "C library interface" lens, supported by a *C-Perspective Code Guide*; (3) **Chip background is an advantage**: utilization = hardware unit occupancy, pipeline diagram = microarchitectural timing, tiling = blocked transfer — interpreted throughout using familiar hardware terminology.

### 5.1 Week 14 Accompanying Practice (Pre-Class Preview)

| Stage | Practice Content | Resource Path |
|------|---------|---------|
| Pre-Class Preview | Orientation to NPU hardware architecture and CANN software stack (optional preview of Part 1 P5–27 of *The Source of Computing Power*) | [quick_start/cann_basics](../../quick_start/cann_basics/) (`02_what_is_npu`, `03_what_is_cann`, ~30 minutes) |
| In-Class Mapping | Consolidate ◐ Ascend comparison cards from Part 1: systolic array ↔ Cube, scratchpad ↔ UB/L1/L0, DMA ↔ MTE — mapped live during lecture | Section 4.1 comparison cards + Section 4.2 core lecture |

### 5.2 CANN-Lab Dual-Mode Lab Overview (4–6 Extracurricular Hours, Counted Toward Capstone)

| Lab | Topic | Content | Platform / Data Source |
|------|------|------|----------------|
| Lab 1 | On-Board Benchmarking (Performance via Data) | Iteratively compile and run Matmul sample (`SCENARIO` 1→N) + `msopprof` profiling: **MTE / Cube / Vector unit utilization and Cycles**, fill out the *On-Board Data Recording Sheet* | Ascend physical board |
| Lab 2 | Simulation Dissection (Structure via Pipelines) | Recompile in simulation mode to obtain hardware pipeline diagrams; **annotate pipeline segment dependency types** (data / resource / synchronization), identify bottlenecks (bandwidth-bound / compute-bound / synchronization-bound), and propose optimization recommendations | CANN simulation mode |
| Advanced Challenge (Optional) | Three-Stage Shape-Change Analysis | Modify input shapes (e.g., 8192³ → 4096×8192×8192): predict → measure → attribute changes in each pipeline's utilization | Physical board or simulation |

### 5.3 Lab Procedures

**Step 0: Obtain Code** — Download the Matmul operator sample from the `asc-devkit` repository: <https://gitcode.com/cann/asc-devkit/blob/master/examples/01_simd_cpp_api/05_best_practices/01_matrix_compute/matmul_basic_api_high_performance/README.md>

**Lab 1 (On-Board Benchmarking):**
1. On an Ascend physical NPU board, configure the compile flag `-DSCENARIO_NUM` and **compile and run optimization scenarios sequentially starting from 1** (each `SCENARIO` corresponds to a progressive optimization tier);
2. Collect performance metrics using the **`msopprof`** tool;
3. Parse and record **utilization and execution time (Cycles) for data movement (MTE), matrix compute (Cube), and vector compute (Vector) units**;
4. Fill out the *On-Board Data Recording Sheet* (distributed with the lab):

| SCENARIO | MTE Utilization | Cube Utilization | Vector Utilization | Total Cycles | Speedup vs. Baseline |
|---|---|---|---|---|---|

**Lab 2 (Simulation Dissection):**
1. Clean temporary files in the `build` directory;
2. Configure `-DSCENARIO_NUM` and `-DCMAKE_ASC_RUN_MODE=sim`, and recompile for simulation execution;
3. Extract **hardware pipeline diagrams for data movement, matrix compute, and vector compute**;
4. **Analyze dependencies across hardware pipelines**: identify which pipeline segments run in parallel vs. serially; annotate serial boundaries with dependency types (data dependency — output of a prior stage feeds the next stage / resource dependency — shared memory capacity / synchronization dependency — explicit barriers);
5. Identify bottlenecks (bandwidth-bound / compute-bound / synchronization-bound) based on pipeline bubbles, and **write optimization recommendations** (template distributed with the lab).

**Advanced Challenge:** After modifying the Matmul input shape, analyze which parameters require adaptation (tiling strategy, loop bounds, tail-block handling, etc.); predict and measure changes in each hardware pipeline's utilization (hint: total FLOPs are halved, but how does data movement volume change? How does the utilization gap between Cube and MTE evolve?); submit a three-stage "Predict → Measure → Attribute" analysis.

### 5.4 Lab Deliverables and Grading Rubric

| Deliverable | Weight | Grading Criteria |
|--------|------|---------|
| On-Board Data Recording Sheet | 30% | Complete data across all `SCENARIO` levels; reasonable speedup trend |
| Annotated Pipeline Diagram + Dependency Analysis | 30% | Accurate parallel/serial classification; evidence-backed dependency types |
| Optimization Recommendations | 20% | Well-grounded bottleneck identification; actionable suggestions; quantitative expected gains |
| Advanced Challenge | 20% | Complete parameter adaptation; rigorous prediction-vs-measurement reconciliation |

---

## 6. Exercises and Assignments

### 6.1 Week 14 Core Lecture Exercises

| Exercise | Concept Assessed |
|------|--------|
| Architecture Mapping Matching | Systolic array ↔ Cube, scratchpad ↔ UB, DMA ↔ MTE, SPMD ↔ multi-core replication |
| Three-Core Division Analysis | Given an operator (GEMM / Softmax / Gather), identify its primary execution unit and justify |
| SIMD vs. SIMT Scenario Selection | Execution model selection for regular compute vs. irregular/scattered memory access workloads |
| Pipeline Dependency Analysis | Given a pipeline diagram, annotate dependency types and hideable latencies |

### 6.2 Capstone Assignment

| Assignment | Tier | Content | Rubric |
|------|------|------|--------|
| **CANN-Lab Lab Report** | **Mandatory** | Complete Lab 1 + Lab 2 report (data table + pipeline diagrams + dependency analysis + optimization recommendations) | See Section 5.4 rubric |
| **Advanced Challenge Report** | Optional Bonus | Three-stage analysis of input shape changes | See Section 5.4 rubric |

---

## 7. Study Recommendations

- **Part 1 (Weeks 1–13) "Collect Cards"**: Follow the traditional core as usual, focusing on pairing each architectural concept with its end-of-chapter ◐ Ascend comparison card — systolic array ↔ Cube, scratchpad ↔ UB/L1/L0, DMA ↔ MTE; the complete Week 14 blueprint is the final assembly of these cards;
- **Week 14 Core Lecture "Pack Into One Chip"**: Complete the `cann_basics` preview (30 minutes) beforehand; attend with the "Classroom Architecture Diagram ↔ Commercial Chip" lens — ask "why this design and at what cost?" for every architectural decision;
- **CANN-Lab "Ground in Practice"**: Focus on reading structure, tuning parameters, and inspecting pipelines rather than writing operators from scratch; **predict before measuring** — write down expectations before changing shapes, then reconcile against actual measurements, a core discipline of chip engineering;
- **Keys to Success**: Comparative habit (cross-check both theory and hardware), evidence first (let utilization and pipeline traces speak rather than assumptions), and C perspective (read C++ samples as C library interfaces);
- **For Advanced Learners**: After completing the advanced challenge, explore the three decks in [05_npu_architecture](../00_atomic_courses/04_ops_programming/05_npu_architecture/) (1. AI Era Challenges / 2. NPU Architecture Design / 3. Performance Optimization & Supernode Scale-Out) to dive deeper into architecture and optimization methodology.

---

## 8. Further Learning Resources

| Resource | Link | Purpose |
|------|------|------|
| Ascend C API Implementations & Samples | <https://gitcode.com/cann/asc-devkit> | **Lab code source**; API source code and operator reference implementations |
| CANN Domain Operator Samples Repository | <https://gitcode.com/cann/cann-samples/tree/master/Samples/> | Domain-specific operator implementation samples (benchmarks / reference implementations) |
| Ascend C Programming Guide | <https://asc.gitcode.com> | Programming model, API usage, and best practices |
| CANN Learning Hub | <https://gitcode.com/cann/cann-learning-hub/> | Full-stack tutorials (`quick_start/cann_basics` serves as pre-class preview material) |
| Textbook: *Ascend C Heterogeneous Parallel Programming* | <https://gitcode.com/HIT1920/AscendCBook> | Heterogeneous parallel programming textbook |
