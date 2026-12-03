# Traditional Course · *Real-Time System Design*: Course Syllabus

> This document is the **single-course implementation plan** for *Real-Time System Design* (Traditional Course Catalog · Course 10, University of Science and Technology of China); see [README.md](./README.md) in this directory for the overall plan.
> Course positioning: **Traditional Real-Time/Embedded Course + CANN Module Integration**—Part I leaves the traditional embedded/real-time systems core intact; Part II integrates Ascend C operator programming across 6 sessions × 3 credit hours (18 credit hours total), offering a **choice between two tracks**: Track 1 (Atlas A2/A3 main track: first 5 sessions of 2h lecture + 1h hands-on practice, plus session 6 with 3h lecture on Ascend 950 new features); Track 2 (Ascend 950 main track: full track on Reg vector/SIMT programming, with multiple sessions paired with after-class labs; see Section 4.2); Part III concludes with a capstone project on "Operator Development + Latency Determinism Analysis", directly transferring core real-time systems concepts (WCET, jitter, determinism) to empirical NPU measurements.

---

## 1. Course Overview

| Item | Details |
|------|---------|
| **Course Title** | Real-Time System Design |
| **Course Type** | Traditional Course · Major Elective (Embedded Systems / Software Engineering / Automation tracks) |
| **Credit Hours** | **48 credit hours** (16 weeks × 3 credit hours): Part I 24 credit hours (Weeks 1–8, traditional embedded/real-time systems core) + Part II **18 credit hours** (Weeks 9–14, 6 sessions × 3 credit hours of Ascend C primary instruction, **Track 1 or Track 2**, see Section 4.2) + Part III 6 credit hours (Weeks 15–16, capstone project and defense) |
| **Target Audience** | Senior undergraduate students in Computer Science, Software Engineering, Automation, Microelectronics, and related majors |
| **Prerequisites** | C programming, Operating Systems fundamentals (processes/scheduling/interrupts), Computer Organization |
| **Courseware** | Part I retains existing real-time systems lecture slides; Part II reuses Part 2 slides from *AI Computing and Neural Network Computing Architecture Practice* (Track 1: 7 decks from the a2a3 series + 3 decks from the 950 series; Track 2: 7 decks from the 950 series; see links in Section 4) |
| **Lab Platform** | cann-learning-hub (guided Notebooks) + CANNJudge (automated online judge evaluation) + hardware environment selected by track (Track 1: Atlas A2/A3; Track 2: Ascend 950) |
| **Completion Criteria** | Complete Part II operator judge assignments (Add/Softmax level) + Capstone Project: `Sigmoid` online judge submission + **Operator Latency Determinism Analysis Report** (a signature feature of this course; see Section 6.2; advanced students may progress to `add_rms_norm` development and Qwen3-1.7B model integration) |

---

## 2. Course Objectives and Content Plan

### 2.1 Three-Dimensional Learning Objectives

| Dimension | Expected Outcomes |
|-----------|-------------------|
| **Knowledge Objectives** | ① Master core real-time systems theory: scheduling algorithms (RMS/EDF), priority inversion and inheritance, WCET and jitter; ② Understand the real-time-friendly properties of NPUs as "deterministic execution architectures" (static scheduling, explicit memory management, no out-of-order execution / no cache jitter); ③ Master the Ascend C SIMD programming model and vector/matrix/fused operator development methods (Track 1: Memory vector / Track 2: Reg vector); ④ Ascend 950 features—familiarity for Track 1, mastery for Track 2: SIMD Reg vector programming, SIMT programming model, and advanced SIMD/SIMT programming |
| **Skill Objectives** | ① Perform schedulability analysis for classical real-time task sets; ② Independently develop vector/matrix operators and pass CANNJudge evaluation; ③ Apply real-time systems methodology (latency distribution, P99, jitter) to empirically measure and analyze the execution determinism of NPU operators |
| **Competency Objectives** | Cultivate the real-time engineering mindset that "determinism is designed in, not tested in," and reason about temporal predictability across both CPU/RTOS and NPU system paradigms |

### 2.2 Graduate Competency Profile

Upon completing this course, students will be able to:

- **Calculate**: Given a periodic task set, determine RMS/EDF schedulability; given an operator and data scale, estimate execution time order of magnitude.
- **Implement**: Independently develop vector operators in Ascend C (`Sigmoid` required; advanced students may progress to `add_rms_norm`) and pass automated judging.
- **Measure**: Sample NPU operator execution repeatedly, produce latency distributions (P50/P99/maximum jitter), compare against the same algorithm on a CPU, and explain the microarchitectural root causes of determinism differences.
- **Articulate**: Explain why the NPU's "software-explicit management + static scheduling" naturally facilitates WCET analysis, whereas CPU caches, out-of-order execution, and interrupts are the three major enemies of real-time determinism; and explain what the Ascend 950 SIMD/SIMT hybrid design enables for complex control-flow scenarios.

### 2.3 Course Content Plan

| Module | Weeks | Core Content | Key Deliverables |
|--------|-------|--------------|------------------|
| Real-Time Systems Theory (Traditional Core) | Weeks 1–8 | Retain the existing embedded/real-time systems syllabus | Scheduling analysis assignments + RTOS labs |
| **Ascend C Operator Programming (● Primary Instruction)** | Weeks 9–14 | Choice of two 6-session tracks (see Section 4.2): **Track 1 (A2/A3 Main Track)**—Introduction & Programming Model → Memory Vector → Matrix & Fusion → Debugging & Tuning → PyTorch Integration & CANN Bot → 950 New Features; **Track 2 (950 Main Track)**—Introduction & Programming Model → Reg Vector → Matrix & Fusion → SIMT & Hybrid Programming → Debugging & Tuning → PyTorch Integration & CANN Bot | Add/Softmax and other operator judge submissions |
| Capstone Wrap-Up | Weeks 15–16 | Operator development + latency determinism analysis (returning to the real-time perspective) | Capstone project report |

---

## 3. Prerequisites

### 3.1 Knowledge Prerequisites (Mandatory)

| Category | Requirements |
|----------|--------------|
| Programming Language | Proficiency in C (pointers, structs, memory layout) |
| Systems Fundamentals | Operating Systems (processes & scheduling, interrupts), Computer Organization (pipelining, cache, DMA) |
| Tools | Basic Linux command line, Makefile, and Git operations |

### 3.2 Domain Prerequisites (Recommended)

- Preview the `quick_start/cann_basics` section of `cann-learning-hub` before class (NPU hardware architecture, CANN software stack).
- Before Week 14 ("950 New Features") in Track 1, or before the start of Track 2, read the overview materials on the Ascend 950 SIMD/SIMT dual execution model.

### 3.3 Environment Prerequisites

- **Online Environment (Recommended)**: CANNLab cloud development environment (accessible directly via browser).
- **Local Environment (Optional)**: An Ascend development environment with CANN deployed (Track 1: Atlas A2/A3 series; Track 2: Ascend 950 series); when hardware is unavailable, simulation mode can be used to verify code correctness.

---

## 4. Teaching Schedule and Lecture Slides (PPT)

### 4.1 Part I: Real-Time System Design (24 Credit Hours, Weeks 1–8, Traditional Core Preserved)

Retains the existing embedded/real-time systems teaching syllabus (detailed topics to be filled in); this plan makes no modifications to its core content.

> **Integration Approach (Swap the Silicon, Keep the Course)**: Weave a thread of "determinism" throughout Part I—pair traditional concepts with a one-sentence comparison to NPU/CANN (○/◐ depth, e.g., ISR jitter ↔ NPU static dispatch), culminating in a Week 8 transition lecture on "Why NPUs Are Naturally Real-Time Friendly" that leads seamlessly into Part II.

### 4.2 Part II: Ascend C Operator Programming (18 Credit Hours, Weeks 9–14, 6 Sessions × 3 Credit Hours ● Primary Instruction)

> Reuses Part 2 slides from *AI Computing and Neural Network Computing Architecture Practice*, offering a **choice between two tracks** at course launch: **Track 1** (Atlas A2/A3 primary, with an overview of 950) features mature materials and a lower barrier to entry, ideal for classes new to Ascend C; **Track 2** (Ascend 950 primary, focusing exclusively on 950 operator programming) covers the latest architectural features such as Reg vector and SIMT, suitable for classes with SIMD background or access to 950 environments. Both tracks consist of 6 sessions × 3 credit hours (18 credit hours total).

#### Track 1: Atlas A2/A3 Main Track (Default)

| Week | Session | Topic | Key Points | Format | Lecture Slides (PPT) |
|------|---------|-------|------------|--------|----------------------|
| 9 | 1 | Introduction to Heterogeneous Computing & Operator Programming; Atlas A2/A3 Ascend C SIMD Operator Programming Model | Positioning and core features of Ascend C; heterogeneous system architecture and Host-Device interaction; core elements of the programming model (kernel functions, multi-level memory, synchronization mechanisms, multi-level APIs); end-to-end compilation and execution flow | 2h lecture + 1h lab | [01 Introduction](../00_atomic_courses/04_ops_programming/01_ascendc/a2a3/01_a2a3_heterogeneous_computing_and_ascend_c_operator_programming_introduction.pptx), [02 SIMD Programming Model](../00_atomic_courses/04_ops_programming/01_ascendc/a2a3/02_a2a3_ascend_c_simd_programming_model.pptx) |
| 10 | 2 | Ascend C SIMD Memory Vector Programming | Unified Buffer (UB) and data movement; masking and tail-block handling; fundamentals of developing operators with Memory vector APIs | 2h lecture + 1h lab | [03 Memory Vector](../00_atomic_courses/04_ops_programming/01_ascendc/a2a3/03_a2a3_ascend_c_simd_memory_vector_operator_programming.pptx) |
| 11 | 3 | Ascend C SIMD Matrix Programming + Fused Operator Programming | Cube Unit, matrix tiling, and data layouts; complete GEMM workflow; operator fusion principles and decoupled AIC/AIV programming | 2h lecture + 1h lab | [04 Matrix](../00_atomic_courses/04_ops_programming/01_ascendc/a2a3/04_a2a3_ascend_c_simd_matrix_operator_programming.pptx), [05 Fusion](../00_atomic_courses/04_ops_programming/01_ascendc/a2a3/05_a2a3_ascend_c_simd_fused_operator_programming.pptx) |
| 12 | 4 | Ascend C Operator Debugging, Tuning, and Best Practices | Common functional debugging methods and fault localization; performance profiling and analysis tools; operator performance tuning methodology and common bottleneck optimizations | 2h lecture + 1h lab | [06 Debugging & Tuning](../00_atomic_courses/04_ops_programming/01_ascendc/a2a3/06_a2a3_ascend_c_operator_debugging_tuning_and_best_practices.pptx) |
| 13 | 5 | Ascend C PyTorch Single-Operator Invocation & Practice + CANN Bot-Assisted Ascend C Operator Development | PyTorch single-operator invocation principles, operator registration and binding, invocation verification; core capabilities of CANN Bot and agent-assisted development paradigm | 2h lecture + 1h lab | [07 PyTorch Single-Operator](../00_atomic_courses/04_ops_programming/01_ascendc/a2a3/07_a2a3_ascend_c_operator_pytorch_single_operator_call.pptx), [CANN Bot](../01_bootcamp/two_days_course/05_cannbot_highlights_open_source_community_edition_0.5h.pptx) (temporarily borrowed from bootcamp slides) |
| 14 | 6 | Ascend C 950 New Features Overview: SIMD Reg Vector Programming, SIMT Programming, and Advanced SIMD & SIMT Programming | Ascend 950 SIMD/SIMT dual execution model; Reg vector programming (register-level computation); SIMT execution model and thread-level programming; SIMD/SIMT hybrid programming methods and advanced features | 3h lecture | [02_2 Reg Vector](../00_atomic_courses/04_ops_programming/01_ascendc/ascend950/Ascend950_02_ascend_c_simd_programming_2_reg_vector_operator.pptx), [03 SIMT Programming](../00_atomic_courses/04_ops_programming/01_ascendc/ascend950/Ascend950_03_ascend_c_simt_programming.pptx), [07 Advanced SIMD & SIMT Programming](../00_atomic_courses/04_ops_programming/01_ascendc/ascend950/Ascend950_07_ascend_c_simd_simt_advanced_programming.pptx) |

#### Track 2: Ascend 950 Main Track (Optional)

| Week | Session | Topic | Key Points | Format | Lecture Slides (PPT) |
|------|---------|-------|------------|--------|----------------------|
| 9 | 1 | Introduction to Heterogeneous Computing & Operator Programming; Ascend 950 Ascend C SIMD Operator Programming Model | Positioning and core features of Ascend C; heterogeneous system architecture and interaction flow; overview of the 950 SIMD/SIMT dual execution model; core elements of the programming model (kernel functions, multi-level memory, synchronization mechanisms, multi-level APIs); end-to-end compilation and execution flow | 3h lecture + after-class lab | [01 Introduction](../00_atomic_courses/04_ops_programming/01_ascendc/ascend950/Ascend950_01_heterogeneous_computing_and_ascend_c_operator_programming_introduction.pptx), [02_1 Programming Model](../00_atomic_courses/04_ops_programming/01_ascendc/ascend950/Ascend950_02_ascend_c_simd_programming_1_programming_model.pptx) |
| 10 | 2 | Ascend 950 Ascend C Reg Vector Programming | Core concepts and advantages of Reg vector programming (register-level computation); fundamentals of developing Reg vector operators using C API, Tensor API, and basic APIs | 2h lecture + 1h lab | [02_2 Reg Vector](../00_atomic_courses/04_ops_programming/01_ascendc/ascend950/Ascend950_02_ascend_c_simd_programming_2_reg_vector_operator.pptx) |
| 11 | 3 | Ascend 950 Ascend C Matrix Programming + Fused Operator Programming | Matrix operator development using Tensor API; matrix tiling and data layouts; GEMM implementation workflow; operator fusion principles and implementation | 3h lecture + after-class lab | [02_3 Matrix Operator](../00_atomic_courses/04_ops_programming/01_ascendc/ascend950/Ascend950_02_ascend_c_simd_programming_3_matrix_operator.pptx), [02_4 Fused Operator](../00_atomic_courses/04_ops_programming/01_ascendc/ascend950/Ascend950_02_ascend_c_simd_programming_4_fused_operator.pptx) |
| 12 | 4 | Ascend 950 Ascend C SIMT Programming + SIMD/SIMT Hybrid Programming | SIMT execution model and thread-level programming; comparison of applicable scenarios for SIMD vs. SIMT; SIMD/SIMT hybrid programming methods and advanced features | 3h lecture + after-class lab | [03 SIMT Programming](../00_atomic_courses/04_ops_programming/01_ascendc/ascend950/Ascend950_03_ascend_c_simt_programming.pptx), [07 Advanced SIMD & SIMT Programming](../00_atomic_courses/04_ops_programming/01_ascendc/ascend950/Ascend950_07_ascend_c_simd_simt_advanced_programming.pptx) |
| 13 | 5 | Ascend 950 Ascend C Operator Debugging, Tuning, and Best Practices | Common functional debugging methods and fault localization; performance profiling and analysis tools; debugging and optimizing common performance issues in SIMD/SIMT operators | 2h lecture + 1h lab | [04 Debugging & Tuning](../00_atomic_courses/04_ops_programming/01_ascendc/ascend950/Ascend950_04_ascend_c_operator_debugging_tuning_and_best_practices.pptx) |
| 14 | 6 | Ascend C PyTorch Single-Operator Invocation & Practice + CANN Bot-Assisted Ascend C Operator Development | Same as Track 1 Session 5: PyTorch single-operator invocation principles, operator registration and binding, invocation verification; core capabilities of CANN Bot and agent-assisted development paradigm | 2h lecture + 1h lab | [06 PyTorch Single-Operator](../00_atomic_courses/04_ops_programming/01_ascendc/ascend950/Ascend950_06_ascend_c_operator_pytorch_single_operator_call.pptx), [CANN Bot](../01_bootcamp/two_days_course/05_cannbot_highlights_open_source_community_edition_0.5h.pptx) (temporarily borrowed from bootcamp slides) |

### 4.3 Part III: Capstone Project (6 Credit Hours, Weeks 15–16)

| Week | Topic | Description |
|------|-------|-------------|
| 15 | Capstone Development | See Section 6.2 Capstone Project: `Sigmoid` online judge submission + **Latency Determinism Analysis Report** (returning to the real-time perspective on NPU); advanced students may progress through `add_rms_norm` → Qwen3-1.7B integration → continuous optimization |
| 16 | Defense & Wrap-Up | Project defense; thematic wrap-up seminar on "Real-Time Systems × AI Computing" |

---

## 5. Per-Session Hands-On Lab Content

> The table below applies to **Track 1** (A2/A3 main track): Sessions 1–5 each include 1 credit hour of in-class lab paired with the lecture; Session 6 (950 new features) is lecture-only with no accompanying lab. "Lab Path" refers to the actual directory in the `cann-learning-hub` tutorial repository.

| Session | Lab Topic | Lab Content | Lab Path (`cann-learning-hub`) |
|---------|-----------|-------------|--------------------------------|
| 1 | Ascend C Quick Start | **Easy**: Follow the introductory walkthrough; **Medium**: Modify sample kernel parameters and run in simulation; **Hard**: Complete the full compilation pipeline and explain the artifacts of each stage | `tutorials/ascendc_operator_development_light/01_basic_overview` |
| 2 | Memory Vector Operators | **Easy**: Guided vector operator lab (Add); **Medium**: Adapt Add into Softmax/Sub variants; **Hard**: Generalized Add online judge (arbitrary `data_len` with tail-block masking) | `tutorials/ascendc_operator_development_light/02_AscendC_basic` |
| 3 | Matrix & Fused Operators | **Easy**: Guided Matmul basic lab; **Medium**: Vary tiling block sizes and compare performance; **Hard**: Matmul online judge / Matmul+LeakyRelu fusion | `tutorials/ascendc_operator_development_light/03_simple_operator_practice` |
| 4 | Debugging & Tuning in Practice | **Easy**: Guided profiling/simulation tuning lab; **Medium**: Interpret profiling reports and identify bottlenecks; **Hard**: Diagnose a slow operator and optimize it to meet the target (with before/after data) | `tutorials/ascendc_operator_development_light/04_debug` |
| 5 | Framework Integration & Intelligent Development | **Easy**: Guided single-operator invocation lab; **Medium**: Custom operator registration and invocation; **Hard**: Complete one online judge problem using the CANN Bot generate–verify–optimize loop | `tutorials/ascendc_operator_development_light/02_AscendC_basic`, `tutorials/CANNBot` |
| 6 | — (Lecture-only) | — | — |

> **Track 2 (950 Main Track) Lab Schedule**: Sessions 2, 5, and 6 each include 1 credit hour of in-class lab with the same topics as the corresponding Track 1 sessions (Reg Vector Operators / Debugging & Tuning in Practice / Framework Integration & Intelligent Development), reusing the lab paths above. Sessions 1, 3, and 4 feature **after-class labs** (Programming Model walkthrough / Matrix & Fused Operators / SIMT & Hybrid Programming); dedicated 950 Notebook paths are TBD—reuse the corresponding chapters above and verify via simulation in the interim.

---

## 6. After-Class Exercises and Assignments (Hosted on CANNJudge)

### 6.1 Part II After-Class Exercises and Mini-Assignments

| Session | After-Class Exercises | Mini-Assignments (CANNJudge) | Reference Resources | CANNJudge Link |
|---------|-----------------------|------------------------------|---------------------|----------------|
| 1 | Conceptual questions on the Ascend C programming model | SIMD Hello World and Add operator quick start | `01_simd_cpp_api/00_introduction` | TBD |
| 2 | Conceptual questions on Memory vector programming | Add operator and Softmax operator online judge | `01_simd_cpp_api/00_introduction` | TBD |
| 3 | Conceptual questions on matrix/fused operators | Matmul operator online judge; Matmul+LeakyRelu fusion online judge | `01_simd_cpp_api/00_introduction/03_fusion_operation/matmul_leakyrelu_basic_api` | TBD |
| 4 | Practical questions on the debugging toolchain | Profiling usage, simulation performance statistics, and SIMD operator best practices | `01_simd_cpp_api/01_utilities/04_profiling`, `01_simd_cpp_api/01_utilities/08_simulator`, `01_simd_cpp_api/05_best_practices` | TBD |
| 5 | Questions on the PyTorch integration workflow | Integrating Add/Softmax single operators into PyTorch; one CANN Bot-assisted development problem | `01_simd_cpp_api/02_features/00_framework/00_pytorch`, `tutorials/CANNBot` | TBD |
| 6 | Conceptual questions on 950 SIMD/SIMT features | — (Lecture-only, no online judge assignment) | `01_simd_cpp_api/07_tensor_api`, `03_simt_api` | — |

> "Reference Resources" column: Relative paths without a prefix reside under the `examples/` directory of the CANN `asc-devkit` repository (<https://gitcode.com/cann/asc-devkit/tree/master/examples>); paths prefixed with `tutorials/` reside in the `cann-learning-hub` tutorial repository.

> **Track 2 (950 Main Track) Assignment Differences**: Assignments for Sessions 1–4 are adjusted to "950 Programming Model Conceptual Questions," "Reg Vector Operator Online Judge," "Matrix + Fused Operator Online Judge (Tensor API)," and "SIMT and SIMD/SIMT Hybrid Operator Online Judge," referencing `07_tensor_api` and `03_simt_api` from the table above. Sessions 5–6 remain identical to Track 1.

### 6.2 Capstone Project

| Assignment | Tier | Content | Evaluation Criteria |
|------------|------|---------|---------------------|
| **Assignment 1** | **Required** | Develop the Reg vector operator **`Sigmoid`** (introductory judge problem; advanced students may implement a 950 SIMT variant) | Pass CANNJudge evaluation |
| **Assignment 2** | Optional (Advanced) | Develop the Reg vector operator **`add_rms_norm`** (only needs to support the **Qwen3-1.7B** model) | Pass CANNJudge evaluation |
| **Assignment 3** | Optional (Bonus) | **Continuously optimize** the `add_rms_norm` operator | ① Speedup magnitude + explanation of optimization path (VF granularity / dual-issue / memory access / fusion, etc.); ② System completeness + latency budget compliance analysis |
| **Assignment 4** | Optional (Bonus) | Pick any **community task** or **operator competition** | PR / issue submission records, or competition participation proof |

---

## 7. Further Learning Resources

| Resource | Link | Purpose |
|----------|------|---------|
| Ascend C API Implementation & Samples | <https://gitcode.com/cann/asc-devkit> | API source code, API usage examples, reference operator implementations |
| Ascend C Programming Guide | <https://asc.gitcode.com> | Programming model, API usage, and best practices |
| CANN Operator Domain Samples Repository | <https://gitcode.com/cann/cann-samples/tree/master/Samples/> | Domain-specific operator sample implementations (baselines / references) |
| CANN Learning Hub | <https://gitcode.com/cann/cann-learning-hub/> | Full-stack tutorials and Notebook exercises (platform for hands-on assignments) |
| Textbook *Ascend C Heterogeneous Parallel Programming* | <https://gitcode.com/HIT1920/AscendCBook> | Textbook on heterogeneous parallel programming |
