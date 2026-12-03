# *AI Computing and Neural Network Architecture Practice* Course Syllabus

---

## I. Course Basic Information

| Item | Details |
|------|---------|
| **Course Title** | AI Computing and Neural Network Architecture Practice |
| **Course Type** | University Credit Course · Practical (Major Elective, 16 Weeks) |
| **Credit Hours** | **64 hours** (28 theory + 36 practice): Part 1: 20 hours (Weeks 1–5) + Part 2: 36 hours (Weeks 6–14) + Part 3: 8 hours (Weeks 15–16); Parts 1 and 2 allocate 2h theory + 2h practice per lecture; Part 3 is dedicated purely to project practice |
| **Target Audience** | Senior undergraduate and graduate students in Computer Science / Artificial Intelligence |
| **Prerequisites** | Fundamentals of Python / C / C++; linear algebra basics; familiarity with basic deep learning concepts |
| **Courseware** | Part 1: 7 PPT decks; Part 2 dual tracks (A2/A3: 11 decks; Ascend 950: 12 decks); Part 3: 1 capstone project deck |
| **Practice Platform** | `cann-learning-hub` (guided tutorial notebooks) + CANNJudge (automated online judge) |
| **Completion Criteria** | Pass CANNJudge assessments for each lecture (at least basic judge tests); submit the capstone project (Task 1: operator development + Task 2: model integration/replacement and lab report) and pass the defense; Task 3 (open-source contribution) earns bonus credit |
| **Dual Architecture Tracks** | Track A (Atlas A2/A3) and Track B (Ascend 950) may be chosen selectively or offered in parallel, with aligned hours and topics per lecture |

---

## II. Course Objectives and Content Planning

### 2.1 Three-Dimensional Objectives

| Dimension | Expected Outcomes |
|-----------|-------------------|
| **Knowledge Objectives** | ① Master the Ascend ecosystem and CANN layered architecture; ② Master the core methodologies and workflows for LLM training (pre-training / SFT / RL), inference deployment, debugging, and performance tuning; ③ Systematically master the Ascend C SIMD/SIMT programming model (kernel functions, multi-level memory, synchronization mechanisms, multi-tier programming APIs: C API / Tensor API / Basic API); ④ Master operator debugging/tuning methodology, PyTorch integration, and graph mode integration workflows |
| **Skill Objectives** | ① Independently develop Memory vector operators (Track A) / Reg vector operators (Track B), matrix operators, and fused operators, and complete debugging and performance tuning; ② Implement SIMD/SIMT hybrid programming and performance optimization (Track B); ③ Analyze LLM training/inference performance bottlenecks and produce optimization reports; ④ Leverage an Agent (CANN Bot) to assist operator development and optimization; ⑤ Pass generalized operator assessments on CANNJudge |
| **Competency Objectives** | Develop a systemic "Architecture–Programming–Tuning" perspective and a closed-loop "Measure → Analyze → Optimize → Verify" performance habit; cultivate open-source collaboration awareness in the CANN embodied AI SIG and engineering presentation skills |

### 2.2 Graduate Competency Profile

Upon completing this course, learners will be able to:

- **Explain Thoroughly**: CANN full-stack architecture, LLM training/inference pipelines, Ascend C programming model, and implementation principles of vector, matrix, and fused operators
- **Implement Independently**: Develop Memory vector (Track A) / Reg vector (Track B), matrix, and fused operators independently and pass CANNJudge assessments
- **Tune to Peak Performance**: Use profiling and simulation tools to pinpoint bottlenecks, apply best practices for iterative optimization, and produce data-driven reports
- **Integrate Seamlessly**: Integrate custom operators into PyTorch single-operator (eager) calls as well as AclGraph/GE computation graphs
- **Leverage AI Tools Effectively**: Use CANN Bot to accelerate development and troubleshooting, with mandatory manual verification of all AI-generated code
- **Engage with Open Source**: Participate in open-source collaboration via embodied AI SIG community practical tasks (submitting and merging PRs)

### 2.3 Course Content Planning

| Module | Lectures | Core Content | Key Deliverable |
|--------|----------|--------------|-----------------|
| Introduction to AI Computing and LLM Training & Inference | Lectures 1–5 | Ascend ecosystem and CANN architecture; LLM training (pre-training / SFT / RL); deployment and inference (Qwen3-1.7B); debugging, tuning, and best practices (graph integration / PD disaggregation / KV pooling / automatic fusion) | End-to-end Qwen3 training & inference execution + performance analysis assignment |
| Ascend C Operator Programming (Dual Tracks) | Lectures 6–14 | A2/A3: Programming model → Memory vector → Matrix → Fused → Debugging & tuning → PyTorch single-operator → Graph mode → CANN Bot; 950: Programming model → Reg vector → Matrix (Tensor API) → Fused + SIMT → Debugging & tuning → Optimization cases → Single-operator + Graph integration → Advanced SIMD & SIMT → CANN Bot | Independent vector / matrix / fused operator implementations + per-lecture judge assessments |
| Operator Integration and End-to-End Optimization | Lectures 15–16 | AddRmsNorm + QuantMatmul development (supporting Qwen3) → Qwen3 operator replacement and lab report → Open-source contribution | Three capstone project tasks |

---

## III. Prerequisites

### 3.1 Knowledge Prerequisites (Mandatory)

| Category | Requirements |
|----------|--------------|
| Programming Languages | **Proficient** in Python / C / C++ (pointers and memory management, structs, basic templates; operator development is primarily in C++) |
| System Operations | Linux command-line basics (directories / files / permissions / environment variables) |
| Mathematical Foundations | Linear algebra (matrix operations, tiled/blocked matrix multiplication concepts); familiarity with basic deep learning concepts |

### 3.2 Domain Prerequisites (Recommended)

- Preview the `quick_start/cann_basics` chapter in `cann-learning-hub` before class (AI fundamentals, NPU hardware architecture, CANN software stack);
- PyTorch basics (tensor operations, model definition, and `forward` pass, directly used in Lectures 2–5 and 11–12);
- Matrix multiplication dimension rules and tiling concepts (directly used in Lecture 8).

### 3.3 Environment Prerequisites

- **Online Environment (Recommended)**: CANNLab cloud development environment; training/inference labs require the corresponding hardware series environment;
- **Local Environment (Optional)**: Ascend development environment with CANN installed (Atlas A2/A3 or Ascend 950 series); when physical hardware is unavailable, simulation can be used to verify code correctness first;
- **Community Account (Required for Weeks 15–16 Open-Source Contribution)**: Register a GitCode account and configure SSH/HTTPS for PR submissions.

---

## IV. Teaching Schedule and Theory Slides (PPT) (16 Weeks, 2h Theory + 2h Practice per Lecture)

> Lecture titles align with the course content in the syllabus, and the "Courseware PPT" column contains relative links to slide files from this syllabus. Part 1 and Part 3 slides reside in `part1_introduction_to_ai_computing_and_llm_training_inference_practice_20h/` and `part3_llm_operator_development_and_inference_optimization_practice_8h/`, respectively. Part 2 (Ascend C Operator Programming) slides have been consolidated into the atomic course materials directory [`../../00_atomic_courses/04_ops_programming/01_ascendc/`](../../00_atomic_courses/04_ops_programming/01_ascendc/) (containing `a2a3/` and `ascend950/` subdirectories). Track A (Atlas A2/A3) and Track B (Ascend 950) may be selected individually or taught in parallel. The notation "2h+2h" denotes 2 credit hours of theory + 2 credit hours of paired practice.

### 4.1 Part 1: Introduction to AI Computing and LLM Training & Inference Practice (20 Hours, Weeks 1–5)

| Week | Lecture | Topic | Key Points | Courseware PPT |
|------|---------|-------|------------|----------------|
| 1 | Lecture 1 | Ascend AI Ecosystem and CANN Architecture Fundamentals | Overview of AI fundamentals; understanding the CANN software stack and architecture; quick start to PyTorch NPU development | 2h+2h, [artificial_intelligence_basics.pptx](../../00_atomic_courses/02_framework/01_overview/artificial_intelligence_basics.pptx) |
| 2 | Lecture 2 | How to Train LLMs Based on CANN | Fundamentals of model training; core differences among pre-training, Supervised Fine-Tuning (SFT), and Reinforcement Learning (RL); basic LLM training methods and workflows on CANN | 2h+2h, [2_llm_training_with_cann.pptx](./part1_introduction_to_ai_computing_and_llm_training_inference_practice_20h/2_llm_training_with_cann.pptx) |
| 3 | Lecture 3 | How to Deploy and Run Inference for LLMs Based on CANN | Basic concepts and application scenarios of model inference; mastering fundamental LLM deployment and inference implementation | 2h+2h, [3_llm_deployment_and_inference_with_cann.pptx](./part1_introduction_to_ai_computing_and_llm_training_inference_practice_20h/3_llm_deployment_and_inference_with_cann.pptx) |
| 4 | Lecture 4 | LLM Training & Inference Optimization Practice with CANN (1): Overview and Graph-Mode Inference Optimization | Panorama and methodology of training/inference optimization; principles of operator graph integration, graph-mode inference optimization practice, and performance comparison | 2h+2h, [4_1 Optimization Overview](./part1_introduction_to_ai_computing_and_llm_training_inference_practice_20h/4_1_llm_inference_optimization_overview_with_cann.pptx), [4_2 Graph-Mode Inference Optimization](./part1_introduction_to_ai_computing_and_llm_training_inference_practice_20h/4_2_llm_inference_optimization_via_operator_graph_integration.pptx) |
| 5 | Lecture 5 | LLM Training & Inference Optimization Practice with CANN (2): PD Disaggregation, KV Pooling & Automatic Operator Fusion Training | Prefill-Decode (PD) disaggregation architecture; KV pooling principles and inference optimization practice; automatic operator fusion principles and training practice | 2h+2h, [4_3 PD Disaggregation & KV Pooling](./part1_introduction_to_ai_computing_and_llm_training_inference_practice_20h/4_3_llm_inference_optimization_practice_with_cann_pd_disaggregation_and_kv_pooling.pptx), [4_4 Automatic Fusion Training](./part1_introduction_to_ai_computing_and_llm_training_inference_practice_20h/4_4_llm_training_optimization_practice_with_cann_automatic_operator_fusion.pptx) |

### 4.2 Part 2 · Track A (Atlas A2/A3 Series): Ascend C Operator Programming Model and Practice (36 Hours, Weeks 6–14)

| Week | Lecture | Topic | Key Points | Courseware PPT |
|------|---------|-------|------------|----------------|
| 6 | Lecture 6 | Introduction to Heterogeneous Computing & Operator Programming; Ascend C SIMD Operator Programming Model | Positioning and core features of Ascend C; composition and basic interaction flow of heterogeneous computing systems; core elements of the programming model (kernel function definition, multi-level memory management, synchronization mechanisms, operator taxonomy, and multi-tier programming APIs); full compilation (including simulation) and execution flow; quick start to SIMD operator development | 2h+2h, [01 Introduction](../../00_atomic_courses/04_ops_programming/01_ascendc/a2a3/01_a2a3_heterogeneous_computing_and_ascend_c_operator_programming_introduction.pptx), [02 SIMD Programming Model](../../00_atomic_courses/04_ops_programming/01_ascendc/a2a3/02_a2a3_ascend_c_simd_programming_model.pptx) |
| 7 | Lecture 7 | Ascend C SIMD Memory Vector Programming | Core concepts of Memory vector programming (Unified Buffer [UB], queues, and data movement); masking and tail-block handling; fundamentals of developing operators with Memory vector APIs | 2h+2h, [03 Memory Vector Programming](../../00_atomic_courses/04_ops_programming/01_ascendc/a2a3/03_a2a3_ascend_c_simd_memory_vector_operator_programming.pptx) |
| 8 | Lecture 8 | Ascend C SIMD Matrix Programming | Core concepts and use cases of matrix programming (Cube Unit, matrix tiling, data layout); complete GEMM development workflow | 2h+2h, [04 Matrix Programming](../../00_atomic_courses/04_ops_programming/01_ascendc/a2a3/04_a2a3_ascend_c_simd_matrix_operator_programming.pptx) |
| 9 | Lecture 9 | Ascend C SIMD Fused Operator Programming | Core principles and basic concepts of operator fusion; manual/automatic decoupled AIC/AIV programming implementation methods | 2h+2h, [05 Fused Operator Programming](../../00_atomic_courses/04_ops_programming/01_ascendc/a2a3/05_a2a3_ascend_c_simd_fused_operator_programming.pptx) |
| 10 | Lecture 10 | Ascend C Operator Debugging, Tuning, and Best Practices | Common functional debugging methods and issue localization workflows; using performance profiling and analysis tools; fundamental methodology for operator performance tuning; debugging and optimizing common performance bottlenecks in SIMD operators | 2h+2h, [06 Debugging, Tuning & Best Practices](../../00_atomic_courses/04_ops_programming/01_ascendc/a2a3/06_a2a3_ascend_c_operator_debugging_tuning_and_best_practices.pptx) |
| 11 | Lecture 11 | Ascend C PyTorch Single-Operator Invocation and Practice | Principles and methods of PyTorch single-operator invocation; operator registration and binding; invocation verification and testing | 2h+2h, [07 PyTorch Single-Operator Call](../../00_atomic_courses/04_ops_programming/01_ascendc/a2a3/07_a2a3_ascend_c_operator_pytorch_single_operator_call.pptx) |
| 12 | Lecture 12 | Integrating Ascend C into GE, AclGraph, and PyTorch Graph Mode | Core concepts of GE, AclGraph, and PyTorch graph mode; complete workflow for integrating Ascend C operators into graph mode; end-to-end verification | 2h+2h, [08 Graph Mode Integration](../../00_atomic_courses/04_ops_programming/01_ascendc/a2a3/08_a2a3_ascend_c_operator_graph_integration_pytorch_aclgraph_ge.pptx) |
| 13 | Lecture 13 | Ascend C Operator Optimization Practice | Hands-on performance optimization practice for Ascend C operators | 2h+2h, [Ascend C Operator Optimization Practice] (TBD) |
| 14 | Lecture 14 | Ascend C Operator Development and Practice with CANN Bot | Basic concepts and core capabilities of CANN Bot; Agent-assisted automated operator development and optimization methods | 2h+2h, [CANN Bot](../../01_bootcamp/two_days_course/05_cannbot_highlights_open_source_community_edition_0.5h.pptx) (temporarily shared from the Bootcamp slides) |

### 4.3 Part 2 · Track B (Ascend 950 Series): Ascend C Operator Programming Model and Practice (36 Hours, Weeks 6–14)

| Week | Lecture | Topic | Key Points | Courseware PPT |
|------|---------|-------|------------|----------------|
| 6 | Lecture 6 | Introduction to Heterogeneous Computing & Operator Programming; Ascend C SIMD Operator Programming Model | Same as Track A Lecture 6; overview of the dual SIMD & SIMT execution models | 2h+2h, [01 Introduction](../../00_atomic_courses/04_ops_programming/01_ascendc/ascend950/Ascend950_01_heterogeneous_computing_and_ascend_c_operator_programming_introduction.pptx), [02_1 Programming Model](../../00_atomic_courses/04_ops_programming/01_ascendc/ascend950/Ascend950_02_ascend_c_simd_programming_1_programming_model.pptx) |
| 7 | Lecture 7 | Ascend C SIMD Reg Vector Programming | Core concepts and advantages of Reg vector programming (register-level computation); fundamentals of developing Reg vector operators using C API, Tensor API, and Basic API | 2h+2h, [02_2 Reg Vector](../../00_atomic_courses/04_ops_programming/01_ascendc/ascend950/Ascend950_02_ascend_c_simd_programming_2_reg_vector_operator.pptx) |
| 8 | Lecture 8 | Ascend C SIMD Matrix Programming (Tensor API) | Matrix operator development with Tensor API; matrix tiling and data layout; GEMM implementation workflow | 2h+2h, [02_3 Matrix Operator](../../00_atomic_courses/04_ops_programming/01_ascendc/ascend950/Ascend950_02_ascend_c_simd_programming_3_matrix_operator.pptx) |
| 9 | Lecture 9 | Ascend C SIMD Fused Operator Programming; Ascend C SIMT Programming Model | Core ideas and implementation of operator fusion; SIMT execution model and thread-level programming; comparison of SIMD vs. SIMT use cases | 2h+2h, [02_4 Fused Operator](../../00_atomic_courses/04_ops_programming/01_ascendc/ascend950/Ascend950_02_ascend_c_simd_programming_4_fused_operator.pptx), [03 SIMT Programming](../../00_atomic_courses/04_ops_programming/01_ascendc/ascend950/Ascend950_03_ascend_c_simt_programming.pptx) |
| 10 | Lecture 10 | Ascend C Operator Debugging, Tuning, and Best Practices | Common functional debugging methods and issue localization workflows; using performance profiling and analysis tools; debugging and optimizing common performance bottlenecks in SIMD & SIMT operators | 2h+2h, [04 Debugging, Tuning & Best Practices](../../00_atomic_courses/04_ops_programming/01_ascendc/ascend950/Ascend950_04_ascend_c_operator_debugging_tuning_and_best_practices.pptx) |
| 11 | Lecture 11 | Ascend C SIMD & SIMT Operator Optimization Cases | Case studies of typical SIMD operator performance optimization; SIMD/SIMT hybrid operator optimization strategies and practice; general methods and practical techniques for operator performance tuning | 2h+2h, [05 Optimization Cases](../../00_atomic_courses/04_ops_programming/01_ascendc/ascend950/Ascend950_05_ascend_c_simd_simt_typical_operator_optimization_cases.pptx) |
| 12 | Lecture 12 | Ascend C PyTorch Single-Operator Call and Graph Mode Integration (GE, AclGraph, PyTorch) | Principles and methods of PyTorch single-operator invocation; complete workflow for integrating operators into GE, AclGraph, and PyTorch graph mode; end-to-end verification | 2h+2h, [06 PyTorch Single-Operator Call](../../00_atomic_courses/04_ops_programming/01_ascendc/ascend950/Ascend950_06_ascend_c_operator_pytorch_single_operator_call.pptx), [09 Graph Mode Integration](../../00_atomic_courses/04_ops_programming/01_ascendc/ascend950/Ascend950_09_ascend_c_operator_graph_integration_pytorch_aclgraph_ge.pptx) |
| 13 | Lecture 13 | Advanced Ascend C SIMD and SIMT Programming | Advanced Ascend C programming features and applicable scenarios; typical methods and implementation techniques for SIMD/SIMT hybrid programming | 2h+2h, [07 Advanced SIMD & SIMT Programming](../../00_atomic_courses/04_ops_programming/01_ascendc/ascend950/Ascend950_07_ascend_c_simd_simt_advanced_programming.pptx) |
| 14 | Lecture 14 | Ascend C Operator Development and Practice with CANN Bot | Same as Track A Lecture 14 | 2h+2h, [CANN Bot](../../01_bootcamp/two_days_course/05_cannbot_highlights_open_source_community_edition_0.5h.pptx) (temporarily shared from the Bootcamp slides) |

### 4.4 Part 3: LLM Operator Development and Inference Optimization Practice (8 Hours, Weeks 15–16)

| Week | Lecture | Topic | Key Points | Courseware PPT |
|------|---------|-------|------------|----------------|
| 15–16 | Lectures 15–16 | Inference Model Operator Integration and End-to-End Optimization Practice | Independently develop at least 1 vector operator and 1 matrix operator, integrate them into an inference model for end-to-end optimization practice, and participate in open-source contributions aligned with CANN embodied AI SIG community tasks | Project practice 8h, [final_project.pptx](./part3_llm_operator_development_and_inference_optimization_practice_8h/final_project.pptx) |

---

## V. Hands-On Practice per Lecture (Hosted on CANN-Learning-Hub)

> Hands-on practice for each lecture is hosted via guided notebooks in [cann-learning-hub](https://gitcode.com/cann/cann-learning-hub/), paired with theory lectures and progressing through "Guided Walkthrough → Variant Modification → Independent Implementation → Automated Judge". The "Practice Path" column lists actual directories under `quick_start/` and `tutorials/` in this tutorial repository; Track B-specific practice paths are TBD.

### 5.1 Part 1: Introduction to AI Computing and LLM Training & Inference

| Lecture | Practice Topic | Practice Content | Practice Path (`cann-learning-hub`) |
|---------|----------------|------------------|-------------------------------------|
| Lecture 1 | First Experience with NPU Environment | **Easy**: Guided walkthrough of the 4 `cann_basics` notebooks; **Medium**: Re-run the same tutorials in MindStudio and compare; **Hard**: Hand-draw the 4-layer CANN architecture diagram and annotate layers covered in this course | `quick_start/cann_basics/` |
| Lecture 2 | LLM Training Practice | **Easy**: Guided walkthrough of the SFT chapter; **Medium**: Fine-tune on a different dataset; **Hard**: Compare resource utilization across pre-training / SFT / RL and write a report | `tutorials/sft_training_pipeline`, `tutorials/rl_training_pipeline` |
| Lecture 3 | Baseline LLM Inference | **Easy**: Run baseline inference end to end; **Medium**: Switch to another model for inference and accuracy verification; **Hard**: Perform ATC offline compilation and compare latency against online inference | `tutorials/llm_inference/qwen3_1.7B` |
| Lectures 4–5 | Debugging and Tuning Practice | **Easy**: Guided walkthrough of the Profiling chapter; **Medium**: Identify the Top-3 operators and explain their bottleneck types (compute-bound vs. memory-bound); **Hard**: Conduct A/B benchmarking of PD disaggregation & KV pooling and write an optimization report | `tutorials/llm_inference/qwen3_1.7B` |

### 5.2 Part 2 · Track A (Atlas A2/A3)

| Lecture | Practice Topic | Practice Content | Practice Path (`cann-learning-hub`) |
|---------|----------------|------------------|-------------------------------------|
| Lecture 6 | Ascend C Quick Start | **Easy**: Guided walkthrough of the introduction module; **Medium**: Modify example kernel function parameters and run in simulation; **Hard**: Execute the complete compilation pipeline and explain artifacts at each stage | `tutorials/ascendc_operator_development_light/01_basic_overview` |
| Lecture 7 | Memory Vector Programming | **Easy**: Vector operator walkthrough (`Add`); **Medium**: Modify `Add` into a `Softmax` or subtraction variant; **Hard**: Generalized `Add` operator judge task (arbitrary `data_len`, including tail-block masking) | `tutorials/ascendc_operator_development_light/02_AscendC_basic` |
| Lecture 8 | Matrix Operator Programming | **Easy**: Basic `Matmul` walkthrough; **Medium**: Modify tiling parameters and compare performance; **Hard**: `Matmul` judge task (achieving x% of baseline performance) | `tutorials/ascendc_operator_development_light/03_simple_operator_practice` |
| Lecture 9 | Fused Operator Programming | **Easy**: Fused operator development walkthrough; **Medium**: Manual decoupled AIC/AIV refactoring; **Hard**: Fuse `Matmul+LeakyRelu` and benchmark memory-access savings | `tutorials/ascendc_operator_development_light/03_simple_operator_practice` |
| Lecture 10 | Debugging & Tuning in Practice | **Easy**: Profiling/simulation tuning walkthrough; **Medium**: Interpret profiling reports and identify bottlenecks; **Hard**: Diagnose a slow operator and optimize it to meet targets (with before/after metrics) | `tutorials/ascendc_operator_development_light/04_debug` |
| Lecture 11 | PyTorch Single-Operator Call | **Easy**: Single-operator invocation walkthrough; **Medium**: Register and invoke a custom operator; **Hard**: Produce a dual accuracy/performance verification report | `tutorials/ascendc_operator_development_light/02_AscendC_basic` |
| Lecture 12 | Graph Mode Integration | **Easy**: Graph integration workflow walkthrough; **Medium**: Integrate and verify a custom operator in graph mode; **Hard**: Integrate an operator into the PyTorch–AclGraph–GE pipeline and perform end-to-end verification | `tutorials/ascendc_operator_development_light/02_AscendC_basic` |
| Lecture 13 | Ascend C Operator Optimization Practice | TBD | `tutorials/ascendc_operator_development` |
| Lecture 14 | Intelligent Development with CANN Bot | **Easy**: CANNBot tutorial walkthrough; **Medium**: Generate an operator with the Agent and manually verify it; **Hard**: Complete one judge problem via a generate–verify–optimize closed loop | `tutorials/CANNBot` |

### 5.3 Part 2 · Track B (Ascend 950)

| Lecture | Practice Topic | Practice Content | Practice Path (`cann-learning-hub`) |
|---------|----------------|------------------|-------------------------------------|
| Lecture 6 | Ascend C Quick Start | **Easy**: Guided walkthrough of the introduction module; **Medium**: Modify example kernel function parameters and run in simulation; **Hard**: Execute the complete compilation pipeline and explain artifacts at each stage | TBD |
| Lecture 7 | Reg Vector Programming | **Easy**: Reg vector operator walkthrough (`Add`); **Medium**: Modify `Add` into a `Softmax` or subtraction variant; **Hard**: Generalized `Add` operator judge task (arbitrary `data_len`, including tail-block masking) | TBD |
| Lecture 8 | Matrix Programming (Tensor API) | **Easy**: Tensor API matrix operator walkthrough (`Matmul`); **Medium**: Modify tiling parameters and compare performance; **Hard**: `Matmul` judge task (achieving x% of baseline performance) | TBD |
| Lecture 9 | Fusion and SIMT Programming | **Easy**: Fused operator and SIMT module walkthrough; **Medium**: Implement a SIMT `Gather` operator; **Hard**: `Matmul+LeakyRelu` fusion judge task | TBD |
| Lecture 10 | Debugging & Tuning in Practice | **Easy**: Profiling/simulation tuning walkthrough; **Medium**: Interpret profiling reports and identify bottlenecks; **Hard**: Diagnose a slow operator and optimize it to meet targets (with before/after metrics) | TBD |
| Lecture 11 | SIMD & SIMT Optimization Cases | **Easy**: Optimization case walkthrough; **Medium**: Reproduce one SIMD/SIMT hybrid optimization; **Hard**: Select an operator for extreme optimization and compete on the class leaderboard | TBD |
| Lecture 12 | Single-Operator Call and Graph Integration | **Easy**: Single-operator call / graph integration walkthrough; **Medium**: Register, invoke, and graph-verify a custom operator; **Hard**: Integrate an operator into PyTorch–AclGraph–GE and verify end to end | TBD |
| Lecture 13 | Advanced SIMD & SIMT Programming | **Easy**: Hybrid programming walkthrough; **Medium**: Re-implement a SIMD problem using SIMT; **Hard**: Optimize a non-contiguous memory access operator (`Gather`/`Scatter` family) | TBD |
| Lecture 14 | Intelligent Development with CANN Bot | **Easy**: CANNBot tutorial walkthrough; **Medium**: Generate an operator with the Agent and manually verify it; **Hard**: Complete one judge problem via a generate–verify–optimize closed loop | `tutorials/CANNBot` |

### 5.4 Part 3: End-to-End Optimization Practice

| Lecture | Practice Topic | Practice Content | Practice Path (`cann-learning-hub`) |
|---------|----------------|------------------|-------------------------------------|
| Lectures 15–16 | Capstone Project | **Easy**: Develop `AddRmsNorm` (vector) + `QuantMatmul` (matrix) operators with functional support for Qwen3; **Medium**: Replace the original operators in Qwen3, verify correctness, and write a lab report; **Hard**: End-to-end performance optimization + embodied AI SIG community practical task / open-source contribution (merged PR) | — (Judge problems and assignments hosted on CANNJudge; see Section VI) |

---

## VI. After-Class Exercises and Assignments (Hosted on CANNJudge)

> After-class exercises provide immediate reinforcement after each lecture (online question bank / judge), mini-assignments validate hands-on deliverables (auto-graded: Easy = guided walkthrough passing / Medium = variant modification / Hard = independent implementation), and the capstone project serves as the final course deliverable. **CANNJudge problem links for most lectures' exercises, mini-assignments, and auto-graded capstone tasks are currently missing** and will be added once the platform launches (see the "CANNJudge Link" column in Section 6.1).

### 6.1 Per-Lecture Exercises and Mini-Assignments

> The "Reference Resources" column lists specific reference sources based on each lecture's content and **they do not all reside in the same repository**: unprefixed relative paths point to the `examples/` directory of the CANN `asc-devkit` repository (<https://gitcode.com/cann/asc-devkit/tree/master/examples>, mainly operator development assignments); paths prefixed with `learning-hub:` point to the `cann-learning-hub` tutorial repository (<https://gitcode.com/cann/cann-learning-hub/>, mainly training/inference, toolchain, and tutorial assignments); assignments without reference resources are marked `—`. For Lectures 6–14, **A = Track A (Atlas A2/A3), B = Track B (Ascend 950)**.

| Lecture | After-Class Exercises (CANNJudge Question Bank) | Mini-Assignment (CANNJudge Auto-Graded) | Reference Resources | CANNJudge Link |
|---------|-------------------------------------------------|-----------------------------------------|---------------------|----------------|
| Lecture 1 | Conceptual questions on the Ascend ecosystem and CANN layered architecture | PyTorch NPU introductory hands-on exercise | learning-hub: `quick_start/cann_basics/` | TBD |
| Lecture 2 | Conceptual questions on core differences among pre-training / SFT / RL | Reuse an SFT checkpoint to run an interpretable short Wordle GRPO sprint | learning-hub: `tutorials/sft_training_pipeline`, `tutorials/rl_training_pipeline` | TBD |
| Lecture 3 | Conceptual questions on CANN deployment and inference workflow | Deploy the Qwen3-1.7B model on CANNLab | learning-hub: `tutorials/llm_inference/qwen3_1.7B` | TBD |
| Lectures 4–5 | Inference optimization matching questions (scenario → optimization technique) | Perform preliminary performance analysis on the Qwen3 model | learning-hub: `tutorials/llm_inference/qwen3_1.7B` | TBD |
| Lecture 6 | Ascend C operator quick start | SIMD Hello World & `Add` operator quick start | A: `01_simd_cpp_api/00_introduction`; B: `02_simd_c_api/00_introduction` | TBD |
| Lecture 7 | Ascend C vector operator programming | `Add` and `Softmax` operator judge tasks | A: `01_simd_cpp_api/00_introduction`; B: `01_simd_cpp_api/07_tensor_api/experimental/reg_vector_compute` | TBD |
| Lecture 8 | Ascend C matrix operator programming | `Matmul` operator judge task | A: `01_simd_cpp_api/00_introduction`; B: `01_simd_cpp_api/07_tensor_api` | TBD |
| Lecture 9 | Ascend C fused operator programming | `Matmul+LeakyRelu` operator judge task | A: `01_simd_cpp_api/00_introduction/03_fusion_operation/matmul_leakyrelu_basic_api`; B: `01_simd_cpp_api/07_tensor_api`, `03_simt_api` | [MatmulLeakyRelu](https://cannjudge.cn/public/vector/matmulleakyrelu) |
| Lecture 10 | Debugging toolchain exercises (Profiling / simulation) | Profiling usage, simulation performance statistics, and SIMD operator best practices | A/B: `01_simd_cpp_api/01_utilities/04_profiling`, `01_simd_cpp_api/01_utilities/08_simulator`, `01_simd_cpp_api/05_best_practices` | TBD |
| Lecture 11 | Ascend C operator invocation | PyTorch single-operator invocation practice | A: `01_simd_cpp_api/02_features/00_framework/00_pytorch`; B: TBD | TBD |
| Lecture 12 | AclGraph / GE graph integration workflow questions | Ascend C operator graph integration practice | A/B: `01_simd_cpp_api/02_features/00_framework/00_pytorch`, `04_aclgraph`, `03_ge` | TBD |
| Lecture 13 | Ascend C operator optimization practice | TBD | TBD | TBD |
| Lecture 14 | Conceptual questions on CANN Bot features | Develop `AddRmsNorm` assisted by CANN Bot | A/B: learning-hub: `tutorials/CANNBot` | TBD |
| Lectures 15–16 | — (Capstone sprint) | — (Proceed to capstone project) | — | — |

> **Track B (Ascend 950) Mini-Assignment Differences**: Lecture 9 covers `Matmul+LeakyRelu` and SIMT `Gather` operators; Lecture 10 covers Profiling usage, simulation performance statistics, and SIMD & SIMT operator best practices; Lecture 12 covers PyTorch single-operator invocation practice and Ascend C operator graph integration practice; Lecture 13 covers `Gather` and `Add` hybrid programming; Lecture 11 is TBD.

### 6.2 Capstone Project (Three Tasks)

| Task | Tier | Description | Evaluation Criteria |
|------|------|-------------|---------------------|
| **Task 1** | **Mandatory** | Develop vector operator **AddRmsNorm** and matrix operator **QuantMatmul** to support the Qwen3 model with end-to-end functional execution | Pass CANNJudge assessments (functional correctness) |
| **Task 2** | **Mandatory** | **Replace the original operators in the Qwen3 model** with the newly developed `AddRmsNorm` and `QuantMatmul` operators, and submit a lab report (covering task overview, environment setup, operator development and model integration process, inference results, and reflection) | End-to-end full-model integration and execution + lab report quality |
| **Task 3** | **Open-Source Contribution** | Submit a PR to an open-source repository (e.g., **CANN Embodied-AI SIG repository**) and have it merged | PR submission and merge record |

---

## VII. Study Recommendations

### 7.1 Learning Pace

- **Part 1 (Lectures 1–5)**: Establish the "Training → Inference → Tuning" problem domain, focusing on end-to-end LLM training/inference workflows and performance optimization methods; complete `cann-learning-hub` exercises and CANNJudge assignments on schedule each week
- **Part 2 (Lectures 6–14)**: Build the "Operator Development" skill domain progressively by lecture: Introduction → Vector → Matrix → Fusion → Tuning → Framework Integration → Engineering → Agent; advance guided tutorials (`learning-hub`) and auto-graded assignments (`CANNJudge`) in tandem
- **Part 3 (Lectures 15–16)**: Converge into the "Operator Development + Model Integration/Replacement + End-to-End Optimization" project domain, synthesizing skills from the first two parts

### 7.2 Keys to Success

1. **Choose the Track That Fits You**: Beginners to Ascend C are advised to start with Track A (A2/A3, comprehensive documentation, lower barrier to entry); learners with SIMD experience or interest in the latest architectural features should choose Track B (Ascend 950, supporting dual SIMD/SIMT modes); advanced learners may compare both tracks to deepen understanding of architectural evolution
2. **Pair Tutorials with Judge Assessments**: Guided tutorials build familiarity ("can you follow along?"), while judge problems test independent mastery ("is it correct and fast?")—never stop at tutorials without completing judge tasks
3. **Start the Capstone Project Early**: Recommended timeline—select your topic by Week 10, complete both operators and functional verification before Week 12 (Task 1) → complete Qwen3 operator replacement and end-to-end verification in Weeks 13–14 (Task 2) → refine the lab report and pursue open-source contribution in Weeks 15–16 (Task 3)
4. **Make Full Use of Debugging Tools and Simulation**: Use simulation to verify functional correctness when hardware is unavailable, but collect performance benchmarks on real hardware
5. **Always Manually Verify AI-Assisted Code**: CANN Bot can assist with code generation, error analysis, and optimization suggestions, but all AI-generated code must be manually verified for correctness and performance

### 7.3 Follow-Up Learning Paths

After completing this course, learners may choose specialized directions based on their interests:

| Direction | Recommended Path | Goal |
|-----------|------------------|------|
| **Alternative Architecture Track** | Track A learners supplement with 950 (SIMD programming model → Reg vector → Matrix/Fusion → SIMT → Hybrid programming); Track B learners supplement with A2/A3 | Dual-platform operator development capability |
| **Extreme Operator Performance** | SIMD Best Practices (L4-10) → SIMT Best Practices (L4-11) → SIMD & SIMT Hybrid Programming (L4-12–13, unified across platforms) | Independently develop high-performance operators reaching 90%+ of theoretical peak |
| **Multi-Language Operator Paradigms** | PyPTO (L4-31–35) → TileLang (L4-36–40) → PyAsc (L4-41–44) | Master diverse operator programming paradigms |
| **LLM Systems** | Advanced training/inference optimization, distributed training, and inference serving | System-level LLM optimization expertise |

---

## VIII. Further Reading and References

| Resource | Link | Purpose |
|----------|------|---------|
| CANN Community Portal | <https://gitcode.com/cann> | CANN open-source community for all code and documentation |
| Ascend C API Implementation & Samples | <https://gitcode.com/cann/asc-devkit> | API source code, API usage examples, and reference operator implementations (repository for per-lecture reference resources) |
| Ascend C Programming Guide | <https://asc.gitcode.com> | Programming model, API usage, and best practices |
| CANN Operator Samples Repository | <https://gitcode.com/cann/cann-samples/tree/master/Samples/> | Reference operator implementations across domains |
| CANN Learning Hub | <https://gitcode.com/cann/cann-learning-hub/> | Full-stack tutorials and notebook exercises (hands-on assignment platform) |
| Textbook: *Ascend C Heterogeneous Parallel Programming* | <https://gitcode.com/HIT1920/AscendCBook> | Heterogeneous parallel programming textbook |
