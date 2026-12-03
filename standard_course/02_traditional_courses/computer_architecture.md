# *Computer Architecture* — Course Syllabus

> This document is the **standalone course implementation syllabus** for *Computer Architecture* (Traditional Courses Catalog · Course 1); see [README.md](./README.md) in this directory for the overall curriculum plan.
> Course alignment with reference entry (`traditional_courses.md` · Course 1): **Three-part structure** — Part 1: Traditional CPU Architecture + Part 2: "Computer Architecture Challenges in the AI Era" (**9 class hours, 3 sessions × 3 class hours**) + Part 3: Capstone Project; lecture slides reuse the [05_npu_architecture](../00_atomic_courses/04_ops_programming/05_npu_architecture/) slide decks, and assignments align with the Lecture 4 *Exercises & Capstone Project* slides — 8 short-answer exercises + hands-on capstone project (Qwen3-1.7B end-to-end deployment mandatory; `add_rms_norm` three-tier optional bonus, hosted on CANNJudge).
> **Slides Ready**: All three lecture decks are finalized (94 / 97 / 105 slides, including 15 embedded interactive slides, formatted in the Huawei course template); original drafts (Tsinghua template) are archived in `ref/` for provenance.

---

## 1. Basic Course Information

| Item | Details |
|------|---------|
| **Course Name** | Computer Architecture (Integrated Edition: Architectural Challenges in the AI Era) |
| **Course Type** | Traditional Course · Senior Undergraduate / Graduate Core Degree Course |
| **Schedule & Hours** | **13 full lectures × 135 minutes** (45'+5'+45'+5'+35' three-segment format) across a 16-week semester: Part 1 Traditional CPU Architecture (Lectures 1–8, 12–13) + Part 2 Architectural Challenges in the AI Era **9 class hours** (Lectures 9–11, 3 class hours each) + Part 3 Capstone Project |
| **Target Audience** | Senior undergraduate and graduate students who have completed Computer Organization |
| **Prerequisites** | Computer Organization (pipelining, memory hierarchy, datapath); C programming fundamentals; matrix multiplication |
| **Course Slides** | Corresponding PPTX decks under [05_npu_architecture/](../00_atomic_courses/04_ops_programming/05_npu_architecture/): [1_ai_era_challenges_to_computer_architecture](../00_atomic_courses/04_ops_programming/05_npu_architecture/1_ai_era_challenges_to_computer_architecture_V1.0.pptx) (94 slides), [2_npu_architecture_design_for_large_model_workloads](../00_atomic_courses/04_ops_programming/05_npu_architecture/2_npu_architecture_design_for_large_model_workloads_V1.0.pptx) (97 slides), [3_npu_performance_optimization_and_supernode_expansion](../00_atomic_courses/04_ops_programming/05_npu_architecture/3_npu_performance_optimization_and_supernode_expansion_V1.0.pptx) (105 slides) |
| **Hands-on Platform** | No dedicated in-class lab sessions (Learning-Hub labs not yet required); classroom interaction is supported by 15 embedded mini-quiz / discussion slides |
| **Assignment Platform** | CANNJudge + CANN-LearningHub (**aligned with the Lecture 4 *Exercises & Capstone Project* deck**: short-answer exercises + hands-on capstone project; see Section 6) |
| **Completion Criteria** | Three in-class artifacts (*Client Requirements Checklist*, *Vendor Defense Sheet*, *Final Design Checklist*) + Exercises (8 short-answer questions) + Capstone Project (**Qwen3-1.7B end-to-end deployment mandatory**, `add_rms_norm` three-tier optional bonus) + Final Exam (including 5–10 points of comprehensive CANN questions) |

---

## 2. Course Objectives & Curriculum Design

### 2.1 Three-Dimensional Objectives

| Dimension | Expected Outcomes |
|-----------|-------------------|
| **Knowledge Objectives** | ① Master traditional CPU architecture fundamentals (processors, memory hierarchy, interconnects, evaluation methodologies); ② Understand compute, memory, and memory-access characteristics of LLM workloads and quantitative modeling (Roofline); ③ Master the four-dimensional design logic of the Da Vinci architecture (three-core heterogeneous compute, software-managed memory, data movement, multi-level programming stack); ④ Master the four-dimensional performance optimization methodology (task scheduling, pipeline parallelism, memory access, computation) and supernode scaling |
| **Skill Objectives** | ① Use the Roofline model to determine compute vs. memory bounds and perform quantitative analysis for given workloads; ② Compare and select among CPU, GPU, and NPU architectures based on workload characteristics; ③ Perform structured "Diagnosis → Prescription → Prognosis" performance analysis from profiling reports (the clinical diagnosis method); ④ Read Ascend C tiling code and map it to the memory hierarchy and hardware execution units |
| **Competency Objectives** | Cultivate closed-loop client-vendor engineering thinking (Requirements → Architecture Proposal → Acceptance → Tuning); understand the two architectural philosophies of "implicit hardware management vs. explicit software management"; build habits of evidence-card debate and structured technical expression |

### 2.2 Graduate Competency Profile

Upon completing this course, students will be able to:

- **Map accurately**: Connect every LLM workload requirement to specific NPU architectural decisions (operator families → three heterogeneous compute units; KV Cache → software-managed memory; memory wall → dedicated data movement engines);
- **Calculate quantitatively**: Hand-calculate Roofline bounds, estimate tiling data movement volume, and derive Ring AllReduce communication volume;
- **Debate rigorously**: Conduct open-ended architectural debates such as "Is SIMT the end state?" using evidence cards and structured adjudication frameworks;
- **Diagnose precisely**: Given a profiling report (e.g., the Matmul 950 case reducing latency from 10742 us to 2800 us, +283.6%), produce a three-part diagnosis covering bottleneck localization, optimization path, and expected gain.

### 2.3 Curriculum Structure (Three Parts)

| Part | Lectures | Core Content | Key Deliverable |
|------|----------|--------------|-----------------|
| **Part 1: Traditional CPU Architecture** | 1–8, 12–13 | Preliminaries (Intro + metrics); Processor (In-order / SMT / O3·Superscalar); Memory (Cache / VM·TLB / RAID·Cloud·Cache-Free); Interconnect (NoC / CXL / RDMA / PCIe / HCCS); Misc (Security + other domains) | Traditional coursework and exams |
| **Part 2: Architectural Challenges in the AI Era** (9 class hours) | **9–11** | **2.1 Challenges of LLMs to Computer Architecture in the AI Era** (3h, Requirements Review) → **2.2 NPU Architecture Design for Large Model Workloads** (3h, Design Review) → **2.3 NPU Performance Optimization & Supernode Scaling** (3h, Acceptance & Tuning Review) | Three in-class artifacts (see Section 5.2) |
| **Part 3: Capstone Project** | End of Term | Exercises (8 short-answer questions) + Capstone Project (Qwen3-1.7B deployment mandatory + `add_rms_norm` three-tier bonus) + Final exam synthesis question | Final course grade |

---

## 3. Prerequisites

### 3.1 Technical Prerequisites (Required)

| Category | Requirements |
|----------|--------------|
| Architecture Fundamentals | Computer Organization: 5-stage pipeline and hazards, memory hierarchy (registers / cache / main memory), DMA concepts |
| Programming Languages | Basic C syntax (ability to read pointers and memory layouts; C/C++ fundamentals required for optional operator assignments) |
| Mathematics | Matrix multiplication and matrix blocking / tiling concepts |

### 3.2 Domain Prerequisites (Not Required)

- No prior AI / LLM background required — Part 1 of Lecture 2.1 builds up systematically from ChatGPT to DeepSeek;
- Recommended before Lecture 9: preview the `cann_basics` section of [cann-learning-hub Quick Start](../../quick_start) (`02_what_is_npu`, `03_what_is_cann`, ~30 minutes) to establish basic NPU/CANN vocabulary;
- Optional capstone operator tasks require Ascend C basics — after-class exercises follow a "guided → independent" progression (reusing Two-Day Launchpad Bootcamp materials).

### 3.3 Environment Prerequisites

- Classroom sessions focus on lectures and interactive activities with no mandatory in-class lab machines;
- Completing CANNJudge assignments requires either the CANNLab cloud development environment (browser-based, recommended) or a local Ascend environment with CANN 8.5.0+ deployed (Atlas A2/A3 series).

---

## 4. Teaching Schedule & Lecture Slides (PPT) (13 Full Lectures)

| Lecture | Module (Part) | Topic | Key Content | Lecture Slides |
|---------|---------------|-------|-------------|----------------|
| 1 | Part 1 | Intro + Evaluation Metrics | What is computer architecture; performance metrics (CPI/MIPS/power, ○ glimpse of TOPS/W) | Existing course slides |
| 2–4 | Part 1 | Processor: In-order / Multithreading / O3·Superscalar | 5-stage pipeline review, SMT, out-of-order and superscalar execution (○ foreshadowing "Why NPUs do not need O3") | Existing course slides |
| 5–8 | Part 1 | Memory: Cache×2 / VM·TLB / RAID·Cloud | VIPT, replacement policies, prefetcher/predictor, virtual memory, RAID, Cloud Storage, (Cache-Free) (◐ Lecture 6 contrast: prefetching vs. tiling) | Existing course slides |
| **9** | **Part 2 · 2.1** | **AI-Era Challenges of LLMs to Computer Architecture** (Requirements Review) | LLM workload profiling + Roofline + CPU→GPU SIMT + structured debate | 3 class hours, [1_ai_era_challenges_to_computer_architecture](../00_atomic_courses/04_ops_programming/05_npu_architecture/1_ai_era_challenges_to_computer_architecture_V1.0.pptx) (94 slides / 6 Parts) |
| **10** | **Part 2 · 2.2** | **NPU Architecture Design for Large Model Workloads** (Design Review) | Three-core heterogeneous compute + software-managed memory + data movement + programming stack + vendor defense | 3 class hours, [2_npu_architecture_design_for_large_model_workloads](../00_atomic_courses/04_ops_programming/05_npu_architecture/2_npu_architecture_design_for_large_model_workloads_V1.0.pptx) (97 slides / 5 Parts) |
| **11** | **Part 2 · 2.3** | **NPU Performance Optimization & Supernode Scaling** (Acceptance & Tuning Review) | Four-dimensional optimization methodology + Matmul 950 clinical case study + supernode evolution | 3 class hours, [3_npu_performance_optimization_and_supernode_expansion](../00_atomic_courses/04_ops_programming/05_npu_architecture/3_npu_performance_optimization_and_supernode_expansion_V1.0.pptx) (105 slides / 7 Parts) |
| 12 | Part 1 | Interconnect: NoC / CXL / RDMA / PCIe / HCCS | Interconnect taxonomy and case studies (harvesting the Lecture 11 supernode framework) | Existing course slides (◐) |
| 13 | Part 1 | Misc: Security + Other Fields + Wrap-up | Security, cloud/quantum/unary computing + course-wide synthesis | Existing course slides (○) |

> **Key Scheduling Notes:**
> - Lectures 1–8 and 12–13 form the traditional core (10 full lectures using existing slides), with CANN lightly woven in via ○ mentions and ◐ contrasts — each appearance first poses a computer architecture problem, then presents the CANN response;
> - Lectures 9–11 are the three dedicated core lectures (3 class hours each), mapping 1-to-1 to the three PPTX decks in `05_npu_architecture`; the supernode framework introduced in Lecture 11 is synthesized in Lecture 12 (Interconnect);
> - Artifacts for the three lectures are completed in class — each lecture's output serves as the next lecture's input (see Section 5.2).

---

## 5. Practical & Interactive Activities (Embedded Interactive Slides)

> This course has no separate in-class lab sessions. Practical learning consists of three components: **Pre-Class Preview** (`quick_start` Notebooks) + **In-Class Interaction** (15 embedded mini-quizzes and discussions in the slides) + **Capstone Project Lab** (hosted on CANNJudge; see Section 6).

### 5.1 Pre-Class Preview (Before Lecture 9)

| Stage | Activity | Resource Path |
|-------|----------|---------------|
| Pre-Class Preview | Core NPU/CANN vocabulary (hardware architecture, software stack, ~30 minutes) | [quick_start/cann_basics](../../quick_start/cann_basics/) (`02_what_is_npu`, `03_what_is_cann`) |

### 5.2 In-Class Interactions (Lectures 9–11, Embedded in Lecture Slides)

| Lecture | Format | Activity | Artifact |
|---------|--------|----------|----------|
| 9 | Teardown Poll + Structured Debate | A100 teardown cognitive-conflict poll (mandatory opener); pro/con evidence-card debate on "Is SIMT the end state?" | *Client Requirements Checklist* |
| 10 | Vendor Defense One-Minute Paper | Point-by-point requirements-to-architecture response, with one sentence per dimension on the "biggest risk and trade-off" | *Vendor Defense Sheet* |
| 11 | Clinical Case Diagnosis | Three-stage group diagnosis ("Diagnosis → Prescription → Prognosis") on the Matmul 950 case (10742 us → 2800 us) | *Final Design Checklist* |

> The three artifacts form a continuous chain (Requirements → Design → Tuning) retained through the end of the term as part of continuous assessment. Optional capstone operator tasks require Ascend C basics — after-class exercises follow a "guided → independent" gradient (reusing Two-Day Launchpad Bootcamp materials).

---

## 6. Exercises & Capstone Project (Hosted on CANNJudge)

> The assignment framework aligns with the companion Lecture 4 *Exercises & Capstone Project* deck (`4_4 Exercises & Capstone Project.pptx`): **Exercises** consist of 8 short-answer questions (mapped across the three lectures and assigned progressively); the **Capstone Project** is hands-on — the mandatory tier is **end-to-end Qwen3-1.7B deployment**, while the three optional bonus tiers form an `add_rms_norm` progression chain ("Functional Correctness → Performance Optimization → Model Integration"), hosted on CANNJudge and sharing the same origin as Tasks 2–4 of the Two-Day Launchpad Bootcamp.

### 6.1 Exercises (8 Short-Answer Questions Across Three Lectures)

| # | Question Focus | Corresponding Lecture |
|---|----------------|-----------------------|
| 1 | **Architecture & Operator Characteristics**: Using DeepSeek V4.1 long-context Prefill as an example, list three core operators and their tensor shapes, and classify each as compute-bound or memory-bound using Arithmetic Intensity | Lecture 1 (Session 9) |
| 2 | **SIMT Limitations & Architectural Evolution**: Analyze the limitations of SIMT under dynamic LLM workloads; trace the evolution of NVIDIA Tensor Cores from Volta to Hopper, explaining how new features such as TMA challenge the traditional SIMT programming paradigm and how architectures respond | Lecture 1 (Session 9) |
| 3 | **FlashAttention Hardware-Software Co-Design**: Trace the core evolution from FlashAttention v1 to v3; analyze the hardware motivations behind each version's changes (e.g., IO-aware tiling, asynchronous pipelining) from an architectural perspective, and discuss transferable lessons for optimizing other memory-bound operators | Lecture 1 (Session 9) |
| 4 | **Heterogeneous Computing Interaction**: Using the vector Add operator as an example, describe the complete task-dispatch interaction sequence in CPU + NPU/GPU heterogeneous computing; clarify Host vs. Device responsibilities, and identify performance bottlenecks (such as launch overhead) and optimization directions | Lectures 1–2 (Sessions 9–10) |
| 5 | **SIMD vs. SIMT Programming Comparison**: Using the Add operator, compare and contrast the SIMD and SIMT programming models | Lectures 1–2 (Sessions 9–10) |
| 6 | **AI Core Architectural Evolution**: Using Add + Gather (non-contiguous memory access) as an example, compare AI Core architectural changes between Ascend A2/A3 and Ascend 950; justify the necessity of introducing SIMT based on dynamic LLM workload characteristics, and explain the design advantages of a "SIMD-primary, SIMT-auxiliary" hybrid approach | Lecture 2 (Session 10) |
| 7 | **Operator Performance Optimization Strategies**: Using the FlashAttention operator on NPU as an example, systematically organize common AI Core operator optimization techniques and practical strategies across four dimensions: data tiling, multi-stage pipeline parallelism, explicit memory-access optimization, and compute instruction fusion | Lecture 3 (Session 11) |
| 8 | **Hardware-Software Co-Design for AI Chips (Essay)**: Discuss how to design an AI chip that balances extreme LLM performance demands with strong programmability — covering core LLM computational demands, the tension between performance and usability, hardware-software co-design case studies, and future architectural directions | Synthesis of All 3 Lectures |

### 6.2 Capstone Project (Hands-on Tasks · Hosted on CANNJudge)

| Task | Tier | Description | Evaluation Criteria |
|------|------|-------------|---------------------|
| Task 1 · Deploy & Run Qwen3-1.7B | **Mandatory** | Deploy and run the `qwen3-1.7b` model end-to-end; refer to [tutorials/llm_inference/qwen3_1.7B](../../tutorials/llm_inference/qwen3_1.7B/) (chapter guide → baseline inference → profiling analysis → NPU optimization Notebooks) | End-to-end deployment runs cleanly with verified inference outputs |
| Task 2 · `add_rms_norm` Functional Correctness | Optional Bonus | Implement `add_rms_norm` using basic APIs or C APIs (matching Qwen3-1.7B tensor shapes) and pass functional tests; Judge link: <https://cannjudge.cn/public/vector/addrmsnormqwen3> | Pass CANNJudge evaluation (correctness) |
| Task 3 · `add_rms_norm` Performance Optimization | Optional Bonus | Analyze performance bottlenecks of the current operator, **list the pipeline utilization of each hardware unit** for Atlas A2/A3 or Ascend 950, propose an optimization plan, and submit optimized performance data and operator code | Accurate bottleneck identification + pipeline utilization evidence + before/after performance comparison |
| Task 4 · Integrate `add_rms_norm` into Model | Optional Bonus | Integrate the custom `add_rms_norm` operator into the Qwen3-1.7B model and compare end-to-end inference performance against the original model | End-to-end integration runs cleanly + comparative performance data and analysis |

> Students may complete the capstone project via self-study on [CANN-LearningHub](https://gitcode.com/cann/cann-learning-hub/) and CANNJudge (portal: <https://gitcode.com/cann>); the three optional tiers form a progressive "Functional Correctness → Performance Optimization → Model Integration" chain.

### 6.3 Final Exam Comprehensive CANN Question (Mandatory)

Comprehensive final exam questions (5–10 points): conceptual distinctions (SIMT vs. SIMD vs. Cube; automatic vs. manual memory management), quantitative calculations (Arithmetic Intensity bound determination, tiling data movement volume, AllReduce communication volume), code comprehension (reading only, no writing), **clinical diagnosis question** (drawn from the real case in `4_3 Part 6`), comparative essay (two memory-management philosophies), and a capstone synthesis essay (supernodes and extended AMAT) — assessing architectural grounding and integration of CANN concepts.

---

## 7. Study Recommendations

- **Part 1 (Lectures 1–8, 12–13) — "Build the Foundation"**: Cache, pipelining, and interconnect fundamentals serve as the "return anchors" for Part 2 — every CANN appearance first poses an architectural problem and then shows the CANN solution; study traditional topics while anticipating "How would an NPU answer this?"
- **Part 2 Core Lectures (Lectures 9–11) — "Progressive Deepening"**: The three lectures build sequentially (Requirements Review → Architecture Response → Performance Tuning). Complete each artifact in class without falling behind — each session's output becomes the next session's input.
- **Part 3 Capstone — "Close the Loop"**: Start the mandatory capstone task with end-to-end Qwen3-1.7B deployment (follow the [tutorials/llm_inference](../../tutorials/llm_inference/) Notebooks), and optionally pursue the "Functional Correctness → Performance Optimization → Model Integration" bonus chain — students without prior operator development experience only need to complete the mandatory tier on time.
- **Keys to Success**: Dare to estimate (order-of-magnitude guesses earn participation credit even if off); prioritize evidence (both debates and diagnoses require data and citations); maintain architectural grounding (translate every CANN concept back to a computer architecture principle).
- **For Advanced Learners**: After completing the optional operator tasks, transition into the full Launchpad Bootcamp track ([01_bootcamp](../01_bootcamp/README.md): Two-Day / Two-Week / Four-Week Bootcamps) for intensive Ascend C operator development practice.

---

## 8. Further Learning Resources

| Resource | Link | Purpose |
|----------|------|---------|
| Ascend C API Implementation & Examples | <https://gitcode.com/cann/asc-devkit> | API source code, API usage examples, and reference operator implementations (materials for operator assignments) |
| Ascend C Programming Guide | <https://asc.gitcode.com> | Programming model, API usage, and best practices |
| CANN Operator Samples Repository | <https://gitcode.com/cann/cann-samples/tree/master/Samples/> | Domain-specific operator sample implementations (benchmarks / references) |
| CANN Learning Hub | <https://gitcode.com/cann/cann-learning-hub/> | Full-stack tutorials and Notebook exercises (pre-class preview platform) |
| Textbook: *Ascend C Heterogeneous Parallel Programming* | <https://gitcode.com/HIT1920/AscendCBook> | Textbook on heterogeneous parallel programming |
