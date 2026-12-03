# Launch Bootcamp (Two-Day) Course Syllabus

---

## 1. Course Overview

| Item | Details |
|------|---------|
| **Course Name** | Launch Bootcamp (Two-Day): Fast-Track Ascend AI & CANN Development |
| **Course Type** | Short-Term Intensive Bootcamp (Enterprise Training / University Summer Camp / Competition Prep) |
| **Schedule & Hours** | 2 days × morning/afternoon sessions ≈ 16 hours (7h lectures + 7h hands-on labs, 1:1 lecture-to-lab pairing per session; plus 2–3h capstone project) |
| **Target Audience** | Beginners with no prior Ascend experience, competition newcomers, cross-domain developers transitioning to AI systems |
| **Prerequisites** | Fundamentals of Python/C/C++; familiarity with Makefile and Git operations |
| **Lecture Slides** | [two_days_course/](./two_days_course/) (7 PPT decks) |
| **Practice Platforms** | cann-learning-hub (guided tutorial Notebooks) + CANNJudge (automated online judge) |
| **Completion Criteria** | Independently implement the `add_rms_norm` vector operator (for the Qwen3-1.7B model scenario) and pass correctness evaluation |

---

## 2. Course Objectives and Curriculum Design

### 2.1 Three-Dimensional Objectives

| Dimension | Expected Outcomes |
|-----------|-------------------|
| **Knowledge** | ① Understand the Ascend AI industry ecosystem and the layered architecture of the CANN software stack; ② Master fundamental methods for LLM deployment, inference, and inference optimization; ③ Understand the Ascend C vector operator development workflow and PyTorch integration; ④ Understand the CANNBot AI-assisted development workflow |
| **Skills** | ① Deploy and run LLM inference on Ascend NPUs; ② Independently develop the `add_rms_norm` vector operator and pass online judge evaluation; ③ Integrate custom operators into the PyTorch framework (advanced); ④ Continuously optimize operator and model inference performance (advanced) |
| **Mindset** | Build a heterogeneous computing mindset and hardware–software co-design awareness, with the ability to independently consult official CANN documentation and community resources |

### 2.2 Graduate Competency Profile

Upon completing this course, learners will be able to:

- **Explain Clearly**: The Ascend AI ecosystem, the layered structure of the CANN software stack, core architectural differences between NPUs and GPUs, and the basic Ascend C programming model
- **Run End-to-End**: Deploy LLM inference in an NPU environment and apply foundational optimization techniques to improve inference performance
- **Implement from Scratch**: Independently develop a vector operator in Ascend C across the full lifecycle from coding and compilation to debugging
- **Integrate into Frameworks**: Integrate custom operators into the PyTorch framework for end-to-end model inference (advanced)

### 2.3 Curriculum Plan

| Module | Sessions | Core Topics | Key Deliverables |
|--------|----------|-------------|------------------|
| Ecosystem & Architecture Foundations | Session 1 | Ascend ecosystem overview; CANN layered architecture; NPU vs. GPU architectural differences | Full-stack CANN understanding + first NPU hands-on run |
| LLM Deployment & Inference | Sessions 2–3 | CANN inference toolchain and deployment workflow; inference optimization (quantization / operator fusion / graph mode / KV Cache / profiling bottleneck analysis) | Qwen3 baseline inference + optimization lab |
| Ascend C Operator Development | Sessions 4–5 | End-to-end vector operator development (supporting inference model optimization); PyTorch operator integration; CANNBot AI-assisted development | Independent vector operator implementation + framework integration |
| Capstone Sprint | Session 6 | `add_rms_norm` development, integration, and presentation | Functional capstone operator (Qwen3-1.7B scenario) |

---

## 3. Prerequisites

### 3.1 Technical Prerequisites (Required)

| Category | Requirements |
|----------|--------------|
| Programming Languages | Basic Python / C / C++ syntax (variables, loops, functions, pointers, and memory concepts) |
| Operating System | Basic Linux command-line operations (directories, files, permissions, processes) |
| Engineering Tools | Basic Makefile rules; basic Git clone / commit / push workflows |

### 3.2 Domain Prerequisites (Recommended)

- Pre-read the `cann_basics` section of [cann-learning-hub Quick Start](../../quick_start) (AI fundamentals, NPU hardware architecture, CANN software stack);
- Prior experience with PyTorch model training/inference is a plus (directly used in Sessions 2–3 on LLM deployment/inference and Session 5 on PyTorch operator integration).

### 3.3 Environment Prerequisites

- **Cloud Environment (Recommended)**: CANNLab cloud development environment (`cann_9.0.0 py3.11-A3-arm`), accessible directly via browser;
- **Local Environment (Optional)**: Ascend development environment with CANN 9.0.0+ installed (Atlas A3 training/inference series); LLM inference labs require substantial device memory, so an A3 or higher environment is recommended.

---

## 4. Teaching Schedule & Lecture Slides (PPT) (2 Days, Morning/Afternoon Sessions)

| Time Slot | Session | Topic | Key Points | Slides (PPT) |
|-----------|---------|-------|------------|--------------|
| **D1 Morning** | Session 1 | Ascend AI Ecosystem and CANN Architecture Foundations | Ascend ecosystem overview; CANN layered architecture; NPU vs. GPU differences | 1h + 1h, [PPT](../00_atomic_courses/02_framework/01_overview/artificial_intelligence_basics_light.pptx) |
| **D1 Morning** | Session 2 | Deploying and Running LLM Inference with CANN | CANN inference toolchain; ATC model conversion; baseline inference workflow | 1h + 1h, [PPT](./two_days_course/02_llm_deployment_and_inference_with_cann_1h.pptx) |
| **D1 Afternoon** | Session 3 | LLM Inference Optimization and Best Practices with CANN | Quantization / operator fusion / graph mode / KV Cache; profiling bottleneck identification | 2h + 2h, [PPT](./two_days_course/03_llm_training_and_inference_optimization_overview_with_cann_2h.pptx) |
| **D2 Morning** | Session 4 | Developing Ascend C Vector Operators (for Inference Optimization) | Ascend C programming model; end-to-end vector operator workflow; inference operator scenarios | 2h + 2h, [PPT](../00_atomic_courses/04_ops_programming/01_ascendc/a2a3_ascend_c_simd_vector_operator_development.pptx) |
| **D2 Afternoon** | Session 5 | Integrating Ascend C Operators into PyTorch + Introduction to CANNBot-Assisted Development | Operator registration and single-operator invocation; CANNBot-assisted development | 1h + 1h, [PPT1](./two_days_course/05_a2a3_ascend_c_operator_pytorch_single_operator_call_0.5h.pptx), [PPT2](./two_days_course/05_cannbot_highlights_open_source_community_edition_0.5h.pptx) |
| **D2 Afternoon** | Session 6 | Capstone Project Mentoring and Showcase | Capstone requirements walkthrough; project sprint and results presentation | 2–3h (see capstone instructions in [PPT](./two_days_course/06_a2a3_two_day_bootcamp_final_project.pptx)) |

> **Key Milestone Notes:**
> - Each lecture is immediately followed by a hands-on lab of equal duration (1:1 pairing; see Section 5 for lab details). Session 5 consists of two 0.5h topics (PyTorch integration + CANNBot), with the lab time split evenly between them;
> - Session 4's operator development lab directly connects back to Sessions 2–3's inference labs (custom operators supporting inference model optimization);
> - Session 6 allocates 2–3h for the capstone project; CANNBot may be used to assist development and debugging, and unfinished parts may be submitted after class.

---

## 5. Per-Session Hands-On Labs (Hosted on CANN-Learning-Hub)

> Each session's hands-on lab is hosted as guided Notebooks in [cann-learning-hub](https://gitcode.com/cann/cann-learning-hub/), paired 1:1 with the corresponding lecture (1–2h each).

| Session | Lab Theme | Lab Content | Lab Path (cann-learning-hub) |
|---------|-----------|-------------|------------------------------|
| Session 1 | First Experience on NPU | Run PyTorch NPU HelloWorld + single-epoch MNIST training | `quick_start/cann_basics/` |
| Session 2 | LLM Baseline Inference | Deploy Qwen3-1.7B and run baseline inference | `tutorials/llm_inference/qwen3_1.7B` |
| Session 3 | Inference Optimization Lab | Profiling collection + verification of quantization / fusion / graph mode optimizations | `tutorials/llm_inference/qwen3_1.7B` |
| Session 4 | Vector Operator Development | Guided Add operator → variant modification → independent implementation (supporting inference optimization) | `tutorials/ascendc_operator_development_light/01_basic_overview`, `tutorials/ascendc_operator_development_light/02_AscendC_basic` |
| Session 5 | Operator Integration & AI-Assisted Dev | Register and invoke a custom operator in PyTorch; generate an operator with CANNBot and compare results | `tutorials/ascendc_operator_development_light/02_AscendC_basic`, `tutorials/CANNBot` |
| Session 6 | Capstone Project Sprint | `add_rms_norm` development, integration, and showcase (evaluation hosted on CANNJudge; see Section 6) | — |

> **Lab Directory Note:** The "Lab Path" column points to actual tutorial directories under `quick_start/` and `tutorials/` in the [cann-learning-hub](https://gitcode.com/cann/cann-learning-hub/) repository (this repo). Navigate to the corresponding directory to follow along with the Notebooks.

---

## 6. Exercises and Assignments (Hosted on CANNJudge)

> Post-session exercises reinforce concepts immediately after each lecture (online quiz / judge), mini-assignments validate hands-on deliverables (auto-graded: Easy = guided run / Medium = variant modification / Hard = independent implementation), and the capstone project serves as the final course deliverable. **CANNJudge problem links for per-session exercises, mini-assignments, and the capstone judge tasks are currently pending** and will be added once the platform is live (see the "CANNJudge Link" column in Section 6.1).

### 6.1 Per-Session Exercises and Mini-Assignments

> The "Reference Resources" column indicates the specific source for each assignment, **not all of which reside in the same repository**: unprefixed relative paths reside under `examples/` in the CANN `asc-devkit` repository (<https://gitcode.com/cann/asc-devkit/tree/master/examples>, primarily for operator development tasks); paths prefixed with `learning-hub:` reside in the `cann-learning-hub` tutorial repository (<https://gitcode.com/cann/cann-learning-hub/>, primarily for training/inference, toolchain, and tutorial tasks); assignments without reference resources are marked `—`.

| Session | Post-Session Exercise (CANNJudge Quiz) | Mini-Assignment (CANNJudge Auto-Graded) | Reference Resources | CANNJudge Link |
|---------|----------------------------------------|-----------------------------------------|---------------------|----------------|
| Session 1 | PyTorch NPU introductory exercises | `torch.matmul` invocation experiment | PyTorch API docs link | Pending CANNJudge link |
| Session 2 | Conceptual questions on CANN deployment & inference workflow | - | - | Pending |
| Session 3 | Inference optimization matching questions (scenario → optimization technique) | - | - | Pending |
| Session 4 | Ascend C vector operators | SIMD Hello World and Add operator quick start; Softmax advanced (optional) | `01_simd_cpp_api/00_introduction` | Pending CANNJudge link |
| Session 5 | Integrating Ascend C single operators into PyTorch | Integrate Add and Softmax single operators into PyTorch | `01_simd_cpp_api/02_features/00_framework/00_pytorch` | Pending |
| Session 6 | — (Capstone sprint) | — (Proceed to capstone project) | — | — |

### 6.2 Capstone Project (Four Tiers)

> **The `add_rms_norm` capstone project consists of two parts**: **Part 1 · Functional Bring-up** (Task 2, passing CANNJudge evaluation) → **Part 2 · Continuous Performance Optimization** (Task 4, speedup achieved + optimization rationale); Task 3 (PyTorch integration) is an independent optional dimension.

| Task | Tier | Description | Evaluation Criteria |
|------|------|-------------|---------------------|
| **Task 1** | **Required** | Develop the **`Sigmoid`** vector operator | Pass CANNJudge evaluation |
| **Task 2** | **Optional** | Develop the **`add_rms_norm`** vector operator (supporting Qwen3-1.7B only) — Part 1: Functional Bring-up | Pass CANNJudge evaluation |
| **Task 3** | Optional | **Integrate `add_rms_norm` into the PyTorch Qwen3-1.7B model** | Single-operator invocation correctness + end-to-end model verification |
| **Task 4** | Optional | **Continuously optimize** `add_rms_norm` to improve inference model performance — Part 2: Performance Optimization | Speedup magnitude + optimization analysis (memory access / fusion, etc.) |

---

## 7. Study Recommendations

- **Day 1 — "Understand + Follow Along"**: Focus on grasping concepts and running the examples rather than coding from scratch. In the morning, build a holistic understanding of Ascend/CANN and bring up LLM inference; in the afternoon, dive into inference optimization and A/B experiments.
- **Day 2 — "Hands-On + Independent"**: Focus on independently developing operators and completing the capstone project. In the morning, tackle Ascend C operator development and pass the Add judge task; in the afternoon, complete the capstone operator, integration, optimization, and final showcase.
- **Keys to Success**: Practice first (complete every hands-on lab yourself); leverage tools effectively (instant feedback from CANNJudge + debugging assistance from CANNBot); stay data-driven (base every performance optimization on measured profiling data and record the gain of each change); collaborate with peers (discuss with neighbors + peer review during the showcase); consult documentation (build the habit of reading official docs).
- **Going Further**: Learners who complete the optional tasks can use them as prior credit for the Two-Week Bootcamp, and later specialize in operator development (matrix / fused / peak-performance operators), framework integration (TorchAir / AclGraph), inference optimization (KV Cache / quantization / serving), or system architecture (NPU architecture / SuperPod interconnect).

---

## 8. Further Learning References

| Resource | Link | Purpose |
|----------|------|---------|
| Ascend C API Implementations & Samples | <https://gitcode.com/cann/asc-devkit> | API source code, API usage examples, and reference operator implementations |
| Ascend C Programming Guide | <https://asc.gitcode.com> | Programming model, API usage, and best practices |
| CANN Domain Operator Samples Repository | <https://gitcode.com/cann/cann-samples/tree/master/Samples/> | Domain-specific operator sample implementations (benchmarks / references) |
| CANN Learning Hub | <https://gitcode.com/cann/cann-learning-hub/> | Full-stack tutorials and Notebook labs (practice platform for this course) |
| Textbook: *Ascend C Heterogeneous Parallel Programming* | <https://gitcode.com/HIT1920/AscendCBook> | Textbook on heterogeneous parallel programming |
