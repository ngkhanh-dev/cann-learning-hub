# Traditional Courses · Introduction to CANN: Course Syllabus

> This document is the **standalone course implementation syllabus** for *Introduction to CANN* (Traditional Courses Catalog · Course 9); see [README.md](./README.md) in this directory for the overall curriculum plan.
> Course Positioning: **A standalone introductory CANN course** (not an embedded module within another discipline) — designed for university general electives, freshman seminars, and enterprise onboarding training; 4 sessions × 4 class hours ≈ 16 credit hours, with each session covering two 2-hour units.
> Teaching Setup Cost: Lecture slides, hands-on labs, and CANNJudge assignments **fully reuse the mature materials from the Two-Day Launchpad Bootcamp** (see [Two-Day Launchpad Bootcamp Syllabus](../01_bootcamp/syllabus_two_days_bootcamp.md)), enabling instructors to launch the course with zero modification.

---

## 1. Basic Course Information

| Item | Details |
|------|---------|
| **Course Name** | Introduction to CANN |
| **Course Type** | Traditional Course · Introductory CANN Course (University General Elective / Freshman Seminar / Enterprise Onboarding Training) |
| **Schedule & Hours** | 4 sessions × 4 class hours ≈ 16 credit hours (7h theory + 7h hands-on practice + 2h capstone project; recommended as 1 session/week with 4 consecutive class hours over 4 weeks; can also be delivered intensively over 2 consecutive full days, or split into 8 sessions × 2 class hours) |
| **Target Audience** | Beginners with no prior NPU background, undergraduate and graduate students interested in NPU / AI operator development, and developers transitioning from other domains |
| **Prerequisites** | Fundamentals of Python/C/C++; basic familiarity with Makefile and Git operations |
| **Course Slides** | Reuses the Two-Day Launchpad Bootcamp slides [two_days_course/](../01_bootcamp/two_days_course/) (7 PPTX decks) |
| **Hands-on Platform** | cann-learning-hub (guided tutorial Notebooks) + CANNJudge (automated online judge); labs and assignments reuse the Two-Day Launchpad Bootcamp materials |
| **Completion Criteria** | Independently develop the vector operator `sigmoid` and pass CANNJudge evaluation (mandatory assignment); advanced learners may complete `add_rms_norm` development, PyTorch integration, and performance optimization (optional assignments) |

> **Relationship to the Launchpad Bootcamp**: This course shares the exact same content source as the *Launchpad Bootcamp (8 Sessions)* (both consist of eight 2-hour units, ~16h total, split evenly between theory and hands-on practice). The only difference is scheduling format — this course is organized as "4 sessions × 4 class hours," completing two units per session, making it ideal for semester-long weekly credit-bearing courses; the capstone evaluation system matches the Two-Day Bootcamp.

---

## 2. Course Objectives & Curriculum Design

### 2.1 Course Objectives

This course helps learners understand the CANN architecture, learn how to run model inference, develop a vector operator using Ascend C, and navigate further learning paths in the CANN ecosystem.

| Dimension | Expected Outcomes |
|-----------|-------------------|
| **Knowledge Objectives** | ① Understand the Ascend AI industry ecosystem and the layered architecture of the CANN software stack; ② Master fundamental methods for LLM inference deployment and optimization; ③ Understand the Ascend C SIMD programming model and the end-to-end vector operator development workflow; ④ Understand how to integrate custom operators into PyTorch and leverage the CANNBot intelligent development workflow |
| **Skill Objectives** | ① Deploy and run LLM inference on an NPU; ② Independently develop vector operators (e.g., `sigmoid`) and pass automated judge verification; ③ Integrate custom operators into the PyTorch framework (advanced); ④ Continuously optimize inference model performance (advanced) |
| **Competency Objectives** | Cultivate heterogeneous computing thinking and hardware-software co-design awareness, and develop the ability to independently consult official CANN documentation and community resources |

### 2.2 Graduate Competency Profile

Upon completing this course, learners will be able to:

- **Explain clearly**: The layered relationship between the Ascend AI ecosystem and the CANN software stack, core architectural differences between NPUs and GPUs, and the basic Ascend C SIMD programming model;
- **Run smoothly**: Deploy LLM inference in an NPU environment and apply fundamental optimization techniques to improve inference performance;
- **Implement independently**: Develop a vector operator from scratch using Ascend C, covering the full workflow from coding and compilation to debugging;
- **Integrate seamlessly**: Integrate custom operators into the PyTorch framework for end-to-end model inference (advanced).

### 2.3 Curriculum Structure

| Module | Session · Unit | Core Content | Key Deliverable |
|--------|----------------|--------------|-----------------|
| Ecosystem & Architecture Foundations | Session 1 · Unit 1 | Ascend ecosystem overview; CANN layered architecture; NPU vs. GPU architectural differences | Full-stack CANN understanding + first NPU hands-on experience |
| LLM Deployment & Inference | Session 1 · Unit 2 | CANN inference toolchain and deployment workflow | Baseline Qwen3-1.7B inference running end-to-end |
| LLM Inference Optimization | Session 2 · Units 3–4 | Quantization / operator fusion / graph mode / KV Cache; Profiling bottleneck identification (theory followed by practice) | Inference optimization A/B lab |
| Ascend C Vector Operator Development | Session 3 · Units 5–6 | SIMD programming model; end-to-end vector operator development workflow (theory followed by practice) | Independent implementation of Add / Softmax operators |
| Framework Integration & Intelligent Development | Session 4 · Unit 7 | Integrating operators into PyTorch; CANNBot intelligent development | Single-operator PyTorch invocation + CANNBot hands-on experience |
| Capstone Sprint | Session 4 · Unit 8 | Capstone project development and presentation | Passing CANNJudge for the capstone `sigmoid` operator |

---

## 3. Prerequisites

### 3.1 Technical Prerequisites (Required)

| Category | Requirements |
|----------|--------------|
| Programming Languages | Basic Python / C / C++ syntax (variables, loops, functions, pointers, and memory concepts) |
| Operating System | Basic Linux command-line operations (directories, files, permissions, processes) |
| Engineering Tools | Basic Makefile rules; basic Git operations (`clone`, `commit`, `push`) |

### 3.2 Domain Prerequisites (Recommended)

- Pre-read the `cann_basics` section of [cann-learning-hub Quick Start](../../quick_start) before class (AI fundamentals, NPU hardware architecture, CANN software stack);
- Prior experience with PyTorch model training or inference is beneficial (directly relevant to Units 2–4 on LLM deployment/optimization and Unit 7 on PyTorch operator integration).

### 3.3 Environment Prerequisites

- **Cloud Environment (Recommended)**: CANNLab cloud development environment (`cann_9.0.0 py3.11-A3-arm`), accessible directly via web browser;
- **Local Environment (Optional)**: An Ascend development environment with CANN 9.0.0+ deployed (Atlas A2/A3 training/inference series); LLM inference labs require substantial device memory, so an A3 or higher environment is recommended.

---

## 4. Teaching Schedule & Lecture Slides (PPT) (4 Sessions, 4 Class Hours Each)

| Session | Unit | Topic | Key Topics | Format & Hours | Lecture Slides |
|---------|------|-------|------------|----------------|----------------|
| **Session 1** | Unit 1 | Ascend AI Industry Ecosystem & CANN Architecture Basics | Ascend ecosystem overview; CANN layered architecture; NPU vs. GPU differences; developer resource navigation | 1h theory + 1h lab | [PPT](../00_atomic_courses/02_framework/01_overview/artificial_intelligence_basics_light.pptx) |
| **Session 1** | Unit 2 | Deploying and Running LLM Inference on CANN | CANN inference toolchain; ATC model conversion; baseline inference workflow | 1h theory + 1h lab | [PPT](../01_bootcamp/two_days_course/02_llm_deployment_and_inference_with_cann_1h.pptx) |
| **Session 2** | Unit 3 | LLM Inference Optimization & Best Practices on CANN (Theory) | Quantization / operator fusion / graph mode / KV Cache; Profiling bottleneck identification | 2h theory | [PPT](../01_bootcamp/two_days_course/03_llm_training_and_inference_optimization_overview_with_cann_2h.pptx) |
| **Session 2** | Unit 4 | LLM Inference Optimization & Best Practices on CANN (Lab) | Profiling data collection and analysis; A/B verification of quantization, fusion, graph mode, and other optimizations | 2h lab | Reuses Unit 3 slides (no new PPT) |
| **Session 3** | Unit 5 | Ascend C SIMD Programming Model & Vector Operator Development (Theory) | Heterogeneous computing and SIMD programming model; kernel functions / tiling / pipelines; end-to-end vector operator development; inference operator scenarios | 2h theory | [PPT](../00_atomic_courses/04_ops_programming/01_ascendc/a2a3_ascend_c_simd_vector_operator_development.pptx) |
| **Session 3** | Unit 6 | Ascend C SIMD Programming Model & Vector Operator Development (Lab) | HelloWorld → Guided Add operator → Variant modification → Independent Softmax implementation | 2h lab | Reuses Unit 5 slides (no new PPT) |
| **Session 4** | Unit 7 | Integrating Ascend C Operators into PyTorch + CANNBot-Assisted Ascend C Operator Development | Operator registration and single-operator invocation (direct kernel call); CANNBot capabilities and assisted development | 1h theory + 1h lab | [PPT1](../01_bootcamp/two_days_course/05_a2a3_ascend_c_operator_pytorch_single_operator_call_0.5h.pptx), [PPT2](../01_bootcamp/two_days_course/05_cannbot_highlights_open_source_community_edition_0.5h.pptx) |
| **Session 4** | Unit 8 | Capstone Project | Capstone requirements walkthrough; project sprint and result showcase | 2h (capstone sprint) | See capstone project guide [PPT](../01_bootcamp/two_days_course/06_a2a3_two_day_bootcamp_final_project.pptx) |

> **Key Scheduling Notes:**
> - Each session (4 class hours) covers two 2-hour units; Sessions 2 and 3 pair a "theory unit → lab unit" back-to-back within the same session;
> - Units 1, 2, and 7 are integrated "theory + lab" units (lecture followed by hands-on practice within the unit); Unit 7 consists of two 0.5h topics (PyTorch integration + CANNBot) with equal hands-on time for each;
> - The Unit 6 vector operator lab connects directly back to the Units 2–4 inference labs (custom operators underpin inference model optimization);
> - Unit 8 allocates 2 class hours for the capstone sprint; learners may use CANNBot to assist with development and debugging, and submit any unfinished parts after class;
> - Flexible scheduling: weekly 1 session × 4 weeks (default), intensive 2 full days (matching the Two-Day Bootcamp cadence), or split into 8 sessions × 2 class hours (matching the 8-session Launchpad Bootcamp), with unit boundaries serving as natural split points.

---

## 5. Per-Session Hands-on Labs (Reusing Bootcamp Labs, Hosted on CANN-Learning-Hub)

> Each unit's lab is delivered via guided Notebooks in [cann-learning-hub](https://gitcode.com/cann/cann-learning-hub/), paired with the corresponding theory unit (1–2h each) and matching the Two-Day Launchpad Bootcamp labs.

| Session | Unit | Lab Topic | Lab Content | Tutorial Path (cann-learning-hub) |
|---------|------|-----------|-------------|-----------------------------------|
| Session 1 | Unit 1 | First Experience with NPU Environment | Run PyTorch NPU HelloWorld + single-epoch MNIST training | `quick_start/cann_basics/` |
| Session 1 | Unit 2 | LLM Baseline Inference | Deploy Qwen3-1.7B and run baseline inference | `tutorials/llm_inference/qwen3_1.7B` |
| Session 2 | Unit 3 | Inference Optimization Demo (Embedded in Lecture) | Instructor demonstrates Profiling collection and bottleneck identification; students may pre-run the Notebook after class | `tutorials/llm_inference/qwen3_1.7B` |
| Session 2 | Unit 4 | Inference Optimization Lab | Profiling collection + verification of quantization, fusion, graph mode, and related optimizations | `tutorials/llm_inference/qwen3_1.7B` |
| Session 3 | Unit 5 | Vector Operator Development Demo (Embedded in Lecture) | Instructor demonstrates HelloWorld → Add kernel development workflow; students may pre-run after class | `tutorials/ascendc_operator_development_light/01_basic_overview`, `tutorials/ascendc_operator_development_light/02_AscendC_basic` |
| Session 3 | Unit 6 | Vector Operator Development Lab | Guided Add operator → Variant modification → Independent Softmax implementation | `tutorials/ascendc_operator_development_light/02_AscendC_basic` |
| Session 4 | Unit 7 | Operator Integration & Intelligent Development | Register and invoke custom operators in PyTorch (direct kernel call); generate and compare operators using CANNBot | `tutorials/ascendc_operator_development_light/02_AscendC_basic` (2.7 Direct Kernel Call in PyTorch), `tutorials/CANNBot` |
| Session 4 | Unit 8 | Capstone Project Sprint | Develop, integrate, and present capstone operators such as `sigmoid` (evaluated on CANNJudge; see Section 6) | — |

> **Lab Directory Note:** The "Tutorial Path" column points to actual directories under `quick_start/` and `tutorials/` in the [cann-learning-hub](https://gitcode.com/cann/cann-learning-hub/) repository (this repo). Open the corresponding directory to run the guided Notebooks.

---

## 6. Exercises & Assignments (Reusing Bootcamp Assignments, Hosted on CANNJudge)

> After-class exercises provide immediate reinforcement after each unit (online quiz bank / auto-judge), mini-assignments validate hands-on deliverables (auto-judged: Easy = guided run / Medium = variant modification / Hard = independent implementation), and the capstone project serves as the final course deliverable. All assignments match the Two-Day Launchpad Bootcamp. **CANNJudge links for unit exercises, mini-assignments, and capstone judge problems are currently pending** and will be added once the platform goes live (see the "CANNJudge Link" column in Section 6.1).

### 6.1 Unit Exercises & Mini-Assignments

> The "Reference Resources" column lists specific reference sources per unit and **does not reside in a single repository**: unprefixed relative paths refer to the `examples/` directory of the CANN `asc-devkit` repository (<https://gitcode.com/cann/asc-devkit/tree/master/examples>, primarily operator development assignments); paths prefixed with `learning-hub:` refer to the `cann-learning-hub` repository (<https://gitcode.com/cann/cann-learning-hub/>, primarily training/inference, toolchain, and tutorial assignments); assignments with no reference resource are marked `—`.

| Session | Unit | Exercises (CANNJudge Question Bank) | Mini-Assignment (CANNJudge Auto-Judge) | Reference Resources | CANNJudge Link |
|---------|------|-------------------------------------|----------------------------------------|---------------------|----------------|
| Session 1 | Unit 1 | PyTorch NPU introductory exercises | `torch.matmul` invocation lab | PyTorch API docs link | Pending CANNJudge link |
| Session 1 | Unit 2 | Conceptual questions on CANN deployment & inference workflow | — | — | — |
| Session 2 | Units 3–4 | Inference optimization matching quiz (scenario → optimization technique) | — | — | — |
| Session 3 | Units 5–6 | Ascend C vector operators | SIMD Hello World & Add operator quick start; Softmax advanced lab | `01_simd_cpp_api/00_introduction` | Pending CANNJudge link |
| Session 4 | Unit 7 | Ascend C single-operator PyTorch integration | Integrate Add & Softmax single operators into PyTorch; Ascend C operator graph-capture lab | `01_simd_cpp_api/02_features/00_framework/00_pytorch`, `01_simd_cpp_api/02_features/00_framework/04_aclgraph`, `01_simd_cpp_api/02_features/00_framework/03_ge` | Pending |
| Session 4 | Unit 8 | — (Capstone sprint) | — (Proceed to capstone project) | — | — |

### 6.2 Capstone Project (Four Tiers)

| Task | Tier | Description | Evaluation Criteria |
|------|------|-------------|---------------------|
| **Task 1** | **Mandatory** | Develop the vector operator **`sigmoid`** | Pass CANNJudge evaluation (correctness gate: multi-shape, multi-dtype, accuracy verified) |
| **Task 2** | Optional | Develop the vector operator **`add_rms_norm`** (`x + bias → RMSNorm → output`, **only required to support the Qwen3-1.7B model**) | Pass CANNJudge evaluation |
| **Task 3** | Optional | **Integrate** the `add_rms_norm` operator **into the PyTorch Qwen3-1.7B model** | Single-operator correctness + end-to-end model verification |
| **Task 4** | Optional | **Continuously optimize** the `add_rms_norm` operator to improve inference model performance | Performance speedup + optimization rationale (VF granularity / dual-issue / memory access / fusion, etc.) |

### 6.3 Assessment Rubric (Suggested; Subject to Instructor Discretion)

| Component | Weight | Description |
|-----------|--------|-------------|
| Class Participation & Unit Labs | 30% | Attendance + completion of guided labs (Units 1–7 deliverables) |
| Capstone Project | 70% | Mandatory Task 1 (`sigmoid` passing CANNJudge) accounts for 50% + up to 20% bonus for Optional Tasks 2–4 |
| Total | 100% + 20% Bonus | Exceeding baseline performance or completing multiple optional tasks earns bonus credit |

---

## 7. Study Recommendations

- **Session 1 ("Understand + Follow Along")**: Focus on grasping core concepts and running examples rather than implementing from scratch; build a holistic understanding of Ascend/CANN first, then complete the NPU environment walkthrough and baseline LLM inference.
- **Sessions 2–3 ("Theory First, Practice Second")**: The first half of each session covers theory (inference optimization techniques / SIMD programming model) and the second half is hands-on practice; during lectures, record the optimization checklist and code skeleton, and in labs progress from guided Add to independent Softmax, iterating quickly via CANNJudge instant feedback.
- **Session 4 ("Integration + Sprint")**: In the first half, master basic PyTorch operator integration (single-operator call / graph capture) and experience the CANNBot intelligent development paradigm to accelerate capstone delivery; in the second half, prioritize passing CANNJudge on the mandatory `sigmoid` task, then tackle `add_rms_norm` development, PyTorch integration, and performance optimization as time permits.
- **Between-Session Consolidation**: When scheduled weekly, be sure to complete the unit exercises and pre-run the lab Notebooks between sessions so you can keep pace during the next lab.
- **Keys to Success**: Hands-on first (complete every lab yourself); leverage tools effectively (CANNJudge instant feedback + CANNBot for assisted coding and debugging); data-driven optimization (base every performance tweak on measured profiling data and log each gain); peer learning (capstone showcase and peer review); documentation habit (regularly consult official CANN documentation).
- **For Advanced Learners**: Completing the optional tasks serves as a prerequisite credential for the Two-Week / Four-Week Launchpad Bootcamp (or the systematic *AI Computing & Neural Network Architecture Practice* course), opening paths into advanced operator development (matrix / fused / extreme-performance operators), framework integration (TorchAir / AclGraph), inference optimization (KV Cache / quantization / serving deployment), or system architecture (NPU architecture / supernode interconnects).

---

## 8. Further Learning Resources

### 8.1 Advanced Learning Path

- **Matrix Operator Programming**: Study A2/A3 matrix operator programming (corresponding to the matrix operator modules in the Two-Week Launchpad Bootcamp);
- **Fused Operator Programming**: Study A2/A3 fused operator programming;
- **Debugging & Tuning Best Practices**: Study Ascend C debugging and performance tuning best practices for vector, matrix, and fused operators;
- **Next-Generation Platform**: Study Ascend C operator programming and advanced performance optimization on Ascend 950.

### 8.2 Reference Materials

| Resource | Link | Purpose |
|----------|------|---------|
| Ascend C API Implementation & Examples | <https://gitcode.com/cann/asc-devkit> | API source code, API usage examples, and reference operator implementations |
| Ascend C Programming Guide | <https://asc.gitcode.com> | Programming model, API usage, and best practices |
| CANN Operator Samples Repository | <https://gitcode.com/cann/cann-samples/tree/master/Samples/> | Domain-specific operator sample implementations (benchmarks / references) |
| CANN Learning Hub | <https://gitcode.com/cann/cann-learning-hub/> | Full-stack tutorials and Notebook exercises (primary lab platform for this course) |
| Textbook: *Ascend C Heterogeneous Parallel Programming* | <https://gitcode.com/HIT1920/AscendCBook> | Textbook on heterogeneous parallel programming |
