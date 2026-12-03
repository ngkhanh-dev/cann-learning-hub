# *Bootcamp (One Day)* Course Syllabus

---

## 1. Course Overview

| Item | Details |
|------|---------|
| **Course Title** | Bootcamp (One Day): First Experience with Ascend AI and CANN Operator Development |
| **Course Type** | Short-term hands-on bootcamp (corporate event / university seminar / community experience day / competition warm-up) |
| **Schedule & Hours** | 1 day × morning/afternoon sessions ≈ 6.5 hours (2.5h theory + 1h practice + 2–3h capstone project) |
| **Target Audience** | Beginners with no prior NPU experience, competition newcomers, and cross-domain developers |
| **Prerequisites** | Python/C/C++ basics; familiarity with Makefile / Git operations |
| **Companion Slides** | Shared with Two-Day Bootcamp in [two_days_course/](./two_days_course/) (3 lecture decks) |
| **Practice Platforms** | `cann-learning-hub` (guided tutorial Notebooks) + CANNJudge (automated online judging) |
| **Graduation Criteria** | Independently develop the vector operator `add_rms_norm` and achieve functional bring-up |

---

## 2. Course Objectives and Content Plan

### 2.1 Three-Dimensional Objectives

| Dimension | Expected Outcomes |
|-----------|-------------------|
| **Knowledge** | (1) Understand the Ascend AI industry ecosystem and the layered architecture of the CANN software stack; (2) Understand the Ascend C vector operator development workflow and basic programming model; (3) Understand the CANNBot AI-assisted development workflow |
| **Skills** | (1) Run vector operator examples in an NPU environment; (2) Independently develop the vector operator `add_rms_norm` and achieve functional bring-up; (3) Continuously optimize operator performance (advanced); (4) Use CANNBot to assist operator development and troubleshooting |
| **Mindset** | Cultivate heterogeneous computing thinking and hardware-software co-design awareness, along with the ability to independently consult official CANN documentation and community resources |

### 2.2 Graduate Competency Profile

Upon completing this course, learners will be able to:

- **Explain Clearly**: The layered relationship between the Ascend AI ecosystem and the CANN software stack, as well as the basic Ascend C vector operator development workflow.
- **Run End-to-End**: Set up an NPU development environment and execute vector operator examples.
- **Implement Independently**: Develop a vector operator from scratch using Ascend C and achieve functional bring-up.
- **Optimize Iteratively**: Leverage CANNJudge performance feedback and CANNBot assistance to continuously optimize operator performance (advanced).

### 2.3 Curriculum Plan

| Module | Lecture | Core Content | Key Deliverable |
|--------|---------|--------------|-----------------|
| Ecosystem & Architecture Foundations | Lecture 1 | Ascend AI industry ecosystem overview; CANN layered software stack; Atlas hardware product line; developer resource guide | Holistic understanding of the full CANN stack |
| Ascend C Vector Operator Development | Lecture 2 | Heterogeneous programming model; kernel function / tiling / pipeline; vector operator development workflow | Guided Add operator → independent implementation |
| AI-Assisted Development Paradigm | Lecture 3 | CANNBot features and usage; automated Ascend C operator generation | Generate one operator using CANNBot |
| Capstone Sprint | Lecture 4 | `add_rms_norm` requirements walkthrough; functional implementation & verification | Capstone operator functional bring-up |

---

## 3. Prerequisites

### 3.1 Knowledge Prerequisites (Mandatory)

| Category | Requirements |
|----------|--------------|
| Programming Languages | Basic Python / C / C++ syntax (variables, loops, functions, pointers, and memory concepts) |
| System Operations | Basic Linux CLI usage (directories / files / permissions / processes) |
| Engineering Tools | Basic Makefile rules; basic Git `clone` / `commit` / `push` operations |

### 3.2 Domain Prerequisites (No Mandatory Requirement; Beginner-Friendly)

- No prior AI or heterogeneous computing background is required; the course starts from ecosystem and architecture fundamentals before transitioning to operator development.
- Pre-reading the `cann_basics` chapter in [cann-learning-hub Quick Start](../../quick_start) (AI fundamentals, NPU hardware architecture, CANN software stack) is recommended to significantly improve pacing during class.

### 3.3 Environment Prerequisites

- **Online Environment (Recommended)**: CANNLab cloud development environment, accessible directly via browser with no local NPU required.
- **Local Environment (Optional)**: Ascend development environment with CANN 8.5.0+ installed (Atlas A2/A3 series).

---

## 4. Teaching Schedule & Lecture Slides (PPT) (1 Day, Morning / Afternoon Sessions)

| Slot | Lecture | Topic | Key Points | Lecture Slides |
|------|---------|-------|------------|----------------|
| **D1 Morning** | Lecture 1 | Ascend AI Industry Ecosystem & CANN Architecture Fundamentals | Ascend ecosystem overview; CANN layered architecture; Atlas product line; resource guide | 1h, [PPT](../00_atomic_courses/02_framework/01_overview/artificial_intelligence_basics_light.pptx) |
| **D1 Morning** | Lecture 2 | Developing Ascend C Vector Operators | Heterogeneous computing model; kernel / tiling / pipeline; end-to-end development workflow; hands-on lab (guided Add → variant modification → transition to independent implementation) | 1h theory + 1h practice, [PPT](../00_atomic_courses/04_ops_programming/01_ascendc/a2a3_ascend_c_simd_vector_operator_development.pptx) (core excerpts for One-Day Bootcamp; see Section 5 for lab details) |
| **D1 Afternoon** | Lecture 3 | Introduction to CANNBot-Based Ascend C Operator Development | CANNBot overview; automated operator generation demo; assisted debugging | 0.5h, [PPT](./two_days_course/05_cannbot_highlights_open_source_community_edition_0.5h.pptx) |
| **D1 Afternoon** | Lecture 4 | Capstone Project Sprint & Showcase | `add_rms_norm` requirements walkthrough; functional implementation & verification | 2–3h (see capstone guide [PPT](./two_days_course/06_a2a3_two_day_bootcamp_final_project.pptx)) |

> **Key Scheduling Notes:**
> - Lecture 1 is 1h pure theory in the morning; Lecture 2 is 1h theory + 1h hands-on practice (guided Add → transition to independent implementation).
> - After the 0.5h CANNBot introduction in Lecture 3, learners may use CANNBot to assist capstone development and debugging.
> - Lecture 4 provides 2–3h for the capstone sprint; any unfinished portions may be submitted after class.

---

## 5. Per-Lecture Hands-On Practice (Hosted on CANN-Learning-Hub)

> Hands-on practice for each lecture is hosted via guided Notebooks in [cann-learning-hub](https://gitcode.com/cann/cann-learning-hub/), paired with the theoretical lectures (the One-Day Bootcamp focuses primarily on the 1h lab in Lecture 2).

| Lecture | Practice Topic | Practice Content | Practice Path (`cann-learning-hub`) |
|---------|----------------|------------------|-------------------------------------|
| Lecture 1 | First NPU Environment Experience | Run PyTorch NPU HelloWorld to verify environment and compute capability | `quick_start/cann_basics/` |
| Lecture 2 | Ascend C Vector Operator Lab | Guided Add operator → variant modification → transition to independent implementation (1h) | `tutorials/ascendc_operator_development_light/01_basic_overview`, `tutorials/ascendc_operator_development_light/02_AscendC_basic` |
| Lecture 3 | CANNBot Operator Generation Hands-On | Generate a vector operator with CANNBot and compare against a handwritten version | `tutorials/CANNBot` |
| Lecture 4 | Capstone Project Sprint | Functional implementation and verification of `add_rms_norm` (judging hosted on CANNJudge; see Section 6) | — |

> **Practice Directory Note:** The "Practice Path" column lists actual tutorial directories under `quick_start/` and `tutorials/` in [cann-learning-hub](https://gitcode.com/cann/cann-learning-hub/) (this repository). Navigate directly to the corresponding folder to follow the Notebooks.

---

## 6. Post-Class Exercises & Assignments (Hosted on CANNJudge)

> Post-class exercises provide immediate reinforcement after each lecture (online question bank / judging), mini-assignments verify hands-on outputs (automated judging: Easy = guided bring-up / Medium = variant modification / Hard = independent implementation), and the capstone project is the final deliverable. **CANNJudge problem links for post-class exercises, mini-assignments, and capstone judging are currently pending** and will be added once live on the platform (see the "CANNJudge Link" column in Section 6.1).

### 6.1 Per-Lecture Exercises and Mini-Assignments

> The "Reference Resources" column lists specific reference sources per lecture and **spans multiple repositories**: unprefixed relative paths refer to `examples/` in the CANN `asc-devkit` repository (<https://gitcode.com/cann/asc-devkit/tree/master/examples>, mainly operator development assignments); `learning-hub:` prefixed paths refer to `cann-learning-hub` (<https://gitcode.com/cann/cann-learning-hub/>, mainly training/inference, toolchain, and tutorial assignments); assignments without reference resources are marked `—`.

| Lecture | Post-Class Exercise (CANNJudge Online Bank) | Mini-Assignment (CANNJudge Evaluation) | Reference Resources | CANNJudge Link |
|---------|---------------------------------------------|----------------------------------------|---------------------|----------------|
| Lecture 1 | PyTorch NPU introductory exercises | `torch.matmul` invocation experiment | PyTorch API docs link | CANNJudge link TBD |
| Lecture 2 | Ascend C vector operators | SIMD Hello World and Add operator quick start | `01_simd_cpp_api/00_introduction` | CANNJudge link TBD |
| Lecture 3 | CANNBot features & usage concepts | Generate a vector operator with CANNBot and compare with a handwritten version (submit comparison log) | learning-hub: `tutorials/CANNBot` | TBD |

### 6.2 Capstone Project (4 Tiers)

> **The `add_rms_norm` capstone track consists of two parts**: **Part 1 · Functional Bring-Up** (Assignment 2, passing CANNJudge) → **Part 2 · Continuous Performance Optimization** (Assignment 4, speedup metrics + optimization path analysis). Assignment 3 (PyTorch integration) is an independent assignment dimension.

| Assignment | Requirement | Content | Evaluation Criteria |
|------------|-------------|---------|---------------------|
| **Assignment 1** | **Mandatory** | Develop vector operator **`sigmoid`** and achieve functional bring-up | Passes CANNJudge (correctness gate: multi-shape / multi-dtype / precision requirements met) |
| **Assignment 2** | Optional | Develop vector operator **`add_rms_norm`** (only needs to support QWen3-1.7B) — Part 1: Functional bring-up | Passes CANNJudge (correctness) |
| **Assignment 3** | Optional | Integrate `add_rms_norm` into **PyTorch QWen3-1.7B** | End-to-end full-model execution with correct inference outputs |
| **Assignment 4** | Optional | **Continuously optimize** `add_rms_norm` to improve inference model performance — Part 2: Continuous performance optimization | Speedup data + optimization path analysis (profiling evidence + change breakdown) |

---

## 7. Study Recommendations

- **Morning ("Understand + Follow Along")**: Focus on grasping concepts and running examples rather than implementing from scratch; build holistic Ascend/CANN understanding first, then learn the Ascend C vector operator development workflow.
- **Afternoon ("Independence + Sprint")**: Focus on independently completing the capstone operator; transition from guided vector operator exercises to independent implementation, then sprint to achieve functional bring-up of `add_rms_norm`.
- **Keys to Success**: Practice first (complete every lab yourself); leverage tooling (CANNJudge instant feedback + CANNBot assisted development/debugging); consult documentation (build the habit of reading official docs); stay focused on pacing (One-Day Bootcamp time is tight—submit any remaining capstone work after class).
- **Going Further**: Completing optional assignments serves as strong preparation for the Two-Day or Two-Week Bootcamp, leading into advanced operator development (matrix/fused/peak performance), framework integration (PyTorch/TorchAir/AclGraph), or inference optimization (KV Cache/quantization/serving).

---

## 8. Further Learning Resources

| Resource | Link | Purpose |
|----------|------|---------|
| Ascend C API Implementation & Samples | <https://gitcode.com/cann/asc-devkit> | API source code, usage examples, and operator reference implementations |
| Ascend C Programming Guide | <https://asc.gitcode.com> | Programming model, API usage, and best practices |
| CANN Operator Samples Repository | <https://gitcode.com/cann/cann-samples/tree/master/Samples/> | Domain-specific operator samples (benchmarks / reference implementations) |
| CANN Learning Hub | <https://gitcode.com/cann/cann-learning-hub/> | Full-stack tutorials and Notebook labs (practice host for this course) |
| Textbook: *Ascend C Heterogeneous Parallel Programming* | <https://gitcode.com/HIT1920/AscendCBook> | Textbook on heterogeneous parallel programming |
