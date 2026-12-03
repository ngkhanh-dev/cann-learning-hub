# *Bootcamp (Eight Sessions)* Course Syllabus

---

## 1. Course Overview

| Item | Details |
|------|---------|
| **Course Title** | Bootcamp (Eight Sessions): Introduction to Ascend AI and CANN Development |
| **Course Type** | Short-term intensive bootcamp (university enrichment course / corporate training / periodic community cohort, scheduled weekly) |
| **Schedule & Hours** | 8 sessions × 2 class hours ≈ 16 hours (7h theory + 7h practice + 2h capstone project; recommended 1–2 sessions per week over 4–8 weeks, or condensed into 4 consecutive half-days) |
| **Target Audience** | Beginners with no prior NPU experience, competition newcomers, and cross-domain developers |
| **Prerequisites** | Python/C/C++ basics; familiarity with Makefile / Git operations |
| **Companion Slides** | Shared with Two-Day Bootcamp in [two_days_course/](./two_days_course/) (7 slide decks) |
| **Practice Platforms** | `cann-learning-hub` (guided tutorial Notebooks) + CANNJudge (automated online judging) |
| **Graduation Criteria** | Independently develop the vector operator `sigmoid` and pass CANNJudge evaluation (mandatory assignment); optionally complete `add_rms_norm` development, PyTorch integration, and performance optimization (optional assignments) |

> **Relation to the Two-Day Bootcamp**: Both share the same core curriculum, total hours (~16h, equal split between theory and practice), and graduation structure. The Eight-Session edition separates "theory + practice" into dedicated sessions (Sessions 3/4 and 5/6 follow a theory-first, practice-second layout), making it ideal for weekly scheduling when two consecutive full days are unavailable.

---

## 2. Course Objectives and Content Plan

### 2.1 Three-Dimensional Objectives

| Dimension | Expected Outcomes |
|-----------|-------------------|
| **Knowledge** | (1) Understand the Ascend AI industry ecosystem and the layered architecture of the CANN software stack; (2) Master fundamental LLM deployment, inference, and inference optimization techniques; (3) Understand the Ascend C SIMD programming model and vector operator development workflow; (4) Understand PyTorch operator integration and the CANNBot AI-assisted development workflow |
| **Skills** | (1) Deploy and run LLM inference on NPUs; (2) Independently develop vector operators (`sigmoid`, etc.) and pass automated judging; (3) Integrate custom operators into PyTorch (advanced); (4) Continuously optimize inference model performance (advanced) |
| **Mindset** | Cultivate heterogeneous computing thinking and hardware-software co-design awareness, along with the ability to independently consult official CANN documentation and community resources |

### 2.2 Graduate Competency Profile

Upon completing this course, learners will be able to:

- **Explain Clearly**: The layered architecture of the Ascend AI ecosystem and CANN software stack, core architectural differences between NPUs and GPUs, and the fundamental Ascend C SIMD programming model.
- **Run End-to-End**: Deploy LLM inference on an NPU environment and apply basic optimization techniques to improve inference performance.
- **Implement Independently**: Develop a vector operator from scratch using Ascend C, covering coding, compilation, and debugging.
- **Integrate Smoothly**: Integrate custom operators into PyTorch for end-to-end model inference (advanced).

### 2.3 Curriculum Plan

| Module | Sessions | Core Content | Key Deliverable |
|--------|----------|--------------|-----------------|
| Ecosystem & Architecture Foundations | Session 1 | Ascend ecosystem overview; CANN layered architecture; NPU vs. GPU architectural differences | Full-stack CANN understanding + first NPU hands-on run |
| LLM Deployment & Inference | Session 2 | CANN inference toolchain and deployment workflow | Qwen3-1.7B baseline inference bring-up |
| LLM Inference Optimization | Sessions 3–4 | Quantization / operator fusion / graph mode / KV Cache; Profiling bottleneck identification (Session 3 theory + Session 4 practice) | Inference optimization A/B lab |
| Ascend C Vector Operator Development | Sessions 5–6 | SIMD programming model; end-to-end vector operator development workflow (Session 5 theory + Session 6 practice) | Independent implementation of Add / Softmax operators |
| Framework Integration & AI-Assisted Development | Session 7 | PyTorch operator integration; CANNBot AI-assisted development | Single-operator PyTorch invocation + CANNBot hands-on |
| Capstone Sprint | Session 8 | Capstone project development and showcase | Capstone operator `sigmoid` passes CANNJudge |

---

## 3. Prerequisites

### 3.1 Knowledge Prerequisites (Mandatory)

| Category | Requirements |
|----------|--------------|
| Programming Languages | Basic Python / C / C++ syntax (variables, loops, functions, pointers, and memory concepts) |
| System Operations | Basic Linux CLI usage (directories / files / permissions / processes) |
| Engineering Tools | Basic Makefile rules; basic Git `clone` / `commit` / `push` operations |

### 3.2 Domain Prerequisites (Recommended)

- Pre-read the `cann_basics` chapter in [cann-learning-hub Quick Start](../../quick_start) (AI fundamentals, NPU hardware architecture, CANN software stack) before class.
- Prior experience with PyTorch model training/inference is helpful (directly relevant to Sessions 2–4 on LLM inference/optimization and Session 7 on PyTorch integration).

### 3.3 Environment Prerequisites

- **Online Environment (Recommended)**: CANNLab cloud development environment (`cann_9.0.0 py3.11-A3-arm`), accessible directly via browser.
- **Local Environment (Optional)**: Ascend development environment with CANN 9.0.0+ installed (Atlas A2/A3 training/inference series); LLM inference labs require substantial device memory, so A3 or higher is recommended.

---

## 4. Teaching Schedule & Lecture Slides (PPT) (8 Sessions, 2 Class Hours Each)

| Session | Topic | Key Points | Format & Hours | Lecture Slides |
|---------|-------|------------|----------------|----------------|
| **Session 1** | Ascend AI Industry Ecosystem & CANN Architecture Fundamentals | Ascend ecosystem overview; CANN layered architecture; NPU/GPU differences; developer resource guide | 1h theory + 1h practice | [PPT](../00_atomic_courses/02_framework/01_overview/artificial_intelligence_basics_light.pptx) |
| **Session 2** | Deploying and Running LLM Inference with CANN | CANN inference toolchain; ATC model conversion; baseline inference workflow | 1h theory + 1h practice | [PPT](./two_days_course/02_llm_deployment_and_inference_with_cann_1h.pptx) |
| **Session 3** | LLM Inference Optimization and Best Practices with CANN (Theory) | Quantization / operator fusion / graph mode / KV Cache; Profiling bottleneck analysis | 2h theory | [PPT](./two_days_course/03_llm_training_and_inference_optimization_overview_with_cann_2h.pptx) |
| **Session 4** | LLM Inference Optimization and Best Practices with CANN (Practice) | Profiling data collection & analysis; A/B validation of quantization, fusion, and graph mode | 2h practice | Reuses Session 3 slides (no new PPT) |
| **Session 5** | Ascend C SIMD Programming Model & Vector Operator Development (Theory) | Heterogeneous computing & SIMD programming model; kernel function / tiling / pipeline; full vector operator workflow; inference operator scenarios | 2h theory | [PPT](../00_atomic_courses/04_ops_programming/01_ascendc/a2a3_ascend_c_simd_vector_operator_development.pptx) |
| **Session 6** | Ascend C SIMD Programming Model & Vector Operator Development (Practice) | HelloWorld → guided Add operator → variant modification → independent Softmax implementation | 2h practice | Reuses Session 5 slides (no new PPT) |
| **Session 7** | Integrating Ascend C Operators into PyTorch + Introduction to CANNBot-Based Operator Development | Operator registration & single-operator invocation (direct kernel call); CANNBot capabilities & assisted development | 1h theory + 1h practice | [PPT1](./two_days_course/05_a2a3_ascend_c_operator_pytorch_single_operator_call_0.5h.pptx), [PPT2](./two_days_course/05_cannbot_highlights_open_source_community_edition_0.5h.pptx) |
| **Session 8** | Capstone Project | Capstone requirements walkthrough; sprint implementation & showcase | 2h (capstone sprint) | See capstone guide [PPT](./two_days_course/06_a2a3_two_day_bootcamp_final_project.pptx) |

> **Key Scheduling Notes:**
> - Sessions 3/4 and 5/6 are paired as "Theory → Practice". Schedule them back-to-back where possible, using post-class exercises and Notebook pre-runs between sessions to reinforce theory.
> - Sessions 1, 2, and 7 combine theory and practice within a single session. Session 7 consists of two 0.5h topics (PyTorch integration + CANNBot) with practice split evenly.
> - Session 6 vector operator practice connects directly back to Sessions 2–4 inference practice (custom operators supporting inference optimization).
> - Session 8 provides 2 class hours for the capstone sprint; learners may use CANNBot to assist development and debugging, and submit any remaining work after class.

---

## 5. Per-Session Hands-On Practice (Hosted on CANN-Learning-Hub)

> Hands-on practice for each session is hosted via guided Notebooks in [cann-learning-hub](https://gitcode.com/cann/cann-learning-hub/), paired with the theoretical lectures (1–2h each).

| Session | Practice Topic | Practice Content | Practice Path (`cann-learning-hub`) |
|---------|----------------|------------------|-------------------------------------|
| Session 1 | First NPU Environment Experience | Run PyTorch NPU HelloWorld + single-epoch MNIST training | `quick_start/cann_basics/` |
| Session 2 | LLM Baseline Inference | Deploy Qwen3-1.7B and run baseline inference | `tutorials/llm_inference/qwen3_1.7B` |
| Session 3 | Inference Optimization Demo (Embedded in Theory) | Instructor demos Profiling collection & bottleneck localization; learners may pre-run the Notebook after class | `tutorials/llm_inference/qwen3_1.7B` |
| Session 4 | Inference Optimization Lab | Profiling collection + validation of quantization / fusion / graph mode optimizations | `tutorials/llm_inference/qwen3_1.7B` |
| Session 5 | Vector Operator Demo (Embedded in Theory) | Instructor demos HelloWorld → Add kernel development workflow; learners may pre-run after class | `tutorials/ascendc_operator_development_light/01_basic_overview`, `tutorials/ascendc_operator_development_light/02_AscendC_basic` |
| Session 6 | Vector Operator Lab | Guided Add operator → variant modification → independent Softmax implementation | `tutorials/ascendc_operator_development_light/02_AscendC_basic` |
| Session 7 | Framework Integration & AI-Assisted Dev | Custom operator PyTorch registration & invocation (direct kernel call); generate operator with CANNBot and compare | `tutorials/ascendc_operator_development_light/02_AscendC_basic` (Section 2.7 Direct Kernel Call in PyTorch), `tutorials/CANNBot` |
| Session 8 | Capstone Project Sprint | Develop, integrate, and showcase `sigmoid` and related capstone operators (judging hosted on CANNJudge; see Section 6) | — |

> **Practice Directory Note:** The "Practice Path" column lists actual tutorial directories under `quick_start/` and `tutorials/` in the [cann-learning-hub](https://gitcode.com/cann/cann-learning-hub/) repository (this repo). Navigate directly to the corresponding folder to follow the Notebooks.

---

## 6. Post-Class Exercises & Assignments (Hosted on CANNJudge)

> Post-class exercises provide immediate reinforcement after each session (online question bank / judging), mini-assignments verify hands-on outputs (automated judging: Easy = guided bring-up / Medium = variant modification / Hard = independent implementation), and the capstone project is the final course deliverable. **CANNJudge problem links for post-class exercises, mini-assignments, and capstone judging are currently pending** and will be added once live on the platform (see the "CANNJudge Link" column in Section 6.1).

### 6.1 Per-Session Exercises and Mini-Assignments

> The "Reference Resources" column indicates specific reference paths per session and **spans multiple repositories**: unprefixed relative paths refer to the `examples/` directory of the CANN `asc-devkit` repository (<https://gitcode.com/cann/asc-devkit/tree/master/examples>, mainly operator development assignments); `learning-hub:` prefixed paths refer to the `cann-learning-hub` repository (<https://gitcode.com/cann/cann-learning-hub/>, mainly training/inference, toolchain, and tutorial assignments); assignments without reference resources are marked `—`.

| Session | Post-Class Exercise (CANNJudge Online Bank) | Mini-Assignment (CANNJudge Evaluation) | Reference Resources | CANNJudge Link |
|---------|---------------------------------------------|----------------------------------------|---------------------|----------------|
| Session 1 | PyTorch NPU introductory exercises | `torch.matmul` invocation experiment | PyTorch API docs link | CANNJudge link TBD |
| Session 2 | CANN deployment & inference workflow concepts | — | — | — |
| Sessions 3–4 | Inference optimization matching quiz (scenario → technique) | — | — | — |
| Sessions 5–6 | Ascend C vector operators | SIMD Hello World, Add quick start, and Softmax advanced exercise | `01_simd_cpp_api/00_introduction` | CANNJudge link TBD |
| Session 7 | Ascend C single-operator PyTorch integration | Integrate Add and Softmax single operators into PyTorch; Ascend C graph integration lab | `01_simd_cpp_api/02_features/00_framework/00_pytorch`, `01_simd_cpp_api/02_features/00_framework/04_aclgraph`, `01_simd_cpp_api/02_features/00_framework/03_ge` | TBD |
| Session 8 | — (Capstone sprint) | — (Proceed to capstone project) | — | — |

### 6.2 Capstone Project (Tiered Assignments)

> **The `add_rms_norm` capstone track consists of two parts**: **Part 1 · Functional Bring-Up** (Assignment 2, passing CANNJudge) → **Part 2 · Continuous Performance Optimization** (Assignment 4, speedup metrics + optimization path analysis). Assignment 3 (PyTorch integration) is an independent optional dimension.

| Assignment | Requirement | Content | Evaluation Criteria |
|------------|-------------|---------|---------------------|
| **Assignment 1** | **Mandatory** | Develop vector operator **`sigmoid`** | Passes CANNJudge (correctness gate: multi-shape / multi-dtype / precision requirements met) |
| **Assignment 2** | Optional | Develop vector operator **`add_rms_norm`** (only needs to support Qwen3-1.7B) — Part 1: Functional bring-up | Passes CANNJudge |
| **Assignment 3** | Optional | **Integrate `add_rms_norm` into PyTorch Qwen3-1.7B** | Single-operator call correctness + end-to-end model verification |
| **Assignment 4** | Optional | **Continuously optimize** `add_rms_norm` to improve inference model performance — Part 2: Continuous performance optimization | Speedup metrics + optimization path explanation (memory access, fusion, etc.) |
| **Assignment 5** | Optional | Select any **community task** or **operator competition** | PR / issue submission record, or competition participation proof |

---

## 7. Study Recommendations

- **Sessions 1–2 ("Understand + Follow Along")**: Focus on grasping concepts and running examples rather than writing from scratch; build holistic Ascend/CANN understanding first, then complete the NPU environment test and LLM baseline inference.
- **Sessions 3–5 ("Consolidate Theory")**: Sessions 3 and 5 are pure-theory classes focused on inference optimization techniques and the SIMD programming model. Use the gap between theory and practice sessions to finish post-class quizzes and pre-run practice Notebooks in preparation for Sessions 4 and 6.
- **Sessions 4 & 6 ("Hands-On + Independence")**: Dedicate lab sessions to coding—progress from guided Add to independent Softmax using CANNJudge's instant feedback for rapid iteration. In the inference optimization lab, emphasize A/B comparisons and quantitative logging.
- **Session 7 ("Integrate + Accelerate")**: Master basic PyTorch operator integration (single-operator call / graph integration) and explore CANNBot to boost capstone productivity.
- **Session 8 ("Capstone Sprint")**: Prioritize passing CANNJudge on the mandatory `sigmoid` operator first; if time permits, tackle `add_rms_norm` development, PyTorch integration, and performance optimization in sequence.
- **Keys to Success**: Practice first (complete every lab yourself); leverage tooling (CANNJudge instant feedback + CANNBot assisted development/debugging); stay data-driven (base optimizations on profiling measurements and log gains per change); collaborate with peers (peer review during capstone showcase); consult documentation (build the habit of reading official docs).
- **Going Further**: Completing optional assignments serves as a strong foundation for the Two-Week or Four-Week Bootcamp, leading into advanced operator development (matrix/fused/peak performance), framework integration (TorchAir/AclGraph), inference optimization (KV Cache/quantization/serving), or systems architecture (NPU architecture/supernode interconnect).

---

## 8. Further Learning Resources

### 8.1 Advanced Learning Paths

- **Matrix Operator Programming**: Study A2/A3 matrix operator programming (corresponding to the Two-Week Bootcamp matrix operator sessions).
- **Fused Operator Programming**: Study A2/A3 fused operator programming.
- **Debugging & Tuning Best Practices**: Study Ascend C debugging and performance tuning best practices for vector, matrix, and fused operators.
- **Next-Generation Platform**: Study Ascend 950 Ascend C operator programming and advanced performance optimization.

### 8.2 Learning Resources

| Resource | Link | Purpose |
|----------|------|---------|
| Ascend C API Implementation & Samples | <https://gitcode.com/cann/asc-devkit> | API source code, usage examples, and operator reference implementations |
| Ascend C Programming Guide | <https://asc.gitcode.com> | Programming model, API usage, and best practices |
| CANN Operator Samples Repository | <https://gitcode.com/cann/cann-samples/tree/master/Samples/> | Domain-specific operator samples (benchmarks / reference implementations) |
| CANN Learning Hub | <https://gitcode.com/cann/cann-learning-hub/> | Full-stack tutorials and Notebook labs (practice host for this course) |
| Textbook: *Ascend C Heterogeneous Parallel Programming* | <https://gitcode.com/HIT1920/AscendCBook> | Textbook on heterogeneous parallel programming |
