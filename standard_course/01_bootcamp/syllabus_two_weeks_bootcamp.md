# Launch Bootcamp (Two-Week) Course Syllabus

---

## 1. Course Overview

| Item | Details |
|------|---------|
| **Course Name** | Launch Bootcamp (Two-Week): Systematic Introduction to CANN Operator Development |
| **Course Type** | Short-Term Intensive Bootcamp (University Summer Camp / Enterprise Training / Competition Training) |
| **Schedule & Hours** | **10 working days ≈ 60 hours** (20h lectures + 40h hands-on labs; D1–D8 feature 2h morning lectures + 2–4h afternoon labs; D7 is a full day dedicated to Debugging & Tuning Parts 1 and 2) |
| **Target Audience** | Beginners with no prior Ascend experience, competition newcomers, cross-domain developers transitioning to AI systems |
| **Prerequisites** | Fundamentals of Python/C/C++; familiarity with Makefile and Git operations |
| **Lecture Slides** | [two_weeks_course/](./two_weeks_course/) (6 PPT decks) + [a2a3 atomic courses](../00_atomic_courses/04_ops_programming/01_ascendc/a2a3/) (7 decks) + [Ascend 950 graph integration course](../00_atomic_courses/04_ops_programming/01_ascendc/ascend950/Ascend950_09_ascend_c_operator_graph_integration_pytorch_aclgraph_ge.pptx) (1 deck), supporting 18 sessions (some sessions share decks) |
| **Practice Platforms** | cann-learning-hub (guided tutorial Notebooks) + CANNJudge (automated online judge) |
| **Completion Criteria** | Independently develop the `add_rms_norm` + `quant_matmul` dual operators **tailored to the Qwen3-1.7B LLM**, pass online judge evaluation, and complete end-to-end PyTorch integration and verification |

---

## 2. Course Objectives and Curriculum Design

### 2.1 Three-Dimensional Objectives

| Dimension | Expected Outcomes |
|-----------|-------------------|
| **Knowledge** | ① Master the CANN software stack and Ascend hardware architecture; ② Master fundamental methods for LLM training, inference, and optimization; ③ Systematically master the Ascend C SIMD programming model (**dual tracks for Memory vector C API / Base API + matrix operators**) as well as debugging and performance tuning; ④ Master the full PyTorch operator integration workflow (single-operator invocation + graph integration); ⑤ Understand the CANNBot AI-assisted development workflow |
| **Skills** | ① Independently develop, debug, and tune vector and matrix operators across both API stacks; ② Integrate custom operators into PyTorch and complete end-to-end verification; ③ Pass both vector and matrix CANNJudge evaluations; ④ Complete the **`add_rms_norm` + `quant_matmul` dual-operator** capstone project **tailored to the Qwen3-1.7B LLM** |
| **Mindset** | Develop an integrated engineering mindset spanning "architecture understanding → programming implementation → debugging & tuning → framework integration," with the ability to independently consult documentation and resolve operator development issues |

### 2.2 Graduate Competency Profile

Upon completing this course, learners will be able to:

- **Explain Deeply**: Ascend NPU architecture (heterogeneous three-unit design / memory hierarchy / data movement) and the layered architecture of the CANN software stack
- **Implement Proficiently**: Independently develop vector and matrix operators using both the Ascend C C API and Base API tracks
- **Tune Effectively**: Pinpoint performance bottlenecks using profiling tools and improve operator performance via VF granularity tuning, dual-issue scheduling, and memory access optimization
- **Integrate End-to-End**: Integrate custom operators into the PyTorch framework for both single-operator invocation and graph-mode end-to-end verification
- **Leverage AI Tooling**: Use AI-assisted tools such as CANNBot to accelerate operator development and troubleshooting

### 2.3 Curriculum Plan

| Module | Sessions | Core Topics | Key Deliverables |
|--------|----------|-------------|------------------|
| Ecosystem, Training & Inference Foundations | Sessions 1–4 | Ascend ecosystem & CANN architecture; LLM training (SFT/RL); deployment & inference; inference optimization | End-to-end training & inference understanding and hands-on experience |
| Ascend C Programming Fundamentals | Sessions 5–6 | Introduction to heterogeneous computing; SIMD programming model (kernels / memory / synchronization / compilation) | Complete vector addition operator implementation |
| Vector Operators (Dual API Tracks) | Sessions 7–10 | C API vector programming; Base API (Tensor API) vector programming; side-by-side dual-API comparison on the same problem | Independent vector operator implementation + dual-API comparison report |
| Matrix Operators | Sessions 11–12 | Matmul high-level API; Cube Unit and tiling strategies | Independent GEMM operator implementation |
| Debugging & Performance Tuning | Sessions 13–14 | Debugging toolchain (simulation / on-device debugging); performance profiling and optimization methodology | Bottleneck identification and performance tuning practice |
| Framework Integration & AI-Assisted Dev | Sessions 15–17 | PyTorch single-operator invocation and graph integration; CANNBot AI-assisted development | End-to-end operator integration |
| Capstone Project | Session 18 | Dual-operator development + integration + optimization + final defense | `add_rms_norm` + `quant_matmul` (both tailored to Qwen3-1.7B) |

---

## 3. Prerequisites

### 3.1 Technical Prerequisites (Required)

| Category | Requirements |
|----------|--------------|
| Programming Languages | **Proficient** in Python / C / C++ (pointers and memory management, structs, basic templates; operator development in the two-week bootcamp is primarily in C++) |
| Operating System | Linux command-line operations (directories, files, permissions, processes, environment variables) |
| Engineering Tools | Basic Makefile / CMake rules; basic Git branching and collaboration workflows |

### 3.2 Domain Prerequisites (Recommended)

- Pre-read the `cann_basics` section of [cann-learning-hub Quick Start](../../quick_start) (AI fundamentals, NPU hardware architecture, CANN software stack);
- PyTorch basics (tensor operations, model definition, and `forward` pass; directly used in Sessions 2–4 and 15–16);
- Matrix math fundamentals (matrix multiplication dimension rules and blocked/tiled multiplication concepts; directly used in Sessions 11–12).

### 3.3 Environment Prerequisites

- **Cloud Environment (Recommended)**: CANNLab cloud development environment (`cann_9.0.0 py3.11-A3-arm`); Atlas A3 series is required for training and inference labs;
- **Local Environment (Optional)**: Ascend development environment with CANN 9.0.0+ installed (Atlas A3 training/inference series).

---

## 4. Teaching Schedule & Lecture Slides (PPT) (10 Days, Morning Lectures + Afternoon Labs)

| Time Slot | Session | Topic | Key Points | Slides (PPT) |
|-----------|---------|-------|------------|--------------|
| **D1 Morning** | Session 1 | Ascend AI Ecosystem and CANN Architecture Foundations | Ascend ecosystem overview; CANN full-stack layers; Atlas product line | 2h, [PPT](../00_atomic_courses/02_framework/01_overview/artificial_intelligence_basics.pptx) |
| **D1 Afternoon** | Session 2 | Training LLMs with CANN | SFT/RL training concepts; torchtitan training workflow; Qwen3 baseline | 2h, [PPT](./two_weeks_course/02_03_llm_training_with_cann_2h.pptx) |
| **D2 Morning** | Session 3 | Deploying and Running LLM Inference with CANN | CANN inference toolchain; ATC model conversion; baseline inference workflow | 2h, [PPT](./two_weeks_course/04_llm_deployment_and_inference_with_cann_2h.pptx) |
| **D2 Afternoon** | Session 4 | LLM Inference Optimization and Best Practices with CANN | Quantization / operator fusion / graph mode / KV Cache; profiling bottleneck identification | 2h, [PPT](./two_weeks_course/05_llm_training_and_inference_optimization_overview_with_cann_2h.pptx) |
| **D3 Morning** | Session 5 | Introduction to Heterogeneous Computing and Ascend C Operator Programming | Host/Device heterogeneity; NPU architecture overview; Ascend C quick start | 2h, [PPT](../00_atomic_courses/04_ops_programming/01_ascendc/a2a3/01_a2a3_heterogeneous_computing_and_ascend_c_operator_programming_introduction.pptx) |
| **D3 Afternoon** | Session 6 | Introduction to the Ascend C (A2/A3) SIMD Programming Model | Kernel definition; memory hierarchy; synchronization mechanisms; operator compilation and Streams | 2h, [PPT](../00_atomic_courses/04_ops_programming/01_ascendc/a2a3/02_a2a3_ascend_c_simd_programming_model.pptx) |
| **D4 Morning** | Session 7 | Ascend C (A2/A3) Memory Vector Operator Programming Practice (**Base API**) | Base API programming paradigm; `LocalMemoryAllocator`; templated development | 2h, [PPT](../00_atomic_courses/04_ops_programming/01_ascendc/a2a3/03_a2a3_ascend_c_simd_memory_vector_operator_programming.pptx) |
| **D4 Afternoon** | Session 8 | Memory Vector Operator (Softmax) Programming Practice | Guided Softmax → independent implementation → online judge | 4h, shares Session 7 PPT |
| **D5 Morning** | Session 9 | Ascend C (A2/A3) Matrix Operator Programming Practice (Base API) | Cube Unit; Matmul high-level API; tiling and data layout | 2h, [PPT](../00_atomic_courses/04_ops_programming/01_ascendc/a2a3/04_a2a3_ascend_c_simd_matrix_operator_programming.pptx) |
| **D5 Afternoon** | Session 10 | Matrix Operator Programming Practice · Pure Lab | Guided GEMM → independent implementation → online judge | 4h, shares Session 11 PPT |
| **D6 Morning** | Session 11 | Ascend C (A2/A3) Fused Operator Programming Practice (**Base API**) | Fused operator patterns; multi-operator coordination; Matmul+LeakyReLU walkthrough | 2h + 2h, [PPT](../00_atomic_courses/04_ops_programming/01_ascendc/a2a3/05_a2a3_ascend_c_simd_fused_operator_programming.pptx) |
| **D6 Afternoon** | Session 12 | (Simple) Fused Operator (Matmul+LeakyReLU) Programming Practice | Guided fused operator → independent implementation → online judge | 4h pure lab, shares Session 12 slides |
| **D7 Morning** | Session 13 | Ascend C Debugging, Tuning, and Best Practices (1) | CPU simulation debugging; on-device NPU tuning; diagnosing common issues | 2h, [PPT](../00_atomic_courses/04_ops_programming/01_ascendc/a2a3/06_a2a3_ascend_c_operator_debugging_tuning_and_best_practices.pptx) |
| **D7 Afternoon** | Session 14 | Ascend C Debugging, Tuning, and Best Practices (2) | `msprof` performance profiling; Roofline analysis; bottleneck optimization techniques | 2h, shares Session 13 PPT |
| **D8 Morning** | Session 15 | Integrating Ascend C Operators into PyTorch (Single-Operator Call + Graph Verification) | Operator registration; single-operator invocation; AclGraph / GE graph integration | 2h, [PPT1](../00_atomic_courses/04_ops_programming/01_ascendc/a2a3/07_a2a3_ascend_c_operator_pytorch_single_operator_call.pptx), [PPT2](../00_atomic_courses/04_ops_programming/01_ascendc/ascend950/Ascend950_09_ascend_c_operator_graph_integration_pytorch_aclgraph_ge.pptx) |
| **D8 Afternoon** | Session 16 | PyTorch Integration of Ascend C Operators · Pure Lab | End-to-end integration → graph verification → online judge | 4h, shares Session 15 PPT |
| **D9 Morning** | Session 17 | Introduction to CANNBot-Assisted Ascend C Operator Development | CANNBot code generation / debugging / optimization; AI-assisted development practice | 1h, [PPT](./two_weeks_course/16_cannbot_operator_development_practice_1d.pptx) (full-day edition; 1h condensed edition planned separately) |
| **D9 Afternoon–D10** | Session 18 | Capstone Project + Final Defense | Dual-operator development; framework integration; performance optimization; final defense | 2–3h + sprint, [PPT](./two_weeks_course/17_a2a3_two_week_bootcamp_final_project.pptx) |

> **Key Milestone Notes:**
> - **D4 / D5 / D6 / D8 afternoons are 4h pure lab sessions** (no new lecture material; progressing from guided practice → independent implementation → online judge evaluation);
> - **D5 is the C API vs. Base API (Tensor API) dual-implementation comparison day**, requiring a comparison report covering development effort, lines of code, and performance;
> - **D7 covers Debugging & Tuning (1) and (2)** in two sessions (2h lecture + 2h lab each), sharing a single slide deck split across two focused topics;
> - **D9–D10 form the capstone project sprint**, completing dual-operator implementation, framework integration, and optional performance tuning, culminating in the final defense.

---

## 5. Per-Session Hands-On Labs (Hosted on CANN-Learning-Hub)

> Each session's hands-on lab is hosted as guided Notebooks in [cann-learning-hub](https://gitcode.com/cann/cann-learning-hub/), paired with the corresponding lecture (2h each; 4h on pure lab afternoons).

| Session | Lab Theme | Lab Content | Lab Path (cann-learning-hub) |
|---------|-----------|-------------|------------------------------|
| Session 1 | First Experience on NPU | Run PyTorch NPU HelloWorld to verify environment and compute capability | `quick_start/cann_basics/` |
| Session 2 | LLM Training Experience | Run Qwen3-1.7B SFT baseline training | `tutorials/sft_training_pipeline`, `tutorials/rl_training_pipeline` |
| Session 3 | LLM Baseline Inference | Deploy Qwen3 and run baseline inference | `tutorials/llm_inference/qwen3_1.7B` |
| Session 4 | Inference Optimization Lab | Profiling collection + verification of quantization / fusion / graph mode optimizations | `tutorials/llm_inference/qwen3_1.7B` |
| Session 5 | Ascend C Quick Start | Guided bring-up of the Add operator | `tutorials/ascendc_operator_development_light/01_basic_overview` |
| Session 6 | Programming Model Lab | Complete implementation of the vector addition operator | `tutorials/ascendc_operator_development_light/02_AscendC_basic` |
| Sessions 7–8 | Base API Vector Programming | Guided Base API practice | `tutorials/ascendc_operator_development_light/02_AscendC_basic` (Base API track) |
| Sessions 9–10 | Matrix Operator Programming | Guided Base API practice → independent GEMM implementation (D6 afternoon 4h pure lab) | `tutorials/ascendc_operator_development_light/03_simple_operator_practice` |
| Sessions 11–12 | Fused Operator Programming | Guided Matmul+LeakyReLU → independent implementation → online judge (D8 afternoon 4h pure lab) | `tutorials/ascendc_operator_development_light/02_AscendC_basic` |
| Sessions 13–14 | Debugging & Tuning Practice | Simulation / on-device debugging + `msprof` profiling → bottleneck identification and optimization | `tutorials/ascendc_operator_development_light/04_debug` |
| Sessions 15–16 | PyTorch Integration | Operator registration & single-operator invocation → graph-mode end-to-end verification (D8 afternoon 4h pure lab) | `tutorials/ascendc_operator_development_light/02_AscendC_basic`, `tutorials/ge_development` |
| Session 17 | CANNBot AI-Assisted Development | Operator generation via CANNBot + manual verification log | `tutorials/CANNBot` |
| Session 18 | Capstone Project | Dual-operator development + framework integration + performance optimization + defense (evaluation hosted on CANNJudge; see Section 6) | — |

> **Lab Directory Note:** The "Lab Path" column points to actual tutorial directories under `quick_start/` and `tutorials/` in the [cann-learning-hub](https://gitcode.com/cann/cann-learning-hub/) repository (this repo). Navigate to the corresponding directory to follow along with the Notebooks.

---

## 6. Exercises and Assignments (Hosted on CANNJudge)

> Post-session exercises reinforce concepts immediately after each lecture (online quiz / judge), mini-assignments validate hands-on deliverables (auto-graded: Easy = guided run / Medium = variant modification / Hard = independent implementation), and the capstone project serves as the final course deliverable. **CANNJudge problem links for per-session exercises, mini-assignments, and the capstone judge tasks are currently pending** and will be added once the platform is live (see the "CANNJudge Link" column in Section 6.1).

### 6.1 Per-Session Exercises and Mini-Assignments

> The "Reference Resources" column indicates the specific source for each assignment, **not all of which reside in the same repository**: unprefixed relative paths reside under `examples/` in the CANN `asc-devkit` repository (<https://gitcode.com/cann/asc-devkit/tree/master/examples>, primarily for operator development tasks); paths prefixed with `learning-hub:` reside in the `cann-learning-hub` tutorial repository (<https://gitcode.com/cann/cann-learning-hub/>, primarily for training/inference, toolchain, and tutorial tasks); assignments without reference resources are marked `—`.

| Session | Post-Session Exercise (CANNJudge Quiz) | Mini-Assignment (CANNJudge Auto-Graded) | Reference Resources | CANNJudge Link |
|---------|----------------------------------------|-----------------------------------------|---------------------|----------------|
| Session 1 | PyTorch NPU introductory exercises | `torch.matmul` invocation experiment | PyTorch API docs link | Pending CANNJudge link |
| Session 2 | Conceptual questions on SFT / RL training | Qwen3-1.7B SFT baseline bring-up (training pipeline execution) | learning-hub: `tutorials/sft_training_pipeline`, `tutorials/rl_training_pipeline` | Pending |
| Session 3 | Conceptual questions on CANN deployment & inference workflow | Qwen3 baseline inference bring-up (baseline notebook) | learning-hub: `tutorials/llm_inference/qwen3_1.7B` | Pending |
| Session 4 | Inference optimization matching questions (scenario → optimization technique) | Profiling collection + `op_statistic` bottleneck analysis brief | learning-hub: `tutorials/llm_inference/qwen3_1.7B` | Pending |
| Session 5 | Ascend C quick start | SIMD Hello World and Add operator quick start | `01_simd_cpp_api/00_introduction` | Pending |
| Session 6 | Ascend C SIMD programming model | Add operator modification | `01_simd_cpp_api/00_introduction` | Pending |
| Sessions 7–8 | Ascend C vector operator development | Add / ReLU / Softmax operators | `01_simd_cpp_api/00_introduction` | Pending |
| Sessions 9–10 | Ascend C matrix operator development | Matmul operator | `01_simd_cpp_api/00_introduction` | Pending |
| Sessions 11–12 | Ascend C fused operator development | Matmul+ReLU / GELU / LeakyReLU operators | `01_simd_cpp_api/00_introduction` | Pending |
| Sessions 13–14 | Debugging toolchain operational questions (simulation / on-device / `msprof`) | Performance bottleneck identification + before/after profiling report | `01_simd_cpp_api/01_utilities/04_profiling`, `01_simd_cpp_api/01_utilities/08_simulator` | Pending |
| Sessions 15–16 | Operator registration & graph integration workflow questions | End-to-end PyTorch custom operator invocation + graph verification | `01_simd_cpp_api/02_features/00_framework/00_pytorch` | Pending |
| Session 17 | CANNBot feature conceptual questions | CANNBot-generated operator + manual verification record | learning-hub: `tutorials/CANNBot` | Pending |
| Session 18 | — (Capstone sprint) | — (Proceed to capstone project) | — | — |

### 6.2 Capstone Project (Three Tiers)

> **Both capstone operators (`add_rms_norm` and `quant_matmul`) must match the Qwen3-1.7B LLM**. The `add_rms_norm` capstone consists of two parts: **Part 1 · Functional Bring-up** (Task 1, passing CANNJudge evaluation) → **Part 2 · Continuous Performance Optimization** (Task 3, speedup achieved + optimization path analysis).

| Task | Tier | Description | Evaluation Criteria |
|------|------|-------------|---------------------|
| **Task 1** | **Required** | Develop the **`add_rms_norm`** vector operator + **`quant_matmul`** matrix operator **matching Qwen3-1.7B** — Part 1: Functional Bring-up | Pass CANNJudge evaluation for both operators (correctness + performance ≥ 80% of reference) |
| **Task 2** | **Required** | **Integrate both operators into the PyTorch model** | Single-operator invocation correctness + graph-mode end-to-end verification |
| **Task 3** | Optional | **Continuously optimize** both operators to improve inference performance — Part 2: Performance Optimization | Speedup magnitude + optimization analysis evidence (profiling data + change log) |

> **Progression from the Two-Day Bootcamp:** Seamless vertical progression — the Two-Day Bootcamp introduces a single vector operator, while the Two-Week Bootcamp systematically extends this to dual operators (vector + matrix), framework integration, and performance optimization.

---

## 7. Study Recommendations

### 7.1 Two-Week Learning Pace

- **D1–D2 — "Understand + Experience"**: Build a holistic understanding of Ascend/CANN, bring up LLM training and inference, and grasp the top-down view of AI computing.
- **D3–D7 — "Core Skills + Deep Dive"**: Systematically master Ascend C operator development from introductory concepts → SIMD programming model → vector operators (dual APIs) → matrix operators → debugging & tuning (Parts 1 & 2). The 4h pure lab afternoons on D4/D5/D6 are the critical inflection points for skill growth.
- **D8–D10 — "Integrate + Deliver"**: Complete PyTorch operator integration, accelerate development with CANNBot, and deliver the dual-operator capstone project and final defense.

### 7.2 Keys to Success

1. **Pure Lab Afternoons Are the Turning Point**: The 4h pure labs on D4/D5/D6/D8 bridge the gap from "understanding" to "building." Complete them independently rather than merely following along.
2. **Think Deeply on Dual-API Comparison Day**: D5's C API vs. Base API comparison is not just about writing two versions of the code—it is about understanding the trade-off between abstraction levels (fine-grained control vs. development efficiency) so you can choose the right approach for future tasks.
3. **Ground Performance Tuning in Data**: Base both the D7 optimization labs and the optional capstone tuning task on profiling data. Record the performance impact of every change to form a closed loop of "measure → analyze → optimize → verify."
4. **Use CANNBot Wisely Without Over-Reliance**: Starting on D9, use CANNBot for code generation, error analysis, and optimization suggestions, but always manually verify all AI-generated code—especially correctness and performance.
5. **Peer Collaboration and Code Reviews**: Because the two-week bootcamp is intensive, pair up with peers for mutual code reviews and learn alternative implementation strategies from each other.

### 7.3 Next Steps & Specialization Paths

After completing the Two-Week Launch Bootcamp, learners can specialize along the following tracks:

| Track | Recommended Path | Goal |
|-------|------------------|------|
| **Peak-Performance Operators** | Advanced Ascend C atomic courses (peak-performance vector / matrix / fused operators) → hybrid SIMD & SIMT programming | Independently develop high-performance operators achieving 90%+ of theoretical hardware peak |
| **Operator Engineering** | Aclnn operator engineering → graph integration (PyTorch / AclGraph / GE) → custom collective communication operators | Acquire production-grade operator library engineering capabilities |
| **Deep Framework Development** | Deep TorchNPU practice → TorchAir / AclGraph → distributed training frameworks → graph fusion pass development | Contribute deeply to AI framework layer development and optimization |
| **LLM Systems Optimization** | Advanced LLM inference optimization → KV Cache / quantization / inference serving → distributed training (3D parallelism) → SuperPod architecture | Become a system-level LLM performance optimization specialist |

---

## 8. Further Learning References

| Resource | Link | Purpose |
|----------|------|---------|
| Ascend C API Implementations & Samples | <https://gitcode.com/cann/asc-devkit> | API source code, API usage examples, and reference operator implementations |
| Ascend C Programming Guide | <https://asc.gitcode.com> | Programming model, API usage, and best practices |
| CANN Domain Operator Samples Repository | <https://gitcode.com/cann/cann-samples/tree/master/Samples/> | Domain-specific operator sample implementations (benchmarks / references) |
| CANN Learning Hub | <https://gitcode.com/cann/cann-learning-hub/> | Full-stack tutorials and Notebook labs (practice platform for this course) |
| Textbook: *Ascend C Heterogeneous Parallel Programming* | <https://gitcode.com/HIT1920/AscendCBook> | Textbook on heterogeneous parallel programming |
