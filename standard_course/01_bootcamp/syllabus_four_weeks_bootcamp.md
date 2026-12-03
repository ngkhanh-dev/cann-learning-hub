# *Bootcamp (Four Weeks)* Course Syllabus

---

## 1. Course Overview

| Item | Details |
|------|---------|
| **Course Title** | Bootcamp (Four Weeks): Full-Stack CANN Operator Development in Practice (Transformer Architecture · End-to-End LLM Inference · Vector / Matrix / Fused Operators · PyPTO · Peak Performance · Community Practice) |
| **Course Type** | Intensive long-term bootcamp (university summer school / full-time corporate training / competition training camp) |
| **Schedule & Hours** | **20 working days ≈ 125 hours** (~38h theory + ~57h hands-on practice + ~30h capstone project & community tasks; primarily morning theory / afternoon practice, including multiple half-day and full-day pure-practice sessions) |
| **Target Audience** | Engineers and university students with programming fundamentals seeking systematic mastery of the CANN LLM inference pipeline, Ascend C vector/matrix/fused operator development, and PyPTO Python operator programming (no prior bootcamp required) |
| **Prerequisites** | Python/C/C++ basics; familiarity with Makefile / Git operations |
| **Companion Slides** | 17 slide decks total: 5 in [two_weeks_course/](./two_weeks_course/), 1 [AI Basics](../00_atomic_courses/02_framework/01_overview/artificial_intelligence_basics.pptx), 10 [a2a3 Atomic Courses](../00_atomic_courses/04_ops_programming/01_ascendc/a2a3/), and 1 [Ascend 950 Graph Integration](../00_atomic_courses/04_ops_programming/01_ascendc/ascend950/Ascend950_09_ascend_c_operator_graph_integration_pytorch_aclgraph_ge.pptx); Transformer architecture and PyPTO decks under development |
| **Practice Platforms** | `cann-learning-hub` (guided tutorial Notebooks) + CANNJudge (automated online judging) |
| **Graduation Criteria** | Independently complete `add_rms_norm` operator development (QWen3-1.7B scenario), PyTorch full-model integration, and performance optimization, plus one community task (submit a PR/issue or participate in an operator competition) |

---

## 2. Course Objectives and Content Plan

### 2.1 Three-Dimensional Objectives

| Dimension | Expected Outcomes |
|-----------|-------------------|
| **Knowledge** | (1) Master the Ascend ecosystem and full-stack CANN architecture; (2) Understand LLM Transformer architecture (Self-Attention, positional encoding, FFN, RMSNorm, and Qwen3 structure); (3) Master LLM deployment, inference, and inference optimization (best practices + quantization fundamentals); (4) Systematically master the Ascend C SIMD programming model and vector, matrix, and fused operator development; (5) Master functional/performance debugging methods and best practices; (6) Master the complete workflow for integrating operators into PyTorch and AclGraph / GE graphs; (7) Master the PyPTO Python operator programming paradigm and basic operator implementation; (8) Understand CANNBot AI-assisted development and peak-performance optimization methodologies |
| **Skills** | (1) Independently develop and pass judging for vector (Softmax), matrix (Matmul), and fused (Matmul+LeakyReLU) operators; (2) Develop and pass judging for basic elementwise/matmul operators using PyPTO; (3) Integrate operators into PyTorch and AclGraph / GE graphs with end-to-end verification; (4) Apply case-study methodologies to iteratively optimize operator performance and produce profiling data; (5) Complete the full loop of `add_rms_norm` development → QWen3-1.7B full-model integration → continuous optimization; (6) Complete one real-world community task (PR / issue / operator competition) |
| **Mindset** | Develop full-stack engineering thinking spanning "Architecture Foundations → Inference Pipeline → Operator Implementation → Framework & Graph Integration → Peak Performance → Community Practice," establishing a disciplined "Measure → Analyze → Optimize → Verify" performance loop and open-source collaboration mindset |

### 2.2 Graduate Competency Profile

Upon completing this course, learners will be able to:

- **Explain Deeply**: The full-stack CANN architecture, LLM Transformer and Qwen3 architectures, the LLM inference pipeline, the Ascend C SIMD programming model, and implementation principles for all three operator categories.
- **Implement Independently**: Develop vector, matrix, and fused operators from scratch and pass CANNJudge verification.
- **Prototype Rapidly**: Master the PyPTO Python operator programming paradigm to express and implement basic operators quickly in Python.
- **Tune to Peak Performance**: Use functional and performance debugging tools to pinpoint bottlenecks and apply case-study methodologies to approach peak hardware performance.
- **Integrate Cleanly**: Integrate custom operators into PyTorch single-operator execution as well as AclGraph / GE graphs with end-to-end verification.
- **Leverage AI Effectively**: Accelerate development and troubleshooting with CANNBot (including skill customization), while ensuring all AI-generated code undergoes rigorous manual verification.
- **Contribute to Open Source**: Engage in real open-source collaboration (PRs / issues / competitions) via community tasks, building sustainable learning and contribution habits.

### 2.3 Curriculum Plan

| Module | Lectures | Core Content | Key Deliverable |
|--------|----------|--------------|-----------------|
| LLM Architecture & End-to-End Inference | Lectures 1–6 | Ascend ecosystem & CANN architecture; Transformer architecture (Qwen3 structure); deployment & inference; inference optimization (best practices + quantization fundamentals); comprehensive inference lab | Qwen3 end-to-end inference bring-up + judging |
| Ascend C Programming Fundamentals | Lectures 7–10 | Introduction to heterogeneous computing; SIMD programming model; Memory-based vector operator programming | Independent Softmax vector operator implementation |
| Matrix & Fused Operators | Lectures 11–14 | Matrix operators (Matmul); fused operators (Matmul+LeakyReLU using Basic API) | Independent Matmul and fused operator implementations |
| Debugging, Tuning & Best Practices | Lectures 15–16 | Overview of functional & performance debugging; Ascend C best practices | Bottleneck localization & performance tuning report |
| Framework & Graph Integration | Lectures 17–20 | PyTorch operator integration; AclGraph / GE graph integration | End-to-end operator invocation + graph execution verification |
| AI-Assisted Development | Lecture 21 | CANNBot-based operator development practice (including customizing skills to optimize operators) | CANNBot-assisted development & skill tuning log |
| Peak Performance Case Studies | Lectures 22–24 | Step-by-step peak performance case studies for vector (Softmax), Matmul, and fused operators | Peak optimization methodology + performance data report |
| Python Operator Programming (PyPTO) | Lectures 25–26 | PyPTO programming paradigm (MPMD / computation graph); Python implementation of basic operators (morning theory + afternoon practice) | Independent PyPTO basic operator implementation + judging |
| Capstone Project & Community Practice | Lectures 27–28 | `add_rms_norm` development, full-model integration, and continuous optimization; community task (PR / issue / competition) | Capstone project + open-source contribution |

> **Progression Across the Four Bootcamps**: One-Day Bootcamp = single vector operator functional bring-up; Two-Day Bootcamp = vector operator + LLM training/inference onboarding (Qwen3-1.7B scenario); Two-Week Bootcamp = dual operators + framework integration (10-day compact edition); **Four-Week Bootcamp = Transformer architecture + full inference pipeline + vector / matrix / fused operators + AclGraph / GE graph integration + PyPTO Python operator programming + CANNBot module + peak performance case studies + community practice** (20-day comprehensive edition)—the most complete tier in the Bootcamp series.

---

## 3. Prerequisites

### 3.1 Knowledge Prerequisites (Mandatory)

| Category | Requirements |
|----------|--------------|
| Programming Languages | **Proficient** in Python / C / C++ (pointers and memory management, structs, basic templates; Ascend C development is C++-based, while PyPTO is Python-based) |
| System Operations | Linux CLI proficiency (directories / files / permissions / processes / environment variables) |
| Engineering Tools | Basic Makefile / CMake rules; Git branching and collaboration workflows (Lecture 28 community task requires PR submission) |

### 3.2 Domain Prerequisites (Recommended)

- Pre-read the `cann_basics` chapter in [cann-learning-hub Quick Start](../../quick_start) (AI fundamentals, NPU hardware architecture, CANN software stack).
- Deep learning and PyTorch fundamentals (tensor operations, model definitions, `forward` pass, basic attention concepts—directly used in Lectures 2–6 and 17–20).
- Matrix algebra fundamentals (matrix multiplication dimension rules and tiled/blocked matrix multiplication—directly used in Lectures 11–14 and 25–26).

### 3.3 Environment Prerequisites

- **Online Environment (Recommended)**: CANNLab cloud development environment (`cann_9.0.0 py3.11-A3-arm`); inference labs require an A3 series environment, and PyPTO labs require `pip install pypto`.
- **Local Environment (Optional)**: Ascend development environment with CANN 9.0.0+ installed (Atlas A2/A3 training/inference series).
- **Community Account (Mandatory for Week 4)**: Register a GitCode account and configure SSH / HTTPS access for submitting PRs / issues in the community task.

---

## 4. Teaching Schedule & Lecture Slides (PPT) (20 Days: Morning Theory + Afternoon Practice)

### Week 1 (W1): LLM Transformer Architecture, End-to-End Inference & Ascend C Onboarding (D1–D5)

| Slot | Lecture | Topic | Key Points | Lecture Slides |
|------|---------|-------|------------|----------------|
| **D1 Morning** | Lecture 1 | Ascend AI Industry Ecosystem & CANN Architecture Fundamentals | Ascend ecosystem overview; full-stack CANN layering; Atlas product line | 2h + 2h, [PPT](../00_atomic_courses/02_framework/01_overview/artificial_intelligence_basics.pptx) |
| **D1 Afternoon** | Lecture 2 | Introduction to LLM Transformer Architecture | Overall Transformer architecture; Self-Attention & positional encoding; FFN / residual connections / RMSNorm; Qwen3 architecture breakdown | 2h + 2h, slides under development |
| **D2 Morning** | Lecture 3 | Deploying and Running LLM Inference with CANN | CANN inference toolchain; ATC model conversion; baseline inference workflow | 2h + 2h, [PPT](./two_weeks_course/04_llm_deployment_and_inference_with_cann_2h.pptx) |
| **D2 Afternoon** | Lecture 4 | LLM Inference Optimization and Best Practices with CANN | Quantization / operator fusion / graph mode / KV Cache; Profiling localization | 2h + 2h, [PPT](./two_weeks_course/05_llm_training_and_inference_optimization_overview_with_cann_2h.pptx) |
| **D3 Morning** | Lecture 5 | LLM Quantization Fundamentals | Quantization principles (INT8 / INT4, symmetric / asymmetric); W8A8 & weight quantization; KV Cache quantization; accuracy-performance trade-offs | 2h, [PPT](./two_weeks_course/02_04_llm_quantization_with_cann_2h.pptx) |
| **D3 Afternoon** | Lecture 6 | LLM Inference Lab | Baseline inference → optimization validation → judging (CANN-Learning-Hub + CANNJudge exercises) | 4h pure practice, shares Lectures 3–5 PPT |
| **D4 Morning** | Lecture 7 | Introduction to Heterogeneous Computing & Ascend C Operator Programming | Host/Device heterogeneity; NPU architecture overview; Ascend C quick start | 2h + 2h, [PPT](../00_atomic_courses/04_ops_programming/01_ascendc/a2a3/01_a2a3_heterogeneous_computing_and_ascend_c_operator_programming_introduction.pptx) |
| **D4 Afternoon** | Lecture 8 | Introduction to the Ascend C (A2/A3) SIMD Programming Model | Kernel definition; memory hierarchy; synchronization mechanisms; operator compilation & Streams | 2h + 2h, [PPT](../00_atomic_courses/04_ops_programming/01_ascendc/a2a3/02_a2a3_ascend_c_simd_programming_model.pptx) |
| **D5 Morning** | Lecture 9 | Ascend C (A2/A3) Memory-Based Vector Operator Programming Model | Data movement APIs; vector compute APIs; Softmax implementation breakdown | 2h, [PPT](../00_atomic_courses/04_ops_programming/01_ascendc/a2a3/03_a2a3_ascend_c_simd_memory_vector_operator_programming.pptx) |
| **D5 Afternoon** | Lecture 10 | Memory-Based Vector Operator (Softmax) Programming Lab | Guided Softmax → independent implementation → judging (CANN-Learning-Hub + CANNJudge exercises) | 4h pure practice, shares Lecture 9 PPT |

### Week 2 (W2): Vector / Matrix / Fused Operators, Debugging & Integration (D6–D10)

| Slot | Lecture | Topic | Key Points | Lecture Slides |
|------|---------|-------|------------|----------------|
| **D6 Morning** | Lecture 11 | Ascend C (A2/A3) Matrix Operator Programming | Cube Unit; Matmul high-level API; tiling and data layout | 2h, [PPT](../00_atomic_courses/04_ops_programming/01_ascendc/a2a3/04_a2a3_ascend_c_simd_matrix_operator_programming.pptx) |
| **D6 Afternoon** | Lecture 12 | Matrix Operator (Matmul) Programming Lab | Guided GEMM → independent implementation → judging (CANN-Learning-Hub + CANNJudge exercises) | 4h pure practice, shares Lecture 11 PPT |
| **D7 Morning** | Lecture 13 | Ascend C (A2/A3) Fused Operator Programming (**Basic API**) | Fused operator patterns; multi-operator coordination; Matmul+LeakyReLU breakdown | 2h, [PPT](../00_atomic_courses/04_ops_programming/01_ascendc/a2a3/05_a2a3_ascend_c_simd_fused_operator_programming.pptx) |
| **D7 Afternoon** | Lecture 14 | (Basic) Fused Operator (Matmul+LeakyReLU) Programming Lab | Guided fused operator → independent implementation → judging (CANN-Learning-Hub + CANNJudge exercises) | 4h pure practice, shares Lecture 13 PPT |
| **D8 Morning** | Lecture 15 | Overview of Ascend C Functional & Performance Debugging | CPU simulation debugging; on-device NPU debugging; `msprof` performance profiling; Profiler usage & simulation performance statistics | 2h + 1h, [PPT](../00_atomic_courses/04_ops_programming/01_ascendc/a2a3/06_a2a3_ascend_c_operator_debugging_tuning_and_best_practices.pptx) |
| **D8 Afternoon** | Lecture 16 | Ascend C Best Practices | Common issue diagnosis; performance optimization patterns; engineering guidelines; UB bank conflict & DataCopy movement case studies | 1h + 2h, shares Lecture 15 PPT |
| **D9 Morning** | Lecture 17 | Integrating Ascend C Operators into PyTorch | Operator registration; single-operator invocation; Softmax/Matmul integration demo | 2h + 1h, [PPT](../00_atomic_courses/04_ops_programming/01_ascendc/a2a3/07_a2a3_ascend_c_operator_pytorch_single_operator_call.pptx) |
| **D9 Afternoon** | Lecture 18 | PyTorch Operator Integration Lab (Softmax/Matmul, etc.) | End-to-end integration → verification → judging | 3h pure practice, shares Lecture 17 PPT |
| **D10 Morning** | Lecture 19 | Integrating Ascend C Operators into AclGraph (Theory) | AclGraph construction and execution; graph integration principles and workflow | 1h, [PPT](../00_atomic_courses/04_ops_programming/01_ascendc/ascend950/Ascend950_09_ascend_c_operator_graph_integration_pytorch_aclgraph_ge.pptx) |
| **D10 Morning** | Lecture 20 | Integrating Ascend C Operators into GE Graphs (Theory) | GE graph integration; graph compilation and execution principles | 1h, shares Lecture 19 PPT |
| **D10 Afternoon** | Lectures 19–20 | AclGraph / GE Graph Integration Lab (Softmax/Matmul, etc.) | End-to-end graph integration → graph execution verification → judging | 3h pure practice, shares Lecture 19 PPT |

### Week 3 (W3): Graph Integration, CANNBot, Peak Performance Case Studies & PyPTO (D11–D15)

| Slot | Lecture | Topic | Key Points | Lecture Slides |
|------|---------|-------|------------|----------------|
| **D11 Full Day** | Lecture 21 | CANNBot-Based Operator Development Practice | CANNBot code generation / debugging / optimization; **customizing skills to optimize operators** | 2h + 4h, [PPT](./two_weeks_course/16_cannbot_operator_development_practice_1d.pptx) |
| **D12 Full Day** | Lecture 22 | Case Study & Lab: Achieving Peak Performance for Vector Operator Softmax | Optimization path walkthrough (multi-core / TilingKey branching / Double Buffering / pipeline tuning / UB reuse / OnlineSoftmax); reproduction & beating the baseline | 2h case study + 4h lab, [PPT](../00_atomic_courses/04_ops_programming/01_ascendc/a2a3/a2a3_softmax_membase_optimization_2h.pptx) |
| **D13 Full Day** | Lecture 23 | Case Study & Lab: Achieving Peak Performance for Matmul | Optimization path walkthrough (Cube multi-core / swizzled serpentine data feeding / staggered core partitioning / low-level API pipelining / L1 4-stage buffering / shape generalization); reproduction & beating the baseline | 2h case study + 4h lab, [PPT](../00_atomic_courses/04_ops_programming/01_ascendc/a2a3/a2a3_matmul_optimization.pptx) |
| **D14 Full Day** | Lecture 24 | Case Study & Lab: Achieving Peak Performance for Fused Operators (Matmul+LeakyReLU, etc.) | Optimization path walkthrough (Mix fusion / 2D core partitioning / serpentine SWAT scheduling / low-level API + L1 multi-buffering / deep Cube-Vector fusion / L1 bank conflict avoidance); reproduction & beating the baseline | 2h case study + 4h lab, [PPT](../00_atomic_courses/04_ops_programming/01_ascendc/a2a3/a2a3_matmul_leakyrelu_fusion_optimization.pptx) |
| **D15 Morning** | Lecture 25 | CANN Python Operator Programming: PyPTO (Theory) | Relationship between PyPTO and Ascend C; Host/Kernel division & MPMD programming paradigm; computation graph & swimlane diagram; Hello World execution flow | 3h theory, [PPT](../00_atomic_courses/04_ops_programming/02_pypto/01_pypto_basic_3.1.pptx) |
| **D15 Afternoon** | Lecture 26 | PyPTO Operator Programming Lab | PyPTO environment setup → Python implementation of elementwise / matmul basic operators → judging (CANN-Learning-Hub + CANNJudge exercises) | 3h pure practice, shares Lecture 25 slides |

### Week 4 (W4): Capstone Project & Community Practice (D16–D20)

| Slot | Lecture | Topic | Key Points | Lecture Slides |
|------|---------|-------|------------|----------------|
| **D16–D17** | Lecture 27 | Capstone Project: AddRMSNorm Operator Development, Full-Model Integration & Optimization | `add_rms_norm` development (Assignment 1) → PyTorch QWen3-1.7B full-model integration (Assignment 2) → continuous performance optimization (Assignment 3) | Full day × 2, [PPT](./two_weeks_course/17_a2a3_two_week_bootcamp_final_project.pptx) (capstone reference guide) |
| **D18–D20** | Lecture 28 | Community Task Practice | Select any community task (`cann-learning-hub` / `cann-samples`, etc.), submit a PR or issue, or participate in an operator competition | Full day × 3, — (mentoring & Q&A) |

> **Key Milestone Notes:**
> - **D3 / D5 / D6 / D7 afternoons are 4h pure-practice sessions, and D9 / D10 afternoons are 3h pure-practice sessions** (consistently following "CANN-Learning-Hub guided lab + CANNJudge judging").
> - **D11 is a full-day CANNBot deep-dive** (2h theory + hands-on lab, including the advanced workflow of customizing skills to optimize operators).
> - **D12–D14 form the Peak Performance Case Study Trilogy** (Vector → Matmul → Fused: walkthrough + reproduction lab).
> - **D15 is a full-day PyPTO module** (morning theory + afternoon lab, introducing the Python operator programming paradigm).
> - **D16–D17 are the Capstone Project Sprint** (Assignments 1–3: development → integration → optimization).
> - **D18–D20 are the Community Task Practice Period** (Assignment 4: PR / issue submission or operator competition participation).

---

## 5. Per-Lecture Hands-On Practice

> Each lecture's hands-on practice is paired with theory and hosted via guided Notebooks and companion samples in [cann-learning-hub](https://gitcode.com/cann/cann-learning-hub/). Half-day and full-day pure-practice sessions progress through "guided walkthrough → independent implementation → automated judging."

| Lecture | Practice Topic | Practice Content | Practice Path / Resources |
|---------|----------------|------------------|---------------------------|
| Lecture 1 | First NPU Environment Experience | Run PyTorch NPU HelloWorld to verify environment and compute capability | `quick_start/cann_basics/` |
| Lecture 2 | Transformer Architecture Exploration | Module-by-module Qwen3 breakdown (Attention / FFN / RMSNorm) and tensor shape inspection | TBD (in progress) |
| Lecture 3 | LLM Baseline Inference | Deploy Qwen3 and run baseline inference | `tutorials/llm_inference/qwen3_1.7B` |
| Lecture 4 | Inference Optimization Lab | Profiling collection + validation of quantization / fusion / graph mode optimizations | `tutorials/llm_inference/qwen3_1.7B` |
| Lectures 5–6 | Comprehensive LLM Inference Lab | Baseline inference → quantization & optimization validation → judging (D3 afternoon 4h pure practice) | `tutorials/llm_inference/qwen3_1.7B` |
| Lecture 7 | Ascend C Quick Start | Guided Add operator bring-up | `tutorials/ascendc_operator_development_light/01_basic_overview` |
| Lecture 8 | Programming Model Lab | Complete implementation of vector addition operator | `tutorials/ascendc_operator_development_light/02_AscendC_basic` |
| Lectures 9–10 | Vector Operator Programming | Guided Softmax → independent implementation → judging (D5 afternoon 4h pure practice) | `tutorials/ascendc_operator_development_light/02_AscendC_basic` |
| Lectures 11–12 | Matrix Operator Programming | Guided Matmul → independent GEMM implementation → judging (D6 afternoon 4h pure practice) | `tutorials/ascendc_operator_development_light/03_simple_operator_practice` |
| Lectures 13–14 | Fused Operator Programming | Guided Matmul+LeakyReLU → independent implementation → judging (D7 afternoon 4h pure practice) | `tutorials/ascendc_operator_development_light/03_simple_operator_practice` |
| Lectures 15–16 | Debugging & Tuning Lab | Simulation / on-device debugging + `msprof` profiling → bottleneck localization & optimization | `tutorials/ascendc_operator_development_light/04_debug` |
| Lectures 17–18 | PyTorch Integration | Operator registration & single-operator invocation → end-to-end verification (D9 afternoon 3h pure practice) | `tutorials/ascendc_operator_development_light/02_AscendC_basic` |
| Lectures 19–20 | AclGraph / GE Graph Integration | Operator graph integration → end-to-end graph execution verification (D10 afternoon 3h pure practice covering both AclGraph and GE) | `tutorials/ge_development` |
| Lecture 21 | CANNBot AI-Assisted Dev | Generate / debug / optimize operators with CANNBot + skill customization tuning log | `tutorials/CANNBot` |
| Lecture 22 | Vector Operator Peak Performance | Implement and verify Softmax V00–V06 step by step; compare short/medium/long-row performance and submit optimization report | [Full-Version Practice Repo](https://gitcode.com/xujiachen8/softmax-demo-dav2201-practise) (fill in TODOs and run `bash test.sh`); [Official Sample](https://gitcode.com/cann/cann-samples/tree/master/Samples/2_Performance/softmax_membase_story) |
| Lecture 23 | Matrix Operator Peak Performance | Step-by-step Matmul peak optimization lab + performance data report | `tutorials/ascendc_operator_development/08_performance_optimization` |
| Lecture 24 | Fused Operator Peak Performance | Step-by-step Matmul+LeakyReLU fused operator peak optimization lab + performance data report | [cann-samples: Official Matmul+LeakyReLU Fusion Sample](https://gitcode.com/cann/cann-samples/tree/master/Samples/2_Performance/matmul_leakyrelu_fusion_story) |
| Lecture 25 | PyPTO Paradigm Lab | PyPTO environment setup (`pip install pypto`) → Hello World bring-up → programming paradigm & computation graph | `tutorials/pypto_development/01_cann_chip_pypto_intro`, `tutorials/pypto_development/02_pypto_operator_development_basics` |
| Lecture 26 | PyPTO Operator Dev Lab | Implement basic elementwise / matmul / reduction operators in PyPTO → judging (D15 afternoon 3h pure practice) | `tutorials/pypto_development/03_beginner_operator_practice` |
| Lecture 27 | Capstone Project | `add_rms_norm` development + QWen3-1.7B full-model integration + continuous optimization (judging on CANNJudge; see Section 6) | — |
| Lecture 28 | Community Task | Select any community task and submit a PR / issue (see Section 6 Assignment 4) | — (community repos such as [cann-learning-hub](https://gitcode.com/cann/cann-learning-hub/), [cann-samples](https://gitcode.com/cann/cann-samples/)) |

> **Practice Directory Note:** Unprefixed relative paths reside under `quick_start/` and `tutorials/` in [cann-learning-hub](https://gitcode.com/cann/cann-learning-hub/) (this repository); external practice repositories and official samples use full URLs.

---

## 6. Post-Class Exercises & Assignments (Hosted on CANNJudge)

> Post-class exercises reinforce concepts immediately after each lecture (online question bank / judging), mini-assignments verify hands-on deliverables (automated judging: Easy = guided bring-up / Medium = variant modification / Hard = independent implementation), and the capstone project is the final deliverable. **Lecture 22 already provides the CANNJudge `SoftmaxRowFP32` entry point, and Lectures 13–14 and 24 provide the `MatmulLeakyRelu` entry point; remaining problem links are pending** (see the "CANNJudge Link" column in Section 6.1).

### 6.1 Per-Lecture Exercises and Mini-Assignments

> The "Reference Resources" column lists specific reference sources per lecture and **spans multiple repositories**: unprefixed relative paths refer to `examples/` in the CANN `asc-devkit` repository (<https://gitcode.com/cann/asc-devkit/tree/master/examples>, mainly operator development assignments); `learning-hub:` prefixed paths refer to `cann-learning-hub` (<https://gitcode.com/cann/cann-learning-hub/>, mainly training/inference, toolchain, and tutorial assignments); assignments without reference resources are marked `—`.

| Lecture | Post-Class Exercise (CANNJudge Online Bank) | Mini-Assignment (CANNJudge Evaluation) | Reference Resources | CANNJudge Link |
|---------|---------------------------------------------|----------------------------------------|---------------------|----------------|
| Lecture 1 | Ascend ecosystem & CANN layered architecture concepts | NPU environment check: HelloWorld + compute capability submission | learning-hub: `quick_start/cann_basics/` | TBD |
| Lecture 2 | Transformer architecture concepts (Self-Attention / positional encoding / RMSNorm) | Brief module-by-module Qwen3 architecture breakdown | — | TBD |
| Lecture 3 | CANN deployment & inference workflow concepts | Qwen3 baseline inference bring-up (baseline notebook) | learning-hub: `tutorials/llm_inference/qwen3_1.7B` | TBD |
| Lecture 4 | Inference optimization matching quiz (scenario → technique) | Profiling collection + `op_statistic` bottleneck analysis brief | learning-hub: `tutorials/llm_inference/qwen3_1.7B` | TBD |
| Lecture 5 | Quantization fundamentals (principles / accuracy-performance trade-offs) | Quantization strategy analysis exercise (W8A8 / KV Cache quantization) | — | TBD |
| Lecture 6 | Comprehensive inference lab quiz | Baseline inference → optimization validation → judging (hosted in D3 afternoon 4h lab) | learning-hub: `tutorials/llm_inference/qwen3_1.7B` | TBD |
| Lecture 7 | Heterogeneous computing & Ascend C concepts | SIMD Hello World & Add operator quick-start judging (**Easy**: functional bring-up) | `01_simd_cpp_api/00_introduction` | TBD |
| Lecture 8 | Programming model concepts (kernel / memory / synchronization) | Add operator generalization judging (arbitrary `data_len`) | `01_simd_cpp_api/00_introduction` | TBD |
| Lectures 9–10 | Vector operator programming API quiz | Independent Softmax implementation judging (**Medium**) | `01_simd_cpp_api/00_introduction` | TBD |
| Lectures 11–12 | Matmul high-level API guided quiz | Independent GEMM operator implementation judging | `01_simd_cpp_api/00_introduction` | TBD |
| Lectures 13–14 | Fused operator pattern concepts | Independent Matmul+LeakyReLU fused operator judging (**Hard**) | `01_simd_cpp_api/00_introduction/03_fusion_operation/matmul_leakyrelu_basic_api` | [MatmulLeakyRelu](https://cannjudge.cn/public/vector/matmulleakyrelu) |
| Lecture 15 | Debugging toolchain operations (simulation / on-device / `msprof`) | Profiler usage & simulation performance statistics lab | `01_simd_cpp_api/01_utilities/04_profiling`, `01_simd_cpp_api/01_utilities/08_simulator` | TBD |
| Lecture 16 | Best practices case quiz (UB Bank / DataCopy) | UB bank conflict & DataCopy movement case analysis | `01_simd_cpp_api/05_best_practices/04_memory_access` | TBD |
| Lectures 17–18 | Operator registration & invocation workflow quiz | PyTorch single-operator invocation lab: Softmax / Matmul end-to-end judging | `01_simd_cpp_api/02_features/00_framework/00_pytorch` | TBD |
| Lecture 19 | AclGraph integration workflow quiz | AclGraph construction & operator graph integration exercise (hosted in D10 afternoon lab) | `01_simd_cpp_api/02_features/00_framework/00_pytorch`, `04_aclgraph` | TBD |
| Lecture 20 | GE graph integration workflow quiz | GE graph integration end-to-end verification (hosted in D10 afternoon lab) | `01_simd_cpp_api/02_features/00_framework/03_ge` | TBD |
| Lecture 21 | CANNBot feature concepts | CANNBot operator generation + skill customization tuning log | learning-hub: `tutorials/CANNBot` | TBD |
| Lecture 22 | Vector peak optimization methodology quiz | `SoftmaxRowFP32` correctness check & per-version performance optimization report (vs. baseline) | [cann-samples: Official Softmax MemBase Sample](https://gitcode.com/cann/cann-samples/tree/master/Samples/2_Performance/softmax_membase_story) | [SoftmaxRowFP32](https://cannjudge.cn/public/vector/softmaxrowfp32) |
| Lecture 23 | Tiling / pipelining strategy quiz | Matmul operator optimization data report (vs. baseline) | `01_simd_cpp_api/05_best_practices/01_matrix_compute/matmul_basic_api_high_performance` | TBD |
| Lecture 24 | Fusion optimization methodology quiz | Matmul+LeakyReLU fused operator optimization data report (vs. baseline) | [cann-samples: Official Matmul+LeakyReLU Fusion Sample](https://gitcode.com/cann/cann-samples/tree/master/Samples/2_Performance/matmul_leakyrelu_fusion_story) | [MatmulLeakyRelu](https://cannjudge.cn/public/vector/matmulleakyrelu) |
| Lecture 25 | PyPTO paradigm concepts (MPMD / computation graph / swimlane diagram) | PyPTO Hello World + programming paradigm lab | learning-hub: `tutorials/pypto_development/01_cann_chip_pypto_intro`, `tutorials/pypto_development/02_pypto_operator_development_basics` | TBD |
| Lecture 26 | PyPTO operator expression quiz | PyPTO elementwise / matmul basic operator implementation judging | learning-hub: `tutorials/pypto_development/03_beginner_operator_practice` | TBD |
| Lecture 27 | — (Capstone sprint) | — (Proceed to capstone project) | — | — |
| Lecture 28 | — (Community practice) | — (Hosted by Assignment 4) | — | — |

### 6.2 Capstone Project (4 Tiers, All Mandatory)

> **The `add_rms_norm` capstone project consists of two parts**: **Part 1 · Functional Bring-Up** (Assignment 1, passing CANNJudge) → **Part 2 · Continuous Performance Optimization** (Assignment 3, speedup metrics + optimization path analysis). Assignment 2 (full-model integration) and Assignment 4 (community task) are independent mandatory dimensions.

| Assignment | Requirement | Content | Evaluation Criteria |
|------------|-------------|---------|---------------------|
| **Assignment 1** | **Mandatory** | Develop vector operator **`add_rms_norm`** (only needs to support QWen3-1.7B) — Part 1: Functional bring-up | Passes CANNJudge (correctness) |
| **Assignment 2** | **Mandatory** | Integrate `add_rms_norm` into **PyTorch QWen3-1.7B** | End-to-end full-model execution with correct inference outputs |
| **Assignment 3** | **Mandatory** | **Continuously optimize** `add_rms_norm` to improve inference model performance — Part 2: Continuous performance optimization | Speedup data + optimization path analysis (profiling evidence + change breakdown) |
| **Assignment 4** | **Mandatory** | Select any **community task** or **operator competition** | PR / issue submission record, or competition participation proof |

> **Connection to the Two-Week Bootcamp:** Two-Week Bootcamp = dual operators + integration + optional optimization (10 days). The Four-Week Bootcamp delivers complete training across "Transformer Architecture → Full Inference Pipeline → Three Operator Categories → Graph Integration → Peak Performance → PyPTO" over 20 days, with all capstone assignments mandatory and concluding with a real open-source community contribution (Assignment 4) that bridges directly into open-source communities and operator competitions.

---

## 7. Study Recommendations

### 7.1 Four-Week Learning Cadence

- **W1 ("Transformer Architecture + Full Inference Pipeline + Onboarding")**: Build a system-level LLM perspective from Transformer architecture (Qwen3 structure) through the inference pipeline (deployment → optimization → quantization → comprehensive lab); transition into Ascend C onboarding on D4.
- **W2 ("Operator Trilogy + Integration")**: Master vector → matrix → fused operators one category at a time (each with morning theory + afternoon pure practice), followed by debugging/tuning and PyTorch integration.
- **W3 ("Graph Integration + AI-Assisted Dev + Peak Performance + PyPTO")**: Integrate operators into AclGraph / GE graphs, complete the full-day CANNBot module (including skill customization), dissect peak performance optimization paths across three case-study days, and conclude with a full-day PyPTO module (morning theory + afternoon lab) to master Python operator programming.
- **W4 ("Capstone + Community")**: Complete `add_rms_norm` development, full-model integration, and optimization on D16–D17 (Assignments 1–3), then focus on the community task on D18–D20 (Assignment 4).

### 7.2 Keys to Success

1. **Pure-practice afternoons are the turning point**: The afternoon labs on D3, D5, D6, and D7 bridge the gap from understanding to doing—complete them independently rather than merely following along.
2. **Master the "why" behind Transformers and quantization**: RMSNorm in Lecture 2 maps directly to the capstone `add_rms_norm` operator, and Lecture 5 quantization underpins inference optimization labs—understand the theory thoroughly before coding.
3. **Turn peak-performance case studies into a repeatable methodology**: Do not treat D12–D14 as passive demos; record profiling data for every optimization step to internalize the "Measure → Analyze → Optimize → Verify" loop, which directly supports Capstone Assignment 3.
4. **Graph integration marks production readiness**: Moving an operator from "works standalone" to "runs inside a computation graph" is the hallmark of production-grade engineering—thoroughly master the AclGraph / GE labs starting on D10.
5. **PyPTO opens the door to multi-paradigm development**: The D15 full-day module introduces Python operator programming alongside Ascend C (C++), laying the groundwork for TileLang, PyAsc, and other multi-language operator frameworks.
6. **Use CANNBot wisely without over-relying on it**: The D11 module covers customizing skills for operator optimization; while CANNBot excels at code generation, error analysis, and tuning suggestions, all AI-generated code must be manually verified for correctness and performance.
7. **Select your community task early**: Start browsing community issues and task lists during W3 and lock in your topic before D18 to avoid last-minute rushes.
8. **Pair learning + code reviews**: Given the four-week depth and pace, peer collaboration and mutual code reviews significantly accelerate progress.

### 7.3 Subsequent Learning Paths

After completing the Four-Week Bootcamp, learners may specialize along the following tracks:

| Track | Recommended Path | Goal |
|-------|------------------|------|
| **Ascend 950 Operator Programming** | 950 SIMD Programming Model (L4-02) → Reg Vector (L4-04) → Matrix/Fused (L4-05–06) → SIMT (L4-07–08) → Hybrid SIMD & SIMT Programming (L4-12–13) | Dual-platform operator development capability including Ascend 950 |
| **Peak Operator Performance** | SIMD Best Practices (L4-10) → SIMT Best Practices (L4-11) → Hybrid SIMD & SIMT Programming (L4-12–13, unified across platforms) | Independently develop high-performance operators reaching 90%+ of theoretical peak |
| **Operator Engineering** | Graph Integration (L4-15) → Custom Communication Operators (L4-17) → Aclnn Extensions (L3-02) | Production operator-library engineering capability |
| **Multi-Language Operator Development** | PyPTO Fundamentals completed in-course (D15) → Advanced PyPTO (L4-31–35) → TileLang (L4-36–40) → PyAsc (L4-41–44) | Mastery of multiple operator programming paradigms |
| **Frameworks & LLM Systems** | L2 advanced inference / graph framework courses; optionally add LLM training courses (SFT / RL) to complete the training pipeline | Framework development & systems optimization specialist |

---

## 8. Further Learning Resources

| Resource | Link | Purpose |
|----------|------|---------|
| Ascend C API Implementation & Samples | <https://gitcode.com/cann/asc-devkit> | API source code, usage examples, and operator reference implementations |
| Ascend C Programming Guide | <https://asc.gitcode.com> | Programming model, API usage, and best practices |
| CANN Operator Samples Repository | <https://gitcode.com/cann/cann-samples/tree/master/Samples/> | Domain-specific operator samples (benchmarks / reference implementations / community task topics) |
| CANN Learning Hub | <https://gitcode.com/cann/cann-learning-hub/> | Full-stack tutorials and Notebook labs (practice host / community task topics) |
| Textbook: *Ascend C Heterogeneous Parallel Programming* | <https://gitcode.com/HIT1920/AscendCBook> | Textbook on heterogeneous parallel programming |
