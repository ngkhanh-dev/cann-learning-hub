# Ascend AI and Data Intelligence for Complex Systems Syllabus

---

## 1. Course Information

| Item | Details |
|------|------|
| **Course title** | Ascend AI and Data Intelligence for Complex Systems |
| **Course type** | Credit-bearing, interdisciplinary industry course (university major elective, 16 weeks) |
| **Contact hours** | **Approximately 32 class hours** (26 required and 6 optional elective hours), plus an 8-hour capstone outside class and approximately 2 hours of guided practice per lecture. Part I: 4 lectures (Weeks 1–4). Part II: 6 lectures (Weeks 5–10). Part III: 3 required lectures (Weeks 11–13) and 3 optional electives (Weeks 14–16). Capstone: outside class in Weeks 13–16, with a final defense. |
| **Audience** | Upper-level undergraduate and graduate students in data science, AI, and related disciplines |
| **Prerequisites** | Python programming, basic machine learning and deep learning concepts, and familiarity with industry data |
| **Course slides** | Four slide decks for Part I (in development), eight for Part II, four required and six elective decks for Part III (Ascend C 950), and one capstone brief |
| **Practice platform** | Guided notebooks in cann-learning-hub and automated grading through CANNJudge |
| **Completion requirements** | Pass each lecture's CANNJudge exercises, complete either Assignment 1 or Assignment 2 as a capstone and pass its defense. Assignment 3, an open-source contribution, earns extra credit. |
| **Follow-on course** | Part II of *AI Computing and Neural Network Architecture Practice*, a 36-hour operator curriculum covering two architectures |

---

## 2. Learning Objectives and Course Plan

### 2.1 Learning Objectives

| Objective | Expected outcome |
|---------|---------|
| **Knowledge** | ① Understand the Ascend ecosystem and CANN stack. ② Use the full ATC offline compilation and inference deployment workflow. ③ Explain key large-model training and inference optimizations, including prefill–decode (PD) disaggregation, KV cache pooling, and automatic operator fusion in training. ④ Understand basic Ascend C operator programming, debugging, and tuning. |
| **Practical skills** | ① Compile, deploy, and validate inference on an NPU, and report inference performance. ② Develop basic vector operators such as Add, ReLU, and LayerNorm, debug them, call them individually in PyTorch, and validate graph integration. ③ Optimize inference for data intelligence tasks such as recommendation, retrieval, or time-series analysis and quantify the gains. ④ Pass basic and advanced operator exercises on CANNJudge. |
| **Professional practice** | Reason jointly about data, models, and compute. Adopt an iterative measure → analyze → optimize → verify workflow. Analyze performance in complex systems, develop engineering skills, and collaborate in open source. |

### 2.2 Competencies at Completion

By the end of the course, learners will be able to:

- **Explain the stack**: Describe the CANN layers and the large-model workflow from ATC compilation through training, deployment, inference, and optimization.
- **Use the tools**: Independently convert a model and verify its inference using the ATC offline compilation and deployment toolchain.
- **Run the workflow**: Train Qwen3-1.7B and run inference end to end, identify bottlenecks, and write a performance report.
- **Implement operators**: Independently develop basic vector operators and pass CANNJudge exercises.
- **Tune operators**: Locate performance bottlenecks with debugging tools and apply optimization best practices.
- **Integrate operators**: Call an operator from PyTorch, integrate it into AclGraph and GE graphs, and validate the result end to end.
- **Contribute upstream**: Submit a PR to the Ascend CANN community and have it merged.

### 2.3 Course Plan

| Module | Lecture | Core topics | Deliverable | Atomic lesson mapping |
|------|------|---------|---------|-----------|
| Complex systems in industry and data intelligence | 1–4 | Complex systems and data intelligence, system architectures for recommendation, retrieval, and time series, coordination of data, models, and compute, performance engineering, and the course workflow | Industry context and potential capstone topics | — |
| Large language model training and inference | 5–10 | Ascend and CANN architecture, ATC offline compilation and inference, SFT and RL training, Qwen3-1.7B deployment and inference, graph-based inference optimization, PD disaggregation, KV cache pooling, and training with automatic fusion | End-to-end Qwen3 training and inference, plus per-lecture assignments | L1-22–24, L1-27–30, L2-20–25, L2-29–30 |
| Ascend C operator programming practice (required and elective) | 11–13 plus electives | Vector operators, debugging and tuning, individual operator calls from PyTorch and graph integration. Electives cover the Ascend C 950 programming model, register-based vector operators, matrix operators with Tensor API, fused operators, and SIMT operator programming. | Independently implement basic vector operators and pass automated grading | L4-01–14 |
| Capstone project | Lecture 14 (outside class in Weeks 13–16) | Migrate and deploy a model on Ascend NPUs, or develop AddRmsNorm or QuantMatmul for Qwen3. Contribute to open source. | Capstone project and community contribution | Integrated application |

---

## 3. Prerequisites

### 3.1 Required Knowledge

| Category | Requirement |
|------|------|
| Programming | **Working proficiency** in Python for data processing and scripting. Operator development primarily uses C++, which is introduced in the course. |
| System operation | Basic Linux command-line skills, including directories, files, and environment variables |
| Domain knowledge | Basic machine learning and deep learning concepts, including training, inference, and evaluation |

### 3.2 Recommended Background

- Review the [quick_start/cann_basics](../../../quick_start/cann_basics/) chapter in cann-learning-hub before class. It covers AI fundamentals, NPU hardware architecture, and the CANN stack.
- Review PyTorch tensor operations, model definition, and the forward pass, which are used in Lectures 7–10 and 13.

### 3.3 Environment

- **Online (recommended)** — CANNLab cloud development environment.
- **Local (optional)** — An Ascend development environment with CANN installed (Atlas A2/A3 series).
- **Community account (for the open-source assignment)** — Register a GitCode account and configure SSH or HTTPS to submit PRs.

---

## 4. Teaching Schedule and Lecture Slides (16 Weeks)

> Slide titles match the course topics, and slide links are relative to this syllabus. Part II slides are in `part1_llm_training_and_inference/` and Part III slides are in `part2_ascend_c_operator_programming_practice/`. These directories retain their historical numbering. Part I slides are in development. “2h + 2h” means 2 hours of theory and approximately 2 hours of guided practice. “2h” denotes theory only.

### 4.1 Part I. Complex Systems in Industry and Data Intelligence (4 Lectures, Weeks 1–4, 8 Class Hours)

> This introductory module uses two-hour lectures and industry case discussions to build an understanding of industry systems and how data, models, and compute interact. It prepares learners for the technical modules and capstone topic selection. Slides are in development.

| Week | Lecture | Topic | Key concepts | Slides |
|------|------|------|---------|---------|
| 1 | 1 | Introduction to complex systems and data intelligence | Basic characteristics of complex systems, data intelligence approaches, industry trends, and course scope | 2h, slides in development |
| 2 | 2 | Industry data intelligence architectures | System architecture, data flow, and business metrics for recommendation, retrieval, and time-series applications | 2h, slides in development |
| 3 | 3 | Coordinating data, models, and compute | AI infrastructure and computing platforms, and the role of Ascend in industry systems | 2h, slides in development |
| 4 | 4 | Performance engineering for complex systems and the course workflow | Measure → analyze → optimize → verify. Course labs and completion requirements. | 2h, slides in development |

### 4.2 Part II. Large Language Model Training and Inference (6 Lectures, Weeks 5–10)

| Week | Lecture | Topic | Key concepts | Slides |
|------|------|------|---------|---------|
| 5 | 5 | Ascend AI ecosystem and CANN architecture | Ecosystem overview, the four-layer CANN architecture, and environment setup and orientation | 2h + 2h, [1_AI Fundamentals](../../00_atomic_courses/02_framework/01_overview/artificial_intelligence_basics.pptx) |
| 6 | 6 | ATC offline model compilation and inference | Using ATC, model conversion, and offline inference validation | 2h + 2h, [2_ATC Offline Compilation and Inference](./part1_llm_training_and_inference/2_atc_offline_model_compilation_and_inference.pptx) |
| 7 | 7 | Training large language models with CANN | Training concepts and workflows (pretraining, SFT, and RL), and basic training methods and practice | 2h + 2h, [3_Large Language Model Training](./part1_llm_training_and_inference/3_llm_special_topic_training_with_cann.pptx) |
| 8 | 8 | Deploying large language models and running inference with CANN | Deployment, inference validation, and benchmarking | 2h + 2h, [4_Large Language Model Deployment and Inference](./part1_llm_training_and_inference/4_llm_special_topic_deployment_and_inference_with_cann.pptx) |
| 9 | 9 | CANN training and inference optimization (1): overview and graph-based inference | Optimization methods, operator graph integration, hands-on graph-based inference optimization, and performance comparisons | 2h + 2h, [5_1 Optimization Overview](./part1_llm_training_and_inference/5_1_llm_special_topic_training_and_inference_optimization_overview_with_cann.pptx), [5_2 Graph-Based Inference Optimization](./part1_llm_training_and_inference/5_2_llm_special_topic_inference_optimization_via_operator_graph_integration.pptx) |
| 10 | 10 | CANN training and inference optimization (2): PD disaggregation, KV cache pooling, and automatic operator fusion | PD disaggregation architecture, KV cache pooling fundamentals and hands-on inference optimization, and automatic operator fusion principles and training practice | 2h + 2h, [5_3 PD Disaggregation and KV Cache Pooling](./part1_llm_training_and_inference/5_3_llm_special_topic_inference_optimization_practice_with_cann_pd_disaggregation_and_kv_pooling.pptx), [5_4 Training with Automatic Fusion](./part1_llm_training_and_inference/5_4_llm_special_topic_training_optimization_practice_with_cann_automatic_operator_fusion.pptx) |

### 4.3 Part III. Ascend C Operator Programming Practice (3 Required Lectures in Weeks 11–13 and 3 Optional Electives in Weeks 14–16)

**Required lectures (core operator development workflow)**

| Week | Lecture | Topic | Key concepts | Slides |
|------|------|------|---------|---------|
| 11 | 11 | Overview of Ascend C vector operator programming | Heterogeneous computing, the Ascend C programming model, kernel structure, and introductory vector operator programming | 2h + 2h, [Introduction to Vector Operator Programming](../../00_atomic_courses/04_ops_programming/01_ascendc/a2a3_ascend_c_simd_vector_operator_development.pptx) |
| 12 | 12 | Ascend C operator debugging, tuning, and best practices | Debugging tools, performance analysis, common bottlenecks and optimizations, and best practices | 2h + 2h, [Debugging, Tuning, and Best Practices](../../00_atomic_courses/04_ops_programming/01_ascendc/a2a3/06_a2a3_ascend_c_operator_debugging_tuning_and_best_practices.pptx) |
| 13 | 13 | Calling Ascend C operators individually from PyTorch and integrating them into graphs | Individual operator calls, graph integration with PyTorch/AclGraph/GE, and end-to-end validation | 2h + 2h, [Calling Individual Operators from PyTorch](../../00_atomic_courses/04_ops_programming/01_ascendc/a2a3/07_a2a3_ascend_c_operator_pytorch_single_operator_call.pptx), [Graph Mode Integration](../../00_atomic_courses/04_ops_programming/01_ascendc/ascend950/Ascend950_09_ascend_c_operator_graph_integration_pytorch_aclgraph_ge.pptx) |

**Electives: Ascend C 950 operator programming (optional in Weeks 14–16, with slides in the [`ascend950/`](../../00_atomic_courses/04_ops_programming/01_ascendc/ascend950/) atomic course materials directory)**

| Lecture | Topic | Slides |
|------|------|---------|
| Elective 1 | Introduction to Ascend C 950, SIMD programming model, and register-based vector programming | 2h + 2h, [01 Introduction](../../00_atomic_courses/04_ops_programming/01_ascendc/ascend950/Ascend950_01_heterogeneous_computing_and_ascend_c_operator_programming_introduction.pptx), [02_1 Programming Model](../../00_atomic_courses/04_ops_programming/01_ascendc/ascend950/Ascend950_02_ascend_c_simd_programming_1_programming_model.pptx), [02_2 Register-Based Vector Operators](../../00_atomic_courses/04_ops_programming/01_ascendc/ascend950/Ascend950_02_ascend_c_simd_programming_2_reg_vector_operator.pptx) |
| Elective 2 | Ascend C 950 matrix operator programming with Tensor API | 2h + 2h, [02_3 Matrix Operators](../../00_atomic_courses/04_ops_programming/01_ascendc/ascend950/Ascend950_02_ascend_c_simd_programming_3_matrix_operator.pptx) |
| Elective 3 | Ascend C 950 fused operator programming and SIMT programming model | 2h + 2h, [02_4 Fused Operators](../../00_atomic_courses/04_ops_programming/01_ascendc/ascend950/Ascend950_02_ascend_c_simd_programming_4_fused_operator.pptx), [03 SIMT Programming](../../00_atomic_courses/04_ops_programming/01_ascendc/ascend950/Ascend950_03_ascend_c_simt_programming.pptx) |

### 4.4 Part IV. Capstone Project (Integrated Practice and Defense)

| Lecture | Topic | Key concepts | Slides |
|------|------|---------|---------|
| 14 | Capstone project | Ascend NPU model migration and deployment (Assignment 1) or AddRmsNorm/QuantMatmul operator development (Assignment 2), plus an open-source contribution (Assignment 3) | Project work, [final_project.pptx](./final_project.pptx) |

---

## 5. Practical Work by Lecture (CANN Learning Hub)

> Guided notebooks in [cann-learning-hub](https://gitcode.com/cann/cann-learning-hub/) accompany the lectures. The sequence is guided practice → adaptation → independent implementation → automated grading. The practice paths point to directories in `quick_start/` and `tutorials/` in this repository.

### 5.1 Part I. Complex Systems in Industry and Data Intelligence

> This part uses lectures and industry case discussions. To prepare for the Part II labs, complete the `quick_start/cann_basics` material on AI fundamentals, NPU hardware architecture, and the CANN stack before Lecture 5.

### 5.2 Part II. Large Language Model Training and Inference

| Lecture | Practice topic | Tasks | Practice path (cann-learning-hub) |
|------|---------|---------|------------------------------|
| 5 | First use of the NPU environment | **Easy**: Complete the four `cann_basics` notebooks. **Intermediate**: Map the Ascend ecosystem and identify this course's place in it. **Advanced**: Experimentally verify each of the four CANN layers. | `quick_start/cann_basics/` |
| 6 | ATC offline compilation and inference | **Easy**: Convert an ONNX model with ATC and run inference. **Intermediate**: Compare conversion options for accuracy and performance. **Advanced**: Benchmark and report offline versus online inference latency and throughput. | `tutorials/ge_development/03_graph_compilation` |
| 7 | Large-model training | **Easy**: Follow `sft_training_pipeline/01`. **Intermediate**: Fine-tune on a different dataset. **Advanced**: Run the RL training pipeline in `rl_training_pipeline` and identify bottlenecks. | `tutorials/sft_training_pipeline`, `tutorials/rl_training_pipeline` |
| 8 | Baseline large-model inference | **Easy**: Run baseline inference for `qwen3_1.7B`. **Intermediate**: Deploy and verify another model. **Advanced**: Stress-test concurrent inference and write an SLO report. | `tutorials/llm_inference/qwen3_1.7B` |
| 9 | Graph-based inference optimization | **Easy**: A/B test graph integration on and off. **Intermediate**: Identify the operators for which integration takes effect. **Advanced**: Compare manual graph changes with automatic graph integration. | `tutorials/llm_inference/qwen3_1.7B` |
| 10 | PD disaggregation, KV cache pooling, and automatic fusion | **Easy**: Follow the profiling chapter. **Intermediate**: Benchmark with PD disaggregation and KV cache pooling enabled and disabled. **Advanced**: Quantify automatic fusion gains and report training throughput. | `tutorials/llm_inference/qwen3_1.7B` |

### 5.3 Part III. Ascend C Operator Programming Practice

| Lecture | Practice topic | Tasks | Practice path (cann-learning-hub) |
|------|---------|---------|------------------------------|
| 11 | Vector operator programming | **Easy**: Follow the basic operator exercises in `01_basic_overview`. **Intermediate**: Adapt Add to implement ReLU or GELU. **Advanced**: Pass the generalized Add/ReLU exercise for arbitrary shapes and data types. | `tutorials/ascendc_operator_development_light/01_basic_overview`, `tutorials/ascendc_operator_development_light/02_AscendC_basic` |
| 12 | Hands-on debugging and tuning | **Easy**: Follow the tuning chapter. **Intermediate**: Interpret a profiling report and identify bottlenecks. **Advanced**: Diagnose a slow operator, meet the performance target, and show before-and-after results. | `tutorials/ascendc_operator_development_light/04_debug` |
| 13 | Individual operator calls and graph integration | **Easy**: Follow the single-operator and graph integration exercises. **Intermediate**: Register and call a custom operator and verify graph integration. **Advanced**: Pass a graded vector operator exercise with tiling and performance requirements. | `tutorials/ascendc_operator_development_light/02_AscendC_basic`, `tutorials/ge_development` |
| Elective | Ascend C 950 operator programming | **Easy**: Follow the 950 elective material. **Intermediate**: Solve the same task with register-based vector programming on 950 and memory-based vector programming on A2/A3. **Advanced**: Pass an advanced exercise combining fused operators and SIMT. | Pending (950-specific exercises in development) |

### 5.4 Part IV. Capstone Project

| Lecture | Practice topic | Tasks | Practice path (cann-learning-hub) |
|------|---------|---------|------------------------------|
| 14 (outside class in Weeks 13–16, with final defense) | Capstone project | **Easy**: Complete the baseline migration or operator implementation. **Intermediate**: Integrate the operator into an inference model and verify it. **Advanced**: Submit a PR to Ascend CANN and have it merged. | — (CANNJudge hosts grading and assignments; see Section 6) |

---

## 6. Exercises and Assignments (CANNJudge)

> Post-lecture exercises reinforce the material through a question bank or automated grading. Short assignments assess guided execution, adaptation, and independent implementation. The capstone is the final course deliverable. **CANNJudge links for exercises, short assignments, and the capstone are pending** until the platform launches. See the last column of Section 6.1.

### 6.1 Exercises and Short Assignments by Lecture

> References come from multiple repositories. Unprefixed relative paths are in the CANN asc-devkit `examples/` directory (<https://gitcode.com/cann/asc-devkit/tree/master/examples>), mainly for operator development. Paths prefixed with `learning-hub:` refer to the cann-learning-hub repository (<https://gitcode.com/cann/cann-learning-hub/>), mainly for training, inference, toolchains, and tutorials. `—` indicates that no reference is listed.

| Lecture | Exercises (CANNJudge question bank) | Short assignment (CANNJudge grading) | Assignment reference | CANNJudge link |
|------|------------------------------|------------------------|-------------|---------------|
| 1–4 | — (industry introduction) | — (industry case discussions without graded programming assignments) | — | — |
| 5 | Ascend ecosystem and CANN layers | Introductory PyTorch NPU lab | learning-hub: `quick_start/cann_basics/` | Pending |
| 6 | ATC compilation and offline inference workflow | Pending | learning-hub: `tutorials/ge_development/03_graph_compilation` | Pending |
| 7 | Pretraining, SFT, and RL | Pending | learning-hub: `tutorials/sft_training_pipeline`, `tutorials/rl_training_pipeline` | Pending |
| 8 | CANN deployment and inference workflow | Pending | learning-hub: `tutorials/llm_inference/qwen3_1.7B` | Pending |
| 9 | Graph-based inference optimization | Pending | learning-hub: `tutorials/llm_inference/qwen3_1.7B` | Pending |
| 10 | PD disaggregation, KV cache pooling, and automatic fusion | Pending | learning-hub: `tutorials/llm_inference/qwen3_1.7B` | Pending |
| 11 | Heterogeneous computing and the Ascend C programming model | SIMD Hello World and Add operator quick start | `01_simd_cpp_api/00_introduction` | Pending |
| 12 | Debugging tools (profiling and simulation) | Using profiling tools, measuring simulated performance, and applying SIMD operator best practices | `01_simd_cpp_api/01_utilities/04_profiling`, `01_simd_cpp_api/01_utilities/08_simulator`, `01_simd_cpp_api/05_best_practices` | Pending |
| 13 | Operator registration and graph integration | Calling individual operators from PyTorch and integrating Ascend C operators into graphs | `01_simd_cpp_api/02_features/00_framework/00_pytorch`, `04_aclgraph`, `03_ge` | Pending |
| Elective | — | Optional advanced grading exercises (exercise IDs pending) | learning-hub: `tutorials/ascendc_operator_development_light/02_AscendC_basic`, `tutorials/ascendc_operator_development_light/03_simple_operator_practice` | Pending |

### 6.2 Capstone Assignments

| Assignment | Status | Description | Grading criteria |
|------|------|------|--------|
| **Assignment 1** | **Choose one** (Assignment 1 or 2) | Migrate an AI model to an Ascend NPU, deploy it, and run inference. | Toolchain proficiency, end-to-end execution, and a performance report |
| **Assignment 2** | **Choose one** (Assignment 1 or 2) | Implement the **AddRmsNorm** vector operator or **QuantMatmul** matrix operator for Qwen3 and demonstrate that it works. | Pass the CANNJudge correctness checks |
| **Assignment 3** | **Open-source contribution** | Submit a PR to the Ascend CANN community and have it merged. | Record of PR submission and merge |

---

## 7. Study Guidance

### 7.1 Suggested Pace

- **Part I (Lectures 1–4)** — Build industry context, understand how data, models, and compute interact, and learn the iterative performance workflow. Start thinking about a capstone in recommendation, retrieval, time series, or another area of interest.
- **Part II (Lectures 5–10)** — Learn to run and optimize the large-model workflow: ATC compilation → training → deployment and inference → graph integration, PD disaggregation, KV cache pooling, or automatic fusion. Complete the cann-learning-hub labs on schedule.
- **Part III (Lectures 11–13)** — Practice developing, debugging, calling, and integrating Ascend C vector operators into graphs. Use the optional 950 lectures to study the programming model, register-based vector operators, matrix operators, fused operators, and SIMT.
- **Capstone (outside class in Weeks 13–16)** — Select a concrete business scenario such as recommendation, retrieval, or time series. Choose Assignment 1 or 2 and apply what you learned about optimization and operator development.

### 7.2 Keys to Success

1. **Pair guided practice with automated grading**. Use the tutorial to learn the workflow, then implement independently and use grading to check correctness and speed.
2. **Start with simple operators**. Understand how Add and ReLU work before moving to AddRmsNorm or QuantMatmul.
3. **Choose electives as needed**. Ascend C 950 programming, register-based vector, matrix and fused operators, and SIMT prepare learners for the 36-hour operator curriculum in *AI Computing and Neural Network Architecture Practice*.
4. **Tie the capstone to a real scenario**. Choose a topic from your field, such as recommendation, retrieval, or time series, and pursue extra credit through the open-source contribution.

### 7.3 Further Study

After completing the course, learners can pursue the following paths:

| Area | Recommended path | Goal |
|------|---------|------|
| **Full operator curriculum** | Part II of *AI Computing and Neural Network Architecture Practice* (36 class hours, with A2/A3 and Ascend 950 tracks) | Develop vector, matrix, and fused operators |
| **Operator performance** | SIMD best practices (L4-10) → SIMT best practices (L4-11) → hybrid SIMD and SIMT programming (L4-12–13, unified across both platforms) | Develop high-performance operators |
| **Large-model systems optimization** | Distributed training, inference serving, and supernode architectures | Optimize large-model systems |
| **Industry applications** | Contribute to Ascend community industry SIGs such as embodied AI and recommendation systems | Apply the techniques in industry and collaborate in open source |

---

## 8. Further Reading

| Resource | Link | Purpose |
|------|------|------|
| CANN community | <https://gitcode.com/cann> | Open-source CANN code and documentation |
| Ascend C API implementation and examples | <https://gitcode.com/cann/asc-devkit> | API source, usage examples, and reference operator implementations, including the repository for assignment references |
| Ascend C Programming Guide | <https://asc.gitcode.com> | Programming model, API usage, and best practices |
| CANN operator sample repository | <https://gitcode.com/cann/cann-samples/tree/master/Samples/> | Reference implementations of operators across domains |
| CANN Learning Hub | <https://gitcode.com/cann/cann-learning-hub/> | Full-stack tutorials and notebook exercises for practical assignments |
| *Heterogeneous Parallel Programming with Ascend C* | <https://gitcode.com/HIT1920/AscendCBook> | Textbook on heterogeneous parallel programming |
