# *Accelerated Computing* Course Syllabus

---

## 1. Basic Course Information

| Item | Details |
|------|------|
| **Course Title** | Accelerated Computing |
| **Course Type** | Core Specialized Course · Systems (TBD, recommended 16 weeks) |
| **Credit Hours** | **Recommended 40 hours** (20h theory + 20h practice): 10 lectures (2h theory + 2h practice per lecture) + capstone project |
| **Target Audience** | Senior undergraduates and graduate students in CS / EE / Automation; operator development engineers, performance optimization engineers, system architects |
| **Prerequisites** | C/C++ programming proficiency; fundamentals of computer organization; parallel computing fundamentals (optional) |
| **Companion Slides** | 10 PPT lecture decks (one per chapter, covering both A2/A3 and Ascend 950 tracks), under development |
| **Practice Platform** | Ascend C + HCCL + Aclnn + AsNumpy + ATC/GE/AclGraph + `cann-learning-hub` (guided tutorials) + CANNJudge (automated judging and evaluation) |
| **Course Positioning** | A core systems course on heterogeneous accelerated computing organized along the progression: **"Overview of Heterogeneous Parallel Computing → Rapid Acceleration via Acceleration Libraries → Acceleration via Custom Operator Development → Acceleration via Model Compilation, Conversion, and Inference Deployment."** Cultivates system-level acceleration skills and engineering decision-making across library usage, custom development, and deployment optimization. |
| **Completion Criteria** | Pass CANNJudge automated grading for all lectures; pass the correctness gate in the capstone project (extreme operator optimization competition) and submit an optimization report |

---

## 2. Course Objectives and Content Plan

### 2.1 Three-Dimensional Objectives

| Objective Dimension | Expected Outcomes |
|---------|---------|
| **Knowledge Objectives** | ① Master heterogeneous parallel computing principles and Ascend NPU architecture (Da Vinci, AI Core, memory hierarchy), and understand CANN's three acceleration paths (acceleration libraries / custom operators / model compilation & inference deployment); ② Master rapid acceleration using acceleration libraries (C++ parallel algorithm libraries, AclNN operator library, AsNumpy, multi-card and heterogeneous programming with communication operators); ③ Systematically master Ascend C operator programming (programming model, SIMD, SIMT, SIMD&SIMT, best practice case studies, communication operators, communication-computation fusion) along with PyPTO and CANNBot intelligent development; ④ Master acceleration via model compilation, conversion, and inference deployment (ATC, GE graph fusion, AclGraph, PyTorch graph mode, LLM inference optimization); ⑤ Establish a performance optimization methodology and trade-off principles across "library / custom / deployment optimization" |
| **Skill Objectives** | ① **Rapidly accelerate** typical workloads (scientific computing, matrix operations, multi-card communication) using acceleration libraries; ② **Independently develop** SIMD/SIMT/SIMD&SIMT operators and communication operators in Ascend C and approach peak hardware performance; ③ Leverage PyPTO and CANNBot to boost operator development productivity; ④ Perform model compilation and inference deployment optimization using ATC/GE/AclGraph/PyTorch graph mode; ⑤ Make sound path selections and engineering trade-offs among the three acceleration paths for a given scenario |
| **Competency Objectives** | Build a systems mindset spanning "Architecture–Programming–Tuning" to design high-efficiency algorithms and operators from hardware fundamentals; cultivate performance engineering discipline (measurement, bottleneck analysis, data-driven decisions) and engineering judgment (balancing development productivity, performance, and maintainability) |

### 2.2 Graduate Competency Profile

Upon completing this course, learners will be able to:

- **Explain Deeply**: Articulate Ascend NPU heterogeneous architecture and the principles and applicable scenarios of the three acceleration paths (library / custom / deployment optimization).
- **Accelerate Rapidly**: Quickly accelerate representative workloads using C++ parallel algorithm libraries, AclNN, AsNumpy, and collective communication operators.
- **Implement Independently**: Develop Ascend C SIMD/SIMT/SIMD&SIMT operators independently and pass CANNJudge automated evaluation.
- **Tune to Peak Performance**: Draw on best-practice case studies to pinpoint bottlenecks, iteratively approach theoretical peak performance, and produce quantitative optimization reports.
- **Deploy Optimally**: Complete model compilation, conversion, and inference deployment optimization using ATC/GE/AclGraph/PyTorch graph mode.
- **Choose Wisely**: Conduct performance comparisons across "library calls vs. custom operators vs. deployment optimization" for representative scenarios and make justified engineering decisions.

### 2.3 Course Content Plan

| Module | Lectures | Core Content | Key Deliverables | Atomic Course Mapping |
|------|------|---------|---------|-----------|
| Overview of Heterogeneous Parallel Computing | Lecture 1 | Heterogeneous computing principles and NPU architecture; parallel computing fundamentals; panoramic view of CANN's three acceleration paths | NPU environment hands-on + conceptual map of acceleration paths | L1-35 |
| Part 1: Rapid Acceleration via Acceleration Libraries | Lectures 2–3 | C++ parallel algorithm libraries; AclNN operator library; AsNumpy compute acceleration; multi-card and heterogeneous programming with communication operators | Library-based acceleration labs + multi-card communication lab | L3-01~07, L3-10~13 |
| Part 2: Acceleration via Custom Operator Development | Lectures 4–8 | Ascend C operator programming (programming model overview / SIMD / SIMT / SIMD&SIMT / best practice case studies / communication operators / communication-computation fusion); PyPTO operator programming; CANNBot operator development | Vector/matrix/fused/communication operator judging + intelligent development lab | L4-01~17, L4-31~35, L4-45~46 |
| Part 3: Acceleration via Model Compilation, Conversion, and Inference Deployment | Lectures 9–10 | ATC model compilation and optimization; GE graph fusion and optimization; AclGraph graph optimization; PyTorch graph mode optimization; LLM inference optimization best practices | Model compilation & deployment optimization labs + inference optimization report | L2-23~25, L2-26~28, L3-03~05 |

---

## 3. Prerequisites

### 3.1 Knowledge Prerequisites (Mandatory)

| Category | Requirements |
|------|------|
| Programming Languages | **Proficient** in C/C++ (pointers and memory management, structs, template basics; reviewing STL beforehand is recommended); basic Python (required for AsNumpy/PyPTO labs) |
| Operating Systems | Linux command-line fundamentals (directories, files, permissions, processes, environment variables) |
| Computer Architecture | Fundamentals of computer organization (memory hierarchy, pipelining) |

### 3.2 Domain Prerequisites (Recommended)

- Basic concepts of parallel computing (task parallelism / data parallelism, parallel decomposition);
- Matrix multiplication dimension rules and blocked (tiled) matrix multiplication concepts (directly used in Lectures 4–6);
- PyTorch fundamentals (tensor operations, model definition, and `forward` pass; directly used in Lectures 8–10).

### 3.3 Environment Prerequisites

- **Online Environment (Recommended)**: CANNLab cloud development environment;
- **Local Environment (Optional)**: Ascend development environment with CANN installed (Atlas A2/A3 or Ascend 950 series); when physical hardware is unavailable, simulation mode can be used to verify functional correctness, though performance measurements require real hardware;
- **Multi-Card Environment (Required for Lectures 3 and 7)**: Multi-card Ascend server or cloud multi-card instance.

---

## 4. Teaching Schedule and Lecture Slides (PPT) (10 Lectures, Recommended Over 16 Weeks)

> Slide titles align with the course syllabus topics and are stored in the course's `ppt` directory. Slides are currently under development; the "Slides under development" labels will be updated upon completion.

| Lecture | Topic | Key Content Points | Lecture Slides (PPT) |
|------|------|---------|---------|
| Lecture 1 | Overview of Heterogeneous Parallel Computing | Fundamental concepts of heterogeneous computing and Ascend NPU architecture (Da Vinci architecture, AI Core three-unit division of labor, memory hierarchy, DMA data transfer); Host-Device heterogeneous programming model; parallel computing fundamentals (task/data parallelism, parallel decomposition, load balancing, dependency analysis); classic parallel patterns (reduction, scan, matrix multiplication); panoramic view of the CANN acceleration stack: three paths — rapid library acceleration, custom operator acceleration, and model compilation & inference deployment acceleration; overarching course theme: "Libraries first, custom operators second, deployment optimization third" | 2h+2h min, slides under development |
| Lecture 2 | Acceleration with C++ Parallel Algorithm Libraries and AclNN Operator Library | C++ parallel algorithm libraries (standard library parallel algorithms and NPU parallel computing libraries: using Math-Python, Thrust-Python, etc., on NPU); AclNN operator library (operator taxonomy, invocation workflow, Workspace management, stream execution, common operator APIs, rapid single-operator acceleration); library call performance optimization (parameter tuning, batching, memory reuse); when to use libraries: development efficiency, maintainability, and target scenarios | 2h+2h min, slides under development |
| Lecture 3 | Compute Acceleration with AsNumpy; Multi-Card & Heterogeneous Programming with Communication Operators | AsNumpy compute acceleration (NumPy-compatible API, zero-cost migration via a "one-line `import` change", data science and scientific computing workloads); multi-card system architecture (HCCS chip-to-chip interconnect, RoCE cross-node interconnect, SuperPod); HCCL communication operators (collective communication principles and APIs: AllReduce/AllGather/Broadcast/AllToAll, communicator management, communication-computation overlap); multi-card acceleration practice with communication operators (rapid implementation of data parallelism / tensor parallelism) | 2h+2h min, slides under development |
| Lecture 4 | Ascend C Operator Programming Model Overview; Ascend C SIMD Operator Programming | Why build custom operators: performance ceilings, flexible operator semantics, scenarios uncovered by libraries; Ascend C language positioning and core features; core elements of the programming model (kernel function definition, multi-level memory management GM/L1/UB/L0/RegFile, synchronization mechanisms, operator categories); multi-tier programming APIs (C API / Tensor API / Basic API); SIMD vector programming (Memory vector vs. Reg vector, data movement, masking and tail-block handling); SIMD matrix programming (Cube Unit, matrix tiling, ND/NZ data layouts, complete GEMM workflow); A2/A3 vs. Ascend 950 dual-track comparison | 2h+2h min, slides under development |
| Lecture 5 | Ascend C SIMT Operator Programming; Ascend C SIMD & SIMT Hybrid Operator Programming | SIMT execution model and thread-level programming (Ascend 950); comparison of applicable scenarios for SIMD vs. SIMT (contiguous vs. scattered memory access); typical methods and implementation techniques for SIMD&SIMT hybrid programming; representative operators (Gather/Scatter and other irregular memory-access operators) | 2h+2h min, slides under development |
| Lecture 6 | Best-Practice Case Studies for Ascend C SIMD/SIMT/SIMD&SIMT Operators | SIMD operator best-practice case study (step-by-step optimization of vector operators toward peak performance: VF granularity, dual-issue, memory access optimization); SIMT operator best-practice case study (thread scheduling and memory access pattern optimization); SIMD&SIMT operator best-practice case study (co-optimization in hybrid programming); performance optimization methodology (profiling tools, bottleneck identification, closed loop of "Measure → Analyze → Optimize → Verify") | 2h+2h min, slides under development |
| Lecture 7 | Ascend C Communication Operator Programming; Best Practices in Communication-Computation Fusion | Communication operator programming (ASC architecture, custom communication operator development, topology-aware communication algorithms); best practices in communication-computation fusion (MC2: fusing communication and computation, communication-computation overlap, multi-card operator coordination); multi-card performance optimization (communication overhead analysis, communication hiding, topology-aware scheduling) | 2h+2h min, slides under development |
| Lecture 8 | Acceleration via PyPTO Operator Programming; Operator Development with CANNBot | PyPTO operator programming (Python-side operator development paradigm, rapid prototyping, relationship to Ascend C); CANNBot intelligent development (automated operator generation, debugging, and optimization; agent-based operator development workflow; skill customization and optimization recommendations); mandatory human verification of correctness and performance for AI-generated code | 2h+2h min, slides under development |
| Lecture 9 | ATC Model Compilation & Optimization; GE Graph Fusion & Optimization; AclGraph Graph Optimization | ATC model compilation and optimization (offline model conversion pipeline, compiler optimization flags, accuracy vs. performance trade-offs); GE Graph Engine (graph compilation principles, automatic operator fusion, memory reuse, graph execution sinking, custom graph passes); AclGraph graph optimization (graph construction and execution flow, graph-mode acceleration, operator graph integration) | 2h+2h min, slides under development |
| Lecture 10 | PyTorch Graph Mode Optimization; LLM Inference Optimization Best Practices | PyTorch graph mode optimization (`torch.compile` / graph-mode acceleration principles and practice); LLM inference optimization best practices (KV Cache, quantization, operator graph integration, PD disaggregation and KV pooling, inference serving deployment, performance tuning methodology) | 2h+2h min, slides under development |

---

## 5. Per-Lecture Hands-On Practice (Hosted on CANN-Learning-Hub)

> Each lecture's hands-on session is delivered via guided Notebooks on `cann-learning-hub`, paired with the theory lecture and progressing through **"Guided Walkthrough → Variant Modification → Independent Implementation → Automated Judging."** Links to pending practice paths will be populated once live on the platform.

| Lecture | Practice Topic | Practice Content | Practice Path (`cann-learning-hub`) |
|------|---------|---------|------------------------------|
| Lecture 1 | First Experience with Heterogeneous Parallel Computing | **Easy**: Verify NPU environment and compute capability; **Medium**: Run representative examples of all three acceleration paths (library call / custom operator / graph compilation) and compare; **Hard**: Diagram the CANN acceleration stack and annotate applicable scenarios | `quick_start/cann_basics/` |
| Lecture 2 | Getting Started with Acceleration Libraries | **Easy**: Implement a GEMM+Add+ReLU inference pipeline with AclNN to understand the library invocation workflow; **Medium**: Complete a scientific computing task using C++ parallel algorithm libraries; **Hard**: Optimize library calls (parameter tuning / batching) and produce a comparative report | `tutorials/first_operator_api_call` |
| Lecture 3 | AsNumpy Acceleration and Multi-Card Communication | **Easy**: Accelerate data processing with AsNumpy via a "one-line `import` change" and benchmark CPU vs. NPU; **Medium**: Implement multi-card AllReduce/Broadcast using HCCL; **Hard**: Implement multi-card data/tensor parallelism with communication operators and analyze scaling speedup | `tutorials/asnumpy`, `tutorials/hccl_development` |
| Lecture 4 | Ascend C SIMD Operator Development | **Easy**: Full walkthrough of `ascendc_operator_development(_light)` — develop, compile, run, and verify an `Add` vector operator; **Medium**: Implement a `Matmul` matrix operator and tune tiling parameters to compare performance; **Hard**: Pass the generalized 3-problem judging suite (`Add` → `Matmul` → fused operator) for arbitrary shapes/dtypes while meeting performance targets | `tutorials/ascendc_operator_development`, `tutorials/ascendc_operator_development_light` |
| Lecture 5 | SIMT and Hybrid Programming | **Easy**: Guided SIMT programming lab (Gather-like operator); **Medium**: Re-implement a SIMD problem in SIMT and compare; **Hard**: Develop and pass judging for a SIMD&SIMT hybrid operator (irregular memory access) | TBD (Ascend 950 track) |
| Lecture 6 | Reproducing Best-Practice Case Studies | **Easy**: Guided walkthrough of SIMD/SIMT best-practice cases; **Medium**: Reproduce an extreme performance optimization case and record metrics at each optimization step; **Hard**: Select an operator for extreme optimization and compete on the class leaderboard | TBD |
| Lecture 7 | Communication Operators and Communication-Computation Fusion | **Easy**: Guided HCCL collective communication lab; **Medium**: Implement a custom communication operator (e.g., AllToAll); **Hard**: Optimize communication-computation overlap and complete multi-card performance benchmarking | `tutorials/hccl_development` |
| Lecture 8 | PyPTO and CANNBot Intelligent Development | **Easy**: Guided rapid prototyping with PyPTO operator programming; **Medium**: Generate an operator with CANNBot and perform manual verification; **Hard**: Complete one judging problem via the Generate–Verify–Optimize closed loop | `tutorials/CANNBot`; PyPTO TBD |
| Lecture 9 | Model Compilation and Graph Optimization | **Easy**: Convert a model with ATC and validate inference; **Medium**: Perform A/B testing with GE graph fusion / AclGraph graph optimization toggles; **Hard**: Integrate a custom operator into a graph (AclGraph/GE) and perform end-to-end verification | `tutorials/ge_development/03_graph_compilation` |
| Lecture 10 | Graph Mode and Inference Optimization | **Easy**: A/B comparison of PyTorch graph mode toggles; **Medium**: Collect LLM inference profiling traces and locate bottlenecks; **Hard**: Combine KV Cache, quantization, and graph integration to optimize inference and deliver an optimization report | `tutorials/llm_inference/qwen3_1.7B` |

---

## 6. Post-Class Exercises and Assignments (Hosted on CANNJudge)

> Post-class exercises reinforce concepts immediately after each lecture (online question bank / automated judging); mini-assignments evaluate hands-on deliverables (automated judging: Easy = guided bring-up / Medium = variant modification / Hard = independent implementation); the capstone project is the final course deliverable. **CANNJudge problem links for post-class exercises, mini-assignments, and capstone judging are currently pending** and will be added once live on the platform (see the "CANNJudge Link" column in Section 6.1).

### 6.1 Per-Lecture Exercises and Mini-Assignments

> The "Assignment Reference Resources" column specifies the exact reference source for each lecture's content — **not all reside in the same repository**: unprefixed relative paths refer to the `examples/` directory of the CANN `asc-devkit` repository (<https://gitcode.com/cann/asc-devkit/tree/master/examples>, primarily for operator development assignments); paths prefixed with `learning-hub:` refer to the `cann-learning-hub` tutorial repository (<https://gitcode.com/cann/cann-learning-hub/>, primarily for training/inference, toolchain, and tutorial assignments); assignments without a reference resource are marked `—`.

| Lecture | Post-Class Exercises (CANNJudge Question Bank) | Mini-Assignment (CANNJudge Grading) | Assignment Reference Resources | CANNJudge Link |
|------|------------------------------|------------------------|-------------|---------------|
| Lecture 1 | Conceptual questions on heterogeneous computing & CANN acceleration paths | NPU environment verification: run representative examples of all three acceleration paths and submit comparison logs | learning-hub: `quick_start/cann_basics/` | TBD |
| Lecture 2 | Conceptual questions on acceleration libraries (parallel algorithm libs / AclNN) | Library acceleration lab: implement representative tasks with AclNN / parallel algorithm libraries + performance optimization comparison report | learning-hub: `tutorials/first_operator_api_call` | TBD |
| Lecture 3 | Conceptual questions on AsNumpy & collective communication | AsNumpy speedup comparison + multi-card communication suite (AllReduce / data-parallel speedup analysis) | learning-hub: `tutorials/asnumpy`, `tutorials/hccl_development` | TBD |
| Lecture 4 | Conceptual questions on Ascend C programming model (kernels / memory / sync / operator taxonomy) | Generalized 3-problem judging suite (`Add` → `Matmul` → fused operator) for arbitrary shapes/dtypes with performance targets | learning-hub: `tutorials/ascendc_operator_development`, `tutorials/ascendc_operator_development_light` | TBD |
| Lecture 5 | Conceptual questions on SIMT execution model & hybrid programming | Gather-like SIMT operator + SIMD&SIMT hybrid operator judging | TBD (Ascend 950 track) | TBD |
| Lecture 6 | Conceptual questions on extreme performance optimization methodology | Best-practice case reproduction + self-selected operator extreme optimization (with before/after data report) | TBD | TBD |
| Lecture 7 | Conceptual questions on communication operators & communication-computation fusion | Custom communication operator (e.g., AllToAll) + communication-computation overlap optimization & multi-card benchmark | learning-hub: `tutorials/hccl_development` | TBD |
| Lecture 8 | Conceptual questions on PyPTO & CANNBot capabilities | PyPTO rapid prototype + complete one judging problem via the CANNBot Generate–Verify–Optimize loop | learning-hub: `tutorials/CANNBot`; PyPTO TBD | TBD |
| Lecture 9 | Conceptual questions on ATC/GE/AclGraph compilation optimization | ATC model conversion + graph fusion / graph optimization A/B comparison + end-to-end verification of custom operator graph integration | learning-hub: `tutorials/ge_development/03_graph_compilation` | TBD |
| Lecture 10 | Conceptual questions on graph mode & LLM inference optimization | PyTorch graph mode comparison + LLM inference profiling & optimization report (KV Cache / quantization / graph integration) | learning-hub: `tutorials/llm_inference/qwen3_1.7B` | TBD |

### 6.2 Capstone Project

**Extreme Operator Optimization Competition** — Choose any previously judged operator (e.g., GEMM, reduction, fused operator) and push it to extreme performance:

| Assignment | Requirement | Content | Evaluation Criteria |
|------|------|------|--------|
| **Capstone Project** | **Mandatory** | Select any previously judged operator (GEMM / reduction / fused operator, etc.) for extreme optimization and compete on the class performance leaderboard | Correctness gate (arbitrary shapes/dtypes) + leaderboard ranking (compute utilization / latency / throughput) + optimization report (performance analysis, bottleneck identification, optimization strategy, before/after data) + oral defense |

**Suggested Capstone Project Tracks:**

| Track | Content | Difficulty |
|------|------|------|
| Operator Development | Independently develop a complex operator (e.g., Attention, LayerNorm, Conv2D) and complete debugging and performance tuning | ★★★ |
| Parallel Algorithms | Implement a high-performance parallel algorithm (e.g., sorting, sparse matrix multiplication, graph algorithms) optimized close to theoretical peak | ★★★★ |
| Multi-Card Optimization | Implement multi-card parallel training or inference, optimize communication-computation overlap, and analyze scalability | ★★★★ |
| Library vs. Custom Comparison | Conduct an in-depth comparison of library calls vs. hand-written operators for a target workload and output an engineering decision framework | ★★★ |
| Inference Deployment Optimization | Combine ATC, graph optimization, quantization, and related techniques to optimize model inference and produce an end-to-end optimization report | ★★★ |

---

## 7. Study Recommendations

### 7.1 Learning Pacing

- **Lecture 1 (Overview of Heterogeneous Parallel Computing)**: Build a holistic mental model of heterogeneous computing and the three acceleration paths; internalize the course theme of "Libraries first, custom operators second, deployment optimization third."
- **Lectures 2–3 (Part 1 · Rapid Acceleration via Libraries)**: Master the fast "use libraries" path — C++ parallel algorithm libraries, AclNN, AsNumpy, and communication operators — to solve real-world problems quickly.
- **Lectures 4–8 (Part 2 · Custom Operators)**: The core of the course — dive deep into Ascend C SIMD/SIMT/SIMD&SIMT operator development, best-practice case studies, communication operators, and communication-computation fusion, while leveraging PyPTO and CANNBot for productivity. Allocate the most study time here to transition from guided walkthroughs to independent implementation.
- **Lectures 9–10 (Part 3 · Compilation & Deployment Acceleration)**: Master ATC/GE/AclGraph/PyTorch graph mode and inference optimization to connect low-level operators with end-to-end deployment acceleration.

### 7.2 Keys to Success

1. **Follow the "Libraries First, Custom Second, Deployment Third" Progression**: First learn when and how to apply each of the three acceleration paths rapidly; then dive into custom operators to approach peak performance; finally unify end-to-end performance through deployment optimization to develop mature engineering judgment.
2. **Practice Immediately After Each Theory Lecture**: Easy and Medium exercises are mandatory; Hard exercises are optional. Validate your mastery via CANNJudge automated grading.
3. **Start the Capstone Project Early**: Recommended timeline — select a topic by Week 8 (extreme operator optimization / parallel algorithms / multi-card optimization / library vs. custom comparison / inference deployment optimization), complete the baseline implementation by Week 10, iterate on performance optimization during Weeks 12–14, and present at the defense and competition in Weeks 15–16.
4. **Choose Your Hardware Track as Needed**: First-time learners should start with the A2/A3 track (comprehensive documentation); learners with prior experience or interest in the latest architectural features should choose the Ascend 950 track (dual SIMD/SIMT modes).
5. **Measure Performance on Real Hardware**: Simulation mode is great for functional correctness verification, but real hardware is essential for accurate performance profiling and optimization.

### 7.3 Further Learning Paths

After completing this course, you can specialize along the following tracks:

| Direction | Recommended Path | Goal |
|------|---------|------|
| **Extreme Operator Performance** | SIMD Best Practices (L4-10) → SIMT Best Practices (L4-11) → SIMD&SIMT Hybrid Programming (L4-12~13, unified across platforms) | Independently develop high-performance operators reaching 90%+ of theoretical peak |
| **Operator Engineering** | Operator Graph Integration (L4-15) → Custom Communication Operator Development (L4-17) → Aclnn Extensions (L3-02) | Production-grade operator library engineering capability |
| **Multi-Language Operator Paradigms** | PyPTO (L4-31~35) → TileLang (L4-36~40) → PyAsc (L4-41~44) | Mastery of diverse operator programming paradigms |
| **LLM Training & Inference Optimization** | Transition to Course 1 (*AI Computing and Neural Network Computing Architecture Practice*), Part 1 (end-to-end training & inference) | LLM systems optimization specialist |

---

## 8. Further Learning References

| Resource | Link | Purpose |
|------|------|------|
| CANN Community Portal | <https://gitcode.com/cann> | CANN open-source community for all source code and documentation |
| Ascend C API Implementations & Samples | <https://gitcode.com/cann/asc-devkit> | API source code, API usage examples, and reference operator implementations |
| Ascend C Programming Guide | <https://asc.gitcode.com> | Programming model, API usage, and best practices |
| CANN Domain Operator Samples Repository | <https://gitcode.com/cann/cann-samples/tree/master/Samples/> | Reference operator implementations across application domains |
| CANN Learning Hub | <https://gitcode.com/cann/cann-learning-hub/> | Full-stack tutorials and Notebook exercises (primary practice platform) |
| Textbook: *Ascend C Heterogeneous Parallel Programming* | <https://gitcode.com/HIT1920/AscendCBook> | Textbook on heterogeneous parallel programming (dual "Textbook ↔ Course" companion to this course) |
