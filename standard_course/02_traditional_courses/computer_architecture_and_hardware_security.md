# *Computer Architecture and Hardware Security* Course Syllabus

> This document is the **single-course implementation syllabus** for *Computer Architecture and Hardware Security* (Traditional Course List · School of Cybersecurity, Tianjin University); see [README.md](./README.md) in this directory for the overall plan.
> Syllabus Blueprint: Teaching Syllabus for *Computer Architecture and Hardware Security* (Textbook Supplement Draft) — 3 credits / 64 class hours (48 lecture + 16 lab), core required course for the "Top-Notch Innovation Class" in Cyberspace Security.
> Integration Positioning: **M2 Module Embedding + Lab Integration (Natively Built into the Syllabus)** — The source syllabus already incorporates Ascend/CANN into Chapter 4 (now planned as **● Ascend/CANN Core Lecture Chapter**, 8 class hours: AI LLM demands & CPU bottlenecks → GPU/NPU & SPMD+SIMD/SIMT → Ascend 950 architecture design → CANN heterogeneous computing architecture → Ascend C operator programming → debugging and performance tuning practice, ~6 lecture hours), Section 7.3 on heterogeneous trusted boundaries in Chapter 7, and Lab 1 (Ascend runtime baseline and interface observation, conducted entirely in a CANN environment); this document preserves the traditional core (ISA / microarchitecture / memory / hardware security) intact.
> Course Highlights: **Dual-Track Integration of Computer Architecture × Hardware Security** — Every architectural mechanism addresses both "impact on performance" and "impact on security boundaries." Ascend/CANN plays a dual role: serving both as a contemporary architectural case study of heterogeneous computing (Chapter 4) and as an analysis target for trusted boundaries in heterogeneous systems (Chapter 7).

---

## I. Basic Course Information

| Item | Details |
|------|---------|
| **Course Title** | Computer Architecture and Hardware Security |
| **Course Type** | Traditional Course · Core Required Course for Cyberspace Security "Top-Notch Innovation Class" (3 credits / 64 class hours) |
| **Hour Allocation** | 48 lecture hours + 16 lab hours; self-study and extracurricular capstone projects are excluded from the 64 class hours; labs are interleaved by chapter |
| **Target Audience** | Undergraduate students in the Cyberspace Security "Top-Notch Innovation Class" (School of Cybersecurity) |
| **Prerequisites** | Principles of Programming; Foundations of Computer Systems 1 & 2; Digital Logic and Digital Systems (ability to read basic assembly and hardware description languages; pre-class diagnostics and review are used for previously covered material) |
| **Lecture Notes** | Chapters 1–3 and 5–8 retain the existing course lecture notes (following Wei Jizeng's *Computer System Design* Volumes I & II as the main thread, supplemented by Hennessy's *A Quantitative Approach* for quantitative analysis); Chapter 4 (● Core Lecture Chapter) maps per class hour to the [05_npu_architecture](../00_atomic_courses/04_ops_programming/05_npu_architecture/) + [01_ascendc/ascend950](../00_atomic_courses/04_ops_programming/01_ascendc/ascend950/) track (see Section 4.3.2 for details) |
| **Primary Textbook** | Wei Jizeng & Guo Wei, *Computer System Design (Volume I): FPGA-Based RISC Processor Design and Implementation* (Publishing House of Electronics Industry, 2019) — Main thread for Chapters 1–2: ISA / pipeline / exception handling |
| **Companion Textbooks** | *Computer System Design (Volume II): FPGA-Based SoC Design and Implementation* (Chapter 3: buses / peripherals / integration cases); *SoC Design Methodology and Implementation (4th Edition)* (Chapters 3, 6, 8: IP reuse and verification methodologies); Hennessy & Patterson, *Computer Architecture: A Quantitative Approach (6th Edition)* (quantitative analysis / memory / parallelism / heterogeneous computing) |
| **Special Topics & Ascend Materials** | Lv Yongqiang, *Computing Chip Security* special-topic materials (affiliated with the "101 Plan," covering hardware security threats and mitigation cases); Huawei Ascend Community *CANN Documentation*, *Ascend C Programming Guide*, and AscendCL API Reference (used in Chapter 4 and labs, matched to the course platform version; portal: <https://www.hiascend.com/cann/document>) |
| **Practical Platform** | Ascend/CANN environment (Lab 1: on-campus or remote Ascend physical hardware, pre-configured by the instructor) + cann-learning-hub hands-on Notebooks (Chapter 4 per-class practice, see Section 5.2) + CANNJudge (Chapter 4 capstone project auto-grading, see Section 6.1); instructional RTL simulation environment (Labs 2–4: pre-built instructional accelerator / cache model baseline and test suite); FPGA for advanced verification (optional) |
| **Completion Criteria** | 4 course labs (runtime baseline / bottleneck & risk evidence / design diff / regression results, 20% of final grade) + extracurricular capstone project (deepening on an added problem, 20%) + in-class exercises & case discussions (10%, including the Chapter 4 mandatory capstone assignment) + closed-book final exam (50%) |

---

## II. Course Objectives and Content Plan

### 2.1 Course Objectives (Four Objectives Supporting Graduation Requirement Indicators)

| Course Objective | Attainment Requirements | Supported Graduation Requirement |
|------------------|-------------------------|----------------------------------|
| **Objective 1** (Weight 30%) | Understand the fundamental principles of ISA, processor microarchitecture, memory hierarchy, and parallel/heterogeneous computing; be able to draw key datapaths, build execution time and memory access performance models, and analyze the impact of architectural design on performance and access protection | Graduation Requirement 1 "Engineering Knowledge," Indicator 1.2 |
| **Objective 2** (Weight 30%) | Identify hardware security threats across processors, memory, and peripheral interfaces, clearly defining assets, attacker capabilities, attack preconditions, and trust boundaries; combine technical literature, execution traces, and experimental data to analyze risks such as side-channel, transient execution, and physical attacks, and compare the applicability of mitigation strategies | Graduation Requirement 2 "Problem Analysis," Indicator 2.2 |
| **Objective 3** (Weight 30%) | Propose and implement a buffering, scheduling, or access-control improvement targeting performance bottlenecks and security requirements of a given system; complete verification of correctness, boundary conditions, and exception responses; evaluate security effectiveness alongside performance and resource overheads to produce an evidence-based hardware/software design | Graduation Requirement 3 "Design/Develop Solutions," Indicator 3.3 |
| **Objective 4** (Weight 10%) | Select simulation, EDA, and CANN tools to perform architectural modeling, performance measurement, and security testing; design reproducible verification workflows; produce code, data, and technical reports while articulating the scope of applicability and limitations of tools, models, and measurement results | Graduation Requirement 5 "Use Modern Tools," Indicator 5.2 |

### 2.2 Graduate Competency Profile

Upon completing this course, students will be able to:

- **Diagram Clearly**: Sketch simplified system architectures and key datapaths, state performance model assumptions, and identify protection boundaries for program data and hardware resources;
- **Calculate Accurately**: Compute CPI, hit rate, average memory access time (AMAT), and speedup; identify pipeline hazards; and establish quantitative foundations for design improvements;
- **Identify Threats**: Construct hardware security threat models (assets / attack surfaces / attacker capabilities / trust boundaries), and distinguish between correlation, exploitable leakage evidence, and complete attack conclusions;
- **Modify Hardware**: Implement a buffering, scheduling, or access-control improvement on an instructional AI accelerator RTL baseline, demonstrating correctness, cycle count, and resource overhead via regression tests and comparative data;
- **Articulate Boundaries**: Annotate the Trusted Computing Base (TCB) and trust boundaries of heterogeneous systems, explaining what guarantees a mitigation provides, what threats remain uncovered, and the applicability and limitations of tools, models, and measurement results.

### 2.3 Course Content Plan (Three-Part Dual-Track Structure)

| Part | Chapters | Lecture Hours | Content Thread | Interleaved Labs |
|------|----------|---------------|----------------|------------------|
| **Part I: Computer Architecture Fundamentals** | Chapters 1–4 | 28 | Instruction execution → Microarchitecture → Memory protection → Parallel & heterogeneous computing (Chapter 4 is the **● Ascend/CANN Core Lecture Chapter**, 8-hour progression: why heterogeneous → SPMD/SIMD/SIMT → Ascend 950 architecture → CANN → Ascend C → tuning practice) | Lab 2 First Half (Ch. 3), Lab 1 + Lab 3 (Ch. 4) |
| **Part II: Hardware Security Threats & Trusted Protection** | Chapters 5–7 | 16 | Microarchitectural side channels & transient execution → Physical attacks & supply chain → Root of trust / trusted execution / **heterogeneous trusted boundaries** | Lab 2 Second Half (Ch. 5) |
| **Part III: Integrated Design** | Chapter 8 | 4 | Closed loop from security requirements → design implementation → verification evidence & solution evaluation | Lab 4 |

---

## III. Prerequisites

### 3.1 Knowledge Prerequisites (Mandatory)

| Category | Requirements |
|----------|--------------|
| Programming & Systems | Principles of Programming; Foundations of Computer Systems 1 & 2 (machine-level representation and execution) |
| Digital Logic | Digital Logic and Digital Systems; ability to read simple assembly and hardware description languages |
| Bridging Mechanism | Previously learned logic minimization, basic modules, and syntax are reviewed via pre-class diagnostics; AI task background is supplemented using instructor-provided examples rather than making the elective *Neural Networks and Deep Learning* a hard prerequisite |

### 3.2 Domain Prerequisites (No Hard Requirement)

- No prior AI / LLM background is required — Chapter 4 Ascend examples are provided by the instructor, allowing students to analyze dataflow directly from the examples;
- Prior to Lab 1, students are recommended to preview [quick_start/cann_basics](../../quick_start/cann_basics/) (`02_what_is_npu`, `03_what_is_cann`, ~30 minutes) to establish basic NPU/CANN vocabulary.

### 3.3 Environment Prerequisites

- **Lab 1 (Ascend Physical Hardware)**: The instructor pre-tests and pins the CANN and driver versions, authorized compute quota, and available time slots; installation and account setup are completed before class. Physical execution uses on-campus or remote Ascend environments; if only instructor-recorded execution traces can be provided, this must be explicitly labeled as an analytical substitute rather than student hands-on hardware operation;
- **Labs 2–4 (Simulation Environment)**: The instructor pre-provides a verified simplified RTL baseline, modification interfaces, and test suites; instructional hardware modifications and boundary tests are completed by students in simulation, with FPGA available for optional advanced verification;
- **Measurement Discipline**: Performance comparisons must fix inputs, warm-up procedures, and repeated measurement rules, preserving raw logs and statistical results; Ascend latency, RTL cycle counts, and FPGA results must be reported separately without direct cross-platform ranking; TEE and physical side-channel case studies are selected according to actual hardware availability.

---

## IV. Teaching Schedule and Lecture Notes (PPT) (48 Lecture Hours · 8 Chapters)

> Overall Teaching Requirement: In the architecture portion, students must be able to explain datapaths and perform quantitative analysis; in the hardware security portion, students must be able to explain attack preconditions, leakage or fault mechanisms, protection boundaries, and mitigation overheads. Case studies and labs must clearly distinguish between instructional models and production hardware.
> Lecture Notes Plan: Chapters 1–3 and 5–8 retain existing course lecture notes (see textbook references in each chapter's key points); **Chapter 4 is the ● Ascend/CANN Core Lecture Chapter**, with class-hour scheduling in Section 4.3.1 and per-hour PPT mapping in Section 4.3.2.

### 4.1 Chapter Overview

| Ch. | Hours | Topic | Core Sections | CANN/Ascend Depth |
|-----|-------|-------|---------------|-------------------|
| 1 | 4 | Introduction to Computer Architecture and Hardware Security | Abstraction layers & interfaces; evaluation methods; fundamentals of hardware security | ○ (Performance metrics may cite NPU TOPS/W) |
| 2 | 8 | Instruction Set Architecture and Processor Microarchitecture | ISA & program execution; datapath & pipelining; instruction-level parallelism; privileges & exceptions | ○ |
| 3 | 8 | Memory Systems and Access Protection | Memory hierarchy; virtual memory & protection; I/O & device access; memory performance & security constraints | ◐ (Hardware-managed Cache vs. NPU explicitly managed buffer comparison, optional) |
| **4** | **8** | **Parallel and Heterogeneous Computing Architecture** | **● Ascend/CANN Core Lecture Chapter (8 hours)**: AI LLM demands & CPU bottlenecks; GPU/NPU & SPMD+SIMD/SIMT; **Ascend 950 architecture design** (compute / memory / data movement units); CANN heterogeneous computing architecture (for different developer personas); Ascend C operator programming (SIMD-primary, SIMT-auxiliary; Tensor/C API; Reg vector & matrix); debugging and performance tuning practice & case studies | **● (Core lecture in Hours 3–8, ~6 hours; detailed plan in Section 4.3)** |
| 5 | 8 | Microarchitectural Side Channels and Transient Execution Security | Microarchitectural side channels; transient execution risks; mitigations & evaluation | ◐ (Leakage risks in AI workloads) |
| 6 | 4 | Physical Attacks and Hardware Design Security | Overview of physical attacks; hardware design & supply chain risks; countermeasures & verification | — |
| 7 | 4 | Trusted Computing and Hardware Security Mechanisms | Hardware root of trust & boot chain; trusted execution & remote attestation; **trusted boundaries in heterogeneous systems** | ◐ (Section 7.3: CPU and AI processor collaborative protection) |
| 8 | 4 | Integrated Design of Computer Architecture and Hardware Security | From requirements to design; hardware-software co-verification; comprehensive solution evaluation | ○ (Evaluation materials may cite Ascend comparative data) |

### 4.2 Teaching Key Points for Chapters 1–3 and 5–8

**Chapter 1: Introduction to Computer Architecture and Hardware Security (4 Hours)**
- 1.1 Architectural Layers and Interfaces: ISA, microarchitecture, and hardware implementation; composition of processors, memory, and peripherals; responsibility boundaries between software and hardware;
- 1.2 Architectural Evaluation Methods: Execution time, CPI, throughput, speedup, and Amdahl's Law; fundamentals of performance, power, and resource overhead; benchmark workloads and fair comparison conditions;
- 1.3 Fundamental Issues in Hardware Security: Confidentiality, integrity, and availability; assets, attack surfaces, attacker capabilities, and trust boundaries; security risks across design, fabrication, deployment, and runtime stages;
- Key focus: architectural layers, performance models, and threat models; main challenge: translating abstract security goals into concrete hardware states, interfaces, and protection conditions. Taught via structural diagram analysis and quantitative exercises. Supports Objectives 1 and 2.

**Chapter 2: Instruction Set Architecture and Processor Microarchitecture (8 Hours)**
- 2.1 ISA and Program Execution: Using MiniMIPS32 from Wei Jizeng's textbook as an instructional case study to explain registers, instruction encoding, addressing modes, memory access, and control transfer; tracing machine state changes from simple programs;
- 2.2 Datapath and Pipelining: Functional units, register files, and control logic; single-cycle vs. pipelined processors; structural, data, and control hazards, along with forwarding (bypassing), stalling, and branch prediction;
- 2.3 Instruction-Level Parallelism (ILP): Core concepts of superscalar execution, out-of-order execution, register renaming, speculative execution, and in-order commit; distinction between architectural state and microarchitectural state;
- 2.4 Privileges and Exceptions: Privilege levels, exceptions and interrupts, context switching, precise exceptions, and permission checks; understanding isolation requirements during processor state transitions;
- Key focus: instruction semantics, pipeline control, and privilege isolation; main challenge: explaining instruction commit and state rollback, as well as the relationship between performance optimizations and security boundaries. Uses *Computer System Design (Volume I)* as the primary case study, employing instruction tracing, block diagrams, and waveform analysis; based on provided models without requiring a full CPU built from scratch. Supports Objectives 1, 2, and 4.

**Chapter 3: Memory Systems and Access Protection (8 Hours)**
- 3.1 Memory Hierarchy: Locality, cache mapping, replacement, and write policies; hit rate, AMAT, capacity, and bandwidth constraints; differences between hardware-managed caches and explicitly managed buffers;
- 3.2 Virtual Memory and Protection: Address translation, page tables, TLB, page faults, and read/write/execute permissions; process address spaces and shared memory; coordination between permission checks and address translation;
- 3.3 I/O and Device Access: Buses and memory-mapped I/O, interrupts, and DMA; address translation and isolation roles of the IOMMU; access scope and lifecycle when Host and Device share data;
- 3.4 Memory Performance and Security Constraints: Data reuse, buffer organization, and memory contention; observable states in shared resources; impact of isolation strategies on hit rate, bandwidth, and latency;
- Key focus: memory hierarchy analysis and address access protection; main challenge: distinguishing address-space isolation from microarchitectural resource isolation, and explaining the provenance and boundaries of device access permissions. Combines address translation exercises, memory access traces, and the first half of Lab 2. Supports Objectives 1, 2, and 4.

**Chapter 5: Microarchitectural Side Channels and Transient Execution Security (8 Hours)**
- 5.1 Microarchitectural Side Channels: Observable states in shared caches, branch predictors, and other shared resources; timing differences and information leakage; attack preconditions, noise, confounding factors, and evidential boundaries;
- 5.2 Transient Execution Risks: Speculative execution, permission checks, speculation windows, and microarchitectural residue; understanding through classic public disclosures how observable effects can persist even after architectural state rollback;
- 5.3 Mitigations and Evaluation: Core strategies including resource isolation, partitioning, state flushing, serialization, and data-oblivious implementation; security coverage vs. performance overhead; discussing leakage risks of models and intermediate tensors in AI workloads;
- Key focus: microarchitectural states and leakage pathways; main challenge: distinguishing correlation, exploitable leakage evidence, and complete attack conclusions, and assessing whether a mitigation is sufficient for a specific architecture. Uses guided literature reading, execution trace walkthroughs, and the second half of Lab 2. Supports Objectives 2, 3, and 4.

**Chapter 6: Physical Attacks and Hardware Design Security (4 Hours)**
- 6.1 Overview of Physical Attacks: Fundamental mechanisms of power/electromagnetic side-channel leakage and fault injection; physical access capabilities, fault models, and attack conditions; distinctions from microarchitectural side channels;
- 6.2 Hardware Design and Supply Chain Risks: Triggers and payloads of hardware Trojans; trust issues in third-party IP and fabrication/testing stages; exposure of debug and test interfaces, and protection of keys and sensitive states;
- 6.3 Countermeasures and Verification: Redundancy checking, error detection, secure state recovery, and debug access control; roles and limitations of design review, testing, and traceability, emphasizing that no single check constitutes a complete proof of trust;
- Key focus: physical and design-layer threat models and corresponding countermeasures; main challenge: distinguishing random faults from malicious perturbations, and balancing detection capability against cost. Taught primarily through public case studies, simplified fault models, and mitigation discussions; no separate hardware attack lab is scheduled. Supports Objectives 2 and 3.

**Chapter 7: Trusted Computing and Hardware Security Mechanisms (4 Hours)**
- 7.1 Hardware Root of Trust and Boot Chain: Root of trust, key storage, and foundational cryptographic primitives; distinction between Secure Boot and Measured Boot; boot chain verification, updates, and rollback risks;
- 7.2 Trusted Execution and Remote Attestation: Isolation goals of Trusted Execution Environments (TEEs), Trusted Computing Base (TCB), and remote attestation workflows; meaning and limitations of attestation quotes; impact of side channels and untrusted peripherals;
- 7.3 Trusted Boundaries in Heterogeneous Systems (◐ Ascend Comparison): Protection of models, inputs, and intermediate data in CPU–AI processor collaboration; Device memory, trusted I/O, key release, and state sanitization; collaborative responsibilities across software, firmware, and hardware;
- Key focus: chain of trust, isolation, and attestation mechanisms; main challenge: distinguishing identity/state attestation from runtime security guarantees, and analyzing why Host-side protection cannot automatically cover the Device side. Uses boot chains, attestation flows, and heterogeneous system block diagrams for case analysis. Supports Objectives 1, 2, and 3.

**Chapter 8: Integrated Design of Computer Architecture and Hardware Security (4 Hours)**
- 8.1 From Requirements to Design: Translating asset protection, access scope, exception behavior, and performance constraints into verifiable specifications; choosing implementation locations for isolation, access checks, and state sanitization;
- 8.2 Hardware-Software Co-Verification: Functional baselines, boundary testing, exception and reset testing, and regression testing; using simulation and observational data to explain design differences and articulate test coverage;
- 8.3 Comprehensive Solution Evaluation: Building on earlier modifications to the instructional AI accelerator to compare protection effectiveness, execution cycles, throughput, and resource overhead; discussing failure cases, alternative designs, and residual risks;
- Key focus: traceability across security requirements, design implementation, and verification evidence; main challenge: balancing protection and performance under constrained resources while avoiding conflating passing tests with unconditional security. Combines design reviews, Lab 4, and capstone project presentations. Supports Objectives 2, 3, and 4.

### 4.3 Chapter 4 Teaching Schedule and Lecture Notes (● Ascend/CANN Core Lecture Chapter, 8 Hours)

> This section delivers Chapter 4 instruction: **class-hour schedule and content points** are in Section 4.3.1, and **per-hour lecture PPT mapping** is in Section 4.3.2; per-hour hands-on practice (hosted on cann-learning-hub) is in Section 5.2, and the end-of-chapter capstone project (hosted on CANNJudge) is in Section 6.1.

#### 4.3.1 Class-Hour Schedule and Content Points

| Hour | Topic | Key Content Points | Depth |
|------|-------|--------------------|-------|
| 1 | **Architectural Challenges in the AI Era — Why Do We Need Heterogeneous Computing?** | ① New compute and memory demands of AI LLMs: Compute dimension — dominance of large-scale matrix multiplication, exponential growth in compute and energy-efficiency demands; Memory dimension — bandwidth and capacity pressure from massive weights and KV Cache; operator DAGs and compute-to-bandwidth mismatch (Roofline perspective); ② Why traditional CPU architectures fall short: general-purpose cores devote vast transistor budgets to caches and control logic, cache hierarchies fail on streaming LLM weights, power wall and Amdahl's Law limits, and cache coherence/synchronization overheads constrain multicore scaling (integrating traditional parallelism concepts); Conclusion: workload divergence drives architectural evolution; heterogeneous computing = CPU orchestrates, domain-specific accelerator executes | ◐ |
| 2 | **Mainstream Heterogeneous Processors and Programming Models — GPU/NPU, SPMD+SIMD, and SIMT** | ① Overview of mainstream heterogeneous processors: GPU (SIMT execution model: warp lockstep execution, massive multithreading for latency hiding, branch divergence penalty, implicit hardware management) vs. NPU (DSA philosophy, specialized design for AI workloads, explicit software management), comparing execution characteristics and design trade-offs across CPU/GPU/NPU; ② Introduction to the SPMD programming model (Single Program, Multiple Data; Host–Device heterogeneous collaboration where "CPU orchestrates, NPU executes") as well as SIMD and SIMT | ◐ |
| 3–4 | **AI-Oriented NPU Architecture Design — Compute, Memory, and Data Movement Units** | Using **Ascend 950** as the instructional case study to explain AI-oriented design rationale (including the A2/A3 → 950 evolution: "workloads pose the problems, architecture provides the answers"): **Compute Units** — three-unit heterogeneous core (Cube Unit for matrix / Vector Unit for vector / Scalar Unit for scalar), Cube matrix computation and data alignment, dedicated GEMV optimizations, low-bit and MX data formats, Vector Unit's "one unit, two execution faces" (Memory vector / Reg vector), contrasted with Chapter 2 functional units and datapaths; **Memory Units** — from hardware Cache to software-managed memory: L0A/L0B/L0C ↔ L1 ↔ UB ↔ GM multi-level hierarchy (contrasted with Section 3.1 "Cache vs. explicitly managed buffers"), newly added SIMD Reg File in 950, consistency and synchronization primitives across memory levels (echoing traditional cache coherence); **Data Movement** — datapaths and movement pipelines (MTE/DMA), multi-dimensional tensor transfer and layout transformation (ND/NZ), address alignment, Fixpipe doing more than writing out data, double buffering pipeline (block-level manifestation of pipelining); matching compute capability with memory bandwidth (tiling, on-chip buffering, data reuse); (Security anchor: observable states and isolation boundaries of shared on-chip resources, paving the way for Chapter 5) | **●** |
| 5 | **How to Use an NPU: Introduction to the CANN Heterogeneous Computing Architecture** | Addressing "how to use an NPU," capabilities provided by CANN: layered software stack overview (framework adapters torch_npu / MindSpore → Graph Engine GE → operator libraries / acceleration libraries → runtime and driver); **multi-tier entry points for different developers**: framework users (one-line integration) → graph/operator library users (off-the-shelf operators) → custom operator developers (Ascend C) — "one chassis with different transmissions"; Host–Device collaboration: task dispatch, device memory management, synchronization mechanisms (aligning with Lab 1 interface observation); (Security anchor: access scope and lifecycle of Host–Device shared data, echoing Section 3.3 and preparing for Section 7.3) | **●** |
| 6–7 | **Operator Programming on NPU — The Ascend C Operator Programming Language** | Developing custom compute tasks on an NPU: **Ascend C programming model (SIMD-primary, SIMT-auxiliary)**: SIMD kernel functions, SIMT kernel functions, and hybrid programming; **Programming APIs**: introduction and selection of Tensor API vs. C API; **Reg Vector and Matrix Programming**: Reg vector programming and matrix programming; end-to-end guided walkthrough of a vector operator: Host initialization → DataCopy move-in → Compute → CopyOut; **Architecture-to-code mapping**: which hardware unit each statement drives and which memory hierarchy level data traverses — grounding Hours 3–4 architectural concepts in code | **●** |
| 8 | **Ascend C Operator Debugging, Performance Tuning Practice, and Case Analysis** | How to debug and tune operators: debugging/tuning workflow and tools (accuracy verification; profiling capture → unit utilization / pipeline timeline → bottleneck localization → optimization verification); optimization methodology: tiling (under UB capacity constraints), double buffering pipeline, memory access optimization (alignment / layout / fusion); **Ascend C SIMD and SIMT operator debugging & tuning case studies**: before/after comparisons of representative operators (bottleneck → modification → quantitative evidence); Chapter wrap-up: closing the evidence loop from architecture principles → Ascend 950 architecture → Ascend C programming → observation and optimization | **●** |

#### 4.3.2 Lecture Notes (PPT) Mapping by Class Hour

| Hour | Topic | Course PPT (Selected by Hour) |
|------|-------|-------------------------------|
| 1 | Architectural Challenges in the AI Era — Why Do We Need Heterogeneous Computing? | TBD |
| 2 | Mainstream Heterogeneous Processors and Programming Models — GPU/NPU, SPMD+SIMD, and SIMT | TBD |
| 3–4 | AI-Oriented NPU Architecture Design — Compute, Memory, and Data Movement Units | TBD |
| 5 | How to Use an NPU: Introduction to the CANN Heterogeneous Computing Architecture | TBD |
| 6–7 | Operator Programming on NPU — The Ascend C Operator Programming Language | TBD |
| 8 | Ascend C Operator Debugging, Performance Tuning Practice, and Case Analysis | TBD |

> **Lecture Notes Organization**: ① Hours 1–7 may be replaced as a whole by the unified slide deck *The Source of Compute: AI Workloads, Ascend Architecture, and Ascend C Programming* (111 slides, located in the `05_npu_architecture` directory, spanning workloads → architecture → programming); ② The slides primarily follow the **Ascend 950 track** (aligned with the Hours 3–4 architecture case study); when the lab environment runs on Atlas A2/A3, supplement with the [a2a3 track](../00_atomic_courses/04_ops_programming/01_ascendc/a2a3/) for comparison; ③ Slide versions and lab CANN versions must be aligned with the course platform version (as required by the source syllabus, pre-tested and pinned before the term starts).

---

## V. Per-Session Practical Content (16 Lab Hours + cann-learning-hub Guided Practice)

> Course practice consists of two components: **four formal course labs** (16 class hours, Ascend physical hardware + RTL simulation, graded) and **Chapter 4 per-hour guided practice** (cann-learning-hub Notebooks, paired with lectures, not separately graded). The labs form an evidence chain: **Runtime Baseline (Lab 1) → Bottleneck & Risk Evidence (Lab 2) → Design Diff (Lab 3) → Regression Results (Lab 4)**. Lab 1 is completed individually; Labs 2–4 are completed in groups of at most 4 students in principle, rotating roles across analysis, design, and verification; each member undergoes individual oral questioning and submits logs of their own contributions.

### 5.1 Course Lab Overview (Labs 1–4, 16 Hours)

| Lab | Hours | Mapped Ch. | Content | Weight | CANN/Ascend Relevance |
|-----|-------|------------|---------|--------|-----------------------|
| Lab 1: Ascend Runtime Baseline and Interface Observation | 2 | Ch. 4 | Independently run small matrix or vector examples on the instructor-preconfigured Ascend/CANN environment; verify outputs; record input shapes, data types, numerical error rules, and environment versions; diagram the Host–Device dataflow annotating device memory and synchronization operations | 3% | **● Full Ascend/CANN** |
| Lab 2: Memory Bottleneck and Shared Resource Risk Analysis | 4 (2+2) | Ch. 3, 5 | First half (Ch. 3, 2 hours): Using a pre-built instructional accelerator model with fixed workload and clock assumptions, vary buffer capacity or memory latency, record stall cycles and compute utilization, and formulate a testable improvement hypothesis for Lab 3; Second half (Ch. 5, 2 hours): Using an instructional cache model or public/synthetic traces, analyze timing differences, construct a threat model grounded in literature, and evaluate one mitigation | 4% | ◐ (Buffering/memory model pedagogically mirrors NPU memory hierarchy) |
| Lab 3: Instructional AI Accelerator Design Improvement | 6 (2+2+2) | Ch. 4 | In groups, working on a verified instructional RTL baseline: reproduce the baseline, check bottleneck hypotheses, and pinpoint modification sites → modify buffer organization or scheduling control → verify outputs, tail blocks, stalls, and reset behavior; compare total cycles and stall cycles; document resource cost via buffer bit-width, state overhead, or synthesis reports | 8% | ◐ (Double buffering/scheduling pedagogically mirrors NPU data movement) |
| Lab 4: Access Constraints and Security Regression Verification | 4 (2+2) | Ch. 8 | First 2 hours: Add an address-range or illegal-state check to the Lab 3 design within a given interface framework, verifying valid accesses, out-of-bounds accesses, resets, and exception responses; Second 2 hours: Execute functional and performance regression tests, cross-reproduce results, and articulate protection boundaries in conjunction with Chapter 7 trusted computing mechanisms | 5% | ○ (Protection boundary discussion may cite heterogeneous trusted boundary cases) |

### 5.2 Chapter 4 Per-Hour Practice (Hosted on cann-learning-hub)

> Per-hour hands-on practice is delivered via guided Notebooks from [cann-learning-hub](https://gitcode.com/cann/cann-learning-hub/), paired with lectures; if physical hardware resources are limited, handle via "analytical substitution" with explicit disclosure as stipulated by the source syllabus.

| Hour | Practice Topic | Practice Content | Practice Path (cann-learning-hub) |
|------|----------------|------------------|-----------------------------------|
| 1–2 | NPU Architecture Awareness & "CPU Bottleneck" Benchmark | Interactive in-class walkthrough: Why NPUs / CPU vs. NPU compute gap / NPU vs. GPU architectural comparison; after-class benchmark comparing CPU vs. NPU matrix multiplication performance to empirically validate lecture conclusions | In-class: [quick_start/cann_basics](../../quick_start/cann_basics/) `02_what_is_npu`; After-class: `04_npu_practice` Exercises 1–2 |
| 3–4 | AI Core Internal Structure Observation | Walkthrough of NPU internal architecture, the three core elements of AI Core (Compute / Memory / Control units), and multi-core parallelism; annotate multi-level memory hierarchy alongside lecture material; inspect live NPU status | [quick_start/cann_basics](../../quick_start/cann_basics/) `02_what_is_npu` Sections 5–7 |
| 5 | First Operator API Call (**= Lab 1 Hands-On Session**) | Invoke an operator end-to-end via the single-operator API: ACL initialization → memory allocation → data transfer → Tensor construction → execution → synchronization wait → resource release; record Host–Device dataflow; submit execution logs and interface diagram for Lab 1 | [quick_start/first_operator_api_call](../../quick_start/first_operator_api_call/) |
| 6–7 | First Ascend C Custom Operator | End-to-end guided walkthrough of an Add-style vector operator: tiling struct → kernel class → CopyIn/Compute/CopyOut → compile, run, and accuracy verification; advanced variants: static Tensor vector operator, glimpse of SIMT and hybrid programming | Guided: [quick_start/first_custom_operator](../../quick_start/first_custom_operator/); Advanced: [tutorials/ascendc_operator_development_light/02_AscendC_basic](../../tutorials/ascendc_operator_development_light/02_AscendC_basic/) (Add kernel / vector operator / exercises) |
| 8 | First Experience with Operator Debugging and Tuning | Accuracy verification and operator debugging workflow; performance profiling: trace capture → unit utilization / pipeline timeline → pinpoint one optimizable bottleneck and justify with evidence | [tutorials/ascendc_operator_development_light/04_debug](../../tutorials/ascendc_operator_development_light/04_debug/); Advanced: [tutorials/ascendc_operator_development/08_performance_optimization](../../tutorials/ascendc_operator_development/08_performance_optimization/) |

### 5.3 Lab Key Points and Constraints

- **Lab 1**: Focuses on establishing a reproducible baseline; main challenge is distinguishing computation phases from data transfer phases; installation and account setup are completed before class; submit execution logs and interface diagram (hands-on carrier in Section 5.2, Hour 5: `quick_start/first_operator_api_call`);
- **Lab 2**: Conducted in two sessions corresponding to Chapters 3 and 5; students must separately state models and applicability conditions, submitting comparative data, bottleneck hypotheses, and risk analysis;
- **Lab 3**: Instructor pre-selects the modification scope; double-buffering topics must feature independent data-movement and compute interfaces; submit pre/post-design diagrams, traceable code or hardware configuration diffs, and regression test results;
- **Lab 4**: Access checks only prove the specific constraints tested and do not equate to full TEE verification; submit check logic, test matrix, cycle overhead, and individual contribution statements;
- **Common Discipline**: Fix inputs and measurement conditions, preserving comparative data and raw logs; report Ascend latency, RTL cycle counts, and FPGA results separately without direct cross-platform ranking; never substitute projected speedups for measured results; confine security experiments to authorized instructional environments, public examples, or synthetic data.

---

## VI. Exercises and Assignments

> The assignment system has two tiers: the **Chapter 4 End-of-Chapter Capstone Assignment** (hosted on CANNJudge, three tiers) establishes an operator development competency baseline and bridges into the course capstone directions (Section 6.1); the **Course Design & Extracurricular Capstone Project** (outside scheduled class hours) serves as the final course deliverable (Section 6.2). Both follow the source syllabus principle of "no double-counting of the same grading criterion."

### 6.1 Chapter 4 End-of-Chapter Capstone Assignment (Hosted on CANNJudge)

> Completed outside class to close the Chapter 4 learning loop: **the mandatory tier establishes an operator development baseline, while optional tiers connect to the "performance improvement / trusted boundary" deepening tracks of the extracurricular capstone project**. Following the "no double-counting" rule: Assignment 1 is recommended for the in-class exercises & case discussion channel (10%), while Assignments 2/3 serve as topic materials for the extracurricular capstone project (20%). CANNJudge problem links will be added once the platform is live.

| Assignment | Tier | Content | Assessment Criteria |
|------------|------|---------|---------------------|
| Assignment 1 · Functional Vector Operator | **Mandatory** | Develop the **`sigmoid`** vector operator in Ascend C and verify functional correctness | Pass CANNJudge auto-grading (correctness gate: multiple shapes / data types / precision threshold met) |
| Assignment 2 · Operator Performance Optimization | Optional (Performance Track) | Further optimize the capstone operator (or the Lab 3 instructional accelerator modification): tiling / double buffering / memory access optimization, producing before/after comparative data | Performance speedup data + optimization path analysis (profiling evidence + modification rationale) — usable as material for the "performance improvement" capstone track |
| Assignment 3 · Interface and Trust Boundary Analysis Report | Optional (Security Track · Course Specialty) | Based on execution logs from Assignment 1 and Lab 1, annotate Device memory access ranges, data lifecycles, synchronization points, and trust boundaries along the Host–Device dataflow; combine Chapters 5 and 7 to analyze security constraints and mitigation ideas for one shared resource or interface | Completeness of threat model triad (assets / attack surfaces / trust boundaries) and boundary annotations — usable as material for the "trusted boundary" capstone track |

### 6.2 Course Design and Extracurricular Capstone Project (Outside Class Hours)

- No separate in-class hours are allocated for course design; building on the four labs, students select one of **performance improvement, access isolation, or trusted boundaries** to deepen, adding a new workload, boundary condition, or mitigation comparison to produce an iterative design report;
- All groups must complete the Lab 3 hardware modification; case-study-oriented capstone projects must also provide model- or data-backed verification;
- Labs assess completion and reproduction of assigned tasks, whereas the capstone assesses newly introduced problems, design derivation, and extended evidence, without double-counting the same grading criterion;
- Deliverables: environment specification, design diffs, before/after comparisons, failure cases, and individual contributions; Grading rubric: added problem & baseline (20 pts), design & implementation (30 pts), comparative verification & trade-offs (30 pts), report & citations (20 pts).

---

## VII. Further Reading and References

| Resource | Link | Purpose |
|----------|------|---------|
| Huawei Ascend CANN Documentation | <https://www.hiascend.com/cann/document> | Designated reference in the source syllabus (Chapter 4 and Lab 1) |
| Ascend C API Implementation & Samples | <https://gitcode.com/cann/asc-devkit> | API source code, API usage examples, operator reference implementations |
| Ascend C Programming Guide | <https://asc.gitcode.com> | Programming model, API usage, and best practices |
| CANN Operator Domain Sample Repository | <https://gitcode.com/cann/cann-samples/tree/master/Samples/> | Domain-specific operator implementation examples (Lab 1 sample reference) |
| CANN Learning Hub | <https://gitcode.com/cann/cann-learning-hub/> | Full-stack tutorials and Notebook exercises (Chapter 4 per-hour practice carrier) |
| Textbook *Ascend C Heterogeneous Parallel Programming* | <https://gitcode.com/HIT1920/AscendCBook> | Heterogeneous parallel programming textbook (Chapter 4 extended reading) |
