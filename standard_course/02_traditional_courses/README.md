# Traditional Courses Directory

> **Integrating CANN/Ascend knowledge into traditional university credit courses** — Core principle: **"Swap the chip, keep the course"**. The core syllabus of traditional courses remains unchanged; CANN is integrated in a plug-in manner via "module packs / comparative case studies / lab replacements", enabling instructors to adopt it with zero or minimal curriculum modification.

---

## 1. Course Catalog

| Traditional Course | Integration Mode | Delivery Format | File |
|---------|---------|---------|------|
| **Computer Organization / Computer Organization and System Architecture** (Course 14; 2024 Edition 64 credit hours + School of Future Technology Edition 80 credit hours, dual-edition adaptation) | M2/M5 + Featured Lecture | Added 2–3 credit-hour special topic **"From CPU to NPU: AI Computing Foundation and Ascend C Practice"** (●: The Computing Power Question → Inside the Chip → The Way of Programming, applicable to both editions; lecture slides ready: [NPU Architecture and Ascend C Programming Introduction](../00_atomic_courses/04_ops_programming/01_ascendc/npu_architecture_and_ascend_c_programming_introduction.pptx) (64 slides, three parts), hands-on `quick_start`) + five subsection expansions; the School of Future Technology edition additionally includes **Module 8 Parallel Architecture × NPU Case Study Deepening** and tiered lab alignment (top pilot choice) | [computer_organization.md](./computer_organization.md) |
| **Computer Architecture** (Upper-division Undergraduate / Graduate, 13 lectures) | M2/M5 Core Lecture Integration | Three-Act Play "Architecture Challenges in the AI Era" across three main lectures (135 minutes each) | [computer_architecture.md](./computer_architecture.md) |
| **Computer Architecture and Hardware Security** (Tianjin University Cyberspace Security Honors Class, 64 credit hours = 48 lecture + 16 lab) | M2 + Lab Integration (**Natively Built into Syllabus**) | Dual-track Architecture × Hardware Security course: **Chapter 4 "Parallel and Heterogeneous Computing" is a ● Ascend/CANN core lecture chapter** (8 class hours: LLM demands and CPU bottlenecks → GPU/NPU and SPMD+SIMD/SIMT → **Ascend 950 architecture design** → CANN heterogeneous computing architecture → Ascend C operator programming (SIMD-primary, SIMT-assisted) → debugging and tuning practice, ~6 credit hours of core lecture) + Chapter 7 heterogeneous trust boundaries (◐) + **Lab 1 Ascend Runtime Baseline and Interface Observation** (end-to-end CANN) + Lab 3 Educational AI Accelerator RTL Enhancement (pedagogical adaptation of NPU buffering/scheduling concepts) | [computer_architecture_and_hardware_security.md](./computer_architecture_and_hardware_security.md) |
| **Digital System Design** (Standalone syllabus; *Modern Computer Architecture* recommended as prerequisite) | M2/M5 Core Lecture Integration (Microarchitecture Layer) | Three-part self-contained loop: DNN algorithm fundamentals (hardware perspective) → **"Digital System Design with CANN" 9 class hours (3×3)**: operators → datapath / AI Core microarchitecture RTL / CANN toolchain hardware-software closed loop → **`quant_matmul` capstone project** (aligned with Bootcamp three tiers: judge pass + microarchitecture analysis [course highlight] + optional PyTorch integration and continuous optimization) | [digital_system_design.md](./digital_system_design.md) |
| **Parallel Computing** (CS Undergraduate, tentatively 42 credit hours = 26 lecture + 16 lab, benchmarked against ECE408) | M2 + Lab Integration (Part 4 ● Integration Unit) | Traditional parallel core (parallel fundamentals / parallel algorithms / OpenMP shared memory / MPI message passing) + **Part 4 "Parallel Computing for AI" ● Ascend/CANN Integration Unit (Chapter 6, tentatively 2 class hours: CPU-NPU heterogeneous computing → NPU architecture → Ascend C operator programming)**, centered on parallel paradigm transfer (data partitioning → tiling / computation-communication overlap → double buffering / reduction → collective communication); Labs 3/4 (NPU orientation + Ascend C operator development & tuning, carrying hands-on depth) + **"One Workload, Four Paradigms" capstone project** (Serial → OpenMP → MPI → Ascend C) + CANNJudge four tiers (`sigmoid` mandatory starter + `add_rms_norm` functionality/integration/optimization three optional tiers, aligned with the Bootcamp one-day capstone) | [parallel_computing.md](./parallel_computing.md) |
| **Real-Time System Design** (University of Science and Technology of China) | M2 Unit Insertion | Traditional real-time theory core + Ascend C operator programming 6 sessions × 3 class hours (A2/A3 main track + 950 new features) + latency determinism analysis capstone project | [real_time_system_design.md](./real_time_system_design.md) |
| **Computer Networks** (East China Normal University) | M2 Unit Insertion | "AI Cluster Communication" special topic (2 credit hours) + distributed LLM communication analysis capstone project | [computer_network.md](./computer_network.md) |
| **AI Chip Technology** (East China Normal University) | M2 Core Lecture + Lab Integration | Da Vinci architecture case study dissection (3 credit hours) + CANN-Lab dual-mode lab (on-board benchmarking / simulation dissection) | [ai_chip_technology.md](./ai_chip_technology.md) |
| **AI General Education** (Course 13) | ● Full-Course Insertion | "From Turing to CANN" 4-credit-hour general education lecture (75-slide deck ready: history of AI → computational essence of LLMs → Ascend NPU/CANN foundation) + `quick_start` hands-on experience | [ai_general_education.md](./ai_general_education.md) |
| **CANN Basics Introduction** (Course 9; University General Elective / Freshman Seminar / Enterprise Onboarding, 16 credit hours) | ● Full-Course Reuse | Standalone CANN introductory course (non-embedded): 4 sessions × 4 class hours; lecture slides, hands-on assignments, and CANNJudge grading **entirely reuse mature materials from the two-day Bootcamp** (ecosystem architecture → training & inference → vector operators → PyTorch/CANNBot), enabling zero-modification adoption; also serves as the advanced continuation for [AI General Education in Three Lectures](../03_new_courses/ai_general_education.md) (`03_new_courses`) | [cann_basics_introduction.md](./cann_basics_introduction.md) |
| **China's Chips Behind AI: Domestic AI Chips and Intelligent Computing** (University-Industry Co-Built General Education Course, 16 credit hours) | ● Full-Course Co-Creation (Swap the Chip, Keep the Course) | Four-module sequence (AI Wave → Computing Foundation → Industry & Landscape → Challenges & Future); Session 5 highlight lab **"One-Click LLM Deployment"** (GitCode Notebook / ModelArts, zero-code); Assessment: participation 20% + hands-on lab 30% + industry essay 20% + solution presentation 30% | [chinas_chips_behind_ai.md](./chinas_chips_behind_ai.md) |
| Other Disciplinary Tracks (DL Systems / Image Processing / Compilers / OS / Embedded Systems / Numerical Analysis / Computational Science / Data Science / HPC, etc.) | M2–M4 | Directional roadmap (see Section 7 Cross-Disciplinary Coverage Matrix) | Individual course files to be created upon project approval |

---

## 2. Computer Architecture Three-Act Play (Core Deliverable, P0)

> Three core lectures embedded in Lectures 9–11 of the Computer Architecture course, preceded by the Memory chapter and followed by the Interconnect chapter — **starting from computer architecture and ultimately returning to computer architecture**.

```
Act 1 · Requirements Review (Lecture 9) ── LLM workload characterization + Roofline + CPU→GPU SIMT evolution + Debate: "Is SIMT the endgame?"
Act 2 · Architecture Proposal Review (Lecture 10) ── Da Vinci four-dimensional response: 3-core heterogeneity / memory hierarchy / data movement / programming model + Vendor defense
Act 3 · Acceptance & Performance Tuning (Lecture 11) ── Four-dimensional optimization methodology + Case diagnosis + Supernode wrap-up (bridging to Interconnect chapter)
```

**Three-Act Play Design Highlights:**

| Act | Role-Play | Core Deliverable | Architectural Anchor |
|----|---------|-----------|--------------|
| Act 1 | Students = Requirements Review Board | Client Requirements Checklist (posted on the wall across all three lectures) | Locality / Roofline / Latency tolerance vs. latency elimination |
| Act 2 | Students = Vendor Architects | Requirements-to-Design Mapping Table (point-by-point response to client requirements) | Functional unit area trade-offs / Memory hierarchy management ownership / DMA / Abstraction layer cost |
| Act 3 | Students = Performance Doctors | Final Design Checklist + Optimization Diagnostic Report | Profiling methodology / Tiling locality / Pipelining / AMAT scale-out |

**Interactive Design Overview:** Structured debate (Act 1), vendor defense one-minute paper (Act 2), and case-chart diagnosis (Act 3). Deliverables across the three lectures form a "Contract Comparison Wall" (Requirements → Design → Tuning) that can be used as part of continuous assessment.

---

## 3. Practical Lab Integration (Architecture "Measurement Instrument" Track, Optional Add-On Without Conflicting with EDA)

| Lab | Operation | Concept Verified | Difficulty Tier |
|------|------|-----------|---------|
| E1 NPU Parameter Query | Query AIC/AIV/UB/L1/L0 via runtime APIs | Hardware resource quotas | Easy |
| E2 Hierarchical Bandwidth Benchmark | Measure GB/s level by level | Memory hierarchy bandwidth pyramid | Medium |
| E3 Roofline Measurement | Measure Arithmetic Intensity (AI) for MatMul / Elementwise | Roofline model | Medium |
| E4 Fusion Benefit A/B Test | Separate execution vs. GE graph fusion enabled | Memory access savings from operator fusion | Hard |
| E5 Tiling Awareness | Compare double buffering vs. single buffering | Pipeline overlap / latency hiding | Hard |

---

## 4. Integration Strategy Overview

> For traditional courses, four primary "plug-in" integration modes are used:

| Mode | Usage in CANN Adoption | Applicable Courses |
|------|---------------------|---------|
| **M2 Unit Insertion** | Insert 1–3 NPU/CANN units (2–6 credit hours) into a traditional course; primary delivery format in this directory | Computer Architecture, Computer Organization, Compilers, OS, HPC |
| **M3 Lab Replacement** | Keep course topics unchanged; re-implement labs using Ascend C ("swap the chip, keep the course") | Image Processing, Numerical Analysis |
| **M4 Transparent Tooling** | Do not explicitly teach CANN; run training/labs on NPU by default (`torch_npu` / MindIE) | Deep Learning, Computational Science |
| **M5 Textbook Penetration** | Introduce NPU chapters into mainstream domestic textbooks/lecture notes (101 Plan / Intelligent Base channel) | Computer Organization, Computer Architecture |

**Integration Pacing:**
- Phase 1 (Weeks 1–8): Traditional content predominates; NPU appears via ○ mentions / ◐ comparisons (conceptual priming).
- Phase 2 (Weeks 9–11): **CANN Core Lecture Units** (2–3 sessions).
- Depth Markers: **● Core Lecture** (NPU/CANN is the central focus of the session) / **◐ Comparative Reference** (used as a comparative case for traditional concepts) / **○ Mention** (brief one-sentence reference).

---

## 5. Flagship Course 1: Computer Organization (Required Sophomore Course, 48–64 Credit Hours)

> **Integration Positioning: M2/M5 Lightweight Integration** — 80% of the traditional syllabus remains untouched; CANN enters as a plug-in via "one new chapter + five subsection expansions".

### 5.1 Traditional Syllabus Core (Unchanged)

| Chapter | Credit Hours | Topics (Traditional Content) |
|----|------|-------------------|
| Ch. 1 Overview of Computer Systems | 4 | Von Neumann architecture, performance metrics (clock rate/CPI/MIPS/FLOPS), hardware-software hierarchy |
| Ch. 2 Data Representation and Arithmetic | 12 | Fixed-point/floating-point, IEEE 754, two's complement arithmetic, Booth multiplication, carry-lookahead adder |
| Ch. 3 Memory Systems | 12 | SRAM/DRAM, Cache mapping/replacement/write policies, virtual memory/TLB, RAID |
| Ch. 4 Instruction Set Architecture | 6 | Addressing modes, opcode extension, RISC vs. CISC |
| Ch. 5 Central Processing Unit | 12 | Datapath, hardwired/microprogrammed control, 5-stage pipeline and hazards |
| Ch. 6 Bus and I/O | 6 | Bus arbitration/timing, interrupts, DMA |
| Ch. 7 Parallelism Overview | 4 | Flynn's taxonomy, multiprocessor concepts |

### 5.2 CANN/NPU Integration Points (Plug-In, 6–8 Credit Hours Total)

| Traditional Chapter | NPU Integration Content | Integration Method | Depth |
|--------|-------------|---------|------|
| Ch. 1 Performance Metrics | NPU TOPS / TOPS·W⁻¹ (power efficiency) metrics; Amdahl's Law NPU acceleration example; heterogeneous system block diagram (Host–HCCS–NPU) | Add two rows to metrics table + one worked example | ○ |
| Ch. 2 Number Systems | AI low-precision number formats (FP16/BF16/INT8) and training/inference numerical requirements; Ascend Cube Unit matrix operations (evolution from traditional ALU) | "Low-Precision Number Systems" subsection (1 credit hour) | ◐ |
| Ch. 3 Memory | NPU memory hierarchy (UB/L1/L0 ↔ registers/shared memory/Cache comparison); tiling data movement as a locality case study | End-of-section Cache comparison box (1 credit hour) | ◐ |
| Ch. 5 Pipelining | Da Vinci architecture's Cube/Vector/Scalar tri-engine vs. "multiple parallel functional units"; double-buffering pipeline | End-of-chapter pipeline subsection (1–2 credit hours) | ◐ |
| Ch. 6 I/O | HCCS/PCIe bandwidth and Host-Device copy overhead; asynchronous streams (modern counterpart of DMA) | Post-DMA case study (1 credit hour) | ○ |
| **Ch. 7 Parallelism (Rewritten)** | **"AI Processors Special Section"**: Flynn's taxonomy in practice (NPU = renaissance of SIMD/array processors) → Da Vinci architecture overview → glimpse of the Ascend C programming model | Full section rewrite (2–3 credit hours) | ● |

### 5.3 Lab Integration (Optional Add-On, Non-Conflicting with EDA)

| Lab | Operation | Concept Verified |
|------|------|-----------|
| NPU Parameter Query | Query AIV/AIC core count, UB capacity, and L1/L0 sizes via runtime APIs | Hardware resource quotas |
| Bandwidth Benchmark | Simple data-movement kernel measuring actual GB/s vs. theoretical peak | Memory bandwidth wall |
| First Ascend C Operator | Vector Add operator (reused from Bootcamp materials) | Datapath realization on an accelerator |

### 5.4 Adoption Recommendations

- **Textbook Footprint**: Mainstream domestic Computer Organization textbooks lack NPU/GPU coverage, creating an open slot; leverage the 101 Plan new textbook series to embed a "Da Vinci NPU Case Study Subsection".
- **Respecting Exam Scope**: The national graduate entrance exam (408) does not test NPU content, so core exam material stays traditional; NPU units enter as "special lectures / optional add-on labs".
- **Minimal Adoption Package**: Single-lecture "NPU Overview" slide deck (2 credit hours, positioned in Chapter 7) — lowest adoption barrier for instructors.

---

## 6. Flagship Course 2: Computer Architecture (Upper-Division Undergraduate / Graduate, 13 Lectures × 135 Minutes ≈ 39 Credit Hours)

> **Integration Positioning: M2/M5 Core Lecture Integration** — CANN content sits in the "Architecture Requirements & Evolution in the AI Era" module (2–3 lectures), preceded by the Memory chapter and followed by the Interconnect chapter.

### 6.1 Semester Schedule Overview (13 Lectures)

| Lecture | Module | Topic | CANN Depth |
|------|------|------|----------|
| 1 | Preliminaries | Intro (what is arch) + Evaluation metrics | ○ (Introduce NPU TOPS/W under performance metrics) |
| 2 | Processor | In-order processor (5-stage pipeline review / single-issue) | — |
| 3 | Processor | Multithreading / Multiprocessing | ○ (Hardware multithreading vs. NPU multi-core coordination) |
| 4 | Processor | O3 Processor (Superscalar, out-of-order, branch prediction) | ○ (Foreshadowing: "Why NPU doesn't need O3") |
| 5 | Memory | Cache I: organization, VIPT, replacement policies | — |
| 6 | Memory | Cache II: prefetcher, predictor | ○ (Hardware prefetching vs. NPU explicit tiling data movement) |
| 7 | Memory | Virtual Memory, TLB, PTW | — |
| 8 | Memory | RAID, Cloud Storage, (Cache-Free System) | — |
| **9** | **Architecture Challenges in the AI Era** | **Act 1 · Requirements Review: What Do LLMs Really Want? (Workload characterization + Roofline + CPU→GPU SIMT evolution + Debate)** | **● (CANN Core Lecture 1)** |
| **10** | **Architecture Challenges in the AI Era** | **Act 2 · Architecture Proposal Review: How CANN/Da Vinci Answers the Call (4 Dimensions: 3-core heterogeneity / memory / data movement / programming model)** | **● (CANN Core Lecture 2)** |
| **11** | **Architecture Challenges in the AI Era** | **Act 3 · Acceptance & Performance Tuning: Four-Dimensional Optimization Methodology and Return to Architecture (+ Supernode Wrap-Up)** | **● (CANN Core Lecture 3)** |
| 12 | Interconnect | NoC / CXL / RDMA / PCIe / HCCS | ◐ (Ascend interconnect as one of the case studies) |
| 13 | Misc | Security + Other fields (Cloud/quantum/unary) + Course Summary | ○ (Revisit DSA narrative in course wrap-up) |

> **Flexibility / Trimming**: If only 12 lectures are available, trim one segment each from Lectures 8 and 13; the three CANN lectures can be compressed into 2 — Lecture 1 = Requirements Review + 3-core heterogeneity, Lecture 2 = Memory/Data Movement/Programming Model + Optimization Return + Supernode Wrap-Up. The compressed version retains the Three-Act Play structure and all three core interactive activities (debate / vendor defense / one-minute paper).

### 6.2 Three-Act Play Core Content Summary

#### Act 1 · Requirements Review (Lecture 9)

**Core Content:**
- LLM workload characterization: four operator DAG categories (MatMul / Attention / Elementwise / Reduce); memory traits (weights = permanent residents / activations = express parcels / KV Cache = long-term tenants); memory access patterns and live hand-calculation of the Roofline model.
- CPU's dilemma: three Socratic questions (Which modules are idling? → Can we cut the idling ones? → Who does the work after cutting them?); power wall and Amdahl's Law.
- CPU→GPU SIMT evolution: GPU's graphics-born legacy turning into an AI dividend; SIMT trio (warp lockstep / massive multithreading for latency tolerance / branch divergence cost); philosophical contrast between ILP (eliminating latency) and TLP (tolerating latency).
- Structured debate: "Is SIMT the endgame of AI computing?" (Pro: ecosystem moat / flexibility; Con: poor energy efficiency / static workloads / rise of specialized units); instructor verdict framework = workload determinism.

**Architectural Anchor:** Locality / Roofline / Latency tolerance vs. latency elimination

#### Act 2 · Architecture Proposal Review (Lecture 10)

**Core Content:**
- Master Requirements-to-Design Mapping Table (responding item-by-item to the Client Requirements Checklist from the previous lecture).
- **Dimension 1 · Compute Units**: 3-core heterogeneity = mill division of labor (Cube = millstone / Vector = parallel knives / Scalar = head chef); silicon area economics guessing game (compute area ratio across CPU/GPU/NPU); SIMD/SIMT dual-mode = the engineering answer of "having both".
- **Dimension 2 · Memory Hierarchy**: CPU Cache = automatic transmission vs. Da Vinci UB/L1/L0 = manual-transmission race car; Three-Mechanism Migration Table (hardware prefetching → software tiling / hardware replacement → UB reuse planning / hardware coherence → synchronization primitives); `__gm__`/`__ubuf__` address space qualifiers; double-buffering pipeline.
- **Dimension 3 · Data Movement**: Aligned vs. unaligned access (standard pallets vs. loose cargo); ND/NZ Layout (zoned & indexed shelving); NDDMA (a route-savvy driver performing multi-dimensional transfers in a single instruction).
- **Dimension 4 · Programming Model**: Multi-tier APIs = same chassis paired with different transmissions (C API = manual race car / Tensor API = automatic / PyPTO & framework layer = autonomous driving); side-by-side comparison of three implementations of the same GELU operator.
- Vendor defense: one-minute paper check-in (Client requirement → My design → Biggest open question).

**Architectural Anchor:** Functional unit area trade-offs / Transfer of memory hierarchy management ownership / DMA / Abstraction layers and their costs

#### Act 3 · Acceptance & Performance Tuning (Lecture 11)

**Core Content:**
- Cliffhanger payoff: cognitive dissonance of GELU taking 3ms vs. 0.3ms; resolving cliffhangers from Acts 1 and 2.
- Optimization methodology overview: the performance doctor's three questions (Where is it slow? → Why is it slow? → What is the prescription?); `msprof` performance profiling.
- **Dimension 1 · Data & Task Planning**: Tiling scheduling (trade-off between tile size and UB capacity); multi-core partitioning and load balancing; PD disaggregation (Prefill = batch check-in / Decode = room-by-room service).
- **Dimension 2 · Pipeline Parallelism**: Triple-stage pipeline (MTE data movement / Cube·Vector compute / output write-back); communication-computation overlap; three appearances of the pipelining principle from instruction-level → data-block-level → cluster-level.
- **Dimension 3 · Memory Access Optimization**: Prescription checklist (fuse whenever possible / align whenever possible / use ND-NZ so DMA knows the layout / KV pooling and reuse).
- **Dimension 4 · Compute Optimization**: Scalar optimization / Reg vector optimization (VL=256B) / matrix computation (Cube tiling).
- Case diagnosis: 3 patient charts (data movement wall / pipeline bubbles / low occupancy) → group diagnosis + prescription → live reveal in class.
- Single-chip limits and supernodes: data movement energy breakdown; a 175B model cannot fit in a single chip's GM; supernode HCCS turns "peer chip GM" into Level N+1 of the memory hierarchy; model partitioning (TP/PP/DP) = the tiling principle reappearing at scale; AllReduce and HCCL.
- Final Design Checklist one-minute paper; closing takeaway: "The evolution of computer architecture = the continuous reconstruction of the memory hierarchy: AI shifts management ownership to software (CANN) and extends hierarchy boundaries beyond a single chip (supernodes/interconnects)."

**Architectural Anchor:** Profiling methodology / Tiling and locality / Pipelining / AMAT scale-out

### 6.3 Lightweight CANN Integration Points in Other Lectures

| Lecture | Integration Point | Approach |
|------|--------|------|
| 1 | Add TOPS·W⁻¹ to performance metrics; use NPU data in Amdahl's Law example | ○ Mention |
| 3 | Hardware multithreading (SMT) vs. NPU inter-core pipelining (AIC/AIV coordination) | ○ Mention |
| 4 | "Why NPU doesn't need out-of-order execution or branch prediction" — static graphs + explicit scheduling eliminate uncertainty | ○ Mention |
| 6 | Hardware prefetching (CPU implicit) vs. Ascend C tiling (software explicit) — two industrial answers to the same problem | ◐ Comparison |
| 12 | Interconnect case studies: HCCS (inter-chip) / RoCE (inter-node) mapped onto the NoC/CXL/RDMA spectrum; HCCL collective communication deep dive | ◐ Comparison |
| 13 | Course wrap-up: how Cache/VM/pipelining concepts from this course map onto the Da Vinci architecture | ○ Wrap-up |

### 6.4 Assessment Integration

| Question Type | Concept Assessed |
|------|---------|
| Concept Differentiation | SIMT vs. SIMD vs. Da Vinci Cube array execution models; suitable workloads for "automatic transmission (CPU Cache) vs. manual transmission (Da Vinci tiling)" |
| Quantitative Calculation | Operator Arithmetic Intensity (AI) and compute/memory-bound classification; Amdahl's Law + NPU speedup; UB reuse count and data movement volume under tiling; Ring AllReduce communication volume |
| Code Analysis (Read-Only) | Given an Ascend C tiling snippet, annotate the memory hierarchy levels traversed, the hardware unit driven by each statement, and the double-buffering boundaries |
| Case Diagnosis | Given a profiling report, provide a three-part response: "Diagnosis → Prescription → Expected Gain" |
| Comparative Essay | "GPU's implicit hardware management and NPU's explicit software management represent two philosophies of memory hierarchy" — discuss suitable workloads using Cache chapter concepts |
| Comprehensive Essay (Capstone Exam Question) | "Single-Chip Limits and Supernodes: Multi-Card Interconnect as a Cross-Chip Extension of the Memory Hierarchy" — construct a full argument integrating AMAT and the Three-Act Play framework |

> Total CANN share ≈ 30% of course time — always presented as "software-side evidence of architectural decisions": every CANN appearance starts with an architectural question before presenting the CANN response, preventing the course from drifting into a software tutorial.

---

## 7. Cross-Disciplinary Coverage Matrix

| # | Discipline | Course | Mode | Primary Deliverable | Priority |
|---|------|------|------|---------|--------|
| 1 | Parallel & Heterogeneous Computing | Parallel Programming / GPU Programming | **M2** | Ascend main-track edition (benchmarked against ECE408) + 4th-platform assignment pack | P1 |
| 2 | Parallel & Heterogeneous Computing | Deep Learning Systems | **M2 Variant** | NPU backend module pack (benchmarked against 10-414) | **P0 (Greenfield Track)** |
| 3 | Image Processing / CV | Digital Image Processing | M3 | Image operator lab replacement pack | P1 |
| 4 | Image Processing / CV | Computer Vision | M4 | `torch_npu` default environment | P2 |
| 5 | Machine Learning / Deep Learning | Machine Learning / Deep Learning | M4+M2 | Default environment + performance lecture | P2 |
| 6 | Compilers | Compiler Principles | M2 | Graph compiler IR case study card | P2 |
| 7 | Operating Systems | Operating Systems | M2 | Device driver / memory management case study card | P3 |
| 8 | Computer Graphics | Computer Graphics | (Narrative ○) | Single-sentence narrative (no investment) | P3 |
| 9 | Embedded Systems / Robotics | Embedded Systems / Robotics | M3/M4 | Atlas development board course pack | P2 |
| 10 | Numerical Analysis | Numerical Analysis / Numerical Linear Algebra | M2/M3 | Tiling GEMM subsection + comparative lab | P2 |
| 11 | Computational Science | Computational Physics / Chemistry / Bioinformatics / CFD | M4 | Applied-discipline plug-in pack (lecture + reference implementation) | P2 |
| 12 | Data Science | Introduction to Data Science | M3 | "Change One Line of Import" experience pack | P2 |
| 13 | High-Performance Computing | HPC / Introduction to Parallel Computing | M2 | Ascend unit (operators + communication) | P2 |
| — | Computer Organization / Architecture | See Sections 5 & 6 | M2/M5 | Three core lectures + Computer Organization module pack | **P0** |

---

## 8. Implementation Roadmap (By Priority)

1. **[P0] Computer Architecture Three Core Lectures** (Lectures 9/10/11, Three-Act Play structure): complete 3-lecture slide decks ready ([05_npu_architecture](../00_atomic_courses/04_ops_programming/05_npu_architecture/), three decks of 94/97/105 slides) + interactive kit (debate evidence cards, three patient charts, and three templates: Client Requirements Checklist / Vendor Defense Sheet / Final Design Checklist) + exam bank; signature visual outputs = "Three-Mechanism Migration Table" and "Master Requirements-to-Design Mapping Table".
2. **[P0] DL Systems Course "NPU Backend" Module Pack**: greenfield track; secure early positioning before the landscape solidifies.
3. **[P1] Ascend Parallel Programming Main-Track Course**: full-semester curriculum + CANNJudge final competition.
4. **[P1] Computer Organization "Single-Lecture NPU Overview"**: 2-credit-hour slide deck for Chapter 7; lowest adoption barrier, promoted alongside 101 Plan textbooks.
5. **[P1] Image Processing Lab Replacement Pack**: Ascend C reference implementations for convolution / histogram / median filter (M3: swap the chip, keep the course).
6. **[P2] Five "Card-Level / Plug-In-Level" Asset Packs**: compiler IR case card + OS driver case card + numerical tiling GEMM subsection + applied-discipline plug-in pack + data science "Change One Line of Import" experience pack.
7. **[P2] Embedded Atlas Development Board Course Pack**: "device-as-a-course" pathway benchmarked against Jetson + competition alignment.
8. **[P2] HPC Course Ascend Unit**: 4–6 credit-hour standard module covering end-to-end operator workflow + HCCL collective communication.
9. **[P3] Graphics Narrative Line + CV/DL Default Environment**: zero-cost mindshare items.

---

## 9. Further Learning Resources

| Resource | Link | Purpose |
|------|------|------|
| Ascend C API Implementations & Samples | <https://gitcode.com/cann/asc-devkit> | API source code, API usage examples, and operator reference implementations |
| Ascend C Programming Guide | <https://asc.gitcode.com> | Programming model, API usage, and best practices |
| CANN Domain Operator Samples Repository | <https://gitcode.com/cann/cann-samples/tree/master/Samples/> | Domain-specific operator implementation samples (benchmarks / reference implementations) |
| CANN Learning Hub | <https://gitcode.com/cann/cann-learning-hub/> | Full-stack tutorials and Notebook exercises (hands-on assignment platform) |
| Textbook: *Ascend C Heterogeneous Parallel Programming* | <https://gitcode.com/HIT1920/AscendCBook> | Heterogeneous parallel programming textbook |
