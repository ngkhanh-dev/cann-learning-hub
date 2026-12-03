# Traditional Courses · Principles of Computer Organization / Computer Organization and Architecture: CANN/NPU Integration Plan

> This document is the **single-course implementation file** for the Principles of Computer Organization course series (Traditional Course Catalog · **Course 14**); for the overall plan, see [README.md](./README.md) in this directory.
> Syllabus blueprints (same textbook system, two parallel tracks):
> ① **2024 Edition Syllabus for *Principles of Computer Organization* (Zhitao Dai)** — 4 credits / 64 class hours, compulsory, for Computer Science and Technology / Network Engineering / Data Science and Big Data Technology majors;
> ② **Future School Syllabus for *Computer Organization and Architecture* (Zhitao Dai, Qin Yang)** — 5 credits / 80 class hours, elective, for all majors in the Future School; both use *Principles of Computer Organization* (7th Edition, Zhitao Dai & Zhongying Bai, Science Press, 2024).
> Integration positioning: **M2/M5 integration + a new 2–3 class-hour special topic (● Core Lecture)** — both tracks share a single-session special topic: **"From CPU to NPU — AI Compute Foundations and Ascend C Practice"** (① The Compute Question → ② Inside the Chip → ③ The Art of Programming; primary slides ready); the Future School track additionally includes **deep integration in Module 8 (Parallel Architecture) + tiered lab alignment**; the traditional syllabus core remains unchanged.
> Rationale for integration (built-in anchors in both syllabi): ① Item 1 of curriculum ethics in both versions requires using **domestic processors such as Huawei/Kunpeng/Loongson** as case studies — Ascend NPU/CANN is the natural extension of this lineage into the AI era; ② **Course Objective 2 of the Future School edition explicitly states**: "Understand the latest developments in China's information technology, and strengthen confidence in addressing technological bottlenecks and achieving technological self-reliance" — the Ascend full stack (proprietary architecture → Ascend C → BiSheng Compiler → CANN) is a ready-made teaching case for this objective; ③ Both bibliographies include *Kunpeng Processor Architecture and Programming*.

---

## 1. Basic Course Information (Comparison of Both Tracks)

| Item | 2024 Edition · Principles of Computer Organization | Future School Edition · Computer Organization and Architecture |
|------|----------------------------------------------------|---------------------------------------------------------------|
| Course Type | Major Compulsory, 4 credits / 64 class hours, Semester 4 | Major Foundation Elective, 5 credits / 80 class hours, Semester 4 |
| Target Majors | Computer Science and Technology, Network Engineering, Data Science and Big Data Technology | All majors in the Future School |
| Prerequisites | Introduction to Computing and Programming, Digital Logic and Digital Systems | Same as left |
| Textbook | *Principles of Computer Organization*, 7th Edition (Zhitao Dai, Zhongying Bai, 2024) | Same as left |
| Reference Books | *Kunpeng Processor Architecture and Programming* | *Kunpeng* + Hennessy *Computer Organization and Design* + CSAPP + Stallings |
| **Course Slides** | Existing slides retained for traditional core; primary slides for the new special topic = [npu_architecture_and_ascend_c_programming_introduction](../00_atomic_courses/04_ops_programming/01_ascendc/npu_architecture_and_ascend_c_programming_introduction.pptx) (64 slides; three-part structure "The Compute Question / Inside the Chip / The Art of Programming" maps 1-to-1 to the three progressive questions) | Same as left (plus deep integration in Module 8; see Key Notes in Section 4) |
| **Practice Platform** | In-class interaction + `quick_start` Notebook guided practice; optional supplementary labs (E1–E3, CANNLab cloud or local Ascend environment) | Same as left (tiered labs map to the 40% lab grade track; see Section 5) |
| Assessment Breakdown | Final Exam 60% + Midterm 10% + Homework 10% + Labs 20% | Final Exam 50% + Homework 10% + **Labs 40%** (midterm folded into coursework) |
| CANN Integration Scope | 2–3 class-hour special topic (●) + five section-level expansions | 2–3 class-hour special topic (●) + Module 8 deep integration (◐) + five section-level expansions + tiered lab alignment |

---

## 2. Course Objectives and Content Planning

### 2.1 Three-Dimensional Objectives (Special Topic Objectives Supporting Both Syllabi)

| Dimension | Achievement Requirements | Supported Course Objectives / Indicators |
|-----------|--------------------------|------------------------------------------|
| **Knowledge Objectives** | ① Understand AI workload characteristics and architectural evolution logic (CPU → GPU → NPU), and quantitatively and qualitatively compare the three architectures by workload profile; ② Master foundational concepts of the Da Vinci NPU architecture (three compute engines / multi-level memory / data movement / interconnects), and understand how the five classic hardware components are reorganized in a domain-specific processor | Course Objective 3 (Architecture Analysis and Selection) / 4.2; Course Objective 1 (Expanded Hardware Organization Knowledge, including "Parallel Processing Mechanisms" in the Future School track) / 1.3 |
| **Skill Objectives** | ① Read and comprehend simple Ascend C vector operator code, understanding the optimization principles of tiling and double-buffered pipelining; ② Develop preliminary analysis skills following the "performance metrics → bottleneck identification → optimization verification" loop (`msprof` profiling closed loop) | Course Objectives 3/4 (Extension of Analysis, Design, and Experimental Skills) / 4.2 |
| **Literacy Objectives** | Through understanding the Ascend full stack (Chip → CANN → Ascend C), appreciate the domestic AI computing industry ecosystem and pathways to technological self-reliance (**directly hits Objective 2 of the Future School edition on addressing technological bottlenecks and self-reliance**; reinforces Item 1 of curriculum ethics on domestic computing lineage in both tracks) | Course Objective 2 (Literature Research and Application Case Analysis) / 4.1 |

### 2.2 Graduate Competency Profile

Upon completing this course (including the special topic), students will be able to:

- **Map concepts**: Map the five classic components of computer organization onto an NPU — array multiplier ↔ Cube systolic array, registers/Cache/main memory ↔ L0/L1/UB/GM, DMA ↔ three-tier MTE data movement;
- **Quantify performance**: Evaluate an NPU using TOPS / TOPS·W⁻¹ / memory bandwidth, use the Roofline model to determine whether a GEMM workload is compute-bound or memory-bound, and compute the maximum resident tile size during tiling;
- **Read kernel code**: Read an Add-style vector operator kernel function, annotating the memory hierarchy levels traversed by data and the hardware unit driven at each step;
- **Articulate trade-offs**: Explain the workload suitability of the two architectural philosophies: "hardware-managed Cache vs. software-managed UB."

### 2.3 Course Content Plan (Traditional Core of Both Tracks + New Special Topic)

| Component | Content | Key Deliverables |
|-----------|---------|------------------|
| Traditional Syllabus Core (both tracks, unchanged) | 18 modules in 2024 Edition / 11 modules in Future School Edition (see teaching schedules in Section 4) | Traditional homework, labs, and exams |
| **New Special Topic: From CPU to NPU (● Core Lecture, 2–3 class hours)** | Three progressive questions: The Compute Question → Inside the Chip → The Art of Programming (see special topic row in Section 4) | Special topic homework + research study report |
| Lightweight Integration (five section-level expansions + Module 8 deepening) | Additional metric rows / low-precision number systems / memory hierarchy comparison / pipeline expansion / DMA case study (see Key Notes in Section 4) | Integrated into regular lectures |

---

## 3. Prerequisites

### 3.1 Knowledge Prerequisites (Mandatory)

| Category | Requirements |
|----------|--------------|
| Computer Organization Core | The five classic components, memory hierarchy, instruction set architecture, control unit, bus, and DMA must already be covered — so the special topic can "replay" the entire course on an NPU (see Section 4 schedules for insertion point) |
| Programming Language | Basic C syntax (reading Add operator code requires familiarity with pointers and memory layout) |
| Mathematics | Matrix multiplication |

### 3.2 Domain Prerequisites (None Mandatory)

- No prior background in AI or Large Language Models (LLMs) is required — Lecture Hour 1 of the special topic starts from workload profiling;
- Students are encouraged to preview [quick_start/cann_basics](../../quick_start/cann_basics/) (`02_what_is_npu`, `03_what_is_cann`, ~30 minutes) before the special topic to build basic NPU/CANN vocabulary.

### 3.3 Environment Prerequisites

- Primarily classroom lecture + interactive discussion; no mandatory lab machine requirement;
- Optional labs (E1–E3) require either the CANNLab cloud development environment (browser-based, recommended) or a local Ascend development environment with CANN 8.5.0+ deployed (Atlas A2/A3 series).

---

## 4. Teaching Schedule and Lecture Slides (PPT) (Parallel Tracks: Traditional Core + New Special Topic)

**2024 Edition (18 Modules, 64 Class Hours; New Special Topic Inserted After Module 13 and Before Lab 1)**

| No. | Knowledge Module | Core Teaching Content | Class Hours | Lecture Slides (PPT) |
|-----|------------------|-----------------------|-------------|----------------------|
| 1 | Overview of Computer Systems | Hardware-software logical equivalence, von Neumann architecture, performance metrics (throughput / response time / CPI / MIPS) | 4 | Existing course slides |
| 2 | Data Representation | Fixed-point / floating-point representation, IEEE 754, machine error-checking codes | 2 | Existing course slides |
| 3 | Fixed-Point ALU Design and Implementation | Addition/subtraction circuits, array multiplication/division, ALU datapath | 4 | Existing course slides |
| 4 | Floating-Point Arithmetic | Floating-point addition/subtraction and multiplication/division methods and units | 2 | Existing course slides |
| 5 | Memory System | Memory classification/expansion, endianness and alignment, Cache and virtual memory, dual-port RAM, multi-module interleaving | 9 | Existing course slides |
| 6 | Instruction Set Architecture | Instruction formats, addressing modes, RISC vs. CISC, model machine instruction design | 5 | Existing course slides |
| 7 | Midterm Exam | Fundamental concepts + hierarchical memory / ISA analysis | 2 | — |
| 8 | CPU Organization and Structure | CPU structure, instruction execution flow, instruction cycle, timing generator | 5 | Existing course slides |
| 9 | Control Unit Design | Microprogrammed / hardwired control units, RISC/CISC characteristics, pipelined processors | 4 | Existing course slides |
| 10 | Bus Systems | Bus arbitration, timing, modern bus architectures | 4 | Existing course slides |
| 11 | Input/Output System | Programmed I/O, interrupts, DMA, I/O channels | 5 | Existing course slides |
| 12 | Display Devices | Peripheral concepts, display principles | 1 | Existing course slides |
| 13 | Secondary Storage Principles | Magnetic disk principles, data formats, technical specifications | 1 | Existing course slides |
| **★** | **New Special Topic: From CPU to NPU — AI Compute Foundations and Ascend C Practice** (● Core Lecture, 1 session) | Three progressive questions: **① The Compute Question** — LLM workload profile (matrix multiplication >90% FLOPs, massive weight memory access), new metrics TOPS / TOPS·W⁻¹, three CPU walls (transistor budget / power wall / memory wall), Flynn's taxonomy in practice (SISD → SIMD → SIMT → Da Vinci), heterogeneous SPMD (CPU conducts, NPU performs); **② Inside the Chip** — three AI Core engines (Cube systolic array ↔ extreme evolution of array multipliers / Vector / Scalar), multi-level memory L0 ↔ L1 ↔ UB ↔ GM (**hardware-managed Cache vs. software-managed UB**), three-tier MTE data movement / NDDMA / ND & NZ layouts, HCCS and SuperPod, Ascend 950 dual-mode SIMD/SIMT evolution; **③ The Art of Programming** — CANN layered overview, SPMD kernel functions, end-to-end Add vector operator workflow, tiling / double-buffered pipelining / `msprof` optimization closed loop — "replaying" all five classic hardware components on an NPU | **2–3** | [npu_architecture_and_ascend_c_programming](../00_atomic_courses/04_ops_programming/01_ascendc/npu_architecture_and_ascend_c_programming_introduction.pptx) (64 slides: Part 1 "The Compute Question" / Part 2 "Inside the Chip" / Part 3 "The Art of Programming" map 1-to-1 to the three progressive questions) |
| 14–18 | Labs 1–5 | ALU (2) / Dual-Port Memory (2) / Datapath (2) / Microprogrammed Control Unit (6) / CPU and Interrupts (4) | 16 | Existing labs |

**Future School Edition (11 Modules, 80 Class Hours; New Special Topic Inserted After Module 8)**

| No. | Knowledge Module | Core Teaching Content | Theory | Practice | Lecture Slides (PPT) |
|-----|------------------|-----------------------|--------|----------|----------------------|
| 1 | Overview of Computer Systems | Hardware/software composition, hierarchical structure (von Neumann / logical equivalence / organization–architecture–implementation), performance metrics | 5 | — | Existing course slides |
| 2 | Data Representation and Arithmetic | Data representation and machine encoding, fixed-point / floating-point arithmetic methods and implementations; **Foundational Analysis Lab**: ALU principle analysis and testing | 6 | 3 | Existing course slides |
| 3 | Memory System | Multi-level memory hierarchy, CPU–main memory interfacing, dual-port RAM / multi-module interleaving, Cache and virtual memory; **Foundational Analysis Lab**: Datapath principle analysis and testing | 8 | 3 | Existing course slides |
| 4 | Instruction Set Architecture | Instruction formats, addressing modes, RISC | 4 | — | Existing course slides |
| 5 | CPU Organization and Structure | CPU structure and function, instruction execution, timing, microprogrammed / hardwired control units, pipelining, representative processors; **Comprehensive Analysis Lab**: Microprogrammed control unit principles and machine instruction execution | 9 | 6 | Existing course slides |
| 6 | Bus and Component Interconnects | Bus concepts/metrics, arbitration, timing and data transfer, modern bus architectures and case studies | 4 | — | Existing course slides |
| 7 | Input/Output System | Overall I/O architecture, interface ports, programmed I/O / interrupts / DMA / peripheral processors | 6 | — | Existing course slides |
| **8** | **Parallel Computer Architecture** | **Fundamental concepts and approaches to parallelism, single-/multi-processor parallelism, multiprocessor taxonomy, multithreading and hyper-threading, multicore processors and case studies** (embeds the Ascend AI Core many-core case study: 24 AIC + 48 AIV, SPMD, inter-core synchronization, ◐→● ~1 class hour) | **6** | — | Existing course slides (comparison card: double-buffered pipeline = temporal parallelism, many-core array = spatial parallelism) |
| **★** | **New Special Topic: From CPU to NPU — AI Compute Foundations and Ascend C Practice** (● Core Lecture, 1 session; contemporary extension of Module 8 and capstone wrap-up) | Same three progressive questions as the 2024 Edition (The Compute Question → Inside the Chip → The Art of Programming) | **2–3** | — | Same as 2024 Edition: [npu_architecture_and_ascend_c_programming](../00_atomic_courses/04_ops_programming/01_ascendc/npu_architecture_and_ascend_c_programming_introduction.pptx) (64 slides, 1-to-1 three-part mapping) |
| 9 | Autonomous Advanced Lab (Optional) | ARM64 machine instructions and assembly programming lab | — | — | Existing lab |
| 10 | Team-Based Design Lab | Hardwired pipelined control unit design and implementation | 2 | — | Existing lab |
| 11 | Team-Based Innovation Lab (Optional) | Floating-point ALU / pipelined RISC/ARMv8/MIPS processor / FPGA computer system design | — | — | Existing lab |

> **Key Notes:**
> - **1-to-1 mapping between the three progressive questions and the three parts of the primary slide deck** (Part 1 "The Compute Question" → Hour 1 / Part 2 "Inside the Chip" → Hour 2 / Part 3 "The Art of Programming" → Hour 3); trim as needed around computer organization anchor points;
> - **Special topic prerequisites**: The five classic components, memory hierarchy, ISA, control unit, bus, and DMA must be completed first — allowing the special topic to "replay" the entire course on an NPU; in the Future School edition, it immediately follows Module 8 (NPU many-core = contemporary extension of traditional parallelism concepts), linked by the bridging question: *"General-purpose multicores have hit the power wall — what form of parallelism do AI workloads demand?"*;
> - **Five section-level lightweight integrations** woven into traditional modules (○/◐): ① Module 1 metric table expansion (TOPS / TOPS·W⁻¹, Amdahl's Law NPU example, Host–HCCS–NPU block diagram); ② Module 2 low-precision number systems (FP16/BF16/INT8 as an engineering extension of IEEE 754, ≈0.5 class hours); ③ Module 5/3 memory comparison box (UB/L1/L0 ↔ registers/Cache/main memory, tiling locality case study, ≈0.5 class hours); ④ Module 9/5 pipeline expansion (Da Vinci three engines, double-buffered pipeline, ≈0.5 class hours); ⑤ Module 11/7 DMA case study (HCCS/PCIe bandwidth, asynchronous streams = modern DMA, ≈0.5 class hours);
> - **Companion reading anchors (Future School reference books)**: The "Domain-Specific Architectures (DSA)" chapter in Hennessy's *Computer Organization and Design* provides the academic lineage of NPUs; Chapter 6 "The Memory Hierarchy" in CSAPP pairs directly with the UB vs. Cache comparison;
> - Hour 3 hands-on code walkthrough connects directly to supplementary lab E3 (see Section 5).

---

## 5. Practical Content per Session (`quick_start` Guided Practice + Optional Labs)

> Practice is organized into two tiers: **in-class practice** (live demonstration + `quick_start` Notebook, for all students) and **optional supplementary labs** (E1–E3; counted toward the homework track in the 2024 Edition, and mapped to the 40% lab grade track in the Future School Edition via tiered alignment).

### 5.1 Special Topic In-Class Practice (Paired with the 3 Class Hours)

| Class Hour | Practice Topic | Practice Content | Practice Path |
|------------|----------------|------------------|---------------|
| Pre-class | NPU/CANN vocabulary preview | Hardware architecture and software stack primer (~30 minutes) | [quick_start/cann_basics](../../quick_start/cann_basics/) (`02_what_is_npu`, `03_what_is_cann`) |
| 1–2 | In-class comparative walkthrough | Embedded mini-quizzes / discussion slides in the primary deck + computer organization anchor mapping (array multiplier → Cube, etc.) | Embedded in primary slides |
| 3 | Live code walkthrough | End-to-end Add vector operator demonstration (Host initialization → `DataCopy` load → compute → store), with students annotating memory hierarchy levels | Primary slides Part 3 + Bootcamp Add materials |

### 5.2 2024 Edition: Optional Supplementary Labs Alongside the Five Fixed Labs

| Lab | Task | Verified Concept | Difficulty |
|-----|------|------------------|------------|
| E1 NPU Parameter Query | Use runtime APIs to query AIC/AIV core counts and UB/L1/L0 capacities | Hardware resource quotas (compared against memory specifications) | Easy |
| E2 Hierarchical Bandwidth Benchmark | Run a data-movement kernel to measure actual GB/s vs. theoretical peak | Bandwidth wall (compared against bus and DMA) | Medium |
| E3 First Ascend C Operator | Add vector operator (reusing Bootcamp materials) | Datapath realization on an accelerator | Hard |

### 5.3 Future School Edition: NPU Alignment with the Tiered Lab System (40% Lab Grade Track)

| Syllabus Lab Tier | NPU Counterpart Lab | Positioning Alignment |
|-------------------|---------------------|-----------------------|
| Foundational Analysis (ALU / datapath principle analysis and testing) | E1 NPU Parameter Query + `quick_start` `cann_basics` online Notebook | Same "analytical" tier: read architecture, query parameters, run foundational exploration |
| Comprehensive Analysis (Microprogrammed control unit principles and machine instruction execution) | E3 Add Vector Operator (Ascend C): read through and execute a complete kernel execution flow | Same "comprehensive analysis" tier: end-to-end mastery of a complete execution mechanism |
| Autonomous Advanced · Optional (ARM64 instructions and assembly) | High-performance Matmul case study dissection: `matmul_basic_api_high_performance` in `asc-devkit`, comparing optimization techniques across each `SCENARIO` | Same "autonomous advanced" tier: instruction-level and optimization-level deep dive |
| Team-Based Innovation · Optional (Floating-point ALU / pipelined processor / FPGA system) | Team development and evaluation of a fused operator (`Matmul+LeakyReLU`) | Same "team innovation" tier: 3–4 person collaborative engineering project |

---

## 6. Post-Class Exercises and Assignments

### 6.1 Special Topic Student Tasks (Aligned with the "Homework / Research Study / Lab" Columns in Both Syllabi)

| Task Type | Content | Notes |
|-----------|---------|-------|
| Homework | ① CPU / GPU / NPU architectural comparison table (four rows: compute units / memory hierarchy / management model / target workloads); ② Quantitative problem: given NPU peak compute and memory bandwidth, use the Roofline model to determine whether a GEMM workload is compute-bound or memory-bound; ③ **Code analysis problem**: given an Add operator kernel function snippet, annotate the memory hierarchy levels traversed by data (`GM→UB→Reg`) and the hardware unit driven at each step (`MTE/Vector/Scalar`); ④ Tiling calculation problem: given UB capacity and data type width, compute the maximum resident tile size and loop iteration count | Counted toward post-class homework (10% in both editions) |
| Research Study | Survey a domestic AI processor (Ascend / Cambricon / Kunlunxin, etc.) and write a 1-page architectural analysis report covering three elements: compute units, memory hierarchy, and software stack; **Future School optional deepening**: "Self-Reliant Computing Power" topic — comparative analysis of the Ascend full stack vs. international GPU ecosystems, directly supporting Course Objective 2 | Echoes Course Objective 2 and the domestic computing theme in curriculum ethics |
| Labs | See Section 5 tiered alignment (optional supplementary in 2024 Edition; counted toward lab grade track in Future School Edition) | — |

### 6.2 Assessment Recommendations

- Allocate 5–10 points in the comprehensive question section of the final exam, drawing from the question pool: ① Concept comparison (workload suitability of hardware-managed Cache vs. software-managed UB); ② Data-path annotation (sketch GEMM data flow across the NPU multi-level memory hierarchy and label the managing entity at each level); ③ **Code analysis (read-only, no code writing)**: given an Ascend C tiling snippet with double buffering, identify how data movement and computation overlap and what MTE and Vector are doing in each pipeline cycle;
- Special topic report / research study: counted toward the homework track (10%) in the 2024 Edition; may be counted toward the **lab track (40%)** in the Future School Edition (consistent with class evaluation policies).

---

## 7. Study Recommendations and Implementation Advice

**Study Recommendations (For Students)**

- **Build the foundation with the traditional core**: The ALU, memory hierarchy, pipeline, and DMA modules are the "anchors" for the special topic — pay attention to the NPU comparison cards as you learn each module, and watch them "replay" during the special topic;
- **Follow the three progressive questions**: Listen with questions in mind — Hour 1 asks "Why" (workloads), Hour 2 asks "What" (architecture), and Hour 3 asks "How" (programming); translate each answer back to a computer organization principle;
- **Hands-on first**: The Hour 3 Add operator walkthrough and supplementary lab E3 are the shortest path to understanding software-managed UB;
- **Going further**: After completing the optional labs, transition to the [01_bootcamp](../01_bootcamp/README.md) Bootcamp track for hands-on Ascend C operator development.

**Implementation Advice (For Instructors)**

- **Pilot sequence**: Start with the Future School edition (80 class hours, existing parallel architecture module, explicit Objective 2 alignment, 40% lab grade track) → validate slides and question bank, then replicate to the 2024 Edition and external universities; both tracks share the exact same special topic slides and materials with zero migration cost;
- **Textbook positioning**: The 7th edition textbook has no dedicated NPU/GPU chapter — leaving an open slot; the special topic slides can be directly added to course resources (mirroring how Kirk & Hwu contributed the GPU appendix to COD), and solidified as a "Da Vinci Case Study Section" via the 101 Plan new textbook series;
- **Do not overload exam-driven content**: The National Postgraduate Entrance Examination (408) does not cover NPUs; keep final exam coverage to 5–10 points of comprehensive questions, with the main weight delivered via the special topic, research study, and tiered labs;
- **Minimal fallback plan**: If class hours are tight, condense into a single 2-hour lecture (merging and streamlining Hours 1 and 2), and move Hour 3 (The Art of Programming) to self-study via the Ascend C slides + optional lab E3 + research report.

---

## 8. Further Reading and References

| Resource | Link | Purpose |
|----------|------|---------|
| Ascend C API Implementation & Samples | <https://gitcode.com/cann/asc-devkit> | API source code, API usage examples, operator reference implementations (source of the advanced lab Matmul sample) |
| Ascend C Programming Guide | <https://asc.gitcode.com> | Programming model, API usage, and best practices |
| CANN Operator Domain Samples Repository | <https://gitcode.com/cann/cann-samples/tree/master/Samples/> | Domain-specific operator implementation samples (benchmarks / reference implementations) |
| CANN Learning Hub | <https://gitcode.com/cann/cann-learning-hub/> | Full-stack tutorials and Notebook exercises (special topic practice platform) |
| Textbook: *Ascend C Heterogeneous Parallel Programming* | <https://gitcode.com/HIT1920/AscendCBook> | Heterogeneous parallel programming textbook |
