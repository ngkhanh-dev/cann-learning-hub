# CANN Traditional Academic Course Integration Plan

> Basis: Section 1.2 ("Traditional Academic Courses") of `99_skills/05_lecture/SKILL.md` (`cann-lecture-design`), referencing `ref/traditional_courses.md`.
> Positioning: **Integrating CANN/Ascend knowledge into traditional university credit-bearing courses**—benchmarking CUDA's integration pathways into traditional curricula (*Competitive Analysis Report on CUDA Integration into Traditional University Courses*, `00_asc_spec/02_system_requirements/07_lectures/`).
> **Coverage Requirements (Baseline Requirements from `ref`)**: ① Integrate CANN knowledge into traditional courses; ② Draw on CUDA's practices for integrating into traditional courses; ③ **List all relevant university courses by discipline along with a syllabus for each course**—accordingly, this document covers the primary courses (1.1 Computer Organization / 1.2 Computer Architecture, specified in `ref`) plus a full cross-disciplinary course catalog and syllabi (Section 4, spanning 11 disciplines).
> Core Principle: **Swap the Silicon, Keep the Course**—preserve the core traditional syllabus intact while integrating CANN in a plug-in manner via "modular units / comparative case studies / lab replacements," enabling instructors to adopt it with zero or minimal course redesign.

---

## 1. Overall Integration Strategy (Adapting CUDA's Five Modes)

> See Section 2 of the Competitive Analysis Report for the full mode analysis (M1–M5). Targeting traditional courses, this plan primarily employs the latter four "plug-in" modes:

| Mode | Usage in CANN Deployment | Applicable Courses |
|------|--------------------------|--------------------|
| **M2 Module Injection** | Insert 1–3 NPU/CANN modules (2–6 credit hours) into a traditional course; primary delivery format of this plan | Computer Architecture, Computer Organization, Compilers, Operating Systems, HPC |
| **M3 Lab Replacement** | Keep course topics unchanged; re-implement lab assignments in Ascend C ("swap the silicon, keep the course") | Digital Image Processing, Numerical Analysis |
| **M4 Tool Transparency** | Do not teach CANN directly, but run training/labs on NPU by default (`torch_npu`/MindIE) | Deep Learning, Computational Science |
| **M5 Textbook Penetration** | Introduce NPU chapters/sections into mainstream domestic textbooks and lecture notes (via the "101 Plan" / "Intelligent Base" channels) | Computer Organization, Computer Architecture |

**Integration Pacing Design** (drawing on CUDA's experience: seed terminology first, then claim primary lecture slots):
- Phase 1 (Weeks 1–8): Traditional content dominates; NPU appears via ○ mentions / ◐ comparisons (mental priming).
- Phase 2 (Weeks 9–11): **CANN Primary Instruction Modules** (2–3 lectures; see individual course syllabi).
- Depth Markers: **● Primary Instruction** (NPU/CANN is the core focus of the lecture) / **◐ Comparative Support** (used as a comparative case study alongside traditional topics) / **○ Mention** (brief one-sentence reference).

---

## 2. Primary Course 1.1: Computer Organization (Mandatory Sophomore Undergraduate Course, 48–64 Credit Hours)

> Designated course from `ref/traditional_courses.md` ("Primary Courses · 1.1", syllabus to be designed and completed in this section); the traditional syllabus follows the chapter structure of mainstream domestic textbooks (Tang Shuofei / Yuan Chunfeng / Bai Zhongying).
> Integration Positioning: **M2/M5 Lightweight Integration**—benchmarking CUDA's incremental integration into Computer Organization (Competitive Analysis Report Section 3.2.10: one new chapter + five expanded subsections, leaving 80% of the traditional syllabus untouched).

### 2.1 Traditional Syllabus Core (Preserved Unchanged)

| Chapter | Credit Hours | Topics (Traditional Content) |
|---------|--------------|------------------------------|
| Chapter 1: Introduction to Computer Systems | 4 | Von Neumann architecture, performance metrics (clock frequency/CPI/MIPS/FLOPS), hardware-software hierarchy |
| Chapter 2: Data Representation and Arithmetic | 12 | Fixed-point/floating-point, IEEE 754, two's complement arithmetic, Booth multiplication, carry-lookahead adder |
| Chapter 3: Memory System | 12 | SRAM/DRAM, three Cache mapping/replacement/write policies, virtual memory/TLB, RAID |
| Chapter 4: Instruction Set Architecture | 6 | Addressing modes, opcode expansion, RISC vs. CISC |
| Chapter 5: Central Processing Unit | 12 | Datapath, hardwired/microprogrammed control, 5-stage pipeline and hazards |
| Chapter 6: Bus and I/O | 6 | Bus arbitration/timing, interrupts, DMA |
| Chapter 7: Introduction to Parallelism | 4 | Flynn's taxonomy, multiprocessor concepts |

### 2.2 CANN/NPU Integration Points (Plug-In, 6–8 Credit Hours Total)

| Traditional Chapter | NPU Integration Content | Integration Method | Mapped Atomic Course | Depth |
|---------------------|-------------------------|--------------------|----------------------|-------|
| Chapter 1: Performance Metrics | NPU TOPS and TOPS·W⁻¹ (power efficiency) metrics; Amdahl's Law worked example with NPU acceleration; heterogeneous system block diagram (Host–HCCS–NPU) | Add two rows to metrics table + one worked example | L1-02 | ○ |
| Chapter 2: Number Systems | AI low-precision formats (FP16/BF16/INT8) and numerical requirements for training/inference; **matrix computation in the Ascend Cube Unit** (contrasted with traditional ALU evolution) | "Low-Precision Number Systems" subsection (1 credit hour) | L4-01 excerpt | ◐ |
| Chapter 3: Memory | **NPU Memory Hierarchy** (UB/L1/L0 ↔ Registers/Shared Memory/Cache comparison); tiling data movement as a locality case study | End-of-Cache comparative sidebar (1 credit hour) | L4-01 | ◐ |
| Chapter 5: Pipelining | **Da Vinci Architecture's Cube/Vector/Scalar tri-engine** contrasted with "parallel multiple functional units"; double-buffering pipeline | End-of-pipelining subsection (1–2 credit hours) | L4-11 excerpt | ◐ |
| Chapter 6: I/O | HCCS/PCIe bandwidth and Host-Device copy overhead; asynchronous streams (modern counterpart of DMA) | Post-DMA case study (1 credit hour) | L1-02 excerpt | ○ |
| **Chapter 7: Parallelism (Rewritten)** | **"Special Section on AI Processors"**: Grounding Flynn's taxonomy (NPU = renaissance of SIMD/array processor concepts) → Da Vinci architecture overview → glimpse of the Ascend C programming model → comparison with GPUs | Full section rewrite (2–3 credit hours) | L4-01, L4-02 excerpts | ● |

### 2.3 Lab Integration (Optional Add-On, No Conflict with EDA Labs)

| Lab | Procedure | Verified Concept |
|-----|-----------|------------------|
| NPU Parameter Query | Query AIV/AIC core counts, UB capacity, and L1/L0 sizes via runtime APIs | Hardware resource budgets |
| Bandwidth Benchmark | Measure actual GB/s of a simple data-movement kernel against theoretical peak | Memory bandwidth wall |
| First Ascend C Operator | Add vector operator (reusing Bootcamp D2-1 materials) | Datapath realization on an accelerator |

### 2.4 Adoption Recommendations

- **Textbook Placement**: Mainstream domestic Computer Organization textbooks (Tang Shuofei / Yuan Chunfeng, etc.) lack NPU/GPU coverage, creating an open niche; leverage the "101 Plan" new textbook series to embed a "Da Vinci NPU Case Study Subsection" (mirroring Kirk & Hwu's appendix in *Computer Organization and Design*).
- **Do Not Disrupt Exam Scope**: The national graduate entrance exam (408) does not test NPUs, so core lectures remain traditional; introduce NPU units as "special seminars / optional labs."
- **Minimal Adoption Package**: A single-lecture "NPU Overview" slide deck (2 credit hours, placed in Chapter 7) for the lowest instructor adoption barrier.

---

## 3. Primary Course 1.2: Computer Architecture (Senior Undergraduate / Graduate, 13 Lectures × 135 min ≈ 39 Credit Hours)

> Based on the actual syllabus and scheduling constraints in `ref/traditional_courses.md` ("Primary Courses · 1.2"): **16-week semester (at most 15 lectures); after deducting final exams, National Day holidays, and buffer sessions, roughly 13 lectures remain; each lecture is at most 135 minutes (with two 5-minute breaks); CANN content belongs in the "Architectural Requirements/Evolution in the AI Era" chapter across 2–3 lectures**.
> This section elaborates that syllabus into a complete 13-lecture schedule and focuses on designing the three CANN primary lectures (Lectures 9–11).

### 3.1 Semester Schedule Overview (13 Lectures)

| Lecture | Module | Topic | Credit Hours | CANN Depth |
|---------|--------|-------|--------------|------------|
| 1 | Preliminaries | Intro (what is arch) + Evaluation metrics | 3 | ○ (Introduce NPU TOPS/W in performance metrics) |
| 2 | Processor | In-order processor (5-stage pipeline review / single-issue) | 3 | — |
| 3 | Processor | Multithreading / Multiprocessing | 3 | ○ (Hardware multithreading vs. NPU multi-core collaboration) |
| 4 | Processor | O3 Processor (Superscalar, out-of-order, prediction) | 3 | ○ (Foreshadowing: "Why NPUs do not need O3") |
| 5 | Memory | Cache I: Organization, VIPT, replacement policies | 3 | — |
| 6 | Memory | Cache II: Prefetcher, predictor | 3 | ○ (Hardware prefetching vs. NPU explicit tiling data movement) |
| 7 | Memory | Virtual Memory, TLB, PTW (Compiler?) | 3 | — |
| 8 | Memory | RAID, Cloud Storage, (Cache-Free System) | 3 | — |
| **9** | **Architectural Challenges in the AI Era** | **Act I · Requirements Review: What Do LLMs Actually Need? (Workload Profile + Roofline + CPU→GPU SIMT Evolution + Debate)** | 3 | **● (CANN Primary 1)** |
| **10** | **Architectural Challenges in the AI Era** | **Act II · Design Review: How CANN/Da Vinci Delivers (Tri-Core Heterogeneity / Memory / Data Movement / Programming Model)** | 3 | **● (CANN Primary 2)** |
| **11** | **Architectural Challenges in the AI Era** | **Act III · Acceptance & Tuning Review: Four-Dimensional Optimization Methodology & Return to Architecture (+ Supernode Wrap-Up)** | 3 | **● (CANN Primary 3)** |
| 12 | Interconnect | NoC / CXL / RDMA / PCIe / HCCS | 3 | ◐ (Ascend interconnect as a case study) |
| 13 | Misc | Security + Other fields (Cloud/quantum/unary) + Course Summary | 3 | ○ (Revisit DSA narrative in course wrap-up) |

> Buffer/Compression: If only 12 lectures are available, trim one segment each from Lectures 8 and 13. Per `ref`, the three CANN lectures may be compressed into 2 lectures—**Lecture 1 = all of Lecture 9 + Lecture 10 Segment 1** (Requirements Review + Tri-Core Heterogeneity); **Lecture 2 = Lecture 10 Segments 2/3 + Lecture 11 Segments 2/3** (Memory/Data Movement/Programming Model + Optimization Return + Supernode Wrap-Up). The compressed version drops GPU evolution details (keeping one Tensor Core slide), the three-way GELU syntax poll (keeping one diagram), and multi-case medical diagnosis (keeping 1 case for live demo), while **preserving the Three-Act structure, dual-cliffhanger closure (Cliffhangers ①② resolved at the start of Lecture 2), and the three core interactions (Debate / Contractor Defense / One-Minute Paper)**.

### 3.2 Lecture 9: Act I · Requirements Review—What Do LLMs Actually Need? (CANN Primary 1)

> **Overarching Design Principle: Start from Computer Architecture, Return to Computer Architecture**—use the analytical toolbox from Chapters 1–3 to dissect new workloads and produce a "Client Requirements Checklist"; CANN appears as "software-side evidence of architectural decisions."
> **Classroom Roleplay**: Students = **Requirements Review Board**; Deliverable = **Client Requirements Checklist** (posted on the wall across all three lectures and verified item-by-item in Lecture 10).
> **Industry Benchmarks**: CMU 15-418 (workload characteristics first), Berkeley CS267 (quantitative Roofline), courseware standards (hooks / active engagement / action exit).

#### 3.2.0 Two General Toolboxes (Unified Rules Across All Three Lectures, Established Upfront)

**Six Question-Guided Inquiry Techniques** (operational playbook for "how to elicit questions"):

| Technique | Operational Key Points | Example in This Module |
|-----------|------------------------|------------------------|
| **Order-of-Magnitude Estimation Poll** | Whole class guesses a number → show of hands by bracket → reveal answer for a "wow" moment | "When GPT replies 'Hello' to you, how many MACs did it execute?" (A. 1e6  B. 1e9  C. 1e11  D. 1e13) |
| **Cognitive Conflict** | Juxtapose two seemingly contradictory facts to compel students to seek an explanation | "The exact same GELU operator: 3 ms vs. 0.3 ms—who stole that 10× factor?" (Opening of Lecture 11) |
| **Socratic Question Chain** | Three consecutive questions, each advancing one small step; **withhold the answer** to the final question | "Which CPU blocks sit idle when running an LLM? → Can we cut the idle ones? → After cutting them, who does their job?" (Write Q3 in the corner of the board to be unveiled in Lecture 11—**Chapter Cliffhanger ①**) |
| **Role Immersion** | Place students in the decision-maker's seat | "You are the chip architect—how do you spend a 100 mm² die budget?" |
| **Counterfactual** | Assume a technology does not exist and derive its necessity | "Without Tensor Cores, how long would GPT-4 training take?" |
| **Client vs. Contractor** | Dramatize technical specs as a commercial negotiation | "Client: 100× compute, millisecond latency, and low cost—Contractor (you), how do you respond?" |

**Five Seminar Formats** (operational playbook for "how to facilitate discussion"):

| Format | Best For | Workflow (Strict Timeboxing with Projected Timer) |
|--------|----------|---------------------------------------------------|
| **Structured Debate** | Judgment questions with defensible opposing sides | Distribute evidence cards → 5' team prep → 3'+3' opening statements → 5' open rebuttal → 3' student jury → 2' instructor adjudication (**provide a taxonomy framework, not right/wrong**) |
| **Whiteboard Co-Creation + Gallery Walk** | Open-ended design problems | 10' team whiteboard sketching → 5' wall gallery walk & peer Q&A → compare against real-world design |
| **Clinical Case Diagnosis** | Optimization / debugging | Distribute "patient charts" (profiling report + code) → diagnose → prescribe → predict prognosis → reveal real outcome in class |
| **Think-Pair-Share** | Lightweight rapid prompts | 1' individual write-up → 2' pair peer-check → cold call |
| **Rapid-Fire Poll** | Re-energizing attention dips | Hand-gesture vote (✋ True / 🙌 False) or bracketed show of hands |

> Five Pillars of a Successful Seminar: **Debatable question** (no single canonical answer), **symmetric evidence** (evidence cards for every side), **visible artifact** (archived whiteboard / one-minute paper), **strict timeboxing**, and **framework-based adjudication** (never a flat right/wrong verdict).

#### 3.2.1 Segment 1 (0–45'): What Exactly Are We Talking About When We Talk About LLMs?

| Time | Activity | Design Details |
|------|----------|----------------|
| 0–5 | 🪝 **Triple Order-of-Magnitude Poll** | Bracketed show of hands then reveal: ① MACs for one "Hello" (≈ 1e11); ② 175B parameters ≈ how many books (≈ thousands of books); ③ Electricity for one GPT-3 training run (≈ 1,200 households/year). **After each reveal, ask "So where will the bottleneck be?"**—build intuition without collecting answers yet |
| 5–15 | **Client Profile (5W1H)** | LLM = Who (Transformer family) / What (essence = massive matrix multiplications + probabilistic sampling loop) / When (**Training = month-scale clusters vs. Inference = millisecond-scale—two faces of the same workload**) / Where (on the data center's power meter). Prompt: "You use it every day, but who has inspected its computation graph? Today we act as 'home inspectors.'" |
| 15–30 | **Compute Characteristics: Whiteboard Co-Creation of Operator DAG** | Instructor sketches the Transformer Block skeleton; **students call out operator names while instructor fills them in** (expected: MatMul/Softmax/Add/LayerNorm/Attention…). Categorize into four classes: **MatMul (60%+ FLOPs, static regular shapes) / Attention (composite) / Elementwise (low arithmetic intensity) / Reduce (reduction)**. Interaction: snap fingers on each correct callout to complete the family portrait, then vote on "which class accounts for the vast majority of FLOPs?" |
| 30–45 | **Memory Characteristics: Warehouse Lesson on Three Types of Cargo** | Metaphor + follow-up: **Weights = permanent residents** (read-only, heavily reused) / **Activations = express parcels** (consumed upon arrival) / **KV Cache = long-term tenants who keep multiplying** (linearly expanding with sequence length). Question chain: "By token 10,000 in inference, what exhausts memory? → Why didn't anyone warn you upfront?" (Introduces KV management as an architectural problem, planting seeds for PD disaggregation in Lecture 11 and Interconnect in Chapter 5) |

#### 3.2.2 Segment 2 (50–95'): Memory Access Characteristics and the CPU's Dilemma

| Time | Activity | Design Details |
|------|----------|----------------|
| 50–65 | **Memory Access Characteristics: "Damage Assessment" in Chapter 3 Terminology** | Evaluate each access pattern against caches: Weights = strong temporal locality (cache-friendly) / Activations = streaming spatial locality (prefetch-friendly) / **KV = poor locality (cache killer)**. Next, **live Roofline hand calculation** (in groups): compute arithmetic intensity (AI) for GEMM `[4096]³`, Add, and Softmax → vote on compute-bound vs. memory-bound → crystallize Client Requirement #1: **"Compute and bandwidth must independently feed two distinct classes of operators."** |
| 65–80 | **The CPU's Dilemma: Socratic Triple-Question Chain** (Core inquiry of this lecture) | ① "When a CPU runs GEMM, which hardware blocks are slacking off?" (Branch predictor, out-of-order window, large caches—name each one.) ② "Can we lay off the slackers?" (Yes—workloads are statically known.) ③ **"After laying them off, who does their job?"** (**Do not answer; write it in the corner of the board and announce it will be revealed in Lecture 11**—Cliffhanger ①). Transition naturally to the power wall and Amdahl's Law: single-core speedup is dead; parallelism is the only path forward |
| 80–95 | **CPU → GPU SIMT Evolution: Necessity Born of Accident** | First explain that GPUs were **born for graphics** (thousands of naturally parallel pixels—never originally designed for AI), then the AlexNet moment (2012, legacy baggage turned dividend). SIMT triad: lockstep warps / massive threads for latency hiding / branch divergence penalty. **Comparative anchor**: Chapter 2 O3 *eliminates* latency via ILP vs. GPU *tolerates* latency via TLP—two philosophies for the same problem |

#### 3.2.3 Segment 3 (100–135'): Debate Seminar—"Is SIMT the Final Programming Paradigm?"

| Time | Activity | Design Details |
|------|----------|----------------|
| 100–125 | 🗳️ **Structured Debate** (Lecture finale, activating the syllabus's core debate prompt) | **Motion**: "From CPU to GPU SIMT—is SIMT the endpoint of AI computing?"<br>**Pro Evidence Card**: 10-year CUDA ecosystem moat / only SIMT handles dynamic shapes and novel operators flexibly / one card serves graphics + AI + scientific computing.<br>**Con Evidence Card**: Roughly an order of magnitude worse energy efficiency / 90% of LLM workloads are static (the slackers are back) / the emergence of Tensor Cores means GPUs themselves are already "betraying" SIMT.<br>**Flow**: 5' team prep → 3' Pro opening → 3' Con opening → 5' open rebuttal → 3' student jury vote & commentary.<br>**Instructor Adjudication Framework** (key: provide a classification, not right/wrong): "The criterion is **workload determinism**—SIMT wins on flexibility for dynamic workloads; dedicated units win on efficiency for static workloads. So can we **have both**? Next lecture, let's see how Huawei engineers answered this debate." (**Cliffhanger ② → Lecture 10 SIMD/SIMT dual mode**) |
| 125–133 | **Overview of GPU Architectural Evolution** | Fermi → Volta (birth of Tensor Core) → Hopper, framed as "**the trilogy of GPUs growing dedicated units**"—providing empirical evidence for the debate's "betrayal" thesis and paving the way for the Da Vinci Cube: "The GPU's Tensor Core is the cousin of Da Vinci's Cube." |
| 133–135 | 🚪 **Action Exit** | After class, profile any model with PyTorch Profiler or `msprof` and submit **"My Client Requirements Checklist"** (Top-3 operators + bound type of each + one sentence you most want to tell chip architects)—**this checklist serves as the review material for the next lecture** |

**Takeaway Competencies**: Analyze any AI operator using locality and arithmetic intensity (AI); articulate the three major challenges LLMs pose to modern CPUs.
**Mapped Atomic Courses**: L1-01 (Operator Concepts), L1-02 excerpt (Heterogeneous Platforms), L2-05 excerpt (Motivation for Fusion).

---

### 3.3 Lecture 10: Act II · Design Review—How CANN/Da Vinci Delivers (CANN Primary 2, Core of the Chapter)

> **Classroom Roleplay**: Students = **Contractor Architects**; post the previous lecture's Client Requirements Checklist on the wall and respond item-by-item.
> **One-Sentence Summary**: Every single client requirement maps one-to-one to a hardware mechanism in Da Vinci—and whatever is missing in hardware lives in the CANN software stack.
> This is the most CANN-intensive lecture, yet every CANN appearance follows the rule: "pose the architectural problem first, then present the CANN response."

#### 3.3.1 Segment 1 (0–45'): Solution Overview + Dimension 1: Compute Units

| Time | Activity | Design Details |
|------|----------|----------------|
| 0–10 | 🪝 **Debate Callback + Die Photo "Spot the Difference"** | Opening line: "Last lecture a reviewer asked—can we have both? Here is Huawei's answer." Project the Da Vinci die photo and assign the task: **"Using Chapter 3 knowledge, find structures you recognize—raise your hand if you see a Cache? You can't! Raise your hand if you see a huge compute array?—That's half the answer."** |
| 10–25 | **Requirements-to-Solution Master Table** (Main roadmap of the lecture; display upfront and illuminate cell-by-cell) | Pin students' checklists from Lecture 9 onto the podium: **"The client signed off—today we verify line by line"**: 100× compute → tri-core heterogeneity / tiered memory → UB-L1-L0 / smart data movement → alignment-ND-NZ-NDDMA / developer usability → multi-level APIs. Return to illuminate each cell after covering its dimension |
| 25–45 | **Dimension 1: Tri-Core Heterogeneity = Mill Division of Labor** | Metaphor system: **Cube = Millstone** (16×16×16 MACs/cycle, grinding batches at once, dedicated to MatMul) / **Vector = Gang Saw** (one instruction slices an entire vector, Elementwise/Reduce) / **Scalar = Head Chef** (manages control flow and addresses only, stripping the Chapter 2 "scalar core" to the bone). **Interaction: Die-Area Economics Poll**—Out of 100 mm², what share goes to compute in CPU / GPU / NPU? (≈ 16% / 80% / 90%+, reveal chart). Takeaway quote: **"Specialization = trading silicon area spent on 'guessing' for silicon area spent on 'computing.'"** Resolve Cliffhanger ②: AIC (Cube array) + AIV (**SIMD/SIMT dual mode**) = the engineering answer to "having both"—addressing both sides of last lecture's debate |

#### 3.3.2 Segment 2 (50–95'): Dimension 2 (Memory) + Dimension 3 (Data Movement)

| Time | Activity | Design Details |
|------|----------|----------------|
| 50–75 | **Dimension 2: From Automatic to Manual Transmission** (Most effective metaphor of the chapter) | **CPU Cache = Automatic Transmission** (prefetching/replacement/coherence fully automatic—comfortable, but sluggish and fuel-hungry); **Da Vinci UB/L1/L0A·B·CA = Manual-Transmission Race Car** (the programmer shifts every gear manually—tiling / double buffering / reuse planning). Present the **Where-Did-the-Three-Mechanisms-Go Comparison Table** (the centerpiece table of the chapter): Hardware prefetching → Software tiling (`DataCopy`) / Hardware replacement → UB reuse planning / Hardware coherence → `asc_lock`·`asc_mem_bar` synchronization primitives—linking back to Lecture 9's criterion: **"When workloads are statically known, compile-time planning beats runtime guessing."** **CANN Integration**: `__gm__`/`__ubuf__` address-space qualifiers = **exposing the memory hierarchy directly in the ISA**; double-buffering pipeline = **elevating Chapter 2's pipeline overlap into a first-class programming model construct** (computing tile N while transferring tile N+1—pipeline stages shift from instructions to data tiles) |
| 75–95 | **Dimension 3: Data Movement—"Logistics Rules" for Alignment / Unaligned / ND-NZ / NDDMA** | Framed as courier logistics rules: **32B alignment = standard shipping pallets** (bulk loading is economical; unaligned = loose cargo, expensive); **ND/NZ Layout = zone-indexed warehouse racks** (contiguous within blocks, strided across blocks—the exact shape the Cube prefers); **NDDMA = veteran driver who knows the routes** (multi-dimensional transfer in a single instruction: sub-block extraction + padding + transpose). **Interaction: Think-Pair-Share**—"To fetch the middle row of an `[H, W]` image and pad 2 columns on both left and right, what work order do you issue to DMA?" (1' write solo → 2' pair check → cold call) |

#### 3.3.3 Segment 3 (100–135'): Dimension 4 (Programming Model) + Contractor Defense

| Time | Activity | Design Details |
|------|----------|----------------|
| 100–120 | **Dimension 4: Programming Model—The "Transmission Lineup" from Ascend C to PyPTO** | **Multi-level APIs = the same chassis paired with different transmissions**: C API = manual race car (close to instructions, max performance; the tiling code from Segment 2) / Tensor API = automatic transmission (layout algebra, operator overloading, `dst = src0 + src1`) / PyPTO & framework layer = autonomous driving (`torch_npu` switches backends in one line). **Interaction: Side-by-side display of three implementations of the same GELU (read-only, no coding)**—students vote on "which car do you want to drive?" and instructor reviews scenario fit. Closing insight: **"The depth of the software stack determines hardware usability—this is the architectural raison d'être of CANN."** |
| 120–130 | 🗳️ **Contractor Defense: One-Minute Paper Acceptance** | Fill out a table: "Client Requirement (from your Lecture 9 sheet) → My Solution (one item per dimension) → Biggest Remaining Question (for Lecture 11)"—collect and post on the wall beside Lecture 9's requirements list to form a **"Contract Comparison Wall"** |
| 130–135 | 🚪 **Action Exit + Foreshadowing** | After class, read Chapter 1 of the CANN Architecture Whitepaper. Teaser: "We have the blueprint—but when the car is assembled and falls short of rated performance, whom do you call? Next lecture, you become performance doctors." |

**Takeaway Competencies**: Sketch the four-dimensional Da Vinci architecture diagram (compute / memory / data movement / programming); explain where the three cache mechanisms go and the rationale for shifting control to software.
**Mapped Atomic Courses**: L4-01 (Accelerator Chip Architecture), L4-03 (Tiling Fundamentals), L4-11 excerpt (SIMD/SIMT), L4-08 excerpt (PyPTO), L2-04 excerpt (Graph Compiler), L2-05 excerpt (Fusion).

---

### 3.4 Lecture 11: Act III · Acceptance & Tuning Review—Optimization Methodology and Return to Architecture (CANN Primary 3)

> **Classroom Roleplay**: Students = **Performance Doctors** (clinical case diagnosis pedagogy); resolve both cliffhangers, return the entire chapter to computer architecture, and wrap up with supernodes to bridge into Chapter 5 (Interconnect).
> **Industry Benchmarks**: MIT 6.5940 (four-dimensional optimization decomposition), UIUC ECE408 (optimization checklist methodology).

#### 3.4.1 Segment 1 (0–45'): Cliffhanger Resolution + Optimization Methodology Overview

| Time | Activity | Design Details |
|------|----------|----------------|
| 0–10 | 🪝 **Cognitive Conflict Opening** (Resolving chapter-wide cliffhangers) | "The same GELU: 3 ms vs. 0.3 ms—who stole that 10× factor?" First resolve the cliffhangers: **Cliffhanger ① revealed** ("After laying off the idle blocks, who does their job?" = Da Vinci's answer: Scalar head chef + software stack GE/compiler taking over scheduling) → **Cliffhanger ② revealed** (SIMT is not the endpoint = Da Vinci's SIMD/SIMT dual-mode engineering verdict) |
| 10–25 | **Optimization Methodology Overview: Measure First, Operate Second** | Three clinical questions: "Where is it slow? (`msprof` profiling: transfer/compute/sync breakdown) → Why is it slow? (map to Roofline) → What is the prescription? (four-dimensional optimization)." Show dual-version GELU profiling data (8 lines of Tensor API matching 20 lines of C API in performance—closing the loop on Lecture 10's "which car to drive" vote) |
| 25–45 | **Dimension 1: Data & Task Scheduling Optimization** | Framed as **shift scheduling**: How large should tiling blocks be? (Trade-off between UB capacity and reuse count—calculate total data movement by hand in class) / How to partition across cores? (`block_idx` partitioning and load balancing) / PD disaggregation (callback to Lecture 9's "KV long-term tenants": Prefill = bulk check-in, Decode = room-by-room service—**second echo of "two faces of the same workload"**). **Interaction: Group scheduling for `[8192, 4096]` GEMM** (assuming 256 KB UB, compute tile count and data movement volume) |

#### 3.4.2 Segment 2 (50–95'): Dimensions 2/3/4 Optimization + Clinical Case Diagnosis

| Time | Activity | Design Details |
|------|----------|----------------|
| 50–65 | **Dimension 2: Pipeline Parallelism Optimization** | Callback to Lecture 10 double buffering: **triple pipeline** (overlapping MTE data transfer / Cube·Vector compute / output write-back); communication-computation overlap (cluster-level preview). Framing: "The essence of pipelining is keeping every unit busy at all times—from Chapter 2's 5-stage pipeline to today, the same idea makes its third appearance." |
| 65–80 | **Dimension 3: Memory Access Optimization** | Prescription checklist: fuse whenever possible (GE auto-fusion vs. hand-written) / align whenever possible (32B) / use ND-NZ so DMA knows the route / KV pooling and reuse—every prescription links back to Lecture 10's "logistics rules," letting students realize that **"the data-movement rules learned in Lecture 10 are today's medicine."** |
| 80–95 | **Dimension 4: Compute Optimization + 🗳️ Clinical Case Diagnosis** (Lecture finale interaction) | Three compute tiers: scalar optimization (loop unrolling / address registers) / **Reg vector optimization** (VL = 256B, 64 floats at once—"bundling 64 parcels into one truck") / matrix computation (Cube tiling). **Clinical Case Diagnosis**: Distribute 3 "patient charts" (profiling reports: ① Compute only 15% [bandwidth wall]; ② Missing double buffering [pipeline stalls]; ③ Low occupancy [tiles too small]) → teams spend 5 minutes drafting "diagnosis + prescription" → reveal answers live—every prescription comes straight from this lecture's four-dimensional checklist |

#### 3.4.3 Segment 3 (100–135'): Single-Chip Limits, Supernodes, and Return to Architecture

| Time | Activity | Design Details |
|------|----------|----------------|
| 100–118 | **Single-Chip Limits and the Inevitability of Multi-Chip Scaling—Supernodes** | Data-movement energy wall (energy to read 1B: Register ≈ 1 → UB ≈ 10 → HBM ≈ 100+ → **Off-chip ≈ 1000+**); 175B parameters cannot fit into any single chip's GM → **the hierarchy must extend across chips**. **Supernode (Scale-up)**: HCCS inter-chip interconnect (comparable to NVLink) turns "peer chip GM" into Tier N+1 of the memory hierarchy—**scaling the AMAT equation**. Model partitioning (TP/PP/DP) = **tiling reappearing at a larger scale** (scaling "tiling into UB blocks" up to "sharding across devices"). Ring AllReduce (communication volume `2(N-1)/N`) and HCCL = **software evidence of tiling expanding from intra-chip (Lecture 10) to inter-chip**; communication-computation overlap = double buffering reappearing at cluster scale (Chapter 2's pipelining concept makes its third appearance: instruction-level → tile-level → cluster-level) |
| 118–128 | 🗳️ **One-Minute Paper (Final Design Checklist)** | "Design a chip + software stack for Transformer inference: one item per dimension + which bottleneck worries you most?"—collect and post alongside the Lecture 9/10 walls to complete the **Three-Act Archive** (Requirements → Solution → Tuning) |
| 128–135 | **Closing Quote + Return to Computer Architecture** | Recap the chapter knowledge map: Workload Profile (Lecture 9) → Architectural Response (Lecture 10) → Optimization Return (Lecture 11)—**"An architect = a workload analyst + a trade-off designer."** Closing quote: **"The evolution of computer architecture is the continuous restructuring of the memory hierarchy: AI shifts management authority to software (CANN) and extends the hierarchy beyond a single chip (supernodes/interconnects)—in the next chapter, we study the newest tier of the pyramid."** (Bridges into Chapter 5: Interconnect) |

**Takeaway Competencies**: Diagnose slow operators using the four-dimensional optimization checklist; translate "supernode" into "cross-chip extension of the memory hierarchy."
**Mapped Atomic Courses**: L1-07 (Profiling & Bottleneck Localization), L4-05 excerpt (Matmul Tiling), L4-10 excerpt (Extreme Performance Optimization), L3-01 (Collective Communication Fundamentals), L3-07 excerpt (Large-Scale Communication Optimization), L1-15 excerpt (PD Disaggregation / KV Pooling).

**Three-Act Panorama & CANN Content Integration Inventory** (indexed by computer architecture concepts; CANN accounts for ~30% of class time—always appearing as "software-side evidence of architectural decisions"):

| Act | Architecture Concept (Chapters 1–3) | CANN Counterpart | Location | Depth |
|-----|-------------------------------------|------------------|----------|-------|
| Act I | Locality / Roofline | `msprof` profiling (operator breakdown / auto-fusion evidence) | Lecture 9 Seg 2 / Exit | Demo |
| Act I | Latency tolerance vs. elimination | (Background for SIMT debate, no CANN) | Lecture 9 Seg 2/3 | — |
| Act II | Functional units / die-area trade-offs | Cube/Vector/Scalar tri-core + SIMD/SIMT dual mode | Lecture 10 Seg 1 | Deep dive |
| Act II | Memory hierarchy / prefetch / replacement / coherence | Tiling / `DataCopy` / UB reuse / `asc_lock`·`asc_mem_bar`; `__gm__`/`__ubuf__` qualifiers | Lecture 10 Seg 2 | Table + code walkthrough |
| Act II | Pipeline overlap | Double-buffering pipeline | Lecture 10 Seg 2 | Code walkthrough |
| Act II | DMA | NDDMA / ND-NZ layout / alignment | Lecture 10 Seg 2 | Logistics metaphor |
| Act II | Abstraction layers and overhead | Multi-level APIs (C API → Tensor API → PyPTO/Framework) | Lecture 10 Seg 3 | 3-way side-by-side |
| Act III | Profiling methodology | `msprof` diagnostic questions (where / why / prescription) | Lecture 11 Seg 1 | Methodology |
| Act III | Tiling / locality | Tiling scheduling + fusion + alignment + KV pooling | Lecture 11 Seg 1/2 | Prescription list |
| Act III | Pipelining (third appearance) | Triple pipeline / communication-computation overlap | Lecture 11 Seg 2 | Synthesis |
| Act III | AMAT scale extension | Supernode HCCS / HCCL / AllReduce / model partitioning | Lecture 11 Seg 3 | Deep dive + bridge to Ch. 5 |

### 3.5 Lightweight CANN Integration Points in Remaining Lectures (◐/○)

| Lecture | Integration Point | Approach |
|---------|-------------------|----------|
| 1 | Add TOPS·W⁻¹ to performance metrics; use NPU data in Amdahl's Law examples | ○ Mention |
| 3 | Hardware multithreading (SMT) vs. NPU inter-core pipelining (AIC/AIV collaboration) | ○ Mention |
| 4 | "Why NPUs do not need out-of-order execution or branch prediction"—static graphs + explicit scheduling eliminate uncertainty (echoing Scalar trimming in Lecture 10) | ○ Mention |
| 6 | Hardware prefetching (CPU implicit) vs. Ascend C tiling (software explicit)—two industrial answers to the same problem (formal foreshadowing for Lecture 10 Seg 2's "Where-Did-the-Three-Mechanisms-Go" table) | ◐ Comparison |
| 12 | Interconnect case studies: HCCS (inter-chip) / RoCE (inter-node) placed on the NoC/CXL/RDMA spectrum; expand HCCL collective communication (harvesting the framework laid in Lecture 11 Seg 3 on supernodes / cross-chip memory hierarchy) | ◐ Comparison |
| 13 | Course wrap-up review: how Cache/VM/pipelining concepts from this course map onto the Da Vinci architecture (echoing the three primary lectures) | ○ Wrap-up |

### 3.6 Assessment Integration (Computer Architecture)

| Question Type | Example | Tested Concept |
|---------------|---------|----------------|
| Conceptual Differentiation | Fundamental differences among SIMT, SIMD, and Da Vinci Cube array execution models; suitable workloads for "automatic transmission (CPU Cache) vs. manual transmission (Da Vinci tiling)" | Execution model taxonomy / management authority spectrum |
| Quantitative Calculation | ① Compute AI from given operator FLOPs/Bytes and determine bound type; ② Amdahl's Law + NPU speedup; ③ UB reuse count and data-movement volume under tiling (same type as Lecture 11 Seg 1 "scheduling"); ④ Ring AllReduce communication volume | Roofline / Amdahl / data movement / cluster communication |
| Code Analysis (Read-Only) | Given an Ascend C tiling snippet, annotate: memory tiers traversed / hardware unit driven by each statement / where double buffering occurs | Hardware-software co-design (three mechanisms) |
| **Clinical Case Diagnosis** (New, aligned with Lecture 11) | Given a profiling report (choose one: 15% compute share / pipeline stalls / low occupancy), answer in three parts: "Diagnosis → Prescription → Expected Gain" | Four-dimensional optimization methodology |
| Comparative Essay | "GPU's implicit hardware management and NPU's explicit software management represent two philosophies of memory hierarchy"—discuss applicable workloads using Cache chapter principles | Memory hierarchy management authority spectrum (chapter core) |
| Comprehensive Essay (Capstone Question) | "Single-chip limits and supernodes: multi-chip interconnect as a cross-chip extension of the memory hierarchy—using AMAT and the Three-Act framework, trace an operator's deployment end-to-end from requirements → design → optimization" | **Direct test of "Start from Architecture, Return to Architecture" (full Three-Act workflow)** |

> Total CANN share ≈ 30%—consistently positioned as "software-side evidence of architectural decisions": every CANN appearance begins with an architectural problem followed by the CANN response, preventing the course from drifting into a software tutorial.
> **Interactive Assessment Linkage**: Deliverables from the three lectures (Client Requirements Checklist → Contractor Defense Table → Final Design Checklist) form a "Contract Comparison Wall" that can serve as coursework participation credit (benchmarking ECE408's assignment chain).

---

## 4. Other Traditional Academic Courses Catalog & Syllabi (By Discipline; Baseline Requirement ③ from `ref`: List All University Courses & Syllabi)

> Based on each discipline in Chapter 3 of the Competitive Analysis Report (3.1, 3.3–3.11) and standard university syllabi, this section catalogs traditional university courses suitable for CANN integration along with **representative course syllabi** (traditional content + CANN integration points), noting the integration mode (M1–M5) and mapped atomic courses. Syllabi represent **typical templates** (institutions vary and instructors may tailor as needed).

### 4.1 Computer Science · Parallel and Heterogeneous Computing (Counterpart to CUDA's "Home Discipline")

#### 4.1.1 *Parallel Programming* / *GPU Programming* (Senior Undergraduate / Graduate, 32–48 Credit Hours, M1 Full-Course Replacement)

> Benchmarking UIUC ECE408 / CMU 15-418 / Stanford CS149 (Competitive Analysis Report Section 3.1); Ascend pathway = **"Ascend Edition of the ECE408 Core Course"** or **"Fourth Platform in a Multi-Platform Course."**

**Traditional (CUDA Edition) Syllabus:**

| Lecture | Module | Credit Hours | Traditional Topics |
|---------|--------|--------------|--------------------|
| 1–2 | Parallelism Foundations | 4 | Parallelism/locality/dependencies, Amdahl's Law, parallel hardware taxonomy |
| 3–4 | Multi-Core Programming | 6 | pthreads/`std::thread`, locks and synchronization, cache coherence |
| 5 | SIMD/Vectorization | 3 | Vector instructions, ISPC, lane utilization |
| 6–9 | GPU Programming | 12 | CUDA programming model, warp/thread hierarchy, memory hierarchy, coalescing |
| 10–12 | Parallel Patterns | 9 | Reduction / scan / histogram / stencil / tiled GEMM |
| 13–14 | Performance & Project | 6 | Nsight profiling, multi-GPU, final optimization competition |
| 15–16 | Distributed (Optional) | 4 | MPI / clusters |

**CANN Integration Points:**

| Integration Slot | Integration Content | Mode | Mapped Atomic Course |
|------------------|---------------------|------|----------------------|
| Lectures 6–9 (GPU Programming) | **Full replacement or parallel track with Ascend C**: kernel/thread model → kernel/tiling model, memory hierarchy → UB/L1/L0, coalescing → tiled data movement | M1 (Ascend core course) | L4-02/03/04 |
| Lectures 10–12 (Parallel Patterns) | Identical problems implemented in Ascend C: reduction / histogram / GEMM (reusing Matmul cases directly) | M1 | L4-04/05 |
| Lectures 13–14 (Performance) | `msprof` profiling benchmarking Nsight; final competition problems = CANNJudge online judge | M1 + competition integration | L4-07, L4-15 |
| Multi-Platform Course (15-418 style) | Add a **"Fourth Platform" Ascend C assignment** (particle simulation / reduction) after the pthreads/ISPC/CUDA assignment sequence | M1 lightweight | L4-02/03 |

#### 4.1.2 *Deep Learning Systems* (Senior Undergraduate / Graduate, 32–40 Credit Hours, M1 Variant · Emerging Track)

> Benchmarking CMU 10-414/714 (Competitive Analysis Report Section 3.5, Systems Layer); AI systems courses are rapidly emerging domestically with **an open competitive landscape—prioritize early positioning**.

**Traditional (GPU Edition) Syllabus:**

| Lecture | Module | Credit Hours | Traditional Topics |
|---------|--------|--------------|--------------------|
| 1 | DL Systems Overview | 2 | Framework layering, operator graphs, execution models |
| 2–3 | `ndarray` Tensor Library | 6 | Memory layout, broadcasting, views (CPU backend) |
| 4–5 | Automatic Differentiation | 6 | Computation graphs, backpropagation implementation |
| 6 | Modules & Optimizers | 4 | Neural network abstractions, initialization, optimizers |
| **7–8** | **GPU Programming & Backend** | **8** | **CUDA programming model, coalesced memory access, tiling, hand-written operators** |
| 9 | GPU Operator Optimization | 4 | Numerically stable Softmax, fusion, tiling |
| 10 | Operator Fusion & Scheduling | 4 | Fusion gains, execution scheduling |
| 11 | Transformer Operators | 4 | Attention operator implementation and optimization |

**CANN Integration Points:**

| Integration Slot | Integration Content | Mode | Mapped Atomic Course |
|------------------|---------------------|------|----------------------|
| Lectures 7–8 (GPU Backend) | **Parallel "NPU Backend"**: hand-write `ndarray` operators in Ascend C (Add/ReLU/Softmax/GEMM), or full-segment replacement | M1 variant | L4-02~04, L4-08 |
| Lectures 9–10 | `torch_npu` custom operator integration + CANN auto-fusion contrasted with hand-written fusion | M2 | L2-08, L2-05 |
| Lecture 11 | Ascend implementation of Attention operators (FlashAttention-style fused operators) | Capstone project | L4-14 |

### 4.2 Computer Science · Digital Image Processing & Computer Vision (M3 Lab Replacement)

#### 4.2.1 *Digital Image Processing* (Senior Undergraduate, 32–48 Credit Hours)

**Traditional Syllabus:**

| Chapter | Topic | Traditional Content |
|---------|-------|---------------------|
| 1–2 | Foundations | Sampling & quantization, histograms, intensity transformations |
| 3 | Spatial Filtering | Convolution/correlation, smoothing/sharpening, median filtering |
| 4 | Frequency Domain Processing | DFT/FFT, frequency-domain filtering, fast convolution |
| 5–6 | Restoration & Enhancement | Noise models, degradation recovery, morphological processing |
| 7–8 | Segmentation & Features | Edge detection, thresholding/region segmentation, feature extraction |
| 9 | Capstone Project | Filter/detector implementation (typically MATLAB/C) |

**CANN Integration Points:**

| Integration Slot | Integration Content | Mode | Mapped Atomic Course |
|------------------|---------------------|------|----------------------|
| Chapter 3 Lab | **Image Operator Lab Replacement Pack**: Ascend C vector operator implementations of convolution / median filter / histogram equalization; empirical CPU vs. NPU speedup comparison | M3 (swap the silicon, keep the course) | L4-03 |
| Chapter 9 Capstone | Optional bonus track: real-time GPU/NPU filter (30 fps video stream) | M3 | L4-04/05 |

#### 4.2.2 *Computer Vision* (Senior Undergraduate / Graduate, 32–48 Credit Hours)

**Traditional Syllabus:** Features (SIFT/ORB) → Geometry (epipolar/homography) → Detection (CNN detectors) → Segmentation → Recognition → Video/Tracking → Capstone Project.

**CANN Integration Points:** Default to `torch_npu` training and MindIE inference for CNN detection/segmentation labs (M4); optional NPU deployment track in the project module (L1-04, L2-10).

### 4.3 Computer Science · Machine Learning & Deep Learning (M4 Tool Transparency + M2 Principles)

#### 4.3.1 *Machine Learning* (Undergraduate, 32–48 Credit Hours)

**Traditional Syllabus:**

| Chapter | Topic | Traditional Content |
|---------|-------|---------------------|
| 1–2 | Foundations | Linear regression/classification, regularization, model selection |
| 3–4 | Classical Methods | SVM, decision trees / ensembles (XGBoost) |
| 5–6 | Unsupervised Learning | Clustering, dimensionality reduction |
| 7–8 | Neural Networks | MLP, backpropagation, training techniques |
| 9 | Practice | Feature engineering, Kaggle-style projects |

**CANN Integration Points:** ① Use `torch_npu` for Chapters 7–8 labs (M4, L1-05); ② Optional "NPU-accelerated data pipeline" in Chapter 9 projects (benchmarking RAPIDS, L1-14).

#### 4.3.2 *Deep Learning* (Senior Undergraduate / Graduate, 32–48 Credit Hours)

**Traditional Syllabus:** MLP/Backpropagation → CNN → RNN/LSTM → Attention/Transformer → Generative Models (GAN/Diffusion) → Training Engineering (optimization/regularization/distributed) → Capstone Project.

**CANN Integration Points:**

| Integration Slot | Integration Content | Mode | Mapped Atomic Course |
|------------------|---------------------|------|----------------------|
| All Course Labs | Default `torch_npu` training + ModelArts / Ascend Cloud environment | M4 | L1-05 |
| Training Engineering Chapter | Add 1–2 lectures on "Ascend Training Performance": profiling localization, fused operator gains (benchmarking industry GPU performance lectures) | M2 | L1-07/08, L1-16 |
| Capstone Project | LLM fine-tuning/inference projects running on Ascend (reusing SFT pipelines) | M4 → Project | L1-09, L1-15 |

### 4.4 Computer Science · Compiler Principles (M2 Module Injection: Real-World IR Case Study)

#### 4.4.1 *Compiler Principles* (Core Undergraduate, 48–64 Credit Hours)

**Traditional Syllabus:**

| Chapter | Topic | Traditional Content |
|---------|-------|---------------------|
| 1 | Overview | Compiler architecture, compilation phases |
| 2–3 | Lexical / Syntax Analysis | Regular expressions/automata, CFG/LL/LR parsing |
| 4 | Semantic Analysis | Attribute grammars, type checking |
| 5–6 | Intermediate Representation & Optimization | IR design (SSA), dataflow analysis, classical optimizations |
| 7–8 | Code Generation | Instruction selection, register allocation, peephole optimization |
| Lab | Toy Compiler | Typically lowers to IR or simple target code |

**CANN Integration Points:**

| Integration Slot | Integration Content | Mode | Mapped Atomic Course |
|------------------|---------------------|------|----------------------|
| Chapter 5 (IR) | **CANN Graph Compiler Case Study**: PyTorch graph → Ascend IR → tiling generation → scheduling—"inspect IR with one command" (benchmarking PTX/SASS teaching aids) | M2 case card | L2-02/04 |
| Chapter 7 (Code Generation) | Automatic tiling generation for Ascend operators as a "target-dependent optimization" case study | M2 | L2-04, L4-13 |

### 4.5 Computer Science · Operating Systems (M2 Case-Study Level, Lightest Integration)

#### 4.5.1 *Operating Systems* (Core Undergraduate, 48–64 Credit Hours)

**Traditional Syllabus:** Processes & Threads (scheduling/synchronization/deadlock) → Memory Management (paging/virtual memory/replacement) → File Systems → I/O & Device Drivers → (Labs: xv6 / instructional OS).

**CANN Integration Points:**

| Integration Slot | Integration Content | Mode | Mapped Atomic Course |
|------------------|---------------------|------|----------------------|
| Memory Management Chapter | Ascend Host-Device unified/shared memory management as a "modern heterogeneous virtual memory" case study (benchmarking CUDA UM) | M2 card | L1-02 excerpt |
| Device Drivers Chapter | NPU driver stack (device registration/context/memory mapping) as a contemporary "character device driver" case study | M2 card | L1-02 excerpt |

### 4.6 Computer Science · Computer Graphics (M2 Narrative Injection; Direct Entry Not Recommended)

#### 4.6.1 *Computer Graphics* (Undergraduate, 32–48 Credit Hours)

**Traditional Syllabus:** Rasterization pipeline → Transformations & projections → Lighting & shading → Texturing → Geometry (curves/surfaces/meshes) → Ray tracing → (Real-time rendering project).

**CANN Integration Points:** Add a single sentence in the "Rendering Hardware / GPGPU History" section noting that "the general-purpose computing branch of GPUs evolved into AI accelerators (the NPU lineage)" (○ narrative injection, mirroring the "historical evolution narrative" in Competitive Analysis Report Section 3.3). **Graphics is not an Ascend focus area—do not add labs or capstone projects.**

### 4.7 Electrical & Computer Engineering · Embedded Systems & Robotics (M3/M4 Platformization)

#### 4.7.1 *Embedded Systems* (Undergraduate, 32–48 Credit Hours)

**Traditional Syllabus:** Embedded overview/constraints → MCU architecture & peripherals (GPIO/interrupts/timers) → RTOS task scheduling → Communication interfaces (UART/I2C/SPI) → Sensor drivers → Capstone project (smart car, etc.).

**CANN Integration Points:**

| Integration Slot | Integration Content | Mode | Mapped Atomic Course |
|------------------|---------------------|------|----------------------|
| End of Course / Project | **Atlas 200 Dev Board Edge Inference Module**: Camera → detection model → control (benchmarking Jetson's role in such courses) | M3/M4 | L1-04, L1-19 |
| RTOS / Interface Chapter | Brief one-sentence mention of edge-cloud collaborative inference (edge-cloud task partitioning) | ○ | L2-11 excerpt |

#### 4.7.2 *Robotics* (Undergraduate / Graduate, 32–48 Credit Hours)

**Traditional Syllabus:** Kinematics/Dynamics → Sensing & state estimation → Localization & mapping (SLAM) → Path planning → Control → Capstone project.

**CANN Integration Points:** Run the visual perception module using VLM/detection models on Atlas edge devices (L1-12, L1-20); leave planning and control untouched with traditional content (M3 selective segment replacement).

### 4.8 Mathematics & Applied Mathematics · Numerical Analysis / Scientific Computing (M2/M3 Algorithm Refactoring)

#### 4.8.1 *Numerical Analysis* / *Numerical Linear Algebra* (Undergraduate Math / Engineering, 32–48 Credit Hours)

**Traditional Syllabus:**

| Chapter | Topic | Traditional Content |
|---------|-------|---------------------|
| 1 | Error Theory | Floating-point rounding, error propagation, numerical stability |
| 2 | Linear Systems | Direct methods (LU/Cholesky), iterative methods, **blocked algorithms** |
| 3 | Least Squares | QR, normal equations, condition numbers |
| 4 | Eigenvalues | Power method / QR algorithm |
| 5 | Interpolation & Approximation | Polynomial interpolation, splines, least-squares approximation |
| 6 | Numerical Integration/Differentiation | Newton-Cotes, Gaussian quadrature |
| 7 | Ordinary Differential Equations | Euler/Runge-Kutta methods, stability |

**CANN Integration Points:**

| Integration Slot | Integration Content | Mode | Mapped Atomic Course |
|------------------|---------------------|------|----------------------|
| Chapter 1 (Errors) | AI low-precision formats (FP16/BF16) and numerical stability of mixed precision—modern extension of rounding error theory | M2 subsection | L4-01 excerpt |
| Chapter 2 (Blocked Algorithms) | **Tiled GEMM as the quintessential "blocking" case study** (echoing blocked LU): calculating data-movement volume under UB tile reuse | M2/M3 | L4-05 |
| Numerical Lab | "Library vs. Hand-Written" comparative lab: Aclnn GEMM vs. hand-written Ascend C (benchmarking cuBLAS) | M3 | L3-10, L4-05 |

### 4.9 Computational Science & Engineering · Physics / Chemistry / Biology / Engineering Simulation (M4 Application Plug-Ins)

#### 4.9.1 *Computational Physics* / *Computational Chemistry* / *Bioinformatics* / *Computational Fluid Dynamics* (Graduate / Senior Undergraduate)

**Traditional Syllabus (using Computational Physics as an example):** Numerical foundations → Molecular dynamics (N-body / force fields) → Monte Carlo → Partial differential equations (lattice / finite difference) → Domain capstone project.

**CANN Integration Points:**

| Integration Slot | Integration Content | Mode | Mapped Atomic Course |
|------------------|---------------------|------|----------------------|
| End of Course (2 credit hours) | "Accelerate Your Simulation with NPU" special seminar + reference plug-in pack (Ascend C versions of N-body/MD/lattice solvers, benchmarking the CUDA SDK's "ready-to-modify" sample library) | M4 plug-in | L4-03/04 |
| Project | Optional NPU acceleration bonus track for student-selected research topics | M4 | L4-06 (Fusion Optimization) |

> Isomorphic across sibling disciplines: Bioinformatics (GPU → NPU acceleration for sequence alignment, L4-03), CFD/FEA (sparse solver acceleration, L4-04/L3-08).

### 4.10 Data Science (M3 Ecosystem Migration)

#### 4.10.1 *Introduction to Data Science* / *Data Analysis and Visualization* (Undergraduate, 32–48 Credit Hours)

**Traditional Syllabus:** Data science workflow → Python data stack (NumPy/pandas) → Cleaning & ETL → Statistics & exploratory analysis → Machine learning basics (`sklearn`) → Visualization → End-to-end project.

**CANN Integration Points:**

| Integration Slot | Integration Content | Mode | Mapped Atomic Course |
|------------------|---------------------|------|----------------------|
| pandas / ETL Lab | **"Change One `import`" Acceleration Experience**: pandas → NPU-accelerated DataFrame (benchmarking cuDF's zero-cost migration strategy), empirically measuring speedup | M3 | L1-14, L3-09 |
| Machine Learning Chapter | NPU-accelerated `sklearn`-style workflows (benchmarking cuML) | M3 | L3-09 |
| End-to-End Project | Optional full-NPU data pipeline | Project | L1-14 |

### 4.11 High-Performance Computing (M2 Module Injection)

#### 4.11.1 *High-Performance Computing* / *Introduction to Parallel Computing* (Undergraduate / Graduate, 32–48 Credit Hours)

**Traditional Syllabus:** Parallel architectures → Parallel programming models (OpenMP/MPI) → Performance modeling (Roofline) → Load balancing → Clusters & job scheduling → Application parallelization project.

**CANN Integration Points:**

| Integration Slot | Integration Content | Mode | Mapped Atomic Course |
|------------------|---------------------|------|----------------------|
| Programming Models Chapter | **"Ascend Unit for HPC Courses" (4–6 credit hours)**: End-to-end Ascend C operator workflow + HCCL collective communication (benchmarking CUDA's module slot in CS267/CSE6220) | M2 | L4-04, L3-01/03 |
| Application Project | Ascend acceleration option for students' research applications (PDE / graph / simulation) | M4 | L3-07, L4-06 |

### 4.12 Cross-Disciplinary Coverage Summary (Integration Modes at a Glance)

| # | Discipline | Course | Mode | Primary Deliverable | Priority |
|---|------------|--------|------|---------------------|----------|
| 1 | Parallel & Heterogeneous Computing | Parallel Programming / GPU Programming | **M1** | Ascend core course (benchmarking ECE408) + 4th-platform lab pack | P1 |
| 2 | Parallel & Heterogeneous Computing | Deep Learning Systems | **M1 Variant** | NPU backend module pack (benchmarking CMU 10-414) | **P0 (Emerging Track)** |
| 3 | Image Processing / CV | Digital Image Processing | M3 | Image operator lab replacement pack | P1 |
| 4 | Image Processing / CV | Computer Vision | M4 | Default `torch_npu` environment | P2 |
| 5 | ML / DL | Machine Learning / Deep Learning | M4+M2 | Default environment + performance lectures | P2 |
| 6 | Compilers | Compiler Principles | M2 | Graph compiler IR case card | P2 |
| 7 | Operating Systems | Operating Systems | M2 | Device driver / memory case cards | P3 |
| 8 | Computer Graphics | Computer Graphics | (Narrative ○) | One-sentence narrative (no investment) | P3 |
| 9 | Embedded / Robotics | Embedded Systems / Robotics | M3/M4 | Atlas dev board course pack | P2 |
| 10 | Numerical Analysis | Numerical Analysis / Numerical Linear Algebra | M2/M3 | Tiled GEMM subsection + comparative lab | P2 |
| 11 | Computational Science | Computational Physics/Chemistry/Bioinformatics/CFD | M4 | Domain plug-in pack (seminar + reference implementations) | P2 |
| 12 | Data Science | Introduction to Data Science | M3 | "Change One `import`" experience pack | P2 |
| 13 | High-Performance Computing | HPC / Introduction to Parallel Computing | M2 | Ascend module (operators + communication) | P2 |
| — | Computer Organization / Architecture | See Sections 2 & 3 | M2/M5 | Three primary lectures + Computer Organization module pack | **P0** |

---

## 5. Relationship to Other Documents in the Curriculum System

| Relationship | Description |
|--------------|-------------|
| ↔ `ref/traditional_courses.md` | Full implementation of Primary Courses 1.1 and 1.2 (including real scheduling constraints); Baseline Requirement ③ ("list all university courses and syllabi") is fulfilled by the 12-discipline course catalog in Section 4 |
| ↔ Competitive Analysis Report | The integration mode framework (M1–M5), per-discipline integration logic (Chapter 3), and Computer Organization traditional syllabus vs. CUDA incremental comparison (Section 3.2.10) all originate from *Competitive Analysis Report on CUDA Integration into Traditional University Courses*; this document is its **actionable implementation**. The "memory hierarchy throughline" in Lectures 9–11 (start from architecture, return to architecture) draws on the four integration techniques in Section 3.2.7 of the report (primarily comparative anchoring and conceptual transfer) |
| ↔ Atomic Courses (`01`) | Integration points in traditional courses map to the 60 atomic courses (V6, including industry-application courses such as L1-19/20 added per `ref`); excerpted materials are labeled "excerpt" to avoid wholesale transplantation |
| ↔ Systematic Courses (`02`) | Traditional courses serve as an "alternative entry pathway": students finishing Computer Architecture funnel into C2 (*Ascend Operator Development*); DL Systems modules (Section 4.1.2) directly reuse C5 materials; bootcamps serve the intensive-training pathway |
| ↔ Classic Textbooks (`03`) | Extended reading for Computer Architecture Lecture 10 = Textbook B1 Ch. 4–5; textbook for the Ascend edition of Parallel Programming (Section 4.1.1) = full Textbook B1 |
| ↔ New Courses | Part I of *AI Computing and Neural Network Computing Architecture Practice* (64h) shares materials with Lectures 9–11 (see `../03_new_courses/`); bootcamp operator slides are reused in Computer Organization labs (Section 2.3) |

---

## 6. Implementation Roadmap (By Priority)

1. **【P0】Three Primary Lectures for Computer Architecture** (Lectures 9/10/11, **Three-Act Structure**: Requirements Review → Design Review → Acceptance & Tuning Review): deliver three complete slide decks (135 min each) + interactive toolkit (**2 sets of debate evidence cards, 3 clinical case charts, and 3 templates: Client Requirements Checklist / Contractor Defense Table / Final Design Checklist**) + exam questions—`ref` already specifies real scheduling constraints and the full methodology for inquiry and seminars (Six Question-Guided Inquiry Techniques + Five Seminar Formats, see Section 3.2.0). Core anchor visuals = **"Where-Did-the-Three-Mechanisms-Go Table" and "Requirements-to-Solution Master Table"** (Lecture 10).
2. **【P0】"NPU Backend" Module Pack for Deep Learning Systems** (Section 4.1.2): benchmarking the middle segment of CMU 10-414—an emerging track with an open landscape, prioritized for early positioning.
3. **【P1】Ascend Edition Parallel Programming Core Course** (Section 4.1.1): full-semester curriculum benchmarking ECE408 + CANNJudge final competition (mirroring ECE408's optimization competition tradition).
4. **【P1】Single-Lecture "NPU Overview" for Computer Organization**: 2-credit-hour slide deck placed at Chapter 7, lowest adoption barrier, promoted alongside "101 Plan" textbooks.
5. **【P1】Image Processing Lab Replacement Pack** (Section 4.2.1): Ascend C reference implementations of convolution / histogram / median filtering (M3 swap the silicon, keep the course).
6. **【P2】Five "Card-Level / Plug-In-Level" Resource Packs**: Compiler IR case card (Section 4.4) + OS driver case card (Section 4.5) + Numerical tiled GEMM subsection (Section 4.8) + Computational Science plug-in pack (Section 4.9) + Data Science "Change One `import`" pack (Section 4.10).
7. **【P2】Embedded Atlas Dev Board Course Pack** (Section 4.7): benchmarking Jetson's "hardware-as-curriculum" pathway + competition tie-in.
8. **【P2】Ascend Unit for HPC Courses** (Section 4.11): standardized 4–6 credit-hour unit covering the end-to-end operator workflow + HCCL communication.
9. **【P3】Graphics Narrative Sentence + Default CV/DL Environments**: zero-cost awareness-building items.

## Further Learning Resources (`skill` 1.4)

| Resource | Link | Purpose |
|----------|------|---------|
| Ascend C API Implementation & Samples | <https://gitcode.com/cann/asc-devkit> | API source code, API usage examples, reference operator implementations |
| Ascend C Programming Guide | <https://asc.gitcode.com> | Programming model, API usage, and best practices |
| CANN Operator Domain Samples Repository | <https://gitcode.com/cann/cann-samples/tree/master/Samples/> | Domain-specific operator sample implementations (baselines / references) |
| CANN Learning Hub | <https://gitcode.com/cann/cann-learning-hub/> | Full-stack tutorials and Notebook exercises (platform for this course pack's hands-on assignments) |
| Textbook *Ascend C Heterogeneous Parallel Programming* | <https://gitcode.com/HIT1920/AscendCBook> | Textbook on heterogeneous parallel programming |
