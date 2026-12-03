# *Digital System Design* Course Syllabus

> This document is the **single-course implementation file** for *Digital System Design* (Traditional Courses Directory · Digital System Design); for the overall plan, see [README.md](./README.md) in this directory.
> **Course Positioning**: A DNN-acceleration-integrated edition of *Digital System Design* — Part 1 thoroughly explains DNN algorithms and quantization from a **hardware perspective** (every algorithm answers "what does it demand from hardware?"); Part 2 **realizes algorithmic gains on an NPU using Ascend C** (matrix programming → quantization acceleration → convolution and attention); Part 3 culminates in the `quant_matmul` capstone project. A **hardware–software co-design mindset** (algorithms select hardware; hardware informs algorithms) runs throughout the course.
> **Three-Part Structure**: Part 1: DNN Algorithm Fundamentals and Quantization (4 sessions × 3 class hours) → **Part 2: Accelerating Core DNN Computations with Ascend C (3 sessions × 3 class hours = 9 class hours)**: Tensor API matrix programming → quantization (including **in-depth NPU quantization and an `fp4` practical case study**, paving the way for the `quant_matmul` capstone) → convolution and attention (including **in-depth NPU convolution**) → Part 3: Practice and Advanced Extensions.
> **Course Articulation**: *Modern Computer Architecture* is recommended as a prior course (providing NPU architectural background), though this course is self-contained and closed-loop. Reference slides for Part 2 are the three slide decks in [05_npu_architecture](../00_atomic_courses/04_ops_programming/05_npu_architecture/) and the atomic course in [01_ascendc](../00_atomic_courses/04_ops_programming/01_ascendc/).

---

## 1. Basic Course Information

| Item | Content |
|------|---------|
| **Course Title** | Digital System Design (DNN Algorithms & Ascend Acceleration Integrated Edition) |
| **Course Type** | Traditional Course · Undergraduate Major Course |
| **Class Hours** | Follows the original course credit hours; **Part 1: 12 class hours (4 × 3 hours) + Part 2: 9 class hours (3 × 3 hours)**; Part 3: 6+ class hours recommended (including out-of-class practice) |
| **Target Audience** | Undergraduate students who have completed Digital Logic and Verilog HDL |
| **Prerequisites** | Digital logic (combinational / sequential circuits, FSM); C/C++ fundamentals (for Part 2 Ascend C programming); matrix multiplication |
| **Recommended Prior Course** | *Modern Computer Architecture* (provides macro-level background on DNN workloads and NPU architecture; not a strict dependency) |
| **Course Slides** | Parts 1 and 3 use existing course slides; Part 2 references the three slide decks in [05_npu_architecture](../00_atomic_courses/04_ops_programming/05_npu_architecture/) and the atomic course in [01_ascendc/a2a3](../00_atomic_courses/04_ops_programming/01_ascendc/a2a3/) (matrix / fused operator chapters) |
| **Practice Platform** | Existing course EDA environment (Verilog functional simulation, optional in Part 3); Part 2 guided practice uses `cann-learning-hub` online Notebooks (browser-ready); independent implementation and automated grading use CANNLab + CANNJudge (problem links to be added upon platform launch) |
| **Completion Criteria** | Three in-class deliverables (Tiling Ledger / Quantization Rehearsal Notes / Convolution Modification Lab Log) + **`quant_matmul` Capstone Project** (passing CANNJudge evaluation + microarchitectural profiling report) + Final Exam (including 5–10 points of comprehensive CANN questions) |

---

## 2. Course Objectives and Content Planning

### 2.1 Three-Dimensional Objectives

| Dimension | Achievement Requirements |
|-----------|--------------------------|
| **Knowledge Objectives** | ① Master foundational DNN architectures and computational characteristics (operator families, arithmetic intensity, compute-bound vs. memory-bound); ② Master the algorithmic details and distinct hardware demands of CNNs and Transformers; ③ Master DNN quantization principles (per-channel / MX scaling, QAT / PTQ) and model compression methods (pruning / distillation / hardware-aware optimization); ④ Master the Ascend C Tensor API matrix programming model and acceleration principles for convolution, attention, and quantization on NPUs |
| **Skill Objectives** | ① Quantitatively estimate DNN compute volume / memory traffic and quantization gains (Roofline intuition, bit-width dividends); ② Independently implement a matrix operator (GEMM) using the Tensor API and extend it to implement and modify convolution and quantized matrix multiplication; ③ Optimize operators via tiling, data layout, and fusion, and explain every performance change using profiling data and microarchitectural principles |
| **Literacy Objectives** | Establish an "Algorithm → Hardware" co-design mindset: algorithmic choices determine hardware efficiency, and hardware characteristics feed back into algorithmic design; cultivate a quantitative engineering habit of "calculate first, code second" |

### 2.2 Graduate Competency Profile

Upon completing this course, students will be able to:

- **Calculate accurately**: Given a DNN model, estimate its FLOPs, memory traffic, and INT8 quantization gains (Part 1 methodology);
- **Explain thoroughly**: Articulate the algorithmic principles of CNNs, Transformers, and quantization alongside their core demands on an NPU (local data reuse, global attention, scale-factor datapaths);
- **Implement independently**: Write GEMM from scratch using the Ascend C Tensor API, and extend it to convolution and quantized matrix multiplication (`quant_matmul`);
- **Optimize systematically**: Improve operator performance via tiling, layout transformation, and fusion, backing every step with profiling data and architectural reasoning;
- **Close the loop**: Connect algorithmic theory directly to capstone engineering delivery, supported by tangible artifacts at every stage.

### 2.3 Course Content Plan (Three Parts)

| Part | Class Hours | Content | Key Deliverables |
|------|-------------|---------|------------------|
| **Part 1: DNN Algorithm Fundamentals and Quantization** | 12 hours (4 × 3) | Session 1: DNN Base Architectures & Compute Characteristics → Session 2: CNN & Transformer Algorithmic Details → Session 3: DNN Quantization Principles → Session 4: DNN Model Compression & Hardware-Aware Optimization | Operator–Hardware Demand Mapping Table |
| **Part 2: Accelerating Core DNN Computations with Ascend C** | **9 hours (3 × 3)** | Session 5: **Tensor API Matrix Programming (In-Depth)** → Session 6: **Quantization Acceleration (In-Depth NPU Quantization + `fp4` Quantization Case Study, Paving the Way for `quant_matmul`)** → Session 7: **Convolution & Attention Acceleration (In-Depth NPU Convolution)** | Three in-class deliverables |
| **Part 3: Practice and Advanced Extensions** | 6+ hours recommended | **`quant_matmul` Capstone Project** (development → profiling → optional integration and optimization); Verilog auxiliary modeling (formative optional); advanced special topics | `quant_matmul` capstone deliverables |

---

## 3. Prerequisites

### 3.1 Knowledge Prerequisites (Mandatory)

| Category | Requirements |
|----------|--------------|
| Digital Systems Fundamentals | Combinational / sequential logic, Finite State Machines (FSM), datapath + controller design methodology |
| Programming Languages | C/C++ basics (pointers, structs, introductory templates — needed for Part 2 Ascend C programming); Verilog basics (needed for optional Part 3 modeling) |
| Mathematics | Matrix multiplication and blocking/tiling concepts; basic probability (distributions in quantization) |

### 3.2 Domain Prerequisites (None Mandatory)

- No prior AI background is required — Part 1 begins from DNN fundamentals;
- Students are encouraged to browse `quick_start/cann_basics` (`02_what_is_npu`, `03_what_is_cann`, ~30 minutes) in [cann-learning-hub Quick Start](https://gitcode.com/cann/cann-learning-hub/) before class to establish basic NPU/CANN vocabulary.

### 3.3 Environment Prerequisites

- Part 2 guided practice: Browser access to `cann-learning-hub` online Notebooks;
- **Part 2 independent implementation and `quant_matmul` capstone**: CANNLab cloud development environment (browser-based, recommended) or a local Ascend development environment with CANN 8.5.0+ deployed (Atlas A2/A3 series); grading hosted on CANNJudge (problem links to be added upon platform launch);
- Verilog auxiliary modeling (optional in Part 3): Existing course EDA environment.

---

## 4. Teaching Schedule

### Part 1: DNN Algorithm Fundamentals and Quantization (12 Class Hours · 4 Sessions, Hardware Perspective)

> Positioning of this part: **An algorithms module tailored for digital system design students** — every algorithmic topic lands on "what does it demand from hardware?"

#### Session 1: DNN Base Architectures and Computational Characteristics (3 Class Hours)

| Item | Content |
|------|---------|
| **Core Question** | What is a DNN computing, and why does it impose fundamentally new demands on hardware? |
| **Hour 1: From Neurons to Deep Networks** | Neurons and MLPs, activation functions, intuition behind backpropagation (without full derivations); computational differences between training and inference |
| **Hour 2: Operator Families and Compute Profiles** | Operator taxonomy (MatMul / Vector / Reduction / Elementwise); arithmetic intensity, compute-bound vs. memory-bound — Roofline intuition |
| **Hour 3: Dataflow and Reuse** | Data volume scales of weights / activations / gradients; batching and data reuse — foreshadowing NPU datapath design |
| **In-Class Activity & Deliverable** | Teams start an *Operator–Hardware Demand Mapping Table*: cumulative deliverable for Part 1 (expanded each session) |

#### Session 2: Algorithmic Details of CNNs and Transformers (3 Class Hours)

| Item | Content |
|------|---------|
| **Core Question** | What do the two generations of mainstream architectures each demand from hardware? |
| **Hour 1: CNN Details** | Convolution / pooling / BatchNorm, receptive fields and multi-layer stacking; `im2col`: how convolution transforms into GEMM |
| **Hour 2: Transformer Details** | QKV attention and multi-head mechanisms, residual connections and LayerNorm, KV Cache, MoE overview |
| **Hour 3: Computational Structure Comparison** | Local window reuse (CNN) vs. global attention (Transformer); compute vs. memory characteristics of Prefill and Decode phases — distinct core demands on an NPU |
| **In-Class Activity & Deliverable** | Expand the *Operator–Hardware Demand Mapping Table* (Convolution / Attention columns) |

#### Session 3: DNN Quantization Principles (3 Class Hours)

| Item | Content |
|------|---------|
| **Core Question** | When reducing bit width, how much accuracy is lost and how much hardware efficiency is gained? |
| **Hour 1: Number Representations and Fixed-Point Conversion** | FP32 / FP16 / BF16 / INT8 / FP8: trade-offs between dynamic range and precision; fixed-point intuition |
| **Hour 2: Quantization Methods** | Per-tensor / per-channel, symmetric / asymmetric quantization; calibration and quantization error, PTQ vs. QAT |
| **Hour 3: Scale Factors and Block Quantization** | MX block quantization (sharing a scale factor across every 32 elements) — foreshadowing Part 2 NPU MX matrix computation; circuit intuition for quantization gains: halving bit width ≈ reducing area and power to ~1/4 |
| **In-Class Activity & Deliverable** | Hand-calculate a per-channel quantization example and estimate its error upper bound |

#### Session 4: DNN Model Compression and Hardware-Aware Optimization (3 Class Hours)

| Item | Content |
|------|---------|
| **Core Question** | How do we navigate the compression–accuracy–latency trade-off triangle? |
| **Hour 1: Compression Method Families** | Pruning (unstructured / structured), knowledge distillation, low-rank decomposition — hardware realizability of each method |
| **Hour 2: Quantization-Aware Training and Mixed Precision** | QAT workflow, sensitive-layer analysis, accuracy vs. compression ratio trade-offs |
| **Hour 3: Hardware-Aware Optimization** | A glimpse into hardware-aware NAS; decision framework for the compression–accuracy–latency triangle — wrap-up: *"Compression gains must be realized on real hardware — how? See Part 2."* |
| **In-Class Activity & Deliverable** | Finalize the *Operator–Hardware Demand Mapping Table* (including quantization rows) as direct input to Part 2 |

### Part 2: Accelerating Core DNN Computations with Ascend C (9 Class Hours · 3 Detailed Sessions)

> Progression across the three sessions: **Matrix Programming (Tensor API foundation) → Quantization (low-bit matrix variant + capstone rehearsal) → Convolution & Attention (matrix applications in network structures)**; the Part 1 *Operator–Hardware Demand Mapping Table* is "realized" row by row across these sessions.

#### Session 5: Ascend C Tensor API Matrix Programming (3 Class Hours · In-Depth)

| Item | Content |
|------|---------|
| **Core Question** | How do we use the Tensor API to explicitly orchestrate matrix computation on the Cube Unit? |
| **Hour 1: Tensor Programming Paradigm** | Heterogeneous programming model (Host / Device, kernel function definition and launch); **Tensor as a first-class citizen**: `GlobalTensor` / `LocalTensor` (tensor views over GM and on-chip memory), `DataCopy` data movement, typical Tensor API programming workflow |
| **Hour 2: Layout and Matrix Data Layout Programming** | Layout abstraction and layout algebra (decoupling / composition / portability); Tensor view of NZ / ZZ fractal layouts; organizing matrix transfers with Tensor API (`Nd2Nz DataCopy`) — **hands-on orchestration of every stage of the Cube datapath (`GM→L1→L0A/L0B→L0C→GM`)** |
| **Hour 3: Matrix Computation Practice + SIMD/SIMT Hybrid Programming** | Hand-writing the core GEMM pipeline with Tensor API: tiled transfer → fractal load → matrix computation → result write-back; tiling and multi-core load balancing; GEMM guided practice → independent implementation (online Notebook); **SIMD/SIMT hybrid programming** — AIV-side Vector Function programming model and representative SIMD–SIMT collaboration scenarios |
| **In-Class Activity & Deliverable** | ***My First Matrix Operator* + Tiling Ledger** (design rationale + theoretical estimates + measured comparison); inter-team comparison of "whose tiling comes closest to the theoretical data-transfer lower bound" |

#### Session 6: Accelerating Core DNN Computations with Ascend C — Quantization (3 Class Hours · In-Depth NPU Quantization)

| Item | Content |
|------|---------|
| **Core Question** | How are the quantization principles from Part 1 implemented and accelerated in NPU operators? |
| **Hour 1: In-Depth NPU Quantization I — Datapath** | `int8` fractal layout, Cube hardware support for per-channel / MX scale factors (echoing Part 1 Session 3 MX principles); fused quantization–computation–dequantization pattern |
| **Hour 2: In-Depth NPU Quantization II — Quantized MatMul Case Dissection** | Quantized data layouts, scale-factor datapath, `Mmad` organization, and dequantization fusion — **a complete rehearsal for the `quant_matmul` capstone project** |
| **Hour 3: `fp4` Quantization Practical Case Study** | Low-bit FP4 format and block scaling (MXFP4); evolution of Ascend low-bit formats (INT8 → HiF8 → FP4); `fp4` quantized inference case study (paired with low-bit deployment samples from [cann-recipes-infer](https://gitcode.com/cann/cann-recipes-infer)); `int8` / `fp16` / `fp4` performance comparison — quantitatively explained via Part 1 "bit-width dividends" |
| **In-Class Activity & Deliverable** | ***Quantized Operator Rehearsal Notes*** (datapath diagram + multi-precision benchmark data) — feeds directly into the capstone project |

#### Session 7: Accelerating Core DNN Computations with Ascend C — Convolution and Attention (3 Class Hours · In-Depth NPU Convolution)

| Item | Content |
|------|---------|
| **Core Question** | How do the convolution and attention dataflows from Part 1 map onto an NPU? |
| **Hour 1: In-Depth NPU Convolution I — Cube Mapping** | `im2col` + GEMM route (expansion overhead vs. reuse benefit) vs. direct convolution (fractal data feeding); mapping convolution parameters (`N/C/H/W/K`) onto tiling dimensions |
| **Hour 2: In-Depth NPU Convolution II — Case Study and Optimization** | Dissecting a production `Conv2D` operator: multi-core load balancing, double buffering, UB Bank feeding; convolution guided practice → **modification lab** (tuning tiling / comparing layouts), recording performance deltas and explaining them from first principles |
| **Hour 3: Attention Acceleration** | QKV as Batch MatMul, Vector datapath for Softmax reduction; FlashAttention fusion concept: tiled online softmax to minimize HBM reads/writes — fusion as the primary driver of attention acceleration on NPUs |
| **In-Class Activity & Deliverable** | ***Convolution Modification Lab Log*** (three-column "Parameter — Performance — Principle" comparison table, at least 3 experimental configurations) |

### Part 3: Practice and Advanced Extensions (6+ Class Hours Recommended)

| Module | Content | Deliverable |
|--------|---------|-------------|
| **`quant_matmul` Capstone Project** (Core) | Develop a quantized matrix multiplication operator `quant_matmul` **matched to the Qwen3-1.7B LLM**: functional bring-up (automated grading) → microarchitectural profiling → optional PyTorch integration and continuous optimization (see Section 5) | Tiered capstone deliverables |
| Verilog Auxiliary Modeling (Formative Exercise, Optional) | Optionally model key datapaths of `quant_matmul` in Verilog (`int8` MAC datapath / quantization scale handling / double buffering) as circuit-level evidence for the microarchitectural profiling report | Simulation waveforms (optional) |
| Advanced Special Topics (Optional) | SuperPod interconnects / FPGA prototyping verification / survey of low-bit arithmetic circuits (HiF8 / MX) — choose one | Special topic report |

---

## 5. Capstone Project and Assessment

### 5.1 Capstone Project: `quant_matmul` (Adapted from the Two-Week Bootcamp Capstone Structure · Single Operator)

> The capstone targets **`quant_matmul`** (quantized matrix multiplication: low-bit A/B matrices + scale factors) **matched to the Qwen3-1.7B LLM** — the convergence point of the entire course: **quantization principles** (Part 1 Sessions 3–4), **Tensor API matrix programming** (Session 5), and **quantized datapath & `fp4` case study** (Session 6 full rehearsal). Its structure adapts the [Two-Week Bootcamp](../01_bootcamp/syllabus_two_weeks_bootcamp.md) capstone (dual-operator edition), **retaining only the single `quant_matmul` operator** while adding a Digital System Design signature requirement (Part 2 microarchitectural profiling).

| Assignment | Tier | Content | Assessment Criteria |
|------------|------|---------|---------------------|
| Three In-Class Deliverables | **Mandatory** (in-class) | Tiling Ledger (Session 5), Quantization Rehearsal Notes (Session 6), Convolution Modification Lab Log (Session 7) | Implementation correctness and "Parameter — Performance — Principle" comparative explanation |
| **Capstone · Part 1: Functional Bring-Up** | **Mandatory** | Develop **`quant_matmul`** **matched to Qwen3-1.7B** — achieve full functional correctness | Pass CANNJudge evaluation (correctness + performance ≥ 80% of reference) |
| **Capstone · Part 2: Microarchitectural Profiling** | **Mandatory** (Course Signature) | Profile `quant_matmul`: `int8` quantized data layout and fractal organization, scale-factor datapath, `Mmad` scheduling and UB Bank transfers, double-buffering activation (evidenced by `msprof` pipeline traces); optional Verilog auxiliary modeling of key datapaths | Circuit-level accuracy and completeness of evidence in the profiling report (waveforms / pipeline traces / instruction streams) |
| Capstone · Part 3: PyTorch Integration | Optional Bonus | **Integrate `quant_matmul` into a PyTorch model** (matched to Qwen3-1.7B) | Single-operator invocation correctness + end-to-end graph execution verification |
| Capstone · Part 4: Continuous Optimization | Optional Bonus | **Continuously optimize** `quant_matmul` to improve inference performance | Speedup achieved + optimization path analysis (profiling data + change log; **every optimization must cite its underlying architectural principle**, e.g., double buffering → pipeline overlap, quantized layout → Bank feeding, bit-width reduction → halved bandwidth) |
| Final Exam Comprehensive Questions | **Mandatory** | 5–10 points: quantization error analysis, tiling selection analysis, convolution Cube mapping, microarchitecture-to-pipeline-trace correspondence (diagram-reading, no code writing) | Integration of digital system design knowledge with CANN |

> **Development Support**: Three progressive scaffolds are completed in class — Session 5 independent Matmul implementation → Session 6 full quantized MatMul rehearsal and `fp4` case study → Session 7 convolution modification lab — allowing students to move directly into independent capstone development and profiling; supplemental out-of-class path: `quick_start/first_custom_operator` → matrix operator chapters in [cann-learning-hub](https://gitcode.com/cann/cann-learning-hub/) `tutorials/ascendc_operator_development_light`.
>
> **Articulation with Bootcamp**: Students who complete this capstone (single operator + microarchitectural profiling) already master the matrix-operator half of the Two-Week Bootcamp capstone plus full hardware-layer understanding, and can seamlessly enter [01_bootcamp](../01_bootcamp/README.md) (Two-Week Bootcamp) to complete the `add_rms_norm` vector operator and full framework integration workflow.

---

## 6. Study Recommendations

- **Build the "translation" habit**: For every algorithm in Part 1, ask "what does it demand from hardware?" and record it in the *Operator–Hardware Demand Mapping Table* — every session in Part 2 cashes in rows of this table;
- **Session 5 is the foundation**: Tensor API matrix programming is the tooling prerequisite for quantization, convolution, and attention acceleration; make sure to complete the independent GEMM implementation rather than stopping at the guided walkthrough;
- **Connect quantization early to the capstone**: Session 6's quantized MatMul rehearsal and `fp4` case study are a dress rehearsal for `quant_matmul`; the datapath diagrams and multi-precision benchmarks produced in class feed directly into your capstone profiling report;
- **Calculate first, code second**: Estimate tiling choices and quantization gains on paper before benchmarking — the gap between estimate and measurement is where true hardware understanding begins;
- **Require dual evidence for optimization**: Pair every performance modification with both "profiling data + architectural principle" to form a closed "measure → analyze → optimize → verify" loop;
- **Going further**: After completing optional assignments, continue to the [01_bootcamp](../01_bootcamp/README.md) Bootcamp for full-scale Ascend C operator engineering practice.

---

## 7. Further Reading and References

| Resource | Link | Purpose |
|----------|------|---------|
| CANN Learning Hub | <https://gitcode.com/cann/cann-learning-hub/> | Part 2 guided practice platform (`quick_start` online Notebooks) |
| Ascend C API Implementation & Samples | <https://gitcode.com/cann/asc-devkit> | Tensor API documentation, operator reference implementations (convolution / quantization sample materials) |
| Ascend C Programming Guide | <https://asc.gitcode.com> | Programming model, API usage, and best practices |
| CANN Operator Domain Samples Repository | <https://gitcode.com/cann/cann-samples/tree/master/Samples/> | Domain-specific operator implementation samples (advanced topic materials) |
| Textbook: *Ascend C Heterogeneous Parallel Programming* | <https://gitcode.com/HIT1920/AscendCBook> | Advanced reading on hardware–software co-design |
