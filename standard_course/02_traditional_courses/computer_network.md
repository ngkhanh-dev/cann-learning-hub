# Traditional Course · *Computer Networks*: Course Syllabus

> This document is the **single-course implementation syllabus** for *Computer Networks* (Traditional Course List · Course 11, East China Normal University); see [README.md](./README.md) in this directory for the overall plan.
> Course Positioning: **Traditional Computer Networks Course + CANN Module Embedding (M2, 2 Class Hours)** — The traditional five-layer protocol stack remains intact, with a special topic on "AI Cluster Communication" embedded in Week 15 (2 class hours ●), directly transferring the course's core quantitative analysis skills (bandwidth/latency/throughput analysis) to communication analysis in distributed LLM training and inference; Part III concludes with a communication-analysis capstone project.
> Adoption Cost: Only 1 two-hour special-topic PPT deck needs to be developed (see Section 4.2 for requirements); the capstone project is analytical and calculation-based with no mandatory hardware dependency, resulting in a low barrier to adoption.

---

## I. Basic Course Information

| Item | Details |
|------|---------|
| **Course Title** | Computer Networks |
| **Course Type** | Traditional Course · Major Required / Elective |
| **Hour Allocation** | **48 class hours** (16 weeks × 3 hours): Part I 42 hours (Weeks 1–14, traditional computer networks core) + Part II 2 hours (Week 15, CANN / AI Cluster Communication special topic ●) + Part III 4 hours (Week 16, capstone project defense and course wrap-up) |
| **Target Audience** | Undergraduate students in Computer Science, Software Engineering, Artificial Intelligence, and related majors |
| **Prerequisites** | C Programming, Data Structures, Operating Systems Fundamentals; familiarity with Computer Organization |
| **Lecture Notes** | Part I retains existing Computer Networks lecture notes; Part II requires 1 special-topic PPT deck (**to be developed**; see Section 4.2 for requirements) |
| **Practical Platform** | Traditional socket programming labs retained; Parts II and III may optionally use the CANNLab cloud environment (if a cluster communication lab environment is available) |
| **Completion Criteria** | Final exam + Capstone Project: **Distributed LLM Communication Analysis Report** (Assignment 1 mandatory, see Section 6.2), transferring the course's bandwidth/latency/topology analysis skills to AI cluster scenarios |

---

## II. Course Objectives and Content Plan

### 2.1 Three-Dimensional Objectives

| Dimension | Attainment Requirements |
|-----------|-------------------------|
| **Knowledge Objectives** | ① Master the five-layer computer network architecture, protocol principles, and core algorithms (sliding window, routing, congestion control); ② Gain an overview of the Ascend ecosystem and CANN layered architecture; ③ Understand communication patterns in distributed LLM training/inference (DP/TP/PP), collective communication algorithms (Ring AllReduce), and physical interconnects (HCCS/RoCE/SuperPod) |
| **Ability Objectives** | ① Perform quantitative analysis and calculations for traditional networks (latency/throughput/sliding window/subnetting); ② Derive communication volume and synchronization time for given model scales and parallelism strategies (AllReduce communication volume derivation); ③ Conduct quantitative communication overhead evaluations of parallelism strategies based on network topology and bandwidth |
| **Literacy Objectives** | Cultivate "layered" and "end-to-end" engineering mindsets, and recognize their reappearance in the AI system software stack (CANN layers) and AI clusters (communication primitives → collective communication library → physical network) |

### 2.2 Graduate Competency Profile

Upon completing this course, students will be able to:

- **Calculate**: Given a model scale (e.g., 70B, FP16), parallelism strategy (TP/DP/PP), and network specifications (bandwidth/latency), quantitatively derive the communication volume and lower bound on synchronization time per training step;
- **Decompose**: Apply layered thinking to break down a single AllReduce operation — from collective communication primitives to the HCCL collective communication library down to HCCS/RoCE physical links;
- **Compare**: Contrast the communication overhead of different parallelism strategies and topologies (bus / ring / tree SuperPod) and provide selection recommendations;
- **Explain**: Articulate why "LLMs = network-heavy workloads" — detailing the distinct communication profiles of gradient synchronization in data parallelism, activation exchange in tensor parallelism, and KV Cache transfer in Prefill/Decode (PD) disaggregation.

### 2.3 Course Content Plan

| Module | Weeks | Core Content | Key Deliverables |
|--------|-------|--------------|------------------|
| Computer Networks Fundamentals (Traditional Core) | Weeks 1–14 | Retain the existing Computer Networks teaching syllabus | Traditional homework + socket labs |
| **AI Cluster Communication Special Topic (● Core Lecture)** | Week 15 | CANN overview → LLM communication patterns → Collective communication algorithms & volume calculation → Cluster physical interconnects | In-class communication volume derivation exercise |
| Capstone Project Wrap-Up | Week 16 | Distributed LLM Communication Analysis Report defense | Final capstone project report |

---

## III. Prerequisites

### 3.1 Knowledge Prerequisites (Mandatory)

| Category | Requirements |
|----------|--------------|
| Programming Language | C language (required for socket labs) |
| Foundational Courses | Data Structures, Operating Systems (processes/threads/synchronization concepts) |
| Mathematics | Basic algebra and order-of-magnitude estimation (communication volume derivation requires only multiplication, division, and summation) |

### 3.2 Domain Prerequisites (Recommended)

- Before the Week 15 special topic, students are recommended to preview the `quick_start/cann_basics` section of cann-learning-hub (overview of the Ascend ecosystem and CANN software stack, ~30 minutes);
- Only a conceptual understanding of deep learning ("training = forward pass + backward pass + parameter update") is needed; no prior AI programming experience is required.

### 3.3 Environment Prerequisites

- Traditional labs: Linux + C socket programming environment (retaining existing course setup);
- Parts II & III (optional): CANNLab cloud development environment; empirical cluster communication benchmarking is optional and only assigned when a multi-card environment is available (see Section 6.2, Assignment 2).

---

## IV. Teaching Schedule and Lecture Notes (PPT)

### 4.1 Part I: Traditional Computer Networks (42 Hours, Weeks 1–14, Core Preserved)

Retains the existing Computer Networks teaching syllabus (Overview & Layering, Physical Layer, Data Link Layer, Network Layer, Transport Layer, Application Layer, Network Security & Wireless, etc.) without modifying its content.

> **Integration Approach ("Upgrading the Core Without Replacing the Course")**: Part I only embeds ○/◐-level comparative remarks at selected knowledge points (Layering ↔ CANN software stack, Sliding Window ↔ Communication-computation overlap, Congestion Control ↔ Collective communication) without consuming extra class hours; the "Performance Metrics" chapter foreshadows the quantitative tools for the special topic — the bandwidth, latency, and Bandwidth-Delay Product (BDP) trio will be directly applied to cluster analysis in Week 15.

### 4.2 Part II: AI Cluster Communication Special Topic (2 Hours, Week 15 ● Core Lecture)

> Corresponds to "Introduction to CANN Basics and Communication Programming" in the overall plan; suggested topic title: ***When LLMs Meet Computer Networks: Communication Principles of AI Clusters***.

| Time Slot | Key Content Points | Pedagogy |
|-----------|--------------------|----------|
| 0–25' | **CANN Fundamentals**: Ascend ecosystem panorama; CANN layered architecture (supporting frameworks above / unleashing hardware compute below); overview of communication programming (`asc-comm` primitives, HCCL collective communication library) | Lecture |
| 25'–55' | **Why LLMs Are "Network-Heavy Workloads"**: Communication profiles across three training dimensions — Data Parallelism (gradient AllReduce), Tensor Parallelism (activation AllReduce/AllGather), Pipeline Parallelism (point-to-point Send/Recv); inference PD disaggregation (cross-node KV Cache transfer) | Lecture + communication pattern diagrams |
| 55'–85' | **Collective Communication Algorithms: The Quantitative Core of This Course**: Step-by-step derivation of Ring AllReduce — two phases (Reduce-Scatter + All-Gather), per-card send volume `2·(N-1)/N·V`, and time lower bound; comparison with bus/tree algorithms; **In-Class Exercise**: Synchronization time of 70B FP16 gradients on an 8-card 100 Gbps ring (the AI-era upgrade to traditional networking calculation problems) | Derivation + in-class exercise |
| 85'–110' | **Physical Interconnects and Industry Case Studies**: Intra-node (HCCS chip-to-chip interconnect) → Inter-node (RoCE/RDMA) → SuperPod; reappearance of bandwidth, latency, and BDP at cluster scale; a glimpse of communication programming (`asc-comm` two-sided/one-sided semantics, layered positioning of PyTorch Distributed and HCCL) | Lecture + comparison table wrap-up |

**PPT Development Requirement (1 deck, ~40 slides):**

### 4.3 Part III: Capstone Project (4 Hours, Week 16)

| Week | Topic | Description |
|------|-------|-------------|
| 16 | Capstone Project Defense + Course Summary | See Section 6.2 for the capstone project; the summary lecture connects the entire course via "layered thinking": from the five-layer protocol stack to the CANN software stack and the AI cluster communication stack |

---

## V. Per-Session Practical Content

> Part I retains existing socket lab arrangements; Part II focuses on in-class derivation exercises (see Section 4.2); Part III's capstone project is analytical and calculation-based with no mandatory hands-on lab component. **Empirical cluster communication benchmarking is TBD** — when a multi-card environment (Atlas A2/A3 cluster or CANNLab multi-card instance) is available, the following optional lab may be offered:

| Practice | Content | Environment Requirement | Status |
|----------|---------|-------------------------|--------|
| AllReduce Empirical Benchmark | Run Ring-AllReduce via HCCL / distributed APIs, measure scaling curves of execution time vs. card count, and reconcile against theoretical derivations | Multi-card Ascend environment | TBD (offered when hardware is available) |

---

## VI. Exercises and Assignments

### 6.1 Special-Topic Post-Class Exercises (Online Question Bank / Written Homework)

| Exercise | Assessment Focus |
|----------|------------------|
| CANN Layered Architecture Matching | Transfer of layered thinking (mapped to Week 1 concepts) |
| Parallelism Strategy ↔ Communication Primitive Matching | DP → AllReduce, TP → AllGather/ReduceScatter, PP → Send/Recv, PD → KV transfer |
| AllReduce Communication Volume Problems (2–3 problems) | Derivation of send volume and time lower bound for Ring AllReduce |
| BDP and Pipelining Analysis | Application of Bandwidth-Delay Product in cluster communication |

### 6.2 Final Capstone Project (Three Tiers)

| Assignment | Tier | Content | Assessment Criteria |
|------------|------|---------|---------------------|
| **Assignment 1** | **Mandatory** | **Distributed LLM Communication Analysis Report**: Given a model scale (e.g., 70B/FP16), parallelism strategy combination, and cluster topology (card count / bandwidth / latency), quantitatively derive: per-step training communication volume, lower bounds for each communication type, and communication share of total step time; provide parallelism strategy and topology selection recommendations | Calculation accuracy + analytical completeness + soundness of conclusions |
| **Assignment 2** | Optional | **AllReduce Empirical Reconciliation** (requires multi-card environment): Compare measured synchronization time vs. theoretical lower bound, explaining sources of discrepancy (protocol overhead / topology bottlenecks / contention) | Empirical data + root-cause attribution |
| **Assignment 3** | Optional Bonus | **Essay: Network Demands of PD Disaggregation** — Analyze bandwidth and latency requirements of cross-node KV Cache transfer under Prefill/Decode disaggregated architectures, and evaluate the value of SuperPods and emerging interconnects | Depth of analysis |

### 6.3 Assessment Recommendations (Reference; Finalized by Instructor)

| Assessment Component | Weight | Notes |
|----------------------|--------|-------|
| Regular Homework + Labs (Traditional) | 30% | Retain existing course arrangement |
| Final Exam (Traditional) | 50% | May include 1 AI cluster communication calculation problem (mapped to the special topic) |
| Final Capstone Project | 20% | Assignment 1 mandatory; Assignments 2/3 up to 10% bonus |

---

## VII. Study Recommendations

- **Part I — "Building the Foundation"**: Performance metrics (bandwidth/latency/BDP), sliding window, and congestion control are the direct analytical tools for the Week 15 special topic — master them thoroughly, as every AI concept in the special topic links back to a traditional chapter;
- **Part II — "Transfer"**: The special topic introduces no new networking principles, only a new workload (LLMs) — actively connect "old knowledge ↔ new scenarios" during lectures (e.g., sliding window ↔ communication-computation overlap, layering ↔ CANN software stack);
- **Part III — "Synthesis"**: The capstone project is a "scaled-up traditional networking calculation problem": the data objects change from packets to gradients/activations/KV Cache, while the methodology remains identical; derive Ring AllReduce by hand before writing the report;
- **Extended Directions**: Students interested in this topic can continue studying CANN communication programming (`asc-comm` primitives) and HCCL collective communication library practice (see References).

---

## VIII. Further Reading and References

| Resource | Link | Purpose |
|----------|------|---------|
| CANN Community Portal | <https://gitcode.com/cann> | CANN open-source community for all code and documentation |
| CANN Learning Hub | <https://gitcode.com/cann/cann-learning-hub/> | Full-stack tutorials (`quick_start/cann_basics` serves as pre-study material for the special topic) |
| Ascend C Programming Guide | <https://asc.gitcode.com> | Chapters on communication programming (`asc-comm` primitives) |
