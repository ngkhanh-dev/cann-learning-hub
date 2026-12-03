# Bootcamp Course Overview

> An intensive training bootcamp designed for CANN operator developers, offered in four tiers: **One-Day Bootcamp**, **Two-Day Bootcamp**, **Two-Week Bootcamp**, and **Four-Week Bootcamp**. Pairing theory and hands-on practice at a 1:1 ratio around real-world operator development, participants gain practical NPU operator development and integration capabilities upon completion (with the Four-Week Bootcamp further covering the end-to-end LLM training/inference pipeline, vector/matrix/fused operators, graph integration, peak performance tuning, and open-source community practice).

---

## 1. Course Overview

| Dimension | One-Day Bootcamp | Two-Day Bootcamp | Two-Week Bootcamp | Four-Week Bootcamp |
|-----------|------------------|------------------|-------------------|--------------------|
| **Total Hours** | 1 day ≈ 6.5h | 2 days ≈ 16h | 10 working days ≈ 60h | 20 working days ≈ 120h |
| **Hour Allocation** | Theory 2.5h + Practice 1h + Capstone Project 2–3h | Theory 7h + Practice 7h (1:1 theory-practice pairing per lecture) + Capstone Project 2–3h | Theory 20h + Practice 40h (D1–D8: morning theory 2h + afternoon practice 2–4h; D7: full-day debugging & tuning in two sessions) | Theory ~35h + Practice ~55h + Capstone Project & Community Tasks ~30h (primarily morning theory / afternoon practice, including multiple half-day and full-day pure-practice sessions) |
| **Capstone Operator Track** | `add_rms_norm` (single vector operator, functional bring-up) → optional performance optimization | `add_rms_norm` (single vector operator, Qwen3-1.7B scenario) → optional PyTorch integration / performance optimization | `add_rms_norm` + `quant_matmul` (dual operators aligned with Qwen3-1.7B LLM) + mandatory PyTorch integration + optional optimization | `add_rms_norm` (QWen3-1.7B scenario) + mandatory full-model integration + mandatory performance optimization + mandatory community task; coursework covers vector / matrix / fused operators and AclGraph/GE graph integration |
| **Target Audience** | Zero-background engineers with limited time seeking a one-day introduction to NPU operator development | Engineers with C/C++ fundamentals who want a rapid introduction to NPU operator development | Engineers with programming fundamentals aiming to systematically master NPU operator development and optimization | Engineers with programming fundamentals aiming to systematically and comprehensively master the full CANN training/inference and operator development workflow (no prior bootcamp required) |
| **Prerequisites** | C/C++ basics; familiarity with Makefile / Git operations | C/C++ basics; familiarity with Makefile / Git operations | C/C++ basics; familiarity with Makefile / Git operations | C/C++ basics; familiarity with Makefile / Git operations |
| **Graduation Criteria** | Independently develop a vector operator and achieve functional bring-up | Independently develop a vector operator (Qwen3-1.7B scenario) and understand the NPU programming model | Independently develop dual vector + matrix operators and integrate them into PyTorch | Independently complete `add_rms_norm` development (QWen3-1.7B), full-model integration, and performance optimization, plus one community task |
| **Detailed Syllabus** | [One-Day Bootcamp Syllabus](./syllabus_one_day_bootcamp.md) | [Two-Day Bootcamp Syllabus](./syllabus_two_days_bootcamp.md) | [Two-Week Bootcamp Syllabus](./syllabus_two_weeks_bootcamp.md) | [Four-Week Bootcamp Syllabus](./syllabus_four_weeks_bootcamp.md) |
| **Slide Decks** | 4 decks total: 2 in [two_days_course/](./two_days_course/) + 2 atomic course decks (shared with Two-Day Bootcamp) | 7 decks total (6 lectures): 5 in [two_days_course/](./two_days_course/) + 2 atomic course decks | 14 decks supporting 18 sessions: 5 in [two_weeks_course/](./two_weeks_course/) + 9 atomic course decks (1 AI Basics + 7 a2a3 series + 1 Ascend 950 graph integration) | 17 decks supporting 28 sessions: 5 in [two_weeks_course/](./two_weeks_course/) + 12 atomic course decks (1 AI Basics + 10 a2a3 series + 1 Ascend 950 graph integration); remaining dedicated decks under development |

> Also available in a periodic cohort format: [Eight-Session Bootcamp Detailed Syllabus](./syllabus_eight_sessions_bootcamp.md) (8 sessions × 2 class hours; recommended for weekly scheduling).

---

## 2. Course Pacing

### 2.1 General Principles

- **Theory-Practice Pairing**: Each theoretical lecture is immediately followed by a corresponding hands-on assignment aligned with the practice exercises in the slides.
- **Progressive Difficulty**: Advances from guided walkthroughs → variant modifications → independent implementation to steadily build autonomous development capability.
- **Immediate Feedback**: Daily hands-on assignments are automatically evaluated by CANNJudge, providing immediate accuracy and performance feedback.

### 2.2 One-Day Bootcamp Schedule (4 Lectures)

| Time | Content | Format |
|------|---------|--------|
| Day 1 Morning | Lecture 1: Ascend AI Industry Ecosystem & CANN Architecture Fundamentals (1h theory) + Lecture 2: Developing Ascend C Vector Operators (1h theory) | Theory |
| Day 1 Afternoon | Lecture 2 Practice (1h guided lab) + Lecture 3: Introduction to CANNBot-Assisted Operator Development (0.5h) + Lecture 4: Capstone Project Sprint (2–3h) | Practice + Capstone |

### 2.3 Two-Day Bootcamp Schedule (6 Lectures)

| Time | Content | Format |
|------|---------|--------|
| Day 1 Morning | Lectures 1–2: Ascend AI Ecosystem Architecture + LLM Deployment and Inference with CANN (1h theory + 1h practice each) | Theory + Guided Practice |
| Day 1 Afternoon | Lecture 3: LLM Inference Optimization and Best Practices with CANN (2h theory + 2h practice) | Theory + Practice |
| Day 2 Morning | Lecture 4: Developing Ascend C Vector Operators (supporting inference model optimization, 2h theory + 2h practice) | Theory + Independent Practice |
| Day 2 Afternoon | Lecture 5: Integrating Operators into PyTorch + CANNBot (1h theory + 1h practice) + Lecture 6: Capstone Project (2–3h) | Practice + Capstone |

### 2.4 Two-Week Bootcamp Schedule (18 Sessions)

| Day | Morning | Afternoon | Notes |
|-----|---------|-----------|-------|
| D1 | Lecture 1: Ascend AI Industry Ecosystem & CANN Architecture Fundamentals (2h theory + 2h practice) | Lecture 2: Training LLMs with CANN (2h theory + 2h practice) | Foundations Day |
| D2 | Lecture 3: Deploying and Running LLM Inference with CANN (2h theory + 2h practice) | Lecture 4: LLM Inference Optimization and Best Practices (2h theory + 2h practice) | Foundations Day |
| D3 | Lecture 5: Introduction to Heterogeneous Computing and Ascend C Operator Programming (2h theory + 2h practice) | Lecture 6: Introduction to the Ascend C (A2/A3) SIMD Programming Model (2h theory + 2h practice) | Operator Onboarding Day |
| D4 | Lecture 7: Memory-Based Vector Operator Programming Practice (C API, 2h theory + 2h practice) | Lecture 8: C API Vector Operator Pure Practice (4h) | Pure-Practice Afternoon |
| D5 | Lecture 9: Memory-Based Vector Operator Programming Practice (Basic API, 2h theory + 2h practice) | Lecture 10: Dual-API Comparative Pure Practice on the Same Problem (4h) | Dual-API Comparison Day |
| D6 | Lecture 11: Matrix Operator Programming Practice (Basic API, 2h theory + 2h practice) | Lecture 12: Matrix Operator Pure Practice (4h) | Pure-Practice Afternoon |
| D7 | Lecture 13: Ascend C Debugging, Tuning, and Best Practices (Part 1) (2h theory + 2h practice) | Lecture 14: Ascend C Debugging, Tuning, and Best Practices (Part 2) (2h theory + 2h practice) | Tuning Deep-Dive Day |
| D8 | Lecture 15: Integrating Operators into PyTorch (Single-Operator Call + Graph Integration, 2h theory + 2h practice) | Lecture 16: PyTorch Integration Pure Practice (4h) | Integration Day |
| D9 | Lecture 17: Introduction to CANNBot-Based Ascend C Operator Development (1h theory + 1h practice) | Lecture 18: Capstone Project Kickoff (2–3h) | Capstone Kickoff |
| D10 | Capstone Project Sprint | Capstone Defense | Graduation Day |

> **D4/D5/D6/D8 afternoons are 4h pure-practice sessions** (no new theory; progressing through guided walkthrough → independent implementation → automated judging). **D5 is the C API vs. Basic API (Tensor API) dual-implementation comparison day**, requiring a comparative report. **D7 covers debugging and tuning across two sessions** (sharing one deck split into two focused topics).

### 2.5 Four-Week Bootcamp Schedule (28 Sessions)

| Week | Theme | Core Content | Key Milestones |
|------|-------|--------------|----------------|
| **W1** (D1–D5) | End-to-End LLM Training/Inference & Ascend C Onboarding | Ecosystem & architecture; training (SFT+RL fundamentals / SFT performance optimization); inference (deployment / optimization / advanced practice); heterogeneous computing intro + SIMD programming model | D2 / D4 training & inference pure-practice evaluation |
| **W2** (D6–D10) | Vector / Matrix / Fused Operators & Debugging / Integration | Vector (Softmax); matrix (Matmul); fused (Matmul+LeakyReLU); debugging, tuning, and best practices; PyTorch integration | D6 / D7 / D8 / D10 afternoon pure practice |
| **W3** (D11–D15) | CANNBot, Peak Performance Case Studies & PyPTO | Full-day CANNBot module (including customizing skills to optimize operators); Softmax / Matmul / Fused peak-performance trilogy; PyPTO programming practice | D11 CANNBot; D12 Softmax; D15 PyPTO |
| **W4** (D16–D20) | Capstone Project & Community Practice | `add_rms_norm` development, full-model integration, and iterative optimization; community tasks (PR / issue / operator competition) | **D16–D17 Capstone Project; D18–D20 Community Tasks** |

> The Four-Week Bootcamp currently includes 17 slide decks. W1–W2 follow a "morning theory + afternoon practice" cadence; W3 focuses on the CANNBot module, the peak-performance case study trilogy, and PyPTO; W4 is dedicated to the capstone project and community tasks.

---

## 3. Graduation System

### 3.1 Four-Tier Graduation Criteria

All four bootcamps share a unified, progressive graduation framework:

| Tier | One-Day Bootcamp | Two-Day Bootcamp | Two-Week Bootcamp | Four-Week Bootcamp | Description |
|------|------------------|------------------|-------------------|--------------------|-------------|
| **Mandatory Baseline** | `add_rms_norm` vector operator functional bring-up | `add_rms_norm` vector operator passes accuracy checks (Qwen3-1.7B scenario) | `add_rms_norm` + `quant_matmul` dual operators (aligned with Qwen3-1.7B) pass accuracy checks | `add_rms_norm` vector operator passes CANNJudge (QWen3-1.7B scenario) | Correctness gate; mandatory pass |
| **Mandatory Integration** | — (optional) | — (optional) | Integrate operators into PyTorch for end-to-end execution | Integrate into PyTorch QWen3-1.7B full model + iterative performance optimization | Mandatory starting from Two-Week Bootcamp |
| **Mandatory Community** | — | — | — | Select any community task, submit a PR / issue, or participate in an operator competition | Exclusive to Four-Week Bootcamp |
| **Optional Optimization** | Performance optimization bonus (optional) | Performance optimization bonus (optional) | Performance optimization + advanced feature bonus (optional) | — (performance optimization merged into Mandatory Assignment 3) | Bonus points for exceeding baseline performance |

> **Progression**: One-Day Bootcamp = single vector operator functional bring-up (lightest hands-on experience); Two-Day Bootcamp = single vector operator onboarding + LLM training/inference awareness; Two-Week Bootcamp = dual operators + framework integration + optimization; Four-Week Bootcamp = end-to-end training/inference + vector/matrix/fused operators + graph integration + peak performance + community practice (full 20-day track), extending systematically across tiers.

### 3.2 Further Learning

After completing a bootcamp, learners can continue advancing along the following tracks:

- **Operator Development Track**: Refer to Part II of *AI Computing and Neural Network Computing Architecture Practice* to further study A2/A3 and Ascend 950 operator programming models, debugging, tuning, and best practices.
- **Framework Integration Track**: Proceed to L2 atomic courses (TorchNPU, TorchAir, distributed training frameworks; CANN training/inference technologies L2-20–25, graph frameworks L2-26–28, Ascend AI industry ecosystem L2-29).
- **Systems Course**: Transition into *AI Computing and Neural Network Computing Architecture Practice*.

---

## 4. Assessment Framework

> The following is a reference framework; specific grading criteria are determined by the course instructor.

| Assessment Item | One-Day Bootcamp | Two-Day Bootcamp | Two-Week Bootcamp | Four-Week Bootcamp | Notes |
|-----------------|------------------|------------------|-------------------|--------------------|-------|
| **In-Class / Daily Practice** | 30% | 30% | 30% | 20% | Two-Week includes D5 dual-API comparison report & D7 tuning data; Four-Week includes training/inference evaluation & W3 peak-performance data |
| **CANNJudge Evaluation** | — (merged into Capstone) | — (merged into Capstone) | 30% | 30% | Two-Week: vector 40% + matrix 60%; Four-Week: training/inference pipeline + vector/matrix/fused operators + PyTorch & graph integration |
| **Community Task** | — | — | — | 10% | Exclusive to Four-Week Bootcamp: Assignment 4 (PR / issue submission or operator competition participation) |
| **Capstone Project** | 70% | 70% | 40% | 40% | One/Two-Day: mandatory 50% + optional bonus 20%; Two-Week: two mandatory tiers + optional bonus; Four-Week: Mandatory Assignments 1–3 (development / integration / optimization) |
| **Total** | 100% + 20% bonus | 100% + 20% bonus | 100% | 100% | — |

### 4.1 Grading Rubric (Reference Only; Subject to Instructor Discretion)

**One-Day Bootcamp Capstone Project:**
- Mandatory baseline: `add_rms_norm` operator functional bring-up, passing CANNJudge evaluation
- Optional bonus: Performance optimization exceeding baseline (+20%)

**Two-Day Bootcamp Capstone Project:**
- Mandatory baseline: `add_rms_norm` operator (Qwen3-1.7B scenario) passing CANNJudge accuracy evaluation
- Optional bonus:
  - PyTorch integration (+10%)
  - Performance optimization exceeding baseline (+10%)

**Two-Week Bootcamp Capstone Project:**
- Mandatory baseline: `add_rms_norm` + `quant_matmul` dual operators (aligned with Qwen3-1.7B LLM) passing accuracy evaluation
- Mandatory integration: Dual operators integrated into PyTorch with end-to-end execution
- Optional bonus: Performance optimization, advanced features, code quality, etc.

**Four-Week Bootcamp Capstone Project (4 Tiers, All Mandatory):**
- Mandatory development (Assignment 1): Develop vector operator `add_rms_norm` (only needs to support QWen3-1.7B) and pass CANNJudge evaluation
- Mandatory integration (Assignment 2): Integrate `add_rms_norm` into PyTorch QWen3-1.7B with end-to-end full-model execution
- Mandatory optimization (Assignment 3): Continuously optimize `add_rms_norm` performance and submit speedup metrics with an optimization path analysis
- Mandatory community (Assignment 4): Select any community task or operator competition and submit a PR / issue or competition participation record

### 4.2 Certificates and Certification

- To be added

---

## 5. Teaching Resources

| Resource Type | Description | Access |
|---------------|-------------|--------|
| **Course Slide Decks (PPTX)** | Bootcamp-specific slides are stored in duration-based English subdirectories; reusable slides are maintained centrally in atomic course directories | One-Day and Two-Day share [two_days_course/](./two_days_course/); Two-Week uses [two_weeks_course/](./two_weeks_course/); Four-Week reuses `two_weeks_course/` and atomic course decks; Transformer architecture / PyPTO / matrix operator peak-performance decks are under development |
| **Detailed Syllabi** | Includes per-lecture descriptions, hands-on exercises and links, and further learning references | [syllabus_one_day_bootcamp.md](./syllabus_one_day_bootcamp.md) / [syllabus_two_days_bootcamp.md](./syllabus_two_days_bootcamp.md) / [syllabus_two_weeks_bootcamp.md](./syllabus_two_weeks_bootcamp.md) / [syllabus_four_weeks_bootcamp.md](./syllabus_four_weeks_bootcamp.md) |
| **Practice Evaluation Platform** | CANNJudge automated judging system providing accuracy and performance feedback | [Lecture 22 SoftmaxRowFP32](https://cannjudge.cn/public/vector/softmaxrowfp32); remaining problem links to be added |
| **Guided Notebooks** | Tutorial-style Notebooks in `cann-learning-hub`, paired with each lecture's hands-on practice | <https://gitcode.com/cann/cann-learning-hub/> |
| **Operator Samples Repository** | Reference operator implementations across domains for capstone reference | <https://gitcode.com/cann/cann-samples/tree/master/Samples/> |
| **Ascend C Programming Guide** | Official programming model, API usage, and best practices | <https://asc.gitcode.com> |
| **Textbook** | *Ascend C Heterogeneous Parallel Programming* | <https://gitcode.com/HIT1920/AscendCBook> |

---

## 6. Frequently Asked Questions (FAQ)

**Q: What are the differences among the One-Day, Two-Day, Two-Week, and Four-Week Bootcamps? Which one should I choose?**
A: The One-Day Bootcamp is ideal for a rapid hands-on taste (achieving vector operator functional bring-up in 1 day); the Two-Day Bootcamp suits quick onboarding (mastering single vector operator development and building LLM training/inference awareness in 2 days); the Two-Week Bootcamp is for systematic learning (10 days covering dual operators + framework integration + optimization); and the Four-Week Bootcamp provides comprehensive real-world training (20 days covering the full LLM training/inference pipeline, vector/matrix/fused operator development, AclGraph/GE graph integration, peak performance optimization, and a community task). More time allows deeper coverage and fuller practice—if your schedule permits, enrolling directly in the Two-Week Bootcamp or above is recommended.

**Q: What can I choose for the Four-Week Bootcamp community task (Assignment 4)?**
A: You may pick from the issue/task lists of community repositories such as `cann-learning-hub` and `cann-samples` (documentation improvements, tutorial additions, operator samples, bug fixes, etc.), or participate in an operator competition. A submitted PR/issue or competition participation record serves as proof of completion.

**Q: Can I participate without local NPU hardware?**
A: Yes. The course provides a cloud-based NPU environment accessible directly through a web browser, requiring no local hardware.
