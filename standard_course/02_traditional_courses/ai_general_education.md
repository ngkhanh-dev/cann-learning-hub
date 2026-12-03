# Traditional Course · *AI General Education*: Course Syllabus

> This document is the **single-course implementation syllabus** for *AI General Education* (Traditional Course Catalog · Course 13); see [README.md](./README.md) in this directory for the master plan.
> Course Positioning: **University-wide AI general education lecture course for undergraduates of all majors** — anchored by a 75-slide deck, *From Turing to CANN: The Story of AI and the Computing Foundation of LLMs*, weaving a complete narrative: 70 years of AI evolution → computational essence of LLMs (Tokens / Attention / Matrix Multiplication) → Ascend NPU and CANN computing foundation, culminating in accessible `quick_start` hands-on practice.
> Adoption Cost: **Lecture slides are ready to use** ([00_atomic_courses/02_framework/01_overview/](../00_atomic_courses/02_framework/01_overview/), 75 slides across four parts, including 3 embedded quizzes); zero lab development required (reuses `cann-learning-hub` `quick_start` online Notebooks) — ready for immediate classroom delivery.

---

## 1. Course Overview

| Item | Details |
|------|------|
| **Course Title** | AI General Education — From Turing to CANN: The Story of AI and the Computing Foundation of LLMs |
| **Course Type** | Traditional Course · University-Wide General Education / Freshman Orientation Lecture (Course 13) |
| **Credit Hours** | **4 credit hours**: Recommended 2 sessions × 2 credit hours (Session 1 = Deck Part 1+2, Session 2 = Deck Part 3+4); also adaptable as a single 3–4 credit-hour seminar (with 1–2 intermissions) or 4 sessions × 1 credit hour (one part per session) |
| **Target Audience** | All university undergraduates (open to all majors), **zero prior background required**; also ideal for freshman seminars and introductory disciplinary lectures |
| **Prerequisites** | None — no programming or advanced mathematics required; high school math and everyday experience with AI tools suffice |
| **Lecture Materials** | [from_turing_to_cann_ai_story_and_llm_computing_foundation.pptx](../00_atomic_courses/02_framework/01_overview/from_turing_to_cann_ai_story_and_llm_computing_foundation.pptx) (*From Turing to CANN: The Story of AI and the Computing Foundation of LLMs*, 75 slides, **ready to use**; slides 73+ include the lab assignment launch and further learning resources) |
| **Lab Platform** | `cann-learning-hub` `quick_start/` (online Notebooks running directly in the browser; no local setup or NPU hardware required) |
| **Completion Criteria** | Classroom interaction (participation in 3 embedded quizzes) + completion of 4 after-class `quick_start/cann_basics` Notebooks (reflection report; see Section 6) |

---

## 2. Course Objectives and Content Plan

### 2.1 Three-Dimensional Objectives (Directly Aligned with Slide 2 "Course Objectives")

| Objective Dimension | Expected Outcomes |
|---------|---------|
| **(1) Understand AI** (The Historical Question) | Accurately articulate the definition and criteria of AI; distinguish the **containment relationships** among AI, Machine Learning, Deep Learning, and Large Language Models (LLMs); trace AI's evolution from **rule-driven → data-driven → compute-driven** paradigms |
| **(2) Deconstruct LLM Computation** (The Essence Question) | Describe the information flow of **"Tokenization → Vector Embedding → Attention Weighting"**; explain that the computational core of LLMs is **large-scale matrix multiplication** and "next-token probability prediction (probabilistic word chain)" |
| **(3) Apply the Computing Foundation** (The Infrastructure Question) | Explain the division of labor between CPU and NPU and the concept of **heterogeneous computing**; clarify the role of NPUs and how CANN acts as a bridge — supporting frameworks such as PyTorch above while unleashing NPU computing power below; trace the full LLM training and inference support stack along **AI Framework → Acceleration Libraries (Operator Library / Communication Library / Graph Engine) → Programming & Compilation** |

### 2.2 Graduate Competency Profile

Upon completing this course, students will be able to:

- **Explain Clearly**: Explain in 3 minutes to a non-technical audience how AI, Machine Learning, Deep Learning, and LLMs relate to one another and how LLMs evolved to where they are today;
- **Break Down Computation**: Deconstruct "an LLM answering a question" into the computational pipeline of Tokenization → Embedding → Attention → token-by-token generation, and explain why matrix multiplication is the computational workhorse (90%+ of FLOPs);
- **Connect to Hardware**: Ground compute-intensive neural networks in real hardware — why CPUs fall short, how NPUs (Cube/Vector/Scalar + multi-level memory) handle the workload, and where CANN bridges software and hardware;
- **Get Hands-On**: Independently complete the `quick_start` online Notebook walkthroughs (`cann_basics` 4 lessons), and optionally run an end-to-end LLM inference task.

### 2.3 Course Content Plan (Aligned with the Four Parts of the Deck)

| Module (Deck Part) | Session | Core Content | Key Deliverable |
|------------------|------|---------|---------|
| Part 1: From Turing to Transformer — The Story of AI | Session 1, First Half | Turing's question → two AI winters → three paradigm shifts (Symbolism / Machine Learning / Deep Learning) → Transformer → the LLM era | AI concept containment diagram (Slide 25) |
| Part 2: What Do LLMs Compute? — Tokens, Attention, and Matrix Multiplication | Session 1, Second Half | End-to-end Prompt→Answer flow (Prefill/Decode); Tokens/Embeddings; Attention QKV; matrix operators + vector operators; quantization and FlashAttention | "LLM = Giant Nested Function" breakdown notes |
| Part 3: Ascend Hardware — How NPU/CANN Powers LLMs | Session 2, First Half | CPU compute/memory bottlenecks → heterogeneous computing and SPMD → Ascend AI Core (950PR/DT) → CANN 4 layers (Framework Adaptation / Acceleration Libraries / Programming & Compilation / Runtime) → Supernodes | "Framework → CANN → NPU" support stack diagram |
| Part 4: Summary and Outlook | Session 2, Second Half | Recap of the three core questions + hands-on lab launch (`quick_start`) + recommended learning paths | `quick_start` practice plan |

---

## 3. Prerequisites

### 3.1 Knowledge Prerequisites (Mandatory)

**None** — this course is one of the general education entry points into the CANN curriculum, accessible with zero prior background.

### 3.2 Domain Preparation (Recommended)

- No mandatory items; students who have used conversational AI tools such as ChatGPT or DeepSeek will have direct intuition for Prefill/Decode and Token concepts in Part 2.

### 3.3 Environment Prerequisites

- **After-Class Practice**: A web browser + internet connection (`cann-learning-hub` online Notebooks; no local environment or NPU hardware required).

---

## 4. Teaching Schedule and Lecture Materials (PPT) (4 Credit Hours · 2 Sessions / 4 Class Hours, 75 Slides Ready)

| Schedule | Class Hour | Topic | Key Content | Lecture PPT |
|------|------|------|---------|---------|
| **Session 1** (2 credit hours) | Hour 1 | **From Turing to Transformer** | Turing's question and the Turing Test (Slide 4); 1956 Dartmouth Conference — AI gets its name (Slide 5); Golden age of Symbolism (Slide 6); Perceptron — the first time a machine "learned" (Slide 7); **First AI Winter**: promises meet reality (Slide 8); Expert Systems: knowledge is power (Slide 9); **Second AI Winter**: knowledge cannot all be hand-coded (Slide 10); Machine Learning — learning patterns from data (Slides 11–13: linear regression; supervised/unsupervised/reinforcement learning); Deep Learning — discovering features automatically (Slides 14–15: cat visual cortex experiment); Three decades of perseverance by the three pioneers (Slide 16); ImageNet and the AlexNet moment (Slide 17); **Training and Inference** (Slide 18); Transformer — attention changes everything (Slide 19); Emergent capabilities of LLMs (Slide 20); The ChatGPT moment (Slide 21); DeepSeek — matching the frontier with less compute (Slide 22); Agents, Embodied AI, and AI for Science (Slide 23); AGI, alignment, and human choices (Slide 24); **One-Slide Summary: Containment Relationship of AI/ML/DL/LLMs** (Slide 25); Three pillars: Algorithms, Compute, Data (Slide 26); Summary and teaser (Slide 27) | [from_turing_to_cann_ai_story_and_llm_computing_foundation](../00_atomic_courses/02_framework/01_overview/from_turing_to_cann_ai_story_and_llm_computing_foundation.pptx) Part 1 (Slides 4–27) |
| **Session 1** (2 credit hours) | Hour 2 | **What Do LLMs Compute?** | Opening quiz (Slide 29: Where does inference time go? / Debate on whether LLMs truly "understand"); Explaining LLMs in one sentence (Slide 30); Categories of foundation models and LLM definition (Slides 31–32); **From Prompt to Answer: Prefill and Decode** (Slide 33); Tokens — slicing text into numbers (Slide 34); Embeddings — turning IDs into vectors (Slides 35–36); Transformer workflow and multi-layer stacking (Slides 37–38); **Back to Essence: LLM = A Giant Function Nesting Smaller Functions** (Slide 39); Matrix operators + vector operators, MatMul accounts for 90%+ of FLOPs (Slides 40–42); Attention QKV intuition (Slide 41); Quantization FP16→INT8/FP8 (Slide 43); Softmax (Slide 44); FlashAttention fusion paradigm (Slide 45); Why one card is not enough — 10,000-card clusters (Slide 46); DeepSeek V4 measured operator distribution (Slide 47); Bridging quiz: What powers this massive computation? (Slide 48) | Same deck, Part 2 (Slides 29–48) |
| **Session 2** (2 credit hours) | Hour 3 | **Ascend Hardware: How NPU/CANN Powers LLMs** | CPU compute gap: peak compute / transistor budget / power wall (Slide 50); Why CPU caches fall short: an order-of-magnitude bandwidth gap (Slide 51); From CPU to heterogeneous computing — specialized chips for specialized tasks (Slides 52–53); **CPU Conducts, NPU Performs: The SPMD Model** (Slide 54); Ascend chip evolution: AIC/AIV and multi-level memory (Slide 55); Ascend 950PR/DT response to LLMs (Slide 56); CANN positioning — adapting frameworks above, driving NPUs below (Slides 57–58); Framework adaptation layer `torch_npu` minimal migration (Slide 59); Operator library / Communication library / Graph Engine GE (Slides 60–62); Programming ecosystem: Ascend C (SIMD/SIMT), Tensor API, PyPTO (Slides 63–66); First look at AI Core: Scalar/Vector/Cube and data movement (Slides 67–68); Breaking single-chip limits — **Supernode Architecture** and 950 UB interconnect networking (Slides 69–70) | Same deck, Part 3 (Slides 50–70) |
| **Session 2** (2 credit hours) | Hour 4 | **Summary and Outlook** | Recap of the three core questions: characteristics of AI computation (Slide 71); **Hands-On Launch**: Online Torch NPU starter walkthrough → `quick_start` (Slide 73); Further learning recommendations and CANN community (Slide 74); Closing and acknowledgments (Slide 75) | Same deck, Part 4 (Slides 71–75) |

> **Key Teaching Notes:**
> - **Interactive Anchors**: The 3 embedded quizzes (Slides 29 / 48 / 71) combine multiple-choice and open discussion; use live hand-raising or real-time polling, 3–5 minutes each;
> - **Cliffhanger Chain**: Slide 27 ("What is an LLM computing when it writes the next word?") and Slide 48 ("What powers this massive computation?") are narrative cliffhangers bridging adjacent Parts — **do not skip them**, as they anchor the storyline;
> - **Pacing**: 75 slides / 4 credit hours ≈ 19 slides per hour; Part 1 historical storytelling can move briskly (1–2 minutes per slide), while Slide 33 (Prefill/Decode), Slides 39–42 (giant function & operator taxonomy), Slide 54 (SPMD), and Slide 58 (CANN overview) are core slow-paced slides;
> - **Trimming Option**: For a single 2-credit-hour seminar — compress Part 1 to seven milestones (Slides 4/8/10/17/19/20/25), keep the Part 2 backbone (Slides 33–42), keep Part 3 essentials (Slides 50–54/58/67), and keep Part 4 intact (do not omit the hands-on lab launch).

---

## 5. After-Class Practice (`quick_start`, Zero-Development Reuse)

> Aligned with Slide 73 "Hands-On Practice: Online Torch NPU Starter Walkthrough". All labs are `cann-learning-hub` online Notebooks running directly in the browser.

### 5.1 Foundational Walkthrough (Mandatory, ~60–90 Minutes)

Follow the four `quick_start/cann_basics` Notebooks in narrative order — **corresponding one-to-one with the three main parts of the deck**:

| # | Notebook | Corresponding Course Content |
|----|----------|-------------|
| 1 | `quick_start/cann_basics/01_ai_basics.ipynb` | Part 1: Fundamental AI concepts and historical trajectory |
| 2 | `quick_start/cann_basics/02_what_is_npu.ipynb` | Part 3: What an NPU is and why specialized chips are needed |
| 3 | `quick_start/cann_basics/03_what_is_cann.ipynb` | Part 3: What CANN is and its bridging software stack |
| 4 | `quick_start/cann_basics/04_npu_practice.ipynb` | Hands-On: Running your first compute task on an NPU |

### 5.2 Advanced Walkthrough (Optional, for Curious Learners)

| Notebook | Corresponding Course Content | Barrier |
|----------|-------------|------|
| `quick_start/first_llm_inference` | Part 2: Run an LLM inference task firsthand (experiencing Prefill/Decode) | Low |
| `quick_start/first_operator_api_call` | Part 3: Make your first Ascend operator API call | Low |
| `quick_start/first_custom_operator` | Part 3: Build your first custom operator (bridging to Ascend C) | Medium |

---

## 6. Classroom Interaction and Exercises

### 6.1 Embedded Slide Quizzes (In-Class Interaction)

| Slide | Question | Pedagogical Intent |
|------|------|---------|
| Slide 29 | Q1: Where does most inference time go? (Scalar / Memory I/O / **Matrix Compute** / Vector Compute); Q2: Do you think LLMs truly "understand" what you say? (Open discussion) | Q1 checks Part 1 comprehension and leads into Part 2; Q2 sparks value-oriented discussion (no single right answer), echoing Turing's original question |
| Slide 48 | Q1: What actually powers the massive computation behind LLMs? | Part 2→Part 3 cliffhanger: shifting from "what is computed" to "what computes it" |
| Slide 71 | Q1 Recap: What are the defining characteristics of AI computation? | Course-closing review; invite students to contribute one-sentence takeaways in relay |

### 6.2 After-Class Exercises (Online Quiz / Written Assignment)

| Exercise | Concept Assessed |
|------|--------|
| Concept Containment Diagram Completion | AI ⊃ Machine Learning ⊃ Deep Learning ∋ LLMs; placement of Expert Systems / Symbolism on the diagram (Slide 25) |
| Paradigm Matching | Match Rule-Driven (Symbolism/Expert Systems) / Data-Driven (ML/DL) / Compute-Driven (LLMs) with landmark events (Turing Test, ImageNet, Transformer, ChatGPT, DeepSeek) |
| Information Flow Ordering | Arrange Tokenization, Vector Embedding, Attention Weighting, and Token-by-Token Generation (probabilistic word chain) in execution order and explain each in one sentence (Slides 33–37) |
| Heterogeneous Division Short Answer | Using the "CPU conducts, NPU performs" analogy, explain the respective responsibilities of Host and Device in SPMD heterogeneous collaboration (Slide 54) |
| Support Stack Mapping | Given the scenario "PyTorch Model → NPU Execution", label the CANN layers traversed (Framework Adaptation → Acceleration Libraries / Graph Engine → Programming & Compilation → Runtime → Driver) (Slides 58–63) |

### 6.3 Capstone Experience Report (Lightweight Final Assignment)

| Assignment | Content | Assessment Focus |
|------|------|--------|
| **`quick_start` Experience Report** (Mandatory) | Complete the 4 `cann_basics` Notebooks and submit a 1–2 page report: (1) One concept that most challenged your prior assumptions; (2) One hand-drawn "From Question to Compute" diagram (choose one: AI evolution timeline / LLM information flow / CANN support stack); (3) One sentence answering "If you keep learning, what do you want to explore next?" | Completion and personal reflection (technical depth is not graded — the goal of a general education course is to plant a lasting hook) |

---

## 7. Study Recommendations and Curriculum Pathways

**Study Recommendations (For Students)**

- **Session 1 "Listen to the Story"**: Follow the three paradigm shifts (Rule-Driven → Data-Driven → Compute-Driven); no need to memorize every date — just grasp "what changed and why";
- **Session 2 "Unpack the Essence"**: The core slides are Slide 33 (Prefill/Decode) and Slides 39–42 (giant nested function & operator taxonomy) — mastering these two gives you the complete answer to "what LLMs compute";
- **Stay Sharp on Cliffhanger Slides**: Slides 27 and 48 are the two narrative hooks of the entire course ("What is an LLM computing when it writes the next word?" and "What powers this massive computation?");
- **Practice "Light Touch"**: All 4 `quick_start` Notebooks run in the browser with zero setup barrier; for the report, focus on the single insight that surprised you most rather than a technical summary — sparking curiosity is the measure of success;
- **Going Further**: After trying the optional Notebooks (`first_llm_inference` / `first_custom_operator`), continue to the Bootcamp or the Computer Architecture Three-Act Play.

**Curriculum Pathways (Relationship to Related Courses)**

| Related Course / Resource | Relationship | Description |
|--------------|------|------|
| [Three Questions to Understand AI — AI General Education in Three Lectures](../03_new_courses/ai_general_education.md) (`03_new_courses`) | **Two Depth Tiers with the Same Positioning** | The 3-lecture edition = 3 × 45 min problem-driven **concise edition** (streamlined `cann_basics` slides, zero formulas, zero code, lightest entry point); this course = 4-credit-hour **75-slide full edition** (covering Prefill/Decode, quantization, FlashAttention, SPMD, AI Core, supernodes, and other technical details). Choose the 3-lecture edition for tight schedules or pure humanities audiences; choose this edition to build a complete "Algorithm-to-Compute" picture. Both can also be taken sequentially (3-lecture foundation → this edition for depth) |
| `quick_start/` | **Practical Exit Ramp** | Completing this course finishes `cann_basics`; naturally progress to `first_llm_inference` / `first_custom_operator` |
| [Bootcamp](../01_bootcamp/README.md) (`01_bootcamp`) | **Advanced Continuation** | Next step for motivated learners: 2-day / 2-week / 4-week camps diving into hands-on Ascend C operator development |
| Computer Architecture Three-Act Play (Section 2 of [README.md](./README.md) in this directory) | **Deep Dive for CS Majors** | Slides 50–54 of this course (CPU bottlenecks / heterogeneous computing) serve as its zero-prerequisite trailer; CS majors can follow up with the Three-Act Play |

---

## 8. Further Learning Resources

| Resource | Link | Purpose |
|------|------|------|
| CANN Learning Hub | <https://gitcode.com/cann/cann-learning-hub/> | After-class practice platform (`quick_start` online Notebooks) |
| Ascend C API Implementations & Samples | <https://gitcode.com/cann/asc-devkit> | Advanced: API source code and operator reference implementations |
| Ascend C Programming Guide | <https://asc.gitcode.com> | Programming model, API usage, and best practices |
| CANN Domain Operator Samples Repository | <https://gitcode.com/cann/cann-samples/tree/master/Samples/> | Domain-specific operator implementation samples |
| Textbook: *Ascend C Heterogeneous Parallel Programming* | <https://gitcode.com/HIT1920/AscendCBook> | Heterogeneous parallel programming textbook |
