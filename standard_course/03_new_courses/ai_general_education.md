# Understanding AI in Three Questions — Three Lectures on General AI Education: From LLMs to Intelligent Computing Power · Course Syllabus

> This document is the standalone syllabus for the **first-year undergraduate** General AI Education course (3 lectures × 45 minutes); for an overview of the full curriculum, see [README.md](./README.md) in this directory.
> Design Principles: **Problem-Driven** (inspired by best practices in introductory courses: discrepant-event openings, progressive question chains, and a one-sentence takeaway per lecture), **Zero Barrier** (no programming or advanced math required; analogy-first, with only a single "formula" in the entire course), and **Cliffhangers Between Lectures** (all three lectures form one cohesive narrative arc).
> Positioning: The **lightest-weight entry point** into the entire CANN curriculum — zero prerequisites to enter, leading directly into the `cann_basics` self-study course and the Launchpad Bootcamp.

---

## 1. Basic Course Information

| Item | Details |
|------|------|
| **Course Title** | Understanding AI in Three Questions — Three Lectures on General AI Education: From LLMs to Intelligent Computing Power |
| **Course Type** | University General Education / Freshman Seminar / Freshman Orientation Lecture (for first-year undergraduates across all majors) |
| **Credit Hours** | 3 lectures × 45 minutes ≈ 2.25 hours (in-class lectures + interactive activities + lightweight post-class hands-on experience; deliverable as 1 lecture/week over 3 weeks, or consecutively in a single session) |
| **Target Audience** | First-year undergraduates (all majors), zero background required |
| **Prerequisites** | None — no programming or advanced mathematics required; high school math and everyday familiarity with AI tools suffice |
| **Companion Slides** | Reuses the [abridged `cann_basics` slide deck](../00_atomic_courses/02_framework/01_overview/artificial_intelligence_basics_light.pptx) (1h version split across three lectures; additional material can be adapted from the [full 2h version](../00_atomic_courses/02_framework/01_overview/artificial_intelligence_basics.pptx)) |
| **Practice Platform** | Lightweight post-class hands-on experience: online Notebooks on `cann-learning-hub` (run directly in the browser; no local setup or NPU hardware required) |
| **Completion Criteria** | Complete in-class interactive activities across all 3 lectures (exit ticket / quiz / one-minute paper) + at least 1 post-class Notebook experience |

---

## 2. Design Philosophy and Guiding Question Arc

### 2.1 Guiding Question Arc (Three Progressive Questions)

All three lectures are threaded together by a progressive chain of core questions — **starting from the origins of AI, stepping inside Large Language Models (LLMs), and landing on the computing foundation**:

```
Lecture 1: "How did AI get to where it is today?"       → Origins and evolution of AI into LLMs (The Question of History)
Lecture 2: "What is an LLM actually computing?"         → What LLMs are and what they compute (The Question of Essence)
Lecture 3: "What powers the compute behind LLMs?"       → How NPUs and CANN power AI compute (The Question of Foundation)
```

> Narrative Closure: The story opens with algorithmic history (Lecture 1), peaks inside the model itself (Lecture 2), and resolves through hardware-software co-design (Lecture 3) — returning to software (CANN) to close the narrative loop.

### 2.2 Adoption of Pedagogical Best Practices

| Pedagogical Source | Implementation in This Course |
|---------|--------------|
| Problem-Based Learning (PBL) | Each lecture is named after and anchored by one **core question**; concepts are introduced only to answer that question rather than as a dry catalog of facts |
| Discrepant-Event Opening | The first 5 minutes of every lecture use a poll or game to trigger an "aha!" moment (e.g., guessing the next word, estimating how long a laptop would take to train GPT-3) |
| Narrative History (Sandel / CS50 style) | Lecture 1 tells 70 years of AI history as a dramatic "three waves and two winters" story, where every turning point is triggered by a concrete bottleneck |
| Intuition First (Ng / Li introductory style) | Analogy-first and formula-free: the only "formula" in the entire course is `y = f(x)`; neurons = brain analogy, training = learning to ride a bike, CANN = translator + butler |
| Interactive Toolkit (CS50-style classroom) | Order-of-magnitude polls, show-of-hands voting, whiteboard co-creation, Think-Pair-Share, one-minute papers / exit tickets — at least 2 interactive moments per lecture |
| One Takeaway per Lecture | Every lecture ends with a "one-sentence takeaway" + a cliffhanger for the next lecture; Lecture 3 closes the entire question chain with a one-minute paper |
| Spiral Curriculum (Bruner) | Key concepts are revisited at deeper levels: the "function" introduced in Lecture 1 scales up in Lecture 2 (a probability calculator) and meets hardware compute limits in Lecture 3 |

---

## 3. Course Objectives

| Objective Dimension | Expected Outcomes |
|---------|---------|
| **Knowledge Objectives** | ① Clearly explain the origins and evolution of AI: what AI is, the shift from rule-driven to data-driven paradigms, and how three waves led to LLMs; ② Explain how LLMs work via "next-token prediction" and why they require massive computation; ③ Explain why NPUs are fast (specialized / parallel / three-unit heterogeneous architecture) and the role of CANN as the software stack |
| **Skill Objectives** | Use classroom analogies (probability calculator / generalist professor / restaurant manager & wok kitchen / translator) to clearly explain to a roommate "where AI came from," "what LLMs compute," and "what powers their compute" |
| **Competency Objectives** | Establish a full-stack perspective of **"AI = Algorithms × Compute × Software Stack"**; dispel the twin myths that "AI is magic" or "AI is unreachable," sparking curiosity for deeper study |

---

## 4. Course Schedule Overview (3 Lectures × 45 Minutes)

| Lecture | Core Question | Topics Covered (Corresponding Summary) | Primary Interactions | One-Sentence Takeaway |
|------|---------|----------------------|---------|-----------|
| Lecture 1 | How did AI get to where it is today? | **Origins and Evolution of AI**: What AI truly is and how it evolved into LLMs | Scenario poll, timeline walkthrough, order-of-magnitude guess | 70 years of AI history = shifting from teaching machines rules to letting machines learn on their own |
| Lecture 2 | What is an LLM actually computing? | **What LLMs Are and What They Compute** | All-class "guess the next word", whiteboard token co-creation | An LLM is a compute-hungry probability machine |
| Lecture 3 | What powers the compute behind LLMs? | **How NPUs and CANN Support AI Computing Power** | Order-of-magnitude guess, live demo, one-minute paper | AI = Algorithms × Compute × Software Stack — all three are indispensable |

---

## 5. Detailed Lecture Plans

### Lecture 1 | Origins and Evolution of AI: What Is AI, and How Did It Evolve into LLMs? (45')

| Time | Segment | Key Points | Interactive Design |
|------|------|------|---------|
| 0–5' | Opening Poll: "Which One Is AI?" | Four scenarios: TikTok recommendations / Face unlock / ChatGPT / Calculator — which ones are AI? → All of them in a broad sense, but the calculator highlights the crucial divide: **hard-coded rule programs vs. programs learned from data** | 🗳️ Show-of-hands poll |
| 5–17' | Question 1: What Is Artificial Intelligence? | Turing's 1950 question "Can machines think?" and the Turing Test; concentric circles `AI ⊃ Machine Learning ⊃ Deep Learning`; rule-driven vs. data-driven contrast (handwritten digit recognition: human rules inevitably fail → machines learn from 100,000 examples); **Model = Function `y = f(x)`** (the only formula in the course), Training = iteratively tuning parameters (learning-to-ride-a-bike analogy) | Socratic questioning chain |
| 17–31' | Question 2: How Did AI Evolve Step by Step? | Timeline of three waves and two AI winters: ① Symbolism (1950s–80s: human-authored rules; expert systems hit a wall → winter); ② Statistical Machine Learning (1990s–2010s: learning statistical patterns from data); ③ Deep Learning (2012 ImageNet breakthrough) — neurons / neural networks (stacked functions inspired by the brain), "deep" = many layers; three pillars of success: **Data (textbook) × Algorithms (teaching method) × Compute (classroom)** | Timeline walkthrough: present the bottleneck before each breakthrough |
| 31–42' | Question 3: How Did It Evolve into LLMs? | Bottleneck of classic deep learning: one labeled dataset per task, learning one skill at a time; **Pre-training revolution**: letting models "read" on their own — 2017 Transformer (Attention = automatic highlighting, intuition only) → 2018 GPT → 2020 GPT-3 (175B parameters; order-of-magnitude poll vs. ~100 trillion synapses in the human brain) → 2022 ChatGPT breakout; Scaling Laws in one sentence: larger scale yields stronger capabilities | 🗳️ Order-of-magnitude poll |
| 42–45' | Wrap-Up + Cliffhanger | One-sentence takeaway: "70 years of AI history = shifting from teaching machines rules to letting machines learn on their own." Cliffhanger: Having read half the internet, what is actually happening inside GPT-3's "brain"? → Dissected next lecture | ✍️ Exit ticket: write down one term that wasn't clear |

**Lightweight Post-Class Experience:** First half of [01_ai_basics.ipynb](../../quick_start/cann_basics/01_ai_basics.ipynb) (AI history / AI·ML·DL / models / training & inference), runnable online — maps section-by-section to this lecture.

### Lecture 2 | What Is an LLM, and What Is It Actually Computing? (45')

| Time | Segment | Key Points | Interactive Design |
|------|------|------|---------|
| 0–5' | Opening Game: "Guess the Next Word" | "Today's weather is so ___", "I'm heading to the cafeteria to eat ___" — the whole class shouts out answers → **The human brain predicts the next word too**; ChatGPT plays the exact same game, just billions of times over | 🗳️ Full-class call-and-response |
| 5–16' | Question 1: What Is an LLM? | Picking up the cliffhanger — the three dimensions of "Large": **Large Data** (trillions of tokens), **Large Parameters** (hundreds of billions), **Large Compute** (thousands of accelerators training for months); parameters = "patterns" memorized from the corpus; Transformer Attention = automatic highlighting (revisiting Lecture 1, still intuition-only) | Review-style questioning |
| 16–30' | Question 2: What Is an LLM Computing? | Essence = **Probability Calculator**: generating each word = predicting the "probability distribution of the next token" and rolling a weighted die to sample; tokenization game (how a sentence is split into tokens); a single response = thousands of rounds of "matrix multiplication + probabilistic sampling"; training = solving trillions of "fill-in-the-blank" exercises on massive text corpora | Whiteboard co-creation of token splitting |
| 30–40' | Seeing Probability in Action | Live demo / video: watching an LLM stream output word by word — that is token-by-token generation; Easter egg: asking the exact same question twice yields different answers (because it "rolls the die" each time); the compute bill (order of magnitude): one LLM training run = thousand-card cluster × months × millions of kWh | 🔬 Live demonstration |
| 40–45' | Wrap-Up + Cliffhanger | One-sentence takeaway: "An LLM = a compute-hungry probability machine." Cliffhanger: Can the CPU in your laptop foot this compute bill? What actually feeds it? → Next lecture | ✍️ Exit ticket |

**Lightweight Post-Class Experience:** Second half of [01_ai_basics.ipynb](../../quick_start/cann_basics/01_ai_basics.ipynb) (common architectures / computation graphs / operators / tensors); have a conversation with any LLM app, observe the "word-by-word" streaming cadence, and count roughly how many words appear per second.

### Lecture 3 | NPUs and CANN: What Powers AI Computing? (45')

| Time | Segment | Key Points | Interactive Design |
|------|------|------|---------|
| 0–5' | Opening Poll: "How Long Would Your Laptop Take to Train GPT-3?" | Multiple-choice guess: months / years / decades / tens of thousands of years? → Reveal: **tens of thousands of years** (cognitive shock); yet a thousand-card cluster takes only months — where does the gap come from? | 🗳️ Rapid-fire poll |
| 5–15' | Question 1: Why Can't General-Purpose CPUs Sustain LLMs? | CPU = generalist professor (knows every subject, but isn't the fastest at any single one); LLM workload profile — highly repetitive compute dominated by massive matrix multiplications and vector operations; three CPU bottlenecks: few general-purpose cores (dozens vs. hundreds/thousands of compute units in accelerators), designed for general control logic rather than massive parallelism, low compute-to-power ratio (power wall) | CPU vs. accelerator comparison table |
| 15–27' | Question 2: Why Are NPUs Fast? | Specialization matters: restaurant analogy (CPU = floor manager handling global scheduling; NPU = back-kitchen wok station built for high-throughput stir-frying); **Heterogeneous Computing** = Host / Device division of labor where CPU and NPU each do what they do best; peek inside the NPU: Da Vinci architecture with three heterogeneous compute units (Cube Unit = millstone / Vector Unit = gang-knife / Scalar Unit = head chef) + massive multi-core parallelism; one-sentence GPU vs. NPU comparison (both excel at parallelism; NPUs are even more specialized for AI workloads) | Analogy + architecture diagram |
| 27–40' | Question 3: How Does CANN Power the Compute? | Silicon alone isn't enough — NPUs don't speak PyTorch; they need a "translator + butler"; **CANN = the heterogeneous computing software stack for Ascend NPUs** (analogous in ecosystem role to CUDA); single-diagram stack overview: framework adaptation (`torch_npu`, etc.) → graph engine → operator libraries → Ascend C → compiler / runtime / driver; "Journey of a Single Line of Code": adding `import torch_npu` runs existing PyTorch code automatically on NPU; demo / video: CPU vs. NPU performance comparison on the same matrix multiplication | 🔬 Live demonstration |
| 40–45' | Course Wrap-Up | Closing the three-question loop: Where AI came from (70-year evolution) → What LLMs compute (probability machine) → What powers their compute (NPU hardware + CANN software stack); Golden takeaway: **"AI = Algorithms × Compute × Software Stack — all three are indispensable."** Next steps: `cann_basics` self-study course → Launchpad Bootcamp → credit-bearing curriculum | ✍️ One-minute paper: write down one question you most want to explore next |

**Lightweight Post-Class Experience (choose any one):** [02_what_is_npu.ipynb](../../quick_start/cann_basics/02_what_is_npu.ipynb) / [03_what_is_cann.ipynb](../../quick_start/cann_basics/03_what_is_cann.ipynb) / [04_npu_practice.ipynb](../../quick_start/cann_basics/04_npu_practice.ipynb) (online Notebooks, no local environment required).

---

## 6. Post-Class Hands-On Experience and Assignments (Lightweight, Hosted on `cann-learning-hub`)

| Lecture | Hands-On Activity | Path (`cann-learning-hub`) | Estimated Time |
|------|---------|--------------------------|---------|
| Lecture 1 | Interactive review of AI origins & evolution (history / AI·ML·DL / models / training & inference) | `quick_start/cann_basics/01_ai_basics.ipynb` (first half) | 15–20 min |
| Lecture 2 | Common architectures / computation graphs / operators / tensors; observe streaming in any LLM app | `quick_start/cann_basics/01_ai_basics.ipynb` (second half) | 15–20 min |
| Lecture 3 | First look at NPUs & CANN / hands-on NPU practice (four progressive exercises) | `quick_start/cann_basics/02_what_is_npu.ipynb`, `03_what_is_cann.ipynb`, `04_npu_practice.ipynb` | 20–30 min |

> No programming is required for the hands-on activities — Notebooks run directly online, focusing on "seeing with your own eyes" the acceleration demonstrated in Lecture 3. Completing any one activity and submitting a one-sentence reflection meets the requirement.

**Suggested Assessment (for instructor reference):** In-class participation (exit ticket / poll / one-minute paper, 1 per lecture) 50% + post-class experience (at least 1 activity with a one-sentence reflection) 50%; pass/participation-oriented grading as a general education course.

---

## 7. Next Steps and Curriculum Progression

Recommended learning path after completing this course:

```
General AI Education (this course, 2.25h — build panoramic understanding)
  → quick_start/cann_basics full self-study course (4 Notebooks + 2h slides, zero prerequisites)
    → Launchpad Bootcamp (1-day / 2-day / 8-session — build your first operator hands-on)
      → New Curriculum System (credit courses: Data Science / Deep Learning / Generative AI / Accelerated Computing)
```

- **Alignment with `cann_basics`**: These three lectures serve as a "lecture-style guided tour" of the four `cann_basics` Notebooks, and post-class activities directly reuse their content.
- **Alignment with Launchpad Bootcamp**: Lecture 3's NPU and CANN material acts as a lightweight preview of Bootcamp Lecture 1 (Ascend AI industry ecosystem and CANN architecture fundamentals).
- **Alignment with Traditional Courses**: Lecture 1's AI evolution history connects naturally into the introduction of a *Deep Learning* course, while Lecture 3's architecture content connects into CANN-integrated modules within *Computer Organization* / *Computer Architecture*.

---

## 8. Further Learning References

| Resource | Link | Purpose |
|------|------|------|
| CANN Basics Course (`cann_basics`) | [quick_start/cann_basics](../../quick_start/cann_basics) | Zero-prerequisite illustrated + Notebook self-study course (post-class activity host for this course) |
| CANN Learning Hub | <https://gitcode.com/cann/cann-learning-hub/> | Full-stack tutorials and online Notebooks |
| Launchpad Bootcamp Courses | [01_bootcamp](../01_bootcamp) | 1-day / 2-day / 8-session hands-on bootcamps |
| Ascend C Programming Guide | <https://asc.gitcode.com> | Advanced: programming model and best practices |
