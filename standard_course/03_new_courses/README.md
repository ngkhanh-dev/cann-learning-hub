# CANN New Courses Master Syllabus

> Seven new courses (six systematic courses + one zero-prerequisite general education entry course), assembled from atomic courses to cover a complete learning path from AI computing architecture to industry applications. Each course is documented independently with careful attention to continuity across chapters; aside from capstone projects, every chapter is paired with dual-platform exercises on CANN-Learning-Hub and CANN Judge.

---

## 1. Curriculum System Overview

### 1.1 Positioning Matrix of the Seven Courses

| # | Course Title | Credit Hours | Course Type | Target Audience | Status |
|---|---------|------|---------|---------|------|
| 1 | **AI Computing and Neural Network Computing Architecture Practice** | 64 (16 weeks) | University Credit Course · Practical | Senior undergraduates and graduate students in CS / EE / Automation | ✅ Scheduled |
| 2 | **Ascend AI and Complex System Data Intelligence** | ≈32 (16 weeks) | University Credit Course · Industry Comprehensive | Students in Data Science / AI / Industry Applications | ✅ Scheduled |
| 3 | **Accelerated Computing** | TBD | Core Specialized Course · Systems | Operator development engineers, performance optimization engineers, system architects | 🆕 Planned |
| 4 | **Data Science** | TBD | Applied Foundation Course · General | Data analysts, algorithm engineers, cross-domain developers | 🆕 Planned |
| 5 | **Deep Learning** | TBD | Applied Core Course · Technical | Algorithm engineers, AI application developers, graduate students | 🆕 Planned |
| 6 | **Generative AI** | TBD | Frontier Application Course · Special Topics | LLM engineers, AIGC application developers, technical researchers | 🆕 Planned |
| 7 | **Understanding AI in Three Questions — Three Lectures on General AI Education** | ≈2.25 (3 lectures × 45 min) | University General Education · Freshman Entry | First-year undergraduates (all majors, zero prerequisites) | ✅ Completed |


## 2. Course Catalog and Details

### 2.1 Course 1: AI Computing and Neural Network Computing Architecture Practice

| Item | Details |
|------|------|
| **Course Title** | AI Computing and Neural Network Computing Architecture Practice |
| **Credit Hours** | 64 hours (16 weeks: Part 1 = 20h + Part 2 = 36h + Part 3 = 8h; Theory 28h + Practice 36h) |
| **Course Type** | University Credit Course · Practical |
| **Target Audience** | Senior undergraduates and graduate students in CS / EE / Automation; engineers seeking systematic mastery of the full AI computing stack |
| **Prerequisites** | Basic Python/C++ programming skills; fundamentals of linear algebra; familiarity with basic deep learning concepts |
| **Practice Platform** | PyTorch + torch_npu + Ascend C + CANN Learning Hub + CANN Judge |
| **Course Syllabus** | [ai_computing_and_neural_network_architecture_practice/syllabus.md](./ai_computing_and_neural_network_architecture_practice/syllabus.md) |

**Course Structure (Three Parts):**

| Part | Topic | Hours | Core Content | Primary Atomic Courses |
|------|------|------|---------|-----------|
| Part 1 | Introduction to AI Computing and LLM Training & Inference | 20 | Ascend ecosystem and CANN architecture, LLM training (pre-training / SFT / RL), deployment and inference (Qwen3-1.7B), debugging, performance tuning, and best practices (graph integration / PD disaggregation / KV pooling / automatic fusion) | L1-22~24, L1-27~30, L2-20~25, L2-29~30 |
| Part 2 | Ascend C Operator Programming | 36 | Dual tracks for A2/A3 and Ascend 950 (9 lectures each): programming model, Memory/Reg vector operators, matrix operators, fused operators, debugging & performance tuning, PyTorch single-operator invocation, graph mode integration, Aclnn engineering / SIMD&SIMT advanced programming, CANN Bot | L4-01~17 |
| Part 3 | Operator Integration and End-to-End Optimization | 8 | Three capstone tasks: AddRmsNorm + QuantMatmul operator development (supporting Qwen3), Qwen3 operator replacement and lab report, open-source contribution (merged PR) | L4-03/05, L4-14~15, L4-45 |

**Completion Criteria:** Complete all three parts, pass the CANN Judge automated grading for each lecture, submit the capstone project (Task 1: operator development + Task 2: model integration/replacement and lab report; Task 3: open-source contribution as bonus credit), and pass the final defense.

---

### 2.2 Course 2: Ascend AI and Complex System Data Intelligence

| Item | Details |
|------|------|
| **Course Title** | Ascend AI and Complex System Data Intelligence |
| **Credit Hours** | ≈32 hours (16 weeks: required + elective + 8 after-class hours for capstone project) |
| **Course Type** | University Credit Course · Industry Comprehensive |
| **Target Audience** | Students in Data Science / AI / Industry Applications; engineers applying AI techniques to complex systems |
| **Prerequisites** | Python programming skills; basic machine learning / deep learning concepts; understanding of domain-specific data characteristics |
| **Practice Platform** | PyTorch + torch_npu + MindIE + Ascend C + CANN Learning Hub |
| **Course Syllabus** | [ascend_ai_and_complex_system_data_intelligence/syllabus.md](./ascend_ai_and_complex_system_data_intelligence/syllabus.md) |

**Course Structure (Three Parts):**

| Part | Topic | Core Content | Primary Atomic Courses |
|------|------|---------|-----------|
| Part 1 | LLM Training and Inference (6 lectures) | Ascend ecosystem and CANN architecture, ATC offline compilation, LLM training (SFT / RL), deployment and inference (Qwen3-1.7B), training & inference optimization practices (graph integration optimization, PD disaggregation & KV pooling, automatic operator fusion training) | L1-22~24, L1-27~30, L2-20~25, L2-29~30 |
| Part 2 | Ascend C Operator Programming Practice (3 required lectures + electives) | Vector operator programming overview, debugging, tuning & best practices, PyTorch single-operator invocation and graph integration; Electives: Memory vector / matrix / fused operators | L4-01~14 |
| Part 3 | Capstone Project | Task 1 (Optional): Model migration and deployment on Ascend NPU; Task 2 (Optional): Develop AddRmsNorm or QuantMatmul operator (supporting Qwen3); Task 3 (Open-Source Contribution): Submit a PR to the CANN community and have it merged | Comprehensive Application |

**Completion Criteria:** Complete all required coursework, pass CANN Judge grading for each lecture, select either Task 1 or Task 2 for the capstone project submission, and pass the defense (Task 3 open-source contribution counts as bonus credit).

---

### 2.3 Course 3: Accelerated Computing

| Item | Details |
|------|------|
| **Course Title** | Accelerated Computing |
| **Credit Hours** | TBD (Recommended: 40 hours, 16 weeks, 10 lectures) |
| **Course Type** | Core Specialized Course · Systems |
| **Target Audience** | Operator development engineers, performance optimization engineers, system architects; developers seeking deep mastery of low-level heterogeneous computing technologies |
| **Prerequisites** | C/C++ programming skills; fundamentals of computer organization; basic concepts of parallel computing |
| **Practice Platform** | Ascend C + HCCL + Aclnn + AsNumpy + ATC/GE/AclGraph + CANN Learning Hub + CANN Judge |
| **Course Syllabus** | [accelerated_computing.md](./accelerated_computing.md) |

**Course Structure (Overview + Three Parts):**

| Module | Topic | Core Content | Primary Atomic Courses |
|------|------|---------|-----------|
| Overview | Overview of Heterogeneous Parallel Computing | Heterogeneous computing principles and NPU architecture, parallel computing fundamentals, panoramic view of CANN's three acceleration paths | L1-35 |
| Part 1 | Rapid Acceleration with Acceleration Libraries | C++ parallel algorithm libraries, AclNN operator library, AsNumpy compute acceleration, multi-card and heterogeneous programming with collective communication operators | L3-01~07, L3-10~13 |
| Part 2 | Acceleration via Custom Operator Development | Ascend C operator programming (programming model overview / SIMD / SIMT / SIMD&SIMT / best practice case studies / communication operators / communication-computation fusion), PyPTO operator programming, operator development with CANNBot | L4-01~17, L4-31~35, L4-45~46 |
| Part 3 | Acceleration via Model Compilation, Conversion, and Inference Deployment | ATC model compilation and optimization, GE graph fusion and optimization, AclGraph graph optimization, PyTorch graph mode optimization, LLM inference optimization best practices | L2-23~25, L2-26~28, L3-03~05 |

**Completion Criteria:** Pass CANN Judge grading for every lecture; pass the correctness gate in the capstone project (extreme operator optimization competition) and submit an optimization report; demonstrate engineering decision-making proficiency across the three paths ("library usage / custom development / deployment optimization").

---

### 2.4 Course 4: Data Science

| Item | Details |
|------|------|
| **Course Title** | Data Science |
| **Credit Hours** | TBD (Recommended: 32–48 hours, 16 weeks) |
| **Course Type** | Applied Foundation Course · General |
| **Target Audience** | Data analysts, algorithm engineers, cross-domain developers; learners seeking systematic mastery of the end-to-end data science workflow |
| **Prerequisites** | Basic Python programming skills; fundamentals of statistics (optional) |
| **Practice Platform** | Python + NumPy/pandas + scikit-learn + torch_npu + CANN Learning Hub |
| **Course Syllabus** | [data_science.md](./data_science.md) |

**Course Structure (Six Modules):**

| Module | Topic | Core Content | Primary Atomic Courses |
|------|------|---------|-----------|
| Module 1 | Introduction to Data Science | Data science workflow, data-driven decision making, data science tool stack, role of NPUs in data science | L1-25 (excerpts) |
| Module 2 | Data Collection and Preprocessing | Data sources and acquisition, data cleaning, missing value handling, feature engineering, data augmentation, NPU-accelerated data pipelines | L1-26~27 (excerpts) |
| Module 3 | Data Ethics and Bias | Data privacy, algorithmic fairness, sources and mitigation of bias, compliance, responsible data science | Industry Case Studies |
| Module 4 | Data Visualization | Visualization principles, chart selection, interactive visualization, data storytelling, visualization tools | L1-28 (excerpts) |
| Module 5 | Machine Learning Fundamentals | Supervised learning (classification / regression), unsupervised learning (clustering / dimensionality reduction), model evaluation, hyperparameter tuning, NPU-accelerated ML | L1-29~30 (excerpts) |
| Module 6 | Introduction to Neural Networks | Neural network fundamentals, MLP, training and optimization, introduction to deep learning frameworks, neural network training on NPU | L1-31~32 (excerpts) |

**Completion Criteria:** Master the complete data science pipeline (collection → preprocessing → analysis → modeling → visualization), leverage NPUs to accelerate data processing and machine learning tasks, and complete a capstone data analysis project.

---

### 2.5 Course 5: Deep Learning

| Item | Details |
|------|------|
| **Course Title** | Deep Learning |
| **Credit Hours** | TBD (Recommended: 48–64 hours, 16 weeks) |
| **Course Type** | Applied Core Course · Technical |
| **Target Audience** | Algorithm engineers, AI application developers, graduate students; learners seeking systematic mastery of deep learning theory and NPU practice |
| **Prerequisites** | Python programming skills; fundamentals of linear algebra and probability theory; basic machine learning concepts |
| **Practice Platform** | PyTorch + torch_npu + CANN Learning Hub + CANN Judge |
| **Course Syllabus** | [deep_learning.md](./deep_learning.md) |

**Course Structure (Eight Modules):**

| Module | Topic | Core Content | Primary Atomic Courses |
|------|------|---------|-----------|
| Module 1 | Introduction to ML/DL | Machine learning fundamentals, evolution of deep learning, mathematical foundations of neural networks, overview of deep learning on NPU | L1-25~26 |
| Module 2 | Image Classification | Image classification tasks, classic CNN architectures (LeNet/AlexNet/VGG/ResNet), transfer learning, NPU image classification training | L1-27 |
| Module 3 | Object Detection | Object detection principles, two-stage detectors (Faster R-CNN), single-stage detectors (YOLO/SSD), NMS, NPU detection inference | L1-28 |
| Module 4 | Convolutional Networks | Convolution principles, receptive fields, network design principles, lightweight networks, attention mechanisms, NPU convolution acceleration | L1-29 |
| Module 5 | Supervised Learning | Loss function design, optimizers, regularization, data augmentation, semi-supervised / self-supervised learning, NPU training optimization | L1-30 |
| Module 6 | Reinforcement Learning | RL fundamentals (MDP / policy gradient), PPO/SAC algorithms, deep reinforcement learning, RLHF, NPU RL training | L1-31 |
| Module 7 | Natural Language Processing | NLP fundamentals, word embeddings, RNN/LSTM, sequence models, attention mechanisms, NLP tasks on NPU | L1-32 |
| Module 8 | Fundamentals of Generative Models | GAN principles, VAE, autoregressive models, generative model evaluation, generative model training on NPU | L1-33 |

**Completion Criteria:** Master core deep learning algorithms and network architectures, execute model training and inference deployment on NPUs, understand NPU optimization methods across tasks, and complete a capstone deep learning project.

---

### 2.6 Course 6: Generative AI

| Item | Details |
|------|------|
| **Course Title** | Generative AI |
| **Credit Hours** | TBD (Recommended: 48–64 hours, 16 weeks) |
| **Course Type** | Frontier Application Course · Special Topics |
| **Target Audience** | LLM engineers, AIGC application developers, technical researchers; learners seeking deep mastery of the full-stack generative AI technologies |
| **Prerequisites** | Python programming skills; deep learning fundamentals (CNN/RNN/Transformer); hands-on experience with PyTorch |
| **Practice Platform** | PyTorch + torch_npu + MindIE + Ascend C + CANN Learning Hub |
| **Course Syllabus** | [generative_ai.md](./generative_ai.md) |

**Course Structure (Nine Modules):**

| Module | Topic | Core Content | Primary Atomic Courses |
|------|------|---------|-----------|
| Module 1 | Introduction to GenAI | Evolution of generative AI, taxonomy of generative models, application scenarios, technology landscape, role of NPUs in GenAI | L1-07~08 |
| Module 2 | Embedding / Token / NLP | Tokenization, word embeddings, text preprocessing, foundational NLP tasks, NPU text processing acceleration | L1-09 |
| Module 3 | LLMs and Transformers | Deep dive into Transformer architecture, self-attention, positional encoding, LLM architectures (GPT/LLaMA/Claude), NPU LLM support | L1-10~11 |
| Module 4 | Scaling Laws and Model Families | Scaling Laws, evolution of model scale, open-source model families (LLaMA/Qwen/DeepSeek), model selection strategies, NPU LLM training & inference | L1-12 |
| Module 5 | Multimodal Generation | Multimodal architectures (CLIP/BLIP/LLaVA), vision-language alignment, text-to-image / text-to-video, multimodal inference, NPU multimodal support | L1-13~14 |
| Module 6 | Diffusion Models | Diffusion model principles (DDPM/DDIM), Latent Diffusion, Stable Diffusion architecture, ControlNet/LoRA, NPU diffusion model acceleration | L1-15~16 |
| Module 7 | Training Techniques | Pre-training (data engineering / training objectives / stability), Supervised Fine-Tuning (SFT), Parameter-Efficient Fine-Tuning (LoRA/QLoRA/Adapter), NPU LLM training | L1-17~19 |
| Module 8 | Inference and Orchestration | KV Cache and inference optimization, quantization (GPTQ/AWQ/FP8), Retrieval-Augmented Generation (RAG), Agents and tool calling, inference serving deployment, NPU inference engines | L1-20~22 |
| Module 9 | Distributed Parallelism | Motivation for distributed training, Tensor Parallelism (TP), Pipeline Parallelism (PP), Data Parallelism (DP), Sequence Parallelism (SP), 3D parallelism combinations, HCCL communication, NPU SuperPod training | L1-23~24 |

**Completion Criteria:** Master full-stack generative AI technologies (model principles → training → inference → orchestration → distributed parallelism), execute LLM fine-tuning and inference deployment on NPUs, understand NPU optimization methods at every stage, and complete a capstone generative AI project.

---

### 2.7 Course 7: Understanding AI in Three Questions — Three Lectures on General AI Education

| Item | Details |
|------|------|
| **Course Title** | Understanding AI in Three Questions — Three Lectures on General AI Education: From LLMs to Intelligent Computing Power |
| **Credit Hours** | 3 lectures × 45 minutes ≈ 2.25 hours (deliverable as 1 lecture/week over 3 weeks, or consecutively in a single seminar) |
| **Course Type** | University General Education / Freshman Seminar / Freshman Orientation Lecture (for first-year undergraduates across all majors) |
| **Target Audience** | First-year undergraduates (all majors), zero prerequisites — no programming or advanced mathematics required |
| **Prerequisites** | None (high school mathematics and everyday experience with AI tools suffice) |
| **Companion Slides** | Reuses the abridged AI basics slide deck from the atomic courses (1h version split across three lectures; expandable from the 2h full version) |
| **Course Syllabus** | [ai_general_education.md](./ai_general_education.md) |

**Course Structure (Three Progressive Guiding Questions):**

| Lecture | Question | Core Content | Key Takeaway |
|----|------|---------|-----------|
| Lecture 1 | How did AI get to where it is today? | Origins and evolution of AI: what AI is and how it evolved into LLMs | 70 years of AI history = shifting from teaching machines rules to letting machines learn on their own |
| Lecture 2 | What is an LLM actually computing? | What LLMs are and what computations they perform | An LLM is a compute-hungry probability machine |
| Lecture 3 | What powers the compute behind LLMs? | How NPUs and CANN support AI computing power | AI = Algorithms × Compute × Software Stack — all three are indispensable |

**Positioning:** The **lightest-weight entry point** in the entire CANN curriculum — zero-barrier entry, cliffhanger-driven progression, leading directly into [CANN Basics Introduction](../02_traditional_courses/cann_basics_introduction.md) (Traditional Course · Course 9) and the Launchpad Bootcamp.

---

## 3. Practical Assignment System

### 3.1 Dual-Platform Practice

| Platform | Positioning | Exercise Types | Competency Goals |
|------|------|---------|---------|
| **CANN Learning Hub** | Tutorial platform — practicing "how to do it" | Guided Notebooks, step-by-step tutorials, code examples | Master basic operations and concepts; successfully run guided examples |
| **CANN Judge** | Automated judging platform — verifying "correctness and speed" | Generalized operator judging, performance benchmarking, accuracy verification | Independent implementation and performance optimization capabilities |

### 3.2 Three-Tier Difficulty Grading

Each chapter's practice set includes three problems graded **Easy / Medium / Hard**:

| Difficulty | Positioning | Problem Characteristics | Competency Requirements |
|------|------|---------|---------|
| 🟢 **Easy** | Guided Walkthrough | Complete code and instructions provided; students follow along to complete | Understand basic concepts and reproduce examples |
| 🟡 **Medium** | Variant Modification | Modify or extend provided examples; requires understanding underlying principles and tuning parameters/code | Understand principles and perform targeted modifications |
| 🔴 **Hard** | Independent Implementation + Performance Targets | Independently design and implement solutions meeting both correctness and performance benchmarks | Independently solve problems and pursue peak performance |

### 3.3 Practice Coverage Status

| Course | Chapter-by-Chapter Practice Bank | Capstone Project | Status |
|------|--------------|--------|------|
| Course 1: AI Computing and Neural Network Computing Architecture Practice | ✅ Included (per-lecture assignments, links TBD) | ✅ Three capstone tasks (operator dev / model replacement & lab report / open-source contribution) | Scheduled |
| Course 2: Ascend AI and Complex System Data Intelligence | ✅ Included (per-lecture assignments, links TBD) | ✅ Model migration or operator dev (choose one) + open-source contribution | Scheduled |
| Course 3: Accelerated Computing | 🔄 To be populated upon scheduling | 🔄 Operator optimization capstone | Planned |
| Course 4: Data Science | 🔄 To be populated upon scheduling | 🔄 Data analysis capstone project | Planned |
| Course 5: Deep Learning | 🔄 To be populated upon scheduling | 🔄 Deep learning capstone project | Planned |
| Course 6: Generative AI | 🔄 To be populated upon scheduling | 🔄 Generative AI application capstone | Planned |
| Course 7: Three Lectures on General AI Education | ✅ Lightweight post-class Notebook experience (`cann-learning-hub quick_start`) | — (In-class interaction + hands-on check-in) | Completed |

---

## 4. Curriculum Alignment and Progression

### 4.1 Alignment with Launchpad Bootcamps

| Bootcamp | Capstone Operator | Corresponding Course | Alignment Point |
|--------|---------|---------|--------|
| 1-Day Bootcamp | `add_rms_norm` (single vector operator, functional bring-up) | Course 1 (lightweight preview) / Course 7 (general education entry) | Course 7's exit leads directly into the 1-Day Bootcamp; the 1-Day Bootcamp is a condensed preview of Course 1 |
| 2-Day Bootcamp | `add_rms_norm` (single vector operator) | Course 1, Part 3 | The bootcamp's capstone operator serves as the project starting point for Course 1's operator integration and end-to-end optimization |
| 2-Week Bootcamp | `add_rms_norm` + `quant-matmul` (dual operators) + PyTorch integration | Course 1, Parts 2 & 3 | The 2-Week Bootcamp provides an advanced foundation for Course 1's Ascend C operator programming and integration |
| 4-Week Bootcamp | `add_rms_norm` + full-network integration + performance optimization + community tasks | Full Course 1 | The 4-Week Bootcamp ≈ an intensive cohort format of Course 1's core track (end-to-end training/inference + operator programming + integration & optimization) |

### 4.2 Alignment with Textbooks

| Course | Corresponding Textbook | Alignment Format |
|------|---------|---------|
| Course 3: Accelerated Computing | *Ascend C Heterogeneous Parallel Programming* | Textbook chapters are isomorphic to course modules — a dual "Textbook ↔ Course" delivery model |
| Course 5: Deep Learning | Deep Learning Textbook | Textbook theory + NPU practice; course supplements NPU adaptation and optimization content |
| Course 6: Generative AI | Generative AI Textbook | Textbook theory + NPU LLM training & inference practice; course supplements engineering content |

### 4.3 Alignment with Atomic Courses

All seven new courses are built upon the atomic course system (Courses 1–6 are assembled from atomic courses; Course 7 reuses L2-30 slide materials):
- Each course chapter maps to 1–3 atomic courses.
- Atomic courses deliver single-topic depth, while the new courses provide structured, systematic learning paths.
- Atomic course IDs (`L1-xx` / `L2-xx` / `L3-xx` / `L4-xx`) are mapped explicitly within each course syllabus.
- Newly added atomic courses `L1-42~44` (Recommender Systems) and `L2-20~30` (CANN training / inference / graph frameworks / Ascend ecosystem / overview courses) serve as supplementary materials and advanced electives.

### 4.4 Alignment with Traditional Academic Courses

| Traditional Course | Corresponding New Course | Alignment Point |
|---------|------------|--------|
| Computer Architecture | Course 1 (AI Computing Architecture), Course 3 (Accelerated Computing) | NPU architecture content in Computer Architecture provides the theoretical foundation for these new courses |
| Parallel Computing | Course 3 (Accelerated Computing) | Parallel computing principles serve as the prerequisite for Accelerated Computing |
| Machine Learning / Deep Learning | Course 5 (Deep Learning), Course 6 (Generative AI) | Traditional course theory + NPU hands-on practice in the new courses |
| Data Science | Course 4 (Data Science) | Traditional course theory + NPU-accelerated practice in the new course |

---

## 5. Curriculum Development Roadmap

| Phase | Timeline | Objective | Deliverables |
|------|------|------|--------|
| **Phase 1** | Completed | Finalize syllabi for the two scheduled courses + complete the general education entry course | Complete syllabi for Courses 1 & 2 (including per-chapter practice banks) + Course 7 (Three Lectures on General AI Education) |
| **Phase 2** | In Progress | Design syllabi for the four planned courses | Syllabi for Courses 3–6 (including module breakdowns, atomic course mappings, and practice designs) |
| **Phase 3** | Pending | Course content development | PPT lecture slides, Notebook tutorials, and CANN Judge grading problems for each course |
| **Phase 4** | Pending | Pilot teaching and iteration | University pilot runs, student feedback collection, and content refinement |
| **Phase 5** | Pending | Full-scale rollout | Official course release, faculty training, and learning community building |

---

## 6. Further Learning References

| Resource | Link | Purpose |
|------|------|------|
| CANN Community Portal | <https://gitcode.com/cann> | CANN open-source community for all source code and documentation |
| Ascend C API Implementations & Samples | <https://gitcode.com/cann/asc-devkit> | API source code, API usage examples, and reference operator implementations |
| Ascend C Programming Guide | <https://asc.gitcode.com> | Programming model, API usage, and best practices |
| CANN Domain Operator Samples Repository | <https://gitcode.com/cann/cann-samples/tree/master/Samples/> | Reference operator implementations across application domains |
| CANN Learning Hub | <https://gitcode.com/cann/cann-learning-hub/> | Full-stack tutorials and Notebook exercises (primary practice platform) |
| Textbook: *Ascend C Heterogeneous Parallel Programming* | <https://gitcode.com/HIT1920/AscendCBook> | Textbook on heterogeneous parallel programming |
