# CANN Curriculum System Master Plan

> A full-stack CANN curriculum design catalog built on **Atomic Courses as foundational building blocks**, supporting three primary curriculum formats—**Bootcamps**, **Regular Courses** (Traditional Disciplinary Courses and New CANN Courses), and **CANN Textbooks**—covering a complete learning pathway from short-term intensive training to university credit courses, and from beginner to expert. All five sections are self-contained and kept aligned with the `cann-learning-hub` standard course package.

---

## I. Curriculum System Overview

### 1.1 Core Philosophy: Atomic Courses as the Foundation

**Atomic Courses** serve as the foundational building blocks of the entire CANN curriculum system, organized across **4 technical stack layers × 3 difficulty levels** (123 courses in total). Each atomic course can independently support a single lecture session (45–90 minutes) with standalone learning objectives, core content, hands-on practice projects, and assessment criteria.

All four curriculum formats are assembled, excerpted, or pedagogically adapted from atomic courses:

| Curriculum Format | Relationship to Atomic Courses | Assembly Method |
|---------|----------------|---------|
| **Bootcamps** | Excerpted from atomic courses | Selects beginner-level atomic courses from layers L1/L4, restructured into two-day/two-week intensive training schedules paired with high-intensity hands-on practice |
| **Traditional Disciplinary Courses** | Pedagogical adaptation of atomic courses | Integrates L4 architecture/operator atomic courses into traditional university courses (Computer Architecture, Computer Organization, Parallel Computing, etc.) via modular units, comparative case studies, or lab replacements |
| **New CANN Courses** | Assembled from atomic courses | Each course is assembled chapter-by-chapter from 10–30 atomic courses, emphasizing cross-chapter continuity and culminating in a capstone project |
| **New CANN Textbooks** | Systematized from atomic courses | Organizes atomic course content systematically in textbook format to establish a comprehensive knowledge framework and pedagogical progression |

### 1.2 Five-Section Architecture

| Section | Positioning | Relationship to Atomic Courses | Scale | Detailed Syllabus |
|------|------|--------------|---------|---------|
| **00 Atomic Courses** | **Foundational Building Blocks**: Atomic-granularity courses across 4 stack layers × 3 difficulty levels | System foundation | 123 courses | [Atomic Courses Master Outline](./00_atomic_courses/README.md) |
| **01 Bootcamps** | Short-term intensive camps: 1-day / 2-day / 2-week / 4-week progressive tracks from quick onboarding to end-to-end practice | **Excerpted** from atomic courses | 1-day ≈6.5h / 2-day ≈16h / 2-week ≈60h / 4-week ≈120h | [Bootcamp Curriculum Overview](./01_bootcamp/README.md) |
| **02 Traditional Disciplinary Courses** | Disciplinary integration: Embedding CANN knowledge into traditional university credit courses ("swap the chip, keep the course") | **Pedagogically adapted** from atomic courses | **11 course syllabi completed** (Three-Act Architecture / Computer Organization / Hardware Security / Parallel Computing / Digital Systems / Real-Time Systems / Computer Networks / AI Chips / AI General Education / Domestic AI Chips / CANN Fundamentals) + Master Integration Plan | [Traditional Disciplinary Courses Catalog](./02_traditional_courses/README.md) |
| **03 New Courses** | University credit courses: Six systematic courses | **Assembled** from atomic courses | Six courses: 2 scheduled + 4 planned | [New CANN Courses Summary](./03_new_courses/README.md) |
| **04 Textbooks** | Classic books: Dual textbooks supporting the curriculum system | **Systematized** from atomic courses | Textbook 1 + Textbook 2 | [CANN Textbooks Overview](./04_new_books/README.md) |

### 1.3 Atomic Course Support Architecture

```
┌───────────────────────────────────────────────────────────────────────────┐
│                   Atomic Courses (00) — System Foundation                 │
│             123 Building Blocks (4 Stack Layers × 3 Levels)               │
│  ┌─────────────┬─────────────┬──────────────┬──────────────────────────┐  │
│  │ L1 Apps     │ L2 Framework│ L3 Accel Libs│ L4 Prog · Comp · NPU Arch│  │
│  │ (44 courses)│ (30 courses)│ (13 courses) │       (36 courses)       │  │
│  └─────────────┴─────────────┴──────────────┴──────────────────────────┘  │
└────────────────────────────────────┬──────────────────────────────────────┘
                                     │ Supports (Excerpt / Adapt / Assemble / Systematize)
          ┌──────────────────────────┼──────────────────────────┐
          │                          │                          │
┌─────────▼──────────┐    ┌──────────▼──────────┐    ┌──────────▼──────────┐
│   Bootcamps (01)   │    │  Traditional (02)   │    │  New Courses (03)   │
│  Excerpted Atomic  │    │   Adapted Atomic    │    │  Assembled Atomic   │
│ ┌────────────────┐ │    │ ┌─────────────────┐ │    │ ┌─────────────────┐ │
│ │ 4 Progressive: │ │    │ │ Three-Act (P0)  │ │    │ │ AI Arch    64h  │ │
│ │ 1d/2d/2w/4w    │ │    │ │ Org / Parallel /│ │    │ │ Data Intel 32h  │ │
│ │ 6.5h → 120h    │ │    │ │ HW Sec / Digital│ │    │ │ Accel Comp 32-48│ │
│ │ Capstone:      │ │    │ │ RT / Net / Chip │ │    │ │ Data Sci  24-32h│ │
│ │ sigmoid →      │ │    │ │ AI Gen / CN Chip│ │    │ │ Deep Learn 32-48│ │
│ │ add_rms_norm → │ │    │ │ CANN Intro (11) │ │    │ │ Gen AI     32h  │ │
│ │ Full-Net Opt   │ │    │ └─────────────────┘ │    │ └─────────────────┘ │
│ └────────────────┘ │    └─────────────────────┘    └─────────────────────┘
└────────────────────┘
                                     │
                                     │ Systematize
                  ┌──────────────────▼──────────────────┐
                  │           Textbooks (04)            │
                  │     Systematized Atomic Courses     │
                  │ ┌─────────────────────────────────┐ │
                  │ │ Textbook 1: Ascend C Parallel   │ │
                  │ │ Programming (↔ Course 3 / Camp) │ │
                  │ ├─────────────────────────────────┤ │
                  │ │ Textbook 2: AI Chips & Systems  │ │
                  │ │ (↔ Three-Act Arch / Course 1)   │ │
                  │ └─────────────────────────────────┘ │
                  └─────────────────────────────────────┘
```

---

## II. Detailed Overview of the Five Sections

### 2.1 00 Atomic Courses (System Foundation)

**Positioning**: The foundational building blocks of the curriculum system, organized across four technical stack layers (Applications / AI Frameworks / Acceleration Libraries / Programming, Compilation & NPU Architecture) × three difficulty levels (Beginner / Intermediate / Advanced). Each atomic course independently supports a 45–90 minute class session and serves as the shared content source for Bootcamps, Traditional Disciplinary Courses, New CANN Courses, and Textbooks.

**Scale**: 123 courses
- **L1 Application Layer**: 44 courses (Deep Learning / Computer Vision / Generative AI / Large Language Models / Scientific Computing / Recommender Systems)
- **L2 AI Framework Layer**: 30 courses (Framework Fundamentals / Training Techniques / Inference Techniques / Graph Frameworks / Advanced Topics; including CANN Training & Inference Beginner/Intermediate/Advanced L2-20~25, Graph Frameworks L2-26~28, Ascend AI Industry Ecosystem L2-29)
- **L3 Acceleration Libraries**: 13 courses (Aclnn / GE / Communication Libraries / C++ Parallel Algorithms / Python Acceleration Libraries)
- **L4 Programming · Compilation · NPU Architecture**: 36 courses (Ascend C / PyPTO / TileLang / PyAsc / CANNBot / NPU Architecture)

**Support for Other Sections**:
- Bootcamps: Excerpts beginner-level atomic courses such as L1-25/26, L1-31, L4-01/07, L4-14, and L4-45
- Traditional Disciplinary Courses: Pedagogically adapts L4-47/48/49 (NPU Architecture) into the Three-Act Computer Architecture series
- New Courses: Each course is assembled from 10–30 atomic courses (e.g., Course 3 assembles L4-01~17/31~35/45~46 and L3-01~13)
- Textbooks: Systematically organizes atomic course content into textbook chapters
- Recommender Systems: L1-42~44 (CTR/DIN/DSSM → Auto-Fusion Optimization → Multi-NPU Tuning + Custom Operators)
- CANN Training / Inference / Graph Frameworks: L2-20~28 (CANN Training & Inference Beginner/Intermediate/Advanced + Graph Frameworks Beginner/Intermediate/Advanced), L2-29 (Ascend AI Industry Ecosystem)

**Detailed Syllabus**: [Atomic Courses Master Outline](./00_atomic_courses/README.md)

---

### 2.2 01 Bootcamps (Excerpted Atomic Courses)

**Positioning**: Short-term intensive training camps designed for beginners with zero prior background, competition newcomers, and cross-domain developers transitioning to Ascend, rapidly building CANN development proficiency through intensive theory + hands-on practice. **Four progressive camps** with a shared lineage of capstone operators that advance across tiers.

**Relationship to Atomic Courses**: Excerpts introductory atomic courses from L1 (Application Layer) and L4 (Programming & Architecture), reorganized to fit intensive camp pacing with high-intensity labs.

**Scale**:
- **1-Day Camp**: ≈6.5 hours (2.5h theory + 1h lab + 2–3h capstone assignment), 4 lectures; capstone operator `sigmoid` (required) + `add_rms_norm` functional bring-up (optional)
- **2-Day Camp**: ≈16 hours (7h theory + 7h lab), 6 lectures; capstone operator `add_rms_norm` (Qwen3-1.7B scenario) + optional PyTorch integration / performance optimization
- **2-Week Camp**: ≈60 hours (20h theory + 40h lab), 18 sessions; capstone dual operators `add_rms_norm` + `quant_matmul` + **required PyTorch integration** + optional optimization
- **4-Week Camp**: ≈120 hours (35h theory + 55h lab + 30h capstone project), 28 sessions; covers **end-to-end training & inference + all operator types (vector / matrix / fused) + AclGraph/GE graph integration + community tasks**

**Curriculum Structure**:
- 1-Day Camp: 4 lectures (AI Fundamentals → LLM Deployment → CANNBot → Capstone Sprint)
- 2-Day Camp: 6 lectures (AI Fundamentals → LLM Deployment → Inference Optimization → Ascend C Vector Operators → PyTorch Integration + CANNBot → Capstone Assignment)
- 2-Week Camp: 18 sessions (extends the 2-Day Camp with matrix operators, fused operators, debugging & tuning, multi-NPU communication, etc.)
- 4-Week Camp: 28 sessions (extends the 2-Week Camp with graph integration, end-to-end training & inference pipelines, and open-source community practice)

**Detailed Syllabus**: [Bootcamp Curriculum Overview](./01_bootcamp/README.md) (includes all four syllabi: 1-day / 2-day / 2-week / 4-week)

---

### 2.3 02 Traditional Disciplinary Courses (Pedagogical Adaptation of Atomic Courses)

**Positioning**: Integrates CANN/Ascend knowledge into traditional university credit courses using a "swap the chip, keep the course" strategy—the core syllabus of the traditional course remains intact, while CANN is plugged in as modular units, comparative case studies, or lab replacements, enabling adoption by instructors with zero or minimal curriculum overhaul.

**Relationship to Atomic Courses**: Pedagogically adapts L4 architecture and operator atomic courses for integration into traditional university courses (Computer Architecture, Computer Organization, Parallel Computing, etc.) via modular units, comparative case studies, or lab replacements.

**Scale**: **11 course syllabi completed**, all following a unified eight-chapter structure (Basic Info / Objectives & Content Plan / Prerequisites / Teaching Schedule & Lecture Notes / Per-Session Labs / Exercises & Assignments / Study Advice / References):

| Category | Course | Integration Mode | Detailed Syllabus |
|------|------|---------|---------|
| **P0 Core Track** | Computer Architecture (Three-Act Series 3×135') | M2/M5 Core Lecture Integration | [computer_architecture.md](./02_traditional_courses/computer_architecture.md) |
| **P0 Core Track** | Computer Organization (Dual-Edition Parallel Adaptation) | M2/M5 + Special Topic Lectures | [computer_organization.md](./02_traditional_courses/computer_organization.md) |
| **P0 Core Track** | Parallel Computing (48 Credit Hours, Benchmarked to ECE408) | M2 + Lab Integration | [parallel_computing.md](./02_traditional_courses/parallel_computing.md) |
| Disciplinary Integration | Computer Architecture and Hardware Security (64 Credit Hours) | M2 + Lab Integration | [computer_architecture_and_hardware_security.md](./02_traditional_courses/computer_architecture_and_hardware_security.md) |
| Disciplinary Integration | Digital System Design / Real-Time System Design / Computer Networks | M2 Modular Unit Embedding | Individual files |
| General Education | AI General Education (75-Slide Deck) / Domestic Chips Behind AI (16 Credit Hours) / AI Chip Technology (48 Credit Hours) / Introduction to CANN Fundamentals (16 Credit Hours) | ● Full Course / Co-Developed | Individual files |
| Master Plan | Traditional Disciplinary Course Integration Master Plan | Cross-Disciplinary Planning | [traditional_course_integration_plan.md](./02_traditional_courses/traditional_course_integration_plan.md) |

**Integration Modes**:
- M2 Modular Unit Embedding: Inserts 1–3 NPU/CANN units into a traditional course
- M3 Lab Replacement: Keeps course topics unchanged while reimplementing labs in Ascend C
- M4 Tool Transparency: Does not teach CANN explicitly, but runs training/labs on NPU by default
- M5 Textbook Infusion: Incorporates NPU chapters into mainstream domestic textbooks and lecture notes

**Detailed Syllabus**: [Traditional Disciplinary Courses Catalog](./02_traditional_courses/README.md)

---

### 2.4 03 New Courses

**Positioning**: Systematic university credit courses covering a complete learning path from AI computing architecture to industry applications. Each course is authored as a standalone syllabus emphasizing cross-chapter continuity, with dual-platform exercises for every chapter in addition to a capstone project.

**Relationship to Atomic Courses**: Each course is assembled chapter-by-chapter from 10–30 atomic courses, with each chapter corresponding to 1–3 atomic courses.

**Scale**: Seven courses (six systematic courses + one general-education gateway course)

| # | Course Title | Credit Hours | Status | Primary Assembled Atomic Courses | Detailed Syllabus |
|---|---------|------|------|----------------|---------|
| 1 | AI Computing and Neural Network Computing Architecture Practice | 64 (16 weeks) | ✅ Scheduled | L1-22~24/27~30, L2-20~25/29~30, L4-01~17 | [Course Syllabus](./03_new_courses/ai_computing_and_neural_network_architecture_practice/syllabus.md) |
| 2 | Ascend AI and Complex System Data Intelligence | ≈32 (16 weeks) | ✅ Scheduled | L1-22~24/27~30, L2-20~25/29~30, L4-01~17 | [Course Syllabus](./03_new_courses/ascend_ai_and_complex_system_data_intelligence/syllabus.md) |
| 3 | Accelerated Computing | 32–48 | 🆕 Planned | L4-01~17/31~35/45~46, L3-01~13, L1-35 | [Course Syllabus](./03_new_courses/accelerated_computing.md) |
| 4 | Data Science | 24–32 | 🆕 Planned | L1-25~32 (excerpts) + Industry Case Studies | [Course Syllabus](./03_new_courses/data_science.md) |
| 5 | Deep Learning | 32–48 | 🆕 Planned | L1-25~31 | [Course Syllabus](./03_new_courses/deep_learning.md) |
| 6 | Generative AI | 32 | 🆕 Planned | L1-07~24 | [Course Syllabus](./03_new_courses/generative_ai.md) |
| 7 | Understanding AI in Three Questions — Three Lectures on AI General Education | ≈2.25 | ✅ Authored | Reuses L2-30 courseware materials (zero-prerequisite gateway) | [Course Syllabus](./03_new_courses/ai_general_education.md) |

**Detailed Syllabus**: [New CANN Courses Summary](./03_new_courses/README.md)

---

### 2.5 04 Textbooks

**Positioning**: Authoritative books supporting the curriculum system, forming a dual-carrier "Textbook ↔ Course" synergy with the course offerings.

**Relationship to Atomic Courses**: Systematically organizes atomic course content in textbook format to establish a coherent knowledge system and pedagogical progression.

**Scale**: Two textbooks

| # | Textbook Title | Positioning | Status | Corresponding Courses |
|---|---------|------|------------------|---------|
| Textbook 1 | *Ascend C Parallel Programming* | Core textbook on operator programming and parallel computing | ✅ First Draft Completed | Course 3 (Accelerated Computing), Bootcamp Operator Track |
| Textbook 2 | *AI Chips and Systems* | Textbook on AI chip architecture and system design | 🆕 Planned | Traditional Three-Act Architecture, Course 1 Architecture Track |

**Detailed Syllabus**: [Textbooks Overview](./04_new_books/README.md)

---

## III. Curriculum Quality Standards

### 3.1 Courseware Standards

- **Structural Standard**: Each lecture includes a **Hook** (real-world problem/data opening), **Core Content** (60%), **Interactive Checkpoints** (15%), and **Summary & Call to Action** (10%)
- **Title Standard**: Conclusion-driven titles that clearly state the core takeaway of the lesson
- **Visual Standard**: Balanced text and visuals, with core principles illustrated by schematics, architecture diagrams, or flowcharts

### 3.2 Syllabus Standards

- **Standalone Syllabus**: Each course has an independent syllabus covering basic course information, OBE learning objectives, teaching schedule, assessment methods, and learning references
- **Dual-Platform Practice**: Each chapter's hands-on practice pairs `cann-learning-hub` (tutorial exercises) + `CANNJudge` (online judge exercises)
- **Three-Tier Problem Bank**: Each chapter's practice includes **Easy** (guided bring-up) / **Medium** (variant modification) / **Hard** (independent implementation + performance targets) problems

---

## IV. Official Learning Resources

| Resource | Link | Purpose |
|------|------|------|
| CANN Community Portal | <https://gitcode.com/cann> | CANN open-source community for all source code and documentation |
| Ascend C API Implementation & Samples | <https://gitcode.com/cann/asc-devkit> | API source code, API usage examples, and operator reference implementations |
| Ascend C Programming Guide | <https://asc.gitcode.com> | Programming model, API usage, and best practices |
| CANN Operator Domain Samples Repository | <https://gitcode.com/cann/cann-samples/tree/master/Samples/> | Domain-specific operator implementation samples (reference implementations) |
| CANN Learning Hub | <https://gitcode.com/cann/cann-learning-hub/> | Full-stack tutorials and Notebook exercises (hands-on assignment platform) |
| Textbook *Ascend C Heterogeneous Parallel Programming* | <https://gitcode.com/HIT1920/AscendCBook> | Heterogeneous parallel programming textbook |
