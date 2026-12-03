# *China's Chips Behind AI: Domestic AI Chips and Intelligent Computing* — Course Syllabus

> **V3 Polished Final Edition**: Restructured based on the *China's Chips Behind AI: Domestic AI Chips and Intelligent Computing* course syllabus (edited by Sheng Shuran et al.) and finalized for general education — sessions are organized along a **four-module logical arc** (AI Wave → Computing Foundation → Industry & Landscape → Challenges & Future). Content overlap between the original Chapters 3 and 4 has been eliminated (the Da Vinci architecture and Ascend chip family are consolidated into Session 4, while Session 3 focuses on general computing power concepts).
> Course Positioning: A **"Replace the Chip, Keep the Course"** co-developed standalone general-education course in the Traditional Courses Catalog — emphasizing conceptual understanding over coding, hands-on experience, and critical thinking, **with no low-level programming or operator development**; co-taught by university faculty and industry mentors, with technology ethics and civic responsibility themes woven into Sessions 6, 7, and 8 (AI for Good, industrial self-reliance, and youth responsibility).
> Lab Environment — **"Any internet-connected computer lab suffices"**: GitCode online Notebooks (pre-integrated NPU + CANN image, free) + Huawei Cloud ModelArts + Ascend Community + Coze agent platform, requiring zero installation and zero local setup.

## 1. Basic Course Information

| Item | Details |
|------|---------|
| **Course Type** | Core General Education Course (AI Literacy & Technology Awareness) |
| **Target Audience** | Undergraduate students across all majors (primarily non-CS majors), zero prerequisites |
| **Hours & Credits** | 16 class hours / 8 sessions (2 class hours per session), recommended 1 credit |
| **Prerequisites** | None — involves no low-level programming or operator development |
| **Semester** | Academic Year 2026–2027, Spring Semester (Semester 2) |
| **Teaching Team** | Sheng Shuran, Ren Juhui, TBD / Huawei Technologies Co., Ltd. (university-industry co-teaching, with industry mentors leading hands-on labs) |
| **Lab Environment** | Any internet-connected computer lab; GitCode online Notebooks (NPU + CANN image), Huawei Cloud ModelArts, Ascend Community, Coze agent platform; selected activities can also be completed on smartphones/tablets |
| **Teaching Approach** | Case-based lectures + one-click interactive labs + structured discussions, emphasizing "understanding, practical usage, and critical thinking" |

## 2. Logical Arc

In one sentence: **From "visible AI," to "invisible computing power," to "the position and future of China's chips."**

| Module | Sessions | Core Question |
|--------|----------|---------------|
| Module 1: The AI Wave & Application Paradigms | Sessions 1–2 | What can AI do today? How does it evolve from LLMs to AI agents? |
| Module 2: Computing Engines & Domestic Foundation | Sessions 3–5 | Why is computing power critical? How do Ascend + CANN form China's domestic chip foundation? |
| Module 3: Industry Empowerment & Global Landscape | Sessions 6–7 | Where is AI applied? What does the global computing power competition look like? |
| Module 4: Challenges & the Future | Session 8 | What is still missing in domestic AI computing? Where is the future headed? |

## 3. Course Objectives

- **Knowledge Objectives**: Understand core concepts of LLMs, generative AI, and AI agents; establish an integrated "Data–Algorithm–Computing Power" cognitive framework; understand the roles and relationship between Ascend chips and the CANN software stack.
- **Skill Objectives**: Experience AI applications on no-code platforms; complete a one-click LLM deployment and chat test on Ascend compute; conduct preliminary analyses of AI industry developments.
- **Competency Objectives**: Develop an objective understanding of domestic AI chips and the intelligent computing ecosystem, strengthening technological confidence, data security awareness, and a sense of responsibility for AI for Good.

## 4. Detailed 8-Session Syllabus

### Session 1: LLMs & Generative AI — The Present Tense of the AI Wave
| Item | Details |
|------|---------|
| **Core Question** | Why can AI suddenly "write, draw, and converse"? |
| **Key Topics** | ① Brief history of AI: Turing Test → Expert Systems → Deep Learning → Generative AI; ② Three pillars of AI: Data, Algorithms, Computing Power; ③ Generative AI capability map: text, image, audio, video, code; ④ Overview of mainstream LLMs: GPT, Gemini, DeepSeek, Qwen, Doubao, etc.; ⑤ Capability boundaries: hallucinations, knowledge freshness, and trustworthiness |
| **Interactive Activity** | "First AI Experience": Use a conversational AI tool to draft a self-introduction and generate themed images; critically evaluate the reliability of AI outputs |
| **Format** | Lecture + Demo + Hands-on Experience |

### Session 2: From LLMs to AI Agents — From "Talking" to "Getting Things Done"
| Item | Details |
|------|---------|
| **Core Question** | What is the difference between an LLM and an AI agent? How does AI autonomously complete tasks? |
| **Key Topics** | ① An LLM is the "brain," whereas an AI agent is "brain + memory + hands/feet (tools)"; ② Agent capability chain: intent understanding → task planning → tool invocation → action execution → iterative feedback; ③ Shift from Generative AI to Agentic AI; ④ Industry cases: financial outbound calls, equipment O&M, office assistants; ⑤ Introduction to embodied AI: agents entering robotics |
| **Interactive Activity** | Build a simple task-oriented agent on a platform such as Coze to observe task decomposition and tool calling; discuss "Which jobs will AI agents transform?" |
| **Format** | Lecture + Platform Practice + Group Discussion |

### Session 3: The Engine of AI — Computing Power & Heterogeneous Computing
| Item | Details |
|------|---------|
| **Core Question** | Why does AI require specialized computing chips? |
| **Key Topics** | ① Scale of compute demand for LLM training and inference (order-of-magnitude intuition); ② Division of labor among CPU, GPU, and NPU: "generalist vs. specialist"; ③ Heterogeneous computing: assigning each compute unit to what it does best; ④ Computing infrastructure: data centers, supercomputers, cloud computing, supernodes; ⑤ Compute metrics: FLOPS, device/host memory, interconnect bandwidth (conceptual) |
| **Interactive Activity** | Watch chip architecture animations; compare runtime of the same task on CPU vs. NPU (one-click run in a `cann-learning-hub` online Notebook); discuss "What would happen to smartphones and data centers without AI chips?" |
| **Format** | Lecture + Visual Demo + Analogy-Based Interaction |

### Session 4: Ascend Hardware & CANN Software — Two Sides of the Computing Foundation
| Item | Details |
|------|---------|
| **Core Question** | How do the "hardware" and "software" of China's AI chips work together? |
| **Key Topics** | ① Hardware side: Ascend AI chips and the Da Vinci architecture — Cube, Vector, and Scalar compute units, and the Ascend chip family; ② Software side: CANN as the "translator" bridging chips and frameworks, with its layered architecture (application layer, graph engine, operator library, Runtime); ③ Hardware-software co-design: compatibility with mainstream frameworks such as PyTorch and MindSpore; ④ Significance of both sides: great hardware requires great software to unleash its computing power; ⑤ The role of Ascend + CANN in China's domestic AI ecosystem |
| **Interactive Activity** | Interpret the hardware-software co-design architecture diagram; inspect CANN version and device info in a Notebook (`quick_start/cann_basics/02_what_is_npu` / `03_what_is_cann`); discuss "Why is great software still essential even when you have great hardware?" |
| **Format** | Lecture + Architecture Diagram Walkthrough + Discussion |

### Session 5: CANN Open-Source Ecosystem & Out-of-the-Box Deployment — Deploy an LLM Yourself ⭐ Course Highlight
| Item | Details |
|------|---------|
| **Core Question** | Can non-CS students deploy an LLM themselves? |
| **Key Topics** | ① Why open source: empowering developers and co-building the ecosystem; ② What CANN has open-sourced: source repositories, model zoos, samples, tools, and commercial best practices; ③ Milestone: Ascend became the **first Chinese hardware officially supported by PyTorch**, with `torch_npu` open-sourced; ④ Out-of-the-box readiness: online Notebooks, pre-built images, model libraries; ⑤ Deployment workflow: select model → allocate compute → launch service → chat test (conceptual, no coding) |
| **Core Lab** | **One-Click LLM Deployment**: On a GitCode NPU Notebook (CANN image, using `quick_start/first_llm_inference/01_qwen3_npu_inference_baseline.ipynb`) or ModelArts, select a pre-configured LLM (e.g., Qwen / DeepSeek), launch an inference service, run interactive chat tests via a Web UI, and observe resource utilization and deployment logs. Zero coding required, with TA support throughout |
| **Format** | Lecture + One-Click Deployment Lab + Result Showcase |

### Session 6: AI Empowering Every Industry — Industrial Applications & AI for Science
| Item | Details |
|------|---------|
| **Core Question** | How does AI create value in real-world industries? |
| **Key Topics** | ① AI + Healthcare: medical imaging screening, assisted diagnosis, health assistants; ② AI + Finance: intelligent risk control, customer service, credit due diligence; ③ AI + Manufacturing: automated visual inspection, predictive maintenance, digital workers; ④ Overview of AI in education, transportation, and energy; ⑤ AI for Science: scientific foundation models, protein structure prediction, materials screening, weather forecasting; ⑥ Common deployment factors: data quality, domain knowledge, security and compliance |
| **Interactive Activity** | In groups, analyze the value and risks of one industry scenario; complete a small industry-related task using AI tools |
| **Format** | Case Study Lecture + Group Discussion + Tool Practice |

### Session 7: AI Chip Industry Landscape & Compute Competition — China's Chips in Global Perspective
| Item | Details |
|------|---------|
| **Core Question** | What is the global compute race truly competing over? Where do China's chips stand? |
| **Key Topics** | ① Major players: NVIDIA, AMD, Intel, Google TPU, Huawei Ascend, Cambricon, etc.; ② Dimensions of competition: chip performance, software ecosystem, developer base, process node, energy efficiency; ③ Ecosystem moat: why CUDA succeeded and the ToB / ToD ecosystem logic; ④ Export controls and domestic substitution: why autonomous and controllable compute matters; ⑤ Computing infrastructure race: data centers, supernodes, cloud compute |
| **Interactive Activity** | Sketch a simplified global AI chip landscape map; debate "Is the biggest bottleneck for domestic AI chips hardware or software ecosystem?" |
| **Format** | Lecture + Debate + Industry Analysis |

### Session 8: Challenges & Future of Domestic AI Compute — Technology, Ecosystem & Responsibility
| Item | Details |
|------|---------|
| **Core Question** | What is still missing in domestic AI computing? Where is the future headed? |
| **Key Topics** | ① Technical challenges: performance, fabrication process, power consumption, and thermal dissipation; ② Ecosystem challenges: software stack maturity, developer habits, framework compatibility; ③ Adoption challenges: deployment cost, data security, talent shortage; ④ Future trends: multimodality, AI Agents, embodied AI, green computing, supernodes; ⑤ AI for Good & youth responsibility: how to participate in developer communities, certifications, competitions, and open-source contributions |
| **Interactive Activity** | Group presentations of "AI + My Major" proposals or domestic compute observation reports, with peer review; full-course synthesis of the "Data–Algorithm–Compute–Chip–Ecosystem" knowledge chain |
| **Format** | Proposal Showcase + Peer Review + Instructor Feedback |

## 5. Assessment Methods

| Component | Weight | Description |
|-----------|--------|-------------|
| Class Participation & Interaction | 20% | Attendance, discussions, and participation in platform activities |
| Hands-on Lab Assignments | 30% | Includes Session 5 "One-Click LLM Deployment," AI agent experience, and industry case analysis (graded across Easy/Medium/Hard tiers on "Observe–Record–Explain," not on coding) |
| Industry Observation Essay | 20% | A ~600-word analytical essay on AI chips or global computing power competition |
| Group Proposal Presentation | 30% | Session 8 presentation of an "AI + My Major" concept or domestic compute observation report (**proposal / report only, not a software development project**) |

## 6. Teaching Recommendations

1. **Black-Box & Analogy-Driven**: Treat LLMs and chip architectures as "black boxes," lowering the barrier to entry through analogies, animations, and architecture diagrams;
2. **Spotlight the Signature Lab**: Session 5 ("One-Click LLM Deployment") is the course highlight; assign TAs to provide full-session support;
3. **Discipline-Tailored Cases**: Humanities focus on AI writing and content creation; economics/management on decision-making and finance; STEM on AI + major-specific applications; medicine on assisted diagnosis;
4. **Continuous Updates**: Because AI chips and the CANN ecosystem evolve rapidly, refresh industry cases and data every semester;
5. **Hardware Requirements**: Any internet-connected computer lab suffices, and selected activities can be completed on smartphones or tablets;
6. **University-Industry Collaboration**: Industry mentors co-teach Sessions 4, 5, and 7 (architecture, deployment, industry landscape), and the industry partner provides cloud compute quotas for hands-on labs.

## 7. Further Learning Resources

| Resource | Link | Purpose |
|----------|------|---------|
| CANN Learning Hub | <https://gitcode.com/cann/cann-learning-hub/> | Primary lab platform (`quick_start` online Notebooks for Sessions 3, 4, and 5) |
| CANN Open-Source Community | <https://gitcode.com/cann> | Full-stack open-source repositories and community updates (Sessions 5 and 7) |
| cann-recipes-infer | <https://gitcode.com/cann/cann-recipes-infer> | LLM inference recipe repository (reference materials for Sessions 6 and 8) |
| `torch_npu` Open-Source Project | <https://gitcode.com/cann/torch_npu> | Open-source Ascend backend for PyTorch (extension for Session 4) |
| Ascend Community | <https://www.hiascend.com> | Online experiences, certifications, and Ascend AI bootcamps |
| CANN Operator Samples Repository | <https://gitcode.com/cann/cann-samples/tree/master/Samples/> | Self-study for advanced learners |
| Textbook: *Ascend C Heterogeneous Parallel Programming* | <https://gitcode.com/HIT1920/AscendCBook> | Next step for students interested in deep-dive operator development |
