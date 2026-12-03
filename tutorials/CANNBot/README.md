# CANNBot Operator Development Course

This tutorial series teaches developers how to use CANNBot (an AI Agent team built specifically for Ascend NPU development) to accomplish operator development: from delivering your first operator, to understanding workflow mechanisms, to independently directing the Full Edition workflow in practice and contributing back to the ecosystem. Operator code is written and fixed by the AI team, while developers focus on direction and decision-making. For instructor-led sessions, materials can be adapted into a half-day course (intensive coverage of Stages 1–2) or a full-day foundation course (extended hands-on practice for Stages 1–2). This README follows the self-study path.

- **Stage 1 · Beginner** (`01_basics/`, ~1h): Get to know coding Agents and deliver your first operator `add_custom` using the lightweight Flash Edition.
- **Stage 2 · Intermediate** (`02_core_workflows/`, ~1.5h core + optional topic tracks): Understand the Full Edition workflow mechanisms, following a single `xlog1py` operator end-to-end across development, tuning, and repository submission.
- **Stage 3 · Advanced** (`03_advanced_path/`, ~6.5h self-study): Direct the Full Edition workflow to deliver `gelu_approx` (an 8-step computation chain), completing the full loop of generation, debugging, optimization, and contributing back as a Skill.

## Prerequisites

- No prior Agent or operator development experience is required; Stage 1 starts from scratch.
- Basic Python familiarity is recommended; learners who want to systematically study manual Ascend C development can pair this with the [Ascend C Operator Development Tutorial Series (Direct Kernel Invocation)](../ascendc_operator_development_light/README.md).
- Stage 3 requires completing Stages 1–2 (or equivalent experience), plus **Node.js ≥ 20.11 and tmux** (required by the Full Edition harness).

## Hardware and Software Requirements

| Item | Requirement |
| --- | --- |
| Supported Hardware | Atlas A2 / A3 Training / Inference Series Products |
| CANN Version | 9.0.0 and above (course verified on CANN 9.1) |
| CLI Tool | Any of OpenCode / Claude Code / Codex / Trae (this course uses OpenCode as the example); Linux / macOS, or Windows via WSL2 ([native install script](https://gitcode.com/cann/cannbot-skills/blob/master/install.ps1)) |
| Python | 3.11 |
| Node.js / tmux | Required for Stage 3 (Node.js ≥ 20.11) |

## Online Experience Environments

| Environment | Image Template / Version | Python Kernel | Notes |
| --- | --- | --- | --- |
| cann-learning-hub Online Notebook | cann_9.0.0_py3.11-A2-arm | Python 3.11.15 | Notebooks can be opened and run directly ([Example: 01.01](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/CANNBot/01_basics&scanFilePath=tutorials/CANNBot/01_basics/01.01_cannbot_basics.ipynb)) |
| CANNLab Cloud Dev Environment | cann_9.0.0_py3.11-A2-arm | Python 3.11 | Refer to the [CANNLab Environment Experience Guide](https://gitcode.com/cann/cann-learning-hub/blob/master/docs/CANNLab_env_experience_guide.md) to create an environment and run notebooks |

> **Note:** For local environments, install the compatible CANN software and CLI tool yourself; see the [CANN Installation Guide](https://www.hiascend.com/document).

## Course Structure

### Stage 1: Meet CANNBot & Deliver Your First Operator (`01_basics/`)

| Notebook | Contents |
|---|---|
| [01.01 Introduction to CANNBot](./01_basics/01.01_cannbot_basics.ipynb) | Coding Agents vs. Chat AI; three-layer architecture and workflows; six-repository ecosystem |
| [01.02 Your First Operator](./01_basics/01.02_flash_workflow.ipynb) | Four-step Flash Edition setup; five elements of task specification; `add_custom` hands-on and accuracy verification |
| [01.03 Daily Workflows & Community](./01_basics/01.03_capabilities_and_community.ipynb) | Debugging and performance entry points; five development paths; `cann-bench` evaluation; four contribution entry points |

### Stage 2: Understand Mechanisms & Deepen Your Path (`02_core_workflows/`)

| Notebook | Contents |
|---|---|
| [02.01 Full Edition Workflow](./02_core_workflows/02.01_complete_workflow.ipynb) | Workflow selection and three core design principles; curated 3.6-hour `xlog1py` walkthrough |
| [02.02 Performance Tuning](./02_core_workflows/02.02_performance_optimization.ipynb) | Three tuning principles and action templates; 16-case profiling log; requirement evolution and stopping criteria |
| [02.03 Collaborative Submission](./02_core_workflows/02.03_gitcode_collaboration.ipynb) | Eight PR steps and five red lines; AI boundary framework; course wrap-up |

### Stage 3: Advanced Self-Study Practice (`03_advanced_path/`)

The main operator is `gelu_approx` (core LLM FFN activation, an 8-step computation chain). This stage focuses on direction: the AI team writes and fixes the operator code, while the developer directs the team, interprets results, and makes decisions. Hands-on materials are centralized in `src/` (`gelu` defect-injection project, profiling scripts and hardware baselines, Skill addition samples, requirement cards); see the opening of 03.01 for environment self-checks and known environment pitfalls.

| Notebook | Contents |
|---|---|
| [03.01 Transition & Generation](./03_advanced_path/03.01_operator_generation.ipynb) | Three-operator comparison; precision budget; Lab A `gelu` delivery |
| [03.02 Multi-Dimensional Debugging](./03_advanced_path/03.02_operator_debug.ipynb) | Symptom triage × root-cause layering; fixing three injected pitfalls |
| [03.03 Performance Engineering](./03_advanced_path/03.03_performance_engineering.ipynb) | Arithmetic intensity; four-step pipeline analysis; optimization loop |
| [03.04 Contributing Back & Capstone](./03_advanced_path/03.04_skill_and_assessment.ipynb) | Skill engineering; four-deliverable acceptance; capability map |

## Slides (`slides/`)

| No. | Topic | Slides |
|---|---|---|
| 01 | CANNBot Kickoff Talk (2–2.5h instructor-led, including `abs` operator hands-on) | [01_cannbot_start.pdf](./slides/01_cannbot_start.pdf) |
| 02 | Ascend C Operator Development Practice (four-role collaboration, seven-step pipeline, Softmax hands-on) | [02_ascend_c_operator.pdf](./slides/02_ascend_c_operator.pdf) |
| 03 | PyPTO Operator Development Practice (orchestrator + 8 subagents, 5.9× tuning log) | [03_pypto_operator.pdf](./slides/03_pypto_operator.pdf) |
| 04 | TileLang-Ascend Operator Development (DSL, design / code generation / code review) | [04_tilelang_operator.pdf](./slides/04_tilelang_operator.pdf) |
| 05 | Automated Vector Operator Generation with RegBase (910→950 generational migration, GELU hands-on) | [05_vector_regbase.pdf](./slides/05_vector_regbase.pdf) |
| 06 | Vector Sorting Operator Performance Optimization (msProf bottleneck analysis, v1→v8 optimization history) | [06_vector_sort_opt.pdf](./slides/06_vector_sort_opt.pdf) |
| 07 | SIMT Single-Instruction Multi-Thread Operators (Warp scheduling, four-layer interception delivery system) | [07_multi_thread_operator.pdf](./slides/07_multi_thread_operator.pdf) |
| 08 | Harness Engineering (CP gating, machine-verified specs, evidence reconciliation) | [08_harness_engineering.pdf](./slides/08_harness_engineering.pdf) |
| 09 | End-to-End Operator Testing (five testing workflows, golden generation, three-layer issue isolation) | [09_operator_testing.pdf](./slides/09_operator_testing.pdf) |

## Reference Links

- [cannbot-skills Repository](https://gitcode.com/cann/cannbot-skills): Hosts Skills and Agents, [Installation Guide](https://gitcode.com/cann/cannbot-skills/blob/master/docs/installation-guide.md)
- [cannbot Main Repository](https://gitcode.com/cann/cannbot): Full Edition plugin v3.0.0 (Stage 3 hands-on target); version pinned at `cann/cannbot` @ `7cf1845` · `cann/cannbot-skills` @ `94216ba2` (2026-09-30)
- [Ascend C Operator Development Tutorial Series](../ascendc_operator_development/README.md) · [Direct Kernel Invocation Edition](../ascendc_operator_development_light/README.md): Manual development and beginner onboarding
- [PyPTO Operator Development Tutorial Series](../pypto_development/README.md)
