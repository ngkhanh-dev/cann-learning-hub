# Community-Contributed Courses

This directory contains CANN courses and tutorials contributed by community developers.

## Contribution Guide

### Directory Structure

Place each contributed course in its own directory:

```
contrib/tutorials/
├── your_course_name/
│   ├── README.md          # Course overview
│   ├── chapter_1/          # Chapter material
│   │   └── notebook.ipynb  # Chapter notebook
│   └── chapter_2/
│       └── notebook.ipynb  # Chapter notebook
└── README.md              # This file
```

### Submission Requirements

1. Include a `README.md` describing the course content and learning objectives.
2. You may include author information such as names and contact details in the overview.
3. Save notebooks in UTF-8.
4. Use relative paths or environment variables in code.
5. Verify that the notebooks run locally before submitting.

### Review Process

1. Fork this repository.
2. Create a course directory under `contrib/tutorials/`.
3. Open a pull request targeting the `master` branch of `cann/cann-learning-hub`.
4. The maintainers will merge the pull request after approval.

## Courses

| Course | Description | Contributors | Contribution date | Status |
| --- | --- | --- | --- | --- |
| [Hands-On Recommender Systems with Torch-RecHub](./torch-rechub) | End-to-end recommender systems using Torch-RecHub, covering CTR ranking, sequential interest modeling, candidate retrieval, multitask learning, experiment tracking, and model export. | Datawhale / Torch-RecHub Community | 2026.05 | ✅ Migrated |
| [Swan LLM Hands-On Course](./swan_llm_course) | Practical LLM course for university students, covering fundamentals, SFT and LoRA fine-tuning, reinforcement learning, inference deployment, and Ascend C performance optimization. | SwanLab / CANN Community | 2026.05 | In development |
| [SwanLab Model Training Case Studies](./swanlab_examples) | Training projects developed by SwanLab and the CANN community, including MNIST, Qwen2.5 LoRA fine-tuning for mathematical problem solving, and Qwen3 supervised fine-tuning for medical applications. | SwanLab / CANN Community | 2026.08 | In development |
| [Data Structures for High-Performance Computing](./data_structure_for_hpc) | Practical work using Ascend NPUs and CANN, covering fundamental data structures, parallel and distributed computing, and Ascend C operator development and optimization. | Beijing Forestry University | 2026.09 | ✅ Published |
| [Embedded AI Computing](./ai_computing_embedded_system) | Full-stack embedded AI development on Huawei Ascend AI processors, covering system deployment, model inference, and performance analysis. | South China University of Technology | 2026.09 | ✅ Published |
| [Project-Based AI Security Case Studies](./ai_security_nuist) | AI security projects covering environment setup, AI-based threat detection, model backdoors and defenses, and face forgery detection. | Nanjing University of Information Science and Technology | 2026.09 | ✅ Published |
| [Deep Learning Labs on Ascend Processors](./ascend_ai_lab) | Labs on image classification training, YOLO training and tuning, edge inference, custom NMS operator development, and DeepSeek LoRA fine-tuning and evaluation. | Harbin Institute of Technology, Weihai | 2026.09 | ✅ Published |
| [Ascend AI Edge–Cloud Collaboration and Multimodal Labs](./ascend_multimodal_practice) | Integrated edge–cloud labs covering vision (YOLO object detection), speech (ASR/TTS), language (LLM LoRA fine-tuning), and a multimodal robotic arm. | Shanghai Jiao Tong University | 2026.09 | ✅ Published |
| [Computer Organization and Architecture](./computer_composition_and_architecture) | Core course with labs on CANN heterogeneous environment verification, ATC model conversion, pyACL inference, and performance analysis. | Huazhong University of Science and Technology | 2026.09 | ✅ Published |
| [Data Structures and Algorithm Design (Computing Labs)](./data_structures_compute) | Computing labs that connect arrays, stacks, queues, graphs, and sorting with Ascend C operator development. | University of Science and Technology of China | 2026.09 | ✅ Published |
| [Intelligent Computing Systems (Machine Learning Systems)](./machine_learning_system) | Course covering PyTorch development and validation, Ascend C operators, hybrid parallel training across multiple devices, model fine-tuning and deployment, and high-concurrency inference serving. | Beihang University | 2026.09 | ✅ Published |
| [NearLink Short-Range Communication System Simulation](./nearlink_sdr_sim) | Software-defined radio simulation labs for NearLink short-range communication. | Huazhong University of Science and Technology | 2026.09 | ✅ Published |
| [Operator Development and Applications](./operator_development_and_application) | Introductory labs covering the Ascend C operator development workflow, from environment setup and operator prototyping through host-side programming, kernel development, and profiling. | East China Normal University | 2026.09 | ✅ Published |
| [Parallel Programming Principles and Practice](./parallel_programming_principles_and_practice) | Parallel programming labs on Ascend covering the BiSheng toolchain, OpenMP, MPI, AscendCL, Ascend C, HCCL, and cluster job deployment. | Beijing Normal University | 2026.09 | ✅ Published |
| [Compiler Principles with PyAsc](./pyasc_compiler_development) | Compiler design using the open-source PyAsc framework, covering the compilation pipeline from the Python frontend through MLIR (ASC-IR) to Ascend C code generation. | Harbin Institute of Technology | 2026.09 | ✅ Published |
| [Intelligent Computing Systems on Chinese AI Platforms (Qwen Operator Development)](./qwen_ops) | Ascend C labs develop and optimize five core Qwen2.5 operators (RMSNorm, RoPE, SwiGLU, GEMM, and GQA) and integrate them for validation with Qwen2.5-0.5B. | Southeast University | 2026.09 | ✅ Published |
| [Parallel Computing in Practice on Kunpeng and Ascend](./parallel_computing_practices_on_kunpeng_ascend) | Parallel and heterogeneous programming on Kunpeng CPUs and Ascend AI processors using ARM NEON SIMD, Pthreads, OpenMP, Ascend C, and AscendCL. | Shenzhen Polytechnic University | 2026.09 | ✅ Migrated |
| [AscendCBook2: Ascend C Heterogeneous Parallel Programming (Second Edition)](./ascendcbook2) | A 20-chapter textbook on heterogeneous computing, Ascend AI processors, CANN, SIMD and SIMT programming in Ascend C, compilation and execution, debugging and tuning, operator case studies, and the development ecosystem. | Harbin Institute of Technology | 2026.11 | In development |

---

If you have questions, open an issue or contact the community maintainers.
