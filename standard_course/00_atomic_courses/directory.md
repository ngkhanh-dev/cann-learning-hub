# Atomic Course Directory Plan (`directory`)

> This directory plan is generated based on the *Atomic Course Design Reference* (`ref/atomic_courses.md`). The course list and numbering (`Lx-yy`, **134 courses** in total) are aligned with the master syllabus [README.md](./README.md) in the same directory (the Framework Layer was standardized, reorganized, and expanded from 21 courses in the reference document to 30 courses; the Ascend C track was consolidated from 30 dual-platform courses into 17 topic-based courses; the remaining three layers match the reference document).
>
> **Placement Rules**: All atomic courses are uniformly planned under `cann-learning-hub_1799/tutorials/`, with numbered subdirectories organized by the four technical architecture layers. Each course in layers L1/L3/L4 has its own dedicated directory, whereas L2 Framework Layer course files (slides / Notebooks) are placed directly under the Level-2 subtrack directories. Within each directory, **each lesson corresponds to an individual file** (45–90 minutes per lesson, primarily Notebooks).
>
> **Owner Column**: Currently set to "TBD" across the board, to be filled in once confirmed by the respective track leads.

---

## 1. Planning Principles

| Item | Rule |
|------|------|
| Level-1 Directory | Four technical architecture layers: `01_applications` (Application Layer) / `02_ai_frameworks` (Framework Layer) / `03_acceleration_libs` (Acceleration Libraries) / `04_ops_programming` (Programming, Compilation, and NPU Architecture) |
| Level-2 Directory | Subtracks within each layer, with two-digit numbering (e.g., `01_deep_learning`), corresponding to Sections 1.1–4.6 of the master syllabus |
| Level-3 Directory | One directory per atomic course, with two-digit numbering (e.g., `01_math_and_tensor_basics/`), corresponding to one `Lx-yy` ID in the master syllabus (applicable to L1/L3/L4 layers); **Exception for L2 Framework Layer**: course files (slides / Notebooks) are placed directly under the Level-2 subtrack directory without course-level subdirectories |
| Course Files | One Notebook file per lesson, named `NN.xx_<topic>.ipynb` (`NN` = chapter number, `xx` = section number), consistent with the existing `ascendc` tutorial convention |
| Supporting Directories | Each course directory may include `answer/` (exercise solutions), `images/` (figures/diagrams), `src/` (source code), and `slides/` (lecture slide PDFs) |
| Three Difficulty Tiers | Beginner (conceptual introduction / first run) -> Intermediate (systematic practice) -> Advanced (deep optimization and extension), numbered in order of difficulty within each directory |
| Dual-Hardware Track | Ascend C courses (4.1) **uniformly cover both A2/A3 and Ascend 950 platforms**: platform differences are organized as chapters within each course (e.g., the SIMD Programming Model includes chapters for both A2/A3 and 950), and neither directory names nor course titles carry platform prefixes |
| Status Markers | ✅ Built (fully covered by existing tutorials) / 🟡 Partially Covered (partially covered by existing tutorials) / ❌ Planned (not yet built) |

---

## 2. Directory Structure Overview

> **Four-Level Structure**: **Level 1** Technical Architecture Layers (4) -> **Level 2** Subtracks (23) -> **Level 3** Atomic Courses (134 courses + 3 out-of-plan additions, corresponding to `Lx-yy` IDs in the master syllabus; L1/L3/L4 layers use course directories, while L2 Framework Layer courses sit directly under Level-2 subtrack directories) -> **Level 4** Course Files (**one Notebook file per lesson**, 45–90 minutes per lesson).
>
> The directory tree below lists all Level 1–3 directories in full; for Level 4 files, one representative course is expanded per layer as an example (all other courses follow the same Level 4 template; see Section 3 for the complete specification).

```text
tutorials/                                                # Tutorial root directory (CANN-Learning-Hub)
├── 01_applications/                                      # Level 1 · L1 Application Layer (44 courses)
│   ├── 01_deep_learning/                                 # Level 2 · 1.1 Deep Learning (8 courses)
│   │   ├── 01_math_and_tensor_basics/                    # L1-01 Deep Learning Mathematics and Tensor Fundamentals
│   │   │   ├── README.md                                 # Level 4 · Course overview and index
│   │   │   ├── 01.01_chapter_intro.ipynb                 # Level 4 · One file per lesson (45-90 min/lesson)
│   │   │   ├── 01.02_linear_algebra.ipynb
│   │   │   ├── 01.03_calculus_and_gradient.ipynb
│   │   │   ├── 01.0x_chapter_practice.ipynb              # Chapter practice (Easy/Medium/Hard tiered exercises)
│   │   │   ├── answer/                                   # Exercise reference solutions
│   │   │   └── images/                                   # Chapter figures (src/, slides/ optional)
│   │   ├── 02_dl_framework_introduction/                 # L1-02 Introduction to Deep Learning Frameworks
│   │   ├── 03_cnn_basics/                                # L1-03 Convolutional Neural Network Fundamentals
│   │   ├── 04_sequence_models_rnn/                       # L1-04 Sequence Models and Recurrent Neural Networks
│   │   ├── 05_transformer_architecture/                  # L1-05 Transformer Architecture and Self-Attention Mechanism
│   │   ├── 06_training_optimization/                     # L1-06 Deep Learning Training Optimization
│   │   ├── 07_inference_optimization/                    # L1-07 Deep Learning Inference Optimization
│   │   └── 08_distributed_training_basics/               # L1-08 Distributed Training Fundamentals
│   ├── 02_computer_vision/                               # Level 2 · 1.2 Computer Vision (6 courses)
│   │   ├── 01_cv_basics_image_preprocessing/             # L1-09 Computer Vision Fundamentals and Image Preprocessing
│   │   ├── 02_object_detection/                          # L1-10 Object Detection Algorithms
│   │   ├── 03_image_segmentation/                        # L1-11 Image Segmentation Algorithms
│   │   ├── 04_visual_understanding_temporal/             # L1-12 Visual Understanding and Temporal Modeling
│   │   ├── 05_cv_deployment_optimization/                # L1-13 Computer Vision Deployment and Optimization
│   │   └── 06_3d_vision_point_cloud/                     # L1-14 3D Vision and Point Cloud Processing
│   ├── 03_generative_ai/                                 # Level 2 · 1.3 Generative AI (7 courses)
│   │   ├── 01_genai_basics_probabilistic_models/         # L1-15 Generative AI Fundamentals and Probabilistic Models
│   │   ├── 02_diffusion_models/                          # L1-16 Principles of Diffusion Models
│   │   ├── 03_text_to_image/                             # L1-17 Text-to-Image Generation
│   │   ├── 04_gan/                                       # L1-18 Generative Adversarial Networks (GANs)
│   │   ├── 05_speech_generation_tts/                     # L1-19 Speech Generation and TTS
│   │   ├── 06_video_generation/                          # L1-20 Video Generation Models
│   │   └── 07_genai_deployment_inference/                # L1-21 Generative AI Deployment and Inference Optimization
│   ├── 04_large_language_models/                         # Level 2 · 1.4 Large Language Models (11 courses)
│   │   ├── 01_llm_fundamentals_history/                  # L1-22 Large Language Model Fundamentals and Evolution
│   │   ├── 02_prompt_engineering_icl/                    # L1-23 Prompt Engineering and In-Context Learning
│   │   ├── 03_llm_fine_tuning/                           # L1-24 Large Language Model Fine-Tuning Techniques
│   │   ├── 04_rag/                                       # L1-25 Retrieval-Augmented Generation (RAG)
│   │   ├── 05_llm_evaluation_safety/                     # L1-26 LLM Evaluation and Safety
│   │   ├── 06_llm_pretraining/                           # L1-27 LLM Pretraining
│   │   ├── 07_alignment_rlhf/                            # L1-28 Alignment and RLHF
│   │   ├── 08_kv_cache_inference_optimization/           # L1-29 KV Cache and Inference Optimization
│   │   ├── 09_llm_distributed_training/                  # L1-30 LLM Distributed Training
│   │   ├── 10_agents_multimodal_llm/                     # L1-31 Agents and Multimodal LLMs
│   │   └── 11_llm_quantization_compression/              # L1-32 Model Quantization and Compression
│   ├── 05_scientific_computing/                          # Level 2 · 1.5 Scientific Computing (9 courses)
│   │   ├── 01_hpc_overview/                              # L1-33 Overview of Scientific Computing and High-Performance Computing
│   │   ├── 02_parallel_programming_basics/               # L1-34 Parallel Programming Fundamentals
│   │   ├── 03_parallel_patterns/                         # L1-35 Parallel Patterns in Scientific Computing
│   │   ├── 04_dense_linear_algebra/                      # L1-36 Dense Linear Algebra
│   │   ├── 05_sparse_linear_algebra/                     # L1-37 Sparse Linear Algebra
│   │   ├── 06_fft_spectral_methods/                      # L1-38 Fast Fourier Transform and Spectral Methods
│   │   ├── 07_sparse_matrix_graph_computing/             # L1-39 Sparse Matrices and Graph Computing
│   │   ├── 08_performance_optimization_cases/            # L1-40 Performance Optimization Case Studies in Scientific Computing
│   │   └── 09_supercomputing_large_scale_parallel/       # L1-41 Supercomputing Systems and Large-Scale Parallelism
│   └── 06_recommendation_system/                         # Level 2 · 1.6 Recommendation Systems (3 courses)
│       ├── 01_ctr_din_dssm/                              # L1-42 CTR Prediction, DIN, and DSSM
│       ├── 02_autofusion_dynamic_graph_optimization/     # L1-43 Recommendation System AutoFusion and Dynamic Graph Performance Optimization
│       └── 03_multi_card_training_custom_ops/            # L1-44 Multi-Card Training Tuning and Custom Operator Development for Recommendation Systems
├── 02_ai_frameworks/                                     # Level 1 · L2 Framework Layer (30 courses; course files placed directly under Level-2 subtrack directories)
│   ├── 01_overview/                                      # Level 2 · 2.1 Framework Layer Overview (1 course)
│   │   ├── from_turing_to_cann_ai_story_and_llm_computing_foundation.pptx   # L2-30 From Turing to CANN: The Story of AI and LLM Computing Foundations (slides stored directly in this directory)
│   │   ├── from_turing_to_cann_optimized_three_hooks_per_chapter.pptx       # L2-30 Optimized slides (three hooks per chapter + interactive pages)
│   │   └── (Course Notebooks to be built according to the Section 3 template)
│   ├── 02_framework_basics/                              # Level 2 · 2.2 Framework Fundamentals (4 courses)
│   │   ├── L2-01 PyTorch NPU Quick Start
│   │   ├── L2-02 TensorFlow NPU Quick Start
│   │   ├── L2-03 GE Framework Quick Start
│   │   └── L2-29 Ascend AI Industry Ecosystem and CANN Architecture Fundamentals
│   ├── 03_training_techniques/                           # Level 2 · 2.3 Training Techniques (10 courses)
│   │   ├── L2-04 PyTorch NPU Data Loading and Training Workflow
│   │   ├── L2-05 Introduction to LLM Training
│   │   ├── L2-06 TorchNPU Practice
│   │   ├── L2-07 TorchAir
│   │   ├── L2-08 Receipt-Based Torch NPU LLM Training Practice
│   │   ├── L2-09 AclGraph
│   │   ├── L2-10 Distributed Training Frameworks
│   │   ├── L2-20 Training LLMs on CANN: SFT and RL Training Fundamentals
│   │   ├── L2-21 Advanced LLM Training on CANN: SFT, RL, and varlen+CP Fusion
│   │   └── L2-22 Expert LLM Training (SFT, RL): Graph Optimization, Memory Tuning, and End-to-End Throughput
│   ├── 04_inference_techniques/                          # Level 2 · 2.4 Inference Techniques (8 courses)
│   │   ├── L2-11 LLM Inference Deployment
│   │   ├── L2-12 Receipt-Based Torch NPU LLM Deployment Practice
│   │   ├── L2-13 Receipt-Based LLM Inference Optimization
│   │   ├── L2-14 Inference Service Deployment and Stress Testing
│   │   ├── L2-15 Model Quantization Techniques
│   │   ├── L2-23 Deploying and Running Inference on CANN
│   │   ├── L2-24 LLM Inference Optimization and Best Practices on CANN
│   │   └── L2-25 Advanced LLM Inference Optimization Practice on CANN
│   ├── 05_advanced_topics/                               # Level 2 · 2.5 Advanced Topics (4 courses)
│   │   ├── L2-16 TorchNPU Graph Fusion
│   │   ├── L2-17 AI Infrastructure Internals
│   │   ├── L2-18 Advanced Reinforcement Learning
│   │   └── L2-19 Multimodal Large Language Models
│   └── 06_graph_frameworks/                              # Level 2 · 2.6 Graph Frameworks (3 courses)
│       ├── L2-26 GE Graph Engine, TorchAir, and AutoFusion
│       ├── L2-27 Graph Compilation and Custom Operator Graph Integration
│       └── L2-28 AutoFusion and SuperKernel
├── 03_acceleration_libs/                                 # Level 1 · L3 Acceleration Libraries (13 courses + 2 out-of-plan additions)
│   ├── 01_aclnn/                                         # Level 2 · 3.1 Aclnn Operator Library (2 courses)
│   │   ├── 01_aclnn_introduction_usage/                  # L3-01 Introduction to and Invocation of the Aclnn Operator Library
│   │   │   ├── README.md                                 # Level 4 · Course file example (see Section 3 for full template)
│   │   │   ├── 01.01_chapter_intro.ipynb
│   │   │   └── 01.0x_chapter_practice.ipynb
│   │   └── 02_aclnn_custom_extension/                    # L3-02 Custom Extension Guide for the Aclnn Operator Library
│   ├── 02_ge/                                            # Level 2 · 3.2 GE Acceleration Library (3 courses)
│   │   ├── 01_operator_ge_integration/                   # L3-03 Integrating Operators into GE Computation Graphs
│   │   ├── 02_custom_graph_construction/                 # L3-04 Guide to Custom Graph Construction
│   │   └── 03_custom_graph_pass_optimization/            # L3-05 Guide to Custom Graph PASS Optimization Extensions
│   ├── 03_communication/                                 # Level 2 · 3.3 Communication Operator Libraries (2 courses + 2 additions)
│   │   ├── 01_hccl_usage_guide/                          # L3-06 HCCL Collective Communication Library Usage Guide
│   │   ├── 02_asc_custom_communication_ops/              # L3-07 Guide to Custom Communication Operator Development Based on ASC
│   │   ├── 03_hixl_development/                          # Addition ① HiXL One-Sided Communication Library Development
│   │   └── 04_mc2_fused_operator/                        # Addition ② MC2 Fused Operator Development (supports L4-06/L4-17)
│   ├── 04_thrust/                                        # Level 2 · 3.4 C++ Parallel Algorithm Library Thrust (2 courses)
│   │   ├── 01_thrust_introduction/                       # L3-08 Introduction to C++ Parallel Algorithm Libraries
│   │   └── 02_thrust_algorithm_practice/                 # L3-09 C++ Parallel Algorithm Practice for Typical Algorithms
│   └── 05_python_acceleration/                           # Level 2 · 3.5 Python Acceleration Libraries (4 courses)
│       ├── 01_python_parallel_introduction/              # L3-10 Introduction to Python Parallel Computing
│       ├── 02_asnumpy_practice/                          # L3-11 AsNumpy Programming Practice
│       ├── 03_math_python_practice/                      # L3-12 Math-Python Programming Practice
│       └── 04_thrust_python_practice/                    # L3-13 Parallel Algorithm Practice: Thrust-Python
└── 04_ops_programming/                                   # Level 1 · L4 Programming, Compilation, and NPU Architecture (47 courses + 1 out-of-plan addition)
    ├── 01_ascendc/                                       # Level 2 · 4.1 Ascend C Operator Programming (17 courses, uniformly covering A2/A3 and Ascend 950 dual platforms; platform differences as in-course chapters)
    │   ├── 01_quick_start/                               # L4-01 Ascend C Quick Start (includes legacy lightweight direct kernel launch content)
    │   │   ├── README.md                                 # Level 4 · Course file example (see Section 3 for full template)
    │   │   ├── 01.01_chapter_intro.ipynb
    │   │   └── 01.0x_chapter_practice.ipynb
    │   ├── 02_simd_programming_model/                    # L4-02 Ascend C SIMD Programming Model (A2/A3 and 950 Dual Platforms)
    │   ├── 03_simd_memory_vector_operator/               # L4-03 Ascend C SIMD Memory Vector Operator Programming
    │   ├── 04_simd_reg_vector_operator/                  # L4-04 Ascend C SIMD Reg Vector Operator Programming
    │   ├── 05_simd_cube_operator/                        # L4-05 Ascend C SIMD Cube (Matrix) Operator Programming
    │   ├── 06_simd_mix_operator/                         # L4-06 Ascend C SIMD Fused Operator Programming
    │   ├── 07_simt_programming_model/                    # L4-07 Ascend C SIMT Programming Model
    │   ├── 08_simt_operator/                             # L4-08 Ascend C SIMT Operator Programming
    │   ├── 09_debug_and_profile/                         # L4-09 Ascend C Debugging and Performance Profiling
    │   ├── 10_simd_best_practices/                       # L4-10 Ascend C SIMD Best Practices (Typical Operators + Extreme Performance)
    │   ├── 11_simt_best_practices/                       # L4-11 Ascend C SIMT Best Practices
    │   ├── 12_simd_simt_hybrid_programming/              # L4-12 Ascend C SIMD & SIMT Hybrid Programming
    │   ├── 13_simd_simt_hybrid_practice/                 # L4-13 Ascend C SIMD & SIMT Hybrid Operator Development Practice
    │   ├── 14_pytorch_single_operator_call/              # L4-14 Ascend C PyTorch Single-Operator Invocation
    │   ├── 15_operator_graph_integration/                # L4-15 Ascend C Operator Graph Integration (PyTorch/AclGraph/GE)
    │   ├── 16_ecosystem_libraries/                       # L4-16 Ascend C Development Ecosystem Libraries: asc-stl, asc-mathdx, High-Level APIs
    │   └── 17_custom_communication_ops/                  # L4-17 Ascend C Custom Communication Operator Development
    ├── 02_pypto/                                         # Level 2 · 4.2 PyPTO Operator Programming (5 courses + 1 addition + 11 Pro courses L4-50~60 built)
    │   ├── pypto_pro/                                    # PyPTO Pro Operator Development (L4-50~60 built: 11 chapters, 65 Notebooks + 11 PPTs in slides/; first repository pilot, physically located at standard_course/00_atomic_courses/04_ops_programming/02_pypto/pypto_pro/, not under tutorials)
    │   │   ├── 01_pypto_pro_introduction/                # L4-50 PyPTO Pro Quick Start
    │   │   ├── 02_pypto_pro_simd_programming_model/      # L4-51 PyPTO Pro SIMD Programming Model
    │   │   ├── 03_pypto_pro_simd_vector_operator/        # L4-52 PyPTO Pro SIMD Vector Operator Programming
    │   │   ├── 04_pypto_pro_simd_matmul_operator/        # L4-53 PyPTO Pro SIMD Matrix Operator Programming
    │   │   ├── 05_pypto_pro_simd_fused_operator/         # L4-54 PyPTO Pro SIMD Fused Operator Programming
    │   │   ├── 06_pypto_pro_simt_programming_model/      # L4-55 PyPTO Pro SIMT Programming Model
    │   │   ├── 07_pypto_pro_simt_operator/               # L4-56 PyPTO Pro SIMT Operator Programming
    │   │   ├── 08_pypto_pro_debug_and_optimization/      # L4-57 PyPTO Pro Operator Debugging and Performance Optimization
    │   │   ├── 09_pypto_pro_simd_simt_hybrid/            # L4-58 PyPTO Pro SIMD & SIMT Collaborative Programming and Tuning
    │   │   ├── 10_pypto_pro_sdpa_practice/               # L4-59 PyPTO Pro Capstone Project 1: SDPA
    │   │   ├── 11_pypto_pro_gated_kv_sdpa_practice/      # L4-60 PyPTO Pro Capstone Project 2: Gated-KV SDPA (MLA Scenario)
    │   │   └── slides/                                   # Chapter slides (one per course, 11 PPTs)
    │   ├── 01_pypto_introduction/                        # L4-31 Introduction to PyPTO Operator Programming
    │   ├── 02_pypto_vector_development_tuning/           # L4-32 PyPTO Vector Operator Development and Tuning Practice
    │   ├── 03_pypto_matmul_development_tuning/           # L4-33 PyPTO Matrix Operator Development and Tuning Practice
    │   ├── 04_pypto_fused_development_tuning/            # L4-34 PyPTO Fused Operator Development and Tuning Practice
    │   ├── 05_pypto_custom_extension_pass/               # L4-35 PyPTO Custom Extension Optimization PASS Practice
    │   └── 06_pypto_ai_agent_dev/                        # Addition ④ PyPTO AI Agent Operator Development
    ├── 03_tilelang/                                      # Level 2 · 4.3 TileLang Operator Programming (5 courses)
    │   ├── 01_tilelang_introduction/                     # L4-36 Introduction to TileLang Operator Programming
    │   ├── 02_tilelang_vector_development_tuning/        # L4-37 TileLang Vector Operator Development and Tuning Practice
    │   ├── 03_tilelang_matmul_development_tuning/        # L4-38 TileLang Matrix Operator Development and Tuning Practice
    │   ├── 04_tilelang_fused_development_tuning/         # L4-39 TileLang Fused Operator Development and Tuning Practice
    │   └── 05_tilelang_expert_mode/                      # L4-40 TileLang Expert Mode and Advanced Features
    ├── 04_pyasc/                                         # Level 2 · 4.4 PyAsc Operator Programming (4 courses)
    │   ├── 01_pyasc_introduction/                        # L4-41 Introduction to PyAsc Operator Programming
    │   ├── 02_pyasc_tensor_development_tuning/           # L4-42 PyAsc Tensor Programming Development and Tuning Practice
    │   ├── 03_pyasc_simt_development_tuning/             # L4-43 PyAsc SIMT Programming Development and Tuning Practice
    │   └── 04_pyasc_advanced_features/                   # L4-44 PyAsc Advanced Features Programming Practice
    ├── 05_cannbot/                                       # Level 2 · 4.5 Operator Development Practice with CANNBot (2 courses)
    │   ├── 01_cannbot_introduction_practice/             # L4-45 CANNBot Introduction and Programming Practice
    │   └── 02_cannbot_knowledge_base_skills/             # L4-46 CANNBot Knowledge Base and Skills Contribution Practice
    └── 06_npu_architecture/                              # Level 2 · 4.6 NPU Architecture (3 courses)
        ├── 01_architecture_challenges_ai_era/            # L4-47 Architectural Challenges in the AI Era
        ├── 02_npu_architecture_response/                 # L4-48 How NPU Architectures Address AI-Era Challenges
        └── 03_single_chip_optimization_supernode/        # L4-49 Single-Chip NPU Performance Optimization and Supernode Evolution
```

---

## 3. Standard Course Directory and File Template

Within each atomic course directory, **each lesson corresponds to one file**, following the same naming convention as the existing `ascendc` tutorial series (L2 Framework Layer course files are placed directly under `<subtrack>/` at `tutorials/<layer>/<subtrack>/`, without course-level subdirectories):

```text
tutorials/<layer>/<subtrack>/<course>/
├── README.md                     # Course overview, hardware/software requirements, and content index
├── NN.01_chapter_intro.ipynb     # Lesson 1: Chapter introduction
├── NN.02_<topic_1>.ipynb         # Lesson 2: Topic 1 (45-90 minutes per lesson)
├── NN.03_<topic_2>.ipynb         # Lesson 3: Topic 2
├── NN.0x_chapter_practice.ipynb  # Chapter practice (Easy/Medium/Hard tiered exercises)
├── NN.0x_chapter_test.ipynb      # Chapter self-assessment (optional)
├── answer/                       # Exercise reference solutions
├── images/                       # Chapter figures
├── src/                          # Supporting source code (optional)
└── slides/                       # Lecture slide PDFs (optional; required for lecture-only courses)
```

**File-Level Planning Examples** (all other courses follow the same template):

<details>
<summary>Example 1: L4-02 Ascend C SIMD Programming Model (corresponding to Chapter 02 of existing ascendc_operator_development)</summary>

```text
04_ops_programming/01_ascendc/02_simd_programming_model/
├── README.md
├── 02.01_chapter_intro.ipynb
├── 02.02_a2a3_architecture_overview.ipynb
├── 02.03_kernel_function_definition.ipynb
├── 02.04_memory_hierarchy.ipynb
├── 02.05_synchronization_and_stream.ipynb
├── 02.06_operator_compilation.ipynb
├── 02.07_vector_add_complete_impl.ipynb
├── 02.08_950_platform_differences.ipynb
├── 02.09_chapter_practice.ipynb
├── answer/
├── images/
└── src/
```

</details>

<details>
<summary>Example 2: L1-01 Deep Learning Mathematics and Tensor Fundamentals (New Course)</summary>

```text
01_applications/01_deep_learning/01_math_and_tensor_basics/
├── README.md
├── 01.01_chapter_intro.ipynb
├── 01.02_linear_algebra.ipynb
├── 01.03_calculus_and_gradient.ipynb
├── 01.04_tensor_representation_ops.ipynb
├── 01.05_npu_tensor_layout_nd_nz.ipynb
├── 01.06_chapter_practice.ipynb
├── answer/
└── images/
```

</details>

---

## 4. Existing Tutorial Migration Mapping

Recommended mapping for migrating the 15 existing `tutorials/` directories into the new directory structure (during migration, a README redirect link can be retained in the original directories). "Target Migration Directory" denotes the physical placement of the tutorial; "Content-Level Material Support (Cross-References)" lists additional atomic courses that can reuse material from the same tutorial (reconciled item-by-item against the Section 2 directory tree and Section 5 verification checklist):

| Existing Tutorial (`tutorials/`) | Target Migration Directory | Content-Level Material Support (Cross-References) |
|------------------------|-------------|---------------------------|
| `llm_inference` | `02_ai_frameworks/04_inference_techniques/` (`qwen3_1.7B`/`8B` practices support L2-23 and L2-24 respectively) | Slides 01 (LLM Fundamentals) -> L1-22; Slides 02 (CANN Open-Source Inference Repos) -> L2-12/L2-13; Slides 04 + `qwen3_8B` Quantization Practice -> L1-32/L2-15/L2-25; NPU Optimization Practice -> L1-29; `qwen3_8B/06` Custom Quantized MatMul Operator Development and Model Integration -> L4-14/L4-15 |
| `sft_training_pipeline` | `02_ai_frameworks/03_training_techniques/` (SFT part, supports L2-20) | L1-24 (LLM Fine-Tuning Techniques, Wordle scenario practice material) |
| `rl_training_pipeline` | `02_ai_frameworks/03_training_techniques/` (Chapters 1–4 support L2-20; Chapters 5–8 support L2-21/22) | L1-28 (Alignment and RLHF, GRPO material); L2-18 (Advanced Reinforcement Learning, GRPO/PPO sections) |
| `ascendc_operator_development` | `04_ops_programming/01_ascendc/01~09, 14/` (chapter-level split into corresponding topic directories: Intro -> 01, Programming Model -> 02, Memory Vector -> 03, Matrix -> 05, Fused -> 06, Debugging -> 09, PyTorch Invocation -> 14) | — |
| `ascendc_operator_development_light` | `04_ops_programming/01_ascendc/01_quick_start/` (merged into Quick Start as lightweight parallel content) | `02.06 kernel_pytorch_call` -> L4-14 material |
| `conv_operator_development` | `04_ops_programming/01_ascendc/05_simd_cube_operator/conv_operator_development/` (dedicated Conv subdirectory) | Also supports L4-05 (`05_simd_cube_operator/`) |
| `MC2_fused_operator_development` | `03_acceleration_libs/03_communication/04_mc2_fused_operator/` | L4-06/L4-17 (Matmul+MTE communication-computation fusion material) |
| `hccl_development` | `03_acceleration_libs/03_communication/01_hccl_usage_guide/` (Beginner) and `02_asc_custom_communication_ops/` (Intermediate) | Intermediate AICPU_TS/CCU operator development -> L4-17 material |
| `hixl_development` | `03_acceleration_libs/03_communication/03_hixl_development/` | — |
| `autofusion_development` | `02_ai_frameworks/06_graph_frameworks/` (basics support L2-26; principles support L2-28) | — |
| `ge_development` | `02_ai_frameworks/02_framework_basics/` (Ch. 01 Basic Concepts, supports L2-03), `06_graph_frameworks/` (Ch. 03 Graph Compilation, supports L2-27), and `03_acceleration_libs/02_ge/01~02/` (Ch. 02/04 Graph Construction & Execution Optimization) | L2-03 (GE Framework Quick Start); L2-26 (Basic Concepts section) |
| `TorchAir_development` | `02_ai_frameworks/03_training_techniques/` (supports L2-07) | Content leans toward graph mode; cross-reference can be added in `06_graph_frameworks/` (L2-26) |
| `pyasc_operator_development` | `04_ops_programming/04_pyasc/01~02/` (subsequent Ch. 03/04 to be completed per plan) | — |
| `pypto_development` | `04_ops_programming/02_pypto/01~06/` (chapters migrated to corresponding directories) | — |
| `CANNBot` | `04_ops_programming/05_cannbot/01~02/` | — |
| (`tutorials/README.md`) | Retained as the master `tutorials` index, reorganized according to the new four-layer structure | — |

**Migration Mapping Verification Summary**:

- **Directory Level**: All 15 existing tutorial directories in `tutorials/` have migration entries (15/15), with no omitted directories.
- **Content Level**: This review round supplemented 6 omissions: (1) Ch. 01 Basic Concepts of `ge_development` placed in `02_framework_basics/` (the original table omitted the L2-03 target directory); (2) material routing from `llm_inference` slides and practices to L1-22/L1-29/L1-32/L2-12/L2-13/L2-15/L2-25, and from `qwen3_8B` custom operator practice to L4-14/L4-15; (3) `sft_training_pipeline` -> L1-24; (4) `rl_training_pipeline` -> L1-28/L2-18; (5) `hccl_development` Intermediate -> L4-17; (6) `conv_operator_development` -> L4-05.
- The nine mappings for `ascendc_operator_development` (01–08, 18, 29), `TorchAir`, `autofusion`, `pypto`, `pyasc`, `CANNBot`, `hixl`, `MC2`, and `light` were verified item-by-item as consistent with no omissions.

---

## 5. Verification Results Against Existing `tutorials/` Content

### 5.1 Coverage Statistics

| Tech Stack Layer | Total Courses | ✅ Built | 🟡 Partially Covered | ❌ Planned (Gap) | Coverage Rate (Incl. Partial) |
|---------|--------|----------|------------|------------------|------------------|
| L1 Application Layer | 44 | 0 | 5 | 39 | 11.4% |
| L2 Framework Layer | 30 | 3 | 10 | 17 | 43.3% |
| L3 Acceleration Libraries | 13 | 1 | 3 | 9 | 30.8% |
| L4 Programming · Compilation · NPU Architecture | 47 | 17 | 9 | 21 | 55.3% |
| **Total** | **134** | **21** | **27** | **86** | **35.8%** |

> Note: 🟡 Partially Covered = existing tutorials cover part of the course content (e.g., only practical scenarios or selected chapters), and still need to be completed into standalone course directories per the atomic course syllabus. After consolidating the Ascend C dual-platform courses (30 -> 17 courses), L4 coverage status was recalibrated against original material mappings (e.g., courses 02/05/06/09 have A2/A3 chapter materials while 950 chapters remain to be built, counted as 🟡). All 11 PyPTO Pro courses (L4-50~60) are fully built (11 chapters, 65 Notebooks + 11 PPTs in `slides/`, located at `standard_course/00_atomic_courses/04_ops_programming/02_pypto/pypto_pro/`) and counted as ✅ Built.

### 5.2 Gap List (In Plan, Missing in `tutorials/` — Sorted by Build Priority)

**P0 (Explicitly Prioritized in Master Syllabus + Learning Path Entry Points):**

1. **Full TileLang Track (5 courses)** (L4-36~40) — The `tutorials` README explicitly states "Planned tutorials: prioritize TileLang coverage"; currently only Lesson 4 of CANNBot touches on an introductory walkthrough.
2. **Application Layer Nearly Empty (44 courses)** — 39 courses have zero tutorial coverage; Deep Learning (L1-01~08), Computer Vision (L1-09~14), Generative AI (L1-15~21), LLM Applications (L1-22~32), Scientific Computing (L1-33~41), and Recommendation Systems (L1-42~44) all lack standalone courses (only L1-22/24/28/29/32 are partially touched by LLM inference/training tutorials). Recommended launch priority: "Deep Learning -> LLMs -> Recommendation Systems".
3. **Framework Fundamentals Entry Points (5 courses)** (L2-30 *From Turing to CANN* Overview, L2-01 PyTorch NPU Quick Start, L2-02 TF NPU, L2-03 GE Quick Start, L2-29 Ascend Ecosystem and CANN Architecture) — L2-30 slide materials are already in place (`02_framework/01_overview/` *From Turing to CANN* PPT series, including the interactive three-hooks-per-chapter edition), with Notebooks pending; L2-29 can be consolidated and migrated into `tutorials/` from `quick_start/cann_basics` in the repository.

**P1 (Critical Gaps Along Existing Main Tracks):**

4. **Ascend 950 Platform Chapters for Ascend C Topic Courses** (Ascend 950 chapters for L4-02~06, 09~11, etc.) — Existing `ascendc` tutorials only cover the A2/A3 track, with 950 partially covered only by the MC2 fused operator course.
5. **Ascend C Best Practices and Hybrid Programming (4 courses)** (L4-10 SIMD Best Practices, L4-11 SIMT Best Practices, L4-12/13 SIMD & SIMT Hybrid Programming and Practice) — Typical operator paradigms and extreme-performance tuning content need systematic development.
6. **NPU Architecture (3 courses)** (L4-47~49) — Pedagogical carrier for the master syllabus's traditional "Three-Act Architecture Series".
7. **Aclnn Operator Library (2 courses)** (L3-01/02) — The only entry track in Acceleration Libraries with zero coverage.
8. **Python/C++ Acceleration Libraries (6 courses)** (L3-08~13: Thrust x2, Python Parallel / AsNumpy / Math-Python / Thrust-Python).

**P2 (Advanced Framework Layer Gaps):**

9. **Receipt Training/Deployment Practices (3 courses)** (L2-08/12/13).
10. **Inference Service Stress Testing and Model Quantization (2 courses)** (L2-14/15).
11. **TorchNPU Practice / Graph Fusion, AclGraph, Distributed Training Frameworks, etc. (8 courses)** (L2-04/05/06/09/10/11/16/17).
12. **Multimodal LLMs (L2-19) and Advanced Reinforcement Learning Completion (L2-18)**.
13. **GE Graph PASS Optimization (L3-05), Operator Graph Integration (L4-15), Development Ecosystem Libraries (L4-16), PyPTO PASS (L4-35), PyAsc SIMT/Advanced (L4-43/44), and CANNBot Skills Contribution Completion (L4-46)**.

### 5.3 Out-of-Plan Content (Present in `tutorials/`, Not Included in the 134-Course Plan — Recommended for Inclusion)

Verification also identified 3 existing tutorial items outside the original atomic course plan. They have been explicitly accommodated in this directory plan as "out-of-plan additions", and it is recommended to formally assign them course IDs in the next syllabus revision (former Addition ③ `ascendc_operator_development_light` has been merged into `01_ascendc/01_quick_start/` and is no longer listed separately):

| # | Existing Tutorial | Content | Placement |
|---|---------|------|---------|
| ① | `hixl_development` | HiXL One-Sided Communication Library Development (Basics / APIs / Transfer Modes / Tuning) | Placed under `03_acceleration_libs/03_communication/03_hixl_development/`; recommend adding a "HiXL One-Sided Communication Library Development" course to Section 3.3 of the master syllabus |
| ② | `MC2_fused_operator_development` | MC2 Fused Operator Development (Matmul+MTE, verified on Ascend 950) | Placed under `03_acceleration_libs/03_communication/04_mc2_fused_operator/`; also serves as practical material for L4-06/L4-17 |
| ③ | `pypto_development` Ch. 05 | PyPTO AI Agent Operator Development (new paradigm for AI Agent-assisted operator development) | Placed under `04_ops_programming/02_pypto/06_pypto_ai_agent_dev/`; recommend adding a corresponding course to Section 4.2 of the master syllabus and cross-referencing with L4-45/46 (CANNBot) |

### 5.4 Verification Conclusions

- **Of the 134 planned courses, 86 currently have no corresponding content (64.2%)**, with the largest gap in the Application Layer (39 out of 44 courses completely blank); the 11 PyPTO Pro courses (L4-50~60) have been built in `standard_course` (pilot) and are not counted as gaps.
- The 15 existing tutorials are heavily concentrated in **L4 Operator Programming (A2/A3 chapters of Ascend C topic courses, PyPTO, PyAsc introductory content, CANNBot) and L2 Training/Inference Pipeline Practices**, which can serve as split and migration material for the corresponding atomic courses; after consolidating the 30 dual-platform Ascend C courses into 17 topic-based courses, Ascend 950 platform chapters constitute the primary gap.
- The 3 out-of-plan items have been incorporated back into the directory plan (see 5.3), achieving bidirectional completeness between the plan and current repository contents.
- Subsequent development is recommended to proceed in P0 -> P1 -> P2 order per Section 5.2, with owners filled in upon confirmation.

---

*Document generated: 2026-09-14 (Supplement 1, 2026-10-11: Added `01_overview` subtrack and L2-30 "From Turing to CANN" overview course to `02_ai_frameworks`, flattening the Framework Layer structure; Supplement 2: Reorganized `01_ascendc` from 30 dual-platform courses + `light` addition into **17 topic-based courses** (L4-01~17, uniformly covering A2/A3 and Ascend 950, removing `a2a3`/`950` directory prefixes, treating platform differences as in-course chapters, and merging `light` into `01_quick_start/`), adjusting L4 from 49 -> 36 courses and total from 135 -> 123 courses; legacy L4-29 Aclnn Operator Engineering Development was excluded from the new structure and may be moved to `03_acceleration_libs/01_aclnn/` if retained; Supplement 3, 2026-11-13: Added 11 PyPTO Pro Operator Development courses to Section 4.2 (L4-50~60, a contiguous new numbering block following L4-49; 11 chapters of courseware with 65 Notebooks + 11 PPTs in `slides/` are built and placed at `standard_course/00_atomic_courses/04_ops_programming/02_pypto/pypto_pro/`, serving as the repository's first pilot for placing Notebooks in `standard_course`), adjusting L4 from 36 -> 47 courses and total from 123 -> 134 courses; Data sources: `ref/atomic_courses.md`, `standard_course/00_atomic_courses/README.md` (134-course master syllabus), and on-site inventory of the 15 existing tutorial directories in `tutorials/`.)*
