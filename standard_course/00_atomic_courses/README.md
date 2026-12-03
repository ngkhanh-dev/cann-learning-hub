# Atomic Courses Master Outline (Atomic Courses · V1.2)

> **4 Technical Stack Layers × 3 Difficulty Levels × Atomic Granularity**, totaling **134 courses**, each independently supporting one lecture session (45–90 minutes).
>
> This directory does not create per-course subdirectories—all atomic course syllabi are consolidated in this README; deepened single-course templates are detailed in the respective sections. Courseware materials are organized into the four-layer structure defined in [directory.md](./directory.md), with all four directory skeletons in place: [01_applications/](./01_applications/) (L1 Application Layer, 6 sub-tracks), [02_framework/](./02_framework/) (L2 Framework Layer, 6 sub-tracks), [03_acceleration_libs/](./03_acceleration_libs/) (L3 Acceleration Libraries, 5 sub-tracks), and [04_ops_programming/](./04_ops_programming/) (L4 Programming · Compilation · NPU Architecture, 3 sub-tracks).
>
> **Current Courseware Inventory (48 slide decks + 65 Notebooks; see subdirectory READMEs for details)**: [04_ops_programming/01_ascendc/](./04_ops_programming/01_ascendc/) (26 Ascend C decks: [a2a3/](./04_ops_programming/01_ascendc/a2a3/) 11 decks + [ascend950/](./04_ops_programming/01_ascendc/ascend950/) 12 decks + 3 root decks (merged NPU Architecture Introduction main deck + dual-track vector operator development)), [04_ops_programming/05_npu_architecture/](./04_ops_programming/05_npu_architecture/) (4 NPU Architecture decks, main lecture notes for the Three-Act Computer Architecture series), [02_framework/01_overview/](./02_framework/01_overview/) (3 L2-30 Overview decks), [02_framework/03_training_techniques/](./02_framework/03_training_techniques/) (4 SFT/RL training pipeline decks), [04_ops_programming/02_pypto/](./04_ops_programming/02_pypto/) (PyPTO: Pro textbook 11 chapters with 65 Notebooks + 11 chapter slide decks + 1 foundational deck); materials for remaining sub-tracks are under development.

---

## I. Master Matrix

### 1.1 Four-Layer Architecture and Learning Pathway

```
┌─────────────────────────────────────────────────────────────────────────┐
│                    Application Layer (Algorithm Engineers)              │
│ Deep Learning │ CV │ Generative AI │ LLMs │ Scientific Comp │ RecSys    │
└────────────────────────────────────┬────────────────────────────────────┘
                                     │ Model Adaptation & Optimization
┌────────────────────────────────────▼────────────────────────────────────┐
│                    Framework Layer (Framework Developers)               │
│ Framework Basics │ Training │ Inference │ Graph Frameworks │ Advanced   │
└────────────────────────────────────┬────────────────────────────────────┘
                                     │ Operator Invocation & Extension
┌────────────────────────────────────▼────────────────────────────────────┐
│              Acceleration Libraries Layer (CANN App Developers)         │
│ Aclnn │ GE │ Communication Libs │ C++ Parallel Algos │ Python Accel Libs│
└────────────────────────────────────┬────────────────────────────────────┘
                                     │ Low-Level Programming & Architecture
┌────────────────────────────────────▼────────────────────────────────────┐
│        Programming, Compilation & NPU Architecture (Operator Devs)      │
│    Ascend C │ PyPTO │ TileLang │ PyAsc │ CANNBot │ NPU Architecture     │
└─────────────────────────────────────────────────────────────────────────┘
```

**Quick Navigation:**

| Layer | Track | Link |
|------|------|------|
| **L1 Application Layer** | Deep Learning | [→ 1.1 Deep Learning](#11-deep-learning) |
| | Computer Vision | [→ 1.2 Computer Vision](#12-computer-vision) |
| | Generative AI | [→ 1.3 Generative AI](#13-generative-ai) |
| | Large Language Models | [→ 1.4 Large Language Models](#14-large-language-models) |
| | Scientific Computing | [→ 1.5 Scientific Computing](#15-scientific-computing) |
| | Recommender Systems | [→ 1.6 Recommender Systems](#16-recommender-systems) |
| **L2 Framework Layer** | Overview | [→ 2.1 Framework Layer Overview](#21-framework-layer-overview) |
| | Framework Fundamentals | [→ 2.2 Framework Fundamentals](#22-framework-fundamentals) |
| | Training Techniques | [→ 2.3 Training Techniques](#23-training-techniques) |
| | Inference Techniques | [→ 2.4 Inference Techniques](#24-inference-techniques) |
| | Advanced Topics | [→ 2.5 Advanced Topics](#25-advanced-topics) |
| | Graph Frameworks | [→ 2.6 Graph Frameworks](#26-graph-frameworks) |
| **L3 Acceleration Libraries** | Aclnn Operator Library | [→ 3.1 Aclnn Operator Library](#31-aclnn-operator-library) |
| | GE Acceleration Library | [→ 3.2 GE Acceleration Library](#32-ge-acceleration-library) |
| | Communication Operator Library | [→ 3.3 Communication Operator Library](#33-communication-operator-library) |
| | C++ Parallel Algorithm Library | [→ 3.4 C++ Parallel Algorithm Library (Thrust)](#34-c-parallel-algorithm-library-thrust) |
| | Python Acceleration Libraries | [→ 3.5 Python Acceleration Libraries](#35-python-acceleration-libraries) |
| **L4 Programming · Compilation · NPU Architecture** | Ascend C Operator Programming | [→ 4.1 Ascend C Operator Programming](#41-ascend-c-operator-programming) |
| | PyPTO Operator Programming | [→ 4.2 PyPTO Operator Programming](#42-pypto-operator-programming) |
| | TileLang Operator Programming | [→ 4.3 TileLang Operator Programming](#43-tilelang-operator-programming) |
| | PyAsc Operator Programming | [→ 4.4 PyAsc Operator Programming](#44-pyasc-operator-programming) |
| | CANNBot Development Practice | [→ 4.5 Operator Development with CANNBot](#45-operator-development-with-cannbot) |
| | NPU Architecture | [→ 4.6 NPU Architecture](#46-npu-architecture) |

### 1.2 Course Count by Stack Layer

| Stack Layer | Beginner | Intermediate | Advanced | Subtotal |
|---------|------|------|------|------|
| **L1 Application Layer** | 8 | 17 | 19 | **44** |
| **L2 Framework Layer** | 8 | 11 | 11 | **30** |
| **L3 Acceleration Libraries** | 3 | 8 | 2 | **13** |
| **L4 Programming · Compilation · NPU Architecture** | 6 | 28 | 13 | **47** |
| **Total** | **25** | **64** | **45** | **134** |

### 1.3 Typical Learning Pathways

| Role | Recommended Pathway | Courses | Est. Credit Hours |
|------|---------|--------|---------|
| Algorithm Engineer (Application Layer) | Deep Learning Fundamentals → LLM / CV / Generative AI → Framework Inference Deployment | ~15 courses | ~30 hours |
| Recommender Systems Engineer | CTR/DIN/DSSM (L1-42) → Auto-Fusion Optimization (L1-43) → Multi-NPU Tuning + Custom Operators (L1-44) | ~8 courses | ~16 hours |
| Framework Developer | Framework Fundamentals → CANN Training/Inference Techniques (L2-20~25) → Graph Frameworks (L2-26~28) → Acceleration Libraries → Intermediate Ascend C | ~25 courses | ~50 hours |
| Operator Development Engineer | Beginner/Intermediate Ascend C → Acceleration Libraries → Peak Performance Optimization (Advanced) | ~15 courses | ~30 hours |
| Performance Optimization Specialist | NPU Architecture → Peak Ascend C Optimization → Framework Inference Optimization → Application Deployment | ~12 courses | ~24 hours |
| Full-Stack Engineer | Progressive traversal across all four layers (Applications → Frameworks → Acceleration Libraries → Programming/Architecture) | ~35 courses | ~70 hours |

---

## II. Course-by-Course Syllabus (Indexed by Layer × Difficulty)

### L1 Application Layer (44 Courses)

> Designed for algorithm engineers and application developers, focusing on NPU adaptation and optimization for AI models, scientific computing, and recommender system applications.

#### 1.1 Deep Learning

| ID | Level | Atomic Course | Core Content | Hands-On Project |
|------|------|---------|---------|---------|
| L1-01 | 🟢 Beginner | Deep Learning Mathematics and Tensor Fundamentals | Linear algebra (matrix operations / eigendecomposition); calculus and gradients; tensor representation and operations; NPU tensor layouts (ND/NZ Format) | NumPy tensor manipulation exercises; NPU tensor layout conversion lab |
| L1-02 | 🟢 Beginner | Introduction to Deep Learning Frameworks | PyTorch/TensorFlow fundamentals; automatic differentiation; computation graphs; NPU device adaptation (`torch.npu` / `npu.keras`) | PyTorch MLP training on MNIST (NPU edition) |
| L1-03 | 🟡 Intermediate | Convolutional Neural Network Fundamentals | Convolution / pooling / batch normalization; classic architectures (LeNet / AlexNet / VGG / ResNet); CNN compute characteristics (Conv → im2col → GEMM); NPU Conv acceleration principles | ResNet training on CIFAR-10 (NPU adaptation and performance comparison) |
| L1-04 | 🟡 Intermediate | Sequence Models and Recurrent Networks | RNN/LSTM/GRU principles; vanishing/exploding gradients; Seq2Seq; NPU optimization for sequential data | LSTM text classification (NPU edition) |
| L1-05 | 🟡 Intermediate | Transformer Architecture and Self-Attention | Self-attention / Q, K, V / Multi-Head Attention; positional encoding; Encoder-Decoder; Transformer compute characteristics (intensive GEMM + Softmax); NPU Cube + Vector collaboration | Implement Transformer Encoder from scratch (NPU edition) |
| L1-06 | 🟡 Intermediate | Deep Learning Training Optimization | Optimizers (SGD / Adam / AdamW); learning rate scheduling; mixed-precision training (FP16/BF16/FP8); gradient accumulation; NPU mixed-precision support | Mixed-precision ResNet training comparing accuracy, speed, and memory |
| L1-07 | 🔴 Advanced | Deep Learning Inference Optimization | Inference vs. training differences; model compression (pruning / quantization / distillation); operator fusion; inference engines (ONNX Runtime / Ascend ACL); NPU inference optimization | Quantize ResNet and deploy on NPU, comparing accuracy and latency |
| L1-08 | 🔴 Advanced | Distributed Training Fundamentals | Data parallelism principles; AllReduce communication; HCCL communication library; multi-NPU training frameworks (DDP); NPU multi-card interconnects (HCCS/RoCE) | Multi-NPU data-parallel ResNet training (Ascend multi-card) |

#### 1.2 Computer Vision

| ID | Level | Atomic Course | Core Content | Hands-On Project |
|------|------|---------|---------|---------|
| L1-09 | 🟢 Beginner | Computer Vision Fundamentals and Image Preprocessing | Image representation (pixels / channels / color spaces); geometric transforms; normalization; data augmentation; CV task taxonomy; NPU image preprocessing acceleration | Image preprocessing pipeline (NPU DVPP acceleration) |
| L1-10 | 🟡 Intermediate | Object Detection Algorithms | Two-stage detectors (R-CNN / Faster R-CNN); single-stage detectors (YOLO / SSD); anchor mechanisms; NMS; detection evaluation (mAP); NPU detection operator optimization | YOLO object detection inference and fine-tuning (NPU edition) |
| L1-11 | 🟡 Intermediate | Image Segmentation Algorithms | Semantic segmentation (FCN / DeepLab); instance segmentation (Mask R-CNN); U-Net; segmentation evaluation (mIoU); NPU segmentation operator optimization | U-Net medical image segmentation training (NPU edition) |
| L1-12 | 🔴 Advanced | Video Understanding and Temporal Modeling | Video representation; optical flow; action recognition (I3D / SlowFast / Video Swin); temporal modeling; video data loading optimization; NPU video decoding acceleration | Video classification model inference (NPU hardware video decoding) |
| L1-13 | 🔴 Advanced | Computer Vision Deployment and Optimization | CV deployment challenges; AclNN inference optimization (operator fusion / accuracy calibration / dynamic shapes); INT8 quantization; multi-stream concurrency; edge deployment; NPU inference performance tuning | Deploy YOLO with AclNN and optimize latency (NPU profiling) |
| L1-14 | 🔴 Advanced | 3D Vision and Point Cloud Processing | Point cloud representation and features; PointNet/PointNet++; voxel-based methods; 3D object detection; NeRF and neural rendering; NPU irregular data processing | PointNet point cloud classification (NPU edition) |

#### 1.3 Generative AI

| ID | Level | Atomic Course | Core Content | Hands-On Project |
|------|------|---------|---------|---------|
| L1-15 | 🟢 Beginner | Generative AI Fundamentals and Probabilistic Models | Taxonomy of generative models (explicit / implicit); probability foundations; autoregressive models; VAE principles; evaluation metrics (FID/IS); NPU generative model support | VAE MNIST digit generation (NPU edition) |
| L1-16 | 🟡 Intermediate | Diffusion Model Principles | Forward diffusion / reverse denoising; DDPM training objective; DDIM accelerated sampling; diffusion compute characteristics (repeated GEMM + U-Net); NPU diffusion acceleration | DDPM training and sampling on a small dataset (NPU edition) |
| L1-17 | 🟡 Intermediate | Text-to-Image Generation | Latent Diffusion; Stable Diffusion architecture (VAE + UNet + CLIP); Classifier-Free Guidance; ControlNet; LoRA fine-tuning; NPU text-to-image inference optimization | Stable Diffusion inference + LoRA fine-tuning (NPU edition) |
| L1-18 | 🟡 Intermediate | Generative Adversarial Networks | GAN principles and training challenges; DCGAN; WGAN-GP; StyleGAN; image-to-image translation (CycleGAN / Pix2Pix); NPU GAN training optimization | StyleGAN face generation inference (NPU edition) |
| L1-19 | 🔴 Advanced | Speech Synthesis and TTS | Speech signal fundamentals; vocoders (WaveNet / HiFi-GAN); TTS architectures (Tacotron / FastSpeech); voice cloning; NPU speech generation acceleration | TTS model inference and fine-tuning (NPU edition) |
| L1-20 | 🔴 Advanced | Video Generation Models | Video diffusion principles; spatiotemporal attention; Sora-like architectures; animation generation; compute challenges (memory / speed); NPU video generation optimization | Video generation model inference for short clips (NPU edition) |
| L1-21 | 🔴 Advanced | Generative AI Deployment and Inference Optimization | Generative inference challenges (iterative sampling / large memory footprint); sampling acceleration (DDIM / DPM-Solver); memory optimization (Flash Attention / tensor parallelism); batched generation; inference serving architecture; NPU generative model serving | Deploy Stable Diffusion inference service and optimize QPS (NPU edition) |

#### 1.4 Large Language Models

| ID | Level | Atomic Course | Core Content | Hands-On Project |
|------|------|---------|---------|---------|
| L1-22 | 🟢 Beginner | Large Language Model Fundamentals and Evolution | LLM evolution (GPT / LLaMA / Claude); Scaling Laws; emergent abilities; LLM compute characteristics (massive GEMM, KV Cache, long sequences); NPU LLM support | LLM inference hands-on (local NPU deployment of a 7B model) |
| L1-23 | 🟢 Beginner | Prompt Engineering and In-Context Learning | Prompt design principles; Few-shot / Zero-shot; Chain-of-Thought; ReAct; Self-Consistency; context window limits; NPU long-context support | Prompt engineering experiments across tasks (NPU inference) |
| L1-24 | 🟡 Intermediate | LLM Fine-Tuning Techniques | Full-parameter vs. parameter-efficient fine-tuning; SFT; LoRA/QLoRA principles; Adapter; Prefix Tuning; fine-tuning dataset construction; NPU fine-tuning support | LoRA instruction fine-tuning of a 7B model (NPU edition) |
| L1-25 | 🟡 Intermediate | Retrieval-Augmented Generation (RAG) | RAG architecture and motivation; vector retrieval (Embedding / ANN); chunking strategies; reranking; RAG evaluation; RAG vs. fine-tuning trade-offs; NPU vector search acceleration | Build a document QA RAG system (NPU edition) |
| L1-26 | 🟡 Intermediate | LLM Evaluation and Safety | Evaluation benchmarks (MMLU / HumanEval / GSM8K); hallucination detection and mitigation; safety alignment; red-teaming; content filtering; model watermarking; compliance | LLM safety evaluation lab (NPU inference) |
| L1-27 | 🔴 Advanced | LLM Pre-Training | Pre-training data engineering (cleaning / deduplication / mixing); pre-training objectives (CLM / MLM); training pipeline; training stability; data loading optimization; NPU large-scale pre-training | Small-scale LLM pre-training (100M parameters, multi-NPU) |
| L1-28 | 🔴 Advanced | Alignment and RLHF | Alignment problem; reward model training; PPO algorithm; DPO; RLAIF; evolution of alignment techniques; NPU RLHF training support | DPO alignment experiment on a small model (NPU edition) |
| L1-29 | 🔴 Advanced | KV Cache and Inference Optimization | Inference challenges (long sequences / high concurrency / low latency); KV Cache principles; PagedAttention; Continuous Batching; speculative decoding; quantization (GPTQ / AWQ / FP8); Flash Attention; NPU inference engine optimization | Deploy a 7B model with vLLM/MindIE and compare throughput/latency (NPU edition) |
| L1-30 | 🔴 Advanced | Distributed LLM Training | Motivation (memory / compute); Tensor Parallelism (TP); Pipeline Parallelism (PP); Sequence Parallelism (SP); ZeRO; 3D parallelism; communication optimization (HCCL / AllReduce); NPU SuperPod training | Multi-NPU training of a 7B model with TP + PP (NPU edition) |
| L1-31 | 🔴 Advanced | AI Agents and Multimodal LLMs | Agent architecture (planning / memory / tool use); Function Calling; Multimodal LLMs (LLaVA / GPT-4V); vision-language alignment; agent evaluation; NPU multimodal inference support | Build a multimodal agent for image-text QA + tool use (NPU edition) |
| L1-32 | 🔴 Advanced | Model Quantization and Compression | Quantization principles (PTQ / QAT); quantization granularity (per-tensor / per-channel / per-group); low-precision inference (INT8 / INT4 / FP8); knowledge distillation; structured/unstructured pruning; NPU quantization toolchain | INT4 quantization and deployment of a 7B model comparing accuracy, speed, and memory (NPU edition) |

#### 1.5 Scientific Computing

| ID | Level | Atomic Course | Core Content | Hands-On Project |
|------|------|---------|---------|---------|
| L1-33 | 🟢 Beginner | Introduction to Scientific Computing and HPC | HPC applications (physics / chemistry / biology / meteorology); scientific computing characteristics (large-scale floating-point compute, regular memory access, strong scaling); performance metrics (FLOPS / bandwidth / latency); Amdahl's & Gustafson's Laws; NPU scientific computing support | HPC benchmark testing (STREAM / LINPACK, NPU edition) |
| L1-34 | 🟡 Intermediate | Parallel Programming Fundamentals | Parallel computing concepts (task / data parallelism); parallel decomposition methods; MPI basics; OpenMP basics; parallel debugging and performance profiling; NPU parallel programming model | MPI + OpenMP parallel matrix multiplication (CPU + NPU collaboration) |
| L1-35 | 🟡 Intermediate | Parallel Patterns in Scientific Computing | Common parallel patterns (Map / Reduce / Stencil / Scan); domain and functional decomposition; load balancing; communication-computation overlap; mapping parallel patterns to NPU | Parallel stencil computation for the heat equation (NPU edition) |
| L1-36 | 🟡 Intermediate | Dense Linear Algebra | BLAS/LAPACK libraries; GEMV/GEMM optimization (tiling / packing / prefetching); matrix factorizations (LU / QR / SVD); eigenvalue problems; NPU dense linear algebra library (AscendBLAS) | Hand-written tiled GEMM optimized to 80% of AscendBLAS performance (NPU edition) |
| L1-37 | 🟡 Intermediate | Sparse Linear Algebra | Sparse matrix formats (CSR / COO / ELL / CSR5); SpMV optimization; sparse matrix factorization; iterative solvers (CG / GMRES); NPU sparse computing support | SpMV optimization + Conjugate Gradient (CG) solver (NPU edition) |
| L1-38 | 🔴 Advanced | Fourier Transforms and Spectral Methods | DFT definition and properties; FFT algorithms (Cooley-Tukey); FFT performance optimization; spectral methods for PDEs; convolution theorem; NPU FFT library (AscendFFT) | NPU FFT implementation and performance analysis |
| L1-39 | 🔴 Advanced | Sparse Matrices and Graph Computing | Graph traversal (BFS / DFS); shortest paths (Dijkstra); PageRank; Graph Neural Network fundamentals; irregular memory access optimization; NPU graph computing support | NPU BFS + PageRank implementation |
| L1-40 | 🔴 Advanced | Scientific Computing Performance Optimization Case Studies | Performance analysis and optimization of real-world scientific computing workloads; Roofline analysis; profiling toolchains; bottleneck identification and tuning; NPU scientific computing tuning practice | NPU performance optimization case study on a real CFD/MD application |
| L1-41 | 🔴 Advanced | Supercomputing Systems and Large-Scale Parallelism | Supercomputer architecture (nodes / interconnects / storage); Top500; large-scale parallelism challenges; heterogeneous computing (CPU + NPU + DPU); collaborative computing; large-scale I/O; job scheduling (Slurm); Ascend Supercomputing (Atlas 900 SuperPod) | Multi-node large-scale parallel GEMM/FFT on an NPU SuperPod |

#### 1.6 Recommender Systems

| ID | Level | Atomic Course | Core Content | Hands-On Project |
|------|------|---------|---------|---------|
| L1-42 | 🟢 Beginner | CTR Prediction, DIN, and DSSM | End-to-end recommender pipeline (retrieval → ranking → reranking); CTR estimation basics (feature engineering / DeepFM / Wide&Deep); sequential interest modeling (DIN attention mechanism); dual-tower retrieval and vector search (DSSM + ANN); multi-task learning (MMOE / PLE); NPU recommendation model training and inference | End-to-end DeepFM/DIN/DSSM training and inference (NPU edition, Torch-RecHub) |
| L1-43 | 🟡 Intermediate | Recommender System Auto-Fusion and Dynamic Graph Performance Optimization | Operator fusion strategies for recommender models (Embedding fusion / feature-crossing fusion); dynamic graph optimization (dynamic shape handling / subgraph reuse); auto-fusion Pass development; profiling and bottleneck localization; NPU graph optimization for recommendation workloads | Recommender model auto-fusion optimization and performance benchmarking (NPU edition) |
| L1-44 | 🔴 Advanced | Multi-NPU Recommender Training Tuning and Custom Operator Development | Multi-NPU training challenges (Embedding parallelism / data parallelism); multi-card tuning (parallel strategies / communication optimization / load balancing); custom recommendation operators (feature crossing / sampling / negative sampling); graph integration and production deployment; large-scale NPU recommender training | Multi-NPU training tuning + custom operator development and deployment (NPU edition) |

---

### L2 Framework Layer (30 Courses)

> Designed for framework developers and senior algorithm engineers, focusing on NPU adaptation, training/inference optimization, graph frameworks, and advanced techniques for PyTorch, TensorFlow, and GE.

#### 2.1 Framework Layer Overview

| ID | Level | Atomic Course | Core Content | Hands-On Project |
|------|------|---------|---------|---------|
| L2-30 | 🟢 Beginner | From Turing to CANN: The Story of AI and the LLM Computing Foundation | Evolution of AI (Turing's question → two AI winters → deep learning revival → Transformer → LLM era); computational essence of LLMs (tokenization → embeddings → attention → massive matrix multiplication); two sides of the computing foundation (Ascend hardware: AI Core / SuperPod; CANN software: acceleration libraries / programming stack / runtime); panoramic view of CANN's bridging architecture and learning roadmap | First NPU hands-on experience: run Torch NPU HelloWorld and inspect AI Core info |

#### 2.2 Framework Fundamentals

| ID | Level | Atomic Course | Core Content | Hands-On Project |
|------|------|---------|---------|---------|
| L2-01 | 🟢 Beginner | PyTorch NPU Quick Start | PyTorch architecture overview; NPU device abstraction (`torch.npu`); migrating tensors, models, and optimizers to NPU; common errors and debugging; PyTorch NPU environment setup | PyTorch NPU HelloWorld: MNIST training migration |
| L2-02 | 🟢 Beginner | TensorFlow NPU Quick Start | TensorFlow architecture overview; NPU device adaptation; Keras model migration; TensorFlow NPU environment setup | TensorFlow NPU HelloWorld: CIFAR-10 training migration |
| L2-03 | 🟢 Beginner | Introduction to the GE Framework | GE (Graph Engine) architecture overview; computation graph representation and optimization; graph compilation pipeline; relationship between GE and PyTorch/ACL; GE environment setup | GE graph construction and execution HelloWorld |
| L2-29 | 🟢 Beginner | Ascend AI Industry Ecosystem and CANN Architecture Fundamentals | Panoramic Ascend AI industry ecosystem (chips / hardware / software / developer community); CANN full-stack architecture (driver / firmware / runtime / compiler / acceleration libraries / toolchain); Ascend hardware lineup (Atlas series / cloud / edge); integrating CANN with mainstream AI frameworks (PyTorch / TensorFlow / MindSpore); developer ecosystem and resource navigation | CANN environment setup and NPU compute verification (HelloWorld) |

#### 2.3 Training Techniques

| ID | Level | Atomic Course | Core Content | Hands-On Project |
|------|------|---------|---------|---------|
| L2-04 | 🟡 Intermediate | PyTorch NPU Data Loading and Training Pipeline | DataLoader optimization (`prefetch` / `pin_memory` / `npu_workers`); data preprocessing pipelines; training loop best practices; gradient accumulation and gradient checkpointing; NPU training performance profiling | Optimize ResNet training data loading pipeline (NPU edition) |
| L2-05 | 🟡 Intermediate | Introduction to LLM Training | LLM training challenges (memory / compute / stability); Distributed Data Parallel (DDP); mixed-precision training; gradient clipping; learning rate warmup; NPU LLM training basics | 7B model DDP training quick start (multi-NPU) |
| L2-06 | 🟡 Intermediate | TorchNPU Practice | TorchNPU architecture and internals; custom NPU operator registration; custom NPU backward pass; NPU device extension APIs; TorchNPU debugging techniques | Implement a custom NPU operator and integrate it into PyTorch |
| L2-07 | 🟡 Intermediate | TorchAir | TorchAir architecture and internals; Air intermediate representation; graph capture and graph optimization; collaboration between TorchAir and GE; TorchAir performance tuning | Optimize model inference performance with TorchAir |
| L2-08 | 🟡 Intermediate | Torch NPU LLM Training Practice with Receipt | Introduction to the Receipt repository; typical LLM training recipes; hyperparameter configuration; distributed training setup; training monitoring and checkpointing; NPU LLM training practice | Train a 13B model using Receipt (multi-NPU) |
| L2-09 | 🟡 Intermediate | AclGraph | AclGraph architecture and principles; graph construction APIs; graph compilation and execution; relationship between AclGraph and GE; AclGraph debugging | Build and execute a custom computation graph with AclGraph |
| L2-10 | 🔴 Advanced | Distributed Training Frameworks | Distributed training framework design (Megatron-LM / DeepSpeed); 3D parallelism (TP + PP + DP); sequence parallelism; ZeRO optimization; communication optimization; NPU adaptation of distributed training frameworks | Train a 70B model with Megatron-DeepSpeed (NPU SuperPod) |
| L2-20 | 🟢 Beginner | Training LLMs with CANN: SFT and RL Fundamentals | Core concepts of SFT and RL training; CANN training toolchain and framework (Torchtitan); Qwen3 baseline bring-up; training environment setup; introductory SFT/RL training workflow | Qwen3-1.7B SFT/RL baseline training bring-up (NPU edition) |
| L2-21 | 🟡 Intermediate | Intermediate LLM Training with CANN: SFT, RL, and varlen + CP Fusion | Fused adaptation of varlen attention and Context Parallelism (CP); eliminating padding redundancy; long-sequence training efficiency; RL backend development (vLLM rollout → reward → Actor update); multi-backend consistency verification | varlen + CP fused adaptation and RL backend development (NPU edition) |
| L2-22 | 🔴 Advanced | Advanced LLM Training (SFT & RL): Graph Optimization, Memory Tuning, and End-to-End Throughput | Computation graph staticization and AutoFuse optimization; selective Activation Checkpointing (AC) memory tuning; end-to-end throughput scaling with CP; FSDP2/TP/CP/PP parallel tuning; RL training pipeline optimization; A/B validation for training stability | Advanced SFT/RL performance optimization practice (NPU edition) |

#### 2.4 Inference Techniques

| ID | Level | Atomic Course | Core Content | Hands-On Project |
|------|------|---------|---------|---------|
| L2-11 | 🟡 Intermediate | LLM Inference Deployment | LLM inference challenges; inference engine architectures (MindIE / vLLM); model export and conversion; inference serving; NPU LLM inference deployment | Deploy a 7B model inference service with MindIE (NPU edition) |
| L2-12 | 🟡 Intermediate | Torch NPU LLM Deployment Practice with Receipt | Deployment recipes in the Receipt repo; model quantization and compression; inference configuration tuning; batched inference; NPU LLM deployment practice | Deploy a 13B model inference service using Receipt (NPU edition) |
| L2-13 | 🔴 Advanced | LLM Inference Optimization with Receipt | Inference performance profiling; KV Cache optimization; continuous batching; speculative decoding; operator fusion; peak NPU inference optimization | Optimize 7B model inference throughput to 80%+ of theoretical peak (NPU edition) |
| L2-14 | 🔴 Advanced | Inference Service Deployment and Load Testing | Serving architectures (REST / gRPC / streaming); load balancing; elastic scaling; load testing methodology (throughput / latency / P99); NPU inference service performance tuning | LLM inference service stress testing and performance tuning (NPU edition) |
| L2-15 | 🔴 Advanced | Model Quantization Techniques | Quantization principles (PTQ / QAT); granularity and calibration; low-precision inference (INT8 / INT4 / FP8); quantization-aware training; NPU quantization toolchain (AMCT) | 7B model INT4 quantization and accuracy recovery (NPU edition) |
| L2-23 | 🟢 Beginner | Deploying and Running Inference with CANN | Overview of the CANN inference toolchain; ATC model conversion and offline model compilation; AscendCL inference APIs; inference workflow and core concepts; introductory LLM inference deployment | Deploy and execute an inference model with CANN (NPU edition) |
| L2-24 | 🟡 Intermediate | CANN LLM Inference Optimization and Best Practices | Quantization (W8A8 / INT8); operator fusion optimization; graph mode (`aclGraph` / `npugraph_ex`); KV Cache optimization; multi-NPU parallel inference; profiling and bottleneck localization | LLM inference optimization best practices on Qwen3-8B (NPU edition) |
| L2-25 | 🔴 Advanced | Advanced CANN LLM Inference Optimization Practice | Multi-stream concurrency; Multi-Token Prediction (MTP); Prefill-Decode (PD) disaggregation; KV Cache Offload; low-bit quantization (FP8 / INT4); extreme performance tuning | Advanced LLM inference optimization with PD disaggregation, multi-stream, and low-bit quantization (NPU edition) |

#### 2.5 Advanced Topics

| ID | Level | Atomic Course | Core Content | Hands-On Project |
|------|------|---------|---------|---------|
| L2-16 | 🔴 Advanced | TorchNPU Graph Fusion | Graph fusion principles; common fusion patterns (Conv+BN+ReLU, GEMM+Bias+Activation); custom fusion rules; fusion performance analysis; NPU graph fusion tools | Implement a custom graph fusion Pass and verify performance gains (NPU edition) |
| L2-17 | 🔴 Advanced | Low-Level AI Infrastructure | AI infrastructure stack (driver / firmware / runtime / compiler); panoramic CANN architecture; AscendCL runtime; DVPP image/video processing; HCCL communication; NPU infrastructure tuning | Low-level CANN API programming (direct AscendCL invocation) |
| L2-18 | 🔴 Advanced | Advanced Reinforcement Learning | RL fundamentals (MDP / policy gradients); PPO / SAC algorithms; offline RL; multi-agent RL; RLHF; NPU RL training support | Train a robotic control task with PPO (NPU edition) |
| L2-19 | 🔴 Advanced | Multimodal Large Language Models | Multimodal architectures (CLIP / BLIP / LLaVA); vision encoders; vision-language alignment; multimodal instruction fine-tuning; multimodal inference optimization; NPU multimodal support | LLaVA multimodal model fine-tuning and inference (NPU edition) |

#### 2.6 Graph Frameworks

| ID | Level | Atomic Course | Core Content | Hands-On Project |
|------|------|---------|---------|---------|
| L2-26 | 🟢 Beginner | GE Graph Engine, TorchAir, and AutoFusion | GE (Graph Engine) architecture and graph compilation pipeline; TorchAir graph capture and optimization; AutoFusion fundamentals; collaboration among the three components; environment setup | Build and execute a computation graph with GE/TorchAir/AutoFusion (NPU edition) |
| L2-27 | 🟡 Intermediate | Graph Compilation and Custom Operator Graph Integration | Graph compilation configuration and optimization; custom operator prototype registration; `InferShape` / `InferDataType`; adapting operators to GE; graph integration debugging and verification | Integrate a custom operator into a GE graph and verify execution (NPU edition) |
| L2-28 | 🔴 Advanced | AutoFusion and SuperKernel | AutoFusion principles and fusion policy solving; SuperKernel whole-network compilation into a mega-operator; fusion performance profiling and tuning; advanced fusion Pass development | AutoFusion/SuperKernel fusion optimization and performance verification (NPU edition) |

---

### L3 Acceleration Libraries (13 Courses)

> Designed for operator developers and performance optimization engineers, focusing on the usage, extension, and performance optimization of CANN acceleration libraries.

#### 3.1 Aclnn Operator Library

| ID | Level | Atomic Course | Core Content | Hands-On Project |
|------|------|---------|---------|---------|
| L3-01 | 🟢 Beginner | Introduction to and Invocation of the Aclnn Operator Library | Aclnn architecture overview; operator taxonomy (compute / data movement / communication); invocation workflow (Workspace management / stream execution); common operator APIs; error handling and debugging | Implement a GEMM + Add + ReLU inference pipeline using Aclnn |
| L3-02 | 🟡 Intermediate | Aclnn Operator Library Custom Extension Guide | Aclnn operator registration mechanism; custom operator development workflow (TBE / AI CPU); operator prototype definition; operator adaptation and integration; performance benchmarking | Develop a custom Aclnn operator and integrate it into the operator library |

#### 3.2 GE Acceleration Library

| ID | Level | Atomic Course | Core Content | Hands-On Project |
|------|------|---------|---------|---------|
| L3-03 | 🟡 Intermediate | Integrating Operators into GE Graphs | GE graph compilation pipeline; operator prototype registration; `InferShape` / `InferDataType`; adapting operators to GE; graph integration debugging | Integrate a custom operator into a GE graph and execute it |
| L3-04 | 🟡 Intermediate | Custom Graph Construction Guide | GE graph construction APIs; node, edge, and tensor operations; subgraph construction; graph optimization entry points; graph serialization and loading | Build a custom computation graph using GE APIs |
| L3-05 | 🔴 Advanced | Custom Graph PASS Optimization Extension Guide | PASS optimization principles; common PASSes (constant folding / operator fusion / layout transformation); custom PASS development; PASS debugging and verification; performance analysis | Develop a custom graph fusion PASS and validate performance speedup |

#### 3.3 Communication Operator Library

| ID | Level | Atomic Course | Core Content | Hands-On Project |
|------|------|---------|---------|---------|
| L3-06 | 🟡 Intermediate | HCCL Communication Library User Guide | HCCL architecture overview; collective communication primitives (AllReduce / AllGather / ReduceScatter / Broadcast); communication group management; communication-computation overlap; performance tuning; multi-NPU communication | Implement multi-NPU AllReduce data-parallel training with HCCL |
| L3-07 | 🔴 Advanced | Custom Communication Operator Development Based on ASC | Custom communication operator development; collective algorithms (Ring / Tree / Halving-Doubling); topology-aware communication; performance benchmarking | Develop and optimize a custom AllToAll communication operator |

#### 3.4 C++ Parallel Algorithm Library (Thrust)

| ID | Level | Atomic Course | Core Content | Hands-On Project |
|------|------|---------|---------|---------|
| L3-08 | 🟢 Beginner | Introduction to the C++ Parallel Algorithm Library | Thrust library overview; device vectors and host vectors; core algorithms (`transform` / `reduce` / `sort`); iterators and predicates; NPU Thrust adaptation | Implement vector addition and reduction with Thrust (NPU edition) |
| L3-09 | 🟡 Intermediate | C++ Parallel Algorithm Practice for Classic Algorithms | Advanced algorithms (scan / partition / unique); custom operators and fusion; performance optimization (memory access patterns / vectorization); hybrid programming with Ascend C | Implement sparse matrix SpMV with Thrust (NPU edition) |

#### 3.5 Python Acceleration Libraries

| ID | Level | Atomic Course | Core Content | Hands-On Project |
|------|------|---------|---------|---------|
| L3-10 | 🟢 Beginner | Introduction to Python Parallel Computing | Python GIL and parallelism; multiprocessing / multithreading; NumPy vectorization; overview of NPU Python acceleration; introduction to AsNumpy | NumPy vectorization optimization exercises (benchmarked against NPU AsNumpy) |
| L3-11 | 🟡 Intermediate | AsNumpy Programming Practice | AsNumpy architecture and internals; NPU tensor operations; device management; interoperability with NumPy; performance optimization; troubleshooting | Implement matrix operations with AsNumpy and benchmark against NumPy |
| L3-12 | 🟡 Intermediate | Math-Python Programming Practice | Math-Python library overview; accelerated math functions; linear algebra routines; random number generation; interoperability with AsNumpy; NPU math library optimization | Implement scientific computing tasks with Math-Python (NPU edition) |
| L3-13 | 🟡 Intermediate | Parallel Algorithm Practice: Thrust-Python | Thrust-Python bindings; invoking C++ parallel algorithms from Python; wrapping custom algorithms; performance benchmarking | Implement sorting and reduction with Thrust-Python (NPU edition) |

---

### L4 Programming, Compilation, and NPU Architecture (47 Courses)

> Designed for operator development engineers and architects, focusing on low-level NPU programming models, multi-language operator programming, compilation toolchains, and hardware architecture.

#### 4.1 Ascend C Operator Programming

> The native NPU operator programming language, providing complete hardware programming capabilities to achieve peak performance. **Unified coverage of both A2/A3 and Ascend 950 platforms**: platform-specific differences are organized as chapters within each course (e.g., L4-02 SIMD Programming Model contains dedicated chapters for A2/A3 and 950), with no platform prefixes in directory or course names.

| ID | Level | Atomic Course | Core Content | Hands-On Project |
|------|------|---------|---------|---------|
| L4-01 | 🟢 Beginner | Ascend C Quick Start | Heterogeneous computing concepts (Host + Device); NPU architecture overview; Ascend C overview; quick start and lightweight direct kernel invocation | Ascend C quick-start lab (including lightweight direct kernel invocation track) |
| L4-02 | 🟡 Intermediate | Ascend C SIMD Programming Model | SIMD programming model: kernel function definition, memory hierarchy, synchronization mechanisms, operator compilation, and Streams (A2/A3 vs. 950 dual-platform comparison) | Complete vector addition operator implementation (dual-platform) |
| L4-03 | 🟡 Intermediate | Ascend C SIMD Memory Vector Operator Programming | Memory programming model; data movement and vector compute APIs (C API and base API); mask operations | Vector copy and mask operations lab; Softmax operator development |
| L4-04 | 🟡 Intermediate | Ascend C SIMD Reg Vector Operator Programming | Reg programming model; RegFile architecture (data / mask / address registers); Reg vector compute instructions; UB ↔ Reg data movement; unaligned registers | Reg vector operator development |
| L4-05 | 🟡 Intermediate | Ascend C SIMD Cube (Matrix) Operator Programming | Cube Unit and L0A/L0B/L0C; matrix multiplication launch; tiling strategies; data layouts (NZ Format); low-bit data types (A2/A3 and 950 dual-platform) | GEMM operator development (dual-platform) |
| L4-06 | 🟡 Intermediate | Ascend C SIMD Fused Operator Programming | Fused operator patterns; decoupled AIC/AIV implementation; inter-core synchronization and communication | Fused operator development (GEMM+Bias+ReLU / GELU) |
| L4-07 | 🟡 Intermediate | Ascend C SIMT Programming Model | SIMT programming model; Thread/Block concepts; differences and collaboration with SIMD; SIMT kernel function structure; shared memory; synchronization mechanisms | SIMT kernel function structure lab |
| L4-08 | 🟡 Intermediate | Ascend C SIMT Operator Programming | SIMT kernel development; irregular compute scenarios (e.g., Embedding); SIMT operator debugging | SIMT operator development |
| L4-09 | 🟡 Intermediate | Ascend C Debugging and Performance Profiling | Debugging toolchain (profiling / logging / simulation, per-platform SIMD/SIMT labs); performance analysis methods (Roofline / timeline); common bottleneck localization | Operator performance tuning practice |
| L4-10 | 🔴 Advanced | Ascend C SIMD Best Practices | Development paradigms for classic operators (Matmul / Softmax / LayerNorm / Add); extreme performance optimization (dual-issue / tiling / pipelining / memory access optimization); UB bank conflict and `DataCopy` case studies (A2/A3 and 950 dual-platform) | Extreme optimization of classic operators (to 90%+ of theoretical peak) |
| L4-11 | 🔴 Advanced | Ascend C SIMT Best Practices | SIMT operator best practices; debugging techniques; performance optimization | Extreme SIMT operator optimization |
| L4-12 | 🔴 Advanced | Ascend C SIMD & SIMT Hybrid Programming | SIMD and SIMT collaborative patterns; hybrid programming model; applicable scenarios; performance analysis | SIMD & SIMT hybrid operator development |
| L4-13 | 🔴 Advanced | Ascend C SIMD & SIMT Hybrid Operator Development Practice | Hybrid operator best practices; debugging techniques; performance optimization | Hands-on hybrid operator development |
| L4-14 | 🟡 Intermediate | Ascend C Single-Operator Invocation from PyTorch | Invoking custom Ascend C operators from PyTorch; operator registration; single-operator invocation workflow | Invoke a custom Ascend C operator in PyTorch |
| L4-15 | 🔴 Advanced | Ascend C Operator Graph Integration (PyTorch / AclGraph / GE) | Graph integration principles; multi-framework integration (PyTorch / AclGraph / GE); decoupling operator prototype from implementation; operator matching in graph optimization; verification and testing | Full-framework graph integration of a custom operator |
| L4-16 | 🟡 Intermediate | Ascend C Ecosystem Libraries | `asc-stl` (containers / algorithms / iterators); `asc-mathdx` (math function library); high-level APIs (encapsulating common patterns); use cases and best practices | Simplify operator development using `asc-stl` / `asc-mathdx` |
| L4-17 | 🔴 Advanced | Custom Communication Operator Development in Ascend C | Communication operator development fundamentals; custom collective primitives; topology awareness; performance optimization | Custom AllToAll communication operator development |

#### 4.2 PyPTO Operator Programming

> A Python-level NPU operator programming language balancing development productivity with fine-grained hardware control.

| ID | Level | Atomic Course | Core Content | Hands-On Project |
|------|------|---------|---------|---------|
| L4-31 | 🟢 Beginner | Introduction to PyPTO Operator Programming | PyPTO design philosophy (progressive hardware disclosure); programming model overview; relationship with Ascend C / Tensor API; development environment; HelloWorld | PyPTO vector addition operator development |
| L4-32 | 🟡 Intermediate | PyPTO Vector Operator Development and Tuning Practice | PyPTO vector programming model; tensor operations; data movement; VF granularity; masking; debugging and profiling | PyPTO LayerNorm operator development and tuning |
| L4-33 | 🟡 Intermediate | PyPTO Matrix Operator Development and Tuning Practice | PyPTO matrix programming; Cube invocation; tiling strategies; data layouts; GEMM development; performance tuning | PyPTO GEMM operator development and tuning |
| L4-34 | 🟡 Intermediate | PyPTO Fused Operator Development and Tuning Practice | PyPTO fused programming; operator fusion patterns; Cube + Vector collaboration; fusion performance analysis | PyPTO fused operator development (GEMM + Bias + GELU) |
| L4-35 | 🔴 Advanced | PyPTO Custom Optimization PASS Development Practice | PyPTO compilation stack; custom PASS development; graph optimization; performance benchmarking; advanced features | Develop a custom PyPTO fusion PASS |

**PyPTO Pro Operator Development** (L4-50~60, 11 courses targeting the PyPTO Pro programming paradigm on Ascend 950; completed in [04_ops_programming/02_pypto/pypto_pro/](./04_ops_programming/02_pypto/pypto_pro/)—11 chapters with 65 Notebooks + 11 chapter slide decks, marking the repository's first pilot placing Notebooks directly inside `standard_course`):

| ID | Level | Atomic Course | Core Content | Hands-On Project |
|------|------|---------|---------|---------|
| L4-50 | 🟢 Beginner | PyPTO Pro Quick Start | Introduction to heterogeneous computing (Host + Device); Ascend 950 hardware architecture and execution domains (AI Core, AIC/AIV, on-chip memory hierarchy); PyPTO Pro overview (Pythonic syntax, compiler attributes, comparison with Ascend C); lightweight direct `@jit` kernel invocation | Vector addition kernel (HelloWorld level) |
| L4-51 | 🟡 Intermediate | PyPTO Pro SIMD Programming Model | Kernel function definition and parameters; data objects (`Tensor`/`Tile`/`Ptr`) and `make_tensor`; memory hierarchy and data movement; `NBuffer` multi-buffering; synchronization mechanisms (`auto_mutex`, `event`, inter-core sync); JIT compilation workflow and compilation signatures | Double-buffered (`NBuffer`) vector operator |
| L4-52 | 🟡 Intermediate | PyPTO Pro SIMD Vector Operator Programming | Reg-level SIMD compute (VF function family); Tile-level vector compute; choosing between Reg and Tile approaches | RMSNorm operator |
| L4-53 | 🟡 Intermediate | PyPTO Pro SIMD Matrix Operator Programming | Cube compute model; fractal matrix layouts; multi-core tiling and dynamic shapes | GEMM operator (with dynamic shapes and multi-core tiling) |
| L4-54 | 🟡 Intermediate | PyPTO Pro SIMD Fused Operator Programming | Cube + Vector collaboration (compute/data-movement pipeline orchestration); fusion patterns; synchronization and buffer management in fused operators | GEMM + Bias + GELU fused operator |
| L4-55 | 🟡 Intermediate | PyPTO Pro SIMT Programming Model | SIMT thread hierarchy (Grid / Thread Block / Thread, `dim3`); thread indexing and SIMT entry launch (hybrid structure with outer Kernel); shared Tiles and inter-thread synchronization; branching and warp divergence | Thread model fundamentals lab (indexed copy / elementwise operator) |
| L4-56 | 🟡 Intermediate | PyPTO Pro SIMT Operator Programming | SIMT kernel development (atomic operations); irregular compute workloads (Embedding Gather/Scatter, histograms); SIMT operator debugging | SIMT Gather operator (Embedding scenario) |
| L4-57 | 🟡 Intermediate | PyPTO Pro Operator Debugging and Performance Optimization | Functional debugging methods; sanitizer; performance profiling and bottleneck localization; pipeline optimization and automatic parallel pipelining; advanced Cube usage | Operator performance tuning practice (before/after quantitative comparison) |
| L4-58 | 🔴 Advanced | PyPTO Pro SIMD & SIMT Collaborative Programming and Tuning | Co-design of dense SIMD segments and sparse SIMT segments within a single kernel; classic collaborative scenarios (sparse index-selection operators); SIMT warp divergence and occupancy tuning; collaborative operator profiling | Collaborative operator development and tuning (sparse indexing + dense compute) |
| L4-59 | 🔴 Advanced | PyPTO Pro Capstone Project I: SDPA | SDPA algorithm specification and online softmax; tiling strategy and multi-core load balancing; Cube + Vector fused implementation; accuracy verification methodology; comprehensive performance tuning | Complete SDPA implementation + accuracy verification + tuning |
| L4-60 | 🔴 Advanced | PyPTO Pro Capstone Project II: Gated-KV SDPA (MLA Scenario) | Gated-KV selection algorithm specification (sparse attention selecting KV blocks by gating scores); SIMT gating/indexing stage paired with SIMD/Cube dense compute stage; structural comparison and refactoring path from SDPA; accuracy verification and tuning | Pedagogical implementation of Gated-KV SDPA |

#### 4.3 TileLang Operator Programming

> A Tile-abstraction-based NPU operator programming language focused on expressive, high-efficiency matrix and tensor computation.

| ID | Level | Atomic Course | Core Content | Hands-On Project |
|------|------|---------|---------|---------|
| L4-36 | 🟢 Beginner | Introduction to TileLang Operator Programming | TileLang design philosophy (Tile abstraction); programming model overview; relationship with other languages; development environment; HelloWorld | TileLang vector addition operator development |
| L4-37 | 🟡 Intermediate | TileLang Vector Operator Development and Tuning Practice | TileLang vector programming; Tile operations; data movement; masking; debugging and profiling | TileLang LayerNorm operator development and tuning |
| L4-38 | 🟡 Intermediate | TileLang Matrix Operator Development and Tuning Practice | TileLang matrix programming; Tile tiling; Cube invocation; GEMM development; performance tuning | TileLang GEMM operator development and tuning |
| L4-39 | 🟡 Intermediate | TileLang Fused Operator Development and Tuning Practice | TileLang fused programming; Tile-level fusion; Cube + Vector collaboration; performance analysis | TileLang fused operator development |
| L4-40 | 🔴 Advanced | TileLang Expert Mode and Advanced Features | TileLang expert mode; low-level hardware control; custom scheduling; advanced optimizations; pushing hardware limits | TileLang extreme performance optimization practice |

#### 4.4 PyAsc Operator Programming

> A Python-level Ascend programming interface supporting both Tensor programming and SIMT programming modes.

| ID | Level | Atomic Course | Core Content | Hands-On Project |
|------|------|---------|---------|---------|
| L4-41 | 🟢 Beginner | Introduction to PyAsc Operator Programming | PyAsc design philosophy; programming model overview (dual Tensor/SIMT modes); relationship with other languages; development environment; HelloWorld | PyAsc vector addition operator development |
| L4-42 | 🟡 Intermediate | PyAsc Tensor Programming Development and Tuning Practice | PyAsc Tensor programming model; tensor operations; data movement; compute launch; debugging and profiling | PyAsc Tensor-mode operator development |
| L4-43 | 🟡 Intermediate | PyAsc SIMT Programming Development and Tuning Practice | PyAsc SIMT programming model; Thread/Block; shared memory; synchronization; irregular compute support; debugging and profiling | PyAsc SIMT-mode operator development (e.g., Embedding) |
| L4-44 | 🔴 Advanced | PyAsc Advanced Features Programming Practice | PyAsc advanced features; Tensor + SIMT hybrid programming; custom scheduling; peak performance optimization | Hands-on practice with PyAsc advanced features (complex operator development) |

#### 4.5 Operator Development with CANNBot

> An AI-assistant-driven operator development paradigm leveraging CANNBot to accelerate operator authoring and knowledge capture.

| ID | Level | Atomic Course | Core Content | Hands-On Project |
|------|------|---------|---------|---------|
| L4-45 | 🟢 Beginner | Introduction to CANNBot and Programming Practice | CANNBot design philosophy; feature overview (code generation / debugging / optimization suggestions); usage guide; integration with the CANN toolchain; best practices | Develop a simple operator (vector addition) using CANNBot |
| L4-46 | 🟡 Intermediate | CANNBot Knowledge Base and Skills Contribution Practice | CANNBot knowledge base architecture; Skills development specification; custom Skill authoring; knowledge base contribution workflow; quality assurance | Develop a custom CANNBot Skill and contribute it to the knowledge base |

#### 4.6 NPU Architecture

> Designed for architects and senior engineers to understand NPU design philosophy, architectural responses to AI workloads, and performance optimization from a computer architecture perspective.

| ID | Level | Atomic Course | Core Content | Hands-On Project |
|------|------|---------|---------|---------|
| L4-47 | 🟡 Intermediate | Architectural Challenges in the AI Era | LLM workload characteristics (compute / storage / memory access); limitations of CPU/GPU architectures; new architectural requirements of AI (specialization / high bandwidth / low latency); review of classic architecture principles (DSA / memory hierarchy / pipelining / locality) | LLM workload Roofline analysis lab |
| L4-48 | 🟡 Intermediate | How NPUs Address AI-Era Architectural Challenges | Four dimensions of NPU architecture design: compute units (three-unit heterogeneous Cube / Vector / Scalar); memory hierarchy (software-managed UB / L0 / RegFile); data movement (NDDMA multi-dimensional transfer / ND & NZ layouts); programming models (multi-layer abstraction from Ascend C → Tensor API → PyPTO); architectural principles underlying each dimension | Four-dimensional NPU architectural analysis and comparison (CPU / GPU / NPU) |
| L4-49 | 🔴 Advanced | Single-Chip NPU Performance Optimization and SuperPod Evolution | Single-chip optimization methodology (data and task partitioning / pipeline parallelism / memory access optimization / compute optimization); physical limits of a single chip (compute / bandwidth / capacity / power); SuperPod architecture; multi-chip interconnects (HCCS / PCIe / RoCE); distributed parallelism (TP / PP / DP / SP); architectural evolution from single chip to SuperPod | Single-chip NPU performance optimization lab + SuperPod architecture analysis |

---

## III. Numbering and Difficulty Conventions

- **Course ID** `Lx-yy`: `x` = technical stack layer (`1` Applications / `2` Frameworks / `3` Acceleration Libraries / `4` Programming & Chip Architecture); `yy` is numbered sequentially within each layer from Beginner → Intermediate → Advanced.
- **Three Difficulty Levels**: Beginner (conceptual understanding / first run), Intermediate (systematic hands-on practice), Advanced (deep optimization and extension).
- **Dual-Platform Consolidation**: L4 Ascend C courses (Section 4.1, L4-01~17) **uniformly cover both A2/A3 and Ascend 950 platforms**, with platform differences organized as chapters inside each course and no platform prefixes in directory or course names. Following the topic-based reorganization of Ascend C, IDs L4-18~30 were retired while all other tracks (L4-31~49) retain their original IDs.
- **PyPTO Pro Numbering Block**: The 11 PyPTO Pro courses in Section 4.2 use the contiguous new ID block L4-50~60 immediately following L4-49; the Tensor courses (L4-31~35) keep their existing IDs.

## IV. Standard Structure of Each Course (Single Session)

| Segment | Time Share | Content |
|------|---------|------|
| Hook | 5% | Real-world problem or data opening (cognitive conflict) |
| Core Content | 60% | Lecture instruction and live demonstration of the session's topic |
| Interactive Checkpoints | 15% | Quick concept quizzes, brief discussions, or in-class exercises |
| Summary & Call to Action | 20% | Key takeaways + next-step hands-on guidance |

## V. Hands-On Practice Suite (Dual-Platform × Three Difficulty Tiers)

- **`cann-learning-hub`** (Tutorial-oriented, practicing *"how to do it"*): Guided follow-along Notebooks.
- **`CANNJudge`** (Judge-oriented, verifying *"correctness and speed"*): Generalized operator online evaluation.
- Each chapter's practice set includes **Easy / Medium / Hard** problems (Easy = guided bring-up; Medium = variant modification; Hard = independent implementation + performance targets).

## VI. Assembly Relationship Examples

```
Textbooks (Dual) ↔ Atomic Courses ↔ New Courses (6) / Bootcamps (1d / 2d / 2w / 4w)
Traditional Courses: Three-Act Architecture = pedagogical adaptation of L4-47~49;
                     Computer Organization Special Topic = excerpt of L4-48;
                     Parallel Computing Ch. 6 = integration of L4-47~49;
                     Hardware Security Ch. 6 = integration of L4-48
```

- **Framework Layer Overview (L2-30)**: *From Turing to CANN* — the opening introductory lecture for the Framework Layer, ideal as the kickoff overview for Bootcamps and intensive workshops as well as the recommended entry point for L2 (main deck [from_turing_to_cann_ai_story_and_llm_computing_foundation.pptx](./02_framework/01_overview/from_turing_to_cann_ai_story_and_llm_computing_foundation.pptx), 75 slides across 4 parts).
- **Bootcamps (Four Progressive Tracks)**: 1-Day Camp ≈ excerpts of L1-25/26, L1-31, L4-01/07, L4-45; 2-Day Camp ≈ +L4-14 and AI General Education (L2-30); 2-Week Camp ≈ +L2-08/09, L4-03/05; 4-Week Camp ≈ +L3-06, L4-15, Graph Frameworks (L2-26~28), and end-to-end training & inference (see [01_bootcamp](../01_bootcamp/README.md)).
- **Six New Courses**: Each chapter maps to 1–3 atomic courses (see the course mapping table).
- **Traditional Courses**: Three-Act Computer Architecture = pedagogical adaptation of L4-47/48/49; Computer Organization Special Topic main deck = consolidated abridged edition of L4-48 and L4-47~49 ([npu_architecture_and_ascend_c_programming_introduction.pptx](./04_ops_programming/01_ascendc/npu_architecture_and_ascend_c_programming_introduction.pptx), 64 slides across 3 parts); all 11 syllabi are listed in [02_traditional_courses](../02_traditional_courses/README.md).
- **CANN Training / Inference / Graph Frameworks**: L2-20~25 (CANN Training & Inference Beginner/Intermediate/Advanced), L2-26~28 (Graph Frameworks Beginner/Intermediate/Advanced), L2-29 (Ascend AI Industry Ecosystem).
- **Recommender Systems**: L1-42~44 (CTR/DIN/DSSM → Auto-Fusion Optimization → Multi-NPU Tuning + Custom Operators).

---

## VII. Further Learning References

| Resource | Link | Purpose |
|------|------|------|
| Ascend C API Implementation & Samples | <https://gitcode.com/cann/asc-devkit> | API source code, API usage examples, and operator reference implementations |
| Ascend C Programming Guide | <https://asc.gitcode.com> | Programming model, API usage, and best practices |
| CANN Operator Domain Samples Repository | <https://gitcode.com/cann/cann-samples/tree/master/Samples/> | Domain-specific operator implementation samples (benchmark/reference implementations) |
| CANN Learning Hub | <https://gitcode.com/cann/cann-learning-hub/> | Full-stack tutorials and Notebook exercises (hands-on assignment platform) |
| Textbook *Ascend C Heterogeneous Parallel Programming* | <https://gitcode.com/HIT1920/AscendCBook> | Heterogeneous parallel programming textbook |
