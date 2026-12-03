# cann-learning-hub

> `cann-learning-hub` is the official open-source learning hub repository for the CANN (Compute Architecture for Neural Networks) ecosystem, dedicated to cultivating NPU-accelerated computing development skills and bringing together full-stack learning resources from beginner to advanced levels. The repository covers a wide range of CANN full-stack accelerated computing examples and best-practice tutorials, supporting both online and offline interactive execution via Jupyter Notebooks so developers can get started with zero friction. We are committed to building a dynamic, comprehensive CANN knowledge platform that systematically organizes quick-start guides, advanced optimization tutorials, curated operator and model examples, and validated best practices. Through continuous iteration and updates, we help developers rapidly master CANN development skills, efficiently unleash Ascend NPU compute power, and accelerate AI application development and innovation. Developers are warmly invited to contribute case studies, tutorials, documentation, and learning resources to co-build an open, shared CANN developer ecosystem.

[![Zread](https://img.shields.io/badge/Zread-Ask_AI-_.svg?style=flat&color=0052D9&labelColor=000000&logo=data%3Aimage%2Fsvg%2Bxml%3Bbase64%2CPHN2ZyB3aWR0aD0iMTYiIGhlaWdodD0iMTYiIHZpZXdCb3g9IjAgMCAxNiAxNiIgZmlsbD0ibm9uZSIgeG1sbnM9Imh0dHA6Ly93d3cudzMub3JnLzIwMDAvc3ZnIj4KPHBhdGggZD0iTTQuOTYxNTYgMS42MDAxSDIuMjQxNTZDMS44ODgxIDEuNjAwMSAxLjYwMTU2IDEuODg2NjQgMS42MDE1NiAyLjI0MDFWNC45NjAxQzEuNjAxNTYgNS4zMTM1NiAxLjg4ODEgNS42MDAxIDIuMjQxNTYgNS42MDAxSDQuOTYxNTZDNS4zMTUwMiA1LjYwMDEgNS42MDE1NiA1LjMxMzU2IDUuNjAxNTYgNC45NjAxVjIuMjQwMUM1LjYwMTU2IDEuODg2NjQgNS4zMTUwMiAxLjYwMDEgNC45NjE1NiAxLjYwMDFaIiBmaWxsPSIjZmZmIi8%2BCjxwYXRoIGQ9Ik00Ljk2MTU2IDEwLjM5OTlIMi4yNDE1NkMxLjg4ODEgMTAuMzk5OSAxLjYwMTU2IDEuMDY4NjQgMS42MDE1NiAxMS4wMzk5VjEzLjc1OTlDMS42MDE1NiAxNC4xMTM0IDEuODg4MSAxNC4zOTk5IDIuMjQxNTYgMTQuMzk5OUg0Ljk2MTU2QzUuMzE1MDIgMTQuMzk5OSA1LjYwMTU2IDE0LjExMzQgNS42MDE1NiAxMy43NTk5VjExLjAzOTlDNS42MDE1NiAxMC42ODY0IDUuMzE1MDIgMTAuMzk5OSA0Ljk2MTU2IDEwLjM5OTlaIiBmaWxsPSIjZmZmIi8%2BCjxwYXRoIGQ9Ik0xMy43NTg0IDEuNjAwMUgxMS4wMzg0QzEwLjY4NSAxLjYwMDEgMTAuMzk4NCAxLjg4NjY0IDEwLjM5ODQgMi4yNDAxVjQuOTYwMUMxMC4zOTg0IDUuMzEzNTYgMTAuNjg1IDUuNjAwMSAxMS4wMzg0IDUuNjAwMUgxMy43NTg0QzE0LjExMTkgNS42MDAxIDE0LjM5ODQgNS4zMTM1NiAxNC4zOTg0IDQuOTYwMVYyLjI0MDFDMTQuMzk4NCAxLjg4NjY0IDE0LjExMTkgMS42MDAxIDEzLjc1ODQgMS42MDAxWiIgZmlsbD0iI2ZmZiIvPgo8cGF0aCBkPSJNNCAxMkwxMiA0TDQgMTJaIiBmaWxsPSIjZmZmIi8%2BCjxwYXRoIGQ9Ik00IDEyTDEyIDQiIHN0cm9rZT0iI2ZmZiIgc3Ryb2tlLXdpZHRoPSIxLjUiIHN0cm9rZS1saW5lY2FwPSJyb3VuZCIvPgo8L3N2Zz4K&logoColor=ffffff)](https://zread.ai/hicann/cann-learning-hub) Click the badge above to launch online AI-assisted code learning and Q&A!

---

## 🎯 Role-Based Navigation

> Find your role and jump straight to the relevant content 👇

| Role | Quick Links |
| :--- | :--- |
| 🌱 **Beginner Developer** | [Start Here](#cann-basics) — First lesson on CANN fundamentals, zero-barrier onboarding |
| 🧠 **LLM Developer** | [LLM Training](#mainline-training) · [LLM Inference](#mainline-inference) · [SwanLab Fine-Tuning Cases](#swanlab) |
| ⚙️ **Operator Development Engineer** | [Operator Development](#mainline-operator) — Ascend C programming & hands-on custom operator development |
| 📱 **Application Development Engineer** | [Application Development (Offline Inference)](#mainline-appdev) — ATC compilation, ACL inference & performance tuning |
| 🧩 **AI Application Developer** | [AI Application Development Practice](#mainline-ai-appdev) — End-to-end RAG knowledge-base Q&A practice |
| 📊 **Recommender Systems Engineer** | [Recommender Systems](#mainline-recsys) — End-to-end CTR ranking + retrieval pipeline |
| 🏫 **University Faculty** | [University Curriculum Zone](#university) |
| 🏆 **Competition Participant** | [Competition Preparation Zone](#competition) — CANNJudge problem bank, competition registration, preparation roadmap |
| 🤝 **Community Developer** | Explore [Technical Blogs](#technical-blogs) · [Research Cases](#research-cases), and [Contributing](#contributing) — contribute tutorials and case studies |

**🚦 Three Ways to Learn**: **Online Notebook** (zero-setup execution directly in the browser via the "Try Online" links in the course tables); **CANNLab Cloud Environment** (full cloud NPU environment via "open in CANNLab", see the [Experience Guide](./docs/CANNLab_env_experience_guide.md)); **Local Environment** (clone this repository and configure your own Ascend hardware following each course's README). Supported execution modes are subject to each course's README.

---

## 📋 Prerequisites (Learn On Demand — No Need to Master Everything First)

To get started, you only need **Python + NumPy** for the very first lesson. All other prerequisites can be learned on demand whenever you encounter them.

| Prerequisite | When You Need It |
| :--- | :--- |
| **Python** | All courses, starting from Lesson 1 |
| **NumPy / PyTorch** | Starting from Lesson 1, for tensor and matrix operations |
| **C / C++** | When entering the Operator Development track |

<details>
<summary><b>View Full Prerequisites Checklist</b> (8 items + recommended resources + supported courses)</summary>

| Prerequisite | What to Master | Recommended Resources | Supported Courses |
| :--- | :--- | :--- | :--- |
| **Python** | Variables, functions, classes, modules; able to read and run scripts | [Liao Xuefeng Python Tutorial](https://liaoxuefeng.com/books/python/introduction/index.html) ｜ Search "Dark Horse Programmer Python" on Bilibili | All courses |
| **NumPy / PyTorch** | Creating tensors, matrix operations, understanding basic `Tensor` operations | [Official NumPy Quickstart](https://numpy.org/doc/stable/user/quickstart.html) ｜ [Official PyTorch Tutorials](https://pytorch.org/tutorials/) ｜ [Dive into Deep Learning (Mu Li)](https://zh.d2l.ai/) | 01 AI Basics, 04 NPU Practice, Inference/Training/RecSys tracks |
| **C / C++** | Pointers, functions, compilation and linking; able to read C++ source code | [Runoob C++ Tutorial](https://www.runoob.com/cplusplus/cpp-tutorial.html) ｜ Search "Dark Horse Programmer C++" on Bilibili | Ascend C Operator Development track |
| **Linux Basics** | Common CLI commands, environment variables; able to run programs on servers | [Han Shunping: Learn Linux in One Week](https://www.bilibili.com/video/BV1Sv411r7vd) ｜ [AtGuigu Linux Tutorial](https://www.bilibili.com/video/BV1dW411M7xL) | All hands-on courses |
| **Mathematics** | Matrix operations, concept of gradients | [Song Hao: Linear Algebra](https://www.bilibili.com/video/BV1d7wAzsE8V) ｜ Alternative: [MIT 18.06 Linear Algebra (English)](https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/) | Deep learning, model training |
| **Deep Learning Concepts** | Neural networks, backpropagation; understanding how models train and infer | [Andrew Ng: Deep Learning Specialization](https://www.bilibili.com/video/BV1FT4y1E74V) ｜ [Dive into Deep Learning (Mu Li)](https://zh.d2l.ai/) | 01 AI Basics, Inference/Training tracks |
| **Git** | `clone` / `commit` / `push` / `pull`; submitting PRs | [Liao Xuefeng Git Tutorial](https://liaoxuefeng.com/books/git/introduction/index.html) ｜ [Pro Git (Chinese Edition)](https://git-scm.com/book/zh/v2) | All courses, community contributions |
| **Community Contribution** | Code of Conduct, CLA signing, Issue / PR submission workflow | [CANN Community Contribution Guide](https://gitcode.com/cann/community) | All courses, community co-building |

> 💡 At the introductory stage, Python + NumPy is all you need to start Lesson 1; pick up C/C++ when you move into the Operator Development track, and deep learning + PyTorch when you move into the LLM tracks.

</details>

---

<a id="cann-basics"></a>
## 🚀 Start Here

### [CANN Basics (Lesson 1)](./quick_start/cann_basics)

> 📖 **Companion Slides**: [CANN Basics](./standard_course/00_atomic_courses/02_framework/01_overview/artificial_intelligence_basics.pptx)

Click "Try Online" to run your first Notebook directly in the browser with zero environment setup.

This is the **shared foundation** for all learning paths (Stage 1: CANN Basics, ~2 hours) and the common starting point for the five core tracks below:

| No. | Course | Course Content | Run Mode |
| :---: | :--- | :--- | :--- |
| 1 | [AI Fundamentals](./quick_start/cann_basics/01_ai_basics.ipynb) | History of AI, operator concepts (name / type / Tensor / shape) | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=quick_start/cann_basics&scanFilePath=quick_start/cann_basics/01_ai_basics.ipynb) |
| 2 | [What is an NPU](./quick_start/cann_basics/02_what_is_npu.ipynb) | Ascend NPU hardware architecture: Da Vinci core, AI Core / Vector / Cube units | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=quick_start/cann_basics&scanFilePath=quick_start/cann_basics/02_what_is_npu.ipynb) |
| 3 | [What is CANN](./quick_start/cann_basics/03_what_is_cann.ipynb) | CANN heterogeneous computing architecture & software stack: layered architecture, Ascend C, `torch_npu` adaptation | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=quick_start/cann_basics&scanFilePath=quick_start/cann_basics/03_what_is_cann.ipynb) |
| 4 | [NPU Practice](./quick_start/cann_basics/04_npu_practice.ipynb) | Hello NPU, tensor operations, matrix multiplication performance comparison, batched operations, Gaussian blur image convolution | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=quick_start/cann_basics&scanFilePath=quick_start/cann_basics/04_npu_practice.ipynb) |
| 5 | [MNIST Handwritten Digit Recognition (Optional)](./contrib/tutorials/swanlab_examples/mnist/mnist.ipynb) | Your first model training run: data loading → model construction → training → evaluation, with SwanLab visualization | [open in CANNLab](https://gitcode.com/org/cann/cannlab/environment?folder=/mnt/workspace/gitCode/cann/cann-learning-hub&autoverify=1&repo_url=https://gitcode.com/cann/cann-learning-hub.git&file=contrib/tutorials/swanlab_examples/mnist/mnist.ipynb&repo_name=cann/cann-learning-hub) |

> 💡 Want a full NPU environment for advanced exercises? Visit [CANNLab](https://gitcode.com/org/cann/cannlab) to create a cloud environment (100 initial hours; additional hours redeemable with points).

---

## 🧭 After the Basics, Choose a Main Track

Once you complete the shared foundation (Stage 1), pick a direction that matches your target scenario. The five tracks are independent—you can follow all of them or focus on just one.

| Track | Target Audience | Est. Duration | Core Outcomes | Difficulty |
| :--- | :--- | :---: | :--- | :---: |
| [🏋️ LLM Training](#mainline-training) | Developers focusing on model training and fine-tuning | ~16h | SFT/RL training & fine-tuning capabilities | ★★★ |
| [🧠 LLM Inference](#mainline-inference) | Developers wanting to quickly run LLMs and optimize inference | ~10h | End-to-end inference tuning capabilities | ★★☆ |
| [⚙️ Operator Development](#mainline-operator) | Developers mastering low-level programming and operator-level optimization | ~20h | Custom operator development & integration | ★★★ |
| [📱 Application Development (Offline Inference)](#mainline-appdev) | Developers building ACL offline inference and deployment apps | ~6h | ATC compilation + ACL inference + tuning | ★★☆ |
| [📊 Recommender Systems](#mainline-recsys) | Developers deploying recommendation and retrieval pipelines | ~8h | End-to-end CTR ranking + retrieval pipeline | ★★☆ |

---

<a id="mainline-training"></a>
### Track 1: 🏋️ LLM Training

> From hands-on fine-tuning to the full SFT/RL training pipeline, systematically master LLM training and performance optimization.

**Stage 1: [CANN Basics](#cann-basics) (Shared Foundation, ~2h)** ✅ Completed here → Proceed directly to the following stages of this track

**Stage 2: Hands-On Fine-Tuning Cases (Co-Built with SwanLab) 🚧**

| No. | Course | Course Content | Status |
| :---: | :--- | :--- | :---: |
| 1 | [Medical Model Fine-Tuning](./contrib/tutorials/swanlab_examples/qwen3_medical_sft) | Qwen3 medical-domain SFT + SwanLab visualization | ✅ Published |
| 2 | [Fine-Tuning with ms-swift](https://docs.swanlab.cn/course/llm_train_course/03-sft/8.other_frameworks/ms-swift.html) | Fine-tuning with the ms-swift framework + SwanLab visualization | 🚧 Under Construction |
| 3 | [Qwen3-smolVLM Multimodal Fine-Tuning](https://docs.swanlab.cn/course/llm_train_course/06-multillm/2.qwen3_smolvlm_muxi/) | Multimodal model stitching fine-tuning + SwanLab visualization | 🚧 Under Construction |
| 4 | [CosyVoice Speech Fine-Tuning](https://docs.swanlab.cn/course/llm_train_course/07-audio/1.cosyvoice-sft/) | Speech model fine-tuning + SwanLab visualization | 🚧 Under Construction |

> 💡 These case studies are currently being migrated from the SwanLab platform into `contrib/tutorials/swanlab_examples/` and will be available for online execution in CANNLab once migration is complete.


<details>
<summary><b>Stage 3: Introductory SFT/RL Courses</b></summary>

> 📖 **Companion Slides**: [SFT Training Pipeline](./tutorials/sft_training_pipeline/slides/01_sft_training_pipeline.pptx), [RL Training Pipeline](./tutorials/rl_training_pipeline/slides/01_rl_training_pipeline.pptx)

| No. | Course (Hands-On) | Course Content | Run Mode |
| :---: | :--- | :--- | :--- |
| 5 | [SFT Training Series (Introductory)](./tutorials/sft_training_pipeline) | Wordle task & SFT fundamentals / TorchTitan-FSDP framework & environment setup / Qwen3-1.7B baseline training & inference evaluation / Fused operator integration & profiling analysis | [open in CANNLab](https://gitcode.com/org/cann/cannlab/environment?folder=/mnt/workspace/gitCode/cann/cann-learning-hub&autoverify=1&repo_url=https://gitcode.com/cann/cann-learning-hub.git&file=tutorials/sft_training_pipeline/README.md&repo_name=cann/cann-learning-hub) |
| 6 | [RL Training Series (Introductory)](./tutorials/rl_training_pipeline) | verl + vLLM-Ascend environment & framework overview / Core RL + GRPO concepts & KL stability / Wordle Agent Loop & reward functions / Training metric monitoring & collapse tuning | [open in CANNLab](https://gitcode.com/org/cann/cannlab/environment?folder=/mnt/workspace/gitCode/cann/cann-learning-hub&autoverify=1&repo_url=https://gitcode.com/cann/cann-learning-hub.git&file=tutorials/rl_training_pipeline/README.md&repo_name=cann/cann-learning-hub) |

</details>

<details>
<summary><b>Stage 4: Intermediate SFT/RL Courses</b></summary>

> 📖 **Companion Slides**: [SFT Training Pipeline](./tutorials/sft_training_pipeline/slides/02_sft_training_pipeline.pptx), [RL Training Pipeline](./tutorials/rl_training_pipeline/slides/02_rl_training_pipeline.pptx)

| No. | Course | Course Content | Status |
| :---: | :--- | :--- | :---: |
| 7 | [SFT Training Series (Intermediate)](./tutorials/sft_training_pipeline) | Attention operator optimization (SDPA → VarLen) / Sequence Packing & TND variable-length attention / FSDP · TP · CP distributed communication & volume analysis / VarLen + CP co-optimization & TP2/FSDP2 comparison | [open in CANNLab](https://gitcode.com/org/cann/cannlab/environment?folder=/mnt/workspace/gitCode/cann/cann-learning-hub&autoverify=1&repo_url=https://gitcode.com/cann/cann-learning-hub.git&file=tutorials/sft_training_pipeline/README.md&repo_name=cann/cann-learning-hub) |
| 8 | [RL Training Series (Intermediate)](./tutorials/rl_training_pipeline) | Migrating backend from FSDP to TorchTitan-NPU FSDP2 / Core features of FSDP2, offloading, and TND variable-length attention / Wordle three-step training practice / Backend migration summary & troubleshooting | [open in CANNLab](https://gitcode.com/org/cann/cannlab/environment?folder=/mnt/workspace/gitCode/cann/cann-learning-hub&autoverify=1&repo_url=https://gitcode.com/cann/cann-learning-hub.git&file=tutorials/rl_training_pipeline/README.md&repo_name=cann/cann-learning-hub) |

</details>

<details>
<summary><b>Stage 5: Advanced SFT/RL Courses 🚧</b></summary>

| No. | Course | Course Content | Status |
| :---: | :--- | :--- | :---: |
| 9 | SFT Training Series (Advanced) | Static computation graph lowering & AutoFuse fusion optimization; selective activation checkpointing (AC) memory tuning | 🚧 Under Construction |
| 10 | RL Training Series (Advanced) | Performance baseline construction & bottleneck localization; FSDP2/TP/CP/PP parallelism tuning | 🚧 Under Construction |

</details>


---

<a id="mainline-inference"></a>
### Track 2: 🧠 LLM Inference

> Centered on an end-to-end Qwen3 inference case study, combining theoretical slides with dual-model hands-on practice to naturally progress through "Running Inference → Identifying Bottlenecks → Fusion Optimization → Quantization & Custom Operators → Graph Mode Tuning."

**Stage 1: [CANN Basics](#cann-basics) (Shared Foundation, ~2h)** ✅ Completed here → Proceed directly to the following stages of this track

**Stage 2: Introductory — Running Inference (~3–4h)**

**Goal**: Run LLM inference on an NPU, establish a performance baseline, and complete your first profiling run.

> 📖 **Companion Slides**: [LLM Fundamentals](./tutorials/llm_inference/slides/intermediate/01_llm_fundamentals.pdf) ｜ [CANN Open-Source Inference Repository Overview](./tutorials/llm_inference/slides/intermediate/02_cann_inference_repository_overview.pdf) ｜ [LLM Inference Optimization Fundamentals](./tutorials/llm_inference/slides/intermediate/03_llm_inference_optimization_fundamentals.pdf)


| No. | Course | Course Content | Run Mode |
| :---: | :--- | :--- | :--- |
| 1 | [Chapter Introduction](./tutorials/llm_inference/qwen3_8b/01_chapter_intro.ipynb) | End-to-end workflow overview so you know what comes next | [open in CANNLab](https://gitcode.com/org/cann/cannlab/environment?folder=/mnt/workspace/gitCode/cann/cann-learning-hub&autoverify=1&repo_url=https://gitcode.com/cann/cann-learning-hub.git&file=tutorials/llm_inference/qwen3_8b/01_chapter_intro.ipynb&repo_name=cann/cann-learning-hub) |
| 2 | [Baseline Inference](./tutorials/llm_inference/qwen3_8b/02_baseline_inference.ipynb) | Run Qwen3-8B BF16 inference and gain hands-on intuition for LLM inference | [open in CANNLab](https://gitcode.com/org/cann/cannlab/environment?folder=/mnt/workspace/gitCode/cann/cann-learning-hub&autoverify=1&repo_url=https://gitcode.com/cann/cann-learning-hub.git&file=tutorials/llm_inference/qwen3_8b/02_baseline_inference.ipynb&repo_name=cann/cann-learning-hub) |
| 3 | [Profiling Analysis](./tutorials/llm_inference/qwen3_8b/03_profiling_analysis.ipynb) | Profile the baseline and locate fine-grained operator chain bottlenecks such as RMSNorm | [open in CANNLab](https://gitcode.com/org/cann/cannlab/environment?folder=/mnt/workspace/gitCode/cann/cann-learning-hub&autoverify=1&repo_url=https://gitcode.com/cann/cann-learning-hub.git&file=tutorials/llm_inference/qwen3_8b/03_profiling_analysis.ipynb&repo_name=cann/cann-learning-hub) |


<details>
<summary><b>Stage 3: Intermediate — Fusion Optimization & Quantization (~4–6h)</b></summary>

**Goal**: Complete the engineering loop of "Fusion Optimization → Quantization → Custom Operator Integration."

> 📖 **Companion Slides**: [LLM Quantization Fundamentals](./tutorials/llm_inference/slides/intermediate/04_llm_quantization_fundamentals.pdf) ｜ [Profiling and Performance Bottleneck Analysis](./tutorials/llm_inference/slides/intermediate/05_profiling_and_performance_bottleneck_analysis.pdf)

| No. | Course | Course Content | Run Mode |
| :---: | :--- | :--- | :--- |
| 4 | [Dense RMSNorm NPU Fusion Optimization](./tutorials/llm_inference/qwen3_8b/04_npu_optimization.ipynb) | Toggle fusion switches and perform A/B comparisons to verify operator fusion speedups | [open in CANNLab](https://gitcode.com/org/cann/cannlab/environment?folder=/mnt/workspace/gitCode/cann/cann-learning-hub&autoverify=1&repo_url=https://gitcode.com/cann/cann-learning-hub.git&file=tutorials/llm_inference/qwen3_8b/04_npu_optimization.ipynb&repo_name=cann/cann-learning-hub) |
| 5 | [Quantizing the Qwen3-8B Model](./tutorials/llm_inference/qwen3_8b/05_quantization_qwen3_8b.ipynb) | Export W8A8 weights with AMCT → quantized inference → profile to locate `QuantBatchMatmulV3` bottlenecks | [open in CANNLab](https://gitcode.com/org/cann/cannlab/environment?folder=/mnt/workspace/gitCode/cann/cann-learning-hub&autoverify=1&repo_url=https://gitcode.com/cann/cann-learning-hub.git&file=tutorials/llm_inference/qwen3_8b/05_quantization_qwen3_8b.ipynb&repo_name=cann/cann-learning-hub) |
| 6 | [Custom Quantized Operator Development & Integration with Qwen3-8B](./tutorials/llm_inference/qwen3_8b/06_custom_matmul_operator_development_and_integration_with_qwen3_8b.ipynb) | Implement `QmmCustom` in Ascend C → compile → replace the bottleneck operator → verify gains | [open in CANNLab](https://gitcode.com/org/cann/cannlab/environment?folder=/mnt/workspace/gitCode/cann/cann-learning-hub&autoverify=1&repo_url=https://gitcode.com/cann/cann-learning-hub.git&file=tutorials/llm_inference/qwen3_8b/06_custom_matmul_operator_development_and_integration_with_qwen3_8b.ipynb&repo_name=cann/cann-learning-hub) |

> 💡 Step 6 requires custom operator development skills; complete [Track 3: Ascend C Operator Development Series](#mainline-operator) as a prerequisite. Upon finishing this stage, you have completed the core inference track and acquired end-to-end BF16 inference tuning and quantized operator integration capabilities.

</details>

<details>
<summary><b>Stage 4: Advanced — Graph Mode Tuning & Advanced Theory (Optional)</b></summary>

**Goal**: Master graph execution mode tuning and weight prefetching, and systematically understand advanced LLM inference optimization techniques.

> 📖 **Companion Slides (Advanced)**:
> [01 Fundamentals of LLM Inference Optimization](./tutorials/llm_inference/slides/advance/01_fundamentals_of_llm_inference_optimization.pptx) ｜ [02 Parallel Strategy Design](./tutorials/llm_inference/slides/advance/02_parallel_strategy_design.pptx) ｜ [03 MTP / Multi-Stream / Prefetch](./tutorials/llm_inference/slides/advance/03_core_inference_optimization_mtp_multi_stream_prefetch.pptx) ｜ [04 Quantization Optimization & Practice](./tutorials/llm_inference/slides/advance/04_llm_quantization_optimization_and_practice.pptx) ｜ [05 CANN Optimization for Mainstream Inference Frameworks](./tutorials/llm_inference/slides/advance/05_cann_optimization_for_mainstream_inference_frameworks.pptx) ｜ [06 Multimodal Generation Inference Optimization](./tutorials/llm_inference/slides/advance/06_multimodal_generation_inference_optimization.pptx) ｜ [07 Model Agent Fundamentals](./tutorials/llm_inference/slides/advance/07_model_agent_fundamentals_from_skills_to_inference_optimization.pptx)

| No. | Course | Course Content | Run Mode |
| :---: | :--- | :--- | :--- |
| 7 | [Graph Mode Optimization: GE Graph vs. NPU Graph EX](./tutorials/llm_inference/qwen3_8b/07_npu_graph_optimization.ipynb) | Compare `eager`, `ge_graph`, and `npugraph_ex` execution modes and provide graph backend selection guidance | [open in CANNLab](https://gitcode.com/org/cann/cannlab/environment?folder=/mnt/workspace/gitCode/cann/cann-learning-hub&autoverify=1&repo_url=https://gitcode.com/cann/cann-learning-hub.git&file=tutorials/llm_inference/qwen3_8b/07_npu_graph_optimization.ipynb&repo_name=cann/cann-learning-hub) |
| 8 | [GE Graph `o_proj` Weight Prefetching](./tutorials/llm_inference/qwen3_8b/08_ge_o_proj_prefetch.ipynb) | Under fixed GE graph mode, compare `o_proj` weight prefetch performance across Off / 16 MiB / 32 MiB | [open in CANNLab](https://gitcode.com/org/cann/cannlab/environment?folder=/mnt/workspace/gitCode/cann/cann-learning-hub&autoverify=1&repo_url=https://gitcode.com/cann/cann-learning-hub.git&file=tutorials/llm_inference/qwen3_8b/08_ge_o_proj_prefetch.ipynb&repo_name=cann/cann-learning-hub) |

> 💡 For additional models and complex deployment optimization practices, see the full [cann-recipes-infer](https://gitcode.com/cann/cann-recipes-infer) repository.

</details>

---

<a id="mainline-operator"></a>
### Track 3: ⚙️ Operator Development

> Progress from a "10-minute operator quick start" to systematically mastering the Ascend C programming paradigm, building custom operator development and production-engineering capabilities.

**Stage 1: [CANN Basics](#cann-basics) (Shared Foundation, ~2h)** ✅ Completed here → Proceed directly to the following stages of this track

**Stage 2: First Hands-On Operator Experience (~2h)**

| No. | Course | Course Content | Run Mode |
| :---: | :--- | :--- | :--- |
| 1 | [10-Minute Custom Operator Quick Start](./quick_start/first_custom_operator/first_custom_operator.ipynb) | Build your first custom operator and experience the full Ascend C coding and compilation workflow | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=quick_start/first_custom_operator&scanFilePath=quick_start/first_custom_operator/first_custom_operator.ipynb) |
| 2 | [10-Minute Operator API Call Quick Start](./quick_start/first_operator_api_call/first_operator_api_call.ipynb) | Make your first operator API call and experience its usage and value | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=quick_start/first_operator_api_call&scanFilePath=quick_start/first_operator_api_call/first_operator_api_call.ipynb) |


<details>
<summary><b>Stage 3: Systematic Learning (~12h)</b></summary>

| No. | Course | Course Content | Run Mode |
| :---: | :--- | :--- | :--- |
| 3 | [Ascend C Operator Development Series (Direct Kernel Launch Edition)](./tutorials/ascendc_operator_development_light) | Core operator concepts, programming paradigms, Vector/Cube/fused operator development, debugging, and tuning | [Try Online](./tutorials/ascendc_operator_development_light) |

</details>

<details>
<summary><b>Stage 4: Practical Operator Development</b></summary>

| No. | Course | Course Content | Run Mode |
| :---: | :--- | :--- | :--- |
| 4 | [Ascend C Operator Development Series (Operator Project Edition)](./tutorials/ascendc_operator_development) | Production operator engineering workflow, open-source community contribution standards and workflows | [Try Online](./tutorials/ascendc_operator_development) |
| 5 | Vector Operator Development | Hands-on Vector operator development | 🚧 Under Construction |
| 6 | Conv Operator Development Practice | Core concepts and hands-on practice for convolution operator development | 🚧 Under Construction |
| 7 | [MC2 Fused Operator Practice](./tutorials/MC2_fused_operator_development) | Hands-on practice with Matmul, Conv, and communication-computation fusion (MC2) operators | [Try Online](./tutorials/MC2_fused_operator_development) |

> 💡 **Advanced Practice**: Practice online on the [CANNJudge Operator Problem Bank](https://cannjudge.cn) → Validate your skills in the [CANN Competition Zone](https://competition.gitcode.com/competition?type=cann)

</details>

<details>
<summary><b>Stage 5: Operator Performance Optimization (Advanced)</b></summary>

**Goal**: Through representative operator case studies, master the tuning workflow from performance baselining and bottleneck analysis to stepwise optimization and accuracy verification.

| Category | No. | Course | Course Content | Sample Links |
| :--- | :---: | :--- | :--- | :--- |
| Vector | 8 | Vector Operator Optimization | RegBase rewriting, fusion, multi-core parallelism, and memory-access optimization for element-wise, reduction, normalization, and routing operators | [GELU](https://gitcode.com/cann/cann-samples/tree/master/Samples/2_Performance/gelu_eltwise_regbase_story) / [Softmax](https://gitcode.com/cann/cann-samples/tree/master/Samples/2_Performance/softmax_regbase_story) / [RmsNormQuant](https://gitcode.com/cann/cann-samples/tree/master/Samples/2_Performance/rms_norm_quant_story) / [KvRmsNormRoPE](https://gitcode.com/cann/cann-samples/tree/master/Samples/2_Performance/kv_rms_norm_rope_cache_story) / [MoeInitRouting](https://gitcode.com/cann/cann-samples/tree/master/Samples/2_Performance/moe_init_routing_story) |
| Cube | 9 | MatMul Operator Optimization | Tiling, data movement, tail-round load balancing, and low-precision quantization for MatMul and Grouped MatMul | [MatMul](https://gitcode.com/cann/cann-samples/tree/master/Samples/2_Performance/matmul_story) / [Grouped MatMul](https://gitcode.com/cann/cann-samples/tree/master/Samples/2_Performance/grouped_matmul_story) |
| Cube/Vector Fusion | 10 | Cube/Vector Fusion Optimization | Minimal FlashAttention CV-core fusion optimization, fully quantized FlashAttention implementation, Attention Residual template selection & two-stage pipelining, and chunkwise parallelism for KDA | [FlashAttnLite](https://gitcode.com/cann/cann-samples/tree/master/Samples/2_Performance/flash_attn_lite_story) / [FIA](https://gitcode.com/cann/cann-samples/tree/master/Samples/2_Performance/full_quant_fused_infer_attention_score_story) / [AttnRes](https://gitcode.com/cann/cann-samples/tree/master/Samples/2_Performance/block_attn_res_story) / [Kimi Delta Attention Lite](https://gitcode.com/cann/cann-samples/tree/master/Samples/2_Performance/kimi_delta_attn_lite_story) |
| Communication-Computation Fusion | 11 | Communication-Computation Fusion Optimization | Communication-computation fusion and performance optimization for MoE token dispatch and combine | [MoE Dispatch & Combine](https://gitcode.com/cann/cann-samples/tree/master/Samples/2_Performance/moe_dispatch_and_combine_story) |
| Special Topics | 12 | SIMD VF, SIMT & Scalar Optimization | SIMD VF broadcast, reduction, and data transformation; SIMT irregular memory access and parallel histogramming; ScalarBound diagnosis and scalar overhead optimization | [SIMD VF](https://gitcode.com/cann/cann-samples/tree/master/Samples/2_Performance/simd_vf_story) / [VF Data Transform](https://gitcode.com/cann/cann-samples/tree/master/Samples/2_Performance/vf_data_transform_story) / [SIMT Scatter](https://gitcode.com/cann/cann-samples/tree/master/Samples/2_Performance/simt_scatter_story) / [SIMT Histogram](https://gitcode.com/cann/cann-samples/tree/master/Samples/2_Performance/simt_histogram_story) / [Scalar](https://gitcode.com/cann/cann-samples/tree/master/Samples/2_Performance/scalar_story) |

> 💡 **Practice Portal**: [cann-samples](https://gitcode.com/cann/cann-samples) is the CANN operator practice sample and performance tuning knowledge base, providing operator implementations, optimization walkthroughs, build/run scripts, and accuracy verification examples. Select topics from the table above or the [Performance Optimization Samples Overview](https://gitcode.com/cann/cann-samples/tree/master/Samples/2_Performance).
>
> **How to Study**:
>
> 1. Clone the repository and configure CANN and dependencies according to the deployment guide on the repository homepage.
> 2. Build and run the selected sample locally following its README, complete accuracy verification, and record the performance baseline.
> 3. Read the source code alongside the optimization docs; for samples with stepwise versions, compare each version to understand the impact of every optimization.
> 4. Experiment with modifying tiling, data movement, or pipeline scheduling, then rebuild, verify accuracy, and compare performance.
>
> Supported chips, CANN versions, and run commands are subject to each sample's documentation.

</details>

---

<a id="mainline-appdev"></a>
### Track 4: 📱 Application Development (Offline Inference)

> Using YOLOv13 object detection as an end-to-end example, walk through ONNX export → ATC offline compilation → ACL inference → performance tuning to master core Ascend application development skills.

**Stage 1: [CANN Basics](#cann-basics) (Shared Foundation, ~2h)** ✅ Completed here → Proceed directly to the following stages of this track

**Stage 2: YOLOv13 Offline Inference Practice (~4h)**

**Goal**: Complete end-to-end YOLOv13 offline inference on an Ascend NPU and master ATC model compilation and ACL inference application development.

| No. | Course | Course Content | Run Mode |
| :---: | :--- | :--- | :--- |
| 1 | [Chapter Introduction](./reference_practice/yolov13_offline_inference/01_chapter_intro.ipynb) | Learning objectives, workflow, and directory layout | [open in CANNLab](https://gitcode.com/org/cann/cannlab/environment?folder=/mnt/workspace/gitCode/cann/cann-learning-hub&autoverify=1&repo_url=https://gitcode.com/cann/cann-learning-hub.git&file=reference_practice/yolov13_offline_inference/01_chapter_intro.ipynb&repo_name=cann/cann-learning-hub) |
| 2 | [Environment Setup & Model Conversion](./reference_practice/yolov13_offline_inference/02_model_prepare.ipynb) | Prepare YOLOv13, export to ONNX, and compile an OM model with ATC | [open in CANNLab](https://gitcode.com/org/cann/cannlab/environment?folder=/mnt/workspace/gitCode/cann/cann-learning-hub&autoverify=1&repo_url=https://gitcode.com/cann/cann-learning-hub.git&file=reference_practice/yolov13_offline_inference/02_model_prepare.ipynb&repo_name=cann/cann-learning-hub) |
| 3 | [ACL Offline Inference](./reference_practice/yolov13_offline_inference/03_acl_offline_inference.ipynb) | Compile and execute the ACL C++ inference program | [open in CANNLab](https://gitcode.com/org/cann/cannlab/environment?folder=/mnt/workspace/gitCode/cann/cann-learning-hub&autoverify=1&repo_url=https://gitcode.com/cann/cann-learning-hub.git&file=reference_practice/yolov13_offline_inference/03_acl_offline_inference.ipynb&repo_name=cann/cann-learning-hub) |
| 4 | [Post-Processing & Performance Tuning](./reference_practice/yolov13_offline_inference/04_result_and_tuning.ipynb) | Post-processing, visualization, and multi-stream parameter tuning | [open in CANNLab](https://gitcode.com/org/cann/cannlab/environment?folder=/mnt/workspace/gitCode/cann/cann-learning-hub&autoverify=1&repo_url=https://gitcode.com/cann/cann-learning-hub.git&file=reference_practice/yolov13_offline_inference/04_result_and_tuning.ipynb&repo_name=cann/cann-learning-hub) |
| 5 | [Chapter Exercises](./reference_practice/yolov13_offline_inference/05_chapter_practice.ipynb) | Consolidate model conversion, inference, and tuning skills | [open in CANNLab](https://gitcode.com/org/cann/cannlab/environment?folder=/mnt/workspace/gitCode/cann/cann-learning-hub&autoverify=1&repo_url=https://gitcode.com/cann/cann-learning-hub.git&file=reference_practice/yolov13_offline_inference/05_chapter_practice.ipynb&repo_name=cann/cann-learning-hub) |


> 💡 Additional Application Development courses (full GE/ATC/model conversion workflows) are continuously under development.

---

<a id="mainline-recsys"></a>
### Track 5: 📊 Recommender Systems

> Build an end-to-end recommender systems pipeline with Torch-RecHub: ranking → retrieval → multi-task learning → production engineering → NPU inference optimization.

**Stage 1: [CANN Basics](#cann-basics) (Shared Foundation, ~2h)** ✅ Completed here → Proceed directly to the following stages of this track

**Stage 2: Running Your First CTR Model (~2h)**

| No. | Course | Course Content | Run Mode |
| :---: | :--- | :--- | :--- |
| 1 | [QuickStart: CTR Prediction (DeepFM)](./contrib/tutorials/torch-rechub/00_QuickStart_CTR_DeepFM.ipynb) | DataFrame → Feature → DeepFM → CTRTrainer → AUC | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/torch-rechub&scanFilePath=contrib/tutorials/torch-rechub/00_QuickStart_CTR_DeepFM.ipynb) |


<details>
<summary><b>Stage 3: Advanced Modeling (~4h)</b></summary>

| No. | Course | Course Content | Run Mode |
| :---: | :--- | :--- | :--- |
| 2 | [Sequential Interest Modeling: DIN](./contrib/tutorials/torch-rechub/01_Ranking_DIN.ipynb) | Historical behavior sequences, `SequenceFeature`, and DIN attention | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/torch-rechub&scanFilePath=contrib/tutorials/torch-rechub/01_Ranking_DIN.ipynb) |
| 3 | [Matching / Retrieval: DSSM + Annoy](./contrib/tutorials/torch-rechub/02_Matching_DSSM.ipynb) | Two-tower retrieval and vector Top-K search | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/torch-rechub&scanFilePath=contrib/tutorials/torch-rechub/02_Matching_DSSM.ipynb) |
| 4 | [Multi-Task Learning: MMOE](./contrib/tutorials/torch-rechub/03_MultiTask_MMOE.ipynb) | Multi-objective modeling, experts, gates, and towers | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/torch-rechub&scanFilePath=contrib/tutorials/torch-rechub/03_MultiTask_MMOE.ipynb) |

</details>

<details>
<summary><b>Stage 4: Engineering & Deployment (~2h)</b></summary>

| No. | Course | Course Content | Run Mode |
| :---: | :--- | :--- | :--- |
| 5 | [Experiment Tracking: WandB / SwanLab / TensorBoardX](./contrib/tutorials/torch-rechub/04_Experiment_Tracking_Light.ipynb) | Lightweight experiment tracking with WandB / SwanLab / TensorBoardX | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/torch-rechub&scanFilePath=contrib/tutorials/torch-rechub/04_Experiment_Tracking_Light.ipynb) |
| 6 | [Model Export & Inference Verification: ONNX](./contrib/tutorials/torch-rechub/05_Model_Export_and_Serving.ipynb) | ONNX export, ONNXRuntime inference verification, and quantization entry points | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/torch-rechub&scanFilePath=contrib/tutorials/torch-rechub/05_Model_Export_and_Serving.ipynb) |

</details>

<details>
<summary><b>Stage 5: NPU Inference Optimization (~1h)</b></summary>

| No. | Course | Course Content | Run Mode |
| :---: | :--- | :--- | :--- |
| 7 | [DIN Multi-Process Core-Controlled Inference](./contrib/tutorials/torch-rechub/10_NPU_DIN_Inference_MultiInstance_CoreControl.ipynb) | Multi-process (`spawn` Pool) DIN inference with full-graph AI Core control via TorchAir `ge.aicoreNum`, including a 1,000-request benchmark and latency statistics | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/torch-rechub&scanFilePath=contrib/tutorials/torch-rechub/10_NPU_DIN_Inference_MultiInstance_CoreControl.ipynb) |

</details>

---

> 💡 **Recommended Learning Path**: Choose a track → Study the tutorials → Practice on CANNJudge / experiment in CANNLab → Validate in competitions → Submit PRs to `contrib/`

---

## 📖 Complete Curriculum Catalog (Reference)

> Complete index of the curriculum system for developers with specific learning goals who want to locate particular courses directly. First-time learners should start from "Start Here" above.

### Full-Stack Curriculum Map

Organized along two dimensions: **Technical Domain × Difficulty Level** (11 technical domains × 3 difficulty levels), allowing experienced developers to skip introductory material and jump straight to advanced topics.

<table>
<tr>
<th>Technical Domain</th><th>Beginner</th><th>Intermediate</th><th>Advanced</th>
</tr>
<tr>
<td><b>⚙️ Operator Dev · Ascend C</b></td>
<td colspan="3" align="center"><a href="./tutorials/ascendc_operator_development_light">Ascend C Operator Development Series (Direct Kernel Launch)</a> · <a href="./tutorials/ascendc_operator_development">Ascend C Operator Development Series (Project Edition)</a> · Ascend C Operator Development Ascend 950 Series 🚧</td>
</tr>
<tr>
<td><b>⚙️ Operator Dev · PyASC</b></td>
<td><a href="./tutorials/pyasc_operator_development">PyASC Beginner (Overview / Kernel Basics)</a></td>
<td><a href="./tutorials/pyasc_operator_development">PyASC Intermediate (Vector / Matmul)</a></td>
<td><a href="./tutorials/pyasc_operator_development">PyASC Advanced (Fusion / Tuning)</a></td>
</tr>
<tr>
<td><b>⚙️ Operator Dev · PyPTO</b></td>
<td><a href="./tutorials/pypto_development">PyPTO Beginner (Overview / Basics / Practice)</a></td>
<td colspan="2" align="center"><a href="./tutorials/pypto_development">PyPTO Advanced (Intermediate &amp; Advanced Operator Practice)</a></td>
</tr>
<tr>
<td><b>⚙️ Operator Dev Practice (Ascend 950)</b></td>
<td>Vector 🚧</td>
<td>Matmul 🚧 · <a href="./tutorials/conv_operator_development">Conv Practice</a></td>
<td><a href="./tutorials/MC2_fused_operator_development">MC2 Fused Operators</a> · MoE 🚧 · FA 🚧</td>
</tr>
<tr>
<td><b>🧠 LLM Inference</b></td>
<td><a href="./tutorials/llm_inference/slides/intermediate">LLM Inference Beginner</a> · <a href="./tutorials/llm_inference/qwen3_1.7B">Qwen3-1.7B Practice</a></td>
<td><a href="./tutorials/llm_inference/slides/intermediate">LLM Inference Intermediate</a> · <a href="./tutorials/llm_inference/qwen3_8b">Qwen3-8B Practice</a></td>
<td><a href="./tutorials/llm_inference/slides/advance">LLM Inference Advanced</a> · <a href="./reference_practice/model_inference_optimization/sana_video">Sana-Video</a> · <a href="./reference_practice/pytorch_online_inference_operator_optimize">PyTorch Operator Optimization</a></td>
</tr>
<tr>
<td><b>🏋️ LLM Training</b></td>
<td><a href="./tutorials/sft_training_pipeline">SFT Introductory</a> · <a href="./tutorials/rl_training_pipeline">RL Introductory</a> · <a href="#swanlab">SwanLab Fine-Tuning</a></td>
<td colspan="2" align="center"><a href="./tutorials/sft_training_pipeline">SFT Advanced</a> · <a href="./tutorials/rl_training_pipeline">RL Advanced</a></td>
</tr>
<tr>
<td><b>📊 Recommender Systems</b></td>
<td><a href="./contrib/tutorials/torch-rechub/00_QuickStart_CTR_DeepFM.ipynb">CTR Prediction</a> · <a href="./contrib/tutorials/torch-rechub/01_Ranking_DIN.ipynb">DIN</a> · <a href="./contrib/tutorials/torch-rechub/02_Matching_DSSM.ipynb">DSSM</a> · <a href="./contrib/tutorials/torch-rechub/03_MultiTask_MMOE.ipynb">MMOE</a> · <a href="./contrib/tutorials/torch-rechub/04_Experiment_Tracking_Light.ipynb">Experiment Tracking</a> · <a href="./contrib/tutorials/torch-rechub/05_Model_Export_and_Serving.ipynb">Model Export</a></td>
<td colspan="2" align="center"><a href="./contrib/tutorials/torch-rechub/10_NPU_DIN_Inference_MultiInstance_CoreControl.ipynb">DIN Multi-Process Core-Controlled Inference</a></td>
</tr>
<tr>
<td><b>🔗 Graph Frameworks</b></td>
<td><a href="./tutorials/ge_development">GE Graph Engine</a> · <a href="./tutorials/TorchAir_development">TorchAir</a> · <a href="./tutorials/autofusion_development">AutoFusion</a></td>
<td><a href="./tutorials/ge_development">GE Graph Compilation &amp; Optimization</a> · <a href="./tutorials/TorchAir_development/README.md">TorchAir Advanced</a> · <a href="./tutorials/autofusion_development/02_autofusion_principles">AutoFusion Principles</a></td>
<td><a href="./tutorials/ge_development/05_practice_and_troubleshooting">GE Practice &amp; Troubleshooting</a> · <a href="./tutorials/TorchAir_development/04_advanced_features">TorchAir Practice</a> · <a href="./tutorials/autofusion_development/03_practice_and_debugging">AutoFusion Practice</a></td>
</tr>
<tr>
<td><b>📡 Communication</b></td>
<td><a href="./tutorials/hixl_development">HiXL One-Sided Communication</a> · <a href="./tutorials/hccl_development">Collective Communication</a></td>
<td><a href="./tutorials/hixl_development">HiXL Transfer Optimization</a> · <a href="./tutorials/hccl_development">HCCL Operator Development</a></td>
<td><a href="./tutorials/hccl_development/slides/07_hccl_aiv_engine.pdf">HCCL AIV Engine Operator Dev</a> · <a href="./tutorials/hccl_development/slides/08_troubleshooting_hccl_for_ai_clusters.pdf">Large AI Cluster Troubleshooting</a></td>
</tr>
<tr>
<td><b>📱 Application Development</b></td>
<td colspan="3" align="center"><a href="./reference_practice/yolov13_offline_inference">YOLOv13 Offline Inference</a></td>
</tr>
<tr>
<td><a id="mainline-ai-appdev"></a><b>🧩 AI Application Development</b></td>
<td><a href="./reference_practice/ai_application_development">AI Application Development Practice</a> · <a href="./reference_practice/ai_application_development/rag_knowledge_base.ipynb">RAG Knowledge-Base Q&amp;A</a><br/><sub>Document processing, vector retrieval, local model serving, source citation, and Q&amp;A verification</sub></td>
<td>—</td>
<td>—</td>
</tr>
<tr>
<td><b>🤖 CANNBot</b></td>
<td><a href="https://gitcode.com/cann/cannbot-skills">CANNBot Skills Repo</a> · <a href="./tutorials/CANNBot/README.md">CANNBot From Scratch</a></td>
<td><a href="./tutorials/CANNBot/README.md">CANNBot Intermediate</a></td>
<td><a href="./tutorials/CANNBot/README.md">CANNBot Advanced</a></td>
</tr>
</table>

---

<a id="university"></a>
## 🏫 University Curriculum Zone (For Faculty Reference, Under Construction)

> Built on **Atomic Courses as foundational building blocks** (4 stack layers × 3 difficulty levels, 135 courses), supporting four major curricular formats—**Bootcamp**, **Traditional Academic Courses**, **New CANN Credit Courses**, and **CANN Textbooks**—spanning short-term intensive training to university credit courses, from beginner to expert. See the [CANN Curriculum Master Plan](./standard_course/README.md) for details.

<details>
<summary><b>CANN Curriculum Overview</b></summary>

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                   Atomic Courses (00) — System Foundation                   │
│             135 Building Blocks (4 Stack Layers × 3 Difficulty Levels)      │
│  ┌──────────────┬──────────────┬──────────────┬──────────────────────────┐  │
│  │ L1 App Layer │ L2 Framework │ L3 Accel Lib │ L4 Prog / Comp / NPU Arch│  │
│  │ (44 courses) │ (29 courses) │ (13 courses) │       (49 courses)       │  │
│  └──────────────┴──────────────┴──────────────┴──────────────────────────┘  │
└──────────────────────────────────┬──────────────────────────────────────────┘
                                   │ Supports (Selection / Pedagogical Adaptation / Assembly / Systematization)
          ┌────────────────────────┼────────────────────────┐
          │                        │                        │
┌─────────▼──────────┐  ┌──────────▼──────────┐  ┌──────────▼──────────┐
│   Bootcamp (01)    │  │ Traditional Courses │  │ New CANN Courses(03)│
│  Selected Atomics  │  │ (02) Adapted Atomics│  │  Assembled Atomics  │
│ ┌────────────────┐ │  │ ┌─────────────────┐ │  │ ┌─────────────────┐ │
│ │ 2-Day ≈14h     │ │  │ │ Comp Org 6–8h   │ │  │ │ AI Comp Arch 64h│ │
│ │ 2-Week ≈60h    │ │  │ │ Comp Arch 3-Act │ │  │ │ Data Intel 32h  │ │
│ │ Capstone:      │ │  │ │ 12 Disciplines  │ │  │ │ Accel Comp 32-48│ │
│ │ add_rms_norm → │ │  │ └─────────────────┘ │  │ │ Data Sci 24-32h │ │
│ │ dual operators │ │  └─────────────────────┘  │ │ Deep Learn 32-48│ │
│ └────────────────┘ │                           │ │ Gen AI 32h      │ │
└────────────────────┘                           │ └─────────────────┘ │
                                                 └─────────────────────┘
                                   │
                                   │ Systematization
                  ┌────────────────▼────────────────┐
                  │         Textbooks (04)          │
                  │      Systematized Atomics       │
                  │ ┌─────────────────────────────┐ │
                  │ │ Book 1: Ascend C Parallel   │ │
                  │ │   Programming               │ │
                  │ │ (↔ Course 3 / Bootcamp Ops) │ │
                  │ ├─────────────────────────────┤ │
                  │ │ Book 2: AI Chips & Systems  │ │
                  │ │ (↔ Comp Arch 3-Act/Course 1)│ │
                  │ └─────────────────────────────┘ │
                  └─────────────────────────────────┘
```
</details>

### CANN Curriculum Architecture Overview

| Section | Positioning | Relation to Atomic Courses | Scale | Detailed Syllabus |
| :--- | :--- | :--- | :--- | :--- |
| **00 Atomic Courses** | **Building Blocks**: Atomic-granularity courses across 4 stack layers × 3 difficulty levels | System foundation | 135 courses | [Atomic Courses Master Index](./standard_course/00_atomic_courses/README.md) |
| **01 Bootcamp** | Short-term intensive training: progressive 2-day / 2-week bootcamps for rapid onboarding and hands-on practice | **Selected** atomic courses | 2-Day ≈14h / 2-Week ≈60h | [Bootcamp Overview](./standard_course/01_bootcamp/README.md) |
| **02 Traditional Academic Courses** | Disciplinary integration: embedding CANN into traditional university credit courses ("swap the chip, keep the course") | **Pedagogically adapted** atomic courses | Comp Org + Comp Arch + 12 disciplines | [Traditional Courses Directory](./standard_course/02_traditional_courses/README.md) |
| **03 New Courses** | University credit courses: six systematic courses | **Assembled** atomic courses | 2 scheduled + 4 planned | [New CANN Courses Summary](./standard_course/03_new_courses/README.md) |
| **04 Textbooks** | Authoritative books: two textbooks supporting the curriculum | **Systematized** atomic courses | Textbook 1 + Textbook 2 | [CANN Textbooks Overview](./standard_course/04_new_books/README.md) |

<details>
<summary><b>00 Atomic Courses — System Foundation (135 Courses)</b></summary>

> Organized across 4 stack layers (Application Layer / AI Framework Layer / Acceleration Libraries / Programming, Compilation & NPU Architecture) × 3 difficulty levels (Beginner / Intermediate / Advanced). Each atomic course supports a single lecture (45–90 minutes) and serves as the shared content source for bootcamps, traditional courses, new credit courses, and textbooks.

| Stack Layer | Beginner | Intermediate | Advanced | Subtotal | Coverage Areas |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **L1 Application Layer** | 8 | 17 | 19 | **44** | Deep Learning / Computer Vision / Generative AI / LLMs / Scientific Computing / Recommender Systems |
| **L2 Framework Layer** | 7 | 11 | 11 | **29** | Framework Basics / Training / Inference / Graph Frameworks / Advanced Topics |
| **L3 Acceleration Libraries** | 3 | 8 | 2 | **13** | Aclnn / GE / Communication Libraries / C++ Parallel Algorithms / Python Acceleration Libraries |
| **L4 Programming · Compilation · NPU Arch** | 5 | 30 | 14 | **49** | Ascend C / PyPTO / TileLang / PyAsc / CANNBot / NPU Architecture |
| **Total** | **23** | **66** | **46** | **135** | — |

> 📖 Detailed Syllabus: [Atomic Courses Master Index](./standard_course/00_atomic_courses/README.md)

</details>

<details>
<summary><b>01 Bootcamp — Intensive Training (2-Day + 2-Week)</b></summary>

> Intensive training camps for beginners in CANN operator development, pairing theory and practice 1:1 around real operator development so graduates can develop and integrate NPU operators. The two camps progress sequentially with a shared capstone operator lineage.

| Dimension | 2-Day Bootcamp | 2-Week Bootcamp |
| :--- | :--- | :--- |
| **Total Hours** | 2 days ≈ 14h (7h theory + 7h practice) | 10 workdays ≈ 60h (20h theory + 40h practice) |
| **Capstone Operator** | `add_rms_norm` (single vector operator) | `add_rms_norm` + `quant_matmul` (dual operators) + PyTorch integration |
| **Lectures** | 7 lectures | 13 lectures |
| **Syllabus** | [2-Day Bootcamp Syllabus](./standard_course/01_bootcamp/syllabus_two_days_bootcamp.md) | [2-Week Bootcamp Syllabus](./standard_course/01_bootcamp/syllabus_two_weeks_bootcamp.md) |
| **Lecture Notes** | [two_days_course/](./standard_course/01_bootcamp/two_days_course/) | [two_weeks_course/](./standard_course/01_bootcamp/two_weeks_course/) |

</details>

<details>

<summary><b>02 Traditional Academic Courses — "Swap the Chip, Keep the Course"</b></summary>

> Integrating CANN/Ascend knowledge into traditional university credit courses under the core principle **"swap the chip, keep the course"**—leaving the main traditional syllabus intact while plugging in CANN via modular units, comparative case studies, or lab replacements so instructors can adopt it with zero or minimal course redesign.

| Traditional Course | Integration Mode | Delivery Format | Document |
| :--- | :--- | :--- | :--- |
| **Computer Organization** (Sophomore Core) | M2/M5 Lightweight Integration | Plug-in 6–8 class hours | [computer_organization.md](./standard_course/02_traditional_courses/computer_organization.md) |
| **Computer Architecture** (Upper-Division / Graduate) | M2/M5 Core Lecture Integration | "Architectural Challenges in the AI Era" 3-Act Series (3 lectures × 135 min) | [computer_architecture.md](./standard_course/02_traditional_courses/computer_architecture.md) |
| 15 courses across 12 other disciplines (Parallel Computing / DL Systems / Image Processing / Compilers / OS / Embedded / Numerical / Computational Science / Data Science / HPC, etc.) | M2–M4 | Directional Roadmap | [Integration Plan](./standard_course/02_traditional_courses/traditional_course_integration_plan.md) |

> 📖 Detailed Syllabus: [Traditional Courses Directory](./standard_course/02_traditional_courses/README.md)

</details>

<details>
<summary><b>03 New Course Syllabi (Six University Credit Courses)</b></summary>

> Assembled from atomic courses to cover a complete learning path from AI computing architectures to industry applications. Each course is self-contained with careful chapter-to-chapter continuity and dual-platform exercises per chapter in addition to course projects.

| # | Course | Class Hours | Status | Syllabus |
| :---: | :--- | :--- | :---: | :--- |
| 1 | AI Computing & Neural Network Architecture Practice | 64 (16 weeks) | ✅ Scheduled | [Syllabus](./standard_course/03_new_courses/ai_computing_and_neural_network_architecture_practice/syllabus.md) |
| 2 | Ascend AI & Complex-System Data Intelligence | ≈32 (16 weeks) | ✅ Scheduled | [Syllabus](./standard_course/03_new_courses/ascend_ai_and_complex_system_data_intelligence/syllabus.md) |
| 3 | Accelerated Computing | 32–48 | 🆕 Planned | [Syllabus](./standard_course/03_new_courses/accelerated_computing.md) |
| 4 | Data Science | 24–32 | 🆕 Planned | [Syllabus](./standard_course/03_new_courses/data_science.md) |
| 5 | Deep Learning | 32–48 | 🆕 Planned | [Syllabus](./standard_course/03_new_courses/deep_learning.md) |
| 6 | Generative AI | 32 | 🆕 Planned | [Syllabus](./standard_course/03_new_courses/generative_ai.md) |

</details>

<details>
<summary><b>04 Textbooks — Dual-Textbook Foundation</b></summary>

> Two authoritative textbooks paired in a "Textbook ↔ Course" dual-carrier structure, systematically organizing atomic course content in textbook format.

| Textbook | Positioning | Status | Corresponding Courses |
| :--- | :--- | :---: | :--- |
| ***Ascend C Parallel Programming*** | Benchmarked against PMPP — authoritative textbook on Ascend operator development | ✅ First Draft Complete | Course 3 (Accelerated Computing), Bootcamp Operator Track |
| ***AI Chips and Systems*** | Benchmarked against *AI Accelerators* — NPU architecture and systems textbook | 🆕 Planned | Traditional Computer Architecture 3-Act Series, Course 1 Architecture Modules |

> 📖 Detailed Syllabus: [Textbooks Overview](./standard_course/04_new_books/README.md)

</details>

---

<a id="course-collaboration"></a>
## 🤝 University Co-Built Courses Zone

<details>
<summary><b>Expand to View Co-Built Courses</b> (13 University Co-Built Courses)</summary>

> A series of core computer-systems courses built on CANN, co-developed by university faculty and the CANN community. Each course provides hands-on Notebooks under `contrib/tutorials/` in this repository; companion theory lectures can be [viewed here](https://mp.weixin.qq.com/mp/appmsgalbum?action=getalbum&__biz=MjM5OTkzMjM1Mw==&scene=2&album_id=4693832807398162433&count=3#wechat_redirect).

| Course Category | Contributing University | Course | Status |
| :--- | :--- | :--- | :---: |
| Computer Organization & Architecture | Huazhong University of Science and Technology (HUST) | [Computer Organization and Architecture](./contrib/tutorials/computer_composition_and_architecture) | ✅ Published |
| Intelligent Computing Systems on Ascend | Southeast University | [Intelligent Computing Systems on Domestic AI Platforms (Qwen Operator Dev)](./contrib/tutorials/qwen_ops) | ✅ Published |
| Deep Learning Labs on Ascend Processors | Harbin Institute of Technology, Weihai | [Deep Learning Labs Based on Ascend Processors](./contrib/tutorials/ascend_ai_lab) | ✅ Published |
| Project-Based Labs for *AI Security* | Nanjing University of Information Science and Technology (NUIST) | [Project-Based Practice Cases for *AI Security*](./contrib/tutorials/ai_security_nuist) | ✅ Published |
| Ascend AI Edge-Cloud Collaboration & Multimodal Labs | Shanghai Jiao Tong University (SJTU) | [Ascend AI Edge-Cloud Collaboration & Multimodal Comprehensive Labs](./contrib/tutorials/ascend_multimodal_practice) | ✅ Published |
| Intelligent Computing Systems | Beihang University | [Intelligent Computing Systems (Machine Learning Systems)](./contrib/tutorials/machine_learning_system) | ✅ Published |
| Intelligent Computing Systems | South China University of Technology (SCUT) | [Embedded Intelligent Computing Course](./contrib/tutorials/ai_computing_embedded_system) | ✅ Published |
| Open-Source AI General Education | East China Normal University (ECNU) | [Operator Development and Application](./contrib/tutorials/operator_development_and_application) | ✅ Published |
| Parallel Computing | Beijing Normal University (BNU) | [Parallel Programming Principles and Practice](./contrib/tutorials/parallel_programming_principles_and_practice) | ✅ Published |
| Parallel Computing | Shenzhen Polytechnic University | [Parallel Computing: Practice on Kunpeng and Ascend](./contrib/tutorials/parallel_computing_practices_on_kunpeng_ascend) | ✅ Migrated |
| Compiler Principles | Harbin Institute of Technology (HIT) | [PyAsc Compiler Principles Course](./contrib/tutorials/pyasc_compiler_development) | ✅ Published |
| Data Structures & Parallel Algorithms | University of Science and Technology of China (USTC) | [Data Structures and Algorithm Design (Computing Practice)](./contrib/tutorials/data_structures_compute) | ✅ Published |
| Data Structures & Parallel Algorithms | Beijing Forestry University | [Data Structures for High-Performance Computing](./contrib/tutorials/data_structure_for_hpc) | ✅ Published |

</details>

---

<a id="competition"></a>
<details>
<summary><b>🏆 Competition Preparation Zone</b></summary>

> Aggregates all competition-relevant materials by event and directly maps to competition exam topics so participants do not need to filter through general courses manually.

| Competition | Description | Preparation Resources | Benefits |
| :--- | :--- | :--- | :--- |
| [**CANNJudge Operator Problem Bank**](https://cannjudge.cn) | Open problem bank for online Ascend C operator programming with real-time judging; includes past competition problems | [Operator Practice](https://cannjudge.cn) → Online practice<br/>[Ascend C Operator Development Series](./tutorials/ascendc_operator_development_light) → Prerequisite course<br/>[MC2 Fused Operator Practice](./tutorials/MC2_fused_operator_development) → Advanced practice | Real-time judging, leaderboards, and more |
| [**CANN Competition Zone**](https://competition.gitcode.com/competition?type=cann) | Operator Ladder Competitions, Campus Competitions, and other official events | [Competition Registration](https://competition.gitcode.com/competition?type=cann) → Registration & schedules<br/>[skills directory](./skills) → Competition submission skills & operator project scaffolding | Awards, talent pool referrals, and more |

**Recommended Preparation Path:**
1. **Prerequisites**: Complete Stage 1 (Shared Foundation) + Stage 2
2. **Targeted Practice**: Solve problems by topic on [CANNJudge](https://cannjudge.cn)
3. **Advanced Mastery**: Study the [Ascend C Operator Development Series (Operator Project Edition)](./tutorials/ascendc_operator_development)
4. **Pre-Competition Bootcamp**: Follow announcements in the Competition Zone and join pre-competition livestream trainings
5. **Submission**: Use [skills/cannjudge-submit](./skills) for rapid submission

</details>

---

<a id="certification"></a>
<details>
<summary><b>📜 Certification Learning Path (Under Construction)</b></summary>

> Aligned with the three-tier (Junior / Intermediate / Senior) AI Infra Engineer certification framework: core general courses + 1 specialized scenario track (choose 1 of 5: Inference / Training / RecSys / App Dev / Operators), clearly mapping "what is tested" to "what to study."

</details>

---

<a id="swanlab"></a>
<details>
<summary><b>🤝 SwanLab Co-Built Case Studies</b></summary>

> Hands-on LLM training case studies co-built with [SwanLab](https://swanlab.cn), currently being migrated from the SwanLab platform into `contrib/tutorials/swanlab_examples/` in this repository.

**Target Audience**: Developers fine-tuning models on NPUs · Users interested in training visualization · Developers in medical, speech, and multimodal domains

**Highlights**: Every case study includes SwanLab training visualization (loss/metric curves, experiment comparison) and will be runnable directly in CANNLab once migrated.

| Category | Case Study | Description | Original Docs | Status |
| :--- | :--- | :--- | :--- | :---: |
| Deep Learning Intro | MNIST Handwritten Digit Recognition | Introductory CNN handwritten digit recognition on NPU | [View](./contrib/tutorials/swanlab_examples/mnist) | ✅ Published |
| Supervised Fine-Tuning | Math Problem-Solving Model Fine-Tuning | Hands-on Qwen2.5-0.5B LoRA fine-tuning for math reasoning | [View](./contrib/tutorials/swanlab_examples/math_solver_qwen2.5_lora) | ✅ Published |
| Supervised Fine-Tuning | Medical Model Fine-Tuning | Hands-on Qwen3 medical-domain SFT | [View](./contrib/tutorials/swanlab_examples/qwen3_medical_sft) · [Original](https://docs.swanlab.cn/course/llm_train_course/03-sft/4.qwen3-medical-finetune/) | ✅ Published |
| Supervised Fine-Tuning | Other Frameworks — ms-swift | Fine-tuning using the ms-swift framework | [Docs](https://docs.swanlab.cn/course/llm_train_course/03-sft/8.other_frameworks/ms-swift.html) | 🚧 Under Construction |
| Multimodal | Qwen3-smolVLM Model Stitching Fine-Tuning | Hands-on multimodal model stitching fine-tuning | [Docs](https://docs.swanlab.cn/course/llm_train_course/06-multillm/2.qwen3_smolvlm_muxi/) | 🚧 Under Construction |
| Audio | CosyVoice Fine-Tuning (Paimon Voice) | Hands-on speech model fine-tuning | [Docs](https://docs.swanlab.cn/course/llm_train_course/07-audio/1.cosyvoice-sft/) | 🚧 Under Construction |

> 💡 Case studies are continuously being migrated and will be available for online execution in CANNLab upon completion.

</details>

---

## 🔗 Companion Ecosystem

| | Platform | Description |
| :--- | :--- | :--- |
| 📖 **Learn** | **cann-learning-hub** (this repo) | Structured tutorials + quick starts + reference practices + technical blogs |
| 🏋️ **Practice** | **[CANNJudge](https://cannjudge.cn)** | Open problem bank for online Ascend C operator programming with real-time judging |
| 🔬 **Experiment** | **[CANNLab](https://gitcode.com/org/cann/cannlab)** | One-click NPU cloud environment for any CANN repository (100 initial hours; redeemable with points) |
| 🏆 **Compete** | **[CANN Competition Zone](https://competition.gitcode.com/competition?type=cann)** | Official and community competition registration portal |

---

<a id="technical-blogs"></a>
## 📝 Technical Blogs

> Latest technical practices and achievements of CANN in real-world production scenarios. Most are real customer deployment case studies, continuously updated.

**Recent Highlights:**

| Blog | Summary | Date |
| :--- | :--- | :---: |
| [Overlap Scheduling Throughput Optimization](./blogs/inference/overlap_scheduling_throughput_optimization) | Overlaps CPU and NPU execution, improving TPS by ~70% | 2026.3 |
| [AReaL Fully Asynchronous RL Training](./blogs/training/areal_async_rl_training) | Fully asynchronous RL + Single Controller for decoupled Agentic RL | 2026.3 |
| [AICPU Point-to-Point Communication Operator Development](./blogs/operator/hccl_custom_operator_aicpu_p2p) | Implementing custom HCCL Send/Recv operators using AICPU + TS | 2026.2 |
| [npugraph_ex Third-Party Framework Integration](./blogs/inference/npugraph_ex_third_party_framework_integration) | Integrating graph compilation and compilation caching to reduce cold-start latency | 2026.2 |

<details>
<summary><b>View All Technical Blogs</b> (Operators: 27 / Inference: 23 / Training: 4 — 54 articles total)</summary>

<table style="table-layout:fixed;width:100%">
<tr><th width="35%">Blog</th><th width="55%">Summary</th><th width="10%">Date</th></tr>
<tr><th colspan="3" align="left">Operators</th></tr>
<tr><td><a href="./blogs/operator/pypto_cannbot_kda_operator_delivery">7-Day Delivery with PyPTO + CANNBot: Rapid KDA Operator Implementation</a></td><td>Using PyPTO Tensor API + CANNBot Agent to develop and tune the Ling-3.0-flash KDA fused operator in 7 days</td><td>2026.8</td></tr>
<tr><td><a href="./blogs/operator/reg_vector_programming_optimization">Register-Level Vector Computing Programming Optimization</a></td><td>Splitting BF16 into two FP32 compute pipelines via ZERO/ONE register layout, doubling vector granularity and register utilization</td><td>2026.8</td></tr>
<tr><td><a href="./blogs/operator/ascend950_aiv_urma_shmem_communication">Ascend 950 AIV-Driven URMA SHMEM Cross-PE Communication</a></td><td>Constructing WQEs on the Device side via AIV and performing cross-PE remote writes and notifications over URMA and SHMEM to reduce Host round trips</td><td>2026.7</td></tr>
<tr><td><a href="./blogs/operator/multi_vendor_operator_parallel_compilation">Parallel Compilation of Multi-Vendor Custom Operators</a></td><td>Unified orchestration of multiple independent Vendor subprojects for parallel operator compilation, packaging, and artifact isolation</td><td>2026.7</td></tr>
<tr><td><a href="./blogs/operator/tilelang_xllm_qwen35_operator_adaptation">Adapting Qwen3.5 Operators to Ascend with TileLang and xLLM</a></td><td>Using the TileLang Python DSL as the development entry point together with xLLM for Qwen3.5 operator adaptation</td><td>2026.7</td></tr>
<tr><td><a href="./blogs/operator/pypto_agent_qat_operator_development">2-Week QAT Operator Development &amp; Optimization via PyPTO and Agent</a></td><td>PyPTO Tensor API + Agent-assisted programming to complete QAT operator implementation, three major optimizations, and full-model integration in 2 weeks</td><td>2026.7</td></tr>
<tr><td><a href="./blogs/operator/grouped_matmul_mx_optimization">Deep Performance Optimization of GroupedMatmul MX Quantized MatMul</a></td><td>GMM MX optimization techniques including three load-balancing schemes, scalar optimization, private-format data movement, dual page tables, and 3-Buffer pipelining</td><td>2026.6</td></tr>
<tr><td><a href="./blogs/operator/dsa_operator_open_source_contribution">Open-Source Co-Building of the DSA Operator</a></td><td>Adding FP32 support for the DSA long-sequence training operator, from requirements analysis to upstream contribution to `ops-transformer`</td><td>2026.6</td></tr>
<tr><td><a href="./blogs/operator/ascend950_rmsnormquant_optimization">Staged Optimization of RmsNormQuant on Ascend 950</a></td><td>Gamma preloading, multi-core parallelism, register dataflow, double buffering, and binary-tree reduction</td><td>2026.5</td></tr>
<tr><td><a href="./blogs/operator/moe_dispatch_combine_optimization">MoE Dispatch and Combine Operator Optimization</a></td><td>Cross-rank communication deduplication, local weighted combining, AIV-driven RDMA, and multi-stream parallelism</td><td>2026.5</td></tr>
<tr><td><a href="./blogs/operator/mx_quantized_matmul_optimization">MX Quantized MatMul Performance Optimization</a></td><td>Combining SWAT, tail-round load balancing, and UnitFlag to improve pipeline parallelism efficiency</td><td>2026.5</td></tr>
<tr><td><a href="./blogs/operator/scalar_npu_operator_performance_optimization">Impact and Optimization of Scalar Operations on NPU Operator Performance</a></td><td>Analyzing ScalarBound bottlenecks from register spills, I-Cache misses, and pointer dereferencing, with practical optimization methods</td><td>2026.5</td></tr>
<tr><td><a href="./blogs/operator/tilelang_ascend_operator_optimization">TileLang-Ascend Operator Performance Optimization</a></td><td>Optimization techniques for pipeline depth, inter-core synchronization, data tiling, and debugging/profiling</td><td>2026.5</td></tr>
<tr><td><a href="./blogs/operator/dumptensor_operator_debugging">Debugging Operator Computation Anomalies with DumpTensor</a></td><td>Inspecting intermediate data across GM, UB, and L1 via DumpTensor to systematically pinpoint numerical anomalies</td><td>2026.4</td></tr>
<tr><td><a href="./blogs/operator/hccl_custom_operator_aicpu_p2p">AICPU Point-to-Point Communication Operator Development</a></td><td>Implementing custom HCCL Send/Recv operators using AICPU + TS</td><td>2026.2</td></tr>
<tr><td><a href="./blogs/operator/aicpu_tiling_sink">AICPU Tiling Offloading Programming</a></td><td>Offloading tiling computation to AICPU to reduce Host-Device interaction overhead</td><td>2025.12</td></tr>
<tr><td><a href="./blogs/operator/ascendc_rtc_compilation">Ascend C RTC Just-in-Time Compilation</a></td><td>Runtime shape-specialized JIT compilation balancing peak performance and iteration flexibility</td><td>2025.12</td></tr>
<tr><td><a href="./blogs/operator/deepxtrace_moe_slow_card_detection">DeepXTrace Online Straggler Detection for MoE Clusters</a></td><td>Lightweight straggler diagnosis for MoE inference clusters with minute-level localization</td><td>2025.12</td></tr>
<tr><td><a href="./blogs/operator/hccl_reducescatter_high_precision_redevelopment">HCCL ReduceScatter Precision Optimization</a></td><td>Precision-enhanced re-engineering of the open-source ReduceScatter operator</td><td>2025.12</td></tr>
<tr><td><a href="./blogs/operator/transformer_experimental_mix_operator">MIX Operator Development &amp; Contribution</a></td><td>Matrix-based refactoring of RoPE, delivering the first open-source MIX operator</td><td>2025.12</td></tr>
<tr><td><a href="./blogs/operator/cross_entropy_zloss_fusion">CrossEntropyLoss and Zloss Fusion</a></td><td>Loss function fusion achieving 5.2% end-to-end efficiency gains in MoE scenarios</td><td>2025.11</td></tr>
<tr><td><a href="./blogs/operator/kernel_direct_call_programming">Direct Kernel Launch Programming</a></td><td>Heterogeneous mixed programming to simplify build/deployment and lower the development barrier</td><td>2025.11</td></tr>
<tr><td><a href="./blogs/operator/tilingkey_template_programming">TilingKey Template Programming</a></td><td>Unified multi-scenario operator management while reducing I-Cache misses</td><td>2025.11</td></tr>
<tr><td><a href="./blogs/operator/ascend_c_mmad_selection_guide">Ascend C MatMul API Selection Guide</a></td><td>Comparison and selection recommendations for MatMul APIs</td><td>2025.10</td></tr>
<tr><td><a href="./blogs/operator/ms_sanitizer">msSanitizer Anomaly Detection Tool</a></td><td>Single-operator anomaly detection for memory access errors, data races, and synchronization bugs</td><td>2025.10</td></tr>
<tr><td><a href="./blogs/operator/nddma_introduction">NDDMA Multi-Dimensional Data Movement</a></td><td>Multi-dimensional DMA transfers with Padding, Transpose, Broadcast, and Slice transformations</td><td>2025.10</td></tr>
<tr><td><a href="./blogs/operator/regbase_vec_add">RegBase Programming Paradigm</a></td><td>Understanding register-level programming and low-level performance optimization through vector addition</td><td>2025.10</td></tr>
<tr><th colspan="3" align="left">Inference</th></tr>
<tr><td><a href="./blogs/inference/aot_superkernel_graph_execution">AOT SuperKernel Graph Execution Optimization</a></td><td>Fusing tasks to reduce launch overhead, scheduling wait times, and inter-operator pipeline overhead</td><td>2026.7</td></tr>
<tr><td><a href="./blogs/inference/longcat_flash_lite_inference_optimization">LongCat-Flash-Lite Inference Optimization on Ascend</a></td><td>N-gram Embedding and EAGLE3 speculative decoding combined with SuperKernel to boost inference efficiency</td><td>2026.6</td></tr>
<tr><td><a href="./blogs/inference/spark_model_cluster_throughput_optimization">Spark LLM Throughput Optimization on Ascend Clusters</a></td><td>Dynamic sparsification of long-context Attention via CANN DSA operators, achieving ~4.5× Decode speedup at 128K context</td><td>2026.6</td></tr>
<tr><td><a href="./blogs/inference/tensorflow_autofuse_recommendation_fusion">TensorFlow &amp; AutoFuse Fusion for Recommender Models</a></td><td>Bridging TensorFlow to Ascend IR and the AutoFuse automatic fusion pipeline</td><td>2026.5</td></tr>
<tr><td><a href="./blogs/inference/autofuse_torchinductor_deepseek_fusion">DeepSeek Fusion with AutoFuse and TorchInductor</a></td><td>Extending TorchInductor NPU Codegen to lower Loop IR to Ascend IR for AutoFuse integration</td><td>2026.4</td></tr>
<tr><td><a href="./blogs/inference/deepseek_v4_npu_inference_optimization">DeepSeek-V4 Inference Optimization on NPU</a></td><td>Sparse Attention and mHC architecture combined with fused operators, context parallelism, quantization, and multi-stream parallelism</td><td>2026.4</td></tr>
<tr><td><a href="./blogs/inference/deepseek_v4_supernode_support">DeepSeek V4 Support on Ascend SuperNodes</a></td><td>Ascend 950 and A3 SuperNode adaptation featuring fused kernels, multi-stream parallelism, quantization, and automatic fusion</td><td>2026.4</td></tr>
<tr><td><a href="./blogs/inference/sals_long_sequence_inference">SALS Long-Sequence Inference Optimization</a></td><td>Sparse token selection, SFAA computation, gather/scatter memory access, Preload pipelining, and AICPU Tiling optimization</td><td>2026.4</td></tr>
<tr><td><a href="./blogs/inference/xllm_inference_performance_optimization">xLLM Inference Performance Optimization</a></td><td>Optimizing Qwen, DeepSeek, and ChatGLM with graph fusion, multi-stream parallelism, speculative decoding, and dynamic load balancing</td><td>2026.4</td></tr>
<tr><td><a href="./blogs/inference/hixl_nixl_ascend_backend">Rapid Adaptation of HIXL as the NIXL Ascend Backend</a></td><td>Mapping HIXL point-to-point communication as an Ascend backend via the NIXL plugin architecture</td><td>2026.3</td></tr>
<tr><td><a href="./blogs/inference/overlap_scheduling_throughput_optimization">Overlap Scheduling Throughput Optimization</a></td><td>Overlaps CPU and NPU execution, improving TPS by ~70%</td><td>2026.3</td></tr>
<tr><td><a href="./blogs/inference/hixl_fabricmem_kv_cache_transfer">High-Performance KV Cache Transfer with HIXL FabricMem</a></td><td>Unified SuperNode DRAM addressing and HCCS/SDMA one-sided transfers providing high-bandwidth FabricMem channels</td><td>2026.2</td></tr>
<tr><td><a href="./blogs/inference/npugraph_ex_third_party_framework_integration">npugraph_ex Third-Party Framework Integration</a></td><td>Integrating graph compilation and compilation caching to reduce cold-start latency</td><td>2026.2</td></tr>
<tr><td><a href="./blogs/inference/deepseek_r1_superpod_inference_optimization">DeepSeek-R1 SuperPoD Inference Optimization</a></td><td>Full-stack co-optimization achieving TTFT &lt; 2s, TPOT &lt; 50ms, and 608 QPM</td><td>2025.12</td></tr>
<tr><td><a href="./blogs/inference/hixl_mooncake_vllm_kv_cache_pooling">KV Cache Pooling with HIXL, Mooncake, and vLLM</a></td><td>KV Cache pooling + D2D/H2H transfers to reduce TTFT</td><td>2025.12</td></tr>
<tr><td><a href="./blogs/inference/hixl_rl_tail_latency_optimization">HIXL Tail-Latency Optimization for RL</a></td><td>Prefill/Decode disaggregation and high-efficiency transfers to mitigate tail latency in 1,000-NPU clusters</td><td>2025.12</td></tr>
<tr><td><a href="./blogs/inference/longcat_flash_superpod_inference_optimization">LongCat-Flash SuperPod Inference Optimization</a></td><td>Multi-stream concurrency + core control + SuperKernel achieving 10ms TPOT</td><td>2025.12</td></tr>
<tr><td><a href="./blogs/inference/npugraph_ex_aclgraph_graph_mode">npugraph_ex Graph Mode Optimization</a></td><td>aclGraph capture and replay to minimize Host dispatch overhead</td><td>2025.12</td></tr>
<tr><td><a href="./blogs/inference/torch_npu_ipc">torch_npu IPC Feature</a></td><td>Cross-process device memory sharing to save HBM capacity</td><td>2025.12</td></tr>
<tr><td><a href="./blogs/inference/torchair_fx_pass_multi_stream">Custom TorchAir FX Passes</a></td><td>Automatic graph transformations for multi-stream parallelism, reducing adaptation boilerplate</td><td>2025.12</td></tr>
<tr><td><a href="./blogs/inference/sglang_mooncake_hixl_pd_separation_d2d">PD Disaggregation with SGLang, Mooncake, and HIXL</a></td><td>Accelerating deployment of Prefill/Decode disaggregated D2D transfers</td><td>2025.11</td></tr>
<tr><td><a href="./blogs/inference/superkernel_inference_acceleration">SuperKernel Technical Overview</a></td><td>Compiling the full network into a single fused super-operator for an additional 10%–20% speedup</td><td>2025.11</td></tr>
<tr><td><a href="./blogs/inference/vllm_ascend_inference_optimization">vLLM-Ascend Inference Optimization</a></td><td>PagedAttention + Ascend adaptation to boost serving throughput</td><td>2025.11</td></tr>
<tr><th colspan="3" align="left">Training</th></tr>
<tr><td><a href="./blogs/training/token_spark_rl_optimization">Token Spark RL Optimization on Ascend Clusters</a></td><td>MoE expert load balancing, two-stage P/D rollout, unified KVStore, and dynamic Decode scheduling achieving 30% inference speedup</td><td>2026.9</td></tr>
<tr><td><a href="./blogs/training/areal_async_rl_training">AReaL Fully Asynchronous RL Training</a></td><td>Fully asynchronous RL + Single Controller for decoupled Agentic RL</td><td>2026.3</td></tr>
<tr><td><a href="./blogs/training/flashrecovery_training_fault_recovery">FlashRecovery Training Fault Recovery</a></td><td>Reducing checkpoint I/O and rollback recomputation overhead</td><td>2025.12</td></tr>
<tr><td><a href="./blogs/training/sam_speculative_decoding_rl_training">SAM Speculative Decoding for RL Training</a></td><td>Draft-model-free SAM speculative decoding delivering over 35% tail-latency speedup</td><td>2025.12</td></tr>
</table>

</details>

---

<a id="research-cases"></a>
## 🔬 Research Cases

> Research case studies contributed by university faculty, focusing on real-world academic applications of Ascend CANN to foster exchange between university research and the open-source ecosystem. Submissions are continuously open—university faculty are warmly invited to contribute.

| Case Title | Author / Institution | Summary | Published |
| :--- | :--- | :--- | :---: |
| _(Open for contributions)_ | — | — | — |

> 💡 For submission guidelines, templates, and authorship requirements, see [contrib/blogs/research_cases](./contrib/blogs/research_cases).

---

<a id="contributing"></a>
## 🤝 Contributing

We welcome contributions of tutorials, documentation, and case studies! Please read the [Contributing Guide](CONTRIBUTING.md) and visit [cann/community](https://gitcode.com/cann/community) to review the Code of Conduct and CLA signing process.

| Channel | Link |
| :--- | :--- |
| Questions / Bug Reports | [Issues](https://gitcode.com/cann/cann-learning-hub/issues) |
| Community Discussions | [Discussions](https://gitcode.com/cann/cann-learning-hub/discussions) |
| Technical Columns | [Wiki](https://gitcode.com/cann/cann-learning-hub/wiki) |

---

## 🔥 Latest News

- **[2026/09]** Added the [LLM RL Training Series](./tutorials/rl_training_pipeline), training Qwen3-1.7B on Wordle with reinforcement learning using `verl` + GRPO
- **[2026/09]** Added the [Data Structures for High-Performance Computing](./contrib/tutorials/data_structure_for_hpc) course
- **[2026/08]** Added tutorial series for [PyPTO](./tutorials/pypto_development), [PyASC](./tutorials/pyasc_operator_development), [CANNBot](./tutorials/CANNBot/README.md), [TorchAir](./tutorials/TorchAir_development), [GE](./tutorials/ge_development), [AutoFusion](./tutorials/autofusion_development), and [HCCL](./tutorials/hccl_development)
- **[2026/08]** Added the [LLM Training Series](./tutorials/sft_training_pipeline) (Introductory SFT)
- **[2026/07]** Added [Ascend C Operator Development (Direct Kernel Launch Edition)](./tutorials/ascendc_operator_development_light), [LLM Inference Series](./tutorials/llm_inference), and [Conv Operator Practice](./tutorials/conv_operator_development)
- **[2026/06]** Online interactive experience upgraded to CANN 9.0.0
- **[2026/03]** Initial launch of `cann-learning-hub`

---

## 📄 Version & Info

**Verified Version Compatibility**

| CANN Version | Verification Date |
| :--- | :---: |
| 9.0.0 | 2026.06.30 |

- [Contributing Guide](CONTRIBUTING.md) · [Security Statement](SECURITY.md) · [License](LICENSE) · [Owning SIG](https://gitcode.com/cann/community/tree/master/CANN/sigs/doc)
- Feedback: [Issues](https://gitcode.com/cann/cann-learning-hub/issues) · Community: [Discussions](https://gitcode.com/cann/cann-learning-hub/discussions) · Technical Columns: [Wiki](https://gitcode.com/cann/cann-learning-hub/wiki)

---

<details>
<summary><b>View Directory Structure</b></summary>

```
├── quick_start                  # Quick start guides
│   ├── cann_basics              # CANN fundamentals (5 lessons)
│   ├── first_custom_operator    # First custom operator
│   ├── first_operator_api_call  # First operator API call
│   ├── first_llm_inference      # First LLM inference
│   └── git_basics               # Git basics & GitCode collaboration
├── tutorials                    # Development tutorials
│   ├── ascendc_operator_development          # Ascend C operator development (Project Edition)
│   ├── ascendc_operator_development_light    # Ascend C operator development (Direct Kernel Launch)
│   ├── conv_operator_development             # Conv operator development
│   ├── MC2_fused_operator_development        # MC2 fused operators
│   ├── llm_inference                         # LLM inference
│   ├── sft_training_pipeline                 # SFT training
│   ├── rl_training_pipeline                  # RL training
│   ├── ge_development                        # GE graph engine
│   ├── TorchAir_development                  # TorchAir graph mode
│   ├── autofusion_development                # AutoFusion automatic fusion
│   ├── hccl_development                      # HCCL collective communication
│   ├── hixl_development                      # HiXL one-sided communication
│   ├── CANNBot                               # CANNBot operator generation
│   ├── pyasc_operator_development            # PyASC operator development
│   └── pypto_development                     # PyPTO operator development
├── standard_course               # Standard curriculum system
│   ├── 00_atomic_courses         # Atomic courses master index (135 courses)
│   ├── 01_bootcamp               # Bootcamps
│   ├── 02_traditional_courses    # Traditional academic courses
│   ├── 03_new_courses            # New credit courses
│   └── 04_new_books              # Textbooks
├── reference_practice            # Reference practices
│   └── ai_application_development # AI application development practice
│       └── rag_knowledge_base.ipynb # RAG knowledge-base Q&A
├── blogs                         # Technical blogs (Operators: 23 / Inference: 23 / Training: 3)
├── contrib                       # Community contributions
│   ├── tutorials                 # External tutorials (15+)
│   └── blogs/research_cases      # Research cases (university faculty submissions, with templates)
├── skills                        # CANNBot skills
└── docs                          # Documentation and guides
```

</details>
