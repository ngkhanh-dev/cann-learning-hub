# *Generative AI* Course Syllabus

---

## I. Course Basic Information

| Item | Details |
|------|---------|
| **Course Title** | Generative AI |
| **Course Type** | Frontier Application Course · Special Topics (Major Elective, to be scheduled, 16 weeks recommended) |
| **Credit Hours** | **32 hours recommended** (16 theory + 16 practice), 9 lectures (starting at 2h theory + 2h practice per lecture) + capstone project |
| **Target Audience** | Senior undergraduate and graduate students in Computer Science / Artificial Intelligence; LLM engineers, AIGC application developers, technical researchers |
| **Prerequisites** | Proficiency in Python programming; fundamentals of deep learning (CNN/RNN/Transformer); experience with the PyTorch framework |
| **Courseware** | 9 lecture slide decks (PPT, one per chapter), under development |
| **Practice Platform** | PyTorch + `torch_npu` + MindIE + Ascend C + `cann-learning-hub` (guided tutorials) + CANNJudge (automated online judge) |
| **Course Positioning** | A full-stack Generative AI technical course covering the complete knowledge system from model principles, training, inference, and orchestration to distributed parallelism, with all hands-on labs running on the Ascend NPU environment |
| **Completion Criteria** | Pass CANNJudge assessments for each chapter; submit a Generative AI application capstone project and pass the defense |

---

## II. Course Objectives and Content Planning

### 2.1 Three-Dimensional Objectives

| Dimension | Expected Outcomes |
|-----------|-------------------|
| **Knowledge Objectives** | ① Articulate the evolution, core technical taxonomy, and application scenarios of Generative AI; ② Master the core principles of Large Language Models (LLMs) and the Transformer architecture, and understand Scaling Laws and model family evolution; ③ Understand the principles of Diffusion models, text-to-image / text-to-video architectures, and multimodal model design; ④ Master Generative AI training techniques (pre-training, Supervised Fine-Tuning [SFT], Parameter-Efficient Fine-Tuning [PEFT]) and inference optimization methods; ⑤ Understand LLM orchestration techniques (RAG, Agents, tool calling) and distributed training parallelism strategies |
| **Skill Objectives** | ① Implement foundational NLP tasks such as tokenization and embedding; ② Complete LLM inference deployment and fine-tuning labs, and run and optimize Generative AI models in an NPU environment; ③ Develop Diffusion-based text-to-image applications and perform LoRA fine-tuning and inference optimization; ④ Build Retrieval-Augmented Generation (RAG) systems and Agent applications; ⑤ Design distributed training parallelism strategies (Tensor Parallelism, Pipeline Parallelism, Data Parallelism) |
| **Competency Objectives** | Establish a full-stack Generative AI mindset (systematically thinking from model theory to engineering deployment); cultivate technology selection capabilities (choosing appropriate models, training strategies, and inference optimization solutions for business scenarios); develop Responsible AI awareness (ethics, safety, and compliance) |

### 2.2 Graduate Competency Profile

Upon completing this course, learners will be able to:

- **Explain Thoroughly**: The principles and Scaling Laws evolution of Transformer/LLM, Diffusion, and multimodal architectures
- **Fine-Tune Effectively**: Understand pre-training concepts and execute SFT as well as parameter-efficient fine-tuning such as LoRA/QLoRA
- **Infer Rapidly**: Deploy LLMs on NPUs and apply KV Cache, quantization, and other techniques to optimize inference performance
- **Orchestrate Flexibly**: Build RAG systems and tool-calling Agent applications
- **Scale in Parallel**: Design TP/PP/DP/3D parallel training schemes and understand communication vs. memory trade-offs

### 2.3 Course Content Planning

| Module | Lecture | Core Content | Key Deliverable | Atomic Course Mapping |
|--------|---------|--------------|-----------------|-----------------------|
| Introduction to GenAI | Lecture 1 | Evolution trajectory; taxonomy of generative models; application scenarios; technical challenges and trends; role of NPUs | Technology selection proposal | L1-07 |
| Embedding / Token / NLP | Lecture 2 | Tokenization (BPE/WordPiece/SentencePiece); evolution of word embeddings; foundational NLP tasks | Domain-specific tokenization and embedding scheme | L1-14 (excerpt) |
| LLMs and Transformers | Lecture 3 | Deep dive into Transformer architecture; LLM architectures (GPT/LLaMA/Qwen/DeepSeek); KV Cache and inference pipeline | Inference performance optimization proposal | L1-29 |
| Scaling Laws and Model Families | Lecture 4 | Scaling Laws; model scale evolution; comparison of open-source families; selection strategies; training cost estimation | Model selection and training/inference plan | L1-14/19 |
| Multimodal Architectures, Image-Text / Video | Lecture 5 | Multimodal architectures (CLIP/BLIP/LLaVA); vision-language alignment; text-to-image / text-to-video architectures | Multimodal application development | L1-23/12 |
| Diffusion Models | Lecture 6 | Diffusion principles (DDPM/DDIM); Latent Diffusion; Stable Diffusion; ControlNet/LoRA | Diffusion model inference optimization | L1-08/09 |
| Model Training | Lecture 7 | Pre-training (data engineering / training objectives / stability); SFT; PEFT (LoRA/QLoRA/Adapter); RLHF/DPO overview | End-to-end training pipeline | L1-16/19 |
| LLM Orchestration | Lecture 8 | RAG architecture and evaluation; Agents and ReAct; Function Calling; orchestration frameworks | Multi-agent collaborative orchestration | L1-17/23 |
| Distributed Training Parallelism Strategies | Lecture 9 | DP/DDP, TP, PP, SP, ZeRO; 3D parallelism; HCCL communication optimization; NPU SuperNode | 3D parallelism scheme design | L1-22/L2-01 |

---

## III. Prerequisites

### 3.1 Knowledge Prerequisites (Mandatory)

| Category | Requirements |
|----------|--------------|
| Programming Languages | **Proficient** in Python; experience with the PyTorch framework (model definition, training loops) |
| Mathematical Foundations | Fundamentals of linear algebra and probability theory |
| Domain Foundations | Fundamentals of deep learning (CNN/RNN/Transformer architectural concepts) |

### 3.2 Domain Prerequisites (Recommended)

- Learners who have completed Chapters 7–8 (Natural Language Processing, Generative Models) of Course 5 (*Deep Learning*) can advance directly to this course;
- Familiarity with the basic computational flow of Self-Attention (directly covered in Lecture 3).

### 3.3 Environment Prerequisites

- **Online Environment (Recommended)**: CANNLab cloud development environment (for LLM inference and fine-tuning labs);
- **Local Environment (Optional)**: Ascend development environment with CANN installed; if large-scale compute is unavailable, complete inference and small-model fine-tuning labs first, study the theory for distributed training, and complete those labs when hardware is available;
- **Model Resources**: HuggingFace / OpenMind model hub accounts (for downloading open-source models such as Qwen3).

---

## IV. Teaching Schedule and Theory Slides (PPT) (9 Lectures, Recommended over 16 Weeks)

> Lecture titles align with the course content in the syllabus and are stored in the course's `ppt` directory. Slides for this course are currently under development; the "Slides under development" notice will be replaced upon completion.

| Lecture | Topic | Key Points | Courseware PPT |
|---------|-------|------------|----------------|
| Lecture 1 | Introduction to Generative AI | Evolution of Generative AI (from GANs to LLMs to multimodal models); taxonomy of generative models (explicit/implicit, autoregressive/diffusion/adversarial); core application scenarios (text/image/code/multimodal generation); technical challenges and future trends; role of NPUs in Generative AI | Starting at 2h+2h, Slides under development |
| Lecture 2 | Word Embedding, Tokens, and NLP | Tokenization principles and methods (BPE/WordPiece/SentencePiece); word embedding principles and evolution (One-hot → Word2Vec → GloVe → contextual embeddings); foundational NLP tasks (text classification, named entity recognition, sentiment analysis); text data preprocessing pipelines; NPU-accelerated text processing | Starting at 2h+2h, Slides under development |
| Lecture 3 | LLMs and Transformers | Deep dive into Transformer architecture (Self-Attention, Multi-Head Attention, positional encoding, Encoder-Decoder); LLM architectures (GPT series, LLaMA, Qwen, DeepSeek); LLM computational characteristics (massive GEMM, KV Cache, long sequences); LLM inference workflow; NPU LLM support and optimization | Starting at 2h+2h, Slides under development |
| Lecture 4 | LLM Scaling Laws and LLM Families | Principles of Scaling Laws (relationships among model size, dataset size, compute, and performance); model scale evolution (from 1B to trillion-parameter scale); comparison of open-source model families (LLaMA, Qwen, DeepSeek, Mistral, etc.); model selection strategies (task requirements, compute budget, latency targets); training cost estimation; NPU LLM training and inference practice | Starting at 2h+2h, Slides under development |
| Lecture 5 | Multimodal Architectures, Image-Text / Video | Multimodal model architectures (CLIP, BLIP, LLaVA, GPT-4V); visual encoders (ViT, CLIP Vision Tower); vision-language alignment (contrastive learning, instruction tuning); text-to-image architectures (Stable Diffusion, VAE + UNet + CLIP); text-to-video architectures (spatio-temporal attention, video diffusion models); multimodal inference optimization; NPU multimodal support | Starting at 2h+2h, Slides under development |
| Lecture 6 | Diffusion Models in Generative AI | Diffusion model principles (forward diffusion / reverse denoising, DDPM training objective, DDIM accelerated sampling); Latent Diffusion architecture (VAE compression, UNet denoising, conditioning injection); Stable Diffusion practice; Classifier-Free Guidance; ControlNet controlled generation; LoRA fine-tuning; computational characteristics of diffusion models; NPU diffusion acceleration and inference optimization | Starting at 2h+2h, Slides under development |
| Lecture 7 | Model Training (Pre-Training, Instruction Following, PEFT, etc.) | Pre-training (data engineering: cleaning/deduplication/mixing ratios; training objectives: CLM/MLM; training workflow and stability); Supervised Fine-Tuning (SFT): instruction dataset construction, training methods, evaluation; Parameter-Efficient Fine-Tuning (PEFT): LoRA/QLoRA principles, Adapter, Prefix Tuning; alignment techniques (RLHF/DPO overview); training optimizations (mixed precision, gradient accumulation, gradient checkpointing); NPU LLM training practice | Starting at 2h+2h, Slides under development |
| Lecture 8 | LLM Orchestration (RAG / Agent / Tool Calling) | Retrieval-Augmented Generation (RAG): architecture and motivation, vector retrieval (Embedding/ANN), chunking strategies, reranking, RAG evaluation; Agents: architecture (planning/memory/tool use), ReAct reasoning, Function Calling; tool calling: API invocation, multi-tool orchestration, error handling; orchestration frameworks (LangChain/LlamaIndex overview); RAG vs. fine-tuning trade-offs; NPU vector retrieval acceleration and inference optimization | Starting at 2h+2h, Slides under development |
| Lecture 9 | Distributed Training Parallelism Strategies | Motivation for distributed training (memory/compute bottlenecks); Data Parallelism (DP/DDP) principles and implementation; Tensor Parallelism (TP): column/row partitioning, AllReduce communication; Pipeline Parallelism (PP): micro-batches, pipeline scheduling; Sequence Parallelism (SP); ZeRO optimizations; 3D parallelism combinations (TP + PP + DP); communication optimization (HCCL collective communication, communication-computation overlap); NPU SuperNode training practice | Starting at 2h+2h, Slides under development |

---

## V. Hands-On Practice per Lecture (Hosted on CANN-Learning-Hub)

> Hands-on practice for each lecture is hosted via guided notebooks in `cann-learning-hub`, paired with theory lectures and progressing through "Guided Walkthrough → Variant Modification → Independent Implementation → Automated Judge". Practice path links will be added once the platform goes live.

| Lecture | Practice Topic | Practice Content | Practice Path (`cann-learning-hub`) |
|---------|----------------|------------------|-------------------------------------|
| Lecture 1 | GenAI Exploration and Selection | **Easy**: Experience inference outputs of multiple generative models; **Medium**: Map out the Generative AI technology landscape and annotate applicable scenarios; **Hard**: Design and justify a technology selection proposal for a given business scenario | `tutorials/llm_inference` introductory chapter (coming soon) |
| Lecture 2 | Tokenization and Embeddings | **Easy**: Tokenizer experiments comparing tokenization behavior across tokenizers; **Medium**: Complete a text classification task using pre-trained embeddings; **Hard**: Design and evaluate a domain-specific tokenization and embedding scheme | `tutorials/nlp` text processing chapter (coming soon) |
| Lecture 3 | LLM Inference | **Easy**: Run a 7B model on NPU for text generation; **Medium**: Perform instruction fine-tuning on a small model using LoRA; **Hard**: Analyze LLM inference performance bottlenecks, propose and verify optimization strategies | `tutorials/llm_inference` |
| Lecture 4 | Model Family Comparison | **Easy**: Experience inference quality and speed across different model scales; **Medium**: Write an LLM family comparison report (architecture/performance/use cases); **Hard**: Design a model selection and training/inference plan given a business scenario and compute budget | `tutorials/llm_inference` model comparison chapter (coming soon) |
| Lecture 5 | Multimodal Applications | **Easy**: Guided walkthrough of multimodal model inference (image-text QA and text-to-image); **Medium**: Fine-tune a multimodal model with LoRA; **Hard**: Implement an image captioning or visual QA system and optimize inference performance | `tutorials/diffusion` (multimodal & text-to-image chapters) |
| Lecture 6 | Text-to-Image and Diffusion Optimization | **Easy**: Generate images with Stable Diffusion; **Medium**: LoRA fine-tune Stable Diffusion on a custom dataset; **Hard**: Analyze diffusion model performance bottlenecks and implement sampling acceleration or memory optimization | `tutorials/diffusion` |
| Lecture 7 | Model Fine-Tuning and Training | **Easy**: Guided walkthrough of the SFT pipeline to instruction-tune a small model; **Medium**: Implement both LoRA and full-parameter fine-tuning and compare training cost and quality; **Hard**: Design and implement a complete training pipeline (data processing → training → evaluation) and optimize training throughput | `tutorials/sft_training_pipeline` |
| Lecture 8 | RAG and Agents | **Easy**: Build a document QA RAG system; **Medium**: Implement an agent with tool-calling capabilities; **Hard**: Design a multi-agent collaborative workflow for complex tasks, optimizing retrieval quality and inference efficiency | `tutorials/rag` |
| Lecture 9 | Distributed Training | **Easy**: Guided walkthrough of multi-card Data Parallelism training; **Medium**: Implement Data Parallelism and Tensor Parallelism and compare communication overhead and training speed; **Hard**: Design a 3D parallelism scheme for a large-scale model, estimate memory and communication overhead, and verify on an NPU SuperNode | `tutorials/distributed_training` |

---

## VI. After-Class Exercises and Assignments (Hosted on CANNJudge)

> After-class exercises provide immediate reinforcement after each lecture (online question bank / judge), mini-assignments validate hands-on deliverables (auto-graded: Easy = guided walkthrough passing / Medium = variant modification / Hard = independent implementation), and the capstone project serves as the final course deliverable. **CANNJudge problem links for all lectures' exercises, mini-assignments, and auto-graded capstone tasks are currently missing** and will be added once the platform launches (see the "CANNJudge Link" column in Section 6.1).

### 6.1 Per-Lecture Exercises and Mini-Assignments

> The "Reference Resources" column lists specific reference sources based on each lecture's content and **they do not all reside in the same repository**: unprefixed relative paths point to the `examples/` directory of the CANN `asc-devkit` repository (<https://gitcode.com/cann/asc-devkit/tree/master/examples>, mainly operator development assignments); paths prefixed with `learning-hub:` point to the `cann-learning-hub` tutorial repository (<https://gitcode.com/cann/cann-learning-hub/>, mainly training/inference, toolchain, and tutorial assignments); assignments without reference resources are marked `—`.

| Lecture | After-Class Exercises (CANNJudge Question Bank) | Mini-Assignment (CANNJudge Auto-Graded) | Reference Resources | CANNJudge Link |
|---------|-------------------------------------------------|-----------------------------------------|---------------------|----------------|
| Lecture 1 | Conceptual questions on generative model taxonomy and applications | Technology selection proposal: design and justify for a given business scenario | learning-hub: `tutorials/llm_inference` introductory chapter (coming soon) | TBD |
| Lecture 2 | Conceptual questions on tokenization and word embeddings | Design and evaluation of a domain-specific tokenization and embedding scheme | learning-hub: `tutorials/nlp` text processing chapter (coming soon) | TBD |
| Lecture 3 | Conceptual questions on Transformer and KV Cache | LLM inference performance bottleneck analysis and optimization verification | learning-hub: `tutorials/llm_inference` | TBD |
| Lecture 4 | Questions on Scaling Laws and model family comparison | Model selection and training/inference plan design (given scenario and compute budget) | learning-hub: `tutorials/llm_inference` model comparison chapter (coming soon) | TBD |
| Lecture 5 | Conceptual questions on multimodal architectures and alignment methods | Multimodal application development (image captioning / VQA + inference optimization) | learning-hub: `tutorials/diffusion` (multimodal & text-to-image chapters) | TBD |
| Lecture 6 | Conceptual questions on diffusion principles and sampling acceleration | Diffusion model inference optimization (sampling acceleration or memory optimization) | learning-hub: `tutorials/diffusion` | TBD |
| Lecture 7 | Conceptual questions on pre-training / SFT / PEFT methods | Complete training pipeline implementation (data processing → training → evaluation, optimizing throughput) | learning-hub: `tutorials/sft_training_pipeline` | TBD |
| Lecture 8 | Conceptual questions on RAG architecture and Agents | Multi-agent collaborative orchestration (complex workflow + retrieval quality and inference efficiency optimization) | learning-hub: `tutorials/rag` | TBD |
| Lecture 9 | Conceptual questions on parallelism strategies and communication optimization | 3D parallelism scheme design (memory and communication overhead estimation + NPU SuperNode verification) | learning-hub: `tutorials/distributed_training` | TBD |

### 6.2 Capstone Project (Major Assignment)

| Assignment | Tier | Description | Evaluation Criteria |
|------------|------|-------------|---------------------|
| **Capstone Project** | **Mandatory** | Generative AI application project: complete LLM fine-tuning / inference deployment and application development on Ascend NPUs | Topic Value 20% + Technical Implementation 40% + Performance Optimization 20% + Presentation & Defense 20% |

**Project Topic Tracks:**

| Track | Description |
|-------|-------------|
| RAG Application | Build a domain-specific Retrieval-Augmented Generation system, optimizing retrieval quality and inference efficiency |
| Text-to-Image Application | Build a Diffusion-based image generation application with LoRA fine-tuning and inference optimization |
| Agent Application | Build a tool-calling Agent application to automate complex tasks |
| LLM Fine-Tuning | Perform domain-specific instruction fine-tuning on an LLM and evaluate fine-tuning quality |

---

## VII. Study Recommendations

### 7.1 Learning Pace

- **Foundation Layer (Lectures 1–2)**: Build a holistic understanding of Generative AI and text processing fundamentals, focusing on core concepts and technical taxonomy
- **Model Layer (Lectures 3–6)**: Deeply understand the principles and architectures of major generative model families and complete inference and fine-tuning labs—this is the core of the course
- **Engineering Layer (Lectures 7–9)**: Master engineering practices for model training, application orchestration, and distributed training to translate model capabilities into real-world applications
- Complete the corresponding hands-on lab immediately after each theory lecture; all labs run in an NPU environment

### 7.2 Keys to Success

1. **Scale Down First When Compute Is Limited**: When large-scale compute is unavailable, complete inference and small-model fine-tuning labs first; study distributed training theory first and complete the labs when hardware is available
2. **Focus on Core Principles Rather Than Chasing Trends**: Technologies evolve rapidly, whereas core principles and engineering methodologies remain relatively stable; follow community updates for frontier models
3. **Choose Your Capstone Topic Early**: Recommended timeline—select a topic by Week 6, complete a working prototype by Week 10, optimize and refine in Weeks 12–14, and defend in Weeks 15–16
4. **Balance Fine-Tuning and Inference**: Master both SFT/PEFT training skills and inference optimization techniques such as quantization and KV Cache
5. **Practice Responsible AI**: Pay attention to ethics, safety, and compliance of generated content and reflect these considerations in your project

### 7.3 Follow-Up Learning Paths

After completing this course, learners may choose specialized directions based on their interests:

| Direction | Recommended Path | Goal |
|-----------|------------------|------|
| **LLM Training/Inference & Operators** | Transition to Course 1 (*AI Computing and Neural Network Architecture Practice*): CANN training/inference tuning and Ascend C operator development | Hardware-software co-design optimization capabilities for LLMs |
| **Distributed Systems & Clusters** | Deep dive into 3D parallelism, SuperNode clusters, and communication-computation overlap optimization | Large-scale training specialist |
| **Inference Deployment** | MindIE inference engine, quantization (GPTQ/AWQ/FP8), serving systems, and long-sequence inference | Inference engineering track |
| **Community Practice** | Participate in Ascend community SIG (e.g., embodied AI) practical tasks and open-source contributions | Open-source collaboration and frontier deployment |

---

## VIII. Further Reading and References

| Resource | Link | Purpose |
|----------|------|---------|
| CANN Community Portal | <https://gitcode.com/cann> | CANN open-source community for all code and documentation |
| Ascend C Programming Guide | <https://asc.gitcode.com> | Programming model, API usage, and best practices |
| CANN Operator Samples Repository | <https://gitcode.com/cann/cann-samples/tree/master/Samples/> | Reference operator implementations across domains |
| CANN Learning Hub | <https://gitcode.com/cann/cann-learning-hub/> | Full-stack tutorials and notebook exercises (hands-on assignment platform) |
| HuggingFace / OpenMind | <https://huggingface.co> | Open-source model and dataset downloads |
| Textbook: *Ascend C Heterogeneous Parallel Programming* | <https://gitcode.com/HIT1920/AscendCBook> | Heterogeneous parallel programming textbook (training chapters complement this course) |
