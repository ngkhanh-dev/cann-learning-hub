# Deep Learning Syllabus

---

## 1. Course Information

| Item | Details |
|------|------|
| **Course title** | Deep Learning |
| **Course type** | Core applied technical course (major elective, scheduling pending, recommended duration of 16 weeks) |
| **Contact hours** | **32–48 hours recommended** (16–24 theory and 16–24 practice), with eight lectures (starting at 2 hours of theory and 2 hours of practice each) and a capstone project |
| **Audience** | Upper-level undergraduate and graduate students in computing, AI, and related disciplines, and engineers seeking a systematic grounding in deep learning theory and NPU practice |
| **Prerequisites** | Python programming, introductory linear algebra and probability, and basic machine learning concepts |
| **Course slides** | Eight slide decks, one per chapter, currently in development |
| **Practice platform** | PyTorch, torch_npu, cann-learning-hub for guided practice, and CANNJudge for automated grading |
| **Course scope** | Core deep learning techniques, from machine learning foundations to CNNs, RNNs, and Transformers, and from vision to text and reinforcement learning. All labs use an Ascend NPU environment. |
| **Completion requirements** | Pass the CANNJudge exercises for each chapter, submit a deep learning application as a capstone project, and pass its defense. |

---

## 2. Learning Objectives and Course Plan

### 2.1 Learning Objectives

| Objective | Expected outcome |
|---------|---------|
| **Knowledge** | ① Explain the concepts, development, and mathematical foundations of machine learning and deep learning. ② Understand CNN principles and classical architectures and vision tasks such as image classification and object detection. ③ Understand RNN/LSTM and Transformer architectures and core natural language processing methods. ④ Understand supervised training optimization through optimizers, regularization, and data augmentation, as well as reinforcement learning fundamentals. ⑤ Explain GAN and VAE principles and applications. |
| **Practical skills** | ① Implement classical CNN, RNN, and Transformer models and train them and run inference on an NPU. ② Complete end-to-end image classification, object detection, and text classification tasks. ③ Improve training through optimizer selection, regularization, and data augmentation. ④ Apply reinforcement learning to simple control tasks and understand alignment techniques such as RLHF. ⑤ Deploy trained models on an NPU and validate and benchmark inference. |
| **Professional practice** | Reason across the deep learning workflow from data and modeling to training and inference. Design experiments to test hypotheses, analyze results, and improve models. Select architectures and training strategies based on the task. |

### 2.2 Competencies at Completion

By the end of the course, learners will be able to:

- **Explain architectures**: Describe how CNNs, RNNs, and Transformers work, identify their classical architectures, and choose suitable tasks.
- **Implement models**: Independently implement classical deep learning models and train them and run inference on an NPU.
- **Tune training**: Choose optimizers, regularization, and augmentation to improve convergence and generalization.
- **Evaluate models**: Design an evaluation and apply metrics such as accuracy, mAP, and FID correctly.
- **Deploy models**: Deploy models to an NPU environment, validate inference, and run performance tests.

### 2.3 Course Plan

| Module | Lecture | Core topics | Deliverable | Atomic lesson mapping |
|------|------|---------|---------|-----------|
| Introduction to ML/DL | 1 | Machine learning concepts, history of deep learning, mathematics of neural networks, and a PyTorch and torch_npu quick start | NPU training convergence exercise | L1-25–26 |
| Image classification | 2 | CNN fundamentals, LeNet/AlexNet/VGG/ResNet, transfer learning, and data augmentation | Image classification on a custom dataset | L1-27 |
| Object detection | 3 | Two-stage detection (Faster R-CNN), single-stage detection (YOLO/SSD), NMS, mAP evaluation, and NPU deployment for detection inference | Deployed detection application | L1-02 |
| Convolutional networks | 4 | Receptive fields and convolution, network design, lightweight networks such as MobileNet, attention, and NPU convolution acceleration | Custom backbone design | L1-27 (advanced) |
| Supervised learning | 5 | Loss design, advanced optimizers, learning-rate scheduling, regularization, training techniques, and NPU training optimization | Training optimization challenge | L1-26/30 |
| Reinforcement learning | 6 | MDPs, value-function and policy-gradient methods (Q-learning/PPO), deep reinforcement learning, and RLHF | Small LLM alignment experiment | L1-20 (selected material) and general RL |
| Natural language processing | 7 | Word embeddings, RNN/LSTM, Seq2Seq and attention, Transformers, and pretrained models (BERT/GPT) | Text generation task | L1-14/28/29 |
| RNNs and GANs | 8 | Advanced sequence modeling, GAN principles and training (DCGAN/WGAN-GP), VAEs, autoregressive generation, and generative model evaluation | Generative model optimization | L1-28/10 |

---

## 3. Prerequisites

### 3.1 Required Knowledge

| Category | Requirement |
|------|------|
| Programming | **Working proficiency** in Python functions, classes, and NumPy. Introductory PyTorch is helpful. |
| Mathematics | Linear algebra (matrix operations and eigenvalues) and introductory probability (distributions and expectation) |
| Domain knowledge | Basic machine learning concepts, including training, validation, testing, overfitting, and underfitting |

### 3.2 Recommended Background

- Complete the official PyTorch introductory tutorials on tensor operations, autograd, and nn.Module before class.
- Learners familiar with Chapters 5–6 of Course 4, Data Science (machine learning and neural networks), can proceed directly to this course.

### 3.3 Environment

- **Online (recommended)** — CANNLab cloud development environment for NPU training and inference.
- **Local (optional)** — An Ascend development environment with CANN installed. Most PyTorch code can be checked for correctness on a CPU before switching to an NPU when one is available.

---

## 4. Teaching Schedule and Lecture Slides (8 Lectures, Recommended Within 16 Weeks)

> Slide titles match the course topics and are stored in the corresponding PPT directory. The in-development labels will be updated when the slides are ready.

| Lecture | Topic | Key concepts | Slides |
|------|------|---------|---------|
| 1 | Introduction to machine learning and deep learning | Supervised, unsupervised, and reinforcement learning. Development from perceptrons to deep networks. Linear algebra, calculus, and probability for neural networks. PyTorch fundamentals, NPU setup, a torch_npu quick start, and basic training and inference workflows. | Starts at 2h + 2h, slides in development |
| 2 | Image classification | Classification tasks, convolution, pooling and activation functions, LeNet/AlexNet/VGG/ResNet, transfer learning and pretrained models, data augmentation, accuracy and confusion matrices, and NPU training and inference. | Starts at 2h + 2h, slides in development |
| 3 | Object detection | Detection versus classification. Two-stage detectors (R-CNN/Fast R-CNN/Faster R-CNN), single-stage detectors (YOLO/SSD), anchor-based and anchor-free methods, non-maximum suppression (NMS), mAP and IoU, and NPU inference and deployment. | Starts at 2h + 2h, slides in development |
| 4 | Convolutional networks | Receptive fields, parameter sharing, and translation invariance. Trade-offs among depth, width, and resolution. Lightweight networks (MobileNet/ShuffleNet/EfficientNet), attention (SE/CBAM/self-attention), feature pyramid networks (FPN) and multiscale detection, CNN visualization and interpretability, and NPU convolution acceleration. | Starts at 2h + 2h, slides in development |
| 5 | Supervised learning | Classification, regression, and custom losses. SGD, momentum, Adam, AdamW, and Lion. Step and cosine schedules and warmup. L1/L2 regularization, dropout, and weight decay. Geometric and color augmentation, Mixup, and Cutout. Gradient accumulation, gradient clipping, mixed precision, and hands-on NPU training optimization. | Starts at 2h + 2h, slides in development |
| 6 | Reinforcement learning | MDPs, states, actions, rewards, policies, and value functions. Value-based methods (Q-learning, SARSA), policy-gradient methods (REINFORCE, PPO), and deep RL (DQN, actor–critic). Applications in games and robotics, large-model alignment (RLHF, RLAIF), and support for RL training on NPUs. | Starts at 2h + 2h, slides in development |
| 7 | Natural language processing | Text preprocessing, tokenization, and embeddings. RNN/LSTM/GRU sequence modeling, Seq2Seq and attention, Transformer self-attention, multi-head attention, and positional encoding. Pretrained language models (BERT/GPT). Text classification, named entity recognition, translation, and text generation. NPU training and inference for NLP. | Starts at 2h + 2h, slides in development |
| 8 | RNNs and GANs | Long-sequence challenges, vanishing and exploding gradients, and LSTM gates. Explicit and implicit generative models. GAN principles and training challenges (DCGAN/WGAN-GP/StyleGAN), VAEs, autoregressive models, evaluation with FID and Inception Score, NPU training and inference, and preparation for Generative AI. | Starts at 2h + 2h, slides in development |

---

## 5. Practical Work by Lecture (CANN Learning Hub)

> Each lecture is paired with a guided notebook in cann-learning-hub. The sequence is guided practice → adaptation → independent implementation → automated grading. Practice links will be added when the platform launches.

| Lecture | Practice topic | Tasks | Practice path (cann-learning-hub) |
|------|---------|---------|------------------------------|
| 1 | First NPU training run | **Easy**: Run a PyTorch Hello World example on an NPU and train a simple MLP. **Intermediate**: Port CPU/GPU training code to an NPU and compare training speed. **Advanced**: Tune hyperparameters to achieve the target accuracy on a specified dataset. | `quick_start/cann_basics` |
| 2 | Image classification | **Easy**: Follow the MNIST example and train LeNet on an NPU. **Intermediate**: Adapt the task to CIFAR-10 using ResNet and compare architectures. **Advanced**: Classify images on a custom dataset using a data pipeline and augmentation, and meet the target accuracy. | `tutorials/image_classification` |
| 3 | Object detection | **Easy**: Run inference with a pretrained YOLO model on an NPU. **Intermediate**: Compare YOLO, SSD, and Faster R-CNN for accuracy and speed. **Advanced**: Deploy a detector to an NPU and optimize inference latency in an end-to-end application. | `tutorials/object_detection` |
| 4 | Convolutional network analysis | **Easy**: Load a pretrained ResNet and inspect layer feature maps. **Intermediate**: Implement MobileNet and compare its parameter count and inference speed with ResNet. **Advanced**: Design an efficient network for a particular task and balance accuracy against speed. | Network design chapter of `tutorials/image_classification` |
| 5 | Training optimization | **Easy**: Compare SGD, Adam, and AdamW on the same task for convergence speed and final accuracy. **Intermediate**: Compare the effects of dropout, weight decay, and augmentation on overfitting. **Advanced**: Combine training techniques to achieve the target accuracy within the epoch limit. | Training optimization chapter of `tutorials/image_classification` |
| 6 | Reinforcement learning | **Easy**: Solve CartPole with DQN or PPO. **Intermediate**: Compare Q-learning and policy-gradient methods across tasks. **Advanced**: Study the RLHF workflow and run a simple alignment experiment with a small model. | `tutorials/reinforcement_learning` |
| 7 | Natural language processing | **Easy**: Classify text on an NPU with LSTM or BERT. **Intermediate**: Implement a Transformer encoder from scratch and compare architectures. **Advanced**: Implement a Seq2Seq or GPT-style model for text generation and optimize inference speed. | `tutorials/nlp` |
| 8 | Generative models | **Easy**: Generate text or music sequences with an RNN or LSTM. **Intermediate**: Implement DCGAN and train it on CIFAR-10 or a custom dataset. **Advanced**: Stabilize GAN training or implement a hybrid VAE/GAN and evaluate generation quality. | `tutorials/gan` |

---

## 6. Exercises and Assignments (CANNJudge)

> After each lecture, learners reinforce the material using an online question bank or automated grading. Short assignments assess practical outcomes at three levels: guided execution, adaptation, and independent implementation. The capstone is the final course deliverable. **All CANNJudge links for exercises, short assignments, and the capstone are pending** and will be added when the platform launches. See the last column in Section 6.1.

### 6.1 Exercises and Short Assignments by Lecture

> Assignment references come from multiple repositories. Relative paths without a prefix refer to the CANN asc-devkit examples directory (<https://gitcode.com/cann/asc-devkit/tree/master/examples>), primarily for operator development. Paths prefixed with `learning-hub:` refer to the cann-learning-hub repository (<https://gitcode.com/cann/cann-learning-hub/>), primarily for training, inference, toolchains, and tutorials. Assignments without a reference use an em dash.

| Lecture | Exercises (CANNJudge question bank) | Short assignment (CANNJudge grading) | Assignment reference | CANNJudge link |
|------|------------------------------|------------------------|-------------|---------------|
| 1 | Basic ML/DL concepts and mathematics | Training convergence: tune a model to reach the target accuracy | learning-hub: `quick_start/cann_basics` | Pending |
| 2 | CNN architectures and transfer learning | Build a data pipeline and apply augmentation to meet the target accuracy on a custom classification dataset | learning-hub: `tutorials/image_classification` | Pending |
| 3 | Detection algorithms and mAP | Deploy an end-to-end detector on an NPU and optimize inference latency | learning-hub: `tutorials/object_detection` | Pending |
| 4 | Receptive fields and lightweight network design | Design a custom backbone and balance accuracy against speed | learning-hub: network design chapter of `tutorials/image_classification` | Pending |
| 5 | Optimizers and regularization | Use multiple training techniques to meet the accuracy target within the epoch limit | learning-hub: training optimization chapter of `tutorials/image_classification` | Pending |
| 6 | MDPs and policy gradients | Run a small-model alignment experiment using the RLHF workflow | learning-hub: `tutorials/reinforcement_learning` | Pending |
| 7 | Transformer architecture | Implement machine translation or text generation with Seq2Seq or a GPT-style model and optimize inference | learning-hub: `tutorials/nlp` | Pending |
| 8 | GAN and VAE principles | Improve GAN stability or build a hybrid model and evaluate generation quality | learning-hub: `tutorials/gan` | Pending |

### 6.2 Capstone Project

| Assignment | Status | Description | Grading criteria |
|------|------|------|--------|
| **Capstone project** | **Required** | Build a deep learning application on Ascend NPUs, including training, inference deployment, and optimization. | Topic relevance 20%, technical implementation 40%, performance optimization 20%, presentation and defense 20% |

**Suggested project areas**

| Area | Example topics |
|------|------|
| Computer vision | Image classification, object detection, image segmentation |
| Natural language processing | Text classifiers, sentiment analysis, simple chatbots |
| Reinforcement learning | Game AI, robot control |
| Generative modeling | Image generation, style transfer, text generation |

---

## 7. Study Guidance

### 7.1 Suggested Pace

- **Foundations (Lecture 1)** — Learn deep learning fundamentals, set up the NPU environment, and practice basic PyTorch operations and the training workflow.
- **Vision (Lectures 2–4)** — Study CNNs and progress from image classification to object detection and network design.
- **Training (Lectures 5–6)** — Study supervised training optimization and reinforcement learning to improve training speed and quality.
- **Language and generation (Lectures 7–8)** — Study NLP, sequence modeling, and generative models in preparation for Generative AI.
- Complete the lab immediately after each lecture. All labs use an NPU environment, with torch_npu enabling a one-line backend switch.

### 7.2 Keys to Success

1. **Progress from guided work to independent implementation**. Work through all three difficulty levels for each lab.
2. **Keep experiment records**. Record results after changing hyperparameters or architectures to build experimental design and analysis skills.
3. **Choose a capstone topic early**. Start choosing in Week 6, complete the prototype in Week 10, refine it in Weeks 12–14, and defend it in Weeks 15–16.
4. **Validate on CPU and train on NPU**. Check correctness on CPU before switching to NPU for performance.
5. **Review mathematics as needed**. The course explains core principles intuitively, and labs emphasize engineering implementation.

### 7.3 Further Study

After completing the course, learners can pursue the following paths:

| Area | Recommended path | Goal |
|------|---------|------|
| **Generative AI** | Continue to Course 6, Generative AI, covering LLMs, diffusion models, RAG and agents, and distributed parallelism | End-to-end large-model skills |
| **Operator development** | Continue to Courses 1 and 3 for Ascend C operator programming and performance optimization | Hardware–software co-optimization |
| **NPU deployment engineering** | Study ATC/MindIE deployment, quantization, and inference serving | Inference engineering skills |
| **Research papers** | Read and reproduce foundational work on ResNet, YOLO, Transformer, BERT, and GPT | Research skills |

---

## 8. Further Reading

| Resource | Link | Purpose |
|------|------|------|
| CANN community | <https://gitcode.com/cann> | Open-source CANN code and documentation |
| Ascend C Programming Guide | <https://asc.gitcode.com> | Programming model, API usage, and best practices |
| CANN operator sample repository | <https://gitcode.com/cann/cann-samples/tree/master/Samples/> | Reference implementations of operators across domains |
| CANN Learning Hub | <https://gitcode.com/cann/cann-learning-hub/> | Full-stack tutorials and notebook exercises for practical assignments |
| Official PyTorch documentation | <https://pytorch.org> | Framework tutorials and API reference |
| *Deep Learning* and *Dive into Deep Learning* | <https://www.deeplearningbook.org>, <https://zh.d2l.ai> | Deep learning theory and hands-on practice |
