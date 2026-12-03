# CANN Fundamentals Course

This course is an introductory overview of the CANN ecosystem designed for beginners with no prior background. Using intuitive everyday analogies and visual explanations, it helps you understand AI, NPUs, and CANN as effortlessly as reading a story. The course is delivered as Jupyter Notebooks supporting interactive online execution.

## Hardware and Software Requirements

This course covers NPU device information queries, CANN environment verification, and PyTorch-based NPU computing examples. The following hardware and software environment is recommended:

| Item | Requirement |
| ------- | ------------------------------------- |
| Supported Hardware | Atlas A2 Training/Inference Series, Atlas A3 Training/Inference Series |
| CANN Version | 9.0.0 and above |
| Python | 3.11 |


## Online Experience Environments

This course supports the following online experience environments:

| Experience Environment | Image Template / Version | Python Kernel | Description |
| ------------------------------- | -------------------------- | -------------- | ---------------------- |
| cann-learning-hub Online Notebook | `cann_9.0.0_py3.11-A2-arm` | Python 3.11.15 | Click the "Try Online" links in the course table below to open and run directly |
| CANNLab Cloud Dev Environment | `cann_9.0.0_py3.11-A2-arm` | Python 3.11.15 | CANNLab can be used to run course code and practice in an NPU environment; see the [CANNLab Experience Guide](https://gitcode.com/cann/cann-learning-hub/blob/master/docs/CANNLab_env_experience_guide.md) for usage instructions. |

**Note**: If running offline in a local environment, you must install the compatible CANN software yourself. Please refer to the CANN Installation Guide and select the documentation corresponding to your CANN version.

## Local Environment Setup

#### Installing PyTorch and torch_npu

It is recommended to create an isolated Python virtual environment before installing the course dependencies:

```bash
pip3 install torch
pip3 install torch-npu
```

After installation, run the following code to verify that PyTorch properly recognizes the Ascend NPU:

```python
import torch
import torch_npu

print("PyTorch version:", torch.__version__)
print("NPU available:", torch.npu.is_available())
print("NPU device count:", torch.npu.device_count())
```


> **Note:**
> Version compatibility constraints apply among PyTorch, `torch_npu`, and CANN. Before installation, select PyTorch and `torch_npu` versions matching your installed CANN version to avoid installation failures or NPU runtime issues.

## Course Contents

| No. | Lesson | Overview | Try Online |
|:----:|------|---------|-----|
| 1 | [AI Fundamentals](./01_ai_basics.ipynb) | Evolution of AI → AI/ML/DL → Models → Training & Inference → Common Architectures → Computation Graphs → Operators → Tensors → From Models to Ascend NPUs | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=quick_start/cann_basics&scanFilePath=quick_start/cann_basics/01_ai_basics.ipynb) |
| 2 | [What is an NPU](./02_what_is_npu.ipynb) | Why NPUs Are Needed → CPU vs. NPU Compute Gap → Ascend Product Lineup → Host/Device → 6 Internal NPU Components → 3 Main Parts of AI Core → Multi-Core Parallelism → GPU Comparison | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=quick_start/cann_basics&scanFilePath=quick_start/cann_basics/02_what_is_npu.ipynb) |
| 3 | [What is CANN](./03_what_is_cann.ipynb) | From NPU to CANN → Architecture Overview → Component Deep Dive (Framework Adaptation / Operator Library / Communication Library / Graph Engine / Acceleration Libraries / Ascend C / Compiler / Runtime / Driver) → Full Journey of One Line of Code → CANN vs. CUDA → Environment Verification | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=quick_start/cann_basics&scanFilePath=quick_start/cann_basics/03_what_is_cann.ipynb) |
| 4 | [NPU Practice](./04_npu_practice.ipynb) ([Companion Appendix](./04_npu_practice_appendix.md)) | Four progressive NPU hands-on exercises: tensor operations, matrix multiplication performance comparison, batched operations, and Gaussian blur image convolution | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=quick_start/cann_basics&scanFilePath=quick_start/cann_basics/04_npu_practice.ipynb) |

## Courseware

| Slides | Duration | Description |
|------|:----:|------|
| [artificial_intelligence_basics.pptx](../../standard_course/00_atomic_courses/02_framework/01_overview/artificial_intelligence_basics.pptx) | 2h | Full lecture slides covering AI fundamentals, NPU architecture, CANN software stack, and Hello World |
| [artificial_intelligence_basics_light.pptx](../../standard_course/00_atomic_courses/02_framework/01_overview/artificial_intelligence_basics_light.pptx) | 1h | Concise lecture slides focusing on core concepts, ideal for a 1-hour quick overview or seminar |

## Target Audience

- Beginners interested in AI and Ascend NPUs (no programming background required)
- Developers with GPU/CUDA experience who want to get up to speed on CANN quickly
- Engineers who need to introduce foundational CANN concepts to their teams

## Study Tips

1. Follow the lessons in order, as each builds upon the previous one
2. Every lesson includes executable code cells; running them in an Ascend NPU environment is recommended
3. Learners with CUDA experience can focus on the "CANN vs. CUDA Comparison" section in Lesson 3 to build quick mental mappings

## Directory Structure

```text
cann_basics/
├── README.md
├── 01_ai_basics.ipynb          # Lesson 1: AI Fundamentals
├── 02_what_is_npu.ipynb        # Lesson 2: What is an NPU
├── 03_what_is_cann.ipynb       # Lesson 3: What is CANN
├── 04_npu_practice.ipynb       # Lesson 4: NPU Practice
├── 04_npu_practice_appendix.md # Companion appendix for Lesson 4 (detailed solutions & concepts)
├── images/       # Course image assets
└── answer/       # Exercise answers and grading scripts
```

> All slides are stored in the `standard_course/00_atomic_courses/02_framework/01_overview/` atomic course directory; see the [Courseware](#courseware) table above.
