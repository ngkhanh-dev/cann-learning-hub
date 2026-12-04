<div align="center" style="border: 1px solid #eee; padding: 20px; border-radius: 10px; margin-bottom: 20px; max-width: 320px; margin-left: auto; margin-right: auto;">

![SwanLab](images/swanlab.png)

A joint course by SwanLab and the CANN community

</div>

---

# Swan LLM Hands-On Course

## Authors and Contact

- **Authors**: Xiangyu Han (AI researcher, SwanLab Laboratory) and contributors
- **Email**: [pescn@115lab.club](mailto:pescn@115lab.club)
- **Background**. The course draws on the in-person introductory bootcamp run by the CANN community and SwanLab. It teaches university students how to train, align, deploy, and accelerate LLMs on Ascend hardware. Schools, student groups, and laboratories interested in adopting the materials or hosting a bootcamp can contact the team by email or through the discussion forum.

## Course Overview

Designed for university students and based on the in-person bootcamp, this course covers LLM fundamentals, fine-tuning, reinforcement learning, inference deployment, and performance tuning on Ascend NPUs. The course helps learners:

- Develop an integrated understanding of the LLM workflow from training to deployment.
- Understand how supervised fine-tuning, LoRA, and alignment methods such as RLHF, DPO, and GRPO are implemented.
- Run training and inference on Ascend NPUs with CANN and examine the engineering trade-offs of the stack.
- Identify LLM training and inference bottlenecks and address them with custom Ascend C operators.

## Intended Audience

> Basic Python and linear algebra are recommended. The course introduces Ascend C as needed.

- Undergraduate and graduate students interested in LLMs who are preparing for their first end-to-end training and deployment run.
- Learners who have used Transformers or TRL on other AI accelerators and want to understand the Ascend NPU workflow.
- Learners who want to understand the role of custom operators and optimize one themselves.

## Course Outline

| Chapter | Title | Topics | Status |
|------|------|----------|------|
| [01](./01_llm_basic/) | LLM Fundamentals | Transformers, self-attention, the three stages of pretraining, SFT, and RLHF, inference, and the KV cache | In development |
| [02](./02_llm_finetune/) | LLM Fine-Tuning | Qwen3 full-parameter SFT, LoRA, loss masking, and AST-based and execution-based evaluation | Selected sections published |
| [03](./03_llm_rl/) | Reinforcement Learning for LLMs | RLHF and PPO, DPO, GRPO, and a case study using code executability as a reward signal | In development |
| [04](./04_llm_inference_deploy/) | LLM Inference Deployment | KV cache, continuous batching, quantization, inference engines, and serving | In development |
| [05](./05_performance_optimization/) | Performance Tuning | Integrating custom Ascend C operators with PyTorch, Amdahl's law, and end-to-end training and inference acceleration | Selected sections published |

### Published Sections

| Section | Title |
|------|------|
| [02.04](./02_llm_finetune/02.04_qwen3_instruction_sft.ipynb) | Supervised Instruction Fine-Tuning of a Qwen3 Base Model |
| [05.02](./05_performance_optimization/05.02_swan_rmsnorm_acceleration.ipynb) | Accelerating Qwen3 Fine-Tuning with the SwanRmsNorm Ascend C Operator |

## Directory and Naming Conventions

Each chapter uses this structure:

```
0X_<chapter_slug>/
├── README.md                    # Chapter overview, section list, and usage instructions
├── 0X.01_<section_slug>.ipynb   # Section notebook
├── 0X.02_<section_slug>.ipynb
├── data/                        # Optional datasets for the section
├── pdf/                         # Optional PDF resources
├── images/                      # Optional chapter illustrations
└── answer/                      # Optional reference solutions
```

## Runtime Environment

| Component | Recommended configuration |
|------|----------|
| Hardware | Ascend 910C or 910B |
| Software | CANN ≥ 8.5, Python 3.10 or 3.11, and PyTorch 2.x with `torch_npu` |
| Platform | [CANNLab](https://gitcode.com/) recommended |
| Third-party tools | SwanLab for experiment visualization, ModelScope for model and dataset downloads, and TRIO |

## Feedback and Contributions

To report a notebook issue, suggest improvements, or contribute to a section in development, open an issue or pull request in [cann/cann-learning-hub](https://gitcode.com/cann/cann-learning-hub).

---

> If the course helped you, consider starring the project ⭐ and sharing it with other students interested in LLMs.
