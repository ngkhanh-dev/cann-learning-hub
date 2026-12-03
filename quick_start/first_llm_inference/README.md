# Your First LLM Inference

This course guides you from scratch through running Qwen3-0.6B Large Language Model (LLM) inference on an Ascend NPU and experiencing graph compilation acceleration. The course is provided in Jupyter Notebook format.

## Course List
| No. | Lesson | Summary |
| :----:| ---------------------------------------------------------------------------------------| ----------------------------------------------------------|
| 1 | [From Scratch: Making an LLM "Speak" on an Ascend NPU](./01_qwen3_npu_inference_baseline.ipynb) | Introduces fundamental concepts of AI and LLMs, and guides you through your first hands-on LLM inference experience |
| 2 | [Inference Acceleration: From "Traffic Jam" to "Expressway"](./02_qwen3_npu_inference_npugraph_ex.ipynb) | Introduces LLM inference acceleration techniques and uses graph compilation to accelerate LLM inference |
| 3 | [Fused Operator Replacement: Merging a "Convoy of Cars" into a "Super Bus"](./03_qwen3_npu_inference_fused_op.ipynb) | Introduces LLM inference acceleration via fused operator replacement |

## Environment Setup
1. Refer to the [CANNLab Environment Setup Guide](../../docs/CANNLab_env_experience_guide.md) to complete the CANNLab environment setup and install the Python and Jupyter extensions.

2. Before starting, install the required Python dependency packages in the terminal:

```bash
pip install transformers==4.51.0 modelscope einops==0.8.2 accelerate==1.14.0
```
![dependency_install](../../docs/images/first_llm_course/dependency_install.png)
> **Why pin specific versions?** The LLM ecosystem evolves rapidly, and different versions of `transformers` may exhibit differences in model loading or tokenizer behavior. Pinning these versions ensures your results match this course.

## Target Audience

- Beginners interested in LLM inference (basic Python familiarity required)

## Learning Tips

1. Follow the lessons in order, as each builds upon the previous one.
2. Each lesson includes executable code cells; running them in an Ascend NPU environment is recommended.
