# Research Case Studies

> This directory invites university faculty to contribute case studies showing how Ascend CANN is used in real research. These contributions help academic researchers and the open-source community share practical experience.

## Case Studies

| Case study | Authors / Affiliation | Overview | Publication date |
| --- | --- | --- | --- |
| [Qwen3-VL-2B LoRA Fine-Tuning](./qwen3_vl_lora_ascend/) | Minglang Qiao and Xinghao Chen / MC2 Laboratory, Beihang University | Fine-tunes Qwen3-VL-2B with LoRA on a single Ascend NPU, covering training, checkpointing, inference, and visual grounding evaluation. | 2026.10 |

> 💡 Submissions from university faculty are welcome on an ongoing basis.

## Contributors

| Contributors | Affiliation | Case study | Contribution date | Status |
| --- | --- | --- | --- | --- |
| Minglang Qiao and Xinghao Chen | MC2 Laboratory, Beihang University | [Qwen3-VL-2B LoRA Fine-Tuning](./qwen3_vl_lora_ascend/) | 2026.10 | ✅ Published |


## Contribution Guide

### Directory Structure

Place each case study in its own directory:

```
contrib/blogs/research_cases/
├── your_case_name/
│   ├── README.md          # Case study, including author information
│   ├── images/            # Image assets
│   └── code/              # Optional supporting code or notebooks
├── TEMPLATE/              # Submission template
└── README.md              # This file
```

### Author Attribution

**Include an author metadata block at the top** of each case study's `README.md`:

```markdown
# Case Study Title

> **Author**: San Zhang (School of Computer Science, Example University)
> **Contributor**: Si Li (Example Laboratory)
> **Affiliation**: AI Computing Team, Example University
> **Published**: 2026.09
> **Keywords**: Ascend C / Operator Optimization / Research
```

### Submission Requirements

1. Focus on research involving CANN or Ascend. Include background, methodology, experimental data, and conclusions.
2. Store images in `images/` and reference them with relative paths.
3. Provide runnable code and use relative paths or environment variables.
4. Save notebooks in UTF-8 and verify that they run locally before submitting.

### Review Process

1. Fork this repository.
2. Create a directory for your case study under `contrib/blogs/research_cases/`. Use `TEMPLATE/` as a reference.
3. Open a pull request targeting the `master` branch of `cann/cann-learning-hub`.
4. The maintainers will merge the pull request after approval.

---

If you have questions, open an issue or contact the community maintainers.
