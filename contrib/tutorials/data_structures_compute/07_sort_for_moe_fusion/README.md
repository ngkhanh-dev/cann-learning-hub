# 07_sort_for_moe_fusion

This lab uses Ascend C to compare TopK, QuickSort, and HeapSort for expert selection in mixture-of-experts (MoE) routing. It runs each strategy through token permutation and unpermutation to measure its effect on the fused pipeline.

## Supported Platforms

| Platform | Processor | Status |
|------|------|------|
| Ascend 310B | Ascend310B1 | Verified |
| Ascend 910B | Ascend910B | Verified |

## Chapter Outline

| Section | Topic | Link |
|------|------|----------|
| 07.01 | MoE routing, sorting algorithms, and the Ascend C execution model | [Chapter introduction](./07.01_chapter_intro.ipynb) |
| 07.02 | Three routing strategies and the fused pipeline | [Hands-on lab](./07.02_moe_sort_lab.ipynb) |
| 07.03 | Multiple-choice, fill-in-the-blank, and programming exercises | [Chapter test](./07.03_chapter_test.ipynb) |

Complete `07.01 → 07.02 → 07.03` in sequence. Reference solutions are in `answer/` and reproducible lab code is in `src/moe_sort_lab/`.

## Lab Activities

1. Study MoE expert dispatch using fixed `top_k=2` routing.
2. Compare the complexity and cost of baseline TopK, full QuickSort, and heap-based top-K extraction.
3. Permute tokens according to the sorted routing order, then unpermute them using expert outputs and routing weights.
4. Measure AI Core kernel time, host-side sorting order construction, and end-to-end runtime separately.
5. Choose the chip using `TARGET=ascend910b` or `TARGET=ascend310b`. Host tiling supplies the corresponding core count.

## Requirements

- Ascend 910B or Ascend 310B device
- CANN 8.0 or later (8.3 or 9.0 and later recommended)
- Python 3.8+、NumPy、CMake、GCC
- Jupyter Notebook

## Quick Start

```bash
source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh
cd src/moe_sort_lab

# 910B: default target, BLOCK_DIM=16
TARGET=ascend910b bash scripts/build_ops.sh

# 310B: compatible target, BLOCK_DIM=8
# TARGET=ascend310b bash scripts/build_ops.sh

# Deploy to the lab-specific OPP path instead of a system-wide directory
source scripts/env_custom_opp.sh
bash scripts/build_runner.sh
python3 scripts/gen_data.py --num_tokens 1024 --num_experts 64 --hidden_size 128 --top_k 2
aclnn_runner/build/main_benchmark data 1024 128 2
aclnn_runner/build/main_full_pipeline_benchmark data 1024 128 2
```

Both 310B and 910B have been built, installed, and verified on-device. `TARGET=ascend910b` uses `BLOCK_DIM=16`; `TARGET=ascend310b` uses `BLOCK_DIM=8`.

## Directory Structure

```text
MoE_310B4_Lite_Experiment/
├── 07.01_chapter_intro.ipynb
├── 07.02_moe_sort_lab.ipynb
├── 07.03_chapter_test.ipynb
├── 910b_guide.md
├── answer/
├── images/
└── src/moe_sort_lab/
    ├── aclnn_runner/
    ├── custom_ops/json/
    ├── custom_ops/src/
    └── scripts/
```
