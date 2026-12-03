# Qwen3-1.7B Inference Optimization Practice
This tutorial uses `Qwen3-1.7B` as an example to demonstrate how to perform Baseline inference, Profiling analysis, performance gain verification of the Dense RMSNorm NPU fusion path, W8A8 quantization, and development and integration of the custom quantized matmul operator `QmmCustom` on Ascend NPU using the `cann-recipes-infer` offline inference framework. The main workflow follows the typical `recipes` usage: inspecting and modifying YAML configurations under `models/qwen/config/`, launching offline inference via `executor/scripts/infer.sh`, and reading logs and performance artifacts from the `res/` and `prof/` directories. This directory contains all six chapters: Chapters 1–4 (Baseline, Profiling, Dense RMSNorm fusion), Chapter 5 (W8A8 quantization), and Chapter 6 (custom operator development and integration).

This tutorial includes the following components:
- Notebooks: Cover environment setup, YAML modification, `infer.sh` execution, Profiling analysis, Dense RMSNorm NPU fusion path A/B verification, as well as W8A8 quantized inference and the development, compilation, and integration of the custom quantized matmul operator `QmmCustom`. They can be run on the lightweight Notebook service provided by GitCode or in a local Jupyter environment.
- SRC: Contains the `recipes` inference entrypoints, Qwen3-1.7B model adaptation code, quantization modules, custom operator project (`src/op_custom/`), NPU adaptation helper functions, post-processing utilities, and sample prompts used in the tutorial.

## About cann-recipes-infer

[cann-recipes-infer](https://gitcode.com/cann/cann-recipes-infer) is the CANN inference optimization example repository. Targeting typical models and acceleration algorithms in LLM and multimodal model inference workloads, it provides optimization examples built on the CANN platform to help developers rapidly complete NPU inference deployment and performance verification. The repository covers a wide range of model examples including Qwen, DeepSeek, Kimi, LongCat, Hunyuan, SANA-Video, Wan, GPT-OSS, and HSTU, spanning text LLMs as well as image, video, and recommendation inference practices.

The repository provides a unified inference execution framework under `executor/`, including offline inference entrypoints, online inference serving, model loading, configuration parsing, scheduling/execution, and common utilities; model-specific scripts and YAML configurations under `models/`; and foundational layers, quantization modules, and AscendC, PyPTO, and TileLang operator examples under `module/` and `ops/`. Model examples focus on common Ascend NPU inference optimization techniques, including fused operators, graph mode compilation, Packed Sequence, Paged Attention, parallelism strategies such as TP/EP/DP/CP, multi-stream parallelism, KV Cache management, W8A8/W8A8C8/mixed quantization, and MTP speculative decoding in selected models.

This course adopts the `recipes` workflow and the code subset required for single-card Qwen3-1.7B inference from that repository, preserving YAML configuration, the `executor/scripts/infer.sh` launch method, offline inference, Profiling, the Dense RMSNorm NPU fusion verification pipeline, as well as W8A8 quantization and custom quantized matmul operator development. After completing this course, you can explore the full `cann-recipes-infer` repository for more models and more advanced deployment optimization practices.

> **CANN Version Requirement**: This tutorial (including Chapter 5 W8A8 quantization and Chapter 6 custom operator `QmmCustom`) has been verified on **CANN 9.0.0**. Please run it in a CANN 9.0.0 environment.

>- **Notes:**
>- This tutorial supports execution in CANNLab (<a href="../../../docs/CANNLab_env_experience_guide.md">CANNLab Tutorial Execution Guide</a>). The environment must have CANN, `torch`, and `torch_npu` pre-installed; the shared `requirements.txt` only supplements additional Python dependencies required for inference and does not include `torch`/`torch_npu`. Chapter 2 checks the unified Python dependencies used across Chapters 1–6 against [`requirements.txt`](./requirements.txt) in this directory, installing only missing packages or replacing mismatched versions; Chapters 3–6 only verify and reuse that environment without installing dependencies. Before running locally, source `/usr/local/Ascend/ascend-toolkit/set_env.sh` or an equivalent CANN environment script.
>- Chapters 5 and 6 require **CANN 9.0.0**; Chapter 5 uses AMCT to export BF16 weights to W8A8 quantized weights (consuming additional disk space and time), and Chapter 6 compiles the custom operator and integrates it into the quantized model.
>- `Qwen3-1.7B` BF16 weights occupy approximately 3.4GB. For short-context single-card verification, at least a 16GB HBM NPU and 10GB of free disk space are recommended. By default, the tutorial disables thinking mode and uses short outputs to reduce resource pressure in online environments.
>- Model weights use `Qwen/Qwen3-1.7B`. On the first run, weights are downloaded and cached via ModelScope; if local weights are already prepared in the environment, set `QWEN3_1_7B_MODEL_PATH=/path/to/Qwen3-1.7B`.

## Hardware and Software Compatibility

| Item | Requirement |
| --- | --- |
| Supported Hardware | Atlas A2 Training/Inference Series, Atlas A3 Training/Inference Series; single-card 64GB HBM NPU recommended |
| CANN Version | 9.0.0 |
| Python | 3.11 (project compatibility range: `>=3.10`) |
| PyTorch | `torch==2.8.0+cpu`, `torch_npu==2.8.0.post4` |
| Disk Space | At least 40GB |

## Online Experience Environment

This tutorial supports the following online experience environment:

| Environment | Image Template / Version | Python Kernel | Notes |
| --- | --- | --- | --- |
| CANNLab Cloud Dev Environment | cann_9.0.0_py3.11-A2-arm, cann_9.0.0_py3.11-A3-arm | Python 3.11.4 | Refer to the [CANNLab Environment Experience Guide](../../../docs/CANNLab_env_experience_guide.md) to create an environment and run the Notebooks |

## Model Weights

- Model identifier: `Qwen/Qwen3-1.7B`.
- Download backend: ModelScope by default in the Notebooks.
- Local weights: If a local model directory is already prepared, set `QWEN3_1_7B_MODEL_PATH=/path/to/Qwen3-1.7B` to load local weights directly.
- Download timing: Downloading starts the first time the Baseline inference cell in `02_baseline_inference.ipynb` is executed; existing cached or local weights are loaded directly.
- Troubleshooting: If the network is unstable during download, re-run the current cell; already cached files will be reused.

## End-to-End Reproduction

Open the Notebooks in order in your Notebook environment and click Run All:

1. `01_chapter_intro.ipynb`
2. `02_baseline_inference.ipynb`
3. `03_profiling_analysis.ipynb`
4. `04_npu_optimization.ipynb`
5. `05_quantization_qwen3_1_7b.ipynb`
6. `06_custom_matmul_operator_development_and_integration_with_qwen3_1_7b.ipynb`

Executing the Baseline inference cell in `02_baseline_inference.ipynb` for the first time downloads and caches `Qwen/Qwen3-1.7B` weights; if `QWEN3_1_7B_MODEL_PATH` is set, the local weights directory is used directly.

The environment setup cell in Chapter 2 locates the repository directory, creates the `Sources/model_inference_optimization/qwen3_1.7B` working directory, imports the CANN environment, and checks the unified dependencies against the shared `requirements.txt`. If all packages satisfy the pinned versions, `pip install` is skipped entirely; otherwise, pip only installs missing packages or replaces mismatched versions. Chapters 3–6 do not perform any package installation. For manual execution, go to `src/inference_scripts/recipe_qwen3_1_7b/models/qwen/config/` and edit the YAML files; in the Notebooks, the corresponding YAML is copied to `Sources/.../recipe_yaml/` with only the model path available in the current environment filled in. When launching inference, the Notebook explicitly displays and runs:

```bash
cd src/inference_scripts/recipe_qwen3_1_7b
bash executor/scripts/infer.sh --model qwen --mode offline --yaml <yaml>
```

`recipes` logs are saved to `src/inference_scripts/recipe_qwen3_1_7b/models/qwen/res/<date>/<case_name>/`, and course metrics are written synchronously to `Sources/model_inference_optimization/qwen3_1.7B/run_outputs/`.

Chapter 3 enables `model_config.enable_profiler=true` in the YAML. After execution, inspect the `prof/` subdirectory inside the `recipes` result directory for performance artifacts such as `kernel_details`, trace, `op_statistic`, or `op_summary`, and then select the optimization target for Chapter 4 based on actual operator execution times.

Before running in a local terminal, configure CANN and the visible NPU device:

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export ASCEND_RT_VISIBLE_DEVICES=0
```

To use local weights:

```bash
export QWEN3_1_7B_MODEL_PATH=/path/to/Qwen3-1.7B
```

## Code and Weights Description

- The Notebooks, inference scripts, and Qwen3 NPU adaptation helper code for this tutorial are located in `src/` under this directory.
- The `recipes` inference framework subset is located in `src/inference_scripts/recipe_qwen3_1_7b/`, preserving the executor, model loader, Qwen model files, and shared linear layer code required for single-card offline inference of Qwen3-1.7B.
- `recipes` YAML files are located in `src/inference_scripts/recipe_qwen3_1_7b/models/qwen/config/`: `qwen3_1_7b_1tp.yaml` for Baseline, `qwen3_1_7b_1tp_profile.yaml` for Profiling, `qwen3_1_7b_1tp_add_rmsnorm.yaml` for Dense RMSNorm NPU fusion verification, and `qwen3_1_7b_a8w8_1tp.yaml` for W8A8 quantized inference (Chapters 5 and 6).
- The Qwen dense model implementation is located in `src/inference_scripts/recipe_qwen3_1_7b/models/qwen/models/modeling_qwen.py`, adapted for NPU inference based on the Qwen2/Qwen3 dense architecture.
- The quantization module is located in `src/inference_scripts/recipe_qwen3_1_7b/module/quantization/` (compressed-tensors W8A8 implementation), used for quantized inference in Chapters 5 and 6.
- The custom quantized matmul operator project is located in `src/op_custom/qmm_custom/` (`CMakeLists.txt`). In Chapter 6, `06_*.ipynb` writes and compiles `qmm_custom.asc`, producing the compiled artifact `libascendc_ops.so`.
- The Qwen3 NPU norm accuracy check is located in `src/qwen3_npu_adaptation.py`; the Chapter 4 A/B comparison toggles only whether `torch_npu.npu_rms_norm` and `torch_npu.npu_add_rms_norm` fusion are enabled in the `recipes` Qwen3-1.7B path.
- Model weights use `Qwen/Qwen3-1.7B`; on the first run, weights are fetched via the default download backend, or a prepared local directory can be specified via `QWEN3_1_7B_MODEL_PATH`.

## Notebooks

<table>
<tr><th>Notebook</th><th>Online Experience</th><th>Status</th></tr>
<tr><td>1. Chapter Introduction</td><td rowspan="6">Run in CANNLab (<a href="../../../docs/CANNLab_env_experience_guide.md">CANNLab Tutorial Execution Guide</a>)</td><td>✅ Published</td></tr>
<tr><td>2. Baseline Inference Walkthrough</td><td>✅ Published</td></tr>
<tr><td>3. Profiling Analysis</td><td>✅ Published</td></tr>
<tr><td>4. Dense RMSNorm NPU Fusion Path Optimization Verification</td><td>✅ Published</td></tr>
<tr><td>5. W8A8 Quantized Model Inference and Profiling Analysis</td><td>✅ Published</td></tr>
<tr><td>6. Custom Quantized Matmul Operator Development and Model Integration</td><td>✅ Published</td></tr>
</table>
