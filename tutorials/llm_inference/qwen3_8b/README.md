# Qwen3-8B Inference Optimization Practice
Using `Qwen3-8B` as an example, this tutorial demonstrates how to use the `cann-recipes-infer` offline inference framework on Ascend NPUs to perform baseline inference and profiling analysis, verify the performance gains of the Dense RMSNorm NPU fusion path, export and run W8A8 quantized models via the AMCT toolkit, and develop and integrate a custom quantized matmul operator. It further compares three execution modes—Eager, GE Graph, and NPU Graph EX—and verifies the performance gains of prefetching same-layer `o_proj` weights during Fused Attention in GE Graph mode. The main workflow follows standard recipes usage: inspect and modify YAML configurations under `models/qwen/config/`, launch offline inference via `executor/scripts/infer.sh`, and retrieve logs and performance artifacts from the `res/` and `prof/` directories.

The tutorial includes the following components:
- Notebooks: Cover environment setup, YAML modification, `infer.sh` execution, profiling analysis, A/B verification of the Dense RMSNorm NPU fusion path, graph execution mode comparison, and `o_proj` weight prefetching verification in GE Graph mode. They can be run in CANNLab or a local Jupyter environment.
- SRC: Contains the recipes inference entrypoints, Qwen3-8B model adaptation code, NPU adaptation helper functions, post-processing utilities, and sample prompts used in the tutorial.

## About cann-recipes-infer

[cann-recipes-infer](https://gitcode.com/cann/cann-recipes-infer) is the CANN inference optimization examples repository. Targeting representative models and acceleration algorithms in LLM and multimodal model inference workloads, it provides CANN-based optimization examples to help developers rapidly complete NPU inference deployment and performance verification. The repository covers a wide range of model examples including Qwen, DeepSeek, Kimi, LongCat, Hunyuan, SANA-Video, Wan, GPT-OSS, and HSTU, spanning text foundation models as well as image, video, and recommendation inference practices.

The repository provides a unified inference execution framework under `executor/` (covering offline inference entrypoints, online inference serving, model loading, configuration parsing, scheduling/execution, and common utilities), model-specific scripts and YAML configurations under `models/`, and foundational layers, quantization modules, and operator examples (Ascend C, PyPTO, TileLang, etc.) under `module/` and `ops/`. Model examples address common Ascend NPU inference optimizations, including fused operators, graph mode compilation, Packed Sequence, Paged Attention, parallelism strategies (TP/EP/DP/CP), multi-stream parallelism, KV Cache management, W8A8/W8A8C8/mixed quantization, and MTP speculative decoding in selected models.

This course adopts the recipes workflow and the code subset required for single-NPU BF16 inference of Qwen3-8B, preserving the YAML configuration workflow, `executor/scripts/infer.sh` launch mechanism, offline inference, profiling, Dense RMSNorm NPU fusion, graph mode comparison, and `o_proj` weight prefetching verification pipeline. After completing this course, you can explore the full `cann-recipes-infer` repository for additional models and more advanced deployment optimization practices.

## Hardware and Software Requirements

| Item | Requirement |
| --- | --- |
| Supported Hardware | Atlas A2 Training/Inference Series, Atlas A3 Training/Inference Series; single 64GB HBM NPU recommended |
| CANN Version | 9.0.0 |
| Python | 3.11 (project compatible with `>=3.10`) |
| PyTorch | `torch==2.8.0+cpu`, `torch_npu==2.8.0.post4` |
| Disk Space | At least 40GB |

## Online Experience Environment

This tutorial supports the following online experience environment:

| Environment | Image Template / Version | Python Kernel | Notes |
| --- | --- | --- | --- |
| CANNLab Cloud Dev Environment | cann_9.0.0_py3.11-A2-arm, cann_9.0.0_py3.11-A3-arm | Python 3.11.4 | Refer to the [CANNLab Environment Experience Guide](../../../docs/CANNLab_env_experience_guide.md) to create an environment and run the Notebooks |

> **Note:**
> - CANN must be pre-installed and activated in the environment. Chapter 2 checks the unified Python dependencies for Chapters 1–8 against [`requirements.txt`](./requirements.txt) in this directory, installing only missing packages or replacing mismatched versions. Chapters 3–8 only verify and reuse that environment without installing dependencies.
> - Before running locally, execute `/usr/local/Ascend/ascend-toolkit/set_env.sh` or an equivalent CANN environment setup script.
> - `Qwen3-8B` BF16 weights are approximately 16GB. The tutorial disables thinking mode by default and uses short outputs to reduce resource pressure in online environments.
> - Model weights use `Qwen/Qwen3-8B`. On the first run, weights are downloaded and cached via ModelScope; if local weights are already prepared, set `QWEN3_8B_MODEL_PATH=/path/to/Qwen3-8B`.

## Model Weights

- Model ID: `Qwen/Qwen3-8B`.
- Download Channel: Notebooks use ModelScope by default.
- Local Weights: If a local model directory is ready, set `QWEN3_8B_MODEL_PATH=/path/to/Qwen3-8B` to load weights directly from disk.
- Download Timing: Weight download begins when running the baseline inference cell in `02_baseline_inference.ipynb` for the first time; existing cached or local weights are loaded directly.
- Troubleshooting: If the network is unstable during download, re-run the current cell; already cached files will be reused.

## End-to-End Reproduction

Open and run the notebooks in order in your Jupyter environment. Chapter 6 contains operator implementation exercises to be completed by the learner; complete the corresponding exercise code before running "Run All":

1. `01_chapter_intro.ipynb`
2. `02_baseline_inference.ipynb`
3. `03_profiling_analysis.ipynb`
4. `04_npu_optimization.ipynb`
5. `05_quantization_qwen3_8b.ipynb`
6. `06_custom_matmul_operator_development_and_integration_with_qwen3_8b.ipynb`
7. `07_npu_graph_optimization.ipynb`
8. `08_ge_o_proj_prefetch.ipynb`

Executing the baseline inference cell in `02_baseline_inference.ipynb` for the first time downloads and caches the `Qwen/Qwen3-8B` weights; if `QWEN3_8B_MODEL_PATH` is set, the local weight directory is used directly.

The environment setup cell in Chapter 2 locates the repository directory, creates the `Sources/model_inference_optimization/qwen3_8b` working directory, sources the CANN environment, and checks unified dependencies against the shared `requirements.txt`. If all packages match the pinned versions, `pip install` is skipped entirely; otherwise, pip installs only missing packages or replaces mismatched versions. Chapters 3–8 perform no installations. For manual runs, edit the YAML files under `src/inference_scripts/recipe_qwen3_8b/models/qwen/config/`; in the notebooks, the corresponding YAML is copied to `Sources/.../recipe_yaml/` with only the active model path filled in. Launching inference explicitly prints and executes:

```bash
cd src/inference_scripts/recipe_qwen3_8b
bash executor/scripts/infer.sh --model qwen --mode offline --yaml <yaml>
```

Recipes logs are saved in `src/inference_scripts/recipe_qwen3_8b/models/qwen/res/<date>/<case_name>/`, and course metrics are simultaneously written to `Sources/model_inference_optimization/qwen3_8b/run_outputs/`.

Chapter 3 enables `model_config.enable_profiler=true` in the YAML. After execution, inspect `prof/` under the recipes result directory to examine `kernel_details`, trace, `op_statistic`, or `op_summary` artifacts, and select the optimization target for Chapter 4 based on actual operator latency.

Chapter 5 uses the AMCT toolkit to export BF16 weights into W8A8 INT8 quantized weights, then runs quantized model inference and profiling analysis using the quantization YAML configuration (`qwen3_8b_a8w8_1tp.yaml`) to pinpoint the most time-consuming quantized matmul operator. Based on the operator specifications summarized from Chapter 5 profiling, Chapter 6 develops a custom quantized matmul operator `QmmCustom` using Ascend C, compiles it, and integrates it into the Qwen3-8B quantized model to verify both functionality and performance.

Chapter 7 compares three execution modes—`eager`, `ge_graph`, and `npugraph_ex`—under identical model, input, output length, and fusion settings. Both graph modes compile only the decode phase while prefill remains in Eager mode, and the first warm-up triggers compilation; therefore, formal inference throughput, decode latency, and first-round end-to-end latency are observed together. After dual confirmation from YAML records and compilation logs that graph mode took effect, recommendations for choosing a graph backend are provided. Chapter 8 fixes GE Graph mode with NPU RMSNorm and Add+RMSNorm fusion enabled, and compares three `self_attn.o_proj` weight prefetching configurations: disabled, 16 MiB, and 32 MiB. Prefetching is submitted before the Fused Attention call with the V-side Scatter return value as a dependency, executing in parallel with Fused Attention to preload `o_proj` weights into L2 cache; Profiler PipeUtilization and L2Cache metrics are then used to verify the mechanism's effectiveness.

Before running in a local terminal, set up CANN and specify the visible NPU:

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export ASCEND_RT_VISIBLE_DEVICES=0
```

To use local weights:

```bash
export QWEN3_8B_MODEL_PATH=/path/to/Qwen3-8B
```

## Code and Weights Description

- The notebooks, inference scripts, and Qwen3 NPU adaptation helper code for this practice are located in `src/` within this directory.
- The recipes inference framework subset is located in `src/inference_scripts/recipe_qwen3_8b/`, retaining the executor, model loader, Qwen model files, and common linear layer code required for single-NPU offline inference of Qwen3-8B.
- Recipes YAML files are located in `src/inference_scripts/recipe_qwen3_8b/models/qwen/config/`: `qwen3_8b_1tp.yaml` for Baseline, `qwen3_8b_1tp_profile.yaml` for Profiling, `qwen3_8b_1tp_add_rmsnorm.yaml` for Dense RMSNorm NPU fusion verification, `qwen3_8b_1tp_ge_graph.yaml` and `qwen3_8b_1tp_npugraph_ex.yaml` for Chapter 7 graph mode comparison, and `qwen3_8b_1tp_ge_graph_fused.yaml`, `qwen3_8b_1tp_ge_graph_fused_o_proj_prefetch_16m.yaml`, and `qwen3_8b_1tp_ge_graph_fused_o_proj_prefetch_32m.yaml` for Chapter 8 `o_proj` weight prefetching verification.
- The Qwen dense model implementation is in `src/inference_scripts/recipe_qwen3_8b/models/qwen/models/modeling_qwen.py`, adapted from the Qwen2/Qwen3 dense architecture for NPU inference; Chapter 8 integrates `self_attn.o_proj` weight prefetching into this file before the Fused Attention call, dependent on the V-side Scatter output.
- The Qwen3 NPU norm accuracy check is in `src/qwen3_npu_adaptation.py`; Chapter 4 A/B testing toggles only whether `torch_npu.npu_rms_norm` and `torch_npu.npu_add_rms_norm` fusion are enabled in the recipes Qwen3-8B path.
- Model weights use `Qwen/Qwen3-8B`; on the first run they are fetched via the default download channel, or specified via `QWEN3_8B_MODEL_PATH` if local weights are available.

## Notebooks

<table>
<tr><th>Notebook</th><th>Online Experience</th><th>Status</th></tr>
<tr><td>1. Chapter Introduction</td><td rowspan="8">Run in CANNLab (<a href="../../../docs/CANNLab_env_experience_guide.md">CANNLab Environment Experience Guide</a>)</td><td>✅ Published</td></tr>
<tr><td>2. Baseline Inference</td><td>✅ Published</td></tr>
<tr><td>3. Profiling Analysis</td><td>✅ Published</td></tr>
<tr><td>4. Dense RMSNorm NPU Fusion Path Optimization Verification</td><td>✅ Published</td></tr>
<tr><td>5. Quantizing the Qwen3-8B Model</td><td>✅ Published</td></tr>
<tr><td>6. Custom Quantized A8W8 Matmul Operator Development and Integration with Qwen3-8B</td><td>✅ Published</td></tr>
<tr><td>7. Graph Mode Optimization: GE Graph vs. NPU Graph EX A/B Verification</td><td>✅ Published</td></tr>
<tr><td>8. GE Graph: Prefetching Same-Layer o_proj Weights During Fused Attention</td><td>✅ Published</td></tr>
</table>
