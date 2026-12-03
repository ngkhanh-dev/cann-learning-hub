# LongCat-Next Single-Card Inference Practice

This tutorial uses Meituan's open-source native multimodal foundation model `LongCat-Next` as an example to demonstrate how to deploy a multimodal MoE model with ~151GB (BF16) full weights on a **single Atlas A3 NPU** using the `cann-recipes-infer` offline inference framework. Through **MoE / N-gram weight CPU offload**, it resolves the capacity mismatch between 151GB weights and 64GB HBM, completing baseline smoke testing, text generation, and multimodal tasks including image understanding, speech processing, and image generation. The main workflow follows standard `recipes` conventions: on the first run of Chapter 2, it automatically **clones the upstream `cann-recipes-infer` repository and applies the single-card inference patch** (the upstream repository ships with a multi-card implementation); thereafter, you inspect and edit YAML configurations under `models/longcat_next/config/` in the cloned repository, launch offline inference via `executor/scripts/infer.sh`, and read logs, outputs, and profiling artifacts from `res/` and `prof/`.

The tutorial includes:
- Notebooks: Step-by-step instructions covering environment preparation, inference repo cloning and patch application, YAML modification, `infer.sh` execution, request manifest authoring, and multimodal task exploration. Executable in CANNLab or a local Jupyter environment.
- SRC: Helper modules for the Notebooks (inference repo bootstrap, runtime YAML preparation, result directory resolution, request metric collection, Profiler artifact parsing, and unified dependency checking).

## About cann-recipes-infer

[cann-recipes-infer](https://gitcode.com/cann/cann-recipes-infer) is the CANN inference optimization recipe repository. Targeting representative models and acceleration algorithms for LLM and multimodal model inference, it provides CANN-based optimization examples to help developers rapidly complete NPU inference deployment and performance verification. The repository provides a unified inference execution framework under `executor/`, model-specific scripts and YAML configurations under `models/`, and base layers, quantization modules, and AscendC / PyPTO / TileLang operator examples under `module/` and `ops/`.

This course clones the repository at runtime (~300MB total, pinned to baseline commit `969160e`) and applies the course's single-card inference patch via `git am` (see [patches/README.md](./patches/README.md)). On top of the upstream LongCat-Next **multi-card TP** example, the patch adds a **single-card CPU offload** inference path along with accompanying YAML configurations and request manifests. Cloning and patching are idempotent (reusing an already-ready checkout and automatically recovering from anomalies) and are handled automatically by the Chapter 2 Notebook with no manual intervention; subsequent chapters and sessions reuse the same clone directly. After completing this course, you can explore the multi-card TP deployment of the LongCat series (`config/longcat_next_*_tp*.yaml`) and optimization practices for additional models inside the cloned repository.

## Hardware & Software Compatibility

| Item | Requirement |
| --- | --- |
| Supported Hardware | Atlas A3 training/inference series (single card, 64GB HBM) |
| CANN Version | ≥ 8.5.1 (tutorial verified on 8.5.1; 9.1.0 recommended for recipes) |
| Python | 3.12 (dedicated conda environment; see Environment Preparation below) |
| PyTorch | `torch==2.8.0`, `torch_npu==2.8.0.post4`, `torchaudio==2.8.0` |
| Host Memory | ≥ 64GB available (for weight mmap and CPU expert computation; ≥ 128GB recommended) |
| Disk Space | ≥ 160GB available in the weight download directory (~151GB weights) + ~300MB for the cloned inference repo (in the runtime directory, one-time) + several GB for result directories |
| Network | First run requires access to gitcode.com (cloning `cann-recipes-infer`) and ModelScope/HuggingFace (downloading weights); subsequent runs reuse local caches and work offline |

## Environment Preparation

Because LongCat-Next weights are large (151GB), the Notebook **automatically downloads them from a remote source** on first run (with resumable download support) and is not suited for shared online experience images; please run on a host with a local NPU and sufficient disk space. On the first run of Chapter 2, the upstream `cann-recipes-infer` repository is also cloned into the runtime directory (~300MB total) and patched for single-card inference; subsequent runs reuse the local clone and can execute offline. Complete setup steps:

1. Install the CANN software package and source its environment (`/usr/local/Ascend/ascend-toolkit/set_env.sh` or equivalent script).
2. Create an isolated conda environment and install dependencies (`torch_npu` must be installed manually from a gitcode release wheel, as it is not published on PyPI):

```bash
conda create -y -n cann-recipes-longcat python=3.12
conda activate cann-recipes-longcat
pip install <local path to torch_npu-2.8.0.post4-cp312-cp312-manylinux_2_28_aarch64.whl>
pip install -r tutorials/llm_inference/longcat_next/requirements.txt
```

3. Register a Jupyter kernel for this environment (otherwise the Notebook UI cannot select this Python environment):

   ```bash
   pip install ipykernel
   python -m ipykernel install --user --name cann-recipes-longcat \
       --display-name "Python 3 (cann-recipes-longcat)"
   ```

4. Obtain model weights (choose one):

   - **Automatic Download (Default)**: Leave everything unset. On the first run of Chapter 2, `meituan-longcat/LongCat-Next` (~151GB, taking ~25 minutes to 4 hours depending on bandwidth, with resumable download support—re-running after an interruption resumes from where it left off) is automatically downloaded from ModelScope. Download environment variables:

     | Variable | Default | Description |
     | --- | --- | --- |
     | `LONGCAT_NEXT_DOWNLOAD_BACKEND` | `modelscope` | Download source: `modelscope` or `hf` (Hugging Face, defaulting to the `hf-mirror.com` mirror; overridable via `HF_ENDPOINT`) |
     | `LONGCAT_NEXT_DOWNLOAD_DIR` | `~/.cache/modelscope` | Download cache directory; **the target disk must have ≥ 160GB free**, or an explicit error is raised before downloading |

     After the first successful resolution (via download or local path), the resolved path is cached in `Sources/model_inference_optimization/longcat_next/resolved_model_path.txt` inside the runtime directory and **automatically reused by subsequent chapters and sessions** without re-downloading. Delete this cache file (or the entire `Sources` runtime directory) to reset.

   - **Use Existing Local Weights**: Set the environment variable to skip downloading:

     ```bash
     export LONGCAT_NEXT_MODEL_PATH=/path/to/LongCat-Next
     ```

     The weight directory must contain `model.safetensors.index.json`, `assets/` (official demo assets), `image_decoder/`, and `cosy24k_vocoder/` (generation head weights).
5. Launch Jupyter, select the `Python 3 (cann-recipes-longcat)` kernel, and confirm an idle NPU:

   ```bash
   export ASCEND_RT_VISIBLE_DEVICES=0   # Select an idle, healthy card as needed
   jupyter notebook --no-browser
   ```

> **Note**:
> - Chapter 2 checks the unified Python dependencies for Chapters 1–6 against [`requirements.txt`](./requirements.txt) in this directory, installing only missing packages or replacing mismatched versions; Chapters 3–6 reuse this environment without reinstalling dependencies.
> - The Notebook runtime directory is `Sources/model_inference_optimization/longcat_next` under the repository root (created automatically) and stores the cloned inference repository (`cann-recipes-infer/`), runtime YAML files, and metrics. This directory is gitignored and can be deleted at any time to rerun from scratch (Chapter 2 will re-clone and re-apply the patch).

## Model Weights

- Model ID: `meituan-longcat/LongCat-Next` (MIT License, 15 safetensors shards, available on both ModelScope and HuggingFace).
- Acquisition: Automatically downloaded from ModelScope on the first run of Chapter 2 by default (151GB, resumable). If already downloaded or available locally, set `LONGCAT_NEXT_MODEL_PATH` to use it directly.
- Path Reuse: Once resolved, the path is cached in `resolved_model_path.txt` inside the runtime directory. Chapters 3–6 and subsequent sessions reuse it directly (printing "Reusing resolved model path") without re-downloading or performing online verification.
- Usage: Notebooks load the resolved weight directory directly without conversion and without writing to the weight directory.
- Demo Assets: The weight directory includes official `assets/` (`book.png`, `math1.wav`, `system_audio.wav`, `vc_zh3.wav`, etc.). During environment preparation, the Notebook automatically creates a symlink `requests/assets` pointing to it so multimodal requests can reference assets by relative paths.

## End-to-End Reproduction

Open and run the Notebooks in order. Each chapter's inference run includes ~2–3 minutes of weight loading, for a total runtime of ~20–30 minutes (**the first run of Chapter 2 additionally clones the inference repo (~300MB) and downloads the 151GB weights**, which takes ~25 minutes to 4 hours depending on bandwidth):

1. `01_chapter_intro.ipynb`
2. `02_baseline_inference.ipynb` (novel continuation 3-token smoke test, ~2 minutes)
3. `03_text_generation.ipynb` (128-token text generation, ~6 minutes)
4. `04_multimodal_tasks.ipynb` (image understanding / speech transcription / speech synthesis ~16 minutes + image generation ~8 minutes)

Every chapter launches inference in the same way: Chapter 2 performs one-time setup (cloning `cann-recipes-infer` into `Sources/model_inference_optimization/longcat_next/cann-recipes-infer/`, running `git checkout` on pinned commit `969160e`, and applying the single-card patch via `git am`). Thereafter, each chapter writes its course YAML into `models/longcat_next/config/` of the cloned repo (populating the current model path), then explicitly prints and executes it (passing the filename under `config/` to `--yaml` per upstream convention):

```bash
cd <runtime_dir>/cann-recipes-infer
bash executor/scripts/infer.sh --model longcat_next --yaml <runtime_yaml_filename>
```

Recipe logs and outputs are saved under `models/longcat_next/res/<date>/longcat_next_<yaml_name>/` in the cloned repository: `log_0.log` contains the log, and `results/<request_id>/` stores each request's `text.txt` / `image*.png` / `audio*.wav` along with structured `result.json` (generated token count, autoregressive latency, sampling parameters, etc.). When Profiling is enabled, artifacts are written to `prof/prefill` and `prof/decode` in the same directory.

## Code and Weights Overview

- The Notebooks and Notebook helper scripts for this lab reside in `src/inference_scripts/`: `recipe_workflow.py` (inference repo cloning & patch bootstrap, runtime YAML preparation, result directory resolution, request metric collection, and Profiler artifact parsing) and `environment_check.py` (unified dependency check).
- The inference framework comes from the runtime-cloned upstream `cann-recipes-infer` repository (pinned commit `969160e` + single-card patch, located at `Sources/model_inference_optimization/longcat_next/cann-recipes-infer/`, matching the upstream layout: `executor` (`core` / `model_loader` / `offline` / `utils` / `scripts`), `module`, `dataset`, and `models/`). Clone and patch status is recorded in `infer_repo_state.json` inside the runtime directory; deleting the entire runtime directory performs a full reset.
- The LongCat-Next model implementation resides under `models/longcat_next/models/` in the cloned repository: `modeling_longcat_next.py` (backbone + MLA + shortcut MoE + single-card CPU offload path provided by the patch), `model_infer.py` (multimodal request-manifest-driven entry point), and `components/` (vision/audio encoders, generation heads, `image_refiner`, `cosy24k` vocoder).
- Single-card configurations are provided by the patch under `models/longcat_next/config/`: `*_single_npu_offload_smoke.yaml` for the smoke-test baseline (3-token short version of the novel continuation request), `*_text_single_npu_offload.yaml` for text generation, `*_multimodal_single_npu_offload.yaml` for multimodal tasks, and `*_image_gen_single_npu_offload.yaml` for image generation; `*_tp*.yaml` in the same directory are upstream multi-card configurations.
- Official original model weights are used without conversion; inference only reads from the weight directory.

## Upstream Contribution: Single-Card Implementation Patch

The single-card CPU offload implementation in this tutorial is packaged as a patch (`patches/longcat-next-single-npu.patch`, based on upstream master `969160e`), which the course Notebooks automatically apply via `git am` on the cloned repository. This is also the standard way to distribute single-card support to the community: developers can clone the upstream repository, check out `969160e`, and run `git am` on the patch to run LongCat-Next single-card inference. See [patches/README.md](./patches/README.md) for application steps, environment configuration notes, and FAQs. Once merged upstream, this patch can be deprecated.

## License and Third-Party Notices

The code in this directory is licensed under Apache License 2.0; portions derived from LongCat-Next (MIT License) and HuggingFace are documented in [`Notice`](./Notice) and [`LICENSE.txt`](./LICENSE.txt).

## Notebooks

<table>
<tr><th>Notebook</th><th>Description</th></tr>
<tr><td>1. Chapter Introduction</td><td>Model architecture, single-card CPU offload principles, and course roadmap</td></tr>
<tr><td>2. Baseline Smoke Test</td><td>Environment and workspace setup (cloning cann-recipes-infer + single-card patch), YAML field walkthrough, infer.sh launch, and result inspection</td></tr>
<tr><td>3. Text Generation Walkthrough</td><td>Request manifest format, sampling parameters, and 128-token novel continuation</td></tr>
<tr><td>4. Multimodal Tasks</td><td>Image understanding, speech transcription, speech synthesis, and image generation</td></tr>
</table>
