# LongCat-Next Single-NPU Inference Patch Guide

This directory provides the upstream patch for the LongCat-Next single-NPU inference implementation. After applying it to the
[cann-recipes-infer](https://gitcode.com/cann/cann-recipes-infer) repository,
you can run single-NPU (CPU offload) inference in addition to the multi-NPU samples.

## 1. Patch Information

| Item | Value |
| --- | --- |
| File Location | `longcat-next-single-npu.patch` in this directory (`git format-patch` format, approx. 67KB) |
| Source | Exported from the `longcat-next-single-npu` branch of a local `cann-recipes-infer` clone, based on master commit `969160e` |
| Contents | 16 files (+875 / -108): core single-NPU CPU offload code (`modeling` / `model_infer` / `components`), 4 single-NPU YAMLs, 3 request manifests, and a single-NPU section in the README |

This patch is a point-in-time snapshot based on commit `969160e` of the `cann-recipes-infer` master branch. It is a single git commit containing the following changes:

- `models/longcat_next/models/modeling_longcat_next.py` — CPU offload paths for MoE expert weights and N-gram embeddings (`CPUExpertStore` / `CPUOffloadedEmbedding`), plus single-NPU configuration validation
- `models/longcat_next/models/model_infer.py` — Single-NPU entry point, request-manifest-driven execution logic, and user-friendly checkpoint directory error messages
- `models/longcat_next/models/components/*.py` ×6 — Component adaptations
- `models/longcat_next/config/*single_npu*.yaml` ×4 — Smoke / text / multimodal / image generation configurations
- `models/longcat_next/requests/{text,multimodal,image_gen}.json` — Bundled request manifests (multi-NPU YAMLs can also reuse `text.json`)
- `models/longcat_next/README.md` — Added the "Single-NPU Inference (CPU Offload)" section

## 2. Environment Requirements

| Item | Requirement |
| --- | --- |
| Hardware | Single Atlas A3 series NPU (64GB HBM); host RAM ≥ 64GB available (for weight mmap and CPU expert computation; ≥ 128GB recommended) |
| CANN | ≥ 8.5.1 |
| Python | 3.12, `torch==2.8.0`, `torch_npu==2.8.0.post4` |
| Model Weights | `meituan-longcat/LongCat-Next` (151GB BF16, including `assets/`, `image_decoder/`, `cosy24k_vocoder/`) |
| Python Dependencies | Install per `models/longcat_next/requirements.txt`; if using `datasets==3.6.0` with pinned `numpy==1.26.4`, also pin `pyarrow==25.0.1` (otherwise import fails with a numpy version conflict) |

## 3. Usage Steps

### 3.1 Apply the Patch

This patch was created on top of upstream master commit `969160e`. Applying it on this baseline is recommended (matching the automated workflow in the tutorial notebooks):

```bash
git clone https://gitcode.com/cann/cann-recipes-infer.git
cd cann-recipes-infer
git checkout 969160e                                  # Pin to baseline commit
git am <path-to-this-tutorial-repo>/tutorials/llm_inference/longcat_next/patches/longcat-next-single-npu.patch
```

After a successful apply, `git log -1` should show: `[feat] Add LongCat-Next single-NPU CPU offload inference sample`.

> `git am` applies cleanly on `969160e` and subsequent master commits; if conflicts occur on another baseline, run `git am --abort` first, then try
> `git apply --3way <path-to-this-tutorial-repo>/tutorials/llm_inference/longcat_next/patches/longcat-next-single-npu.patch` to resolve them manually.
>
> The tutorial notebook (Chapter 2) automatically performs the "full clone -> checkout `969160e` -> `git am`" workflow and reuses it idempotently, so manual execution of this section is not required.

### 3.2 Environment Setup (One-Time)

```bash
# CANN environment (if cann_path in set_env.sh is a placeholder, replace it with your local path first)
sed -i "s|your_cann_pkgs_path|/usr/local/Ascend/ascend-toolkit/latest|" executor/scripts/set_env.sh

# Python environment and visible NPU
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export ASCEND_RT_VISIBLE_DEVICES=0        # Select an idle NPU
```

### 3.3 Configure Weights and Assets

```bash
# 1) Update model_path in the YAML (required; single-NPU YAMLs default to placeholder /path/to/LongCat-Next)
sed -i "s|model_path: /path/to/LongCat-Next|model_path: /path/to/your/LongCat-Next|" \
    models/longcat_next/config/longcat_next_multimodal_single_npu_offload_smoke.yaml

# 2) Symlink multimodal assets (required for image understanding / speech tasks; official assets/ is included in the checkpoint directory)
ln -sfn /path/to/your/LongCat-Next/assets models/longcat_next/requests/assets
```

### 3.4 Run Inference

Pass the filename under `config/` to `--yaml` (absolute paths are not supported):

```bash
bash executor/scripts/infer.sh --model longcat_next --yaml longcat_next_multimodal_single_npu_offload_smoke.yaml
```

Quick reference for optional configurations:

| YAML | Purpose | Reference Runtime (Single Atlas A3) |
| --- | --- | --- |
| `..._offload_smoke.yaml` | Smoke baseline (3-token short run of `requests/text.json`) | ~30s generation (plus ~2–3 min weight loading) |
| `..._text_single_npu_offload.yaml` | Text generation (128 tokens) | ~5 min |
| `..._multimodal_single_npu_offload.yaml` | Image understanding / speech transcription / speech synthesis | ~16 min |
| `..._image_gen_single_npu_offload.yaml` | Image generation (16×16 visual tokens → 448×448 PNG) | ~8 min |

Outputs are saved under `models/longcat_next/res/<date>/longcat_next_<yaml_name>/`: `log_0.log` for logs, and `text.txt` / `image*.png` / `audio*.wav` / `result.json` under `results/<request_id>/`.

### 3.5 Revert the Patch

```bash
git reset --hard HEAD~1     # Remove the patch commit (requires a clean working tree)
```

## 4. Troubleshooting

| Symptom | Cause & Resolution |
| --- | --- |
| `RuntimeError: The path does not exist: .../your_cann_pkgs_path` | `cann_path` in `executor/scripts/set_env.sh` is still a placeholder; update it per Section 3.2 |
| `FileNotFoundError: Checkpoint directory does not exist: /path/to/LongCat-Next` | `model_config.model_path` in the YAML was not updated; modify it per Section 3.3 |
| `world_size=1 requires both enable_moe_cpu_offload and enable_ngram_cpu_offload` | Framework constraint: single-NPU mode requires both offload flags (151GB weights > 64GB HBM); both are enabled in the bundled single-NPU YAMLs |
| `YAML file not found: .../config/<absolute_path>` | `--yaml` only accepts a filename under `config/`, not an absolute path |
| Multi-NPU run fails with `aicpu exception` | Verify that the NPUs are not occupied by other jobs (common on shared machines); this patch was verified against upstream master to introduce no multi-NPU regressions |
