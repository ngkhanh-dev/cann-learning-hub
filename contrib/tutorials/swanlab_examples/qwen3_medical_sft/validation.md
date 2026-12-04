# Validation

## 1. Verified Environment

| Component | Observed Configuration |
| --- | --- |
| Hardware | One Ascend Atlas A3 device (910C, 64 GB HBM) |
| CANN | 9.0.0 |
| torch_npu | 2.7.1.post4 |
| PyTorch | 2.7.1 |
| transformers | 5.14.1 |
| Python | 3.11 |
| modelscope | 1.22.0, installed in the test environment without a hard pin |
| swanlab | 0.9.0 |

## 2. Full-Notebook Validation Results

A complete run of `qwen3_medical_sft.ipynb` produced these results:

| Stage | Metric | Measured Value |
| --- | --- | --- |
| Data | Total samples | 2,407 (2,166 training and 241 validation, split 9:1) |
| Training | Training steps | ≤680 steps (about 5 epochs) with `max_steps=680` and `EarlyStoppingCallback`. The run converged near 650 steps. |
| Training | train/loss at first logging step (approx.) | 1.93 |
| Training | train/loss at completion (approx.) | 1.07 |
| Training | eval/loss at completion (approx.) | 1.16 |
| Native Transformers inference | Output format | Included `<think>...</think>` and a final answer |

> The training values are approximate readings from the SwanLab `eval/loss` and `train/loss` plots in the notebook.

## 3. Troubleshooting During Validation

| Issue | Symptom | Resolution |
| --- | --- | --- |
| ModelScope dataset download method | `snapshot_download` returned 404 | Fetch the dataset with `git clone`. |
| Placeholder `cann_path` in `set_env.sh` | The unified executor could not locate `setenv.bash` | Set the actual CANN installation path. |
| Checkpoint missing `lm_head.weight` | Inference produced repeated garbled characters | Restore `lm_head.weight` from `embed_tokens` weights as shown in Section 5.3 of `qwen3_medical_sft.ipynb`. |
| `model_name` differs from the checkpoint size | `qwen3_medical_sft.yaml` specifies `qwen3_8b` for 1.7B weights | The tested framework supplied fixed identifiers `qwen3_8b` and `qwen25_7b_instruct`. The run successfully loaded and used the 1.7B checkpoint with the original identifier. |
| Model load hangs with `trust_remote_code=True` | In notebook Section 2, Qwen3-1.7B loading stalled. `npu-smi info` showed unchanged HBM use and `top` showed near-zero CPU usage. A pending network request was suspected. | Set `os.environ["HF_HUB_OFFLINE"] = "1"` and `os.environ["TRANSFORMERS_OFFLINE"] = "1"` before loading locally cached model code. The problem depends on connectivity to huggingface.co. |
| `cann-recipes-infer/models/qwen/requirements.txt` pins `torch==2.8.0` | `pip install -r requirements.txt` replaced the preinstalled `torch 2.7.1+cpu`; `import torch_npu` then failed with an `undefined symbol` ABI error | After installing dependencies, verify imports with `python3 -c "import torch, torch_npu"` and confirm versions `2.7.1+cpu` and `2.7.1.post4`. If torch was replaced, remove the added version with `pip uninstall torch -y` and restore the image's preinstalled `torch 2.7.1+cpu`. |
| `torch_npu._C._get_cann_version` reads non-UTF-8 content | After `source set_env.sh` sets `ASCEND_HOME_PATH`, `import torch_npu` raises `UnicodeDecodeError: 'utf-8' codec can't decode byte ...` and `RuntimeError: Failed to load the backend extension: torch_npu` | In the tested environment, the version lookup only supplied a compatibility notice. The workaround wrapped the call in `get_cann_version` in `torch_npu/npu/utils.py` with `try/except UnicodeDecodeError` and returned an empty string on failure. Editing the installed file typically requires administrator access. |
| `cann_path` serves two incompatible roles in `set_env.sh` | `source $cann_path/bin/setenv.bash` may require the `aarch64-linux` subdirectory, since some installations contain a dangling link at `cann-9.0.0/bin/setenv.bash`. By contrast, `ASCEND_HOME_PATH` should point to the parent containing `runtime` and `compiler`. Assigning both to the same path caused `_cann_package_check` to report a missing `ASCEND_RUNTIME_PATH` directory. | Remove `export ASCEND_HOME_PATH=$cann_path` after the `source` line so the value inferred by `setenv.bash` takes effect. |

> The last three issues occurred during one environment setup on cloud Ascend Atlas A3 with image `cann_9.0.0-py3.11-A3-arm`. They depend on the CANN directory layout and the Python and torch versions shipped with the image.
