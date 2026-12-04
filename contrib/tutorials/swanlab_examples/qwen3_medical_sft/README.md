# Full-Parameter Qwen3 Fine-Tuning for Medical Question Answering and NPU Inference

Following the [SwanLab Qwen3 medical fine-tuning tutorial](https://docs.swanlab.cn/course/llm_train_course/03-sft/4.qwen3-medical-finetune/), fine-tune all parameters of Qwen3-1.7B on an Ascend NPU for medical question answering. Load the resulting weights into Ascend's [cann-recipes-infer framework](https://gitcode.com/cann/cann-recipes-infer) and verify inference on the NPU.

See `qwen3_medical_sft.ipynb` for code and step-by-step instructions. This README covers the environment and files.

## Verified Configuration

| Item | Value |
| --- | --- |
| NPU count | One Ascend Atlas A3 device (910C processor, 64 GB HBM) |
| Base model | Qwen3-1.7B |
| Training precision | BF16 |
| Dataset size | 2,407 samples: 2,166 training and 241 validation, split 9:1 |
| max_length | 2048 |
| Training steps | `max_steps=680` (approximately 5 epochs at most) with `EarlyStoppingCallback`. The run converged near 650 steps. |
| Batch size and gradient accumulation | `per_device_train_batch_size=2` and `gradient_accumulation_steps=8` |
| Inference latency (`cann-recipes-infer`, consistent across two independent runs) | Prefill 27.95 ms; mean decode 5.18 ms |

The recorded run used the configuration above. Lower-memory devices need separate verification. The notebook provides `per_device_train_batch_size` and `gradient_accumulation_steps` for tuning batch size and testing memory-saving settings.

## Prerequisites

| Component | Requirement |
| --- | --- |
| Hardware | Ascend Atlas A2 or A3 hardware supported by `cann-recipes-infer` |
| CANN | 9.0.0 |
| PyTorch / torch_npu | PyTorch 2.7.1 / torch_npu 2.7.1.post4 |
| Python | 3.11 |
| Model weights | The framework authors verified Qwen3-8B and Qwen2.5-7B-Instruct. This lab uses the Qwen3-8B configuration template to load Qwen3-1.7B through the unified executor. |

### Install Tutorial Dependencies

After setting up CANN, PyTorch, and torch_npu, install these Python packages:

```bash
pip install modelscope transformers==5.14.1 accelerate swanlab --break-system-packages
pip install torchaudio==2.7.1 --index-url https://download.pytorch.org/whl/cpu
```

### Configure the SwanLab API Key

Register on the [SwanLab website](https://swanlab.cn/) and sign in from the terminal:

```bash
swanlab login
```

When prompted, paste the API key from User Settings → API Key on the SwanLab website.

### Open the Notebook

```bash
jupyter notebook qwen3_medical_sft.ipynb
```

## Files

| File | Purpose |
| --- | --- |
| `README.md` | Environment and file overview |
| `qwen3_medical_sft.ipynb` | Complete workflow: download data, load the model and construct supervision labels, run full-parameter BF16 SFT, verify native Transformers inference, and deploy through the cann-recipes-infer unified executor |
| `qwen3_medical_sft.yaml` | Official single-device Qwen3-8B template from `cann-recipes-infer`, used as the starting point for custom weights |
| `prepare_config.py` | Writes the trained checkpoint path to `model_path` in the runtime YAML |
| `run_cann_infer.sh` | Launches the unified executor from the `models/qwen` working directory |
| `validation.md` | Verified hardware and software, full-notebook measurements, and fixes for problems encountered. The notebook includes SwanLab training records and cann-recipes-infer performance data. |

The deployment also reads or updates these files in the separate `cann-recipes-infer` repository:

| Path Relative to the cann-recipes-infer Root | Purpose |
| --- | --- |
| `executor/scripts/set_env.sh` | Configures the environment. Set `cann_path` to the actual CANN installation. |
| `executor/scripts/infer.sh` | Unified executor entry point for loading the model and running inference |
| `models/qwen/config/qwen3_8b_1tp.yaml` | Official single-device Qwen3-8B inference template |
| `dataset/default_prompt.json` | Default prompts for offline inference. Substitute domain questions temporarily for this evaluation. |