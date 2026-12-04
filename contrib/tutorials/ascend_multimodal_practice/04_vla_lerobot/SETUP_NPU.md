# Lab 4. Ascend NPU Training Setup

> This workflow adapts the official CANN [ACT training example](https://gitcode.com/cann/cann-recipes-embodied-intelligence/tree/master/manipulation/act/train) to train on **real SO-101 robot data** using a **CANNLab Ascend NPU**.

## 1. Workflow Scope

The official example trains and evaluates on simulated data and renders video with MuJoCo. This lab adapts the training stage for a real robot dataset.

| Stage | Official Example | Lab 4 |
|------|----------|---------------------|
| Data | aloha_sim simulation (14-dimensional, two arms) | **so101_block real robot data (6-dimensional, one arm)** |
| Training hardware | 8 Ascend NPUs | Ascend NPU (one device by default) |
| Evaluation | Online MuJoCo simulation (68% success rate) | Disabled because the real robot dataset has no simulator |
| Rendering | Video rendered with OSMesa | Uses existing MP4 recordings |

The real robot dataset has no corresponding MuJoCo environment for online success-rate evaluation or rendering. Compare action predictions offline in Notebook 04.04 after training, or deploy the policy to the real robot for evaluation.

## 2. Directory Structure

```
04_vla_lerobot/src/npu_support/
├── SETUP_NPU.md                          ← This file
├── patches/
│   └── lerobot_ascend_train_common.patch ← Official NPU patch from the CANN repository
├── configs/
│   ├── act_so101_smoke.yaml              ← Smoke test configuration (20 steps)
│   └── act_so101.yaml                    ← Full training configuration (5,000 steps)
├── scripts/
│   ├── setup_lerobot_npu.sh              ← Downloads LeRobot, applies the patch, and installs dependencies
│   └── run_train_npu.sh                  ← Training launcher
├── lerobot/                              ← LeRobot source downloaded during setup
├── .cache/                               ← Runtime cache, including ResNet18 weights
├── logs/                                 ← Training logs generated at runtime
└── ../ckpt/                              ← Checkpoints generated at runtime
```

## 3. Verified Setup and Training Workflow

### Prerequisites

1. A CANNLab cloud environment using image `cann_8.5.2-py3.11-A2-arm` and instance specification `1*NPU 910B3 16vCPUs 32GiB`.
2. The **`Python 3.11.4 (CANN)`** kernel, which normally includes torch and torch_npu.
3. The CANN environment loaded. The kernel usually handles this step:
   ```bash
   source /usr/local/Ascend/ascend-toolkit/set_env.sh
   ```

> 📌 The official example was validated with Python 3.10. The patch uses Python 3.10+ syntax and works with CANNLab's **Python 3.11.4 (CANN)** kernel.

### Step 1. Prepare the NPU Training Environment (5–10 Minutes)

From `04_vla_lerobot/`, run:

```bash
cd contrib/tutorials/ascend_multimodal_practice/04_vla_lerobot
bash src/npu_support/scripts/setup_lerobot_npu.sh
```

The setup script performs the following steps:
1. Downloads LeRobot source from the GitCode repository's **`lerobot-source` branch** (commit `58f70b6b`, about 3 MB).
   > The course mirrors the source on GitCode because GitHub access from CANNLab can be unreliable.
2. Applies the NPU patch to recognize Ascend devices and widen video timestamp tolerance.
3. Installs ACT training dependencies while retaining the existing torch and torch_npu versions.
4. Verifies that `torch` and `torch_npu` are available.

A successful setup prints a line beginning with `[SUCCESS]` and confirms the LeRobot Ascend NPU training environment is ready.

> If the script reports that `torch` or `torch_npu` is unavailable, verify the CANN image template and select the Python 3.11.4 (CANN) kernel. After confirming that the packages work, you can pass `--skip-torch-check`.

### Step 2. Cache the ResNet18 Weights

ACT uses a ResNet18 vision backbone and initially tries to download its 44.7 MB weights from `download.pytorch.org`. Observed download rates from CANNLab were 10–50 kB/s, so cache the weights before running training:

```bash
cd contrib/tutorials/ascend_multimodal_practice/04_vla_lerobot
mkdir -p src/npu_support/.cache/torch/hub/checkpoints/
curl -L -o src/npu_support/.cache/torch/hub/checkpoints/resnet18-f37072fd.pth \
  "https://download.pytorch.org/models/resnet18-f37072fd.pth"
ls -lh src/npu_support/.cache/torch/hub/checkpoints/resnet18-f37072fd.pth
```

> A direct download with `curl` can be faster than torch.hub. The course reports about 1–2 minutes for the 44.7 MB file using curl.
> If pytorch.org remains slow, use the mirror:
> ```bash
> curl -L -o src/npu_support/.cache/torch/hub/checkpoints/resnet18-f37072fd.pth \
>   "https://hub.gitmirror.com/https://download.pytorch.org/models/resnet18-f37072fd.pth"
> ```

### Step 3. Run the Smoke Test (20 Steps, About 2–3 Minutes)

```bash
bash src/npu_support/scripts/run_train_npu.sh act_so101_smoke
```

**Expected progress** (follow `tail -f src/npu_support/logs/train_act_so101_smoke_*.log`):

```
INFO ... Start offline training on a fixed dataset
Training:   5%|▌  | 1/20 ... loss:89.456       ← First recorded loss
Training:  50%|█████  | 10/20 ... loss:xx       ← Loss is decreasing
Training: 100%|██████████| 20/20 ... loss:10.2  ← Run complete
INFO ... Checkpoint policy after step 20
INFO ... End of training
```

**Observed loss trend**:
- step 1：loss ≈ 89.5
- step 17：loss ≈ 10.3
- Step 20: loss ≈ 10.2, down about 88%.

Training outputs are in `src/ckpt/act_so101_smoke_<timestamp>/`, including checkpoints.

> A passing smoke test verifies data loading, video decoding with PyAV, ResNet18 and ACT execution, the NPU forward and backward passes, and checkpoint saving.

### Step 4. Run Full Training (5,000 Steps, About 2–4 Hours)

```bash
bash src/npu_support/scripts/run_train_npu.sh act_so101
```

Training logs: `src/npu_support/logs/train_act_so101_*.log`. Follow with `tail -f`.
Training outputs: `src/ckpt/act_so101_<timestamp>/`, including checkpoints, final, and config.json.

> The launcher uses `nohup`, so a full training run continues after the terminal closes. Use `tail -f` to check progress.

### Step 5. Evaluate the Trained Policy Offline

Open `04.04_eval_practice.ipynb` after training and point it to the new checkpoint:

```python
model_paths = [
    "src/ckpt/act_so101_<timestamp>/checkpoints/last",   # Checkpoint from your run
    "src/pretrained_model",                              # Pretrained model supplied with the course
]
```

## 4. Settings in configs/*.yaml

The following CANNLab settings are included in the configuration files:

| Setting | Official Default | Lab Setting | Reason |
|--------|----------|--------|------|
| `video_backend` | `torchcodec` | **`pyav`** | torchcodec cannot load libtorchcodec in the NPU PyTorch environment. PyAV works. |
| `num_workers` | `4` | **`0`** | CANNLab's `/dev/shm` can be too small for multiple workers, causing a bus error. |
| `policy.device` | `cuda` | **`npu`** | The patch registers the Ascend device. |
| `policy.use_amp` | `true` | **`false`** | Disabling AMP improves stability in this NPU environment. |

## 5. Dataset

Section 04.02 downloads the real robot dataset used by this lab:

| Item | Value |
|----|-----|
| Dataset | `local/so101_block` |
| Path | `src/data_final/` (100 episodes, 449 MB, downloaded automatically from ModelScope) |
| Format | LeRobot v3 (Parquet and MP4) |
| Action dimension | 6 (one SO-101 arm) |
| Cameras | Front and wrist (640 × 360 at 30 fps, AV1 encoding) |

## 6. Notebook and Script Training Paths

Choose the Lab 4 training path that matches your environment:

| Path | Environment | How to Run |
|------|----------|--------|
| **A. Notebook training** (04.03 Cell[1]) | NVIDIA GPU or CPU workflow check | Run the pip-installed `lerobot-train` from the notebook. |
| **B. NPU script training** | **CANNLab Ascend NPU** | Use the scripts in `npu_support/scripts/` to download and patch the source. |

> In the LeRobot revision used by the course, `is_torch_device_available` recognizes cuda, mps, xpu, and cpu. Ascend training requires the patch in Path B. Cell[1] in 04.03 detects the device and directs you to the corresponding workflow.

## 7. Troubleshooting

| Issue | Cause | Resolution |
|------|------|------|
| `import torch_npu` fails | CANN environment inactive | Select a CANN template and activate the Python 3.11.4 (CANN) kernel. |
| `git fetch` from GitHub stalls | Unreliable GitHub access from CANNLab | The setup script downloads from GitCode in Step 1. |
| ResNet18 download stalls | Slow access to pytorch.org | Cache the weights with curl as in Step 2. |
| `Could not load libtorchcodec` | torchcodec is incompatible with this NPU environment | The Step 1 configuration uses `pyav`. |
| `DataLoader worker Bus error` | Insufficient shared memory in `/dev/shm` | Use the provided `num_workers: 0` setting. |
| `KeyError: 'observation.images.front'` | stats.json lacks image feature statistics | Use the updated dataset on ModelScope, which includes these statistics. |
| `query timestamps violate the tolerance` | Microsecond timestamp discrepancies in real robot recordings | Apply the Step 1 patch, which increases the torchvision tolerance. |
| AV1 decoding error | Codec compatibility | PyAV can decode AV1. If the error persists, convert the videos to H.264 as shown below. |
| wandb warning | wandb version mismatch | The configuration sets `enable: false`, so training can proceed without a wandb login. |

**Fallback: convert videos to H.264 if PyAV fails to decode AV1**:
```bash
for f in src/data_final/videos/*/chunk-*/*.mp4; do
  ffmpeg -y -i "$f" -c:v libx264 -preset fast -crf 23 "$f.tmp.mp4" && mv "$f.tmp.mp4" "$f"
done
```

## 8. References

- Official CANN example: https://gitcode.com/cann/cann-recipes-embodied-intelligence/tree/master/manipulation/act/train
- Official validation: ACT on aloha_sim, 8 devices, 100,000 steps, 68% simulated success rate.
- The patch registers the `npu` device in LeRobot's `utils.py`, inserts `transfer_to_npu` in `lerobot_train.py`, and widens video timestamp tolerance in `video_utils.py`.
