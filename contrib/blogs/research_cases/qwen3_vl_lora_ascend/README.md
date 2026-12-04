# Qwen3-VL-2B LoRA Fine-Tuning on a Single Ascend NPU in About 53 Minutes: From Training to Visual Grounding Evaluation

> **Author**: Minglang Qiao (School of Electronic and Information Engineering, Beihang University)
>
> **Contributor**: Xinghao Chen (School of Electronic and Information Engineering, Beihang University)
>
> **Affiliation**: MC2 Laboratory, Beihang University
>
> **Contact**: minglangqiao@buaa.edu.cn
>
> **Published**: October 2026
>
> **Keywords**: CANN / Model Training / LoRA Fine-Tuning

## 1. Overview

To check quickly whether Qwen can be fine-tuned for a task, I start with a small model and one training objective. I verify the workflow through training, saving the weights, and inference before scaling up the model and dataset.

This case study documents a completed fine-tuning run for Qwen3-VL-2B-Instruct. The task is visual grounding. Given an image and a question, the model outputs `<find>...</find>` and a normalized bounding box, `<bbox>[x1, y1, x2, y2]</bbox>`. Training uses a single Ascend NPU and applies LoRA only to layer L08 of the language model, with the vision encoder and alignment module frozen.

For example, when asked whether a bird in an image has specific eye and breast characteristics, the model should identify the corresponding head and breast regions. This lets us check whether the answer is grounded in the appropriate part of the image. Similar requirements arise in visual question answering and image content moderation. This example evaluates whether the model can generate a short description of the visual evidence and the region coordinates. It checks format compliance and bounding-box placement separately.

Training completed 1 epoch and 188 optimizer steps. The trainer recorded 3,193.8474 seconds, approximately **53 minutes and 14 seconds**, including the final loss evaluation. The run exited successfully and saved `checkpoint-188`. The weights were then merged, and a generative grounding evaluation was run on 6,000 samples.

## 2. Environment Setup

### 2.1 Configuration for This Run

| Item | Configuration |
|---|---|
| Model | Qwen3-VL-2B-Instruct |
| Device | Training used a single Ascend NPU. The training queue assigned physical card 4. The supplementary device screenshot identifies the model as 910B3. |
| Server NPU configuration | The supplementary screenshot shows 8 Ascend 910B3 cards, each with 65,536 MB of rated HBM. |
| npu-smi / Version | The supplementary device screenshots report 25.5.1. |
| Host architecture | aarch64 |
| Python | 3.10 |
| Training framework | ms-swift 4.3.0.dev0, installed from local source |
| CANN | The loaded path reported in the log is cann-9.0.0-beta.2. |
| Precision | bfloat16 |
| Fine-tuning | LoRA on layer L08 only, rank=8, alpha=32, dropout=0.05 |
| Trainable parameters | Approximately 311,300, or 0.0146% of all parameters |
| Attention | flash_attn with padding_free enabled |
| Sequence processing | max_length=2048 with packing enabled |
| Device memory | The training log reports memory(GiB) of 42.08. |

Training used a single NPU. The device specifications come from supplementary screenshots, and resource usage comes from the training logs. When moving to another environment, first check that PyTorch, torch_npu, and CANN are compatible with the model implementation.

### 2.2 Check the Environment Before Training

Run these commands in an environment with compatible dependency versions installed.

```bash
npu-smi info
python --version
python -m pip show torch torch-npu transformers ms-swift deepspeed
command -v swift
python -c 'import torch, torch_npu; print(torch.__version__); print(torch_npu.__version__); print(torch.npu.is_available())'
```

### 2.3 Prepare the Model and Data

Download the model from the [official Qwen3-VL-2B-Instruct model page](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct). Check that the configuration, tokenizer, processor, and weight shards are all present.

The dataset uses JSONL with one image–text conversation per line. The following example shows the structure of an actual training sample with a portable example image path. The assistant message serves as the training target.

```json
{
  "messages": [
    {
      "role": "system",
      "content": "You are a precise vision assistant. You MUST use <find>...</find> for reasoning and <bbox>...</bbox> for coordinates. All coordinates MUST be normalized to [0,1]."
    },
    {
      "role": "user",
      "content": "<image>Question: Does the bird in the picture have white eye and buff breast?\nIdentify the visual evidence and answer in this format:\n<find>...</find><bbox>[x1, y1, x2, y2]</bbox>"
    },
    {
      "role": "assistant",
      "content": "<find>Target: bird's eye and breast. Region: bird's head and chest. Why: white eye and buff breast visible.</find>\n<bbox>[0.3000, 0.1000, 0.5500, 0.6000]</bbox>"
    }
  ],
  "images": ["./images/bird.jpg"]
}
```

Serialize this object on a single line when saving it. Before training, check the image paths and coordinate format. Use the same prompts and coordinate convention for both training and evaluation.

**The raw sample count, the sample count after length filtering, and the sequence count after packing are distinct.** This run recorded the following counts.

| Dataset | Raw samples | After length filtering | Packed sequences |
|---|---:|---:|---:|
| Training set | 21,000 | 17,077 | 6,011 |
| Loss evaluation set | 6,000 | 5,933 | 1,879 |

With `truncation_strategy=delete`, length filtering retained 17,077 of 21,000 raw training samples. Packing grouped them into 6,011 sequences, reported in the log as `size=6011`. The later generative grounding evaluation used 6,000 validation samples.

## 3. Launch Training

### 3.1 Training Parameters

The command below reconstructs the main training parameters from the logs and uses example paths for the model, data, and output. Configure the environment first, then substitute the paths to your local model and datasets. All relative paths are resolved from the working directory. Set the device ID with `ASCEND_RT_VISIBLE_DEVICES`. The example defaults to visible device 0, and the recorded run used physical card 4.

```bash
#!/usr/bin/env bash
set -euo pipefail

export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0}"
export NPROC_PER_NODE=1
export MASTER_PORT=34008
export HCCL_SOCKET_IF_PORT=0

MODEL_DIR=./models/Qwen3-VL-2B-Instruct
TRAIN_DATA=./qwen/training.jsonl
LOSS_DATA=./qwen/loss.jsonl
OUT_DIR=./outputs/qwen3vl2b_l08_r8
mkdir -p "$OUT_DIR"

swift sft \
  --model "$MODEL_DIR" \
  --model_type qwen3_vl \
  --template qwen3_vl \
  --dataset "$TRAIN_DATA" \
  --val_dataset "$LOSS_DATA" \
  --split_dataset_ratio 0 \
  --tuner_type lora \
  --torch_dtype bfloat16 \
  --target_regex '.*language_model\.layers\.8\..*(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$' \
  --lora_rank 8 --lora_alpha 32 --lora_dropout 0.05 \
  --freeze_vit true --freeze_aligner true \
  --num_train_epochs 1 \
  --learning_rate 1e-4 --lr_scheduler_type cosine --warmup_ratio 0.05 \
  --per_device_train_batch_size 2 \
  --per_device_eval_batch_size 2 \
  --gradient_accumulation_steps 16 \
  --max_length 2048 --truncation_strategy delete \
  --attn_impl flash_attn --padding_free true --packing true \
  --gradient_checkpointing true --vit_gradient_checkpointing false \
  --deepspeed zero2 \
  --eval_steps 500 --save_steps 500 --save_total_limit 2 \
  --logging_steps 5 \
  --dataset_num_proc 32 --packing_num_proc 16 --dataloader_num_workers 4 \
  --load_from_cache_file true --create_checkpoint_symlink true \
  --output_dir "$OUT_DIR" \
  2>&1 | tee "$OUT_DIR/train.log"
```

The effective batch size is `2 × 16 × 1 = 32` packed sequences. Each sequence can contain multiple original examples. The 6,011 packed sequences correspond to approximately 188 optimizer steps, consistent with the step count of the final checkpoint.

This run targeted layer L08. For a new task, use validation results to choose the target layers or evaluate LoRA across all layers.

### 3.2 Why This Configuration Suits an Initial Run

The 2B model and single-layer LoRA keep the number of trainable parameters small, making this configuration suitable for an initial check of the data and training pipeline. Freezing the vision components can reduce training overhead, while packing reduces padding overhead for short samples. When estimating device memory, account for the base model, visual tokens, and activations at the intended input size.

Run a few steps to verify the loss, gradients, and data loading before running a full epoch. Keep `pipefail` enabled so that the pipeline reports a failed training command even when `tee` is used to save logs.

### 3.3 What to Adjust First for a New Dataset

The table summarizes the parameters to review when adapting this configuration to another task. Change one group of parameters at a time and keep the validation set fixed so that you can attribute any observed changes.

| Parameter | Value in this run | Purpose and tuning guidance |
|---|---|---|
| `max_length` / `truncation_strategy` | `2048` / `delete` | Inspect the distribution of encoded lengths and the filtering rate. If many samples are removed, check visual token counts and text lengths, then adjust the limit based on the distribution. |
| Per-device batch size / gradient accumulation | `2` / `16` | Reduce the per-device batch size when device memory is limited. Increasing gradient accumulation can keep the effective batch size approximately constant, although it generally affects runtime. |
| `learning_rate` / `warmup_ratio` | `1e-4` / `0.05` | Check loss and gradients for anomalies. If fluctuations persist, check the data and try reducing the learning rate. |
| `target_regex` / `lora_rank` | L08 / `8` | Verify that the target modules match and that the trainable parameter count is as expected. Once training is stable, evaluate the need for broader coverage or a higher rank using the same validation protocol. |
| `packing` / `padding_free` | Both `true` | These options reduce padding overhead for short samples and require a compatible attention implementation. Check them together when changing the configuration. See Section 5.2 for the related error. |

I check the dataset and length filtering first, then determine the batch size the device can support. Next, I assess the learning rate and training stability before deciding whether to expand LoRA coverage. A 2B model with single-layer LoRA provides a quick starting point. The generated outputs determine whether it meets the task requirements.

## 4. Training Logs and Evaluation

### 4.1 Evidence of Training Completion

The following excerpt shows key training log fields with shortened paths.

```text
step 1/188:   loss=2.96618772, token_acc=0.55160350
step 185/188: loss=0.53073454, token_acc=0.84714842

eval_loss=0.54720300
eval_token_acc=0.84776430
epoch=1.0, global_step/max_steps=188/188

[INFO:swift] Saving model checkpoint to .../checkpoint-188
train_runtime=3193.8474
train_loss=0.97730037
memory(GiB)=42.08
[queue] END ... returncode=0
```

The final logged training loss was `0.5307`, and the mean training loss was `0.9773`. The configured save interval was 500 steps, and the run completed after 188 steps. Evaluation and checkpoint saving ran at completion. The final `trainer_state.json` records `global_step=max_steps=188` and `epoch=1.0`.

### 4.2 Assess Training Stability from the Logs

Training loss trended downward from 2.9662 at the first logged point to 0.5307 at the last. Final evaluation loss was 0.5472, and `eval_token_acc=84.78%` denotes token-level accuracy on the evaluation set. The generative evaluation below measures visual grounding quality.

### 4.3 Evaluate Inference After Saving the Weights

After training succeeds, load the base model and adapter to check the output. Merge the LoRA adapter if you need standalone model weights.

```bash
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0}"
swift export \
  --adapters ./outputs/qwen3vl2b_l08_r8/ACTUAL_RUN_SUBDIRECTORY/checkpoint-188 \
  --merge_lora true \
  --output_dir ./outputs/qwen3vl2b_l08_r8_merged
```

Replace `ACTUAL_RUN_SUBDIRECTORY` with the actual subdirectory produced by training. The base model directory must remain accessible. The generative evaluation ran inference on 6,000 samples using the merged model and the vLLM backend.

### 4.4 Verify Inference with a Single Sample

In your environment, first create a one-line file at `./qwen/smoke.jsonl`. Reuse the data structure and prompts from Section 2.3. Include system and user messages and an `images` field that points to an existing test image. Choose an image excluded from training whose target region is easy to verify by hand.

After merging the weights, use the following command to check a single sample with the Transformers backend. The recorded batch evaluation in the next section used vLLM.

```bash
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0}"
mkdir -p ./outputs/qwen3vl2b_smoke
swift infer \
  --model ./outputs/qwen3vl2b_l08_r8_merged \
  --model_type qwen3_vl \
  --template qwen3_vl \
  --torch_dtype bfloat16 \
  --attn_impl flash_attn \
  --infer_backend transformers \
  --val_dataset ./qwen/smoke.jsonl \
  --max_batch_size 1 \
  --max_new_tokens 256 \
  --temperature 0 \
  --result_path ./outputs/qwen3vl2b_smoke/predictions.jsonl
```

Inspect `response` in the results file. It should contain both `<find>...</find>` and `<bbox>[x1, y1, x2, y2]</bbox>`, with `0 ≤ x1 < x2 ≤ 1` and `0 ≤ y1 < y2 ≤ 1`. Multiply the x coordinates by the original image width and the y coordinates by its height. Check manually that the resulting rectangle covers the region relevant to the question. Once the single-sample check passes, evaluate output format and grounding quality on the batch.

### 4.5 Batch Grounding Evaluation and Applicability

| Metric | Measured after training |
|---|---:|
| Total predictions / matched reference samples | 6,000 / 6,000 |
| Parseable output rate | 99.97% |
| Valid bounding-box rate | 99.75% |
| Mean IoU against teacher-provided boxes | 0.3772 |
| Acc@IoU ≥ 0.3 | 54.14% |
| Acc@IoU ≥ 0.5 | 36.91% |

The table reports post-training metrics using teacher annotations as reference boxes. The parseable output and valid bounding-box rates use all 6,000 samples as their denominator. Following the original evaluation script, IoU and the two threshold accuracies are computed only for samples with a calculable IoU. These metrics quantify overlap between predicted and reference boxes.

The workflow completed training, checkpointing, weight merging, and inference. Most outputs could be parsed according to the expected format. Examine low-IoU samples to identify improvements in annotation quality, input resolution, or training configuration.

For higher-resolution images, longer text, or a different task, check sample retention, resource usage, and grounding quality before expanding the scope of fine-tuning.

## 5. Common Issues and Errors

These six examples come from separate historical runs and cover training parameters, LoRA injection, image preprocessing, runtime setup, and downstream evaluation. The runtime library import example is from the project’s shared Ascend inference environment. The others are from Qwen runs. The excerpts show the relevant log fields. See `failure_excerpts.txt` in this directory for full source references and original line numbers.

### 5.1 The Default Port Is Already in Use Before Distributed Training Starts

A Qwen2.5-VL-7B L00 training run exited while initializing the distributed rendezvous.

```text
torch.distributed.DistNetworkError: The server socket has failed to listen
on any local network address. port: 29500, useIpv6: false,
code: -98, name: EADDRINUSE, message: address already in use
[queue] END ... returncode=1
```

The error indicates a conflict on a local listening port. Multiple training jobs can use the same default `MASTER_PORT` even when they run on different NPUs.

First, check which process is listening on the port.

```bash
ss -ltnp 'sport = :29500'
```

Assign a distinct port to each job and confirm that the setting reaches the actual torchrun command. The successful run used `MASTER_PORT=34008`. Before terminating a process that holds the port, check its owner to avoid interrupting another job.

### 5.2 Packing Remains Enabled After Disabling Flash Attention

A Qwen3-VL-2B training job started with the following three options.

```bash
--attn_impl eager --padding_free true --packing true
```

The framework rejected the combination during argument initialization.

```text
ValueError: The "packing" feature requires a flash attention implementation.
Please use one of: "flash_attn", "flash_attention_2",
"flash_attention_3", "flash_attention_4".
```

This error is caused by a configuration dependency during argument initialization. If you switch to eager attention to diagnose operator compatibility issues, disable the packing option that depends on Flash Attention.

Use a supported Flash Attention implementation in a verified environment, or use eager attention with `packing` and `padding_free` disabled to test compatibility. In the latter setup, reassess device memory and training efficiency. The successful run used Flash Attention. Choose an implementation compatible with the framework version and Ascend environment.

### 5.3 An Extra Escape in the LoRA Regular Expression Prevents Adapter Injection

A Qwen2.5-VL-7B L00 run completed data encoding and failed during LoRA injection in PEFT.

```text
ValueError: Target modules
.*model\\.language_model\\.layers\\.0\\..*(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$
not found in the base model. Please check the target modules and try again.
```

The same log shows two sets of launch arguments. In the failed run, each period was preceded by two backslashes. The subsequent run used a single backslash. A regular expression passed directly to the engine uses `\.` to match a literal period. Extra escaping changes the pattern.

In a single-quoted Bash argument, use one backslash before each literal period.

```bash
--target_regex '.*model\.language_model\.layers\.0\..*(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$'
```

The next launch log contained `PeftModelForCausalLM` and reported `0.7209M Trainable [0.0087%]`, confirming that the adapter was injected.

Module prefixes can vary across model versions. Print the module names for the target layers and count matches using the same regular expression. Stop the launch if the count is 0. If arguments pass through Python, JSON, or a job queue template, inspect the pattern actually received by the process.

### 5.4 The Image Aspect Ratio Exceeds the Preprocessing Limit

A Qwen3-VL-2B grounding and question-answering evaluation failed during image encoding. The call path was `replace_tag → fetch_image → smart_resize`.

```text
ValueError: absolute aspect ratio must be smaller than 200, got 271.0
Shutdown initiated (timeout=0)
Aborting 787 requests
```

A failed Qwen2.5-VL-7B run reported the same error with an aspect ratio of `426.0`. The failure occurs during image preprocessing. Image validation should cover shape constraints, including aspect ratio.

If the workflow uses crops derived from predictions, check each crop’s width, height, minimum side length, and `max(width, height) / min(width, height)`. Ensure that both dimensions are at least 1 pixel, and apply edge padding to crops with aspect ratios greater than 50. The log identifies an aspect-ratio violation. Inspect the individual images to identify the affected input.

Uniform resizing preserves the original aspect ratio, so use padding to address this condition. If you skip the crop or fall back to the original image, count these cases and keep the evaluation protocol consistent. Test the affected samples separately before resuming batch inference.

### 5.5 Inference Can Run Out of Memory After the Checkpoint Is Saved

The log for a Qwen2.5-VL-7B L10 job first recorded that training had completed.

```text
[INFO:swift] Saving model checkpoint to .../checkpoint-998
train_runtime=5286.0255, epoch=1.0, global_step/max_steps=998/998
```

The same job then entered generative evaluation in `swift/cli/infer.py` and encountered an error in the vision encoder call path `eager_attention_forward → softmax`.

```text
[rank1]: RuntimeError: NPU out of memory. Tried to allocate 22.15 GiB
(NPU 1; 60.96 GiB total capacity; 49.20 GiB already allocated;
49.20 GiB current active; 9.81 GiB free;
50.03 GiB reserved in total by PyTorch)
[queue] END ... returncode=1
```

Training completed and saved the weights. The error occurred later in the vision attention path during generative evaluation. Check the attention implementation actually used by the inference process. This stack trace shows the eager path.

The requested allocation of 22.15 GiB exceeded the remaining 9.81 GiB. Reduce the inference batch size and, if appropriate for the task, limit the image token count. Test on a small set before resuming batch evaluation, and record any changes in speed and quality.

If a checkpoint already exists, verify that it loads correctly and rerun the failed inference stage by itself. Track the status of training, merging, and evaluation separately so that a later failure does not trigger unnecessary retraining.

### 5.6 The Python Package Is Installed but the Ascend Runtime Library Cannot Be Found

Startup logs from the project’s shared Ascend vLLM service show a failure while importing `torch_npu`.

```text
ImportError: libhccl.so: cannot open shared object file: No such file or directory
RuntimeError: Failed to load the backend extension: torch_npu.
```

The dynamic linker could not locate `libhccl.so` while importing `torch_npu`. Check that CANN is fully installed, the current shell has sourced the environment script, and the container can access the corresponding library directory.

In **the shell that will actually run training or inference**, source the CANN environment script corresponding to the installation, then verify the import.

```bash
source "${CANN_ENV:?Set CANN_ENV to the full path of set_env.sh for the matching version}"
python -c 'import torch, torch_npu; print(torch.npu.is_available())'
```

Set `CANN_ENV` to the actual installation path and use a version compatible with the installed PyTorch and torch_npu.

The article follows the structure used by Ascend Forum case studies, covering the approach, environment, execution, validation, and troubleshooting. The training data and findings come from actual experiment logs.
