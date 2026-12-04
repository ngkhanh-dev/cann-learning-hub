[![Ascend AI Edge–Cloud Collaboration and Multimodal Robot Arm Labs](./images/READMEImage.png)](https://e.huawei.com/cn/talent/learning/#/zone?customizedZoneId=vna8_362dTFq_hF6GD9wHUAfG6k)

------

## Course Overview

This course uses the Huawei Cloud Ascend AI ecosystem to build multimodal applications from scratch and deploy them on real hardware. Its five modules cover **vision (YOLO object detection)**, **speech (ASR, TTS, and voice cloning)**, **language (LLM fine-tuning with LoRA)**, **embodied AI (VLA training for a robot arm)**, and **an integrated multimodal robot arm project**.

The course progresses through five chapters:
- **Chapter 1. YOLO Object Detection**. Learn OpenCV image processing, run YOLOv10 inference, and use transfer learning on Ascend cloud infrastructure.
- **Chapter 2. Speech and OCR**. Build a multimodal assistant with Huawei Cloud SIS (ASR, TTS, and voice cloning), OCR, and a DeepSeek LLM.
- **Chapter 3. LLM Fine-Tuning**. Fine-tune DeepSeek-R1 efficiently with LoRA on an Ascend NPU using PyTorch and torch_npu.
- **Chapter 4. VLA Robot Arm Training**. Use LeRobot and an Ascend NPU to train an Action Chunking Transformer (ACT) policy for the SO-101 robot arm.
- **Chapter 5. Integrated Project**. Deploy a multimodal fruit-sorting system on an Orange Pi and a JAKA robot arm.

## Prerequisites

<table>
<tr><th>Category</th><th>Requirements</th></tr>
<tr><td>Programming</td><td>Python, including pip, imports, and function definitions</td></tr>
<tr><td>Deep learning</td><td>Basic familiarity with models, training, and inference</td></tr>
<tr><td>Huawei Cloud account</td><td>Chapter 2 requires SIS and OCR services. Chapters 1–4 require a CANNLab cloud development environment with an NPU.</td></tr>
<tr><td>Local hardware</td><td>Some Chapter 2 labs require a microphone or camera. Chapter 5 requires an Orange Pi and a JAKA robot arm.</td></tr>
</table>

> Each chapter starts with the fundamentals. Prior experience in multimodal development is optional.

## Skills by Level

<table>
<tr><th>Level</th><th>Sections</th><th>Core skills</th><th>Example tasks</th></tr>
<tr><td><b>Beginner (applications)</b></td><td>01.02–01.03 and 02.02–02.05</td><td>OpenCV image processing, YOLO inference, and Huawei Cloud API calls</td><td>Detect objects in images with YOLO and build speech and vision interactions with ASR, TTS, and OCR.</td></tr>
<tr><td><b>Intermediate (model training)</b></td><td>01.04 and Chapter 3</td><td>Transfer learning and LoRA fine-tuning on Ascend NPUs</td><td>Train YOLO on an NPU to detect custom classes and fine-tune an LLM to adopt a new persona.</td></tr>
<tr><td><b>Advanced (integrated project)</b></td><td>Chapters 4 and 5</td><td>Vision-language-action (VLA) methods for embodied AI and multimodal robot arm control</td><td>Train a manipulation policy and deploy a robot arm application that integrates vision, speech, and an LLM.</td></tr>
</table>

## Supported Hardware

<table>
<tr><th>Hardware</th><th>Supported workloads</th><th>Chapters</th></tr>
<tr><td>Ascend 910B3 NPU</td><td>✅ Training and inference</td><td>Chapters 1–4 (CANNLab cloud development environment)</td></tr>
<tr><td>Ascend 310B4 NPU</td><td>✅ Inference (OM models)</td><td>Chapter 5 (OrangePi AIPro)</td></tr>
</table>

## Online Lab Environment

Chapters 1–4 were verified in a **CANNLab cloud development environment with an Ascend NPU**. You can run these four chapters in a single environment.

<table>
<tr><th>Component</th><th>Configuration</th></tr>
<tr><td>Environment</td><td>CANNLab cloud development environment (A2 architecture)</td></tr>
<tr><td>Image template</td><td><code>cann_8.5.2-py3.11-A2-arm</code> (CANN 8.5.2 and Python 3.11)</td></tr>
<tr><td>Instance specification</td><td><code>1*NPU 910B3 16vCPUs 32GiB</code></td></tr>
<tr><td>Python kernel</td><td><b>Python 3.11.4 (CANN)</b></td></tr>
</table>

> 💡 **Using one environment**. The inference lab in Chapter 1 and API tasks in Chapter 2 can use the same CANNLab NPU environment. This avoids switching Python kernels.

Follow the [CANNLab Environment Guide](https://gitcode.com/cann/cann-learning-hub/blob/master/docs/CANNLab_env_experience_guide.md) to create an environment.

> ⚠️ **Chapter 5 environment**. Run the lab on an **OrangePi AIPro and a JAKA robot arm**. See the [Chapter 5 README](./05_OrangePi-JAKAArm/README.md).

## Course Outline

### Chapter 1. YOLO Object Detection

<table>
<tr><th>Notebook</th><th>Link</th></tr>
<tr><td>1.1 Chapter Overview</td><td><a href="./01_yolo_detection/01.01_chapter_intro.ipynb">Open</a></td></tr>
<tr><td>1.2 OpenCV Image Processing Fundamentals</td><td><a href="./01_yolo_detection/01.02_opencv_basics.ipynb">Open</a></td></tr>
<tr><td>1.3 YOLOv10 Inference</td><td><a href="./01_yolo_detection/01.03_yolo_inference.ipynb">Open</a></td></tr>
<tr><td>1.4 Transfer Learning on Ascend Cloud</td><td><a href="./01_yolo_detection/01.04_transfer_learning.ipynb">Open</a></td></tr>
<tr><td>1.5 Chapter Exercise</td><td><a href="./01_yolo_detection/01.05_chapter_practice.ipynb">Open</a></td></tr>
</table>

### Chapter 2. Huawei Cloud Speech and Vision SDKs

<table>
<tr><th>Notebook</th><th>Link</th></tr>
<tr><td>2.1 Chapter Overview</td><td><a href="./02_speech_ocr/02.01_chapter_intro.ipynb">Open</a></td></tr>
<tr><td>2.2 Speech Interaction Fundamentals</td><td><a href="./02_speech_ocr/02.02_speech_basics.ipynb">Open</a></td></tr>
<tr><td>2.3 Speech Recognition and Synthesis (ASR/TTS)</td><td><a href="./02_speech_ocr/02.03_asr_tts.ipynb">Open</a></td></tr>
<tr><td>2.4 Voice Cloning</td><td><a href="./02_speech_ocr/02.04_voice_cloning.ipynb">Open</a></td></tr>
<tr><td>2.5 OCR and LLM Integration</td><td><a href="./02_speech_ocr/02.05_ocr_llm.ipynb">Open</a></td></tr>
<tr><td>2.6 Chapter Exercise</td><td><a href="./02_speech_ocr/02.06_chapter_practice.ipynb">Open</a></td></tr>
</table>

### Chapter 3. LLM Fine-Tuning with LoRA

<table>
<tr><th>Notebook</th><th>Link</th></tr>
<tr><td>3.1 Chapter Overview</td><td><a href="./03_llm_finetuning/03.01_chapter_intro.ipynb">Open</a></td></tr>
<tr><td>3.2 Environment Setup, Model Download, and Data Preprocessing</td><td><a href="./03_llm_finetuning/03.02_env_dataset.ipynb">Open</a></td></tr>
<tr><td>3.3 LoRA Configuration, Training, and Inference</td><td><a href="./03_llm_finetuning/03.03_lora_train_infer.ipynb">Open</a></td></tr>
<tr><td>3.4 Chapter Exercise</td><td><a href="./03_llm_finetuning/03.04_chapter_practice.ipynb">Open</a></td></tr>
</table>

### Chapter 4. VLA and Robot Arm Training with LeRobot

<table>
<tr><th>Notebook</th><th>Link</th></tr>
<tr><td>4.1 Chapter Overview</td><td><a href="./04_vla_lerobot/04.01_chapter_intro.ipynb">Open</a></td></tr>
<tr><td>4.2 VLA Fundamentals, Data Collection, and Dataset Exploration</td><td><a href="./04_vla_lerobot/04.02_theory_data.ipynb">Open</a></td></tr>
<tr><td>4.3 ACT Training and Visualization</td><td><a href="./04_vla_lerobot/04.03_training.ipynb">Open</a></td></tr>
<tr><td>4.4 Offline Testing, Real-Robot Inference, and Chapter Exercise</td><td><a href="./04_vla_lerobot/04.04_eval_practice.ipynb">Open</a></td></tr>
</table>

> ⚠️ **NPU training**. The standard LeRobot distribution requires an adaptation for Ascend NPUs. This chapter provides a patch adapted from the official CANN [ACT training example](https://gitcode.com/cann/cann-recipes-embodied-intelligence/tree/master/manipulation/act/train) for a subset of real robot data. The patch is in `04_vla_lerobot/src/npu_support/`. On CANNLab, use `setup_lerobot_npu.sh` and `run_train_npu.sh`. See the [NPU setup guide](./04_vla_lerobot/src/npu_support/SETUP_NPU.md).

### Chapter 5. Multimodal Robot Arm Lab on Orange Pi

<table>
<tr><th>Content</th><th>Link</th></tr>
<tr><td>5.0 Chapter Overview</td><td><a href="./05_OrangePi-JAKAArm/05.00_chapter_intro.ipynb">Open</a></td></tr>
<tr><td>5.0 Detailed Instructions</td><td><a href="./05_OrangePi-JAKAArm/README.md">Open</a></td></tr>
</table>

> ⚠️ Chapter 5 is an **integrated lab on local hardware**.

## Huawei Cloud Credentials Required for Chapter 2

The ASR, TTS, voice cloning, and OCR labs call Huawei Cloud services. **Set up credentials before starting Chapter 2.**

### Required Credentials

<table>
<tr><th>Credential</th><th>Where to obtain it</th><th>Purpose</th></tr>
<tr><td><code>HUAWEI_SIS_AK</code></td><td>Go to <a href="https://console.huaweicloud.com/iam/">My Credentials → Access Keys</a> and select Create Access Key. You can download it only once. Store it securely.</td><td>ASR, TTS, and voice cloning</td></tr>
<tr><td><code>HUAWEI_SIS_SK</code></td><td>Generated with the access key (AK) and included in the downloaded CSV file</td><td>Same as access key</td></tr>
<tr><td><code>HUAWEI_SIS_PROJECT_ID</code></td><td>On the <a href="https://console.huaweicloud.com/iam/">My Credentials</a> page, copy the project ID for your region (for example, <code>cn-east-3</code>) from the project list.</td><td>Same as access key (**required**)</td></tr>
<tr><td><code>HUAWEI_SIS_REGION</code></td><td>The region in which you enabled the service</td><td>Defaults to <code>cn-east-3</code></td></tr>
<tr><td><code>DEEPSEEK_API_KEY</code></td><td><a href="https://platform.deepseek.com/">DeepSeek Platform</a> → Sign up or sign in → API Keys → Create API Key (the course notes a free quota for new users)</td><td>LLM conversations in section 02.05 and Chapter 5</td></tr>
</table>

> 💡 See the credential setup table in [02.02 Cell[2]](./02_speech_ocr/02.02_speech_basics.ipynb) for details.

### Configuration

1. Run the first code cell in [02.02](./02_speech_ocr/02.02_speech_basics.ipynb) to generate a `.env` template.
2. Enter your credentials in `.env`.
3. Sections 02.03–02.05 load the file automatically with `load_dotenv()`.

> ⚠️ `.env` contains sensitive information and is excluded by `.gitignore`. **Keep it out of Git commits.**

### Huawei Cloud Services to Enable

| Service | Where to enable it | Purpose |
| --- | --- | --- |
| Speech Interaction Service (SIS) | [SIS console](https://console.huaweicloud.com/sis/) → Service activation | ASR, TTS, and voice cloning |
| Optical character recognition (OCR) | [OCR console](https://console.huaweicloud.com/ocr/) → Enable the required API | OCR in section 02.05 |

> ⚠️ **Region consistency**. The enabled service, project ID, and `HUAWEI_SIS_REGION` in `.env` must all use the same region (default `cn-east-3`).

## Suggested Learning Path

```text
Chapter 1. YOLO Object Detection (5 sections, about 2 hours)
   ├─ 1.2 OpenCV fundamentals
   ├─ 1.3 YOLO inference
   └─ 1.4 Transfer learning (Ascend NPU)
   ↓
Chapter 2. Speech and OCR (6 sections, about 2 hours)
   ├─ 2.2–2.4 Speech (Huawei Cloud SIS)
   └─ 2.5 OCR and LLM integration (Huawei Cloud OCR and DeepSeek)
   ↓
Chapter 3. LLM Fine-Tuning (4 sections, about 2 hours including training)
   ↓
Chapter 4. VLA Robot Arm (4 sections, about 5 hours including training)
   ↓
Chapter 5. Integrated Project (about 4 hours on an Orange Pi and a JAKA robot arm)
```

## Learning Outcomes

After completing the course, you will be able to:

1. **Vision**. Detect objects with YOLO and apply transfer learning to custom classes.
2. **Speech**. Build speech interaction applications with Huawei Cloud SIS for ASR, TTS, and voice cloning.
3. **Multimodal systems**. Integrate OCR with a DeepSeek LLM to build an assistant that processes visual and spoken inputs and responds with speech.
4. **Large language models**. Run a complete parameter-efficient LoRA fine-tuning workflow on an Ascend NPU.
5. **Embodied AI**. Train an ACT policy and deploy it on a real robot arm for manipulation tasks.
6. **Ascend ecosystem**. Use CANNLab, PyTorch, torch_npu, and CANN together in a development workflow.

## Datasets and Models

Large datasets and models are hosted externally and downloaded automatically. The repository includes code, configuration, and essential teaching data.

### Included in the Repository

| Resource | Location | Notes |
| --- | --- | --- |
| Zhen Huan dataset | `03_llm_finetuning/src/huanhuan.json` | 3,729 dialogues for the LoRA fine-tuning lab |
| Huawei Cloud SIS SDK | `02_speech_ocr/src/huaweicloud_sis/` | 35 files required for Chapter 2. This SDK is distributed here outside PyPI. |
| YOLO training configuration | `01_yolo_detection/src/fruit.yaml` | Dataset configuration. The dataset downloads at runtime. |

### Downloaded at Runtime by the Notebook or README

| Resource | Source | Used in | Size |
| --- | --- | --- | --- |
| YOLOv10n weights | Official Ultralytics weights. The first `YOLO()` call downloads them. | 01.03 / 01.04 | 5.6 MB |
| Fruit detection dataset (93 images, 5 classes) | ModelScope `Kumako/yolo_fruit_dataset` | 01.04 (automatic) | 155 MB |
| Voice cloning reference audio | ModelScope `Kumako/speech_audio_samples` | 02.04 (automatic) | 1.4 MB |
| DeepSeek-R1-1.5B model | ModelScope `deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B` | 03.02 (automatic) | 3.3 GB |
| VLA dataset | ModelScope `Kumako/so101_block_vla` | 04.02 (automatic) | 449 MB |
| Pretrained ACT model | ModelScope `Kumako/so101_act_pretrained` | 04.04 (automatic) | 197 MB |
| Orange Pi lab scripts | ModelScope `Kumako/orange_pi_teaching_scripts` | Chapter 5 README (on demand) | 34 MB |

> 💡 The notebooks check for cached assets and download them anonymously from [ModelScope](https://modelscope.cn) as needed. ModelScope provides high-speed downloads in China.

## Feedback and Contributions

If you encounter a problem while working through the course, open an issue or pull request in this repository.
