# Chapter 5. Multimodal Robot Arm Control on Orange Pi

> ⚠️ This **integrated hardware lab** runs on an Orange Pi AI Pro and a JAKA robot arm. It applies concepts from the first four chapters on YOLO vision, speech and OCR, LLM fine-tuning, and VLA training.
>
> 📖 See [`05.00_chapter_intro.ipynb`](./05.00_chapter_intro.ipynb) for the chapter overview.

## Concepts Used from Earlier Chapters

| Earlier Chapter | Application in This Lab |
|----------|----------------|
| Chapter 1. YOLO Object Detection | Convert a YOLO model to OM and run fruit detection on Ascend 310. |
| Chapter 2. Speech and OCR | Use Huawei Cloud SIS for automatic speech recognition (ASR) and text-to-speech (TTS). |
| Chapter 3. LLM Fine-Tuning | Use the DeepSeek API for intent parsing and multi-turn dialogue. |
| Chapter 4. VLA Training | The ACT policy can also be deployed on the Orange Pi. See 04.04. |

## Overview

The system combines **vision (YOLO)**, **speech (Huawei Cloud SIS)**, and **language (DeepSeek)** to sort fruit with an Orange Pi and a JAKA robot arm.

## System Architecture

```
┌─────────────────────────────────────────────────────┐
│           Multimodal controller (start.py)          │
├──────────────┬──────────────────┬───────────────────┤
│ Vision       │ Speech           │ LLM               │
│ YOLO         │ Huawei Cloud SIS │ DeepSeek API      │
│ Detection    │ ASR → text       │ Intent + dialogue │
│              │ TTS ← response   │                   │
├──────────────┴──────────────────┴───────────────────┤
│            Intent dispatch (parse_intent)           │
│     pick / detect / chat / calib / quit / status    │
├─────────────────────────────────────────────────────┤
│                 Robot arm execution                 │
│    JAKA SDK (TCP), GPIO gripper PWM, calibration    │
└─────────────────────────────────────────────────────┘
```

## Hardware Requirements

| Hardware | Description |
|------|------|
| Orange Pi AI Pro 20T | Main controller with an Ascend 310B4 NPU |
| JAKA miniCOBO robot arm | 6-DOF collaborative arm, TCP connection (IP `10.5.5.100`) |
| Two USB cameras | Front and wrist |
| PWM gripper | wiringPi GPIO control (pin 19) |

## Directory Structure

```
05_OrangePi-JAKAArm/
├── README.md                 ← This file
├── 0-StarterPack/            Orange Pi boot setup for instructors
└── 4-FruitSorter/            Integrated fruit sorting project
    ├── start.py              ← Multimodal control entry point
    ├── speech/
    │   ├── huawei_voice.py   Huawei Cloud SIS (ASR and TTS)
    │   └── llm_deepseek.py   DeepSeek LLM (intent and dialogue)
    ├── perception/           YOLO object detection
    ├── control/              JAKA arm and gripper control
    ├── agent/                Task scheduling
    └── tools/                Calibration tools
```

### Downloadable Teaching Examples

Download the Orange Pi teaching scripts from ModelScope into this chapter directory as needed. They cover speech and language models, three YOLO inference approaches, and JAKA SDK examples.

```bash
pip install modelscope -q
modelscope download --dataset Kumako/orange_pi_teaching_scripts --local_dir ./teaching_scripts
```

The download provides `1-Speech&LLMs/`, `2-YOLO/`, and `3-JAKAMinicobo/`. See the 05.00 chapter overview for how to use them.

## Control Interfaces

### 1. Vision Control with YOLO
- The Mandarin voice commands for “open the camera” (*dakai shexiangtou*) or “detect” (*jiance*) start YOLO fruit recognition and announce the result.
- The Mandarin voice command for “pick up a mango” (*zhua mangguo*) starts detection and, after confirming the target, runs the pick-and-place action.

### 2. Speech Control with Huawei Cloud SIS
- ASR sends recorded audio to Huawei Cloud's short utterance recognition model (`chinese_16k_general`).
- TTS announces results with the Huawei Cloud voice `chinese_xiaoyan_common`.
- If the microphone is unavailable, the system switches to keyboard input.

### 3. LLM Control with DeepSeek
- Intent parsing converts natural language to structured intents.
- Multi-turn dialogue supports questions such as “What can you do?”
- Requests that do not match a built-in intent go to DeepSeek.

## Configuration

Create a `.env` file in `4-FruitSorter/` using `.env.example` as a reference:

```bash
# Huawei Cloud SIS (speech)
HUAWEI_SIS_AK=YOUR_ACCESS_KEY
HUAWEI_SIS_SK=YOUR_SECRET_KEY
HUAWEI_SIS_REGION=cn-east-3
HUAWEI_SIS_PROJECT_ID=YOUR_PROJECT_ID

# DeepSeek (language model)
DEEPSEEK_API_KEY=YOUR_API_KEY    # Obtain from https://platform.deepseek.com/
```

> The program skips speech if Huawei Cloud credentials are absent, uses keyword rules if DeepSeek is unavailable, and switches to keyboard input if there is no microphone.

## Run

```bash
cd 4-FruitSorter
sudo python3 start.py    # The gripper GPIO requires root access.
```

At startup, the system announces in Chinese that the multimodal robot arm controller is ready, then starts the speech loop.

## Components

| Component | File | Purpose |
|------|------|------|
| Main controller | `4-FruitSorter/start.py` | Multimodal main loop and intent dispatch |
| Speech | `4-FruitSorter/speech/huawei_voice.py` | Huawei Cloud SIS speech recognition and synthesis |
| LLM | `4-FruitSorter/speech/llm_deepseek.py` | DeepSeek intent parsing and multi-turn dialogue |
| Vision | `4-FruitSorter/perception/yolo_detector.py` | YOLO OM inference on Ascend 310 |
| Robot arm | `4-FruitSorter/control/jaka_arm.py` | JAKA SDK inverse kinematics and motion |
| Gripper | `4-FruitSorter/control/gripper_pwm.py` | GPIO software PWM |

See each component's README for details.
