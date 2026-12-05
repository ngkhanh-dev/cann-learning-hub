# Fruit Sorting with a Robot Arm

## Project Overview

This project runs a fruit sorting system on Orange Pi AI Pro 20T. The camera detects fruit in the pickup zone, voice input selects an item, and a JAKA arm transfers it to a target bin. The system combines speech recognition and synthesis, LLM-based intent parsing, YOLO detection, and task scheduling. The project defines ten fruit classes. See the usage section for the classes recognized by the supplied model.

### Features
- Voice command, visual detection, robotic pickup, and placement in one workflow.
- YOLOv11 detection, Huawei Cloud ASR and TTS, SJTU model gateway for intent parsing, and JAKA arm control.
- ONNX inference on the Orange Pi AI Pro.
- One-command startup, Mandarin voice interaction, and a visual interface.

## System Architecture

### Architecture Diagram
```
┌─────────────────────────────────────────────┐
│   User interface (speech input and output)  │
│   Huawei Cloud SIS (ASR/TTS) and SJTU LLM   │
├─────────────────────────────────────────────┤
│                  Task agent                 │
│             Scheduling and state            │
├─────────────────────────────────────────────┤
│                Motion control               │
│           JAKA arm and PWM gripper          │
├─────────────────────────────────────────────┤
│              Visual perception              │
│         YOLOv11n and ONNX inference         │
├─────────────────────────────────────────────┤
│                Edge hardware                │
│             Orange Pi AI Pro 20T            │
└─────────────────────────────────────────────┘
```

### Components

#### 1. Speech Interaction (`speech/`)
- **huawei_voice.py**: The current `VoiceAssistant` implementation. `listen()` uses Huawei Cloud SIS ASR, `speak()` uses SIS TTS, and `parse_intent()` calls the OpenAI-compatible SJTU model gateway. The program can use keyboard input when no microphone is available, skip speech without credentials, or parse local keywords without the LLM.
- **asr_baidu.py / llm_parser.py**: The legacy Baidu ASR and ERNIE implementation. `start.py` uses the current module.

#### 2. Task Scheduling (`agent/`)
- **task_agent.py**: Schedules pickup, placement, and return to the starting pose.
- Maps ten fruit classes to four destination bins.

#### 3. Motion Control (`control/`)
- **jaka_arm.py**: Arm control with hand–eye calibration, motion planning, and path recording.
- **gripper_pwm.py**: PWM-based control of the opening and closing angles.

#### 4. Vision (`perception/`)
- **camera.py**: V4L2 camera access with support for multiple Orange Pi device nodes.
- **yolo_detector.py**: ONNX object detection and multi-frame validation.

#### 5. Training and Calibration (`training/`, `tools/`)
- **training/**: YOLO training, data collection, and model export.
- **tools/**: Nine-point and hand–eye calibration and live tests.

## Implementation Details

### 1. Hand–Eye Calibration
**File**: `tools/eyehand_calib.py`
- Fit the affine transformation by least squares.
- Track mean calibration error during validation.
- Export a 3 × 2 project matrix or a 3 × 3 homogeneous matrix.

### 2. Startup Permissions and Display
**File**: `start_sudo.py`
- Handles startup under sudo on Orange Pi.
- Configures the X11 environment for remote visualization over SSH.
- Preserves relevant settings from the invoking user's environment.

### 3. Detection Stability
**File**: `perception/yolo_detector.py`
- Validate detections across multiple frames.
- Adapt the confidence threshold to lighting conditions.
- Warm up the camera to reduce startup failures.

### 4. Arm Motion Planning
**File**: `control/jaka_arm.py`
- Record the trajectory for the return movement.
- Break larger moves into smaller steps.
- Try alternate orientations when inverse kinematics fails.

### 5. Fruit-to-Bin Mapping
**File**: `agent/task_agent.py`
```python
# Fruit-to-bin mapping for the course assignment
fruit_category_map = {
    "apple": 1, "pomegranate": 1, "persimmon": 1, "mandarin": 1,  # Category 1
    "lemon": 2, "avocado": 2,                                     # Category 2
    "strawberry": 3,                                              # Category 3
    "mango": 4, "pear": 4,                                        # Category 4
    "banana": self.banana_basket                                  # Category 5, user-selected bin
}
```

## Dataset Collection and Preparation

### Collection Procedure
1. **Tool**: `training/capture_with_label.py`.
2. **Capture modes**:
   - Manual: Select a class with a number key and press 's' to save.
   - Automatic: Capture periodically with a configurable interval.
3. **Capture conditions**:
   - Natural and indoor lighting.
   - Multiple camera angles and distances.
   - Different fruit orientations.

### Dataset Layout
```
dataset/
├── images/
│   ├── train/    # Training images (about 200)
│   └── val/      # Validation images (about 20)
└── labels/
    ├── train/    # Training YOLO labels
    └── val/      # Validation YOLO labels
```

### Labeling Guidelines
1. **Format**: YOLO with normalized coordinates.
2. **Classes**: One ID for each of the ten fruit classes.
3. **Quality criteria**:
   - Fit boxes tightly around each fruit.
   - Include the full outline of partially occluded fruit.
   - Recapture blurry images.

### Class IDs
```yaml
# dataset.yaml
names:
  0: apple          # Apple
  1: avocado        # Avocado
  2: banana         # Banana
  3: lemon          # Lemon
  4: mandarin       # Mandarin
  5: mango          # Mango
  6: pear           # Pear
  7: persimmon      # Persimmon
  8: pomegranate    # Pomegranate
  9: strawberry     # Strawberry
```

## Environment and Dependencies

### Hardware
- **Main board**: Orange Pi AI Pro 20T (8 GB).
- **Robot arm**: JAKA miniCOBO.
- **Camera**: V4L2-compatible USB camera.
- **Gripper**: Custom PWM-controlled gripper.

### Software Setup

#### 1. System Setup
```bash
# Update the system
sudo apt update && sudo apt upgrade -y

# Install system dependencies
sudo apt install -y python3-pip python3-venv git vim
sudo apt install -y libopencv-dev python3-opencv
sudo apt install -y wiringpi  # GPIO control

# Create the Python virtual environment
python3 -m venv venv
source venv/bin/activate
```

#### 2. Python Packages
```bash
# Install inside the virtual environment
pip install --upgrade pip

# Core dependencies
pip install ultralytics==8.3.208  # YOLOv11
pip install opencv-python==4.10.0.84
pip install numpy==1.24.3

# Robot arm control
pip install jkrc  # JAKA robot arm SDK

# Speech input and output; keyboard fallback when unavailable
pip install SpeechRecognition pyaudio   # Microphone recording
pip install openai python-dotenv        # OpenAI-compatible intent parsing
pip install playsound==1.2.2            # Pinned audio playback dependency

# Optional legacy Baidu ASR and ERNIE dependencies
# pip install baidu-aip==4.16.13
# pip install erniebot==0.5.9

# Other tools
pip install albumentations==1.3.1  # Data augmentation
pip install onnxruntime==1.17.1    # ONNX inference
pip install pandas==2.0.3
```

#### 3. Huawei Cloud SIS SDK for ASR and TTS
Install the SDK from source. Set `REPO_PATH` to the checkout containing the course SDK, then enter `2.HuaweiVoiceSDK/speech_llms` (the Huawei Voice SDK directory in the upstream course repo):
```bash
cd "$REPO_PATH/2.HuaweiVoiceSDK/speech_llms"
python setup.py install --user
```
> You can also obtain `huaweicloud-python-sdk-sis-1.8.6.tar.gz` from Huawei Cloud, extract it, and run `python setup.py install --user`.
> The rest of the workflow can run without speech recognition and synthesis when the SDK is absent.

#### 4. Speech Service Configuration (`.env`)
In `4-FruitSorter/`, create `.env` using `.env.example` and enter your credentials:
```bash
# Huawei Cloud SIS (ASR and TTS)
HUAWEI_SIS_AK=YOUR_ACCESS_KEY
HUAWEI_SIS_SK=YOUR_SECRET_KEY
HUAWEI_SIS_REGION=cn-east-3
HUAWEI_SIS_PROJECT_ID=YOUR_PROJECT_ID
HUAWEI_TTS_VOICE=chinese_xiaoyan_common   # Optional: default female voice

# SJTU model gateway (OpenAI-compatible intent parsing)
SJTU_API_KEY=YOUR_GATEWAY_KEY
SJTU_BASE_URL=https://models.sjtu.edu.cn/api/v1
VOICE_LLM_MODEL=deepseek-v4-flash
```
> Keep the credentials in `.env` out of public repositories. Add the file to `.gitignore` if needed.
> Create Huawei Cloud access keys under My Credentials → Access Keys. Use the project ID corresponding to the configured region.

## Quick Start

### 1. Start the System
```bash
sudo python3 start.py
```
> The system starts in voice control mode. If the microphone or credentials are unavailable, it accepts keyboard input and uses local keyword parsing.

### 2. First-Time Calibration
1. **Camera**: Say the Mandarin command for “camera calibration” (*shexiangtou biaoding*) and follow the nine-point calibration prompts.
2. **Robot arm**: Say the Mandarin command for “robot arm calibration” (*jixiebi biaoding*) and record the nine points in the same order as camera calibration.
3. **Hand–eye calibration**: Say the Mandarin command for “hand–eye calibration” (*shouyan biaoding*) or “affine matrix” (*fangshe juzhen*) to calculate the transform.

> Place positions come from `data/target_area.csv` or built-in defaults. Configure target areas through the CSV.

### 3. Normal Operation
The supplied model recognizes five fruits: **avocado, lemon, pear, mango, and persimmon**. Example Mandarin commands:
```bash
"Open the camera and take a look"   # Mandarin voice input (dakai shexiangtou kankan): detect fruit and announce the result
"Help me pick up a mango"           # Mandarin voice input (bang wo zhua ge mangguo): detect a mango, pick and place it, and return to the starting pose
"I want a lemon"                    # Mandarin voice input (wo yao yi ge ningmeng): pick a lemon
"Camera calibration"                # Mandarin voice input (shexiangtou biaoding): recalibrate the camera
"Exit"                              # Mandarin voice input (tuichu): exit
```

## Performance

### Reported Metrics
- **Detection accuracy**: mAP@0.5 = 0.995.
- **Inference**: 1.0 ms per frame on Orange Pi AI Pro.
- **Pickup success**: >95%, averaged over ten tests.
- **Speech recognition accuracy**: >90% for Mandarin.
- **End-to-end latency**: <3 seconds from speech input to completed pickup.

### Advanced Assignment Tasks
1. ✅ Accept bananas as pickup targets.
2. ✅ Define ten fruit classes for finer-grained sorting.
3. ✅ Handle multiple fruits at randomized positions in the pickup zone.
4. ✅ Use an LLM for intent parsing (ERNIE-3.5 in the assignment record).

## Troubleshooting
Use the system's diagnostic messages to identify the issue.

### Common Issues
1. **Camera will not open**
   ```bash
   # Check device permissions
   ls -l /dev/video*
   sudo chmod 666 /dev/video0
   ```

2. **Cannot connect to the arm**
   - Check the IP address. The default is `10.5.5.100`.
   - Check the network connection.
   - Confirm the arm is powered and the servos are enabled.

3. **Blank display over SSH**
   - Use `start_sudo.py` to configure the display automatically.
   - Alternatively, set `export DISPLAY=:10.0`.

4. **Gripper does not move**
   ```bash
   # Run the gripper test
   sudo python3 debug\ methods/calibrate_gripper.py
   ```

### Diagnostic Tools
1. **Live YOLO test**: `python3 tools/test_yolo_realtime.py`.
2. **Gripper calibration**: `sudo python3 debug\ methods/calibrate_gripper.py`.
3. **Camera test**: `python3 -c "import cv2; print(cv2.getBuildInformation())"`.

## Project Layout
```
AgriSpec-2025/
├── agent/              # Task scheduling
├── control/            # Hardware control
├── perception/         # Vision
├── speech/             # Speech interaction
│   ├── huawei_voice.py # Huawei ASR/TTS and SJTU intent parsing
│   ├── asr_baidu.py    # Legacy alternative
│   └── llm_parser.py   # Legacy alternative
├── training/           # Model training
├── tools/              # Calibration
├── debug methods/      # Diagnostics
├── models/             # Trained models
├── data/               # Configuration and calibration data
├── dataset/            # Training data
├── start.py            # Voice control entry point
├── .env.example        # Credential template
├── .env                # Local credentials; keep outside public repositories
└── README.md           # Project documentation
```

## License

This project is for coursework and follows course requirements.

---

**Last updated**: December 29, 2025\
**Version**: v1.0\
**Status**: ✅ Basic and advanced assignment tasks completed
