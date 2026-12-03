# YOLOv13 Offline Inference Example

This example uses the [YOLOv13](https://ai.gitcode.com/Ascend-SACT/Yolov13) object detector to demonstrate ONNX export, ATC offline compilation, ACL inference, and post-processing on Ascend AI processors. It tunes multi-stream settings using `aclmdlExecute` latency measurements.

The tutorial includes:
- Notebooks for setup, conversion, offline inference, visualization, and performance tuning. Run them in [GitCode Notebook](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=reference_practice/yolov13_offline_inference&scanFilePath=reference_practice/yolov13_offline_inference/01_chapter_intro.ipynb) or in a local Jupyter environment.
- `src` contains the ACL C++ inference application and build dependencies.
- `scripts` contains scripts for image preprocessing, visualization, weight downloads, builds, and execution.
- `answers` contains reference answers to the exercises.

> **Notes**
> - This example provides code and course materials. Download model weights, OM files, and test images as directed in the notebooks or in the steps below.
> - Install CANN Toolkit and the OPP operator package and make an Ascend device available. Set `ASCEND_HOME_PATH` and run `source "$ASCEND_HOME_PATH/set_env.sh"`. If CANNLab uses a nondefault repository directory, set `GITCODE_REPO_ROOT`.
> - Validation uses the static shape `1x3x640x640`. Set `soc_version` to your actual device model.

## Hardware and Software Requirements

| Item | Requirement |
| --- | --- |
| Hardware | Atlas A2 series (validated) |
| CANN | 9.0.0 or later for Chapters 1, 2, 3, and 5 and Chapter 4 visualization. 9.2.0 or later for building multi-stream OM candidates and tuning performance in Chapter 4. |
| Python | 3.11 |
| Runtime | Linux with CANN Toolkit and the OPP operator package installed. Chapters 2–4 require an Ascend NPU. |

Image post-processing in Chapter 4 works with CANN 9.0.0 and later. `--multi_stream_parallel_mode` requires CANN 9.2.0 or later. On earlier versions, the notebook reports that the feature is unavailable and skips multi-stream compilation and benchmarks.

## Online Environments

This example supports the following online environments:

| Environment | Image template / version | Python kernel | Notes |
| --- | --- | --- | --- |
| cann-learning-hub online notebook | Platform-provided environment | Python 3.11 | Open the notebooks to study and run them online. The multi-stream portion of Chapter 4 requires CANN 9.2.0 or later. |
| CANNLab cloud development environment | `cann_9.0.0 py3.11-A2-arm` or later | Python 3.11 | Set up the environment using the [CANNLab environment setup guide](../../docs/CANNLab_env_experience_guide.md). Use CANN 9.2.0 or later for the multi-stream portion of Chapter 4. |

## Notebooks

| Notebook | Content | Run online |
|--|--|--|
| [1. Chapter Introduction](./01_chapter_intro.ipynb) | Learning objectives, workflow, and directory layout | [Run online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=reference_practice/yolov13_offline_inference&scanFilePath=reference_practice/yolov13_offline_inference/01_chapter_intro.ipynb) |
| [2. Environment Setup and Model Conversion](./02_model_prepare.ipynb) | Prepare YOLOv13, export ONNX, and generate an OM model with ATC | [Run online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=reference_practice/yolov13_offline_inference&scanFilePath=reference_practice/yolov13_offline_inference/02_model_prepare.ipynb) |
| [3. ACL Offline Inference](./03_acl_offline_inference.ipynb) | Build and run the ACL C++ inference application | [Run online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=reference_practice/yolov13_offline_inference&scanFilePath=reference_practice/yolov13_offline_inference/03_acl_offline_inference.ipynb) |
| [4. Post-Processing and Performance Tuning](./04_result_and_tuning.ipynb) | Post-processing, visualization, and multi-stream tuning | [Run online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=reference_practice/yolov13_offline_inference&scanFilePath=reference_practice/yolov13_offline_inference/04_result_and_tuning.ipynb) |
| [5. Chapter Exercises](./05_chapter_practice.ipynb) | Practice model conversion, inference, and tuning | [Run online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=reference_practice/yolov13_offline_inference&scanFilePath=reference_practice/yolov13_offline_inference/05_chapter_practice.ipynb) |

## Directory Structure

```text
reference_practice/yolov13_offline_inference/
├── 01_chapter_intro.ipynb
├── 02_model_prepare.ipynb
├── 03_acl_offline_inference.ipynb
├── 04_result_and_tuning.ipynb
├── 05_chapter_practice.ipynb
├── answers/
│   └── 05_answer.txt
├── scripts/
│   ├── build.sh
│   ├── run.sh
│   ├── preprocess.py
│   ├── draw_boxes.py
│   └── download_weight.py
├── src/
│   ├── CMakeLists.txt
│   ├── acl.json
│   ├── sample_yolov13.cpp
│   └── common/
│       ├── sampleDevice.h
│       ├── sampleModel.h
│       ├── sampleModel.cpp
│       ├── utils.h
│       └── utils.cpp
├── CMakeLists.txt
├── model/          // Create this directory for yolov13.om
└── data/           // Create this directory for images, BIN files, and results
```

## Quick Start

```bash
# 1. Build the inference application from the example root
bash scripts/build.sh
# Output: out/yolov13_main

# 2. Run inference (--model and --input are relative to the example root)
bash scripts/run.sh --model=model/yolov13.om --input=data/bus.bin --warmup-runs=5 --runs=10
```

With the images ready, run `python3 <example-root>/scripts/preprocess.py` from the image directory to generate input BIN files. After inference, run `python3 <example-root>/scripts/draw_boxes.py` from the directory containing the result files to produce annotated images.

The notebook uses `npu-smi info -t board` to read `Chip Name` and `NPU Name` and construct `soc_version`. If multiple NPUs are available, set `NPU_ID` and `CHIP_ID` before running. You can also set `GITCODE_REPO_ROOT` to point to a custom repository root. See the [official ATC parameter reference](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/latest/devaids/atctool/atlasatcparam_16_0036.html) for details.

## Walkthrough

### 1. Prepare the YOLOv13 Model

1. Download the YOLOv13 weights.

   The `yolov13n.pt` weights are stored with Git LFS in the [Yolov13](https://ai.gitcode.com/hf_mirrors/atalaydenknalbant/Yolov13) model repository on GitCode. Download them using the example script:

   ```
   python3 scripts/download_weight.py --output=yolov13n.pt
   ```

   > **Note**: The script uses the Git LFS API without requiring a local git-lfs installation. If the download is unreliable, open the model repository in a browser and download the weights manually.

2. Install the YOLOv13 dependencies.

   YOLOv13 uses custom modules that the standard `ultralytics` package cannot load directly. Install the fork from the YOLOv13 source repository mirrored on GitCode:

   ```
   git clone --depth 1 https://gitcode.com/gh_mirrors/yo/yolov13.git

   pip3 uninstall ultralytics -y 2>/dev/null
   pip3 install --no-deps yolov13/

   pip3 install huggingface_hub seaborn py-cpuinfo
   ```

3. Export the ONNX model.

   ```python
   import torch
   from ultralytics import YOLO

   model = YOLO("yolov13n.pt")
   model.export(format="onnx", opset=11, imgsz=640)
   ```

   This produces `yolov13n.onnx`.

4. Use ATC to convert the ONNX model to an Ascend offline model (\*.om).

   ```
   atc --model=yolov13n.onnx --framework=5 --output=yolov13 \
       --soc_version=Ascend910A \
       --input_shape="images:1,3,640,640" \
       --output_type=FP32
   ```

   Put the generated `yolov13.om` file in the example's `model/` directory.

   **`--soc_version` parameter**: Select the Ascend AI processor model used for inference. Match it to the deployment hardware using the following commands:

   - **Atlas A2 Training/Inference and Atlas Training/Inference series**: Run `npu-smi info` and prepend `Ascend` to the **Name** field (for example, Name `910B4` gives soc_version `Ascend910B4`).
   - **Atlas A3 Training/Inference series**: Run `npu-smi info -t board -i <id> -c <chip_id>` and join **Chip Name** and **NPU Name** as `Chip Name_NPU Name` (for example, Chip Name `Ascend910B4` and NPU Name `1234` give `Ascend910B4_1234`). `id` is the device ID (listed by `npu-smi info -l`) and `chip_id` is the chip ID (listed by `npu-smi info -m`).
   - **Ascend 950 series**: Run `npu-smi info -t board -i <id>` and combine **Chip Name** and **NPU Name**. `id` is the device ID, listed by `npu-smi info -l`.

   See the [official ATC parameter reference](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/latest/devaids/atctool/atlasatcparam_16_0036.html) for details.

### 2. Prepare and Preprocess Test Images

1. Download test images from the YOLOv13 repository mirrored on GitCode and put them in `data/`:

   ```
   cd data/
   wget https://raw.gitcode.com/gh_mirrors/yo/yolov13/files/main/ultralytics/assets/bus.jpg
   ```

2. Run the preprocessing script in the image directory to convert JPG files to BIN:

   ```
   python3 ../scripts/preprocess.py
   cd ..
   ```

   The script scans for `*.jpg`, `*.jpeg`, `*.png`, and `*.bmp` files in the current directory, skipping `*_out.jpg` files. For each image it applies letterbox resizing to 640×640 with a fill value of 114, converts BGR to RGB, normalizes to [0, 1], converts HWC to CHW, and adds a batch dimension. It writes an FP32 BIN file of shape `[1, 3, 640, 640]` and `_info.txt` with `scale`, `pad_left`, `pad_top`, `orig_h`, and `orig_w` for mapping coordinates back during post-processing.

   > **Note**: If you see `ModuleNotFoundError: No module named 'cv2'`, install OpenCV:
   > - On aarch64 systems such as Atlas inference cards, use `opencv-python-headless`. It omits GUI dependencies and avoids libGLdispatch TLS allocation conflicts.
   >   ```
   >   pip3 install opencv-python-headless
   >   ```
   > - On x86_64 or when there is no TLS conflict, the standard `opencv-python` package also works.

## Build and Run

### 1. Build

```
bash scripts/build.sh
```

The script builds for the host architecture by default and produces `out/yolov13_main`. To cross-compile for an Atlas ARM target from an x86 host, install the cross-compiler and run `TARGET_KERNEL=arm bash scripts/build.sh`. The script will use `aarch64-linux-gnu-g++` to cross-compile. To explicitly build for the local x86 host, run `TARGET_KERNEL=x86 bash scripts/build.sh`.

### 2. Run

```
bash scripts/run.sh
```

`run.sh` converts the `--model=` and `--input=` arguments to absolute paths and runs `out/` from `yolov13_main`. Paths in the running application are relative to `out/`. Supported arguments:

| Parameter | Description |
|:---|:---|
| `--model=<path>` | OM model path, defaults to `../model/yolov13.om` |
| `--input=<path>` | Input file path, defaults to `../data/bus.bin` |
| `--warmup-runs=<N>` | Number of warmup runs excluded from measurements. Defaults to `0` and may be zero. |
| `--runs=<N>` | Number of measured runs. Defaults to `1` and must be at least one. |

For example:

```bash
bash scripts/run.sh --model=model/yolov13.om --input=data/bus.bin --warmup-runs=5 --runs=10
```

### 3. Expected Output

```
[INFO] acl init success
[INFO] set device success
[INFO] create context success
[INFO] create stream success
[INFO] load model ../model/yolov13.om success.
[INFO] start to process file: ../data/bus.bin
[INFO] BENCHMARK aclmdlExecute run=0 latency_us=1526
[INFO] Average aclmdlExecute latency: 1.526 ms
[INFO] detected 5 objects:
[INFO]   [0] bus (0.94)  bbox: [92,136,559,435]
[INFO]   [1] person (0.92)  bbox: [110,236,222,535]
[INFO]   [2] person (0.87)  bbox: [211,241,284,510]
[INFO]   [3] person (0.86)  bbox: [475,232,560,519]
[INFO]   [4] person (0.55)  bbox: [80,330,123,515]
[INFO] recognized persons: 4, vehicles: 1
[INFO] result saved to ../data/bus_result.txt
[INFO] YOLOv13 SAMPLE PASSED.
```

### 4. Visualize Detections (Optional)

From the example root, switch to the directory containing the result files and run:

```
cd data/
python3 ../scripts/draw_boxes.py
```

The script reads `<image-name>_result.txt` (one detection per line in the format `<label> <confidence> <x1> <y1> <x2> <y2>`). It uses the scale and padding in `_info.txt` to recover original image coordinates, draws boxes, and generates `<image-name>_out.jpg`.

## Multi-Stream Tuning

### Feature Overview

Starting with CANN Community Edition 9.2.0, GE can automatically assign execution streams within a graph to exploit parallelism across operators. For static-shape offline compilation, this example configures multi-stream execution with the ATC option `--multi_stream_parallel_mode` and generates a separate OM file for each candidate.

> **Note**: Multi-stream enhancement requires CANN Community Edition 9.2.0. On the [CANN downloads page](https://www.hiascend.com/cann/download?versionId=770&ids=d806%2Ch0501%2Ch0601%2Ch0703), select the package with these settings:
> - Release type: `Weekly`
> - Product series: A3
> - CPU architecture: AArch64
> - Operating system: openEuler
> - Installation: offline
> Follow the installation instructions on the download page.

| Value | Description |
|:---|:---|
| `cv` | Enables concurrent execution of Cube and Vector operators |
| `LoadBalance:N` | Uses load balancing to distribute all operators evenly across N streams |
| `MainStream:N` | Uses the main-stream algorithm: serial operators run on the main stream and parallelizable operators run on other streams |
| Unset | Leaves automatic multi-stream optimization disabled and serves as the default performance baseline |

`N` is an integer in `[1, 64]`. Performance may decline if the configured stream count exceeds available compute resources. See the [official `--multi_stream_parallel_mode` reference](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/latest/devaids/atctool/docs/zh/user_guides/atc_tools/CLI_options/--multi_stream_parallel_mode.md).

### Tuning Exercise

Using CANN Community Edition 9.2.0 or later, follow the Chapter 4 notebook to compile one OM file per candidate. For example, run `atc --model=yolov13n.onnx --framework=5 --output=./model/yolov13_cv --soc_version=<actual-model> --input_shape="images:1,3,640,640" --output_type=FP32 --multi_stream_parallel_mode=cv`. Use `--warmup-runs=10 --runs=90` for 100 inference runs, excluding the first 10 warmup runs. Compare mean `aclmdlExecute` latency over the 90 successful measured runs. Recommend the setting with the lowest mean latency for this environment and submit it in a PR using this format:

```text
--multi_stream_parallel_mode=LoadBalance:55
```

Keep the model architecture, input shape, `soc_version`, and warmup and measured run counts fixed. Vary only `--multi_stream_parallel_mode`.

## Additional Notes

- Detection results use the 80 COCO labels embedded in `kCocoLabels`.
- To process more images, extend `src/sample_yolov13.cpp` in `main()` in `inputFiles`.
- Adjust the confidence threshold (`kConfThresh`, default 0.25) and the NMS IoU threshold (`kIouThresh`, default 0.45) in `src/sample_yolov13.cpp`.
