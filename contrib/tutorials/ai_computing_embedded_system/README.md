![Intelligent Embedded Systems with Ascend CANN](./images/readme_cover.png)

------

## Course Overview

This full-stack engineering course uses Huawei Ascend AI processors to teach embedded AI development, from hardware and operating systems to deep learning and deployment. Eight modules cover intelligent systems, hardware, operating systems, deep learning, deployment, computer vision, speech and language processing, and robotics. Lectures and hands-on labs connect processors, software, computation, and interconnects. The course emphasizes hardware–software co-design and engineering practice using the Ascend stack. Each chapter has lecture and lab notebooks and complements the corresponding Huawei ICT Academy material. Using CANN and Ascend C, students train, optimize, and convert models for edge deployment on Ascend NPUs.

## Intended Audience

Basic C, C++, or Python and familiarity with deep learning are recommended. The course introduces Ascend CANN programming as needed. It can support embedded AI and intelligent systems courses in computing, AI, electronics, automation, and intelligent engineering.

- Learners interested in full-stack embedded AI development on Ascend.
- Learners who know deep learning and want to study lightweight models, quantization, pruning, distillation, and edge deployment.
- Learners interested in Huawei Ascend, the CANN heterogeneous computing architecture, and Ascend C operator development.
- Learners who want to build computer vision, speech and language processing, and robotics systems.

## Learning Objectives

- Design an intelligent system and explain its architecture across the development workflow.
- Operate Ascend hardware, develop applications using its interfaces, and debug drivers.
- Design and train deep learning models and optimize them through quantization, pruning, and knowledge distillation.
- Convert, deploy, and tune models with CANN on Ascend hardware.
- Develop and integrate computer vision, natural language processing, and robotics systems.

## Supported Hardware

| Hardware | Validation status |
| --- | --- |
| Atlas A2 series (Ascend 910B3) | ✅ Verified |
| Orange Pi AI Pro development board (Ascend 310B) | ✅ Verified |

Verified software version: CANN 9.0.0.

## Verified Online Lab Environment

- CANNLab cloud development environment
  - NPU image template: `cann_9.0.0_py3.11-A2-arm`
  - Instance specification: `1*NPU 910B3 16vCPUs 32GiB`
  - Python kernel: Python 3.11.15

See the [CANNLab Environment Guide](https://gitcode.com/cann/cann-learning-hub/blob/master/docs/CANNLab_env_experience_guide.md) for setup and usage instructions.

## Course Outline

### Chapter 1. Introduction to Intelligent Systems

**Lectures**

| Lecture | Overview | Link |
| --- | --- | --- |
| Lecture 1. Introduction to Intelligent Systems | Definitions, purpose, system layers, and applications. Core components include processors, software, computation, and interconnects. Includes an introduction to Ascend 910, development workflows, and emerging hardware, software, algorithm, and communication technologies. | [Open](./01_ai_sys_intro/Lecture1/Lecture1_intelligent_system_overview.ipynb) |

**Labs**

| Lab | Overview | Environment | Link |
| --- | --- | --- | --- |
| Lab 1.1 Setting Up and Testing CANNLab | Use the preconfigured CANNLab environment to explore essential Ascend edge development tasks. | CANNLab | [Open](./01_ai_sys_intro/Lab1_1/lab1.1_cann_env_setup_test.ipynb) |
| Lab 1.2 Installing and Booting an Orange Pi System Image | Flash the Orange Pi AI Pro system image, complete the first boot, configure networking, and verify basic operation. | Development board | [Open](./01_ai_sys_intro/Lab1_2/lab1.2_orangepi_burn_and_run.ipynb) |

### Chapter 2. Intelligent Hardware Systems

**Lectures**

| Lecture | Overview | Link |
| --- | --- | --- |
| Lecture 2. Intelligent Hardware Systems | Systems on chip, CPUs, accelerator coprocessors (NPUs, GPUs, DSPs, and FPGAs), memory, and common interfaces. Introduces Ascend hardware, the Da Vinci AI processor architecture, and Ascend development platforms. | [Open](./02_hw_sys/Lecture2/Lecture2_intelligent_hardware_system.ipynb) |

**Labs**

| Lab | Overview | Environment | Link |
| --- | --- | --- | --- |
| Lab 2.1 Ascend Embedded AI Development Fundamentals | Explore the fundamentals of embedded AI development on Ascend in an online lab. | CANNLab | [Open](./02_hw_sys/Lab2_1/lab2.1_ascend_embedded_ai_basic_lab.ipynb) |
| Lab 2.2 Testing the Orange Pi Environment and Deploying an Application | Inspect board hardware, verify the environment, and deploy an application. | Development board | [Open](./02_hw_sys/Lab2_2/lab2.2_ascend_orangepi_env_test.ipynb) |

### Chapter 3. Operating Systems for Intelligent Devices

**Lectures**

| Lecture | Overview | Link |
| --- | --- | --- |
| Lecture 3. Operating Systems for Intelligent Devices | Embedded operating systems, the four-layer Ascend software architecture, the dual-track OS strategy, Linux boot and kernel customization, three driver development approaches, wiringOP interfaces, NPU-SMI, system builds, application development, Git, and heterogeneous computing with PyTorch and torch_npu. | [Open](./03_ai_os/Lecture3/Lecture3_what_is_embedded_os.ipynb) |

**Labs**

| Lab | Overview | Environment | Link |
| --- | --- | --- | --- |
| Lab 3.1 Simulating Coordinated GPIO Driver and CANN Runtime Control | Control GPIO peripherals with libgpiod and use the CANN Runtime API for AI computation. Practice scheduling and coordinating hardware resources in simulation. | CANNLab | [Open](./03_ai_os/Lab3_1/lab3.1_cann_gpio_control_sim.ipynb) |
| Lab 3.2 Orange Pi GPIO Driver and SPI Loopback Testing | Develop a GPIO driver and test SPI loopback on an Orange Pi AI Pro. | Development board | [Open](./03_ai_os/Lab3_2/lab3.2_orange_pi_driver.ipynb) |
| Lab 3.3 CANN Fundamentals | Examine how CANN, the operating system, and drivers interact and study the four-layer CANN stack. Identify the NPU, verify the environment, use ACL, and check the Orange Pi software version. | CANNLab and development board | [Open](./03_ai_os/Lab3_3/lab3.3_cann_os_driver.ipynb) |

### Chapter 4. Deep Learning Development for Intelligent Systems

**Lectures**

| Lecture | Overview | Link |
| --- | --- | --- |
| Lecture 4. Deep Learning Development | Deep learning architectures, model design and implementation, and the model training workflow. | [Open](./04_dl_dev/Lecture4/Lecture4_deep_learning_development.ipynb) |

**Labs**

| Lab | Overview | Environment | Link |
| --- | --- | --- | --- |
| Lab 4.1 Lightweight Deep Learning Architectures | Design efficient networks that reduce parameter counts and computation while retaining accuracy for edge AI deployment. | CANNLab | [Open](./04_dl_dev/Lab4_1/lab4.1_lightweight_deep_learning_experiment.ipynb) |
| Lab 4.2 Deep Learning Model Quantization | Practice dynamic post-training quantization (PTQ), static PTQ, and quantization-aware training (QAT) on Ascend 910B hardware. | CANNLab | [Open](./04_dl_dev/Lab4_2/lab4.2_dl_network_quantization.ipynb) |
| Lab 4.3 Network Pruning | Apply L1 unstructured pruning, fine-tune to recover accuracy, and combine pruning with QAT and INT8 conversion. | CANNLab | [Open](./04_dl_dev/Lab4_3/lab4.3_dl_network_pruning.ipynb) |
| Lab 4.4 Knowledge Distillation | Train a teacher network, design a distillation loss using hard and soft labels, train the student network, and compare it with a baseline. | CANNLab | [Open](./04_dl_dev/Lab4_4/lab4.4_dl_network_distillation.ipynb) |
| Lab 4.5 Deploying a Deep Learning Model on Orange Pi | Combine lightweight design, quantization, pruning, and distillation in a complete workflow from training to inference on Orange Pi AI Pro. | Development board | [Open](./04_dl_dev/Lab4_5/lab4.5_dl_network_orangepi.ipynb) |

### Chapter 5. Intelligent System Deployment

**Lectures**

| Lecture | Overview | Link |
| --- | --- | --- |
| Lecture 5. Intelligent System Deployment | Deployment approaches and workflows, CANN architecture and components, an end-to-end deployment case study, model optimization, and inference validation with AscendCL. | [Open](./05_deploy/Lecture5/lecture5_intelligent_system_deployment.ipynb) |

**Labs**

| Lab | Overview | Environment | Link |
| --- | --- | --- | --- |
| Lab 5.1 Custom Ascend C Operator Development | Four progressive experiments introduce the core concepts and programming patterns of Ascend C operator development. | CANNLab | [Open](./05_deploy/Lab5_1/lab5.1_ascendc_CANN_operator.ipynb) |
| Lab 5.2 Developing Basic Ascend C Operators on Orange Pi | Study, run, and verify four progressive operator examples using Python and torch_npu on an Orange Pi board with Ascend 310B3. | Development board | [Open](./05_deploy/Lab5_2/lab5.2_ascendc_basic_operator_orangepi.ipynb) |
| Lab 5.3 Converting and Validating ONNX Models as OM in CANNLab | Use SimpleCNN with MNIST to convert ONNX to OM with ATC and run inference through AscendCL. Compare deployment across model formats. | CANNLab | [Open](./05_deploy/Lab5_3/lab5.3_cann_sandbox_onnx_to_om.ipynb) |
| Lab 5.4 OM Model Conversion and Handwritten Digit Recognition on Orange Pi | Convert an MNIST digit recognition model with ATC and run edge inference with ACL. | Development board | [Open](./05_deploy/Lab5_4/lab5.4_orangepi_om_model_conversion.ipynb) |

### Chapter 6. Computer Vision Systems Development

**Lectures**

| Lecture | Overview | Link |
| --- | --- | --- |
| Lecture 6. Computer Vision Systems Development | Vision system fundamentals and workflows, DVPP and AIPP preprocessing, deployment from PyTorch to ONNX to OM, inference on Ascend NPUs, and performance comparisons across four inference paths. | [Open](./06_vision_dev/Lecture6/Lecture6_vision_system_dev.ipynb) |

**Labs**

| Lab | Overview | Environment | Link |
| --- | --- | --- | --- |
| Lab 6.1 Image and Video Processing with DVPP and AIPP | Use hardware-accelerated video and AI preprocessing and compare OpenCV on the CPU with DVPP on the NPU. | CANNLab | [Open](./06_vision_dev/Lab6_1/lab6.1_dvpp_aipp_cann.ipynb) |
| Lab 6.2 YOLO Object Detection and DeepSort Tracking with DVPP and AIPP | Deploy YOLOv8 and DeepSort multi-object tracking using DVPP video decoding and AIPP preprocessing acceleration. | CANNLab | [Open](./06_vision_dev/Lab6_2/lab6.2_dvpp_aipp_yolo_deepsort_cann.ipynb) |
| Lab 6.3 YOLO Image and Video Object Detection on Orange Pi | Deploy YOLOv8 at the edge for still images, video files, and live USB camera input with HDMI output. | Development board | [Open](./06_vision_dev/Lab6_3/lab6.3_dvpp_aipp_yolo_orangepi.ipynb) |

### Chapter 7. Speech and Language Processing

**Lectures**

| Lecture | Overview | Link |
| --- | --- | --- |
| Lecture 7. Speech and Language Processing | Speech systems, audio acquisition and preprocessing, speech recognition and synthesis, natural language understanding (NLU), LLM deployment on Ascend, speech processing labs, tuning, and configuration. | [Open](./07_nlp_dev/Lecture7/Lecture7_intelligent_speech_nlp.ipynb) |

**Labs**

| Lab | Overview | Environment | Link |
| --- | --- | --- | --- |
| Lab 7.1 Training a Lightweight Embedded LLM | Fine-tune Qwen1.5-0.5B-Chat with low-rank adaptation (LoRA), including dataset preparation, configuration, training, and evaluation. | CANNLab | [Open](./07_nlp_dev/Lab7_1/lab7.1_cann_sandbox_lora_train.ipynb) |
| Lab 7.2 Deploying and Testing a Lightweight Embedded LLM | Deploy and test the LoRA-fine-tuned model from the training lab and verify inference. | CANNLab | [Open](./07_nlp_dev/Lab7_2/lab7.2_cann_sandbox_lora_deploy.ipynb) |
| Lab 7.3 Deploying Qwen1.5-0.5B on Orange Pi | Export Qwen1.5-0.5B-Chat to ONNX, compile it to OM with ATC, and run inference with AscendCL. | Development board | [Open](./07_nlp_dev/Lab7_3/lab7.3_nlp_deploy_orangepi.ipynb) |

### Chapter 8. Robotics Systems Development

**Lectures**

| Lecture | Overview | Link |
| --- | --- | --- |
| Lecture 8. Robotics Systems Development | Robot system fundamentals, closed-loop differential-drive control, ROS 2 topics, and SLAM with multi-sensor fusion, lidar, and Nav2 navigation. | [Open](./08_robot_dev/Lecture8/Lecture8_robot_system_overview.ipynb) |

**Labs**

| Lab | Overview | Environment | Link |
| --- | --- | --- | --- |
| Lab 8.1 Robot Obstacle Avoidance with Deep Reinforcement Learning | Formulate a Markov decision process, implement Dueling DQN, and train and run inference on an Ascend NPU. | CANNLab | [Open](./08_robot_dev/Lab8_1/lab8.1_drl_obstacle_avoidance.ipynb) |
| Lab 8.2 Robotics Development on the CANN Cloud Platform | Implement the perception, mapping, planning, control, and learning workflow in cloud simulation and compare performance with Ascend NPU acceleration. | CANNLab | [Open](./08_robot_dev/Lab8_2/lab8.2_cloud_robot_demo.ipynb) |
| Lab 8.3 Embedded Robotics on Orange Pi | Use ROS 2 and an Ascend-powered Orange Pi for motion control, SLAM mapping, localization, and autonomous navigation. | Development board | [Open](./08_robot_dev/Lab8_3/lab8.3_ascend_orangepi_experiment.ipynb) |

## Course Slides

Download the course slides as PDFs:

| Slides | Chapter | Link |
| --- | --- | --- |
| Introduction to Intelligent Systems | 1 | [Download PDF](https://www.qmpan.com/f/kDpgH3/Chapter1_Intelligent_Systems_Overview.pdf) |
| Intelligent Hardware Systems | 2 | [Download PDF](https://www.qmpan.com/f/0ldPSe/Chapter2_Intelligent_Hardware_System.pdf) |
| Operating Systems for Intelligent Devices | 3 | [Download PDF](https://www.qmpan.com/f/bwL5F0/Chapter3_Intelligent_Software_Operating_System.pdf) |
| Deep Learning Development | 4 | [Download PDF](https://www.qmpan.com/f/JwNJID/Chapter4_Deep_Learning_Development.pdf) |
| Intelligent System Deployment | 5 | [Download PDF](https://www.qmpan.com/f/zLjghm/Chapter5_Intelligent_System_Deployment_and_Implementation.pdf) |
| Computer Vision Systems Development | 6 | [Download PDF](https://www.qmpan.com/f/w4O2HQ/Chapter6_Intelligent_Vision_System_Development.pdf) |
| Speech Systems Development | 7 | [Download PDF](https://www.qmpan.com/f/VwNosG/Chapter7_Intelligent_Speech_System_Development.pdf) |
| Robotics Systems Development | 8 | [Download PDF](https://www.qmpan.com/f/y4RXt8/Chapter8_Intelligent_Robot_System_Development.pdf) |

## Course Developers

Associate Professors Sheng Bi and Min Dong

## Dependency Versions

| Package | Recommended version | Notes |
|--------|----------|------|
| torch | 2.4.0 | Compatible with torch_npu |
| torchvision | 0.19.0 | Use with torch 2.4.0 to avoid a missing `torchvision::nms` operator. |
| transformers | 4.39.3 | Compatible with Qwen1.5 |
| numpy | <2.0 | Some CANN APIs are incompatible with NumPy 2.x. |
| onnxscript | latest | Required for ONNX export in Lecture 4 and Lab 8.1. |

> **Compatibility**. The combination of torch 2.12.0 and torchvision 0.22.1 results in a missing `torchvision::nms` operator.
> Use the recommended versions above.
