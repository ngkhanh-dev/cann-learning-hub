[![Project-Based AI Security Case Studies](./01_threat_detect/images//first.png)](https://e.huawei.com/cn/talent/learning/#/zone?customizedZoneId=vna8_362dTFq_hF6GD9wHUAfG6k)

------

## Course Overview

This introductory course on **AI security** uses modular labs to cover environment setup, AI-based threat detection, model backdoors and defenses, and face forgery. Nine labs progress from foundational projects to intermediate projects and challenges. They introduce common security scenarios, core modeling techniques, and how to evaluate attacks and defenses in a controlled setting.

The labs use the Huawei Ascend AI ecosystem, including CANN, MindSpore, online Jupyter notebooks, and AI compute resources. Students train models, optimize inference, assess attacks and defenses, and detect generative forgeries.

The course comprises **16 class hours**.

## Intended Audience

The course is designed for beginners. Basic Python reading skills are helpful and can also be learned during the labs.

- Students interested in AI security who are new to AI, deep learning, or cybersecurity.
- Beginners learning to use Ascend NPUs, CANN, and MindSpore.
- Learners who want practical experience with threat detection, model backdoors and defenses, and face forgery.
- Students preparing for Huawei ICT Academy coursework, practical training, projects, or competitions.

## Learning Objectives

- Explain basic AI security concepts, common scenarios, and experimental workflows.
- Set up a basic CANN and MindSpore lab environment.
- Train models, run inference, and analyze results in online Jupyter notebooks.
- Explain how CNNs, ResNet, GANs, ProGAN, and StyleGAN are used in security research.
- Perform basic AI-based threat detection tasks such as detecting ransomware and malicious encrypted traffic.
- Explain model backdoors and assess the BadNets example in a controlled lab.
- Describe Neural Cleanse backdoor detection and BNP pruning as a defense.
- Describe face forgery generation and detection and identify security risks associated with generative AI.
- Analyze AI security experiments, isolate issues, and evaluate results.

## Supported Hardware

| Hardware | Validation status |
| ------------------------ | -------- |
| Ascend NPU (1 × 910C) | ✅ Verified |

Compute resources: `40 vCPUs, 240 GiB`.

Primary software: CANN, MindSpore, and online Jupyter notebooks.

## Verified Online Lab Environment

- CANNLab cloud development environment
  - NPU image template: `cann_9.0.0-py3.11-A3-arm-20260608`
  - Instance specification: `1 × NPU 910C, 40 vCPUs, 240 GiB`
  - Primary software: CANN, MindSpore, and online Jupyter notebooks

CANNLab provides a preconfigured Ascend NPU environment with drivers, dependencies, and compute resources. See the [CANNLab Environment Guide](https://gitcode.com/cann/cann-learning-hub/blob/master/docs/CANNLab_env_experience_guide.md) for setup and usage instructions.

## Course Outline

### Chapter 1. Foundational Project on AI-Based Threat Detection

- 01.01 Lab Environment Setup
- 01.02 Ransomware Detection
- 01.03 Malicious Encrypted Traffic Detection

### Chapter 2. Intermediate Project on AI Model Backdoors and Defenses

- 02.01 BadNets Backdoor Case Study
- 02.02 Neural Cleanse Backdoor Detection
- 02.03 BNP Pruning Defense

### Chapter 3. Face Forgery Challenge

- 03.01 Face Generation with ProGAN
- 03.02 Face Generation with StyleGAN
- 03.03 Face Forgery Detection
