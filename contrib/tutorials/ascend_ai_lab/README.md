![image.png](https://raw.gitcode.com/user-images/assets/10360319/3f467630-8dd6-427d-9662-2d5f76455daf/image.png 'image.png')

# Ascend AI Lab: Hands-On AI Development

## Course Overview

This course teaches Ascend AI developers to train lightweight image classifiers, train and tune YOLO detectors, deploy edge inference and custom postprocessing operators on Atlas 200I DK A2, fine-tune large models efficiently, and optimize operators. It consists of five hands-on chapters:

- Chapter 02. MobileNetV3 image classification. Study depthwise separable convolution, squeeze-and-excitation (SE), and h-swish. Train on Tiny ImageNet and port the workload to an NPU.
- Chapter 03. Single-device YOLO training and performance tuning. Prepare PASCAL VOC data, convert XML annotations to YOLO text format, train on a single Ascend NPU, tune AMP and warm-up, and identify bottlenecks with MSPROF. Multi-device DDP is an extension.
- Chapter 04. YOLO edge inference and custom operator integration. Convert YOLOv5s from ONNX to OM, run OM inference with PyACL, establish a CPU NMS baseline, develop the Ascend C operator YoloNmsCustom, integrate NPU postprocessing with ACLNN, and profile with MindStudio.
- Chapter 05. DeepSeek-LLM-7B LoRA fine-tuning. Use multiturn mental health dialogue with LoRA and SDPA or FlashAttention.
- Chapter 06. Operator optimization. Fuse Conv and BN and compare performance before and after optimization.

## Intended Audience

- Developers familiar with Python and PyTorch, including tensors, nn.Module, automatic differentiation, training loops, and DataLoader.
- Learners familiar with CNNs, Transformers, object detection, and the YOLO workflow.
- Learners who understand object detection postprocessing concepts, including candidate boxes, confidence, class scores, IoU, and NMS.
- Learners comfortable with Linux shells, Jupyter notebooks, and basic project layouts.
- Developers who want to train models, run edge inference, build custom operators, fine-tune models, and optimize performance on Ascend NPUs.

## Supported Hardware

- Ascend 910 / Ascend 910B / Ascend 910B3 / Ascend 910B4
- Atlas 200I DK A2 developer kit
- Ascend 310B4

## Verified Lab Environments

| Environment | Status | Notes |
| --- | --- | --- |
| CANNLab cloud development environment | ✅ | See the [CANNLab Environment Guide](../../../docs/CANNLab_env_experience_guide.md). Used in Chapters 02, 03, 05, and 06. Chapter 03 was verified for single-NPU YOLO training and MSPROF analysis. NPU image template: `cann_9.0.0 py3.11-A2-arm`. Python kernel: 3.11.4. |
| Atlas 200I DK A2 development board | ✅ | Used for edge inference and custom operator integration in Chapter 04. The verified workflow uses Ascend 310B4, CANN Toolkit 8.0.RC1, PyACL, ATC, msopgen, opc, ACLNN, and msprof or MindStudio Profiling. |

## Course Outline

### Chapter 02. MobileNetV3 Image Classification

| Notebook | Link | Status |
| --- | --- | --- |
| 2.1 Chapter Overview | [02.01_chapter_intro.ipynb](./02_mobilenetv3_image_classification/02.01_chapter_intro.ipynb) | ✅ Published |
| 2.2 Environment Setup | [02.02_environment_setup.ipynb](./02_mobilenetv3_image_classification/02.02_environment_setup.ipynb) | ✅ Published |
| 2.3 Dataset Exploration | [02.03_dataset_exploration.ipynb](./02_mobilenetv3_image_classification/02.03_dataset_exploration.ipynb) | ✅ Published |
| 2.4 Model Architecture | [02.04_model_structure.ipynb](./02_mobilenetv3_image_classification/02.04_model_structure.ipynb) | ✅ Published |
| 2.5 Training Pipeline | [02.05_training_pipeline.ipynb](./02_mobilenetv3_image_classification/02.05_training_pipeline.ipynb) | ✅ Published |
| 2.6 Training Lab | [02.06_training_practice.ipynb](./02_mobilenetv3_image_classification/02.06_training_practice.ipynb) | ✅ Published |
| 2.7 Evaluation and Inference | [02.07_evaluation_and_inference.ipynb](./02_mobilenetv3_image_classification/02.07_evaluation_and_inference.ipynb) | ✅ Published |
| 2.8 Porting to the NPU | [02.08_npu_migration.ipynb](./02_mobilenetv3_image_classification/02.08_npu_migration.ipynb) | ✅ Published |
| 2.9 Chapter Exercise | [02.09_chapter_test.ipynb](./02_mobilenetv3_image_classification/02.09_chapter_test.ipynb) | ✅ Published |

### Chapter 03. Single-Device YOLO Training and Performance Tuning

| Notebook | Link | Status |
| --- | --- | --- |
| 3.1 Lab Overview and Environment Setup | [03.01_chapter_intro.ipynb](./03_YOLO_Training_Ascend/03.01_chapter_intro.ipynb) | ✅ Published |
| 3.2 PASCAL VOC Preparation and YOLO Configuration | [03.02_dataset_preparation_and_yolo_config.ipynb](./03_YOLO_Training_Ascend/03.02_dataset_preparation_and_yolo_config.ipynb) | ✅ Published |
| 3.3 Single-NPU Launch and DDP Extension | [03.03_single_npu_launch_and_ddp_extension.ipynb](./03_YOLO_Training_Ascend/03.03_single_npu_launch_and_ddp_extension.ipynb) | ✅ Published |
| 3.4 Training Code Structure | [03.04_training_code_structure.ipynb](./03_YOLO_Training_Ascend/03.04_training_code_structure.ipynb) | ✅ Published |
| 3.5 Automatic Mixed Precision and Warm-Up Tuning | [03.05_amp_warmup_tuning.ipynb](./03_YOLO_Training_Ascend/03.05_amp_warmup_tuning.ipynb) | ✅ Published |
| 3.6 Single-NPU Training Lab | [03.06_single_npu_training_practice.ipynb](./03_YOLO_Training_Ascend/03.06_single_npu_training_practice.ipynb) | ✅ Published |
| 3.7 Profiling with MSPROF and Identifying Bottlenecks | [03.07_msprof_profiling_and_chapter_test.ipynb](./03_YOLO_Training_Ascend/03.07_msprof_profiling_and_chapter_test.ipynb) | ✅ Published |

### Chapter 04. YOLO Edge Inference and Custom Operator Integration

| Notebook | Link | Status |
| --- | --- | --- |
| 4.1 Development Board Overview and Setup | [04.01_chapter_intro.ipynb](./04_YOLO_Edge_TBE_Ascend/04.01_chapter_intro.ipynb) | ✅ Published |
| 4.2 YOLO Model Preparation and OM Conversion | [04.02_yolo_model_preparation_and_om_conversion.ipynb](./04_YOLO_Edge_TBE_Ascend/04.02_yolo_model_preparation_and_om_conversion.ipynb) | ✅ Published |
| 4.3 Edge Inference with PyACL and OM Models | [04.03_pyacl_om_inference.ipynb](./04_YOLO_Edge_TBE_Ascend/04.03_pyacl_om_inference.ipynb) | ✅ Published |
| 4.4 YOLO Postprocessing and the CPU NMS Baseline | [04.04_yolo_postprocess_cpu_nms_baseline.ipynb](./04_YOLO_Edge_TBE_Ascend/04.04_yolo_postprocess_cpu_nms_baseline.ipynb) | ✅ Published |
| 4.5 Developing a Custom NMS Postprocessing Operator for YOLO | [04.05_yolo_nms_custom_operator_development.ipynb](./04_YOLO_Edge_TBE_Ascend/04.05_yolo_nms_custom_operator_development.ipynb) | ✅ Published |
| 4.6 NPU Postprocessing Integration and Heterogeneous Offload | [04.06_npu_postprocess_integration_offload.ipynb](./04_YOLO_Edge_TBE_Ascend/04.06_npu_postprocess_integration_offload.ipynb) | ✅ Published |
| 4.7 Latency Comparison and MindStudio Profiling | [04.07_latency_comparison_and_profiling.ipynb](./04_YOLO_Edge_TBE_Ascend/04.07_latency_comparison_and_profiling.ipynb) | ✅ Published |
| 4.8 Deployment Validation and Troubleshooting | [04.08_deployment_validation_and_chapter_test.ipynb](./04_YOLO_Edge_TBE_Ascend/04.08_deployment_validation_and_chapter_test.ipynb) | ✅ Published |

### Chapter 05. Fine-Tuning DeepSeek-LLM-7B with LoRA

| Notebook | Link | Status |
| --- | --- | --- |
| 5.1 Chapter Overview | [05.01_chapter_intro.ipynb](./05_deepseek_lora_finetune/05.01_chapter_intro.ipynb) | ✅ Published |
| 5.2 Environment Setup and Model Loading | [05.02_environment_and_model_loading.ipynb](./05_deepseek_lora_finetune/05.02_environment_and_model_loading.ipynb) | ✅ Published |
| 5.3 Data Exploration and Preprocessing | [05.03_data_exploration.ipynb](./05_deepseek_lora_finetune/05.03_data_exploration.ipynb) | ✅ Published |
| 5.4 LoRA Fine-Tuning | [05.04_lora_training.ipynb](./05_deepseek_lora_finetune/05.04_lora_training.ipynb) | ✅ Published |
| 5.5 Model Evaluation and Dialogue Testing | [05.05_evaluation_and_dialogue_test.ipynb](./05_deepseek_lora_finetune/05.05_evaluation_and_dialogue_test.ipynb) | ✅ Published |
| 5.6 Long-Dialogue Testing | [05.06_long_dialogue_test.ipynb](./05_deepseek_lora_finetune/05.06_long_dialogue_test.ipynb) | ✅ Published |
| 5.7 Chapter Exercise | [05.07_chapter_test.ipynb](./05_deepseek_lora_finetune/05.07_chapter_test.ipynb) | ✅ Published |

### Chapter 06. Operator Optimization Lab

| Notebook | Link | Status |
| --- | --- | --- |
| 6.1 Chapter Overview | [06.01_chapter_intro.ipynb](./06_operator_optimization/06.01_chapter_intro.ipynb) | ✅ Published |
| 6.2 Lab Overview | [06.02_experiment_overview.ipynb](./06_operator_optimization/06.02_experiment_overview.ipynb) | ✅ Published |
| 6.3 Operator Profiling | [06.03_operator_analysis.ipynb](./06_operator_optimization/06.03_operator_analysis.ipynb) | ✅ Published |
| 6.4 Baseline Benchmark | [06.04_baseline_benchmark.ipynb](./06_operator_optimization/06.04_baseline_benchmark.ipynb) | ✅ Published |
| 6.5 Conv and BN Fusion | [06.05_conv_bn_fusion.ipynb](./06_operator_optimization/06.05_conv_bn_fusion.ipynb) | ✅ Published |
| 6.6 Performance Comparison and Conclusions | [06.06_comparison_and_conclusion.ipynb](./06_operator_optimization/06.06_comparison_and_conclusion.ipynb) | ✅ Published |
| 6.7 Chapter Exercise | [06.07_chapter_test.ipynb](./06_operator_optimization/06.07_chapter_test.ipynb) | ✅ Published |

## Course Materials

| No. | Topic | Coverage | Slides |
|---|---|---|---|
| 02 | MobileNetV3 Image Classification | Architecture, training, evaluation, and NPU porting | [02_mobilenetv3_image_classification.pptx](./slides/02_mobilenetv3_image_classification.pptx) |
| 03 | Single-Device YOLO Training and Performance Tuning | Data processing, single-device training, performance tuning, and exercises | [03_YOLO_Training_Ascend.pptx](./slides/03_YOLO_Training_Ascend.pptx) |
| 04 | YOLO Edge Inference and Custom Operator Integration | Model conversion, edge inference, custom NMS development, and profiling | [04_YOLO_Edge_TBE_Ascend.pptx](./slides/04_YOLO_Edge_TBE_Ascend.pptx) |
| 05 | DeepSeek LoRA Fine-Tuning | LoRA fundamentals, SFTTrainer training, and dialogue testing | [05_deepseek_lora_finetune.pptx](./slides/05_deepseek_lora_finetune.pptx) |
| 06 | Operator Optimization Lab | Conv and BN fusion, lab steps, and performance comparison | [06_operator_optimization.pptx](./slides/06_operator_optimization.pptx) |



## Usage Notes

- Each chapter stores reference solutions in `answer`, illustrations in `images`, and project source code in `src`.
- Notebook commands use the current chapter directory as their working directory. If your environment uses a different layout, check the CANN environment variables, dataset and model paths, and custom OPP installation path first.
