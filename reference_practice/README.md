# CANN Reference Practices

This directory collects hands-on examples for the core areas of Ascend CANN (Compute Architecture for Neural Networks).

## Examples

| Tutorial | Description | Link | Status |
|----------|----------|----------|------|
| Operator optimization for online inference in PyTorch | An end-to-end example, from identifying operators that need optimization to integrating the optimized operators into the model | [pytorch_online_inference_operator_optimize](./pytorch_online_inference_operator_optimize) | ✅ Published |
| Model inference optimization | Profile a real model and develop a fused operator to optimize end-to-end model performance | [model_inference_optimization](./model_inference_optimization) | ✅ Published |
| YOLOv13 offline inference application | Use the ACL C++ API for YOLOv13 offline inference, object detection post-processing, and multi-stream performance tuning | [yolov13_offline_inference](./yolov13_offline_inference) | ✅ Published |
| AI application development | Build AI applications with CANNLab and locally deployed NPU models, including an end-to-end RAG knowledge-base question-answering example | [ai_application_development](./ai_application_development) | ✅ RAG validated |

## Usage

1. Follow the link to each published example for documentation, sample code, and step-by-step instructions.
2. Tutorials in development will be updated as work progresses.
3. Consult each example for its hardware, CANN version, and Python requirements. For offline use, install the matching versions locally.

## Feedback

If you encounter a problem while working through an example:

- Open an issue in this repository.
- Contact Ascend Developer Community technical support.
