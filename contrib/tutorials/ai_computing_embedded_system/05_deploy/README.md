# Chapter 5. Intelligent System Deployment

This chapter covers deployment strategies, the CANN architecture and its components, and Ascend C operator development. The labs span operator implementation, model conversion, and deployment.

## Lectures

| Lecture | Overview | Link |
| --- | --- | --- |
| Lecture 5. Intelligent System Deployment | Deployment approaches and workflows, CANN architecture and components, an end-to-end deployment case study, model optimization, and inference validation with AscendCL. | [Open](./Lecture5/lecture5_intelligent_system_deployment.ipynb) |

### Lecture Outline

- 1. Deployment approaches
- 2. Deployment workflow
- 3. CANN heterogeneous computing architecture
- 4. Core CANN components
- 5. CANN case study: end-to-end model deployment
- 6. Deep learning model optimization
- 7. Hands-on AscendCL inference validation

## Labs

| Lab | Overview | Environment | Link |
| --- | --- | --- | --- |
| Lab 5.1 Custom Ascend C Operator Development | Four progressive experiments introduce the core concepts and programming patterns of Ascend C operator development. | CANNLab | [Open](./Lab5_1/lab5.1_ascendc_CANN_operator.ipynb) |
| Lab 5.2 Developing Basic Ascend C Operators on Orange Pi | Study, run, and verify four progressive operator examples using Python and torch_npu on an Orange Pi board with Ascend 310B3. | Development board | [Open](./Lab5_2/lab5.2_ascendc_basic_operator_orangepi.ipynb) |
| Lab 5.3 Converting and Validating ONNX Models as OM in CANNLab | Use SimpleCNN with MNIST to convert ONNX to OM with ATC and run inference through AscendCL. Compare deployment across model formats. | CANNLab | [Open](./Lab5_3/lab5.3_cann_sandbox_onnx_to_om.ipynb) |
| Lab 5.4 OM Model Conversion and Handwritten Digit Recognition on Orange Pi | Convert an MNIST digit recognition model with ATC and run edge inference with ACL. | Development board | [Open](./Lab5_4/lab5.4_orangepi_om_model_conversion.ipynb) |

## Slides

- [Chapter 5. Intelligent System Deployment (PDF)](https://www.qmpan.com/f/zLjghm/Chapter5_Intelligent_System_Deployment_and_Implementation.pdf)
