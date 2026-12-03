# GE Graph Engine Development Tutorial Series

This tutorial is designed for beginners to the GE (Graph Engine), including model deployment engineers and inference application developers. It covers GE fundamental concepts, AscendIR graph construction, ATC offline compilation, ACL inference deployment, and GeSession online execution, helping developers understand GE's architectural positioning and end-to-end inference workflows.

The tutorial is organized by chapters, and each chapter contains the following components:
- Notebooks: Include course concepts and exercises, suitable for self-paced learning or instructor-led training. They can be run directly on the lightweight notebook environment provided by GitCode, or executed locally by setting up JupyterLab.
- answer: Reference solutions for the chapter exercises.

>- **Note:**
>- This tutorial focuses on user-facing capabilities of GE—specifically model compilation, execution, deployment, and extension development practices—without diving deep into GE's internal implementation details.
>- Course content is based on publicly available CANN/Ascend community documentation, the GE Graph Development Guide, the ATC User Guide, ACL inference development documentation, and related samples.
>- This tutorial is currently validated only on Atlas A2 series products. If you encounter issues on other products, you are welcome to open an issue or submit a PR to contribute. Environment requirements: CANN 9.0.0 or later on Linux with a configured CANN development environment (see the [CANN Download Page](https://www.hiascend.com/cann/download)); "Basic Concepts" does not require an NPU, whereas all other hands-on labs require an NPU or an Ascend cloud environment.

## Hardware and Software Requirements

| Item | Requirement |
| --- | --- |
| Supported Hardware | Atlas A2 Training/Inference series products |
| CANN Version | 9.0.0 or later |
| Python | 3.11 |

## Online Experience Environments

This tutorial supports the following online experience environments:

| Environment | Image Template / Version | Python Kernel | Description |
| --- | --- | --- | --- |
| cann-learning-hub Online Notebook | cann_9.0.0_py3.11-A2-arm | Python 3.11.15 | Click the "Try Online" links in the notebook tables below to launch and run directly |
| CANNLab Cloud Development Environment | cann_9.0.0_py3.11-A2-arm | Python 3.11.4 | Follow the [CANNLab Environment Experience Guide](https://gitcode.com/cann/cann-learning-hub/blob/master/docs/CANNLab_env_experience_guide.md) to create a CANNLab environment and run the notebooks |

> **Note:** For local offline execution, you must install the corresponding CANN software stack yourself; refer to the [CANN Installation Guide](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/900alpha003/softwareinstall/instg/atlasdeploy_03_0001.html).
> Notebooks are used for reading the tutorials and completing chapter exercises. Hands-on labs involving ATC compilation and ACL/GeSession execution must be run on a server equipped with an Ascend NPU or in an Ascend cloud environment (except for the "Basic Concepts" chapter, which does not require an NPU).



## GE Graph Engine Development Series (Quick Start)

### Chapter 1: Basic Concepts

| Notebook | Link | Status |
| --- | --- | --- |
| 1.1 Chapter Introduction | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/ge_development&scanFilePath=tutorials/ge_development/01_basic_concepts/01.01_chapter_intro.ipynb) | ✅ Published |
| 1.2 GE Positioning and Core Concepts | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/ge_development&scanFilePath=tutorials/ge_development/01_basic_concepts/01.02_ge_overview.ipynb) | ✅ Published |
| 1.3 AscendIR Fundamental Concepts | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/ge_development&scanFilePath=tutorials/ge_development/01_basic_concepts/01.03_ascend_ir.ipynb) | ✅ Published |
| 1.4 Chapter Exercises | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/ge_development&scanFilePath=tutorials/ge_development/01_basic_concepts/01.04_chapter_practice.ipynb) | ✅ Published |

### Chapter 2: Inference Workflows

| Notebook | Link | Status |
| --- | --- | --- |
| 2.1 Chapter Introduction | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/ge_development&scanFilePath=tutorials/ge_development/02_inference_workflow/02.01_chapter_intro.ipynb) | ✅ Published |
| 2.2 Offline Inference Workflow: ATC Compilation and ACL Inference | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/ge_development&scanFilePath=tutorials/ge_development/02_inference_workflow/02.02_offline_inference.ipynb) | ✅ Published |
| 2.3 Online Execution Workflow: GeSession Graph Construction and Execution | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/ge_development&scanFilePath=tutorials/ge_development/02_inference_workflow/02.03_online_execution.ipynb) | ✅ Published |
| 2.4 Chapter Exercises | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/ge_development&scanFilePath=tutorials/ge_development/02_inference_workflow/02.04_chapter_practice.ipynb) | ✅ Published |

## GE Graph Engine Development Series (Intermediate Development)

### Chapter 3: Graph Compilation

| Notebook | Link | Status |
| --- | --- | --- |
| 3.1 Chapter Introduction | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/ge_development&scanFilePath=tutorials/ge_development/03_graph_compilation/03.01_chapter_intro.ipynb) | ✅ Published |
| 3.2 Graph Construction and Inputs: AscendIR Construction and Parser | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/ge_development&scanFilePath=tutorials/ge_development/03_graph_compilation/03.02_graph_build_and_input.ipynb) | ✅ Published |
| 3.3 Compilation Configuration: Fusion, Precision, Buffer, Stream, and Other Options | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/ge_development&scanFilePath=tutorials/ge_development/03_graph_compilation/03.03_compilation_config.ipynb) | ✅ Published |
| 3.4 Compilation Artifacts: OM Structure, External Weights, SO in OM, and Model Caching | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/ge_development&scanFilePath=tutorials/ge_development/03_graph_compilation/03.04_compilation_output.ipynb) | ✅ Published |
| 3.5 Graph Compilation Extensions: Custom Operator Integration | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/ge_development&scanFilePath=tutorials/ge_development/03_graph_compilation/03.05_custom_op_integration.ipynb) | ✅ Published |
| 3.6 Graph Compilation Extensions: Custom Fusion Pass | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/ge_development&scanFilePath=tutorials/ge_development/03_graph_compilation/03.06_custom_fusion_pass.ipynb) | ✅ Published |
| 3.7 Chapter Exercises | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/ge_development&scanFilePath=tutorials/ge_development/03_graph_compilation/03.07_chapter_practice.ipynb) | ✅ Published |

### Chapter 4: Model Execution and Optimization

| Notebook | Link | Status |
| --- | --- | --- |
| 4.1 Chapter Introduction | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/ge_development&scanFilePath=tutorials/ge_development/04_model_execution_optimization/04.01_chapter_intro.ipynb) | ✅ Published |
| 4.2 Static-Shape Execution Flow: Full-Graph Sinking | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/ge_development&scanFilePath=tutorials/ge_development/04_model_execution_optimization/04.02_static_shape_execution.ipynb) | ✅ Published |
| 4.3 Dynamic-Shape Execution Flow: Host Scheduling | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/ge_development&scanFilePath=tutorials/ge_development/04_model_execution_optimization/04.03_dynamic_shape_execution.ipynb) | ✅ Published |
| 4.4 Static-Shape Execution Optimization Techniques | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/ge_development&scanFilePath=tutorials/ge_development/04_model_execution_optimization/04.04_static_shape_optimization.ipynb) | ✅ Published |
| 4.5 Dynamic-Shape Execution Optimization Techniques | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/ge_development&scanFilePath=tutorials/ge_development/04_model_execution_optimization/04.05_dynamic_shape_optimization.ipynb) | ✅ Published |
| 4.6 Chapter Exercises | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/ge_development&scanFilePath=tutorials/ge_development/04_model_execution_optimization/04.06_chapter_practice.ipynb) | ✅ Published |

## GE Graph Engine Development Series (Advanced Applications)

### Chapter 5: Practice and Troubleshooting

| Notebook | Link | Status |
| --- | --- | --- |
| 5.1 Chapter Introduction | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/ge_development&scanFilePath=tutorials/ge_development/05_practice_and_troubleshooting/05.01_chapter_intro.ipynb) | ✅ Published |
| 5.2 GE Integration with PyTorch: TorchAir Graph Mode | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/ge_development&scanFilePath=tutorials/ge_development/05_practice_and_troubleshooting/05.02_pytorch_integration.ipynb) | ✅ Published |
| 5.3 GE Integration with TensorFlow | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/ge_development&scanFilePath=tutorials/ge_development/05_practice_and_troubleshooting/05.03_tensorflow_integration.ipynb) | ✅ Published |
| 5.4 Common Troubleshooting Methodologies | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/ge_development&scanFilePath=tutorials/ge_development/05_practice_and_troubleshooting/05.04_troubleshooting.ipynb) | ✅ Published |
| 5.5 Chapter Exercises | [Try Online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=tutorials/ge_development&scanFilePath=tutorials/ge_development/05_practice_and_troubleshooting/05.05_chapter_practice.ipynb) | ✅ Published |
