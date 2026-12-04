# Hands-On Recommender Systems with Torch-RecHub

This directory, `contrib/tutorials/torch-rechub`, contains NPU labs adapted from the Torch-RecHub recommender system tutorials. They cover CTR ranking, sequential interest modeling, candidate retrieval, multitask learning, experiment tracking, model export, and inference validation.

Original tutorials: [Torch-RecHub tutorials](https://github.com/datawhalechina/torch-rechub/tree/main/tutorials)

## Migration Notes

The notebooks retain the code organization and execution flow from [datawhalechina/torch-rechub](https://github.com/datawhalechina/torch-rechub). This adaptation includes the following changes:

- The tutorials are located in the community contribution directory at `contrib/tutorials/torch-rechub`.
- Each notebook begins with a migration note identifying the original tutorial and its location in this repository.
- Images previously attached to the notebooks are stored in `images/` and referenced with relative paths for rendering on code hosting platforms and local Markdown previews.
- This README lists the tutorials, runtime dependencies, and migration details.
- The additional `10_NPU_DIN_Inference_MultiInstance_CoreControl.ipynb` notebook and its companion Python script demonstrate parallel inference with multiple instances and TorchAir whole-graph AI Core allocation on Ascend NPUs.

## Directory Structure

```text
contrib/tutorials/torch-rechub
├── images/
│   ├── deepFM.png
│   ├── DIN.png
│   ├── DSSM.png
│   └── MMoE.png
├── 00_QuickStart_CTR_DeepFM.ipynb
├── 01_Ranking_DIN.ipynb
├── 02_Matching_DSSM.ipynb
├── 03_MultiTask_MMOE.ipynb
├── 04_Experiment_Tracking_Light.ipynb
├── 05_Model_Export_and_Serving.ipynb
├── 10_NPU_DIN_Inference_MultiInstance_CoreControl.ipynb
├── 10_NPU_DIN_Inference_MultiInstance_CoreControl.py
└── README.md
```

## Notebooks

| No. | Notebook | Overview | Link | Status |
|---|---|---|---|---|
| 00 | [Quick Start: CTR Prediction with DeepFM](./00_QuickStart_CTR_DeepFM.ipynb) | Run the complete CTR training pipeline: `DataFrame -> Feature -> DataGenerator -> DeepFM -> CTRTrainer -> AUC`. | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/torch-rechub&scanFilePath=contrib/tutorials/torch-rechub/00_QuickStart_CTR_DeepFM.ipynb) | Migrated |
| 01 | [Sequential Interest Modeling with DIN](./01_Ranking_DIN.ipynb) | Use the Amazon-Electronics sample dataset to study behavior histories, `SequenceFeature`, and DIN attention. | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/torch-rechub&scanFilePath=contrib/tutorials/torch-rechub/01_Ranking_DIN.ipynb) | Migrated |
| 02 | [Matching and Candidate Retrieval with DSSM and Annoy](./02_Matching_DSSM.ipynb) | Use MovieLens-1M to run two-tower retrieval and top-k vector search. | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/torch-rechub&scanFilePath=contrib/tutorials/torch-rechub/02_Matching_DSSM.ipynb) | Migrated |
| 03 | [Multitask Learning with MMoE](./03_MultiTask_MMOE.ipynb) | Use the Ali-CCP sample dataset to study multiobjective modeling, experts, gates, and towers. | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/torch-rechub&scanFilePath=contrib/tutorials/torch-rechub/03_MultiTask_MMOE.ipynb) | Migrated |
| 04 | [Experiment Tracking with model_logger](./04_Experiment_Tracking_Light.ipynb) | Integrate lightweight experiment tracking with W&B, SwanLab, or TensorBoardX. | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/torch-rechub&scanFilePath=contrib/tutorials/torch-rechub/04_Experiment_Tracking_Light.ipynb) | Migrated |
| 05 | [Model Export and Inference Validation with ONNX](./05_Model_Export_and_Serving.ipynb) | Export DeepFM and DSSM to ONNX, validate inference with ONNX Runtime, and identify where to configure quantization. | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/torch-rechub&scanFilePath=contrib/tutorials/torch-rechub/05_Model_Export_and_Serving.ipynb) | Migrated |
| 10 | [Multiprocess DIN Inference with AI Core Allocation](./10_NPU_DIN_Inference_MultiInstance_CoreControl.ipynb) | Run DIN inference on Ascend NPUs using a process pool with the spawn start method. Set whole-graph AI Core allocation with TorchAir's `ge.aicoreNum`, benchmark 1,000 requests, and summarize latency. | [Open online](https://ai.gitcode.com/user/username/notebookcann?repoUrl=https://gitcode.com/cann/cann-learning-hub.git&ttl=120&diskSize=40Gi&path=contrib/tutorials/torch-rechub&scanFilePath=contrib/tutorials/torch-rechub/10_NPU_DIN_Inference_MultiInstance_CoreControl.ipynb) | Added |

## Environment Requirements

- Python 3.10+
- PyTorch and `torch_npu`
- `torch-rechub`
- Optional notebook dependencies such as `onnxruntime`, `wandb`, `swanlab`, `tensorboardX`, and `annoy`

Follow the installation and data preparation instructions in the [Torch-RecHub repository](https://github.com/datawhalechina/torch-rechub) before running the labs.
