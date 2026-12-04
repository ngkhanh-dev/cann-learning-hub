# Chapter 4. Deep Learning Development for Intelligent Systems

Study neural network architectures, model design, implementation, and training. The labs introduce lightweight architectures, quantization, pruning, and knowledge distillation for model compression and edge deployment.

## Lectures

| Lecture | Overview | Link |
| --- | --- | --- |
| Lecture 4. Deep Learning Development | Deep learning architectures, model design and implementation, and the model training workflow. | [Open](./Lecture4/Lecture4_deep_learning_development.ipynb) |

### Lecture Outline

- 4.1 Deep learning architectures
- 4.2 Model design and implementation
- 4.3 Model training workflows

## Labs

| Lab | Overview | Environment | Link |
| --- | --- | --- | --- |
| Lab 4.1 Lightweight Deep Learning Architectures | Design efficient networks that reduce parameter counts and computation while retaining accuracy for edge AI deployment. | CANNLab | [Open](./Lab4_1/lab4.1_lightweight_deep_learning_experiment.ipynb) |
| Lab 4.2 Deep Learning Model Quantization | Practice dynamic post-training quantization (PTQ), static PTQ, and quantization-aware training (QAT) on Ascend 910B hardware. | CANNLab | [Open](./Lab4_2/lab4.2_dl_network_quantization.ipynb) |
| Lab 4.3 Network Pruning | Apply L1 unstructured pruning, fine-tune to recover accuracy, and combine pruning with QAT and INT8 conversion. | CANNLab | [Open](./Lab4_3/lab4.3_dl_network_pruning.ipynb) |
| Lab 4.4 Knowledge Distillation | Train a teacher network, design a distillation loss using hard and soft labels, train the student network, and compare it with a baseline. | CANNLab | [Open](./Lab4_4/lab4.4_dl_network_distillation.ipynb) |
| Lab 4.5 Deploying a Deep Learning Model on Orange Pi | Combine lightweight design, quantization, pruning, and distillation in a complete workflow from training to inference on Orange Pi AI Pro. | Development board | [Open](./Lab4_5/lab4.5_dl_network_orangepi.ipynb) |

## Slides

- [Chapter 4. Deep Learning Development (PDF)](https://www.qmpan.com/f/JwNJID/Chapter4_Deep_Learning_Development.pdf)
