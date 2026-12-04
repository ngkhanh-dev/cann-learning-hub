# Handwritten Digit Recognition with MNIST on Ascend NPUs

Train a convolutional neural network to recognize handwritten digits on an Ascend NPU. This introductory tutorial covers environment initialization, training, evaluation, and saving the model and assumes no prior GPU or CUDA experience.

See `mnist.ipynb` for the complete code and step-by-step instructions.

## Configuration

| Item | Value |
| --- | --- |
| NPU count | One device (verified on Ascend 910B3) |
| Model | CNN with two convolutional and two fully connected layers (~28K parameters) |
| Dataset | MNIST (60,000 training, 10,000 test, 28 × 28 grayscale images) |
| Training epochs | 12 |
| batch size | 256 |
| Learning rate | 1e-4 |
| Training duration | About 222 s (3.7 minutes) |
| Final accuracy | About 97.7% |

## Prerequisites

| Component | Requirement |
| --- | --- |
| Hardware | Ascend 910B series or later |
| CANN | 9.2.0 |
| PyTorch / torch_npu | PyTorch 2.7.1 / torch_npu 2.7.1.post4 |
| Python | 3.11 |
| Additional dependencies | `pip install torchvision swanlab` |

### Configure the SwanLab API Key

Register on the [SwanLab website](https://swanlab.cn/) and sign in from the terminal:

```bash
swanlab login
```

### Open the Notebook

```bash
jupyter notebook mnist.ipynb
```

## Tutorial Outline

| Step | Contents |
| --- | --- |
| Steps 1–2 | Initialize CANN and import the libraries |
| Step 3 | Check the NPU |
| Steps 4–5 | Load MNIST and split training and validation data |
| Steps 6–7 | Build the CNN and move it to the NPU |
| Steps 8–9 | Define the loss and optimizer and initialize SwanLab |
| Steps 10–11 | Implement training and validation functions and start training |
| Steps 12–13 | Save the model and visualize predictions |
| Step 14 | Review and share training curves |
| Review exercises | 10 objective questions and 3 practical exercises (basic, intermediate, and advanced) |

## Files

| File | Purpose |
| --- | --- |
| `README.md` | This guide |
| `mnist.ipynb` | Complete tutorial from environment setup and data loading through model development, training, evaluation, and exercises |
