"""
01_train_mobilenetv2.py - Train MobileNetV2 Cat-vs-Dog Classification Model
Lab 4.5 Deep Learning Network Deployment on Ascend Orange Pi

This script corresponds to the lightweight network training section of Lab 4.1.
It uses ImageNet-pretrained MobileNetV2 weights with transfer learning and
fine-tunes on the cat-vs-dog classification dataset. MobileNetV2 has ~3.5M
parameters and a model size of ~14 MB, making it well-suited for edge deployment.

Usage:
    python 01_train_mobilenetv2.py

Output:
    models/mobilenet_v2_catdog.pth  - Trained model weights
"""

import os
import torch
import torch.nn as nn
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights

from utils import (get_device, get_dataloaders, count_parameters,
                   get_model_size_mb, train_model, evaluate_model,
                   measure_inference_time)


def build_mobilenetv2(num_classes=2):
    """Build MobileNetV2 model and replace the classification head.

    Core concepts of MobileNetV2 (from Lab 4.1):
    - Depthwise Separable Convolution
    - Inverted Residual block: narrow -> wide -> narrow
    - ~3.5M parameters, roughly 1/3 the size of ResNet18

    Args:
        num_classes: Number of output classes (cat-vs-dog = 2).
    Returns:
        model: MobileNetV2 model.
    """
    model = mobilenet_v2(weights=MobileNet_V2_Weights.IMAGENET1K_V2)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    return model


def main():
    print("=" * 60)
    print("Step 1: Train MobileNetV2 Cat-vs-Dog Classification Model")
    print("=" * 60)

    # Device detection
    device, has_npu = get_device()
    print(f"Compute device: {device}")

    # Load dataset
    train_loader, test_loader, train_ds, test_ds = get_dataloaders(
        image_dir='./images', augment_times=50, batch_size=16)
    print(f"Training samples: {len(train_ds)}, Test samples: {len(test_ds)}")

    # Build model
    model = build_mobilenetv2(num_classes=2)
    model = model.to(device)

    params = count_parameters(model)
    size_mb = get_model_size_mb(model)
    print(f"MobileNetV2 parameters: {params:,}")
    print(f"MobileNetV2 model size: {size_mb:.2f} MB")

    # Train
    print("\nStarting training...")
    history = train_model(model, train_loader, test_loader, device,
                          num_epochs=5, learning_rate=0.001,
                          model_name='MobileNetV2')

    # Evaluate
    acc = evaluate_model(model, test_loader, device)
    inf_time = measure_inference_time(model, test_loader, device)
    print(f"\nFinal test accuracy: {acc*100:.1f}%")
    print(f"Average inference latency: {inf_time:.2f} ms")

    # Save model
    os.makedirs('./models', exist_ok=True)
    save_path = './models/mobilenet_v2_catdog.pth'
    torch.save(model.state_dict(), save_path)
    print(f"Model saved to: {save_path}")

    return model, history


if __name__ == '__main__':
    main()
