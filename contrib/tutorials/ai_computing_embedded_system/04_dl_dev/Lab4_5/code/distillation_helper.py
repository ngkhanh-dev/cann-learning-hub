"""
distillation_helper.py - Model Loading Helper Module
Lab 4.5: Deep Learning Network Deployment on Ascend Orange Pi

Provides the student model definition and loading helper functions shared across scripts.
"""

import os
import torch
import torch.nn as nn
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights


class StudentCNN(nn.Module):
    """Compact student network for cat/dog classification.

    Architecture: Conv(3->16) -> BN -> ReLU -> Conv(16->32) -> BN -> ReLU -> Pool
                  -> Conv(32->64) -> BN -> ReLU -> Pool -> GAP -> FC
    Approx. 0.2M parameters, much smaller than MobileNetV2's 3.5M parameters.
    Well-suited for inference deployment on Ascend Orange Pi (Ascend 310B).
    """

    def __init__(self, num_classes=2):
        super(StudentCNN, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, 3, 1, 1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 32, 3, 1, 1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.AvgPool2d(2, 2),

            nn.Conv2d(32, 64, 3, 1, 1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.AvgPool2d(2, 2),
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


def load_student_model(device, model_path='./models/student_distilled.pth'):
    """Load the distilled student model."""
    model = StudentCNN(num_classes=2)
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location='cpu'))
        print(f"Loaded student model: {model_path}")
    else:
        print(f"Warning: {model_path} does not exist; using randomly initialized weights")
    model = model.to(device)
    return model


def load_pruned_model(device, model_path='./models/student_pruned.pth'):
    """Load the pruned student model."""
    model = StudentCNN(num_classes=2)
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location='cpu'))
        print(f"Loaded pruned model: {model_path}")
    else:
        print(f"Warning: {model_path} does not exist; attempting to load distilled model")
        return load_student_model(device)
    model = model.to(device)
    return model


def load_mobilenetv2(device, model_path='./models/mobilenet_v2_catdog.pth'):
    """Load the trained MobileNetV2 model."""
    model = mobilenet_v2(weights=MobileNet_V2_Weights.IMAGENET1K_V2)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, 2)
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location='cpu'))
        print(f"Loaded MobileNetV2: {model_path}")
    model = model.to(device)
    return model
