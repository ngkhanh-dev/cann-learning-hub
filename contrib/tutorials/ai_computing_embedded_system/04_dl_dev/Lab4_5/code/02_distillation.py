"""
02_distillation.py - Knowledge Distillation: Training a Compact Model with a Large Model
Lab 4.5 Deep Learning Network Deployment on Ascend Orange Pi

This script corresponds to the knowledge distillation section of Lab 4.4.
Teacher network: MobileNetV2 (higher parameter count, higher accuracy)
Student network: Compact custom CNN (fewer parameters, faster inference, suited for Orange Pi)

Core concepts of knowledge distillation:
- Teacher logits encode "dark knowledge" (inter-class relational information)
- Temperature scaling (T > 1) softens the probability distribution, exposing dark knowledge
- Distillation loss = alpha * hard_loss + (1 - alpha) * T^2 * soft_loss

Usage:
    python 02_distillation.py

Output:
    models/teacher_mobilenetv2.pth  - Teacher model
    models/student_distilled.pth    - Distilled student model
"""

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights

from utils import (get_device, get_dataloaders, count_parameters,
                   get_model_size_mb, evaluate_model, train_model)


# ============================================================
# Student Network Definition (Compact CNN for Orange Pi Deployment)
# ============================================================
class StudentCNN(nn.Module):
    """Compact student network for cat-vs-dog classification.

    Architecture: Conv(3->16) -> Conv(16->32) -> Pool -> Conv(32->64) -> Pool -> FC
    ~0.2M parameters, substantially smaller than MobileNetV2 (~3.5M).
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
            nn.AvgPool2d(2, 2),  # 224 -> 112

            nn.Conv2d(32, 64, 3, 1, 1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.AvgPool2d(2, 2),  # 112 -> 56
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


# ============================================================
# Distillation Loss Function
# ============================================================
def distillation_loss(student_logits, teacher_logits, labels,
                      T=4.0, alpha=0.5):
    """Knowledge distillation loss function (from Lab 4.4).

    L = alpha * L_hard + (1 - alpha) * T^2 * L_soft

    Args:
        student_logits: Output logits from the student network.
        teacher_logits: Output logits from the teacher network (detached).
        labels: Ground-truth labels.
        T: Distillation temperature (higher values produce softer distributions; typically 2-10).
        alpha: Weight for the hard-label loss (0-1; typically 0.5).
    Returns:
        total_loss, hard_loss, soft_loss
    """
    hard_loss = F.cross_entropy(student_logits, labels)

    soft_student = F.log_softmax(student_logits / T, dim=1)
    soft_teacher = F.softmax(teacher_logits / T, dim=1)
    soft_loss = F.kl_div(soft_student, soft_teacher,
                         reduction='batchmean') * (T * T)

    total_loss = alpha * hard_loss + (1.0 - alpha) * soft_loss
    return total_loss, hard_loss, soft_loss


# ============================================================
# Distillation Training Loop
# ============================================================
def distill_train(teacher, student, train_loader, test_loader, device,
                  num_epochs=5, lr=0.001, T=4.0, alpha=0.5):
    """Train the student network via knowledge distillation.

    Key steps:
    1. Set the teacher to eval() mode for inference only.
    2. Set the student to train() mode for standard forward and backward passes.
    3. Per batch: student forward + teacher forward (no_grad) + distillation loss + backward.
    """
    optimizer = torch.optim.Adam(student.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    teacher.eval()
    print(f"\nStarting distillation training (T={T}, alpha={alpha})...")

    for epoch in range(num_epochs):
        student.train()
        running_loss = 0.0
        running_correct = 0
        total = 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            student_logits = student(images)
            with torch.no_grad():
                teacher_logits = teacher(images)

            loss, hard_l, soft_l = distillation_loss(
                student_logits, teacher_logits, labels, T=T, alpha=alpha)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            _, predicted = student_logits.max(1)
            running_correct += predicted.eq(labels).sum().item()
            total += labels.size(0)

        train_loss = running_loss / total
        train_acc = running_correct / total
        test_acc = evaluate_model(student, test_loader, device)

        print(f'  [Distill] Epoch {epoch+1}/{num_epochs}: '
              f'Loss={train_loss:.4f} TrainAcc={train_acc:.4f} '
              f'TestAcc={test_acc:.4f}')

    return student


def main():
    print("=" * 60)
    print("Step 2: Knowledge Distillation - Train Compact StudentCNN with MobileNetV2")
    print("=" * 60)

    device, has_npu = get_device()
    print(f"Compute device: {device}")

    train_loader, test_loader, _, _ = get_dataloaders(
        image_dir='./images', augment_times=50, batch_size=16)

    # --- Teacher network: MobileNetV2 ---
    teacher = mobilenet_v2(weights=MobileNet_V2_Weights.IMAGENET1K_V2)
    teacher.classifier[1] = nn.Linear(teacher.classifier[1].in_features, 2)
    teacher = teacher.to(device)

    print("\nTraining teacher network (MobileNetV2)...")
    train_model(teacher, train_loader, test_loader, device,
                num_epochs=5, learning_rate=0.001, model_name='Teacher')

    teacher_acc = evaluate_model(teacher, test_loader, device)
    teacher_params = count_parameters(teacher)
    print(f"Teacher accuracy: {teacher_acc*100:.1f}%, Parameters: {teacher_params:,}")

    # --- Student network: StudentCNN ---
    student = StudentCNN(num_classes=2).to(device)
    student_params = count_parameters(student)
    print(f"\nStudent network parameters: {student_params:,}")
    print(f"Parameter compression ratio: Teacher/Student = {teacher_params/student_params:.1f}x")

    # --- Distillation training ---
    student = distill_train(teacher, student, train_loader, test_loader,
                            device, num_epochs=5, lr=0.001, T=4.0, alpha=0.5)

    distill_acc = evaluate_model(student, test_loader, device)

    # --- Baseline comparison: training without distillation ---
    print("\nTraining baseline student network (without distillation)...")
    student_baseline = StudentCNN(num_classes=2).to(device)
    train_model(student_baseline, train_loader, test_loader, device,
                num_epochs=5, learning_rate=0.001, model_name='Student-Baseline')
    baseline_acc = evaluate_model(student_baseline, test_loader, device)

    # --- Comparison results ---
    print("\n" + "=" * 50)
    print("Distillation Comparison Results:")
    print(f"  Teacher accuracy:           {teacher_acc*100:.1f}%")
    print(f"  Student (distilled) acc:    {distill_acc*100:.1f}%")
    print(f"  Student (baseline) acc:     {baseline_acc*100:.1f}%")
    print(f"  Distillation gain:          {(distill_acc-baseline_acc)*100:+.1f}%")
    print("=" * 50)

    # --- Save models ---
    os.makedirs('./models', exist_ok=True)
    torch.save(teacher.state_dict(), './models/teacher_mobilenetv2.pth')
    torch.save(student.state_dict(), './models/student_distilled.pth')
    print("Models saved to ./models/")

    return teacher, student


if __name__ == '__main__':
    main()
