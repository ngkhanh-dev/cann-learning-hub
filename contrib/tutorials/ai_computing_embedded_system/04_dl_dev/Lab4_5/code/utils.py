"""
utils.py - Common Utility Functions Module
Lab 4.5: Deep Learning Network Deployment on Ascend Orange Pi

This module provides shared utility functions for data loading, model evaluation,
and related tasks across 01_train_mobilenetv2.py ~ 07_acl_inference.py.
"""

import os
import io
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from PIL import Image


# ============================================================
# 1. Device Detection
# ============================================================
def get_device():
    """Detect and return compute device: prefer Ascend NPU, then CUDA, then CPU."""
    try:
        import torch_npu
        if torch.npu.is_available():
            return torch.device('npu'), True
    except ImportError:
        pass
    if torch.cuda.is_available():
        return torch.device('cuda'), False
    return torch.device('cpu'), False


# ============================================================
# 2. Dataset and Data Loading
# ============================================================
def resolve_image_dir(image_dir='./images'):
    """Resolve the image directory path.

    Scripts may be launched from code/ while images reside in the parent images/ directory.
    Tries candidate paths in order and returns the first directory containing all cat/dog images;
    if none exist, returns the original image_dir (subsequent dataset loading will raise a clear error).
    """
    _here = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        image_dir,
        os.path.join(_here, 'images'),
        os.path.join(_here, '..', 'images'),
        os.path.join(os.getcwd(), 'images'),
        os.path.join(os.getcwd(), '..', 'images'),
    ]
    expected = {'cat1.jpg', 'cat2.jpg', 'dog1.jpg', 'dog2.jpg'}
    seen = set()
    for cand in candidates:
        cand = os.path.normpath(cand)
        if cand in seen:
            continue
        seen.add(cand)
        if os.path.isdir(cand) and expected.issubset(set(os.listdir(cand))):
            return cand
    return image_dir


class CatDogDataset(Dataset):
    """Cat/Dog classification dataset.

    Uses the 4 images in the images directory:
      cat1.jpg, cat2.jpg -> label 0 (cat)
      dog1.jpg, dog2.jpg -> label 1 (dog)

    Expands the training set via data augmentation.
    """

    # Expected image filenames -> labels
    FILE_LABEL_MAP = {
        'cat1.jpg': 0, 'cat2.jpg': 0,
        'dog1.jpg': 1, 'dog2.jpg': 1
    }

    def __init__(self, image_dir='./images', augment_times=1, transform=None):
        self.transform = transform
        self.image_dir = resolve_image_dir(image_dir)
        self.samples = []
        for fname, label in self.FILE_LABEL_MAP.items():
            path = os.path.join(self.image_dir, fname)
            if os.path.exists(path):
                for _ in range(augment_times):
                    self.samples.append((path, label))
        if len(self.samples) == 0:
            raise FileNotFoundError(
                f"Cat/dog images not found in directory '{self.image_dir}' "
                f"(expected: {sorted(self.FILE_LABEL_MAP.keys())}). "
                f"Please run the script from the Lab4_5 root or code/ directory, "
                f"or place the images/ directory in a location accessible to the script.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert('RGB')
        if self.transform:
            img = self.transform(img)
        return img, label


def get_transforms():
    """Return data preprocessing pipelines for training and testing."""
    train_transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomCrop(224),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2,
                               saturation=0.2, hue=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])
    test_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])
    return train_transform, test_transform


def get_dataloaders(image_dir='./images', augment_times=50, batch_size=16):
    """Create training and test DataLoaders."""
    train_transform, test_transform = get_transforms()
    train_dataset = CatDogDataset(image_dir, augment_times, train_transform)
    test_dataset = CatDogDataset(image_dir, 1, test_transform)
    train_loader = DataLoader(train_dataset, batch_size=batch_size,
                              shuffle=True, num_workers=2)
    test_loader = DataLoader(test_dataset, batch_size=4, shuffle=False)
    return train_loader, test_loader, train_dataset, test_dataset


# ============================================================
# 3. Model Evaluation Utilities
# ============================================================
def count_parameters(model):
    """Count total trainable parameters in the model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def get_model_size_mb(model):
    """Compute the storage size of the model's state_dict in MB."""
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.getbuffer().nbytes / 1024 / 1024


def evaluate_model(model, test_loader, device):
    """Evaluate model accuracy on the test set."""
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = outputs.max(1)
            correct += predicted.eq(labels).sum().item()
            total += labels.size(0)
    return correct / total


def measure_inference_time(model, test_loader, device, num_runs=20):
    """Measure average model inference time (ms)."""
    model.eval()
    times = []
    with torch.no_grad():
        for _ in range(num_runs):
            for images, _ in test_loader:
                images = images.to(device)
                if device.type == 'npu':
                    torch.npu.synchronize()
                start = time.time()
                _ = model(images)
                if device.type == 'npu':
                    torch.npu.synchronize()
                times.append(time.time() - start)
    return np.mean(times) * 1000


# ============================================================
# 4. Training Function
# ============================================================
def train_model(model, train_loader, test_loader, device,
                num_epochs=5, learning_rate=0.001, model_name='Model'):
    """Train the model and return the training history."""
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    history = {
        'train_loss': [], 'train_acc': [],
        'test_loss': [], 'test_acc': [],
        'training_time': 0.0
    }

    start_time = time.time()
    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        running_correct = 0
        total = 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            running_correct += predicted.eq(labels).sum().item()
            total += labels.size(0)

        train_loss = running_loss / total
        train_acc = running_correct / total

        test_acc = evaluate_model(model, test_loader, device)
        test_loss = 0.0

        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['test_acc'].append(test_acc)
        history['test_loss'].append(test_loss)

        print(f'  [{model_name}] Epoch {epoch+1}/{num_epochs}: '
              f'Train Loss={train_loss:.4f} Acc={train_acc:.4f} | '
              f'Test Acc={test_acc:.4f}')

    elapsed = time.time() - start_time
    history['training_time'] = elapsed
    print(f'  [{model_name}] Training completed in {elapsed:.2f}s')
    return history


# ============================================================
# 5. Sparsity Inspection (for pruning experiments)
# ============================================================
def check_sparsity(model):
    """Compute weight sparsity across Conv2d and Linear layers in the model."""
    total = 0
    zero = 0
    for m in model.modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            w = m.weight.data
            total += w.numel()
            zero += (w == 0).sum().item()
    sparsity = 100.0 * zero / total if total > 0 else 0.0
    print(f'Sparsity: {sparsity:.2f}%  (zeros {zero} / total {total})')
    return sparsity


# ============================================================
# 6. Quantization Backend Selection (for quantization experiments)
# ============================================================
def setup_quant_engine():
    """Automatically select quantization backend by CPU architecture: x86 -> fbgemm, ARM -> qnnpack."""
    import platform
    machine = platform.machine().lower()
    supported = torch.backends.quantized.supported_engines
    if machine in ("x86_64", "amd64") and "fbgemm" in supported:
        engine = "fbgemm"
    elif "qnnpack" in supported:
        engine = "qnnpack"
    else:
        engine = supported[0]
    torch.backends.quantized.engine = engine
    return engine


if __name__ == '__main__':
    device, has_npu = get_device()
    print(f"Device: {device}, NPU available: {has_npu}")
    print(f"PyTorch: {torch.__version__}")
