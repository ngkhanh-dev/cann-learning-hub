"""
04_quantize_model.py - Static Post-Training Quantization (Static PTQ)
Lab 4.5: Deep Learning Network Deployment on Ascend Orange Pi

This script corresponds to the model quantization section in Lab 4.2.
It applies Static PTQ to the pruned model, compressing FP32 weights into INT8.

Three-step Static PTQ workflow (from Lab 4.2):
1. prepare: insert Observer modules
2. calibration: collect activation range statistics using calibration data
3. convert: replace modules with quantized counterparts and convert weights to INT8

Quantization effect: model size shrinks to roughly 1/4 (FP32 4 bytes -> INT8 1 byte)

Usage:
    python 04_quantize_model.py

Output:
    models/student_quantized.pth  - INT8 quantized model
"""

import os
import io
import torch
import torch.nn as nn

from utils import (get_device, get_dataloaders, get_model_size_mb,
                   evaluate_model, setup_quant_engine)
from distillation_helper import load_student_model, load_pruned_model


def model_size_bytes(model):
    """Compute the size in bytes of the model's state_dict."""
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.getbuffer().nbytes


class _QuantWrapper(nn.Module):
    """Add input/output quantization stubs for models without QuantStub (required for eager PTQ).

    PyTorch eager mode static quantization requires a QuantStub at the model input
    and a DeQuantStub at the output; otherwise, after convert, the first quantized
    operator receives a float32 tensor and raises a "quantized::conv2d ... CPU backend"
    error. Before prepare, these two nodes act as identity mappings and do not affect
    forward results; after prepare/convert, they are replaced by actual Quantize/DeQuantize
    operators.
    """

    def __init__(self, model):
        super().__init__()
        self.quant = torch.quantization.QuantStub()
        self.dequant = torch.quantization.DeQuantStub()
        self.model = model

    def forward(self, x):
        x = self.quant(x)
        x = self.model(x)
        x = self.dequant(x)
        return x


def quantize_static(model, calibration_loader, engine='qnnpack'):
    """Static PTQ quantization.

    Steps:
    1. Set qconfig (quantization configuration)
    2. prepare: insert Observers
    3. Calibration: run forward passes so Observers collect activation ranges
    4. convert: convert to an INT8 quantized model

    Args:
        model: FP32 model
        calibration_loader: DataLoader providing calibration data
        engine: Quantization backend ('qnnpack' for ARM, 'fbgemm' for x86)
    Returns:
        Quantized INT8 model
    """
    model = model.cpu().eval()
    model = _QuantWrapper(model)

    torch.backends.quantized.engine = engine
    model.qconfig = torch.quantization.get_default_qconfig(engine)

    # Step 1: prepare - insert Observers
    torch.quantization.prepare(model, inplace=True)
    print("prepare completed: Observers inserted")

    # Step 2: calibration - run forward passes to collect activation range statistics
    print("Starting calibration...")
    with torch.no_grad():
        for i, (images, _) in enumerate(calibration_loader):
            model(images)
            if i >= 5:
                break
    print(f"Calibration completed ({min(i+1, 6)} batches)")

    # Step 3: convert - convert to INT8 model
    torch.quantization.convert(model, inplace=True)
    print("convert completed: model quantized to INT8")

    return model


def main():
    print("=" * 60)
    print("Step 4: Static Post-Training Quantization (Static PTQ)")
    print("=" * 60)

    # Quantization runs on CPU
    device = torch.device('cpu')
    print(f"Quantization device: {device} (PyTorch eager quantization only supports CPU)")

    # Select quantization backend
    engine = setup_quant_engine()
    print(f"Quantization backend: {engine}")

    train_loader, test_loader, _, _ = get_dataloaders(
        image_dir='./images', augment_times=50, batch_size=16)

    # Load the pruned model
    model = load_pruned_model(device)
    model = model.cpu().eval()

    # Before quantization
    size_before = get_model_size_mb(model)
    acc_before = evaluate_model(model, test_loader, device)
    print(f"\nBefore quantization (FP32): Size={size_before:.2f} MB, Accuracy={acc_before*100:.1f}%")

    # Run static quantization
    print("\nRunning static PTQ quantization...")
    model_quantized = quantize_static(model, train_loader, engine=engine)

    # After quantization
    size_after = get_model_size_mb(model_quantized)
    acc_after = evaluate_model(model_quantized, test_loader, device)
    print(f"\nAfter quantization (INT8): Size={size_after:.2f} MB, Accuracy={acc_after*100:.1f}%")

    # Save
    os.makedirs('./models', exist_ok=True)
    torch.save(model_quantized.state_dict(), './models/student_quantized.pth')
    print(f"Quantized model saved to ./models/student_quantized.pth")

    # Summary
    print("\n" + "=" * 50)
    print("Quantization Summary:")
    print(f"  Before quantization (FP32): {size_before:.2f} MB, Accuracy={acc_before*100:.1f}%")
    print(f"  After quantization (INT8):  {size_after:.2f} MB, Accuracy={acc_after*100:.1f}%")
    print(f"  Compression ratio:          {size_before/size_after:.2f}x")
    print(f"  Accuracy delta:             {(acc_after-acc_before)*100:+.1f}%")
    print("=" * 50)

    return model_quantized


if __name__ == '__main__':
    main()
