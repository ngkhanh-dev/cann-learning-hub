"""
05_export_onnx.py - Export ONNX Model
Lab 4.5: Deep Learning Network Deployment on Ascend Orange Pi

Exports the trained PyTorch model to ONNX format, which is subsequently
converted into an Ascend OM offline model using the ATC tool.

ONNX (Open Neural Network Exchange) is an open model exchange format that
serves as the bridge from PyTorch to Ascend NPU deployment.

Usage:
    python 05_export_onnx.py

Output:
    models/student_model.onnx  - ONNX model file
"""

import os
import torch
import torch.nn as nn

from utils import get_device, get_dataloaders, count_parameters
from distillation_helper import load_student_model


def export_onnx(model, output_path, input_size=(1, 3, 224, 224)):
    """Export a PyTorch model to ONNX format.

    Args:
        model: PyTorch model (in eval mode)
        output_path: Output ONNX file path
        input_size: Input tensor shape
    """
    model = model.cpu().eval()

    dummy_input = torch.randn(*input_size)

    try:
        import onnx  # noqa: F401
    except ImportError as e:
        raise ImportError(
            "Exporting to ONNX requires the onnx package. Please install it first: pip install onnx"
        ) from e

    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        export_params=True,
        opset_version=11,
        do_constant_folding=True,
        input_names=['input'],
        output_names=['output'],
        dynamic_axes={
            'input': {0: 'batch_size'},
            'output': {0: 'batch_size'}
        }
    )
    print(f"ONNX model exported to: {output_path}")
    file_size = os.path.getsize(output_path) / 1024 / 1024
    print(f"ONNX file size: {file_size:.2f} MB")


def main():
    print("=" * 60)
    print("Step 5: Export ONNX Model")
    print("=" * 60)

    device = torch.device('cpu')

    # Load the trained student model
    model = load_student_model(device)
    model = model.cpu().eval()

    params = count_parameters(model)
    print(f"Model parameters: {params:,}")

    # Export ONNX
    os.makedirs('./models', exist_ok=True)
    onnx_path = './models/student_model.onnx'
    export_onnx(model, onnx_path, input_size=(1, 3, 224, 224))

    # Verify ONNX model (optional)
    try:
        import onnx
        onnx_model = onnx.load(onnx_path)
        onnx.checker.check_model(onnx_model)
        print("ONNX model verification passed (valid format)")
    except ImportError:
        print("Tip: install the onnx package to verify model format (pip install onnx)")
    except Exception as e:
        print(f"ONNX verification warning: {e}")

    print("\nNext step: convert ONNX to an OM model using the ATC tool")
    print("  Run: bash 06_atc_convert.sh")

    return onnx_path


if __name__ == '__main__':
    main()
