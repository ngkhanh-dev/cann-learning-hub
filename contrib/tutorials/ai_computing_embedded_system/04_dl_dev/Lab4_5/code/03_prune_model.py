"""
03_prune_model.py - L1 Unstructured Pruning
Lab 4.5: Deep Learning Network Deployment on Ascend Orange Pi

This script corresponds to the network pruning section in Lab 4.3.
It applies L1 unstructured pruning to the trained student model, zeroing out
weights with the smallest absolute magnitudes.

Core pruning principles (from Lab 4.3):
- Weights with smaller absolute values contribute less to the output and can be pruned
- L1 unstructured pruning: sort weights by absolute value and zero out the smallest `amount` fraction
- Fine-tuning is required after pruning to recover accuracy

Usage:
    python 03_prune_model.py

Output:
    models/student_pruned.pth  - Pruned and fine-tuned model
"""

import os
import copy
import torch
import torch.nn as nn
import torch.nn.utils.prune as prune

from utils import (get_device, get_dataloaders, count_parameters,
                   get_model_size_mb, evaluate_model, train_model,
                   check_sparsity)
from distillation_helper import load_student_model


def apply_pruning(model, amount=0.3):
    """Apply L1 unstructured pruning to all Conv2d and Linear layers in the model.

    API: torch.nn.utils.prune.l1_unstructured(module, name='weight', amount)
    - Sorts weights by absolute value and zeroes out the smallest `amount` fraction
    - prune.remove permanently applies the pruning mask to the weights

    Args:
        model: Model to be pruned
        amount: Pruning ratio (0~1), e.g., 0.3 prunes the smallest 30% of weights
    """
    for name, module in model.named_modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            prune.l1_unstructured(module, name='weight', amount=amount)
            prune.remove(module, 'weight')
    print(f"Pruning completed (amount={amount})")


def main():
    print("=" * 60)
    print("Step 3: L1 Unstructured Pruning")
    print("=" * 60)

    device, has_npu = get_device()
    print(f"Compute device: {device}")

    train_loader, test_loader, _, _ = get_dataloaders(
        image_dir='./images', augment_times=50, batch_size=16)

    # Load the trained student model
    model = load_student_model(device)
    model_before = copy.deepcopy(model)

    # Evaluate before pruning
    acc_before = evaluate_model(model_before, test_loader, device)
    size_before = get_model_size_mb(model_before)
    print(f"\nBefore pruning: Accuracy={acc_before*100:.1f}%, Size={size_before:.2f} MB")

    # Apply pruning
    print("\nApplying L1 unstructured pruning (amount=0.3)...")
    apply_pruning(model, amount=0.3)

    # Check sparsity
    sparsity = check_sparsity(model)

    # Evaluate after pruning
    acc_after = evaluate_model(model, test_loader, device)
    size_after = get_model_size_mb(model)
    print(f"After pruning: Accuracy={acc_after*100:.1f}%, Size={size_after:.2f} MB")
    print(f"  (Unchanged size under unstructured pruning is expected; sparse storage formats are needed to reduce file size)")

    # Fine-tune to recover accuracy
    print("\nFine-tuning to recover accuracy...")
    train_model(model, train_loader, test_loader, device,
                num_epochs=3, learning_rate=0.0005,
                model_name='Pruned-Finetune')
    acc_finetune = evaluate_model(model, test_loader, device)
    print(f"After fine-tuning: Accuracy={acc_finetune*100:.1f}%")

    # Save
    os.makedirs('./models', exist_ok=True)
    torch.save(model.state_dict(), './models/student_pruned.pth')
    print(f"\nPruned model saved to ./models/student_pruned.pth")

    # Summary
    print("\n" + "=" * 50)
    print("Pruning Summary:")
    print(f"  Accuracy before pruning:    {acc_before*100:.1f}%")
    print(f"  Accuracy after pruning:     {acc_after*100:.1f}%")
    print(f"  Accuracy after fine-tuning: {acc_finetune*100:.1f}%")
    print(f"  Sparsity:                   {sparsity:.2f}%")
    print(f"  Model size:                 {size_before:.2f} MB (unchanged for unstructured pruning)")
    print("=" * 50)

    return model


if __name__ == '__main__':
    main()
