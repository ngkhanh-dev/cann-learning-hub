"""
Single Handwritten Digit Image Recognition Script
Function: Load an OM model, perform inference on a single handwritten digit image, and print the recognition result.
Runtime Environment: Orange Pi Development Board (Ascend 310B4)

Usage:
    python3 infer_single.py <om_path> <image_path>

Example:
    python3 infer_single.py ../output/simplecnn_mnist_fp32.om \
                             ../output/test_images/test_00_label0.png
"""

import sys
import os
import time
import numpy as np

# Add current directory to sys.path to import sibling modules
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from acl_classifier import ACLClassifier
from preprocess import preprocess_image, load_image, parse_label_from_filename


def infer_single(om_path, image_path, verbose=True):
    """
    Run OM model inference on a single image.

    Args:
        om_path: Path to the OM model file
        image_path: Path to the image to recognize
        verbose: Whether to print detailed output
    Returns:
        pred: Predicted digit (0-9)
        true_label: Ground-truth label (parsed from filename; None if unparseable)
        confidence: Confidence score (maximum softmax probability)
        infer_time: Inference latency (milliseconds)
    """
    # Load original image for display
    img = load_image(image_path)

    # Preprocess
    x = preprocess_image(image_path)

    # Initialize ACL classifier and load OM model
    classifier = ACLClassifier(om_path)
    classifier.init()
    classifier.load_model()

    # Run inference and measure latency
    output, infer_time = classifier.infer(x)

    # Compute predicted class and confidence
    pred = int(output.argmax())
    # Compute confidence via softmax
    exp_out = np.exp(output - output.max())
    probs = exp_out / exp_out.sum()
    confidence = float(probs[pred])

    # Parse ground-truth label from filename
    true_label = parse_label_from_filename(image_path)

    # Release resources
    classifier.release()

    if verbose:
        print()
        print("=" * 55)
        print("Single Digit Image Recognition Result")
        print("=" * 55)
        print(f"  OM Model:    {om_path}")
        print(f"  Image File:  {os.path.basename(image_path)}")
        print(f"  True Label:  {true_label if true_label is not None else 'Unknown'}")
        print(f"  Predicted:   {pred}")
        if true_label is not None:
            status = "Correct" if pred == true_label else "Wrong"
            print(f"  Result:      {status}")
        print(f"  Confidence:  {confidence * 100:.2f}%")
        print(f"  Infer Time:  {infer_time:.2f} ms")
        print("-" * 55)
        print("Class Probability Distribution:")
        for i in range(10):
            bar = "#" * int(probs[i] * 50)
            marker = " <-- Pred" if i == pred else ""
            print(f"  Digit {i}: {probs[i] * 100:6.2f}% |{bar}{marker}")
        print("=" * 55)

    return pred, true_label, confidence, infer_time


if __name__ == '__main__':
    if len(sys.argv) < 3:
        print("Usage: python3 infer_single.py <om_path> <image_path>")
        print("Example:")
        print("  python3 infer_single.py ../output/simplecnn_mnist_fp32.om \\")
        print("                           ../output/test_images/test_00_label0.png")
        sys.exit(1)

    om_path = sys.argv[1]
    image_path = sys.argv[2]

    if not os.path.exists(om_path):
        print(f"[ERROR] OM model file does not exist: {om_path}")
        sys.exit(1)
    if not os.path.exists(image_path):
        print(f"[ERROR] Image file does not exist: {image_path}")
        sys.exit(1)

    infer_single(om_path, image_path)
