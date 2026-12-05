"""
Batch Handwritten Digit Image Recognition Script
Function: Load an OM model, perform batch inference on all test images in output/test_images/,
          print the recognition result for each image, compute recognition accuracy, and generate a summary report.
Runtime Environment: Orange Pi Development Board (Ascend 310B4)

Usage:
    python3 infer_batch.py [om_path] [test_dir]

Example:
    python3 infer_batch.py ../output/simplecnn_mnist_fp32.om \
                            ../output/test_images/
"""

import sys
import os
import time
import glob
import json
import numpy as np

# Add current directory to sys.path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from acl_classifier import ACLClassifier
from preprocess import preprocess_image, parse_label_from_filename


def infer_batch(om_path, test_dir, verbose=True):
    """
    Run batch OM model inference on all test images in a directory.

    Args:
        om_path: Path to the OM model file
        test_dir: Directory containing test images
        verbose: Whether to print detailed output
    Returns:
        results: List of recognition result dicts:
            {file, true, pred, correct, confidence, infer_time}
        accuracy: Recognition accuracy (percentage)
    """
    # Find all test images (excluding result and summary images)
    image_files = sorted([
        f for f in glob.glob(os.path.join(test_dir, 'test_*_label*.png'))
        if 'result' not in os.path.basename(f) and 'summary' not in os.path.basename(f)
    ])

    if not image_files:
        print(f"[ERROR] No test images found in {test_dir}")
        return [], 0.0

    # Initialize ACL classifier and load OM model (loaded once and reused across all images)
    classifier = ACLClassifier(om_path)
    classifier.init()
    classifier.load_model()

    results = []
    total_time = 0.0

    if verbose:
        print()
        print("=" * 65)
        print(f"Batch Digit Image Recognition ({len(image_files)} images)")
        print(f"OM Model: {om_path}")
        print("=" * 65)
        print(f"{'No.':<6}{'Image File':<28}{'True':<10}{'Pred':<10}{'Result':<8}{'Time(ms)':<10}")
        print("-" * 65)

    for i, fpath in enumerate(image_files):
        # Preprocess
        x = preprocess_image(fpath)

        # Inference and timing
        output, infer_time = classifier.infer(x)
        total_time += infer_time

        # Prediction
        pred = int(output.argmax())
        exp_out = np.exp(output - output.max())
        probs = exp_out / exp_out.sum()
        confidence = float(probs[pred])

        # Ground-truth label
        true_label = parse_label_from_filename(fpath)
        correct = (pred == true_label) if true_label is not None else None

        results.append({
            'file': os.path.basename(fpath),
            'true': true_label,
            'pred': pred,
            'correct': correct,
            'confidence': confidence,
            'infer_time': infer_time,
        })

        if verbose:
            status = "Correct" if correct else "Wrong" if correct is not None else "Unknown"
            print(f"{i+1:<6}{os.path.basename(fpath):<28}"
                  f"{str(true_label):<10}{pred:<10}{status:<8}{infer_time:<10.2f}")

    # Release resources
    classifier.release()

    # Compute recognition accuracy
    valid = [r for r in results if r['correct'] is not None]
    num_correct = sum(1 for r in valid if r['correct'])
    num_valid = len(valid)
    accuracy = 100.0 * num_correct / num_valid if num_valid > 0 else 0.0
    avg_time = total_time / len(results) if results else 0.0

    if verbose:
        print("-" * 65)
        print(f"Accuracy:    {num_correct}/{num_valid} = {accuracy:.1f}%")
        print(f"Total Time:  {total_time:.2f} ms")
        print(f"Avg Time:    {avg_time:.2f} ms/image")
        print(f"Throughput:  {1000 / avg_time:.1f} images/s" if avg_time > 0 else "")
        print("=" * 65)

        # Per-digit recognition statistics
        print()
        print("Statistics by Digit Class:")
        print(f"{'Digit':<8}{'Total':<8}{'Correct':<8}{'Wrong':<8}{'Accuracy':<10}")
        print("-" * 42)
        for digit in range(10):
            digit_results = [r for r in valid if r['true'] == digit]
            d_total = len(digit_results)
            d_correct = sum(1 for r in digit_results if r['correct'])
            d_acc = 100.0 * d_correct / d_total if d_total > 0 else 0.0
            print(f"{digit:<8}{d_total:<8}{d_correct:<8}"
                  f"{d_total - d_correct:<8}{d_acc:<10.1f}%")
        print("=" * 42)

        # List misclassified images
        wrong = [r for r in valid if not r['correct']]
        if wrong:
            print()
            print(f"Misclassified Images ({len(wrong)}):")
            for r in wrong:
                print(f"  {r['file']}: True={r['true']}, Pred={r['pred']}, "
                      f"Confidence={r['confidence'] * 100:.1f}%")
        else:
            print()
            print("[OK] All images recognized correctly!")

    # Save results to JSON file
    result_json = os.path.join(test_dir, 'batch_result.json')
    with open(result_json, 'w') as f:
        json.dump({
            'om_path': om_path,
            'total': len(results),
            'correct': num_correct,
            'accuracy': accuracy,
            'avg_time_ms': avg_time,
            'results': results,
        }, f, indent=2)
    if verbose:
        print(f"\nResults saved to: {result_json}")

    return results, accuracy


if __name__ == '__main__':
    om_path = sys.argv[1] if len(sys.argv) > 1 else '../output/simplecnn_mnist_fp32.om'
    test_dir = sys.argv[2] if len(sys.argv) > 2 else '../output/test_images/'

    if not os.path.exists(om_path):
        print(f"[ERROR] OM model file does not exist: {om_path}")
        sys.exit(1)
    if not os.path.isdir(test_dir):
        print(f"[ERROR] Test image directory does not exist: {test_dir}")
        sys.exit(1)

    infer_batch(om_path, test_dir)
