"""
Cat and Dog Classification Deep Learning Case - Pre-trained ResNet18 Inference
Function: Use a pre-trained ResNet18 model to classify 4 images as cat or dog and visualize the results
Supported Platforms: Orange Pi AIpro (Ascend 310B4) / Atlas 910B3 / General CPU environments
Usage: python3 cat_dog_classification.py

Dependencies: torch, torchvision, matplotlib, Pillow
If not installed, run:
    pip install torch torchvision matplotlib Pillow

Notes:
    - Uses the ImageNet pre-trained ResNet18 model for direct inference without training
    - In ImageNet, cat class IDs are 281-285 and dog class IDs are 151-268
    - Plot labels use English to avoid font encoding issues
    - Results are saved to the output/ directory
"""

import os
import sys

# Ensure the working directory is the parent directory of the script (project root)
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)
os.chdir(project_root)

import torch
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
import matplotlib.pyplot as plt


def load_model():
    """Load the pre-trained ResNet18 model."""
    print("Loading pre-trained ResNet18 model...")
    try:
        model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    except Exception:
        model = models.resnet18(pretrained=True)  # Backward compatibility with older versions
    model.eval()
    print("Model loaded!\n")
    return model


def get_transform():
    """Define the image preprocessing pipeline."""
    transform = transforms.Compose([
        transforms.Resize(256),                    # Resize the shorter edge to 256
        transforms.CenterCrop(224),                # Center-crop to 224x224
        transforms.ToTensor(),                     # Convert to tensor and scale to [0, 1]
        transforms.Normalize(mean=[0.485, 0.456, 0.406],  # Standardize
                             std=[0.229, 0.224, 0.225])
    ])
    return transform


def classify_image(model, transform, image_path, image_name):
    """Classify a single image as cat or dog."""
    # Open and preprocess the image
    img = Image.open(image_path).convert('RGB')
    input_tensor = transform(img).unsqueeze(0)  # Add batch dimension

    # Model inference
    with torch.no_grad():
        output = model(input_tensor)
    prob = torch.softmax(output, dim=1)[0]

    # Compute confidence scores for cat and dog
    cat_conf = prob[281:286].sum().item()   # ImageNet cat classes: 281-285
    dog_conf = prob[151:269].sum().item()   # ImageNet dog classes: 151-268
    prediction = 'cat' if cat_conf > dog_conf else 'dog'

    result = {
        'name': image_name,
        'file': image_path,
        'prediction': prediction,
        'cat_conf': cat_conf,
        'dog_conf': dog_conf
    }

    print(f"{image_name}: predicted = {prediction:3s}  |  "
          f"cat_conf = {cat_conf:.4f}  |  dog_conf = {dog_conf:.4f}")
    return result


def show_images(image_files, titles):
    """Display the 4 original images."""
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    for ax, f, t in zip(axes, image_files, titles):
        img = Image.open(f)
        ax.imshow(img)
        ax.set_title(t, fontsize=14)
        ax.axis('off')
    plt.suptitle('Cat and Dog Images', fontsize=16)
    plt.tight_layout()
    plt.show()
    print("4 images loaded successfully!")


def plot_confidence_bar(results):
    """Plot a bar chart of classification confidence."""
    names = [r['name'] for r in results]
    cat_confs = [r['cat_conf'] for r in results]
    dog_confs = [r['dog_conf'] for r in results]
    preds = [r['prediction'] for r in results]

    fig, ax = plt.subplots(figsize=(10, 5))

    x = range(len(names))
    bar_width = 0.35

    ax.bar([i - bar_width / 2 for i in x], cat_confs, bar_width,
           label='Cat Confidence', color='orange')
    ax.bar([i + bar_width / 2 for i in x], dog_confs, bar_width,
           label='Dog Confidence', color='steelblue')

    # Annotate predicted labels above the bars
    for i, pred in enumerate(preds):
        y_pos = max(cat_confs[i], dog_confs[i]) + 0.02
        ax.text(i, y_pos, f'-> {pred}', ha='center', fontsize=12, fontweight='bold')

    ax.set_xticks(list(x))
    ax.set_xticklabels(names, fontsize=12)
    ax.set_ylabel('Confidence', fontsize=12)
    ax.set_title('Cat vs Dog Classification Results', fontsize=14)
    ax.legend(fontsize=11)
    ax.set_ylim(0, 1.15)

    plt.tight_layout()
    os.makedirs('output', exist_ok=True)
    plt.savefig('output/classification_result.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("Chart saved to output/classification_result.png")


def plot_prediction_summary(results):
    """Annotate predictions on the images and display them."""
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    colors = {'cat': 'orange', 'dog': 'steelblue'}

    for ax, r in zip(axes, results):
        img = Image.open(r['file'])
        ax.imshow(img)
        pred = r['prediction']
        conf = max(r['cat_conf'], r['dog_conf'])
        ax.set_title(f"{r['name']} -> {pred}\n(conf: {conf:.2%})",
                     fontsize=12, color=colors[pred], fontweight='bold')
        ax.axis('off')

    plt.suptitle('Classification Results with Pre-trained ResNet18', fontsize=15)
    plt.tight_layout()
    os.makedirs('output', exist_ok=True)
    plt.savefig('output/prediction_summary.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("Summary saved to output/prediction_summary.png")


def main():
    print("=" * 60)
    print("Cat and Dog Classification with Pre-trained ResNet18")
    print("=" * 60)
    print()

    # Image paths
    image_files = ['../../images/cat1.jpg', '../../images/cat2.jpg',
                   '../../images/dog1.jpg', '../../images/dog2.jpg']
    image_names = ['cat1', 'cat2', 'dog1', 'dog2']

    # Step 1: Display images
    print("--- Step 1: Display images ---")
    show_images(image_files, image_names)
    print()

    # Step 2: Load model and classify
    print("--- Step 2: Load model and classify ---")
    model = load_model()
    transform = get_transform()

    results = []
    for name, f in zip(image_names, image_files):
        result = classify_image(model, transform, f, name)
        results.append(result)

    print("\nClassification complete!")
    print()

    # Step 3: Visualize classification results
    print("--- Step 3: Visualize results ---")
    plot_confidence_bar(results)
    print()

    # Step 4: Annotate predictions on images
    print("--- Step 4: Show predictions on images ---")
    plot_prediction_summary(results)

    print()
    print("=" * 60)
    print("Done! Results saved to output/ directory.")
    print("=" * 60)


if __name__ == '__main__':
    main()
