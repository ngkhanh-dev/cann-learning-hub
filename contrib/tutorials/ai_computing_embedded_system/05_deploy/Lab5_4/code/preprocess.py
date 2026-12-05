"""
Image Preprocessing Module
Function: Preprocess handwritten digit images into the input format required for model inference.
Runtime Environment: Orange Pi Development Board

Preprocessing Pipeline:
    1. Load image and convert to grayscale
    2. Resize to 28x28 (standard MNIST dimensions)
    3. Normalize pixel values to [0, 1]
    4. Standardize using MNIST mean/standard deviation
    5. Reshape to NCHW format (1, 1, 28, 28)

Usage Example:
    from preprocess import preprocess_image, load_image
    x = preprocess_image('output/test_images/test_00_label0.png')
"""

import numpy as np

# MNIST standardization parameters (consistent with training)
MNIST_MEAN = 0.1307
MNIST_STD = 0.3081


def load_image(image_path):
    """
    Load an image as a grayscale numpy array.

    Args:
        image_path: Path to the image file
    Returns:
        img: numpy array, shape=(28, 28), dtype=uint8
    """
    from PIL import Image
    img = Image.open(image_path).convert('L')
    if img.size != (28, 28):
        img = img.resize((28, 28), Image.BILINEAR)
    return np.array(img)


def preprocess_image(image):
    """
    Preprocess an image into the model input format.

    Args:
        image: Image path (str) or numpy array (shape=(28, 28) or (H, W))
    Returns:
        x: numpy array, shape=(1, 1, 28, 28), dtype=float32
    """
    if isinstance(image, str):
        image = load_image(image)

    image = image.astype(np.float32)

    # Normalize pixel values to [0, 1]
    if image.max() > 1.0:
        image = image / 255.0

    # Standardize using MNIST mean/std (consistent with training)
    image = (image - MNIST_MEAN) / MNIST_STD

    # Reshape to NCHW format: (1, 1, 28, 28)
    return image.reshape(1, 1, 28, 28)


def parse_label_from_filename(filename):
    """
    Parse the ground-truth label from a filename.
    Filename format: test_XX_labelY.png -> returns Y

    Args:
        filename: Filename (e.g., test_05_label3.png)
    Returns:
        label: Ground-truth label (int), or None if unparseable
    """
    import os
    basename = os.path.basename(filename)
    if 'label' in basename:
        try:
            return int(basename.split('label')[1].split('.')[0])
        except (ValueError, IndexError):
            return None
    return None
