import numpy as np
from PIL import Image
import os

def preprocess_image(image_path, output_bin_path):
    image = Image.open(image_path).convert("RGB")
    image = image.resize((256, 256))
    image = image.crop((16, 16, 240, 240))
    image = np.array(image, dtype=np.float32)

    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]

    image = (image / 255.0 - mean) / std
    image = image.transpose(2, 0, 1)
    image = np.expand_dims(image, axis=0)

    img_array = np.ascontiguousarray(image, dtype=np.float32)

    with open(output_bin_path, 'wb') as f:
        img_array.tofile(f)

    print(f"Preprocessing complete, saved to {output_bin_path}")

# def preprocess_image(image_path, output_bin_path):
#     # Open image file
#     with Image.open(image_path) as img:
#         # Convert to RGB mode (if needed)
#         img = img.convert('RGB')
#         # Resize image, e.g., scale to 224x224
#         img = img.resize((224, 224))
#         # Convert image to NumPy array
#         img_array = np.array(img)
#         # Normalize to [0, 1] range
#         img_array = img_array / 255.0
#         # Additional preprocessing steps can be added, such as data type conversion
#         img_array = img_array.astype('float32')  # Convert to float32
#         
#         # Save NumPy array as a binary file
#         with open(output_bin_path, 'wb') as f:
#             img_array.tofile(f)
# 
#     print(f"Preprocessing complete, saved to {output_bin_path}")

def load_binary_image(bin_path, shape=(224, 224, 3)):
    # Load data from binary file
    with open(bin_path, 'rb') as f:
        img_array = np.fromfile(f, dtype=np.float32)

    # Reshape array to match original image shape
    img_array = img_array.reshape(shape)

    return img_array

if __name__ == '__main__':
    image_path = '/home/foxtrot024/my_mindspore/07_MyLab/lab_06/dog.jpg'
    output_bin_path = 'input_dog.bin'
    preprocess_image(image_path, output_bin_path)

    loaded_img = load_binary_image(output_bin_path)
    print("Loaded image data shape:", loaded_img.shape)

    image_path = '/home/foxtrot024/my_mindspore/07_MyLab/lab_06/cat.jpg'
    output_bin_path = 'input_cat.bin'
    preprocess_image(image_path, output_bin_path)

    loaded_img = load_binary_image(output_bin_path)
    print("Loaded image data shape:", loaded_img.shape)
