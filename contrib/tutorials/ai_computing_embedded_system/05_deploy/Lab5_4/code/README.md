# Lab 5.4 Source Code

This directory contains Python programs and scripts for OM model conversion and handwritten digit inference on the Orange Pi board.

## Files

| File | Language | Purpose |
|---|---|---|
| `setup_env.sh` | Shell | Loads the CANN environment and limits compiler parallelism |
| `atc_convert.sh` | Shell | Compiles ONNX models to OM with ATC for Ascend310B4 |
| `preprocess.py` | Python | Loads and normalizes images for the model |
| `acl_classifier.py` | Python | Wraps AscendCL to load OM models and run classification |
| `infer_single.py` | Python | Classifies a single handwritten digit image |
| `infer_batch.py` | Python | Classifies a set of handwritten digit images and reports the success rate |
| `requirements.txt` | Text | Python dependencies |

## File Details

### setup_env.sh
Run `source setup_env.sh` on the Orange Pi to load the CANN Toolkit environment.
The script sets `TE_PARALLEL_COMPILER=1` and `MAX_COMPILE_CORE_NUMBER=1` to limit ATC compiler parallelism
and avoid exhausting board memory. It also prints NPU information.

### atc_convert.sh
The ATC conversion script reads ONNX models from `../models/`, compiles them to OM,
and writes them to `../output/`. The target is the Orange Pi `Ascend310B4`.
Use the script arguments to select the FP32 or pruned model.

### preprocess.py
The preprocessing module provides these functions:
- `load_image(path)`: Load an image as a 28 × 28 grayscale NumPy array.
- `preprocess(array)`: Divide by 255, standardize using mean 0.1307 and standard deviation 0.3081, and reshape to (1, 1, 28, 28).
- `preprocess_image(path)`: Preprocess an image directly from its path.
- `extract_label(filename)`: Extract ground-truth label Y from `test_XX_labelY.png`.

### acl_classifier.py
The `ACLClassifier` class wraps the AscendCL inference workflow:
- `init()`: Initialize ACL with acl.init, set_device, and create_context.
- `load_model()`: Load the OM model, query input and output specifications, and allocate device memory.
- `infer(input)`: Run inference and return the logits and elapsed time.
- `predict(input)`: Return the predicted class, confidence, and elapsed time.
- `release()`: Release all resources.

### infer_single.py
The single-image script loads the OM model, classifies one handwritten digit image,
and prints the actual digit, predicted digit, confidence, inference duration, and status.

### infer_batch.py
The batch script loads the OM model and classifies each test image in a directory.
It prints each result and summarizes the success rate, mean duration, and throughput.

## Deployment Workflow

```bash
# 1. Enter the code directory
cd code

# 2. Load the CANN environment
source setup_env.sh

# 3. Install Python dependencies
pip3 install -r requirements.txt

# 4. Convert ONNX to OM with ATC
bash atc_convert.sh

# 5. Classify a single image
python3 infer_single.py --om ../output/simplecnn_mnist_fp32.om --image ../output/test_images/test_00_label0.png

# 6. Classify a batch of images
python3 infer_batch.py --om ../output/simplecnn_mnist_fp32.om --dir ../output/test_images
```
