"""
07_acl_inference.py - Ascend Orange Pi ACL Inference
Lab 4.5: Deep Learning Network Deployment on Ascend Orange Pi

This script runs on the Ascend Orange Pi development board and uses ACL
(Ascend Computing Language) to load the OM offline model for inference.

ACL is the Ascend AI computing language library providing C++/Python APIs
for model loading, inference execution, and resource management.
Orange Pi AIPro integrates the Ascend 310B chip, suited for edge AI inference.

Usage (on Orange Pi):
    python 07_acl_inference.py

Prerequisites:
    1. CANN toolchain is installed on the Orange Pi
    2. OM model has been generated (models/student_model.om)
    3. Test images are located in the images/ directory
"""

import os
import time
import numpy as np
from PIL import Image
import torchvision.transforms as transforms

# ============================================================
# 1. Image Preprocessing
# ============================================================
def preprocess_image(image_path):
    """Preprocess an image and return the model input tensor.

    Consistent with preprocessing used during training:
    - Resize to 224x224
    - ToTensor converts to CHW format and normalizes to [0, 1]
    - Normalize with ImageNet mean and standard deviation
    """
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])
    img = Image.open(image_path).convert('RGB')
    img_tensor = transform(img)
    # Add batch dimension: (3, 224, 224) -> (1, 3, 224, 224)
    img_tensor = img_tensor.unsqueeze(0)
    return img_tensor.numpy()


# ============================================================
# 2. ACL Inference (using acl library)
# ============================================================
class ACLModel:
    """Encapsulates the full inference lifecycle of an Ascend ACL OM model.

    Performs ACL initialization, model loading, and input/output dataset creation
    once; repeated calls to infer() reuse the same model to avoid redundant
    init/finalize and model reloading. Must call close() after use to release resources.

    CANN ACL Python inference workflow (refer to official sampleResnetQuickStart):
    - acl.rt.malloc / acl.rt.free              Device memory allocation/deallocation
    - acl.create_data_buffer(ptr, size)        Create a data buffer with size
    - acl.mdl.add_dataset_buffer(dataset, buf) Add data buffer to dataset
    - acl.rt.memcpy / malloc_host / free_host  Host <-> Device memory copy
    - acl.mdl.execute                          Execute inference
    """

    # ACL_MEMCPY_HOST_TO_DEVICE = 1, ACL_MEMCPY_DEVICE_TO_HOST = 2
    _H2D = 1
    _D2H = 2
    # ACL_MEM_MALLOC_HUGE_FIRST = 0
    _MALLOC_POLICY = 0

    def __init__(self, om_model_path):
        import acl
        self.acl = acl

        self.model_id = None
        self.context = None
        self.input_dataset = None
        self.output_dataset = None
        self.input_buffer = 0
        self.output_buffer = 0
        self.input_size = 0
        self.output_size = 0
        self._desc = None

        self._setup(om_model_path)

    def _setup(self, om_model_path):
        acl = self.acl

        ret = acl.init()
        assert ret == 0, f"acl.init failed: {ret}"
        ret = acl.rt.set_device(0)
        assert ret == 0, f"set_device failed: {ret}"
        self.context, ret = acl.rt.create_context(0)
        assert ret == 0, f"create_context failed: {ret}"

        self.model_id, ret = acl.mdl.load_from_file(om_model_path)
        assert ret == 0, f"load_from_file failed: {ret}"

        self._desc = acl.mdl.create_desc()
        ret = acl.mdl.get_desc(self._desc, self.model_id)
        assert ret == 0, f"get_desc failed: {ret}"

        self.input_size = acl.mdl.get_input_size_by_index(self._desc, 0)
        self.output_size = acl.mdl.get_output_size_by_index(self._desc, 0)

        # Input dataset: malloc device memory -> create_data_buffer -> add_dataset_buffer
        self.input_dataset = acl.mdl.create_dataset()
        self.input_buffer, ret = acl.rt.malloc(self.input_size, self._MALLOC_POLICY)
        assert ret == 0, f"malloc input failed: {ret}"
        input_buf = acl.create_data_buffer(self.input_buffer, self.input_size)
        self.input_dataset, ret = acl.mdl.add_dataset_buffer(
            self.input_dataset, input_buf)
        assert ret == 0, f"add input buffer failed: {ret}"

        # Output dataset
        self.output_dataset = acl.mdl.create_dataset()
        self.output_buffer, ret = acl.rt.malloc(self.output_size, self._MALLOC_POLICY)
        assert ret == 0, f"malloc output failed: {ret}"
        output_buf = acl.create_data_buffer(self.output_buffer, self.output_size)
        self.output_dataset, ret = acl.mdl.add_dataset_buffer(
            self.output_dataset, output_buf)
        assert ret == 0, f"add output buffer failed: {ret}"

    def infer(self, input_data):
        """Run a single inference pass.

        Args:
            input_data: numpy array of shape (1, 3, 224, 224), dtype float32
        Returns:
            (output_data, elapsed_ms): output numpy array and inference latency (ms)
        """
        acl = self.acl
        input_data = np.ascontiguousarray(input_data, dtype=np.float32)

        # host -> device
        bytes_data = input_data.tobytes()
        host_ptr = acl.util.bytes_to_ptr(bytes_data)
        ret = acl.rt.memcpy(self.input_buffer, self.input_size,
                            host_ptr, input_data.nbytes, self._H2D)
        assert ret == 0, f"memcpy H2D failed: {ret}"

        # execute
        start = time.time()
        ret = acl.mdl.execute(self.model_id, self.input_dataset,
                              self.output_dataset)
        assert ret == 0, f"execute failed: {ret}"
        elapsed = (time.time() - start) * 1000

        # device -> host
        host_out, ret = acl.rt.malloc_host(self.output_size)
        assert ret == 0, f"malloc_host failed: {ret}"
        try:
            ret = acl.rt.memcpy(host_out, self.output_size,
                                self.output_buffer, self.output_size, self._D2H)
            assert ret == 0, f"memcpy D2H failed: {ret}"
            out_bytes = acl.util.ptr_to_bytes(host_out, self.output_size)
            output_data = np.frombuffer(out_bytes, dtype=np.float32).copy()
        finally:
            acl.rt.free_host(host_out)

        return output_data, elapsed

    def close(self):
        """Release ACL resources."""
        acl = self.acl
        if self.output_dataset is not None:
            acl.mdl.destroy_dataset(self.output_dataset)
        if self.input_dataset is not None:
            acl.mdl.destroy_dataset(self.input_dataset)
        if self.output_buffer:
            acl.rt.free(self.output_buffer)
        if self.input_buffer:
            acl.rt.free(self.input_buffer)
        if self._desc is not None:
            acl.mdl.destroy_desc(self._desc)
        if self.model_id is not None:
            acl.mdl.unload(self.model_id)
        if self.context is not None:
            acl.rt.destroy_context(self.context)
        acl.rt.reset_device(0)
        acl.finalize()


def simulate_inference(input_data):
    """Simulated inference (for workflow demonstration without an ACL environment)."""
    print("  [Simulated] Generating random output for workflow demonstration")
    time.sleep(0.01)
    return np.random.randn(2).astype(np.float32)


# ============================================================
# 3. Main Inference Pipeline
# ============================================================
def main():
    print("=" * 60)
    print("Step 7: Ascend Orange Pi ACL Inference")
    print("=" * 60)

    om_model = './models/student_model.om'
    if not os.path.exists(om_model):
        print(f"Warning: OM model {om_model} does not exist")
        print("Falling back to simulated inference for workflow demonstration")

    # Test images
    test_images = [
        ('../images/cat1.jpg', 'cat', 0),
        ('../images/cat2.jpg', 'cat', 0),
        ('../images/dog1.jpg', 'dog', 1),
        ('../images/dog2.jpg', 'dog', 1),
    ]

    class_names = ['cat', 'dog']
    correct = 0
    total = 0

    print("\nStarting inference...\n")
    print(f"{'Image':<20} {'True':<10} {'Pred':<10} {'Conf':<10} {'Result':<6}")
    print("-" * 60)

    # Initialize ACL model (once; reuse the same model across multiple images)
    acl_model = None
    if os.path.exists(om_model):
        try:
            acl_model = ACLModel(om_model)
        except ImportError:
            print("acl module is not installed; using simulated inference (for workflow demonstration)")
            acl_model = None

    try:
        for img_path, true_name, true_label in test_images:
            if not os.path.exists(img_path):
                print(f"  Skipping {img_path} (file does not exist)")
                continue

            # Preprocessing
            input_data = preprocess_image(img_path)

            # ACL inference
            if acl_model is not None:
                output, elapsed = acl_model.infer(input_data)
                print(f"  [ACL] Inference latency: {elapsed:.2f} ms")
            else:
                output = simulate_inference(input_data)

            # Postprocessing: softmax + argmax
            output_exp = np.exp(output - output.max())
            probs = output_exp / output_exp.sum()
            pred_label = int(np.argmax(probs))
            confidence = float(probs[pred_label])

            pred_name = class_names[pred_label]
            is_correct = pred_label == true_label
            correct += is_correct
            total += 1

            status = "OK" if is_correct else "FAIL"
            print(f"{os.path.basename(img_path):<20} {true_name:<10} "
                  f"{pred_name:<10} {confidence:<10.4f} {status:<6}")
    finally:
        if acl_model is not None:
            acl_model.close()

    # Summary
    print("\n" + "=" * 60)
    if total > 0:
        print(f"Inference completed: {correct}/{total} correct, Accuracy={correct/total*100:.1f}%")
    print("=" * 60)


if __name__ == '__main__':
    main()
