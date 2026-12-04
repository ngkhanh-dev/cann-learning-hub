# MNIST Dataset

Place the handwritten digit dataset `mnist.npz` (about 11 MB) in this directory.

## Getting the Dataset

MNIST is publicly available. Obtain the separately distributed `mnist.npz` using one of these methods:

1. **Direct download (recommended)**:

   ```bash
   wget -O mnist.npz https://www.qmpan.com/f/Ek8AF3/mnist.npz
   ```

2. **Notebook download**: Run the lab notebook. If `mnist.npz` is absent, it tries the direct download first and then falls back to the official source:

   ```
   https://www.qmpan.com/f/Ek8AF3/mnist.npz
   https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz
   ```

3. **Download with TensorFlow/Keras**:

   ```python
   import tensorflow as tf
   (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
   ```

Place `mnist.npz` in this directory. The notebook uses the local file when available.
