

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Optional, Union

import numpy as np
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


try:
    import mindspore as ms
    import mindspore.dataset as ds
    import mindspore.dataset.transforms as transforms
    import mindspore.dataset.vision as vision

    MINDSPORE_IMPORT_ERROR: Optional[Exception] = None
except ImportError as exc:  # pragma: no cover - MindSpore availability depends on runtime environment
    ms = None
    ds = None
    transforms = None
    vision = None
    MINDSPORE_IMPORT_ERROR = exc


IMAGE_SUFFIXES = {".ppm", ".png", ".jpg", ".jpeg"}
DEFAULT_DATA_DIR = Path(__file__).resolve().parent / "data"
DEFAULT_IMAGE_SIZE = (48, 48)

try:
    RESAMPLE_BILINEAR = Image.Resampling.BILINEAR
except AttributeError:  # pragma: no cover
    RESAMPLE_BILINEAR = Image.BILINEAR


def ensure_mindspore_available() -> None:
    """Provide a clear error message if MindSpore is missing before creating datasets."""

    if MINDSPORE_IMPORT_ERROR is not None:
        raise ImportError(
            "MindSpore is not installed in the current Python environment, so ImageFolderDataset cannot be created. "
            "Please install a version of mindspore compatible with your local or cloud environment."
        ) from MINDSPORE_IMPORT_ERROR


def normalize_image_size(image_size: Union[int, tuple[int, int], list[int]]) -> tuple[int, int]:
    """Normalize image_size into a (height, width) 2-tuple."""

    if isinstance(image_size, int):
        if image_size <= 0:
            raise ValueError("image_size must be a positive integer")
        return (image_size, image_size)

    if isinstance(image_size, (tuple, list)) and len(image_size) == 2:
        height, width = int(image_size[0]), int(image_size[1])
        if height <= 0 or width <= 0:
            raise ValueError("Both height and width in image_size must be positive integers")
        return (height, width)

    raise ValueError("image_size must be an int, or a tuple/list of length 2")


def resolve_num_parallel_workers(
    num_parallel_workers: Optional[int] = None,
    server_fast: bool = False,
) -> int:
    """Determine a reliable number of data-loading parallel workers based on the runtime scenario."""

    if num_parallel_workers is not None and int(num_parallel_workers) > 0:
        return int(num_parallel_workers)

    cpu_count = os.cpu_count() or 4
    if server_fast:
        return max(4, min(16, cpu_count // 2 if cpu_count >= 8 else cpu_count))
    return max(1, min(4, cpu_count))


def configure_dataset_runtime(prefetch_size: Optional[int] = None) -> None:
    """Configure MindSpore dataset runtime parameters."""

    ensure_mindspore_available()

    if prefetch_size is not None and int(prefetch_size) > 0:
        ds.config.set_prefetch_size(int(prefetch_size))


def list_prepared_class_dirs(split_dir: Path) -> list[Path]:
    """List class subdirectories in the prepared data directory."""

    if not split_dir.exists() or not split_dir.is_dir():
        return []

    class_dirs = [path for path in split_dir.iterdir() if path.is_dir() and path.name.isdigit()]
    return sorted(class_dirs, key=lambda path: int(path.name))


def count_images_in_class_dir(class_dir: Path) -> int:
    """Count the number of images in a single class directory."""

    count = 0
    for image_path in class_dir.rglob("*"):
        if image_path.is_file() and image_path.suffix.lower() in IMAGE_SUFFIXES:
            count += 1
    return count


def validate_prepared_split(split_dir: Path) -> tuple[list[Path], int]:
    """Verify that the prepared data directory is valid for ImageFolderDataset."""

    if not split_dir.exists():
        raise FileNotFoundError(
            f"Data directory does not exist: {split_dir}\n"
        )

    if not split_dir.is_dir():
        raise NotADirectoryError(f"Provided path is not a directory: {split_dir}")

    class_dirs = list_prepared_class_dirs(split_dir)
    if not class_dirs:
        raise ValueError(
            f"No class subdirectories found in directory: {split_dir}\n"
            "Expected structure should resemble src/data/train/00000/*.ppm or src/data/test/00000/*.ppm."
        )

    invalid_class_dirs: list[str] = []
    for child in split_dir.iterdir():
        if not child.is_dir() or child.name.isdigit():
            continue
        if count_images_in_class_dir(child) > 0:
            invalid_class_dirs.append(child.name)

    if invalid_class_dirs:
        invalid_names = ", ".join(sorted(invalid_class_dirs))
        raise ValueError(
            f"Non-numeric class directories detected: {invalid_names}\n"
            "Please ensure src/data/train and src/data/test contain only numeric class folders such as 00000."
        )

    total_image_count = sum(count_images_in_class_dir(class_dir) for class_dir in class_dirs)
    if total_image_count == 0:
        raise ValueError(
            f"Class subdirectories exist, but contain no images: {split_dir}\n"
        )

    return class_dirs, total_image_count


def resolve_split_dir(data_dir: Union[str, Path], split_name: str) -> Path:
    """Support passing either the data root directory or data/train / data/test directly."""

    data_dir = Path(data_dir)
    if data_dir.name.lower() == split_name.lower():
        return data_dir
    return data_dir / split_name


def build_train_image_transforms(
    image_size: tuple[int, int],
    light_augment: bool = False,
) -> list[object]:
    """Build the training set image preprocessing and lightweight augmentation pipeline.

    Augmentations are kept conservative:
    1. Small-angle rotation;
    2. Slight translation and scaling;
    3. Mild brightness/contrast jitter.
    """

    ensure_mindspore_available()

    if light_augment:
        return [
            vision.Decode(),
            vision.Resize(image_size, interpolation=vision.Inter.BILINEAR),
            vision.RandomRotation(degrees=8, resample=vision.Inter.BILINEAR, expand=False, fill_value=0),
            vision.RandomColorAdjust(brightness=(0.95, 1.05), contrast=(0.95, 1.05)),
            vision.Rescale(1.0 / 255.0, 0.0),
            vision.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5], is_hwc=True),
            vision.HWC2CHW(),
        ]

    return [
        vision.Decode(),
        vision.Resize(image_size, interpolation=vision.Inter.BILINEAR),
        vision.RandomRotation(degrees=10, resample=vision.Inter.BILINEAR, expand=False, fill_value=0),
        vision.RandomAffine(
            degrees=0,
            translate=(0.08, 0.08),
            scale=(0.95, 1.05),
            resample=vision.Inter.BILINEAR,
            fill_value=0,
        ),
        vision.RandomColorAdjust(brightness=(0.9, 1.1), contrast=(0.9, 1.1)),
        vision.Rescale(1.0 / 255.0, 0.0),
        vision.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5], is_hwc=True),
        vision.HWC2CHW(),
    ]


def build_eval_image_transforms(image_size: tuple[int, int]) -> list[object]:
    """Build the validation/test image preprocessing pipeline."""

    ensure_mindspore_available()

    return [
        vision.Decode(),
        vision.Resize(image_size, interpolation=vision.Inter.BILINEAR),
        vision.Rescale(1.0 / 255.0, 0.0),
        vision.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5], is_hwc=True),
        vision.HWC2CHW(),
    ]


def create_imagefolder_dataset(
    split_dir: Union[str, Path],
    image_size: Union[int, tuple[int, int]] = DEFAULT_IMAGE_SIZE,
    batch_size: int = 32,
    shuffle: bool = True,
    num_samples: Optional[int] = None,
    drop_remainder: bool = False,
    is_training: bool = False,
    num_parallel_workers: Optional[int] = None,
    prefetch_size: Optional[int] = None,
    server_fast: bool = False,
):
    """Create a generic ImageFolderDataset."""

    ensure_mindspore_available()

    if batch_size <= 0:
        raise ValueError("batch_size must be a positive integer")

    split_dir = Path(split_dir)
    normalize_size = normalize_image_size(image_size)
    validate_prepared_split(split_dir)
    configure_dataset_runtime(prefetch_size=prefetch_size)
    resolved_workers = resolve_num_parallel_workers(
        num_parallel_workers=num_parallel_workers,
        server_fast=server_fast,
    )

    dataset = ds.ImageFolderDataset(
        dataset_dir=str(split_dir),
        shuffle=shuffle,
        num_samples=num_samples,
        num_parallel_workers=resolved_workers,
    )
    dataset = dataset.map(
        operations=build_train_image_transforms(
            normalize_size,
            light_augment=server_fast and is_training,
        )
        if is_training
        else build_eval_image_transforms(normalize_size),
        input_columns=["image"],
        num_parallel_workers=resolved_workers,
    )
    dataset = dataset.map(
        operations=transforms.TypeCast(ms.int32),
        input_columns=["label"],
        num_parallel_workers=resolved_workers,
    )
    dataset = dataset.batch(batch_size, drop_remainder=drop_remainder)
    return dataset


def create_train_dataset(
    data_dir: Union[str, Path] = DEFAULT_DATA_DIR,
    image_size: Union[int, tuple[int, int]] = DEFAULT_IMAGE_SIZE,
    batch_size: int = 32,
    shuffle: bool = True,
    num_samples: Optional[int] = None,
    augment: bool = True,
    drop_remainder: bool = False,
    num_parallel_workers: Optional[int] = None,
    prefetch_size: Optional[int] = None,
    server_fast: bool = False,
):
    """Create the training set data pipeline."""

    train_dir = resolve_split_dir(data_dir, "train")
    return create_imagefolder_dataset(
        split_dir=train_dir,
        image_size=image_size,
        batch_size=batch_size,
        shuffle=shuffle,
        num_samples=num_samples,
        drop_remainder=drop_remainder,
        is_training=augment,
        num_parallel_workers=num_parallel_workers,
        prefetch_size=prefetch_size,
        server_fast=server_fast,
    )


def create_test_dataset(
    data_dir: Union[str, Path] = DEFAULT_DATA_DIR,
    image_size: Union[int, tuple[int, int]] = DEFAULT_IMAGE_SIZE,
    batch_size: int = 32,
    shuffle: bool = False,
    num_samples: Optional[int] = None,
    drop_remainder: bool = False,
    num_parallel_workers: Optional[int] = None,
    prefetch_size: Optional[int] = None,
    server_fast: bool = False,
):
    """Create the test set data pipeline."""

    test_dir = resolve_split_dir(data_dir, "test")
    return create_imagefolder_dataset(
        split_dir=test_dir,
        image_size=image_size,
        batch_size=batch_size,
        shuffle=shuffle,
        num_samples=num_samples,
        drop_remainder=drop_remainder,
        is_training=False,
        num_parallel_workers=num_parallel_workers,
        prefetch_size=prefetch_size,
        server_fast=server_fast,
    )


def scan_class_folders(data_dir: Union[str, Path]) -> list[tuple[Path, int]]:
    """Scan class directories and return a list of (image_path, label) tuples."""

    split_dir = Path(data_dir)
    class_dirs = list_prepared_class_dirs(split_dir)

    records: list[tuple[Path, int]] = []
    for class_dir in class_dirs:
        label = int(class_dir.name)
        for image_path in sorted(class_dir.rglob("*")):
            if image_path.is_file() and image_path.suffix.lower() in IMAGE_SUFFIXES:
                records.append((image_path, label))

    return records


def load_single_image(image_path: Path, image_size: Union[int, tuple[int, int]] = DEFAULT_IMAGE_SIZE) -> np.ndarray:
    """Load a single image and convert it to a CHW float array ready for model input."""

    height, width = normalize_image_size(image_size)

    with Image.open(image_path) as image:
        image = image.convert("RGB")
        image = image.resize((width, height), RESAMPLE_BILINEAR)
        array = np.asarray(image, dtype=np.float32) / 255.0

    return np.transpose(array, (2, 0, 1)).astype(np.float32)


def load_folder_samples(
    data_dir: Union[str, Path],
    image_size: Union[int, tuple[int, int]] = DEFAULT_IMAGE_SIZE,
) -> tuple[np.ndarray, np.ndarray]:
    """Load prepared class directories into NumPy arrays."""

    split_dir = Path(data_dir)
    records = scan_class_folders(split_dir)
    height, width = normalize_image_size(image_size)

    if not records:
        empty_images = np.empty((0, 3, height, width), dtype=np.float32)
        empty_labels = np.empty((0,), dtype=np.int32)
        return empty_images, empty_labels

    images = [load_single_image(path, image_size=(height, width)) for path, _ in records]
    labels = [label for _, label in records]

    return np.stack(images).astype(np.float32), np.asarray(labels, dtype=np.int32)


def create_numpy_dataset(
    images: np.ndarray,
    labels: np.ndarray,
    batch_size: int = 32,
    shuffle: bool = True,
    drop_remainder: bool = False,
):
    """Wrap NumPy arrays into a MindSpore dataset."""

    ensure_mindspore_available()

    if batch_size <= 0:
        raise ValueError("batch_size must be a positive integer")
    if len(images) == 0 or len(labels) == 0:
        raise ValueError("Input arrays are empty; cannot create MindSpore dataset")

    dataset = ds.NumpySlicesDataset(
        {"image": images.astype(np.float32), "label": labels.astype(np.int32)},
        shuffle=shuffle,
    )
    return dataset.batch(batch_size, drop_remainder=drop_remainder)


def create_image_dataset(
    data_dir: Union[str, Path],
    batch_size: int = 32,
    shuffle: bool = True,
    image_size: Union[int, tuple[int, int]] = DEFAULT_IMAGE_SIZE,
    drop_remainder: bool = False,
    is_training: bool = False,
    num_parallel_workers: Optional[int] = None,
    prefetch_size: Optional[int] = None,
    server_fast: bool = False,
):
    """Generic entry point for backward compatibility with legacy code."""

    return create_imagefolder_dataset(
        split_dir=Path(data_dir),
        image_size=image_size,
        batch_size=batch_size,
        shuffle=shuffle,
        num_samples=None,
        drop_remainder=drop_remainder,
        is_training=is_training,
        num_parallel_workers=num_parallel_workers,
        prefetch_size=prefetch_size,
        server_fast=server_fast,
    )


def debug_main() -> None:
    """Debug entry point: verify that the training and test sets can be loaded properly."""

    print("=" * 72)
    print("GTSRB ImageFolderDataset Debug Entry")
    print("=" * 72)
    print("This debug script expects prepared data in src/data/train and src/data/test")

    train_dataset = create_train_dataset(
        data_dir=DEFAULT_DATA_DIR,
        image_size=DEFAULT_IMAGE_SIZE,
        batch_size=8,
        shuffle=False,
    )
    test_dataset = create_test_dataset(
        data_dir=DEFAULT_DATA_DIR,
        image_size=DEFAULT_IMAGE_SIZE,
        batch_size=8,
        shuffle=False,
    )

    print(f"Training set dataset size (in batches): {train_dataset.get_dataset_size()}")
    print(f"Test set dataset size (in batches): {test_dataset.get_dataset_size()}")

    first_batch = next(train_dataset.create_dict_iterator(output_numpy=True))
    print(f"Batch image shape: {first_batch['image'].shape}")
    print(f"Batch label shape: {first_batch['label'].shape}")


if __name__ == "__main__":
    try:
        debug_main()
    except Exception as exc:  # noqa: BLE001
        print(f"[Error] dataset.py debug failed: {exc}")
        raise
