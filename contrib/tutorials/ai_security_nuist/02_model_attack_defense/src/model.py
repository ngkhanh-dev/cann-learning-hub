"""Model definition module.

Provides a teaching-friendly CNN that improves upon the initial three-layer
convolutional baseline:
1. Supports three normalization options: batch / group / none;
2. Moderately increases channel capacity;
3. Uses global average pooling to avoid hardcoding the input resolution to 32x32.
"""

from __future__ import annotations

import mindspore.nn as nn
import mindspore.ops as ops


SUPPORTED_NORM_TYPES = ("group", "batch", "none")
SUPPORTED_POOL_TYPES = ("adaptive", "reduce_mean")


class Identity(nn.Cell):
    """Identity mapping compatible across MindSpore versions."""

    def construct(self, x):
        return x


class ReduceMeanGlobalAvgPool2d(nn.Cell):
    """Global average pooling implemented with ReduceMean for Ascend stability."""

    def __init__(self) -> None:
        super().__init__()
        self.reduce_mean = ops.ReduceMean(keep_dims=True)

    def construct(self, x):
        return self.reduce_mean(x, (2, 3))


def pick_group_count(num_channels: int) -> int:
    """Select a stable number of groups for GroupNorm."""

    for group_count in (16, 8, 4, 2, 1):
        if num_channels % group_count == 0:
            return group_count
    return 1


def make_conv_norm(num_channels: int, norm_type: str) -> nn.Cell:
    """Create a normalization layer for convolutional feature maps."""

    normalized_type = str(norm_type).lower().strip()
    if normalized_type == "batch":
        return nn.BatchNorm2d(num_channels)
    if normalized_type == "group":
        return nn.GroupNorm(pick_group_count(num_channels), num_channels)
    if normalized_type == "none":
        return Identity()
    raise ValueError(f"Unsupported norm_type: {norm_type}; valid options: {SUPPORTED_NORM_TYPES}")


def make_dense_norm(num_features: int, norm_type: str) -> nn.Cell:
    """Create a normalization layer for dense layer outputs."""

    normalized_type = str(norm_type).lower().strip()
    if normalized_type == "batch":
        return nn.BatchNorm1d(num_features)
    if normalized_type == "group":
        return nn.LayerNorm((num_features,))
    if normalized_type == "none":
        return Identity()
    raise ValueError(f"Unsupported norm_type: {norm_type}; valid options: {SUPPORTED_NORM_TYPES}")


class ConvBNReLU(nn.Cell):
    """Basic convolutional block: Conv2d + Normalization + ReLU."""

    def __init__(self, in_channels: int, out_channels: int, norm_type: str = "group") -> None:
        super().__init__()
        self.block = nn.SequentialCell(
            [
                nn.Conv2d(in_channels, out_channels, kernel_size=3, pad_mode="pad", padding=1, has_bias=False),
                make_conv_norm(out_channels, norm_type),
                nn.ReLU(),
            ]
        )

    def construct(self, x):
        return self.block(x)


class SimpleCNN(nn.Cell):
    """A compact-to-medium CNN suitable for GTSRB.

    Design principles:
    1. Clean architecture that is easy for beginners to follow;
    2. Deeper than the initial baseline while remaining far simpler than ResNet;
    3. Supports 32x32, 48x48, 64x64, and other input resolutions via global average pooling.
    """

    def __init__(
        self,
        num_classes: int = 43,
        input_channels: int = 3,
        norm_type: str = "group",
        pool_type: str = "adaptive",
    ) -> None:
        super().__init__()
        self.norm_type = str(norm_type).lower().strip()
        if self.norm_type not in SUPPORTED_NORM_TYPES:
            raise ValueError(f"Unsupported norm_type: {norm_type}; valid options: {SUPPORTED_NORM_TYPES}")
        self.pool_type = str(pool_type).lower().strip()
        if self.pool_type not in SUPPORTED_POOL_TYPES:
            raise ValueError(f"Unsupported pool_type: {pool_type}; valid options: {SUPPORTED_POOL_TYPES}")

        # Use two small convolutions per stage followed by a pooling layer.
        # This learns edges, textures, and local shapes better than pooling right after a single convolution.
        self.features = nn.SequentialCell(
            [
                ConvBNReLU(input_channels, 32, norm_type=self.norm_type),
                ConvBNReLU(32, 32, norm_type=self.norm_type),
                nn.MaxPool2d(kernel_size=2, stride=2),
                ConvBNReLU(32, 64, norm_type=self.norm_type),
                ConvBNReLU(64, 64, norm_type=self.norm_type),
                nn.MaxPool2d(kernel_size=2, stride=2),
                ConvBNReLU(64, 128, norm_type=self.norm_type),
                ConvBNReLU(128, 128, norm_type=self.norm_type),
                nn.MaxPool2d(kernel_size=2, stride=2),
                ConvBNReLU(128, 256, norm_type=self.norm_type),
                ConvBNReLU(256, 256, norm_type=self.norm_type),
            ]
        )

        # Lab 4 uses AdaptiveAvgPool2d by default; Lab 5 real-time detection can explicitly switch to ReduceMean to avoid Ascend operator issues.
        if self.pool_type == "reduce_mean":
            self.pool = ReduceMeanGlobalAvgPool2d()
        else:
            self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.SequentialCell(
            [
                nn.Flatten(),
                nn.Dense(256, 128),
                make_dense_norm(128, self.norm_type),
                nn.ReLU(),
                nn.Dropout(p=0.3),
                nn.Dense(128, num_classes),
            ]
        )

    def construct(self, x):
        """Define forward propagation."""

        x = self.features(x)
        x = self.pool(x)
        x = self.classifier(x)
        return x


def create_model(
    num_classes: int = 43,
    input_channels: int = 3,
    norm_type: str = "group",
    pool_type: str = "adaptive",
) -> SimpleCNN:
    """Unified model creation entry point."""

    return SimpleCNN(
        num_classes=num_classes,
        input_channels=input_channels,
        norm_type=norm_type,
        pool_type=pool_type,
    )
