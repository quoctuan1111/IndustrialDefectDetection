"""Deterministic preprocessing for MVTec images and segmentation masks."""

from __future__ import annotations

import math
from typing import Sequence

import torch
from PIL import Image
from torch import Tensor


class ImageTransform:
    """Resize and crop images/masks; by default RGB values remain in [0, 1]."""

    def __init__(
        self,
        mean: Sequence[float] = (0.0, 0.0, 0.0),
        std: Sequence[float] = (1.0, 1.0, 1.0),
        resize_size: int = 256,
        crop_size: int = 224,
    ) -> None:
        if len(mean) != 3 or len(std) != 3:
            raise ValueError("mean and std must each contain three RGB values")
        if not all(math.isfinite(value) for value in mean):
            raise ValueError("mean values must be finite")
        if not all(math.isfinite(value) for value in std):
            raise ValueError("std values must be finite")
        if any(value <= 0 for value in std):
            raise ValueError("standard deviation values must be positive")
        if resize_size < crop_size or crop_size <= 0:
            raise ValueError("resize_size must be at least crop_size, and crop_size must be positive")

        self.resize_size = resize_size
        self.crop_size = crop_size
        self.mean = torch.tensor(mean, dtype=torch.float32).view(3, 1, 1)
        self.std = torch.tensor(std, dtype=torch.float32).view(3, 1, 1)

    def _resize_and_crop(self, image: Image.Image, interpolation: int) -> Image.Image:
        image = image.resize(
            (self.resize_size, self.resize_size),
            resample=interpolation,
        )
        left = (self.resize_size - self.crop_size) // 2
        top = (self.resize_size - self.crop_size) // 2
        return image.crop((left, top, left + self.crop_size, top + self.crop_size))

    def __call__(self, image: Image.Image) -> Tensor:
        """Convert an image to a normalized RGB tensor shaped [3, crop, crop]."""
        image = self._resize_and_crop(image.convert("RGB"), Image.Resampling.BILINEAR)
        width, height = image.size
        pixels = torch.frombuffer(bytearray(image.tobytes()), dtype=torch.uint8)
        tensor = pixels.reshape(height, width, 3).permute(2, 0, 1).to(torch.float32).div_(255.0)
        return (tensor - self.mean) / self.std

    def transform_mask(self, mask: Image.Image) -> Tensor:
        """Convert a mask to a binary float tensor shaped [1, crop, crop]."""
        mask = self._resize_and_crop(mask.convert("L"), Image.Resampling.NEAREST)
        width, height = mask.size
        pixels = torch.frombuffer(bytearray(mask.tobytes()), dtype=torch.uint8)
        tensor = pixels.reshape(1, height, width)
        return (tensor > 0).to(torch.float32)
