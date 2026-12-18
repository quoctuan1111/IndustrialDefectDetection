"""PyTorch datasets for normal-only training and labeled MVTec testing."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from PIL import Image, UnidentifiedImageError
from torch import Tensor
from torch.utils.data import Dataset

from .constants import DEFECT_CATEGORIES, IMAGE_EXTENSIONS, TEST_CATEGORIES
from .transforms import ImageTransform


def _image_files(directory: Path) -> List[Path]:
    return sorted(
        path
        for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def _open_rgb(path: Path) -> Image.Image:
    try:
        with Image.open(path) as image:
            image.load()
            return image.convert("RGB")
    except (OSError, UnidentifiedImageError, ValueError) as exc:
        raise RuntimeError(f"Unable to decode image: {path}") from exc


def _open_mask(path: Path) -> Image.Image:
    try:
        with Image.open(path) as image:
            image.load()
            return image.convert("L")
    except (OSError, UnidentifiedImageError, ValueError) as exc:
        raise RuntimeError(f"Unable to decode mask: {path}") from exc


class MVTecTrainDataset(Dataset[Dict[str, Any]]):
    """Load normal images exclusively from ``root/train/good``."""

    def __init__(
        self,
        root: Union[Path, str],
        transform: Optional[ImageTransform] = None,
    ) -> None:
        self.root = Path(root)
        self.image_dir = self.root / "train" / "good"
        if not self.image_dir.is_dir():
            raise FileNotFoundError(f"Training image directory does not exist: {self.image_dir}")
        self.image_paths = _image_files(self.image_dir)
        if not self.image_paths:
            raise ValueError(f"No supported training images found in: {self.image_dir}")
        self.transform = transform or ImageTransform()

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        path = self.image_paths[index]
        image = _open_rgb(path)
        return {
            "image": self.transform(image),
            "image_path": str(path),
        }


class MVTecTestDataset(Dataset[Dict[str, Any]]):
    """Load all test categories and pair defective images with masks by stem."""

    def __init__(
        self,
        root: Union[Path, str],
        transform: Optional[ImageTransform] = None,
    ) -> None:
        self.root = Path(root)
        self.transform = transform or ImageTransform()
        self.samples: List[tuple[Path, Optional[Path], str, int]] = []

        for category in TEST_CATEGORIES:
            image_dir = self.root / "test" / category
            if not image_dir.is_dir():
                raise FileNotFoundError(f"Test image directory does not exist: {image_dir}")
            for image_path in _image_files(image_dir):
                if category == "good":
                    self.samples.append((image_path, None, category, 0))
                    continue

                mask_path = (
                    self.root
                    / "ground_truth"
                    / category
                    / f"{image_path.stem}_mask.png"
                )
                if not mask_path.is_file():
                    raise FileNotFoundError(
                        f"Ground-truth mask for image '{image_path}' does not exist: {mask_path}"
                    )
                self.samples.append((image_path, mask_path, category, 1))

        if not self.samples:
            raise ValueError(f"No supported test images found in: {self.root / 'test'}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        image_path, mask_path, defect_type, image_label = self.samples[index]
        image = self.transform(_open_rgb(image_path))
        if mask_path is None:
            mask = image.new_zeros((1, *image.shape[-2:]))
        else:
            raw_mask = _open_mask(mask_path)
            mask = self.transform.transform_mask(raw_mask)
            if mask.size(1) != image.size(1) or mask.size(2) != image.size(2):
                raise RuntimeError(
                    f"Image and mask preprocessing produced incompatible shapes for "
                    f"'{image_path}' and '{mask_path}'"
                )

        return {
            "image": image,
            "image_label": image_label,
            "mask": mask,
            "image_path": str(image_path),
            "defect_type": defect_type,
        }
