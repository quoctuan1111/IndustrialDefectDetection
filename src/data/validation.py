"""Read-only validation for the single-category MVTec AD Bottle dataset.

Run from the repository root with ``python -m src.data.validation``.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Mapping, Optional, Tuple, Union

from PIL import Image, UnidentifiedImageError

from .constants import DEFECT_CATEGORIES, IMAGE_EXTENSIONS, TEST_CATEGORIES

EXPECTED_TRAIN_COUNT = 209
EXPECTED_TEST_COUNTS = {
    "good": 20,
    "broken_large": 20,
    "broken_small": 22,
    "contamination": 21,
}


@dataclass(frozen=True)
class ValidationReport:
    """Dataset counts and path-specific validation errors."""

    train_count: int
    test_counts: Mapping[str, int]
    mask_count: int
    errors: Tuple[str, ...]

    @property
    def is_valid(self) -> bool:
        return not self.errors

    def format_summary(self) -> str:
        lines = [
            f"Training images: {self.train_count}",
            "Testing images by category:",
        ]
        lines.extend(f"  {category}: {count}" for category, count in self.test_counts.items())
        lines.append(f"Ground-truth masks: {self.mask_count}")
        if self.errors:
            lines.append(f"Validation errors ({len(self.errors)}):")
            lines.extend(f"  - {error}" for error in self.errors)
        else:
            lines.append("Validation passed.")
        return "\n".join(lines)


def _images_in(directory: Path) -> Tuple[Path, ...]:
    if not directory.is_dir():
        return ()
    return tuple(
        sorted(
            path
            for path in directory.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
    )


def _decode_size(path: Path) -> Optional[Tuple[int, int]]:
    try:
        with Image.open(path) as image:
            image.load()
            return image.size
    except (OSError, UnidentifiedImageError, ValueError):
        return None


def _decode_mask(path: Path) -> Optional[Tuple[Tuple[int, int], Tuple[int, ...]]]:
    try:
        with Image.open(path) as image:
            image.load()
            colors = image.convert("L").getcolors(maxcolors=256)
            pixel_values = tuple(sorted(value for _, value in colors or ()))
            return image.size, pixel_values
    except (OSError, UnidentifiedImageError, ValueError):
        return None


def validate_dataset(
    root: Union[Path, str],
    *,
    expected_train_count: Optional[int] = EXPECTED_TRAIN_COUNT,
    expected_test_counts: Optional[Mapping[str, int]] = None,
) -> ValidationReport:
    """Validate directory structure, decodability, counts, and image-mask pairs."""
    root = Path(root)
    if expected_test_counts is None:
        expected_test_counts = EXPECTED_TEST_COUNTS

    errors = []
    train_dir = root / "train" / "good"
    test_root = root / "test"
    mask_root = root / "ground_truth"

    required_directories = [
        train_dir,
        *(test_root / category for category in TEST_CATEGORIES),
        *(mask_root / category for category in DEFECT_CATEGORIES),
    ]
    for directory in required_directories:
        if not directory.is_dir():
            errors.append(f"Required directory does not exist: {directory}")

    for parent, valid_categories in (
        (root / "train", {"good"}),
        (test_root, set(TEST_CATEGORIES)),
        (mask_root, set(DEFECT_CATEGORIES)),
    ):
        if parent.is_dir():
            for child in sorted(parent.iterdir()):
                if child.is_dir() and child.name not in valid_categories:
                    errors.append(f"Unrecognized dataset category directory: {child}")

    train_paths = _images_in(train_dir)
    if expected_train_count is not None and len(train_paths) != expected_train_count:
        errors.append(
            f"Expected {expected_train_count} training images in {train_dir}, "
            f"found {len(train_paths)}"
        )

    test_paths: Dict[str, Tuple[Path, ...]] = {}
    test_counts: Dict[str, int] = {}
    for category in TEST_CATEGORIES:
        directory = test_root / category
        paths = _images_in(directory)
        test_paths[category] = paths
        test_counts[category] = len(paths)
        expected_count = expected_test_counts.get(category)
        if expected_count is not None and len(paths) != expected_count:
            errors.append(
                f"Expected {expected_count} images in {directory}, found {len(paths)}"
            )

    image_sizes: Dict[Path, Optional[Tuple[int, int]]] = {}
    for image_path in (*train_paths, *(p for paths in test_paths.values() for p in paths)):
        size = _decode_size(image_path)
        image_sizes[image_path] = size
        if size is None:
            errors.append(f"Image cannot be opened or decoded: {image_path}")

    expected_masks = set()
    mask_count = 0
    mask_sizes: Dict[Path, Optional[Tuple[int, int]]] = {}
    for category in DEFECT_CATEGORIES:
        mask_dir = mask_root / category
        category_masks = _images_in(mask_dir)
        mask_count += len(category_masks)
        for mask_path in category_masks:
            if not mask_path.name.lower().endswith("_mask.png"):
                errors.append(f"Unexpected ground-truth mask filename: {mask_path}")
            mask_data = _decode_mask(mask_path)
            if mask_data is None:
                errors.append(f"Mask cannot be opened or decoded: {mask_path}")
                mask_sizes[mask_path] = None
                continue
            mask_size, pixel_values = mask_data
            mask_sizes[mask_path] = mask_size
            invalid_values = sorted(set(pixel_values) - {0, 255})
            if invalid_values:
                errors.append(
                    f"Mask contains non-binary pixel values {invalid_values}: {mask_path}"
                )

        for image_path in test_paths[category]:
            mask_path = mask_dir / f"{image_path.stem}_mask.png"
            expected_masks.add(mask_path)
            if not mask_path.is_file():
                errors.append(
                    f"Missing ground-truth mask for image '{image_path}': {mask_path}"
                )
                continue
            mask_size = mask_sizes.get(mask_path)
            image_size = image_sizes.get(image_path)
            if mask_size is not None and image_size is not None and mask_size != image_size:
                errors.append(
                    f"Image and mask dimensions differ: image '{image_path}' "
                    f"is {image_size}, mask '{mask_path}' is {mask_size}"
                )

    actual_masks = {
        path
        for category in DEFECT_CATEGORIES
        for path in _images_in(mask_root / category)
        if path.name.lower().endswith("_mask.png")
    }
    for mask_path in sorted(actual_masks - expected_masks):
        errors.append(f"Ground-truth mask has no matching test image: {mask_path}")

    return ValidationReport(
        train_count=len(train_paths),
        test_counts=test_counts,
        mask_count=mask_count,
        errors=tuple(errors),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate an MVTec AD Bottle dataset.")
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("data") / "bottle",
        help="Dataset root containing train/, test/, and ground_truth/ (default: data/bottle)",
    )
    args = parser.parse_args()
    report = validate_dataset(args.root)
    print(report.format_summary())
    return 0 if report.is_valid else 1


if __name__ == "__main__":
    raise SystemExit(main())
