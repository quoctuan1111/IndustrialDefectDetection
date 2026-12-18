from pathlib import Path
from typing import Dict

import pytest
import torch
from PIL import Image

from src.data.dataloader import create_test_dataloader, create_train_dataloader
from src.data.constants import DEFECT_CATEGORIES, TEST_CATEGORIES
from src.data.dataset import MVTecTestDataset, MVTecTrainDataset
from src.data.transforms import ImageTransform
from src.data.validation import validate_dataset


def _save_rgb(path: Path, color=(20, 40, 60)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (32, 32), color).save(path)


def _save_mask(path: Path, point) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    mask = Image.new("L", (32, 32), 0)
    mask.putpixel(point, 255)
    mask.save(path)


@pytest.fixture
def dataset_root(tmp_path: Path) -> Path:
    root = tmp_path / "bottle"
    _save_rgb(root / "train" / "good" / "000.png")
    for category in TEST_CATEGORIES:
        _save_rgb(root / "test" / category / "000.png")
    for index, category in enumerate(DEFECT_CATEGORIES):
        _save_mask(
            root / "ground_truth" / category / "000_mask.png",
            (10 + index, 12 + index),
        )
    return root


def test_training_uses_only_good_images_without_ground_truth(dataset_root: Path) -> None:
    _save_rgb(dataset_root / "train" / "broken" / "defective.png")
    (dataset_root / "ground_truth").rename(dataset_root / "unused_ground_truth")
    dataset = MVTecTrainDataset(dataset_root)

    assert len(dataset) == 1
    assert Path(dataset[0]["image_path"]).parent.name == "good"


def test_training_sample_fields_and_tensor_shape(dataset_root: Path) -> None:
    sample = MVTecTrainDataset(dataset_root)[0]

    assert set(sample) == {"image", "image_path"}
    assert sample["image"].shape == (3, 224, 224)
    assert sample["image"].dtype == torch.float32
    assert isinstance(sample["image_path"], str)


def test_testing_reads_every_category_and_labels_samples(dataset_root: Path) -> None:
    dataset = MVTecTestDataset(dataset_root)
    samples = [dataset[index] for index in range(len(dataset))]
    by_category: Dict[str, list] = {}
    for sample in samples:
        by_category.setdefault(sample["defect_type"], []).append(sample)

    assert set(by_category) == set(TEST_CATEGORIES)
    assert all(sample["image_label"] == 0 for sample in by_category["good"])
    assert all(
        sample["image_label"] == 1
        for category in DEFECT_CATEGORIES
        for sample in by_category[category]
    )


def test_good_images_get_zero_masks(dataset_root: Path) -> None:
    dataset = MVTecTestDataset(dataset_root)
    sample = next(
        dataset[index]
        for index in range(len(dataset))
        if dataset[index]["defect_type"] == "good"
    )

    assert sample["mask"].shape == (1, 224, 224)
    assert sample["mask"].dtype == torch.float32
    assert torch.count_nonzero(sample["mask"]) == 0


def test_good_mask_shape_matches_transformed_image(dataset_root: Path) -> None:
    class SmallerImageTransform(ImageTransform):
        def __call__(self, image: Image.Image) -> torch.Tensor:
            return super().__call__(image)[:, :100, :120]

    sample = MVTecTestDataset(dataset_root, transform=SmallerImageTransform())[0]

    assert sample["mask"].shape == (1, *sample["image"].shape[-2:])


def test_defective_masks_pair_by_stem_and_remain_binary(dataset_root: Path) -> None:
    dataset = MVTecTestDataset(dataset_root)
    for index, category in enumerate(DEFECT_CATEGORIES):
        sample_index = next(
            i for i, record in enumerate(dataset.samples) if record[2] == category
        )
        sample = dataset[sample_index]
        assert sample["mask"].shape == (1, 224, 224)
        assert sample["mask"].dtype == torch.float32
        assert sample["image"].shape[1:] == sample["mask"].shape[1:]
        assert set(torch.unique(sample["mask"]).tolist()).issubset({0.0, 1.0})
        assert sample["mask"][0, 80 + 8 * index, 64 + 8 * index] == 1
        assert sample["mask"].sum() == 64


def test_image_normalization_is_configurable(dataset_root: Path) -> None:
    sample = MVTecTrainDataset(
        dataset_root,
        transform=ImageTransform(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
    )[0]
    expected = [(value / 255.0 - 0.5) / 0.5 for value in (20, 40, 60)]

    assert sample["image"][:, 100, 100].tolist() == pytest.approx(expected)


@pytest.mark.parametrize(
    ("mean", "std"),
    [
        ((float("nan"), 0.0, 0.0), (1.0, 1.0, 1.0)),
        ((float("inf"), 0.0, 0.0), (1.0, 1.0, 1.0)),
        ((float("-inf"), 0.0, 0.0), (1.0, 1.0, 1.0)),
        ((0.0, 0.0, 0.0), (float("nan"), 1.0, 1.0)),
        ((0.0, 0.0, 0.0), (float("inf"), 1.0, 1.0)),
        ((0.0, 0.0, 0.0), (float("-inf"), 1.0, 1.0)),
    ],
)
def test_transform_rejects_non_finite_normalization_values(mean, std) -> None:
    with pytest.raises(ValueError, match="finite"):
        ImageTransform(mean=mean, std=std)


def test_missing_mask_names_expected_path(dataset_root: Path) -> None:
    expected_path = dataset_root / "ground_truth" / "broken_small" / "000_mask.png"
    expected_path.unlink()

    with pytest.raises(FileNotFoundError, match="000_mask.png"):
        MVTecTestDataset(dataset_root)


def test_corrupt_image_error_includes_path(dataset_root: Path) -> None:
    corrupt_path = dataset_root / "train" / "good" / "broken.png"
    corrupt_path.write_bytes(b"not an image")
    dataset = MVTecTrainDataset(dataset_root)

    with pytest.raises(RuntimeError, match="broken.png"):
        dataset[1]


def test_validation_counts_and_checks_dimensions(dataset_root: Path) -> None:
    report = validate_dataset(
        dataset_root,
        expected_train_count=1,
        expected_test_counts={category: 1 for category in TEST_CATEGORIES},
    )

    assert report.is_valid
    assert report.train_count == 1
    assert report.test_counts == {category: 1 for category in TEST_CATEGORIES}
    assert report.mask_count == len(DEFECT_CATEGORIES)

    mismatched_mask = dataset_root / "ground_truth" / "broken_large" / "000_mask.png"
    Image.new("L", (16, 16), 0).save(mismatched_mask)
    report = validate_dataset(
        dataset_root,
        expected_train_count=1,
        expected_test_counts={category: 1 for category in TEST_CATEGORIES},
    )
    assert not report.is_valid
    assert any("dimensions differ" in error for error in report.errors)
    assert str(mismatched_mask) in "\n".join(report.errors)


def test_validation_reports_corrupted_image_path(dataset_root: Path) -> None:
    corrupt_path = dataset_root / "test" / "good" / "corrupt.png"
    corrupt_path.write_bytes(b"not an image")
    report = validate_dataset(
        dataset_root,
        expected_train_count=1,
        expected_test_counts={"good": 2, "broken_large": 1, "broken_small": 1, "contamination": 1},
    )

    assert not report.is_valid
    assert any(str(corrupt_path) in error and "decoded" in error for error in report.errors)


def test_validation_rejects_non_binary_mask_pixels(dataset_root: Path) -> None:
    mask_path = dataset_root / "ground_truth" / "broken_large" / "000_mask.png"
    mask = Image.new("L", (32, 32), 0)
    mask.putpixel((10, 10), 128)
    mask.save(mask_path)

    report = validate_dataset(
        dataset_root,
        expected_train_count=1,
        expected_test_counts={category: 1 for category in TEST_CATEGORIES},
    )

    assert not report.is_valid
    assert any(
        "non-binary pixel values [128]" in error and str(mask_path) in error
        for error in report.errors
    )


def test_dataloaders_return_expected_batches(dataset_root: Path) -> None:
    train_batch = next(iter(create_train_dataloader(MVTecTrainDataset(dataset_root), batch_size=1)))
    test_batch = next(iter(create_test_dataloader(MVTecTestDataset(dataset_root), batch_size=2)))

    assert set(train_batch) == {"image", "image_path"}
    assert train_batch["image"].shape == (1, 3, 224, 224)
    assert set(test_batch) == {
        "image",
        "image_label",
        "mask",
        "image_path",
        "defect_type",
    }
    assert test_batch["image"].shape == (2, 3, 224, 224)
    assert test_batch["mask"].shape == (2, 1, 224, 224)


def test_seeded_training_loaders_have_reproducible_order(dataset_root: Path) -> None:
    for index in range(5):
        _save_rgb(dataset_root / "train" / "good" / f"{index + 1:03}.png", (index, 0, 0))
    dataset = MVTecTrainDataset(dataset_root)

    first = list(create_train_dataloader(dataset, batch_size=2, seed=7))
    second = list(create_train_dataloader(dataset, batch_size=2, seed=7))
    assert torch.equal(
        torch.cat([batch["image"] for batch in first]),
        torch.cat([batch["image"] for batch in second]),
    )
