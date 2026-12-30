from typing import Any

import pytest
import torch
from anomalib.data import ImageBatch
from torch.utils.data import Dataset

from src.data.anomalib_adapter import (
    adapt_test_dataloader,
    adapt_train_dataloader,
    convert_test_batch,
    convert_train_batch,
)
from src.data.dataloader import create_test_dataloader, create_train_dataloader


def _image(index: int) -> torch.Tensor:
    return torch.full((3, 224, 224), index / 10, dtype=torch.float32)


def _test_batch() -> dict[str, Any]:
    return {
        "image": torch.stack((_image(1), _image(2))),
        "image_label": torch.tensor([0, 1], dtype=torch.int64),
        "mask": torch.zeros((2, 1, 224, 224), dtype=torch.float32),
        "image_path": ["good/000.png", "broken_small/001.png"],
        "defect_type": ["good", "broken_small"],
    }


def test_convert_train_batch_keeps_images_and_paths_without_annotations() -> None:
    images = torch.stack((_image(1), _image(2)))
    batch = convert_train_batch(
        {"image": images, "image_path": ["train/good/000.png", "train/good/001.png"]}
    )

    assert isinstance(batch, ImageBatch)
    assert batch.image.shape == (2, 3, 224, 224)
    assert batch.image.dtype == torch.float32
    assert torch.equal(batch.image, images)
    assert batch.gt_label is None
    assert batch.gt_mask is None
    assert batch.image_path == ["train/good/000.png", "train/good/001.png"]


def test_convert_test_batch_uses_anomalib_annotation_formats_and_paths() -> None:
    source = _test_batch()
    source["mask"][1, 0, 12, 19] = 1
    batch = convert_test_batch(source)

    assert isinstance(batch, ImageBatch)
    assert batch.image.shape == (2, 3, 224, 224)
    assert batch.image.dtype == torch.float32
    assert torch.equal(batch.image, source["image"])
    assert batch.gt_label.shape == (2,)
    assert batch.gt_label.dtype == torch.bool
    assert batch.gt_label.tolist() == [False, True]
    assert batch.gt_mask.shape == (2, 224, 224)
    assert batch.gt_mask.dtype == torch.bool
    assert torch.equal(batch.gt_mask, source["mask"][:, 0].bool())
    assert batch.image_path == source["image_path"]
    assert not hasattr(batch, "metadata")


class _SyntheticSamples(Dataset[dict[str, Any]]):
    def __init__(self, training: bool, count: int) -> None:
        self.training = training
        self.count = count

    def __len__(self) -> int:
        return self.count

    def __getitem__(self, index: int) -> dict[str, Any]:
        sample: dict[str, Any] = {
            "image": _image(index),
            "image_path": f"{'train/good' if self.training else 'test/good'}/{index:03}.png",
        }
        if not self.training:
            sample.update(
                image_label=index % 2,
                mask=torch.zeros((1, 224, 224), dtype=torch.float32),
                defect_type="good" if index % 2 == 0 else "broken_large",
            )
        return sample


@pytest.mark.parametrize("training", [True, False])
def test_adapted_dataloaders_preserve_multiple_batches(training: bool) -> None:
    samples = _SyntheticSamples(training, count=5)
    if training:
        ws3_loader = create_train_dataloader(samples, batch_size=2, shuffle=False)
        adapted_loader = adapt_train_dataloader(ws3_loader)
    else:
        ws3_loader = create_test_dataloader(samples, batch_size=2)
        adapted_loader = adapt_test_dataloader(ws3_loader)

    batches = list(adapted_loader)

    assert len(adapted_loader) == 3
    assert [batch.image.shape[0] for batch in batches] == [2, 2, 1]
    assert [path for batch in batches for path in batch.image_path] == [
        f"{'train/good' if training else 'test/good'}/{index:03}.png"
        for index in range(5)
    ]
    if training:
        assert all(batch.gt_label is None and batch.gt_mask is None for batch in batches)
    else:
        assert all(batch.gt_label.shape == (batch.image.shape[0],) for batch in batches)
        assert all(batch.gt_mask.shape == (batch.image.shape[0], 224, 224) for batch in batches)

