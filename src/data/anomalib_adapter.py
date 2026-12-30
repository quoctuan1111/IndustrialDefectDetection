"""Adapt WS3 DataLoaders to Anomalib 2.9.1 image batches."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from typing import Any

from anomalib.data import ImageBatch
from torch.utils.data import DataLoader, IterableDataset

BatchMapping = Mapping[str, Any]
BatchConverter = Callable[[BatchMapping], ImageBatch]


def _image_paths(batch: BatchMapping) -> list[str]:
    paths = batch["image_path"]
    if isinstance(paths, str) or not isinstance(paths, Sequence):
        raise TypeError("image_path must be a sequence of strings")
    if not all(isinstance(path, str) for path in paths):
        raise TypeError("image_path must contain only strings")
    return list(paths)


def convert_train_batch(batch: BatchMapping) -> ImageBatch:
    """Convert a WS3 normal-only training batch without adding labels or masks."""
    if set(batch) != {"image", "image_path"}:
        raise ValueError("Training batches must contain only image and image_path")
    return ImageBatch(
        image=batch["image"],
        image_path=_image_paths(batch),
    )


def convert_test_batch(batch: BatchMapping) -> ImageBatch:
    """Convert a WS3 test batch to Anomalib's canonical label and mask fields.

    Anomalib 2.9.1's ImageBatch has no metadata field, so defect_type is not
    included in the returned batch.
    """
    expected_fields = {"image", "image_label", "mask", "image_path", "defect_type"}
    if set(batch) != expected_fields:
        raise ValueError(f"Test batches must contain exactly {sorted(expected_fields)}")
    return ImageBatch(
        image=batch["image"],
        gt_label=batch["image_label"],
        gt_mask=batch["mask"],
        image_path=_image_paths(batch),
    )


class _AdaptedBatchStream(IterableDataset[ImageBatch]):
    """Yield Anomalib batches while preserving the underlying WS3 DataLoader."""

    def __init__(self, dataloader: DataLoader, converter: BatchConverter) -> None:
        self.dataloader = dataloader
        self.converter = converter

    def __iter__(self) -> Iterator[ImageBatch]:
        for batch in self.dataloader:
            yield self.converter(batch)

    def __len__(self) -> int:
        return len(self.dataloader)


def _adapt_dataloader(dataloader: DataLoader, converter: BatchConverter) -> DataLoader:
    return DataLoader(
        _AdaptedBatchStream(dataloader, converter),
        batch_size=None,
        num_workers=0,
    )


def adapt_train_dataloader(dataloader: DataLoader) -> DataLoader:
    """Return a DataLoader suitable for passing as Engine.fit's train_dataloaders."""
    return _adapt_dataloader(dataloader, convert_train_batch)


def adapt_test_dataloader(dataloader: DataLoader) -> DataLoader:
    """Return a DataLoader suitable for passing as Engine.fit's val_dataloaders."""
    return _adapt_dataloader(dataloader, convert_test_batch)
