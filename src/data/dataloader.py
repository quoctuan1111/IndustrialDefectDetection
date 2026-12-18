"""DataLoader factories for training and evaluation datasets."""

from __future__ import annotations

from typing import Optional

import torch
from torch.utils.data import DataLoader, Dataset


def _make_dataloader(
    dataset: Dataset,
    *,
    batch_size: int,
    num_workers: int,
    shuffle: bool,
    seed: Optional[int],
) -> DataLoader:
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if num_workers < 0:
        raise ValueError("num_workers cannot be negative")

    generator = None
    if seed is not None:
        generator = torch.Generator()
        generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        generator=generator,
    )


def create_train_dataloader(
    dataset: Dataset,
    *,
    batch_size: int = 32,
    num_workers: int = 0,
    shuffle: bool = True,
    seed: Optional[int] = 42,
) -> DataLoader:
    """Create a training loader; defaults are safe for Windows development."""
    return _make_dataloader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=shuffle,
        seed=seed,
    )


def create_test_dataloader(
    dataset: Dataset,
    *,
    batch_size: int = 32,
    num_workers: int = 0,
    shuffle: bool = False,
    seed: Optional[int] = 42,
) -> DataLoader:
    """Create an evaluation loader with deterministic, unshuffled defaults."""
    return _make_dataloader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=shuffle,
        seed=seed,
    )
