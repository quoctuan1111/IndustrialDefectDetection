"""Single-epoch PatchCore training runner."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from anomalib.engine import Engine
from anomalib.models import Patchcore
from lightning.pytorch import seed_everything
from torch.utils.data import DataLoader

from src.data.anomalib_adapter import adapt_train_dataloader
from src.data.dataloader import create_train_dataloader
from src.data.dataset import MVTecTrainDataset
from src.data.validation import EXPECTED_TRAIN_COUNT
from src.models.checkpoint import save_patchcore_checkpoint
from src.models.patchcore import build_patchcore, load_patchcore_config


@dataclass(frozen=True)
class TrainingResult:
    """Summary of a completed PatchCore memory-bank fit."""

    training_images: int
    memory_bank_shape: tuple[int, int]
    seed: int


def _verify_memory_bank_ready(model: Patchcore) -> tuple[int, int]:
    """Return the fitted PatchCore memory-bank shape or fail explicitly."""
    fitted = getattr(model, "_is_fitted", None)
    patchcore_model = getattr(model, "model", None)
    memory_bank = getattr(patchcore_model, "memory_bank", None)
    if not isinstance(fitted, torch.Tensor) or not bool(fitted.item()):
        raise RuntimeError("PatchCore did not mark its memory bank as fitted")
    if (
        not isinstance(memory_bank, torch.Tensor)
        or memory_bank.ndim != 2
        or memory_bank.shape[0] == 0
        or memory_bank.shape[1] == 0
    ):
        raise RuntimeError("PatchCore memory bank is empty or has an invalid shape")
    return int(memory_bank.shape[0]), int(memory_bank.shape[1])


def train_patchcore(
    dataset_root: str | Path = Path("data") / "bottle",
    config_path: str | Path | None = None,
    artifact_dir: str | Path | None = None,
) -> TrainingResult:
    """Fit PatchCore's memory bank from the normal-only WS3 training set.

    This runner requires CUDA and intentionally does not create validation or
    test loaders, or fall back to CPU. When ``artifact_dir`` is supplied, save
    the fitted model as an inference-only artifact after training completes.
    """
    config = load_patchcore_config(config_path)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for PatchCore training; CPU fallback is disabled")

    training_config = config["training"]
    seed = training_config["seed"]
    seed_everything(seed, workers=True)

    dataset = MVTecTrainDataset(dataset_root)
    if len(dataset) != EXPECTED_TRAIN_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_TRAIN_COUNT} normal training images, found {len(dataset)}"
        )

    ws3_dataloader = create_train_dataloader(
        dataset,
        batch_size=training_config["batch_size"],
        shuffle=True,
        seed=seed,
    )
    train_dataloader: DataLoader = adapt_train_dataloader(ws3_dataloader)
    model = build_patchcore(config_path)

    trainer_config = config["trainer"]
    engine = Engine(
        accelerator=trainer_config["accelerator"],
        devices=trainer_config["devices"],
        precision=trainer_config["precision"],
        max_epochs=training_config["max_epochs"],
        barebones=True,
        enable_checkpointing=False,
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        num_sanity_val_steps=0,
    )
    engine.fit(model=model, train_dataloaders=train_dataloader)

    memory_bank_shape = _verify_memory_bank_ready(model)
    result = TrainingResult(
        training_images=len(dataset),
        memory_bank_shape=memory_bank_shape,
        seed=seed,
    )
    if artifact_dir is not None:
        save_patchcore_checkpoint(
            model,
            artifact_dir,
            config_path=config_path,
            training_metadata={
                "training_images": result.training_images,
                "memory_bank_shape": list(result.memory_bank_shape),
                "seed": result.seed,
                "batch_size": training_config["batch_size"],
                "max_epochs": training_config["max_epochs"],
            },
        )
    return result
