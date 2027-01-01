from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import yaml
from anomalib.data import ImageBatch
from torch.utils.data import Dataset

import src.training.train as training
from src.models.patchcore import load_patchcore_config
from src.training.train import TrainingResult


class _SyntheticTrainingDataset(Dataset[dict[str, Any]]):
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    def __len__(self) -> int:
        return training.EXPECTED_TRAIN_COUNT

    def __getitem__(self, index: int) -> dict[str, Any]:
        return {
            "image": torch.zeros((3, 8, 8), dtype=torch.float32),
            "image_path": str(self.root / "train" / "good" / f"{index:03}.png"),
        }


class _FittedProbeModel:
    def __init__(self) -> None:
        self._is_fitted = torch.tensor([False])
        self.model = SimpleNamespace(memory_bank=torch.empty(0))


def _install_training_fakes(monkeypatch, *, events: list[str] | None = None) -> dict[str, Any]:
    captured: dict[str, Any] = {}
    model = _FittedProbeModel()
    real_create_loader = training.create_train_dataloader
    real_adapt_loader = training.adapt_train_dataloader

    def fake_seed(seed: int, *, workers: bool) -> int:
        captured["seed_call"] = (seed, workers)
        if events is not None:
            events.append("seed")
        return seed

    def fake_model_builder(config_path: str | Path | None = None) -> _FittedProbeModel:
        captured["model_config_path"] = config_path
        if events is not None:
            events.append("model")
        return model

    def create_loader(dataset: Dataset, **kwargs: Any):
        captured["dataset"] = dataset
        captured["loader_options"] = kwargs
        return real_create_loader(dataset, **kwargs)

    def adapt_loader(dataloader):
        captured["ws3_dataloader"] = dataloader
        adapted = real_adapt_loader(dataloader)
        captured["adapted_dataloader"] = adapted
        return adapted

    class FakeEngine:
        def __init__(self, **kwargs: Any) -> None:
            captured["engine_options"] = kwargs
            self.batch_sizes: list[int] = []

        def fit(self, **kwargs: Any) -> None:
            captured["fit_arguments"] = kwargs
            if events is not None:
                events.append("fit")
            batches = list(kwargs["train_dataloaders"])
            assert all(isinstance(batch, ImageBatch) for batch in batches)
            assert all(batch.gt_label is None and batch.gt_mask is None for batch in batches)
            self.batch_sizes = [batch.image.shape[0] for batch in batches]
            captured["batch_sizes"] = self.batch_sizes
            model.model.memory_bank = torch.ones((12, 8), dtype=torch.float32)
            model._is_fitted = torch.tensor([True])

    monkeypatch.setattr(training, "seed_everything", fake_seed)
    monkeypatch.setattr(training, "build_patchcore", fake_model_builder)
    monkeypatch.setattr(training, "MVTecTrainDataset", _SyntheticTrainingDataset)
    monkeypatch.setattr(training, "create_train_dataloader", create_loader)
    monkeypatch.setattr(training, "adapt_train_dataloader", adapt_loader)
    monkeypatch.setattr(training, "Engine", FakeEngine)
    monkeypatch.setattr(training.torch.cuda, "is_available", lambda: True)
    captured["model"] = model
    return captured


def test_training_configuration_is_loaded_and_validated(tmp_path: Path) -> None:
    config = load_patchcore_config()
    assert config["training"] == {"batch_size": 16, "max_epochs": 1, "seed": 42}

    config["training"]["batch_size"] = 0
    config_path = tmp_path / "patchcore.yaml"
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    with pytest.raises(ValueError, match="training.batch_size"):
        load_patchcore_config(config_path)


def test_runner_uses_seeded_ws3_loader_adapter_and_training_only(monkeypatch, tmp_path: Path) -> None:
    events: list[str] = []
    captured = _install_training_fakes(monkeypatch, events=events)
    result = training.train_patchcore(dataset_root=tmp_path)
    config = load_patchcore_config()

    assert events.index("seed") < events.index("model") < events.index("fit")
    assert captured["seed_call"] == (config["training"]["seed"], True)
    assert isinstance(captured["dataset"], _SyntheticTrainingDataset)
    assert captured["loader_options"] == {
        "batch_size": config["training"]["batch_size"],
        "shuffle": True,
        "seed": config["training"]["seed"],
    }
    assert captured["adapted_dataloader"] is not captured["ws3_dataloader"]
    assert set(captured["fit_arguments"]) == {"model", "train_dataloaders"}
    assert captured["fit_arguments"]["model"] is captured["model"]
    assert captured["fit_arguments"]["train_dataloaders"] is captured["adapted_dataloader"]
    assert captured["batch_sizes"] == [16] * 13 + [1]  # 209 samples at batch size 16
    assert result == TrainingResult(
        training_images=training.EXPECTED_TRAIN_COUNT,
        memory_bank_shape=(12, 8),
        seed=config["training"]["seed"],
    )


def test_engine_receives_fp32_cuda_single_epoch_and_no_checkpointing(monkeypatch, tmp_path: Path) -> None:
    captured = _install_training_fakes(monkeypatch)
    training.train_patchcore(dataset_root=tmp_path)
    config = load_patchcore_config()
    engine_options = captured["engine_options"]

    assert engine_options["accelerator"] == config["trainer"]["accelerator"] == "cuda"
    assert engine_options["devices"] == config["trainer"]["devices"] == 1
    assert engine_options["precision"] == config["trainer"]["precision"] == "32-true"
    assert engine_options["max_epochs"] == config["training"]["max_epochs"] == 1
    assert engine_options["barebones"] is True
    assert engine_options["enable_checkpointing"] is False
    assert engine_options["logger"] is False
    assert "callbacks" not in engine_options
    assert set(captured["fit_arguments"]) == {"model", "train_dataloaders"}


def test_cuda_unavailable_fails_before_seeding_or_model_construction(monkeypatch) -> None:
    monkeypatch.setattr(training.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(
        training,
        "seed_everything",
        lambda *args, **kwargs: pytest.fail("seed must not be set before CUDA validation"),
    )
    monkeypatch.setattr(
        training,
        "build_patchcore",
        lambda *args, **kwargs: pytest.fail("model must not be constructed without CUDA"),
    )

    with pytest.raises(RuntimeError, match="CUDA is required"):
        training.train_patchcore()


def test_memory_bank_readiness_requires_fitted_nonempty_two_dimensional_bank() -> None:
    model = _FittedProbeModel()
    with pytest.raises(RuntimeError, match="did not mark"):
        training._verify_memory_bank_ready(model)

    model._is_fitted = torch.tensor([True])
    with pytest.raises(RuntimeError, match="empty or has an invalid shape"):
        training._verify_memory_bank_ready(model)

    model.model.memory_bank = torch.ones((7, 5))
    assert training._verify_memory_bank_ready(model) == (7, 5)


def test_runner_saves_inference_artifact_only_when_requested(monkeypatch, tmp_path: Path) -> None:
    events: list[str] = []
    captured = _install_training_fakes(monkeypatch, events=events)
    saved: dict[str, Any] = {}

    def save_checkpoint(model, artifact_dir, *, config_path, training_metadata) -> Path:
        events.append("save")
        saved.update(
            model=model,
            artifact_dir=artifact_dir,
            config_path=config_path,
            training_metadata=training_metadata,
        )
        return Path(artifact_dir)

    monkeypatch.setattr(training, "save_patchcore_checkpoint", save_checkpoint)
    artifact_dir = tmp_path / "artifacts" / "patchcore"
    result = training.train_patchcore(dataset_root=tmp_path, artifact_dir=artifact_dir)

    assert events[-2:] == ["fit", "save"]
    assert saved["model"] is captured["model"]
    assert saved["artifact_dir"] == artifact_dir
    assert saved["training_metadata"] == {
        "training_images": result.training_images,
        "memory_bank_shape": list(result.memory_bank_shape),
        "seed": result.seed,
        "batch_size": 16,
        "max_epochs": 1,
    }

