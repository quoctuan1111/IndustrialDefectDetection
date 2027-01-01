from __future__ import annotations

import hashlib
import json
import shutil
from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest
import torch
import yaml
from anomalib.models import Patchcore

from src.models.checkpoint import (
    PatchcoreCheckpointError,
    load_patchcore_checkpoint,
    save_patchcore_checkpoint,
)
from src.models.patchcore import build_patchcore, load_patchcore_config


def _write_config(path: Path, config: dict[str, Any]) -> Path:
    path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return path


def _create_fitted_model(config_path: Path) -> Patchcore:
    torch.manual_seed(451)
    model = build_patchcore(config_path, pre_trained=False)
    feature_dimension = sum(model.model.feature_extractor.out_dims)
    model.model.memory_bank = torch.randn(16, feature_dimension, dtype=torch.float32)
    model._is_fitted.fill_(True)
    return model


@pytest.fixture(scope="module")
def checkpoint_artifact(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    root = tmp_path_factory.mktemp("patchcore-checkpoint")
    config = deepcopy(load_patchcore_config())
    config["model"]["backbone"] = "resnet18"
    config["model"]["pre_trained"] = False
    config_path = _write_config(root / "test-config.yaml", config)
    model = _create_fitted_model(config_path)
    model.eval()
    artifact_dir = root / "artifact"
    save_patchcore_checkpoint(model, artifact_dir, config_path=config_path)
    torch.manual_seed(452)
    image = torch.randn(1, 3, 224, 224)
    return {
        "artifact_dir": artifact_dir,
        "config_path": config_path,
        "model": model,
        "image": image,
    }


def _copy_artifact(source: Path, destination: Path) -> Path:
    shutil.copytree(source, destination)
    return destination


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _rewrite_checkpoint(artifact: Path, mutate) -> None:
    checkpoint = artifact / "checkpoint.pt"
    metadata_path = artifact / "metadata.json"
    state_dict = torch.load(checkpoint, map_location="cpu", weights_only=True)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    mutate(state_dict, metadata)
    torch.save(state_dict, checkpoint)
    metadata["checkpoint_sha256"] = _sha256(checkpoint)
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


def test_round_trip_restores_memory_bank_fitted_marker_backbone_and_inference(
    checkpoint_artifact: dict[str, Any],
) -> None:
    original = checkpoint_artifact["model"]
    restored = load_patchcore_checkpoint(checkpoint_artifact["artifact_dir"])

    assert restored.training is False
    assert restored._is_fitted.dtype == torch.bool
    assert restored._is_fitted.tolist() == [True]
    assert torch.equal(restored.model.memory_bank, original.model.memory_bank)
    for name, parameter in original.named_parameters():
        assert torch.equal(parameter.cpu(), dict(restored.named_parameters())[name].cpu())

    image = checkpoint_artifact["image"]
    with torch.inference_mode():
        expected = original(image)
        actual = restored(image)
    assert torch.allclose(expected.pred_score, actual.pred_score, atol=1e-6, rtol=1e-5)
    assert torch.allclose(expected.anomaly_map, actual.anomaly_map, atol=1e-6, rtol=1e-5)


def test_checkpoint_loads_with_weights_only_and_cpu_mapping(
    checkpoint_artifact: dict[str, Any],
) -> None:
    checkpoint = checkpoint_artifact["artifact_dir"] / "checkpoint.pt"
    state_dict = torch.load(checkpoint, map_location="cpu", weights_only=True)

    assert isinstance(state_dict, dict)
    assert all(value.device.type == "cpu" for value in state_dict.values())
    assert "model.memory_bank" in state_dict
    assert "_is_fitted" in state_dict


def test_artifact_contains_hashed_configuration_and_runtime_metadata(
    checkpoint_artifact: dict[str, Any],
) -> None:
    artifact = checkpoint_artifact["artifact_dir"]
    metadata = json.loads((artifact / "metadata.json").read_text(encoding="utf-8"))

    assert (artifact / "checkpoint.pt").is_file()
    assert (artifact / "config.yaml").is_file()
    assert metadata["model_name"] == "Patchcore"
    assert metadata["memory_bank_shape"] == list(
        checkpoint_artifact["model"].model.memory_bank.shape
    )
    assert metadata["fitted"] is True
    assert metadata["checkpoint_sha256"] == _sha256(artifact / "checkpoint.pt")
    assert metadata["config_sha256"] == hashlib.sha256(
        (artifact / "config.yaml").read_bytes()
    ).hexdigest()
    assert "training_metadata" not in metadata


def test_save_does_not_change_live_model_device_or_training_mode(
    checkpoint_artifact: dict[str, Any],
    tmp_path: Path,
) -> None:
    model = checkpoint_artifact["model"]
    model.train()
    parameter_device = next(model.parameters()).device

    save_patchcore_checkpoint(model, tmp_path / "new-artifact", config_path=checkpoint_artifact["config_path"])

    assert model.training is True
    assert next(model.parameters()).device == parameter_device


def test_save_refuses_to_overwrite_existing_artifact(
    checkpoint_artifact: dict[str, Any],
) -> None:
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        save_patchcore_checkpoint(
            checkpoint_artifact["model"],
            checkpoint_artifact["artifact_dir"],
            config_path=checkpoint_artifact["config_path"],
        )


def test_checkpoint_rejects_sha256_mismatch(
    checkpoint_artifact: dict[str, Any],
    tmp_path: Path,
) -> None:
    artifact = _copy_artifact(checkpoint_artifact["artifact_dir"], tmp_path / "tampered")
    with (artifact / "checkpoint.pt").open("ab") as checkpoint:
        checkpoint.write(b"tampered")

    with pytest.raises(PatchcoreCheckpointError, match="checkpoint_sha256 mismatch"):
        load_patchcore_checkpoint(artifact)


def test_checkpoint_rejects_configuration_sha256_mismatch(
    checkpoint_artifact: dict[str, Any],
    tmp_path: Path,
) -> None:
    artifact = _copy_artifact(checkpoint_artifact["artifact_dir"], tmp_path / "config-tampered")
    with (artifact / "config.yaml").open("a", encoding="utf-8") as config_file:
        config_file.write("\n")

    with pytest.raises(PatchcoreCheckpointError, match="config_sha256 mismatch"):
        load_patchcore_checkpoint(artifact)


@pytest.mark.parametrize("missing_file", ["checkpoint.pt", "metadata.json", "config.yaml"])
def test_checkpoint_rejects_missing_artifact_file(
    checkpoint_artifact: dict[str, Any],
    tmp_path: Path,
    missing_file: str,
) -> None:
    artifact = _copy_artifact(checkpoint_artifact["artifact_dir"], tmp_path / missing_file.replace(".", "-"))
    (artifact / missing_file).unlink()

    with pytest.raises(FileNotFoundError, match=missing_file):
        load_patchcore_checkpoint(artifact)


def test_checkpoint_rejects_unsupported_format_version(
    checkpoint_artifact: dict[str, Any],
    tmp_path: Path,
) -> None:
    artifact = _copy_artifact(checkpoint_artifact["artifact_dir"], tmp_path / "unsupported")
    metadata_path = artifact / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["artifact_format_version"] = 99
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

    with pytest.raises(PatchcoreCheckpointError, match="Unsupported artifact format version"):
        load_patchcore_checkpoint(artifact)


@pytest.mark.parametrize("missing_key", ["model.memory_bank", "_is_fitted"])
def test_checkpoint_rejects_missing_required_state(
    checkpoint_artifact: dict[str, Any],
    tmp_path: Path,
    missing_key: str,
) -> None:
    artifact = _copy_artifact(checkpoint_artifact["artifact_dir"], tmp_path / missing_key.replace(".", "-"))
    _rewrite_checkpoint(artifact, lambda state, metadata: state.pop(missing_key))

    with pytest.raises(PatchcoreCheckpointError, match="missing required PatchCore entries"):
        load_patchcore_checkpoint(artifact)


def test_checkpoint_rejects_unexpected_state_keys_with_strict_loading(
    checkpoint_artifact: dict[str, Any],
    tmp_path: Path,
) -> None:
    artifact = _copy_artifact(checkpoint_artifact["artifact_dir"], tmp_path / "unexpected-key")
    _rewrite_checkpoint(
        artifact,
        lambda state, metadata: state.update({"unexpected.tensor": torch.tensor(1)}),
    )

    with pytest.raises(PatchcoreCheckpointError, match="state_dict is incompatible"):
        load_patchcore_checkpoint(artifact)


def test_checkpoint_rejects_false_fitted_marker(
    checkpoint_artifact: dict[str, Any],
    tmp_path: Path,
) -> None:
    artifact = _copy_artifact(checkpoint_artifact["artifact_dir"], tmp_path / "unfitted")

    def clear_fitted(state: dict[str, torch.Tensor], metadata: dict[str, Any]) -> None:
        state["_is_fitted"] = torch.tensor([False])

    _rewrite_checkpoint(artifact, clear_fitted)

    with pytest.raises(PatchcoreCheckpointError, match="Saved _is_fitted marker"):
        load_patchcore_checkpoint(artifact)


def test_checkpoint_rejects_empty_memory_bank(
    checkpoint_artifact: dict[str, Any],
    tmp_path: Path,
) -> None:
    artifact = _copy_artifact(checkpoint_artifact["artifact_dir"], tmp_path / "empty-bank")

    def empty_bank(state: dict[str, torch.Tensor], metadata: dict[str, Any]) -> None:
        state["model.memory_bank"] = torch.empty((0, metadata["memory_bank_shape"][1]))

    _rewrite_checkpoint(artifact, empty_bank)

    with pytest.raises(PatchcoreCheckpointError, match="Saved Memory Bank is empty"):
        load_patchcore_checkpoint(artifact)


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_checkpoint_rejects_non_finite_memory_bank(
    checkpoint_artifact: dict[str, Any],
    tmp_path: Path,
    value: float,
) -> None:
    artifact = _copy_artifact(checkpoint_artifact["artifact_dir"], tmp_path / f"non-finite-{value}")

    def corrupt_bank(state: dict[str, torch.Tensor], metadata: dict[str, Any]) -> None:
        state["model.memory_bank"][0, 0] = value

    _rewrite_checkpoint(artifact, corrupt_bank)

    with pytest.raises(PatchcoreCheckpointError, match="NaN or infinite"):
        load_patchcore_checkpoint(artifact)


def test_save_rejects_unfitted_or_empty_memory_bank(
    checkpoint_artifact: dict[str, Any],
    tmp_path: Path,
) -> None:
    model = _create_fitted_model(checkpoint_artifact["config_path"])
    model._is_fitted.fill_(False)
    with pytest.raises(PatchcoreCheckpointError, match="not marked as fitted"):
        save_patchcore_checkpoint(model, tmp_path / "unfitted")

    model._is_fitted.fill_(True)
    model.model.memory_bank = torch.empty((0, model.model.memory_bank.shape[1]))
    with pytest.raises(PatchcoreCheckpointError, match="non-empty 2D tensor"):
        save_patchcore_checkpoint(model, tmp_path / "empty-bank")


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_save_rejects_non_finite_memory_bank(
    checkpoint_artifact: dict[str, Any],
    tmp_path: Path,
    value: float,
) -> None:
    model = _create_fitted_model(checkpoint_artifact["config_path"])
    model.model.memory_bank[0, 0] = value

    with pytest.raises(PatchcoreCheckpointError, match="NaN or infinite"):
        save_patchcore_checkpoint(model, tmp_path / "non-finite")


def test_checkpoint_rejects_architecture_mismatch_even_when_state_keys_match(
    checkpoint_artifact: dict[str, Any],
    tmp_path: Path,
) -> None:
    artifact = _copy_artifact(checkpoint_artifact["artifact_dir"], tmp_path / "wrong-layers")
    config_path = artifact / "config.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    config["model"]["layers"] = ["layer3"]
    config_bytes = yaml.safe_dump(config, sort_keys=False).encode("utf-8")
    config_path.write_bytes(config_bytes)

    metadata_path = artifact / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["config_sha256"] = hashlib.sha256(config_bytes).hexdigest()
    metadata["model_configuration"]["layers"] = ["layer3"]
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

    with pytest.raises(PatchcoreCheckpointError, match="feature dimension"):
        load_patchcore_checkpoint(artifact)


def test_checkpoint_rejects_incompatible_metadata(
    checkpoint_artifact: dict[str, Any],
    tmp_path: Path,
) -> None:
    artifact = _copy_artifact(checkpoint_artifact["artifact_dir"], tmp_path / "wrong-version")
    metadata_path = artifact / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["anomalib_version"] = "0.0.0"
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

    with pytest.raises(PatchcoreCheckpointError, match="Incompatible anomalib_version"):
        load_patchcore_checkpoint(artifact)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
def test_checkpoint_can_restore_to_cuda(
    checkpoint_artifact: dict[str, Any],
) -> None:
    model = load_patchcore_checkpoint(checkpoint_artifact["artifact_dir"], device="cuda")

    assert next(model.parameters()).device.type == "cuda"
    assert model.model.memory_bank.device.type == "cuda"
    assert model._is_fitted.device.type == "cuda"
    image = checkpoint_artifact["image"].cuda()
    with torch.inference_mode():
        output = model(image)
    assert torch.isfinite(output.pred_score).all()
    assert torch.isfinite(output.anomaly_map).all()
