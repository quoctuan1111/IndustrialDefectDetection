"""Inference-only PatchCore checkpoint persistence."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import pickle
import platform
import tempfile
from collections import OrderedDict
from collections.abc import Mapping
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from typing import Any

import torch
import yaml
from anomalib.models import Patchcore
from torchvision.transforms.v2 import Normalize

from src.models.patchcore import build_patchcore, load_patchcore_config

ARTIFACT_FORMAT_VERSION = 1
_CHECKPOINT_NAME = "checkpoint.pt"
_CONFIG_NAME = "config.yaml"
_METADATA_NAME = "metadata.json"
_MODEL_CONFIGURATION_KEYS = (
    "backbone",
    "pre_trained",
    "layers",
    "coreset_sampling_ratio",
    "num_neighbors",
    "precision",
)
_DTYPE_BY_NAME = {
    str(torch.float16): torch.float16,
    str(torch.float32): torch.float32,
}


class PatchcoreCheckpointError(ValueError):
    """Raised when a PatchCore inference artifact is invalid or incompatible."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _runtime_versions() -> dict[str, str]:
    return {
        "python_version": platform.python_version(),
        "pytorch_version": str(torch.__version__),
        "anomalib_version": version("anomalib"),
        "lightning_version": version("lightning"),
    }


def _expected_feature_dimension(model: Patchcore) -> int:
    extractor = getattr(model.model, "feature_extractor", None)
    dimensions = getattr(extractor, "out_dims", None)
    if not dimensions or not all(isinstance(value, int) and value > 0 for value in dimensions):
        raise PatchcoreCheckpointError(
            "PatchCore feature extractor does not expose valid output dimensions"
        )
    return sum(dimensions)


def _validate_model_configuration(model: Patchcore, config: Mapping[str, Any]) -> int:
    model_config = config["model"]
    actual = {
        "backbone": model.model.backbone,
        "layers": list(model.model.layers),
        "coreset_sampling_ratio": model.coreset_sampling_ratio,
        "num_neighbors": model.model.num_neighbors,
    }
    expected = {
        "backbone": model_config["backbone"],
        "layers": list(model_config["layers"]),
        "coreset_sampling_ratio": model_config["coreset_sampling_ratio"],
        "num_neighbors": model_config["num_neighbors"],
    }
    if actual != expected:
        raise PatchcoreCheckpointError(
            f"Model architecture does not match the supplied configuration: "
            f"expected {expected}, got {actual}"
        )
    transform = getattr(getattr(model, "pre_processor", None), "transform", None)
    if not isinstance(transform, Normalize):
        raise PatchcoreCheckpointError(
            "PatchCore preprocessing must use the configured torchvision Normalize transform"
        )
    for name in ("mean", "std"):
        actual_values = torch.as_tensor(getattr(transform, name), dtype=torch.float32).reshape(-1)
        expected_values = torch.tensor(config["preprocessing"][name], dtype=torch.float32)
        if not torch.equal(actual_values, expected_values):
            raise PatchcoreCheckpointError(
                f"PatchCore preprocessing {name} does not match the supplied configuration"
            )
    expected_dtype = _DTYPE_BY_NAME.get(f"torch.{model_config['precision'].lower()}")
    if expected_dtype is None:
        raise PatchcoreCheckpointError(
            f"Unsupported PatchCore precision in configuration: {model_config['precision']}"
        )
    bank = model.model.memory_bank
    if bank.dtype != expected_dtype:
        raise PatchcoreCheckpointError(
            f"Memory Bank dtype {bank.dtype} does not match configured precision {expected_dtype}"
        )
    expected_dimension = _expected_feature_dimension(model)
    if bank.shape[1] != expected_dimension:
        raise PatchcoreCheckpointError(
            f"Memory Bank feature dimension {bank.shape[1]} does not match the configured "
            f"feature layers dimension {expected_dimension}"
        )
    return expected_dimension


def _validate_fitted_model(
    model: Patchcore,
    config: Mapping[str, Any],
) -> tuple[torch.Tensor, int]:
    if not isinstance(model, Patchcore):
        raise TypeError("model must be an Anomalib Patchcore instance")

    fitted = getattr(model, "_is_fitted", None)
    if (
        not isinstance(fitted, torch.Tensor)
        or fitted.dtype != torch.bool
        or fitted.numel() != 1
        or not bool(fitted.item())
    ):
        raise PatchcoreCheckpointError("PatchCore model is not marked as fitted")

    memory_bank = getattr(getattr(model, "model", None), "memory_bank", None)
    if not isinstance(memory_bank, torch.Tensor):
        raise PatchcoreCheckpointError("PatchCore Memory Bank is missing or is not a tensor")
    if memory_bank.ndim != 2 or memory_bank.shape[0] == 0 or memory_bank.shape[1] == 0:
        raise PatchcoreCheckpointError(
            f"PatchCore Memory Bank must be a non-empty 2D tensor; got shape {tuple(memory_bank.shape)}"
        )
    if not bool(torch.isfinite(memory_bank).all().item()):
        raise PatchcoreCheckpointError("PatchCore Memory Bank contains NaN or infinite values")

    expected_dimension = _validate_model_configuration(model, config)
    return memory_bank, expected_dimension


def _model_configuration(config: Mapping[str, Any]) -> dict[str, Any]:
    return {key: config["model"][key] for key in _MODEL_CONFIGURATION_KEYS}


def _validate_metadata(
    metadata: object,
    config_bytes: bytes,
    checkpoint_path: Path,
) -> dict[str, Any]:
    if not isinstance(metadata, dict):
        raise PatchcoreCheckpointError("Checkpoint metadata must be a JSON object")
    required = {
        "artifact_format_version",
        "model_name",
        "created_at_utc",
        "python_version",
        "pytorch_version",
        "anomalib_version",
        "lightning_version",
        "model_configuration",
        "preprocessing_configuration",
        "memory_bank_shape",
        "memory_bank_dtype",
        "fitted",
        "checkpoint_sha256",
        "config_sha256",
    }
    missing = sorted(required - metadata.keys())
    if missing:
        raise PatchcoreCheckpointError(f"Checkpoint metadata is missing required fields: {missing}")
    if type(metadata["artifact_format_version"]) is not int or (
        metadata["artifact_format_version"] != ARTIFACT_FORMAT_VERSION
    ):
        raise PatchcoreCheckpointError(
            f"Unsupported artifact format version: {metadata['artifact_format_version']!r}"
        )
    if metadata["model_name"] != "Patchcore":
        raise PatchcoreCheckpointError(
            f"Unsupported model name in checkpoint metadata: {metadata['model_name']!r}"
        )
    timestamp = metadata["created_at_utc"]
    if not isinstance(timestamp, str):
        raise PatchcoreCheckpointError("created_at_utc must be a UTC timestamp string")
    try:
        parsed_timestamp = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
    except ValueError as exc:
        raise PatchcoreCheckpointError("created_at_utc is not a valid ISO-8601 timestamp") from exc
    if (
        parsed_timestamp.tzinfo is None
        or parsed_timestamp.utcoffset() != timezone.utc.utcoffset(parsed_timestamp)
    ):
        raise PatchcoreCheckpointError("created_at_utc must include the UTC timezone")

    for name, expected in _runtime_versions().items():
        actual = metadata[name]
        if not isinstance(actual, str) or actual != expected:
            raise PatchcoreCheckpointError(
                f"Incompatible {name}: artifact has {actual!r}, runtime requires {expected!r}"
            )

    for name, expected_hash in (
        ("config_sha256", hashlib.sha256(config_bytes).hexdigest()),
        ("checkpoint_sha256", _sha256(checkpoint_path)),
    ):
        recorded_hash = metadata[name]
        if (
            not isinstance(recorded_hash, str)
            or len(recorded_hash) != 64
            or not all(character in "0123456789abcdefABCDEF" for character in recorded_hash)
        ):
            raise PatchcoreCheckpointError(f"Metadata field {name} must be a SHA-256 hex digest")
        if not hmac.compare_digest(recorded_hash.lower(), expected_hash):
            raise PatchcoreCheckpointError(f"{name} mismatch; artifact integrity verification failed")

    shape = metadata["memory_bank_shape"]
    if (
        not isinstance(shape, list)
        or len(shape) != 2
        or not all(type(dimension) is int and dimension > 0 for dimension in shape)
    ):
        raise PatchcoreCheckpointError("memory_bank_shape metadata must contain two positive integers")
    if (
        not isinstance(metadata["memory_bank_dtype"], str)
        or metadata["memory_bank_dtype"] not in _DTYPE_BY_NAME
    ):
        raise PatchcoreCheckpointError(
            f"Unsupported Memory Bank dtype in metadata: {metadata['memory_bank_dtype']!r}"
        )
    if metadata["fitted"] is not True:
        raise PatchcoreCheckpointError("Checkpoint metadata does not indicate a fitted model")
    if "training_metadata" in metadata and not isinstance(metadata["training_metadata"], dict):
        raise PatchcoreCheckpointError("training_metadata must be a JSON object when provided")
    return metadata


def save_patchcore_checkpoint(
    model: Patchcore,
    artifact_dir: str | Path,
    *,
    config_path: str | Path | None = None,
    training_metadata: Mapping[str, Any] | None = None,
) -> Path:
    """Atomically save an inference-only PatchCore artifact.

    Existing artifact directories are not overwritten. The artifact is first
    assembled in a sibling directory and exposed with one directory rename.
    """
    config = load_patchcore_config(config_path)
    memory_bank, _ = _validate_fitted_model(model, config)
    if training_metadata is not None:
        if not isinstance(training_metadata, Mapping):
            raise TypeError("training_metadata must be a mapping or None")
        training_metadata_json = json.loads(json.dumps(training_metadata, allow_nan=False))
    else:
        training_metadata_json = None

    target = Path(artifact_dir)
    parent = target.parent
    parent.mkdir(parents=True, exist_ok=True)
    if target.exists() or target.is_symlink():
        raise FileExistsError(f"Refusing to overwrite existing PatchCore artifact: {target}")

    config_bytes = yaml.safe_dump(config, sort_keys=False, allow_unicode=False).encode("utf-8")
    state_dict = model.state_dict()
    cpu_state_dict: OrderedDict[str, torch.Tensor] = OrderedDict()
    for key, value in state_dict.items():
        if not isinstance(value, torch.Tensor):
            raise PatchcoreCheckpointError(
                f"state_dict entry {key!r} is not a tensor; inference artifacts require tensor-only state"
            )
        cpu_state_dict[key] = value.detach().to(device="cpu", copy=True)
    cpu_state_dict._metadata = getattr(state_dict, "_metadata", {}).copy()
    missing_state = {"_is_fitted", "model.memory_bank"} - cpu_state_dict.keys()
    if missing_state:
        raise PatchcoreCheckpointError(
            f"state_dict is missing required PatchCore entries: {sorted(missing_state)}"
        )

    metadata: dict[str, Any] = {
        "artifact_format_version": ARTIFACT_FORMAT_VERSION,
        "model_name": "Patchcore",
        "created_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        **_runtime_versions(),
        "model_configuration": _model_configuration(config),
        "preprocessing_configuration": config["preprocessing"],
        "memory_bank_shape": list(memory_bank.shape),
        "memory_bank_dtype": str(memory_bank.dtype),
        "fitted": True,
        "checkpoint_sha256": "",
        "config_sha256": hashlib.sha256(config_bytes).hexdigest(),
    }
    if training_metadata_json is not None:
        metadata["training_metadata"] = training_metadata_json

    with tempfile.TemporaryDirectory(prefix=".patchcore-staging-", dir=parent) as staging_name:
        staging = Path(staging_name)
        config_temp = staging / f"{_CONFIG_NAME}.tmp"
        config_temp.write_bytes(config_bytes)
        os.replace(config_temp, staging / _CONFIG_NAME)

        checkpoint_temp = staging / f"{_CHECKPOINT_NAME}.tmp"
        torch.save(cpu_state_dict, checkpoint_temp)
        os.replace(checkpoint_temp, staging / _CHECKPOINT_NAME)
        metadata["checkpoint_sha256"] = _sha256(staging / _CHECKPOINT_NAME)

        metadata_temp = staging / f"{_METADATA_NAME}.tmp"
        metadata_temp.write_text(
            json.dumps(metadata, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        os.replace(metadata_temp, staging / _METADATA_NAME)
        os.replace(staging, target)

    return target


def load_patchcore_checkpoint(
    artifact_dir: str | Path,
    *,
    device: str | torch.device = "cpu",
) -> Patchcore:
    """Load and validate an inference-only PatchCore artifact."""
    artifact = Path(artifact_dir)
    paths = {
        "checkpoint": artifact / _CHECKPOINT_NAME,
        "metadata": artifact / _METADATA_NAME,
        "config": artifact / _CONFIG_NAME,
    }
    for name, path in paths.items():
        if not path.is_file():
            raise FileNotFoundError(f"PatchCore artifact {name} file is missing: {path}")

    metadata = json.loads(paths["metadata"].read_text(encoding="utf-8"))
    config_bytes = paths["config"].read_bytes()
    metadata = _validate_metadata(metadata, config_bytes, paths["checkpoint"])

    config = load_patchcore_config(paths["config"])
    if metadata["model_configuration"] != _model_configuration(config):
        raise PatchcoreCheckpointError("Model configuration does not match checkpoint metadata")
    if metadata["preprocessing_configuration"] != config["preprocessing"]:
        raise PatchcoreCheckpointError("Preprocessing configuration does not match checkpoint metadata")

    try:
        state_dict = torch.load(
            paths["checkpoint"],
            map_location="cpu",
            weights_only=True,
        )
    except (pickle.UnpicklingError, EOFError, RuntimeError) as exc:
        raise PatchcoreCheckpointError(
            "Could not safely load checkpoint.pt with weights_only=True"
        ) from exc
    if not isinstance(state_dict, Mapping):
        raise PatchcoreCheckpointError("checkpoint.pt must contain a state_dict mapping")
    missing_required_keys = {"_is_fitted", "model.memory_bank"} - state_dict.keys()
    if missing_required_keys:
        raise PatchcoreCheckpointError(
            f"state_dict is missing required PatchCore entries: {sorted(missing_required_keys)}"
        )
    if not all(
        isinstance(key, str) and isinstance(value, torch.Tensor)
        for key, value in state_dict.items()
    ):
        raise PatchcoreCheckpointError("state_dict must contain only string keys and tensor values")

    saved_bank = state_dict["model.memory_bank"]
    saved_fitted = state_dict["_is_fitted"]
    if not isinstance(saved_bank, torch.Tensor) or saved_bank.ndim != 2:
        raise PatchcoreCheckpointError("Saved Memory Bank must be a two-dimensional tensor")
    if saved_bank.shape[0] == 0 or saved_bank.shape[1] == 0:
        raise PatchcoreCheckpointError("Saved Memory Bank is empty")
    if list(saved_bank.shape) != metadata["memory_bank_shape"]:
        raise PatchcoreCheckpointError("Memory Bank shape does not match checkpoint metadata")
    if str(saved_bank.dtype) != metadata["memory_bank_dtype"]:
        raise PatchcoreCheckpointError("Memory Bank dtype does not match checkpoint metadata")
    if not bool(torch.isfinite(saved_bank).all().item()):
        raise PatchcoreCheckpointError("Saved Memory Bank contains NaN or infinite values")
    if (
        not isinstance(saved_fitted, torch.Tensor)
        or saved_fitted.dtype != torch.bool
        or saved_fitted.numel() != 1
        or not bool(saved_fitted.item())
    ):
        raise PatchcoreCheckpointError("Saved _is_fitted marker is missing, invalid, or false")

    model = build_patchcore(paths["config"], pre_trained=False)
    expected_dimension = _expected_feature_dimension(model)
    if saved_bank.shape[1] != expected_dimension:
        raise PatchcoreCheckpointError(
            f"Memory Bank feature dimension {saved_bank.shape[1]} does not match configured "
            f"feature layers dimension {expected_dimension}"
        )
    try:
        model.load_state_dict(state_dict, strict=True)
    except RuntimeError as exc:
        raise PatchcoreCheckpointError(
            f"Checkpoint state_dict is incompatible with the configured PatchCore model: {exc}"
        ) from exc

    restored_bank = model.model.memory_bank
    if (
        not isinstance(restored_bank, torch.Tensor)
        or restored_bank.ndim != 2
        or restored_bank.shape[0] == 0
        or restored_bank.shape[1] != expected_dimension
        or restored_bank.shape[1] != metadata["memory_bank_shape"][1]
        or str(restored_bank.dtype) != metadata["memory_bank_dtype"]
        or not bool(torch.isfinite(restored_bank).all().item())
    ):
        raise PatchcoreCheckpointError("Restored Memory Bank failed shape, dtype, or finite-value checks")
    if not bool(model._is_fitted.item()):
        raise PatchcoreCheckpointError("Restored PatchCore fitted marker is false")

    model.to(device)
    model.eval()
    return model
