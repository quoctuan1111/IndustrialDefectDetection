"""Configuration loading and construction for the PatchCore baseline."""

from __future__ import annotations

import inspect
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml
from anomalib import PrecisionType
from anomalib.models import Patchcore
from anomalib.pre_processing import PreProcessor
from torchvision.transforms.v2 import Normalize

from src.data.transforms import ImageTransform

_DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "patchcore.yaml"
_COMPONENT_PARAMETERS = {"pre_processor", "post_processor", "evaluator", "visualizer"}


def _require_mapping(value: object, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"'{name}' must be a mapping")
    if not all(isinstance(key, str) for key in value):
        raise ValueError(f"'{name}' keys must be strings")
    return value


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _validate_config(config: object) -> dict[str, Any]:
    root = _require_mapping(config, "configuration")
    if set(root) != {"model", "preprocessing", "trainer", "training"}:
        raise ValueError(
            "Configuration must contain exactly model, preprocessing, trainer, and training sections"
        )

    model = _require_mapping(root["model"], "model")
    model_parameters = set(inspect.signature(Patchcore).parameters) - _COMPONENT_PARAMETERS
    if set(model) != model_parameters:
        raise ValueError(
            f"'model' must define exactly the Patchcore parameters: {sorted(model_parameters)}"
        )
    if not isinstance(model["backbone"], str) or not model["backbone"]:
        raise ValueError("'model.backbone' must be a non-empty string")
    layers = model["layers"]
    if (
        not isinstance(layers, Sequence)
        or isinstance(layers, (str, bytes))
        or not layers
        or not all(isinstance(layer, str) and layer for layer in layers)
    ):
        raise ValueError("'model.layers' must be a non-empty sequence of layer names")
    if not isinstance(model["pre_trained"], bool):
        raise ValueError("'model.pre_trained' must be a boolean")
    ratio = model["coreset_sampling_ratio"]
    if not _is_number(ratio) or not 0 < ratio <= 1:
        raise ValueError("'model.coreset_sampling_ratio' must be in (0, 1]")
    neighbors = model["num_neighbors"]
    if not isinstance(neighbors, int) or isinstance(neighbors, bool) or neighbors <= 0:
        raise ValueError("'model.num_neighbors' must be a positive integer")
    precision = model["precision"]
    if not isinstance(precision, str):
        raise ValueError("'model.precision' must be a string")
    try:
        PrecisionType(precision.lower())
    except ValueError as exc:
        valid_precisions = sorted(value.value for value in PrecisionType)
        raise ValueError(f"'model.precision' must be one of {valid_precisions}") from exc

    preprocessing = _require_mapping(root["preprocessing"], "preprocessing")
    if set(preprocessing) != {"input_size", "mean", "std"}:
        raise ValueError(
            "'preprocessing' must define only input_size, mean, and std; "
            "geometric transforms belong to the WS3 pipeline"
        )
    input_size = preprocessing["input_size"]
    if (
        not isinstance(input_size, Sequence)
        or isinstance(input_size, (str, bytes))
        or len(input_size) != 2
        or not all(isinstance(size, int) and not isinstance(size, bool) and size > 0 for size in input_size)
    ):
        raise ValueError("'preprocessing.input_size' must contain two positive integers")
    expected_size = (ImageTransform().crop_size,) * 2
    if tuple(input_size) != expected_size:
        raise ValueError(f"'preprocessing.input_size' must match the WS3 output size {expected_size}")

    for name in ("mean", "std"):
        values = preprocessing[name]
        if (
            not isinstance(values, Sequence)
            or isinstance(values, (str, bytes))
            or len(values) != 3
            or not all(_is_number(value) for value in values)
        ):
            raise ValueError(f"'preprocessing.{name}' must contain three finite numbers")
    if any(value <= 0 for value in preprocessing["std"]):
        raise ValueError("'preprocessing.std' values must be positive")

    trainer = _require_mapping(root["trainer"], "trainer")
    if set(trainer) != {"accelerator", "devices", "precision"}:
        raise ValueError("'trainer' must define exactly accelerator, devices, and precision")
    if not isinstance(trainer["accelerator"], str) or not trainer["accelerator"]:
        raise ValueError("'trainer.accelerator' must be a non-empty string")
    devices = trainer["devices"]
    if not isinstance(devices, int) or isinstance(devices, bool) or devices <= 0:
        raise ValueError("'trainer.devices' must be a positive integer")
    trainer_precision = trainer["precision"]
    if isinstance(trainer_precision, str):
        if not trainer_precision:
            raise ValueError("'trainer.precision' must not be empty")
    elif not isinstance(trainer_precision, int) or isinstance(trainer_precision, bool):
        raise ValueError("'trainer.precision' must be a non-empty string or integer")

    training = _require_mapping(root["training"], "training")
    if set(training) != {"batch_size", "max_epochs", "seed"}:
        raise ValueError("'training' must define exactly batch_size, max_epochs, and seed")
    for name in ("batch_size", "max_epochs"):
        value = training[name]
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise ValueError(f"'training.{name}' must be a positive integer")
    if not isinstance(training["seed"], int) or isinstance(training["seed"], bool):
        raise ValueError("'training.seed' must be an integer")

    return dict(root)


def load_patchcore_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load and validate the PatchCore YAML configuration."""
    path = Path(config_path) if config_path is not None else _DEFAULT_CONFIG_PATH
    with path.open(encoding="utf-8") as config_file:
        return _validate_config(yaml.safe_load(config_file))


def build_patchcore(
    config_path: str | Path | None = None,
    *,
    pre_trained: bool | None = None,
) -> Patchcore:
    """Construct PatchCore with normalization-only Anomalib preprocessing.

    The image dimensions and geometric preprocessing remain the responsibility
    of WS3. Device placement and Trainer setup are intentionally left to callers.
    ``pre_trained`` can override the config for offline checkpoint restoration.
    """
    config = load_patchcore_config(config_path)
    preprocessing = config["preprocessing"]
    model_config = dict(config["model"])
    if pre_trained is not None:
        if not isinstance(pre_trained, bool):
            raise ValueError("'pre_trained' override must be a boolean or None")
        model_config["pre_trained"] = pre_trained
    pre_processor = PreProcessor(
        transform=Normalize(
            mean=preprocessing["mean"],
            std=preprocessing["std"],
        ),
    )
    return Patchcore(**model_config, pre_processor=pre_processor)
