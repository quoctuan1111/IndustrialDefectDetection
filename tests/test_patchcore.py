from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest
import torch
import yaml
from anomalib.data import ImageBatch
from anomalib.models import Patchcore
from anomalib.pre_processing import PreProcessor
from PIL import Image
from torch import nn
from torchvision.transforms.v2 import Normalize

import anomalib.models.image.patchcore.lightning_model as patchcore_lightning
import src.models.patchcore as patchcore_config
from src.data.transforms import ImageTransform


def _write_config(path: Path, config: dict[str, Any]) -> Path:
    path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return path


def test_loads_baseline_configuration() -> None:
    config = patchcore_config.load_patchcore_config()

    assert config["model"] == {
        "backbone": "wide_resnet50_2",
        "pre_trained": True,
        "layers": ["layer2", "layer3"],
        "coreset_sampling_ratio": 0.1,
        "num_neighbors": 9,
        "precision": "float32",
    }
    assert config["preprocessing"] == {
        "input_size": [224, 224],
        "mean": [0.485, 0.456, 0.406],
        "std": [0.229, 0.224, 0.225],
    }
    assert config["trainer"] == {
        "accelerator": "cuda",
        "devices": 1,
        "precision": "32-true",
    }
    assert config["training"] == {
        "batch_size": 16,
        "max_epochs": 1,
        "seed": 42,
    }


def test_rejects_geometric_preprocessing_configuration(tmp_path: Path) -> None:
    config = deepcopy(patchcore_config.load_patchcore_config())
    config["preprocessing"]["resize"] = [256, 256]
    config_path = _write_config(tmp_path / "patchcore.yaml", config)

    with pytest.raises(ValueError, match="geometric transforms"):
        patchcore_config.load_patchcore_config(config_path)


def test_rejects_boolean_trainer_precision(tmp_path: Path) -> None:
    config = deepcopy(patchcore_config.load_patchcore_config())
    config["trainer"]["precision"] = True
    config_path = _write_config(tmp_path / "patchcore.yaml", config)

    with pytest.raises(ValueError, match="trainer.precision"):
        patchcore_config.load_patchcore_config(config_path)


def test_constructs_patchcore_with_configured_parameters_without_backbone_loading(
    tmp_path: Path,
    monkeypatch,
) -> None:
    captured: dict[str, Any] = {}

    class RecordingPatchcoreModel(nn.Module):
        def __init__(self, **kwargs: Any) -> None:
            super().__init__()
            self.constructor_arguments = kwargs
            self.weight = nn.Parameter(torch.ones((), dtype=torch.float64))

    def record_constructor(**kwargs: Any) -> RecordingPatchcoreModel:
        captured.update(kwargs)
        return RecordingPatchcoreModel(**kwargs)

    config = deepcopy(patchcore_config.load_patchcore_config())
    config["model"]["coreset_sampling_ratio"] = 0.25
    config["model"]["precision"] = "float16"
    config_path = _write_config(tmp_path / "patchcore.yaml", config)
    monkeypatch.setattr(patchcore_lightning, "PatchcoreModel", record_constructor)
    model = patchcore_config.build_patchcore(config_path)
    configured_model = config["model"]

    assert isinstance(model, Patchcore)
    assert captured == {key: configured_model[key] for key in captured}
    assert model.coreset_sampling_ratio == configured_model["coreset_sampling_ratio"]
    assert model.model.weight.dtype == torch.float16
    assert isinstance(model.pre_processor, PreProcessor)
    assert isinstance(model.pre_processor.transform, Normalize)


def test_normalizes_images_once_without_geometry_or_mask_normalization(monkeypatch) -> None:
    class RecordingPatchcoreModel(nn.Module):
        def __init__(self, **kwargs: Any) -> None:
            super().__init__()

    monkeypatch.setattr(patchcore_lightning, "PatchcoreModel", RecordingPatchcoreModel)
    model = patchcore_config.build_patchcore()
    preprocessing = patchcore_config.load_patchcore_config()["preprocessing"]
    image = ImageTransform()(Image.new("RGB", (32, 32), (128, 64, 32)))
    rgb = torch.tensor([128, 64, 32], dtype=torch.float32) / 255
    mean = torch.tensor(preprocessing["mean"], dtype=torch.float32)
    std = torch.tensor(preprocessing["std"], dtype=torch.float32)
    expected = (image[:, 0, 0] - mean) / std
    mask = torch.zeros((1, 1, 224, 224), dtype=torch.float32)
    mask[0, 0, 10, 20] = 1
    batch = ImageBatch(image=image.unsqueeze(0), gt_mask=mask, image_path=["sample.png"])
    expected_mask = batch.gt_mask.clone()

    model.pre_processor.on_train_batch_start(None, None, batch, 0)

    assert torch.allclose(image[:, 0, 0], rgb)
    assert batch.image.shape == (1, 3, 224, 224)
    assert torch.allclose(batch.image[0, :, 0, 0], expected, atol=1e-6)
    assert torch.equal(batch.gt_mask, expected_mask)
    assert batch.gt_mask.sum() == 1


def test_constructs_real_backbone_without_pretrained_weight_download(tmp_path: Path, monkeypatch) -> None:
    import timm

    config = deepcopy(patchcore_config.load_patchcore_config())
    config_path = _write_config(tmp_path / "patchcore-no-weights.yaml", config)
    original_create_model = timm.create_model
    pretrained_arguments: list[bool] = []

    def create_without_download(*args: Any, **kwargs: Any) -> nn.Module:
        pretrained = kwargs.get("pretrained", False)
        assert pretrained is False, "test model construction must not request pretrained weights"
        pretrained_arguments.append(pretrained)
        return original_create_model(*args, **kwargs)

    monkeypatch.setattr(timm, "create_model", create_without_download)
    model = patchcore_config.build_patchcore(config_path, pre_trained=False)

    assert isinstance(model, Patchcore)
    assert patchcore_config.load_patchcore_config(config_path)["model"]["pre_trained"] is True
    assert model.model.backbone == "wide_resnet50_2"
    assert model.model.layers == ["layer2", "layer3"]
    assert model.model.num_neighbors == 9
    assert pretrained_arguments and all(value is False for value in pretrained_arguments)
