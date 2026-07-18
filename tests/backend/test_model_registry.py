from __future__ import annotations

from pathlib import Path

from backend.schemas import ModelId
from backend.services.model_registry import ModelRegistry


def test_registry_lists_fast_accurate_and_yolo11m_models() -> None:
    registry = ModelRegistry(manifest_path=Path("configs/models.yaml"))

    models = registry.list_model_info()

    assert [item.id for item in models] == [
        ModelId.FAST,
        ModelId.ACCURATE,
        ModelId.EXTREME,
    ]


def test_registry_rejects_unknown_model_id() -> None:
    registry = ModelRegistry(manifest_path=Path("configs/models.yaml"))

    assert registry.has_model_id("missing-model") is False
