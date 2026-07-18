from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml
from pydantic import TypeAdapter
from typing_extensions import TypedDict

from backend.schemas import ModelId, ModelInfo
from backend.settings import get_settings


@dataclass(frozen=True, slots=True)
class _ManifestModel:
    id: ModelId
    label: str
    description: str
    weights_path: str


class _ManifestEntry(TypedDict):
    label: str
    description: str
    weights_path: str


class _ManifestDocument(TypedDict):
    fast: _ManifestEntry
    accurate: _ManifestEntry
    extreme: _ManifestEntry


_MANIFEST_ADAPTER = TypeAdapter(_ManifestDocument)


class ModelRegistry:
    _manifest_path: Path

    def __init__(self, manifest_path: Path) -> None:
        self._manifest_path = manifest_path

    def has_model_id(self, model_id: str) -> bool:
        try:
            parsed_model_id = ModelId(model_id)
        except ValueError:
            return False
        return parsed_model_id in self._load_models()

    def list_model_info(self) -> list[ModelInfo]:
        return [
            ModelInfo(
                id=model.id,
                label=model.label,
                description=model.description,
                weights_path=model.weights_path,
            )
            for model in self._load_models().values()
        ]

    def get_model_info(self, model_id: ModelId) -> ModelInfo:
        model = self._load_models()[model_id]
        return ModelInfo(
            id=model.id,
            label=model.label,
            description=model.description,
            weights_path=model.weights_path,
        )

    def _load_models(self) -> dict[ModelId, _ManifestModel]:
        with self._manifest_path.open("r", encoding="utf-8") as manifest_file:
            raw_manifest = _MANIFEST_ADAPTER.validate_python(
                yaml.safe_load(manifest_file)
            )

        fast = raw_manifest["fast"]
        accurate = raw_manifest["accurate"]
        extreme = raw_manifest["extreme"]

        return {
            ModelId.FAST: _ManifestModel(
                id=ModelId.FAST,
                label=fast["label"],
                description=fast["description"],
                weights_path=fast["weights_path"],
            ),
            ModelId.ACCURATE: _ManifestModel(
                id=ModelId.ACCURATE,
                label=accurate["label"],
                description=accurate["description"],
                weights_path=accurate["weights_path"],
            ),
            ModelId.EXTREME: _ManifestModel(
                id=ModelId.EXTREME,
                label=extreme["label"],
                description=extreme["description"],
                weights_path=extreme["weights_path"],
            ),
        }


def create_model_registry() -> ModelRegistry:
    settings = get_settings()
    return ModelRegistry(manifest_path=Path(settings.model_manifest_path))
