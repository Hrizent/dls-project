from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from time import perf_counter
from typing import ClassVar, Final, Protocol

from PIL import Image
from pydantic import BaseModel, ConfigDict, TypeAdapter
from torch import Tensor
from typing_extensions import override
from ultralytics import YOLO
from ultralytics.engine.results import Results

from backend.schemas import Detection, ModelId, PredictionResponse
from backend.services.model_registry import ModelRegistry, create_model_registry


class _DetectionResult(Protocol):
    def summary(
        self, normalize: bool = False, decimals: int = 5
    ) -> Sequence[Mapping[str, object]]: ...


class _PredictorModel(Protocol):
    def predict(
        self,
        source: Image.Image,
        /,
        *,
        conf: float,
        imgsz: int,
        save: bool,
        verbose: bool,
    ) -> Sequence[_DetectionResult]: ...


class _RawPredictorModel(Protocol):
    def predict(
        self,
        source: Image.Image,
        /,
        *,
        conf: float,
        imgsz: int,
        save: bool,
        verbose: bool,
    ) -> Iterator[Results | Tensor] | list[Results] | list[Tensor]: ...


@dataclass(frozen=True, slots=True)
class _YoloPredictor:
    model: _RawPredictorModel

    def predict(
        self,
        source: Image.Image,
        /,
        *,
        conf: float,
        imgsz: int,
        save: bool,
        verbose: bool,
    ) -> Sequence[_DetectionResult]:
        raw_results = self.model.predict(
            source,
            conf=conf,
            imgsz=imgsz,
            save=save,
            verbose=verbose,
        )
        return _require_results(raw_results)


@dataclass(frozen=True, slots=True)
class _LoadedModel:
    model: _PredictorModel
    weights_path: Path


class MissingWeightsError(Exception):
    weights_path: Path

    def __init__(self, weights_path: Path) -> None:
        super().__init__()
        self.weights_path = weights_path

    @override
    def __str__(self) -> str:
        return f"Missing weights file: {self.weights_path}"


class _SummaryBox(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True)

    x1: float
    y1: float
    x2: float
    y2: float


class _SummaryDetection(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True)

    name: str
    confidence: float
    box: _SummaryBox


_SUMMARY_ADAPTER = TypeAdapter(list[_SummaryDetection])


class UltralyticsDetector:
    _cache: Final[dict[ModelId, _LoadedModel]] = {}
    _registry: ModelRegistry

    def __init__(self, registry: ModelRegistry | None = None) -> None:
        self._registry = registry or create_model_registry()

    def predict(
        self,
        *,
        image_bytes: bytes,
        model_id: str,
        confidence: float,
    ) -> PredictionResponse:
        selected_model_id = ModelId(model_id)
        loaded_model = self._get_or_load_model(selected_model_id)
        image = Image.open(BytesIO(image_bytes)).convert("RGB")

        start = perf_counter()
        results = loaded_model.model.predict(
            image,
            conf=confidence,
            imgsz=640,
            save=False,
            verbose=False,
        )
        inference_ms = (perf_counter() - start) * 1000
        detections = _parse_detections(results[0])

        return PredictionResponse(
            model_id=selected_model_id,
            image_width=image.width,
            image_height=image.height,
            inference_ms=float(inference_ms),
            detections=detections,
        )

    def _get_or_load_model(self, model_id: ModelId) -> _LoadedModel:
        cached = self._cache.get(model_id)
        if cached is not None:
            return cached

        model_info = self._registry.get_model_info(model_id)
        weights_path = Path(model_info.weights_path)
        if not weights_path.exists():
            raise MissingWeightsError(weights_path=weights_path)

        loaded = _LoadedModel(
            model=_load_predictor_model(weights_path),
            weights_path=weights_path,
        )
        self._cache[model_id] = loaded
        return loaded


def _load_predictor_model(weights_path: Path) -> _PredictorModel:
    return _YoloPredictor(model=_load_raw_predictor_model(weights_path))


def _load_raw_predictor_model(weights_path: Path) -> _RawPredictorModel:
    return YOLO(str(weights_path))


def _parse_detections(result: _DetectionResult) -> list[Detection]:
    parsed_summary = _SUMMARY_ADAPTER.validate_python(
        result.summary(normalize=False, decimals=5)
    )
    return [
        Detection(
            label=item.name,
            confidence=item.confidence,
            x1=item.box.x1,
            y1=item.box.y1,
            x2=item.box.x2,
            y2=item.box.y2,
        )
        for item in parsed_summary
    ]


def _require_results(
    raw_results: Iterator[Results | Tensor] | list[Results] | list[Tensor],
) -> list[Results]:
    result_list = list(raw_results)
    narrowed_results: list[Results] = []
    for item in result_list:
        if not isinstance(item, Results):
            msg = "Ultralytics returned a non-detection result."
            raise TypeError(msg)
        narrowed_results.append(item)
    return narrowed_results
