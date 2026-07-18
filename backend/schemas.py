from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import ClassVar

from pydantic import BaseModel, ConfigDict


class ModelId(StrEnum):
    FAST = "fast"
    ACCURATE = "accurate"
    EXTREME = "extreme"


class HealthResponse(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True)

    status: str


class ModelInfo(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True)

    id: ModelId
    label: str
    description: str
    weights_path: str


class Detection(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True)

    label: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float


class PredictionResponse(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True)

    model_id: ModelId
    image_width: int
    image_height: int
    inference_ms: float
    detections: list[Detection]


class PredictionHistoryRecord(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True)

    id: str
    user_id: str
    model_id: str
    original_filename: str
    detection_count: int
    created_at: datetime
