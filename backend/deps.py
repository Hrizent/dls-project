from __future__ import annotations

from typing import Protocol

from backend.schemas import PredictionResponse
from backend.services.ultralytics_detector import UltralyticsDetector


class Detector(Protocol):
    def predict(
        self,
        *,
        image_bytes: bytes,
        model_id: str,
        confidence: float,
    ) -> PredictionResponse: ...


def get_detector() -> Detector:
    return UltralyticsDetector()
