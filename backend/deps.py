from __future__ import annotations

from typing import Annotated, Protocol

from fastapi import Header

from backend.schemas import PredictionResponse
from backend.services.auth import AuthenticatedUser, verify_bearer_token
from backend.services.history_repository import HistoryRepository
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


def get_authenticated_user(
    authorization: Annotated[str | None, Header()] = None,
) -> AuthenticatedUser:
    return verify_bearer_token(authorization)


def get_history_repository() -> HistoryRepository:
    return HistoryRepository()
