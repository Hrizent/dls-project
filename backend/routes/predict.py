from __future__ import annotations

from dataclasses import dataclass
from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status

from backend.deps import (
    Detector,
    get_authenticated_user,
    get_detector,
    get_history_repository,
)
from backend.schemas import PredictionResponse
from backend.services.auth import AuthenticatedUser
from backend.services.history_repository import HistoryRepository
from backend.services.model_registry import ModelRegistry, create_model_registry

router = APIRouter()


@dataclass(frozen=True, slots=True)
class PredictionRequestParams:
    model_id: str
    confidence: float


def parse_prediction_request_params(
    model_id: Annotated[str, Form(...)],
    confidence: Annotated[float, Form()] = 0.25,
) -> PredictionRequestParams:
    return PredictionRequestParams(model_id=model_id, confidence=confidence)


@router.post("/predict", response_model=PredictionResponse)
async def predict(
    file: Annotated[UploadFile, File(...)],
    request_params: Annotated[
        PredictionRequestParams, Depends(parse_prediction_request_params)
    ],
    detector: Annotated[Detector, Depends(get_detector)],
    authenticated_user: Annotated[AuthenticatedUser, Depends(get_authenticated_user)],
    repository: Annotated[HistoryRepository, Depends(get_history_repository)],
) -> PredictionResponse:
    registry: ModelRegistry = create_model_registry()
    if not registry.has_model_id(request_params.model_id):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Unknown model_id.",
        )
    if file.content_type not in {"image/jpeg", "image/png"}:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file must be a JPEG or PNG image.",
        )

    image_bytes = await file.read()
    prediction = detector.predict(
        image_bytes=image_bytes,
        model_id=request_params.model_id,
        confidence=request_params.confidence,
    )
    repository.save_prediction(
        user_id=authenticated_user.user_id,
        original_filename=file.filename or "uploaded-image.jpg",
        confidence_threshold=request_params.confidence,
        prediction=prediction,
    )
    return prediction
