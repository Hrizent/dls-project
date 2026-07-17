from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status

from backend.deps import Detector, get_detector
from backend.schemas import PredictionResponse
from backend.services.model_registry import ModelRegistry, create_model_registry

router = APIRouter()


@router.post("/predict", response_model=PredictionResponse)
async def predict(
    file: Annotated[UploadFile, File(...)],
    model_id: Annotated[str, Form(...)],
    detector: Annotated[Detector, Depends(get_detector)],
    confidence: Annotated[float, Form()] = 0.25,
) -> PredictionResponse:
    registry: ModelRegistry = create_model_registry()
    if not registry.has_model_id(model_id):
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
    return detector.predict(
        image_bytes=image_bytes,
        model_id=model_id,
        confidence=confidence,
    )
