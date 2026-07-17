from __future__ import annotations

from fastapi import APIRouter

from backend.schemas import ModelInfo
from backend.services.model_registry import ModelRegistry, create_model_registry

router = APIRouter()


@router.get("/models", response_model=list[ModelInfo])
def list_models() -> list[ModelInfo]:
    registry: ModelRegistry = create_model_registry()
    return registry.list_model_info()
