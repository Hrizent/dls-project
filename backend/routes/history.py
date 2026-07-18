from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends

from backend.deps import get_authenticated_user, get_history_repository
from backend.schemas import PredictionHistoryRecord
from backend.services.auth import AuthenticatedUser
from backend.services.history_repository import HistoryRepository

router = APIRouter()


@router.get("/history", response_model=list[PredictionHistoryRecord])
def list_history(
    authenticated_user: Annotated[AuthenticatedUser, Depends(get_authenticated_user)],
    repository: Annotated[HistoryRepository, Depends(get_history_repository)],
) -> list[PredictionHistoryRecord]:
    return repository.list_history(user_id=authenticated_user.user_id)
