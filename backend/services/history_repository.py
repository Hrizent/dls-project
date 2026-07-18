from __future__ import annotations

from typing import cast

from supabase import Client, create_client

from backend.schemas import PredictionHistoryRecord, PredictionResponse
from backend.settings import get_settings


def _create_supabase_client() -> Client:
    settings = get_settings()
    return create_client(settings.supabase_url, settings.supabase_service_role_key)


class HistoryRepository:
    def __init__(self, client: Client | None = None) -> None:
        self._client: Client = client or _create_supabase_client()

    def save_prediction(
        self,
        *,
        user_id: str,
        original_filename: str,
        confidence_threshold: float,
        prediction: PredictionResponse,
    ) -> None:
        payload = {
            "user_id": user_id,
            "model_id": prediction.model_id.value,
            "original_filename": original_filename,
            "confidence_threshold": confidence_threshold,
            "image_width": prediction.image_width,
            "image_height": prediction.image_height,
            "inference_ms": prediction.inference_ms,
            "detection_count": len(prediction.detections),
            "detections_json": [
                detection.model_dump() for detection in prediction.detections
            ],
        }
        _ = self._client.table("prediction_history").insert(payload).execute()

    def list_history(self, *, user_id: str) -> list[PredictionHistoryRecord]:
        response = (
            self._client.table("prediction_history")
            .select("id,user_id,model_id,original_filename,detection_count,created_at")
            .eq("user_id", user_id)
            .order("created_at", desc=True)
            .execute()
        )
        return [
            PredictionHistoryRecord.model_validate(row)
            for row in _coerce_rows(response.data)
        ]


def _coerce_rows(rows: object) -> list[dict[str, object]]:
    if not isinstance(rows, list):
        return []
    raw_rows = cast("list[object]", rows)
    return [cast("dict[str, object]", row) for row in raw_rows if isinstance(row, dict)]
