from __future__ import annotations

from dataclasses import dataclass

from backend.app import create_app
from backend.deps import get_detector, get_history_repository
from backend.schemas import Detection, ModelId, PredictionResponse
from fastapi import status
from fastapi.testclient import TestClient
from pydantic import TypeAdapter

_PREDICTION_ADAPTER = TypeAdapter(PredictionResponse)


@dataclass(frozen=True, slots=True)
class FakeDetector:
    response: PredictionResponse

    def predict(
        self,
        *,
        image_bytes: bytes,
        model_id: str,
        confidence: float,
    ) -> PredictionResponse:
        assert image_bytes == b"fake-image-bytes"
        assert model_id == ModelId.FAST.value
        assert confidence == 0.4
        return self.response


class NoopHistoryRepository:
    def save_prediction(
        self,
        *,
        user_id: str,
        original_filename: str,
        confidence_threshold: float,
        prediction: PredictionResponse,
    ) -> None:
        _ = user_id
        _ = original_filename
        _ = confidence_threshold
        _ = prediction


def override_noop_history_repository() -> NoopHistoryRepository:
    return NoopHistoryRepository()


def test_predict_returns_detector_response(auth_headers: dict[str, str]) -> None:
    app = create_app()

    app.dependency_overrides[get_detector] = lambda: FakeDetector(
        response=PredictionResponse(
            model_id=ModelId.FAST,
            image_width=640,
            image_height=480,
            inference_ms=12.5,
            detections=[
                Detection(
                    label="car",
                    confidence=0.91,
                    x1=10.0,
                    y1=20.0,
                    x2=100.0,
                    y2=200.0,
                )
            ],
        )
    )
    app.dependency_overrides[get_history_repository] = override_noop_history_repository

    with TestClient(app) as client:
        response = client.post(
            "/predict",
            data={"model_id": "fast", "confidence": "0.4"},
            headers=auth_headers,
            files={"file": ("test.jpg", b"fake-image-bytes", "image/jpeg")},
        )

    assert response.status_code == status.HTTP_200_OK
    payload = _PREDICTION_ADAPTER.validate_python(response.json())

    assert payload.model_id == ModelId.FAST
    assert payload.image_width == 640
    assert payload.detections[0].label == "car"


def test_predict_rejects_unknown_model_id(auth_headers: dict[str, str]) -> None:
    app = create_app()

    app.dependency_overrides[get_detector] = lambda: FakeDetector(
        response=PredictionResponse(
            model_id=ModelId.FAST,
            image_width=1,
            image_height=1,
            inference_ms=1.0,
            detections=[],
        )
    )
    app.dependency_overrides[get_history_repository] = override_noop_history_repository

    with TestClient(app) as client:
        response = client.post(
            "/predict",
            data={"model_id": "unknown", "confidence": "0.4"},
            headers=auth_headers,
            files={"file": ("test.jpg", b"fake-image-bytes", "image/jpeg")},
        )

    assert response.status_code == status.HTTP_404_NOT_FOUND
    assert response.json() == {"detail": "Unknown model_id."}


def test_predict_rejects_non_image_upload(auth_headers: dict[str, str]) -> None:
    app = create_app()

    app.dependency_overrides[get_detector] = lambda: FakeDetector(
        response=PredictionResponse(
            model_id=ModelId.FAST,
            image_width=1,
            image_height=1,
            inference_ms=1.0,
            detections=[],
        )
    )
    app.dependency_overrides[get_history_repository] = override_noop_history_repository

    with TestClient(app) as client:
        response = client.post(
            "/predict",
            data={"model_id": "fast", "confidence": "0.4"},
            headers=auth_headers,
            files={"file": ("notes.txt", b"not-an-image", "text/plain")},
        )

    assert response.status_code == status.HTTP_400_BAD_REQUEST
    assert response.json() == {
        "detail": "Uploaded file must be a JPEG or PNG image."
    }


def test_predict_requires_bearer_token() -> None:
    app = create_app()

    app.dependency_overrides[get_detector] = lambda: FakeDetector(
        response=PredictionResponse(
            model_id=ModelId.FAST,
            image_width=1,
            image_height=1,
            inference_ms=1.0,
            detections=[],
        )
    )
    app.dependency_overrides[get_history_repository] = override_noop_history_repository

    with TestClient(app) as client:
        response = client.post(
            "/predict",
            data={"model_id": "fast", "confidence": "0.4"},
            files={"file": ("test.jpg", b"fake-image-bytes", "image/jpeg")},
        )

    assert response.status_code == status.HTTP_401_UNAUTHORIZED


def test_predict_saves_history_for_authenticated_user(
    auth_headers: dict[str, str],
) -> None:
    app = create_app()
    app.dependency_overrides[get_detector] = lambda: FakeDetector(
        response=PredictionResponse(
            model_id=ModelId.FAST,
            image_width=640,
            image_height=480,
            inference_ms=12.5,
            detections=[
                Detection(
                    label="car",
                    confidence=0.91,
                    x1=10.0,
                    y1=20.0,
                    x2=100.0,
                    y2=200.0,
                )
            ],
        )
    )

    saved_calls: list[dict[str, object]] = []

    class FakeHistoryRepository:
        def save_prediction(
            self,
            *,
            user_id: str,
            original_filename: str,
            confidence_threshold: float,
            prediction: PredictionResponse,
        ) -> None:
            _ = self
            saved_calls.append(
                {
                    "user_id": user_id,
                    "original_filename": original_filename,
                    "confidence_threshold": confidence_threshold,
                    "prediction": prediction,
                }
            )

    def override_history_repository() -> FakeHistoryRepository:
        return FakeHistoryRepository()

    app.dependency_overrides[get_history_repository] = override_history_repository

    with TestClient(app) as client:
        response = client.post(
            "/predict",
            data={"model_id": "fast", "confidence": "0.4"},
            headers=auth_headers,
            files={"file": ("test.jpg", b"fake-image-bytes", "image/jpeg")},
        )

    assert response.status_code == status.HTTP_200_OK
    assert saved_calls[0]["user_id"] == "test-user"
    assert saved_calls[0]["original_filename"] == "test.jpg"
