from __future__ import annotations

from dataclasses import dataclass

from backend.app import create_app
from backend.deps import get_detector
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


def test_predict_returns_detector_response() -> None:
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

    with TestClient(app) as client:
        response = client.post(
            "/predict",
            data={"model_id": "fast", "confidence": "0.4"},
            files={"file": ("test.jpg", b"fake-image-bytes", "image/jpeg")},
        )

    assert response.status_code == status.HTTP_200_OK
    payload = _PREDICTION_ADAPTER.validate_python(response.json())

    assert payload.model_id == ModelId.FAST
    assert payload.image_width == 640
    assert payload.detections[0].label == "car"


def test_predict_rejects_unknown_model_id() -> None:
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

    with TestClient(app) as client:
        response = client.post(
            "/predict",
            data={"model_id": "unknown", "confidence": "0.4"},
            files={"file": ("test.jpg", b"fake-image-bytes", "image/jpeg")},
        )

    assert response.status_code == status.HTTP_404_NOT_FOUND
    assert response.json() == {"detail": "Unknown model_id."}


def test_predict_rejects_non_image_upload() -> None:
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

    with TestClient(app) as client:
        response = client.post(
            "/predict",
            data={"model_id": "fast", "confidence": "0.4"},
            files={"file": ("notes.txt", b"not-an-image", "text/plain")},
        )

    assert response.status_code == status.HTTP_400_BAD_REQUEST
    assert response.json() == {
        "detail": "Uploaded file must be a JPEG or PNG image."
    }
