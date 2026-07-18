from __future__ import annotations

from fastapi import status
from fastapi.testclient import TestClient
from frontend.api_client import ModelPayload
from pydantic import TypeAdapter

_MODELS_ADAPTER = TypeAdapter(list[ModelPayload])


def test_models_returns_fast_accurate_and_yolo11m(client: TestClient) -> None:
    response = client.get("/models")

    assert response.status_code == status.HTTP_200_OK
    payload = _MODELS_ADAPTER.validate_python(response.json())

    assert [item.id for item in payload] == ["fast", "accurate", "extreme"]
    assert payload[0].label == "Fast"
    assert payload[1].label == "Accurate"
    assert payload[2].label == "Extreme"
