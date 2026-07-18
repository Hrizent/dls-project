from __future__ import annotations

import socket
from dataclasses import dataclass
from datetime import datetime
from typing import ClassVar

import httpx2
from backend.schemas import PredictionResponse
from pydantic import BaseModel, ConfigDict, TypeAdapter


class HealthPayload(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True)

    status: str


class ModelPayload(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True)

    id: str
    label: str
    description: str
    weights_path: str


class PredictionHistoryPayload(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True)

    id: str
    user_id: str
    model_id: str
    original_filename: str
    detection_count: int
    created_at: datetime


_HEALTH_ADAPTER = TypeAdapter(HealthPayload)
_HISTORY_ADAPTER = TypeAdapter(list[PredictionHistoryPayload])
_MODELS_ADAPTER = TypeAdapter(list[ModelPayload])

_LIMITS = httpx2.Limits(
    max_connections=200,
    max_keepalive_connections=40,
    keepalive_expiry=30.0,
)

_TIMEOUT = httpx2.Timeout(
    connect=5.0,
    read=30.0,
    write=10.0,
    pool=10.0,
)

_SOCKET_OPTIONS: list[tuple[int, int, int]] = [
    (socket.IPPROTO_TCP, socket.TCP_NODELAY, 1),
]


def _create_client(*, base_url: str) -> httpx2.Client:
    transport = httpx2.HTTPTransport(
        http2=True,
        retries=3,
        limits=_LIMITS,
        socket_options=_SOCKET_OPTIONS,
    )
    return httpx2.Client(
        transport=transport,
        timeout=_TIMEOUT,
        base_url=base_url,
        follow_redirects=True,
    )


@dataclass(frozen=True, slots=True)
class ApiClient:
    base_url: str

    def predict(
        self,
        *,
        filename: str,
        image_bytes: bytes,
        model_id: str,
        confidence: float,
        access_token: str,
    ) -> PredictionResponse:
        with _create_client(base_url=self.base_url) as client:
            response = client.post(
                "/predict",
                headers={"Authorization": f"Bearer {access_token}"},
                data={"model_id": model_id, "confidence": str(confidence)},
                files={"file": (filename, image_bytes, "image/jpeg")},
            )
            _ = response.raise_for_status()
        return PredictionResponse.model_validate_json(response.text)

    def health(self) -> HealthPayload:
        with _create_client(base_url=self.base_url) as client:
            response = client.get("/health")
            _ = response.raise_for_status()
        return _HEALTH_ADAPTER.validate_json(response.text)

    def models(self) -> list[ModelPayload]:
        with _create_client(base_url=self.base_url) as client:
            response = client.get("/models")
            _ = response.raise_for_status()
        return _MODELS_ADAPTER.validate_json(response.text)

    def history(self, *, access_token: str) -> list[PredictionHistoryPayload]:
        with _create_client(base_url=self.base_url) as client:
            response = client.get(
                "/history",
                headers={"Authorization": f"Bearer {access_token}"},
            )
            _ = response.raise_for_status()
        return _HISTORY_ADAPTER.validate_json(response.text)
