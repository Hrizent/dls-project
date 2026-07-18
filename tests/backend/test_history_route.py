from __future__ import annotations

import base64
from datetime import UTC, datetime, timedelta
from typing import Self, cast

import pytest
from backend.app import create_app
from backend.deps import get_history_repository
from backend.schemas import PredictionHistoryRecord
from backend.services.auth import verify_bearer_token
from cryptography.hazmat.primitives.asymmetric import ec
from fastapi import HTTPException
from fastapi.testclient import TestClient
from jwt import encode


def test_get_authenticated_user_rejects_missing_header() -> None:
    with pytest.raises(HTTPException) as exc_info:
        _ = verify_bearer_token(None)

    assert exc_info.value.status_code == 401
    assert exc_info.value.detail == "Missing bearer token."


def test_get_authenticated_user_rejects_non_bearer_header() -> None:
    with pytest.raises(HTTPException) as exc_info:
        _ = verify_bearer_token("Basic abc")

    assert exc_info.value.status_code == 401
    assert exc_info.value.detail == "Missing bearer token."


def test_history_returns_authenticated_user_rows(
    auth_headers: dict[str, str],
) -> None:
    app = create_app()

    class FakeHistoryRepository:
        def list_history(self, *, user_id: str) -> list[PredictionHistoryRecord]:
            _ = user_id
            return []

    def override_history_repository() -> FakeHistoryRepository:
        return FakeHistoryRepository()

    app.dependency_overrides[get_history_repository] = override_history_repository

    with TestClient(app) as client:
        response = client.get("/history", headers=auth_headers)

    assert response.status_code == 200
    assert isinstance(response.json(), list)


def test_history_returns_repository_rows(auth_headers: dict[str, str]) -> None:
    app = create_app()
    created_at = datetime(2026, 7, 18, 12, 34, 56, tzinfo=UTC)

    class FakeHistoryRepository:
        def list_history(self, *, user_id: str) -> list[PredictionHistoryRecord]:
            assert user_id == "test-user"
            return [
                PredictionHistoryRecord(
                    id="row-1",
                    user_id="test-user",
                    model_id="fast",
                    original_filename="test.jpg",
                    detection_count=2,
                    created_at=created_at,
                )
            ]

    def override_history_repository() -> FakeHistoryRepository:
        return FakeHistoryRepository()

    app.dependency_overrides[get_history_repository] = override_history_repository

    with TestClient(app) as client:
        response = client.get("/history", headers=auth_headers)

    assert response.status_code == 200
    assert response.json()[0]["model_id"] == "fast"
    assert response.json()[0]["created_at"] == "2026-07-18T12:34:56Z"


def test_get_authenticated_user_accepts_es256_token_via_jwks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    private_key = ec.generate_private_key(ec.SECP256R1())
    public_key = private_key.public_key().public_numbers()
    key_id = "test-key-id"

    def encode_coordinate(value: int) -> str:
        raw_bytes = value.to_bytes(32, byteorder="big")
        return base64.urlsafe_b64encode(raw_bytes).rstrip(b"=").decode("ascii")

    jwks_payload = {
        "keys": [
            {
                "alg": "ES256",
                "crv": "P-256",
                "kid": key_id,
                "kty": "EC",
                "use": "sig",
                "x": encode_coordinate(public_key.x),
                "y": encode_coordinate(public_key.y),
            }
        ]
    }

    class FakeClient:
        def __enter__(self) -> Self:
            return self

        def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
            return None

        def get(self, url: str) -> dict[str, object]:
            assert url.endswith("/.well-known/jwks.json")
            return cast("dict[str, object]", jwks_payload)

    fake_client = FakeClient()
    monkeypatch.setattr(
        "backend.services.auth._fetch_jwks",
        lambda: fake_client.get("https://example.invalid/auth/v1/.well-known/jwks.json"),
    )

    token = encode(
        {
            "sub": "es256-user",
            "aud": "authenticated",
            "exp": datetime.now(UTC) + timedelta(minutes=5),
            "iat": datetime.now(UTC),
        },
        private_key,
        algorithm="ES256",
        headers={"kid": key_id},
    )

    user = verify_bearer_token(f"Bearer {token}")

    assert user.user_id == "es256-user"
