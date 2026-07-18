from __future__ import annotations

import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Self
from uuid import uuid4

import pytest
from backend.settings import Settings, _collect_streamlit_secrets
from frontend.api_client import ApiClient


def test_api_client_stores_base_url() -> None:
    client = ApiClient(base_url="http://127.0.0.1:8000")

    assert client.base_url == "http://127.0.0.1:8000"


def test_model_weights_paths_use_expected_filenames() -> None:
    manifest_text = Path("configs/models.yaml").read_text(encoding="utf-8")

    assert "artifacts/weights/visdrone-fast.pt" in manifest_text
    assert "artifacts/weights/visdrone-accurate.pt" in manifest_text


def test_settings_include_supabase_fields() -> None:
    jwt_value = str(uuid4())
    settings = Settings.model_construct(
        supabase_url="https://example.supabase.co",
        supabase_anon_key="anon-key",
        supabase_service_role_key="service-role",
        supabase_jwt_secret=jwt_value,
    )

    assert settings.supabase_url == "https://example.supabase.co"
    assert settings.supabase_anon_key == "anon-key"
    assert settings.supabase_service_role_key == "service-role"
    assert settings.supabase_jwt_secret == jwt_value


def test_settings_accept_canonical_environment_variables(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    jwt_alias_value = "alias-jwt"

    monkeypatch.delenv("VISDRONE_SUPABASE_URL", raising=False)
    monkeypatch.delenv("VISDRONE_SUPABASE_ANON_KEY", raising=False)
    monkeypatch.delenv("VISDRONE_SUPABASE_SERVICE_ROLE_KEY", raising=False)
    monkeypatch.delenv("VISDRONE_SUPABASE_JWT_SECRET", raising=False)
    monkeypatch.setenv("VISDRONE_SUPABASE_URL", "https://alias.supabase.co")
    monkeypatch.setenv("VISDRONE_SUPABASE_ANON_KEY", "alias-anon")
    monkeypatch.setenv("VISDRONE_SUPABASE_SERVICE_ROLE_KEY", "alias-service")
    monkeypatch.setenv("VISDRONE_SUPABASE_JWT_SECRET", jwt_alias_value)

    settings = Settings()

    assert settings.supabase_url == "https://alias.supabase.co"
    assert settings.supabase_anon_key == "alias-anon"
    assert settings.supabase_service_role_key == "alias-service"
    assert settings.supabase_jwt_secret == jwt_alias_value

    for key in (
        "VISDRONE_SUPABASE_URL",
        "VISDRONE_SUPABASE_ANON_KEY",
        "VISDRONE_SUPABASE_SERVICE_ROLE_KEY",
        "VISDRONE_SUPABASE_JWT_SECRET",
    ):
        _ = os.environ.pop(key, None)


def test_settings_accept_streamlit_secret_values() -> None:
    values = _collect_streamlit_secrets(
        {
            "frontend_backend_url": "https://api.example.com",
            "supabase_url": "https://streamlit.supabase.co",
            "visdrone": {
                "supabase_anon_key": "streamlit-anon",
                "VISDRONE_SUPABASE_SERVICE_ROLE_KEY": "streamlit-service",
                "VISDRONE_SUPABASE_JWT_SECRET": "streamlit-jwt",
            },
        }
    )

    settings = Settings(**values)

    assert settings.frontend_backend_url == "https://api.example.com"
    assert settings.supabase_url == "https://streamlit.supabase.co"
    assert settings.supabase_anon_key == "streamlit-anon"
    assert settings.supabase_service_role_key == "streamlit-service"
    assert settings.supabase_jwt_secret == "streamlit-jwt"


def test_predict_sends_bearer_token(monkeypatch: pytest.MonkeyPatch) -> None:
    captured_headers: dict[str, str] = {}
    access_value = str(uuid4())

    class FakeResponse:
        text: str = (
            '{"model_id":"fast","image_width":1,"image_height":1,'
            '"inference_ms":1.0,"detections":[]}'
        )

        def raise_for_status(self) -> None:
            return None

    class FakeClient:
        def __enter__(self) -> Self:
            return self

        def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
            return None

        def post(
            self,
            path: str,
            *,
            headers: dict[str, str],
            data: dict[str, str],
            files: dict[str, tuple[str, bytes, str]],
        ) -> FakeResponse:
            _ = path
            _ = data
            _ = files
            captured_headers.update(headers)
            return FakeResponse()

    def fake_create_client(*, base_url: str) -> FakeClient:
        _ = base_url
        return FakeClient()

    monkeypatch.setattr("frontend.api_client._create_client", fake_create_client)

    client = ApiClient(base_url="http://127.0.0.1:8000")
    _ = client.predict(
        filename="test.jpg",
        image_bytes=b"fake-image-bytes",
        model_id="fast",
        confidence=0.4,
        access_token=access_value,
    )

    assert captured_headers["Authorization"] == f"Bearer {access_value}"


def test_history_reads_authenticated_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    access_value = str(uuid4())
    created_at = datetime(2026, 7, 18, 12, 34, 56, tzinfo=UTC)

    class FakeResponse:
        text: str = (
            '[{"id":"row-1","user_id":"user-123","model_id":"fast",'
            '"original_filename":"test.jpg","detection_count":2,'
            '"created_at":"2026-07-18T12:34:56Z"}]'
        )

        def raise_for_status(self) -> None:
            return None

    class FakeClient:
        def __enter__(self) -> Self:
            return self

        def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
            return None

        def get(self, path: str, *, headers: dict[str, str]) -> FakeResponse:
            _ = path
            assert headers["Authorization"] == f"Bearer {access_value}"
            return FakeResponse()

    def fake_create_client(*, base_url: str) -> FakeClient:
        _ = base_url
        return FakeClient()

    monkeypatch.setattr("frontend.api_client._create_client", fake_create_client)

    client = ApiClient(base_url="http://127.0.0.1:8000")
    rows = client.history(access_token=access_value)

    assert rows[0].model_id == "fast"
    assert rows[0].created_at == created_at
