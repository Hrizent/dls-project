from __future__ import annotations

from collections.abc import Iterator
from uuid import uuid4

import jwt
import pytest
from backend.app import create_app
from backend.settings import get_settings
from fastapi.testclient import TestClient


@pytest.fixture
def client() -> Iterator[TestClient]:
    with TestClient(create_app()) as test_client:
        yield test_client


@pytest.fixture
def auth_headers(monkeypatch: pytest.MonkeyPatch) -> Iterator[dict[str, str]]:
    signing_value = str(uuid4())
    monkeypatch.setenv("VISDRONE_MVP_SUPABASE_JWT_SECRET", signing_value)
    get_settings.cache_clear()
    access_value = jwt.encode({"sub": "test-user"}, signing_value, algorithm="HS256")
    yield {"Authorization": f"Bearer {access_value}"}
    get_settings.cache_clear()
