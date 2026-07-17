from __future__ import annotations

from pathlib import Path

from frontend.api_client import ApiClient


def test_api_client_stores_base_url() -> None:
    client = ApiClient(base_url="http://127.0.0.1:8000")

    assert client.base_url == "http://127.0.0.1:8000"


def test_model_weights_paths_use_expected_filenames() -> None:
    manifest_text = Path("configs/models.yaml").read_text(encoding="utf-8")

    assert "artifacts/weights/visdrone-fast.pt" in manifest_text
    assert "artifacts/weights/visdrone-accurate.pt" in manifest_text
