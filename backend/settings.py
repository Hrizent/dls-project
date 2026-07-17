from __future__ import annotations

from functools import lru_cache
from typing import ClassVar

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config: ClassVar[SettingsConfigDict] = SettingsConfigDict(
        env_file=".env",
        env_prefix="VISDRONE_MVP_",
        frozen=True,
    )

    backend_host: str = "127.0.0.1"
    backend_port: int = 8000
    frontend_backend_url: str = "http://127.0.0.1:8000"
    model_manifest_path: str = "configs/models.yaml"


@lru_cache
def get_settings() -> Settings:
    return Settings()
