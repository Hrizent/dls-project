from __future__ import annotations

from functools import lru_cache
from typing import ClassVar

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config: ClassVar[SettingsConfigDict] = SettingsConfigDict(
        env_file=".env",
        env_prefix="VISDRONE_MVP_",
        frozen=True,
    )

    backend_host: str = Field(
        default="127.0.0.1",
        validation_alias=AliasChoices(
            "VISDRONE_BACKEND_HOST",
            "VISDRONE_MVP_BACKEND_HOST",
        ),
    )
    backend_port: int = Field(
        default=8000,
        validation_alias=AliasChoices(
            "VISDRONE_BACKEND_PORT",
            "VISDRONE_MVP_BACKEND_PORT",
        ),
    )
    frontend_backend_url: str = Field(
        default="http://127.0.0.1:8000",
        validation_alias=AliasChoices(
            "VISDRONE_FRONTEND_BACKEND_URL",
            "VISDRONE_MVP_FRONTEND_BACKEND_URL",
        ),
    )
    model_manifest_path: str = Field(
        default="configs/models.yaml",
        validation_alias=AliasChoices(
            "VISDRONE_MODEL_MANIFEST_PATH",
            "VISDRONE_MVP_MODEL_MANIFEST_PATH",
        ),
    )
    supabase_url: str = Field(
        default="",
        validation_alias=AliasChoices(
            "VISDRONE_SUPABASE_URL",
            "VISDRONE_MVP_SUPABASE_URL",
        ),
    )
    supabase_anon_key: str = Field(
        default="",
        validation_alias=AliasChoices(
            "VISDRONE_SUPABASE_ANON_KEY",
            "VISDRONE_MVP_SUPABASE_ANON_KEY",
        ),
    )
    supabase_service_role_key: str = Field(
        default="",
        validation_alias=AliasChoices(
            "VISDRONE_SUPABASE_SERVICE_ROLE_KEY",
            "VISDRONE_MVP_SUPABASE_SERVICE_ROLE_KEY",
        ),
    )
    supabase_jwt_secret: str = Field(
        default="",
        validation_alias=AliasChoices(
            "VISDRONE_SUPABASE_JWT_SECRET",
            "VISDRONE_MVP_SUPABASE_JWT_SECRET",
        ),
    )
    frontend_cookie_secret: str = Field(
        default="",
        validation_alias=AliasChoices(
            "VISDRONE_FRONTEND_COOKIE_SECRET",
            "VISDRONE_MVP_FRONTEND_COOKIE_SECRET",
        ),
    )

@lru_cache
def get_settings() -> Settings:
    return Settings()
