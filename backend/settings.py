from __future__ import annotations

from collections.abc import Mapping
from functools import lru_cache
from typing import Any, ClassVar

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

_STREAMLIT_SECRET_FIELDS: dict[str, str] = {
    "backend_host": "VISDRONE_BACKEND_HOST",
    "backend_port": "VISDRONE_BACKEND_PORT",
    "frontend_backend_url": "VISDRONE_FRONTEND_BACKEND_URL",
    "model_manifest_path": "VISDRONE_MODEL_MANIFEST_PATH",
    "supabase_url": "VISDRONE_SUPABASE_URL",
    "supabase_anon_key": "VISDRONE_SUPABASE_ANON_KEY",
    "supabase_service_role_key": "VISDRONE_SUPABASE_SERVICE_ROLE_KEY",
    "supabase_jwt_secret": "VISDRONE_SUPABASE_JWT_SECRET",
    "frontend_cookie_secret": "VISDRONE_FRONTEND_COOKIE_SECRET",
}


class Settings(BaseSettings):
    model_config: ClassVar[SettingsConfigDict] = SettingsConfigDict(
        env_file=".env",
        env_prefix="VISDRONE_",
        frozen=True,
        populate_by_name=True,
    )

    backend_host: str = Field(
        default="127.0.0.1",
        validation_alias="VISDRONE_BACKEND_HOST",
    )
    backend_port: int = Field(
        default=8000,
        validation_alias="VISDRONE_BACKEND_PORT",
    )
    frontend_backend_url: str = Field(
        default="http://127.0.0.1:8000",
        validation_alias="VISDRONE_FRONTEND_BACKEND_URL",
    )
    model_manifest_path: str = Field(
        default="configs/models.yaml",
        validation_alias="VISDRONE_MODEL_MANIFEST_PATH",
    )
    supabase_url: str = Field(
        default="",
        validation_alias="VISDRONE_SUPABASE_URL",
    )
    supabase_anon_key: str = Field(
        default="",
        validation_alias="VISDRONE_SUPABASE_ANON_KEY",
    )
    supabase_service_role_key: str = Field(
        default="",
        validation_alias="VISDRONE_SUPABASE_SERVICE_ROLE_KEY",
    )
    supabase_jwt_secret: str = Field(
        default="",
        validation_alias="VISDRONE_SUPABASE_JWT_SECRET",
    )
    frontend_cookie_secret: str = Field(
        default="",
        validation_alias="VISDRONE_FRONTEND_COOKIE_SECRET",
    )


def _collect_streamlit_secrets(secrets: Mapping[str, Any]) -> dict[str, Any]:
    values: dict[str, Any] = {}
    visdrone_section = secrets.get("visdrone")
    section = visdrone_section if isinstance(visdrone_section, Mapping) else {}

    for field_name, env_name in _STREAMLIT_SECRET_FIELDS.items():
        if field_name in secrets:
            values[field_name] = secrets[field_name]
            continue
        if env_name in secrets:
            values[field_name] = secrets[env_name]
            continue
        if field_name in section:
            values[field_name] = section[field_name]
            continue
        if env_name in section:
            values[field_name] = section[env_name]

    return values


def _read_streamlit_secrets() -> dict[str, Any]:
    try:
        import streamlit as st
    except Exception:  # noqa: BLE001
        return {}

    try:
        return _collect_streamlit_secrets(st.secrets)
    except Exception:  # noqa: BLE001
        return {}


@lru_cache
def get_settings() -> Settings:
    return Settings(**_read_streamlit_secrets())
