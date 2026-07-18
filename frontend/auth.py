from __future__ import annotations

from contextlib import suppress
from dataclasses import dataclass

from backend.settings import get_settings
from supabase import Client, create_client
from supabase._sync.client import SupabaseException

from frontend.session import get_auth_session, set_auth_session


@dataclass(frozen=True, slots=True)
class AuthSession:
    access_token: str
    user_id: str


def get_supabase_client() -> Client:
    settings = get_settings()
    return create_client(settings.supabase_url, settings.supabase_anon_key)


def sign_in(*, email: str, password: str) -> AuthSession:
    response = get_supabase_client().auth.sign_in_with_password(
        {"email": email, "password": password}
    )
    session = response.session
    user = response.user
    if session is None or user is None:
        msg = "Supabase did not return a session for this sign in."
        raise ValueError(msg)
    auth_session = AuthSession(access_token=session.access_token, user_id=user.id)
    set_auth_session(
        {
            "access_token": auth_session.access_token,
            "user_id": auth_session.user_id,
        }
    )
    return auth_session


def sign_up(*, email: str, password: str) -> None:
    _ = get_supabase_client().auth.sign_up({"email": email, "password": password})


def get_current_auth_session() -> AuthSession | None:
    session = get_auth_session()
    if session is None:
        return None
    return AuthSession(
        access_token=session["access_token"],
        user_id=session["user_id"],
    )


def sign_out() -> None:
    session = get_current_auth_session()
    if session is not None:
        with suppress(SupabaseException):
            _ = get_supabase_client().auth.sign_out()
    set_auth_session(None)
