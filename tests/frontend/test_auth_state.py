from __future__ import annotations

from uuid import uuid4

import pytest
import streamlit as st
from frontend.auth import AuthSession, sign_in, sign_out
from frontend.session import AuthSessionPayload, get_auth_session, set_auth_session

AUTH_SESSION: AuthSessionPayload = {
    "access_token": "token-123",
    "user_id": "user-123",
}
LOGIN_SESSION_TOKEN = str(uuid4())
LOGIN_EMAIL = "user@example.com"
LOGIN_SECRET_VALUE = str(uuid4())
LOGIN_USER_ID = "user-456"


def test_sign_out_clears_auth_session() -> None:
    st.session_state.clear()
    set_auth_session(AUTH_SESSION)

    sign_out()

    assert get_auth_session() is None


def test_sign_out_suppresses_supabase_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    st.session_state.clear()
    set_auth_session(AUTH_SESSION)

    class FakeSupabaseError(Exception):
        pass

    class FakeAuthApi:
        def sign_out(self) -> None:
            msg = "boom"
            raise FakeSupabaseError(msg)

    class FakeClient:
        auth: FakeAuthApi = FakeAuthApi()

    def fake_get_supabase_client() -> FakeClient:
        return FakeClient()

    monkeypatch.setattr("frontend.auth.SupabaseException", FakeSupabaseError)
    monkeypatch.setattr("frontend.auth.get_supabase_client", fake_get_supabase_client)

    sign_out()

    assert get_auth_session() is None


def test_sign_in_survives_session_persistence_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    st.session_state.clear()

    class FakeSession:
        access_token: str = LOGIN_SESSION_TOKEN

    class FakeUser:
        id: str = LOGIN_USER_ID

    class FakeSignInResponse:
        session: FakeSession | None = FakeSession()
        user: FakeUser | None = FakeUser()

    class FakeAuthApi:
        def sign_in_with_password(
            self,
            credentials: dict[str, str],
        ) -> FakeSignInResponse:
            assert credentials["email"] == LOGIN_EMAIL
            assert credentials["password"] == LOGIN_SECRET_VALUE
            return FakeSignInResponse()

    class FakeClient:
        auth: FakeAuthApi = FakeAuthApi()

    def fake_get_supabase_client() -> FakeClient:
        return FakeClient()

    monkeypatch.setattr("frontend.auth.get_supabase_client", fake_get_supabase_client)

    auth_session = sign_in(email=LOGIN_EMAIL, password=LOGIN_SECRET_VALUE)

    assert auth_session == AuthSession(
        access_token=LOGIN_SESSION_TOKEN,
        user_id=LOGIN_USER_ID,
    )
    assert get_auth_session() == {
        "access_token": LOGIN_SESSION_TOKEN,
        "user_id": LOGIN_USER_ID,
    }
