from __future__ import annotations

import streamlit as st
from frontend.session import (
    AuthSessionPayload,
    get_auth_session,
    hydrate_auth_session,
    set_auth_session,
)

AUTH_SESSION: AuthSessionPayload = {
    "access_token": "token-123",
    "user_id": "user-123",
}


def test_set_and_get_auth_session_round_trip() -> None:
    st.session_state.clear()
    set_auth_session(AUTH_SESSION)

    assert get_auth_session() == AUTH_SESSION


def test_clear_auth_session_removes_stored_session() -> None:
    st.session_state.clear()
    set_auth_session(AUTH_SESSION)

    set_auth_session(None)

    assert get_auth_session() is None


def test_hydrate_auth_session_returns_none_without_persistence() -> None:
    st.session_state.clear()

    assert hydrate_auth_session() is None
