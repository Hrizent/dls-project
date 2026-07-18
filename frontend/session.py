from __future__ import annotations

import streamlit as st
from pydantic import TypeAdapter, ValidationError
from typing_extensions import TypedDict

_SESSION_KEY = "auth_session"


class AuthSessionPayload(TypedDict):
    access_token: str
    user_id: str


_SESSION_ADAPTER = TypeAdapter(AuthSessionPayload)


def hydrate_auth_session() -> AuthSessionPayload | None:
    return None


def get_auth_session() -> AuthSessionPayload | None:
    stored_session = st.session_state.get(_SESSION_KEY)
    if stored_session is None:
        return None
    try:
        return _SESSION_ADAPTER.validate_python(stored_session)
    except ValidationError:
        return None


def set_auth_session(session: AuthSessionPayload | None) -> None:
    if session is None:
        st.session_state.pop(_SESSION_KEY, None)
        return
    st.session_state[_SESSION_KEY] = session
