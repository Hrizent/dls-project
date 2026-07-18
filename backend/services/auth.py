from __future__ import annotations

from dataclasses import dataclass
from typing import Final, cast

import httpx2
from fastapi import HTTPException, status
from jwt import InvalidTokenError, PyJWK, decode, get_unverified_header
from jwt.algorithms import AllowedPublicKeys

from backend.settings import get_settings

_ALGORITHM: Final[str] = "HS256"
_JWKS_PATH: Final[str] = "/auth/v1/.well-known/jwks.json"


@dataclass(frozen=True, slots=True)
class AuthenticatedUser:
    user_id: str


def verify_bearer_token(authorization_header: str | None) -> AuthenticatedUser:
    if authorization_header is None or not authorization_header.startswith("Bearer "):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing bearer token.",
        )

    token = authorization_header.removeprefix("Bearer ").strip()
    payload = _decode_supabase_jwt(token)
    subject = payload.get("sub")
    if not isinstance(subject, str) or subject == "":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid bearer token.",
        )

    return AuthenticatedUser(user_id=subject)


def _decode_supabase_jwt(token: str) -> dict[str, object]:
    token_header = _get_token_header(token)
    algorithm = token_header.get("alg")
    key_id = token_header.get("kid")
    if (
        isinstance(algorithm, str)
        and algorithm != _ALGORITHM
        and isinstance(key_id, str)
    ):
        return _decode_with_jwks(token)

    jwt_secret = get_settings().supabase_jwt_secret
    if jwt_secret == "":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid bearer token.",
        )

    try:
        payload = decode(token, jwt_secret, algorithms=[_ALGORITHM])
    except InvalidTokenError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid bearer token.",
        ) from exc
    return _validate_payload(payload)


def _decode_with_jwks(token: str) -> dict[str, object]:
    try:
        token_header = _get_token_header(token)
        algorithm = token_header.get("alg")
        key_id = token_header.get("kid")
        if not isinstance(algorithm, str):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid bearer token.",
            )
        if not isinstance(key_id, str):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid bearer token.",
            )
        signing_key = _get_jwk_signing_key(key_id)
        payload = decode(
            token,
            signing_key,
            algorithms=[algorithm],
            options={"verify_aud": False},
        )
    except InvalidTokenError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid bearer token.",
        ) from exc
    return _validate_payload(payload)


def _get_jwk_signing_key(key_id: str) -> AllowedPublicKeys:
    jwks_payload = _fetch_jwks()
    keys = jwks_payload.get("keys")
    if not isinstance(keys, list):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid bearer token.",
        )
    raw_keys = cast("list[object]", keys)
    for candidate in raw_keys:
        if not isinstance(candidate, dict):
            continue
        jwk_candidate = cast("dict[str, object]", candidate)
        if jwk_candidate.get("kid") != key_id:
            continue
        return cast("AllowedPublicKeys", PyJWK.from_dict(jwk_candidate).key)
    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Invalid bearer token.",
    )


def _get_token_header(token: str) -> dict[str, object]:
    try:
        header = get_unverified_header(token)
    except InvalidTokenError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid bearer token.",
        ) from exc
    return _validate_payload(header)


def _get_jwks_url() -> str:
    return f"{get_settings().supabase_url}{_JWKS_PATH}"


def _fetch_jwks() -> dict[str, object]:
    with httpx2.Client() as client:
        response = client.get(_get_jwks_url())
        _ = response.raise_for_status()
    payload = cast("object", response.json())
    return _validate_payload(payload)


def _validate_payload(payload: object) -> dict[str, object]:
    if not isinstance(payload, dict):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid bearer token.",
        )
    return cast("dict[str, object]", payload)
