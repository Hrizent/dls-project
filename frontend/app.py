from __future__ import annotations

from typing import Final, Protocol

import httpx2
import streamlit as st
from backend.schemas import PredictionResponse
from backend.settings import get_settings
from streamlit.runtime.uploaded_file_manager import UploadedFile
from supabase_auth.errors import AuthError

from frontend.api_client import ApiClient, ModelPayload, PredictionHistoryPayload
from frontend.auth import get_current_auth_session, sign_in, sign_out, sign_up
from frontend.drawing import draw_detections
from frontend.history import render_history

_UNAUTHORIZED_STATUS = 401
_AUTH_SCREEN_COPY_SUFFIX: Final[str] = "to run models and review prior uploads."
_WORKSPACE_INFO_SUFFIX: Final[str] = "to populate this workspace."
_SIGNED_IN_COPY_SUFFIX: Final[str] = "for model runs and review."
_THEME_CSS_PARTS: Final[tuple[str, ...]] = (
    "<style>",
    ":root {",
    " --space-2:0.5rem;",
    " --space-3:0.75rem;",
    " --space-4:1rem;",
    " --space-5:1.25rem;",
    " --space-6:1.5rem;",
    " }",
    ".block-container {",
    " max-width:1180px;",
    " padding-top:var(--space-6);",
    " padding-bottom:var(--space-6);",
    " }",
    ".workspace-kicker, .section-kicker {",
    " color:color-mix(in srgb, currentColor 72%, transparent);",
    " font-size:0.72rem;",
    " font-weight:600;",
    " letter-spacing:0.08em;",
    " text-transform:uppercase;",
    " }",
    ".workspace-kicker { margin-bottom:var(--space-2); }",
    ".section-kicker { margin:0 0 var(--space-2) 0; }",
    ".panel-title { margin:0; }",
    ".panel-supporting-copy { margin:0 0 0.75rem 0; opacity:0.8; }",
    ".results-summary {",
    " display:grid;",
    " gap:0.45rem;",
    " margin:0 0 0.9rem 0;",
    " padding:0.85rem 0.95rem;",
    " border-radius:1rem;",
    " border:1px solid color-mix(in srgb, currentColor 12%, transparent);",
    " background:color-mix(in srgb, currentColor 4%, transparent);",
    " }",
    ".results-meta { opacity:0.86; }",
    "</style>",
)
_THEME_CSS: Final[str] = "".join(_THEME_CSS_PARTS)


class UploadLike(Protocol):
    name: str

    def getvalue(self) -> bytes: ...


class WorkspaceClient(Protocol):
    def predict(
        self,
        *,
        filename: str,
        image_bytes: bytes,
        model_id: str,
        confidence: float,
        access_token: str,
    ) -> PredictionResponse: ...

    def history(self, *, access_token: str) -> list[PredictionHistoryPayload]: ...


@st.cache_resource
def get_api_client() -> ApiClient:
    settings = get_settings()
    return ApiClient(base_url=settings.frontend_backend_url)


def main() -> None:
    _ = st.set_page_config(page_title="VisDrone Detection Workspace", layout="wide")
    _inject_theme()
    _render_app_shell()

    client = get_api_client()

    auth_session = get_current_auth_session()
    if auth_session is None:
        _render_auth_screen()
        return

    _render_signed_in_banner()

    try:
        models = client.models()
    except Exception as exc:  # noqa: BLE001
        _ = st.error(_friendly_error_message(exc))
        return

    _render_workspace(
        client=client,
        auth_token=auth_session.access_token,
        models=models,
    )


def _render_auth_screen() -> None:
    left, center, right = st.columns([0.6, 2.2, 0.6])
    with left:
        _ = st.empty()
    with center:
        _ = st.markdown(
            '<div class="section-kicker">Private access</div>',
            unsafe_allow_html=True,
        )
        _ = st.subheader("Secure access")
        _ = st.caption(
            "Sign in to your private detection workspace "
            + _AUTH_SCREEN_COPY_SUFFIX
        )
        email = st.text_input("Email", placeholder="you@example.com")
        password = st.text_input("Password", type="password")
        sign_in_col, sign_up_col = st.columns(2)
        with sign_in_col:
            if st.button("Sign in", use_container_width=True):
                try:
                    _ = sign_in(email=email, password=password)
                except Exception as exc:  # noqa: BLE001
                    _ = st.error(_friendly_error_message(exc))
                else:
                    st.rerun()
        with sign_up_col:
            if st.button("Create account", use_container_width=True):
                try:
                    sign_up(email=email, password=password)
                except Exception as exc:  # noqa: BLE001
                    _ = st.error(_friendly_error_message(exc))
                else:
                    signup_prefix = (
                        "Account created. If email confirmation is enabled,"
                    )
                    signup_message = f"{signup_prefix} check your inbox."
                    _ = st.success(signup_message)
    with right:
        _ = st.empty()


def _render_workspace(
    *,
    client: WorkspaceClient,
    auth_token: str,
    models: list[ModelPayload],
) -> None:
    controls_col, preview_col = st.columns([1, 1.4])
    with controls_col:
        with st.container(border=True):
            _ = st.markdown(
                '<div class="section-kicker">Run setup</div>',
                unsafe_allow_html=True,
            )
            _ = st.markdown(
                '<h3 class="panel-title">Detection controls</h3>',
                unsafe_allow_html=True,
            )
            _ = st.caption(
                "Set the model, confidence, and upload for the current run."
            )
            selected_model = st.selectbox(
                "Model",
                options=models,
                index=0,
                format_func=_format_model_option,
            )
            confidence = st.slider(
                "Confidence",
                min_value=0.1,
                max_value=0.9,
                value=0.25,
            )
            upload = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])
            predict_clicked = st.button(
                "Predict",
                disabled=upload is None,
                use_container_width=True,
            )

    with preview_col:
        with st.container(border=True):
            _ = st.markdown(
                '<div class="section-kicker">Review output</div>',
                unsafe_allow_html=True,
            )
            _ = st.markdown(
                '<h3 class="panel-title">Annotated results</h3>',
                unsafe_allow_html=True,
            )
            _ = st.caption(
                "Review the current prediction before comparing it to earlier runs."
            )
            if predict_clicked:
                try:
                    typed_upload = _require_upload(upload)
                    image_bytes = typed_upload.getvalue()
                    prediction = client.predict(
                        filename=_uploaded_filename(typed_upload),
                        image_bytes=image_bytes,
                        model_id=selected_model.id,
                        confidence=confidence,
                        access_token=auth_token,
                    )
                except Exception as exc:  # noqa: BLE001
                    _ = st.error(_friendly_error_message(exc))
                else:
                    _render_results_summary(
                        filename=_uploaded_filename(typed_upload),
                        selected_model=selected_model,
                        prediction=prediction,
                    )
                    annotated = draw_detections(
                        image_bytes=image_bytes,
                        prediction=prediction,
                    )
                    left, right = st.columns(2)
                    with left:
                        _ = st.image(image_bytes, caption="Uploaded image")
                    with right:
                        _ = st.image(annotated, caption="Detected objects")
                    _ = st.write(f"Inference time: {prediction.inference_ms:.2f} ms")
                    rows = [
                        detection.model_dump() for detection in prediction.detections
                    ]
                    _ = st.dataframe(rows, use_container_width=True)
            else:
                _ = st.info(
                    "Choose a model, upload an image, and run a detection "
                    + _WORKSPACE_INFO_SUFFIX
                )

    try:
        history_rows = client.history(access_token=auth_token)
    except Exception as exc:  # noqa: BLE001
        _ = st.warning(_friendly_error_message(exc))
    else:
        render_history(history_rows)


def _render_signed_in_banner() -> None:
    left, right = st.columns([2, 0.7])
    with left:
        _ = st.caption(
            "Private session active. Detection workspace ready "
            + _SIGNED_IN_COPY_SUFFIX
        )
    with right:
        if st.button("Sign out", use_container_width=True):
            sign_out()
            st.rerun()


def _inject_theme() -> None:
    _ = st.markdown(_THEME_CSS, unsafe_allow_html=True)


def _render_app_shell() -> None:
    _ = st.markdown(
        '<div class="workspace-kicker">VisDrone detection studio</div>',
        unsafe_allow_html=True,
    )
    _ = st.title("VisDrone Detection Workspace")
    _ = st.caption(
        "Private detection runs, readable results, and a calmer experiment rhythm."
    )


def _render_results_summary(
    *,
    filename: str,
    selected_model: ModelPayload,
    prediction: PredictionResponse,
) -> None:
    detection_count = len(prediction.detections)
    detection_label = "detection" if detection_count == 1 else "detections"
    _ = st.markdown(
        " ".join(
            (
                '<div class="results-summary">',
                '<div class="section-kicker">Result summary</div>',
                (
                    '<div class="results-meta"><strong>Model</strong> '
                    f"{selected_model.label}</div>"
                ),
                (
                    '<div class="results-meta"><strong>Inference time</strong> '
                    f"{prediction.inference_ms:.2f} ms</div>"
                ),
                (
                    '<div class="results-meta"><strong>Detections</strong> '
                    f"{detection_count} {detection_label}</div>"
                ),
                (
                    '<div class="results-meta"><strong>Filename</strong> '
                    f"{filename}</div>"
                ),
                "</div>",
            )
        ),
        unsafe_allow_html=True,
    )


def _friendly_error_message(error: Exception) -> str:
    error_text = str(error).strip()
    message = "Something went wrong. Please try again."
    if isinstance(error, AuthError) and error.message.strip() != "":
        message = error.message.strip()
    elif isinstance(error, httpx2.ConnectError):
        message = (
            "Could not reach the backend. Make sure the FastAPI server is running."
        )
    elif isinstance(error, httpx2.HTTPStatusError):
        if error.response.status_code == _UNAUTHORIZED_STATUS:
            message = "Your session is no longer valid. Please sign in again."
        else:
            message = "The backend returned an error. Please try again in a moment."
    elif "Invalid login credentials" in error_text:
        message = "Sign-in failed. Check your email, password, and confirmation status."
    else:
        auth_message_markers = (
            "Email not confirmed",
            "email not confirmed",
            "email confirmation",
            "signup is disabled",
        )
        if any(marker in error_text for marker in auth_message_markers):
            message = error_text
    return message


def friendly_error_message(error: Exception) -> str:
    return _friendly_error_message(error)


def _format_model_option(item: ModelPayload) -> str:
    return f"{item.label} - {item.description}"


def _require_upload(upload: UploadedFile | None) -> UploadLike:
    if upload is None:
        msg = "Upload is required before prediction."
        raise ValueError(msg)
    return upload


def _uploaded_filename(upload: UploadLike) -> str:
    return upload.name


if __name__ == "__main__":
    main()
