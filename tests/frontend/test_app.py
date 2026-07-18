from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Self
from uuid import uuid4

import httpx2
import pytest
from backend.schemas import Detection, ModelId, PredictionResponse
from frontend.api_client import ModelPayload, PredictionHistoryPayload
from frontend.app import friendly_error_message, main
from frontend.auth import AuthSession
from streamlit.testing.v1 import AppTest
from supabase_auth.errors import AuthApiError

TEST_TOKEN = str(uuid4())
TEST_USER_ID = "user-123"
UPLOAD_FILENAME = "real-upload.png"


class FakeUpload:
    name: str
    _payload: bytes

    def __init__(self, *, name: str, payload: bytes) -> None:
        self.name = name
        self._payload = payload

    def getvalue(self) -> bytes:
        return self._payload


class FakeClient:
    def __init__(self) -> None:
        self.captured_filename: str | None = None

    def models(self) -> list[ModelPayload]:
        return [
            ModelPayload(
                id="fast",
                label="Fast",
                description="Quick",
                weights_path="weights.pt",
            )
        ]

    def predict(
        self,
        *,
        filename: str,
        image_bytes: bytes,
        model_id: str,
        confidence: float,
        access_token: str,
    ) -> PredictionResponse:
        self.captured_filename = filename
        assert image_bytes == b"image-bytes"
        assert model_id == "fast"
        assert confidence == 0.25
        assert access_token == TEST_TOKEN
        return PredictionResponse(
            model_id=ModelId.FAST,
            image_width=1,
            image_height=1,
            inference_ms=5.0,
            detections=[
                Detection(
                    label="car",
                    confidence=0.9,
                    x1=0.0,
                    y1=0.0,
                    x2=1.0,
                    y2=1.0,
                )
            ],
        )

    def history(self, *, access_token: str) -> list[PredictionHistoryPayload]:
        assert access_token == TEST_TOKEN
        return []


class FakeColumn:
    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: object,
        exc: object,
        tb: object,
    ) -> None:
        return None


@dataclass
class StreamlitHarness:
    client: FakeClient
    upload: FakeUpload
    button_values: list[bool]
    markdown_bodies: list[str] | None = None
    container_borders: list[bool] | None = None
    formatted_options: list[str] | None = None

    def columns(self, spec: int | Sequence[float]) -> list[FakeColumn]:
        if isinstance(spec, int):
            return [FakeColumn() for _ in range(spec)]
        return [FakeColumn() for _ in spec]

    def subheader(self, label: str) -> str:
        return label

    def markdown(
        self,
        body: str,
        *,
        unsafe_allow_html: bool = False,
    ) -> str:
        _ = unsafe_allow_html
        if self.markdown_bodies is not None:
            self.markdown_bodies.append(body)
        return body

    def container(self, *, border: bool = False) -> FakeColumn:
        if self.container_borders is not None:
            self.container_borders.append(border)
        return FakeColumn()

    def selectbox(
        self,
        _label: str,
        *,
        options: list[ModelPayload],
        index: int,
        format_func: object,
    ) -> ModelPayload:
        if self.formatted_options is not None:
            assert callable(format_func)
            self.formatted_options.append(format_func(options[index]))
        return options[index]

    def slider(
        self,
        _label: str,
        *,
        min_value: float,
        max_value: float,
        value: float,
    ) -> float:
        _ = min_value
        _ = max_value
        return value

    def file_uploader(
        self,
        _label: str,
        **kwargs: object,
    ) -> FakeUpload:
        allowed_types = kwargs["type"]
        assert isinstance(allowed_types, list)
        return self.upload

    def button(
        self,
        _label: str,
        *,
        disabled: bool = False,
        use_container_width: bool,
    ) -> bool:
        _ = disabled
        _ = use_container_width
        return self.button_values.pop(0)

    def image(self, _image: bytes, *, caption: str) -> None:
        _ = caption

    def write(self, message: str) -> None:
        _ = message

    def dataframe(
        self,
        rows: list[dict[str, object]],
        *,
        use_container_width: bool,
    ) -> None:
        _ = rows
        _ = use_container_width

    def info(self, message: str) -> None:
        _ = message

    def warning(self, message: str) -> None:
        _ = message

    def error(self, message: str) -> None:
        _ = message

    def draw_detections(
        self,
        *,
        image_bytes: bytes,
        prediction: PredictionResponse,
    ) -> bytes:
        _ = image_bytes
        _ = prediction
        return b"annotated"

    def render_history(self, rows: list[object]) -> None:
        _ = rows


def fake_set_page_config(*, page_title: str, layout: str) -> None:
    _ = page_title
    _ = layout


def fake_title(label: str) -> str:
    return label


def fake_caption(label: str) -> str:
    return label


def fake_text_input(_label: str, **kwargs: object) -> str:
    _ = kwargs
    return ""


def test_friendly_error_message_handles_http_status_error() -> None:
    request = httpx2.Request("GET", "http://127.0.0.1:8000/history")
    response = httpx2.Response(
        500,
        request=request,
    )
    error = httpx2.HTTPStatusError(
        "boom",
        request=request,
        response=response,
    )

    assert (
        friendly_error_message(error)
        == "The backend returned an error. Please try again in a moment."
    )


def test_friendly_error_message_handles_connect_error() -> None:
    request = httpx2.Request("GET", "http://127.0.0.1:8000/health")
    error = httpx2.ConnectError("offline", request=request)

    assert (
        friendly_error_message(error)
        == "Could not reach the backend. Make sure the FastAPI server is running."
    )


def test_friendly_error_message_handles_auth_failure() -> None:
    message = friendly_error_message(ValueError("Invalid login credentials"))

    assert (
        message
        == "Sign-in failed. Check your email, password, and confirmation status."
    )


def test_friendly_error_message_handles_unknown_error() -> None:
    assert (
        friendly_error_message(RuntimeError("boom"))
        == "Something went wrong. Please try again."
    )


def test_friendly_error_message_surfaces_supabase_auth_message() -> None:
    assert friendly_error_message(RuntimeError("Email not confirmed")) == (
        "Email not confirmed"
    )


def test_friendly_error_message_surfaces_auth_error_message() -> None:
    error = AuthApiError("Email not confirmed", 400, None)

    assert friendly_error_message(error) == "Email not confirmed"


def test_signed_in_banner_hides_backend_status_and_user_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = AppTest.from_file("streamlit_app.py")
    auth_session = AuthSession(access_token=str(uuid4()), user_id=TEST_USER_ID)

    def fake_get_api_client() -> FakeClient:
        return FakeClient()

    def fake_current_auth_session() -> AuthSession:
        return auth_session

    monkeypatch.setattr("frontend.app.get_api_client", fake_get_api_client)
    monkeypatch.setattr(
        "frontend.app.get_current_auth_session",
        fake_current_auth_session,
    )

    _ = app.run()

    success_messages = [item.value for item in app.success]
    captions = [item.value for item in app.caption]

    assert success_messages == []
    assert any("Private session active" in caption for caption in captions)
    assert all(TEST_USER_ID not in message for message in success_messages)
    assert all("Backend status:" not in caption for caption in captions)


def test_theme_css_preserves_shell_without_global_control_overrides() -> None:
    harness = StreamlitHarness(
        client=FakeClient(),
        upload=FakeUpload(name=UPLOAD_FILENAME, payload=b"image-bytes"),
        button_values=[False, False],
        markdown_bodies=[],
    )

    def fake_get_api_client() -> FakeClient:
        return harness.client

    def fake_get_current_auth_session() -> AuthSession | None:
        return None

    monkeypatch = pytest.MonkeyPatch()
    try:
        monkeypatch.setattr("frontend.app.get_api_client", fake_get_api_client)
        monkeypatch.setattr(
            "frontend.app.get_current_auth_session",
            fake_get_current_auth_session,
        )
        monkeypatch.setattr("frontend.app.st.set_page_config", fake_set_page_config)
        monkeypatch.setattr("frontend.app.st.title", fake_title)
        monkeypatch.setattr("frontend.app.st.caption", fake_caption)
        monkeypatch.setattr("frontend.app.st.markdown", harness.markdown)
        monkeypatch.setattr("frontend.app.st.columns", harness.columns)
        monkeypatch.setattr("frontend.app.st.subheader", harness.subheader)
        monkeypatch.setattr("frontend.app.st.text_input", fake_text_input)
        monkeypatch.setattr("frontend.app.st.button", harness.button)
        monkeypatch.setattr("frontend.app.st.empty", lambda: None)

        main()
    finally:
        monkeypatch.undo()

    theme_css = harness.markdown_bodies[0] if harness.markdown_bodies else ""

    assert ".block-container" in theme_css
    assert ".workspace-kicker, .section-kicker" in theme_css
    assert ".panel-title" in theme_css
    assert ".panel-supporting-copy" in theme_css
    assert ".results-summary" in theme_css
    assert ".workspace-panel" not in theme_css
    assert "--text-primary" not in theme_css
    assert "#F7FAF7" not in theme_css
    assert ".stApp { background:" not in theme_css
    assert ".stTextInput input" not in theme_css
    assert '.stSelectbox [data-baseweb="select"]' not in theme_css
    assert ".stFileUploader" not in theme_css
    assert ".stSlider" not in theme_css


def test_signed_in_view_uses_native_bordered_containers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    harness = StreamlitHarness(
        client=FakeClient(),
        upload=FakeUpload(name=UPLOAD_FILENAME, payload=b"image-bytes"),
        button_values=[False, False],
        markdown_bodies=[],
        container_borders=[],
    )
    install_harness(monkeypatch, harness)

    main()

    assert harness.container_borders == [True, True]
    markdown_calls = harness.markdown_bodies or []
    assert all("workspace-panel" not in block for block in markdown_calls)


def test_signed_out_view_uses_editorial_copy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = AppTest.from_file("streamlit_app.py")

    def fake_get_api_client() -> FakeClient:
        return FakeClient()

    def fake_get_current_auth_session() -> AuthSession | None:
        return None

    monkeypatch.setattr("frontend.app.get_api_client", fake_get_api_client)
    monkeypatch.setattr(
        "frontend.app.get_current_auth_session",
        fake_get_current_auth_session,
    )

    _ = app.run()

    headings = [item.value for item in app.subheader]
    captions = [item.value for item in app.caption]

    assert "Secure access" in headings
    assert any("private detection workspace" in caption.lower() for caption in captions)


def test_signed_in_view_uses_editorial_shell_copy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = AppTest.from_file("streamlit_app.py")

    def fake_get_api_client() -> FakeClient:
        return FakeClient()

    def fake_get_current_auth_session() -> AuthSession:
        return AuthSession(access_token=str(uuid4()), user_id=TEST_USER_ID)

    monkeypatch.setattr("frontend.app.get_api_client", fake_get_api_client)
    monkeypatch.setattr(
        "frontend.app.get_current_auth_session",
        fake_get_current_auth_session,
    )

    _ = app.run()

    markdown_blocks = [item.value for item in app.markdown]
    captions = [item.value for item in app.caption]

    assert any("Detection controls" in block for block in markdown_blocks)
    assert any("Annotated results" in block for block in markdown_blocks)
    assert any("private session active" in caption.lower() for caption in captions)
    assert any("detection workspace" in caption.lower() for caption in captions)


def test_workspace_uses_detection_workspace_branding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_page_titles: list[str] = []
    captured_titles: list[str] = []

    def fake_get_api_client() -> FakeClient:
        return FakeClient()

    def fake_get_current_auth_session() -> AuthSession | None:
        return None

    def fake_render_auth_screen() -> None:
        return None

    def capture_page_config(*, page_title: str, layout: str) -> None:
        _ = layout
        captured_page_titles.append(page_title)

    def capture_title(label: str) -> str:
        captured_titles.append(label)
        return label

    monkeypatch.setattr("frontend.app.get_api_client", fake_get_api_client)
    monkeypatch.setattr(
        "frontend.app.get_current_auth_session",
        fake_get_current_auth_session,
    )
    monkeypatch.setattr("frontend.app._render_auth_screen", fake_render_auth_screen)
    monkeypatch.setattr("frontend.app.st.set_page_config", capture_page_config)
    monkeypatch.setattr("frontend.app.st.title", capture_title)
    monkeypatch.setattr("frontend.app.st.caption", fake_caption)

    main()

    assert captured_page_titles == ["VisDrone Detection Workspace"]
    assert captured_titles == ["VisDrone Detection Workspace"]


def install_harness(
    monkeypatch: pytest.MonkeyPatch,
    harness: StreamlitHarness,
) -> None:
    def fake_get_api_client() -> FakeClient:
        return harness.client

    def fake_get_current_auth_session() -> AuthSession:
        return AuthSession(access_token=TEST_TOKEN, user_id=TEST_USER_ID)

    monkeypatch.setattr("frontend.app.get_api_client", fake_get_api_client)
    monkeypatch.setattr(
        "frontend.app.get_current_auth_session",
        fake_get_current_auth_session,
    )
    monkeypatch.setattr("frontend.app.st.set_page_config", fake_set_page_config)
    monkeypatch.setattr("frontend.app.st.title", fake_title)
    monkeypatch.setattr("frontend.app.st.caption", fake_caption)
    monkeypatch.setattr("frontend.app.st.markdown", harness.markdown)
    monkeypatch.setattr("frontend.app.st.container", harness.container)
    monkeypatch.setattr("frontend.app.st.columns", harness.columns)
    monkeypatch.setattr("frontend.app.st.subheader", harness.subheader)
    monkeypatch.setattr("frontend.app.st.selectbox", harness.selectbox)
    monkeypatch.setattr("frontend.app.st.slider", harness.slider)
    monkeypatch.setattr(
        "frontend.app.st.file_uploader",
        harness.file_uploader,
    )
    monkeypatch.setattr("frontend.app.st.button", harness.button)
    monkeypatch.setattr("frontend.app.st.image", harness.image)
    monkeypatch.setattr("frontend.app.st.write", harness.write)
    monkeypatch.setattr("frontend.app.st.dataframe", harness.dataframe)
    monkeypatch.setattr("frontend.app.st.info", harness.info)
    monkeypatch.setattr("frontend.app.st.warning", harness.warning)
    monkeypatch.setattr("frontend.app.st.error", harness.error)
    monkeypatch.setattr(
        "frontend.app.draw_detections",
        harness.draw_detections,
    )
    monkeypatch.setattr("frontend.app.render_history", harness.render_history)


def test_render_workspace_uses_uploaded_filename(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = FakeClient()
    harness = StreamlitHarness(
        client=client,
        upload=FakeUpload(name=UPLOAD_FILENAME, payload=b"image-bytes"),
        button_values=[False, True],
    )
    install_harness(monkeypatch, harness)

    main()

    assert client.captured_filename == UPLOAD_FILENAME


def test_workspace_prediction_renders_results_summary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = FakeClient()
    harness = StreamlitHarness(
        client=client,
        upload=FakeUpload(name=UPLOAD_FILENAME, payload=b"image-bytes"),
        button_values=[False, True],
        markdown_bodies=[],
    )
    install_harness(monkeypatch, harness)

    main()

    markdown_calls = harness.markdown_bodies or []

    assert any("Result summary" in block for block in markdown_calls)
    assert any(UPLOAD_FILENAME in block for block in markdown_calls)
    assert any("Inference time" in block for block in markdown_calls)
    assert any("1 detection" in block for block in markdown_calls)


def test_model_selector_uses_plain_separator(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    harness = StreamlitHarness(
        client=FakeClient(),
        upload=FakeUpload(name=UPLOAD_FILENAME, payload=b"image-bytes"),
        button_values=[False, False],
        formatted_options=[],
    )
    install_harness(monkeypatch, harness)

    main()

    assert harness.formatted_options == ["Fast - Quick"]
