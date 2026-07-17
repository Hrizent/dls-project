from __future__ import annotations

import streamlit as st
from backend.settings import get_settings
from streamlit.runtime.uploaded_file_manager import UploadedFile

from frontend.api_client import ApiClient, ModelPayload
from frontend.drawing import draw_detections


@st.cache_resource
def get_api_client() -> ApiClient:
    settings = get_settings()
    return ApiClient(base_url=settings.frontend_backend_url)


def main() -> None:
    _ = st.set_page_config(page_title="VisDrone ML MVP", layout="wide")
    _ = st.title("VisDrone Object Detection MVP")

    client = get_api_client()
    health = client.health()
    _ = st.caption(f"Backend status: {health.status}")

    models = client.models()
    selected_model = st.selectbox(
        "Model",
        options=models,
        index=0,
        format_func=_format_model_option,
    )
    confidence = st.slider("Confidence", min_value=0.1, max_value=0.9, value=0.25)
    upload = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

    if st.button("Predict", disabled=upload is None):
        typed_upload = _require_upload(upload)
        image_bytes = typed_upload.getvalue()
        prediction = client.predict(
            filename="uploaded-image.jpg",
            image_bytes=image_bytes,
            model_id=selected_model.id,
            confidence=confidence,
        )
        annotated = draw_detections(image_bytes=image_bytes, prediction=prediction)
        left, right = st.columns(2)
        with left:
            _ = st.image(image_bytes, caption="Uploaded image")
        with right:
            _ = st.image(annotated, caption="Detected objects")
        _ = st.write(f"Inference time: {prediction.inference_ms:.2f} ms")
        rows = [detection.model_dump() for detection in prediction.detections]
        _ = st.dataframe(rows)


def _format_model_option(item: ModelPayload) -> str:
    return f"{item.label} — {item.description}"


def _require_upload(upload: UploadedFile | None) -> UploadedFile:
    if upload is None:
        msg = "Upload is required before prediction."
        raise ValueError(msg)
    return upload


if __name__ == "__main__":
    main()
