from __future__ import annotations

from io import BytesIO

from backend.schemas import Detection, ModelId, PredictionResponse
from frontend.drawing import draw_detections
from PIL import Image


def test_draw_detections_preserves_image_size() -> None:
    image = Image.new("RGB", (100, 50), color="white")
    buffer = BytesIO()
    image.save(buffer, format="PNG")

    prediction = PredictionResponse(
        model_id=ModelId.FAST,
        image_width=100,
        image_height=50,
        inference_ms=5.0,
        detections=[
            Detection(
                label="car",
                confidence=0.9,
                x1=10.0,
                y1=10.0,
                x2=60.0,
                y2=40.0,
            )
        ],
    )

    rendered = draw_detections(image_bytes=buffer.getvalue(), prediction=prediction)

    assert rendered.size == (100, 50)


def test_draw_detections_renders_filled_label_tag() -> None:
    image = Image.new("RGB", (100, 50), color="white")
    buffer = BytesIO()
    image.save(buffer, format="PNG")

    prediction = PredictionResponse(
        model_id=ModelId.FAST,
        image_width=100,
        image_height=50,
        inference_ms=5.0,
        detections=[
            Detection(
                label="car",
                confidence=0.9,
                x1=10.0,
                y1=20.0,
                x2=60.0,
                y2=40.0,
            )
        ],
    )

    rendered = draw_detections(image_bytes=buffer.getvalue(), prediction=prediction)

    assert rendered.getpixel((12, 12)) == (255, 0, 0)
