from __future__ import annotations

from io import BytesIO

from backend.schemas import PredictionResponse
from PIL import Image, ImageDraw


def draw_detections(
    *, image_bytes: bytes, prediction: PredictionResponse
) -> Image.Image:
    image = Image.open(BytesIO(image_bytes)).convert("RGB")
    drawer = ImageDraw.Draw(image)

    for detection in prediction.detections:
        drawer.rectangle(
            [detection.x1, detection.y1, detection.x2, detection.y2],
            outline="red",
            width=3,
        )

    return image
