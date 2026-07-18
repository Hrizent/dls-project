from __future__ import annotations

from io import BytesIO

from backend.schemas import PredictionResponse
from PIL import Image, ImageDraw, ImageFont

_BOX_COLOR = "red"
_TEXT_COLOR = "white"
_BOX_WIDTH = 3
_LABEL_PADDING_X = 4
_LABEL_PADDING_Y = 2


def draw_detections(
    *, image_bytes: bytes, prediction: PredictionResponse
) -> Image.Image:
    image = Image.open(BytesIO(image_bytes)).convert("RGB")
    drawer = ImageDraw.Draw(image)
    font = ImageFont.load_default()

    for detection in prediction.detections:
        label_text = f"{detection.label} {detection.confidence:.2f}"
        left = int(detection.x1)
        top = int(detection.y1)
        right = int(detection.x2)
        bottom = int(detection.y2)

        text_left, text_top, text_right, text_bottom = drawer.textbbox(
            (0, 0),
            label_text,
            font=font,
        )
        text_width = text_right - text_left
        text_height = text_bottom - text_top
        label_left = left
        label_top = max(0, top - text_height - (_LABEL_PADDING_Y * 2))
        label_right = label_left + text_width + (_LABEL_PADDING_X * 2)
        label_bottom = label_top + text_height + (_LABEL_PADDING_Y * 2)

        drawer.rectangle(
            [label_left, label_top, label_right, label_bottom],
            fill=_BOX_COLOR,
        )
        drawer.text(
            (label_left + _LABEL_PADDING_X, label_top + _LABEL_PADDING_Y),
            label_text,
            fill=_TEXT_COLOR,
            font=font,
        )
        drawer.rectangle(
            [left, top, right, bottom],
            outline=_BOX_COLOR,
            width=_BOX_WIDTH,
        )

    return image
