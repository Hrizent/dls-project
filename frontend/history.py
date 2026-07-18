from __future__ import annotations

from datetime import datetime
from typing import Final

import streamlit as st

from frontend.api_client import PredictionHistoryPayload

_HISTORY_PANEL_OPEN: Final[str] = '<div class="history-shell">'
_HISTORY_PANEL_CLOSE: Final[str] = "</div>"
_HISTORY_EMPTY_COPY: Final[str] = (
    "No runs yet. Your first detection will appear here."
)
_HISTORY_INTRO_COPY: Final[str] = (
    "A private run record for recent uploads and model activity."
)


def render_history(rows: list[PredictionHistoryPayload]) -> None:
    _ = st.markdown(_HISTORY_PANEL_OPEN, unsafe_allow_html=True)
    _ = st.markdown('<div class="section-kicker">History</div>', unsafe_allow_html=True)
    _ = st.markdown("**Experiment log**")
    _ = st.caption(_HISTORY_INTRO_COPY)
    if not rows:
        _ = st.caption(_HISTORY_EMPTY_COPY)
        _ = st.markdown(_HISTORY_PANEL_CLOSE, unsafe_allow_html=True)
        return

    for index, row in enumerate(rows, start=1):
        _ = st.markdown('<div class="history-entry">', unsafe_allow_html=True)
        _ = st.markdown(
            f'<div class="section-kicker">Entry {index:02d}</div>',
            unsafe_allow_html=True,
        )
        _ = st.markdown(f"**{row.original_filename}**")
        _ = st.caption(f"Uploaded {_format_uploaded_timestamp(row.created_at)}")
        detection_label = "detection" if row.detection_count == 1 else "detections"
        metadata_line = (
            '<div class="history-entry-meta">'
            f"<strong>Model</strong> {row.model_id} · "
            f"<strong>Detections</strong> {row.detection_count} {detection_label}"
            "</div>"
        )
        _ = st.markdown(metadata_line, unsafe_allow_html=True)
        _ = st.markdown("</div>", unsafe_allow_html=True)

    _ = st.markdown(_HISTORY_PANEL_CLOSE, unsafe_allow_html=True)


def _format_uploaded_timestamp(created_at: datetime) -> str:
    return created_at.strftime("%b %d, %Y at %H:%M UTC")
