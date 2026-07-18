from __future__ import annotations

from datetime import UTC, datetime

import pytest
from frontend.api_client import PredictionHistoryPayload
from frontend.history import render_history


def test_history_renders_premium_experiment_log_panel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_captions: list[str] = []
    captured_markdown: list[str] = []
    dataframe_calls = 0

    def fake_subheader(label: str) -> str:
        return label

    def fake_caption(label: str) -> str:
        captured_captions.append(label)
        return label

    def fake_markdown(label: str, **_kwargs: object) -> str:
        captured_markdown.append(label)
        return label

    def fake_dataframe(_rows: object, *, use_container_width: bool) -> None:
        _ = use_container_width
        nonlocal dataframe_calls
        dataframe_calls += 1

    monkeypatch.setattr("frontend.history.st.subheader", fake_subheader)
    monkeypatch.setattr("frontend.history.st.caption", fake_caption)
    monkeypatch.setattr("frontend.history.st.markdown", fake_markdown)
    monkeypatch.setattr("frontend.history.st.dataframe", fake_dataframe)

    rows = [
        PredictionHistoryPayload(
            id="row-1",
            user_id="user-123",
            model_id="fast",
            original_filename="latest-upload.jpg",
            detection_count=2,
            created_at=datetime(2026, 7, 18, 12, 34, 56, tzinfo=UTC),
        ),
        PredictionHistoryPayload(
            id="row-2",
            user_id="user-123",
            model_id="accurate",
            original_filename="earlier-upload.jpg",
            detection_count=1,
            created_at=datetime(2026, 7, 17, 9, 8, 7, tzinfo=UTC),
        ),
        PredictionHistoryPayload(
            id="row-3",
            user_id="user-123",
            model_id="balanced",
            original_filename="newest-upload.jpg",
            detection_count=3,
            created_at=datetime(2026, 7, 19, 6, 5, 4, tzinfo=UTC),
        ),
    ]
    created_at_order = [row.created_at for row in rows]

    assert created_at_order != sorted(created_at_order)
    assert created_at_order != sorted(created_at_order, reverse=True)

    render_history(rows)

    assert dataframe_calls == 0
    assert "**Experiment log**" in captured_markdown
    assert captured_captions[0] == (
        "A private run record for recent uploads and model activity."
    )

    history_entries = [
        block for block in captured_markdown if block == '<div class="history-entry">'
    ]
    assert history_entries == [
        '<div class="history-entry">',
        '<div class="history-entry">',
        '<div class="history-entry">',
    ]

    entry_markers = [
        block
        for block in captured_markdown
        if block.startswith('<div class="section-kicker">Entry ')
    ]
    assert entry_markers == [
        '<div class="section-kicker">Entry 01</div>',
        '<div class="section-kicker">Entry 02</div>',
        '<div class="section-kicker">Entry 03</div>',
    ]

    emphasized_filenames = [
        block
        for block in captured_markdown
        if block
        in {
            "**latest-upload.jpg**",
            "**earlier-upload.jpg**",
            "**newest-upload.jpg**",
        }
    ]
    assert emphasized_filenames == [
        "**latest-upload.jpg**",
        "**earlier-upload.jpg**",
        "**newest-upload.jpg**",
    ]

    assert (
        captured_markdown.index('<div class="section-kicker">Entry 01</div>')
        < captured_markdown.index("**latest-upload.jpg**")
        < captured_markdown.index('<div class="section-kicker">Entry 02</div>')
        < captured_markdown.index("**earlier-upload.jpg**")
        < captured_markdown.index('<div class="section-kicker">Entry 03</div>')
        < captured_markdown.index("**newest-upload.jpg**")
    )

    uploaded_captions = [
        caption for caption in captured_captions if caption.startswith("Uploaded ")
    ]
    assert uploaded_captions == [
        "Uploaded Jul 18, 2026 at 12:34 UTC",
        "Uploaded Jul 17, 2026 at 09:08 UTC",
        "Uploaded Jul 19, 2026 at 06:05 UTC",
    ]

    metadata_lines = [
        block for block in captured_markdown if "history-entry-meta" in block
    ]
    assert metadata_lines == [
        (
            '<div class="history-entry-meta"><strong>Model</strong> fast · '
            '<strong>Detections</strong> 2 detections</div>'
        ),
        (
            '<div class="history-entry-meta"><strong>Model</strong> accurate · '
            '<strong>Detections</strong> 1 detection</div>'
        ),
        (
            '<div class="history-entry-meta"><strong>Model</strong> balanced · '
            '<strong>Detections</strong> 3 detections</div>'
        ),
    ]
