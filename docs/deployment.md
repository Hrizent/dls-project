# Local deployment guide

## Backend

Run:

```bash
uv run uvicorn backend.app:app --reload
```

## Frontend

Run in a second terminal:

```bash
uv run streamlit run frontend/app.py
```

## Required local artifacts

Place trained weights here before running predictions:

- `artifacts/weights/visdrone-fast.pt`
- `artifacts/weights/visdrone-accurate.pt`
