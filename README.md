# VisDrone Detection

![1](images/1.jpg)
![2](images/2.jpg)
![3](images/3.jpg)

VisDrone detection app with a Streamlit frontend, a FastAPI backend, and shipped YOLO checkpoints.

## Stack

- Python 3.11
- `uv`
- FastAPI
- Streamlit
- Ultralytics YOLO

## Deployment

- Frontend: Streamlit Community Cloud
- Live app: https://visdrone-detection-mkauo8k2nzavku48fkgnwz.streamlit.app/
- Backend: Render web service
- Weights: committed to this repository

Render Free web services currently provide `512 MB` RAM. In this project that
is often not enough for YOLO inference, so pressing `Predict` can kill the
backend process, especially with `accurate` or `extreme`. Use a larger Render
instance or deploy only the lightest model.

## Installation

1. Install dependencies:

```bash
uv sync
```

2. Create a project-root `.env` for the local backend:

```bash
VISDRONE_BACKEND_HOST=127.0.0.1
VISDRONE_BACKEND_PORT=8000
VISDRONE_FRONTEND_BACKEND_URL=http://127.0.0.1:8000
VISDRONE_MODEL_MANIFEST_PATH=configs/models.yaml
VISDRONE_SUPABASE_URL=https://your-project.supabase.co
VISDRONE_SUPABASE_ANON_KEY=your-anon-key
VISDRONE_SUPABASE_SERVICE_ROLE_KEY=your-service-role-key
VISDRONE_SUPABASE_JWT_SECRET=your-jwt-secret
```

3. Copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` and set
the frontend values:

```toml
frontend_backend_url = "http://127.0.0.1:8000"
supabase_url = "https://your-project.supabase.co"
supabase_anon_key = "your-anon-key"
```

4. Start the backend in the first terminal:

```bash
uv run uvicorn backend.app:app --host 127.0.0.1 --port 8000 --reload
```

5. Start the frontend in the second terminal:

```bash
uv run streamlit run streamlit_app.py
```

## Run tests

```bash
uv run pytest
uv run basedpyright
uv run ruff check .
```

## Required weights

The repository already includes the trained model files used by the app:

- `artifacts/weights/visdrone-fast.pt`
- `artifacts/weights/visdrone-accurate.pt`
- `artifacts/weights/visdrone-extreme.pt`

## Authentication and history

The app now supports:

- email/password sign up
- email/password sign in
- sign out
- per-user prediction history stored in Supabase

Required environment variables:

- `VISDRONE_SUPABASE_URL`
- `VISDRONE_SUPABASE_ANON_KEY`
- `VISDRONE_SUPABASE_SERVICE_ROLE_KEY`
- `VISDRONE_SUPABASE_JWT_SECRET`

For local Streamlit runs, you can also copy `.streamlit/secrets.toml.example`
to `.streamlit/secrets.toml`. The frontend reads Streamlit secrets first and
falls back to `.env`.

## Model evaluation

Current 30-epoch validation results for the shipped checkpoints:

| App model | Base checkpoint | Training log | mAP@0.5 | mAP@0.5:0.95 | 30-epoch train time |
| --- | --- | --- | --- | --- | --- |
| `fast` | `yolo11n.pt` | `fast_results.csv` | `0.27962` | `0.15728` | `4960.75 s` |
| `accurate` | `yolo11s.pt` | `accurate_results.csv` | `0.36936` | `0.21463` | `5254.53 s` |
| `extreme` | `yolo11m.pt` | `extreme_results.csv` | `0.43948` | `0.26398` | `8504.34 s` |

These values come from the final validation row of each training log. `accurate_results.csv` is the YOLO11s run used for the shipped `accurate` checkpoint.

## API

- `GET /health`
- `GET /models`
- `POST /predict`
