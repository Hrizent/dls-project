# dls-project

VisDrone detection workspace with a FastAPI backend, Streamlit demo UI, and shipped YOLO checkpoints.

## Stack

- Python 3.11
- `uv`
- FastAPI
- Streamlit
- Ultralytics YOLO

## Setup

```bash
uv sync
```

## Run tests

```bash
uv run pytest
uv run basedpyright
uv run ruff check .
```

## Run the backend

```bash
uv run uvicorn backend.app:app --reload
```

## Run the frontend

```bash
uv run streamlit run streamlit_app.py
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

## Optional retraining

If you want to reproduce or improve the shipped checkpoints, use:

- `uv run python scripts/train.py --model fast`
- `uv run python scripts/train.py --model accurate`
- `uv run python scripts/train.py --model extreme`
- Colab workflow: `colab/visdrone_yolo_training.ipynb`
- Dataset config template: `configs/visdrone-dataset.yaml`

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
