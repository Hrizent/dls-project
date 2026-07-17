# dls-project

VisDrone object detection MVP with a FastAPI backend, Streamlit demo UI, and a Google Colab training workflow.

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
uv run streamlit run frontend/app.py
```

## Required weights

Place trained model files at:

- `artifacts/weights/visdrone-fast.pt`
- `artifacts/weights/visdrone-accurate.pt`

## Training

- Local helper: `uv run python scripts/train.py --model fast`
- Colab workflow: `colab/visdrone_yolo_training.ipynb`
- Dataset config template: `configs/visdrone-dataset.yaml`

## API

- `GET /health`
- `GET /models`
- `POST /predict`
