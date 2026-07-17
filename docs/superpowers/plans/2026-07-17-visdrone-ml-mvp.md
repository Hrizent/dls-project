# VisDrone Object Detection MVP Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use `superpowers:subagent-driven-development` or `superpowers:executing-plans` to implement this plan task-by-task.

**Goal:** Build a student-friendly VisDrone object detection MVP that trains mainly on Google Colab GPU, then runs a local Windows 11 demo with a FastAPI backend and Streamlit frontend using two selectable YOLO models.

**Architecture:** Keep training and demo separate. Google Colab handles training and artifact export; the local repo handles inference, API, UI, docs, and tests. The backend owns model loading and prediction; the frontend owns upload, model selection, result display, and drawing boxes.

**Tech Stack:** Python 3.11, `uv`, Ultralytics YOLO, FastAPI, Uvicorn, Streamlit, Pillow, PyYAML, `httpx2`, pytest.

## Global Constraints

- Optimize for Windows 11 local development and local demo.
- Use Python 3.11 for smooth PyTorch and Ultralytics installs on Windows.
- Use `uv` for environment and dependency management.
- Train primarily on Google Colab GPU, not on the laptop.
- Demo inference runs locally on the laptop.
- Use exactly two selectable models: `fast` and `accurate`.
- Keep architecture simple: no Docker, Postgres, queues, auth, cloud infra, or paid services.
- Keep uploads in memory for the MVP; do not build persistent storage.
- Tests should focus on contracts, config, API behavior, and rendering helpers; do not make the suite depend on real YOLO weights.

## Recommended Model Pair

- `fast` = `YOLO11n` fine-tuned on VisDrone
- `accurate` = `YOLO11s` fine-tuned on VisDrone

## Recommended Folder Structure

```text
README.md
.gitignore
.python-version
pyproject.toml
uv.lock
.env.example

artifacts/
  sample-images/
    .gitkeep
  weights/
    .gitkeep

backend/
  __init__.py
  app.py
  deps.py
  schemas.py
  settings.py
  routes/
    __init__.py
    health.py
    models.py
    predict.py
  services/
    __init__.py
    model_registry.py
    ultralytics_detector.py

frontend/
  __init__.py
  app.py
  api_client.py
  drawing.py

configs/
  models.yaml
  visdrone-dataset.yaml

colab/
  README.md
  visdrone_yolo_training.ipynb

docs/
  colab-training.md
  deployment.md

tests/
  conftest.py
  backend/
    test_health.py
    test_models_route.py
    test_predict_route.py
    test_model_registry.py
  frontend/
    test_api_client.py
    test_drawing.py
```

## Frozen API Contract

`GET /health`
- Returns app status.
- Response: `{"status": "ok"}`

`GET /models`
- Returns the two user-facing model options from `configs/models.yaml`.
- Response fields: `id`, `label`, `description`

`POST /predict`
- Multipart form upload with one image.
- Inputs: `file`, `model_id`, optional `confidence`
- Response: `model_id`, `image_width`, `image_height`, `inference_ms`, `detections`
- Each detection includes: `label`, `confidence`, `x1`, `y1`, `x2`, `y2`

**Important design choice:** The backend returns JSON only. The frontend draws boxes locally with Pillow.

## Execution Order

1. Bootstrap repo and strict Python tooling.
2. Define settings, schemas, and model manifest.
3. Build FastAPI skeleton and static routes.
4. Build the prediction route with a fake detector first.
5. Integrate the real Ultralytics detector.
6. Build the Streamlit local demo UI.
7. Add Google Colab training assets and artifact workflow.
8. Finish local demo runbook and deployment docs.

## Acceptance Criteria

- `uv run pytest` passes.
- `uv run uvicorn backend.app:app --reload` starts locally.
- `GET /health` returns `{"status":"ok"}`.
- `GET /models` returns `fast` and `accurate`.
- `POST /predict` works with both local weight files.
- `uv run streamlit run frontend/app.py` opens a local UI.
- The UI uploads one image, lets the user choose `fast` or `accurate`, and shows boxes plus a detections table.
- The Colab notebook documents how both model artifacts are trained and exported.
- README is enough for someone else to run the project locally.
