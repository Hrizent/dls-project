from __future__ import annotations

from fastapi import FastAPI

from backend.routes.health import router as health_router
from backend.routes.history import router as history_router
from backend.routes.models import router as models_router
from backend.routes.predict import router as predict_router


def create_app() -> FastAPI:
    app = FastAPI(title="VisDrone Detection Workspace")
    app.include_router(health_router)
    app.include_router(history_router)
    app.include_router(models_router)
    app.include_router(predict_router)
    return app


app = create_app()
