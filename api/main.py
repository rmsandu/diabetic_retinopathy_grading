"""FastAPI service for the DR grader (runs on Cloud Run, or locally with docker compose / SQLite).

Endpoints
    GET  /health            model version, device
    /api/...                workbench data API (api/data.py); the model runs in this process
                            (POST /api/admin/score and the import job), there is no public model route
    /                       the built web UI from web/, if present

Environment
    MODEL_DIR                     folder with model.safetensors, config.json,
                                  preprocessor_config.json, calibration.json
    CORS_ORIGINS                  comma-separated exact origins allowed cross-origin (the UI is
                                  served from the same origin, so this is only for a dev server)
    CORS_ORIGIN_REGEX             regex of allowed origins (default: localhost on any port)
    TORCH_THREADS                 CPU threads for torch (default: all vCPUs)
"""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

import torch
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.data import router as data_router
from api.db import init_engine
from api.security import check_secret_key
from src.constants import ICDR_LABELS
from src.inference import Predictor

log = logging.getLogger("dr-api")
DEFAULT_ORIGIN_REGEX = r"http://(localhost|127\.0\.0\.1)(:\d+)?"

state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    check_secret_key()
    if os.environ.get("TORCH_THREADS"):
        torch.set_num_threads(int(os.environ["TORCH_THREADS"]))
    state["predictor"] = Predictor.load()
    app.state.predictor = state["predictor"]
    init_engine()
    log.info("Loaded %s on %s", state["predictor"].model_version, state["predictor"].device)
    yield
    state.clear()


app = FastAPI(title="DR grading API", version="0.2.0", lifespan=lifespan)
app.include_router(data_router, prefix="/api")
_origins = [o.strip() for o in os.environ.get("CORS_ORIGINS", "").split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_origins,
    allow_origin_regex=os.environ.get("CORS_ORIGIN_REGEX", DEFAULT_ORIGIN_REGEX),
    allow_methods=["GET", "POST", "PUT", "OPTIONS"],
    allow_headers=["*"],
)


def predictor() -> Predictor:
    return state["predictor"]


@app.get("/health")
def health() -> dict:
    p = predictor()
    return {
        "status": "ok",
        "model_version": p.model_version,
        "device": str(p.device),
        "temperature": p.temperature,
        "labels": ICDR_LABELS,
    }


# ---------- web UI (optional) --------------------------------------------------------------------
# If WEB_DIR holds the built frontend (frontend/, SPA build: _shell.html + assets/), serve it
# from this same service, so the whole app is one URL. Registered last: API routes win.
WEB_DIR = Path(os.environ.get("WEB_DIR", "web"))
if (WEB_DIR / "_shell.html").is_file():
    from fastapi.responses import FileResponse

    _web_root = WEB_DIR.resolve()

    @app.get("/{path:path}", include_in_schema=False)
    def web(path: str):
        target = (_web_root / path).resolve()
        if path and _web_root in target.parents and target.is_file():
            return FileResponse(target)
        return FileResponse(_web_root / "_shell.html", headers={"Cache-Control": "no-cache"})
