"""FastAPI service for the DR grader (runs on Cloud Run, or locally with docker compose / SQLite).

Endpoints
    GET  /health            model version, device
    POST /predict           multipart upload: field "file" = fundus image (JPEG/PNG)
    /api/...                workbench data API (api/data.py)
    /                       the built web UI from web/, if present

Environment
    MODEL_DIR                     folder with model.safetensors, config.json,
                                  preprocessor_config.json, calibration.json
    CORS_ORIGINS                  comma-separated exact origins allowed cross-origin (the UI is
                                  served from the same origin, so this is only for a dev server)
    CORS_ORIGIN_REGEX             regex of allowed origins (default: localhost on any port)
    API_KEY                       optional; if set, /predict needs header X-API-Key
    TORCH_THREADS                 CPU threads for torch (default: all vCPUs)
"""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

import torch
from fastapi import Depends, FastAPI, File, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import UnidentifiedImageError

from api.data import router as data_router
from api.db import init_engine
from api.security import check_secret_key
from src.constants import ICDR_DESCRIPTIONS, ICDR_LABELS
from src.inference import Predictor, load_image_bytes

log = logging.getLogger("dr-api")
MAX_UPLOAD_BYTES = 20 * 1024 * 1024
DEFAULT_ORIGIN_REGEX = r"http://(localhost|127\.0\.0\.1)(:\d+)?"
DISCLAIMER = (
    "Research prototype, not a medical device. Decision support only: a clinician must review "
    "every result."
)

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


def check_api_key(
    x_api_key: str | None = Header(default=None),
    authorization: str | None = Header(default=None),
) -> None:
    """If API_KEY is set, /predict needs it as X-API-Key or as "Authorization: Bearer <key>"."""
    expected = os.environ.get("API_KEY")
    if not expected:
        return
    bearer = authorization.split(" ", 1)[1] if authorization and " " in authorization else None
    if expected not in (x_api_key, bearer):
        raise HTTPException(status_code=401, detail="Missing or wrong API key.")


def predictor() -> Predictor:
    return state["predictor"]


def respond(pred: dict, **extra) -> dict:
    grade = pred["pred_grade"]
    return {
        **extra,
        **pred,
        "grade": grade,  # short alias of pred_grade
        "grade_description": ICDR_DESCRIPTIONS[grade] if grade is not None else None,
        "disclaimer": DISCLAIMER,
    }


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


@app.post("/predict", dependencies=[Depends(check_api_key)])
async def predict_upload(file: Annotated[UploadFile, File()]) -> dict:
    data = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image larger than 20 MB.")
    try:
        img = load_image_bytes(data)
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(status_code=415, detail="Not a readable image file.") from exc
    return respond(predictor().predict(img), filename=file.filename)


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
