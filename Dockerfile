# DR grading API for Google Cloud Run (CPU). Build from the repo root:
#   docker build --platform linux/amd64 -t dr-api .
# The trained weights are copied in at build time from models/clean_v1_A_ce_512/
# (model.safetensors is git-ignored: hf download rmsandu/dr-grading-swinv2-tiny-512 --local-dir models/clean_v1_A_ce_512).
FROM python:3.12-slim

# CPU wheels by default; override with --build-arg TORCH_INDEX_URL=... if that index is unreachable.
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    MODEL_DIR=/app/models/clean_v1_A_ce_512 \
    PYTHONPATH=/app \
    IMAGE_DIR=/data/images \
    PORT=8080 \
    REQUIRE_SECRET_KEY=1

WORKDIR /app

# CPU-only torch keeps the image ~1 GB smaller than the default CUDA wheels.
RUN pip install --index-url ${TORCH_INDEX_URL} torch torchvision
COPY requirements-serve.txt .
RUN pip install -r requirements-serve.txt

# Non-root user; --chown also fixes weights saved with mode 600 (unreadable otherwise).
RUN useradd --create-home appuser && mkdir -p /data/images && chown appuser /data/images
COPY src/ src/
COPY scripts/ scripts/
COPY data/splits/idrid/ data/splits/idrid/
COPY data/splits/quality_examples/ data/splits/quality_examples/
COPY api/ api/
# Built React UI (deploy/build_web.sh). Empty folder = API only.
COPY web/ web/
COPY --chown=appuser:appuser models/clean_v1_A_ce_512/config.json \
     models/clean_v1_A_ce_512/preprocessor_config.json \
     models/clean_v1_A_ce_512/calibration.json \
     models/clean_v1_A_ce_512/model.safetensors \
     ${MODEL_DIR}/

USER appuser

# One worker: the model is loaded once per process; Cloud Run scales with instances instead.
CMD ["sh", "-c", "exec uvicorn api.main:app --host 0.0.0.0 --port ${PORT} --workers 1 --proxy-headers --forwarded-allow-ips '*'"]
