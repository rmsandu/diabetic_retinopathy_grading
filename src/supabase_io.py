"""Thin Supabase helpers (Storage + Postgres) used by the upload script, batch scorer and API.

Credentials only come from environment variables; nothing is hard-coded:
    SUPABASE_URL                 https://<project-ref>.supabase.co
    SUPABASE_SERVICE_ROLE_KEY    server-side key (bypasses row-level security). Never put this
                                 key in the Lovable frontend or in git.
    SUPABASE_BUCKET              storage bucket name (default: fundus-images)
    SUPABASE_TABLE               table name (default: fundus_images)
"""

from __future__ import annotations

import os
from datetime import UTC, datetime

DEFAULT_BUCKET = "fundus-images"
DEFAULT_TABLE = "fundus_images"


def bucket_name() -> str:
    return os.environ.get("SUPABASE_BUCKET", DEFAULT_BUCKET)


def table_name() -> str:
    return os.environ.get("SUPABASE_TABLE", DEFAULT_TABLE)


def supabase_configured() -> bool:
    return bool(os.environ.get("SUPABASE_URL") and os.environ.get("SUPABASE_SERVICE_ROLE_KEY"))


def get_client():
    """Create a Supabase client from env vars (raises a clear error if they are missing)."""
    url = os.environ.get("SUPABASE_URL")
    key = os.environ.get("SUPABASE_SERVICE_ROLE_KEY")
    if not url or not key:
        raise RuntimeError(
            "Set SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY (Supabase dashboard > Project "
            "Settings > API). Keep the service-role key out of git and out of the frontend."
        )
    from supabase import create_client

    return create_client(url, key)


def prediction_row(pred: dict) -> dict:
    """Columns written back to the images table for one prediction."""
    return {
        "pred_grade": pred["pred_grade"],
        "pred_status": pred["status"],
        "probabilities": pred["probabilities"],
        "p_referable": pred["p_referable"],
        "pred_uncertain": pred["uncertain"],
        "quality_tier": (pred.get("quality") or {}).get("tier"),
        "model_version": pred["model_version"],
        "predicted_at": datetime.now(UTC).isoformat(),
    }


def download_image(client, path: str, bucket: str | None = None) -> bytes:
    return client.storage.from_(bucket or bucket_name()).download(path)


def write_prediction(client, image_id: str, pred: dict, table: str | None = None) -> None:
    client.table(table or table_name()).update(prediction_row(pred)).eq(
        "image_id", image_id
    ).execute()
