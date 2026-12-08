"""IDRiD catalog for the workbench import: one row per photo, joined with the frozen metadata.

Joins IDRiD's grading CSVs (scripts/download_data.load_idrid_records, the evaluation's parser)
with data/splits/idrid/idrid_metadata_synthetic_v1.csv: image_id, patient_id (SYNTHETIC), eye
(DERIVED from the optic-disc side), age (SYNTHETIC), synthetic flags. IDRiD holds 6 byte-identical
file pairs (e.g. a.IDRiD_118 and b.IDRiD_064), some with different grades:
drop_content_duplicates keeps the first image_id of each.
"""

from __future__ import annotations

import hashlib
import io
import sys
from pathlib import Path

import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.download_data import load_idrid_records

METADATA_CSV = ROOT / "data/splits/idrid/idrid_metadata_synthetic_v1.csv"
FOLDER_TO_SPLIT = {"a. Training Set": "train", "b. Testing Set": "test"}


def load_catalog(idrid_dir: Path, metadata_csv: Path = METADATA_CSV) -> list[dict]:
    """Join the frozen metadata table with the image files found by load_idrid_records.

    Each returned dict is one table row plus "file_path" (local original). Fails loudly if a
    metadata row has no image or the grades disagree, so a wrong join cannot reach the database.
    """
    meta = pd.read_csv(metadata_csv)
    files = {
        (r["split"], r["image_id"].split("_", 1)[1]): r for r in load_idrid_records(idrid_dir)
    }
    rows = []
    for m in meta.itertuples(index=False):
        key = (FOLDER_TO_SPLIT[m.source_folder], m.source_image)
        rec = files.get(key)
        if rec is None:
            raise FileNotFoundError(f"No image for {m.image_id} ({m.source_folder}/{m.source_image})")
        if int(rec["dr_grade"]) != int(m.dr_grade):
            raise ValueError(f"Grade mismatch for {m.image_id}: CSV {m.dr_grade}, IDRiD {rec['dr_grade']}")
        rows.append({
            "image_id": m.image_id,
            "patient_id": m.patient_id,
            "dataset": "IDRiD",
            "source_folder": m.source_folder,
            "source_image": m.source_image,
            "eye": m.eye,
            "eye_method": m.eye_method,
            "age": int(m.age),
            "patient_id_synthetic": bool(m.patient_id_synthetic),
            "age_synthetic": bool(m.age_synthetic),
            "true_grade": int(m.dr_grade),
            "dme_grade": int(m.dme_risk),
            "image_path": f"idrid/{m.image_id}.jpg",
            "file_path": rec["file_path"],
        })
    return rows


def resize_jpeg(path: str | Path, max_side: int, quality: int = 92) -> tuple[bytes, int, int]:
    with Image.open(path) as img:
        img = img.convert("RGB")
        img.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)  # keeps aspect ratio
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=quality, optimize=True)
        return buf.getvalue(), img.width, img.height


def file_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def drop_content_duplicates(records: list[dict]) -> tuple[list[dict], list[tuple[dict, dict]]]:
    """Keep the first record per source_sha256; return (kept, [(kept_record, dropped_record)])."""
    first: dict[str, dict] = {}
    kept, dropped = [], []
    for r in sorted(records, key=lambda r: r["image_id"]):
        if r["source_sha256"] in first:
            dropped.append((first[r["source_sha256"]], r))
        else:
            first[r["source_sha256"]] = r
            kept.append(r)
    return kept, dropped
