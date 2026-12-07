"""Upload the IDRiD Disease Grading images + metadata to Supabase (Storage + Postgres).

What it does, per image (516 in total):
  1. reads IDRiD's grading CSVs with scripts/download_data.load_idrid_records (same parser as
     the evaluation, so image_ids match the validated results),
  2. downsizes the photo so its longest side is --max-side px (default 1024; originals are
     4288x2848, ~1-2 MB each) and re-encodes it as JPEG,
  3. uploads it to the storage bucket at idrid/<folder>/<IDRiD name>.jpg,
  4. upserts one row into the table (supabase/schema.sql) with the metadata from the frozen
     data/splits/idrid/idrid_metadata_synthetic_v1.csv (scripts/build_idrid_metadata.py):
     image_id, patient_id (SYNTHETIC), eye (DERIVED from the optic-disc side), age (SYNTHETIC),
     with the per-column synthetic flags carried over.

That committed CSV already satisfies the brief's "CSV or SQLite is fine" and is the fallback if
Supabase is down during the demo; this script only adds the image paths and sizes.

Usage (run where data/idrid is, e.g. the 4090 or the Mac):
    export SUPABASE_URL=https://<ref>.supabase.co
    export SUPABASE_SERVICE_ROLE_KEY=...          # never commit this
    python scripts/upload_idrid_to_supabase.py --dry-run          # no network, CSV only
    python scripts/upload_idrid_to_supabase.py                    # upload everything
"""

from __future__ import annotations

import argparse
import io
import sys
from pathlib import Path

import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.download_data import load_idrid_records
from src.supabase_io import DEFAULT_BUCKET, DEFAULT_TABLE, get_client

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


def ensure_bucket(client, bucket: str, public: bool) -> None:
    names = {b.name for b in client.storage.list_buckets()}
    if bucket not in names:
        client.storage.create_bucket(bucket, options={"public": public})
        print(f"Created {'public' if public else 'private'} bucket '{bucket}'.")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--idrid-dir", type=Path, default=ROOT / "data/idrid")
    ap.add_argument("--bucket", default=DEFAULT_BUCKET)
    ap.add_argument("--table", default=DEFAULT_TABLE)
    ap.add_argument("--max-side", type=int, default=1024)
    ap.add_argument("--metadata-csv", type=Path, default=METADATA_CSV)
    ap.add_argument("--public-bucket", action="store_true",
                    help="create the bucket as public (fine for open IDRiD data, not for patients)")
    ap.add_argument("--limit", type=int, default=0, help="only the first N images (testing)")
    ap.add_argument("--dry-run", action="store_true", help="join + resize only, no Supabase calls")
    args = ap.parse_args(argv)

    records = load_catalog(args.idrid_dir, args.metadata_csv)
    if args.limit:
        records = records[: args.limit]
    print(f"{len(records)} IDRiD images joined with {args.metadata_csv.name}.")

    client = None if args.dry_run else get_client()
    if client is not None:
        ensure_bucket(client, args.bucket, args.public_bucket)

    rows: list[dict] = []
    for i, rec in enumerate(records, 1):
        data, w, h = resize_jpeg(rec["file_path"], args.max_side)
        row = {k: v for k, v in rec.items() if k != "file_path"} | {"width": w, "height": h}
        if client is not None:
            client.storage.from_(args.bucket).upload(
                row["image_path"], data, {"content-type": "image/jpeg", "upsert": "true"}
            )
        rows.append(row)
        if i % 50 == 0 or i == len(records):
            print(f"  {i}/{len(records)} images processed")

    if client is not None:
        for start in range(0, len(rows), 100):
            client.table(args.table).upsert(rows[start : start + 100]).execute()
        print(f"Upserted {len(rows)} rows into '{args.table}'.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
