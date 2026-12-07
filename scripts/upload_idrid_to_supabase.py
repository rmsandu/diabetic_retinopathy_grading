"""Upload the IDRiD Disease Grading images + metadata to Supabase (Storage + Postgres).

What it does, per image (516 in total):
  1. reads IDRiD's grading CSVs with scripts/download_data.load_idrid_records (same parser as
     the evaluation, so image_ids match the validated results),
  2. downsizes the photo so its longest side is --max-side px (default 1024; originals are
     4288x2848, ~1-2 MB each) and re-encodes it as JPEG,
  3. uploads it to the storage bucket at idrid/<folder>/<IDRiD name>.jpg,
  4. upserts one row into the table (supabase/schema.sql), with SYNTHETIC eye and age:
     IDRiD publishes neither, so they are generated deterministically from the image_id and a
     seed, and every row carries metadata_synthetic = true.

It also writes the same table as CSV (--csv), which on its own satisfies the brief's
"CSV or SQLite is fine" and is a fallback if Supabase is down during the demo.

Usage (run where data/idrid is, e.g. the 4090 or the Mac):
    export SUPABASE_URL=https://<ref>.supabase.co
    export SUPABASE_SERVICE_ROLE_KEY=...          # never commit this
    python scripts/upload_idrid_to_supabase.py --dry-run          # no network, CSV only
    python scripts/upload_idrid_to_supabase.py                    # upload everything
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.download_data import load_idrid_records
from src.supabase_io import DEFAULT_BUCKET, DEFAULT_TABLE, get_client

AGE_MIN, AGE_MAX = 30, 80  # synthetic ages: uniform over this range, NOT a real age distribution
CSV_COLUMNS = [
    "image_id", "dataset", "idrid_folder", "original_name", "eye", "age", "metadata_synthetic",
    "true_grade", "dme_grade", "image_path", "width", "height",
]


def synthetic_metadata(image_id: str, seed: int = 42) -> dict:
    """Deterministic fake eye/age: the same image_id and seed always give the same values."""
    digest = hashlib.sha256(f"{seed}:{image_id}".encode()).digest()
    eye = "left" if digest[0] % 2 == 0 else "right"
    age = AGE_MIN + int.from_bytes(digest[1:3], "big") % (AGE_MAX - AGE_MIN + 1)
    return {"eye": eye, "age": age, "metadata_synthetic": True}


def resize_jpeg(path: str | Path, max_side: int, quality: int = 92) -> tuple[bytes, int, int]:
    with Image.open(path) as img:
        img = img.convert("RGB")
        img.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)  # keeps aspect ratio
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=quality, optimize=True)
        return buf.getvalue(), img.width, img.height


def build_row(rec: dict, width: int, height: int, seed: int) -> dict:
    original_name = rec["image_id"].split("_", 1)[1]  # "train_IDRiD_001" -> "IDRiD_001"
    return {
        "image_id": rec["image_id"],
        "dataset": "IDRiD",
        "idrid_folder": rec["split"],
        "original_name": original_name,
        **synthetic_metadata(rec["image_id"], seed),
        "true_grade": rec["dr_grade"],
        "dme_grade": rec["dme_grade"],
        "image_path": f"idrid/{rec['split']}/{original_name}.jpg",
        "width": width,
        "height": height,
    }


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
    ap.add_argument("--seed", type=int, default=42, help="seed for the synthetic eye/age")
    ap.add_argument("--public-bucket", action="store_true",
                    help="create the bucket as public (fine for open IDRiD data, not for patients)")
    ap.add_argument("--csv", type=Path, default=ROOT / "data/idrid_metadata.csv")
    ap.add_argument("--limit", type=int, default=0, help="only the first N images (testing)")
    ap.add_argument("--dry-run", action="store_true", help="resize + CSV only, no Supabase calls")
    args = ap.parse_args(argv)

    records = load_idrid_records(args.idrid_dir)
    if not records:
        print(f"No IDRiD records under {args.idrid_dir}. Run scripts/download_data.py first.")
        return 1
    if args.limit:
        records = records[: args.limit]
    print(f"{len(records)} IDRiD images found under {args.idrid_dir}.")

    client = None if args.dry_run else get_client()
    if client is not None:
        ensure_bucket(client, args.bucket, args.public_bucket)

    rows: list[dict] = []
    for i, rec in enumerate(records, 1):
        data, w, h = resize_jpeg(rec["file_path"], args.max_side)
        row = build_row(rec, w, h, args.seed)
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

    args.csv.parent.mkdir(parents=True, exist_ok=True)
    with args.csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {args.csv} ({len(rows)} rows; eye and age are SYNTHETIC).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
